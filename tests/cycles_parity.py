"""Public CLI and linear RGB I/O for generated scenes and standalone parity fixtures."""
import hashlib
import math
import os
import re
from pathlib import Path
import struct
import subprocess
import tempfile

import cold_call


def provenance(scene_path, *, frame, camera, width, height, depth, color_space="scene-linear", inputs=()):
    """Record public inputs alongside a reference at generation time.

    Pass additional assets in a stable order. Paths, sample count and RNG seed
    are deliberately independent of the scene being compared.
    """
    digest = hashlib.sha256()
    for path in (scene_path, *inputs):
        content = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                content.update(chunk)
        digest.update(content.digest())
    return dict(scene_sha256=digest.hexdigest(), frame=frame, camera=camera,
                width=width, height=height, depth=depth, color_space=color_space)


def require_match(reference, candidate):
    """Reject missing or mismatched provenance before scoring any pixels."""
    for key in ("frame", "camera", "width", "height", "depth", "color_space", "scene_sha256"):
        for label, record in (("reference", reference), ("candidate", candidate)):
            if not isinstance(record, dict) or record.get(key) in (None, ""):
                raise AssertionError(f"{label} missing {key} provenance")
        if reference[key] != candidate[key]:
            raise AssertionError(f"{key} mismatch: reference {reference[key]!r}, candidate {candidate[key]!r}")


def read_pfm(path, width, height):
    """Read the renderer's RGB PFM contract. First row is the bottom of the film."""
    with Path(path).open("rb") as stream:
        header = [stream.readline(128).split() for _ in range(3)]
        try:
            scale = float(header[2][0]) if len(header[2]) == 1 else None
        except ValueError:
            scale = None
        if (header[0] != [b"PF"] or header[1] != [str(width).encode(), str(height).encode()]
                or scale != -1):
            raise AssertionError(f"expected {width}x{height} little-endian RGB PFM, got {header!r}")
        size = 12 * width * height
        data = stream.read(size + 1)
        if len(data) > size:
            raise AssertionError(f"trailing data after {size} PFM bytes")
        if len(data) < size:
            raise AssertionError(f"truncated PFM: {len(data)} of {size} bytes")
    pixels = list(struct.iter_unpack("<fff", data))
    for i, pixel in enumerate(pixels):
        if not all(map(math.isfinite, pixel)):
            raise AssertionError(f"non-finite RGB at ({i % width},{i // width}): {pixel}")
    return pixels


class Render:
    """Use with Render(exe) as render. Each invocation gets a fresh output path."""

    def __init__(self, exe):
        self.exe = Path(exe).resolve(strict=True)

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="br-parity-")
        self.root = Path(self.tmp.name)
        self.calls = 0
        return self

    def __exit__(self, *exc):
        self.tmp.cleanup()

    def __call__(self, scene_text, width, height, spp, depth, seed):
        scene = self.root / "scene.br"
        scene.write_text(scene_text, encoding="utf-8")
        return self.file(scene, width, height, spp, depth, seed)

    def file(self, scene_path, width, height, spp, depth, seed):
        frame, proc = self._run(scene_path, width, height, spp, depth, seed)
        if proc.returncode:
            raise AssertionError(f"valid scene exited {proc.returncode}: {proc.stderr.strip()[-240:]}")
        if not frame.is_file():
            raise AssertionError("successful render produced no PFM")
        return read_pfm(frame, width, height)

    def reject(self, scene_text, width, height, spp, depth, seed):
        scene = self.root / "invalid.br"
        scene.write_text(scene_text, encoding="utf-8")
        frame, proc = self._run(scene, width, height, spp, depth, seed)
        if proc.returncode <= 0 or not proc.stderr.strip() or frame.exists():
            raise AssertionError(f"expected clean rejection, got exit {proc.returncode}, "
                                 f"diagnostic={bool(proc.stderr.strip())}, output={frame.exists()}")
        return proc.stderr

    def _run(self, scene, *args):
        self.calls += 1
        frame = self.root / f"frame-{self.calls}.pfm"
        try:
            # The first call may compile GPU kernels (tests/cold_call.py).
            proc = cold_call.run([self.exe, Path(scene).resolve(), frame, *map(str, args)], 120,
                                 retry=lambda: frame.unlink(missing_ok=True),
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                 errors="replace", env=dict(os.environ, BR_CUDA_DIAGNOSTICS="1"))
        except subprocess.TimeoutExpired as exc:
            raise AssertionError(f"{scene.name} did not finish within {exc.timeout:g} s "
                                 f"({cold_call.stage(exc.stderr)})") from None
        return frame, proc
