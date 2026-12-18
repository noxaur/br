#!/usr/bin/env python3
"""Compare full CUDA PFMs across BR_CUDA_ACCEL=linear, bvh and unset, against a repeated run and optionally a
pre-BVH executable, check pixels against the independent tests/metal_dense.py direct-light reference, then run
tests/cuda_grouped.py on the same executable.

Only decoded PFM output and exit status are asserted, never which traversal the renderer picks. Every frame must
be finite and nonnegative. On the dense scene at depth 1, pixels the reference finds unambiguous (with cpu=True,
so exact-distance ties between materials, whose winner is a private rule, are not asserted) must match its
direct lighting, and shadowed or empty pixels must be exactly 0.0."""
import argparse
import array
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cuda_grouped
import metal_dense
from metal_dense import FULL, CORE, CAM, W, H, write_scene


def difference(a, b):
    changes = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if not changes:
        return "identical values"
    i = max(changes, key=lambda i: abs(a[i] - b[i]))
    return (f"{len(changes)} changed, max PFM ({i // 3 % W},{i // 3 // W}){'RGB'[i % 3]} "
            f"{a[i]:.9g} vs {b[i]:.9g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exe", nargs="?", default="build/br-cuda")
    parser.add_argument("--baseline")
    parser.add_argument("--scene", type=Path, action="append", default=[])
    args = parser.parse_args()
    expect, seen = metal_dense.reference(CORE, CAM, W, H, cpu=True)
    metal_dense.coverage(expect, seen, True)
    if metal_dense.FAILS:
        raise AssertionError(f"reference coverage: {metal_dense.FAILS}")
    with tempfile.TemporaryDirectory() as tmp:
        frame = Path(tmp) / "out.pfm"

        def render(exe, scene, mode, spp, depth, stats=False):
            env = {k: v for k, v in os.environ.items() if not k.startswith("BR_")}
            if stats:
                env["BR_CUDA_STATS"] = "1"
            if mode:
                env["BR_CUDA_ACCEL"] = mode
            frame.unlink(missing_ok=True)
            argv = [exe, str(scene), str(frame), str(W), str(H), str(spp), str(depth), "37"]
            run = subprocess.run(argv, env=env, stderr=subprocess.PIPE, text=True)
            label = f"{scene} mode={mode or 'auto'} stats={stats} spp={spp} depth={depth} seed=37"
            if run.returncode:
                raise RuntimeError(f"{label} exit {run.returncode}: {run.stderr}")
            data, header = frame.read_bytes(), b"PF\n%d %d\n-1.0\n" % (W, H)
            if not data.startswith(header) or len(data) != len(header) + W * H * 12:
                raise ValueError(f"{label}: invalid PFM")
            pixels = array.array("f", data[len(header):])
            if sys.byteorder == "big":
                pixels.byteswap()
            if not all(math.isfinite(v) and v >= 0 for v in pixels):
                raise AssertionError(f"{label}: non-finite or negative pixel")
            return data, pixels

        def compare(scene, count, spp=3, depth=3, tol=None, *, boundary=False):
            ref, pixels = render(args.exe, scene, "linear", spp, depth)
            if args.baseline and render(args.baseline, scene, None, spp, depth)[0] != ref:
                raise AssertionError(f"{scene} linear output changed from baseline")
            for mode in (None, "bvh", "linear"):  # linear again: a repeated run must replay byte for byte
                raw, other = render(args.exe, scene, mode, spp, depth)
                if raw != ref:
                    detail = difference(pixels, other)
                    if boundary:
                        def probe(path, d):
                            linear = render(args.exe, path, "linear", spp, d)[0]
                            return "same" if linear == render(args.exe, path, mode, spp, d)[0] else "diff"

                        # Isolate path length and individual light contributions on the generated fixtures.
                        for d in (1, 2):
                            detail += f"; depth {d}: {probe(scene, d)}"
                        lines = scene.read_text().splitlines()
                        for light, line in enumerate(lines[-2:], 1):
                            single = Path(tmp) / f"single-{light}.br"
                            single.write_text("\n".join([*lines[:-2], line]) + "\n")
                            detail += f"; light {light}: {probe(single, depth)}"
                    raise AssertionError(f"{scene.name} spp={spp} depth={depth} seed=37 {mode or 'auto'} differs "
                                         f"from linear: {detail}")
            # Reporting must leave the same image for every traversal choice.
            if tol and spp == 64:
                for mode in (None, "linear", "bvh"):
                    if render(args.exe, scene, mode, spp, depth, stats=True)[0] != ref:
                        raise AssertionError(f"{scene.name} {mode or 'auto'}: BR_CUDA_STATS changed the frame")
            if tol:
                fails = len(metal_dense.FAILS)
                metal_dense.compare(f"{scene.name} spp={spp}", pixels, expect, W, H, tol)
                if len(metal_dense.FAILS) > fails:
                    raise AssertionError(metal_dense.FAILS[-1])
            print(f"PASS {scene.name} ({count} triangles, {spp} spp, depth {depth}"
                  + (f", {len(expect)} reference pixels" if tol else "") + ")")

        # A valid scene must fail cleanly when only the traversal override is invalid.
        scene = Path("scenes/room.br")
        env = {k: v for k, v in os.environ.items() if not k.startswith("BR_")}
        bad = subprocess.run([args.exe, scene, frame, "48", "36", "3", "3", "37"],
                             env=dict(env, BR_CUDA_ACCEL="bogus"), capture_output=True)
        if bad.returncode <= 0 or frame.exists():
            raise AssertionError(f"BR_CUDA_ACCEL=bogus: exit {bad.returncode}, frame written {frame.exists()}")

        for n in (1, 4, 5, 95, 96, 97):
            scene = Path(tmp) / f"boundary-{n}.br"
            write_scene(scene, CORE[100:100+n])
            compare(scene, n, boundary=True)
        for name, tris, fov in (("ties", FULL, 40), ("needle", FULL, .002),
                                ("coincident", CORE[100:102] * 64, 40)):
            scene = Path(tmp) / f"{name}.br"
            write_scene(scene, tris, cam=(*CAM[:3], fov))
            physical = name == "ties"  # the metal_dense scene and camera
            compare(scene, len(tris), 1, 1, .12 if physical else None)
            compare(scene, len(tris), 7, 4)
            if physical:
                compare(scene, len(tris), 64, 1, .03)
        # Interpolate corner normals using the winning hit, including exact ties.
        scene = Path(tmp) / "smooth.br"
        write_scene(scene, FULL)
        lines = scene.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith("tri ") and i % 3:
                lines[i] += " n 0 0 1 0.6 0 0.8 0 0.6 0.8"
        scene.write_text("\n".join(lines) + "\n")
        compare(scene, len(FULL), 7, 4)

        for scene in [Path("scenes/room.br"), *args.scene]:
            count = sum(line.split()[:1] == ["tri"] for line in scene.read_text().splitlines())
            compare(scene, count)
    cuda_grouped.main([args.exe])


if __name__ == "__main__":
    main()
