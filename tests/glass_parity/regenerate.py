"""Rebuild tests/glass_parity/exports.tar.xz and metrics.json. Needs Blender 5.3+ with Cycles (BLENDER overrides).

  python3 tests/glass_parity/regenerate.py [--rerender]

Builds every case in scene.py in Blender and exports it with the repository's tools/export_blender.py, which must
not warn. The exported texts are frozen together in one deterministic xz tar (repeated sphere and backdrop
records compress to almost nothing) with each SHA in metrics.json, alongside the exporter's SHA.

ROI references are Cycles CPU renders at scene.SPP for two independent seeds: the mean per channel and the
largest channel difference between the seeds. When metrics.json already holds references whose generator
provenance, seeds, sample count, Blender version and ROIs all match, they are reused and only the export is
redone (for example after an exporter change). --rerender always renders again.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
EXPORTER = HERE.parents[1] / "tools" / "export_blender.py"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import scene  # noqa: E402
from cycles_parity import provenance, read_pfm  # noqa: E402

SEEDS = (101, 202)
sha = lambda data: hashlib.sha256(data).hexdigest()  # noqa: E731


def blender(*args):
    proc = subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "-noaudio",
                           "--python-exit-code", "1", *args],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if proc.returncode:
        sys.exit(f"blender {' '.join(args)} exited {proc.returncode}:\n{proc.stderr[-1200:]}")
    return proc.stdout + proc.stderr


def blender_version():
    out = blender("--python-expr", "import bpy; print('VERSION', bpy.app.version_string)")
    return re.search(r"^VERSION (.+)$", out, re.M).group(1)


def roi_means(pixels, box):
    x0, y0, x1, y1 = box
    return [sum(pixels[(scene.H - 1 - y) * scene.W + x][c] for y in range(y0, y1) for x in range(x0, x1))
            / ((x1 - x0) * (y1 - y0)) for c in range(3)]


def main(rerender):
    reference = provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                           height=scene.H, depth=scene.DEPTH, inputs=())
    version = blender_version()
    rois = {case: scene.rois(case) for case in scene.CASES}
    old = json.loads((HERE / "metrics.json").read_text()) if (HERE / "metrics.json").is_file() else None
    reuse = (not rerender and old is not None and old["reference"] == reference and old["seeds"] == list(SEEDS)
             and old["spp"] == scene.SPP and old["blender"] == version and set(old["cases"]) == set(scene.CASES)
             and all(old["cases"][c]["rois"].keys() == rois[c].keys()
                     and all(old["cases"][c]["boxes"][k] == v for k, v in rois[c].items()) for c in scene.CASES))
    print("reusing frozen Cycles references" if reuse else f"rendering Cycles at {scene.SPP} spp, seeds {SEEDS}")
    record = dict(reference=reference, exporter_sha256=sha(EXPORTER.read_bytes()), blender=version,
                  seeds=list(SEEDS), spp=scene.SPP, cases={})
    exports = {}
    with tempfile.TemporaryDirectory(prefix="glass-parity-") as tmp:
        for case in scene.CASES:
            blend, target = Path(tmp) / f"{case}.blend", Path(tmp) / f"{case}.br"
            if reuse:
                blender("--python", str(HERE / "scene.py"), "--", case, "0", "-", str(blend))
                values = old["cases"][case]["rois"]
            else:
                frames = []
                for i, seed in enumerate(SEEDS):
                    out = Path(tmp) / f"{case}-{seed}.pfm"
                    blender("--python", str(HERE / "scene.py"), "--", case, str(seed), str(out),
                            *([str(blend)] if i == 0 else []))
                    frames.append(read_pfm(out, scene.W, scene.H))
                values = {}
                for name, box in rois[case].items():
                    a, b = (roi_means(f, box) for f in frames)
                    values[name] = [*(round((x + y) / 2, 6) for x, y in zip(a, b)),
                                    round(max(abs(x - y) for x, y in zip(a, b)), 6)]
            log = blender(str(blend), "--python", str(EXPORTER), "--", str(target))
            warnings = [line for line in log.splitlines() if "export_blender: warning" in line]
            if warnings:
                sys.exit(f"{case}: exporter warned: {warnings}")
            exports[case] = target.read_bytes()
            record["cases"][case] = dict(candidate_sha256=sha(exports[case]), boxes=rois[case], rois=values)
            print(case, "ok")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", format=tarfile.USTAR_FORMAT,
                      preset=9) as archive:
        for case in sorted(exports):
            info = tarfile.TarInfo(f"{case}.br")
            info.size, info.mtime, info.mode = len(exports[case]), 0, 0o644
            archive.addfile(info, io.BytesIO(exports[case]))
    (HERE / "exports.tar.xz").write_bytes(buffer.getvalue())
    # Numeric arrays on one line: boxes are [x0, y0, x1, y1], ROI values [r, g, b, seed spread].
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]",
                  json.dumps(record, indent=1))
    (HERE / "metrics.json").write_text(text + "\n")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--rerender"]):
        sys.exit(__doc__)
    main(sys.argv[1:] == ["--rerender"])
