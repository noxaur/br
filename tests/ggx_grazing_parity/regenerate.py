"""Rebuild tests/ggx_grazing_parity/*.br and metrics.json. Needs Blender 5.3+ with Cycles (BLENDER overrides it).

  python3 tests/ggx_grazing_parity/regenerate.py

Renders every case in scene.py with Cycles CPU at scene.SPP for each of SEEDS and freezes each ROI's mean over
seeds and its seed-to-seed standard deviation, with generator provenance. Each .blend (kept only in a temporary
directory) is exported by tools/export_blender.py (BR_EXPORTER overrides it), which must not warn; the exported
text is frozen and its SHA is recorded with the exporter's, separately from the generator provenance.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
EXPORTER = Path(os.environ.get("BR_EXPORTER", HERE.parents[1] / "tools" / "export_blender.py"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import scene  # noqa: E402
from cycles_parity import provenance  # noqa: E402

SEEDS = (1103, 2207, 3301, 4409)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()  # noqa: E731


def blender(*args):
    proc = subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "-noaudio",
                           "--python-exit-code", "1", *args],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if proc.returncode:
        sys.exit(f"blender {' '.join(args)} exited {proc.returncode}:\n{proc.stderr[-1200:]}")
    return proc.stdout + proc.stderr


def main():
    record = dict(reference=provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                                       height=scene.H, depth=scene.DEPTH, inputs=()),
                  exporter_sha256=sha(EXPORTER), seeds=list(SEEDS), spp=scene.SPP, rois=scene.rois(), cases={})
    with tempfile.TemporaryDirectory(prefix="ggx-grazing-") as tmp:
        for case, spec in scene.CASES.items():
            runs, blend, target = [], Path(tmp) / f"{case}.blend", HERE / f"{case}.br"
            for i, seed in enumerate(SEEDS):
                out = Path(tmp) / f"{case}-{seed}.json"
                blender("--python", str(HERE / "scene.py"), "--", case, str(seed), str(out),
                        *([str(blend)] if i == 0 else []))
                runs.append(json.loads(out.read_text()))
            log = blender(str(blend), "--python", str(EXPORTER), "--", str(target))
            warnings = [line for line in log.splitlines() if "export_blender: warning" in line]
            if warnings:
                sys.exit(f"{case}: exporter warned: {warnings}")
            rois = {}
            for name in spec["rois"]:
                per_seed = [r["rois"][name] for r in runs]
                mean = [statistics.fmean(v[c] for v in per_seed) for c in range(3)]
                spread = max(statistics.stdev(v[c] for v in per_seed) for c in range(3))
                rois[name] = [*(round(v, 7) for v in mean), round(spread, 7)]
            record["blender"] = runs[0]["blender"]
            record["cases"][case] = dict(role=spec["role"], pair=spec["pair"], candidate_sha256=sha(target),
                                         rois=rois)
            print(case, "ok", flush=True)
    # Numeric arrays on one line: ROIs are [x0, y0, x1, y1], case ROIs [r, g, b, seed-to-seed stdev].
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]",
                  json.dumps(record, indent=1))
    (HERE / "metrics.json").write_text(text + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit(__doc__)
    main()
