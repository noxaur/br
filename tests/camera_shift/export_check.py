"""Live check of the exporter's camera shift against the frozen fixtures. Needs Blender 5.3; no renders.

  python3 tests/camera_shift/export_check.py

For every case in scene.py this builds the .blend in background Blender, exports it with the public
tools/export_blender.py CLI and compares the result with the frozen tests/camera_shift/CASE.br and metrics.json:

  shifted cases  the camera record ends in `shift X Y` within 1e-6 of the frozen shift (from Blender's view frame,
                 confirmed against Cycles' pixels when the references were made)
  zero cases     the camera record has no shift suffix
  every case     no exporter warning (in particular no `camera shift ignored`), camera fields within 1e-6
                 (relative) of the frozen file and every other line identical after adding the factory bounce limits to old fixtures

One line per case. Exit status 0 when every case passes, 1 otherwise. An exporter without shift support fails
every shifted case. That is the expected result before the exporter change.
Environment: BLENDER (default blender), BR_EXPORTER (default tools/export_blender.py), BLENDER_THREADS.
"""
import json
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import regenerate as rg  # noqa: E402
import scene  # noqa: E402

TOL = 1e-6


def check(tmp, case, rec):
    blend = Path(tmp) / f"{case}.blend"
    rg.blender("--python", str(HERE / "scene.py"), "--", case, "0", "0", str(Path(tmp) / "unused.pfm"), str(blend))
    lines, warnings = rg.export(blend, Path(tmp) / f"{case}.br")
    frozen = (HERE / f"{case}.br").read_text().splitlines()
    # These older fixtures predate export of the factory Cycles limits.
    if not any(line.startswith("surface_bounces ") for line in frozen):
        frozen.insert(frozen.index("world 0 0 0") + 1, "surface_bounces 4 4 12")
    i, cam, shift = rg.camera_split(lines)
    fi, fcam, _ = rg.camera_split(frozen)
    problems = [f"warning {w.strip()!r}" for w in warnings]
    want = rec["shift"]
    if any(want):
        if shift is None:
            problems.append(f"no shift written, expected shift {want[0]:.9g} {want[1]:.9g}")
        elif len(shift) != 2 or any(abs(a - b) > TOL for a, b in zip(shift, want)):
            problems.append(f"shift {shift}, expected {want}")
    elif shift is not None:
        problems.append(f"zero shift wrote a suffix: shift {shift}")
    if len(cam) != len(fcam) or any(abs(float(a) - float(b)) > TOL * max(1.0, abs(float(b)))
                                    for a, b in zip(cam[1:], fcam[1:])):
        problems.append(f"camera {' '.join(cam[1:])} differs from frozen {' '.join(fcam[1:])}")
    if lines[:i] + lines[i + 1:] != frozen[:fi] + frozen[fi + 1:]:
        problems.append("non-camera lines differ from the frozen file")
    return problems


def main():
    metrics = json.loads((HERE / "metrics.json").read_text())
    if rg.sha(HERE / "scene.py") != metrics["scene_sha256"]:
        sys.exit("scene.py changed since the fixtures were frozen; run tests/camera_shift/regenerate.py")
    failed = 0
    with tempfile.TemporaryDirectory(prefix="camera-shift-export-") as tmp:
        for case in scene.CASES:
            problems = check(tmp, case, metrics["cases"][case])
            failed += bool(problems)
            print(f"{case}: {'ok' if not problems else 'FAIL ' + '; '.join(problems)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if sys.argv[1:]:
        sys.exit(__doc__)
    main()
