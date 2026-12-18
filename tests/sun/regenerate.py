"""Rebuild independent Cycles Sun controls and frozen .br scenes (requires Blender).

Usage: python3 tests/sun/regenerate.py [CASE ...]
Without arguments every case is rebuilt. Named cases are rebuilt and merged into metrics.json,
leaving the other frozen controls unchanged.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPORTER = REPO / "tools" / "export_blender.py"
# Built by scene.py: 32x24, 4x4 blocks, Cycles max_bounces 2 for br depth 2, default pixel filter.
CASES = ("no_sun", "irradiance", "double", "blocked", "angle_narrow", "angle_wide")
# Built by cases.py, which records its own resolution, block size and depth.
NEW_CASES = ("penumbra", "camera_disk", "camera_hidden", "horizon", "glossy", "mirror", "indirect",
             "mirror_glass", "mirror_opaque", "mirror_no_sun", "mirror_no_transmission")
SEEDS = (101, 202)
SPP = 2048


def blender(*args):
    proc = subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "-noaudio",
                          "--python-exit-code", "1", *map(str, args)], capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[-2000:])
    return proc.stdout + proc.stderr


def sun_record(case):
    angle = {"angle_narrow": .015, "angle_wide": 1.0}.get(case, .08)
    energy = 6 if case == "double" else 3
    return f"sun -0.4802 -0.1201 0.8688 {angle} {energy} {energy*.62} {energy*.31}"


def regenerate(case, tmp):
    runs, blend = [], Path(tmp) / f"{case}.blend"
    script = HERE / ("cases.py" if case in NEW_CASES else "scene.py")
    for seed in SEEDS:
        metrics = Path(tmp) / f"{case}-{seed}.json"
        blender("--python", script, "--", case, blend, metrics, seed)
        runs.append(json.loads(metrics.read_text()))
    exported = Path(tmp) / f"{case}.br"
    log = blender(blend, "--python", EXPORTER, "--", exported)
    warnings = [x for x in log.splitlines() if "export_blender: warning" in x]
    if warnings:
        raise RuntimeError(f"{case}: exporter warning: {warnings}")
    text = exported.read_text()
    if case in ("no_sun", "mirror_no_sun"):
        if any(line.startswith("sun ") for line in text.splitlines()):
            raise RuntimeError(f"{case}: unexpected exported Sun")
    else:
        # Older exporter builds do not yet write the Sun. The record is from
        # the public contract; geometry and all other data come from the live exporter.
        if case not in NEW_CASES and not any(line.startswith("sun ") for line in text.splitlines()):
            text = text.rstrip() + "\n" + sun_record(case) + "\n"
        if sum(line.startswith("sun ") for line in text.splitlines()) != 1:
            raise RuntimeError(f"{case}: expected exactly one exported Sun")
    (HERE / f"{case}.br").write_text(text)
    blocks = [run["blocks"] for run in runs]
    n = len(blocks[0])
    mean = [[sum(b[i][c] for b in blocks)/len(blocks) for c in range(3)] for i in range(n)]
    spread = [max(abs(blocks[0][i][c]-blocks[1][i][c]) for c in range(3)) for i in range(n)]
    result = {"blocks": mean, "spread": spread}
    if case in NEW_CASES:
        result.update({k: runs[0][k] for k in ("resolution", "block", "depth", "cycles_max_bounces")},
                      spp=SPP, pixel_filter="box 1")
    return result


def main(selected):
    unknown = set(selected) - set(CASES + NEW_CASES)
    if unknown:
        sys.exit(f"unknown case: {', '.join(sorted(unknown))}")
    path = HERE / "metrics.json"
    if selected:
        meta = json.loads(path.read_text())
    else:
        selected = CASES + NEW_CASES
        meta = {"resolution": [32, 24], "blocks": [8, 6], "seeds": list(SEEDS), "spp": SPP,
                "cases": {}, "candidate_sha256": {}}
    with tempfile.TemporaryDirectory(prefix="br-sun-regenerate-") as tmp:
        for case in selected:
            meta["cases"][case] = regenerate(case, tmp)
            meta["candidate_sha256"][case] = hashlib.sha256((HERE/f"{case}.br").read_bytes()).hexdigest()
            print(case, "ok")
    order = [c for c in CASES + NEW_CASES if c in meta["cases"]]
    meta["cases"] = {c: meta["cases"][c] for c in order}
    meta["candidate_sha256"] = {c: meta["candidate_sha256"][c] for c in order}
    path.write_text(json.dumps(meta, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
