"""Render the frozen Cycles CPU references for the held-out panel set v2. Portable (macOS or Linux), stdlib only.

  BLENDER=/Applications/Blender.app/Contents/MacOS/Blender python3 heldout/panel_v2/refs.py OUT_DIR [--threads N]

Run from the repository root of this commit. Writes OUT_DIR/CASE-{0,1}.pfm (linear RGB, bottom row first) and
OUT_DIR/refs.json (provenance, Blender version, host, per-file SHA-256, per-render seconds), and OUT_DIR/CASE.br
exported from the seed-0 scene with this commit's tools/export_blender.py (any exporter warning aborts). Refuses a non-empty
OUT_DIR and a generator whose SHA differs from seeds.json. Renders 8 cases x 2 seeds at scene.SPP (4096), Cycles
CPU device, clamp off, sequentially.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tests"))
import scene  # noqa: E402
from cycles_parity import provenance, read_pfm  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
BLENDER = os.environ.get("BLENDER", "blender")


def main(argv):
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    out = Path(argv[0]).resolve()
    threads = argv[argv.index("--threads") + 1] if "--threads" in argv else "0"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    seeds = json.loads((HERE / "seeds.json").read_text())
    if sha(HERE / "scene.py") != seeds["generator_sha256"]:
        sys.exit("scene.py differs from the frozen generator")
    ver = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-expr",
                          "import bpy; print('VERSION', bpy.app.version_string)"],
                         capture_output=True, text=True).stdout
    rec = dict(provenance=provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                                     height=scene.H, depth=scene.DEPTH),
               blender=re.search(r"^VERSION (.+)$", ver, re.M).group(1), host=platform.platform(),
               machine=platform.machine(), spp=scene.SPP, cycles_seeds=seeds["cycles_seeds"], device="CPU",
               clamp=0.0, filter="BOX 1px", files={}, seconds={}, exports={},
               exporter_sha256=sha(HERE.parents[1] / "tools" / "export_blender.py"))
    for case in scene.CASES:
        for i, seed in enumerate(seeds["cycles_seeds"]):
            pfm = out / f"{case}-{i}.pfm"
            t = time.time()
            p = subprocess.run([BLENDER, "-b", "--factory-startup", "-noaudio", "-t", threads,
                                "--python-exit-code", "1", "-P", str(HERE / "scene.py"), "--", case, str(seed),
                                str(pfm), *([str(out / f"{case}.blend")] if i == 0 else [])],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if p.returncode:
                sys.exit(f"{case} seed {seed}: {p.stderr[-800:]}")
            read_pfm(pfm, scene.W, scene.H)
            (out / f"{case}-{i}.pfm.exr").unlink(missing_ok=True)
            rec["files"][pfm.name] = sha(pfm)
            rec["seconds"][pfm.name] = round(time.time() - t, 1)
            print(case, i, "ok", rec["seconds"][pfm.name], "s", flush=True)
        blend, target = out / f"{case}.blend", out / f"{case}.br"
        p = subprocess.run([BLENDER, "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", str(blend),
                            "--python", str(HERE.parents[1] / "tools" / "export_blender.py"), "--", str(target)],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        log = p.stdout + p.stderr
        if p.returncode or "export_blender: warning" in log or not target.is_file():
            sys.exit(f"{case}: export failed or warned:\n{log[-800:]}")
        blend.unlink()
        rec["exports"][target.name] = sha(target)
    (out / "refs.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("done", out)


if __name__ == "__main__":
    main(sys.argv[1:])
