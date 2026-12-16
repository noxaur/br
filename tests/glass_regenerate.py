"""Blender regeneration shared by the flat glass and finite point-light fixtures."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

from cycles_parity import provenance, require_match  # noqa: E402

EXPORTER = Path(os.environ.get("EXPORTER", Path(__file__).resolve().parents[1] / "tools" / "export_blender.py")).resolve()

SEEDS = (101, 202)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()  # noqa: E731


def blender(*args):
    proc = subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "-noaudio",
                           "--python-exit-code", "1", *args],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if proc.returncode:
        sys.exit(f"blender {' '.join(args)} exited {proc.returncode}:\n{proc.stderr[-1200:]}")
    return proc.stdout + proc.stderr


def export(blend, case, root):
    target = root / f"{case}.br"
    log = blender(str(blend), "--python", str(EXPORTER), "--", str(target))
    warnings = [line.split("export_blender: warning: ", 1)[1] for line in log.splitlines()
                if "export_blender: warning: " in line]
    return dict(candidate_sha256=sha(target), export_warnings=warnings)


def regenerate(scene, root, export_only):
    reference = provenance(root / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                           height=scene.H, depth=scene.DEPTH, inputs=())
    if export_only:
        record = json.loads((root / "metrics.json").read_text())
        require_match(record["reference"], reference)
        assert set(record["cases"]) == set(scene.CASES), "case list changed; regenerate the references"
    else:
        record = dict(reference=reference, seeds=list(SEEDS), spp=1024, cases={})
    record["exporter_sha256"] = sha(EXPORTER)
    with tempfile.TemporaryDirectory(prefix="glass-paths-") as tmp:
        for case in scene.CASES:
            blend = Path(tmp) / f"{case}.blend"
            if export_only:
                blender("--python", str(root / "scene.py"), "--", case, "build", str(blend))
                record["cases"][case].update(export(blend, case, root))
                print(case, "exported", record["cases"][case]["export_warnings"] or "")
                continue
            runs = []
            for i, seed in enumerate(SEEDS):
                out = Path(tmp) / f"{case}-{seed}.json"
                blender("--python", str(root / "scene.py"), "--", case, str(seed), str(out),
                        *([str(blend)] if i == 0 else []))
                runs.append(json.loads(out.read_text()))
            rois = {}
            for name, box in scene.rois(case).items():
                a, b = runs[0]["rois"][name], runs[1]["rois"][name]
                rois[name] = dict(box=list(box), rgb=[round((x + y) / 2, 6) for x, y in zip(a, b)],
                                  spread=round(max(abs(x - y) for x, y in zip(a, b)), 6))
            record["blender"] = runs[0]["blender"]
            record["cases"][case] = dict(rois=rois, frame_max=round(max(r["frame_max"] for r in runs), 6),
                                         bound=round(scene.bound(case), 6), **export(blend, case, root))
            print(case, "Cycles", rois["glass"]["rgb"], "estimate", [round(v, 6) for v in scene.estimate(case)],
                  record["cases"][case]["export_warnings"] or "")
    # Numeric arrays on one line.
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]",
                  json.dumps(record, indent=1))
    (root / "metrics.json").write_text(text + "\n")
