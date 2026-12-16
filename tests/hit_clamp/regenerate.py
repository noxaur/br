"""Rebuild the hit_clamp Cycles references and CLI fixtures (needs Blender 5.3).

  python3 tests/hit_clamp/regenerate.py [--export]

Renders every case of scene.py with CPU Cycles at two seeds and exports it with tools/export_blender.py
--sample-clamp ($EXPORTER overrides). --export only re-exports, keeping matching references.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
import scene  # noqa: E402
from cycles_parity import provenance, require_match  # noqa: E402
from glass_regenerate import EXPORTER, SEEDS, blender, sha  # noqa: E402


def export(blend, case):
    target = ROOT / f"{case}.br"
    log = blender(str(blend), "--python", str(EXPORTER), "--", str(target), "--sample-clamp")
    warnings = [line.split("export_blender: warning: ", 1)[1] for line in log.splitlines()
                if "export_blender: warning: " in line]
    return dict(candidate_sha256=sha(target), export_warnings=warnings)


def reference(case, tmp):
    blend, runs = Path(tmp) / f"{case}.blend", []
    for i, seed in enumerate(SEEDS):
        out = Path(tmp) / f"{case}-{seed}.json"
        blender("--python", str(ROOT / "scene.py"), "--", case, str(seed), str(out), *([str(blend)] if i == 0 else []))
        runs.append(json.loads(out.read_text()))
    assert runs[0]["blender"].startswith("5.3"), runs[0]["blender"]
    rois = {}
    for name, box in scene.rois(case).items():
        a, b = (r["rois"][name] for r in runs)
        rois[name] = dict(box=list(box), rgb=[round((x + y) / 2, 6) for x, y in zip(a, b)],
                          spread=round(max(abs(x - y) for x, y in zip(a, b))
                                       + max(r["pixel_spread"][name] for r in runs), 6))
    return blend, runs[0]["blender"], rois


def main(export_only):
    ref = provenance(ROOT / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W, height=scene.H,
                     depth=scene.DEPTH, inputs=(ROOT.parent / "scene_parity" / "scene.py",))
    if export_only:
        record = json.loads((ROOT / "metrics.json").read_text())
        require_match(record["reference"], ref)
        assert set(record["cases"]) == set(scene.CASES), "case list changed; regenerate the references"
    else:
        record = dict(reference=ref, seeds=list(SEEDS), spp=scene.SPP, cases={})
    record["exporter_sha256"] = sha(EXPORTER)
    with tempfile.TemporaryDirectory(prefix="hit-clamp-") as tmp:
        def one(case):
            _, _, cap_d, cap_i = scene.CASES[case]
            if export_only:
                blend = Path(tmp) / f"{case}.blend"
                blender("--python", str(ROOT / "scene.py"), "--", case, "build", str(blend))
                return case, None, dict(record["cases"][case], **export(blend, case))
            blend, version, rois = reference(case, tmp)
            return case, version, dict(clamp=[cap_d, cap_i], rois=rois, **export(blend, case))
        with ThreadPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:
            for case, version, entry in pool.map(one, scene.CASES):
                record["blender"] = version or record["blender"]
                record["cases"][case] = entry
                print(case, "exported", entry["export_warnings"] or "", flush=True)
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]",
                  json.dumps(record, indent=1))
    (ROOT / "metrics.json").write_text(text + "\n")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--export"]):
        sys.exit(__doc__)
    main(sys.argv[1:] == ["--export"])
