"""Rebuild tests/clamp_paths/exports.tar.xz and metrics.json. Needs Blender 5.3+ with Cycles (BLENDER overrides).

  python3 tests/clamp_paths/regenerate.py [--export-only]

Builds every case in scene.py, renders two independent Cycles CPU seeds at scene.SPP and records, per ROI, the
mean of the two per channel and the largest channel difference between them. Each scene is exported with the
public exporter as `-- OUT.br --sample-clamp`; its warnings are recorded, not judged. The exports are frozen in one
deterministic xz tar with each SHA in metrics.json. --export-only keeps the frozen Cycles values (provenance must
match) and only redoes the exports, for example after an exporter change.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import scene  # noqa: E402
from cycles_parity import provenance, require_match  # noqa: E402

from glass_regenerate import EXPORTER, SEEDS, blender  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(case, tmp, export_only):
    blend, target = Path(tmp) / f"{case}.blend", Path(tmp) / f"{case}.br"
    values = None
    if export_only:
        blender("--python", str(HERE / "scene.py"), "--", case, "build", str(blend))
    else:
        runs = []
        for i, seed in enumerate(SEEDS):
            out = Path(tmp) / f"{case}-{seed}.json"
            blender("--python", str(HERE / "scene.py"), "--", case, str(seed), str(out),
                    *([str(blend)] if i == 0 else []))
            runs.append(json.loads(out.read_text()))
        values = {name: [*(round((a + b) / 2, 6) for a, b in zip(*(r["rois"][name] for r in runs))),
                         round(max(abs(a - b) for a, b in zip(*(r["rois"][name] for r in runs))), 6)]
                  for name in runs[0]["rois"]}
    log = blender(str(blend), "--python", str(EXPORTER), "--", str(target), "--sample-clamp")
    warnings = [line.split("export_blender: warning: ", 1)[1] for line in log.splitlines()
                if "export_blender: warning: " in line]
    print(case, "ok", flush=True)
    return case, target.read_bytes(), warnings, values


def main(export_only):
    reference = provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                           height=scene.H, depth=scene.DEPTH, inputs=())
    version = re.search(r"^VERSION (.+)$", blender("--python-expr", "import bpy; print('VERSION', "
                                                   "bpy.app.version_string)"), re.M).group(1)
    if export_only:
        record = json.loads((HERE / "metrics.json").read_text())
        require_match(record["reference"], reference)
        assert set(record["cases"]) == set(scene.CASES), "case list changed; regenerate the references"
    else:
        record = dict(reference=reference, blender=version, seeds=list(SEEDS), spp=scene.SPP, cases={})
    record["exporter_sha256"] = sha(EXPORTER.read_bytes())
    exports = {}
    with tempfile.TemporaryDirectory(prefix="clamp-paths-") as tmp, ThreadPoolExecutor(4) as pool:
        for case, data, warnings, values in pool.map(lambda c: build(c, tmp, export_only), scene.CASES):
            exports[case] = data
            entry = record["cases"].setdefault(case, {})
            entry.update(candidate_sha256=sha(data), export_warnings=warnings, boxes=scene.rois(case),
                         clamp=list(scene.CASES[case]["clamp"]), roulette=scene.CASES[case]["roulette"],
                         mis=scene.CASES[case]["mis"])
            if values is not None:
                entry["rois"] = values
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", format=tarfile.USTAR_FORMAT, preset=9) as archive:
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
    if sys.argv[1:] not in ([], ["--export-only"]):
        sys.exit(__doc__)
    main(sys.argv[1:] == ["--export-only"])
