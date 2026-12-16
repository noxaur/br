"""Regenerate tests/shading_parity references and frozen exports. Needs Blender on PATH.

  python3 tests/shading_parity/regenerate.py [--spp 1024] [--seeds 8] [--exporter tools/export_blender.py]
  python3 tests/shading_parity/regenerate.py --frozen-only [--exporter PATH]

References are Cycles CPU renders of the generated .blend files, so they never depend on the exporter or on
br. Each frame uses its own random seed, recorded with the per-seed region means. --frozen-only keeps the
references and rewrites only the NAME.br exports and their sha256.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cycles_parity import read_pfm  # noqa: E402
from shading_parity import CASES, GENERATOR, REFERENCES, ROOT, case_provenance, roi_means  # noqa: E402


def blender(*args):
    proc = subprocess.run(["blender", "-b", *map(str, args)], capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(proc.stderr[-2000:])
    return proc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--exporter", type=Path, default=ROOT / "tools" / "export_blender.py")
    ap.add_argument("--frozen-only", action="store_true")
    args = ap.parse_args()
    doc = json.loads(CASES.read_text())
    refs = json.loads(REFERENCES.read_text()) if args.frozen_only else {}
    version = blender("--version").stdout.splitlines()[0]
    rng = random.SystemRandom()
    with tempfile.TemporaryDirectory(prefix="br-shading-gen-") as tmp:
        blender("--factory-startup", "--python-exit-code", "1", "-P", GENERATOR, "--", "scenes", CASES, tmp)
        cases = refs.get("cases", {})
        for case in doc["cases"]:
            name = case["name"]
            blend = Path(tmp) / f"{name}.blend"
            out = HERE / f"{name}.br"
            blender(blend, "--python-exit-code", "1", "-P", args.exporter, "--", out)
            if not args.frozen_only:
                seeds = [rng.randrange(1, 2 ** 31 - 1) for _ in range(args.seeds)]
                blender(blend, "--python-exit-code", "1", "-P", GENERATOR, "--", "cycles", Path(tmp) / name,
                        args.spp, doc["depth"], *seeds)
                frames = [roi_means(read_pfm(Path(tmp) / f"{name}.{s}.pfm", doc["width"], doc["height"]),
                                    doc["width"], doc["height"], doc["rois"]) for s in seeds]
                cases[name] = dict(provenance=case_provenance(doc), spp=args.spp, seeds=seeds,
                                   rois={roi: [f[roi] for f in frames] for roi in doc["rois"]})
            cases[name]["frozen_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
            print("regenerate:", name, flush=True)
    if not args.frozen_only:
        refs = dict(blender=version, renderer="Cycles CPU, see generate.py", cases=cases)
    REFERENCES.write_text(json.dumps(refs, indent=1) + "\n")


if __name__ == "__main__":
    main()
