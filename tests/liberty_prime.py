"""Local-only image comparisons for the two Liberty Prime scenes. See docs/liberty-prime.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from cycles_parity import read_pfm

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).with_name("liberty_prime_cycles.py").resolve()
EXPORT = ROOT / "tools/export_blender.py"
SCENES = ("Stillwater", "Ascendant")


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
        return sha.hexdigest()


def run(log, cmd):
    with log.open("x") as f:
        print(json.dumps(list(map(str, cmd))), file=f, flush=True)
        rc = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL).returncode
    if rc:
        raise RuntimeError(f"command exited {rc}, see {log}")


def pixels(path, meta):
    w, h = meta["width"], meta["height"]
    return np.asarray(read_pfm(path, w, h), dtype=np.float64).reshape(h, w, 3)[::-1]


def score(ref, image):
    d = image - ref
    mse = np.mean(d*d, axis=2)
    if not np.any(ref > 0):
        raise ValueError("empty reference")
    tile = 32
    h, w = mse.shape
    regions = []
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            a = mse[y:y+tile, x:x+tile]
            regions.append(dict(x=x, y=y, width=a.shape[1], height=a.shape[0],
                                rmse=float(np.sqrt(a.mean()))))
    return dict(relative_l2=float(np.linalg.norm(d) / np.linalg.norm(ref)),
                rmse=float(np.sqrt(mse.mean())), mae=float(np.abs(d).mean()),
                signed_mean=float(d.mean()), pixel_p99=float(np.percentile(np.sqrt(mse), 99)),
                worst_tile=max(regions, key=lambda r: r["rmse"]), tiles=regions)


def preview(path, rgb):
    # Same fixed display mapping for references, candidates and absolute errors.
    x = np.maximum(rgb, 0)
    x = x / (1 + x)
    srgb = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
    Image.fromarray(np.rint(255*srgb).astype("uint8")).save(path)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def compare_scene(args, name, source, old):
    dest = args.work / name
    dest.mkdir()
    print(f"{name}: preparing reference", flush=True)
    blender = [args.blender, "-b", "-Y", source, "--python-exit-code", "1", "-P"]
    scene_hash = digest(source)
    if old is None:
        run(dest / "cycles.log", [*blender, REFERENCE, "--", dest, args.edge, args.ref_spp,
                                  4101, args.depth, "--cycles-device", args.cycles_device])
    else:
        if scene_hash != old["source_sha256"]:
            raise ValueError(f"{name}: source differs from the baseline")
        for file, key in [("cycles.pfm", "reference_sha256"), ("reference.json", "metadata_sha256"),
                          ("br.pfm", "candidate_sha256")]:
            src = args.baseline / name / file
            if digest(src) != old[key]:
                raise ValueError(f"{name}: changed baseline file {src}")
            if file != "br.pfm":
                shutil.copyfile(src, dest / file)
    meta = json.loads((dest / "reference.json").read_text())
    ref = pixels(dest / "cycles.pfm", meta)
    print(f"{name}: exporting frame {meta['frame']} from {meta['camera']}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        scene = Path(tmp) / "scene.br"
        run(dest / "export.log", [*blender, EXPORT, "--", scene])
        if digest(source) != scene_hash:
            raise ValueError(f"{name}: input changed during export")
        scene_digest = digest(scene)
        print(f"{name}: rendering {meta['width']} x {meta['height']}", flush=True)
        run(dest / "br.log", [args.br, scene, dest / "br.pfm", meta["width"], meta["height"],
                              args.spp, args.depth, 5209])
    image = pixels(dest / "br.pfm", meta)
    preview(dest / "cycles.png", ref)
    preview(dest / "br.png", image)
    preview(dest / "absolute-error.png", np.abs(image-ref))
    metrics = score(ref, image)
    warnings = [line for line in (dest / "export.log").read_text(errors="replace").splitlines()
                if "export_blender: warning:" in line]
    result = dict(source_sha256=scene_hash, exported_sha256=scene_digest, reference=meta,
                  reference_sha256=digest(dest / "cycles.pfm"), metadata_sha256=digest(dest / "reference.json"),
                  candidate_sha256=digest(dest / "br.pfm"), metrics=metrics, warnings=warnings)
    if old is not None:
        previous = score(ref, pixels(args.baseline / name / "br.pfm", meta))
        result["delta"] = {k: metrics[k]-previous[k] for k in
                           ("relative_l2", "rmse", "mae", "signed_mean", "pixel_p99")}
        result["delta"]["worst_tile_rmse"] = metrics["worst_tile"]["rmse"]-previous["worst_tile"]["rmse"]
    tile = metrics["worst_tile"]
    print(f"{name}: relative L2 {metrics['relative_l2']:.6g}, MAE {metrics['mae']:.6g}, "
          f"worst tile ({tile['x']},{tile['y']}) RMSE {tile['rmse']:.6g}, {len(warnings)} warnings",
          flush=True)
    if old is not None:
        print(f"{name}: relative L2 change {result['delta']['relative_l2']:+.6g}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes-dir", type=Path, required=True)
    ap.add_argument("--work", required=True, type=Path, help="new private output directory")
    ap.add_argument("--br", type=Path, default=ROOT / "build/br-metal")
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--cycles-device", choices=("CPU", "METAL", "CUDA"), default="CPU")
    ap.add_argument("--baseline", type=Path, help="previous complete run, reuse its Cycles references")
    ap.add_argument("--max-regression", type=float, help="fail on a larger absolute increase in relative L2")
    ap.add_argument("--edge", type=int, default=240)
    ap.add_argument("--ref-spp", type=int, default=64)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--depth", type=int, default=6)
    a = ap.parse_args()
    if min(a.edge, a.ref_spp, a.spp, a.depth) <= 0:
        ap.error("edge, spp and depth must be positive")
    if a.max_regression is not None and (a.baseline is None or not np.isfinite(a.max_regression)
                                         or a.max_regression < 0):
        ap.error("--max-regression requires --baseline and a finite nonnegative tolerance")
    a.work = a.work.resolve()
    if ROOT in a.work.parents and ROOT / "build" not in a.work.parents:
        ap.error("private outputs must be outside the checkout or under ignored build/")
    a.br = a.br.resolve(strict=True)
    inputs = {n: (a.scenes_dir / f"{n} - Liberty Prime.blend").resolve(strict=True) for n in SCENES}
    settings = dict(schema=1, edge=a.edge, depth=a.depth, spp=a.spp, ref_spp=a.ref_spp,
                    seed=5209, ref_seed=4101, reference_script=digest(REFERENCE))
    report = dict(settings=settings, executable=digest(a.br), exporter=digest(EXPORT), scenes={})
    previous = None
    if a.baseline:
        previous = json.loads((a.baseline / "report.json").read_text())
        if previous["settings"] != settings or set(previous["scenes"]) != set(SCENES):
            ap.error("baseline settings or scene set mismatch")
        report["baseline_sha256"] = digest(a.baseline / "report.json")
        report["cycles_device"] = previous["cycles_device"]
    else:
        report["cycles_device"] = a.cycles_device
    os.umask(0o077)
    a.work.mkdir(parents=True, exist_ok=False)
    for name, source in inputs.items():
        old = previous["scenes"][name] if previous else None
        report["scenes"][name] = compare_scene(a, name, source, old)
    if digest(a.br) != report["executable"] or digest(EXPORT) != report["exporter"]:
        raise ValueError("renderer or exporter changed during run")
    save(a.work / "report.json", report)
    print(a.work / "report.json")
    if a.max_regression is not None:
        failed = [n for n, r in report["scenes"].items() if r["delta"]["relative_l2"] > a.max_regression]
        if failed:
            raise SystemExit("relative L2 regression: " + ", ".join(failed))


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"liberty_prime: {exc}")
