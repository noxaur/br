"""Principled shading parity against independent Cycles references. Run python3 tests/shading_parity.py build/br.

Scenes in tests/shading_parity/cases.json are one plane, one rectangle light and a camera. They vary view angle,
roughness, base colour, light distance and Metallic, including 0 and 0.001. For every case the CLI renders the
frozen export (tests/shading_parity/NAME.br) with fresh random seeds. When Blender is on PATH it also builds the
scene and exports it with tools/export_blender.py, then renders that. Each result is scored per region and RGB
channel against Cycles scene-linear radiance recorded in references.json. Metallic 0 and 0.001 pairs must also
keep Cycles' ratio. Only rendered radiance is compared, never the exported text. Silent on success.
Regenerate fixtures with tests/shading_parity/regenerate.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

from cycles_parity import Render, provenance, require_match

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "tests" / "shading_parity"
CASES, REFERENCES, GENERATOR = HERE / "cases.json", HERE / "references.json", HERE / "generate.py"
REL = 0.01  # relative radiance tolerance beyond noise
Z = 5.0     # noise allowance in combined standard errors
ABS = 1e-4  # radiance floor for near-black regions


def case_provenance(doc):
    """Provenance of the authored generator and cases, matched against each reference before scoring."""
    return provenance(GENERATOR, inputs=(CASES,), frame=doc["frame"], camera=doc["camera"], width=doc["width"],
                      height=doc["height"], depth=doc["depth"])


def roi_means(pixels, width, height, rois):
    """Mean RGB of each normalized [x0, x1, y0, y1] region. Rows run bottom to top."""
    out = {}
    for name, (x0, x1, y0, y1) in rois.items():
        xs = range(round(x0 * width), round(x1 * width))
        ys = range(round(y0 * height), round(y1 * height))
        acc = [0.0, 0.0, 0.0]
        for y in ys:
            for x in xs:
                for c, v in enumerate(pixels[y * width + x]):
                    acc[c] += v
        out[name] = [a / (len(xs) * len(ys)) for a in acc]
    return out


def summary(samples):
    """Mean and standard error over independent seeds."""
    n = len(samples)
    mean = sum(samples) / n
    return mean, math.sqrt(sum((s - mean) ** 2 for s in samples) / (n - 1) / n)


def stats(per_seed):
    """{roi: [[r, g, b] per seed]} -> {roi: [(mean, se) per channel]}."""
    return {roi: [summary([s[c] for s in seeds]) for c in range(3)] for roi, seeds in per_seed.items()}


def score(label, got, want, failures):
    for roi, channels in want.items():
        for c, ((mc, sc), (mb, sb)) in enumerate(zip(channels, got[roi])):
            allowed = max(REL * mc, Z * math.hypot(sc, sb), ABS)
            if abs(mb - mc) > allowed:
                failures.append(f"{label} {roi} {'RGB'[c]}: br {mb:.5f} ± {sb:.5f}, Cycles {mc:.5f} ± {sc:.5f} "
                                f"(ratio {mb / mc if mc else math.inf:.4f}, allowed ±{allowed:.5f})")


def continuity(label, got, want, pairs, failures):
    """br's Metallic 0 / 0.001 radiance ratio must match Cycles' in every region and channel."""
    for zero, small in pairs:
        for roi in want[zero]:
            for c in range(3):
                (cz, scz), (cs, scs) = want[zero][roi][c], want[small][roi][c]
                (bz, sbz), (bs, sbs) = got[zero][roi][c], got[small][roi][c]
                if cs <= ABS or bs <= ABS:
                    if cz > ABS and bz <= ABS:
                        failures.append(f"{label} {zero}/{small} {roi} {'RGB'[c]}: br is black, Cycles {cz:.5f}")
                    continue
                rc, rb = cz / cs, bz / bs
                se = math.hypot(rc * math.hypot(scz / max(cz, ABS), scs / cs), rb * math.hypot(sbz / max(bz, ABS), sbs / bs))
                if abs(rb - rc) > max(REL * rc, Z * se):
                    failures.append(f"{label} {zero}/{small} {roi} {'RGB'[c]}: br ratio {rb:.4f}, Cycles {rc:.4f}")


def render_all(render, scenes, doc, spp, seeds):
    w, h = doc["width"], doc["height"]
    return {name: stats({roi: [roi_means(render.file(path, w, h, spp, doc["depth"], s), w, h, doc["rois"])[roi]
                               for s in seeds] for roi in doc["rois"]})
            for name, path in scenes.items()}


def live_exports(doc, tmp):
    """Build every case in Blender and export it with the public exporter. Returns {name: path}."""
    run = dict(capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    proc = subprocess.run(["blender", "-b", "--factory-startup", "--python-exit-code", "1", "-P", GENERATOR, "--",
                           "scenes", CASES, tmp], **run)
    if proc.returncode:
        raise AssertionError(f"scene generation failed: {proc.stderr.strip()[-400:]}")

    def export(name):
        out = Path(tmp) / f"{name}.br"
        p = subprocess.run(["blender", "-b", Path(tmp) / f"{name}.blend", "--python-exit-code", "1", "-P",
                            ROOT / "tools" / "export_blender.py", "--", out], **run)
        if p.returncode:
            raise AssertionError(f"export of {name} failed: {p.stderr.strip()[-400:]}")
        return name, out
    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(export, [c["name"] for c in doc["cases"]]))


def seed_count(text):
    """Standard errors need at least two independent seeds."""
    n = int(text)
    if n < 2:
        raise argparse.ArgumentTypeError(f"need at least 2 seeds for standard errors, got {n}")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("renderer")
    ap.add_argument("--seed", type=int, help="replay the br seeds printed by an earlier run")
    ap.add_argument("--seeds", type=seed_count, default=4, help="independent br seeds per case, at least 2")
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--live", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--verbose", action="store_true", help="print br/Cycles ratios for every case and region")
    args = ap.parse_args()
    doc = json.loads(CASES.read_text())
    refs = json.loads(REFERENCES.read_text())
    candidate = case_provenance(doc)
    want, frozen = {}, {}
    for case in doc["cases"]:
        name = case["name"]
        ref = refs["cases"][name]
        require_match(ref["provenance"], candidate)
        path = HERE / f"{name}.br"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != ref["frozen_sha256"]:
            raise AssertionError(f"{path.name} differs from its recorded export; rerun regenerate.py --frozen-only")
        want[name], frozen[name] = stats(ref["rois"]), path

    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    failures = []
    live = args.live == "on" or (args.live == "auto" and shutil.which("blender"))
    with Render(args.renderer) as render, tempfile.TemporaryDirectory(prefix="br-shading-") as tmp:
        runs = [("frozen", frozen)]
        if live:
            runs.append(("live", live_exports(doc, tmp)))
        elif args.verbose:
            print("shading_parity: skipping the live export check (Blender not found or --live off)")
        for label, scenes in runs:
            got = render_all(render, scenes, doc, args.spp, seeds)
            for name in got:
                score(f"{label} {name}", got[name], want[name], failures)
                if args.verbose:
                    print(f"{label:6} {name:22}", " ".join(
                        f"{roi} " + "/".join(f"{b[0] / w[0]:.3f}" if w[0] > ABS else "-" for b, w in zip(got[name][roi], want[name][roi]))
                        for roi in doc["rois"]))
            continuity(label, got, want, doc["continuity"], failures)
    for f in failures:
        print("FAIL " + f)
    if failures or args.verbose:
        total = sum(len(scenes) for _, scenes in runs)
        print(f"shading_parity: {len(failures)} failing checks across {total} renders of {len(doc['cases'])} cases; "
              f"br seed {master} ({args.seeds} x {args.spp} spp), replay with --seed {master}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
