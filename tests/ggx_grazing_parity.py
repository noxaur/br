"""Principled GGX shading parity on a floor under a finite area light, against frozen Cycles ROI metrics.

  python3 tests/ggx_grazing_parity.py path/to/renderer [--seed N] [--seeds K] [--spp S]

Renders the frozen tests/ggx_grazing_parity/CASE.br files through the public CLI with K fresh random seeds,
derived from one master seed that a failing run prints for replay with --seed. Failing-family cases are plain GGX
(Distribution GGX) Principled floors seen at grazing N.V 0.2-0.5 with the light 70 degrees off the mirror
direction, so the diffuse lobe dominates. A held-out case (tinted, Metallic 0.37, roughness 0.25, N.V 0.3) was
not used to set limits. Controls: Multiscatter GGX in the same geometry, plain GGX at N.V 0.9, a black-base
plain GGX highlight at N.V 0.5 (specular only), a Diffuse BSDF floor, a rough (0.5) plain GGX pure-metal floor
at N.V 0.2, and black-base twins of the failing cases. Each channel of each ROI's mean over seeds must lie within
REL x |reference| + ABS + Z x the combined standard error of the br and Cycles means. Silent on parity; one line
per failing ROI otherwise, then the white-minus-black diffuse ratio of each pair and the replay seed, exit
status 1. tests/ggx_grazing_parity/regenerate.py rebuilds the files with Blender.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "ggx_grazing_parity"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "FloorCam", 64, 48, 2
REL, ABS, Z = 0.02, 1e-5, 5.0


def mean_se(values):
    n = len(values)
    mean = sum(values) / n
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def seed_count(text):
    n = int(text)
    if n < 2:
        raise argparse.ArgumentTypeError(f"need at least 2 seeds for standard errors, got {n}")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("renderer")
    ap.add_argument("--seed", type=int, help="replay the br seeds printed by an earlier run")
    ap.add_argument("--seeds", type=seed_count, default=4, help="independent br seeds per case, at least 2")
    ap.add_argument("--spp", type=int, default=512)
    args = ap.parse_args()

    metrics_path = HERE / "metrics.json"
    assert metrics_path.is_file(), "no frozen metrics; run tests/ggx_grazing_parity/regenerate.py"
    metrics = json.loads(metrics_path.read_text())
    require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH,
                                                   height=HEIGHT, depth=DEPTH, inputs=()))
    for case, frozen in metrics["cases"].items():
        scene = HERE / f"{case}.br"
        if hashlib.sha256(scene.read_bytes()).hexdigest() != frozen["candidate_sha256"]:
            raise AssertionError(f"{scene.name} changed since regeneration")
    nref = len(metrics["seeds"])

    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    w, h, failures, got_all = WIDTH, HEIGHT, [], {}
    with Render(args.renderer) as render:
        for case, frozen in metrics["cases"].items():
            try:
                frames = [render.file(HERE / f"{case}.br", w, h, args.spp, DEPTH, s) for s in seeds]
            except AssertionError as error:
                failures.append(f"{case}: {error}")
                continue
            for name, entry in frozen["rois"].items():
                x0, y0, x1, y1 = metrics["rois"][name]
                per_seed = [[sum(p[(h - 1 - y) * w + x][c] for y in range(y0, y1) for x in range(x0, x1))
                             / ((x1 - x0) * (y1 - y0)) for c in range(3)] for p in frames]
                got = [mean_se([s[c] for s in per_seed]) for c in range(3)]
                got_all[case, name] = sum(m for m, _ in got)
                *want, spread = entry
                limits = [REL * abs(v) + ABS + Z * math.hypot(se, spread / math.sqrt(nref))
                          for v, (_, se) in zip(want, got)]
                if any(abs(m - v) > lim for (m, _), v, lim in zip(got, want, limits)):
                    ratio = got_all[case, name] / sum(want) if sum(want) else math.inf
                    failures.append(f"{case} [{frozen['role']}] {name}: br {[round(m, 5) for m, _ in got]} "
                                    f"± {max(se for _, se in got):.1e}, Cycles {[round(v, 5) for v in want]}, "
                                    f"limit {[round(v, 5) for v in limits]}, ratio {ratio:.3f}")
    for line in failures:
        print(line)
    if failures:
        for case, frozen in metrics["cases"].items():
            twin = frozen.get("pair")
            if not twin or twin not in metrics["cases"]:
                continue
            for name, entry in frozen["rois"].items():
                if (case, name) in got_all and (twin, name) in got_all:
                    ref = sum(entry[:3]) - sum(metrics["cases"][twin]["rois"][name][:3])
                    print(f"{case} {name}: diffuse (white - black) ratio "
                          f"{(got_all[case, name] - got_all[twin, name]) / ref:.3f}")
        print(f"ggx_grazing_parity: {len(failures)} failing ROIs; br seed {master} ({args.seeds} x {args.spp} spp), "
              f"replay with --seed {master}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
