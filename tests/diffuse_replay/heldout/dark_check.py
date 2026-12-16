"""Scratch, not for the repo: score br on the dark and shadow masks of the held-out diffuse panel pack.

  python3 dark_check.py PACK RENDERER [--seed 1520157727] [--seeds 6] [--spp 64] [--case NAME ...] [--report OUT]

Run after (or beside) the unchanged panel_parity.py on the same pack, with the same master seed: br's seeds are
derived exactly as panel_parity.py derives them (random.Random(master), K draws below 2^31 - 1). Masks and Cycles
statistics come from PACK/tests/panel_parity/dark.json (see dark.py). Per mask, using panel_parity.py's constants:

  energy  every channel's mask mean over seeds within REL x |Cycles| + ABS + Z x hypot(br SE, Cycles SE)
  rms     mean over seeds of br's absolute grey RMS error against the reference <= RMS_FACTOR x Cycles' own
  tail    99th percentile of br's pooled absolute grey error <= TAIL_FACTOR x Cycles' own

Noise caps scale as sqrt(noise_spp / spp). One line per mask, then a count. Exit status 1 when any check fails or a
render fails.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys

ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("renderer")
ap.add_argument("--seed", type=int, default=1520157727)
ap.add_argument("--seeds", type=int, default=6)
ap.add_argument("--spp", type=int)
ap.add_argument("--case", action="append")
ap.add_argument("--report")
args = ap.parse_args()

pack = Path(args.pack).resolve()
sys.path.insert(0, str(pack / "tests"))
import panel_parity as pp  # noqa: E402

here = pack / "tests" / "panel_parity"
dark = json.loads((here / "dark.json").read_text())
spp = args.spp or dark["noise_spp"]
scale = math.sqrt(dark["noise_spp"] / spp)
rng = random.Random(args.seed)
seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
failed, report = 0, dict(master_seed=args.seed, seeds=seeds, spp=spp, cases={})
with pp.QueuedRender(args.renderer) as render:
    for case, entry in dark["cases"].items():
        if args.case and case not in args.case:
            continue
        try:
            frames = [render.file(here / f"{case}.br", pp.WIDTH, pp.HEIGHT, spp, pp.DEPTH, s) for s in seeds]
        except AssertionError as error:
            failed += 1
            print(f"{case} ERROR {error}")
            continue
        ref = pp.read_grey_pfm(here / f"{case}.ref.pf", pp.WIDTH, pp.HEIGHT)
        greys = [pp.grey(f) for f in frames]
        report["cases"][case] = {}
        for name, m in entry["masks"].items():
            idx = [i for a, b in m["ranges"] for i in range(a, b)]
            per_seed = [pp.roi_means(f, idx) for f in frames]
            got = [pp.mean_se([s[c] for s in per_seed]) for c in range(3)]
            limits = [pp.REL * abs(v) + pp.ABS + pp.Z * math.hypot(se, cse)
                      for v, (_, se), cse in zip(m["mean"], got, m["se"])]
            energy = max(abs(g - v) / lim for (g, _), v, lim in zip(got, m["mean"], limits))
            rms = sum(math.sqrt(sum((g[i] - ref[i]) ** 2 for i in idx) / len(idx)) for g in greys) / len(greys)
            errs = sorted(abs(g[i] - ref[i]) for g in greys for i in idx)
            p99 = errs[min(len(errs) - 1, int(0.99 * len(errs)))]
            rms_cap = pp.RMS_FACTOR * m["cycles_abs_rms"] * scale
            tail_cap = pp.TAIL_FACTOR * m["cycles_abs_p99"] * scale
            ok = energy <= 1 and rms <= rms_cap and p99 <= tail_cap
            failed += not ok
            report["cases"][case][name] = dict(pixels=len(idx), br=[g for g, _ in got], br_se=[s for _, s in got],
                                               cycles=m["mean"], limit=limits, energy=energy, abs_rms=rms,
                                               rms_cap=rms_cap, abs_p99=p99, tail_cap=tail_cap)
            print(f"{case} {name} {'ok' if ok else 'FAIL'} pixels {len(idx)} br {[round(g, 6) for g, _ in got]} "
                  f"Cycles {[round(v, 6) for v in m['mean']]} energy {energy:.2f} x limit, rms {rms:.5f} "
                  f"(cap {rms_cap:.5f}), p99 {p99:.5f} (cap {tail_cap:.5f})", flush=True)
if args.report:
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
print(f"dark_check: {failed} failing masks; br master seed {args.seed}, {args.seeds} x {spp} spp")
sys.exit(1 if failed else 0)
