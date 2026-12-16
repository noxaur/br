"""Score a renderer on the rooms pack against the frozen Cycles reference: bias and raw error and time per spp.

  python3 rooms_check.py PACK RENDERER [--seed 1520157727] [--seeds 4] [--ladder 16,32,64,128,256,512,1024]
                         [--case NAME ...] [--report OUT.json]

RENDERER is any public br executable (build/br, build/br-cuda, build/br-metal). For every case it renders PACK/CASE.br
at each ladder spp with K seeds (drawn from random.Random(seed), as the repo's parity fixtures do) at the case's
depth and the pack's size. Each render's wall-clock time of the CLI call, process start included, is recorded
as measured. Needs the repo's tests/cycles_parity.py (found in an enclosing tests/ directory, or BR_TESTS).

Before rendering, every file listed in PACK/SHA256SUMS is checked. Per ROI of PACK/metrics.json (masks from the
Cycles reference grey image):
  bias    br's ROI grey mean over the K seeds minus the reference, with z = bias / hypot(br SE, reference SE),
          and the per-channel ratio br / Cycles. Reported at every spp; flagged when |z| > 5 at the largest spp.
  error   rel_rms: mean over seeds of the RMS grey error against the reference over the reference ROI mean;
          rel_rms_ref_corrected subtracts the reference's own per-pixel variance first (as metrics.json does for
          Cycles); rel_p99: 99th percentile of the pooled |error| over the reference ROI mean.
  time    every seed's measured seconds at each spp, and their mean.
Cycles' frozen error and seconds are printed beside br's only at the same spp, as measured; nothing is
interpolated or extrapolated.

Prints one block per case. Exit status 1 when a file check or render fails or any bias is flagged.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("renderer")
ap.add_argument("--seed", type=int, default=1520157727)
ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--ladder", default="16,32,64,128,256,512,1024")
ap.add_argument("--case", action="append")
ap.add_argument("--report")
args = ap.parse_args()

pack = Path(args.pack).resolve()
here = Path(__file__).resolve().parent
tests = os.environ.get("BR_TESTS") or next((str(p / "tests") for p in (here, *here.parents)
                                            if (p / "tests" / "cycles_parity.py").is_file()), None)
if not tests:
    sys.exit("rooms_check: cannot find tests/cycles_parity.py above this file; set BR_TESTS to the repo's tests/")
sys.path.insert(0, tests)
from cycles_parity import Render, read_pfm  # noqa: E402

sums = pack / "SHA256SUMS"
if sums.is_file():
    for line in sums.read_text().splitlines():
        digest, name = line.split(None, 1)
        if hashlib.sha256((pack / name.strip()).read_bytes()).hexdigest() != digest:
            sys.exit(f"rooms_check: {name.strip()} changed since staging")
metrics = json.loads((pack / "metrics.json").read_text())
W, H = metrics["provenance"]["width"], metrics["provenance"]["height"]
ladder = [int(x) for x in args.ladder.split(",")]
rng = random.Random(args.seed)
seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
grey = lambda f: [sum(p) / 3 for p in f]  # noqa: E731


def reference(case):
    frames = [read_pfm(pack / "seeds" / case / f"{s}-{metrics['ref_spp']}.pfm", W, H) for s in metrics["ref_seeds"]]
    g = [grey(f) for f in frames]
    return [sum(x[i] for x in g) / len(g) for i in range(W * H)], frames


failed, report = 0, dict(master_seed=args.seed, seeds=seeds, ladder=ladder, cases={})
with Render(args.renderer) as render:
    for case, frozen in metrics["cases"].items():
        if args.case and case not in args.case:
            continue
        ref, ref_frames = reference(case)
        depth, scene = frozen["depth"], pack / f"{case}.br"
        runs = {}
        try:
            for spp in ladder:
                frames, secs = [], []
                for s in seeds:
                    start = time.perf_counter()
                    frames.append(render.file(scene, W, H, spp, depth, s))
                    secs.append(time.perf_counter() - start)
                runs[spp] = (frames, secs)
        except AssertionError as error:
            failed += 1
            print(f"{case} ERROR {error}", flush=True)
            continue
        out = report["cases"][case] = {}
        print(f"== {case} (depth {depth})", flush=True)
        for name, roi in frozen["rois"].items():
            idx = [i for a, b in roi["ranges"] for i in range(a, b)]
            scale = roi["ref_grey_mean"]
            ref_se = (statistics.stdev(sum(sum(f[i]) / 3 for i in idx) / len(idx) for f in ref_frames)
                      / len(ref_frames) ** .5)
            rows = {}
            for spp, (frames, secs) in runs.items():
                g = [grey(f) for f in frames]
                mse = [sum((x[i] - ref[i]) ** 2 for i in idx) / len(idx) for x in g]
                errs = sorted(abs(x[i] - ref[i]) for x in g for i in idx)
                means = [sum(x[i] for i in idx) / len(idx) for x in g]
                se = statistics.stdev(means) / len(means) ** .5
                bias = statistics.fmean(means) - scale
                comb = math.hypot(se, ref_se)
                ch = [statistics.fmean(sum(f[i][c] for i in idx) / len(idx) for f in frames) for c in range(3)]
                rows[spp] = dict(
                    seconds=secs, seconds_mean=statistics.fmean(secs), bias=bias, bias_se=comb,
                    z=bias / comb if comb > 0 else (0.0 if bias == 0 else math.inf),
                    ratio=[c / m if m else None for c, m in zip(ch, roi["mean"])],
                    rel_rms=statistics.fmean(math.sqrt(m) for m in mse) / scale if scale > 0 else None,
                    rel_rms_ref_corrected=statistics.fmean(math.sqrt(max(0.0, m - roi["ref_pixel_var"])) for m in mse)
                    / scale if scale > 0 else None,
                    rel_p99=errs[min(len(errs) - 1, int(0.99 * len(errs)))] / scale if scale > 0 else None)
            last = rows[max(rows)]
            flagged = abs(last["z"]) > 5
            failed += flagged
            cycles = {int(k): v for k, v in roi.get("ladder", {}).items() if str(k).isdigit() and isinstance(v, dict)}
            out[name] = dict(pixels=len(idx), ladder=rows, bias_flag=flagged)
            print(f"  {name:6s} {len(idx):5d}px  bias@{max(rows)} {last['bias']:+.3e} z={last['z']:+.1f} "
                  f"ratio {[round(r, 4) if r else r for r in last['ratio']]}{'  BIAS' if flagged else ''}", flush=True)
            for spp, r in sorted(rows.items()):
                e = r["rel_rms_ref_corrected"]
                line = f"         {spp:>5} spp  br err {e:.4f}  {r['seconds_mean']:.3f}s" if e is not None else \
                       f"         {spp:>5} spp  br err -  {r['seconds_mean']:.3f}s"
                c = cycles.get(spp)
                if c:
                    ce, cs = c.get("rel_rms_ref_corrected"), c.get("seconds")
                    cs = statistics.fmean(cs) if isinstance(cs, list) and cs else cs
                    line += f"   Cycles err {ce:.4f}" if ce is not None else "   Cycles err -"
                    line += f"  {cs:.3f}s" if isinstance(cs, (int, float)) else ""
                print(line, flush=True)
if args.report:
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
print(f"rooms_check: {failed} problems; br master seed {args.seed}, {args.seeds} seeds, ladder {ladder}")
sys.exit(1 if failed else 0)
