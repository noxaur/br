"""Continuity of rectangle-light reflections on rough steel across pose sweeps, against frozen Cycles CPU references.

  python3 tests/panel_transition.py path/to/renderer [--seed N] [--seeds K] [--spp S] [--case NAME ...]
                                    [--report OUT]

Renders the frozen tests/panel_transition/CASE.br files through the public CLI (pass ./br to use the shared CPU
queue) with K (default 2) fresh seeds derived from one master seed, printed for replay with --seed, and compares
each RGB frame with its independent Cycles reference (CASE.ref.pf and metrics.json from regenerate.py). Only
rendered images are scored: nothing here knows how the renderer samples lights, and the bypass prediction in
scene.py chose the poses but is never used for scoring.

Regions come from the reference, as in tests/panel_parity.py: frame, panel (>= PANEL_CUT of the 99.5th
percentile) and falloff (FALLOFF_CUT up to PANEL_CUT); 8x8 tiles and 4-pixel row and column strips keep only
pixels at or above FALLOFF_CUT. Standard errors of br means pool every pixel and seed of a region, so two seeds
suffice. Properties:

  energy  every channel's ROI mean within REL x reference + ABS + Z x combined standard error
  bias    every tile's mean within TILE_REL x reference + Z_TILE x combined standard error
  rms     per-seed RMS error over the ROI reference mean, averaged over seeds, at most RMS_FACTOR x Cycles' own
  tail    99th percentile of pooled |error| over the ROI reference mean at most TAIL_FACTOR x Cycles' own
  strip   the signed relative residual (br - ref) / ref of adjacent row strips, and of adjacent column strips,
          differs by at most STEP_REL + Z_STEP x combined standard error (a seam inside one frame)
  pose    the signed relative residual of each ROI differs between adjacent poses of a sweep by at most
          POSE_REL + Z_STEP x combined standard error (a seam as the geometry moves)

Noise bounds scale as 1/sqrt(spp) from the frozen count. Silent on pass; otherwise one line per failure, then the
replay seed and the worst failure, exit 1. A missing metrics.json, changed frozen file or bad frame fails.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel_parity as pp  # noqa: E402
from cycles_parity import provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "panel_transition"
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "FloorCam", 64, 48, 2
STRIP, MIN_STRIP = 4, 8
STEP_REL, POSE_REL, Z_STEP = 0.03, 0.03, 6.0
REL, ABS, Z, TILE_REL, Z_TILE = pp.REL, pp.ABS, pp.Z, pp.TILE_REL, pp.Z_TILE
RMS_FACTOR, TAIL_FACTOR = pp.RMS_FACTOR, pp.TAIL_FACTOR


def strips(ref, top, width=WIDTH, height=HEIGHT):
    """[(key, idx)] of STRIP-row bands ('r..') then STRIP-column bands ('c..'), lit pixels only, in order."""
    lit = pp.FALLOFF_CUT * top
    out = []
    for axis, count in (("r", height), ("c", width)):
        for k in range(0, count, STRIP):
            if axis == "r":
                idx = [y * width + x for y in range(k, min(k + STRIP, height)) for x in range(width)]
            else:
                idx = [y * width + x for y in range(height) for x in range(k, min(k + STRIP, width))]
            idx = [i for i in idx if ref[i] >= lit]
            if len(idx) >= MIN_STRIP:
                out.append((f"{axis}{k // STRIP}", idx))
    return out


def pooled(values_by_seed, idx):
    """Mean and standard error over every pixel and seed of idx (values_by_seed: list of per-pixel lists)."""
    xs = [g[i] for g in values_by_seed for i in idx]
    n = len(xs)
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1) / n)


def residual(greys, ref, idx, ref_se):
    """Signed relative residual (br - ref) / ref of a region and its standard error."""
    m, se = pooled(greys, idx)
    r = sum(ref[i] for i in idx) / len(idx)
    return (m - r) / r, math.hypot(se, ref_se) / r


def check_case(case, frozen, metrics, frames, spp):
    ref = pp.read_grey_pfm(HERE / f"{case}.ref.pf", WIDTH, HEIGHT)
    masks, top = pp.rois(ref)
    greys = [pp.grey(f) for f in frames]
    scale = math.sqrt(metrics["noise_spp"] / spp)
    tag = f"{case} [{frozen['sweep']} {frozen['pose']}]"
    failures, report = [], dict(sweep=frozen["sweep"], pose=frozen["pose"], rois={}, tiles={}, strips={})
    for name, idx in masks.items():
        if not idx or name not in frozen["rois"]:
            continue
        want = frozen["rois"][name]
        got = [pooled([[p[c] for p in f] for f in frames], idx) for c in range(3)]
        limits = [REL * abs(v) + ABS + Z * math.hypot(se, rse)
                  for v, (_, se), rse in zip(want["mean"], got, want["se"])]
        rms, tail = pp.noise(greys, ref, idx)
        rms_cap, tail_cap = RMS_FACTOR * want["cycles_rms"] * scale, TAIL_FACTOR * want["cycles_tail"] * scale
        grey_se = math.sqrt(sum(s * s for s in want["se"])) / 3
        res, res_se = residual(greys, ref, idx, grey_se)
        report["rois"][name] = dict(pixels=len(idx), br=[m for m, _ in got], br_se=[s for _, s in got],
                                    cycles=want["mean"], limit=limits, rms=rms, rms_cap=rms_cap, tail=tail,
                                    tail_cap=tail_cap, residual=res, residual_se=res_se)
        energy = max(abs(m - v) / lim for (m, _), v, lim in zip(got, want["mean"], limits))
        if energy > 1:
            failures.append(("energy", energy, f"{tag} {name} energy: br {[round(m, 5) for m, _ in got]}, "
                             f"Cycles {[round(v, 5) for v in want['mean']]}, limit {[round(v, 5) for v in limits]}"))
        if rms > rms_cap:
            failures.append(("rms", rms / rms_cap, f"{tag} {name} rms {rms:.4f} > {rms_cap:.4f}"))
        if tail > tail_cap:
            failures.append(("tail", tail / tail_cap, f"{tag} {name} tail p99 {tail:.4f} > {tail_cap:.4f}"))
    for key, idx in pp.tiles(ref, top, WIDTH, HEIGHT):
        m, se = pooled(greys, idx)
        v = sum(ref[i] for i in idx) / len(idx)
        lim = TILE_REL * v + Z_TILE * math.hypot(se, frozen["tile_se"][key])
        report["tiles"][key] = dict(br=m, br_se=se, cycles=v, limit=lim)
        if abs(m - v) > lim:
            failures.append(("bias", abs(m - v) / lim, f"{tag} tile {key}: br {m:.5f} ± {se:.1e}, Cycles {v:.5f}, "
                                                        f"limit {lim:.5f}"))
    prev = None
    for key, idx in strips(ref, top):
        r, se = residual(greys, ref, idx, frozen["strip_se"][key])
        report["strips"][key] = dict(residual=r, se=se)
        if prev and prev[0][0] == key[0] and int(prev[0][1:]) + 1 == int(key[1:]):
            step, lim = r - prev[1], STEP_REL + Z_STEP * math.hypot(se, prev[2])
            if abs(step) > lim:
                failures.append(("strip", abs(step) / lim, f"{tag} strip {prev[0]}->{key}: residual "
                                 f"{prev[1]:+.4f} -> {r:+.4f}, step {step:+.4f}, limit {lim:.4f}"))
        prev = (key, r, se)
    return failures, report


def check_poses(cases_report):
    """Seams between adjacent poses: per ROI, the change of the signed relative residual."""
    failures = []
    sweeps = {}
    for case, rep in cases_report.items():
        sweeps.setdefault(rep["sweep"], {})[rep["pose"]] = (case, rep)
    for sweep, poses in sweeps.items():
        for k in sorted(poses):
            if k + 1 not in poses:
                continue
            (a, ra), (b, rb) = poses[k], poses[k + 1]
            for name in ("frame", "panel", "falloff"):
                if name not in ra["rois"] or name not in rb["rois"]:
                    continue
                x, y = ra["rois"][name], rb["rois"][name]
                step = y["residual"] - x["residual"]
                lim = POSE_REL + Z_STEP * math.hypot(x["residual_se"], y["residual_se"])
                if abs(step) > lim:
                    failures.append(("pose", abs(step) / lim, f"{sweep} {a}->{b} {name}: residual "
                                     f"{x['residual']:+.4f} -> {y['residual']:+.4f}, step {step:+.4f}, "
                                     f"limit {lim:.4f}"))
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("renderer")
    ap.add_argument("--seed", type=int, help="replay the br seeds printed by an earlier run")
    ap.add_argument("--seeds", type=pp.seed_count, default=2, help="independent br seeds per case, at least 2")
    ap.add_argument("--spp", type=pp.spp_count, help="samples per pixel (default: the frozen Cycles noise count)")
    ap.add_argument("--case", action="append", help="run only this case; repeat for several")
    ap.add_argument("--report", help="write every metric and bound as JSON here")
    args = ap.parse_args()

    metrics_path = HERE / "metrics.json"
    if not metrics_path.is_file():
        sys.exit(f"panel_transition: no frozen references at {metrics_path}; "
                 "run tests/panel_transition/regenerate.py")
    metrics = json.loads(metrics_path.read_text())
    require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH,
                                                   height=HEIGHT, depth=DEPTH, inputs=()))
    cases = {k: v for k, v in metrics["cases"].items() if not args.case or k in args.case}
    unknown = set(args.case or ()) - set(cases)
    if unknown:
        ap.error(f"unknown case {sorted(unknown)}; choose from {sorted(metrics['cases'])}")
    for case, frozen in cases.items():
        for suffix, key in ((".br", "candidate_sha256"), (".ref.pf", "reference_sha256")):
            path = HERE / f"{case}{suffix}"
            if hashlib.sha256(path.read_bytes()).hexdigest() != frozen[key]:
                raise AssertionError(f"{path.name} changed since regeneration")
    spp = args.spp or pp.spp_count(str(metrics["noise_spp"]))

    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    failures, report = [], dict(master_seed=master, seeds=seeds, spp=spp, cases={})
    with pp.QueuedRender(args.renderer) as render:
        for case, frozen in cases.items():
            try:
                frames = [render.file(HERE / f"{case}.br", WIDTH, HEIGHT, spp, DEPTH, s) for s in seeds]
            except AssertionError as error:
                failures.append(("render", math.inf, f"{case}: {error}"))
                continue
            got, report["cases"][case] = check_case(case, frozen, metrics, frames, spp)
            failures += got
    failures += check_poses(report["cases"])
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    for _, _, line in failures:
        print(line)
    if failures:
        counts = {}
        for kind, _, _ in failures:
            counts[kind] = counts.get(kind, 0) + 1
        excess, worst = max(((e, line) for _, e, line in failures), key=lambda f: f[0])
        print(f"panel_transition: {len(failures)} failures "
              f"({', '.join(f'{k} {n}' for k, n in sorted(counts.items()))}); br seed {master} "
              f"({args.seeds} x {spp} spp), replay with --seed {master}; worst ({excess:.3g} x limit): {worst}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
