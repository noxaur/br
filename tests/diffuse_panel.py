"""Diffuse floors under a rectangle light against frozen Cycles CPU references, through the public CLI.

  python3 tests/diffuse_panel.py path/to/renderer [--seed N] [--seeds K] [--spp S] [--case NAME ...] [--report OUT]

Renders the frozen tests/diffuse_panel/CASE.br files with K seeds derived from one master seed (default
1520157727, so runs are reproducible; any --seed replays another set) and compares each case with its frozen
Cycles reference: the channel mean of every pixel (CASE.ref.pf), per-channel ROI means and tile statistics
(metrics.json) and dark and shadow masks (dark.json). Nothing is compared with a fixed-sample image.

Ten cases: a white Diffuse floor (0.8) seen at N.V 0.2 under a 100 W rectangle that the camera does not see.
diffuse_panel is the anchor; near, far, tilt_p30, tilt_m30, small, wide and tall vary distance, tilt, size and
aspect; occluded and far_occluded add a black half plate, with diffuse_panel and far as their unblocked controls.

ROIs come from the reference: frame (every pixel), panel (at least PANEL_CUT of the reference's 99.5th
percentile) and falloff (FALLOFF_CUT up to the panel cut). Masks: dark (reference below FALLOFF_CUT of that
percentile) and, for occluded cases, shadow (lit in the control at FALLOFF_CUT or more, below half the control in
the occluded reference). Properties:

  energy  every channel's ROI or mask mean over seeds is within REL x reference + ABS + Z x combined standard error
  bias    every 8x8 tile above FALLOFF_CUT has a channel-mean over seeds within TILE_REL x reference + Z_TILE x
          combined standard error
  rms     ROIs: the per-seed RMS pixel error over the reference ROI mean, averaged over seeds, is at most
          RMS_FACTOR x Cycles' own at the same sample count; masks: the same with absolute grey errors
  tail    ROIs: the 99th percentile of pooled |error| over the reference ROI mean is at most TAIL_FACTOR x Cycles'
          own; masks: the same with absolute grey errors

Noise bounds scale as 1/sqrt(spp) when --spp differs from the frozen count. Silent on pass; otherwise one line per
failing property, then the replay seed, the counts per property and the worst failure, exit status 1. A missing or
changed frozen file, an invalid --spp, or a frame that is missing, malformed or non-finite fails. --report writes
every metric and bound as JSON, with br's informational across-seed spread per ROI.
tests/diffuse_panel/regenerate.py rebuilds the frozen files with Blender.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, read_pfm, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "diffuse_panel"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "FloorCam", 96, 64, 2
PANEL_CUT, FALLOFF_CUT, TILE = 0.25, 0.01, 8
REL, ABS, Z = 0.02, 1e-4, 5.0
TILE_REL, Z_TILE = 0.05, 8.0
RMS_FACTOR, TAIL_FACTOR = 3.0, 4.0
TIMEOUT = 1800  # seconds per frame, queue wait included
MAX_SPP = 1000000  # the CLI's accepted samples per pixel are 1 to 1000000


def mean_se(values):
    n = len(values)
    mean = sum(values) / n
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def grey(frame):
    return [sum(p) / 3.0 for p in frame]


def read_grey_pfm(path, width, height):
    """Single-channel little-endian PFM (Pf), bottom row first."""
    data = Path(path).read_bytes()
    header = f"Pf\n{width} {height}\n-1\n".encode()
    if not data.startswith(header) or len(data) != len(header) + 4 * width * height:
        raise AssertionError(f"{path}: expected {width}x{height} little-endian Pf")
    import struct
    return list(struct.unpack(f"<{width * height}f", data[len(header):]))


def write_grey_pfm(path, values, width, height):
    import struct
    Path(path).write_bytes(f"Pf\n{width} {height}\n-1\n".encode() + struct.pack(f"<{width * height}f", *values))


def rois(ref):
    """Pixel indices of each ROI, from the reference channel-mean image."""
    top = sorted(ref)[min(len(ref) - 1, int(0.995 * len(ref)))]
    panel = [i for i, v in enumerate(ref) if v >= PANEL_CUT * top]
    falloff = [i for i, v in enumerate(ref) if FALLOFF_CUT * top <= v < PANEL_CUT * top]
    return dict(frame=list(range(len(ref))), panel=panel, falloff=falloff), top


def tiles(ref, top, width=WIDTH, height=HEIGHT):
    """Pixel indices of every TILE x TILE tile whose reference mean is at least FALLOFF_CUT of top."""
    out = []
    for ty in range(0, height, TILE):
        for tx in range(0, width, TILE):
            idx = [y * width + x for y in range(ty, ty + TILE) for x in range(tx, tx + TILE)]
            if sum(ref[i] for i in idx) / len(idx) >= FALLOFF_CUT * top:
                out.append((f"{tx // TILE},{ty // TILE}", idx))
    return out


def noise(frames, ref, idx):
    """(mean over seeds of RMS error / reference mean, 99th percentile of pooled |error| / reference mean)."""
    scale = sum(ref[i] for i in idx) / len(idx)
    if scale <= 0:
        return 0.0, 0.0
    rms = [math.sqrt(sum((g[i] - ref[i]) ** 2 for i in idx) / len(idx)) / scale for g in frames]
    errs = sorted(abs(g[i] - ref[i]) / scale for g in frames for i in idx)
    return sum(rms) / len(rms), errs[min(len(errs) - 1, int(0.99 * len(errs)))]


def spread(frames, ref, idx):
    """br's across-seed spread about its own seed mean, over the reference ROI mean (informational).

    Returns (mean over seeds of each seed's RMS deviation, 99th percentile of the pooled absolute deviations),
    each multiplied by sqrt(K / (K - 1)) so that the deviation from a K-seed mean estimates one seed's spread.
    """
    k, scale = len(frames), sum(ref[i] for i in idx) / len(idx)
    if scale <= 0 or k < 2:
        return 0.0, 0.0
    fix = math.sqrt(k / (k - 1))
    own = {i: sum(g[i] for g in frames) / k for i in idx}
    rms = [math.sqrt(sum((g[i] - own[i]) ** 2 for i in idx) / len(idx)) * fix / scale for g in frames]
    devs = sorted(abs(g[i] - own[i]) * fix / scale for g in frames for i in idx)
    return sum(rms) / k, devs[min(len(devs) - 1, int(0.99 * len(devs)))]


def roi_means(frame, idx):
    return [sum(frame[i][c] for i in idx) / len(idx) for c in range(3)]


class QueuedRender(Render):
    """Render with a timeout long enough for the shared compute queue."""

    def _run(self, scene, *args):
        self.calls += 1
        frame = self.root / f"frame-{self.calls}.pfm"
        try:
            proc = subprocess.run([self.exe, Path(scene).resolve(), frame, *map(str, args)],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  errors="replace", timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            raise AssertionError(f"renderer did not finish within {TIMEOUT} s") from None
        return frame, proc


def spp_count(text):
    n = int(text)
    if not 1 <= n <= MAX_SPP:
        raise argparse.ArgumentTypeError(f"samples per pixel must be 1 to {MAX_SPP}, got {n}")
    return n


def seed_count(text):
    n = int(text)
    if n < 2:
        raise argparse.ArgumentTypeError(f"need at least 2 seeds for standard errors, got {n}")
    return n


def check_case(case, frozen, metrics, frames, spp):
    """Return (failures, report) for one case's RGB frames; failures are (property, value / limit, line)."""
    w, h = WIDTH, HEIGHT
    ref = read_grey_pfm(HERE / f"{case}.ref.pf", w, h)
    masks, top = rois(ref)
    greys = [grey(f) for f in frames]
    scale = math.sqrt(metrics["noise_spp"] / spp)
    failures, report = [], dict(role=frozen["role"], rois={}, tiles={})
    tag = f"{case} [{frozen['role']}]"
    for name, idx in masks.items():
        if not idx:
            continue
        want = frozen["rois"][name]
        per_seed = [roi_means(f, idx) for f in frames]
        got = [mean_se([s[c] for s in per_seed]) for c in range(3)]
        limits = [REL * abs(v) + ABS + Z * math.hypot(se, rse)
                  for v, (_, se), rse in zip(want["mean"], got, want["se"])]
        rms, tail = noise(greys, ref, idx)
        own_rms, own_tail = spread(greys, ref, idx)
        rms_cap = RMS_FACTOR * want["cycles_rms"] * scale
        tail_cap = TAIL_FACTOR * want["cycles_tail"] * scale
        ratio = sum(m for m, _ in got) / sum(want["mean"]) if sum(want["mean"]) else math.inf
        report["rois"][name] = dict(pixels=len(idx), br=[m for m, _ in got], br_se=[se for _, se in got],
                                    cycles=want["mean"], limit=limits, energy_ratio=ratio, rms=rms,
                                    rms_cap=rms_cap, cycles_rms=want["cycles_rms"] * scale, tail=tail,
                                    tail_cap=tail_cap, cycles_tail=want["cycles_tail"] * scale,
                                    spread_rms_own_mean=own_rms, spread_p99_own_mean=own_tail,
                                    spread_note="informational, not checked: across-seed deviation about br's own "
                                                "seed mean x sqrt(K/(K-1)), over the reference ROI mean")
        energy = max(abs(m - v) / lim for (m, _), v, lim in zip(got, want["mean"], limits))
        if energy > 1:
            failures.append(("energy", energy, f"{tag} {name} energy: br {[round(m, 5) for m, _ in got]} ± "
                            f"{max(se for _, se in got):.1e}, Cycles {[round(v, 5) for v in want['mean']]}, "
                            f"limit {[round(v, 5) for v in limits]}, ratio {ratio:.3f}"))
        if rms > rms_cap:
            failures.append(("rms", rms / rms_cap, f"{tag} {name} rms: {rms:.4f} > {rms_cap:.4f} "
                            f"({rms / (want['cycles_rms'] * scale):.2f} x Cycles {want['cycles_rms'] * scale:.4f})"))
        if tail > tail_cap:
            failures.append(("tail", tail / tail_cap, f"{tag} {name} tail p99: {tail:.4f} > {tail_cap:.4f} "
                            f"({tail / (want['cycles_tail'] * scale):.2f} x Cycles {want['cycles_tail'] * scale:.4f})"))
    worst = None
    for key, idx in tiles(ref, top):
        per_seed = [sum(g[i] for i in idx) / len(idx) for g in greys]
        m, se = mean_se(per_seed)
        v = sum(ref[i] for i in idx) / len(idx)
        lim = TILE_REL * v + Z_TILE * math.hypot(se, frozen["tile_se"][key])
        report["tiles"][key] = dict(br=m, br_se=se, cycles=v, limit=lim)
        if abs(m - v) > lim and (worst is None or abs(m - v) / lim > worst[0]):
            worst = (abs(m - v) / lim, key, m, se, v, lim)
    bad = sum(1 for t in report["tiles"].values() if abs(t["br"] - t["cycles"]) > t["limit"])
    if worst:
        excess, key, m, se, v, lim = worst
        failures.append(("bias", excess, f"{tag} bias: {bad}/{len(report['tiles'])} tiles out; worst tile {key} "
                                         f"br {m:.5f} ± {se:.1e}, Cycles {v:.5f}, limit {lim:.5f}, ratio {m / v:.3f}"))
    return failures, report


def check_masks(case, masks, frames, ref, spp, noise_spp):
    """Return (failures, report) for one case's dark and shadow masks (dark.json), with the ROI constants."""
    greys = [grey(f) for f in frames]
    scale = math.sqrt(noise_spp / spp)
    failures, report = [], {}
    for name, m in masks.items():
        idx = [i for a, b in m["ranges"] for i in range(a, b)]
        per_seed = [roi_means(f, idx) for f in frames]
        got = [mean_se([s[c] for s in per_seed]) for c in range(3)]
        limits = [REL * abs(v) + ABS + Z * math.hypot(se, cse) for v, (_, se), cse in zip(m["mean"], got, m["se"])]
        energy = max(abs(g - v) / lim for (g, _), v, lim in zip(got, m["mean"], limits))
        rms = sum(math.sqrt(sum((g[i] - ref[i]) ** 2 for i in idx) / len(idx)) for g in greys) / len(greys)
        errs = sorted(abs(g[i] - ref[i]) for g in greys for i in idx)
        p99 = errs[min(len(errs) - 1, int(0.99 * len(errs)))]
        rms_cap = RMS_FACTOR * m["cycles_abs_rms"] * scale
        tail_cap = TAIL_FACTOR * m["cycles_abs_p99"] * scale
        report[name] = dict(pixels=len(idx), br=[g for g, _ in got], br_se=[s for _, s in got], cycles=m["mean"],
                            limit=limits, energy=energy, abs_rms=rms, rms_cap=rms_cap, abs_p99=p99, tail_cap=tail_cap)
        tag = f"{case} {name} mask"
        if energy > 1:
            failures.append(("energy", energy, f"{tag} energy: br {[round(g, 6) for g, _ in got]}, "
                                               f"Cycles {[round(v, 6) for v in m['mean']]}, "
                                               f"limit {[round(v, 6) for v in limits]}"))
        if rms > rms_cap:
            failures.append(("rms", rms / rms_cap, f"{tag} rms: {rms:.6f} > {rms_cap:.6f}"))
        if p99 > tail_cap:
            failures.append(("tail", p99 / tail_cap, f"{tag} tail p99: {p99:.6f} > {tail_cap:.6f}"))
    return failures, report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("renderer")
    ap.add_argument("--seed", type=int, default=1520157727, help="master seed for the br seeds (default 1520157727)")
    ap.add_argument("--seeds", type=seed_count, default=6, help="independent br seeds per case, at least 2")
    ap.add_argument("--spp", type=spp_count, help="samples per pixel (default: the frozen Cycles noise count)")
    ap.add_argument("--case", action="append", help="run only this case; repeat for several")
    ap.add_argument("--report", help="write every metric and bound as JSON here")
    args = ap.parse_args()

    metrics_path = HERE / "metrics.json"
    if not metrics_path.is_file():
        sys.exit(f"diffuse_panel: no frozen references at {metrics_path}; run tests/diffuse_panel/regenerate.py")
    metrics = json.loads(metrics_path.read_text())
    dark_path = HERE / "dark.json"
    dark_sha = hashlib.sha256(dark_path.read_bytes()).hexdigest() if dark_path.is_file() else None
    if dark_sha is None or dark_sha != metrics.get("dark_sha256"):
        raise AssertionError(f"{dark_path.name} missing, changed or not pinned since regeneration")
    dark = json.loads(dark_path.read_text())
    candidate = provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH, height=HEIGHT, depth=DEPTH,
                           inputs=())
    require_match(metrics["reference"], candidate)
    cases = {k: v for k, v in metrics["cases"].items() if not args.case or k in args.case}
    unknown = set(args.case or ()) - set(cases)
    if unknown:
        ap.error(f"unknown case {sorted(unknown)}; choose from {sorted(metrics['cases'])}")
    for case, frozen in cases.items():
        for suffix, key in ((".br", "candidate_sha256"), (".ref.pf", "reference_sha256")):
            path = HERE / f"{case}{suffix}"
            if hashlib.sha256(path.read_bytes()).hexdigest() != frozen[key]:
                raise AssertionError(f"{path.name} changed since regeneration")
    spp = args.spp or spp_count(str(metrics["noise_spp"]))

    master = args.seed
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    failures, report = [], dict(master_seed=master, seeds=seeds, spp=spp, cases={})
    with QueuedRender(args.renderer) as render:
        for case, frozen in cases.items():
            try:
                frames = [render.file(HERE / f"{case}.br", WIDTH, HEIGHT, spp, DEPTH, s) for s in seeds]
            except AssertionError as error:
                failures.append(("render", math.inf, f"{case}: {error}"))
                continue
            got, report["cases"][case] = check_case(case, frozen, metrics, frames, spp)
            failures += got
            ref = read_grey_pfm(HERE / f"{case}.ref.pf", WIDTH, HEIGHT)
            got, report["cases"][case]["masks"] = check_masks(case, dark["cases"][case]["masks"], frames, ref, spp,
                                                              dark["noise_spp"])
            failures += got
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    for _, _, line in failures:
        print(line)
    if failures:
        counts = {}
        for kind, _, _ in failures:
            counts[kind] = counts.get(kind, 0) + 1
        excess, worst = max(((e, line) for _, e, line in failures), key=lambda f: f[0])
        print(f"diffuse_panel: {len(failures)} failures "
              f"({', '.join(f'{k} {n}' for k, n in sorted(counts.items()))}); br seed {master} "
              f"({args.seeds} x {spp} spp), replay with --seed {master}; worst ({excess:.3g} x limit): {worst}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
