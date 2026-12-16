"""Glossy and metal grazing floors reflecting a large rectangle light, against frozen Cycles CPU references.

  python3 tests/panel_parity.py path/to/renderer [--seed N] [--seeds K] [--spp S] [--case NAME ...] [--report OUT]

Renders the frozen tests/panel_parity/CASE.br files through the public CLI (pass ./br to go through the shared
CPU queue) with K fresh random seeds derived from one master seed, shared by every case and printed for replay
with --seed. Each case is compared with its frozen Cycles reference (the channel mean of every pixel,
CASE.ref.pf, plus per-channel ROI means and tile statistics in metrics.json); nothing is compared with a
fixed-sample image.

ROIs come from the reference: frame (every pixel), panel (pixels at least PANEL_CUT of the reference's 99.5th
percentile, the light's reflection) and falloff (from FALLOFF_CUT up to the panel cut: glossy tail, off-mirror
lobe, shadow edges). Properties, each checked per ROI:

  energy  every channel's ROI mean over seeds is within REL x reference + ABS + Z x combined standard error
  bias    every 8x8 tile above FALLOFF_CUT has a channel-mean over seeds within TILE_REL x reference + Z_TILE x
          combined standard error
  rms     the per-seed RMS pixel error against the reference, over the reference ROI mean, averaged over seeds,
          is at most RMS_FACTOR x Cycles' own at the same sample count (frozen from independent Cycles seeds)
  tail    the 99th percentile of the pooled absolute pixel error, over the reference ROI mean, is at most
          TAIL_FACTOR x Cycles' own

The noise bounds scale as 1/sqrt(spp) when --spp differs from the frozen count. Roles: failing = the large panel
reflection family; holdout = same family, never used to choose limits; control = Lambertian floor under the same
panel and a small lamp on rough steel. Silent on pass; otherwise one line per failing property, then the replay
seed, exit status 1. --report writes every metric and its bound as JSON for later comparisons. Without
metrics.json it never passes: it prints br's seed-to-seed noise for each exported CASE.br and exits 1.
tests/panel_parity/regenerate.py rebuilds the frozen files with Blender.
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

HERE = Path(__file__).resolve().parent / "panel_parity"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "FloorCam", 96, 64, 2
PANEL_CUT, FALLOFF_CUT, TILE = 0.25, 0.01, 8
REL, ABS, Z = 0.02, 1e-4, 5.0
TILE_REL, Z_TILE = 0.05, 8.0
RMS_FACTOR, TAIL_FACTOR = 3.0, 4.0
TIMEOUT = 1800  # seconds per frame, queue wait included
PRELIM_SPP = (64, 256)  # sample counts of the reference-free seed-disagreement mode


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


def seed_count(text):
    n = int(text)
    if n < 2:
        raise argparse.ArgumentTypeError(f"need at least 2 seeds for standard errors, got {n}")
    return n


def check_case(case, frozen, metrics, frames, spp):
    """Return (failures, report) for one case's RGB frames."""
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
        rms_cap = RMS_FACTOR * want["cycles_rms"] * scale
        tail_cap = TAIL_FACTOR * want["cycles_tail"] * scale
        ratio = sum(m for m, _ in got) / sum(want["mean"]) if sum(want["mean"]) else math.inf
        report["rois"][name] = dict(pixels=len(idx), br=[m for m, _ in got], br_se=[se for _, se in got],
                                    cycles=want["mean"], limit=limits, energy_ratio=ratio, rms=rms,
                                    rms_cap=rms_cap, cycles_rms=want["cycles_rms"] * scale, tail=tail,
                                    tail_cap=tail_cap, cycles_tail=want["cycles_tail"] * scale)
        if any(abs(m - v) > lim for (m, _), v, lim in zip(got, want["mean"], limits)):
            failures.append(f"{tag} {name} energy: br {[round(m, 5) for m, _ in got]} ± "
                            f"{max(se for _, se in got):.1e}, Cycles {[round(v, 5) for v in want['mean']]}, "
                            f"limit {[round(v, 5) for v in limits]}, ratio {ratio:.3f}")
        if rms > rms_cap:
            failures.append(f"{tag} {name} rms: {rms:.4f} > {rms_cap:.4f} "
                            f"({rms / (want['cycles_rms'] * scale):.2f} x Cycles {want['cycles_rms'] * scale:.4f})")
        if tail > tail_cap:
            failures.append(f"{tag} {name} tail p99: {tail:.4f} > {tail_cap:.4f} "
                            f"({tail / (want['cycles_tail'] * scale):.2f} x Cycles {want['cycles_tail'] * scale:.4f})")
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
        _, key, m, se, v, lim = worst
        failures.append(f"{tag} bias: {bad}/{len(report['tiles'])} tiles out; worst tile {key} br {m:.5f} ± "
                        f"{se:.1e}, Cycles {v:.5f}, limit {lim:.5f}, ratio {m / v:.3f}")
    return failures, report


def preliminary(args):
    """Without frozen references: seed disagreement of every exported CASE.br, always exit 1.

    For each case and PRELIM_SPP count, the mean over seeds stands in for the reference. Prints each ROI's
    channel-mean energy and the per-seed RMS and 99th-percentile deviation from that mean over the ROI mean
    (RMS corrected by sqrt(K / (K - 1)) for the mean's own share). Not a parity verdict: there is no Cycles bound.
    """
    scenes = sorted(p for p in HERE.glob("*.br") if not args.case or p.stem in args.case)
    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    k, report = len(seeds), dict(master_seed=master, seeds=seeds, cases={})
    print(f"panel_parity: no frozen Cycles references; preliminary seed disagreement of {len(scenes)} scenes")
    with QueuedRender(args.renderer) as render:
        for path in scenes:
            for spp in ([args.spp] if args.spp else PRELIM_SPP):
                frames = [render.file(path, WIDTH, HEIGHT, spp, DEPTH, s) for s in seeds]
                greys = [grey(f) for f in frames]
                mean = [sum(g[i] for g in greys) / k for i in range(WIDTH * HEIGHT)]
                masks, top = rois(mean)
                parts, entry = [], {}
                for name in ("frame", "panel", "falloff"):
                    idx = masks[name]
                    if not idx:
                        continue
                    rms, tail = noise(greys, mean, idx)
                    rms *= math.sqrt(k / (k - 1))
                    level = sum(mean[i] for i in idx) / len(idx)
                    entry[name] = dict(pixels=len(idx), mean=level, rms=rms, tail=tail)
                    parts.append(f"{name} {level:.4f} rms {rms:.3f} p99 {tail:.3f}")
                report["cases"][f"{path.stem}@{spp}"] = entry
                print(f"{path.stem} {spp} spp: " + "; ".join(parts))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    print(f"panel_parity: preliminary only ({k} seeds, master {master}); regenerate references to score parity")
    # br run --fixture returns only the last line (at most 400 characters), so end with a compact summary:
    # CODE@SPP E frame mean, P panel RMS/p99, F falloff RMS (all relative), CODE = kind letter, roughness, view.
    short = []
    for key, entry in report["cases"].items():
        name, spp = key.split("@")
        part = name.split("_")
        code = part[0][0] + part[1][1:] + part[-1][0]
        p, f = entry.get("panel", {}), entry.get("falloff", {})
        short.append(f"{code}@{spp} E{entry['frame']['mean']:.3g} P{p.get('rms', 0):.2g}/{p.get('tail', 0):.2g} "
                     f"F{f.get('rms', 0):.2g}")
    print(f"prelim {len(scenes)} scenes {k} seeds m{master}: " + ", ".join(short))
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("renderer")
    ap.add_argument("--seed", type=int, help="replay the br seeds printed by an earlier run")
    ap.add_argument("--seeds", type=seed_count, default=6, help="independent br seeds per case, at least 2")
    ap.add_argument("--spp", type=int, help="samples per pixel (default: the frozen Cycles noise count)")
    ap.add_argument("--case", action="append", help="run only this case; repeat for several")
    ap.add_argument("--report", help="write every metric and bound as JSON here")
    args = ap.parse_args()

    metrics_path = HERE / "metrics.json"
    if not metrics_path.is_file():
        return preliminary(args)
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
    spp = args.spp or metrics["noise_spp"]

    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    failures, report = [], dict(master_seed=master, seeds=seeds, spp=spp, cases={})
    with QueuedRender(args.renderer) as render:
        for case, frozen in cases.items():
            try:
                frames = [render.file(HERE / f"{case}.br", WIDTH, HEIGHT, spp, DEPTH, s) for s in seeds]
            except AssertionError as error:
                failures.append(f"{case}: {error}")
                continue
            got, report["cases"][case] = check_case(case, frozen, metrics, frames, spp)
            failures += got
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    for line in failures:
        print(line)
    if failures:
        print(f"panel_parity: {len(failures)} failures; br seed {master} ({args.seeds} x {spp} spp), "
              f"replay with --seed {master}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
