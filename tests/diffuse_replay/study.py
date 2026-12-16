#!/usr/bin/env python3
"""diffuse_panel study (scratch): python3 study.py TREE EXE OUT.json SPP[,SPP...] K MASTER [CASE]

TREE is a br tree holding b5b800b's tests/panel_parity*. Renders CASE (default diffuse_panel) with EXE through
the public CLI at the fixture's exact settings (96x64, depth 2) and K independent seeds per spp (derived from
MASTER with random.Random), timing each render process. Per spp and ROI it records energy ratio, the fixture's
rms and p99 tail (panel_parity.noise), br's own spread (panel_parity.spread), absolute RMSE, and for
reference-dark pixels (below the falloff cut) the mean br vs Cycles and the 8x8 tiles there. Writes OUT.json.
"""
import json, random, subprocess, sys, tempfile, time
from pathlib import Path

tree, exe, out, spps, k, master = sys.argv[1:7]
case = sys.argv[7] if len(sys.argv) > 7 else "diffuse_panel"
sys.path.insert(0, str(Path(tree) / "tests"))
import panel_parity as pp  # noqa: E402
from cycles_parity import read_pfm  # noqa: E402

W, H, D = pp.WIDTH, pp.HEIGHT, pp.DEPTH
ref = pp.read_grey_pfm(pp.HERE / f"{case}.ref.pf", W, H)
roi, top = pp.rois(ref)
dark = [i for i, v in enumerate(ref) if v < pp.FALLOFF_CUT * top]
rng = random.Random(int(master))
res = {"exe": exe, "case": case, "master": int(master), "top": top, "dark_pixels": len(dark), "runs": {}}
tmp = Path(tempfile.mkdtemp())
for spp in map(int, spps.split(",")):
    seeds = [rng.randrange(1, 2**31) for _ in range(int(k))]
    frames, secs = [], []
    for s in seeds:
        f = tmp / f"{spp}-{s}.pfm"
        t = time.perf_counter()
        p = subprocess.run([exe, str(pp.HERE / f"{case}.br"), str(f), str(W), str(H), str(spp), str(D), str(s)],
                           capture_output=True, text=True)
        secs.append(time.perf_counter() - t)
        if p.returncode:
            sys.exit(f"render failed: {p.stderr[-300:]}")
        frames.append(pp.grey(read_pfm(f, W, H)))
        f.unlink()
    r = {"seeds": seeds, "secs": secs, "rois": {}}
    for name, idx in list(roi.items()) + [("dark", dark)]:
        rm = sum(ref[i] for i in idx) / len(idx)
        bm = sum(g[i] for g in frames for i in idx) / len(idx) / len(frames)
        rms, tail = pp.noise(frames, ref, idx) if name != "dark" else (None, None)
        sp = pp.spread(frames, ref, idx) if name != "dark" else (None, None)
        rmse = sum((sum((g[i] - ref[i]) ** 2 for i in idx) / len(idx)) ** .5 for g in frames) / len(frames)
        signed = [sum(g[i] - ref[i] for i in idx) / len(idx) for g in frames]
        sm = sum(signed) / len(signed)
        sse = (sum((x - sm) ** 2 for x in signed) / (len(signed) - 1) / len(signed)) ** .5 if len(signed) > 1 else 0.
        r["rois"][name] = dict(pixels=len(idx), ref=rm, br=bm, energy=bm / rm if rm else None, rms=rms,
                               tail=tail, spread_rms=sp[0], spread_p99=sp[1], rmse=rmse,
                               signed_residual=sm, signed_residual_se=sse, z=sm / sse if sse else None)
    tl = []
    for ty in range(0, H, 8):
        for tx in range(0, W, 8):
            idx = [y * W + x for y in range(ty, ty + 8) for x in range(tx, tx + 8)]
            rm = sum(ref[i] for i in idx) / 64
            if rm < pp.FALLOFF_CUT * top:
                bm = sum(g[i] for g in frames for i in idx) / 64 / len(frames)
                tl.append((f"{tx // 8},{ty // 8}", rm, bm))
    r["dark_tiles"] = tl
    se = [sum((g[i] - ref[i]) ** 2 for g in frames) for i in range(W * H)]
    tot = sum(se) or 1
    r["sq_err_share"] = {n: sum(se[i] for i in idx) / tot for n, idx in list(roi.items()) + [("dark", dark)]}
    order = sorted(range(W * H), key=lambda i: -se[i])
    r["concentration"] = {f"top{p}%px": sum(se[i] for i in order[:max(1, W * H * p // 100)]) / tot for p in (1, 5, 10)}
    rows = sorted(((sum(se[y * W:(y + 1) * W]), H - 1 - y) for y in range(H)), reverse=True)
    r["rows_top"] = [(y, round(s / tot, 4)) for s, y in rows[:6]]
    r["concentration"]["top3rows(4.7%px)"] = sum(s for s, _ in rows[:3]) / tot
    tiles = sorted(((sum(se[y * W + x] for y in range(ty, ty + 8) for x in range(tx, tx + 8)), f"{tx // 8},{ty // 8}")
                    for ty in range(0, H, 8) for tx in range(0, W, 8)), reverse=True)
    r["tiles_top"] = [(t, round(s / tot, 4)) for s, t in tiles[:6]]
    r["concentration"]["top3tiles(3.1%px)"] = sum(s for s, _ in tiles[:3]) / tot
    # across-seed: per seed, share of its squared error in the top 1% of its own pixels
    r["per_seed_top1%"] = [round(sum(sorted(((g[i] - ref[i]) ** 2 for i in range(W * H)), reverse=True)[:W * H // 100])
                                 / (sum((g[i] - ref[i]) ** 2 for i in range(W * H)) or 1), 4) for g in frames]
    # bias vs spread over all pixels: |seed-mean - ref| RMS vs per-seed spread RMS about the seed mean
    mean = [sum(g[i] for g in frames) / len(frames) for i in range(W * H)]
    r["bias_rmse_of_mean"] = (sum((mean[i] - ref[i]) ** 2 for i in range(W * H)) / (W * H)) ** .5
    r["spread_rmse_one_seed"] = (sum((g[i] - mean[i]) ** 2 for g in frames for i in range(W * H))
                                 / (W * H * max(1, len(frames) - 1))) ** .5
    worst = order[:8]
    r["worst_pixels"] = [(i % W, H - 1 - i // W, round(ref[i], 4), round(se[i] / len(frames), 4)) for i in worst]
    res["runs"][str(spp)] = r
    print(f"spp {spp}: t/render {sum(secs) / len(secs):.3f}s  " + "  ".join(
        f"{n}: E {v['energy']:.4f} rms {'-' if v['rms'] is None else round(v['rms'], 4)} rmse {v['rmse']:.4f}"
        for n, v in r["rois"].items()), flush=True)
Path(out).write_text(json.dumps(res, indent=1))
