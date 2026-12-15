"""Exporter fidelity harness: Blender scene -> exporter -> br, compared with independent Cycles references.

All commands, raw outputs and per-process costs (wall, user+sys CPU, peak RSS) are written under --work.
Run from anywhere; paths are explicit. Python 3.9+, numpy.

  python3 tests/fidelity.py refs    --work W --blender blender [--spp 2048] [--scenes a,b]
  python3 tests/fidelity.py export  --work W --exporter tools/export_blender.py --tag after
  python3 tests/fidelity.py render  --work W --br BIN --tag after [--spp 128 --depth 4 --seeds 1,2,3,4,5,6,7,8]
  python3 tests/fidelity.py compare --work W --tags before,after
"""
import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES_PY = HERE / "fidelity_scenes.py"
ALL_SCENES = ["plaza", "atrium", "gallery"]


# ---------------------------------------------------------------------------------------------
# measured process runs


def run(cmd, log, row=None, csv_path=None, cwd=None):
    """Run cmd, tee stdout+stderr to `log`, return dict(wall_s, cpu_s, peak_rss_kib, rc). Append to csv_path."""
    cmd = [str(c) for c in cmd]
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "wb") as fh:
        fh.write(("# " + " ".join(cmd) + "\n").encode())
        fh.flush()
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd)
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.perf_counter() - t0
    rc = os.waitstatus_to_exitcode(status)
    out = {"wall_s": round(wall, 4), "cpu_s": round(ru.ru_utime + ru.ru_stime, 4), "peak_rss_kib": ru.ru_maxrss // 1024 if sys.platform == "darwin" else ru.ru_maxrss, "rc": rc}
    if csv_path:
        rec = dict(row or {}, **out, cmd=" ".join(cmd))
        new = not Path(csv_path).exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rec))
            if new:
                w.writeheader()
            w.writerow(rec)
    if rc:
        raise SystemExit("command failed (%d), see %s: %s" % (rc, log, " ".join(cmd)))
    return out


# ---------------------------------------------------------------------------------------------
# PFM and metrics


def read_pfm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF"
        w, h = map(int, f.readline().split())
        assert float(f.readline()) == -1
        a = np.frombuffer(f.read(), dtype="<f4").reshape(h, w, 3)
    assert np.isfinite(a).all()
    return a.astype(np.float64)


def rel_l2(x, ref, mask=None):
    if mask is not None:
        x, ref = x[mask], ref[mask]
    d = float(np.sum(ref * ref))
    return math.sqrt(float(np.sum((x - ref) ** 2)) / d) if d > 0 else float("nan")


def bias(x, ref, mask=None):
    """Signed mean ratio - 1 (>0 means the renderer is brighter than the reference)."""
    if mask is not None:
        x, ref = x[mask], ref[mask]
    return float(x.sum() / ref.sum() - 1) if ref.sum() > 0 else float("nan")


def regions(ref, ids, classes):
    """Boolean pixel masks (h, w) for diagnostics. ids = Object Index pass (red channel)."""
    idv = ids[:, :, 0]
    near = np.abs(idv - np.round(idv)) < 0.02
    lum = ref @ np.array([0.2126, 0.7152, 0.0722])
    m = {"all": np.ones(lum.shape, bool), "edge": ~near}
    for k, name in sorted(classes.items(), key=lambda kv: int(kv[0])):
        mask = near & (np.round(idv) == int(k))
        if mask.sum() >= 20:
            m["obj:" + name] = m.get("obj:" + name, np.zeros(lum.shape, bool)) | mask
    m["bg"] = near & (np.round(idv) == 0)
    q = np.quantile(lum, [1 / 3, 2 / 3])
    m["lum:low"], m["lum:mid"], m["lum:high"] = lum <= q[0], (lum > q[0]) & (lum <= q[1]), lum > q[1]
    return m


def brightest(ref, frac=0.02):
    lum = ref.sum(axis=2)
    return lum >= np.quantile(lum, 1 - frac)


# ---------------------------------------------------------------------------------------------
# commands


def scenes_arg(a):
    return a.scenes.split(",") if a.scenes else ALL_SCENES


def cmd_refs(a):
    work = Path(a.work)
    for name in scenes_arg(a):
        blend = work / "scenes" / (name + ".blend")
        for tag, seed in (("refA", 101), ("refB", 202)):
            prefix = work / "refs" / ("%s.%s" % (name, tag))
            prefix.parent.mkdir(exist_ok=True)
            cmd = [a.blender, "-b", blend, "--python-exit-code", "1", "-P", SCENES_PY, "--", "render", prefix,
                   "--spp", a.spp, "--seed", seed, "--threads", a.threads] + ([] if tag == "refA" else ["--no-id"])
            r = run(cmd, work / "logs" / ("%s.%s.log" % (name, tag)), {"scene": name, "step": tag, "spp": a.spp, "seed": seed}, work / "costs_refs.csv")
            print("%s %s wall %.1fs cpu %.1fs rss %.0f MiB" % (name, tag, r["wall_s"], r["cpu_s"], r["peak_rss_kib"] / 1024))


def cmd_export(a):
    work = Path(a.work)
    for name in scenes_arg(a):
        out = work / "out" / a.tag
        out.mkdir(parents=True, exist_ok=True)
        cmd = [a.blender, "-b", work / "scenes" / (name + ".blend"), "--python-exit-code", "1", "-P", a.exporter, "--", out / (name + ".br")]
        for rep in range(a.reps):
            r = run(cmd, work / "logs" / ("%s.export.%s.%d.log" % (name, a.tag, rep)), {"scene": name, "tag": a.tag, "rep": rep}, work / "costs_export.csv")
        n = (out / (name + ".br")).read_text().count("\ntri ")
        print("%s %s: %d tris, last export wall %.2fs cpu %.2fs rss %.0f MiB" % (name, a.tag, n, r["wall_s"], r["cpu_s"], r["peak_rss_kib"] / 1024))


def cmd_render(a):
    work = Path(a.work)
    seeds = [int(s) for s in a.seeds.split(",")]
    for name in scenes_arg(a):
        w, h = a.res
        for seed in seeds:
            out = work / "out" / a.tag / ("%s.br.s%d.pfm" % (name, seed))
            cmd = [a.br, work / "out" / a.tag / (name + ".br"), out, w, h, a.spp, a.depth, seed, a.threads]
            r = run(cmd, work / "logs" / ("%s.br.%s.s%d.log" % (name, a.tag, seed)), {"scene": name, "tag": a.tag, "seed": seed, "spp": a.spp, "depth": a.depth}, work / "costs_render.csv")
        print("%s %s: last render wall %.2fs rss %.1f MiB" % (name, a.tag, r["wall_s"], r["peak_rss_kib"] / 1024))


def load_ref(work, name):
    A, B = read_pfm(work / "refs" / (name + ".refA.pfm")), read_pfm(work / "refs" / (name + ".refB.pfm"))
    ids = read_pfm(work / "refs" / (name + ".refA.id.pfm"))
    classes = json.loads((work / "scenes" / (name + ".classes.json")).read_text())
    return (A + B) / 2, rel_l2(A, B), ids, classes


def cmd_compare(a):
    work = Path(a.work)
    tags = a.tags.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    rows = []
    for name in scenes_arg(a):
        ref, ref_floor, ids, classes = load_ref(work, name)
        masks = regions(ref, ids, classes)
        masks["top2%"] = brightest(ref)
        print("\n== %s  reference noise floor (L2 of A vs B, mean-ref noise ~ half): %.4f" % (name, ref_floor))
        per = {}
        for tag in tags:
            imgs = [read_pfm(work / "out" / tag / ("%s.br.s%d.pfm" % (name, s))) for s in seeds]
            per[tag] = imgs
            l2 = [rel_l2(i, ref) for i in imgs]
            floor = rel_l2(imgs[0], imgs[1]) / math.sqrt(2) if len(imgs) > 1 else float("nan")
            print("  %-8s L2 per seed %s mean %.4f  br noise floor %.4f  bias %+.4f" % (tag, " ".join("%.4f" % v for v in l2), np.mean(l2), floor, bias(np.mean(imgs, axis=0), ref)))
            for rn, m in masks.items():
                mean_img = np.mean(imgs, axis=0)
                rows.append({"scene": name, "tag": tag, "region": rn, "pixels": int(m.sum()), "l2_meanimg": rel_l2(mean_img, ref, m), "l2_seed_mean": float(np.mean([rel_l2(i, ref, m) for i in imgs])), "bias": bias(mean_img, ref, m)})
        if len(tags) == 2:
            d = [rel_l2(x, ref) - rel_l2(y, ref) for x, y in zip(per[tags[1]], per[tags[0]])]
            print("  paired delta L2 (%s - %s) per seed: %s  (same sign on all seeds: %s)" % (tags[1], tags[0], " ".join("%+.4f" % v for v in d), all(v < 0 for v in d) or all(v > 0 for v in d)))
    out = work / ("compare_%s.csv" % "_".join(tags))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nregion table:", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["refs", "export", "render", "compare"])
    p.add_argument("--work", required=True)
    p.add_argument("--scenes")
    p.add_argument("--blender", default="blender")
    p.add_argument("--exporter")
    p.add_argument("--br")
    p.add_argument("--tag", default="after")
    p.add_argument("--tags", default="before,after")
    p.add_argument("--spp", type=int)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seeds", default="1,2,3,4,5,6,7,8")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--res", type=lambda s: tuple(map(int, s.split("x"))), default=(128, 96))
    a = p.parse_args()
    if a.spp is None:
        a.spp = 2048 if a.cmd == "refs" else 128
    {"refs": cmd_refs, "export": cmd_export, "render": cmd_render, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
