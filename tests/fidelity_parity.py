#!/usr/bin/env python3
"""Independent validator for Blender/Cycles <-> br parity data. Reuses nothing from tests/fidelity*.py,
tools/export_blender.py or src/scene/mod.rs: PFM/EXR readers, metrics, regions, .br parser, camera model and
rasterizer are all re-implemented here. Python 3.8+, numpy, OpenEXR (python) for raw EXR.

  audit-refs  raw EXR vs PFM (orientation, bit equality), finiteness, alpha, ref A/B noise and bias,
              Object-Index region audit
  br-check    strict .br parse (same rules as the CPU renderer, re-implemented), stats, optional canonical diff vs
              another .br (A2: "byte identical or equivalent geometry")
  compare     paired before/after linear metrics: rel L2 per seed, mean image, signed bias, noise floors,
              odd/even cross-term debiased systematic error, regions, flags (A1/A2-style gates)
  geom        projection / depth / colour check. Own camera model + rasterizer of the .br against a Cycles
              render of the SAME .blend (alpha, Z, DiffCol passes; Blender stage runs under flock)
  all         audit-refs + br-check + compare on a fidelity work dir (no Blender)

Examples:
  python3 tests/fidelity_parity.py audit-refs --work build/fidelity
  python3 tests/fidelity_parity.py br-check --work build/fidelity --runs before
  python3 tests/fidelity_parity.py compare --work build/fidelity --runs before,after --pair before,after
  python3 tests/fidelity_parity.py geom --work build/fidelity --runs before --scenes plaza,atrium,gallery

Conventions: pixel arrays are top-down (row 0 = top). PFM files are bottom-up and are flipped on read.
Everything is linear RGB float64. Exit code 1 when any flag with severity 'error' is raised.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve()
DEFAULT_WORK = "build/fidelity"
SCENES = ["plaza", "atrium", "gallery"]
LUMA = np.array([0.2126, 0.7152, 0.0722])


# ------------------------------------------------------------------------------------------------
# readers


def read_pfm(path):
    b = Path(path).read_bytes()
    pos, hdr = 0, []
    for _ in range(3):
        e = b.index(b"\n", pos)
        hdr.append(b[pos:e].strip())
        pos = e + 1
    if hdr[0] != b"PF":
        raise ValueError("%s: not a colour PFM" % path)
    w, h = map(int, hdr[1].split())
    scale = float(hdr[2])
    a = np.frombuffer(b, dtype="<f4" if scale < 0 else ">f4", offset=pos)
    if a.size != w * h * 3:
        raise ValueError("%s: %d floats, expected %d" % (path, a.size, w * h * 3))
    return a.reshape(h, w, 3)[::-1].astype(np.float64)


def read_exr(path):
    """-> {channel name: (H, W, n) float32 array}, header dict. Top-down as stored in EXR."""
    import OpenEXR

    f = OpenEXR.File(str(path))
    return {k: np.asarray(c.pixels) for i in range(len(f.parts)) for k, c in f.channels(i).items()}, f.header()


def exr_rgb(path):
    ch, hd = read_exr(path)
    a = ch["RGBA"] if "RGBA" in ch else None
    if a is None:
        a = np.stack([ch[k] for k in "RGB"], -1)
    return a.astype(np.float64), hd


def load_img(base, prefer="exr"):
    """base without extension. Returns (rgb[h,w,3] top-down, source)."""
    base = str(base)
    order = ["exr", "pfm"] if prefer == "exr" else ["pfm", "exr"]
    for ext in order:
        p = Path(base + "." + ext)
        if p.exists():
            return (exr_rgb(p)[0][:, :, :3] if ext == "exr" else read_pfm(p)), ext
    raise FileNotFoundError(base + ".{exr,pfm}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# metrics (linear RGB, paired)


def sel(x, m):
    return x if m is None else x[m]


def rel_l2(x, r, m=None):
    x, r = sel(x, m), sel(r, m)
    d = float(np.sum(r * r))
    return math.sqrt(float(np.sum((x - r) ** 2)) / d) if d > 0 else float("nan")


def bias(x, r, m=None):
    x, r = sel(x, m), sel(r, m)
    s = float(r.sum())
    return float(x.sum()) / s - 1.0 if s > 0 else float("nan")


def cross_sys(xo, xe, ra, rb, m=None):
    """Unbiased estimate of the systematic relative L2 using disjoint noise: E[<xo-ra, xe-rb>] = ||mu_x-mu_r||^2.
    Signed: negative means the estimate is inside the noise."""
    xo, xe, ra, rb = (sel(v, m) for v in (xo, xe, ra, rb))
    ref = 0.5 * (ra + rb)
    d = float(np.sum(ref * ref))
    c = float(np.sum((xo - ra) * (xe - rb)))
    return math.copysign(math.sqrt(abs(c) / d), c) if d > 0 else float("nan")


def neigh_stack(a):
    p = np.pad(a, 1, mode="edge")
    h, w = a.shape
    return np.stack([p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])


def regions(ref, idv, classes):
    """My region set. interior = id is integer (1e-3) and all 3x3 neighbours carry the same id."""
    n = neigh_stack(idv)
    interior = (np.abs(idv - np.rint(idv)) < 1e-3) & (n.max(0) - n.min(0) < 1e-3)
    rid = np.rint(idv)
    lum = ref @ LUMA
    m = {"all": np.ones(idv.shape, bool), "edge3": ~interior}
    for k, name in sorted(classes.items(), key=lambda kv: int(kv[0])):
        mk = interior & (rid == int(k))
        if mk.sum() >= 20:
            m["obj:" + name] = m.get("obj:" + name, np.zeros(idv.shape, bool)) | mk
    m["bg"] = interior & (rid == 0)
    q = np.quantile(lum, [1 / 3, 2 / 3])
    m["lum:low"], m["lum:mid"], m["lum:high"] = lum <= q[0], (lum > q[0]) & (lum <= q[1]), lum > q[1]
    m["top2%"] = lum >= np.quantile(lum, 0.98)
    return m


def region_audit(idv):
    """Pixels the 0.02-tolerance 'near integer' rule would label as class k although no k-pixel is adjacent
    (an anti-aliased blend of two other ids that averages to an integer)."""
    rid = np.rint(idv)
    near = np.abs(idv - rid) < 0.02
    exact = np.abs(idv - rid) < 1e-3
    h, w = idv.shape
    pr = np.pad(np.where(exact, rid, -1.0), 1, constant_values=-1)
    ghost = np.zeros(idv.shape, bool)
    for yy, xx in zip(*np.nonzero(near & ~exact)):
        k = rid[yy, xx]
        win = pr[yy : yy + 3, xx : xx + 3]
        ghost[yy, xx] = not np.any(win == k)
    return {"near_0.02": int(near.sum()), "exact_1e-3": int(exact.sum()), "near_not_exact": int((near & ~exact).sum()),
            "ghost_blend_pixels": int(ghost.sum())}


# ------------------------------------------------------------------------------------------------
# flags


class Flags:
    def __init__(self):
        self.items = []

    def add(self, sev, key, msg, **ev):
        self.items.append(dict(severity=sev, key=key, message=msg, evidence=ev))
        print("  [%s] %s: %s" % (sev.upper(), key, msg))


def outdir(a):
    d = Path(a.out or Path(a.work) / "parity")
    d.mkdir(parents=True, exist_ok=True)
    return d


def scenes_of(a):
    return a.scenes.split(",") if a.scenes else SCENES


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def finish(a, name, flags, extra=None):
    d = outdir(a)
    write_json(d / (name + ".json"), dict(flags=flags.items, **(extra or {})))
    nerr = sum(f["severity"] == "error" for f in flags.items)
    print("\n%s: %d flags (%d error). evidence: %s" % (name, len(flags.items), nerr, d / (name + ".json")))
    return 1 if nerr else 0


# ------------------------------------------------------------------------------------------------
# audit-refs


def ref_paths(refs, scene):
    r = Path(refs)
    return {k: r / (scene + "." + k) for k in ("refA", "refB", "refA.id")}


def classes_of(a, scene):
    for d in (Path(a.work) / "scenes", Path(a.work) / "P" / "scenes"):
        p = d / (scene + ".classes.json")
        if p.exists():
            return json.loads(p.read_text())
    return {}


def cmd_audit_refs(a):
    flags, report = Flags(), {}
    refs = a.refs or str(Path(a.work) / "refs")
    for sc in scenes_of(a):
        print("\n== %s" % sc)
        P = ref_paths(refs, sc)
        rep = report[sc] = {}
        imgs = {}
        for k, base in P.items():
            e, p = Path(a.exr_refs or refs) / (Path(str(base)).name + ".exr"), Path(str(base) + ".pfm")
            if not e.exists():
                if k != "refA.id":
                    flags.add("warn", "no-raw-exr", "%s.%s: no raw EXR at %s, PFM-only checks (finite/sign/noise)" % (sc, k, e))
                    imgs[k] = read_pfm(p)
                continue
            ch, hd = read_exr(e)
            names = list(ch)
            ex = ch["RGBA"].astype(np.float64) if "RGBA" in ch else None
            pf = read_pfm(p)
            r = rep[k] = {"exr_channels": names, "compression": str(hd.get("compression")), "pixel_aspect": float(hd.get("pixelAspectRatio", 1)),
                          "shape": list(pf.shape), "exr_sha256": sha(e)[:16], "pfm_sha256": sha(p)[:16]}
            if ex is None or ex.shape[:2] != pf.shape[:2]:
                flags.add("error", "exr-shape", "%s.%s exr/pfm shape mismatch" % (sc, k), exr=None if ex is None else list(ex.shape), pfm=list(pf.shape))
                continue
            d = float(np.abs(ex[:, :, :3] - pf).max())
            dn = float(np.abs(ex[:, :, :3] - pf[::-1]).max())
            r.update(max_abs_exr_vs_pfm=d, max_abs_if_not_flipped=dn, alpha_min=float(ex[:, :, 3].min()), alpha_max=float(ex[:, :, 3].max()),
                     finite=bool(np.isfinite(ex).all()), neg=int((ex[:, :, :3] < 0).sum()), max=float(ex[:, :, :3].max()), mean=float(ex[:, :, :3].mean()),
                     p999=float(np.quantile(ex[:, :, :3], 0.999)))
            print("  %-8s %s exr-vs-pfm max|d|=%.3g (unflipped %.3g) alpha[%.3f,%.3f] max %.3f p99.9 %.3f" % (k, ex.shape, d, dn, r["alpha_min"], r["alpha_max"], r["max"], r["p999"]))
            if d > 0:
                flags.add("error" if d > 1e-6 else "warn", "exr-pfm", "%s.%s PFM differs from raw EXR (max %.3g)" % (sc, k, d), file=str(base))
            if dn <= d and d > 0:
                flags.add("error", "pfm-orientation", "%s.%s PFM matches EXR only if NOT flipped" % (sc, k))
            if not r["finite"] or r["neg"]:
                flags.add("error", "ref-values", "%s.%s non-finite or negative values" % (sc, k), nonfinite=not r["finite"], neg=r["neg"])
            if r["pixel_aspect"] != 1.0:
                flags.add("error", "pixel-aspect", "%s.%s pixel aspect %.3f" % (sc, k, r["pixel_aspect"]))
            imgs[k] = ex[:, :, :3]
        A, B = imgs["refA"], imgs["refB"]
        ref = 0.5 * (A + B)
        rep["floor_AB_l2"] = rel_l2(A, B)
        rep["bias_AB"] = bias(A, B)
        diff = (A - B).ravel()
        rep["mean_ratio_A_over_B"] = float(A.sum() / B.sum())
        z = float(diff.mean() / (diff.std() / math.sqrt(diff.size)))
        rep["pixelwise_mean_diff_z"] = z
        print("  A-vs-B rel L2 %.4f (mean-ref noise ~%.4f), sum ratio A/B %.5f, naive z %.2f" % (rep["floor_AB_l2"], rep["floor_AB_l2"] / 2, rep["mean_ratio_A_over_B"], z))
        if abs(rep["mean_ratio_A_over_B"] - 1) > 0.01 or abs(z) > 4:
            flags.add("warn", "ref-AB-bias", "%s: reference seeds disagree in mean (A/B %.4f, z %.1f)" % (sc, rep["mean_ratio_A_over_B"], z))
        if A.max() > 50 * np.quantile(A, 0.999):
            flags.add("warn", "ref-fireflies", "%s: refA max %.2f vs p99.9 %.2f" % (sc, A.max(), np.quantile(A, 0.999)))
        rep["ab_max_pixel_ratio"] = float(np.max(np.abs(A - B).sum(-1) / np.maximum(ref.sum(-1), 1e-9)))
        if "refA.id" in imgs:
            idv = imgs["refA.id"][:, :, 0]
            cls = classes_of(a, sc)
            rep["id_values_max"] = float(idv.max())
            au = region_audit(idv)
            rep["region_audit"] = au
            n3 = neigh_stack(idv)
            interior = (np.abs(idv - np.rint(idv)) < 1e-3) & (n3.max(0) - n3.min(0) < 1e-3)  # blends can hit integers exactly
            present = sorted(set(np.rint(idv[interior]).astype(int).tolist()))
            rep["ids_present"] = present
            miss = [k for k in cls if int(k) not in present]
            extra = [k for k in present if str(k) not in cls and k != 0]
            print("  id pass: ids present %s, classes.json %s, region audit %s" % (present, sorted(cls), au))
            if miss or extra:
                flags.add("warn" if extra else "info", "id-classes", "%s: classes.json ids with no 3x3-interior pixel %s (tiny or hidden), ids not in classes.json %s" % (sc, miss, extra), missing=miss, extra=extra)
            if au["ghost_blend_pixels"]:
                flags.add("info", "region-ghosts", "%s: %d edge pixels pass the 0.02 near-integer test but have no pixel of that id nearby (blend mislabel)" % (sc, au["ghost_blend_pixels"]), **au)
            m = regions(ref, idv, cls)
            rep["regions"] = {k: {"pixels": int(v.sum()), "ab_floor_l2": rel_l2(A, B, v)} for k, v in m.items()}
            print("  regions (pixels, A/B floor): " + ", ".join("%s %d %.3f" % (k, v["pixels"], v["ab_floor_l2"]) for k, v in rep["regions"].items()))
    return finish(a, "audit_refs", flags, {"report": report})


# ------------------------------------------------------------------------------------------------
# .br parsing and checks


class Br:
    pass


def parse_br(path, strict=True):
    """Re-implementation of the CPU scene grammar. Returns Br with numpy arrays and a list of problems."""
    b = Br()
    b.path, b.problems = str(path), []
    b.surface_bounces = None
    b.cam, b.world, b.mats, b.mat_order, b.lights = None, None, {}, [], []
    tri_m, tri_v = [], []
    counts = {}
    for ln, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.split("#", 1)[0]
        t = line.split()
        if not t:
            continue
        k, rest = t[0], t[1:]
        counts[k] = counts.get(k, 0) + 1

        def bad(msg):
            b.problems.append("line %d: %s" % (ln, msg))

        try:
            if k == "camera":
                if b.cam is not None:
                    bad("second camera record (the CPU renderer reports a duplicate camera record)")
                    continue
                v = list(map(float, rest))
                if len(v) != 10:
                    bad("camera needs 10 numbers, has %d" % len(v))
                    continue
                b.cam = v
            elif k == "surface_bounces":
                if counts[k] > 1 or len(rest) != 3 or not all(
                        n.isascii() and n.isdecimal() and int(n) <= 1024 for n in rest):
                    bad("invalid surface bounce limits")
                else:
                    b.surface_bounces = list(map(int, rest))
            elif k == "world":
                v = list(map(float, rest))
                if len(v) != 3:
                    bad("world needs 3 numbers")
                b.world = v
            elif k == "mat":
                v = list(map(float, rest[1:]))
                if len(rest) != 4:
                    bad("mat needs name + 3 numbers")
                    continue
                if rest[0] in b.mats:
                    bad("duplicate material %s" % rest[0])
                if min(v) < 0 or max(v) > 1:
                    bad("material %s outside [0,1]: %s" % (rest[0], v))
                b.mats[rest[0]] = v
                b.mat_order.append(rest[0])
            elif k == "tri":
                if len(rest) == 20 and rest[10] == "n":
                    ns = np.array(rest[11:], dtype=float).reshape(3, 3)
                    if not np.isfinite(ns).all() or (np.linalg.norm(ns, axis=1) == 0).any():
                        bad("invalid corner normal")
                    rest = rest[:10]
                if len(rest) != 10:
                    bad("tri needs mat + 9 numbers, has %d tokens" % len(rest))
                    continue
                if rest[0] not in b.mats:
                    bad("unknown material %s" % rest[0])
                    continue
                tri_m.append(rest[0])
                tri_v.append(list(map(float, rest[1:])))
            elif k == "point":
                v = list(map(float, rest))
                if len(v) != 6:
                    bad("point needs 6 numbers")
                    continue
                b.lights.append(v)
            else:
                bad("unknown record %r" % k)
        except ValueError as e:
            bad("unparsable number (%s)" % e)
    b.counts = counts
    idx = {n: i for i, n in enumerate(b.mat_order)}
    b.tri_mat = np.array([idx[m] for m in tri_m], dtype=np.int32)
    b.tri = np.array(tri_v, dtype=np.float64).reshape(-1, 3, 3)
    b.mat_rgb = np.array([b.mats[n] for n in b.mat_order], dtype=np.float64).reshape(-1, 3)
    b.lights = np.array(b.lights, dtype=np.float64).reshape(-1, 6)
    if b.cam is None:
        b.problems.append("missing camera")
    else:
        if not (0 < b.cam[9] < 180):
            b.problems.append("fov %g outside (0,180)" % b.cam[9])
        fw = np.array(b.cam[3:6]) - np.array(b.cam[0:3])
        up = np.array(b.cam[6:9])
        if np.linalg.norm(np.cross(fw, up)) <= 1e-12 * max(1, np.linalg.norm(fw) * np.linalg.norm(up)):
            b.problems.append("camera up parallel to view direction")
    if b.world is not None and min(b.world) < 0:
        b.problems.append("negative world")
    if len(b.lights) and b.lights[:, 3:].min() < 0:
        b.problems.append("negative light intensity")
    if not np.isfinite(b.tri).all():
        b.problems.append("non-finite triangle coordinates")
    return b


def tri_area(tri):
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def br_stats(b):
    area = tri_area(b.tri) if len(b.tri) else np.zeros(0)
    out = {"tris": int(len(b.tri)), "mats": len(b.mats), "lights": int(len(b.lights)), "counts": b.counts,
           "degenerate_tris": int((area <= 0).sum()), "tiny_tris(<1e-9)": int((area < 1e-9).sum()),
           "mats_unused": [n for i, n in enumerate(b.mat_order) if not np.any(b.tri_mat == i)],
           "world": b.world, "camera": b.cam, "surface_bounces": b.surface_bounces, "problems": b.problems}
    if len(b.tri):
        out["bbox_lo"], out["bbox_hi"] = b.tri.reshape(-1, 3).min(0).tolist(), b.tri.reshape(-1, 3).max(0).tolist()
        out["total_area"] = float(area.sum())
    return out


def canon_tris(b, dec=5):
    """Canonical multiset key per triangle: sorted rounded vertices (winding-free, two-sided) + material colour."""
    if not len(b.tri):
        return np.zeros((0, 12))
    v = np.round(b.tri, dec)
    keys = np.array([sorted(map(tuple, t)) for t in v.tolist()]).reshape(-1, 9)
    col = np.round(b.mat_rgb[b.tri_mat], 6)
    full = np.concatenate([keys, col], 1)
    return full[np.lexsort(full.T[::-1])]


def br_diff(x, y):
    cx, cy = canon_tris(x), canon_tris(y)
    from collections import Counter

    kx, ky = Counter(map(tuple, cx.tolist())), Counter(map(tuple, cy.tolist()))
    only_x, only_y = kx - ky, ky - kx
    d = {"tris_a": len(cx), "tris_b": len(cy), "only_a": sum(only_x.values()), "only_b": sum(only_y.values())}
    for tag, cnt in (("only_a", only_x), ("only_b", only_y)):
        if cnt:
            arr = np.array(list(cnt), dtype=np.float64)
            tri = arr[:, :9].reshape(-1, 3, 3)
            d[tag + "_area"] = float(tri_area(tri).sum())
            d[tag + "_bbox"] = [tri.reshape(-1, 3).min(0).tolist(), tri.reshape(-1, 3).max(0).tolist()]
            d[tag + "_colors"] = sorted({tuple(c) for c in arr[:, 9:].tolist()})[:6]
    gx, gy = Counter(map(tuple, cx[:, :9].tolist())), Counter(map(tuple, cy[:, :9].tolist()))
    d["geometry_only_a"], d["geometry_only_b"] = sum((gx - gy).values()), sum((gy - gx).values())
    d["camera_max_abs_delta"] = float(np.max(np.abs(np.array(x.cam) - np.array(y.cam)))) if x.cam and y.cam else None
    d["world_max_abs_delta"] = float(np.max(np.abs(np.array(x.world or [0] * 3) - np.array(y.world or [0] * 3))))
    lx = np.round(x.lights, 6)[np.lexsort(np.round(x.lights, 6).T)] if len(x.lights) else x.lights
    ly = np.round(y.lights, 6)[np.lexsort(np.round(y.lights, 6).T)] if len(y.lights) else y.lights
    d["surface_bounces_equal"] = x.surface_bounces == y.surface_bounces
    d["lights_equal"] = bool(lx.shape == ly.shape and np.allclose(lx, ly, atol=1e-6))
    d["bytes_identical"] = sha(x.path) == sha(y.path)
    d["equivalent"] = bool(d["only_a"] == 0 and d["only_b"] == 0 and (d["camera_max_abs_delta"] or 0) < 1e-5 and d["world_max_abs_delta"] < 1e-6 and d["lights_equal"] and d["surface_bounces_equal"])
    return d


def run_dirs(a):
    """--runs name[,name]; each name -> <work>/out/<name> unless name=dir given."""
    out = {}
    for tok in (a.runs or "before").split(","):
        n, _, d = tok.partition("=")
        out[n] = Path(d) if d else Path(a.work) / "out" / n
    return out


def cmd_br_check(a):
    flags, rep = Flags(), {}
    for tag, d in run_dirs(a).items():
        for sc in scenes_of(a):
            p = d / (sc + ".br")
            if not p.exists():
                flags.add("error", "br-missing", "%s/%s.br not found" % (tag, sc))
                continue
            b = parse_br(p)
            st = rep["%s/%s" % (tag, sc)] = br_stats(b)
            st["sha256"] = sha(p)[:16]
            print("%s/%s: %d tris %d mats %d lights, degenerate %d, unused mats %s, world %s" % (tag, sc, st["tris"], st["mats"], st["lights"], st["degenerate_tris"], st["mats_unused"], st["world"]))
            for pr in b.problems[:5]:
                flags.add("error", "br-parse", "%s/%s: %s" % (tag, sc, pr))
            if st["degenerate_tris"]:
                flags.add("info", "br-degenerate", "%s/%s: %d zero-area triangles (the CPU renderer drops them silently)" % (tag, sc, st["degenerate_tris"]))
            if st["mats_unused"]:
                flags.add("info", "br-unused-mat", "%s/%s: unused materials %s" % (tag, sc, st["mats_unused"]))
            if not st["lights"]:
                flags.add("warn", "br-no-lights", "%s/%s: no point lights" % (tag, sc))
    if a.against:
        ta, tb = a.against.split(",")
        da, db = run_dirs(a)[ta], run_dirs(a)[tb]
        for sc in scenes_of(a):
            d = br_diff(parse_br(da / (sc + ".br")), parse_br(db / (sc + ".br")))
            rep["diff %s vs %s %s" % (ta, tb, sc)] = d
            print("diff %s %s vs %s: identical-bytes %s equivalent %s tris only in a/b %d/%d (geometry-only %d/%d) cam d=%.2g" % (sc, ta, tb, d["bytes_identical"], d["equivalent"], d["only_a"], d["only_b"], d["geometry_only_a"], d["geometry_only_b"], d["camera_max_abs_delta"] or 0))
            if not d["equivalent"]:
                flags.add("warn", "br-diff", "%s: %s and %s differ (%d/%d tris differ)" % (sc, ta, tb, d["only_a"], d["only_b"]), **{k: v for k, v in d.items() if k.startswith("only")})
    return finish(a, "br_check", flags, {"report": rep})


# ------------------------------------------------------------------------------------------------
# compare


def seed_images(d, sc, seeds, pattern):
    return [load_img(str(d / pattern.format(scene=sc, seed=s)).rsplit(".", 1)[0], prefer="pfm")[0] for s in seeds]


def summarize_run(imgs, A, B, ref, masks):
    rows = []
    n = len(imgs)
    mean = np.mean(imgs, axis=0)
    if n >= 2:
        xo, xe = np.mean(imgs[0::2], axis=0), np.mean(imgs[1::2], axis=0)
    for rn, m in masks.items():
        per = [rel_l2(i, ref, m) for i in imgs]
        pair = [rel_l2(imgs[i], imgs[j], m) / math.sqrt(2) for i in range(0, n - 1, 2) for j in (i + 1,)]
        br_floor = float(np.mean(pair)) if pair else float("nan")  # per-seed noise level relative to ref
        ref_floor_mean = rel_l2(A, B, m) / 2.0
        l2m = rel_l2(mean, ref, m)
        noise_mean = math.sqrt((br_floor ** 2) / n + ref_floor_mean ** 2) if pair else float("nan")
        rows.append({"region": rn, "pixels": int(m.sum()), "l2_seed_mean": float(np.mean(per)), "l2_meanimg": l2m, "bias": bias(mean, ref, m),
                     "br_seed_noise": br_floor, "ref_noise": ref_floor_mean, "noise_in_meanimg": noise_mean,
                     "sys_l2_crossterm": cross_sys(xo, xe, A, B, m) if n >= 2 else float("nan"),
                     "l2_per_seed": per})
    return rows


def cmd_compare(a):
    flags, allrows = Flags(), []
    seeds = [int(s) for s in a.seeds.split(",")]
    runs = run_dirs(a)
    refs = a.refs or str(Path(a.work) / "refs")
    pair = a.pair.split(",") if a.pair else None
    summary = {}
    for sc in scenes_of(a):
        print("\n== %s" % sc)
        P = ref_paths(refs, sc)
        A, B = (load_img(P[k])[0] for k in ("refA", "refB"))
        idv = load_img(P["refA.id"])[0][:, :, 0]
        ref = 0.5 * (A + B)
        masks = regions(ref, idv, classes_of(a, sc))
        per = {}
        for tag, d in runs.items():
            try:
                imgs = seed_images(d, sc, seeds, a.pattern)
            except FileNotFoundError as e:
                flags.add("error", "run-missing", "%s %s: %s" % (tag, sc, e))
                continue
            if any(i.shape != ref.shape for i in imgs):
                flags.add("error", "shape", "%s %s: render shape %s vs ref %s" % (tag, sc, imgs[0].shape, ref.shape))
                continue
            if any(not np.isfinite(i).all() or (i < 0).any() for i in imgs):
                flags.add("error", "render-values", "%s %s: non-finite/negative pixels" % (tag, sc))
            if len(imgs) > 1 and any(np.array_equal(imgs[0], i) for i in imgs[1:]):
                flags.add("error", "seed-ignored", "%s %s: two seeds produce identical images" % (tag, sc))
            rows = summarize_run(imgs, A, B, ref, masks)
            per[tag] = (imgs, rows)
            g = rows[0]
            print("  %-10s all: L2/seed %.4f  L2(mean) %.4f  bias %+.4f  br-noise %.4f ref-noise %.4f  sys(crossterm) %+.4f" % (tag, g["l2_seed_mean"], g["l2_meanimg"], g["bias"], g["br_seed_noise"], g["ref_noise"], g["sys_l2_crossterm"]))
            for r in rows:
                allrows.append(dict(scene=sc, run=tag, **{k: v for k, v in r.items() if k != "l2_per_seed"}))
            for r in rows[1:]:
                if r["pixels"] >= 50 and abs(r["bias"]) > a.bias_flag and abs(r["bias"]) > 3 * r["noise_in_meanimg"]:
                    flags.add("info", "region-bias", "%s %s %s: bias %+.3f (noise %.3f)" % (sc, tag, r["region"], r["bias"], r["noise_in_meanimg"]), region=r["region"])
        summary[sc] = {t: v[1][0] for t, v in per.items()}
        if pair and all(t in per for t in pair):
            t0, t1 = pair
            d_seed = [x - y for x, y in zip(per[t1][1][0]["l2_per_seed"], per[t0][1][0]["l2_per_seed"])]
            same = all(v < 0 for v in d_seed) or all(v > 0 for v in d_seed)
            b0, b1 = per[t0][1][0], per[t1][1][0]
            rel = (b1["l2_meanimg"] - b0["l2_meanimg"]) / b0["l2_meanimg"] if b0["l2_meanimg"] else (float("inf") if b1["l2_meanimg"] else 0.0)
            print("  paired delta L2 (%s-%s) per seed %s  same-sign %s  mean-image change %+.1f%%" % (t1, t0, " ".join("%+.4f" % v for v in d_seed), same, 100 * rel))
            summary[sc]["paired"] = {"delta_per_seed": d_seed, "same_sign": same, "rel_change_meanimg": rel, "sys_before": b0["sys_l2_crossterm"], "sys_after": b1["sys_l2_crossterm"]}
            if same and np.mean(d_seed) > 0:
                flags.add("error", "regression", "%s: %s is worse than %s on every seed (%+.1f%% L2)" % (sc, t1, t0, 100 * rel), deltas=d_seed)
            if not same and any(d_seed):
                flags.add("warn", "mixed-sign", "%s: paired seed deltas change sign; difference not established" % sc, deltas=d_seed)
            if same and abs(rel) < 0.05:
                flags.add("info", "negligible-change", "%s: |change| %.1f%% < 5%%" % (sc, 100 * abs(rel)))
            r0 = {r["region"]: r for r in per[t0][1]}
            for r1 in per[t1][1]:
                x0 = r0[r1["region"]]
                if r1["pixels"] >= 50 and r1["l2_meanimg"] > x0["l2_meanimg"] * 1.10 and r1["l2_meanimg"] - x0["l2_meanimg"] > 3 * x0["noise_in_meanimg"] * 0.5:
                    flags.add("warn", "region-regression", "%s %s: L2(mean) %.4f -> %.4f" % (sc, r1["region"], x0["l2_meanimg"], r1["l2_meanimg"]), region=r1["region"])
    d = outdir(a)
    suffix = "_".join(runs)
    write_csv(d / ("compare_%s.csv" % suffix), allrows)
    print("\nregion table: %s" % (d / ("compare_%s.csv" % suffix)))
    if a.check_csv:
        theirs = {(r["scene"], r["tag"], r["region"]): r for r in csv.DictReader(open(a.check_csv))}
        worst = 0.0
        n = 0
        for r in allrows:
            t = theirs.get((r["scene"], r["run"], r["region"]))
            if t and t["l2_meanimg"] not in ("nan", ""):
                worst = max(worst, abs(float(t["l2_meanimg"]) - r["l2_meanimg"]))
                n += 1
        print("cross-check vs %s: %d common (scene,tag,region) rows, max |dL2(mean)| = %.3g" % (a.check_csv, n, worst))
        if worst > 5e-4:
            flags.add("warn", "csv-mismatch", "my L2(mean) differs from %s by up to %.3g" % (a.check_csv, worst))
    return finish(a, "compare_" + suffix, flags, {"summary": summary})


# ------------------------------------------------------------------------------------------------
# geometry: own camera + rasterizer against a Cycles render of the same .blend


def cam_basis(cam):
    eye, tgt, up = (np.array(cam[i : i + 3], dtype=np.float64) for i in (0, 3, 6))
    fw = tgt - eye
    fw /= np.linalg.norm(fw)
    rt = np.cross(fw, up)
    rt /= np.linalg.norm(rt)
    return eye, fw, rt, np.cross(rt, fw)


def raster(b, W, H, ss=4, shift=(0.0, 0.0), fov_scale=1.0, cam=None):
    """Z-buffer at ss*ss sub-pixel samples. Returns dict(z[H*ss,W*ss] camera-space depth (inf = miss), tri index)."""
    cam = cam or b.cam
    eye, fw, rt, upv = cam_basis(cam)
    th = math.tan(math.radians(cam[9]) / 2) * fov_scale
    tw = th * W / H
    d = b.tri - eye
    zc, xc, yc = d @ fw, d @ rt, d @ upv  # (N,3)
    HH, WW = H * ss, W * ss
    zbuf = np.full((HH, WW), np.inf)
    tid = np.full((HH, WW), -1, dtype=np.int32)
    near = 1e-4
    clipped = 0
    for i in range(len(b.tri)):
        poly = [(xc[i, j], yc[i, j], zc[i, j]) for j in range(3)]
        if all(p[2] >= near for p in poly):
            tris = [poly]
        elif all(p[2] < near for p in poly):
            continue
        else:
            clipped += 1
            out = []
            for k in range(3):
                p, q = poly[k], poly[(k + 1) % 3]
                if p[2] >= near:
                    out.append(p)
                if (p[2] >= near) != (q[2] >= near):
                    t = (near - p[2]) / (q[2] - p[2])
                    out.append(tuple(p[c] + t * (q[c] - p[c]) for c in range(3)))
            tris = [[out[0], out[k], out[k + 1]] for k in range(1, len(out) - 1)]
        for t in tris:
            x = np.array([(p[0] / p[2] / tw + 1) * 0.5 * W for p in t]) + shift[0]
            y = np.array([(1 - p[1] / p[2] / th) * 0.5 * H for p in t]) + shift[1]
            iz = np.array([1.0 / p[2] for p in t])
            x0, x1 = int(max(0, math.floor(x.min() * ss - 0.5))), int(min(WW - 1, math.ceil(x.max() * ss - 0.5)))
            y0, y1 = int(max(0, math.floor(y.min() * ss - 0.5))), int(min(HH - 1, math.ceil(y.max() * ss - 0.5)))
            if x0 > x1 or y0 > y1:
                continue
            den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(den) < 1e-12:
                continue
            gx = (np.arange(x0, x1 + 1) + 0.5) / ss
            gy = (np.arange(y0, y1 + 1) + 0.5) / ss
            X, Y = np.meshgrid(gx, gy)
            l0 = ((y[1] - y[2]) * (X - x[2]) + (x[2] - x[1]) * (Y - y[2])) / den
            l1 = ((y[2] - y[0]) * (X - x[2]) + (x[0] - x[2]) * (Y - y[2])) / den
            l2 = 1 - l0 - l1
            inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
            if not inside.any():
                continue
            z = 1.0 / np.where(inside, l0 * iz[0] + l1 * iz[1] + l2 * iz[2], 1.0)
            zs = zbuf[y0 : y1 + 1, x0 : x1 + 1]
            win = inside & (z < zs)
            zs[win] = z[win]
            tid[y0 : y1 + 1, x0 : x1 + 1][win] = i
    return {"z": zbuf, "tid": tid, "clipped": clipped}


def pool(a, ss):
    H, W = a.shape[0] // ss, a.shape[1] // ss
    return a.reshape(H, ss, W, ss, *a.shape[2:]).mean(axis=(1, 3))


def raster_products(b, W, H, ss=4, **kw):
    r = raster(b, W, H, ss, **kw)
    hit = np.isfinite(r["z"])
    cover = pool(hit.astype(np.float64), ss)
    zc = np.where(hit, r["z"], 0.0)
    cnt = pool(hit.astype(np.float64), ss)
    depth = pool(zc, ss) / np.maximum(cnt, 1e-12)
    col = np.zeros(hit.shape + (3,))
    col[hit] = b.mat_rgb[b.tri_mat[r["tid"][hit]]]
    color = pool(col, ss) / np.maximum(cnt, 1e-12)[..., None]
    return dict(cover=cover, depth=np.where(cnt > 0, depth, np.nan), color=color, clipped=r["clipped"])


BPY_STAGE = r'''
import bpy, json, sys
a = sys.argv[sys.argv.index("--") + 2:]
out, spp, seed, threads = a[0], int(a[1]), int(a[2]), int(a[3])
s = bpy.context.scene
s.render.film_transparent = True
vl = s.view_layers[0]
vl.use_pass_z = True
vl.use_pass_diffuse_color = True
s.cycles.samples, s.cycles.seed = spp, seed
s.cycles.use_denoising = False
s.cycles.use_adaptive_sampling = False
s.render.threads_mode, s.render.threads = "FIXED", threads
if hasattr(s.render.image_settings, "media_type"):
    s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
s.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
s.render.image_settings.color_depth = "32"
s.render.filepath = out + ".exr"
cam = s.camera
meta = {"res": [s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage],
        "lens": cam.data.lens, "sensor_width": cam.data.sensor_width, "sensor_height": cam.data.sensor_height, "sensor_fit": cam.data.sensor_fit,
        "shift": [cam.data.shift_x, cam.data.shift_y], "clip": [cam.data.clip_start, cam.data.clip_end], "type": cam.data.type,
        "matrix_world": [list(r) for r in cam.matrix_world], "parent": cam.parent.name if cam.parent else None,
        "view_transform": s.view_settings.view_transform, "film_filter": [s.cycles.pixel_filter_type, s.cycles.filter_width]}
bpy.ops.render.render(write_still=True)
open(out + ".meta.json", "w").write(json.dumps(meta))
print("parity-stage: done", out)
'''


def run_blender_stage(a, blend, out, spp, tag):
    stage = outdir(a) / "bpy_stage.py"
    stage.write_text(BPY_STAGE)
    cmd = ["blender", "-b", str(blend), "--python-exit-code", "1", "-P", str(stage), "--", "stage", str(out), str(spp), str(a.seed), str(a.threads)]
    lock = a.lock
    import fcntl
    from contextlib import nullcontext
    log = Path(str(out) + ".log")
    t0 = time.perf_counter()
    with (open(lock, "a") if lock else nullcontext()) as guard, open(log, "wb") as fh:
        if guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
        fh.write((" ".join(cmd) + "\n").encode())
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    print("  blender stage %s rc=%d wall (incl. lock wait) %.1fs log %s" % (tag, rc, time.perf_counter() - t0, log))
    return rc


def find_chan(ch, *needles, ext=None):
    for k in ch:
        if all(n in k for n in needles) and (ext is None or k.endswith(ext)):
            return k
    return None


def cmd_geom(a):
    flags, rep = Flags(), {}
    d = outdir(a)
    for tag, rdir in run_dirs(a).items():
        for sc in scenes_of(a):
            print("\n== geom %s/%s" % (tag, sc))
            br = parse_br(rdir / (sc + ".br"))
            blend = Path(a.blend_dir or Path(a.work) / "scenes") / (sc + ".blend")
            prefix = d / "passes" / (sc + ".s%d" % a.seed)
            prefix.parent.mkdir(exist_ok=True)
            if not Path(str(prefix) + ".exr").exists() or a.rerender:
                if run_blender_stage(a, blend, prefix, a.pass_spp, sc):
                    flags.add("error", "blender-stage", "%s: blender pass render failed" % sc)
                    continue
            ch, _ = read_exr(str(prefix) + ".exr")
            meta = json.loads(Path(str(prefix) + ".meta.json").read_text())
            kz, kd, ka = find_chan(ch, "Depth") or find_chan(ch, "Z"), find_chan(ch, "DiffCol") or find_chan(ch, "Diffuse Color"), find_chan(ch, "Combined")
            if not (kz and kd and ka):
                flags.add("error", "passes-missing", "%s: channels %s" % (sc, sorted(ch)))
                continue
            def get(k, n):
                v = np.asarray(ch[k], dtype=np.float64)
                return v if v.ndim == 3 else v[:, :, None]
            Z = get(kz, 1)[:, :, 0]
            DC = get(kd, 3)[:, :, :3]
            AL = get(ka, 4)[:, :, 3]
            H, W = Z.shape
            if [W, H] != meta["res"][:2] or meta["res"][2] != 100:
                flags.add("error", "res", "%s: pass %dx%d vs scene res %s" % (sc, W, H, meta["res"]))
            # independent vfov from raw Blender camera data
            sw, sh, fit, lens = meta["sensor_width"], meta["sensor_height"], meta["sensor_fit"], meta["lens"]
            aspect = W / H
            fit_h = fit == "HORIZONTAL" or (fit == "AUTO" and aspect >= 1)
            tan_h = (sw / 2 / lens) if fit_h else (sh / 2 / lens) * aspect
            tan_v = tan_h / aspect
            vf = math.degrees(2 * math.atan(tan_v))
            rep.setdefault("%s/%s" % (tag, sc), {})["vfov_from_blender_camera"] = vf
            rep["%s/%s" % (tag, sc)]["vfov_in_br"] = br.cam[9]
            rep["%s/%s" % (tag, sc)]["shift"] = meta["shift"]
            print("  vfov blender-derived %.6f deg, in .br %.6f (delta %.2e); shift %s; .br tris %d" % (vf, br.cam[9], br.cam[9] - vf, meta["shift"], len(br.tri)))
            if abs(br.cam[9] - vf) > 1e-3:
                flags.add("error", "vfov", "%s/%s: .br fov %.4f vs independent %.4f" % (tag, sc, br.cam[9], vf))
            if any(abs(v) > 0 for v in meta["shift"]):
                flags.add("error", "cam-shift", "%s/%s: camera shift %s is not representable in .br" % (tag, sc, meta["shift"]))
            # camera pose: Blender world matrix vs .br eye/forward/up
            M = np.array(meta["matrix_world"])
            eye_b, fw_b, up_b = M[:3, 3], -M[:3, 2] / np.linalg.norm(M[:3, 2]), M[:3, 1] / np.linalg.norm(M[:3, 1])
            e, fw, rt, up = cam_basis(br.cam)
            pose = {"eye": float(np.linalg.norm(e - eye_b)), "fwd_deg": math.degrees(math.acos(np.clip(fw @ fw_b, -1, 1))), "up_deg": math.degrees(math.acos(np.clip(up @ up_b, -1, 1)))}
            rep["%s/%s" % (tag, sc)]["pose_delta"] = pose
            print("  camera pose delta: eye %.2e, forward %.3f deg, up %.3f deg" % (pose["eye"], pose["fwd_deg"], pose["up_deg"]))
            if pose["eye"] > 1e-4 or pose["fwd_deg"] > 0.01 or pose["up_deg"] > 0.01:
                flags.add("error", "cam-pose", "%s/%s: camera pose differs from Blender world matrix" % (tag, sc), **pose)
            # rasterize with own camera, scan sub-pixel shift and fov scale for convention errors
            best = None
            scan = []
            for dx, dy, fs in [(0, 0, 1.0), (0.5, 0, 1.0), (-0.5, 0, 1.0), (0, 0.5, 1.0), (0, -0.5, 1.0), (0, 0, 0.99), (0, 0, 1.01)]:
                R = raster_products(br, W, H, ss=a.ss, shift=(dx, dy), fov_scale=fs)
                err = float(np.abs(R["cover"] - AL).mean())
                scan.append(((dx, dy, fs), err))
                if (dx, dy, fs) == (0, 0, 1.0):
                    R0, e0 = R, err
            bestk = min(scan, key=lambda t: t[1])
            rep["%s/%s" % (tag, sc)]["coverage_scan"] = [[list(k), v] for k, v in scan]
            print("  coverage |dalpha| mean %.5f at (0,0,1.0); best of scan %s = %.5f" % (e0, bestk[0], bestk[1]))
            if bestk[0] != (0, 0, 1.0) and bestk[1] < 0.8 * e0:
                flags.add("error", "projection-offset", "%s/%s: silhouette fits better at shift/fov %s than at nominal" % (tag, sc, bestk[0]), scan=[[list(k), v] for k, v in scan])
            cover_ref, cover_me = AL, R0["cover"]
            mism = int((np.abs(cover_ref - cover_me) > 0.5).sum())
            iou = float(np.sum((cover_ref > 0.5) & (cover_me > 0.5)) / max(1, np.sum((cover_ref > 0.5) | (cover_me > 0.5))))
            rep["%s/%s" % (tag, sc)].update(coverage_mean_abs=e0, coverage_mismatch_px=mism, silhouette_iou=iou)
            print("  silhouette IoU %.5f, pixels with |coverage diff|>0.5: %d" % (iou, mism))
            if iou < 0.995 or mism > 0.002 * W * H:
                flags.add("warn" if iou > 0.98 else "error", "silhouette", "%s/%s: silhouette IoU %.4f, %d px differ by >0.5 coverage" % (tag, sc, iou, mism), iou=iou, mism=mism)
            # interior masks: full coverage in both, no depth discontinuity in my own raster
            dep = R0["depth"]
            n9 = neigh_stack(np.where(np.isfinite(dep), dep, 1e9))
            smooth = (n9.max(0) / np.maximum(n9.min(0), 1e-9) < 1.02) & (neigh_stack(cover_ref).min(0) > 0.999) & (neigh_stack(cover_me).min(0) > 0.999)
            rep["%s/%s" % (tag, sc)]["interior_pixels"] = int(smooth.sum())
            if smooth.sum() > 20:
                rz = np.abs(Z[smooth] - dep[smooth]) / dep[smooth]
                rep["%s/%s" % (tag, sc)]["depth_rel_err"] = {"mean": float(rz.mean()), "p99": float(np.quantile(rz, 0.99)), "max": float(rz.max())}
                print("  depth (interior %d px): mean rel err %.2e, p99 %.2e, max %.2e" % (smooth.sum(), rz.mean(), np.quantile(rz, 0.99), rz.max()))
                if np.quantile(rz, 0.99) > 5e-3:
                    flags.add("error", "depth", "%s/%s: Cycles Z vs own raster depth p99 rel err %.3g" % (tag, sc, np.quantile(rz, 0.99)))
                # Depth alone does not exclude coplanar material boundaries. Track those
                # separately, since Cycles and the regular subpixel grid mix them differently.
                color = R0["color"]
                flat = smooth & np.logical_and.reduce([
                    np.ptp(neigh_stack(color[:, :, k]), axis=0) < 1e-7 for k in range(3)
                ])
                delta = np.abs(DC - color)
                boundaries = smooth & ~flat
                report = rep["%s/%s" % (tag, sc)]
                report["material_boundary_pixels"] = int(boundaries.sum())
                report["boundary_color_mismatches"] = int((delta[boundaries].max(axis=1) > 0.01).sum())
                report["flat_color_pixels"] = int(flat.sum())
                print("  material boundaries: %d of %d differ by >0.01" %
                      (report["boundary_color_mismatches"], report["material_boundary_pixels"]))
                if flat.sum() < 20:
                    flags.add("warn", "color-coverage", "%s/%s: too few constant material interiors" % (tag, sc))
                else:
                    cd = np.abs(DC[flat] - R0["color"][flat])
                    bad = cd.max(1) > 0.01
                    rep["%s/%s" % (tag, sc)]["color_abs_err"] = {"mean": float(cd.mean()), "max": float(cd.max()), "bad_px": int(bad.sum())}
                    print("  colour DiffCol vs .br material (interior): mean abs %.2e, max %.3f, px off by >0.01: %d" % (cd.mean(), cd.max(), bad.sum()))
                    if bad.sum() > 0.005 * flat.sum():
                        ys, xs = np.nonzero(flat)
                        ex = [[int(xs[i]), int(ys[i]), DC[flat][i].round(3).tolist(), R0["color"][flat][i].round(3).tolist()] for i in np.nonzero(bad)[0][:3]]
                        flags.add("error", "colour", "%s/%s: %d interior pixels where Cycles diffuse colour != .br material colour" % (tag, sc, bad.sum()), examples=ex)
            np.savez_compressed(d / "passes" / ("%s.%s.npz" % (tag, sc)), cover_cycles=cover_ref, cover_mine=cover_me, z_cycles=Z, z_mine=dep, diffcol_cycles=DC, diffcol_br=R0["color"])
    return finish(a, "geom", flags, {"report": rep})


# ------------------------------------------------------------------------------------------------


def cmd_all(a):
    rc = 0
    for f in (cmd_audit_refs, cmd_br_check, cmd_compare):
        rc |= f(a)
    return rc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["audit-refs", "br-check", "compare", "geom", "all"])
    p.add_argument("--work", default=DEFAULT_WORK)
    p.add_argument("--out", help="evidence dir (default <work>/parity)")
    p.add_argument("--refs", help="dir with <scene>.refA/.refB/.refA.id .exr/.pfm (default <work>/refs)")
    p.add_argument("--exr-refs", help="dir with the authoritative raw .exr when --refs only has PFM (e.g. a handoff bundle)")
    p.add_argument("--scenes")
    p.add_argument("--runs", default="before", help="name[=dir],... run dirs hold <scene>.br and <scene>.br.s<seed>.pfm (default <work>/out/<name>)")
    p.add_argument("--pair", help="before,after tag pair for paired deltas")
    p.add_argument("--against", help="tagA,tagB: canonical .br diff (br-check)")
    p.add_argument("--seeds", default="1,2,3,4")
    p.add_argument("--pattern", default="{scene}.br.s{seed}.pfm")
    p.add_argument("--check-csv", help="compare my numbers with an existing fidelity.py compare CSV")
    p.add_argument("--bias-flag", type=float, default=0.10)
    p.add_argument("--blend-dir")
    p.add_argument("--pass-spp", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ss", type=int, default=4, help="raster sub-samples per pixel axis")
    p.add_argument("--lock", help="flock file for Blender work ('' disables)")
    p.add_argument("--rerender", action="store_true")
    a = p.parse_args()
    if a.lock is None:
        a.lock = str(Path(a.work) / "render.lock")
    sys.exit({"audit-refs": cmd_audit_refs, "br-check": cmd_br_check, "compare": cmd_compare, "geom": cmd_geom, "all": cmd_all}[a.cmd](a))


if __name__ == "__main__":
    main()
