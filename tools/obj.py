#!/usr/bin/env python3
"""Wavefront OBJ -> .br scene converter (standalone, stdlib only).

Usage: python3 tools/obj.py in.obj out.br [--eye X Y Z] [--target X Y Z] [--up X Y Z]
           [--fov DEG] [--world R G B] [--light X Y Z R G B]...

Polygons are fan-triangulated; usemtl/mtllib Kd give diffuse colours (default 0.8).
OBJ has no camera/world/lights: camera auto-frames the bounding box from +Z unless
given; world defaults to 0.5 grey; --light is a point light (radiant intensity W/sr).
Format: see export_blender.py.
"""
import argparse
import math
import os
import sys
from urllib.parse import quote


def safe(n):
    return quote(n, safe="") or "_"


def fmt(*v):
    return " ".join("%.9g" % x for x in v)


def read_mtl(path, kd):
    cur = None
    try:
        fh = open(path)
    except OSError:
        print("obj.py: warning: cannot open mtl %s" % path, file=sys.stderr)
        return
    with fh:
        for ln in fh:
            w = ln.split("#")[0].split()
            if len(w) >= 2 and w[0] == "newmtl":
                cur = safe(" ".join(w[1:]))
                kd.setdefault(cur, (0.8, 0.8, 0.8))
            elif cur and w and w[0] == "Kd" and len(w) >= 4:
                kd[cur] = tuple(float(x) for x in w[1:4])


def convert(src, dst, eye=None, target=None, up=(0, 1, 0), fov=40.0, world=(0.5, 0.5, 0.5), lights=()):
    if not 0 < fov < 180:
        raise ValueError("fov must be between 0 and 180 degrees")
    verts, kd, tris, cur = [], {}, [], "default"
    kd["default"] = (0.8, 0.8, 0.8)
    base = os.path.dirname(os.path.abspath(src))
    with open(src) as fh:
        for no, ln in enumerate(fh, 1):
            w = ln.split("#")[0].split()
            if not w:
                continue
            if w[0] == "v":
                if len(w) < 4:
                    raise ValueError("%s:%d: incomplete vertex" % (src, no))
                verts.append(tuple(float(x) for x in w[1:4]))
            elif w[0] == "mtllib":
                for name in w[1:]:
                    read_mtl(os.path.join(base, name), kd)
            elif w[0] == "usemtl":
                cur = safe(" ".join(w[1:]))
                kd.setdefault(cur, (0.8, 0.8, 0.8))
            elif w[0] == "f":
                idx = []
                for tok in w[1:]:
                    i = int(tok.split("/")[0])
                    i = i - 1 if i > 0 else len(verts) + i
                    if not 0 <= i < len(verts):
                        raise ValueError("%s:%d: bad vertex index %s" % (src, no, tok))
                    idx.append(i)
                if len(idx) < 3:
                    raise ValueError("%s:%d: face with <3 vertices" % (src, no))
                for k in range(1, len(idx) - 1):
                    tris.append((cur, idx[0], idx[k], idx[k + 1]))
    if not tris:
        raise ValueError("no faces in " + src)
    lo = [min(v[i] for v in verts) for i in range(3)]
    hi = [max(v[i] for v in verts) for i in range(3)]
    ctr = [(a + b) / 2 for a, b in zip(lo, hi)]
    rad = max(math.dist(lo, hi) / 2, 1e-6)
    target = tuple(target) if target else tuple(ctr)
    if eye is None:
        d = rad / math.sin(math.radians(fov) / 2) * 1.05
        eye = (target[0], target[1], target[2] + d)
    out = ["# converted from %s" % os.path.basename(src),
           "camera " + fmt(*eye, *target, *up, fov), "world " + fmt(*world)]
    used = []
    for t in tris:
        if t[0] not in used:
            used.append(t[0])
    out += ["mat %s %s" % (n, fmt(*kd[n])) for n in used]
    out += ["tri %s %s" % (t[0], fmt(*[c for i in t[1:] for c in verts[i]])) for t in tris]
    out += ["point " + fmt(*l) for l in lights]
    tmp = dst + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(out) + "\n")
    os.replace(tmp, dst)
    return len(tris), len(used)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--eye", type=float, nargs=3)
    p.add_argument("--target", type=float, nargs=3)
    p.add_argument("--up", type=float, nargs=3, default=(0, 1, 0))
    p.add_argument("--fov", type=float, default=40.0)
    p.add_argument("--world", type=float, nargs=3, default=(0.5, 0.5, 0.5))
    p.add_argument("--light", type=float, nargs=6, action="append", default=[],
                   metavar=("X", "Y", "Z", "R", "G", "B"))
    a = p.parse_args(argv)
    try:
        n, m = convert(a.input, a.output, a.eye, a.target, a.up, a.fov, a.world, a.light)
    except (OSError, ValueError) as e:
        sys.exit("obj.py: error: %s" % e)
    print("obj.py: %d tris, %d mats, %d lights -> %s" % (n, m, len(a.light), a.output))


if __name__ == "__main__":
    main()
