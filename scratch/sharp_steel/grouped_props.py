#!/usr/bin/env python3
"""Public CLI properties for --grouped-lights with sharp principled panels among other lights (scratch).

Scenes mix analytic lights in fixed scene order, so groups of four hold sharp rectangles and ellipses together
with points, spots and broad panels before and after them. Every check uses public images only:

  full      the whole scene, rendered by any command prefix (CPU exhaustive, CUDA or Metal exhaustive, or
            "... --grouped-lights"); same master seed on every path.
  singles   each light alone in the otherwise identical scene. Direct light on one floor under a black world is
            linear in the lights, so the per-seed sum of singles is an independent estimate of the full image
            (the additive reference). A path that double counts or drops a light in selection or fallback
            fails against it.
  scale     a light at power x and at power 1 alone: the images must scale by x exactly (overflow fallback),
            and no frame may hold non-finite pixels (counted, not aborted on).

  python3 -I grouped_props.py list
  python3 -I grouped_props.py render OUT.json --renderer "CMD ..." --label NAME [--singles] [--only G]
                                     [--match RE] [--spp 256] [--seeds 4] [--seed N]
  python3 -I grouped_props.py check RUN.json                      # full vs own singles, scale, non-finite
  python3 -I grouped_props.py additive SINGLES.json FULL.json     # B's full images vs A's summed singles
  python3 -I vndf_props.py compare A.json B.json                  # same cases on two paths

Groups: mix (8 lights, two full groups) and mix9 (a partial third group) at r .001 .05 .1 .3 .5 on the steel
floor and at .05 .1 on a tinted metallic .37 floor; occl (a bar over part of the sharp strip and one point);
huge (a sharp strip or a point at power 1e30 vs 1). Flags use the panel_parity REL 2 % and Z 5.
"""
import argparse
import json
import math
from pathlib import Path
import random
import re
import shlex
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steel_roughness_diag as D  # noqa: E402
import vndf_props as P  # noqa: E402

W, H = D.W, D.H
TINT = (0.8, 0.45, 0.2)
HUGE = 1e30


def lights(power_of=None):
    """name -> scene record; power_of maps a name to a power multiplier."""
    k = (power_of or {}).get
    strip_p = P.STRIP_L * math.pi * P.length(D.cross(D.U, P.STRIP_V))

    def area(kind, c, u, v, p):
        return "%s %s %s %s %s" % (kind, P.fmt(c), P.fmt(u), P.fmt(v), P.fmt([p] * 3))
    ell_u, ell_v = P.mul(D.norm(D.U), 0.6), P.mul(D.V_DIR, 0.1)
    c_v = P.mul(D.V_DIR, 0.3)
    tiny = math.sqrt(P.bypass_area(0.05))
    out = {
        "P0": "point -1.5 1 1.5 %s" % P.fmt([3 * (k("P0") or 1)] * 3),
        "S1": "spot 0.8 0.5 1.5 1 0 0 0 1 0 0 0 -1 70 0.2 %s" % P.fmt([3 * (k("S1") or 1)] * 3),
        "A": area("area", D.CENTRE, D.U, P.STRIP_V, strip_p * (k("A") or 1)),
        "B": area("ellipse", P.add(D.CENTRE, (-0.7, 0, 0.1)), ell_u, ell_v,
                  P.STRIP_L * math.pi * P.area_of("ellipse", ell_u, ell_v) * (k("B") or 1)),
        "C": area("area", P.add(D.CENTRE, (0.7, 0, 0.2)), P.mul(D.U, 0.3), c_v,
                  P.STRIP_L * math.pi * P.length(D.cross(P.mul(D.U, 0.3), c_v)) * (k("C") or 1)),
        "P2": "point 1.2 0.2 0.8 %s" % P.fmt([2 * (k("P2") or 1)] * 3),
        "T": area("area", P.add(D.CENTRE, (0.3, 0, -0.1)), P.mul(D.norm(D.U), tiny), P.mul(D.V_DIR, tiny),
                  P.STRIP_L * math.pi * tiny * tiny * (k("T") or 1)),
        "P3": "point -0.4 -0.5 1.0 %s" % P.fmt([1.5 * (k("P3") or 1)] * 3),
        "E": area("ellipse", P.add(D.CENTRE, (0.0, 0.05, 0.3)), P.mul(D.norm(D.U), 0.2), P.mul(D.V_DIR, 0.05),
                  P.STRIP_L * math.pi * P.area_of("ellipse", P.mul(D.norm(D.U), 0.2), P.mul(D.V_DIR, 0.05)) * (k("E") or 1)),
    }
    return out


ORDER8 = ("P0", "S1", "A", "B", "C", "P2", "T", "P3")
ORDER9 = ORDER8 + ("E",)
BAR = ["mat bar 0 0 0", "tri bar -0.2 1.2 0.05 3 1.2 0.05 3 1.2 0.45", "tri bar -0.2 1.2 0.05 3 1.2 0.45 -0.2 1.2 0.45",
       "tri bar 0.9 0.15 0.3 1.5 0.15 0.3 1.5 0.25 0.3", "tri bar 0.9 0.15 0.3 1.5 0.25 0.3 0.9 0.25 0.3"]


def scene(rough, base, names, extra=(), power_of=None):
    lines = P.head(rough, 1.0 if base is D.BASE else 0.37, base)[:-1]  # no backing material needed
    rec = lights(power_of)
    return "\n".join(list(lines) + list(extra) + [rec[n] for n in names]) + "\n"


def cases():
    out = []
    for order, tag in ((ORDER8, "mix"), (ORDER9, "mix9")):
        for base, fl, rs in ((D.BASE, "steel", (0.001, 0.05, 0.10, 0.30, 0.50)), (TINT, "tint37", (0.05, 0.10))):
            for r in rs:
                out.append(dict(name=f"{tag}/{fl}/r{r:.3f}", group=tag, rough=r, order=order, base=base, extra=()))
    for r in (0.001, 0.10):
        out.append(dict(name=f"occl/steel/r{r:.3f}", group="occl", rough=r, order=ORDER8, base=D.BASE, extra=tuple(BAR)))
    for who in ("A", "P2"):
        for r in (0.001, 0.10):
            out.append(dict(name=f"huge/{who}/r{r:.3f}", group="huge", rough=r, order=ORDER8, base=D.BASE, extra=(),
                            huge=who))
    for c in out:
        c["depth"] = 2
        c["text"] = scene(c["rough"], c["base"], c["order"], c["extra"], {c["huge"]: HUGE} if c.get("huge") else None)
    return out


def frames_for(c, singles):
    """(key, scene text) pairs to render for case c."""
    out = [("full", c["text"])]
    if c.get("huge"):
        who = c["huge"]
        out += [("scaled", scene(c["rough"], c["base"], (who,), c["extra"], {who: HUGE})),
                ("unit", scene(c["rough"], c["base"], (who,), c["extra"]))]
    elif singles:
        out += [(f"single/{n}", scene(c["rough"], c["base"], (n,), c["extra"])) for n in c["order"]]
    return out


def read_pfm_counting(path):
    with open(path, "rb") as fh:
        head = [fh.readline().split() for _ in range(3)]
        if head[0] != [b"PF"] or head[1] != [str(W).encode(), str(H).encode()] or float(head[2][0]) >= 0:
            raise SystemExit(f"{path}: expected {W}x{H} little-endian RGB PFM")
        px = list(struct.iter_unpack("<fff", fh.read()))
    bad = sum(1 for p in px for v in p if not math.isfinite(v))
    return [tuple(v if math.isfinite(v) else 0.0 for v in p) for p in px], bad


def cmd_render(args):
    base = shlex.split(args.renderer)
    only = set(args.only.split(",")) if args.only else None
    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    res = dict(label=args.label, renderer=args.renderer, master_seed=master, seeds=seeds, spp=args.spp,
               size=[W, H], halves=P.HALVES, cases={})
    with tempfile.TemporaryDirectory(prefix="grouped-props-") as tmp:
        root = Path(args.keep) if args.keep else Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        for c in cases():
            if only and c["group"] not in only or args.match and not re.search(args.match, c["name"]):
                continue
            for key, text in frames_for(c, args.singles):
                name = c["name"] if key == "full" else f"{c['name']}/{key}"
                stem = name.replace("/", "_")
                sc = root / f"{stem}.br"
                sc.write_text(text)
                per, bad = [], 0
                for s in seeds:
                    frame = root / f"{stem}-{s}.pfm"
                    frame.unlink(missing_ok=True)
                    proc = subprocess.run([*base, str(sc), str(frame), str(W), str(H), str(args.spp), str(c["depth"]), str(s)],
                                          stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                                          timeout=args.timeout)
                    if proc.returncode or not frame.is_file():
                        raise SystemExit(f"{name}: renderer exited {proc.returncode}: {proc.stderr.strip()[-400:]}")
                    px, nb = read_pfm_counting(frame)
                    bad += nb
                    per.append([[float("%.9g" % x) for x in h] for h in P.half_profiles(px)])
                    if not args.keep:
                        frame.unlink()
                res["cases"][name] = dict(group=c["group"], rough=c["rough"], depth=c["depth"], key=key, nonfinite=bad,
                                          halves=per)
                m = P.stats(per)
                print(f"{args.label} {name}: E {m['E'][0]:.6g}±{m['E'][1]:.3g} nonfinite {bad}", flush=True)
    Path(args.out).write_text(json.dumps(res) + "\n")
    print(f"{args.label}: master seed {master}, {len(seeds)} x {args.spp} spp, wrote {args.out}")


def summed(cs, prefix):
    parts = [v for k, v in cs.items() if k.startswith(prefix + "/single/")]
    if not parts:
        return None
    k = len(parts[0]["halves"])
    return [[[sum(p["halves"][s][h][i] for p in parts) for i in range(H)] for h in (0, 1)] for s in range(k)], len(parts)


def scaled(per, x):
    return [[[v * x for v in h] for h in seed] for seed in per]


def cmd_check(args):
    run = json.loads(Path(args.run).read_text())
    cs = run["cases"]
    print(f"{run['label']}: {run['renderer']} master seed {run['master_seed']} ({len(run['seeds'])} x {run['spp']} spp)")
    bad = {k: v["nonfinite"] for k, v in cs.items() if v.get("nonfinite")}
    print("== non-finite pixels:", "none" if not bad else bad)
    print("== full vs own sum of singles (additive linearity, no double counting)")
    for name, c in sorted(cs.items()):
        if c["key"] == "full":
            s = summed(cs, name)
            if s:
                print(P.pair_line(f"{name} ({s[1]} lights)", P.stats(c["halves"]), P.stats(s[0]), "full", "sum"))
    print("== scale: power 1e30 alone vs power 1 alone x 1e30")
    for name, c in sorted(cs.items()):
        if c["key"] == "scaled" and name.replace("/scaled", "/unit") in cs:
            unit = cs[name.replace("/scaled", "/unit")]
            print(P.pair_line(name.rsplit("/", 1)[0], P.stats(scaled(unit["halves"], HUGE)), P.stats(c["halves"]), "1 x 1e30", "1e30"))


def cmd_additive(args):
    a, b = (json.loads(Path(p).read_text()) for p in (args.singles, args.full))
    print(f"{b['label']} full vs {a['label']} sum of singles (independent additive reference)")
    for name, c in sorted(b["cases"].items()):
        if c["key"] != "full":
            continue
        s = summed(a["cases"], name)
        if s:
            print(P.pair_line(name, P.stats(s[0]), P.stats(c["halves"]), f"{a['label']} sum", b["label"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render")
    p.add_argument("out")
    p.add_argument("--renderer", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--singles", action="store_true", help="also render each light alone")
    p.add_argument("--only")
    p.add_argument("--match")
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int)
    p.add_argument("--keep")
    p.add_argument("--timeout", type=float, default=600)
    p = sub.add_parser("check")
    p.add_argument("run")
    p = sub.add_parser("additive")
    p.add_argument("singles")
    p.add_argument("full")
    sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "list":
        for c in cases():
            print(c["name"], [k for k, _ in frames_for(c, True)])
        return
    {"render": cmd_render, "check": cmd_check, "additive": cmd_additive}[args.cmd](args)


if __name__ == "__main__":
    main()
