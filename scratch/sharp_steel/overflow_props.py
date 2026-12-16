#!/usr/bin/env python3
"""Raw-pixel overflow regression for principled direct light (public CLI only, scratch).

The same single-light scene at power 1 and at power x is rendered with the same seed, sample count and
renderer. Direct light under a black world is linear in the light's power, and a lone light keeps every
sample decision (no grouped pick among several lights), so each pixel channel must satisfy, for
T = x * pixel(power 1) computed in float64 from the raw float32 values:

  NaN             never, at any power;
  T <= F          finite and within REL_ULP of T, with F = FLT_MAX * (1 - REL_ULP);
  T >= FLT_MAX    +inf (the true answer does not fit in float32);
  in between      either, finite values within REL_ULP.

REL_ULP = 1e-4 is a float32 rounding allowance set before any run: a handful of reordered products and
the mean over spp samples, each with relative error 2^-24. It is not fitted to results.

Every case renders at spp 1 and at spp SPP, and pass or failure is reported for each sample count on its
own. A standalone spp 1 render does not use the sample mask of an spp SPP render, so its result says
nothing about which part of the SPP render failed; the report draws no such conclusion.

An unexpected +inf at spp SPP has two possible mechanisms, and both have been seen with --sample-range
replays on M4 (exhaustive rectangle r .001: all 1,152 failing channels; grouped rectangle r .1: 29,640
failing channels):
  - an individual sample whose value is beyond float32 although the pixel mean is representable
    (every exhaustive failure, and 27,707 of the grouped ones);
  - only finite samples, but a per-pixel sum above FLT_MAX while the mean is representable
    (the remaining 1,933 grouped failures).
This check sees only the final pixel, so it cannot tell these apart; per-sample replays can.

  python3 -I overflow_props.py list
  python3 -I overflow_props.py render OUT.json --renderer "CMD ..." --label NAME [--spp 16] [--seed N]
  python3 -I overflow_props.py check OUT.json

Cases: the steel strip rectangle at r 0, .001, .05, .1, .3; the strip as an ellipse at r 0, .1; a point
light at r .1; the strip at r .001 inside a medium (absorbing), all at x = 1e30 (finite answer) and
x = 5e37 (input powers still float32, bright pixels beyond it). Mixed-light scenes with huge members belong to grouped_props.py
(statistical, since the grouped pick depends on the ratio of members).
"""
import argparse
import json
import math
from pathlib import Path
import random
import shlex
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steel_roughness_diag as D  # noqa: E402
import vndf_props as P  # noqa: E402

W, H = D.W, D.H
FLT_MAX = 3.4028234663852886e38
REL_ULP = 1e-4
SCALES = (1e30, 5e37)  # 5e37: every input power stays below FLT_MAX, bright pixels do not


def cases():
    out = []
    strip_p = P.STRIP_L * math.pi * P.length(D.cross(D.U, P.STRIP_V))
    ell_p = P.STRIP_L * math.pi * P.area_of("ellipse", D.U, P.STRIP_V)

    def mk(name, rough, record, extra=()):
        out.append(dict(name=name, rough=rough, record=record, extra=list(extra)))
    for r in (0.0, 0.001, 0.05, 0.10, 0.30):
        mk(f"rect/r{r:.3f}", r, lambda k: "area %s %s %s %s" % (P.fmt(D.CENTRE), P.fmt(D.U), P.fmt(P.STRIP_V), P.fmt([strip_p * k] * 3)))
    for r in (0.0, 0.10):
        mk(f"ellipse/r{r:.3f}", r, lambda k: "ellipse %s %s %s %s" % (P.fmt(D.CENTRE), P.fmt(D.U), P.fmt(P.STRIP_V), P.fmt([ell_p * k] * 3)))
    mk("point/r0.100", 0.10, lambda k: "point 1.2 0.2 0.8 %s" % P.fmt([2.0 * k] * 3))
    mk("rect-medium/r0.001", 0.001, lambda k: "area %s %s %s %s" % (P.fmt(D.CENTRE), P.fmt(D.U), P.fmt(P.STRIP_V), P.fmt([strip_p * k] * 3)),
       ["medium -10 -10 -1 10 10 5 0 0 0 0.04 0.06 0.08 0 0"])
    return out


def scene(c, k):
    return "\n".join(P.head(c["rough"])[:-1] + c["extra"] + [c["record"](k)]) + "\n"


def raw_pfm(path):
    with open(path, "rb") as fh:
        head = [fh.readline().split() for _ in range(3)]
        if head[0] != [b"PF"] or head[1] != [str(W).encode(), str(H).encode()] or float(head[2][0]) >= 0:
            raise SystemExit(f"{path}: expected {W}x{H} little-endian RGB PFM")
        return list(struct.unpack(f"<{W * H * 3}f", fh.read()))


def classify(base, scaled, x):
    """Counts of channel outcomes for scaled vs x * base (both raw float32 lists)."""
    n = dict(nan=0, nan_base=0, bad_finite=0, want_inf_got_finite=0, want_finite_got_inf=0, ok=0, inf_ok=0,
             worst_rel=0.0)
    f_lim = FLT_MAX * (1 - REL_ULP)
    for b, s in zip(base, scaled):
        if math.isnan(b):
            n["nan_base"] += 1
            continue
        if math.isnan(s):
            n["nan"] += 1
            continue
        t = x * b
        if t >= FLT_MAX:
            if s == math.inf:
                n["inf_ok"] += 1
            else:
                n["want_inf_got_finite"] += 1
        elif math.isinf(s):
            if t > f_lim:
                n["inf_ok"] += 1
            else:
                n["want_finite_got_inf"] += 1
        else:
            rel = abs(s - t) / t if t > 0 else abs(s)
            if t == 0 and s == 0 or rel <= REL_ULP:
                n["ok"] += 1
                n["worst_rel"] = max(n["worst_rel"], rel)
            else:
                n["bad_finite"] += 1
                n["worst_rel"] = max(n["worst_rel"], rel)
    return n


def cmd_render(args):
    base = shlex.split(args.renderer)
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31 - 1)
    res = dict(label=args.label, renderer=args.renderer, seed=seed, spps=[1, args.spp], rel_ulp=REL_ULP, cases={})
    with tempfile.TemporaryDirectory(prefix="overflow-props-") as tmp:
        root = Path(tmp)
        for c in cases():
            for spp in (1, args.spp):
                frames = {}
                for k in (1.0,) + SCALES:
                    sc = root / "s.br"
                    sc.write_text(scene(c, k))
                    fr = root / f"f{k:g}.pfm"
                    fr.unlink(missing_ok=True)
                    proc = subprocess.run([*base, str(sc), str(fr), str(W), str(H), str(spp), "2", str(seed)],
                                          stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                                          timeout=args.timeout)
                    if proc.returncode or not fr.is_file():
                        raise SystemExit(f"{c['name']} power x{k:g}: renderer exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
                    frames[k] = raw_pfm(fr)
                for k in SCALES:
                    key = f"{c['name']}/x{k:g}/spp{spp}"
                    res["cases"][key] = classify(frames[1.0], frames[k], k)
                    n = res["cases"][key]
                    print(f"{args.label} {key}: " + " ".join(f"{a}={b:.3g}" if isinstance(b, float) else f"{a}={b}"
                                                             for a, b in n.items()), flush=True)
    Path(args.out).write_text(json.dumps(res) + "\n")
    print(f"{args.label}: seed {seed}, spp 1 and {args.spp}, wrote {args.out}")


def cmd_check(args):
    res = json.loads(Path(args.run).read_text())
    print(f"{res['label']}: {res['renderer']} seed {res['seed']} spp {res['spps']} REL_ULP {res['rel_ulp']}")
    faults = ("nan", "nan_base", "bad_finite", "want_inf_got_finite", "want_finite_got_inf")
    by_case = {}
    for key, n in sorted(res["cases"].items()):
        name, scale, spp = key.rsplit("/", 2)
        bad = {f: n[f] for f in faults if n[f]}
        by_case.setdefault((name, scale), {})[spp] = bad
        print(f"{'FAIL' if bad else 'ok  '} {key}: ok {n['ok']} inf_ok {n['inf_ok']} worst_rel {n['worst_rel']:.2e}"
              + (f" faults {bad}" if bad else ""))
    print("== per sample count (pass or failure only; no attribution between counts)")
    for (name, scale), d in sorted(by_case.items()):
        parts = [f"{spp} {'FAIL' if d[spp] else 'pass'}" for spp in sorted(d, key=lambda s: int(s[3:]))]
        print(f"     {name} {scale}: " + ", ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render")
    p.add_argument("out")
    p.add_argument("--renderer", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--spp", type=int, default=16)
    p.add_argument("--seed", type=int)
    p.add_argument("--timeout", type=float, default=300)
    p = sub.add_parser("check")
    p.add_argument("run")
    sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "list":
        for c in cases():
            print(c["name"], [f"x{k:g}" for k in SCALES])
        return
    {"render": cmd_render, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
