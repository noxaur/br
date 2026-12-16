#!/usr/bin/env python3
"""Public CLI image properties for principled rectangle/ellipse direct light (scratch, not a test).

Renders generated public .br scenes through any renderer command prefix that takes
"scene.br frame.pfm width height spp depth seed" and stores per-seed column-mean row profiles. It asserts
nothing about code paths, representations or sample sequences; `check` and `compare` only report image
properties and flag them against the panel_parity conventions (REL 2 %, Z 5 standard errors).

  python3 -I vndf_props.py render OUT.json --renderer "CMD ..." --label NAME [--only G1,G2] [--spp 256]
                                  [--seeds 4] [--seed N] [--keep DIR]
  python3 -I vndf_props.py check RUN.json [--cycles A.json B.json]
  python3 -I vndf_props.py compare A.json B.json [--only G1,G2] [--rough-min R]

Groups (case names are GROUP/VARIANT/r...):
  cycles   Cycles strip scene of steel_roughness_diag (rectangle 2 x 0.05) on the Mac Cycles grid, plus a
           mesh-emitter twin. Against the preserved Mac Cycles JSONs: E, peak, FWHM, w90, fixed rows 125-131
           (values and share of E, no argmax) and the profile. r = 0: analytic mirror profile L * Schlick.
  ellipse  the same strip as an ellipse light vs an equal-area 256-triangle emissive fan.
  depth    floor metallic 0.5 plus a lit Lambertian wall behind the camera, depths 1, 2, 3: rectangle vs
           mesh twin at each depth (continuation, no double counting).
  media    absorbing box (rectangle vs mesh twin); scattering box (rectangle only; compare against a base).
  shadow   opaque bar over part of the reflection (rectangle vs mesh twin), and a noshadow portal bar vs no
           bar at depth 3 (rectangle only; light-sampling visibility ignores noshadow).
  thresh   small squares at 0.5, 1 and 2 times the bypass area A* (d^2 / VNDF peak at the frame centre) for
           r 0.05 and 0.1: rectangle vs mesh twin, and a profile seam report.
  broad    rough 0.5 and 1.0 strip, rough 0.3 full 2 x 1 panel, and a Lambertian floor: twins.
  multi    three rectangles, two ellipses and a point light, for exhaustive vs --grouped-lights runs.

Mesh twins: two-sided emissive triangles with radiance power / (pi A), each backed by a slightly larger
black Lambertian copy on the non-emitting side so they emit one-sided like the analytic light. Both twins
carry the same backing. Mesh emitters use the renderer's existing light/BSDF MIS, so a twin is an
independent estimator of the same integral. Pure standard-library Python.
"""
import argparse
import json
import math
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steel_roughness_diag as D  # noqa: E402

W, H = D.W, D.H
REL, Z = 0.02, 5.0  # tests/panel_parity.py conventions, not fitted here
BAND = 4
CYCLES_GRID = (0.0, 0.001, 0.05, 0.08, 0.099, 0.10, 0.101, 0.12, 0.20)
FIXED = range(125, 132)
HALVES = ((W // 4, W // 2), (W // 2, 3 * W // 4))


def add(a, b): return tuple(x + y for x, y in zip(a, b))
def mul(a, k): return tuple(x * k for x in a)
def length(a): return math.sqrt(D.dot(a, a))
def fmt(v): return " ".join("%.9g" % x for x in v)


STRIP_V = mul(D.V_DIR, D.STRIP)
STRIP_L = D.POWER / (math.pi * length(D.cross(D.U, STRIP_V)))  # radiance of the frozen strip


def area_of(kind, u, v):
    a = length(D.cross(u, v))
    return a * math.pi / 4 if kind == "ellipse" else a


def head(rough, metallic=1.0, base=D.BASE, principled=True):
    lines = ["# vndf_props: generated public scene",
             "camera %s %s %s %r" % (fmt(D.EYE), fmt(D.TARGET), fmt(D.UP), D.VFOV), "world 0 0 0"]
    mat = "mat floor %s" % fmt(base) + (" principled %r %r" % (metallic, rough) if principled else "")
    return lines + [mat, "tri floor -200 -200 0 200 -200 0 200 200 0", "tri floor -200 -200 0 200 200 0 -200 200 0",
                    "mat backing 0 0 0"]


def polygon(kind, c, u, v, grow=1.0):
    """Corner loop of the light outline; an ellipse becomes a 256-gon of equal area."""
    if kind == "rect":
        return [add(c, add(mul(u, sx * 0.5 * grow), mul(v, sy * 0.5 * grow)))
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    n = 256
    k = math.sqrt(math.pi / (n / 2 * math.sin(2 * math.pi / n))) * grow
    return [add(c, add(mul(u, 0.5 * k * math.cos(2 * math.pi * i / n)), mul(v, 0.5 * k * math.sin(2 * math.pi * i / n))))
            for i in range(n)]


def fan(mat, c, loop):
    return ["tri %s %s %s %s" % (mat, fmt(c), fmt(loop[i]), fmt(loop[(i + 1) % len(loop)])) for i in range(len(loop))]


def light_lines(kind, c, u, v, radiance, mesh, tag):
    """Analytic light or its one-sided emissive twin, both with the same black backing."""
    back = D.norm(D.cross(u, v))  # analytic lights emit to the side opposite `back`
    lines = fan("backing", add(c, mul(back, 1e-5)), polygon(kind, add(c, mul(back, 1e-5)), u, v, 1.05))
    if mesh:
        lines.append("mat lamp%s 0 0 0 emission %s" % (tag, fmt([radiance] * 3)))
        lines += fan("lamp%s" % tag, c, polygon(kind, c, u, v))
    else:
        p = radiance * math.pi * area_of(kind, u, v)
        lines.append("%s %s %s %s %s" % ("area" if kind == "rect" else "ellipse", fmt(c), fmt(u), fmt(v), fmt([p] * 3)))
    return lines


def strip(kind="rect", mesh=False):
    return light_lines(kind, D.CENTRE, D.U, STRIP_V, STRIP_L, mesh, "")


def bypass_area(rough):
    """A* at the frame centre (origin): the light area where d^2/A equals the VNDF peak."""
    a2 = max(0.01, rough * rough) ** 2  # b5b800b floor; the candidate's lower floor only moves A* down
    nv = D.norm(D.sub(D.EYE, (0, 0, 0)))[2]
    peak = 1 / (2 * math.pi * a2 * (nv + math.sqrt(a2 + (1 - a2) * nv * nv)))
    d = length(D.CENTRE)
    return d * d / peak


def cases():
    out = []

    def case(group, name, text, depth=2, **meta):
        out.append(dict(name=f"{group}/{name}", group=group, text="\n".join(text) + "\n", depth=depth, **meta))

    for r in CYCLES_GRID:
        for mesh in (False, True):
            case("cycles", f"{'mesh' if mesh else 'rect'}/r{r:.3f}", head(r) + strip("rect", mesh),
                 rough=r, twin=f"cycles/r{r:.3f}", side="mesh" if mesh else "light")
    for r in (0.0, 0.05, 0.10, 0.20):
        for mesh in (False, True):
            case("ellipse", f"{'mesh' if mesh else 'ellipse'}/r{r:.3f}", head(r) + strip("ellipse", mesh),
                 rough=r, twin=f"ellipse/r{r:.3f}", side="mesh" if mesh else "light")
    wall = ["mat wall 0.7 0.7 0.7", "tri wall -20 -6 -1 20 -6 -1 20 -6 20", "tri wall -20 -6 -1 20 -6 20 -20 -6 20"]
    for r in (0.001, 0.05, 0.20):
        for depth in (1, 2, 3):
            for mesh in (False, True):
                case("depth", f"{'mesh' if mesh else 'rect'}/d{depth}/r{r:.3f}", head(r, 0.5) + wall + strip("rect", mesh),
                     depth, rough=r, twin=f"depth/d{depth}/r{r:.3f}", side="mesh" if mesh else "light")
    absorb = ["medium -10 -10 -1 10 10 5 0 0 0 0.04 0.06 0.08 0 0"]
    scatter = ["medium -10 -10 -1 10 10 5 0.03 0.03 0.03 0.01 0.02 0.03 0.3 0"]
    for r in (0.001, 0.10, 0.20):
        for mesh in (False, True):
            case("media", f"{'mesh' if mesh else 'rect'}/absorb/r{r:.3f}", head(r) + absorb + strip("rect", mesh),
                 rough=r, twin=f"media/absorb/r{r:.3f}", side="mesh" if mesh else "light")
        case("media", f"rect/scatter/r{r:.3f}", head(r) + scatter + strip(), rough=r)
    bar = ["mat bar 0 0 0", "tri bar 0 1.2 0.05 3 1.2 0.05 3 1.2 0.45", "tri bar 0 1.2 0.05 3 1.2 0.45 0 1.2 0.45"]
    portal = ["mat bar 1 1 1 portal 0 0 0 noshadow"] + bar[1:]
    for r in (0.001, 0.10, 0.20):
        for mesh in (False, True):
            case("shadow", f"{'mesh' if mesh else 'rect'}/bar/r{r:.3f}", head(r) + bar + strip("rect", mesh),
                 rough=r, twin=f"shadow/bar/r{r:.3f}", side="mesh" if mesh else "light")
        case("shadow", f"rect/noshadow/r{r:.3f}", head(r) + portal + strip(), 3, rough=r,
             same=f"shadow/rect/clear/r{r:.3f}")
        case("shadow", f"rect/clear/r{r:.3f}", head(r) + strip(), 3, rough=r)
    for r in (0.05, 0.10):
        for k in (0.5, 1.0, 2.0):
            side = math.sqrt(k * bypass_area(r))
            u = mul(D.norm(D.U), side)
            v = mul(D.V_DIR, side)
            for mesh in (False, True):
                case("thresh", f"{'mesh' if mesh else 'rect'}/k{k}/r{r:.3f}",
                     head(r) + light_lines("rect", D.CENTRE, u, v, STRIP_L, mesh, ""),
                     rough=r, twin=f"thresh/k{k}/r{r:.3f}", side="mesh" if mesh else "light", seam=True)
    for r, (u, v), tag in ((0.5, (D.U, STRIP_V), "strip"), (1.0, (D.U, STRIP_V), "strip"),
                           (0.3, (D.U, mul(D.V_DIR, D.FULL_V)), "panel")):
        for mesh in (False, True):
            radiance = D.FULL_POWER / (math.pi * length(D.cross(D.U, mul(D.V_DIR, D.FULL_V))))
            case("broad", f"{'mesh' if mesh else 'rect'}/{tag}/r{r:.3f}",
                 head(r) + light_lines("rect", D.CENTRE, u, v, radiance, mesh, ""),
                 rough=r, twin=f"broad/{tag}/r{r:.3f}", side="mesh" if mesh else "light")
    for mesh in (False, True):
        case("broad", f"{'mesh' if mesh else 'rect'}/lambert", head(0, principled=False, base=(0.5, 0.5, 0.5)) + strip("rect", mesh),
             rough=None, twin="broad/lambert", side="mesh" if mesh else "light")
    multi = []
    for i, x in enumerate((-0.6, 0.0, 0.6)):
        multi += light_lines("rect", add(D.CENTRE, (x, 0, 0.1 * i)), mul(D.U, 0.25), STRIP_V, STRIP_L * (1 + i), False, "")
    for i, x in enumerate((-0.3, 0.3)):
        multi += light_lines("ellipse", add(D.CENTRE, (x, 0.2, 0.05)), mul(D.U, 0.15), mul(STRIP_V, 2), STRIP_L, False, "")
    multi.append("point 0 1.5 1.2 2 2 2")
    case("multi", "r0.100", head(0.10) + multi, rough=0.10)
    return out


def half_profiles(px):
    rows = []
    for lo, hi in HALVES:
        rows.append([sum(sum(px[(H - 1 - row) * W + x]) / 3 for x in range(lo, hi)) / (hi - lo) for row in range(H)])
    return rows


def cmd_render(args):
    base = shlex.split(args.renderer)
    only = set(args.only.split(",")) if args.only else None
    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    result = dict(label=args.label, renderer=args.renderer, master_seed=master, seeds=seeds, spp=args.spp,
                  size=[W, H], halves=HALVES, cases={})
    with tempfile.TemporaryDirectory(prefix="vndf-props-") as tmp:
        root = Path(args.keep) if args.keep else Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        for c in cases():
            if only and c["group"] not in only or args.match and not re.search(args.match, c["name"]):
                continue
            stem = c["name"].replace("/", "_")
            scene = root / f"{stem}.br"
            scene.write_text(c["text"])
            per = []
            for s in seeds:
                frame = root / f"{stem}-{s}.pfm"
                frame.unlink(missing_ok=True)
                proc = subprocess.run([*base, str(scene), str(frame), str(W), str(H), str(args.spp), str(c["depth"]), str(s)],
                                      stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                                      timeout=args.timeout)
                if proc.returncode or not frame.is_file():
                    raise SystemExit(f"{c['name']}: renderer exited {proc.returncode}: {proc.stderr.strip()[-400:]}")
                per.append([[float("%.9g" % x) for x in h] for h in half_profiles(D.read_pfm(frame))])
                if not args.keep:
                    frame.unlink()
            meta = {k: v for k, v in c.items() if k not in ("text", "name")}
            result["cases"][c["name"]] = dict(meta, halves=per)
            m = stats(per)
            print(f"{args.label} {c['name']}: E {m['E'][0]:.4f}±{m['E'][1]:.4f}", flush=True)
    Path(args.out).write_text(json.dumps(result) + "\n")
    print(f"{args.label}: master seed {master}, {len(seeds)} x {args.spp} spp, wrote {args.out}")


def mean_se(vals):
    k = len(vals)
    mu = sum(vals) / k
    return mu, (math.sqrt(sum((v - mu) ** 2 for v in vals) / (k - 1) / k) if k > 1 else 0.0)


def stats(per, which=None):
    """Per-seed full (or one half's) profile -> mean +- SE of every row and of E."""
    profs = [[(a + b) / 2 for a, b in zip(*p)] if which is None else p[which] for p in per]
    rows = [mean_se([p[i] for p in profs]) for i in range(H)]
    return dict(rows=rows, E=mean_se([sum(p) for p in profs]), profs=profs)


def flag(ma, sa, mb, sb):
    tol = Z * math.hypot(sa, sb) + REL * max(abs(ma), abs(mb))
    return abs(ma - mb) > tol, tol


def bands(a, b):
    """Row bands of BAND rows over the support of either profile; returns (worst, flagged, total)."""
    peak = max(max(m for m, _ in a["rows"]), max(m for m, _ in b["rows"]), 1e-30)
    worst, bad, n = None, 0, 0
    for lo in range(0, H, BAND):
        idx = range(lo, lo + BAND)
        ma = sum(a["rows"][i][0] for i in idx) / BAND
        mb = sum(b["rows"][i][0] for i in idx) / BAND
        if max(ma, mb) < 1e-3 * peak:
            continue
        sa = math.sqrt(sum(a["rows"][i][1] ** 2 for i in idx)) / BAND
        sb = math.sqrt(sum(b["rows"][i][1] ** 2 for i in idx)) / BAND
        f, tol = flag(ma, sa, mb, sb)
        n += 1
        bad += f
        z = abs(ma - mb) / tol
        if worst is None or z > worst[0]:
            worst = (z, lo, ma, mb)
    return worst, bad, n


def pair_line(name, a, b, la="A", lb="B"):
    fe, _ = flag(*a["E"], *b["E"])
    worst, bad, n = bands(a, b)
    ratio = b["E"][0] / a["E"][0] if a["E"][0] else math.inf
    w = f"worst band rows {worst[1]}-{worst[1] + BAND - 1}: {worst[2]:.4f} vs {worst[3]:.4f} ({worst[0]:.2f} x tol)" if worst else "no support"
    status = "FLAG" if fe or bad else "ok  "
    return (f"{status} {name}: E {la} {a['E'][0]:.4f}±{a['E'][1]:.4f} {lb} {b['E'][0]:.4f}±{b['E'][1]:.4f} "
            f"(x{ratio:.4f}); bands flagged {bad}/{n}; {w}")


def mirror_profile(sx_n=2, sy_n=32, rows=range(100, 160)):
    """Analytic r = 0 column-mean profile of the strip: radiance x channel-mean Schlick(base, n.v)."""
    f, r, u = D.camera_basis()
    th = math.tan(math.radians(D.VFOV) / 2)
    tw = th * W / H
    back = D.norm(D.cross(D.U, STRIP_V))
    nrm = D.cross(D.U, STRIP_V)
    nn = D.dot(nrm, nrm)
    out, full = [0.0] * H, [False] * H
    cols = range(*D.COLS)
    for row in rows:
        acc, hits, total = 0.0, 0, 0
        for x in cols:
            for i in range(sx_n):
                for j in range(sy_n):
                    sx = 2 * (x + (i + 0.5) / sx_n) / W - 1
                    sy = 1 - 2 * (row + (j + 0.5) / sy_n) / H
                    d = D.norm(add(f, add(mul(r, sx * tw), mul(u, sy * th))))
                    total += 1
                    if d[2] >= 0:
                        continue
                    t = -D.EYE[2] / d[2]
                    p = add(D.EYE, mul(d, t))
                    l = (d[0], d[1], -d[2])
                    facing = D.dot(l, back)
                    if facing <= 0:
                        continue
                    tl = D.dot(back, D.sub(D.CENTRE, p)) / facing
                    q = D.sub(add(p, mul(l, tl)), D.CENTRE)
                    a = D.dot(D.cross(q, STRIP_V), nrm) / nn
                    b = D.dot(D.cross(D.U, q), nrm) / nn
                    if tl > 0 and abs(a) <= 0.5 and abs(b) <= 0.5:
                        c = -d[2]
                        acc += STRIP_L * sum(k + (1 - k) * (1 - c) ** 5 for k in D.BASE) / 3
                        hits += 1
        out[row] = acc / total
        full[row] = hits == total
    return out, full


def cmd_check(args):
    run = json.loads(Path(args.run).read_text())
    cs = run["cases"]
    print(f"{run['label']}: {run['renderer']} master seed {run['master_seed']} ({len(run['seeds'])} x {run['spp']} spp)")
    twins = {}
    for name, c in cs.items():
        if "twin" in c:
            twins.setdefault(c["twin"], {})[c["side"]] = name
    print("== twins: analytic light vs one-sided emissive mesh (same integral, independent estimators)")
    for key, t in sorted(twins.items()):
        if len(t) == 2:
            print(pair_line(key, stats(cs[t["light"]]["halves"]), stats(cs[t["mesh"]]["halves"]), "light", "mesh"))
    print("== same-image pairs")
    for name, c in sorted(cs.items()):
        if c.get("same") in cs:
            print(pair_line(f"{name} vs {c['same']}", stats(c["halves"]), stats(cs[c["same"]]["halves"])))
    print("== shadow halves (bar covers part of one side): per-half twins")
    for name, c in sorted(cs.items()):
        if name.startswith("shadow/rect/bar/"):
            mesh = name.replace("/rect/", "/mesh/")
            if mesh in cs:
                for h in (0, 1):
                    print(pair_line(f"{name} half{h}", stats(c["halves"], h), stats(cs[mesh]["halves"], h), "light", "mesh"))
    seams = []  # dropped: curvature at the lobe peak is legitimate, the metric was uninformative
    if seams:
        print("== seam report: largest |second difference| of the mean profile in units of its SE (no limit)")
        for name, c in seams:
            s = stats(c["halves"])
            best = (0.0, None)
            for i in range(1, H - 1):
                (a, sa), (b, sb), (cc, sc) = s["rows"][i - 1], s["rows"][i], s["rows"][i + 1]
                se = math.sqrt(sa * sa + 4 * sb * sb + sc * sc)
                if se > 0 and abs(a - 2 * b + cc) / se > best[0]:
                    best = (abs(a - 2 * b + cc) / se, i)
            print(f"     {name}: {best[0]:.2f} SE at row {best[1]}")
    if "cycles/rect/r0.000" in cs:
        print("== r = 0 against the analytic mirror (rows fully inside the strip image)")
        want, full = mirror_profile()
        got = stats(cs["cycles/rect/r0.000"]["halves"])
        worst = max(((abs(got["rows"][i][0] - want[i]) / want[i], i) for i in range(H) if full[i] and want[i] > 0),
                    default=None)
        e_want = sum(want)
        print(f"     E analytic {e_want:.4f} vs {got['E'][0]:.4f}±{got['E'][1]:.4f}; worst full row "
              f"{worst[1] if worst else '-'} rel {worst[0] if worst else float('nan'):.5f}; "
              f"support rows {min(i for i in range(H) if want[i] > 0)}-{max(i for i in range(H) if want[i] > 0)}")
    if args.cycles:
        ref = {}
        for p in args.cycles:
            ref.update(json.loads(Path(p).read_text())["cases"])
        print("== against preserved Mac Cycles CPU (metrics with SE; fixed rows 125-131, no argmax)")
        for key in sorted(ref, key=float):
            name = f"cycles/rect/r{float(key):.3f}"
            if name not in cs:
                continue
            per = stats(cs[name]["halves"])
            mine = [D.measure(p, ref[key]["of_mean"]["peak_row"]) for p in per["profs"]]
            parts = []
            for m in ("E", "peak", "fwhm", "w90"):
                mu, se = mean_se([x[m] for x in mine])
                f, _ = flag(mu, se, *ref[key][m])
                parts.append(f"{m} {mu:.3f} vs {ref[key][m][0]:.3f}{' FLAG' if f else ''}")
            fr = [per["rows"][i][0] for i in FIXED]
            rf = [ref[key]["profile"][i] for i in FIXED]
            share, rshare = sum(fr) / per["E"][0], sum(rf) / sum(ref[key]["profile"])
            maxd = max(abs(a - b) for a, b in zip([r[0] for r in per["rows"]], ref[key]["profile"]))
            l1 = sum(abs(a - b) for a, b in zip([r[0] for r in per["rows"]], ref[key]["profile"])) / sum(ref[key]["profile"])
            print(f"     r={key}: {'; '.join(parts)}; rows125-131 share {share:.5f} vs {rshare:.5f}, "
                  f"max|d| {max(abs(a - b) for a, b in zip(fr, rf)):.4f}; profile max|d| {maxd:.4f} L1/E {l1:.4f}")


def cmd_compare(args):
    a, b = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
    only = set(args.only.split(",")) if args.only else None
    print(f"{a['label']} vs {b['label']} (expected equal in expectation for the selected cases)")
    for name, c in a["cases"].items():
        if name not in b["cases"] or only and c["group"] not in only:
            continue
        if args.rough_min is not None and (c.get("rough") is None or c["rough"] < args.rough_min):
            continue
        print(pair_line(name, stats(c["halves"]), stats(b["cases"][name]["halves"]), a["label"], b["label"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render")
    p.add_argument("out")
    p.add_argument("--renderer", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--only")
    p.add_argument("--match", help="regex on case names")
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int)
    p.add_argument("--keep")
    p.add_argument("--timeout", type=float, default=600)
    p = sub.add_parser("check")
    p.add_argument("run")
    p.add_argument("--cycles", nargs="*")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--only")
    p.add_argument("--rough-min", type=float)
    p = sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "list":
        for c in cases():
            print(c["name"], c["depth"])
        return
    {"render": cmd_render, "check": cmd_check, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
