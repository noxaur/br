"""Generated geometric properties of the public scene format, checked through rendered linear images only.

PROPERTIES maps a property name to (generate, check). generate(rng, index) returns small nonnegative integer
parameters (index 0 and 1 are deliberate edges, 2+ random); every parameter may shrink to 0 independently and the
scene stays valid. check(case, render) derives physical values from them, calls
render(scene, width, height, spp, depth, seed) -> flat list of RGB tuples in PFM order (bottom row first) and raises
AssertionError with measured evidence.

  box-absorption    A camera looks straight down at an emitter plane of radiance 1 under a black world through one
                    or two axis-aligned medium boxes that cover the whole view. With a novolume lamp nothing
                    scatters in, so every pixel is the pixel average of exp(-sum sigma_t x clipped length) up to the
                    emitter: between camera and emitter, enclosing the camera, straddling the emitter (only the part
                    in front counts) or behind the camera (no effect). Zero coefficients must give exactly 1.
  rigid-transform   A lit floor with an absorbing and scattering box between it and a point light (and optionally an
                    area light) is rendered as given and after a proper rotation from the 24 axis-aligned ones plus
                    an integer translation applied to camera, triangles, lights and boxes alike. Media are
                    axis-aligned, so these are exactly the rigid motions the format can express. 3x3-pixel block means
                    must agree within 5 standard errors over 4 seeds plus 0.5%; the identity must be byte-identical.
"""
import math

SIGMAS = 5


# ---------------------------------------------------------------- helpers

def _f(*vals):
    return " ".join("%.9g" % v for v in vals)


def _quad(mat, a, e1, e2):
    b = tuple(a[k] + e1[k] for k in range(3))
    c = tuple(a[k] + e1[k] + e2[k] for k in range(3))
    d = tuple(a[k] + e2[k] for k in range(3))
    return ["tri %s %s" % (mat, _f(*a, *b, *c)), "tri %s %s" % (mat, _f(*a, *c, *d))]


def _medium(lo, hi, ss, sa, g=0.0, alpha=0.0):
    return "medium " + _f(*lo, *hi, *ss, *sa, g, alpha)


def _gauss(n):
    """Gauss-Legendre nodes and weights on [0, 1]."""
    xs, ws = [], []
    for i in range(n):
        z = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        while True:
            p1, p2 = 1.0, 0.0
            for j in range(n):
                p1, p2 = ((2 * j + 1) * z * p1 - j * p2) / (j + 1), p1
            dp = n * (z * p1 - p2) / (z * z - 1)
            dz = p1 / dp
            z -= dz
            if abs(dz) < 1e-15:
                break
        xs.append(0.5 - 0.5 * z)
        ws.append(1 / ((1 - z * z) * dp * dp))
    return xs, ws


def _clip(o, d, lo, hi, tmax):
    t0, t1 = 0.0, tmax
    for k in range(3):
        if d[k] == 0:
            if not lo[k] <= o[k] <= hi[k]:
                return 0.0
            continue
        a, b = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return max(0.0, t1 - t0)


def _fmt(v):
    return "(" + ", ".join("%.6g" % x for x in v) + ")"


# ---------------------------------------------------------------- box-absorption

ABS_W = ABS_H = 8
ABS_SPP = 64
ABS_EYE = 10.0          # camera at (0, 0, 10) looking at the emitter plane z = 0
ABS_FOV = 20.0
ABS_KEYS = ("place", "thick", "ar", "ag", "ab", "scatter", "second", "shift")


def abs_generate(rng, index):
    if index == 0:      # zero coefficients between camera and emitter: exactly radiance 1
        return dict.fromkeys(ABS_KEYS, 0)
    if index == 1:      # dense, straddling the emitter, with a second overlapping box: optical depth up to ~40
        return dict(place=2, thick=15, ar=40, ag=20, ab=0, scatter=10, second=3, shift=7)
    return dict(place=rng.randrange(4), thick=rng.randrange(16), ar=rng.randrange(41), ag=rng.randrange(41),
                ab=rng.randrange(41), scatter=rng.randrange(11), second=rng.randrange(4), shift=rng.randrange(8))


def _abs_boxes(c):
    """(lo, hi, sigma_s, sigma_a) boxes. Lateral extent covers the whole view (half-width 1.77 at z = 0)."""
    t = 0.25 * (c["thick"] + 1)                       # 0.25 .. 4
    sa = tuple(0.25 * c[k] for k in ("ar", "ag", "ab"))  # 0 .. 10 per unit length
    ss = (0.1 * c["scatter"],) * 3                     # scattering only extinguishes: no analytic lights
    place = c["place"] % 4
    zlo = {0: 2.0, 1: ABS_EYE - t, 2: -1.0, 3: ABS_EYE + 0.5}[place]
    zhi = zlo + t + (1.0 if place in (1, 2) else 0.0)  # place 1 encloses the eye, 2 the emitter (t in front)
    s = 0.5 * c["shift"]
    boxes = [((-20 + s, -20, zlo), (20 + s, 20, zhi), ss, sa)]
    if c["second"]:
        # overlaps the first box from 0.5 above the emitter; coefficients add
        k = 0.5 * c["second"]
        boxes.append(((-30, -30 + s, 0.5), (30, 30 + s, 0.5 + 2 * k), (0.0, 0.0, 0.0), (k, 0.5 * k, 0.25 * k)))
    return boxes


def abs_check(c, render):
    boxes = _abs_boxes(c)
    eye = (0.0, 0.0, ABS_EYE)
    lines = ["# box-absorption %s" % _fmt([c[k] for k in ABS_KEYS]),
             "camera %s 0 0 0 0 1 0 %.9g" % (_f(*eye), ABS_FOV), "world 0 0 0",
             "mat lamp 0 0 0 emission 1 1 1 novolume"]
    lines += _quad("lamp", (-100, -100, 0), (200, 0, 0), (0, 200, 0))
    lines += [_medium(lo, hi, ss, sa) for lo, hi, ss, sa in boxes]
    img = render("\n".join(lines) + "\n", ABS_W, ABS_H, ABS_SPP, 1, 7)
    th = math.tan(math.radians(ABS_FOV) / 2)
    tw = th * ABS_W / ABS_H

    def trans(fx, fy):
        """Expected radiance through film point (fx, fy), pixels from the top-left corner."""
        d = ((2 * fx / ABS_W - 1) * tw, (1 - 2 * fy / ABS_H) * th, -1.0)
        n = math.sqrt(sum(x * x for x in d))
        d = tuple(x / n for x in d)
        tmax = ABS_EYE / -d[2]
        tau = [0.0, 0.0, 0.0]
        for lo, hi, ss, sa in boxes:
            length = _clip(eye, d, lo, hi, tmax)
            for k in range(3):
                tau[k] += (ss[k] + sa[k]) * length
        return [math.exp(-x) for x in tau]

    zero = all(ss[k] + sa[k] == 0 for _, _, ss, sa in boxes for k in range(3))
    gx, gw = _gauss(4)
    for i, got in enumerate(img):
        x, y = i % ABS_W, ABS_H - 1 - i // ABS_W
        if zero:
            if tuple(got) != (1.0, 1.0, 1.0):
                raise AssertionError("pixel %d,%d is %s, expected exactly (1, 1, 1) for zero coefficients"
                                     % (x, y, _fmt(got)))
            continue
        mean = [0.0] * 3
        for a, wa in zip(gx, gw):
            for b, wb in zip(gx, gw):
                v = trans(x + a, y + b)
                mean = [m + wa * wb * t for m, t in zip(mean, v)]
        corners = [trans(x + i_ / 2, y + j_ / 2) for i_ in range(3) for j_ in range(3)]
        for k in range(3):
            spread = max(v[k] for v in corners) - min(v[k] for v in corners)
            # A pixel mean of spp jittered samples differs from the pixel average by at most the spread; Sobol
            # sampling keeps it far below, so a 1/sqrt(spp) share of it stays a safe allowance.
            lim = 2e-4 * mean[k] + 1e-7 + SIGMAS * spread / 2 / math.sqrt(ABS_SPP)
            err = abs(got[k] - mean[k])
            if not err <= lim:
                raise AssertionError("pixel %d,%d channel %d: %.7g, Beer-Lambert %.7g, limit %.3g (boxes %s)"
                                     % (x, y, k, got[k], mean[k], lim, boxes))


# ---------------------------------------------------------------- rigid-transform

RIG_W = RIG_H = 12
RIG_SPP = 16
RIG_SEEDS = (11, 12, 13, 14)
RIG_KEYS = ("rot", "tx", "ty", "tz", "absorb", "scatter", "area", "depth")


def _rotations():
    """The 24 proper rotations that map axes to axes, identity first."""
    out = []
    perms = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2))
    for p in perms:
        for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1), (-1, 1, 1), (1, -1, 1),
                      (1, 1, -1)):
            m = [[0] * 3 for _ in range(3)]
            for r in range(3):
                m[r][p[r]] = signs[r]
            det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                   + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
            if det == 1:
                out.append(m)
    assert len(out) == 24 and out[0] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    return out


ROTATIONS = _rotations()


def rig_generate(rng, index):
    if index == 0:      # identity: the same scene twice must render byte-identically
        return dict.fromkeys(RIG_KEYS, 0)
    if index == 1:      # swap x and y and flip z, far translation, both lights, dense box, depth 2
        return dict(rot=23, tx=15, ty=9, tz=12, absorb=8, scatter=8, area=1, depth=1)
    return dict(rot=rng.randrange(24), tx=rng.randrange(16), ty=rng.randrange(16), tz=rng.randrange(16),
                absorb=rng.randrange(9), scatter=rng.randrange(9), area=rng.randrange(2), depth=rng.randrange(2))


def _rig_scene(c, m, t):
    """Scene with every position p written as m p + t and every direction v as m v."""
    def P(p):
        return tuple(sum(m[r][k] * p[k] for k in range(3)) + t[r] for r in range(3))

    def V(v):
        return tuple(sum(m[r][k] * v[k] for k in range(3)) for r in range(3))

    def box(lo, hi):
        a, b = P(lo), P(hi)
        return tuple(min(a[k], b[k]) for k in range(3)), tuple(max(a[k], b[k]) for k in range(3))

    def quad(mat, a, e1, e2):
        return _quad(mat, P(a), V(e1), V(e2))

    lines = ["camera %s %s %s 40" % (_f(*P((0, -5, 4))), _f(*P((0, 0.5, 0))), _f(*V((0, 0, 1)))),
             "world 0.05 0.04 0.03", "mat floor .8 .7 .6", "mat wall .3 .5 .7", "mat glow 0 0 0 emission 2 1.5 1"]
    lines += quad("floor", (-6, -6, 0), (12, 0, 0), (0, 12, 0))
    lines += quad("wall", (-6, 3, 0), (12, 0, 0), (0, 0, 4))
    lines += quad("glow", (-2.5, 2.9, 0.5), (0, 0, 1), (1, 0, 0))   # emits both ways, lit through the box
    lines.append("point %s 30 25 20" % _f(*P((0.5, 0, 3.5))))
    if c["area"]:
        lines.append("area %s %s %s 20 20 25" % (_f(*P((-1.5, -0.5, 3))), _f(*V((1, 0, 0))), _f(*V((0, 1, 0)))))
    ss = (0.08 * c["scatter"], 0.06 * c["scatter"], 0.04 * c["scatter"])
    sa = (0.05 * c["absorb"], 0.1 * c["absorb"], 0.15 * c["absorb"])
    lo, hi = box((-1, -2, 1), (2, 1.5, 2.5))
    lines.append(_medium(lo, hi, ss, sa, 0.31, 0.61))
    return "\n".join(lines) + "\n"


def _blocks(frames, n=3):
    """Block means and pooled standard errors over seeds, keyed by block (bx, by) in PFM order."""
    out = {}
    for by in range(RIG_H // n):
        for bx in range(RIG_W // n):
            idx = [(by * n + j) * RIG_W + bx * n + i for j in range(n) for i in range(n)]
            mean, var = [0.0] * 3, [0.0] * 3
            for p in idx:
                for k in range(3):
                    vals = [f[p][k] for f in frames]
                    mu = sum(vals) / len(vals)
                    mean[k] += mu / len(idx)
                    var[k] += sum((v - mu) ** 2 for v in vals) / (len(vals) - 1) / len(vals) / len(idx) ** 2
            out[bx, by] = (mean, [math.sqrt(v) for v in var])
    return out


def rig_check(c, render):
    m = ROTATIONS[c["rot"] % 24]
    t = (c["tx"], c["ty"], c["tz"])
    depth = 1 + c["depth"]
    base = _rig_scene(c, ROTATIONS[0], (0, 0, 0))
    moved = _rig_scene(c, m, t)
    a = [render(base, RIG_W, RIG_H, RIG_SPP, depth, s) for s in RIG_SEEDS]
    if moved == base:
        b = [render(moved, RIG_W, RIG_H, RIG_SPP, depth, s) for s in RIG_SEEDS[:1]]
        if [tuple(p) for p in a[0]] != [tuple(p) for p in b[0]]:
            diff = sum(1 for p, q in zip(a[0], b[0]) if tuple(p) != tuple(q))
            raise AssertionError("identical scene rendered twice with seed %d differs in %d pixels"
                                 % (RIG_SEEDS[0], diff))
        return
    b = [render(moved, RIG_W, RIG_H, RIG_SPP, depth, s) for s in RIG_SEEDS]
    ba, bb = _blocks(a), _blocks(b)
    for key in sorted(ba):
        (ma, sa), (mb, sb) = ba[key], bb[key]
        for k in range(3):
            se = math.hypot(sa[k], sb[k])
            lim = SIGMAS * se + 5e-3 * max(ma[k], mb[k]) + 1e-6
            if not abs(ma[k] - mb[k]) <= lim:
                raise AssertionError("block %d,%d channel %d: %.6g as given vs %.6g after rotation %s translation "
                                     "%s, limit %.3g (se %.3g)" % (key[0], key[1], k, ma[k], mb[k], m, t, lim, se))


PROPERTIES = {
    "box-absorption": (abs_generate, abs_check),
    "rigid-transform": (rig_generate, rig_check),
}
