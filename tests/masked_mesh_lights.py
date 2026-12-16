"""Check blue Map Range emitters sampled as lights against closed forms and a constant-emitter twin.

  python3 tests/masked_mesh_lights.py [-v] build/br [build/br-metal build/br-cuda]

Needs only Python 3 and the given executables, so ./br run --fixture masked_mesh_lights runs it on any
backend. Scenes are generated into build/masked_mesh_lights. Each is 32x32 with a black world, rendered at
1024 spp with seeds 37-40. Success prints nothing. A failure prints the executable, case, measurement and
limit, then exits with status 1. -v prints the measurements.

The emitters use the Weathered steel material of the Liberty Prime export: base .8, principled 0 .5
multiscatter, emission (.09, .8, 1) x Map Range(blue, .195 .. .957 -> 0 .. 7.2, clamped). They and every
other emitter lie in the plane z = 1 above a Lambertian floor of albedo .8 at z = 0, so no emitter sees
another and at depth 1 each floor point reflects exactly once.

  occluded  a 1.2 x 1.2 plate of 50 triangles in a 5x5 grid, not aligned with its 8x8 closest-filter mr
            texture. 7 texels emit; the rest hold blue 0, .1 or .19, which the Map Range clamps to zero. A
            black blocker at z = .75 casts a penumbra on the visible floor. A triangle of a second masked
            material whose Map Range gives 2 .. 5 has no mr suffix, so it must not emit.
  mixed     occluded plus a constant (30, 3, 1.5) emitter beside the plate, with masked Emission Color
            (0, .8, 1), so red is constant light alone and green and blue mostly masked light.
  sparse    a 1.28 m plate with a 128x128 linear_extend mr texture of which 2x2 texels emit, and 3200
            triangles: a 0.4-texel cluster over the emitting support, coarse elsewhere. The 12 texels
            around the block hold float32(.195), just below fromMin, so the bilinear emission is exactly
            a sum of tents and its integral is texel area x sum of strengths, 1.8680315e-3.
  twin      mixed with the plate rebuilt from 64 texel quads of constant emission and the same
            principled reflectance, so it has mixed's expected image at every depth. Constant emitters are
            checked by tests/mesh_lights.py.

Closed forms (depth 1): the floor radiance is albedo / pi times the cosine-weighted solid angle of each
emitter's visible part times its radiance. Closest-filter texels and the constant emitter are rectangles,
clipped against the blocker's shadow and integrated with Lambert's polygon formula. The sparse tents are
polynomial between texel centres and are integrated with 3x3 Gauss-Legendre points per texel cell. Pixel
means use 3x3 Gauss-Legendre points over the film square; a pixel counts as lit when every point and the
pixel's corners and edge midpoints hit the floor and 2x2 points agree within 1e-3.

Checks, per executable, at depth 1 on occluded, mixed, twin and sparse unless stated:
  - pixels that see only non-emitting plate texels or the triangle without mr are black;
  - every lit 8x8 block and the whole lit floor agree with the closed form per channel within 5 standard
    errors plus 0.2%. Standard errors pool each pixel's variance over the four seeds, and blocks where
    fewer than a quarter of the samples are nonzero are skipped (BSDF hits of tiny emitters);
  - on occluded and sparse, the lit relative L2 error is at most .5 of the error expected from BSDF
    sampling alone (585f7c1, which finds masked emitters only with BSDF rays, measures .87 and .90);
  - mixed's red (constant light only) relative L2 error is at most 1.5 times twin's, so masked emitters
    take no more of the constant emitter's light samples than constant emitters of the same power would.
    Weighting masked triangles by a conservative texel bound instead of their emitted power measured 2.2;
  - sparse's camera-visible plate pixels sum to the analytic integral within 5 standard errors + 0.2%;
  - at depth 4, mixed and twin agree per lit block and channel within 5 combined standard errors + 0.2%,
    which covers light samples at secondary vertices and double counting through the plate's reflection;
  - BR_ACCEL and BR_CUDA_ACCEL set to linear and to bvh give identical mixed and sparse frames.
"""
from pathlib import Path
import array
import math
import os
import struct
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build" / "masked_mesh_lights"
W = H = 32
SPP = 1024
SEEDS = (37, 38, 39, 40)
FOV = 39.5977541
TAN = math.tan(math.radians(FOV) / 2)
EYE = 8.0
ALBEDO = .8
COLOR = (.09, .8, 1.)
MIXED = (0., .8, 1.)  # mixed and twin: red is then constant light alone
STEEL = "mat steel .8 .8 .8 principled 0 .5 multiscatter emission .09 .8 1 blue .195 .957 0 7.2 1"
GLOW = "mat glow .8 .8 .8 principled 0 .5 multiscatter emission 1 .5 .2 blue 0 1 2 5 1"
PLAIN = "mat plain .8 .8 .8 principled 0 .5 multiscatter"
PLATE = (-1.6, -.4, -.6, .6)  # z = 1, mr texture over the whole plate
TEX = 8
LIT = {(1, 1): .957, (2, 5): 1., (3, 2): .9, (3, 3): .9, (5, 2): .6, (6, 6): .3, (4, 4): .21}
BLOCKER = (-1.25, -.75, -.5, .15, .75)
LAMP = (.8, 1.1, -.15, .15)
LAMP_RGB = (30., 3., 1.5)
GLOW_TRI = ((.2, .6), (.8, .6), (.2, 1.2))
SP_PLATE = (-1.64, -.36, -.64, .64)
SP_TEX = 128
SP_T = (SP_PLATE[1] - SP_PLATE[0]) / SP_TEX
SP_ACTIVE = {(80, 40): .957, (81, 40): .8, (80, 41): .6, (81, 41): .4}
F32_FROM_MIN = struct.unpack(">f", struct.pack(">f", .195))[0]
# Limits: black pixels, standard errors, relative bias, noise against BSDF-only sampling, red noise of mixed
# against lamp, share of nonzero samples for a block to be measured.
BLACK, SIGMAS, BIAS, NOISE, SHARE, MEASURABLE = 1e-6, 5, .002, .5, 1.5, .25


def strength(blue):
    return min(max((blue - .195) / (.957 - .195) * 7.2, 0.), 7.2)


def hexf(x):
    return struct.pack(">f", x).hex()


# ---------------------------------------------------------------- scenes

def header(lines):
    lines += ["camera 0 0 8 0 0 7 0 1 0 %s" % FOV, "world 0 0 0", "mat floor 0.8 0.8 0.8",
              "tri floor -30 -30 0 30 -30 0 30 30 0", "tri floor -30 -30 0 30 30 0 -30 30 0"]


def quad(lines, mat, x0, x1, y0, y1, z, suffix=lambda *corners: ""):
    for (a, b, c) in (((x0, y0), (x1, y0), (x1, y1)), ((x0, y0), (x1, y1), (x0, y1))):
        lines.append("tri %s %s%s" % (mat, " ".join("%.9g %.9g %.9g" % (p[0], p[1], z) for p in (a, b, c)),
                                      suffix(a, b, c)))


def texture(lines, size, blue):
    lines.append("tex t0 %d %d linear" % (size, size))
    for j in range(size):  # bottom row first; red is roughness .5, green metallic 0
        lines.append("row " + "".join(hexf(.5) + hexf(0.) + hexf(blue(i, j)) for i in range(size)))


def mr(rect, filt):
    x0, x1, y0, y1 = rect

    def suffix(*corners):
        return " mr t0 %s %s" % (filt, " ".join("%.9g %.9g" % ((x - x0) / (x1 - x0), (y - y0) / (y1 - y0))
                                                for x, y in corners))
    return suffix


def plate_blue(i, j):
    return LIT.get((i, j), (0., .1, .19)[(3 * i + 5 * j) % 3])


def scene(name):
    lines = ["# masked_mesh_lights %s, generated by tests/masked_mesh_lights.py" % name]
    header(lines)
    color = MIXED if name in ("mixed", "twin") else COLOR
    lines += [STEEL.replace("emission .09 .8 1", "emission %g %g %g" % color), GLOW, PLAIN, "mat blocker 0 0 0",
              "mat lamp 0 0 0 emission %g %g %g" % LAMP_RGB]
    if name == "sparse":
        def blue(i, j):
            if (i, j) in SP_ACTIVE:
                return SP_ACTIVE[(i, j)]
            if 79 <= i <= 82 and 39 <= j <= 42:
                return F32_FROM_MIN
            return (0., .1, .19)[(3 * i + 5 * j) % 3]
        texture(lines, SP_TEX, blue)

        def grid(centre):  # texel units: coarse every 4 texels, 0.4-texel steps over the support
            fine = [centre - 1.6 + .4 * k for k in range(9)]
            return sorted(set(fine + [4. * k for k in range(33) if not centre - 1.6 < 4. * k < centre + 1.6]))
        us, vs = grid(81.), grid(41.)
        x0, _, y0, _ = SP_PLATE
        for b0, b1 in zip(vs, vs[1:]):
            for a0, a1 in zip(us, us[1:]):
                quad(lines, "steel", x0 + a0 * SP_T, x0 + a1 * SP_T, y0 + b0 * SP_T, y0 + b1 * SP_T, 1.,
                     mr(SP_PLATE, "linear_extend"))
        return "\n".join(lines) + "\n"
    texture(lines, TEX, plate_blue)
    x0, x1, y0, y1 = PLATE
    if name == "twin":
        tw, th = (x1 - x0) / TEX, (y1 - y0) / TEX
        for j in range(TEX):
            for i in range(TEX):
                s = strength(plate_blue(i, j))
                mat = "plain"
                if s:
                    mat = "t%d_%d" % (i, j)
                    lines.insert(2, "mat %s .8 .8 .8 principled 0 .5 multiscatter emission %.9g %.9g %.9g"
                                 % ((mat,) + tuple(s * c for c in color)))
                quad(lines, mat, x0 + i * tw, x0 + (i + 1) * tw, y0 + j * th, y0 + (j + 1) * th, 1.)
    else:
        xs = [x0 + (x1 - x0) * k / 5 for k in range(6)]
        ys = [y0 + (y1 - y0) * k / 5 for k in range(6)]
        for j in range(5):
            for i in range(5):
                quad(lines, "steel", xs[i], xs[i + 1], ys[j], ys[j + 1], 1., mr(PLATE, "closest"))
    lines.append("tri glow %s" % " ".join("%g %g 1" % p for p in GLOW_TRI))
    quad(lines, "blocker", *BLOCKER)
    if name != "occluded":
        quad(lines, "lamp", *LAMP, 1.)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- closed forms

def psa(px, py, x0, x1, y0, y1, h):
    """Cosine-weighted solid angle of a horizontal rectangle at height h above (px, py, 0), normal +z."""
    if x1 <= x0 or y1 <= y0:
        return 0.
    vs = []
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        dx, dy = x - px, y - py
        n = math.sqrt(dx * dx + dy * dy + h * h)
        vs.append((dx / n, dy / n, h / n))
    total = 0.
    for k in range(4):
        a, b = vs[k], vs[(k + 1) % 4]
        cx, cy, cz = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
        ln = math.sqrt(cx * cx + cy * cy + cz * cz)
        if ln > 0:
            total += math.atan2(ln, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) * cz / ln
    return abs(total) / 2


def visible(px, py, rect):
    """PSA of rectangle rect at z = 1 minus the part hidden by the blocker."""
    x0, x1, y0, y1 = rect
    full = psa(px, py, x0, x1, y0, y1, 1.)
    bx0, bx1, by0, by1, bz = BLOCKER
    k = 1 / bz
    s = (px + (bx0 - px) * k, px + (bx1 - px) * k, py + (by0 - py) * k, py + (by1 - py) * k)
    return max(full - psa(px, py, max(s[0], x0), min(s[1], x1), max(s[2], y0), min(s[3], y1), 1.), 0.)


def texel_rects():
    x0, x1, y0, y1 = PLATE
    tw, th = (x1 - x0) / TEX, (y1 - y0) / TEX
    return [((x0 + i * tw, x0 + (i + 1) * tw, y0 + j * th, y0 + (j + 1) * th), strength(b))
            for (i, j), b in LIT.items()]


def tent(x, y):
    s = 0.
    for (i, j), b in SP_ACTIVE.items():
        cx, cy = SP_PLATE[0] + (i + .5) * SP_T, SP_PLATE[2] + (j + .5) * SP_T
        s += strength(b) * max(0., 1 - abs(x - cx) / SP_T) * max(0., 1 - abs(y - cy) / SP_T)
    return s


def gauss(n):
    nodes = {2: ((-1 / math.sqrt(3), 1.), (1 / math.sqrt(3), 1.)),
             3: ((-math.sqrt(.6), 5 / 9), (0., 8 / 9), (math.sqrt(.6), 5 / 9))}[n]
    return [((x + 1) / 2, w / 2) for x, w in nodes]


def sparse_sources():
    """(x, y, S dA, S^2 dA) at 3x3 Gauss points of each texel cell between active texel centres."""
    out = []
    for ci in range(79, 82):
        for cj in range(39, 42):
            for a, wa in gauss(3):
                for b, wb in gauss(3):
                    x = SP_PLATE[0] + (ci + .5 + a) * SP_T
                    y = SP_PLATE[2] + (cj + .5 + b) * SP_T
                    s, da = tent(x, y), wa * wb * SP_T * SP_T
                    out.append((x, y, s * da, s * s * da))
    return out


def integral():
    return SP_T * SP_T * sum(strength(b) for b in SP_ACTIVE.values())


def surface(name, sx, sy):
    """What the camera ray through film point (sx, sy) hits: (kind, x, y)."""
    x, y = sx * (EYE - 1), sy * (EYE - 1)
    if name == "sparse":
        p = SP_PLATE
        if p[0] <= x <= p[1] and p[2] <= y <= p[3]:
            return "plate", x, y
        return "floor", sx * EYE, sy * EYE
    p = PLATE
    if p[0] <= x <= p[1] and p[2] <= y <= p[3]:
        tx = min(int((x - p[0]) / (p[1] - p[0]) * TEX), TEX - 1)
        ty = min(int((y - p[2]) / (p[3] - p[2]) * TEX), TEX - 1)
        return ("texel" if (tx, ty) in LIT else "dark"), x, y
    if name != "occluded" and LAMP[0] <= x <= LAMP[1] and LAMP[2] <= y <= LAMP[3]:
        return "lamp", x, y
    (ax, ay), (bx, by), (cx, cy) = GLOW_TRI
    if x >= ax and y >= ay and (x - ax) / (bx - ax) + (y - ay) / (cy - ay) <= 1:
        return "dark", x, y
    zb = BLOCKER[4]
    x, y = sx * (EYE - zb), sy * (EYE - zb)
    if BLOCKER[0] <= x <= BLOCKER[1] and BLOCKER[2] <= y <= BLOCKER[3]:
        return "dark", x, y
    return "floor", sx * EYE, sy * EYE


def floor_point(name, x, y, sources):
    """(mean RGB, second moment RGB) of one cosine-sampled BSDF estimate at floor point (x, y)."""
    k = ALBEDO / math.pi
    mean, square = [0.] * 3, [0.] * 3
    if name == "sparse":
        f1 = f2 = 0.
        for sx, sy, w1, w2 in sources:
            r2 = (sx - x) ** 2 + (sy - y) ** 2 + 1
            f1, f2 = f1 + w1 / (r2 * r2), f2 + w2 / (r2 * r2)
        parts = [(COLOR, f1, f2)]
    else:
        f1 = f2 = 0.
        for rect, s in texel_rects():
            v = visible(x, y, rect)
            f1, f2 = f1 + s * v, f2 + s * s * v
        parts = [(MIXED if name == "mixed" else COLOR, f1, f2)]
        if name != "occluded":
            v = visible(x, y, LAMP)
            parts.append((LAMP_RGB, v, v))
    for rgb, f1, f2 in parts:
        for c in range(3):
            mean[c] += k * rgb[c] * f1
            square[c] += ALBEDO * k * rgb[c] ** 2 * f2  # (albedo L)^2 weighted by cos / pi
    return mean, square


def model(name):
    """Per pixel (kind, mean RGB, BSDF-only per-sample variance RGB); kind lit, black, plate or edge.
    For sparse plate pixels the mean is the exact pixel integral of the emission."""
    sources = sparse_sources() if name == "sparse" else None
    film = lambda v, n: TAN * (2 * v / n - 1)
    frame = []
    for py in range(H):
        for px in range(W):
            kinds = {surface(name, film(px + a, W), film(py + b, H))[0] for a in (0, .5, 1) for b in (0, .5, 1)}
            means = {}
            for n in (2, 3):
                pts = [(px + a, py + b, wa * wb) for a, wa in gauss(n) for b, wb in gauss(n)]
                acc, sq, vals = [0.] * 3, [0.] * 3, []
                for fx, fy, w in pts:
                    kind, x, y = surface(name, film(fx, W), film(fy, H))
                    kinds.add(kind)
                    if kind == "floor":
                        m, s = floor_point(name, x, y, sources)
                    else:
                        m, s = (0.,) * 3, (0.,) * 3
                    vals.append((w, m))
                    for c in range(3):
                        acc[c] += w * m[c]
                        sq[c] += w * s[c]
                var = [sq[c] - acc[c] ** 2 for c in range(3)]  # includes the spread over the pixel
                means[n] = (acc, var)
            mean, var = means[3]
            if kinds == {"floor"} and sum(mean) > 0 and abs(sum(means[2][0]) - sum(mean)) <= 1e-3 * sum(mean):
                frame.append(("lit", mean, var))
            elif kinds == {"dark"}:
                frame.append(("black", (0.,) * 3, (0.,) * 3))
            elif name == "sparse" and kinds == {"plate"}:
                e = [film(v, W) * (EYE - 1) for v in (px, px + 1)], [film(v, H) * (EYE - 1) for v in (py, py + 1)]
                area = (e[0][1] - e[0][0]) * (e[1][1] - e[1][0])
                total = 0.
                for (i, j), b in SP_ACTIVE.items():
                    cx, cy = SP_PLATE[0] + (i + .5) * SP_T, SP_PLATE[2] + (j + .5) * SP_T
                    total += strength(b) * hat(*e[0], cx) * hat(*e[1], cy)
                frame.append(("black" if total == 0 else "plate", tuple(total / area * c for c in COLOR), None))
            else:
                frame.append(("edge", None, None))
    return frame


def hat(a, b, c):
    """Integral of max(0, 1 - |x - c| / SP_T) over [a, b]."""
    def antiderivative(x):
        u = min(max((x - c) / SP_T, -1.), 1.)
        return (u + 1) ** 2 / 2 if u < 0 else 1 - (1 - u) ** 2 / 2
    return SP_T * (antiderivative(b) - antiderivative(a))


# ---------------------------------------------------------------- rendering and checks

def read(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", "%s is not an RGB PFM" % path
        assert list(map(int, f.readline().split())) == [W, H], "%s is not %dx%d" % (path, W, H)
        assert float(f.readline()) == -1, "%s is not little-endian" % path
        rgb = array.array("f", f.read())
    assert len(rgb) == W * H * 3, "%s is truncated" % path
    return rgb


def run(exe, name, spp, depth, seed, mode=None):
    path = BUILD / ("%s.%s.d%d.s%d%s.pfm" % (name, Path(exe).name, depth, seed, "." + mode if mode else ""))
    env = dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode) if mode else None
    result = subprocess.run([exe, str(BUILD / (name + ".br")), str(path), str(W), str(H), str(spp), str(depth),
                             str(seed)], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
    if result.returncode:
        raise RuntimeError("%s exited with %d: %s" % (exe, result.returncode, result.stderr.strip()[-800:]))
    return read(path)


def stats(frames):
    """Per pixel and channel: mean over seeds and variance of that mean."""
    n = len(frames)
    mean = [sum(f[i] for f in frames) / n for i in range(W * H * 3)]
    var = [sum((f[i] - mean[i]) ** 2 for f in frames) / (n - 1) / n for i in range(W * H * 3)]
    return mean, var


def groups(lit):
    out = {"frame": lit}
    for i in lit:
        out.setdefault(((i // W) // 8, (i % W) // 8), []).append(i)
    return {k: v for k, v in out.items() if k == "frame" or len(v) >= 16}


def agree(frames, want, want_var, lit, m, label):
    """Block and frame energy against an expectation with its own variance (zero for closed forms)."""
    mean, var = stats(frames)
    worst, skipped, found = (0., ""), 0, []
    for key, members in groups(lit).items():
        nonzero = sum(f[3 * i + 1] > 0 for f in frames for i in members) / (len(frames) * len(members))
        if key != "frame" and nonzero < MEASURABLE:
            skipped += 1
            continue
        for c in range(3):
            got = sum(mean[3 * i + c] for i in members)
            exp = sum(want[3 * i + c] for i in members)
            sigma = math.sqrt(sum(var[3 * i + c] + want_var[3 * i + c] for i in members))
            score = abs(got - exp) / (SIGMAS * sigma + BIAS * abs(exp))
            if key == "frame":
                m["%s energy %s" % (label, "rgb"[c])] = got / exp - 1
            if score > worst[0]:
                worst = (score, "%s %s %.6g vs %.6g" % (key, "rgb"[c], got / len(members), exp / len(members)))
    m["%s worst score" % label], m["%s skipped blocks" % label] = worst[0], skipped
    if worst[0] > 1:
        found.append("%s outside %g standard errors + %g: %s" % (label, SIGMAS, BIAS, worst[1]))
    return found


def rel_l2(frame, want, lit, channels=(0, 1, 2)):
    num = sum((frame[3 * i + c] - want[3 * i + c]) ** 2 for i in lit for c in channels)
    return math.sqrt(num / sum(want[3 * i + c] ** 2 for i in lit for c in channels))


def check(exes, verbose):
    names = ("occluded", "mixed", "twin", "sparse")
    BUILD.mkdir(parents=True, exist_ok=True)
    for name in names:
        (BUILD / (name + ".br")).write_text(scene(name))
    models = {name: model(name) for name in ("occluded", "mixed", "sparse")}
    models["twin"] = models["mixed"]  # same expected image; pixels that see texels are excluded either way
    failures = []
    for exe in exes:
        noise = {}
        for name in names:
            frame = models[name]
            label, m, found = "%s %s" % (exe, name), {}, []
            try:
                frames = [run(exe, name, SPP, 1, seed) for seed in SEEDS]
            except (RuntimeError, AssertionError, OSError) as e:
                failures.append("%s: %s" % (label, e))
                continue
            want = [v for kind, mean, _ in frame for v in (mean if kind in ("lit", "plate") else (0.,) * 3)]
            lit = [i for i, p in enumerate(frame) if p[0] == "lit"]
            black = [i for i, p in enumerate(frame) if p[0] == "black"]
            m["lit pixels"], m["black pixels"] = len(lit), len(black)
            m["max black"] = max((abs(f[3 * i + c]) for f in frames for i in black for c in range(3)), default=0)
            if m["max black"] > BLACK:
                found.append("pixels that see no emission reach %.3g, limit %g" % (m["max black"], BLACK))
            found += agree(frames, want, [0.] * len(want), lit, m, "lit floor")
            bsdf = math.sqrt(sum(frame[i][2][c] for i in lit for c in range(3)) / SPP
                             / sum(frame[i][1][c] ** 2 for i in lit for c in range(3)))
            errors = [rel_l2(f, want, lit) for f in frames]
            m["lit rel L2"], m["noise vs BSDF only"] = sum(errors) / len(errors), sum(errors) / len(errors) / bsdf
            noise[name] = sum(rel_l2(f, want, lit, (0,)) for f in frames) / len(frames)
            if name in ("occluded", "sparse") and m["noise vs BSDF only"] > NOISE:
                found.append("lit relative L2 %.4f is %.2f times the %.4f expected from BSDF sampling alone, limit "
                             "%g; masked emitters are not sampled as lights" % (
                                 m["lit rel L2"], m["noise vs BSDF only"], bsdf, NOISE))
            if name == "sparse":
                plate = [i for i, p in enumerate(frame) if p[0] == "plate"]
                area = (2 * TAN / W * (EYE - 1)) ** 2
                sums = [sum(f[3 * i + c] for i in plate for c in range(3)) * area / sum(COLOR) for f in frames]
                got = sum(sums) / len(sums)
                se = math.sqrt(sum((s - got) ** 2 for s in sums) / (len(sums) - 1) / len(sums))
                m["plate integral"], m["analytic integral"] = got, integral()
                if abs(got - integral()) > SIGMAS * se + BIAS * integral():
                    found.append("camera-visible plate integral %.7g, analytic %.7g (standard error %.2g)"
                                 % (got, integral(), se))
            report(label, m, verbose)
            failures.extend("%s: %s" % (label, p) for p in found)
        if "mixed" in noise and "twin" in noise:
            ratio = noise["mixed"] / noise["twin"]
            report("%s mixed" % exe, {"red rel L2 vs twin": ratio}, verbose)
            if ratio > SHARE:
                failures.append("%s mixed: red (constant light) relative L2 is %.2f times twin's, limit %g; masked "
                                "emitters take the constant emitter's light samples" % (exe, ratio, SHARE))
        try:  # depth 4 against the constant-emission twin
            a = [run(exe, "mixed", SPP, 4, seed) for seed in SEEDS]
            b = [run(exe, "twin", SPP, 4, seed + 100) for seed in SEEDS]
            mean_b, var_b = stats(b)
            lit = [i for i, p in enumerate(models["mixed"]) if p[0] == "lit"]
            m = {}
            found = agree(a, mean_b, var_b, lit, m, "depth 4 vs twin")
            report("%s mixed depth 4" % exe, m, verbose)
            failures.extend("%s mixed depth 4: %s" % (exe, p) for p in found)
            for name in ("mixed", "sparse"):
                if run(exe, name, 64, 4, 37, "linear") != run(exe, name, 64, 4, 37, "bvh"):
                    failures.append("%s %s: linear and BVH traversal produced different frames" % (exe, name))
        except (RuntimeError, AssertionError, OSError) as e:
            failures.append("%s depth 4: %s" % (exe, e))
    return failures


def report(label, m, verbose):
    if verbose:
        print(label, " ".join("%s %s" % (k, "%.5g" % v if isinstance(v, float) else v) for k, v in m.items()),
              flush=True)


def main(argv):
    verbose = "-v" in argv
    exes = [a for a in argv if a != "-v"]
    if not exes or any(a.startswith("-") for a in exes):
        sys.exit(__doc__)
    for exe in exes:
        if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
            sys.exit("masked_mesh_lights: %s is not an executable; build it first, for example make %s" % (exe, exe))
    failures = check(exes, verbose)
    if failures:
        print("\n".join("masked_mesh_lights: FAIL " + f for f in failures), file=sys.stderr)
        print("masked_mesh_lights: frames are in %s; rerun with -v for all measurements" % BUILD, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
