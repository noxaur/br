"""Check homogeneous media (medium records) against Beer-Lambert and direct single-scattering closed forms.

  python3 tests/media.py [-v] build/br [build/br-metal build/br-cuda]

Needs only Python 3 and the given executables, so ./br run --fixture media runs it on any backend. Scenes are
generated into build/media. Success prints nothing. A failure prints the executable, case, measurement and limit,
then exits with status 1. -v prints every measurement and notes grouped paths an executable does not offer.

Media follow the scene contract: medium xmin ymin zmin xmax ymax zmax sr sg sb ar ag ab g alpha, sigma_t = sigma_s +
sigma_a, overlapping boxes add, Draine(g, alpha) phase (alpha 0 is Henyey-Greenstein), and novolume on an analytic
light removes its in-scattering but keeps its surface light and shadow attenuation. Every visibility segment (camera,
BSDF, surface shadow, emitter NEE and in-scatter shadow) is attenuated over its full clipped length; the in-scatter
estimate includes analytic lights, mesh emitters, world light and volume emission on segments b < depth.
Inside and depth isolate extinction of world light with novolume. See tests/blackbox_render.py for world scattering.
The closed forms here are pure Python (Gauss-Legendre over the film, the segment and area lights). The same model
matches Blender 5.3 Cycles at Volume Bounces 0: absorption, overlap and shadows to 1e-6, Draine single scattering to
5e-5, and spot and point quadrants of the scatter scenes below to 4e-4. The Liberty Prime Cold nave point-light
measurement is re-derived on every run. One exception: Cycles mixes the phases of overlapping media with different
phases and colours per closure, not per channel, and is off by up to 15% on scatter_overlap; this test keeps the
physical per-channel mixture of the scene contract.

Cases (depth 1 unless stated, black world unless stated, 4 seeds 37-40):
  absorb    camera outside, five boxes 0.25-4 thick over an emitter of radiance 1, RGB sigma_s and sigma_a: the camera
            ray sees exp(-sigma_t L). Every pixel away from silhouettes within 2e-4 plus a quarter of its spread;
            the media-free twin is exactly 1.
  inside    camera inside one box: emitter strips 0.5-4 ahead and the world seen through the far face. Per pixel.
  overlap   partially overlapping boxes, a box nested in another and one that straddles the emitter, so only the
            part before the hit counts. Per pixel.
  shadow_*  a floor lit from the side through a slab covering y >= 0 only; camera rays never enter it. point, spot,
            area, ellipse, mesh (emitter-table NEE), novolume point and many (two groups of four mixed lights). 4x4
            blocks of the slab and media-free frames within 5 standard errors + 0.05% (point, spot) or 0.2%, the
            shadowed/clear half ratio within 5 SE + 0.2%, and for point lights the rows whose shadow rays miss the
            slab byte-identical to the media-free frame.
  scatter_* 12x12 view through a scattering box at the black world: point (Draine g .31 alpha .61, a black card
            shadows part of the box), spot (HG), area, ellipse, overlap (two boxes, different phases and colours),
            inside (camera in the box) and many (nine lights, one novolume). Quadrants within 5 SE + 0.2%.
            novolume lights alone leave the frame exactly black.
  depth     a floor under a grey world with a lit scattering box beside the view. Depth 1 sees the world through the
            box on the bounce segment without its in-scattering; depth 2 adds it. 5 SE + 0.2%.
  controls  no medium, a medium no ray reaches (under the floor, where only rays leaving the scene would go) and an
            all-zero medium give byte-identical frames at depths 1 and 3.
  overflow  a 3e38 point light, which the float32 loaders accept, whose unattenuated light terms overflow float32
            near it. sealed: in an opaque box (T = 0) it changes nothing at depth 2, byte for byte, on the floor or
            through a lit slab's in-scattering, and alone it leaves the frame exactly black. open: unsealed, the
            pixels near it are +inf (truly unrepresentable) and none is NaN, with or without media. surface and scatter: inside an
            absorbing box only the unattenuated terms overflow; the floor and the in-scattering through a slab
            beside the box must match their closed forms (finite) within 5 SE + 1%. dense: a camera inside a dense
            scattering box looks past the light; sigma_s * sum / pdf of a sample overflows before the camera
            transmittance, the attenuated estimate and its 8-sample sum do not. Frame mean within 5 SE + 1%.
  accel     BR_ACCEL / BR_CUDA_ACCEL linear and bvh give identical frames on scatter_point and shadow_area.
  grouped   where --grouped-lights is accepted (CUDA, Metal from 4d309b1; CUDA must accept it): shadow_many,
            scatter_many and overflow again with the flag, covering the picked and the own-ray paths.
"""
from pathlib import Path
import array
import math
import os
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build" / "media"
SEEDS = (37, 38, 39, 40)
SIGMAS = 5
VERBOSE = False
FAILS = []
NOTES = []
FOUR_PI = 4 * math.pi


# ---------------------------------------------------------------- vector and closed-form helpers

def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    return mul(a, 1 / math.sqrt(dot(a, a)))


def phase(mu, g, alpha):
    """Normalised Draine phase; alpha 0 is Henyey-Greenstein. mu = dot(ray direction, direction to the light)."""
    g2 = g * g
    return (1 - g2) * (1 + alpha * mu * mu) / (FOUR_PI * (1 + alpha * (1 + 2 * g2) / 3) * (1 + g2 - 2 * g * mu) ** 1.5)


def clip(o, d, lo, hi, tmax=math.inf):
    t0, t1 = 0.0, tmax
    for k in range(3):
        if d[k] == 0:
            if not lo[k] <= o[k] <= hi[k]:
                return None
            continue
        a, b = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return (t0, t1) if t1 > t0 else None


def tau(media, o, d, tmax=math.inf):
    out = [0.0, 0.0, 0.0]
    for m in media:
        c = clip(o, d, m.lo, m.hi, tmax)
        if c:
            for k in range(3):
                out[k] += (m.ss[k] + m.sa[k]) * (c[1] - c[0])
    return out


def gauss(n):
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


def cells_rule(n, cells):
    """Composite Gauss-Legendre rule on [0, 1]: n points in each of cells equal cells."""
    gx, gw = gauss(n)
    return [(c + x) / cells for c in range(cells) for x in gx], [w / cells for c in range(cells) for w in gw]


class Medium:
    def __init__(self, lo, hi, ss, sa, g=0.0, alpha=0.0):
        self.lo, self.hi, self.ss, self.sa, self.g, self.alpha = lo, hi, ss, sa, g, alpha

    def line(self):
        return "medium " + " ".join("%.9g" % v for v in (*self.lo, *self.hi, *self.ss, *self.sa, self.g, self.alpha))


class Light:
    """Analytic light in br's scene units. samples() gives (position, weight, Ls(x) per unit weight) points whose
    weighted sum is the light's radiance-transport kernel: I / r^2 for points and spots, the area average for areas."""

    def __init__(self, kind, pos, power, u=None, v=None, back=None, angle=None, blend=None, volume=True):
        self.kind, self.pos, self.power, self.u, self.v = kind, pos, power, u, v
        self.back, self.angle, self.blend, self.volume = back, angle, blend, volume
        if kind == "spot":
            self.cone = math.cos(math.radians(angle) / 2)
            self.smooth = min(1 / ((1 - self.cone) * blend), 1e30) if blend > 0 else 1e30
        if kind in ("area", "ellipse"):
            self.normal = unit(cross(u, v))

    def line(self):
        f = lambda vs: " ".join("%.9g" % x for x in vs)
        if self.kind == "point":
            s = "point %s %s" % (f(self.pos), f(self.power))
        elif self.kind == "spot":
            s = "spot %s %s %s %s %.9g %.9g %s" % (f(self.pos), f(self.u), f(self.v), f(self.back), self.angle,
                                                    self.blend, f(self.power))
        else:
            s = "%s %s %s %s %s" % (self.kind, f(self.pos), f(self.u), f(self.v), f(self.power))
        return s + ("" if self.volume else " novolume")

    def points(self, n=4, cells=4):
        """(position, weight, scale(p, x)) with the sum of weight * scale * power / r^2 the received kernel. Area
        lights use n x n Gauss points in each of cells x cells sub-squares, so a shadow edge across the light
        (the slab boundary) costs little accuracy."""
        if self.kind == "point":
            return [(self.pos, 1.0, lambda p, x: 1.0)]
        if self.kind == "spot":
            def spot(p, x):
                r = sub(x, p)
                t = (dot(unit(r), unit(self.back)) - self.cone) * self.smooth
                return 0.0 if t <= 0 else 1.0 if t >= 1 else (3 - 2 * t) * t * t
            return [(self.pos, 1.0, spot)]
        xs, ws = cells_rule(n, cells)
        out = []
        facing = lambda p, x: max(0.0, dot(self.normal, unit(sub(p, x)))) / math.pi
        for a, wa in zip(xs, ws):
            for b, wb in zip(xs, ws):
                if self.kind == "area":
                    p = add(self.pos, add(mul(self.u, a - .5), mul(self.v, b - .5)))
                    out.append((p, wa * wb, facing))
                else:  # uniform disk of radius 1/2 in (u, v); Gauss in the radius keeps the rule smooth
                    phi = 2 * math.pi * b
                    p = add(self.pos, add(mul(self.u, .5 * a * math.cos(phi)), mul(self.v, .5 * a * math.sin(phi))))
                    out.append((p, 2 * a * wa * wb, facing))
        return out


def blocked(p, x, rects):
    """Segment p -> x crosses an axis-aligned rectangle (axis, value, (lo, hi) of the other two axes)."""
    for axis, val, lo, hi in rects:
        a, b = p[axis] - val, x[axis] - val
        if a * b >= 0:
            continue
        t = a / (a - b)
        q = add(p, mul(sub(x, p), t))
        others = [k for k in range(3) if k != axis]
        if all(lo[i] <= q[k] <= hi[i] for i, k in enumerate(others)):
            return True
    return False


def surface(x, n, albedo, lights, media, emitters=(), rects=()):
    """Direct radiance of a Lambertian point: albedo / pi * sum of kernel * cos * T(shadow segment).
    emitters: (corner, edge1, edge2, radiance) rectangles lit by the emitter-table NEE."""
    out = [0.0, 0.0, 0.0]
    for l in lights:
        for p, w, scale in l.points():
            v = sub(p, x)
            r2 = dot(v, v)
            c = dot(n, v) / math.sqrt(r2)
            if c <= 0 or blocked(p, x, rects):
                continue
            k = w * scale(p, x) * c / r2
            if k == 0:
                continue
            t = tau(media, x, unit(v), math.sqrt(r2))
            for i in range(3):
                out[i] += albedo[i] / math.pi * l.power[i] * k * math.exp(-t[i])
    xs, ws = cells_rule(4, 4)
    for corner, e1, e2, le in emitters:
        area = math.sqrt(dot(cross(e1, e2), cross(e1, e2)))
        en = unit(cross(e1, e2))
        for a, wa in zip(xs, ws):
            for b, wb in zip(xs, ws):
                p = add(corner, add(mul(e1, a), mul(e2, b)))
                v = sub(p, x)
                r2 = dot(v, v)
                d = unit(v)
                c, cl = dot(n, d), abs(dot(en, d))
                if c <= 0 or blocked(p, x, rects):
                    continue
                t = tau(media, x, d, math.sqrt(r2))
                for i in range(3):
                    out[i] += albedo[i] / math.pi * le[i] * wa * wb * area * c * cl / r2 * math.exp(-t[i])
    return out


def inscatter(media, o, d, lights, tmax=math.inf, segs=16, order=4, rects=(), light_order=(4, 1)):
    """Direct single scattering along o + t d, t in [0, tmax]."""
    gx, gw = gauss(order)
    pts = [(l, p, w, s) for l in lights if l.volume for p, w, s in l.points(*light_order)]
    out = [0.0, 0.0, 0.0]
    for m in media:
        c = clip(o, d, m.lo, m.hi, tmax)
        if not c or max(m.ss) == 0:
            continue
        h = (c[1] - c[0]) / segs
        for s in range(segs):
            for xg, wg in zip(gx, gw):
                t = c[0] + h * (s + xg)
                x = add(o, mul(d, t))
                tc = tau(media, o, d, t)
                for l, p, w, scale in pts:
                    v = sub(p, x)
                    r2 = dot(v, v)
                    wl = mul(v, 1 / math.sqrt(r2))
                    k = w * scale(p, x)
                    if k == 0 or blocked(p, x, rects):
                        continue
                    tl = tau(media, x, wl, math.sqrt(r2))
                    ph = phase(dot(d, wl), m.g, m.alpha) * k / r2 * h * wg
                    for i in range(3):
                        out[i] += m.ss[i] * l.power[i] * ph * math.exp(-tc[i] - tl[i])
    return out


# ---------------------------------------------------------------- camera, scenes, frames

class Camera:
    def __init__(self, eye, target, up, fov, w, h):
        self.eye, self.target, self.up, self.fov, self.w, self.h = eye, target, up, fov, w, h
        self.fw = unit(sub(target, eye))
        self.right = unit(cross(self.fw, up))
        self.upv = cross(self.right, self.fw)
        self.th = math.tan(math.radians(fov) / 2)
        self.tw = self.th * w / h

    def line(self):
        return "camera %s %s %s %.9g" % tuple([" ".join("%.9g" % v for v in a) for a in (self.eye, self.target,
                                                                                            self.up)] + [self.fov])

    def ray(self, fx, fy):
        """Film coordinates in pixels, (0, 0) the top-left corner as br's rows count from the top."""
        px = (2 * fx / self.w - 1) * self.tw
        py = (1 - 2 * fy / self.h) * self.th
        return unit(add(self.fw, add(mul(self.right, px), mul(self.upv, py))))


def quad(lines, mat, corner, e1, e2):
    a, b, c, d = corner, add(corner, e1), add(add(corner, e1), e2), add(corner, e2)
    f = lambda *ps: " ".join("%.9g %.9g %.9g" % p for p in ps)
    lines += ["tri %s %s" % (mat, f(a, b, c)), "tri %s %s" % (mat, f(a, c, d))]


def write(name, cam, world, mats, geometry, lights, media, *, world_scatter=True):
    lines = ["# media %s, generated by tests/media.py" % name, cam.line(), "world %.9g %.9g %.9g" % world]
    if not world_scatter:
        lines[-1] += " novolume"
    lines += mats + geometry + [l.line() for l in lights] + [m.line() for m in media]
    path = BUILD / (name + ".br")
    path.write_text("\n".join(lines) + "\n")
    return path


def read_pfm(path, w, h):
    data = path.read_bytes()
    header, rest = data.split(b"\n", 3)[:3], data.split(b"\n", 3)[3]
    assert header[0] == b"PF" and header[1].split() == [str(w).encode(), str(h).encode()], path
    px = array.array("f")
    px.frombytes(rest[:w * h * 12])
    if float(header[2]) > 0:
        px.byteswap()
    rows = [[tuple(px[(r * w + x) * 3:(r * w + x) * 3 + 3]) for x in range(w)] for r in range(h)]
    return rows[::-1]  # top row first


def render(exe, scene, cam, spp, depth, seed, grouped=False, accel=None):
    out = BUILD / ("%s.%s.%d.%d%s%s.pfm" % (scene.stem, Path(exe).name, depth, seed, ".g" if grouped else "",
                                           "." + accel if accel else ""))
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    if accel:
        env.update(BR_ACCEL=accel, BR_CUDA_ACCEL=accel)
    cmd = [exe] + (["--grouped-lights"] if grouped else []) + [str(scene), str(out), str(cam.w), str(cam.h),
                                                               str(spp), str(depth), str(seed)]
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise RuntimeError("%s failed (%d): %s" % (" ".join(cmd), r.returncode, r.stderr.decode()[-400:]))
    return read_pfm(out, cam.w, cam.h), out.read_bytes()


def frames(exe, scene, cam, spp, depth=1, grouped=False):
    return [render(exe, scene, cam, spp, depth, s, grouped)[0] for s in SEEDS]


def region(fr, rows, cols):
    """Mean and standard error of a region over seeds: per-pixel variance across seeds, pooled."""
    n = len(rows) * len(cols)
    mean, var = [0.0] * 3, [0.0] * 3
    for r in rows:
        for c in cols:
            vals = [f[r][c] for f in fr]
            for k in range(3):
                m = sum(v[k] for v in vals) / len(vals)
                mean[k] += m / n
                var[k] += sum((v[k] - m) ** 2 for v in vals) / (len(vals) - 1) / len(vals) / n / n
    return mean, [math.sqrt(v) for v in var]


def check(exe, case, what, meas, expect, se=(0, 0, 0), rel=2e-4, absol=1e-6):
    bad = []
    for k in range(3):
        lim = SIGMAS * se[k] + rel * abs(expect[k]) + absol
        if not abs(meas[k] - expect[k]) <= lim:
            bad.append("channel %d %.7g vs %.7g limit %.3g" % (k, meas[k], expect[k], lim))
    msg = "%s %s %s: %s expected %s" % (exe, case, what, fmt(meas), fmt(expect))
    if bad:
        FAILS.append(msg + " -- " + "; ".join(bad))
    elif VERBOSE:
        print(msg + " se " + fmt(se), flush=True)


def fmt(v):
    return "(" + ", ".join("%.6g" % x for x in v) + ")"


def film_mean(cam, x0, x1, y0, y1, f, n=3):
    """Mean of f(ray) over the film rectangle [x0,x1] x [y0,y1] in pixels with n x n Gauss points."""
    gx, gw = gauss(n)
    acc = [0.0] * 3
    for a, wa in zip(gx, gw):
        for b, wb in zip(gx, gw):
            v = f(cam.ray(x0 + (x1 - x0) * a, y0 + (y1 - y0) * b))
            acc = [s + wa * wb * t for s, t in zip(acc, v)]
    return acc


def envelope(cam, x, y, f):
    """Values of f at the 5 x 5 film points of pixel (x, y) including its corners."""
    return [f(cam.ray(x + i / 4, y + j / 4)) for i in range(5) for j in range(5)]


def per_pixel(exe, case, cam, fr, f, rel=2e-4, edge=0.02, min_pixels=10):
    """Each pixel's seed mean must match its film mean within rel plus a quarter of the spread of f over the pixel;
    pixels where f jumps by more than edge (relative: a box or emitter silhouette) are skipped."""
    count = 0
    for y in range(cam.h):
        for x in range(cam.w):
            env = envelope(cam, x, y, f)
            lo = [min(v[k] for v in env) for k in range(3)]
            hi = [max(v[k] for v in env) for k in range(3)]
            if any(hi[k] - lo[k] > edge * max(hi[k], 1e-12) for k in range(3)):
                continue
            e = film_mean(cam, x, x + 1, y, y + 1, f, 3)
            m = [sum(fr_[y][x][k] for fr_ in fr) / len(fr) for k in range(3)]
            spread = [(hi[k] - lo[k]) / 4 / SIGMAS for k in range(3)]
            check(exe, case, "pixel %d,%d" % (x, y), m, e, spread, rel=rel)
            count += 1
    if count < min_pixels:
        FAILS.append("%s %s: only %d pixels away from silhouettes, expected at least %d" % (exe, case, count,
                                                                                            min_pixels))


# ---------------------------------------------------------------- cases

# These Beer-Lambert controls isolate extinction while preserving unit camera radiance.
EMIT = "mat lamp 0 0 0 emission 1 1 1 novolume"
FLOOR = "mat floor .8 .8 .8"
BLACK = "mat black 0 0 0"
FLINT_SA = (0.2277, 0.0429, 0.01584)


def case_absorb(exe):
    cam = Camera((0, 0, 30), (0, 0, 0), (0, 1, 0), 12, 48, 16)
    geo = []
    quad(geo, "lamp", (-40, -40, -5), (80, 0, 0), (0, 80, 0))
    media = []
    for i, d in enumerate((0.25, 0.5, 1.0, 2.0, 4.0)):
        x = -6 + 3 * i
        media.append(Medium((x - 1, -10, -d / 2), (x + 1, 10, d / 2), (0.05, 0.1, 0.2), FLINT_SA))
    scene = write("absorb", cam, (0, 0, 0), [EMIT], geo, [], media)
    fr = frames(exe, scene, cam, 16)
    f = lambda d: [math.exp(-t) for t in tau(media, cam.eye, d, 35 / -d[2])]
    per_pixel(exe, "absorb", cam, fr, f, min_pixels=500)
    vac = frames(exe, write("absorb_vacuum", cam, (0, 0, 0), [EMIT], geo, [], []), cam, 16)[:1]
    if any(v != (1.0, 1.0, 1.0) for row in vac[0] for v in row):
        FAILS.append("%s absorb_vacuum: emitter radiance is not exactly 1" % exe)


def case_inside(exe):
    cam = Camera((0, 0, 0), (0, 0, -1), (0, 1, 0), 12, 48, 16)
    world = (0.25, 0.5, 1.0)
    geo = []
    ds = (0.5, 1.0, 2.0, 4.0)
    # emitter strips: strip i covers film columns i*8..i*8+8 at depth d_i; columns 32..48 see the world
    tw = math.tan(math.radians(6)) * 48 / 16
    for i, d in enumerate(ds):
        x0 = (-1 + i * 2 / 6) * tw * d
        x1 = (-1 + (i + 1) * 2 / 6) * tw * d
        quad(geo, "lamp", (x0, -d, -d), (x1 - x0, 0, 0), (0, 2 * d, 0))
    media = [Medium((-30, -30, -6), (30, 30, 5), (0.03, 0.05, 0.08), (0.05, 0.02, 0.01))]
    scene = write("inside", cam, world, [EMIT], geo, [], media, world_scatter=False)
    fr = frames(exe, scene, cam, 16)

    def f(d):
        hit = None
        for i, dd in enumerate(ds):
            t = dd / -d[2]
            x = d[0] * t
            x0 = (-1 + i * 2 / 6) * tw * dd
            x1 = (-1 + (i + 1) * 2 / 6) * tw * dd
            if x0 <= x <= x1:
                hit = t
        t = tau(media, cam.eye, d, hit if hit else math.inf)
        rad = (1, 1, 1) if hit else world
        return [rad[k] * math.exp(-t[k]) for k in range(3)]
    per_pixel(exe, "inside", cam, fr, f, min_pixels=200)


def case_overlap(exe):
    cam = Camera((0, 0, 30), (0, 0, 0), (0, 1, 0), 12, 48, 16)
    geo = []
    quad(geo, "lamp", (-40, -40, -5), (80, 0, 0), (0, 80, 0))
    A = ((0.1, 0.2, 0.3), (0.3, 0.2, 0.1))
    B = ((0.0, 0.0, 0.0), (0.6, 0.9, 1.2))
    media = [Medium((-8, -10, -1), (-2, 10, 1), *A), Medium((-5, -10, 0), (1, 10, 2), *B),
             Medium((2, -10, -1), (5, 10, 1), *A), Medium((3, -10, -.25), (4, 10, .25), *B),
             Medium((6, -10, -6), (8.5, 10, -4), *B)]   # straddles the emitter at z = -5: only 1 unit counts
    scene = write("overlap", cam, (0, 0, 0), [EMIT], geo, [], media)
    fr = frames(exe, scene, cam, 16)
    f = lambda d: [math.exp(-t) for t in tau(media, cam.eye, d, 35 / -d[2])]
    per_pixel(exe, "overlap", cam, fr, f, min_pixels=300)


SLAB = Medium((2.0, 0.0, 0.0), (2.8, 50, 10), (0.3, 0.2, 0.1), (0.1, 0.3, 0.5))
SHADOW_CAM = Camera((0, 0, 6), (0, 0, 0), (0, 1, 0), 30, 24, 24)
MEMO = {}


def memo(key, fn):
    """Closed forms do not depend on the executable; compute each once per run."""
    if key not in MEMO:
        MEMO[key] = fn()
    return MEMO[key]


def shadow_lights(kind):
    if kind == "point":
        return [Light("point", (3.5, 0, 2.5), (6, 5, 4))]
    if kind == "novolume":
        return [Light("point", (3.5, 0, 2.5), (6, 5, 4), volume=False)]
    if kind == "spot":
        return [Light("spot", (3.5, 0, 2.5), (8, 6, 5), (0, 1, 0), unit((-2.5, 0, 3.5)), unit((-3.5, 0, -2.5)),
                      angle=70, blend=0.4)]
    if kind == "area":
        return [Light("area", (3.5, 0, 2.5), (40, 30, 25), (0, 0, -1.0), (0, 1.2, 0))]
    if kind == "ellipse":
        return [Light("ellipse", (3.5, 0, 2.5), (40, 30, 25), (0, 0, -0.8), (0, 1.4, 0))]
    if kind == "many":  # two groups of four, mirrored in y so the slab's shadow can be read as a ratio
        ls = []
        for s in (1, -1):
            ls += [Light("point", (3.4, 0.6 * s, 2.2), (3, 1, .5)),
                   Light("spot", (3.6, 1.1 * s, 3.0), (2, 5, 1), (0, 1, 0), unit((-3, 0, 3.6)), unit((-3.6, 0, -3)),
                         angle=90, blend=0.2),
                   Light("area", (3.5, 0.9 * s, 1.6), (10, 15, 30), (0, 0, -0.5), (0, 0.6, 0)),
                   Light("ellipse", (3.3, 0.3 * s, 3.4), (25, 10, 8), (0, 0, -0.6), (0, 0.5, 0))]
        return ls
    return []


def case_shadow(exe, kind, grouped=False):
    cam = SHADOW_CAM
    lights = shadow_lights(kind)
    emitters = []
    mats = [FLOOR]
    geo = []
    quad(geo, "floor", (-6, -6, 0), (12, 0, 0), (0, 12, 0))
    if kind == "mesh":
        mats.append("mat glow 0 0 0 emission 20 16 12")
        e = ((3.5, -0.6, 3.0), (0, 1.2, 0), (0, 0, -1.0))   # faces -x
        quad(geo, "glow", *e)
        emitters.append((e[0], e[1], e[2], (20, 16, 12)))
    name = "shadow_" + kind
    fr = {}
    for vac in (False, True):
        scene = write(name + ("_vacuum" if vac else ""), cam, (0, 0, 0), mats, geo, lights, [] if vac else [SLAB])
        fr[vac] = frames(exe, scene, cam, 256, grouped=grouped)
    tag = name + (" grouped" if grouped else "")
    floor = lambda media: (lambda d: surface(add(cam.eye, mul(d, cam.eye[2] / -d[2])), (0, 0, 1), (.8, .8, .8),
                                             lights, media, emitters))
    point_like = kind in ("point", "novolume", "spot")
    for vac in (False, True):
        media = [] if vac else [SLAB]
        for by in range(0, cam.h, 4):
            for bx in range(0, cam.w, 4):
                e = memo((name, vac, bx, by), lambda: film_mean(cam, bx, bx + 4, by, by + 4, floor(media), 3))
                m, se = region(fr[vac], range(by, by + 4), range(bx, bx + 4))
                check(exe, tag + (" vacuum" if vac else ""), "block %d,%d" % (bx, by), m, e, se,
                      rel=5e-4 if point_like else 2e-3)
    # mirror: rows above the centre (y > 0) look at floor the slab shadows, rows below at floor it does not
    half = cam.h // 2
    top, tse = region(fr[False], range(0, half), range(cam.w))
    bot, bse = region(fr[False], range(half, cam.h), range(cam.w))
    et = memo((name, "top"), lambda: film_mean(cam, 0, cam.w, 0, half, floor([SLAB]), 4))
    eb = memo((name, "bottom"), lambda: film_mean(cam, 0, cam.w, half, cam.h, floor([SLAB]), 4))
    ratio = [t / b for t, b in zip(top, bot)]
    rse = [r * math.hypot(a / t, c / b) for r, a, t, c, b in zip(ratio, tse, top, bse, bot)]
    check(exe, tag, "shadowed/clear ratio", ratio, [a / b for a, b in zip(et, eb)], rse, rel=2e-3)
    if point_like and not grouped and any(fr[False][0][r] != fr[True][0][r] for r in range(half + 1, cam.h)):
        FAILS.append("%s %s: rows whose shadow rays miss the slab differ from the vacuum frame" % (exe, tag))


SCATTER_BOX = ((-2, -2, -2), (2, 2, 2))
SCATTER_CAM = Camera((0, -9, 0.3), (0, 0, 0.3), (0, 0, 1), 14, 12, 12)
AIR = Medium(SCATTER_BOX[0], SCATTER_BOX[1], (0.05, 0.09, 0.12), (0.01, 0.0, 0.02), 0.31, 0.61)
HG = Medium(SCATTER_BOX[0], SCATTER_BOX[1], (0.08, 0.06, 0.04), (0.0, 0.02, 0.0), -0.4, 0.0)


def scatter_scene(kind):
    cam, rects, geo, media = SCATTER_CAM, [], [], [AIR]
    if kind == "point":
        lights = [Light("point", (0.5, 0.5, 2.6), (20, 18, 15))]
        quad(geo, "black", (-0.5, -2.5, 2.3), (1.0, 0, 0), (0, 2.5, 0))   # shadows part of the box
        rects = [(2, 2.3, (-0.5, -2.5), (0.5, 0.0))]
    elif kind == "spot":
        media = [HG]
        lights = [Light("spot", (-1.0, 0.0, 3.5), (60, 50, 40), (1, 0, 0), (0, 1, 0), (0, 0, -1), angle=50, blend=0.3)]
    elif kind == "area":
        lights = [Light("area", (0.0, 0.5, 2.8), (80, 60, 50), (1.2, 0, 0), (0, 0.8, 0))]
    elif kind == "ellipse":
        media = [HG]
        lights = [Light("ellipse", (1.0, 0.0, 2.8), (80, 60, 50), (1.0, 0, 0), (0, 1.5, 0))]
    elif kind == "overlap":  # different phases and colours: Cycles 5.3 is off here by up to 15% per channel
        media = [Medium((-2, -2, -2), (0.5, 2, 2), AIR.ss, AIR.sa, AIR.g, AIR.alpha),
                 Medium((-0.5, -1, -2), (2, 2, 2), HG.ss, HG.sa, HG.g, HG.alpha)]
        lights = [Light("point", (0.0, 0.0, 2.6), (20, 18, 15)), Light("point", (0.0, 3.0, 0.0), (10, 10, 10))]
    elif kind == "inside":
        cam = Camera((0, -1.5, 0.3), (0, 0, 0.3), (0, 0, 1), 20, 12, 12)
        lights = [Light("point", (0.5, 0.5, 1.5), (20, 18, 15))]
    elif kind == "many":  # two groups of four plus one: grouped in-scatter picks
        lights = [Light("point", (0.5, 0.5, 2.6), (8, 7, 6)),
                  Light("spot", (-1.0, 0.0, 3.5), (30, 25, 20), (1, 0, 0), (0, 1, 0), (0, 0, -1), angle=50, blend=0.3),
                  Light("area", (0.0, 0.5, 2.8), (30, 20, 20), (1.2, 0, 0), (0, 0.8, 0)),
                  Light("point", (-1.5, 1.0, 2.4), (5, 1, 1), volume=False),
                  Light("ellipse", (1.0, 0.0, 2.8), (20, 30, 40), (1.0, 0, 0), (0, 1.5, 0)),
                  Light("point", (0.0, 3.0, 0.0), (6, 6, 9)),
                  Light("point", (1.2, -1.0, -2.6), (4, 8, 4)),
                  Light("spot", (0.0, -3.0, 0.0), (20, 20, 20), (1, 0, 0), (0, 0, 1), (0, 1, 0), angle=40, blend=0.5),
                  Light("point", (-1.0, 0.5, 2.5), (3, 3, 3))]
    elif kind == "novolume":
        lights = [Light("point", (0.5, 0.5, 2.6), (2000, 1800, 1500), volume=False),
                  Light("area", (0.0, 0.5, 2.8), (800, 600, 500), (1.2, 0, 0), (0, 0.8, 0), volume=False)]
    return cam, rects, geo, media, lights


def case_scatter(exe, kind, grouped=False):
    cam, rects, geo, media, lights = scatter_scene(kind)
    scene = write("scatter_" + kind, cam, (0, 0, 0), [BLACK], geo, lights, media)
    fr = frames(exe, scene, cam, 512, grouped=grouped)
    tag = "scatter_" + kind + (" grouped" if grouped else "")
    if kind == "novolume":
        if any(v != (0.0, 0.0, 0.0) for f in fr for row in f for v in row):
            FAILS.append("%s %s: novolume lights in-scatter" % (exe, tag))
        return
    f = lambda d: inscatter(media, cam.eye, d, lights, rects=rects)
    n = 4 if kind == "overlap" else 2   # overlap's box faces cross pixels: more film points per pixel
    px = memo(("scatter", kind), lambda: [[film_mean(cam, x, x + 1, y, y + 1, f, n) for x in range(cam.w)]
                                          for y in range(cam.h)])
    h = cam.h // 2
    for qy in (0, h):
        for qx in (0, cam.w // 2):
            e = [sum(px[y][x][k] for y in range(qy, qy + h) for x in range(qx, qx + h)) / (h * h) for k in range(3)]
            m, se = region(fr, range(qy, qy + h), range(qx, qx + h))
            check(exe, tag, "quadrant %d,%d" % (qx, qy), m, e, se, rel=2e-3)


def hemi(fn, nt, nphi):
    """Integral of cos(theta) f over the hemisphere around +z, divided by pi: Gauss in sin(theta) and phi."""
    gt, gtw = gauss(nt)
    gp, gpw = gauss(nphi)
    acc = [0.0] * 3
    for a, wa in zip(gt, gtw):
        for b, wb in zip(gp, gpw):
            phi = 2 * math.pi * b
            v = fn((a * math.cos(phi), a * math.sin(phi), math.sqrt(max(0.0, 1 - a * a))))
            acc = [c + wa * wb * 2 * a * t for c, t in zip(acc, v)]
    return acc


DEPTH_CAM = Camera((0, 0, 3), (0, 0, 0), (0, 1, 0), 8, 8, 8)
DEPTH_WORLD = (0.2, 0.25, 0.3)
DEPTH_BOX = Medium((0.6, -1.5, 0.2), (2.6, 1.5, 2.2), (0.4, 0.5, 0.6), (0.1, 0.1, 0.1), 0.31, 0.61)
DEPTH_LIGHT = Light("point", (1.6, 0, 3.0), (10, 9, 8))


def depth_closed_forms():
    """Floor radiance at depth 1 (direct + world through the box) and 2 (+ in-scattering on the bounce segment),
    averaged over the measured 4x4 pixel centre with 2x2 film Gauss points."""
    cam = DEPTH_CAM
    d1, d2 = [0.0] * 3, [0.0] * 3
    gx, gw = gauss(2)
    for a, wa in zip(gx, gw):
        for b, wb in zip(gx, gw):
            d = cam.ray(2 + 4 * a, 2 + 4 * b)
            x = add(cam.eye, mul(d, cam.eye[2] / -d[2]))
            direct = surface(x, (0, 0, 1), (.8, .8, .8), [DEPTH_LIGHT], [DEPTH_BOX])
            world = hemi(lambda v: [DEPTH_WORLD[k] * math.exp(-t) for k, t in enumerate(tau([DEPTH_BOX], x, v))],
                         48, 96)
            scat = hemi(lambda v: inscatter([DEPTH_BOX], x, v, [DEPTH_LIGHT], segs=8, order=3), 32, 64)
            for k in range(3):
                d1[k] += wa * wb * (direct[k] + .8 * world[k])
                d2[k] += wa * wb * (direct[k] + .8 * world[k] + .8 * scat[k])
    return d1, d2


def case_depth(exe):
    """Floor (albedo .8) under a grey world; a lit scattering box beside the camera's footprint. Depth 1 sees the
    world through the box on the bounce segment (b = 1 = depth, no in-scatter); depth 2 adds its in-scattering."""
    cam = DEPTH_CAM
    geo = []
    quad(geo, "floor", (-50, -50, 0), (100, 0, 0), (0, 100, 0))
    scene = write("depth", cam, DEPTH_WORLD, [FLOOR], geo, [DEPTH_LIGHT], [DEPTH_BOX], world_scatter=False)
    expect = memo("depth", depth_closed_forms)
    for depth, e in zip((1, 2), expect):
        fr = [render(exe, scene, cam, 1024, depth, s)[0] for s in SEEDS]
        m, se = region(fr, range(2, 6), range(2, 6))
        check(exe, "depth", "depth %d centre" % depth, m, e, se, rel=2e-3)


def case_controls(exe):
    """No medium, a medium no ray reaches and an all-zero medium render byte-identical frames. The unreached box is
    under the floor: a ray only gets below z = 0 past the floor's edge, moving away from the box, and an escaping
    ray clips every box it points at, so a box anywhere above or beside the scene would be reached."""
    cam = Camera((0, -6, 2), (0, 0, 0.5), (0, 0, 1), 40, 24, 16)
    geo = []
    quad(geo, "floor", (-5, -5, 0), (10, 0, 0), (0, 10, 0))
    quad(geo, "floor", (-1, 1, 0), (2, 0, 0), (0, 0, 1.5))
    mats = [FLOOR, "mat glow 0 0 0 emission 4 3 2"]
    quad(geo, "glow", (1.5, -1, 1), (0, 0, 0.5), (0, 0.5, 0))
    lights = [Light("point", (0, -1, 3), (5, 5, 5)), Light("area", (-1, 0, 2.5), (20, 20, 20), (1, 0, 0), (0, 1, 0))]
    variants = {"none": [], "far": [Medium((-1, 2, -3), (1, 4, -2), (1, 1, 1), (1, 1, 1), 0.3, 0.5)],
                "zero": [Medium((-10, -10, -10), (10, 10, 10), (0, 0, 0), (0, 0, 0), 0.0, 0.0)]}
    for seed in (37, 39):
        for depth in (1, 3):
            ref = None
            for name, media in variants.items():
                scene = write("controls_" + name, cam, (0.1, 0.1, 0.1), mats, geo, lights, media)
                img = render(exe, scene, cam, 16, depth, seed)[1]
                if ref is None:
                    ref = img
                elif img != ref:
                    FAILS.append("%s controls: medium %s changes the depth %d seed %d frame" % (exe, name, depth, seed))


HOT = 3e38  # finite in float32, so every loader accepts it; its light terms overflow float32 near it


def finite_frame(exe, tag, img):
    bad = sum(1 for row in img for v in row if not all(math.isfinite(c) for c in v))
    if bad:
        FAILS.append("%s %s: %d non-finite pixels" % (exe, tag, bad))
    return not bad


def case_overflow(exe, grouped=False):
    """Light terms beyond float32 (see the module docstring). Only the attenuated light reaches the frame, so every
    frame but "open" is finite, and "open" must be +inf, never NaN, where its true value is unrepresentable."""
    sfx = " grouped" if grouped else ""
    # sealed and open: a floor at depth 2 under four ordinary lights and a lit scattering slab
    cam = Camera((0, 0, 6), (0, 0, 0), (0, 1, 0), 30, 16, 16)
    geo = []
    quad(geo, "floor", (-6, -6, 0), (12, 0, 0), (0, 12, 0))
    lights = [Light("point", (0.8, 0.4, 3.0), (4, 3, 2)),
              Light("area", (-0.5, -0.5, 3.2), (20, 20, 20), (1, 0, 0), (0, 1, 0)),
              Light("spot", (0.0, 1.0, 3.5), (8, 8, 8), (1, 0, 0), (0, 1, 0), (0, 0, -1), angle=60, blend=0.3),
              Light("ellipse", (1.0, -1.0, 3.0), (10, 8, 6), (0.8, 0, 0), (0, 0.6, 0))]
    hot = Light("point", (0.3, 0.2, 0.1), (HOT, HOT, HOT))  # first in its group, 0.1 above the floor
    slab = Medium((-1, -1, 0), (1, 1, 1), (0.2, 0.2, 0.2), (0.05, 0.05, 0.05), 0.31, 0.61)
    seal = Medium((0.25, 0.15, 0.05), (0.35, 0.25, 0.15), (0, 0, 0), (1e6, 1e6, 1e6), 0, 0)
    out = {}
    for name, ls, media in (("overflow_ref", lights, [slab, seal]), ("overflow_sealed", lights + [hot], [slab, seal]),
                            ("overflow_black", [hot], [slab, seal]), ("overflow_open", lights + [hot], [slab]),
                            ("overflow_vacuum", lights + [hot], [])):
        out[name] = render(exe, write(name, cam, (0, 0, 0), [FLOOR], geo, ls, media), cam, 16, 2, 37, grouped)
    if finite_frame(exe, "overflow sealed" + sfx, out["overflow_sealed"][0]) and \
            out["overflow_sealed"][1] != out["overflow_ref"][1]:
        FAILS.append("%s overflow sealed%s: a sealed 3e38 light changes the frame" % (exe, sfx))
    if any(v != (0.0, 0.0, 0.0) for row in out["overflow_black"][0] for v in row):
        FAILS.append("%s overflow black%s: a sealed 3e38 light alone is not exactly black" % (exe, sfx))
    for name in ("open", "vacuum"):  # vacuum: the same without any medium
        img = out["overflow_" + name][0]
        nan = sum(1 for row in img for v in row if any(math.isnan(c) for c in v))
        inf = sum(1 for row in img for v in row if any(c == math.inf for c in v))
        if nan or not inf:
            FAILS.append("%s overflow %s%s: %d NaN and %d +inf pixels, expected +inf near the light and no NaN"
                         % (exe, name, sfx, nan, inf))
    # surface: the floor beside a 3e38 light inside an absorbing box, seen from above so no camera ray meets the
    # box, plus an ordinary light in the same group. Unattenuated terms reach 9.8e38; attenuated ones, 7e36.
    cam = Camera((0.45, 0, 3), (0.45, 0, 0), (0, 1, 0), 11.4, 16, 16)
    hot = Light("point", (0, 0, 0.2), (HOT, HOT, HOT))
    plain = Light("point", (0.8, 0.4, 2.0), (4, 3, 2))
    box = [Medium((-0.1, -0.1, 0.1), (0.1, 0.1, 0.3), (0, 0, 0), (40, 40, 40), 0, 0)]
    fr = frames(exe, write("overflow_surface", cam, (0, 0, 0), [FLOOR], geo, [hot, plain], box), cam, 64,
                grouped=grouped)
    if all(finite_frame(exe, "overflow surface" + sfx, f) for f in fr):
        def floor(d):
            t = cam.eye[2] / -d[2]
            x = add(cam.eye, mul(d, t))
            tc = tau(box, cam.eye, d, t)
            v = surface(x, (0, 0, 1), (.8, .8, .8), [hot, plain], box)
            return [v[k] * math.exp(-tc[k]) for k in range(3)]
        for by in range(0, cam.h, 4):
            for bx in range(0, cam.w, 4):
                e = film_mean(cam, bx, bx + 4, by, by + 4, floor, 6)
                m, se = region(fr, range(by, by + 4), range(bx, bx + 4))
                check(exe, "overflow surface" + sfx, "block %d,%d" % (bx, by), m, e, se, rel=1e-2)
    # scatter: a slab above a 3e38 light in an absorbing box; scatter points stay 0.1 from the light, where the
    # unattenuated term is 2.4e39 and the attenuated one below 5e30.
    cam = Camera((0, -4, 0.35), (0, 0, 0.35), (0, 0, 1), 6, 12, 12)
    hot = Light("point", (0, 0, 0), (HOT, HOT, HOT))
    plain = Light("point", (0.5, 0.5, 2.6), (20, 18, 15))
    media = [Medium((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1), (0, 0, 0), (200, 200, 200), 0, 0),
             Medium((-0.6, -0.6, 0.1), (0.6, 0.6, 0.6), (1, 1, 1), (0, 0, 0), 0, 0)]
    fr = frames(exe, write("overflow_scatter", cam, (0, 0, 0), [], [], [hot, plain], media), cam, 256,
                grouped=grouped)
    if all(finite_frame(exe, "overflow scatter" + sfx, f) for f in fr):
        f = lambda d: inscatter(media, cam.eye, d, [hot, plain], segs=32, order=4)
        for by in range(0, cam.h, 4):
            for bx in range(0, cam.w, 4):
                e = film_mean(cam, bx, bx + 4, by, by + 4, f, 3)
                m, se = region(fr, range(by, by + 4), range(bx, bx + 4))
                check(exe, "overflow scatter" + sfx, "block %d,%d" % (bx, by), m, e, se, rel=1e-2)
    # dense: at t = 0.6 the unattenuated in-scatter estimate is 5.3e39 and the attenuated one 1.3e37; samples stay
    # below 1.4e37, so 8 of them sum below float32's 3.4e38.
    cam = Camera((0, 0, 0), (1, 0, 0), (0, 0, 1), 2, 4, 4)
    hot = Light("point", (0.6, 0.3, 0), (HOT, HOT, HOT))
    media = [Medium((-1, -1, -1), (1, 1, 1), (10, 10, 10), (0, 0, 0), 0, 0)]
    fr = frames(exe, write("overflow_dense", cam, (0, 0, 0), [], [], [hot], media), cam, 8, grouped=grouped)
    if all(finite_frame(exe, "overflow dense" + sfx, f) for f in fr):
        e = film_mean(cam, 0, cam.w, 0, cam.h, lambda d: inscatter(media, cam.eye, d, [hot], segs=64, order=4), 3)
        m, se = region(fr, range(cam.h), range(cam.w))
        check(exe, "overflow dense" + sfx, "frame", m, e, se, rel=1e-2)


def case_accel(exe):
    for name, cam in (("scatter_point", SCATTER_CAM), ("shadow_area", SHADOW_CAM)):
        scene = BUILD / (name + ".br")
        if render(exe, scene, cam, 16, 1, 37, accel="linear")[1] != render(exe, scene, cam, 16, 1, 37, accel="bvh")[1]:
            FAILS.append("%s %s: BR_ACCEL linear and bvh frames differ" % (exe, name))


def grouped_supported(exe):
    """True when the executable takes --grouped-lights (CUDA since #26, Metal since #28). Exit 2 with a message
    naming the flag means unsupported (the CPU renderer, older Metal); any other failure is reported. CUDA must
    support it."""
    out = BUILD / "probe.pfm"
    if out.exists():
        out.unlink()
    r = subprocess.run([exe, "--grouped-lights", str(BUILD / "shadow_many.br"), str(out), "4", "4", "1", "1", "37"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode == 0 and out.exists():
        return True
    if r.returncode == 2 and b"grouped" in r.stderr and "cuda" not in Path(exe).name:
        return False
    FAILS.append("%s: --grouped-lights probe failed (%d): %s" % (exe, r.returncode, r.stderr.decode()[-300:]))
    return False


def closed_form_self_test():
    """The Liberty Prime Cold nave (Air: Volume Scatter Draine g .31 alpha .61, density .012 x color) seen from
    (x, -19, 2.46 + z), |x|, |z| <= 1 along +y, lit by a 100 W radius-0 point light at (0, 8, 6). Blender 5.3 Cycles
    (volume bounces 0, 4096 spp, two seeds) gives (0.0018133180, 0.0030374188, 0.0038279417)."""
    air = Medium((-13, .49, -6.28), (13, 15.29, 22.72), tuple(.012 * c for c in (.392, .681, .88)), (0, 0, 0), .31, .61)
    I = 7.957549168  # 100 W / (4 pi): Cycles point intensity, measured on a diffuse receiver in the same run
    light = Light("point", (0, 8, 6), (I, I, I))
    gx, gw = gauss(6)
    acc = [0.0] * 3
    for a, wa in zip(gx, gw):
        for b, wb in zip(gx, gw):
            v = inscatter([air], (2 * a - 1, -19.0, 2.46 + 2 * b - 1), (0, 1, 0), [light], segs=48, order=8)
            acc = [s + wa * wb * t for s, t in zip(acc, v)]
    check("closed form", "Cycles nave", "point single scatter", acc, (0.0018133180, 0.0030374188, 0.0038279417),
          rel=1e-4)
    gx, gw = gauss(128)
    for g, al in ((0.31, 0.61), (-0.4, 0.0), (0.8, 0.0)):
        norm_ = sum(w * phase(2 * x - 1, g, al) for x, w in zip(gx, gw)) * 4 * math.pi
        if abs(norm_ - 1) > 1e-6:
            FAILS.append("closed form: phase g %g alpha %g integrates to %.9g" % (g, al, norm_))


def main():
    global VERBOSE
    args = sys.argv[1:]
    if "-v" in args:
        args.remove("-v")
        VERBOSE = True
    exes = [str(Path(a).resolve()) for a in args] or [str(REPO / "build" / "br")]
    BUILD.mkdir(parents=True, exist_ok=True)
    closed_form_self_test()
    for exe in exes:
        case_absorb(exe)
        case_inside(exe)
        case_overlap(exe)
        for kind in ("point", "novolume", "spot", "area", "ellipse", "mesh", "many"):
            case_shadow(exe, kind)
        for kind in ("point", "spot", "area", "ellipse", "overlap", "inside", "many", "novolume"):
            case_scatter(exe, kind)
        case_depth(exe)
        case_controls(exe)
        case_overflow(exe)
        case_accel(exe)
        if grouped_supported(exe):
            case_shadow(exe, "many", grouped=True)
            case_scatter(exe, "many", grouped=True)
            # A singleton pick has probability one. The same seed must
            # retain both distance proposals even in the grouped kernel.
            cam, _, geo, media, lights = scatter_scene("point")
            scene = write("singleton", cam, (0, 0, 0), [BLACK], geo, lights, media)
            for seed in SEEDS:
                a, _ = render(exe, scene, cam, 16, 1, seed)
                b, _ = render(exe, scene, cam, 16, 1, seed, grouped=True)
                for row, other in zip(a, b):
                    for pixel, grouped in zip(row, other):
                        check(exe, "singleton", f"seed {seed}", grouped, pixel)
            case_overflow(exe, grouped=True)
        else:
            NOTES.append("%s: --grouped-lights not accepted, grouped media paths not exercised" % exe)
    if VERBOSE:
        for n in NOTES:
            print(n)
    if FAILS:
        print("\n".join(FAILS[:40]) + ("\n... %d more" % (len(FAILS) - 40) if len(FAILS) > 40 else ""))
        sys.exit(1)


if __name__ == "__main__":
    main()
