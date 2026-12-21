"""Seeded black-box image properties of glass, media, textures, emission and portals.

PROPERTIES maps a name to (generate, check), like tests/properties.py. generate(rng, index) returns a flat dict of
small nonnegative ints; index 0 is all zeros, index 1 the largest values, later indices are random, and every value
can shrink to 0 independently while the scene stays valid. check(case, render) builds public `.br` text, calls
render(scene_text, width=, height=, spp=, depth=, seed=) -> flat tuple of linear RGB floats, row-major, top row
first, and asserts closed forms or independent quadrature derived from the documented scene format only. Run without
-O. Stochastic checks bound the frame mean by its own pixel spread (5 standard errors) plus a small relative slack.

  glass-slab           An emitter seen at an angle through an axis-aligned glass slab holding an absorbing medium:
                       E x tint x (1 - F)^2 x exp(-sigma t / cos theta_t), bounded above by every internal reflection.
                       Tests dielectric Fresnel, Snell's angle (through the absorbed path length) and tint rules.
  medium-scatter       Single scattering of a point light in a box seen against a black backdrop, against midpoint
                       quadrature of sigma_s T I p(mu) / r^2 T with the documented Draine phase; novolume gives 0.
  medium-light-scatter   Scattering orders for point and Sun lights, with visibility and depth controls.
  medium-world-scatter   Constant world through a slab with occlusion and visibility controls.
  medium-mesh-scatter    Emissive triangle and quad against depth and area quadrature, plus shadow controls.
  medium-emission      Layered emission and absorption clipped by camera and surface, plus the terminal ray
                       inside glass with full extinction. Explicit zero emission preserves a lit scattering scene.
  medium-emission-scatter  Scattering orders in an emitting cube, a thick medium and a backlit slab.
  medium-shadow        Absorbing and scattering slabs between a downward light and a lit floor, outside the camera
                       rays: per-pixel ratio to the medium-free frame is exp(-sum sigma_t dz / cos), for point, spot,
                       rectangle and ellipse lights, including overlapping boxes.
  texture-lookup       A textured plane filling the view under a constant world: every pixel is the pixel-area average
                       of decode(filter(uv)) x W for closest/linear, repeat/extend and linear/srgb textures.
  emissive-enclosure   A camera inside a closed emissive Lambertian box: E x sum_{k=0..depth} rho^k, and the world
                       never leaks in.
  closure-composition  Add and Mix must reproduce the weighted sum of separately rendered scattering lobes.
  wave-divide          Divide through Wave minima with known float cosine rounding.
  bevel                Coplanar triangles have the same normal at every query radius.
  raycast              Check distance, self hits, visibility, normals and target attributes.
  portal-graph         A nested path-dependent portal uses the same medium oracle as portal-jump.
  texture-runs         The texture oracle with run-length encoded rows.
  portal-jump          A portal plane translates rays past, into or beyond an absorbing box and two emitters; the
                       jump itself skips the medium: tint x exp(-sigma x traversed length) x the radiance it reaches.
"""
import math
import struct

SIGMAS = 5.0


# ---------------------------------------------------------------- helpers

def _f(*vals):
    return " ".join("%.9g" % v for v in vals)


def _get(case, key, high):
    """Read a generated int, tolerating any shrunk or out-of-range value."""
    return max(0, min(high, int(case.get(key, 0))))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    n = math.sqrt(_dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n)


def _quad(mat, center, u, v, normal):
    """Two triangles spanning center +- u/2 +- v/2, wound so (B-A)x(C-A) points along normal."""
    if _dot(_cross(u, v), normal) < 0:
        u, v = v, u
    c = [_add(_add(center, _mul(u, su * 0.5)), _mul(v, sv * 0.5)) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return (f"tri {mat} {_f(*c[0], *c[1], *c[2])}\n"
            f"tri {mat} {_f(*c[0], *c[2], *c[3])}\n")


def _box_tris(mat, lo, hi, inward=False):
    """Twelve triangles of an axis-aligned box sharing exact corner coordinates (watertight)."""
    out = []
    for axis in range(3):
        for side in (0, 1):
            a1, a2 = (axis + 1) % 3, (axis + 2) % 3
            pts = []
            for s1, s2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = hi[axis] if side else lo[axis]
                p[a1] = hi[a1] if s1 else lo[a1]
                p[a2] = hi[a2] if s2 else lo[a2]
                pts.append(tuple(p))
            n = [0.0, 0.0, 0.0]
            n[axis] = 1.0 if side else -1.0
            if inward:
                n = [-x for x in n]
            if _dot(_cross(_sub(pts[1], pts[0]), _sub(pts[2], pts[0])), n) < 0:
                pts.reverse()
            out.append(f"tri {mat} {_f(*pts[0], *pts[1], *pts[2])}\n")
            out.append(f"tri {mat} {_f(*pts[0], *pts[2], *pts[3])}\n")
    return "".join(out)


def _frame(render, scene, width=8, height=6, spp=4, depth=2, seed=37, label=""):
    flat = render(scene, width=width, height=height, spp=spp, depth=depth, seed=seed)
    assert len(flat) == 3 * width * height, f"{label}: expected {3 * width * height} floats, got {len(flat)}"
    for i, x in enumerate(flat):
        assert math.isfinite(x) and x >= 0.0, f"{label}: channel {i} is {x}, expected finite nonnegative radiance"
    return [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]


def _stats(pixels, channel):
    vals = [p[channel] for p in pixels]
    n = len(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / max(1, n - 1)
    return mean, math.sqrt(var / n)


def _expect_mean(pixels, lo, hi, rel, label, absolute=1e-6):
    """Frame mean per channel lies in [lo, hi] up to SIGMAS standard errors (from pixel spread) and rel slack."""
    for c in range(3):
        mean, se = _stats(pixels, c)
        slack = SIGMAS * se + rel * max(abs(hi[c]), abs(lo[c])) + absolute
        assert lo[c] - slack <= mean <= hi[c] + slack, (
            f"{label}: channel {'RGB'[c]} frame mean {mean:.6g} (se {se:.2g}) outside expected "
            f"[{lo[c]:.6g}, {hi[c]:.6g}] +- {slack:.2g}")


def _camera(eye, target, up, fov):
    return f"camera {_f(*eye, *target, *up, fov)}\n"


def _pinhole_rays(eye, target, up, fov, width, height):
    """Pixel-centre directions of a pinhole camera with vertical fov, top row first. Used only for quadrature."""
    f = _unit(_sub(target, eye))
    r = _unit(_cross(f, up))
    u = _cross(r, f)
    t = math.tan(math.radians(fov) * 0.5)
    rays = []
    for row in range(height):
        for col in range(width):
            x = (2 * (col + 0.5) / width - 1) * t * width / height
            y = (1 - 2 * (row + 0.5) / height) * t
            rays.append(_unit(_add(_add(f, _mul(r, x)), _mul(u, y))))
    return rays


def _chord(o, d, lo, hi, t0, t1):
    """Length of o + t d, t in [t0, t1], inside the box [lo, hi]."""
    for k in range(3):
        if abs(d[k]) < 1e-15:
            if not lo[k] <= o[k] <= hi[k]:
                return 0.0
            continue
        a, b = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
    return max(0.0, t1 - t0)


def _fresnel(cos_i, eta):
    """Unpolarized dielectric reflectance entering a medium of relative index eta."""
    sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta)
    if sin_t2 >= 1.0:
        return 1.0
    cos_t = math.sqrt(1.0 - sin_t2)
    rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t)
    rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t)
    return 0.5 * (rs * rs + rp * rp)


def _draine(mu, g, alpha):
    return ((1 - g * g) * (1 + alpha * mu * mu)
            / (4 * math.pi * (1 + alpha * (1 + 2 * g * g) / 3) * (1 + g * g - 2 * g * mu) ** 1.5))


def _srgb(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex(rgb):
    return "".join(struct.pack(">f", float(c)).hex() for c in rgb)


def _ranged(spec):
    """Generator from {key: max}: index 0 all zeros, index 1 all maxima, otherwise uniform."""
    def generate(rng, index):
        if index == 0:
            return {k: 0 for k in spec}
        if index == 1:
            return dict(spec)
        return {k: rng.randrange(m + 1) for k, m in spec.items()}
    return generate


# ---------------------------------------------------------------- glass-slab

GLASS_SPEC = dict(ior=8, tilt=5, tint_r=4, tint_g=4, tint_b=4, principled=1, sigma=4, thick=4, emit=3, seed=999)
SIGMA_WEIGHTS = (1.0, 0.6, 0.3)


def glass_check(case, render):
    ior = 1.0 + 0.125 * _get(case, "ior", 8)
    theta = math.radians(10.0 * _get(case, "tilt", 5))
    tint = [1.0 - 0.2 * _get(case, k, 4) for k in ("tint_r", "tint_g", "tint_b")]
    principled = _get(case, "principled", 1) == 1
    sigma = [0.3 * _get(case, "sigma", 4) * w for w in SIGMA_WEIGHTS]
    t = 0.5 + 0.25 * _get(case, "thick", 4)
    emit = 1.0 + _get(case, "emit", 3)
    big = 200.0
    eye = (4 * math.sin(theta), 0.0, 4 * math.cos(theta))
    scene = (_camera(eye, (0, 0, 0), (0, 1, 0), 1.0) + "world 0 0 0\n"
             + f"mat glass {_f(*tint)} glass {ior:.9g}{' principled' if principled else ''}\n"
             + f"mat lamp 0 0 0 emission {_f(emit, emit, emit)}\n"
             + _quad("glass", (0, 0, 0), (big, 0, 0), (0, big, 0), (0, 0, 1))
             + _quad("glass", (0, 0, -t), (big, 0, 0), (0, big, 0), (0, 0, -1))
             + _quad("lamp", (0, 0, -t - 1), (2 * big, 0, 0), (0, 2 * big, 0), (0, 0, 1))
             + f"medium {_f(-big, -big, -t, big, big, 0, 0, 0, 0, *sigma, 0, 0)}\n")
    cos_i = math.cos(theta)
    cos_t = math.sqrt(1 - (math.sin(theta) / ior) ** 2)
    F = _fresnel(cos_i, ior)
    T = 1 - F
    lo, hi = [], []
    for c in range(3):
        a = math.exp(-sigma[c] * t / cos_t)
        trans = tint[c] if principled else tint[c] ** 2
        refl = 1.0 if principled else tint[c] ** 2
        first = emit * trans * T * T * a
        q = F * F * refl * a * a
        lo.append(first)
        hi.append(first / (1 - q) if q < 1 else first)
    label = (f"glass-slab ior {ior} tilt {math.degrees(theta):.0f} deg tint {tint} principled {principled} "
             f"sigma {sigma} thickness {t} E {emit} (F {F:.4g}, cos_t {cos_t:.4g})")
    pixels = _frame(render, scene, spp=16, depth=2, seed=_get(case, "seed", 999), label=label)
    _expect_mean(pixels, lo, hi, 0.01, label)
    if ior == 1.0:
        # Index-matched glass neither reflects nor bends: deterministic, so each pixel-centre ray's own chord
        # through the absorbing slab gives that pixel.
        rays = _pinhole_rays(eye, (0, 0, 0), (0, 1, 0), 1.0, 8, 6)
        for i, (p, d) in enumerate(zip(pixels, rays)):
            for c in range(3):
                want = emit * (tint[c] if principled else tint[c] ** 2) * math.exp(sigma[c] * t / d[2])
                assert abs(p[c] - want) <= 1e-3 * want + 1e-6, (
                    f"{label}: index-matched pixel {i} channel {'RGB'[c]} is {p[c]:.7g}, expected {want:.7g}")


# ---------------------------------------------------------------- medium-scatter

SCATTER_SPEC = dict(scatter=4, absorb=4, g=6, alpha=3, lx=4, ly=6, lz=4, power=3, y0=2, length=4, novolume=1,
                    seed=999)
G_VALUES = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9)
ALPHA_VALUES = (0.0, 0.5, 2.0, 10.0)
SCATTER_WEIGHTS = (1.0, 0.7, 0.4)
ABSORB_WEIGHTS = (0.3, 0.6, 1.0)


def scatter_check(case, render):
    ss = [0.25 * _get(case, "scatter", 4) * w for w in SCATTER_WEIGHTS]
    sa = [0.25 * _get(case, "absorb", 4) * w for w in ABSORB_WEIGHTS]
    st = [a + b for a, b in zip(ss, sa)]
    g = G_VALUES[_get(case, "g", 6)]
    alpha = ALPHA_VALUES[_get(case, "alpha", 3)]
    light = (0.6 + 0.4 * _get(case, "lx", 4), -1.0 + _get(case, "ly", 6), 1.0 + 0.4 * (_get(case, "lz", 4) - 2))
    power = (1.0 + _get(case, "power", 3)) * 2.0
    intensity = (power, 0.8 * power, 0.6 * power)
    y0 = 1.0 + 0.5 * _get(case, "y0", 2)
    y1 = y0 + 0.5 + 0.5 * _get(case, "length", 4)
    novolume = _get(case, "novolume", 1) == 1
    lo, hi = (-2.0, y0, -1.0), (2.0, y1, 3.0)
    yb = max(y1, light[1]) + 2.0  # behind both box and light, so no shadow ray reaches it
    eye, target, up, fov = (0.0, 0.0, 1.0), (0.0, 10.0, 1.0), (0.0, 0.0, 1.0), 2.0
    scene = (_camera(eye, target, up, fov) + "world 0 0 0\nmat black 0 0 0\n"
             + _quad("black", (0, yb, 1), (100, 0, 0), (0, 0, 100), (0, -1, 0))
             + f"point {_f(*light, *intensity)}{' novolume' if novolume else ''}\n"
             + f"medium {_f(*lo, *hi, *ss, *sa, g, alpha)}\n")
    expected = [0.0, 0.0, 0.0]
    if not novolume:
        rays = _pinhole_rays(eye, target, up, fov, 8, 6)
        steps = 400
        for d in rays:
            t0 = (y0 - eye[1]) / d[1]
            t1 = (y1 - eye[1]) / d[1]
            dt = (t1 - t0) / steps
            for k in range(steps):
                t = t0 + (k + 0.5) * dt
                x = _add(eye, _mul(d, t))
                to_light = _sub(light, x)
                r = math.sqrt(_dot(to_light, to_light))
                w = _unit(to_light)
                mu = _dot(d, w)
                shadow = _chord(x, w, lo, hi, 0.0, r)
                ph = _draine(mu, g, alpha) / (r * r)
                for c in range(3):
                    expected[c] += (ss[c] * math.exp(-st[c] * (t - t0) - st[c] * shadow) * intensity[c] * ph * dt
                                    / len(rays))
    label = (f"medium-scatter scatter {ss} absorb {sa} g {g} alpha {alpha} light {light} I {intensity} "
             f"box y {y0}..{y1} novolume {novolume}")
    pixels = _frame(render, scene, spp=32, depth=2, seed=_get(case, "seed", 999), label=label)
    _expect_mean(pixels, expected, expected, 0.02, label)
    if novolume or max(ss) == 0.0:
        assert max(max(p) for p in pixels) == 0.0, f"{label}: nothing scatters, yet the frame is not black"


# ---------------------------------------------------------------- medium-light-scatter

def light_scatter_check(case, render):
    seed = _get(case, "seed", 999)
    # Linear frame means, Blender 5.3.0, seed 43 at 4096 spp. Each light is
    # isolated in the same non-emitting cube as the live Blender fixture.
    point = "point 2 0 2 10.1859164 10.1859164 10.1859164"
    sun = "sun 0 0 1 0 2 2 2 nocamera"
    light, means = (
        (point, ((.05043785, .02991017, .01246270), (.07212104, .03924527, .01430965),
                 (.08725578, .04358203, .01467700))),
        (sun, ((.07269311, .04304119, .01842758), (.10393895, .05651679, .02130517),
               (.12568653, .06271909, .02188635))),
    )[_get(case, "sun", 1)]
    camera = "camera 0 0 3 0 0 2 0 1 0 17.0615316\nworld 0 0 0\n"
    cube = "medium -1 -1 -1 1 1 1 .6 .6 .6 0 .5 2 0 0\n"
    base = camera + cube + light + "\n"
    for limit, expected in zip((0, 1, 6), means):
        frame = _frame(render, base + f"volume_bounces {limit}\n", width=16, height=16,
                       spp=512, depth=8, seed=seed)
        for c, want in enumerate(expected):
            mean, _ = _stats(frame, c)
            assert abs(mean - want) < .0012, (
                f"{light} limit {limit} channel {c}: {mean}, Cycles {want}")
    legacy = _frame(render, base, seed=seed)
    assert legacy == _frame(render, base + "volume_bounces 0\n", seed=seed)
    assert legacy == _frame(render, base + "volume_bounces 6\n", depth=1, seed=seed)

    # Enclose the camera and medium. Only shadow rays encounter the black
    # shell on their way to the light, at every order of scattering.
    shell = ("camera 0 0 1.1 0 0 0 0 1 0 17\nworld 0 0 0\nmat black 0 0 0\n"
             + _box_tris("black", (-1.2,)*3, (1.2,)*3) + cube)
    spot = "spot 0 0 2 1 0 0 0 1 0 0 0 -1 120 .2 10 10 10"
    area = ("area 0 0 2 1 0 0 0 1 0 32 32 32",
             "ellipse 0 0 2 1 0 0 0 1 0 32 32 32")[_get(case, "ellipse", 1)]
    def frame(scene, limit):
        return _frame(render, scene + f"\nvolume_bounces {limit}\n", seed=seed, spp=16)

    for source in (light, spot, area):
        lit = camera + cube + source
        assert _stats(frame(lit, 1), 0)[0] > 1.2 * _stats(frame(lit, 0), 0)[0], source
        for dark in (lit + " novolume", shell + source):
            assert not any(any(rgb) for rgb in frame(dark, 1)), dark


# ---------------------------------------------------------------- medium-world-scatter

def world_scatter_check(case, render):
    seed = _get(case, "seed", 999)
    g = (-.5, 0, .5)[_get(case, "phase", 2)]
    alpha = .5 * _get(case, "alpha", 3)
    scatter, absorb = (.5, .25, .125), (.25 * _get(case, "absorb", 4), .5, 1)
    source = (1, .5, 2)
    camera = _camera((0, 0, 0), (0, 0, -1), (0, 1, 0), .1)
    scene = (camera + f"medium -100 -100 -1 100 100 0 {_f(*scatter, *absorb, g, alpha)}\n"
             + f"world {_f(*source)}")
    # Integrate a unit slab analytically in depth and by midpoint quadrature
    # over direction cosine u. From depth z the camera path has length z and
    # the incident path is z/u from above, (1-z)/u from below. The small fov
    # and optically distant sides introduce negligible error.
    upper, lower = [0.] * 3, [0.] * 3
    steps = 2048
    direct = [w * math.exp(-s-a) for w, s, a in zip(source, scatter, absorb)]
    for i in range(steps):
        u = (i + .5) / steps
        for c in range(3):
            k = scatter[c] + absorb[c]
            scale = 2 * math.pi * source[c] * scatter[c] / steps
            a, b = k * (1/u + 1), k * (1/u - 1)
            upper[c] += scale * _draine(-u, g, alpha) * -math.expm1(-a) / a
            lower[c] += scale * _draine(u, g, alpha) * math.exp(-k) * -math.expm1(-b) / b

    def expect(extra, want):
        frame = _frame(render, scene + extra + "\n", spp=1024, seed=seed)
        _expect_mean(frame, want, want, .005, f"world g={g} alpha={alpha} {extra}")
        return frame

    indirect = [a+b for a, b in zip(upper, lower)]
    expect("", [d+s for d, s in zip(direct, indirect)])
    expect(" novolume", direct)
    expect(" nocamera", indirect)
    assert not any(map(any, expect(" nocamera novolume\nvolume_bounces 6", [0]*3)))
    # A card behind the camera intercepts only the upper hemisphere.
    card = _quad("card", (0, 0, .01), (20000, 0, 0), (0, 20000, 0), (0, 0, -1))
    expect(" nocamera\nmat card 0 0 0\n" + card, lower)
    tint = [b+t*a for a, b, t in zip(upper, lower, (1, .5, .25))]
    expect(" nocamera\nmat card 1 1 1 glass 1.5 shadow 1 .5 .25\n" + card, tint)

    # Blender 5.3, tests/world_volume_blender, 4096 spp, seed 451.
    # Include the direct background in each frozen linear RGB frame mean.
    cube = ("camera 0 0 3 0 0 2 0 1 0 17.0615316\nworld .625 .9375 1.25\n"
            "medium -1 -1 -1 1 1 1 .6 .6 .6 0 .5 2 0 0\n")
    for limit, means in ((0, (.428347, .268518, .060309)),
                         (1, (.541062, .328808, .069385)),
                         (6, (.624328, .360190, .071494))):
        frame = _frame(render, cube + f"volume_bounces {limit}\n", width=16, height=16,
                       spp=1024, depth=8, seed=seed)
        for c, want in enumerate(means):
            mean, _ = _stats(frame, c)
            assert abs(mean - want) < .003, f"world limit {limit} channel {c}: {mean}, Cycles {want}"
    legacy = _frame(render, cube, seed=seed)
    assert legacy == _frame(render, cube + "volume_bounces 0\n", seed=seed)
    assert legacy == _frame(render, cube + "volume_bounces 6\n", depth=1, seed=seed)


# ---------------------------------------------------------------- medium-mesh-scatter

def mesh_scatter_check(case, render):
    seed = _get(case, "seed", 999)
    g = (-.35, 0, .35)[_get(case, "phase", 2)]
    scatter, absorb = (.6, .4, .3), (0, .5, .9)
    filter_k = (0, .5, 2)
    radiance = (2, 3, 4)
    base = (_camera((0, 0, 0), (0, 0, -1), (0, 1, 0), .1) + "world 0 0 0\n"
            + f"medium -2 -2 -1 2 2 0 {_f(*scatter, *absorb, g, .5)}\n"
            + f"medium -2 -2 .125 2 2 .375 0 0 0 {_f(*filter_k)} 0 0\n")
    lamp = f"mat lamp 0 0 0 emission {_f(*radiance)}"
    quad = _quad("lamp", (0, 0, .75), (2, 0, 0), (0, 2, 0), (0, 0, 1))
    # The panel faces away from the camera and lies behind it. Both sides
    # emit. At depth z, each area element subtends u dA/r² with u the
    # absolute normal cosine. The camera ray travels z through the scatterer,
    # the shadow ray z/u plus .25/u in a separate absorbing slab. Integrate
    # the central ray (narrow field of view), exploiting quadrant symmetry.
    expected = [0.] * 3
    n = 24
    for k in range(n):
        z = (k + .5) / n
        for i in range(n):
            for j in range(n):
                r2 = (z + .75)**2 + ((i + .5)**2 + (j + .5)**2) / n**2
                u = (z + .75) / math.sqrt(r2)
                weight = 4 * _draine(-u, g, .5) * u / (r2 * n**3)
                for c in range(3):
                    tau = (scatter[c] + absorb[c]) * z * (1 + 1/u) + filter_k[c] * .25/u
                    expected[c] += weight * scatter[c] * radiance[c] * math.exp(-tau)

    scene = base + lamp + "\n"
    for geometry, share in ((quad.splitlines(True)[0], .5), (quad, 1)):
        want = _mul(expected, share)
        pixels = _frame(render, scene + geometry, spp=1024, seed=seed)
        _expect_mean(pixels, want, want, .005, f"mesh fraction {share}, phase {g}")

    lit = scene + quad
    legacy = _frame(render, lit, spp=256, seed=seed)
    assert legacy == _frame(render, lit + "volume_bounces 0\n", spp=256, seed=seed)
    assert legacy == _frame(render, lit + "volume_bounces 6\n", depth=1, spp=256, seed=seed)
    # A much brighter panel behind the first is hidden from volume rays.
    # The visible lamp must still deliver the same scattered radiance.
    hidden = ("mat hidden 0 0 0 emission 1e6 1e6 1e6 novolume\n"
              + _quad("hidden", (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 1)))
    mixed = _frame(render, lit + hidden, spp=1024, seed=seed)
    _expect_mean(mixed, expected, expected, .005, "visible panel beside a hidden emitter")
    plane = _quad("stop", (0, 0, .5), (6, 0, 0), (0, 6, 0), (0, 0, -1))
    for dark in (lit + "mat stop 0 0 0\n" + plane, base + lamp + " novolume\n" + quad):
        pixels = _frame(render, dark + "volume_bounces 1\n", seed=seed, spp=64)
        assert not any(any(rgb) for rgb in pixels), f"hidden emitter lit the medium: {dark}"
    clear = _frame(render, lit + "mat stop 0 0 0 noshadow\n" + plane, spp=1024, seed=seed)
    _expect_mean(clear, expected, expected, .005, "noshadow blocker")
    direct = ("camera 0 0 2 0 0 0 0 1 0 10\nworld 0 0 0\n"
              + lamp + " novolume noshadow\n" + quad)
    assert all(rgb == radiance for rgb in _frame(render, direct, seed=seed)), "lamp hidden from camera"
    tinted = _frame(render, lit + "mat stop 1 1 1 glass 1.33 shadow 1 .5 .25\n" + plane,
                    spp=1024, seed=seed)
    want = [v * t for v, t in zip(expected, (1, .5, .25))]
    _expect_mean(tinted, want, want, .005, "mesh light through tinted shadow")

    # Blender 5.3.0, tests/volume_emission_blender/generate.py, seed 43,
    # 4096 spp. Linear RGB frame means for mesh_single, mesh_double and
    # mesh_indirect. The panel is beside the cube in all three scenes.
    cube = ("camera 0 0 3 0 0 2 0 1 0 17.0615316\nworld 0 0 0\n"
            "medium -1 -1 -1 1 1 1 .6 .6 .6 0 .5 2 0 0\n"
            "mat panel 0 0 0 emission 2 2 2\n"
            "tri panel 2 -1 -1 2 -1 1 2 1 1\ntri panel 2 -1 -1 2 1 1 2 1 -1\n")
    for limit, means in ((0, (.04541139, .01879355, .00191592)),
                         (1, (.06806515, .02658832, .00244577)),
                         (6, (.08538039, .03092801, .00260979))):
        frame = _frame(render, cube + f"volume_bounces {limit}\n", width=16, height=16,
                       spp=512, depth=8, seed=seed)
        for c, want in enumerate(means):
            mean, _ = _stats(frame, c)
            assert math.isclose(mean, want, rel_tol=.02), (
                f"mesh volume_bounces {limit} channel {c}: {mean}, Cycles {want}")


# ---------------------------------------------------------------- medium-emission

VOLUME_SPEC = dict(length=5, power=4, absorption=6, reverse=1, scatter=4, seed=999)


def _slab_radiance(behind, extinction, emission, length):
    """Transfer through a homogeneous slab from the rear boundary towards the camera."""
    return tuple(b * math.exp(-k * length) + j * (-math.expm1(-k * length) / k if k else length)
                 for b, k, j in zip(behind, extinction, emission))


def volume_check(case, render):
    d = 0.5 + 0.25 * _get(case, "length", 5)
    j = (0.125, 0.5, 1.25 + _get(case, "power", 4))
    a = (0, 1e-8, 0.5 * _get(case, "absorption", 6))
    b, e = (0.5, 1.5, 0), (0.6, 0, 0.25)
    camera = _camera((0, 0, 0), (0, 0, -1), (0, 1, 0), 1.0) + "world 0 0 0\n"
    floor = ("mat end 0 0 0 emission 0.25 0.5 1\n"
             + _quad("end", (0, 0, -3*d), (10, 0, 0), (0, 10, 0), (0, 0, 1)))
    # Each layer extends one extra unit behind the camera or beyond the opaque
    # emitter. The shared interval has the sum of both extinction and source terms.
    layers = [f"medium {_f(-4, -4, -2*d, 4, 4, 1, 0, 0, 0, *a, 0, 0)} emission {_f(*j)}\n",
              f"medium {_f(-4, -4, -3*d-1, 4, 4, -d, 0, 0, 0, *b, 0, 0)} emission {_f(*e)}\n"]
    if _get(case, "reverse", 1):
        layers.reverse()
    rear = _slab_radiance((0.25, 0.5, 1), b, e, d)
    overlap = _slab_radiance(rear, _add(a, b), _add(j, e), d)
    want = _slab_radiance(overlap, a, j, d)
    pixels = _frame(render, camera + floor + "".join(layers))
    # At this field of view, jitter changes the chord length by less than 0.011%.
    for i, pixel in enumerate(pixels):
        for c in range(3):
            assert math.isclose(pixel[c], want[c], rel_tol=0.0005), (
                f"layered emission pixel {i}: {pixel}, expected {want}")

    # The interior AABB is deliberately larger than the actual glass. A ray at
    # its last bounce can collect emission but cannot scatter again. Exchanging
    # absorption for scattering at fixed extinction must therefore preserve it.
    tint = (1, 0.25, 0.5)
    glass = (camera + f"mat pane {_f(*tint)} glass 1 medium\n"
             + _box_tris("pane", (-2, -2, -1-d), (2, 2, -1)))
    k = (0, 0.25 + 0.25 * _get(case, "scatter", 4), 2)
    zero = (0, 0, 0)
    want = _slab_radiance(zero, k, j, d)
    for scatter, absorb in ((zero, k), (k, zero)):
        interior = f"medium {_f(-4, -4, -5, 4, 4, 1, *scatter, *absorb, 0, 0)} interior emission {_f(*j)}\n"
        for i, pixel in enumerate(_frame(render, glass + interior, depth=1)):
            for c in range(3):
                assert math.isclose(pixel[c], tint[c] * want[c], rel_tol=0.001), (
                    f"glass emission pixel {i}: {pixel}, expected {want} times {tint}, scatter {scatter}")

    # Blue is lit only by scattering. Red and green have no scattering, so
    # changing their emission must leave blue untouched even with the light on.
    lit = (camera + "mat black 0 0 0\n"
           + _quad("black", (0, 0, -5), (10, 0, 0), (0, 10, 0), (0, 0, 1))
           + "point 1 0 -1 0 0 8\n"
           + f"medium {_f(-3, -3, -1-d, 3, 3, -1, 0, 0, k[1], 0, 0.5, 0, 0, 0)}")
    seed = _get(case, "seed", 999)
    baseline = _frame(render, lit + "\n", seed=seed)
    assert baseline == _frame(render, lit + " emission 0 0 0\n", seed=seed), "explicit zero changed scattering"
    glowing = _frame(render, lit + " emission 1 0.5 0\n", seed=seed)
    for i, (old, new) in enumerate(zip(baseline, glowing)):
        assert old[0] == old[1] == 0 and old[2] > 0, f"scattering control {i}: {old}"
        assert math.isclose(new[0], d, rel_tol=0.0005) and math.isclose(
            new[1], -math.expm1(-0.5*d), rel_tol=0.0005) and math.isclose(new[2], old[2], rel_tol=1e-5), (
            f"lit medium pixel {i}: {old} -> {new}, chord {d}")


# ---------------------------------------------------------------- medium-emission-scatter

GLOW_SPEC = dict(phase=2, alpha=2, extinction=4, seed=999)


def glow_check(case, render):
    seed = _get(case, "seed", 999)
    # Blender 5.3.0, tests/volume_emission_blender/generate.py case "single",
    # seed 43, 4096 spp. Mean RGB of the linear 16x16 reference. No other light.
    cube = ("camera 0 0 3 0 0 2 0 1 0 17.0615316\nworld 0 0 0\n"
            "medium -1 -1 -1 1 1 1 0.3 0.3 0.3 0 0.5 2 0 0 emission 0.125 0.5 1.25\n")
    pixels = _frame(render, cube, width=16, height=16, spp=256, seed=seed)
    for c, want in enumerate((0.23922808, 0.60108077, 0.59423860)):
        mean, _ = _stats(pixels, c)
        assert abs(mean - want) < .004, f"self-scattering channel {c}: {mean}, Cycles {want}"

    # Same camera and slab, Volume Bounces 1 (4096 spp) and 6 (512 spp).
    # Distinguish both truncations from single scattering and from each other.
    for limit, rgb in ((1, (.25180921, .62058465, .60016464)),
                       (6, (.25564420, .62494493, .60084169))):
        frame = _frame(render, cube + f"volume_bounces {limit}\n", width=16, height=16,
                       spp=1024, depth=8, seed=seed)
        for c, want in enumerate(rgb):
            mean, _ = _stats(frame, c)
            assert abs(mean - want) < .0018, f"volume_bounces {limit} channel {c}: {mean}, Cycles {want}"
    legacy = _frame(render, cube, seed=seed)
    assert _frame(render, cube + "volume_bounces 0\n", seed=seed) == legacy
    assert _frame(render, cube + "volume_bounces 6\n", depth=1, seed=seed) == legacy

    # In an effectively infinite medium each order adds J/k times albedo^order.
    # At fixed unit extinction, vary albedo by channel. Both the scene's cap
    # and the CLI depth must truncate the series, whichever comes first.
    thick = ("camera 0 0 0 0 0 -1 0 1 0 30\nworld 0 0 0\n"
             "medium -100 -100 -100 100 100 100 0 .5 .75 1 .5 .25 0 0 emission 1 1 1\n")
    for limit, depth, orders in ((0, 8, 1), (1, 8, 2), (1024, 3, 3), (6, 8, 7)):
        frame = _frame(render, thick + f"volume_bounces {limit}\n", depth=depth, seed=seed)
        expected = tuple(sum(a**n for n in range(orders+1)) for a in (0, .5, .75))
        for pixel in frame:
            assert all(abs(x-y) < .0001 for x, y in zip(pixel, expected)), (
                f"volume_bounces {limit} depth {depth}: {pixel}, expected {expected}")

    # An optically thick emitting slab behind the camera illuminates a different
    # scattering slab in front. No primary ray sees the source. For upward cosine
    # u, the incident radiance is J exp(-k z/u) at depth z, where J is the
    # emission coefficient divided by unit absorption. Integrate exp(-k z)
    # times this over z in [0,1] exactly, then integrate the hemisphere by
    # midpoint quadrature. Truncation at the sides and the small fov have
    # negligible effect compared to sampling error.
    g = (-.5, 0, .5)[_get(case, "phase", 2)]
    alpha = (0, .5, 2)[_get(case, "alpha", 2)]
    scatter = (.5, .25, .125)
    absorb = (.25 * _get(case, "extinction", 4), .5, 1)
    source = (1, .5, 2)
    scene = (_camera((0, 0, 0), (0, 0, -1), (0, 1, 0), 0.1) + "world 0 0 0\n"
             + f"medium -100 -100 -1 100 100 0 {_f(*scatter, *absorb, g, alpha)}\n"
             + f"medium -100 -100 0.1 100 100 20 0 0 0 1 1 1 0 0 emission {_f(*source)}\n")
    expected = [0.0] * 3
    steps = 1024
    for i in range(steps):
        u = (i + .5) / steps
        weight = 2 * math.pi * _draine(-u, g, alpha) / steps
        for c in range(3):
            k = (scatter[c] + absorb[c]) * (1 + 1/u)
            expected[c] += weight * source[c] * scatter[c] * -math.expm1(-k) / k
    pixels = _frame(render, scene, spp=1024, seed=seed)
    _expect_mean(pixels, expected, expected, .01, f"backlit slab g={g}, alpha={alpha}")
    plane = _quad("stop", (0, 0, .05), (202, 0, 0), (0, 202, 0), (0, 0, -1))
    blocked = _frame(render, scene + "mat stop 0 0 0\n" + plane, spp=32, seed=seed)
    assert max(map(max, blocked)) == 0, "volume light leaked through opaque blocker"
    glass = "mat stop 1 1 1 glass 1.33 shadow 1 .5 .25\n"
    tinted = _frame(render, scene + glass + plane, spp=1024, seed=seed)
    for c, tint in enumerate((1, .5, .25)):
        before, _ = _stats(pixels, c)
        after, _ = _stats(tinted, c)
        assert math.isclose(after, tint * before, rel_tol=.001), (
            f"scattered volume light channel {c}: glass gave {after}, expected {tint * before}")


# ---------------------------------------------------------------- medium-shadow

SHADOW_SPEC = dict(kind=3, boxes=3, lx=3, ly=3, size=3, power=3, albedo=4, seed=999,
                   **{f"{k}{i}": m for i in range(3) for k, m in (("z", 4), ("dz", 4), ("ab", 4), ("sc", 4))})


def shadow_check(case, render):
    kind = _get(case, "kind", 3)
    lpos = (0.1 * _get(case, "lx", 3), 0.1 * _get(case, "ly", 3), 10.0)
    half = 0.1 + 0.1 * _get(case, "size", 3)
    power = 50.0 * (1 + _get(case, "power", 3))
    rho = 0.2 + 0.15 * _get(case, "albedo", 4)
    if kind == 0:
        light = f"point {_f(*lpos, power, power, power)}\n"
        reach = 0.0
    elif kind == 1:
        light = f"spot {_f(*lpos, 1, 0, 0, 0, 1, 0, 0, 0, -1, 120, 0.2, power, power, power)}\n"
        reach = 0.0
    else:
        rec = "area" if kind == 2 else "ellipse"
        light = f"{rec} {_f(*lpos, 2 * half, 0, 0, 0, 2 * half, 0, 40 * power, 40 * power, 40 * power)}\n"
        reach = half * math.sqrt(2)
    media, tau = "", [0.0, 0.0, 0.0]
    for i in range(_get(case, "boxes", 3)):
        z0 = 6.0 + 0.5 * _get(case, f"z{i}", 4)
        dz = 0.25 + 0.25 * _get(case, f"dz{i}", 4)
        ab = [0.15 * _get(case, f"ab{i}", 4) * w for w in ABSORB_WEIGHTS]
        sc = [0.1 * _get(case, f"sc{i}", 4) * w for w in SCATTER_WEIGHTS]
        media += f"medium {_f(-60, -60, z0, 60, 60, z0 + dz, *sc, *ab, 0.3, 0)}\n"
        for c in range(3):
            tau[c] += (ab[c] + sc[c]) * dz
    eye, fov = (0.0, 0.0, 5.0), 10.0
    base = (_camera(eye, (0, 0, 0), (0, 1, 0), fov) + "world 0 0 0\n" + f"mat floor {_f(rho, rho, rho)}\n"
            + _quad("floor", (0, 0, 0), (100, 0, 0), (0, 100, 0), (0, 0, 1)) + light)
    # The widest shadow ray: floor seen within the fov to the far edge of the light, 10 units up.
    t = math.tan(math.radians(fov) * 0.5) * eye[2]
    spread = math.hypot(t * 8 / 6, t) + math.hypot(lpos[0], lpos[1]) + reach
    inv_cos = math.hypot(10.0, spread) / 10.0
    label = f"medium-shadow light {light.split()[0]} boxes {media.count(chr(10))} tau {tau}"
    seed = _get(case, "seed", 999)
    a = _frame(render, base, spp=4, depth=1, seed=seed, label=label + " (clear)")
    b = _frame(render, base + media, spp=4, depth=1, seed=seed, label=label + " (media)")
    for i, (pa, pb) in enumerate(zip(a, b)):
        for c in range(3):
            assert pa[c] > 1e-4, f"{label}: clear frame pixel {i} is unlit ({pa[c]:.3g})"
            hi, lo = math.exp(-tau[c]), math.exp(-tau[c] * inv_cos)
            ratio = pb[c] / pa[c]
            assert lo * (1 - 2e-3) - 1e-6 <= ratio <= hi * (1 + 2e-3) + 1e-6, (
                f"{label}: pixel {i} channel {'RGB'[c]} transmittance {ratio:.6g} outside "
                f"[{lo:.6g}, {hi:.6g}] (clear {pa[c]:.6g}, media {pb[c]:.6g})")


# ---------------------------------------------------------------- texture-lookup

TEXTURE_SPEC = dict(tw=3, th=3, linear=1, extend=1, srgb=1, u0=4, v0=4, su=4, sv=4, palette=20, world=3)
SPANS = (1.0, 0.5, 2.0, -1.0, 1.5)


def _texel(palette, i, j, c):
    return ((palette * 31 + i * 7 + j * 13 + c * 5) % 11) / 10.0


def _lookup(tex, tw, th, u, v, linear, extend):
    def wrap(i, n):
        return min(max(i, 0), n - 1) if extend else i % n

    if not linear:
        i, j = wrap(math.floor(u * tw), tw), wrap(math.floor(v * th), th)
        return tex[j][i]
    x, y = u * tw - 0.5, v * th - 0.5
    i0, j0 = math.floor(x), math.floor(y)
    fx, fy = x - i0, y - j0
    out = []
    for c in range(3):
        acc = 0.0
        for di, wx in ((0, 1 - fx), (1, fx)):
            for dj, wy in ((0, 1 - fy), (1, fy)):
                acc += wx * wy * tex[wrap(j0 + dj, th)][wrap(i0 + di, tw)][c]
        out.append(acc)
    return out


def texture_check(case, render, runs=False):
    tw, th = 1 + _get(case, "tw", 3), 1 + _get(case, "th", 3)
    linear, extend, srgb = (_get(case, k, 1) == 1 for k in ("linear", "extend", "srgb"))
    u0, v0 = 0.25 * (_get(case, "u0", 4) - 2), 0.25 * (_get(case, "v0", 4) - 2)
    su, sv = SPANS[_get(case, "su", 4)], SPANS[_get(case, "sv", 4)]
    palette = _get(case, "palette", 20)
    world = 0.5 + 0.5 * _get(case, "world", 3)
    tex = [[[_texel(palette, i, j, c) for c in range(3)] for i in range(tw)] for j in range(th)]
    width, height, fov, dist = 8, 6, 40.0, 2.0
    hh = dist * math.tan(math.radians(fov) * 0.5)
    hw = hh * width / height

    def uv(x, y):  # world position on the plane -> uv; the frame spans [u0, u0+su] x [v0, v0+sv]
        return u0 + (x / (2 * hw) + 0.5) * su, v0 + (y / (2 * hh) + 0.5) * sv

    corners = [(-2 * hw, -2 * hh), (2 * hw, -2 * hh), (2 * hw, 2 * hh), (-2 * hw, 2 * hh)]
    cuv = [uv(*p) for p in corners]
    filt = ("linear" if linear else "closest") + ("_extend" if extend else "")
    rows = "".join("row " + "".join(_hex(tex[j][i]) for i in range(tw)) + "\n" for j in range(th))
    if runs:
        from itertools import groupby
        rows = "".join("row_rle " + "".join(f"{len(list(group)):04x}" + _hex(value)
                                            for value, group in groupby(row)) + "\n" for row in tex)
    tri = lambda a, b, c: (f"tri plate {_f(*corners[a], 0, *corners[b], 0, *corners[c], 0)} "
                           f"uv img {filt} {_f(*cuv[a], *cuv[b], *cuv[c])}\n")
    scene = (_camera((0, 0, dist), (0, 0, 0), (0, 1, 0), fov) + f"world {_f(world, world, world)}\n"
             + f"tex img {tw} {th} {'srgb' if srgb else 'linear'}\n" + rows
             + "mat plate 1 1 1\n" + tri(0, 1, 2) + tri(0, 2, 3))
    spp, n = 64, 17
    label = (f"texture-lookup {tw}x{th} {filt} {'srgb' if srgb else 'linear'} u {u0}+{su} v {v0}+{sv} "
             f"palette {palette} world {world}")
    pixels = _frame(render, scene, width=width, height=height, spp=spp, depth=1, label=label)
    for row in range(height):
        for col in range(width):
            samples = []
            for a in range(n):
                for b in range(n):
                    fx = (col + (a + 0.5) / n) / width
                    fy = 1 - (row + (b + 0.5) / n) / height
                    u, v = u0 + fx * su, v0 + fy * sv
                    s = _lookup(tex, tw, th, u, v, linear, extend)
                    samples.append([(_srgb(x) if srgb else x) * world for x in s])
            got = pixels[row * width + col]
            for c in range(3):
                vals = [s[c] for s in samples]
                mean = sum(vals) / len(vals)
                spread = math.sqrt(sum((x - mean) ** 2 for x in vals) / len(vals))
                limit = 6 * spread / math.sqrt(spp) + 2e-3 * mean + 1e-5
                assert abs(got[c] - mean) <= limit, (
                    f"{label}: pixel col {col} row {row} (top) channel {'RGB'[c]} is {got[c]:.6g}, "
                    f"expected {mean:.6g} +- {limit:.2g}")


# ---------------------------------------------------------------- emissive-enclosure

ENCLOSURE_SPEC = dict(rho_r=5, rho_g=5, rho_b=5, emit_r=3, emit_g=3, emit_b=3, depth=3, size=3, cx=4, cy=4, cz=4,
                      look=5, world=3, seed=999)
LOOKS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0.3, 0.2), (0.4, -1, 0.7), (0.2, 0.1, -1))


def enclosure_check(case, render):
    rho = [0.15 * _get(case, k, 5) for k in ("rho_r", "rho_g", "rho_b")]
    emit = [0.5 * _get(case, k, 3) for k in ("emit_r", "emit_g", "emit_b")]
    depth = 1 + _get(case, "depth", 3)
    s = 0.5 + _get(case, "size", 3)
    eye = tuple(0.15 * s * (_get(case, k, 4) - 2) for k in ("cx", "cy", "cz"))
    look = LOOKS[_get(case, "look", 5)]
    up = (0, 0, 1) if abs(look[2]) < 0.9 else (0, 1, 0)
    world = 10.0 * _get(case, "world", 3)
    scene = (_camera(eye, _add(eye, look), up, 70.0) + f"world {_f(world, world, world)}\n"
             + f"mat wall {_f(*rho)} emission {_f(*emit)}\n" + _box_tris("wall", (-s, -s, -s), (s, s, s), True))
    expected = [e * sum(r ** k for k in range(depth + 1)) for e, r in zip(emit, rho)]
    label = f"emissive-enclosure rho {rho} E {emit} depth {depth} half-size {s} eye {eye} world {world}"
    pixels = _frame(render, scene, spp=16, depth=depth, seed=_get(case, "seed", 999), label=label)
    _expect_mean(pixels, expected, expected, 0.01, label)
    if max(emit) == 0.0:
        assert max(max(p) for p in pixels) == 0.0, f"{label}: a closed dark box shows light (world leak)"


MIXED_SPEC = dict(pair=3, weight=4, roughness=3, angle=2, seed=999)


def mixed_closure_check(case, render):
    """A single hit in a white furnace is linear in the closure weights."""
    pairs = (
        ("glass_beckmann red eta r", "principled green one r glossy ashikhmin_shirley"),
        ("refraction_ggx red eta r", "toon_glossy green size r"),
        ("principled red one r f82 ggx edge", "refraction_beckmann green eta r"),
        ("principled red one r glossy beckmann", "glass_multi green eta r"),
    )
    a, b = pairs[_get(case, "pair", 3)]
    weight = (_get(case, "weight", 4) + 1) / 6
    roughness = .25 + .1 * _get(case, "roughness", 3)
    x = .5 * _get(case, "angle", 2)
    prefix = (_camera((x, 0, 2), (0, 0, 0), (0, 1, 0), 3) + "world 1 1 1\nmat m 0 0 0\n"
              "node m red color .7 0 0\nnode m green color 0 .5 0\nnode m blue color 0 0 .125\n"
              "node m edge color .25 .75 .5\nnode m one value 1\nnode m eta value 1.4\n"
              f"node m r value {roughness}\nnode m size value .6\nnode m w value {weight}\n"
              f"node m a closure_{a}\nnode m b closure_{b}\n"
              "node m light closure_emission blue one\nnode m choice closure_mix w a b\n"
              "node m sum closure_add light choice\n")
    plane = _quad("m", (0, 0, 0), (5, 0, 0), (0, 5, 0), (0, 0, 1))

    def image(root):
        return _frame(render, prefix + f"bind m surface {root}\n" + plane, spp=512,
                      seed=37 + _get(case, "seed", 999), label=root)

    red, green = _stats(image("a"), 0)[0], _stats(image("b"), 1)[0]
    assert min(red, green) > .01, f"inactive closure: {a} {red}, {b} {green}"
    expected = ((1-weight)*red, weight*green, .125)
    _expect_mean(image("sum"), expected, expected, .015, f"{a} mixed with {b} at {weight}")


# ---------------------------------------------------------------- portal-jump

PORTAL_SPEC = dict(jump=4, dx=3, dy=3, tint_r=4, tint_g=4, tint_b=4, sigma=4, near=3, far=3, world=3)
JUMPS = (0.0, -0.5, -3.0, -8.0, -1.6)


def portal_check(case, render, graph=False):
    dz = JUMPS[_get(case, "jump", 4)]
    shift = (0.7 * _get(case, "dx", 3), -0.7 * _get(case, "dy", 3), dz)
    tint = [1.0 - 0.2 * _get(case, k, 4) for k in ("tint_r", "tint_g", "tint_b")]
    sigma = [0.4 * _get(case, "sigma", 4) * w for w in SIGMA_WEIGHTS]
    e1, e2 = 0.5 * (1 + _get(case, "near", 3)), 0.75 * (1 + _get(case, "far", 3))
    world = 0.25 * _get(case, "world", 3)
    big = 200.0
    scene = (_camera((0, 0, 3), (0, 0, 0), (0, 1, 0), 2.0) + f"world {_f(world, world, world)}\n"
             + f"mat gate {_f(*tint)} portal {_f(*shift)}\n"
             + f"mat near 0 0 0 emission {_f(e1, e1, e1)}\nmat far 0 0 0 emission {_f(e2, e2, e2)}\n"
             + _quad("gate", (0, 0, 0), (big, 0, 0), (0, big, 0), (0, 0, 1))
             + _quad("near", (0, 0, -1), (2 * big, 0, 0), (0, 2 * big, 0), (0, 0, 1))
             + _quad("far", (0, 0, -6), (2 * big, 0, 0), (0, 2 * big, 0), (0, 0, 1))
             + f"medium {_f(-2 * big, -2 * big, -0.9, 2 * big, 2 * big, -0.1, 0, 0, 0, *sigma, 0, 0)}\n")
    if graph:
        # Same analytic oracle, now with a shared portal nested under two
        # path-dependent branches. Camera rays must skip the opaque branch.
        program = (f"mat gate 0 0 0\nnode gate tint color {_f(*tint)}\n"
                   f"node gate offset color {_f(*shift)}\nnode gate p position\n"
                   "node gate dest add p offset\nnode gate zero color 0 0 0\n"
                   "node gate exit closure_portal tint dest zero\n"
                   "node gate opaque closure_diffuse zero\nnode gate cam camera_ray\n"
                   "node gate inner closure_mix cam opaque exit\n"
                   "node gate depth portal_depth\nnode gate outer closure_mix depth inner exit\n"
                   "bind gate surface outer")
        scene = scene.replace(f"mat gate {_f(*tint)} portal {_f(*shift)}", program)
    # Rays cross the portal at z = 0 heading down and continue from z = dz.
    inside = max(0.0, min(dz, -0.1) - (-0.9)) if dz > -0.9 else 0.0
    radiance = e1 if dz > -1 else e2 if dz > -6 else world
    label = f"portal-jump shift {shift} tint {tint} sigma {sigma} E {e1}/{e2} world {world}"
    pixels = _frame(render, scene, spp=4, depth=2, label=label)
    for i, p in enumerate(pixels):
        for c in range(3):
            want = tint[c] * radiance * math.exp(-sigma[c] * inside)
            # A 1 degree half-angle lengthens the in-medium chord by under 2e-4.
            assert abs(p[c] - want) <= 1e-3 * want + 1e-5, (
                f"{label}: pixel {i} channel {'RGB'[c]} is {p[c]:.7g}, expected {want:.7g} "
                f"({inside:.3g} units of medium after the jump)")


def wave_divide_check(case, render):
    # The correctly rounded float cosine is 1 - k * 2^-24. Choose the
    # center of a rounding interval so that phase conversion is harmless.
    k = _get(case, "step", 64)
    phase = 2*math.pi*_get(case, "period", 3) + 2*math.asin(math.sqrt(k*2**-25))
    scene = f"""camera 0 0 3 0 0 0 0 1 0 25
world 0 0 0
mat wave 0 0 0
node wave p color -0.000001 0 0
node wave one value 1
node wave zero value 0
node wave phase value {phase}
node wave w wave 0 p one zero one one zero phase
node wave numerator value {2**-25}
node wave ratio div numerator w
node wave rgb combine ratio ratio ratio
node wave output closure_radiance rgb
bind wave surface output
tri wave -8 -8 0 8 -8 0 0 8 0
"""
    want = 1/k if k else 0
    for channel in render(scene, width=2, height=2, spp=1, depth=2, seed=595210):
        assert abs(channel-want) < 1e-6, (case, channel, want)


def bevel_check(case, render):
    radius = .125*_get(case, "radius", 8)
    samples = 1+_get(case, "samples", 15)
    scene = f"""camera 0 0 3 0 0 0 0 1 0 25
world 0 0 0
mat source 0 0 0
node source radius value {radius}
node source n bevel radius 4 {samples}
node source output closure_radiance n
bind source surface output
object 4
""" + _quad("source", (0, 0, 0), (12, 0, 0), (0, 12, 0), (0, 0, 1))
    for p in _frame(render, scene, seed=37+_get(case, "seed", 999)):
        assert max(abs(a-b) for a, b in zip(p, (0, 0, 1))) < 2e-5, (case, p)


def raycast_check(case, render):
    """A hidden target can still be reached by a local ray on the same object."""
    same, hidden, local = (_get(case, k, 1) for k in ("same", "hidden", "local"))
    distance = .5 + .25*_get(case, "distance", 6)
    reach = .625 + .25*_get(case, "reach", 6)
    field = _get(case, "field", 4)
    hit = distance < reach and (same if local else not hidden)
    tint = (.25, .5, .75, .625)
    # Keep the camera receiver on a separate object record. The ray is
    # launched by its shader toward a second, parallel triangle.
    scene = f"""camera 0 0 3 0 0 0 0 1 0 25
world 0 0 0
mat source 0 0 0
mat target 0 0 0
node source p position
node source d color 0 0 -1
node source r value {reach}
node source result raycast p d r 7 {2+local} {field}
node source output closure_radiance result
bind source surface output
object 7
tri source -8 -8 0 8 -8 0 0 8 0
object {7 if same else 8}{' noraycast' if hidden else ''}
tri target -8 -8 {-distance} 8 -8 {-distance} 0 8 {-distance} graph_attr {_f(*(tint*3))}
"""
    expected = [(1, same, distance), (None, None, -distance), (0, 0, 1), tint[:3], (tint[3], .5, .75)][field]
    if not hit:
        expected = (0, 0, reach if field == 0 else 0)
    pixels = render(scene, width=5, height=3, spp=3, depth=2, seed=37+_get(case, "seed", 999))
    for i, value in enumerate(pixels):
        want = expected[i % 3]
        assert math.isfinite(value) and (want is None or abs(value-want) < 2e-5), (case, i, value, want)


def moving_asset_check(case, render):
    """Camera and instance translate in lockstep. Every primary sees the same absorbing filter."""
    delta = _get(case, "travel", 4) * .5
    sigma = .2 * _get(case, "fog", 5)
    tint = (.25, .5, .125 * (1 + _get(case, "tint", 7)))
    level = _get(case, "level", 3)
    scene = f"""camera 0 0 4 0 0 0 0 1 0 45
orthographic 2
camera_motion 0 0 4 0 0 -1 0 1 0 {delta} 0 4 0 0 -1 0 1 0
film_transparent
world 1 1 1
mat filter 0 0 0
node filter color color {_f(*tint)}
bind filter transparent_weight color
patch filter 0 -6 -6 2 6 -6 2 6 6 2 -6 6 2
medium -6 -6 .5 6 6 1.5 0 0 0 {sigma} 0 {sigma} 0 0
mat panel 0 0 0 emission 2 1 .5
asset light
patch panel {level} -.5 -2 0 .5 -2 0 .5 2 0 -.5 2 0
endasset
instance light 1 0 0 0 0 1 0 0 0 0 1 0 motion 1 0 0 {delta} 0 1 0 0 0 0 1 0
"""
    pixels = _frame(render, scene, width=8, height=8, spp=4, depth=1, label="moving asset")
    tr = math.exp(-sigma)
    for i, p in enumerate(pixels):
        expected = (.5*tr, .5, .5*tint[2]*tr) if 2 <= i%8 < 6 else (0., 0., 0.)
        assert all(abs(x-y)<2e-5 for x,y in zip(p, expected)), (i, p, expected)


PROPERTIES = {
    "moving-asset": (_ranged(dict(travel=4, fog=5, tint=7, level=3)), moving_asset_check),
    "glass-slab": (_ranged(GLASS_SPEC), glass_check),
    "medium-scatter": (_ranged(SCATTER_SPEC), scatter_check),
    "medium-emission": (_ranged(VOLUME_SPEC), volume_check),
    "medium-light-scatter": (_ranged(dict(seed=999, sun=1, ellipse=1)), light_scatter_check),
    "medium-world-scatter": (_ranged(dict(seed=999, phase=2, alpha=3, absorb=4)), world_scatter_check),
    "medium-mesh-scatter": (_ranged(dict(seed=999, phase=2)), mesh_scatter_check),
    "medium-emission-scatter": (_ranged(GLOW_SPEC), glow_check),
    "medium-shadow": (_ranged(SHADOW_SPEC), shadow_check),
    "texture-runs": (_ranged(TEXTURE_SPEC), lambda case, render: texture_check(case, render, runs=True)),
    "texture-lookup": (_ranged(TEXTURE_SPEC), texture_check),
    "emissive-enclosure": (_ranged(ENCLOSURE_SPEC), enclosure_check),
    "portal-jump": (_ranged(PORTAL_SPEC), portal_check),
    "closure-composition": (_ranged(MIXED_SPEC), mixed_closure_check),
    "wave-divide": (_ranged(dict(step=64, period=3)), wave_divide_check),
    "bevel": (_ranged(dict(radius=8, samples=15, seed=999)), bevel_check),
    "raycast": (_ranged(dict(same=1, hidden=1, local=1, distance=6, reach=6, field=4, seed=999)), raycast_check),
    "portal-graph": (_ranged(PORTAL_SPEC), lambda case, render: portal_check(case, render, graph=True)),
}
