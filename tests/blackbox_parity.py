"""Seeded black-box properties of camera clipping, sphere lights, object ray visibility and volume lights.

PROPERTIES follows tests/blackbox_render.py: generate(rng, index) -> flat dict of small ints, and
check(case, render) asserts closed forms derived from the documented scene format only.

  camera-clip        An emitter fills the view at axial distance D in front of a second one. `clip_start N` hides it
                     exactly when D < N, for perspective and orthographic cameras. Without the record it stays visible.
                     Ray Length on the visible plane still measures from the lens, not from the near plane.
  sphere-light       A Lambert floor under `point ... radius R sphere`. Outside the sphere every pixel is
                     rho I h / (pi d^3), the inverse-square law of a fully visible sphere. Inside it the floor sees
                     uniform radiance I / (pi R^2) from the whole hemisphere, rho I / (pi R^2). The facing-disk
                     light without `sphere` must differ there, so the test separates the two models.
  ray-visibility     A black ceiling between a Lambert floor and a constant world. Only `nodiffuse` lets the floor's
                     diffuse rays through: rho W. Every other flag, including `nocamera`, leaves the floor black.
  medium-light-noise Single scattering of a point light beside the view axis in a homogeneous box, per pixel against
                     quadrature. The frame mean matches, and the relative RMS pixel error at 32 samples stays bounded
                     with the light-centered distance proposal.
"""
import math

from blackbox_render import (_add, _camera, _chord, _dot, _draine, _expect_mean, _f, _frame, _get, _mul,
                             _pinhole_rays, _quad, _ranged, _sub, _unit)


# ---------------------------------------------------------------- camera-clip

CLIP_SPEC = dict(ortho=1, near=4, gap=3, clip=4, world=2, seed=999)


def clip_check(case, render):
    ortho = _get(case, "ortho", 1) == 1
    distance = 1.0 + 0.75 * _get(case, "near", 4)
    # Clip planes sit a quarter unit before or after the emitter, never on it.
    clip = (0.0, 0.25, 0.75, distance - 0.25, distance + 0.25)[_get(case, "clip", 4)]
    far = distance + 1.0 + _get(case, "gap", 3)
    world = 0.5 * _get(case, "world", 2)
    front, back = (3.0, 1.0, 0.25), (0.25, 1.0, 3.0)
    eye = (0.0, 0.0, 0.0)
    scene = (_camera(eye, (0, 1, 0), (0, 0, 1), 40.0) + ("orthographic 2\n" if ortho else "")
             + (f"clip_start {_f(clip)}\n" if clip > 0 else "") + f"world {_f(world, world, world)}\n"
             + f"mat front 0 0 0 emission {_f(*front)}\nmat back 0 0 0 emission {_f(*back)}\n"
             + _quad("front", (0, distance, 0), (60, 0, 0), (0, 0, 60), (0, -1, 0))
             + _quad("back", (0, far, 0), (90, 0, 0), (0, 0, 90), (0, -1, 0)))
    expected = front if clip < distance else back
    label = f"camera-clip ortho {ortho} emitter at {distance}, second at {far}, clip_start {clip}"
    pixels = _frame(render, scene, spp=4, depth=1, seed=_get(case, "seed", 999), label=label)
    for i, p in enumerate(pixels):
        assert all(abs(a - b) <= 1e-5 * b for a, b in zip(p, expected)), (
            f"{label}: pixel {i} is {p}, expected {expected}")
    # Ray Length still counts from the lens: the visible plane emits its own path length.
    hit = distance if clip < distance else far
    ruler = scene.replace(f"mat front 0 0 0 emission {_f(*front)}\n" if clip < distance
                          else f"mat back 0 0 0 emission {_f(*back)}\n", "{}")
    name = "front" if clip < distance else "back"
    ruler = ruler.format(f"mat {name} 0 0 0 emission 1 1 1\nnode {name} l ray_length\n"
                         f"node {name} c combine l l l\nbind {name} emission_color c\n")
    rays = [(0.0, 1.0, 0.0)] * 48 if ortho else _pinhole_rays(eye, (0, 1, 0), (0, 0, 1), 40.0, 8, 6)
    length = sum(hit / d[1] for d in rays) / len(rays)
    pixels = _frame(render, ruler, spp=16, depth=1, seed=_get(case, "seed", 999), label=label)
    _expect_mean(pixels, [length] * 3, [length] * 3, 0.01, label + " ray length")


# ---------------------------------------------------------------- sphere-light

SPHERE_SPEC = dict(inside=1, height=3, radius=3, power=3, rho=3, seed=999)


def sphere_check(case, render):
    inside = _get(case, "inside", 1) == 1
    rho = 0.2 + 0.2 * _get(case, "rho", 3)
    intensity = 2.0 * (1 + _get(case, "power", 3))
    if inside:
        # The floor cuts the sphere. The view stays well within the lit disc of radius sqrt(R^2 - h^2).
        radius = 1.5 + 0.5 * _get(case, "radius", 3)
        height = 0.2 * _get(case, "height", 3)
        fov = 4.0
        # Look beside the center, where a disk facing the receiver is seen nearly edge-on.
        side = 0.6 * math.sqrt(radius * radius - height * height)
    else:
        height = 1.0 + 0.5 * _get(case, "height", 3)
        radius = height * (0.1 + 0.25 * _get(case, "radius", 3))
        fov = 50.0
    if not inside:
        side = 0.0
    eye, target, up = (side, 0.0, 5.0), (side, 0.0, 0.0), (0.0, 1.0, 0.0)
    head = (_camera(eye, target, up, fov) + f"world 0 0 0\nmat floor {_f(rho, rho, rho)}\n"
            + _quad("floor", (0, 0, 0), (400, 0, 0), (0, 400, 0), (0, 0, 1)))
    light = f"point {_f(0, 0, height, intensity, intensity, intensity)} radius {_f(radius)}"
    label = f"sphere-light inside {inside} height {height} radius {radius} I {intensity} rho {rho}"
    if inside:
        value = rho * intensity / (math.pi * radius * radius)
    else:
        value = 0.0
        rays = _pinhole_rays(eye, target, up, fov, 8, 6)
        for d in rays:
            p = _add(eye, _mul(d, -eye[2] / d[2]))
            dist = math.sqrt(_dot(p, p) + height * height)
            value += rho * intensity * height / (math.pi * dist ** 3) / len(rays)
    pixels = _frame(render, head + light + " sphere\n", spp=64, depth=1, seed=_get(case, "seed", 999), label=label)
    _expect_mean(pixels, [value] * 3, [value] * 3, 0.02, label)
    if inside:
        # A disk facing each receiver is a different light there. The contract must tell them apart.
        control = _frame(render, head + light + "\n", spp=64, depth=1, seed=_get(case, "seed", 999), label=label)
        mean = sum(p[0] for p in control) / len(control)
        assert abs(mean - value) > 0.1 * value, (
            f"{label}: the facing-disk control gives {mean:.6g}, indistinguishable from the sphere's {value:.6g}")


# ---------------------------------------------------------------- ray-visibility

VISIBILITY_SPEC = dict(flag=5, rho=3, world=3, depth=2, seed=999)
FLAGS = ("", "nodiffuse", "noglossy", "notransmission", "nocamera", "nodiffuse noglossy")


def visibility_check(case, render):
    flags = FLAGS[_get(case, "flag", 5)]
    rho = 0.2 + 0.2 * _get(case, "rho", 3)
    world = 0.5 * (1 + _get(case, "world", 3))
    depth = 1 + _get(case, "depth", 2)
    # Tokens follow the documented order: nocamera, nodiffuse, noglossy, notransmission.
    scene = (_camera((0, 0, 0.5), (0, 0, 0), (0, 1, 0), 30.0) + f"world {_f(world, world, world)}\n"
             + f"mat floor {_f(rho, rho, rho)}\nmat ceiling 0 0 0\n"
             + _quad("floor", (0, 0, 0), (40, 0, 0), (0, 40, 0), (0, 0, 1))
             + f"object 0 {flags}\n".replace(" \n", "\n")
             + _quad("ceiling", (0, 0, 1), (4000, 0, 0), (0, 4000, 0), (0, 0, -1)))
    # The floor reflects the unoccluded world once. A blocking ceiling is black and hides all but a sliver.
    value = rho * world if "nodiffuse" in flags else 0.0
    label = f"ray-visibility flags '{flags}' rho {rho} world {world} depth {depth}"
    pixels = _frame(render, scene, spp=32, depth=depth, seed=_get(case, "seed", 999), label=label)
    _expect_mean(pixels, [value] * 3, [value] * 3, 0.01, label, absolute=1e-4 * world)


# ---------------------------------------------------------------- medium-light-noise

NOISE_SPEC = dict(offset=3, scatter=3, absorb=2, depth=3, radius=1, seed=999)


def noise_check(case, render):
    offset = 0.3 + 0.1 * _get(case, "offset", 3)
    ss = 0.2 + 0.2 * _get(case, "scatter", 3)
    sa = 0.1 * _get(case, "absorb", 2)
    st = ss + sa
    light = (offset, 2.0 + 0.5 * _get(case, "depth", 3), 0.0)
    intensity = 3.0
    lo, hi = (-2.0, 1.0, -2.0), (2.0, 5.0, 2.0)
    eye, target, up, fov = (0.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 1.0), 2.0
    # A zero radius is a point. A small sphere exercises the finite proposal as well.
    radius = " radius 0.01 sphere" if _get(case, "radius", 1) else ""
    scene = (_camera(eye, target, up, fov) + "world 0 0 0\nmat black 0 0 0\n"
             + _quad("black", (0, 9, 0), (100, 0, 0), (0, 0, 100), (0, -1, 0))
             + f"point {_f(*light, intensity, intensity, intensity)}{radius}\n"
             + f"medium {_f(*lo, *hi, ss, ss, ss, sa, sa, sa, 0, 0)}\n")
    expected = []
    steps = 4000
    for d in _pinhole_rays(eye, target, up, fov, 8, 6):
        t0, t1 = lo[1] / d[1], hi[1] / d[1]
        dt = (t1 - t0) / steps
        total = 0.0
        for k in range(steps):
            t = t0 + (k + 0.5) * dt
            x = _add(eye, _mul(d, t))
            to_light = _sub(light, x)
            r = math.sqrt(_dot(to_light, to_light))
            w = _unit(to_light)
            shadow = _chord(x, w, lo, hi, 0.0, r)
            total += ss * math.exp(-st * (t - t0 + shadow)) * intensity * _draine(_dot(d, w), 0.0, 0.0) / (r * r) * dt
        expected.append(total)
    mean = sum(expected) / len(expected)
    label = f"medium-light-noise light {light} scatter {ss} absorb {sa}{radius}"
    pixels = _frame(render, scene, spp=32, depth=1, seed=_get(case, "seed", 999), label=label)
    _expect_mean(pixels, [mean] * 3, [mean] * 3, 0.03, label)
    # Pixel centers resolve the signal here, so the remaining error is sampling noise.
    error = math.sqrt(sum((p[0] - e) ** 2 for p, e in zip(pixels, expected)) / len(expected)) / mean
    # Measured 0.002 to 0.01 on CPU across the generated cases.
    assert error < 0.05, f"{label}: relative RMS pixel error {error:.3g} at 32 samples, expected below 0.05"


PROPERTIES = {
    "camera-clip": (_ranged(CLIP_SPEC), clip_check),
    "sphere-light": (_ranged(SPHERE_SPEC), sphere_check),
    "ray-visibility": (_ranged(VISIBILITY_SPEC), visibility_check),
    "medium-light-noise": (_ranged(NOISE_SPEC), noise_check),
}
