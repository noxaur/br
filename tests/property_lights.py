"""Generated black-box properties of light transport: radiance scaling and superposition.

Every check builds public `.br` scenes, renders them through the supplied
`render(scene, width, height, spp, depth, seed)` callable and inspects the
decoded linear RGB pixels (a flat list of RGB tuples in PFM order, bottom row
first). Nothing here reads renderer sources or internals.

Two properties are relational and hold for any backend that keeps its sample
sequence fixed for a fixed seed:

* radiance-scaling: multiplying every source (point, spot, area, ellipse,
  emissive mesh and world) by k multiplies every pixel by k.
* light-superposition: a frame with two disjoint light groups equals the sum
  of the frames with each group alone, and duplicating every analytic light
  doubles the frame.

Four properties anchor those relations to absolute physics with closed forms
or independent quadrature, so a renderer that is linear but wrong still fails:

* point-inverse-square: rho * I * cos / (pi * d^2) under a point light.
* emitter-irradiance: area and ellipse emitters against midpoint quadrature.
* spot-cone: spot / point ratio stays inside the smoothstep cone mask bounds.
* sky-furnace: a lit, emitting plane under a constant world shows rho * W + E.

Generated parameters are small nonnegative integers, and every value 0 is a
valid, simpler scene, so a runner may shrink each one independently. Index 0
and 1 of every generator are deliberate edge cases.
"""

import math

# ---------------------------------------------------------------------------
# Shared helpers


def _fmt(value):
    return repr(float(value))


def _vec(values):
    return " ".join(_fmt(v) for v in values)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _clamp(case, key, low, high):
    """Read a generated integer, tolerating any shrunk or out-of-range value."""
    return max(low, min(high, int(case.get(key, 0))))


def _peak(image):
    return max((max(px) for px in image), default=0.0)


def _total(image):
    return sum(sum(px) for px in image)


def _expect_size(image, width, height, label):
    if len(image) != width * height:
        raise AssertionError(f"{label}: expected {width * height} pixels, got {len(image)}")
    for index, px in enumerate(image):
        if len(px) != 3 or not all(math.isfinite(c) for c in px):
            raise AssertionError(f"{label}: pixel {index} is not finite RGB: {px}")
        if min(px) < 0.0:
            raise AssertionError(f"{label}: negative radiance at pixel {index}: {px}")


def _pixel_name(index, width):
    return f"px(col {index % width}, row {index // width} from bottom)"


def _compare(actual, expected, width, rel, abs_floor, label):
    """Fail on the worst pixel channel whose error exceeds rel * scale + abs_floor."""
    worst = None
    for index, (a_px, e_px) in enumerate(zip(actual, expected)):
        for channel, (a, e) in enumerate(zip(a_px, e_px)):
            err = abs(a - e)
            limit = rel * max(abs(a), abs(e)) + abs_floor
            if err > limit:
                excess = err / limit if limit > 0.0 else err * 1e300
                if worst is None or excess > worst[0]:
                    worst = (excess, index, channel, a, e, limit)
    if worst is not None:
        _, index, channel, a, e, limit = worst
        raise AssertionError(
            f"{label}: {_pixel_name(index, width)} channel {'RGB'[channel]} "
            f"measured {a:.7g}, expected {e:.7g} (|diff| {abs(a - e):.3g} > {limit:.3g})"
        )


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Generic lit scene used by the relational properties
#
# A floor, a red back wall, a vertical occluder that casts shadows and a small
# emissive panel. Lights sit above the floor in the region the camera sees,
# so each light is guaranteed to put visible energy on the floor.

_MAX_LIGHTS = 4
_LIGHT_TYPES = ("point", "spot", "area", "ellipse")
_GENERIC = dict(width=20, height=15, spp=4)


def _scene_params(rng, case):
    case["lights"] = rng.randrange(_MAX_LIGHTS)  # count - 1
    for i in range(_MAX_LIGHTS):
        case[f"type{i}"] = rng.randrange(len(_LIGHT_TYPES))
        case[f"x{i}"] = rng.randrange(9)
        case[f"y{i}"] = rng.randrange(7)
        case[f"z{i}"] = rng.randrange(9)
        case[f"power{i}"] = rng.randrange(16)
        case[f"tint{i}"] = rng.randrange(8)
        case[f"shape{i}"] = rng.randrange(8)
    case["emit"] = rng.randrange(4)
    case["sky"] = rng.randrange(4)
    case["depth"] = rng.randrange(4)
    case["seed"] = rng.randrange(1000)


def _light_record(case, i, power_scale):
    """One analytic light; zero power_scale keeps the record with zero power."""
    kind = _LIGHT_TYPES[_clamp(case, f"type{i}", 0, 3)]
    pos = (
        -2.0 + 0.5 * _clamp(case, f"x{i}", 0, 8),
        -2.0 + 0.5 * _clamp(case, f"y{i}", 0, 6),
        0.4 + 0.3 * _clamp(case, f"z{i}", 0, 8),
    )
    tint = _clamp(case, f"tint{i}", 0, 7)
    colour = tuple(1.0 + 0.75 * ((tint >> bit) & 1) for bit in range(3))
    power = (1.0 + 0.5 * _clamp(case, f"power{i}", 0, 15)) * power_scale
    shape = _clamp(case, f"shape{i}", 0, 7)
    if kind == "point":
        rgb = _scale(colour, power)
        return f"point {_vec(pos)} {_vec(rgb)}"
    if kind == "spot":
        tilt = math.radians(5.0 * shape)
        d = (math.sin(tilt), 0.0, -math.cos(tilt))
        u = (math.cos(tilt), 0.0, math.sin(tilt))
        v = (0.0, 1.0, 0.0)
        angle = 30.0 + 15.0 * shape
        blend = 0.125 * shape
        rgb = _scale(colour, 4.0 * power)
        return f"spot {_vec(pos)} {_vec(u)} {_vec(v)} {_vec(d)} {_fmt(angle)} {_fmt(blend)} {_vec(rgb)}"
    # area or ellipse facing down: emission along -(U x V) = -z
    size_u = 0.3 + 0.15 * shape
    size_v = 0.3 + 0.1 * (7 - shape)
    rgb = _scale(colour, 8.0 * power)
    return f"{kind} {_vec(pos)} {_vec((size_u, 0.0, 0.0))} {_vec((0.0, size_v, 0.0))} {_vec(rgb)}"


def _generic_scene(case, light_scales, emit_scale, sky_scale):
    """light_scales[i] multiplies light i; lights beyond the count are omitted."""
    count = 1 + _clamp(case, "lights", 0, _MAX_LIGHTS - 1)
    emit = 0.5 * _clamp(case, "emit", 0, 3) * emit_scale
    sky = 0.1 * _clamp(case, "sky", 0, 3) * sky_scale
    lines = [
        "camera 0 -6 5 0 -0.3 0 0 0 1 48",
        f"world {_vec((sky, 1.2 * sky, 1.5 * sky))}",
        "mat floor 0.7 0.65 0.6",
        "mat wall 0.75 0.2 0.15",
        "mat block 0.3 0.5 0.7",
        f"mat panel 0.4 0.4 0.4 emission {_vec((emit, 0.8 * emit, 0.3 * emit))}",
        "tri floor -10 -10 0 10 -10 0 10 10 0",
        "tri floor -10 -10 0 10 10 0 -10 10 0",
        "tri wall -10 2.5 0 10 2.5 0 0 2.5 6",
        "tri block -2.8 1.4 0 -1.2 1.4 0 -2 1.4 1.6",
        "tri panel 1.4 1.8 0.2 2.6 1.8 0.2 2 2.2 1.4",
    ]
    for i in range(count):
        lines.append(_light_record(case, i, light_scales[i]))
    return "\n".join(lines) + "\n"


def _generic_render(render, case, light_scales, emit_scale, sky_scale, label):
    p = _GENERIC
    depth = 1 + _clamp(case, "depth", 0, 3)
    seed = _clamp(case, "seed", 0, 2147483647)
    scene = _generic_scene(case, light_scales, emit_scale, sky_scale)
    image = render(scene, p["width"], p["height"], p["spp"], depth, seed)
    _expect_size(image, p["width"], p["height"], label)
    return image


# ---------------------------------------------------------------------------
# radiance-scaling


def _gen_scaling(rng, index):
    case = {}
    _scene_params(rng, case)
    # k = mant * 2^(exp - 20); mant 0 is the all-black edge.
    if index == 0:
        case.update(mant=0, exp=20)
    elif index == 1:
        case.update(mant=7, exp=40, lights=3, emit=3, sky=3, depth=3)
    else:
        case.update(mant=rng.randrange(1, 8), exp=rng.randrange(41))
    return case


def _check_scaling(case, render):
    k = _clamp(case, "mant", 0, 7) * 2.0 ** (_clamp(case, "exp", 0, 40) - 20)
    ones = [1.0] * _MAX_LIGHTS
    base = _generic_render(render, case, ones, 1.0, 1.0, "unscaled frame")
    peak = _peak(base)
    if peak <= 1e-6:
        raise AssertionError(f"unscaled frame has no light (peak {peak:.3g}); scene lit by visible sources")
    scaled = _generic_render(render, case, [k] * _MAX_LIGHTS, k, k, f"frame scaled by k={k:.6g}")
    if k == 0.0:
        lit = [i for i, px in enumerate(scaled) if max(px) != 0.0]
        if lit:
            raise AssertionError(
                f"all sources zero but {len(lit)} pixels lit, first "
                f"{_pixel_name(lit[0], _GENERIC['width'])} = {scaled[lit[0]]}"
            )
        return
    expected = [tuple(k * c for c in px) for px in base]
    _compare(scaled, expected, _GENERIC["width"], 1e-3, 1e-6 * k * peak, f"frame scaled by k={k:.6g} vs k * unscaled")


# ---------------------------------------------------------------------------
# light-superposition


def _gen_superposition(rng, index):
    case = {}
    _scene_params(rng, case)
    for i in range(_MAX_LIGHTS):
        case[f"group{i}"] = rng.randrange(2)
    case["emit_group"] = rng.randrange(2)
    case["sky_group"] = rng.randrange(2)
    case["dup"] = 1 if rng.random() < 0.2 else 0
    if index == 0:
        # Group B is empty: its frame must be black and the sum is group A alone.
        case.update({f"group{i}": 0 for i in range(_MAX_LIGHTS)}, emit_group=0, sky_group=0, dup=0)
    elif index == 1:
        # Every analytic light twice: the frame must double.
        case.update(dup=1, lights=3, emit=0, sky=0, depth=3)
    return case


def _check_superposition(case, render):
    count = 1 + _clamp(case, "lights", 0, _MAX_LIGHTS - 1)
    width = _GENERIC["width"]
    if _clamp(case, "dup", 0, 1):
        once = _generic_render(render, case, [1.0] * _MAX_LIGHTS, 0.0, 0.0, "single lights")
        peak = _peak(once)
        if peak <= 1e-6:
            raise AssertionError(f"frame with {count} lights is black (peak {peak:.3g})")
        # Point and spot records are listed twice. Each area or ellipse draws
        # its own sample, so a second copy only doubles in expectation; those
        # keep one record at twice the power, which must also double exactly.
        kinds = [_LIGHT_TYPES[_clamp(case, f"type{i}", 0, 3)] for i in range(count)]
        sampled = [k in ("area", "ellipse") for k in kinds]
        scene = _generic_scene(case, [2.0 if s else 1.0 for s in sampled] + [1.0] * _MAX_LIGHTS, 0.0, 0.0)
        extra = "".join(_light_record(case, i, 1.0) + "\n" for i in range(count) if not sampled[i])
        p = _GENERIC
        depth = 1 + _clamp(case, "depth", 0, 3)
        seed = _clamp(case, "seed", 0, 2147483647)
        twice = render(scene + extra, p["width"], p["height"], p["spp"], depth, seed)
        _expect_size(twice, p["width"], p["height"], "duplicated lights")
        expected = [tuple(2.0 * c for c in px) for px in once]
        listed = ", ".join(f"{k} x{'1 at 2P' if s else 2}" for k, s in zip(kinds, sampled))
        _compare(twice, expected, width, 1e-3, 1e-6 * peak, f"lights [{listed}] vs 2 * once")
        return

    groups = [_clamp(case, f"group{i}", 0, 1) for i in range(_MAX_LIGHTS)]
    emit_group = _clamp(case, "emit_group", 0, 1)
    sky_group = _clamp(case, "sky_group", 0, 1)

    def part(g):
        scales = [1.0 if groups[i] == g else 0.0 for i in range(_MAX_LIGHTS)]
        return scales, float(emit_group == g), float(sky_group == g)

    full = _generic_render(render, case, [1.0] * _MAX_LIGHTS, 1.0, 1.0, "all sources")
    parts = []
    for g, name in ((0, "group A"), (1, "group B")):
        scales, emit_scale, sky_scale = part(g)
        image = _generic_render(render, case, scales, emit_scale, sky_scale, name)
        members = sum(1 for i in range(count) if groups[i] == g)
        if members and _total(image) <= 1e-6:
            raise AssertionError(f"{name} has {members} lights above the visible floor but renders black")
        if not members and emit_scale * _clamp(case, "emit", 0, 3) == 0 and sky_scale * _clamp(case, "sky", 0, 3) == 0:
            lit = [i for i, px in enumerate(image) if max(px) != 0.0]
            if lit:
                raise AssertionError(
                    f"{name} has only zero-power sources but {_pixel_name(lit[0], width)} = {image[lit[0]]}"
                )
        parts.append(image)
    peak = _peak(full)
    if peak <= 1e-6:
        raise AssertionError(f"frame with all sources is black (peak {peak:.3g})")
    expected = [tuple(a + b for a, b in zip(pa, pb)) for pa, pb in zip(*parts)]
    _compare(full, expected, width, 1e-3, 1e-6 * peak, "all sources vs group A + group B")


# ---------------------------------------------------------------------------
# point-inverse-square
#
# A camera just above the floor origin looks straight down with a tiny field
# of view, so every sample lands within ~1e-3 of the origin. With black world
# and only the floor, the pixel is rho * I * h / (pi * d^3) for any depth.


def _gen_point(rng, index):
    if index == 0:
        return dict(dx=0, dy=0, h=0, power=0, albedo=0, below=0, depth=0, seed=0)
    if index == 1:
        # Light below the floor: exactly black. Also grazing distance.
        return dict(dx=12, dy=12, h=12, power=15, albedo=7, below=1, depth=3, seed=1)
    return dict(
        dx=rng.randrange(13),
        dy=rng.randrange(13),
        h=rng.randrange(13),
        power=rng.randrange(16),
        albedo=rng.randrange(8),
        below=1 if rng.random() < 0.15 else 0,
        depth=rng.randrange(4),
        seed=rng.randrange(1000),
    )


def _check_point(case, render):
    dx = 0.25 * _clamp(case, "dx", 0, 12)
    dy = -0.2 * _clamp(case, "dy", 0, 12)
    h = 0.5 + 0.25 * _clamp(case, "h", 0, 12)
    if _clamp(case, "below", 0, 1):
        h = -h
    intensity = (1.0 + _clamp(case, "power", 0, 15)) * 0.5
    colour = (intensity, 0.6 * intensity, 0.25 * intensity)
    albedo = 0.125 * (1 + _clamp(case, "albedo", 0, 7))
    rho = (albedo, 0.8 * albedo, 0.5 * albedo)
    depth = 1 + _clamp(case, "depth", 0, 3)
    scene = (
        "camera 0 0 0.05 0 0 0 0 1 0 1\n"
        "world 0 0 0\n"
        f"mat floor {_vec(rho)}\n"
        "tri floor -100 -100 0 100 -100 0 0 100 0\n"
        f"point {_vec((dx, dy, h))} {_vec(colour)}\n"
    )
    image = render(scene, 3, 3, 4, depth, _clamp(case, "seed", 0, 2147483647))
    _expect_size(image, 3, 3, "point-lit floor")
    d = math.sqrt(dx * dx + dy * dy + h * h)
    geometry = max(0.0, h) / (math.pi * d ** 3)
    expected = [tuple(r * c * geometry for r, c in zip(rho, colour))] * 9
    if h < 0:
        _compare(image, expected, 3, 0.0, 0.0, f"light {-h:.3g} below the floor")
        return
    if expected[0][2] <= 0:
        raise AssertionError("control: analytic radiance must be positive")
    # Footprint radius ~1e-3 near d >= 0.5 bounds the geometric error below 1%.
    _compare(image, expected, 3, 0.01, 0.0, f"point I={intensity:g} at ({dx:g},{dy:g},{h:g}), rho*I*h/(pi*d^3)")


# ---------------------------------------------------------------------------
# emitter-irradiance
#
# A tilted, offset area or ellipse emitter of power P lights an otherwise
# empty floor. Its radiance is P / (pi * A), and the floor origin receives
# E = integral Le * cos_e * cos_r / d^2 dA, evaluated here by midpoint
# quadrature, independent of the renderer's emitter sampling. The pixel is
# rho * E / pi. Emitters facing away give exact black.


def _gen_emitter(rng, index):
    if index == 0:
        return dict(kind=0, cx=0, cy=0, h=0, su=0, sv=0, tilt=0, spin=0, power=0, flip=0, seed=0)
    if index == 1:
        # Largest, lowest tilted ellipse overhead: the highest sampling variance,
        # and a disk-versus-rectangle normalisation error moves it by ~9%.
        return dict(kind=1, cx=0, cy=0, h=0, su=6, sv=5, tilt=2, spin=3, power=15, flip=0, seed=1)
    return dict(
        kind=rng.randrange(2),
        cx=rng.randrange(7),
        cy=rng.randrange(7),
        h=rng.randrange(7),
        su=rng.randrange(7),
        sv=rng.randrange(7),
        tilt=rng.randrange(7),
        spin=rng.randrange(8),
        power=rng.randrange(16),
        flip=1 if rng.random() < 0.15 else 0,
        seed=rng.randrange(1000),
    )


def _emitter_geometry(case):
    centre = (0.15 * _clamp(case, "cx", 0, 6), -0.1 * _clamp(case, "cy", 0, 6), 0.8 + 0.25 * _clamp(case, "h", 0, 6))
    su = 0.3 + 0.15 * _clamp(case, "su", 0, 6)
    sv = 0.3 + 0.12 * _clamp(case, "sv", 0, 6)
    tilt = math.radians(8.0 * _clamp(case, "tilt", 0, 6))
    spin = math.radians(22.5 * _clamp(case, "spin", 0, 7))
    # Rotate about x by tilt, then about z by spin.
    def rot(v):
        x, y, z = v
        y, z = y * math.cos(tilt) - z * math.sin(tilt), y * math.sin(tilt) + z * math.cos(tilt)
        x, y = x * math.cos(spin) - y * math.sin(spin), x * math.sin(spin) + y * math.cos(spin)
        return (x, y, z)

    u = rot((su, 0.0, 0.0))
    v = rot((0.0, sv, 0.0))
    if _clamp(case, "flip", 0, 1):
        u, v = v, u  # emits upward, away from the floor
    return centre, u, v


def _emitter_irradiance(kind, centre, u, v):
    """Irradiance per unit Le at the origin from a rectangle or ellipse."""
    normal = _cross(u, v)
    area_uv = _norm(normal)
    n_e = _scale(normal, -1.0 / area_uv)
    total = 0.0
    if kind == "area":
        n = 160
        for i in range(n):
            s = (i + 0.5) / n - 0.5
            for j in range(n):
                t = (j + 0.5) / n - 0.5
                total += _kernel(centre, u, v, n_e, s, t) * area_uv / (n * n)
    else:
        nr, nphi = 120, 192
        for i in range(nr):
            r0, r1 = 0.5 * i / nr, 0.5 * (i + 1) / nr
            r = math.sqrt(0.5 * (r0 * r0 + r1 * r1))
            ring = 0.5 * (r1 * r1 - r0 * r0) * (2 * math.pi / nphi)
            for j in range(nphi):
                phi = 2 * math.pi * (j + 0.5) / nphi
                total += _kernel(centre, u, v, n_e, r * math.cos(phi), r * math.sin(phi)) * area_uv * ring
    return total


def _kernel(centre, u, v, n_e, s, t):
    x = (centre[0] + s * u[0] + t * v[0], centre[1] + s * u[1] + t * v[1], centre[2] + s * u[2] + t * v[2])
    d2 = _dot(x, x)
    d = math.sqrt(d2)
    to_receiver = _scale(x, -1.0 / d)
    cos_e = _dot(n_e, to_receiver)
    cos_r = x[2] / d
    if cos_e <= 0.0 or cos_r <= 0.0:
        return 0.0
    return cos_e * cos_r / d2


def _check_emitter(case, render):
    kind = ("area", "ellipse")[_clamp(case, "kind", 0, 1)]
    centre, u, v = _emitter_geometry(case)
    power = 2.0 + 2.0 * _clamp(case, "power", 0, 15)
    colour = (power, 0.5 * power, 0.2 * power)
    rho = (0.8, 0.6, 0.4)
    area = _norm(_cross(u, v)) * (1.0 if kind == "area" else math.pi / 4.0)
    scene = (
        "camera 0 0 0.05 0 0 0 0 1 0 1\n"
        "world 0 0 0\n"
        f"mat floor {_vec(rho)}\n"
        "tri floor -100 -100 0 100 -100 0 0 100 0\n"
        f"{kind} {_vec(centre)} {_vec(u)} {_vec(v)} {_vec(colour)}\n"
    )
    width = height = 4
    spp = 64
    image = render(scene, width, height, spp, 1, _clamp(case, "seed", 0, 2147483647))
    _expect_size(image, width, height, f"{kind}-lit floor")
    geometry = _emitter_irradiance(kind, centre, u, v)
    expected = tuple(r * c / (math.pi * area) * geometry / math.pi for r, c in zip(rho, colour))
    mean = tuple(sum(px[c] for px in image) / len(image) for c in range(3))
    label = f"{kind} P={power:g} centre {tuple(round(c, 3) for c in centre)} |U|={_norm(u):.3g} |V|={_norm(v):.3g}"
    if geometry == 0.0:
        _compare(image, [expected] * len(image), width, 0.0, 0.0, f"{label} facing away")
        return
    # 1024 uniform emitter samples. Across 435 generated cases on the CPU the
    # worst error was 0.16%, so a 1% band leaves room for GPU rounding while
    # still catching a wrong pi, cosine or area normalisation.
    for c in range(3):
        if abs(mean[c] - expected[c]) > 0.01 * expected[c]:
            raise AssertionError(
                f"{label}: mean {'RGB'[c]} {mean[c]:.6g} vs quadrature rho*E/pi {expected[c]:.6g} "
                f"({100 * (mean[c] / expected[c] - 1):+.2f}%)"
            )


# ---------------------------------------------------------------------------
# spot-cone
#
# A spot aimed straight down with nonuniform axis scales draws an elliptical
# cone on the floor. Rendering the same scene with a point light at the same
# position gives each pixel's unmasked radiance from the identical samples, so
# spot / point must lie in [mask(min q.z), mask(max q.z)] over the pixel
# footprint: exactly 1 inside, exactly 0 outside, smoothstep in between.


def _gen_spot(rng, index):
    if index == 0:
        return dict(angle=0, blend=0, h=0, su=0, sv=0, sd=0, power=0, seed=0)
    if index == 1:
        # 180 degree hard cone: every downward direction is inside.
        return dict(angle=17, blend=0, h=4, su=3, sv=0, sd=2, power=7, seed=1)
    return dict(
        angle=rng.randrange(18),
        blend=rng.randrange(5),
        h=rng.randrange(7),
        su=rng.randrange(5),
        sv=rng.randrange(5),
        sd=rng.randrange(5),
        power=rng.randrange(16),
        seed=rng.randrange(1000),
    )


def _check_spot(case, render):
    angle = 10.0 * (1 + _clamp(case, "angle", 0, 17))
    blend = 0.25 * _clamp(case, "blend", 0, 4)
    h = 0.6 + 0.3 * _clamp(case, "h", 0, 6)
    su = 0.5 + 0.25 * _clamp(case, "su", 0, 4)
    sv = 0.5 + 0.2 * _clamp(case, "sv", 0, 4)
    sd = 0.5 + 0.3 * _clamp(case, "sd", 0, 4)
    intensity = 1.0 + _clamp(case, "power", 0, 15)
    rgb = (intensity, 0.7 * intensity, 0.4 * intensity)
    c = math.cos(math.radians(angle / 2.0))
    width = height = 24
    cam_h = h + 1.0
    cap = cam_h * math.tan(math.radians(60.0))
    if angle >= 179.0:
        half = cam_h * math.tan(math.radians(40.0))
        fits = False
    else:
        reach = max(su, sv) * (h / sd) * math.tan(math.radians(angle / 2.0))
        fits = 1.4 * reach < cap
        half = min(1.4 * reach, cap)
    fov = 2.0 * math.degrees(math.atan(half / cam_h))
    head = (
        f"camera 0 0 {_fmt(cam_h)} 0 0 0 0 1 0 {_fmt(fov)}\n"
        "world 0 0 0\n"
        "mat floor 0.7 0.7 0.7\n"
        "tri floor -100 -100 0 100 -100 0 0 100 0\n"
    )
    pos = _vec((0.0, 0.0, h))
    spot = (
        f"spot {pos} {_vec((su, 0, 0))} {_vec((0, sv, 0))} {_vec((0, 0, -sd))} "
        f"{_fmt(angle)} {_fmt(blend)} {_vec(rgb)}\n"
    )
    point = f"point {pos} {_vec(rgb)}\n"
    seed = _clamp(case, "seed", 0, 2147483647)
    spot_img = render(head + spot, width, height, 4, 1, seed)
    point_img = render(head + point, width, height, 4, 1, seed)
    _expect_size(spot_img, width, height, "spot frame")
    _expect_size(point_img, width, height, "point frame")

    def qz(x, y):
        a, b, z = x / su, y / sv, h / sd
        return z / math.sqrt(a * a + b * b + z * z)

    def mask(q):
        if blend == 0.0:
            return 1.0 if q > c else 0.0
        return _smoothstep((q - c) / ((1.0 - c) * blend))

    pad = 1e-4 * half
    inside = outside = 0
    label = f"spot {angle:g} deg blend {blend:g} axes ({su:g},{sv:g},{sd:g}) h={h:g}"
    for index, (s_px, p_px) in enumerate(zip(spot_img, point_img)):
        col, row = index % width, index // width
        x0 = -half + 2 * half * col / width - pad
        x1 = -half + 2 * half * (col + 1) / width + pad
        y0 = -half + 2 * half * row / height - pad
        y1 = -half + 2 * half * (row + 1) / height + pad
        near_x = 0.0 if x0 <= 0.0 <= x1 else min(abs(x0), abs(x1))
        near_y = 0.0 if y0 <= 0.0 <= y1 else min(abs(y0), abs(y1))
        lo = mask(qz(max(abs(x0), abs(x1)), max(abs(y0), abs(y1))))
        hi = mask(qz(near_x, near_y))
        if lo >= 0.5:
            inside += 1
        if hi == 0.0:
            outside += 1
        for ch in range(3):
            if p_px[ch] <= 0.0:
                raise AssertionError(f"control: point light leaves {_pixel_name(index, width)} black {p_px}")
            low = lo * p_px[ch] * (1 - 1e-4)
            high = hi * p_px[ch] * (1 + 1e-4)
            if not low <= s_px[ch] <= high:
                raise AssertionError(
                    f"{label}: {_pixel_name(index, width)} {'RGB'[ch]} spot {s_px[ch]:.6g}, point {p_px[ch]:.6g}, "
                    f"ratio {s_px[ch] / p_px[ch]:.4g} outside cone mask [{lo:.4g}, {hi:.4g}]"
                )
    # Nonvacuity: some pixel must be at least half lit by the mask bounds, and
    # a cone that fits in view must also leave pixels fully dark, so both the
    # lower and the upper bound were exercised.
    if inside == 0:
        raise AssertionError(f"{label}: control: no pixel at least half inside the cone")
    if fits and outside == 0:
        raise AssertionError(f"{label}: control: no pixel fully outside a cone that fits in view")


# ---------------------------------------------------------------------------
# sky-furnace
#
# A Lambertian floor that fills the view under a constant world W reflects
# exactly rho * W through cosine-sampled bounces, and its emission E adds on
# top, with no noise at any depth or seed.


def _gen_furnace(rng, index):
    if index == 0:
        return dict(sky=0, albedo=0, emit=0, depth=0, seed=0)
    if index == 1:
        return dict(sky=63, albedo=8, emit=63, depth=3, seed=1)
    return dict(
        sky=rng.randrange(64),
        albedo=rng.randrange(9),
        emit=rng.randrange(64),
        depth=rng.randrange(4),
        seed=rng.randrange(1000),
    )


def _check_furnace(case, render):
    sky = 0.25 * _clamp(case, "sky", 0, 63)
    world = (sky, 0.5 * sky, 0.125 * sky)
    a = 0.125 * _clamp(case, "albedo", 0, 8)
    rho = (a, 0.75 * a, 0.5 * a)
    e = 0.5 * _clamp(case, "emit", 0, 63)
    emission = (0.2 * e, e, 0.6 * e)
    depth = 1 + _clamp(case, "depth", 0, 3)
    suffix = f" emission {_vec(emission)}" if e > 0 else ""
    scene = (
        "camera 0 0 2 0 0 0 0 1 0 50\n"
        f"world {_vec(world)}\n"
        f"mat floor {_vec(rho)}{suffix}\n"
        "tri floor -100 -100 0 100 -100 0 0 100 0\n"
    )
    width, height = 6, 5
    image = render(scene, width, height, 2, depth, _clamp(case, "seed", 0, 2147483647))
    _expect_size(image, width, height, "furnace floor")
    expected = tuple(r * w + em for r, w, em in zip(rho, world, emission))
    _compare(
        image,
        [expected] * len(image),
        width,
        1e-5,
        0.0,
        f"floor rho={rho[0]:g} under world {world[0]:g} with emission {emission[1]:g}, rho*W+E",
    )


# ---------------------------------------------------------------------------

PROPERTIES = {
    "radiance-scaling": (_gen_scaling, _check_scaling),
    "light-superposition": (_gen_superposition, _check_superposition),
    "point-inverse-square": (_gen_point, _check_point),
    "emitter-irradiance": (_gen_emitter, _check_emitter),
    "spot-cone": (_gen_spot, _check_spot),
    "sky-furnace": (_gen_furnace, _check_furnace),
}
