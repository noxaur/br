"""Generated shader graphs, independent radiance controls and invalid public records."""
import math
import operator
import random
import struct


CAMERA = "camera 0 0 2 0 0 0 0 1 0 53.13010235\n"
SUN = "sun 0 0 1 0 3.14159265 3.14159265 3.14159265\n"
PLANE = "tri paint -4 -4 0 4 -4 0 4 4 0\ntri paint -4 -4 0 4 4 0 -4 4 0\n"
RGB = "mat paint .1 .2 .3"
PRINCIPLED = RGB + " principled .1 .9 multiscatter\n"


def equal_length_zip(*channels):
    """Keep strict length checks on workers running Python 3.9."""
    lengths = tuple(map(len, channels))
    if len(set(lengths)) != 1:
        raise ValueError(f"mismatched channel lengths: {lengths}")
    return zip(*channels)


def color(values):
    return " ".join(map(str, values))


def generate(rng, index):
    return dict(seed=rng.randrange(1 << 20), steps=(1, 18)[index] if index < 2 else rng.randrange(19))


def composition(case, render):
    """A seeded DAG, its algebraic rewrite, and its constant Lambertian solution."""
    rng = random.Random(case["seed"])
    initial = tuple(rng.randrange(1, 8) / 8 for _ in range(3))
    common = ["valueZero value 0", "unit value 1", "weight value .25",
              "rest value .75", "a0 color " + color(initial)]
    direct, expanded = common.copy(), common.copy()
    # Each stage reuses an arbitrary earlier color as the second branch.
    # Blend into the earlier branch before the final clamp.
    colors = [initial]
    operations = dict(add=operator.add, sub=operator.sub, mul=operator.mul, min=min, max=max,
                      div=lambda a, b: a / b if b else 0)
    for i in range(case["steps"] + 1):
        op = rng.choice(list(operations))
        j = rng.randrange(i + 1)
        operand = rng.choice([0, .25, .5, .75, 1])
        # Avoid division by a nearly cancelled expression. Zero and nonzero
        # scalar divisors both occur and have stable closed-form answers.
        reverse = op != "div" and rng.randrange(2)
        a, b = (f"s{i}", f"a{i}") if reverse else (f"a{i}", f"s{i}")
        prefix = [f"s{i} value {operand}", f"b{i} {op} {a} {b}"]
        direct.extend(prefix + [f"a{i+1} mix weight a{j} b{i}"])
        expanded.extend(prefix + [f"a{i+1} mix rest b{i} a{j}"])
        f = operations[op]
        values = [f(operand, v) if reverse else f(v, operand) for v in colors[-1]]
        colors.append(tuple(.75 * v + .25 * w for v, w in zip(colors[j], values)))
    last = f"a{len(colors)-1}"
    direct.append(f"out clamp {last} valueZero unit")
    expanded.extend([f"low max {last} valueZero", "out min unit low"])
    for nodes in (direct, expanded):
        scene = CAMERA + SUN + RGB + "\n" + "".join(f"node paint {n}\n" for n in nodes)
        pixels = render(scene + "bind paint base_color out\n" + PLANE, depth=1)
        for i, got in enumerate(pixels):
            want = min(1, max(0, colors[-1][i % 3]))
            assert abs(got - want) < 2e-5, (i, got, want)


def position(case, render):
    """A square image spans 2 world units. Each pixel is a known interval even with jitter."""
    height = (.125, .375, .625, .875)[case["seed"] % 4]
    x = (case["seed"] % 9 - 4) / 16
    camera = f"camera {x} 0 {2+height} {x} 0 {height} 0 1 0 53.13010235\n"
    plane = PLANE.replace(" 0", f" {height}")
    graph = """node paint p position
node paint x x p
node paint y y p
node paint z z p
node paint half value .5
node paint scale value .25
node paint h mul scale x
node paint v mul y scale
node paint red add half h
node paint green sub half v
node paint rgb combine red green z
bind paint base_color rgb
"""
    pixels = render(camera + SUN + RGB + "\n" + graph + plane, width=8, height=8, seed=case["seed"])
    for i, got in enumerate(pixels):
        row, col = divmod(i // 3, 8)
        center = (.25 + x/4 + (col+.5)/16, .25 + (row+.5)/16, height)[i % 3]
        limit = (0 if i % 3 == 2 else 1/32) + 2e-5
        assert abs(got - center) <= limit, (row, col, i % 3, got, center, limit)

    # Reflect the X axis about the camera, then map the descending range
    # [0.5,-0.5] onto a three-stop ramp. Each stop is a pixel boundary.
    ramp = f"""node paint p position
node paint origin color {x} 0 0
node paint scale color -1 2 0
node paint relative sub p origin
node paint local mul relative scale
node paint x x local
node paint start value .5
node paint span value -1
node paint d sub x start
node paint u div d span
node paint zero value 0
node paint one value 1
node paint left div u start
node paint f clamp left zero one
node paint right sub left one
node paint g clamp right zero one
node paint red color 1 0 0
node paint green color 0 1 0
node paint blue color 0 0 1
node paint a mix f red green
node paint rgb mix g a blue
bind paint emission_color rgb
"""
    pixels = render(camera + RGB + "\n" + ramp + plane, width=8, height=8, seed=case["seed"])
    for i, got in enumerate(pixels):
        col = i // 3 % 8
        def sample(edge):
            u = (edge - 4) / 2
            return min(1, max(0, (-u, 1-abs(u), u)[i % 3]))
        lo, hi = sorted((sample(col), sample(col + 1)))
        assert lo - 2e-5 <= got <= hi + 2e-5, (col, i % 3, got, lo, hi)


def bindings(case, render):
    """Split a plane across two materials with identical local names and different outputs."""
    rng = random.Random(case["seed"])
    mapped, plain = [], []
    for name, factor in (("paint", 1.25), ("other", -.25)):
        base = tuple(rng.randrange(1, 6) / 8 for _ in range(3))
        metallic = rng.randrange(1, 8) / 8
        roughness = .5 + factor * .25
        mapped.append(PRINCIPLED.replace("paint", name) + f"""node {name} rgb color {color(base)}
node {name} m value {metallic}
node {name} f value {factor}
node {name} lo value .5
node {name} hi value .75
node {name} r mix f lo hi
node {name} tint mul rgb m
bind {name} base_color tint
bind {name} metallic m
bind {name} roughness r
""")
        tint = color(v * metallic for v in base)
        plain.append(f"mat {name} {tint} principled {metallic} {roughness} multiscatter\n")
    scene = PLANE.replace("paint", "other", 1)
    for light in (SUN, "world .8 .6 .4\n"):
        got, want = (render(CAMERA + light + "".join(mats) + scene, seed=case["seed"], spp=8)
                     for mats in (mapped, plain))
        assert max(want) > .01
        assert max(abs(a-b) for a, b in zip(got, want)) < 2e-5, (light, got[:3], want[:3])


def image_case(rng, index):
    return dict(seed=rng.randrange(1 << 20), extend=index % 2, missing=int(index in (6, 15)))


def images(case, render):
    """Swap and scale UVs before sampling. Compare to transformed per-vertex mappings."""
    rng = random.Random(case["seed"])
    scale = rng.choice((.5, 1, 2))
    corners = [(-1.5, -1.5), (2.5, -1.5), (2.5, 2.5), (-1.5, 2.5)]
    for mode, encoding in (("closest", "linear"), ("linear", "srgb")):
        filt = mode + ("_extend" if case["extend"] else "")
        rows = "".join("row " + "".join(struct.pack(">f", rng.randrange(4, 16) / 16).hex()
                                        for _ in range(9)) + "\n" for _ in range(2))
        scene = CAMERA + SUN + f"tex t 3 2 {encoding}\n" + rows + "mat paint 1 1 1"
        shared = encoding == "linear"
        scene += " principled .1 .9 multiscatter\n" if shared else "\n"
        graph = scene + f"""node paint coords uv
node paint u x coords
node paint v y coords
node paint w z coords
node paint swapped combine v u w
node paint scale color {scale} 2 1
node paint p mul swapped scale
node paint sample image t {filt} p
bind paint base_color sample
"""
        if shared:
            graph += """node paint r x sample
node paint m y sample
bind paint metallic m
bind paint roughness r
"""
        for tri, ids in zip(PLANE.splitlines(), ((0, 1, 2), (0, 2, 3))):
            uv = [(0, 0) if case["missing"] else corners[i] for i in ids]
            graph += tri + ("" if case["missing"] else " graph_uv " + color(x for p in uv for x in p)) + "\n"
            baked = color(x for u, v in uv for x in (scale * v, 2 * u))
            scene += tri + f" uv t {filt} {baked}" + (f" mr t {filt} {baked}" if shared else "") + "\n"
        got, want = (render(s, seed=case["seed"], depth=1) for s in (graph, scene))
        assert max(want) > .01
        for i, (a, b) in enumerate(zip(got, want)):
            assert abs(a-b) < 3e-5 * max(1, b), (filt, i, a, b)


def image_edges(case, render):
    """A one-texel image at the corner keeps half a linear or cubic kernel on each axis."""
    rng = random.Random(case["seed"])
    rgb = [rng.randrange(1, 16)/16 for _ in range(3)]
    row = struct.pack(">3f", *rgb).hex()
    head = CAMERA + RGB + f" emission 1 1 1\ntex t 1 1 linear\nrow {row}\n"
    for mode, u, coverage in (("linear_clip", 0, .25), ("cubic_clip", 0, (23/48)**2),
                              ("closest_clip", -.25, 0), ("cubic_mirror", -2.25, 1),
                              ("cubic_extend", 3.5, 1), ("cubic_repeat", -.75, 1)):
        graph = f"""node paint p color {u} {u} 0
node paint c image t {mode} p
node paint hsv rgb_to_hsv 0 c
node paint out hsv_to_rgb 0 hsv
bind paint emission_color out
"""
        pixels = render(head + graph + PLANE, seed=case["seed"], depth=1)
        for i, got in enumerate(pixels):
            assert abs(got - rgb[i%3]*coverage) < 2e-5, (mode, i, got, rgb, coverage)

    # Beyond the edge, all four horizontal taps extend the red texel.
    # Clamping the sample center first would leak green into the result.
    row = struct.pack(">6f", 1, 0, 0, 0, 1, 0).hex()
    scene = CAMERA + RGB + f""" emission 1 1 1
tex t 2 1 linear
row {row}
node paint p color -1 .5 0
node paint c image t cubic_extend p
bind paint emission_color c
"""
    for i, got in enumerate(render(scene + PLANE, seed=case["seed"], depth=1)):
        assert abs(got - (1, 0, 0)[i%3]) < 2e-5, (i, got)

    # Combine Color treats out-of-range hues as sector five. Decode the
    # resulting sRGB after the conversion to exercise both branches.
    graph = """node paint hsv color 1.5 1 .5
node paint encoded hsv_to_rgb 0 hsv
node paint out srgb_to_linear 0 encoded
bind paint emission_color out
"""
    half = ((.5 + .055)/1.055)**2.4
    for i, got in enumerate(render(head + graph + PLANE, seed=case["seed"], depth=1)):
        assert abs(got - (half, 0, half)[i%3]) < 2e-5, (i, got)


def invalid_image(rng, index):
    head = CAMERA + RGB + "\ntex t 1 1 linear\nrow 3f0000003f0000003f000000\nnode paint p uv\n"
    sample = "node paint c image t linear p"
    coords = "graph_uv " + color(rng.random() for _ in range(6))
    mutations = (
        ("node paint c image missing linear p", coords),
        ("node paint c image t cubic p", coords),
        (sample, coords + " " + coords),
        ("node paint c image t linear", coords),
        (sample + " extra", coords),
        ("node paint f value .5\nnode paint c image t linear f", coords),
        ("node paint c image t linear missing", coords),
        ("node paint q uv extra\n" + sample, coords),
        (sample, coords.rsplit(" ", 1)[0]),
        (sample, coords.rsplit(" ", 1)[0] + " nan"),
    )
    node, coords = mutations[index % len(mutations)]
    scene = head + node + "\nbind paint base_color c\n" + PLANE.splitlines()[0] + " " + coords + "\n"
    return scene.encode(), True


def invalid(rng, index):
    """Mutate a well-typed graph. The original base binding keeps every edit observable."""
    head = CAMERA + PRINCIPLED + f"node paint c color .25 .5 .75\nnode paint f value {rng.random()}\n"
    bind = "bind paint base_color c\n"
    mutations = (
        "node paint f add f f", "node paint a mul f missing", "bind paint metallic c",
        "bind paint base_color c", "bind paint unknown f", "node paint a add c",
        "node paint a x f", "node paint a mix c c c", "node paint a combine f f c",
        "node paint a value nan", "node paint a clamp c c c", "node paint a unknown f",
        "node paint a position extra", "node paint a mul a f", "node paint a mix f c f",
        "node paint a mul later f\nnode paint later value .5",
        "mat other .1 .2 .3\nnode other a x c\nbind other base_color a",
        "\n".join(f"node paint extra{i} value 1" for i in range(63)),
        "bind paint roughness f\nbind paint roughness f",
    )
    edit = index % (len(mutations) + 4)
    if edit < len(mutations):
        bind += mutations[edit] + "\n"
    elif edit == len(mutations):
        bind = ""
    elif edit == len(mutations) + 1:
        bind = "bind paint base_color f\n"
    else:
        head += "tex image 1 1 linear\nrow 3f0000003f0000003f000000\n"
        field = "uv" if edit == len(mutations) + 2 else "mr"
        if field == "mr":
            bind += "bind paint metallic f\n"
        bind += PLANE.splitlines()[0] + f" {field} image closest 0 0 0 0 0 0\n"
    return (head + bind + PLANE).encode(), True


def emission(case, render):
    """Check unclipped radiance, shared surface inputs, and independent lighting controls."""
    seed = case["seed"]
    power = 2 + seed % 11
    color_node = "node paint c color .25 2 .5\n"
    graph = color_node + f"""node paint s value {power}
bind paint base_color c
bind paint emission_color c
bind paint emission_strength s
"""
    constant = f"mat paint .25 1 .5 emission {power/4} {2*power} {power/2}\n"
    for material in (RGB + "\n" + graph, constant):
        pixels = render(CAMERA + SUN + material + PLANE, depth=1, seed=seed)
        for i, got in enumerate(pixels):
            want = (.25 + power/4, 1 + 2*power, .5 + power/2)[i % 3]
            assert abs(got - want) < 5e-5, (i, got, want)

    # The camera sees [-1,1] in x. Pixel bounds hold for every jittered sample.
    field = CAMERA + RGB + " emission .25 2 .5\n" + f"""node paint p position
node paint x x p
node paint s value {power}
node paint k add s x
bind paint emission_strength k
"""
    for i, got in enumerate(render(field + PLANE, width=8, height=8, depth=1, seed=seed)):
        x = (i // 3 % 8 + .5)/4 - 1
        k = got / (.25, 2, .5)[i % 3]
        assert abs(k - (power + x)) <= .1251, (i, k, power + x)

    # Off-camera light, uniform UVs sampling the second texel. Use the same
    # sampling sequence for the constant light and both graph strengths.
    receiver = CAMERA + "mat floor .8 .8 .8\n" + PLANE.replace("paint", "floor")
    lamp = "tri paint 1 -1 1 3 -1 1 1 1 1"
    scene = receiver + """tex t 2 1 linear
row 0000000000000000000000003e8000003f8000003f000000
mat paint 0 0 0
node paint p uv
node paint c image t closest p
bind paint emission_color c
"""
    def light(k):
        return render(scene + f"node paint k value {k}\nbind paint emission_strength k\n"
                      + lamp + " graph_uv .75 .5 .75 .5 .75 .5\n", spp=8, depth=1, seed=seed)

    ref = render(receiver + "mat paint 0 0 0 emission .25 1 .5\n" + lamp + "\n", spp=8, depth=1, seed=seed)
    assert min(ref) > 0
    for i, (a, b, c) in enumerate(equal_length_zip(ref, light(1), light(power))):
        assert abs(a-b) < 2e-5 and abs(c-power*a) < 3e-5, (i, a, b, c)

    # At every sampled point on the lamp x is in [1,3] and z is exactly
    # one. Its color (x, 4-x, z) conserves red + green at four times blue.
    gradient = receiver + """mat paint 0 0 0
node paint p position
node paint x x p
node paint z z p
node paint four value 4
node paint y sub four x
node paint c combine x y z
bind paint emission_color c
"""
    lit = render(gradient + lamp + "\n", spp=8, depth=1, seed=seed)
    ratios = []
    for r, g, b in equal_length_zip(lit[::3], lit[1::3], lit[2::3]):
        assert b > 0 and b <= r <= 3*b and abs(r + g - 4*b) < 2e-5, (r, g, b)
        ratios.append(r/b)
    assert max(ratios) - min(ratios) > .05, ratios

    # A panel behind the camera illuminates only the scattering slab.
    fog = CAMERA + "medium -3 -3 0 3 3 1 .5 .5 .5 0 0 0 0 0\n"
    panel = "tri paint -2 -2 3 2 -2 3 0 2 3\n"
    samples = dict(spp=8, depth=1, seed=seed)
    expected = render(fog + constant + panel, **samples)
    assert max(expected) > 0
    for flag in ("", " novolume"):
        material = "mat paint 0 0 0 emission 0 0 0" + flag + "\n"
        got = render(fog + material + graph + panel, **samples)
        for a, b in equal_length_zip(got, expected):
            assert abs(a - (0 if flag else b)) < 3e-5, (flag, a, b)


def invalid_emission(rng, index):
    head = CAMERA + PRINCIPLED + f"node paint c color 1 .5 .25\nnode paint s value {rng.random()}\n"
    bind = ("bind paint emission_color s", "bind paint emission_strength c",
            "bind paint emission_strength s\nbind paint emission_strength s",
            "bind paint emission_color c\nbind paint emission_color c",
            "bind paint emission_color c", "bind paint emission_strength s")
    i = index % len(bind)
    if i == 4:
        head = head.replace("multiscatter", "multiscatter emission 1 1 1 blue 0 1 0 1 1")
    elif i == 5:
        head = head.replace("multiscatter", "multiscatter coat 1 .2 1.5 1 1 1")
    return (head + bind[i] + "\n" + PLANE).encode(), True


def noise(case, render):
    """Compare transformed coordinates with a baked noise_ramp, then blend adjacent octaves."""
    rng = random.Random(case["seed"])
    scale = rng.choice((-.5, .25, 1, 2))
    offset = rng.randrange(1, 8) / 8
    detail = rng.randrange(4)
    rough = rng.randrange(1, 8) / 8
    prefix = CAMERA + SUN + RGB + "\n"
    common = prefix + f"""node paint p position
node paint shift color 0 0 {offset}
node paint q add p shift
node paint s value {scale}
node paint r value {rough}
node paint d value {detail + .5}
node paint zero value 0
"""
    graph = common + """node paint f noise q s d r zero
node paint a color .125 .75 .5
node paint b color 1 .25 .875
node paint rgb mix f a b
bind paint base_color rgb
""" + PLANE
    legacy = prefix
    for tri in PLANE.splitlines():
        points = [scale * (float(x) + (offset if i % 3 == 2 else 0))
                  for i, x in enumerate(tri.split()[2:])]
        legacy += f"{tri} noise_ramp {detail + .5} {rough} 0 .125 .75 .5 1 1 .25 .875 {color(points)}\n"
    got, want = (render(s, seed=case["seed"], depth=1) for s in (graph, legacy))
    assert max(want[::3]) - min(want[::3]) > .02
    for a, b in equal_length_zip(got, want):
        assert abs(a-b) < 3e-5, (a, b)

    # A projected coordinate drives distortion. The three channels should
    # agree on fractional detail even when noise is evaluated at every hit.
    channels = common + f"""node paint low value {detail}
node paint high value {detail + 1}
node paint x x q
node paint a noise q s low r x
node paint b noise q s d r x
node paint c noise q s high r x
node paint rgb combine a b c
bind paint emission_color rgb
""" + PLANE
    values = render(channels, seed=case["seed"], depth=1)
    assert max(values) - min(values) > .02
    for a, b, c in equal_length_zip(values[::3], values[1::3], values[2::3]):
        assert abs((a+c)/2 - b) < 2e-5, (a, b, c)

    # Blender 5.3 Cycles, 32-bit EXR. Three constant Fac outputs through
    # Combine XYZ into Emission give a GPU control even without Blender.
    probe = CAMERA + RGB + """
node paint p color .125 -.625 .375
node paint s value -1.5
node paint d value 2.375
node paint r value .625
node paint zero value 0
node paint pos value .75
node paint neg value -1.25
node paint a noise p s d r zero
node paint b noise p s d r pos
node paint c noise p s d r neg
node paint rgb combine a b c
bind paint emission_color rgb
"""
    for i, v in enumerate(render(probe + PLANE, seed=case["seed"], depth=1)):
        expected = (.39303827, .38954058, .40272671)[i % 3]
        assert abs(v - expected) < 3e-5, (i, v, expected)


def shader_math(case, render):
    """Signed arithmetic is visible through a positive bias on an emissive plane."""
    rng = random.Random(case["seed"])
    a = tuple(rng.randint(-64, 64) / 16 for _ in range(3))
    b = (rng.randint(1, 8) / 4, 0, -rng.randint(1, 8) / 4)

    def check(nodes, want):
        scene = CAMERA + RGB + "\n" + "".join(
            f"node paint {n}\n" for n in nodes + ["bias value 10", "result add bias out"])
        pixels = render(scene + "bind paint emission_color result\n" + PLANE,
                        width=2, height=2, spp=1, depth=1, seed=case["seed"])
        for i, got in enumerate(pixels):
            assert abs(got - (10 + want[i % 3])) < 2e-5, (nodes, i, got, want)

    # Exercise radians, scalar and vector composition and negative fractional parts.
    x, y, z = a
    check(["p color " + color(a), "s sin p", "c cos p", "x x s", "y y c",
           "z z p", "q fract z", "r sqrt q", "out combine x y r"],
          (math.sin(x), math.cos(y), math.sqrt(z % 1)))
    check(["p color " + color(a), "l floor p", "h ceil p", "weight value .25", "out mix weight l h"],
          [.75 * math.floor(v) + .25 * math.ceil(v) for v in a])
    # Recompose random chains with scalar broadcasts between trigonometric layers.
    nodes = ["p0 color " + color(a)]
    want = a
    for i in range(case["steps"] + 1):
        op, fn = rng.choice((("sin", math.sin), ("cos", math.cos)))
        phase = rng.randint(-12, 12) / 8
        nodes.extend([f"q{i} value {phase}", f"t{i} add p{i} q{i}", f"p{i+1} {op} t{i}"])
        want = tuple(fn(x + phase) for x in want)
    check(nodes + [f"out sin p{case['steps'] + 1}"], [math.sin(v) for v in want])
    check(["p color -1 0 4", "out sqrt p"], (0, 0, 2))
    for op, fn in (("mod", math.fmod), ("floor_mod", operator.mod)):
        check(["p color " + color(a), "d color " + color(b), f"out {op} p d"],
              [fn(v, w) if w else 0 for v, w in zip(a, b)])
    check(["p value -2", "e color 3 .5 -3", "out pow p e"], (-8, 0, -.125))
    check(["p color 0 0 -2", "e color -1 0 1.9999999", "out pow p e"], (0, 1, 0))
    # A non-finite intermediate must not contaminate the following addition.
    check(["p color 1e20 2 3", "e value 2", "out pow p e"], (0, 4, 9))


def invalid_math(rng, index):
    unary = rng.choice(("sin", "cos", "sqrt", "floor", "ceil", "fract"))
    binary = rng.choice(("pow", "mod", "floor_mod"))
    errors = (f"{unary} f f", f"{binary} f", f"{unary} missing", f"{binary} f a",
              f"{binary} f f f", f"{unary}", f"{binary} missing f")
    head = CAMERA + PRINCIPLED + f"node paint f value {rng.random()}\n"
    bad = f"node paint a {errors[index % len(errors)]}\n"
    return (head + bad + "bind paint roughness a\n" + PLANE).encode(), True


def invalid_noise(rng, index):
    head = CAMERA + PRINCIPLED + f"node paint p position\nnode paint f value {rng.random()}\n"
    args = ("f f f f f", "p f missing f f", "p f f f", "p f f f f extra",
            "p p f f f", "p f p f f", "p f f p f", "p f f f p", "p f f f n")
    bad = "node paint n noise " + args[index % len(args)]
    return (head + bad + "\nbind paint roughness n\n" + PLANE).encode(), True


def diffuse_sum(case, render):
    """An Add Shader can exceed unit reflectance. Base color still saturates."""
    rng = random.Random(case["seed"])
    a = (rng.randrange(9, 16)/16, -.5, .125)
    b = (.875, .25, rng.randrange(1, 6)/8)
    e = (.25, 2, .125)
    f = rng.randrange(1, 6)/8
    scene = CAMERA + SUN + RGB + f"""
node paint a color {color(a)}
node paint b color {color(b)}
node paint e color {color(e)}
node paint f value {f}
node paint sum add a b
node paint mix mix f sum b
bind paint emission_color e
"""
    for target in ("base_color", "diffuse_weight"):
        pixels = render(scene + f"bind paint {target} mix\n" + PLANE, depth=1)
        for i, got in enumerate(pixels):
            j = i % 3
            value = max(0, (1-f)*a[j] + b[j])
            want = e[j] + (min(value, 1) if target == "base_color" else value)
            assert abs(got - want) < 3e-5, (target, i, got, want)


    # The diffuse contribution of a layered dielectric may exceed one,
    # even though a standalone Diffuse BSDF saturates its Color socket.
    for op, red in (("diffuse", 1.), ("diffuse_weight", 1.75)):
        head = CAMERA + SUN + RGB + "\nnode paint c color 1.75 .25 .5\n"
        surface = f"node paint d closure_{op} c\nbind paint surface d\n"
        for i, got in enumerate(render(head + surface + PLANE, depth=1, seed=case["seed"])):
            assert abs(got - (red, .25, .5)[i%3]) < 3e-5, (op, i, got)


def invalid_diffuse_sum(rng, index):
    """Mutate the binding, material model, and mapping on a Lambertian sum."""
    bind = "bind paint diffuse_weight c\n"
    base = "bind paint base_color c\n"
    variants = (bind + base, base + bind, bind + bind, "bind paint diffuse_weight s\n",
                "bind paint diffuse_weight missing\n", bind, bind, bind)
    i = index % len(variants)
    material = {5: PRINCIPLED, 6: RGB + " glass 1.5\n"}.get(i, RGB + "\n")
    head = CAMERA + material + f"node paint c color 1.75 .5 1\nnode paint s value {rng.random()}\n"
    if i == 7:
        head += "tex image 1 1 linear\nrow 3f0000003f0000003f000000\n"
        plane = PLANE.splitlines()[0] + " uv image closest 0 0 0 0 0 0\n"
    else:
        plane = PLANE
    return (head + variants[i] + plane).encode(), True


def patterns(case, render):
    """Compare a varying blend to Cycles 5.3 samples from shader_patterns.py, seed 28171."""
    rng = random.Random(case["seed"])
    x = rng.randrange(1, 16)/16
    y = rng.randrange(-8, 8) + .375
    # Tiles 16, 28 and 38, evaluated at the exact binary32 inputs.
    brick = (.640663981, .113308407, .422217131)
    magic = (.725088954, .819641173, .577696264)
    white = (.702415347, .405213922, .964084268)
    graph = f"""node paint origin color {x} {y} 0
node paint one value 1
node paint f gradient 2 origin
node paint parity checker 0 origin one
node paint p color .6875 1.125 -.5
node paint scale value 1.61
node paint size value .075
node paint smooth value .9
node paint bias value -.125
node paint width value .5
node paint height value .25
node paint shift value .33
node paint squash value .7
node paint wall brick 770 p scale size smooth bias width height shift squash
node paint amount x wall
node paint mortar y wall
node paint red color .75 .1 .45
node paint blue color .125 .625 .9
node paint black color 0 0 0
node paint tint mix amount red blue
node paint brick mix mortar tint black
node paint q color .375 .75 .0625
node paint five value 5
node paint d value .75
node paint swirl magic 4 q five d
node paint r color -.4375 -.3125 1.125
node paint w value -1.25
node paint fleck white_noise 4 r w
node paint pattern mix parity swirl fleck
node paint composite mix f brick pattern
node paint exponent value 2
node paint out gamma 0 composite exponent
bind paint emission_color out
"""
    pixels = render(CAMERA + RGB + "\n" + graph + PLANE, depth=1)
    blend = x*x*(3-2*x)
    other = white if math.floor(y) % 2 else magic
    for i, got in enumerate(pixels):
        j = i % 3
        want = ((1-blend)*brick[j] + blend*other[j])**2
        assert abs(got - want) < 2e-5, (i, got, want)


def blackbody(case, render):
    """Two synthetic Kelvin charts, sampled by tools/blender/blackbody.py in Cycles 5.3."""
    warm = (
        (5.4138594, 0, 0),
        (4.9839606, 0, 0),
        (4.6013613, 0.039041936, 0),
        (4.2638068, 0.13944173, 0),
        (3.9655328, 0.22789735, 0),
        (3.7026834, 0.30553764, 0),
        (3.470433, 0.37380391, 0),
        (3.2643068, 0.43404639, 0),
        (3.0809529, 0.48727179, 0),
        (2.9176707, 0.5342927, 0),
        (2.7711153, 0.57614315, 0),
        (2.6386447, 0.61363971, 0),
        (2.5200953, 0.646851, 0.020412838),
        (2.4118106, 0.6767751, 0.042404626),
        (2.3136349, 0.70361406, 0.065420434),
        (2.2242496, 0.72777039, 0.089342028),
    )
    full = (
        (5.4132943, 0, 0),
        (4.6013613, 0.039041936, 0),
        (2.5200953, 0.646851, 0.020412838),
        (1.7708409, 0.84428489, 0.27222282),
        (1.4141164, 0.92364192, 0.53367418),
        (1.2131112, 0.96078157, 0.76221412),
        (1.088691, 0.9783287, 0.95305103),
        (1.0056143, 0.98725665, 1.1089851),
        (0.94734532, 0.99160117, 1.237143),
        (0.90410477, 0.99395841, 1.3429724),
        (0.87138408, 0.99492455, 1.4305092),
        (0.84631431, 0.99487895, 1.5037892),
        (0.82629549, 0.99450803, 1.5663077),
        (0.82629549, 0.99450803, 1.5663077),
        (0.82629549, 0.99450803, 1.5663077),
        (0.82629549, 0.99450803, 1.5663077),
    )
    for start, step, colors in ((800, 100, warm), (0, 1000, full)):
        # Project a two-unit square onto sixteen equal-width strips. Mirror
        # the strips and vary the emission strength independently of Kelvin.
        flip = case["seed"] % 2
        strength = (1 + case["seed"] % 8) / 4
        graph = f"""node paint p position
node paint x x p
node paint scale value {-8 if flip else 8}
node paint half value 8
node paint u mul x scale
node paint shifted add u half
node paint col floor shifted
node paint stride value {step}
node paint start value {start}
node paint dt mul col stride
node paint temp add start dt
node paint glow blackbody 0 temp
node paint strength value {strength}
bind paint emission_color glow
bind paint emission_strength strength
"""
        pixels = render(CAMERA + RGB + "\n" + graph + PLANE, width=16, height=16,
                        spp=1, depth=1, seed=case["seed"])
        for i, got in enumerate(pixels):
            col = i // 3 % 16
            k = 15 - col if flip else col
            want = colors[k][i % 3] * strength
            assert abs(got - want) < 1e-5, (start + k * step, i, got, want)


def invalid_pattern(rng, index):
    bad = ("gradient 7 p", "checker 0 s p", "white_noise 0 p s", "magic 11 p s s",
           "brick 65536 p s s s s s s s s", "brick 1 p s s s s s s s s s",
           "gamma 0 p p", "rotate 0 p p p missing", "gradient 4 s",
           "blackbody 0 p", "blackbody 1 s", "blackbody 0 missing", "blackbody 0")
    scene = CAMERA + RGB + f"\nnode paint p position\nnode paint s value {rng.random()}\n"
    return (scene + "node paint bad " + bad[index % len(bad)] + "\n" + PLANE).encode(), True


PROPERTIES = {"shader-image-edges": (image_case, image_edges),
              "shader-blackbody": (generate, blackbody),
              "shader-patterns": (generate, patterns),
              "shader-diffuse-sum": (generate, diffuse_sum),
              "shader-math": (generate, shader_math),
              "shader-noise": (generate, noise),
              "shader-emission": (generate, emission),
              "shader-composition": (generate, composition), "shader-position": (generate, position),
              "shader-bindings": (generate, bindings), "shader-image": (image_case, images)}
FUZZERS = {"invalid-shader-pattern": invalid_pattern,
           "invalid-shader-diffuse-sum": invalid_diffuse_sum,
           "invalid-shader-math": invalid_math,
           "invalid-shader-noise": invalid_noise,
           "invalid-shader-emission": invalid_emission,
           "invalid-shader": invalid, "invalid-shader-image": invalid_image}
