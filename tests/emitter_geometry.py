"""Modern Curves and point clouds as shaded, shadow-linked emitters.

python3 tests/emitter_geometry.py RENDERER [--seed N] [--blender none] [--exporter PATH] [--artifacts DIR]

An orthographic camera looks straight down at emissive Curves and point cloud objects under a random similarity
transform. Away from silhouettes every pixel has an analytic value, so live Cycles, and the exported scene on the
public CLI, must each match it: Curves Info Intercept, Length, Thickness, Random and Is Strand, Point Info
Position, Radius and Random, point attributes, and Generated coordinates, which are object coordinates on both.

A second scene hides an emitter and a black slab from the camera above a diffuse floor. The emitter's shadow
linking collection excludes the slab, so the floor under it stays lit. Without the link it is black.
Without Blender the CLI shadow-linking and analytic light sampling scenes run.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import tempfile

from cycles_parity import Render
from portal_mirror import ROOT, blender_run, export, fmt

SIZE, SPAN = 64, 8.0       # film pixels and world width of the attribute scenes, whose camera is above (4, 4)
LINK_SIZE, LINK_SPAN = 32, 6.0
PIXEL = SPAN / SIZE
SHAPES = ("THICK", "THICK_LINEAR", "RIBBONS")
STATES = ("linked", "unlinked", "noslab")


def index_random(key):
    """Cycles hash_uint2_to_float(key, 0), the Random of curve or point number key."""
    seed = 0xdeadbeef + 21
    words = [(seed + key) & 0xffffffff, seed, seed]
    for i, shift in enumerate((14, 11, 25, 16, 4, 14, 24)):
        j = (i + 2) % 3
        x = words[j - 1]
        words[j] = ((words[j] ^ x) - ((x << shift) | (x >> (32 - shift)))) & 0xffffffff
    return words[2] / 2**32


def fixture(seed):
    rng = random.Random(seed)

    def transform():
        return dict(scale=rng.uniform(1.2, 1.4), angle=rng.uniform(0, math.radians(25)),
                    shift=[rng.uniform(2.3, 2.9), rng.uniform(.6, 1.6)])

    points = [dict(co=[.7 + 1.6*i + rng.uniform(-.1, .1), .7 + 1.6*j + rng.uniform(-.1, .1), rng.uniform(.5, 1)],
                   radius=rng.uniform(.3, .42), weight=rng.uniform(.2, .9),
                   tint=[rng.uniform(.1, .9) for _ in range(3)]) for i in range(2) for j in range(2)]
    curves = []
    for i in range(3):
        gaps = [rng.uniform(.4, .8) for _ in range(4)]
        total = sum(gaps)
        ys = [.5]
        for gap in gaps:
            ys.append(ys[-1] + gap * 2.4 / total)
        # The last curve tapers. Cycles interpolates its radius with the same spline as its position.
        # Thickness is linear between keys all the same.
        radii = [rng.uniform(.22, .32) for _ in ys] if i == 2 else [rng.uniform(.22, .32)] * len(ys)
        curves.append(dict(x=.6 + .9*i, ys=ys, radii=radii))
    ramp = [[1, .1, .05], [.1, 1, .1], [.05, .3, 1]]
    link = dict(strength=rng.uniform(6, 10), height=rng.uniform(1.5, 1.7), ramp=ramp,
                curves=[[[-.35 + .7*k/3, y, 0] for k in range(4)] for y in (-.25, 0, .25)],
                points=[[x, y, 0] for x in (.3, .7) for y in (-.2, .2)], offset=-.5)
    return dict(size=SIZE, span=SPAN, points=points, point_transform=transform(), curves=curves,
                curve_transform=transform(), shapes=SHAPES, link=link, link_size=LINK_SIZE, link_span=LINK_SPAN,
                states=STATES)


def to_object(t, x, y):
    c, s = math.cos(t["angle"]), math.sin(t["angle"])
    x, y = x - t["shift"][0], y - t["shift"][1]
    return (c*x + s*y) / t["scale"], (c*y - s*x) / t["scale"]


def to_world(t, x, y, z):
    c, s = math.cos(t["angle"]), math.sin(t["angle"])
    k = t["scale"]
    return [k*(c*x - s*y) + t["shift"][0], k*(s*x + c*y) + t["shift"][1], k*z]


def spline(values, i, t):
    a, b, c, d = values[max(i - 1, 0)], values[i], values[i + 1], values[min(i + 2, len(values) - 1)]
    return .5 * (2*b + (c - a)*t + (2*a - 5*b + 4*c - d)*t*t + (3*b - a - 3*c + d)*t**3)


def curve_parameter(ys, y, linear):
    """The segment and parameter where a straight curve through these keys reaches y."""
    i = max(k for k in range(len(ys) - 1) if ys[k] <= y)
    if linear:
        return i, (y - ys[i]) / (ys[i + 1] - ys[i])
    lo, hi = 0., 1.
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if spline(ys, i, mid) < y else (lo, mid)
    return i, (lo + hi) / 2


def point_expectation(g, material):
    t = g["point_transform"]

    def expected(wx, wy):
        x, y = to_object(t, wx, wy)
        distances = [math.hypot(x - p["co"][0], y - p["co"][1]) / p["radius"] for p in g["points"]]
        i = min(range(len(distances)), key=distances.__getitem__)
        p, d = g["points"][i], distances[i]
        margin = 1.6 * PIXEL / (t["scale"] * p["radius"])
        if d > 1 + margin:
            return (0, 0, 0), 1e-6
        if material == "generated":
            if d > .6:
                return None
            return (x, y, p["co"][2] + p["radius"] * math.sqrt(1 - d*d)), .04
        if d > 1 - margin:
            return None
        if material == "center":
            return to_world(t, *p["co"]), 2e-4
        if material == "fields":
            return (index_random(i), p["radius"] * t["scale"], p["weight"]), 2e-4
        return p["tint"], 2e-4
    return expected


def curve_expectation(g, material, shape):
    t = g["curve_transform"]
    linear = shape == "THICK_LINEAR"

    def expected(wx, wy):
        x, y = to_object(t, wx, wy)
        i = min(range(len(g["curves"])), key=lambda k: abs(x - g["curves"][k]["x"]))
        curve = g["curves"][i]
        ys, radii = curve["ys"], curve["radii"]
        margin = 1.6 * PIXEL / t["scale"]
        dx = abs(x - curve["x"])
        if dx > max(radii) + margin or not ys[0] - max(radii) - margin < y < ys[-1] + max(radii) + margin:
            return (0, 0, 0), 1e-6
        if not ys[0] + .3 < y < ys[-1] - .3:
            return None
        k, u = curve_parameter(ys, y, linear)
        chord = radii[k] + (radii[k + 1] - radii[k]) * u
        radius = chord if linear else spline(radii, k, u)
        if dx > radius - margin:
            return None
        if material == "generated":
            if dx > .5 * radius or shape != "THICK":
                return None
            return (x, y, math.sqrt(radius**2 - dx*dx)), .04
        if material == "attribute":
            return (curve["x"]*.3, (k+u)*.2, .25), .02
        if material == "thick":
            return (2 * chord * t["scale"], 1, 0), .02
        length = ys[-1] - ys[0]
        return ((ys[k] - ys[0] + (ys[k + 1] - ys[k]) * u) / length, index_random(i), length * .25), .02
    return expected


def compare(label, pixels, expected, size=SIZE, span=SPAN):
    checked = lit = 0
    for i, pixel in enumerate(pixels):
        x, y = i % size, i // size
        result = expected((x + .5) * span / size, (y + .5) * span / size)
        if result is None:
            continue
        want, tol = result
        checked += 1
        lit += any(want)
        if not all(abs(a - b) <= tol for a, b in zip(pixel, want)):
            raise AssertionError(f"{label}: pixel ({x},{y}) is {fmt(*pixel)}, expected {fmt(*want)} within {tol}")
    if lit < 12:
        raise AssertionError(f"{label}: only {lit} of {checked} checked pixels are on the geometry")


def umbra(pixels):
    """Mean RGB of the floor under the middle of the slab, and of the whole film."""
    inside = [p for i, p in enumerate(pixels)
              if max(abs((i % LINK_SIZE + .5) / LINK_SIZE - .5), abs((i // LINK_SIZE + .5) / LINK_SIZE - .5))
              * LINK_SPAN < .45]
    return [sum(p[c] for p in inside) / len(inside) for c in range(3)], \
        [sum(p[c] for p in pixels) / len(pixels) for c in range(3)]


def close(label, a, b, tol):
    if not all(abs(x - y) <= tol * max(x, y) for x, y in zip(a, b)) or min(a) <= 0:
        raise AssertionError(f"{label}: {fmt(*a)} and {fmt(*b)} differ by more than {tol:.0%}")


def dark(label, rgb):
    if max(rgb) > 1e-6:
        raise AssertionError(f"{label}: the slab shadow is lit, {fmt(*rgb)}")


def frozen_scene(g, state):
    """A strand and a sphere-like fan in one instanced asset above the slab, as the exporter writes them."""
    link = g["link"]
    slab, emitter = ("", "") if state == "unlinked" else (" unblock 1", " blocker 1")
    text = f"camera 0 0 10 0 0 0 0 1 0 40\northographic {LINK_SPAN}\nworld 0 0 0\n"
    text += f"mat floor .8 .8 .8\nmat black 0 0 0\nmat lamp 0 0 0 emission {fmt(link['strength'], 4, 2)}\n"
    text += "tri floor -4 -4 0 4 -4 0 4 4 0\ntri floor -4 -4 0 4 4 0 -4 4 0\n"
    if state != "noslab":
        text += f"object 0{slab} nocamera\n"
        text += "tri black -.6 -.6 .5 .6 -.6 .5 .6 .6 .5\ntri black -.6 -.6 .5 .6 .6 .5 -.6 .6 .5\nobject -1\n"
    text += "asset emitter\nstrand lamp 8 2 -.35 .2 0 .06 .35 .2 0 .06\n"
    text += "tri lamp -.3 -.3 0 .3 -.3 0 0 -.1 0 n 0 0 1 0 0 1 0 0 1\nendasset\n"
    text += f"object 1{emitter} nocamera\ninstance emitter 1 0 0 0 0 1 0 0 0 0 1 {fmt(link['height'])}\nobject -1\n"
    return text


def analytic_lights(render, seed, tmp):
    # Tiny sources illuminate a white floor viewed from below the lights.
    # A sphere on axis integrates to L * (radius / distance)^2. The short
    # strand projects to a trapezoid of area length * (r0 + r1), up to a
    # small perspective correction at these distances.
    base = """camera 0 0 1 0 0 0 0 1 0 .01
world 0 0 0
mat floor 1 1 1
tri floor -4 -4 0 4 -4 0 4 4 0
tri floor -4 -4 0 4 4 0 -4 4 0
mat light 0 0 0 emission 10000 5000 2500
"""
    def check(name, shape, expected, samples, tolerance):
        path = tmp / f"{name}.br"
        path.write_text(base+shape+"\n")
        pixels = render.file(path, 8, 8, samples, 2, seed)
        for channel in range(3):
            got = sum(p[channel] for p in pixels)/len(pixels)
            if not math.isclose(got, expected/(2**channel), abs_tol=tolerance/(2**channel)):
                raise AssertionError(f"{name} channel {channel}: got {got}, expected {expected/(2**channel)}")
        if expected and any(p[0] <= 0 for p in pixels):
            raise AssertionError(f"{name}: missed emitter for an entire pixel")
    sphere = "sphere light 0 0 2 .02"
    check("small-sphere", sphere, 1, 64, .006)
    check("round", "strand light 8 2 0 -.04 2 .02 0 .04 2 .02 round", 8/math.pi, 512, .075)
    check("taper", "strand light 8 2 0 -.04 2 .01 0 .04 2 .03 round", 8/math.pi, 512, .09)
    # Large enough that a BSDF can find it often. This checks both MIS weights.
    check("large-sphere", "sphere light 0 0 2 1", 2500, 1024, 12)
    check("inside-sphere", "sphere light 0 0 0 3", 10000, 1024, 75)
    # The solid angle is smaller than the spacing of doubles near one.
    check("narrow", "strand light 8 2 0 -4e-9 1 1e-9 0 4e-9 1 1e-9 round",
          16e-14/math.pi, 1024, 2e-15)
    # A ray below the elbow hits only its spherical join. Its world-space
    # x exceeds the threshold even though both segment axes end at x=1.
    join = tmp / "join.br"
    join.write_text("""camera 1.195 -.015 3 1.195 -.015 2 0 1 0 .01
world 0 0 0
mat lamp 0 0 0 emission 1 1 1
node lamp p position
node lamp x x p
node lamp edge value 1.19
node lamp offset sub x edge
node lamp mask ceil offset
bind lamp emission_strength mask
strand lamp 8 3 0 0 2 .2 1 0 2 .2 1 1 2 .2 round
""")
    if any(abs(c-1) > 1e-5 for pixel in render.file(join, 8, 8, 4, 2, seed) for c in pixel):
        raise AssertionError("round join did not evaluate emission at the ray hit")
    # Red sphere plus a green triangle of area .002, centered near x=.5.
    # The latter projects with two cosine factors, one on each surface.
    mixed = tmp / "mixed.br"
    mixed.write_text(base.replace("10000 5000 2500", "10000 0 0")+sphere+"\n"
                     "mat green 0 0 0 emission 0 10000 0\n"
                     "tri green .45 -.013333 2 .55 -.013333 2 .5 .026667 2\n")
    pixels = render.file(mixed, 8, 8, 512, 2, seed)
    for c, target in enumerate((1, 80/(math.pi*4.25**2), 0)):
        got = sum(p[c] for p in pixels)/len(pixels)
        if not math.isclose(got, target, abs_tol=.012):
            raise AssertionError(f"mixed emitter channel {c}: {got} vs {target}")
    blocker = "mat dark 0 0 0\ntri dark -1 -1 1.5 1 -1 1.5 0 1 1.5"
    check("blocked", sphere+"\n"+blocker, 0, 64, 1e-6)


def frozen(render, g, seed, tmp):
    means = {}
    for state in STATES:
        path = tmp / f"frozen-{state}.br"
        path.write_text(frozen_scene(g, state))
        means[state] = umbra(render.file(path, LINK_SIZE, LINK_SIZE, 256, 4, seed))
    ribbon = tmp / "linked-ribbon.br"
    ribbon.write_text(frozen_scene(g, "linked").replace(".35 .2 0 .06\n", ".35 .2 0 .06 ribbon\n"))
    rgb, _ = umbra(render.file(ribbon, LINK_SIZE, LINK_SIZE, 256, 4, seed))
    if not all(math.isfinite(c) and c > 0 for c in rgb):
        raise AssertionError(f"linked ribbon: invalid radiance {rgb}")
    dark("hand-written unlinked scene", means["unlinked"][0])
    close("hand-written linked umbra against no slab", means["linked"][0], means["noslab"][0], .05)
    close("hand-written linked film against no slab", means["linked"][1], means["noslab"][1], .03)


BLENDER = r'''
import bpy, json, math, sys
from pathlib import Path
from mathutils import Matrix
g = json.load(open(sys.argv[sys.argv.index("--") + 1]))
tmp = Path(g["tmp"])
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.color_mode = "RGB"
sc.cycles.device = "CPU"
sc.cycles.use_denoising = sc.cycles.use_adaptive_sampling = False
sc.cycles.pixel_filter_type = "BOX"
sc.world = bpy.data.worlds.new("world")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
cam.data.type = "ORTHO"
sc.collection.objects.link(cam)
sc.camera = cam

def view(size, span, center):
    sc.render.resolution_x = sc.render.resolution_y = size
    cam.data.ortho_scale = span
    cam.location = (center, center, 10)

def material(name, build, strength=1):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = strength
    tree.links.new(build(tree.nodes.new, tree.links.new), emit.inputs["Color"])
    tree.links.new(emit.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return mat

def combine(new, link, *sockets):
    node = new("ShaderNodeCombineXYZ")
    for value, socket in zip(sockets, node.inputs):
        if isinstance(value, bpy.types.NodeSocket):
            link(value, socket)
        else:
            socket.default_value = value
    return node.outputs[0]

def attribute(new, name, output):
    node = new("ShaderNodeAttribute")
    node.attribute_name = name
    return node.outputs[output]

def scaled(new, link, socket, factor):
    node = new("ShaderNodeMath")
    node.operation = "MULTIPLY"
    link(socket, node.inputs[0])
    node.inputs[1].default_value = factor
    return node.outputs[0]

def ramp(new, link, socket):
    node = new("ShaderNodeValToRGB")
    stops = node.color_ramp.elements
    stops.new(.5)
    for stop, color in zip(stops, g["link"]["ramp"]):
        stop.color = (*color, 1)
    link(socket, node.inputs["Fac"])
    return node.outputs["Color"]

def separate_x(new, link, socket):
    node = new("ShaderNodeSeparateXYZ")
    link(socket, node.inputs[0])
    return node.outputs["X"]

def matrix(t):
    return (Matrix.Translation((*t["shift"], 0)) @ Matrix.Rotation(t["angle"], 4, "Z") @ Matrix.Scale(t["scale"], 4))

def cloud(name, centers, radii):
    data = bpy.data.pointclouds.new(name)
    data.resize(len(centers))
    data.attributes["position"].data.foreach_set("vector", [c for p in centers for c in p])
    radius = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", radii)
    ob = bpy.data.objects.new(name, data)
    sc.collection.objects.link(ob)
    return ob

def strands(name, curves, radii):
    data = bpy.data.hair_curves.new(name)
    data.add_curves([len(c) for c in curves])
    data.attributes["position"].data.foreach_set("vector", [c for curve in curves for p in curve for c in p])
    radius = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", [r for curve in radii for r in curve])
    ob = bpy.data.objects.new(name, data)
    sc.collection.objects.link(ob)
    return ob

def shoot(name, samples, render=True):
    sc.cycles.samples = samples
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp / (name + ".blend")))
    if not render:
        return
    sc.render.filepath = str(tmp / (name + ".exr"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(sc.render.filepath, check_existing=False)
    px = list(image.pixels)
    bpy.data.images.remove(image)
    (tmp / (name + ".json")).write_text(json.dumps([px[i:i+3] for i in range(0, len(px), 4)]))

def swap(ob, mat):
    ob.data.materials.clear()
    ob.data.materials.append(mat)

view(g["size"], g["span"], g["span"] / 2)
ob = cloud("points", [p["co"] for p in g["points"]], [p["radius"] for p in g["points"]])
ob.matrix_world = matrix(g["point_transform"])
ob.data.attributes.new("weight", "FLOAT", "POINT").data.foreach_set("value", [p["weight"] for p in g["points"]])
ob.data.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set(
    "color", [c for p in g["points"] for c in (*p["tint"], 1)])
info = lambda new: new("ShaderNodePointInfo").outputs
for name, build in (
        ("generated", lambda new, link: new("ShaderNodeTexCoord").outputs["Generated"]),
        ("center", lambda new, link: info(new)["Position"]),
        ("fields", lambda new, link: combine(new, link, info(new)["Random"], info(new)["Radius"],
                                             attribute(new, "weight", "Fac"))),
        ("tint", lambda new, link: attribute(new, "tint", "Color"))):
    swap(ob, material("points-" + name, build))
    shoot("points-" + name, 16)
bpy.data.objects.remove(ob)

ob = strands("curves", [[(c["x"], y, 0) for y in c["ys"]] for c in g["curves"]], [c["radii"] for c in g["curves"]])
ob.matrix_world = matrix(g["curve_transform"])
hair = lambda new: new("ShaderNodeHairInfo").outputs
materials = {
    "fields": material("curves-fields", lambda new, link: combine(
        new, link, hair(new)["Intercept"], hair(new)["Random"], scaled(new, link, hair(new)["Length"], .25))),
    "thick": material("curves-thick", lambda new, link: combine(
        new, link, hair(new)["Thickness"], hair(new)["Is Strand"], 0)),
    "generated": material("curves-generated", lambda new, link: new("ShaderNodeTexCoord").outputs["Generated"])}
for shape in g["shapes"]:
    sc.cycles_curves.shape = shape
    for name, mat in materials.items():
        if shape == "THICK" or name != "generated":
            swap(ob, mat)
            shoot("curves-%s-%s" % (shape, name), 16)
# Combine both attribute domains with key interpolation.
sc.cycles_curves.shape = "THICK"
ob.data.attributes.new("tint", "FLOAT", "CURVE").data.foreach_set("value", [c["x"]*.3 for c in g["curves"]])
ob.data.attributes.new("weight", "FLOAT", "POINT").data.foreach_set(
    "value", [i*.2 for c in g["curves"] for i in range(len(c["ys"]))])
swap(ob, material("curves-attribute", lambda new, link: combine(
    new, link, attribute(new, "tint", "Fac"), attribute(new, "weight", "Fac"), .25)))
shoot("curves-attribute", 16)
bpy.data.objects.remove(ob)

link = g["link"]
view(g["link_size"], g["link_span"], 0)
def quad(name, half, z, color):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (*color, 1)
    mat.node_tree.links.new(bsdf.outputs[0], mat.node_tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    mesh.materials.append(mat)
    ob = bpy.data.objects.new(name, mesh)
    sc.collection.objects.link(ob)
    return ob
quad("floor", 4, 0, (.8, .8, .8))
slab = quad("slab", .6, .5, (0, 0, 0))
slab.visible_camera = False
blockers = bpy.data.collections.new("blockers")
blockers.objects.link(slab)
blockers.collection_objects[0].light_linking.link_state = "EXCLUDE"
for kind in ("curves", "points"):
    if kind == "curves":
        ob = strands("emitter", link["curves"], [[.06] * len(c) for c in link["curves"]])
        ob.location = (0, 0, link["height"])
        swap(ob, material("emitter-curves", lambda new, link_: ramp(new, link_, hair(new)["Intercept"]),
                          link["strength"]))
    else:
        ob = cloud("emitter", link["points"], [.12] * len(link["points"]))
        ob.location = (link["offset"], 0, link["height"])
        swap(ob, material("emitter-points", lambda new, link_: ramp(new, link_, separate_x(
            new, link_, new("ShaderNodeTexCoord").outputs["Generated"])), link["strength"]))
    ob.visible_camera = False
    for state in g["states"]:
        ob.light_linking.blocker_collection = None if state == "unlinked" else blockers
        slab.hide_render = state == "noslab"
        # Cycles finds these emitters only by scattering off the floor, so its linked umbra needs many samples.
        shoot("link-%s-%s" % (kind, state), 16384 if state == "linked" else 1024, state != "noslab")
    bpy.data.objects.remove(ob)
'''


def exported(blender, args, tmp, name):
    path = tmp / f"{name}.br"
    code, log, warnings = export(blender, args.exporter, tmp / f"{name}.blend", path)
    if code or not path.is_file():
        raise AssertionError(f"{name}: export failed: {log[-800:]}")
    return path, warnings


def live(render, blender, args, g, tmp):
    script = tmp / "scene.py"
    script.write_text(BLENDER)
    blender_run(blender, script, dict(g, tmp=str(tmp)), tmp, "spec")
    cases = [(f"points-{m}", point_expectation(g, m)) for m in ("generated", "center", "fields", "tint")]
    cases += [(f"curves-{shape}-{m}", curve_expectation(g, m, shape)) for shape in SHAPES
              for m in ("fields", "thick", "generated") if shape == "THICK" or m != "generated"]
    cases.append(("curves-attribute", curve_expectation(g, "attribute", "THICK")))
    for name, expected in cases:
        compare(f"Cycles {name}", json.loads((tmp / f"{name}.json").read_text()), expected)
        path, warnings = exported(blender, args, tmp, name)
        if warnings:
            raise AssertionError(f"{name}: export warned: {warnings}")
        compare(f"export {name}", render.file(path, SIZE, SIZE, 16, 4, args.seed), expected)
    for kind in ("curves", "points"):
        means = {}
        for state in STATES:
            name = f"link-{kind}-{state}"
            path, warnings = exported(blender, args, tmp, name)
            if warnings:
                raise AssertionError(f"{name}: export warned: {warnings}")
            text = path.read_text()
            tagged = (bool(re.search(r"^object \d+ blocker 1 nocamera\ninstance ", text, re.M)),
                      bool(re.search(r"^object \d+ unblock 1 nocamera$", text, re.M)))
            if tagged != (state != "unlinked", state == "linked"):
                raise AssertionError(f"{name}: blocker and unblock records are {tagged}")
            means[state] = umbra(render.file(path, LINK_SIZE, LINK_SIZE, 256, 4, args.seed))
        cycles = {state: umbra(json.loads((tmp / f"link-{kind}-{state}.json").read_text()))
                  for state in ("linked", "unlinked")}
        dark(f"Cycles unlinked {kind}", cycles["unlinked"][0])
        dark(f"export unlinked {kind}", means["unlinked"][0])
        close(f"{kind} linked umbra against Cycles", means["linked"][0], cycles["linked"][0], .08)
        close(f"{kind} linked film against Cycles", means["linked"][1], cycles["linked"][1], .03)
        close(f"{kind} unlinked film against Cycles", means["unlinked"][1], cycles["unlinked"][1], .03)
        close(f"{kind} linked umbra against no slab", means["linked"][0], means["noslab"][0], .05)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("renderer")
    parser.add_argument("--seed", type=int, default=52718)
    parser.add_argument("--blender", default="auto")
    parser.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = parser.parse_args()
    blender = os.getenv("BLENDER", "blender") if args.blender == "auto" else args.blender
    if args.blender == "auto" and not shutil.which(blender):
        print(f"emitter_geometry: no {blender!r} on PATH, skipping live Cycles")
        blender = "none"
    g = fixture(args.seed)
    with Render(args.renderer) as render, tempfile.TemporaryDirectory(prefix="br-emitter-geometry-") as work:
        tmp = Path(work)
        try:
            analytic_lights(render, args.seed, tmp)
            frozen(render, g, args.seed, tmp)
            if blender != "none":
                live(render, blender, args, g, tmp)
        except (AssertionError, RuntimeError, subprocess.TimeoutExpired) as error:
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts / "emitter-geometry", f"{args.seed}-")
            replay = shlex.join(["python3", "tests/emitter_geometry.py", args.renderer, "--seed", str(args.seed),
                                 "--blender", blender, "--exporter", args.exporter])
            (tmp / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(tmp, dst, dirs_exist_ok=True)
            raise SystemExit(f"emitter_geometry: {error}\nSaved {dst}\nReplay: {replay}") from error
        print(f"emitter_geometry seed {args.seed}: {render.calls} public CLI renders passed"
              + ("" if blender != "none" else " (hand-written scenes only)"))


if __name__ == "__main__":
    main()
