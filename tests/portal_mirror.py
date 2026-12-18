"""Mirrored Ray Portals through the public CLI, the Blender exporter and live Cycles.

Usage: python3 tests/portal_mirror.py RENDERER [--exporter PATH] [--blender EXE|auto|none] [--cases N]
                                       [--seed S] [--artifacts DIR]

RENDERER is build/br, build/br-cuda or build/br-metal. The scene record is

    mat NAME r g b portal ox oy oz [mirror sx sy sz] [noshadow]

with each sign exactly +1 or -1. A ray that hits the portal at P with direction D continues from s * P + o in direction
s * D, per component. In Blender this is a Ray Portal BSDF whose Position is Vector Math Add(Vector Math
Multiply(Geometry Position, s), o) and whose Direction is Vector Math Multiply(Geometry Incoming, -s).

1. Renderer properties (no Blender). Each seeded case places a portal plane at a random height under a tilted camera
   and puts three differently colored emitters in an asymmetric layout where the mirrored rays land, plus a decoy
   emitter on the plane that rays with the wrong vertical direction would reach. Every pixel whose whole
   footprint maps to one emitter must have exactly tint * emission. Before rendering, the case checks that every
   wrong model gives a different image: no mirror, and each position or direction sign flipped on its own. So a
   renderer that mirrors only the direction, only the position, or the wrong axis fails. The cases cycle through
   all eight sign combinations, under both the linear and BVH accelerators. Also:
   - `mirror 1 1 1` gives the same frame as no `mirror`;
   - a mirrored portal blocks shadow rays, and ` noshadow` after the signs makes it transparent to them;
   - malformed signs (0, -0, 2, 0.5, nan, inf, too few, too many, repeated, misplaced, on a non-portal material)
     exit nonzero with a diagnostic and write no frame.
   A failure prints its seed and writes the scene to --artifacts; replay with --seed S --cases 1.
2. Live Cycles (Blender 5.3; --blender auto skips this part when Blender is missing, none always skips it). The
   same kind of scene is built in Blender, rendered by Cycles with a box filter, exported and rendered by RENDERER.
   Mirror cases, one with swapped operand order, must export without warnings and match Cycles and the analytic
   model on every pixel that maps to a single emitter. Cycles must match the model too, so a wrong model fails.
   Unsupported graphs must make the exporter warn about the Ray Portal and leave out `mirror`: Direction signs that
   are not the negated Position signs, a sign of 0.5, and a mirrored Direction with an unmirrored Position.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W = H = 32
FOV = 30.0
SPP, DEPTH = 4, 4
SIGNS = [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
# Fractions of the landing footprint: no x or y flip maps one rectangle onto another of the same color.
LAYOUT = (((.05, .40), (.08, .45)), ((.55, .95), (.05, .70)), ((.10, .45), (.60, .95)))
SUB = [-.1 + 1.2 * k / 4 for k in range(5)]  # sub-pixel grid, a little past the box filter's footprint
DISCRIMINATE = 8  # pixels on which each wrong model must differ
REL, ABS = 1e-4, 1e-5


def fmt(*v):
    return " ".join(f"{x:.9g}" for x in v)


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]


# ------------------------------------------------------------------------------------------- analytic model
class Camera:
    """The camera record's pinhole: fov is vertical in degrees, PFM row 0 is the bottom of the image."""

    def __init__(self, eye, target, up, fov):
        self.eye = list(eye)
        self.fw = unit([t - e for t, e in zip(target, eye)])
        self.right = unit(cross(self.fw, up))
        self.up = cross(self.right, self.fw)
        self.th = math.tan(math.radians(fov) / 2)
        self.tw = self.th * W / H

    def ray(self, x, row, jx, jy):
        px = (2 * (x + jx) / W - 1) * self.tw
        py = (2 * (row + jy) / H - 1) * self.th
        return unit([f + px * r + py * u for f, r, u in zip(self.fw, self.right, self.up)])


def trace(camera, gate_z, half, model, emitters, x, row, jx, jy):
    """Index of the emitter seen through the portal, -1 for none, None if the camera ray misses the portal."""
    sp, sd, off = model
    d = camera.ray(x, row, jx, jy)
    if d[2] >= 0:
        return None
    t = (gate_z - camera.eye[2]) / d[2]
    p = [e + c * t for e, c in zip(camera.eye, d)]
    if abs(p[0]) > half or abs(p[1]) > half:
        return None
    o = [s * c + k for s, c, k in zip(sp, p, off)]
    d = [s * c for s, c in zip(sd, d)]
    best, hit = math.inf, -1
    for i, (z, (x0, x1), (y0, y1), _) in enumerate(emitters):
        if d[2] == 0:
            continue
        t = (z - o[2]) / d[2]
        if t <= 1e-6 or t >= best:
            continue
        hx, hy = o[0] + d[0] * t, o[1] + d[1] * t
        if x0 <= hx <= x1 and y0 <= hy <= y1:
            best, hit = t, i
    return hit


def classify(camera, gate_z, half, model, emitters):
    """Per pixel, the one emitter (or -1) its whole footprint sees, or None where that is not a single answer."""
    out = []
    for i in range(W * H):
        seen = {trace(camera, gate_z, half, model, emitters, i % W, i // W, jx, jy) for jx in SUB for jy in SUB}
        out.append(seen.pop() if len(seen) == 1 else None)
    return out


def wrong_models(signs, offset):
    """Every model a broken mirror could implement, except those identical to the right one."""
    right = (tuple(signs), tuple(signs), tuple(offset))
    out = {"no mirror": ((1, 1, 1), (1, 1, 1), tuple(offset))}
    for a, axis in enumerate("xyz"):
        flip = tuple(-s if k == a else s for k, s in enumerate(signs))
        out[f"position {axis} sign flipped"] = (flip, tuple(signs), tuple(offset))
        out[f"direction {axis} sign flipped"] = (tuple(signs), flip, tuple(offset))
    out["position only"] = (tuple(signs), (1, 1, 1), tuple(offset))
    out["direction only"] = ((1, 1, 1), tuple(signs), tuple(offset))
    return right, {k: m for k, m in out.items() if m != right}


def layout(camera, gate_z, half, model, colors, lift):
    """Three emitters on the plane the mirrored rays reach `lift` past their exit height, and a decoy on the
    opposite plane."""
    sp, sd, off = model
    exit_z = sp[2] * gate_z + off[2]
    going_up = sd[2] * camera.fw[2] > 0
    z = exit_z + (lift if going_up else -lift)
    other = exit_z - (lift if going_up else -lift)
    # Footprint of the pixel centres on the landing plane.
    xs, ys = [], []
    for i in range(W * H):
        d = camera.ray(i % W, i // W, .5, .5)
        t = (gate_z - camera.eye[2]) / d[2]
        p = [e + c * t for e, c in zip(camera.eye, d)]
        o = [s * c + k for s, c, k in zip(sp, p, off)]
        d = [s * c for s, c in zip(sd, d)]
        t = (z - o[2]) / d[2]
        xs.append(o[0] + d[0] * t)
        ys.append(o[1] + d[1] * t)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    emitters = [(z, (x0 + a * (x1 - x0), x0 + b * (x1 - x0)), (y0 + c * (y1 - y0), y0 + e * (y1 - y0)), color)
                for ((a, b), (c, e)), color in zip(LAYOUT, colors)]
    pad = max(x1 - x0, y1 - y0) + 3
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    emitters.append((other, (cx - pad, cx + pad), (cy - pad, cy + pad), colors[3]))
    # Keep every emitter clear of the camera and the portal, which the model does not trace against.
    assert all(xr[0] > half + 2 or xr[1] < -half - 2 for _, xr, _, _ in emitters), emitters
    return emitters


def quad(name, z, xr, yr):
    (x0, x1), (y0, y1) = xr, yr
    return (f"tri {name} {fmt(x0, y0, z, x1, y0, z, x1, y1, z)}\n"
            f"tri {name} {fmt(x0, y0, z, x1, y1, z, x0, y1, z)}\n")


def make_case(seed):
    rng = random.Random(seed)
    signs = SIGNS[seed % 8]
    # A wrong position sign shifts the exit by twice this height. Keep that displacement
    # large enough to move whole pixel footprints across the asymmetric emitter edges.
    gate_z = rng.choice((-1, 1)) * rng.uniform(1.0, 1.5)
    height = rng.uniform(2.5, 4)
    eye = [rng.uniform(-.4, .4), rng.uniform(-.4, .4), gate_z + height]
    target = [rng.uniform(-.4, .4), rng.uniform(-.4, .4), gate_z]
    a = rng.uniform(0, 2 * math.pi)
    up = [math.cos(a), math.sin(a), 0]
    offset = [rng.choice((-1, 1)) * rng.uniform(25, 40), rng.uniform(-20, 20), rng.uniform(-3, 3)]
    tint = [rng.uniform(.3, 1) for _ in range(3)]
    colors = [[rng.uniform(.2, 3) for _ in range(3)] for _ in range(4)]
    # Distinct emitters must not have equal radiance after tinting.
    colors[0][0], colors[1][1], colors[2][2], colors[3] = colors[0][0] + 1, colors[1][1] + 1, colors[2][2] + 1, \
        [.15, .15, .15]
    return dict(seed=seed, signs=signs, gate_z=gate_z, half=6.0, eye=eye, target=target, up=up, offset=offset,
                tint=tint, colors=colors, lift=rng.uniform(1.2, 3))


def case_scene(case, emitters, mirror=True, suffix=""):
    g, half = case["gate_z"], case["half"]
    m = f" mirror {fmt(*case['signs'])}" if mirror else ""
    out = (f"camera {fmt(*case['eye'])} {fmt(*case['target'])} {fmt(*case['up'])} {FOV:g}\nworld 0 0 0\n"
           f"mat gate {fmt(*case['tint'])} portal {fmt(*case['offset'])}{m}{suffix}\n" + quad("gate", g, (-half, half),
                                                                                          (-half, half)))
    for i, (z, xr, yr, color) in enumerate(emitters):
        out += f"mat e{i} 0 0 0 emission {fmt(*color)}\n" + quad(f"e{i}", z, xr, yr)
    return out


def compare(pixels, classes, emitters, tint, label):
    """Failures where a pixel that sees one emitter does not have tint * emission (or black)."""
    for i, k in enumerate(classes):
        if k is None:
            continue
        want = [0, 0, 0] if k < 0 else [t * c for t, c in zip(tint, emitters[k][3])]
        if any(abs(g - w) > REL * w + ABS for g, w in zip(pixels[i], want)):
            return [f"{label}: pixel ({i % W},{i // W}) is {[round(v, 5) for v in pixels[i]]}, expected "
                    f"{[round(v, 5) for v in want]} from {'nothing' if k < 0 else f'emitter e{k}'}"]
    return []


def discriminates(camera, case, right, wrong, emitters, label):
    classes = classify(camera, case["gate_z"], case["half"], right, emitters)
    failures = []
    seen = {k for k in classes if k is not None and k >= 0}
    if not {0, 1, 2} <= seen:
        failures.append(f"{label}: test geometry shows emitters {sorted(seen)} only")
    for name, model in wrong.items():
        other = classify(camera, case["gate_z"], case["half"], model, emitters)
        differ = sum(a is not None and b is not None and a != b for a, b in zip(classes, other))
        if differ < DISCRIMINATE:
            failures.append(f"{label}: test geometry cannot tell the mirror from '{name}' ({differ} pixels)")
    return classes, failures


# -------------------------------------------------------------------------------------- renderer properties
def save(artifacts, name, scene, note):
    if not artifacts:
        return ""
    path = Path(artifacts) / "portal-mirror" / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "scene.br").write_text(scene)
    (path / "replay.txt").write_text(note + "\n")
    return f" (scene saved to {path / 'scene.br'})"


def property_case(render, seed, artifacts):
    case = make_case(seed)
    camera = Camera(case["eye"], case["target"], case["up"], FOV)
    right, wrong = wrong_models(case["signs"], case["offset"])
    emitters = layout(camera, case["gate_z"], case["half"], right, case["colors"], case["lift"])
    label = f"seed {seed} mirror {fmt(*case['signs'])}"
    classes, failures = discriminates(camera, case, right, wrong, emitters, label)
    scene = case_scene(case, emitters)
    if not failures:
        try:
            for accel in ("linear", "bvh"):
                os.environ["BR_ACCEL"] = os.environ["BR_CUDA_ACCEL"] = accel
                failures += compare(render(scene, W, H, SPP, DEPTH, seed), classes, emitters, case["tint"],
                                    f"{label} {accel}")
        except AssertionError as e:
            failures.append(f"{label}: {e}")
        finally:
            os.environ.pop("BR_ACCEL", None)
            os.environ.pop("BR_CUDA_ACCEL", None)
    if failures:
        replay = f"python3 tests/portal_mirror.py RENDERER --seed {seed} --cases 1 --blender none"
        failures[-1] += f"; replay: {replay}" + save(artifacts, f"seed-{seed}", scene, replay)
    return failures


SHADOW = ("camera 0 0 3 0 0 0 0 1 0 .1\nworld 0 0 0\nmat floor 1 1 1\ntri floor -4 -4 0 4 -4 0 0 4 0\n"
          "point 4 0 4 100 100 100\nmat p 1 1 1 portal 10 0 0 mirror -1 1 -1{}\ntri p 2 -2 0 2 2 0 2 0 4\n")
GATE = ("camera 0 0 3 0 0 0 0 1 0 .1\nworld 0 0 0\nmat gate .5 1 .25 portal 10 0 0{}\n"
        "tri gate -2 -2 0 2 -2 0 0 2 0\n")


def grammar(render):
    failures = []
    plain = GATE.format("") + "mat e 0 0 0 emission 1 2 3\ntri e 8 -2 -2 12 -2 -2 10 2 -2\n"
    try:
        a = render(plain, 3, 3, 4, 4, 7)
        b = render(plain.replace("10 0 0", "10 0 0 mirror 1 1 1"), 3, 3, 4, 4, 7)
        if a != b:
            failures.append(f"mirror 1 1 1 changed the frame: {a[4]} vs {b[4]}")
        if not all(abs(p[c] - (.5, 2, .75)[c]) < 1e-5 for p in a for c in range(3)):
            failures.append(f"unmirrored portal control is wrong: {a[4]}")
        clear = render(SHADOW.split("mat p")[0], 3, 3, 4, 1, 7)
        if min(min(p) for p in clear) <= 0:
            failures.append("shadow control floor is not lit")
        if any(max(p) for p in render(SHADOW.format(""), 3, 3, 4, 1, 7)):
            failures.append("a mirrored portal does not block shadow rays")
        if render(SHADOW.format(" noshadow"), 3, 3, 4, 1, 7) != clear:
            failures.append("mirror ... noshadow still blocks shadow rays")
    except AssertionError as e:
        failures.append(f"grammar: {e}")
    bad = ["mirror 0 1 1", "mirror -0 1 1", "mirror 1 2 1", "mirror 1 1 .5", "mirror -1.0001 1 1",
           "mirror nan 1 1", "mirror 1 inf 1", "mirror 1 1 -inf", "mirror 1 1", "mirror", "mirror 1 1 1 1",
           "mirror 1 1 1 mirror 1 1 1", "noshadow mirror 1 1 1", "mirror -1 x 1", "mirror 1,1,1",
           "mirror -1 1 1 noshadow noshadow", "mirror -1 1 1 shadow"]
    for words in bad:
        try:
            render.reject(GATE.format(" " + words), 3, 3, 1, 1, 7)
        except AssertionError as e:
            failures.append(f"portal 10 0 0 {words}: {e}")
    others = ["mat d 1 1 1 mirror -1 1 1\ntri d -2 -2 0 2 -2 0 0 2 0\n",
              "mat d 1 1 1 glass 1.5 mirror -1 1 1\ntri d -2 -2 0 2 -2 0 0 2 0\n",
              "mat d 1 1 1 portal mirror -1 1 1\ntri d -2 -2 0 2 -2 0 0 2 0\n",
              "mat d 1 1 1 mirror -1 1 1 portal 10 0 0\ntri d -2 -2 0 2 -2 0 0 2 0\n"]
    for scene in others:
        try:
            render.reject(GATE.split("mat")[0] + scene, 3, 3, 1, 1, 7)
        except AssertionError as e:
            failures.append(f"{scene.splitlines()[0]}: {e}")
    return failures


# ----------------------------------------------------------------------------------------------- live Cycles
BLENDER_SCENE = r'''
import bpy, json, math, sys
from mathutils import Matrix, Vector
spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
blend, out = spec["blend"], spec["out"]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
c = sc.cycles
c.device = "CPU"
c.samples = spec["spp"]
c.seed = 3
c.use_adaptive_sampling = False
c.use_denoising = False
c.pixel_filter_type = "BOX"
c.max_bounces = c.transparent_max_bounces = 8
c.sample_clamp_direct = c.sample_clamp_indirect = 0
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = spec["w"], spec["h"], 100
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.color_mode = "RGB"
sc.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
sc.world = world

def quad(name, z, xr, yr):
    (x0, x1), (y0, y1) = xr, yr
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    sc.collection.objects.link(obj)
    return obj

def material(obj, name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    obj.data.materials.append(m)
    return m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes.new("ShaderNodeOutputMaterial")

def vmath(nodes, links, op, a, b):
    n = nodes.new("ShaderNodeVectorMath")
    n.operation = op
    for socket, value in zip(n.inputs[:2], (a, b)):
        if isinstance(value, list):
            socket.default_value = value
        else:
            links.new(value, socket)
    return n.outputs["Vector"]

g = spec["gate"]
nodes, links, output = material(quad("gate", g["z"], (-g["half"], g["half"]), (-g["half"], g["half"])), "gate")
geo = nodes.new("ShaderNodeNewGeometry")
portal = nodes.new("ShaderNodeBsdfRayPortal")
portal.inputs["Color"].default_value = (*g["tint"], 1)
pos = geo.outputs["Position"]
swap = g["swap"]
if g["position_signs"] is not None:
    pos = vmath(nodes, links, "MULTIPLY", *((g["position_signs"], pos) if swap else (pos, g["position_signs"])))
pos = vmath(nodes, links, "ADD", *((g["offset"], pos) if swap else (pos, g["offset"])))
links.new(pos, portal.inputs["Position"])
if g["direction_signs"] is not None:
    inc = geo.outputs["Incoming"]
    d = vmath(nodes, links, "MULTIPLY", *((g["direction_signs"], inc) if swap else (inc, g["direction_signs"])))
    links.new(d, portal.inputs["Direction"])
links.new(portal.outputs[0], output.inputs["Surface"])
for i, (z, xr, yr, color) in enumerate(spec["emitters"]):
    nodes, links, output = material(quad("e%d" % i, z, xr, yr), "e%d" % i)
    e = nodes.new("ShaderNodeEmission")
    peak = max(color)
    e.inputs["Color"].default_value = (*[v / peak for v in color], 1)
    e.inputs["Strength"].default_value = peak
    links.new(e.outputs[0], output.inputs["Surface"])
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.sensor_fit = "VERTICAL"
cam.data.angle = math.radians(spec["fov"])
# Columns: camera right, up and backward, matching the br camera basis for the same up vector.
fw = (Vector(spec["target"]) - Vector(spec["eye"])).normalized()
right = fw.cross(Vector(spec["up"])).normalized()
cam.matrix_world = Matrix.Translation(spec["eye"]) @ Matrix((right, right.cross(fw), -fw)).transposed().to_4x4()
sc.collection.objects.link(cam)
sc.camera = cam
bpy.ops.wm.save_as_mainfile(filepath=blend)
if spec["render"]:
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(sc.render.filepath, check_existing=False)
    px, ch = list(image.pixels), image.channels
    json.dump([px[i*ch:i*ch+3] for i in range(spec["w"] * spec["h"])], open(out, "w"))
'''

CYCLES_SPP = 16
# name: signs, operand order swapped
LIVE = {"mirror_x": ((-1, 1, 1), False), "mirror_yz": ((1, -1, -1), True), "mirror_xyz": ((-1, -1, -1), False)}
# name: (Position signs or None, Direction signs or None): graphs the exporter must refuse.
UNSUPPORTED = {"direction_not_negated": ((-1, 1, 1), (-1, 1, 1)),
               "half_sign": ((.5, 1, 1), (-.5, -1, -1)),
               "direction_only": (None, (1, -1, -1))}


def blender_run(blender, script, spec, tmp, name):
    spec_path = tmp / f"{name}.json"
    spec_path.write_text(json.dumps(spec))
    proc = subprocess.run([blender, "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "--python",
                           str(script), "--", str(spec_path)], capture_output=True, text=True, timeout=600)
    if proc.returncode:
        raise RuntimeError(f"{name}: Blender scene failed: {(proc.stdout + proc.stderr)[-800:]}")


def export(blender, exporter, blend, scene):
    proc = subprocess.run([blender, "-b", str(blend), "--factory-startup", "-noaudio", "--python-exit-code", "1",
                           "--python", str(exporter), "--", str(scene)], capture_output=True, text=True, timeout=600)
    log = proc.stdout + proc.stderr
    warnings = [l for l in log.splitlines() if "export_blender: warning:" in l]
    return proc.returncode, log, warnings


def live_cycles(render, blender, exporter):
    failures = []
    with tempfile.TemporaryDirectory(prefix="br-portal-mirror-") as tmp:
        tmp = Path(tmp)
        script = tmp / "scene.py"
        script.write_text(BLENDER_SCENE)
        for n, (name, (signs, swap)) in enumerate(LIVE.items()):
            case = make_case(1000 + n)
            case["signs"] = signs
            camera = Camera(case["eye"], case["target"], case["up"], FOV)
            right, wrong = wrong_models(signs, case["offset"])
            emitters = layout(camera, case["gate_z"], case["half"], right, case["colors"], case["lift"])
            classes, bad = discriminates(camera, case, right, wrong, emitters, name)
            if bad:
                failures += bad
                continue
            spec = dict(blend=str(tmp / f"{name}.blend"), out=str(tmp / f"{name}.cycles.json"), spp=CYCLES_SPP,
                        w=W, h=H, fov=FOV, eye=case["eye"], target=case["target"], up=case["up"], render=True,
                        emitters=emitters,
                        gate=dict(z=case["gate_z"], half=case["half"], tint=case["tint"], offset=case["offset"],
                                  position_signs=list(signs), direction_signs=[-s for s in signs], swap=swap))
            try:
                blender_run(blender, script, spec, tmp, name)
            except RuntimeError as e:
                failures.append(str(e))
                continue
            cycles = [tuple(p) for p in json.loads(Path(spec["out"]).read_text())]
            # The model is only right if Cycles agrees with it.
            failures += [f"control is wrong: Cycles disagrees with the mirror model: {f}"
                         for f in compare(cycles, classes, emitters, case["tint"], name + " Cycles")]
            scene = tmp / f"{name}.br"
            code, log, warnings = export(blender, exporter, spec["blend"], scene)
            if code or not scene.is_file():
                failures.append(f"{name}: exporter failed: {log[-800:]}")
                continue
            if warnings:
                failures.append(f"{name}: exporter warned: {'; '.join(warnings)}")
            text = scene.read_text()
            portals = [l.split() for l in text.splitlines() if l.startswith("mat ") and " portal " in l]
            got = [w[w.index("mirror") + 1:w.index("mirror") + 4] for w in portals if "mirror" in w]
            if len(got) != 1 or [float(v) for v in got[0]] != list(signs):
                failures.append(f"{name}: exported portal records {[' '.join(w) for w in portals]} do not carry "
                                f"mirror {fmt(*signs)}")
            # Reuse the exported camera: the model checks pixels in the frame br actually renders.
            cam = next((l.split() for l in text.splitlines() if l.startswith("camera ")), None)
            if cam is None:
                failures.append(f"{name}: export has no camera")
                continue
            v = list(map(float, cam[1:11]))
            exported = Camera(v[0:3], v[3:6], v[6:9], v[9])
            ours_classes = classify(exported, case["gate_z"], case["half"], right, emitters)
            try:
                ours = render.file(scene, W, H, 16, DEPTH, 11)
            except AssertionError as e:
                failures.append(f"{name}: br failed on the export: {e}")
                continue
            failures += compare(ours, ours_classes, emitters, case["tint"], name + " br")
            both = [a if a == b else None for a, b in zip(classes, ours_classes)]
            for i, k in enumerate(both):
                if k is None:
                    continue
                if any(abs(a - b) > .01 * max(abs(b), .05) for a, b in zip(ours[i], cycles[i])):
                    failures.append(f"{name}: pixel ({i % W},{i // W}) br {[round(c, 4) for c in ours[i]]} vs "
                                    f"Cycles {[round(c, 4) for c in cycles[i]]}")
                    break
        for name, (psigns, dsigns) in UNSUPPORTED.items():
            case = make_case(2000)
            spec = dict(blend=str(tmp / f"{name}.blend"), out="", spp=1, w=W, h=H, fov=FOV, eye=case["eye"],
                        target=case["target"], up=case["up"], render=False, emitters=[],
                        gate=dict(z=case["gate_z"], half=case["half"], tint=case["tint"], offset=case["offset"],
                                  position_signs=psigns and list(psigns), direction_signs=dsigns and list(dsigns),
                                  swap=False))
            try:
                blender_run(blender, script, spec, tmp, name)
            except RuntimeError as e:
                failures.append(str(e))
                continue
            scene = tmp / f"{name}.br"
            code, log, warnings = export(blender, exporter, spec["blend"], scene)
            if code or not scene.is_file():
                failures.append(f"{name}: exporter failed on an unsupported graph instead of warning: {log[-800:]}")
                continue
            if not any("gate" in w and "Ray Portal" in w for w in warnings):
                failures.append(f"{name}: exporter did not warn about the unsupported Ray Portal graph "
                                f"(warnings: {warnings})")
            if any(" mirror " in l for l in scene.read_text().splitlines()):
                failures.append(f"{name}: exporter wrote a mirror record for an unsupported graph")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("renderer")
    parser.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
    parser.add_argument("--blender", default="auto", help="Blender executable, 'auto' or 'none'")
    parser.add_argument("--cases", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--artifacts", default=str(ROOT / "build" / "blackbox-failures"))
    args = parser.parse_args()
    failures = []
    with Render(args.renderer) as render:
        failures += grammar(render)
        for k in range(args.cases):
            failures += property_case(render, args.seed + k, args.artifacts)
        blender = os.environ.get("BLENDER", "blender") if args.blender == "auto" else args.blender
        if args.blender == "none":
            pass
        elif not shutil.which(blender):
            if args.blender == "auto":
                print(f"portal_mirror: live Cycles part skipped ({blender!r} is not on PATH)")
            else:
                failures.append(f"Blender not found as {blender!r}; pass --blender none to skip the Cycles part")
        else:
            failures += live_cycles(render, blender, args.exporter)
    for failure in failures:
        print(failure)
    if failures:
        print(f"portal_mirror: FAIL ({len(failures)} failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
