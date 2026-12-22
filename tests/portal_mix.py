"""Radial Mix Shader gates through the public renderer, Blender exporter and live Cycles.

python3 tests/portal_mix.py RENDERER [--blender none] [--seed N] [--artifacts DIR]

A camera looks along +Y through zero or more white portals. A radial mask on the final
gate chooses a tinted translation or a mirrored exit. Different emitters on either side
of the mirrored exit distinguish the position and direction transforms. Only score
pixels well clear of the discontinuities, where every sample sees the same radiance.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile

from cycles_parity import Render
from portal_mirror import ROOT, blender_run, export, fmt

SIZE = 64
FOV = 46
FIRST, REPEAT, ALT = (.25, .5, .75), (.9, .7, .6), (.6, .8, .35)
LIGHTS = ((-8, -4, (1, .25, .5)), (4, 6.45, (.2, 1, .25)), (6.45, 8, (.2, .35, 1)))
# At most 3 portals, each preceding translation shortens the distance to the gate by 0.1.
DEPTH = 8


def fixture(seed, depth):
    rng = random.Random(seed)
    return dict(depth=depth, center=[rng.uniform(-.25, .25), .21, rng.uniform(-.2, .2)],
                scale=[rng.uniform(.8, 1.4), 1, rng.uniform(.5, .85)], radius=rng.uniform(.42, .63),
                sides=(18, 9, 12, 8)[depth], angle=(math.pi/2, .87, -1.1, math.pi/2)[depth],
                limit=2.5, first=FIRST, repeat=REPEAT, alt=ALT, lights=LIGHTS, size=SIZE, fov=FOV)


def quad(name, y, x0=-2, x1=2):
    return (f"tri {name} {x0} {y} -2 {x1} {y} -2 {x1} {y} 2\n"
            f"tri {name} {x0} {y} -2 {x1} {y} 2 {x0} {y} 2\n")


def record(g):
    return fmt(*g["center"], *g["scale"], g["radius"], g["sides"], g["angle"], g["limit"],
               *REPEAT, *ALT, 6, 0, 0, -1, 1, 1)


def scene(g, pane=False):
    s = f"camera 0 -3 0 0 0 0 0 0 1 {FOV}\nworld 0 0 0\n"
    for i in range(g["depth"]):
        s += f"mat p{i} 1 1 1 portal 0 .1 0\n" + quad(f"p{i}", -.75*(i+1))
    s += f"mat gate {fmt(*FIRST)} portal -6 0 0 radial_mix {record(g)}\n" + quad("gate", 0)
    for i, (lo, hi, rgb) in enumerate(LIGHTS):
        s += f"mat lamp{i} 0 0 0 emission {fmt(*rgb)}\n" + quad(f"lamp{i}", 1, lo, hi)
    if pane:
        # A neutral glass interface adds a bounce but must not advance Portal Depth.
        s += "mat pane 1 1 1 glass 1\n" + quad("pane", -.4)
    return s


BLENDER = r'''
import bpy, json, math, sys
g = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.render.resolution_percentage = 100
sc.render.resolution_x = sc.render.resolution_y = g["size"]
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.color_mode = "RGB"
sc.cycles.device = "CPU"
sc.cycles.use_denoising = sc.cycles.use_adaptive_sampling = False
sc.cycles.samples = g.get("samples", 8)
sc.cycles.seed = 7
sc.cycles.max_bounces = sc.cycles.transparent_max_bounces = 8
sc.cycles.pixel_filter_type = "BOX"
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
cam.location = (0, -3, 0)
cam.rotation_euler[0] = math.pi/2
cam.data.angle = math.radians(g["fov"])
sc.collection.objects.link(cam)
sc.camera = cam

def surface(name, y, a=-2, b=2):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(a,y,-2),(b,y,-2),(b,y,2),(a,y,2)], [], [(0,1,2,3)])
    obj = bpy.data.objects.new(name, mesh)
    sc.collection.objects.link(obj)
    mat = bpy.data.materials.new(name)
    obj.data.materials.append(mat)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    return mat.node_tree.nodes.new, mat.node_tree.links.new, mat.node_tree.nodes.new("ShaderNodeOutputMaterial").inputs[0]

def op(mode, a, b, vector=False):
    n = new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    n.operation = mode
    for value, socket in zip((a,b), n.inputs):
        if isinstance(value, bpy.types.NodeSocket):
            link(value, socket)
        else:
            socket.default_value = value
    return n.outputs["Vector" if vector and mode != "DISTANCE" else "Value"]

def portal(pos, off, color):
    n = new("ShaderNodeBsdfRayPortal")
    n.inputs["Color"].default_value = (*color, 1)
    link(op("ADD", pos, off, True), n.inputs["Position"])
    return n

for i in range(g["depth"]):
    new, link, out = surface("pass%d" % i, -.75*(i+1))
    gate = portal(new("ShaderNodeNewGeometry").outputs["Position"], (0,.1,0), (1,1,1))
    link(gate.outputs[0], out)

new, link, out = surface("gate", 0)
geo = new("ShaderNodeNewGeometry")
pos = geo.outputs["Position"]
depth = new("ShaderNodeLightPath").outputs["Portal Depth"]
mix = new("ShaderNodeMixShader")
diff = op("SUBTRACT", pos, g["center"], True)
rot = new("ShaderNodeVectorRotate")
rot.rotation_type = "X_AXIS"
link(diff, rot.inputs["Vector"])
rot.inputs["Angle"].default_value = g["angle"]
radial = new("ShaderNodeRadialTiling")
radial.normalize = False
radial.inputs["Sides"].default_value = g["sides"]
radial.inputs["Roundness"].default_value = 0
link(rot.outputs["Vector"], radial.inputs["Vector"])
odd = op("FLOORED_MODULO", radial.outputs["Segment ID"], 2)
dist = op("DISTANCE", op("MULTIPLY", diff, g["scale"], True), (0,0,0), True)
outer = op("GREATER_THAN", dist, g["radius"])
early = op("LESS_THAN", depth, g["limit"])
if g.get("fractional"):
    separate = new("ShaderNodeSeparateXYZ")
    link(pos, separate.inputs[0])
    right = op("GREATER_THAN", separate.outputs["X"], 0)
    link(op("ADD", .25, op("MULTIPLY", .5, right)), mix.inputs[0])
else:
    link(op("MULTIPLY", op("MULTIPLY", odd, outer), early), mix.inputs[0])
primary = portal(pos, (-6,0,0), g["first"])
ramp = new("ShaderNodeValToRGB")
for elem, c in zip(ramp.color_ramp.elements, (g["first"], g["repeat"])):
    elem.color = (*c, 1)
link(depth, ramp.inputs[0])
link(ramp.outputs["Color"], primary.inputs["Color"])
alt = portal(op("MULTIPLY", pos, (-1,1,1), True), (6,0,0), g["alt"])
link(op("MULTIPLY", geo.outputs["Incoming"], (1,-1,-1), True), alt.inputs["Direction"])
link(primary.outputs[0], mix.inputs[1])
link(alt.outputs[0], mix.inputs[2])
link(mix.outputs[0], out)
for i, (a, b, rgb) in enumerate(g["lights"]):
    new, link, out = surface("lamp%d" % i, 1, a, b)
    light = new("ShaderNodeEmission")
    light.inputs["Color"].default_value = (*rgb, 1)
    link(light.outputs[0], out)
bpy.ops.wm.save_as_mainfile(filepath=g["blend"])
sc.render.filepath = g["out"] + ".exr"
bpy.ops.render.render(write_still=True)
image = bpy.data.images.load(sc.render.filepath, check_existing=False)
px, ch = list(image.pixels), image.channels
json.dump([px[i:i+3] for i in range(0, len(px), ch)], open(g["out"], "w"))
if g.get("invalid"):
    odd.node.inputs[1].default_value = 3
    bpy.ops.wm.save_as_mainfile(filepath=g["invalid"])
    odd.node.operation = "SINH"
    bpy.ops.wm.save_as_mainfile(filepath=g["unsupported"])
'''


def expected(g, modulo=2):
    """Bound a whole pixel's footprint by a disk. Skip disks touching a mask or light edge."""
    distance = 3 - .1*g["depth"]
    half = math.tan(math.radians(FOV) / 2) / SIZE
    radius = math.sqrt(2)*half*distance
    sx, sy, sz = g["scale"]
    center_x, center_y, center_z = g["center"]
    step = math.tau / g["sides"]
    tint = FIRST if g["depth"] == 0 else REPEAT
    counts = [0, 0, 0]
    points = {}
    for i in range(SIZE**2):
        dx, dz = ((2*k + 1 - SIZE)*half for k in (i % SIZE, i // SIZE))
        x, z = dx*distance - center_x, dz*distance - center_z
        k = 0
        if g["depth"] < g["limit"]:
            r = math.hypot(x*sx, center_y*sy, z*sz)
            if abs(r-g["radius"]) <= max(sx, sz)*radius:
                continue
            if r > g["radius"]:
                y = -center_y*math.cos(g["angle"]) - z*math.sin(g["angle"])
                angle = math.atan2(y, x) % math.tau
                if math.hypot(x, y)*abs(math.sin(math.remainder(angle, step))) <= radius:
                    continue
                if math.floor(angle / step) % modulo:
                    hit = 6 - dx*(distance+1)
                    if abs(hit - LIGHTS[1][1]) <= half*(distance+1):
                        continue
                    k = 1 if hit < LIGHTS[1][1] else 2
        counts[k] += 1
        points[i] = tuple(a*b for a, b in zip(ALT if k else tint, LIGHTS[k][2]))
    if counts[0] < 500 or (g["depth"] < g["limit"] and min(counts) < 50):
        raise AssertionError(f"insufficient coverage of exits: {counts}")
    return points


def check(pixels, points, label):
    for i, want in points.items():
        if not all(math.isclose(a, b, abs_tol=2e-5) for a, b in zip(pixels[i], want)):
            raise AssertionError(f"{label} ({i % SIZE}, {i // SIZE}) got {pixels[i]}, expected {want}")


def live(render, blender, exporter, g, points, seed, tmp):
    script = tmp / "scene.py"
    script.write_text(BLENDER)
    spec = dict(g, blend=str(tmp / "scene.blend"), out=str(tmp / "cycles.json"))
    if not g["depth"]:
        spec["invalid"] = str(tmp / "modulo3.blend")
        spec["unsupported"] = str(tmp / "unsupported.blend")
    blender_run(blender, script, spec, tmp, "spec")
    check(json.loads(Path(spec["out"]).read_text()), points, "Cycles")
    path = tmp / "export.br"
    code, log, warnings = export(blender, exporter, spec["blend"], path)
    if code or not path.is_file() or warnings:
        raise AssertionError(f"export failed or warned: {warnings or log[-800:]}")
    if path.read_text().count(" closure_portal ") != g["depth"] + 2 or " closure_mix " not in path.read_text():
        raise AssertionError("expected every portal and the shader mix in the exported graph")
    check(render.file(path, SIZE, SIZE, 4, DEPTH, seed), points, "renderer on export")
    if "invalid" in spec:
        path = tmp / "modulo3.br"
        code, log, warnings = export(blender, exporter, spec["invalid"], path)
        if code or not path.is_file() or warnings or " closure_mix " not in path.read_text():
            raise AssertionError(f"expected a compiled nonbinary portal mix: {log[-800:]}")
        if " radial_mix " in path.read_text():
            raise AssertionError("exporter treated nonbinary modulo as an alternating mask")
        check(render.file(path, SIZE, SIZE, 4, DEPTH, seed), expected(g, 3), "clamped modulo 3")
        path = tmp / "unsupported.br"
        code, log, warnings = export(blender, exporter, spec["unsupported"], path)
        if code or not path.is_file() or not any("gate" in w and "SINH" in w for w in warnings):
            raise AssertionError(f"expected a diagnostic for an unsupported portal factor: {log[-800:]}")
        if " closure_portal " in path.read_text():
            raise AssertionError("a failed mix retained a partial portal program")


def partial_scene():
    graph = f"""camera 0 -3 0 0 0 0 0 0 1 {FOV}
world 0 0 0
mat gate 0 0 0
node gate p position
node gate x x p
node gate zero value 0
node gate one value 1
node gate pos clamp x zero one
node gate right ceil pos
node gate low value .25
node gate high value .75
node gate factor mix right low high
node gate leftOffset color -6 0 0
node gate rightOffset color 6 0 0
node gate a add p leftOffset
node gate b add p rightOffset
node gate first color {fmt(*FIRST)}
node gate alt color {fmt(*ALT)}
node gate d color 0 0 0
node gate primary closure_portal first a d
node gate other closure_portal alt b d
node gate root closure_mix factor primary other
bind gate surface root
mat left 0 0 0 emission {fmt(*LIGHTS[0][2])}
mat right 0 0 0 emission {fmt(*LIGHTS[1][2])}
"""
    return graph + quad("gate", 0) + quad("left", 1, -8, -4) + quad("right", 1, 4, 8)


def check_fractional(label, image, size):
    for right, factor in enumerate((.25, .75)):
        pixels = [p for i, p in enumerate(image) if (i % size >= size // 2) == right]
        for c in range(3):
            expected = (1-factor)*FIRST[c]*LIGHTS[0][2][c] + factor*ALT[c]*LIGHTS[1][2][c]
            mean = sum(p[c] for p in pixels) / len(pixels)
            if not math.isclose(mean, expected, abs_tol=.01):
                raise AssertionError(f"{label} portal mix {factor} channel {c}: {mean} vs {expected}")
            # A pure exit differs by at least .16875 in green, even on the nearer side.
            worst = max(abs(p[c] - expected) for p in pixels)
            if not worst <= .12:
                raise AssertionError(f"{label} portal mix {factor} channel {c}: pixel error {worst}")


def fractional(render, blender, exporter, g, seed, tmp):
    # X selects 25% or 75% of a second portal. Each exit has one constant emitter.
    size, spp = 16, 512
    lights = (LIGHTS[0], (4, 8, LIGHTS[1][2]))
    spec = dict(g, fractional=True, size=size, samples=spp, lights=lights,
                blend=str(tmp / "partial.blend"), out=str(tmp / "partial.cycles.json"))
    blender_run(blender, tmp / "scene.py", spec, tmp, "partial")
    path = tmp / "partial.br"
    code, log, warnings = export(blender, exporter, spec["blend"], path)
    if code or warnings or not path.is_file():
        raise AssertionError(f"fractional portal export: {warnings or log[-800:]}")
    graph = path.read_text()
    if graph.count(" closure_portal ") != 2 or " closure_mix " not in graph or " radial_mix " in graph:
        raise AssertionError("expected two graph portals with a programmable mix")
    for label, image in [("Cycles", json.loads(Path(spec["out"]).read_text())),
                         ("br", render.file(path, size, size, spp, DEPTH, seed))]:
        check_fractional(label, image, size)


def malformed(render, g, seed):
    words = record(g).split()
    bad = ["", " ".join(words[:-1]), record(g) + " 1", record(g) + " radial_mix " + record(g)]
    for index, value in [(0, "inf"), (3, "nan"), (6, "-1"), (7, "2"), (7, "8.5"),
                         (8, "nan"), (9, "-2"), (10, "-1"), (14, "2"), (19, ".5"), (21, "0")]:
        bad.append(" ".join(words[:index] + [value] + words[index+1:]))
    for value in bad:
        try:
            render.reject(scene(g).replace(record(g), value), 1, 1, 1, DEPTH, seed)
        except AssertionError as error:
            raise AssertionError(f"radial_mix {value}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer")
    parser.add_argument("--seed", type=int, default=33001)
    parser.add_argument("--blender", default="auto")
    parser.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = parser.parse_args()
    blender = os.getenv("BLENDER", "blender") if args.blender == "auto" else args.blender
    if args.blender == "auto" and not shutil.which(blender):
        print(f"portal_mix: no {blender!r} on PATH, skipping live Cycles")
        blender = "none"
    with Render(args.renderer) as render:
        for depth in range(4):
            seed = args.seed + depth
            g = fixture(seed, depth)
            with tempfile.TemporaryDirectory(prefix="br-portal-mix-") as work:
                tmp = Path(work)
                try:
                    points = expected(g)
                    check(render(scene(g), SIZE, SIZE, 4, DEPTH, seed), points, "renderer")
                    if depth in (0, 2):
                        pane = scene(g, pane=True)
                        (tmp / "pane.br").write_text(pane)
                        check(render(pane, SIZE, SIZE, 4, DEPTH, seed), points, "through glass")
                    if depth == 0:
                        malformed(render, g, seed)
                        path = tmp / "partial-cli.br"
                        path.write_text(partial_scene())
                        check_fractional("CLI", render.file(path, 16, 16, 512, DEPTH, seed), 16)
                    if blender != "none":
                        live(render, blender, args.exporter, g, points, seed, tmp)
                        if depth == 0:
                            fractional(render, blender, args.exporter, g, seed, tmp)
                except (AssertionError, RuntimeError) as error:
                    from saved_artifacts import failure_dir
                    dst = failure_dir(args.artifacts / "portal-mix", f"{seed}-{depth}-")
                    (tmp / "input.br").write_text(scene(g))
                    replay = f"python3 tests/portal_mix.py {args.renderer} --seed {args.seed} --blender {args.blender}"
                    (tmp / "replay.txt").write_text(f"{replay}\n{error}\n")
                    shutil.copytree(tmp, dst, dirs_exist_ok=True)
                    raise SystemExit(f"portal_mix depth={depth}: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    main()
