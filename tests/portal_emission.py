"""Squared image emission through a chain of portals, with two independent depth gates.

python3 tests/portal_emission.py RENDERER [--seed N] [--blender none] [--artifacts DIR]

Three strips sample the two texels and their midpoint. Every ray in each strip sees
the same RGB, so Cycles, the hand-written scene and the exported scene must each
match the analytic result. A diffuse bounce exercises the strength floor on both sides of each portal gate.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import struct
import subprocess
import tempfile

from cycles_parity import Render
from portal_mirror import ROOT, blender_run, export, fmt

SIZE = 24
DEPTHS = (0, 2, 3, 4, 5)
STRIPS = ((-2, -.4, .25), (-.4, .4, .5), (.4, 2, .75))


def fixture(seed):
    rng = random.Random(seed)
    return dict(size=SIZE, depths=DEPTHS, strips=STRIPS,
                colors=[[rng.uniform(.1, .4), .8, .3], [.9, .2, rng.uniform(.5, .9)]],
                gates=[[2.5, rng.uniform(.12, .3), 1], [4, 1, rng.uniform(1.3, 1.8)]],
                scale=-7, bias=6, floor=.75, multiplier=rng.uniform(.4, .8))


def plane(mat, z, lo=-2, hi=2, u=None, h=2):
    uv = "" if u is None else f" uv img linear_extend {u} .5 {u} .5 {u} .5"
    return (f"tri {mat} {lo} {-h} {z} {hi} {-h} {z} {hi} {h} {z}{uv}\n"
            f"tri {mat} {lo} {-h} {z} {hi} {h} {z} {lo} {h} {z}{uv}\n")


def scene(g, depth, bounce=False):
    text = "camera 0 0 4 0 0 0 0 1 0 40\nworld 0 0 0\n"
    coeff = fmt(*(g[k]*g["multiplier"] for k in ("scale", "bias", "floor")))
    gains = "".join(" portal_gain " + fmt(*gate) for gate in g["gates"])
    row = struct.pack(">6f", *g["colors"][0], *g["colors"][1]).hex()
    text += f"mat lamp 0 0 0 image_emission {coeff}{gains}\ntex img 2 1 linear\nrow {row}\n"
    if bounce:
        # A very large panel just above the camera covers virtually the whole
        # hemisphere seen by the diffuse receiver (miss probability < 1e-6).
        text += "mat wall .8 .6 .4\n" + plane("wall", 0)
        for i in range(depth):
            text += f"mat p{i} 1 1 1 portal 0 0 .05\n" + plane(f"p{i}", 4.1 + i*.15, -10000, 10000, h=10000)
        return text + plane("lamp", 5, -10000, 10000, .5, 10000)
    for i in range(depth):
        text += f"mat p{i} 1 1 1 portal 0 0 -.05\n" + plane(f"p{i}", 3 - i*.5)
    return text + "".join(plane("lamp", 0, *s) for s in STRIPS)


def check(g, depth, pixels, label, bounce=False):
    strength = g["multiplier"] * max(g["bias"] + int(bounce)*g["scale"], g["floor"])
    for threshold, below, above in g["gates"]:
        strength *= above if depth > threshold else below
    for i, pixel in enumerate(pixels):
        # Even at five translations, these columns stay clear of strip boundaries.
        x = i % SIZE
        if not bounce and x in (8, 15):
            continue
        t = .5 if bounce or 8 < x < 15 else float(x >= 16)
        expected = [((1-t)*a + t*b)**2 * strength for a, b in zip(*g["colors"])]
        if bounce:
            expected = [a*b for a, b in zip(expected, (.8, .6, .4))]
        if not all(math.isclose(a, b, abs_tol=2e-5) for a, b in zip(pixel, expected)):
            raise AssertionError(f"{label} portal depth {depth}, pixel {i}: {pixel}, expected {expected}")


BLENDER = r'''
import bpy, json, math, sys
from pathlib import Path
g = json.load(open(sys.argv[sys.argv.index("--") + 1]))
tmp = Path(g["tmp"])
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
sc.cycles.samples = 4
sc.cycles.max_bounces = sc.cycles.transparent_max_bounces = 8
sc.cycles.pixel_filter_type = "BOX"
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
cam.location = (0, 0, 4)
cam.data.angle = math.radians(40)
sc.collection.objects.link(cam)
sc.camera = cam

bounce = g.get("bounce", False)
def surface(name, z, strips, h=2):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    for a, b, u in strips:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(a,-h,z),(b,-h,z),(b,h,z),(a,h,z)], [], [(0,1,2,3)])
        obj = bpy.data.objects.new(name, mesh)
        sc.collection.objects.link(obj)
        obj.data.materials.append(mat)
        for loop in mesh.uv_layers.new().data:
            loop.uv = (u, .5)
    new = mat.node_tree.nodes.new
    return new, mat.node_tree.links.new, new("ShaderNodeOutputMaterial").inputs[0]

if bounce:
    sc.cycles.min_light_bounces = 8
    sc.cycles.min_transparent_bounces = 8
    sc.cycles.sample_clamp_indirect = 0
    new, link, out = surface("wall", 0, [(-2,2,0)])
    wall = new("ShaderNodeBsdfDiffuse")
    wall.inputs["Color"].default_value = (.8,.6,.4,1)
    link(wall.outputs[0], out)
    new, link, out = surface("lamp", 5, [(-10000,10000,.5)], 10000)
    bpy.data.materials["lamp"].cycles.emission_sampling = "NONE"
else:
    new, link, out = surface("lamp", 0, g["strips"])
def op(mode, a, b):
    n = new("ShaderNodeMath")
    n.operation = mode
    for value, socket in zip((a,b), n.inputs):
        if isinstance(value, bpy.types.NodeSocket):
            link(value, socket)
        else:
            socket.default_value = value
    return n.outputs[0]

tex = new("ShaderNodeTexImage")
tex.image = bpy.data.images.new("pattern", 2, 1, float_buffer=True)
tex.image.colorspace_settings.name = "Non-Color"
tex.image.pixels = [v for c in g["colors"] for v in (*c,1)]
tex.image.pack()
tex.extension = "EXTEND"
link(new("ShaderNodeTexCoord").outputs["UV"], tex.inputs["Vector"])
square = new("ShaderNodeVectorMath")
square.operation = "MULTIPLY"
for socket in square.inputs[:2]:
    link(tex.outputs["Color"], socket)
path = new("ShaderNodeLightPath")
base = op("MULTIPLY", path.outputs["Diffuse Depth"], g["scale"])
strength = op("MAXIMUM", op("ADD", base, g["bias"]), g["floor"])
for threshold, low, high in g["gates"]:
    remap = new("ShaderNodeMapRange")
    remap.inputs["To Min"].default_value = low
    remap.inputs["To Max"].default_value = high
    link(op("GREATER_THAN", path.outputs["Portal Depth"], threshold), remap.inputs["Value"])
    strength = op("MULTIPLY", strength, remap.outputs["Result"])
emit = new("ShaderNodeEmission")
link(square.outputs["Vector"], emit.inputs["Color"])
link(op("MULTIPLY", strength, g["multiplier"]), emit.inputs["Strength"])
mix = new("ShaderNodeMixShader")
value = new("ShaderNodeValue")
value.outputs[0].default_value = 0
link(value.outputs[0], mix.inputs[0])
link(emit.outputs[0], mix.inputs[1])
decoy = new("ShaderNodeEmission")
link(path.outputs["Transmission Depth"], decoy.inputs["Color"])
link(decoy.outputs[0], mix.inputs[2])
link(mix.outputs[0], out)

for depth in range(max(g["depths"]) + 1):
    if depth:
        h = 10000 if bounce else 2
        z = 4.1 + (depth-1)*.15 if bounce else 3.5 - depth*.5
        new, link, out = surface("gate%d" % depth, z, [(-h,h,0)], h)
        gate = new("ShaderNodeBsdfRayPortal")
        add = new("ShaderNodeVectorMath")
        add.operation = "ADD"
        link(new("ShaderNodeNewGeometry").outputs["Position"], add.inputs[0])
        add.inputs[1].default_value = (0,0,.05 if bounce else -.05)
        link(add.outputs["Vector"], gate.inputs["Position"])
        link(gate.outputs[0], out)
    if depth in g["depths"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(tmp / f"{depth}.blend"))
        sc.render.filepath = str(tmp / f"{depth}.exr")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(sc.render.filepath, check_existing=False)
        px = list(image.pixels)
        (tmp / f"{depth}.json").write_text(json.dumps([px[i:i+3] for i in range(0,len(px),image.channels)]))
if not bounce:
    value.outputs[0].default_value = .5
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp / "fractional.blend"))
    # Keep a genuinely unsupported branch to check the warning and atomic fallback.
    tree = decoy.id_data
    bad = tree.nodes.new("ShaderNodeMath")
    bad.operation = "SINH"
    tree.links.new(path.outputs["Transmission Depth"], bad.inputs[0])
    tree.links.new(bad.outputs[0], decoy.inputs["Color"])
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp / "unsupported.blend"))
'''


def live(render, blender, args, g, tmp, bounce=False):
    tmp.mkdir(exist_ok=True)
    script = tmp / "scene.py"
    script.write_text(BLENDER)
    blender_run(blender, script, dict(g, tmp=str(tmp), bounce=bounce), tmp, "spec")
    for depth in DEPTHS:
        check(g, depth, json.loads((tmp / f"{depth}.json").read_text()), "Cycles", bounce)
        path = tmp / f"{depth}.br"
        code, log, warnings = export(blender, args.exporter, tmp / f"{depth}.blend", path)
        if code or not path.is_file() or warnings:
            raise AssertionError(f"export failed or warned: {warnings or log[-800:]}")
        check(g, depth, render.file(path, g["size"], g["size"], 4, 8, args.seed), "export", bounce)
    if bounce:
        return
    path = tmp / "fractional.br"
    code, log, warnings = export(blender, args.exporter, tmp / "fractional.blend", path)
    if code or not path.is_file() or warnings:
        raise AssertionError(f"fractional emission failed or warned: {warnings or log[-800:]}")
    # The decoy reads zero transmission depth after portal crossings.
    pixels = render.file(path, SIZE, SIZE, 4, 8, args.seed)
    check(dict(g, multiplier=g["multiplier"] * .5), max(DEPTHS), pixels, "fractional")
    path = tmp / "unsupported.br"
    code, log, warnings = export(blender, args.exporter, tmp / "unsupported.blend", path)
    if code or not path.is_file() or not any("lamp" in w and "emission" in w.lower() for w in warnings):
        raise AssertionError(f"expected an emission warning for a fractional mix: {log[-800:]}")
    if " image_emission " in path.read_text():
        raise AssertionError("fractional mix silently selected one emission branch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer")
    parser.add_argument("--seed", type=int, default=64917)
    parser.add_argument("--blender", default="auto")
    parser.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = parser.parse_args()
    blender = os.getenv("BLENDER", "blender") if args.blender == "auto" else args.blender
    if args.blender == "auto" and not shutil.which(blender):
        print(f"portal_emission: no {blender!r} on PATH, skipping live Cycles")
        blender = "none"
    g = fixture(args.seed)
    with Render(args.renderer) as render, tempfile.TemporaryDirectory(prefix="br-portal-emission-") as work:
        tmp = Path(work)
        try:
            for depth in DEPTHS:
                path = tmp / f"input-{depth}.br"
                path.write_text(scene(g, depth))
                check(g, depth, render.file(path, SIZE, SIZE, 4, 8, args.seed), "renderer")
                if depth:
                    bounced = tmp / f"bounce-{depth}.br"
                    bounced.write_text(scene(g, depth, True))
                    check(g, depth, render.file(bounced, 4, 4, 8, 8, args.seed), "diffuse bounce", True)
            bounce = tmp / "bounce.br"
            bounce.write_text(scene(g, 0, True))
            check(g, 0, render.file(bounce, 4, 4, 8, 8, args.seed), "diffuse bounce", True)
            for suffix in ("", "1 1", "nan 1 1", "1 -1 1", "1 1 inf", "1 1 1 portal_gain 0 1 1"):
                invalid = scene(g, 0).replace(fmt(*g["gates"][1]), suffix)
                (tmp / "invalid.br").write_text(invalid)
                render.reject(invalid, 1, 1, 1, 1, args.seed)
            if blender != "none":
                live(render, blender, args, g, tmp)
                live(render, blender, args, dict(g, size=4), tmp / "bounced", True)
        except (AssertionError, RuntimeError, subprocess.TimeoutExpired) as error:
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts / "portal-emission", f"{args.seed}-")
            replay = shlex.join(["python3", "tests/portal_emission.py", args.renderer, "--seed", str(args.seed),
                                 "--blender", blender, "--exporter", args.exporter])
            (tmp / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(tmp, dst, dirs_exist_ok=True)
            raise SystemExit(f"portal_emission: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    main()
