# SPDX-License-Identifier: MIT
"""Generate small authored jobs and compare their public linear outputs with Cycles."""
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
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def create(folder, seed):
    import bpy
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = 32
    scene.world = bpy.data.worlds.new("Black")
    scene.world.color = (0, 0, 0)
    bpy.ops.object.camera_add(location=(0, 0, 4))
    scene.camera = bpy.context.object
    camera = scene.camera.data
    camera.stereo.interocular_distance = rng.uniform(.25, .45)
    camera.stereo.convergence_distance = 10
    camera.stereo.convergence_mode = "OFFAXIS"
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(rng.uniform(-.25, .25), .1, 0))
    cube = bpy.context.object
    mat = bpy.data.materials.new("Glowing")
    mat.use_nodes = True
    cube.data.materials.append(mat)
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    light = tree.nodes.new("ShaderNodeEmission")
    light.inputs[0].default_value = (.85, rng.uniform(.15, .4), .12, 1)
    tree.links.new(light.outputs[0], out.inputs[0])

    def save(name):
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))

    r.use_multiview = True
    r.film_transparent = True
    other = scene.view_layers.new("No solids")
    other.use_solid = False
    other.use_pass_combined = False
    save("layers")
    scene.view_layers.remove(other)
    r.use_multiview = False
    r.film_transparent = False
    camera.type = "CUSTOM"
    camera.custom_mode = "INTERNAL"
    program = bpy.data.texts.new("camera.osl")
    program.write("""shader pinhole(output point position=0, output vector direction=0,
                   output color throughput=1) {
        point p = camera_shader_raster_position();
        direction = normalize(vector(p.x-0.5,p.y-0.5,1.0));
    }""")
    camera.custom_shader = program
    scene.cycles.shading_system = True
    save("pinhole")
    weighted = program.as_string().replace("direction = normalize",
        "throughput = color(p.x, 1.0-p.y, .35+p.y*.25); direction = normalize")
    program.clear()
    program.write(weighted)
    save("weighted")
    program.write("\n#include \"untrusted.h\"\n")
    save("refused")
    scene.cycles.shading_system = False
    camera.type = "PERSP"
    # The second repetition must retain the array offset in Generated,
    # even with custom texture space and an off-centre source object.
    location, scale = cube.location.copy(), cube.scale.copy()
    cube.location.x = -.62
    cube.scale *= .75
    repeat = cube.modifiers.new("Repeat", "ARRAY")
    repeat.count = 2
    repeat.relative_offset_displace.x = random.Random(seed ^ 0x4152).uniform(1.18, 1.39)
    cube.data.use_auto_texspace = False
    cube.data.texspace_size = (.75, .7, .8)
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(coordinates.outputs["Generated"], light.inputs[0])
    save("repeated")
    tree.nodes.remove(coordinates)
    cube.modifiers.remove(repeat)
    cube.data.use_auto_texspace = True
    cube.location, cube.scale = location, scale
    # A separate evaluated drawing with a seeded position over black.
    cube.hide_render = True
    bpy.ops.object.grease_pencil_add(type="EMPTY")
    ink = bpy.context.object
    layer = ink.data.layers[0]
    layer.use_lights = False
    drawing = (layer.current_frame() or layer.frames.new(scene.frame_current)).drawing
    drawing.add_strokes([4])
    stroke = drawing.strokes[0]
    stroke.cyclic = True
    offset = random.Random(seed ^ 0x4750).uniform(-.25, .25)
    for point, (x, y) in zip(stroke.points, ((-1,-1), (1,-1), (1,1), (-1,1))):
        point.position = (.6*x + offset, .6*y, 0)
        point.radius = .03
    style = ink.material_slots[0].material.grease_pencil
    style.fill_color = (.8, .2, .1, 1)
    style.color = (.8, .2, .1, 1)
    save("outline")
    stroke.fill_id = 1
    save("drawing")
    style.fill_style = "GRADIENT"
    stops = style.gradient.elements
    stops[0].color = (.08, .25, .88, 1)
    stops[-1].color = (.95, .18, .04, 1)
    style.texture_offset = (-.5, -.5)
    style.texture_scale = (1.2, 1.2)
    style.texture_angle = random.Random(seed ^ 0x4751).uniform(-.12, .12)
    save("gradient")
    bpy.data.objects.remove(ink, do_unlink=True)
    cube.hide_render = False
    scene.camera = None
    bpy.ops.object.select_all(action="DESELECT")
    cube.select_set(True)
    bpy.context.view_layer.objects.active = cube
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = rng.uniform(.25, .75)
    tree.links.new(bsdf.outputs[0], out.inputs[0])
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = bpy.data.images.new("Map", width=32, height=32)
    tree.nodes.active = target
    r.bake.margin = 0
    r.bake.margin_type = "EXTEND"
    r.bake.use_clear = True
    scene.cycles.bake_type = "ROUGHNESS"
    save("bake")


def read(path):
    header, size, scale, rgb = path.read_bytes().split(b"\n", 3)
    assert (header, size, scale) == (b"PF", b"32 32", b"-1.0")
    values = struct.unpack("<3072f", rgb)
    assert all(map(math.isfinite, values))
    return values


def check(folder, args):
    def run(*cmd):
        with (folder / "run.log").open("ab") as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=stream, timeout=300)

    cmd = [args.blender, "-b", "--factory-startup", "-Y", "--offline-mode", "-t", "2",
           "--python-exit-code", "1", "-P"]
    run(*cmd, __file__, "--", folder, str(args.seed))
    for name in ("refused", "layers", "bake", "pinhole", "weighted", "repeated", "outline", "drawing", "gradient"):
        dest = folder / name
        run(*cmd, ROOT / "tools/blender/corpus.py", "--", folder / (name + ".blend"), dest,
            "--root", folder, "--size", "32", "--spp", "32", "--depth", "9", "--seed", str(args.seed),
            *(["--aux"] if name == "layers" else []))
        meta = json.loads((dest / "metadata.json").read_text())
        if name == "refused":
            assert meta["status"] == "unsupported" and not (dest / "cycles.pfm").exists(), meta
            continue
        assert meta["status"] == "ok", meta
        assert len(meta["outputs"]) == (4 if name == "layers" else 1)
        images = {}
        for i, output in enumerate(meta["outputs"]):
            case = dest / f"output-{i}" if i else dest
            for channel in (("combined", "normal", "alpha") if name == "layers" else ("combined",)):
                suffix = "" if channel == "combined" else "-" + channel
                ref = read(case / ("cycles" + suffix + ".pfm"))
                path = case / ("br" + suffix + ".pfm")
                run(args.exe, "--pass", channel, case / "scene.br", path, "32", "32", "32", "9", str(args.seed))
                got = read(path)
                error = math.dist(got, ref) / math.sqrt(len(ref))
                limit = .02 + .2 * math.hypot(*ref) / math.sqrt(len(ref))
                print(name, i, channel, error, limit, flush=True)
                assert error <= limit, (name, output, channel, error, limit)
                if channel == "combined":
                    images[output["layer"], output["view"]] = got
        if name == "layers":
            assert all(max(images["No solids", eye]) == 0 for eye in ("left", "right"))
            visible = [img for (layer, _), img in images.items() if layer != "No solids"]
            assert len(visible) == 2 and math.dist(*visible) > 1
        elif name == "repeated":
            assert max(next(iter(images.values()))[0::3]) > 1.25
        else:
            assert max(next(iter(images.values()))) > .2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exe")
    parser.add_argument("--seed", type=int, default=595210)
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            check(Path(tmp), args)
        except Exception:
            root = Path(os.environ.get("ARTIFACTS") or "build/blackbox-failures")
            root.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dest = failure_dir(root, f"render-jobs-{args.seed}-")
            shutil.copytree(tmp, dest, dirs_exist_ok=True)
            print("Replay", shlex.join([sys.executable, *sys.argv]), "saved", dest)
            raise


if __name__ == "__main__":
    if "--" in sys.argv:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
