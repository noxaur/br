"""Blender Bump of 3D Noise heights, alone and layered over Normal Maps, compared with Cycles.

  python3 tests/layered_bump.py [build/br build/br-metal build/br-cuda ...]
      [--cases plain,normal,bump,...] [--baseline NEW=OLD ...] [--spp N] [--ref-spp N]

The supported Bump height is a normalized 3D fBM Noise Texture Fac on Texture Coordinate Object; image
heights are out of scope. Every case renders the same tilted, nonuniformly scaled quad and world, in a
wide view lit from near the normal or (close) a long-lens view lit at 75 degrees:
  plain          no Normal input                                                     (control)
  normal         tangent Normal Map (constant tilt) -> Diffuse Normal                (control)
  object_normal  object-space Normal Map, Strength <- corner attribute Relief        (control, close)
  layered_zero   Bump Strength 0 over the tangent Normal Map; Cycles equals `normal` (control)
  bump           Bump(Height <- Noise scale 4), Normal unlinked
  layered        Bump(Normal <- tangent Normal Map, Height <- Noise scale 4)
  layered_invert layered with Invert on
  steel          Liberty Prime Weathered steel: Bump(Normal <- object_normal, Height <- Noise scale 148
                 detail 2 roughness .65), strength .33, distance .0015, filter width .1   (close)

Gates, per selected case and executable: surface relative L2 against Cycles stays under the framing's
tolerance, and in Cycles each effect differs by at least --separation times that tolerance from the
image that drops its Bump (and, for Invert, from `layered`), so a renderer that ignores Bump or Invert
cannot pass. The exported scenes must carry bump records exactly on the effect cases. Linear and BVH renders
on GPUs must match byte for byte. --baseline NEW=OLD renders the controls with both binaries on scenes
exported by this checkout and requires identical bytes. The controls alone pass on a renderer without Bump:
  python3 tests/layered_bump.py build/br --cases plain,normal,object_normal,layered_zero --baseline build/br=OLD/br
Scenes are generated in build/layered_bump; set BLENDER to choose the Blender executable.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("build/layered_bump").resolve()
W, H = 160, 120
CONTROLS = ("plain", "normal", "object_normal", "layered_zero")
# Images Cycles must differ from: the case with its Bump dropped and, for Invert, with Invert ignored.
EFFECTS = {"bump": ("plain",), "layered": ("normal",), "layered_invert": ("normal", "layered"),
           "steel": ("object_normal",)}
# Bump and Noise parameters; Lacunarity 2 and Distortion 0 everywhere, as the exporter requires.
COARSE = dict(strength=.8, distance=.25, width=.1, scale=4, detail=2, rough=.5)
STEEL = dict(strength=.33, distance=.0015, width=.1, scale=148, detail=2, rough=.65)
TILT = (.72, .5, .88)       # tangent-space color tilting toward +T, clearly off the base normal
OBJECT_TILT = (.62, .45, .9)  # object-space color, about 15 degrees off the quad's +Z
RELIEF = (.2, 1.3, .7, 1)   # per-corner object Normal Map strength, as Liberty Prime drives it
# Scale 148 Noise is finer than a pixel in the full view, so steel and its control use a long lens
# that resolves a few pixels per Noise cell. The panel fills that frame.
CLOSE = ("object_normal", "steel")
# Surface relative L2 tolerance against Cycles per framing, several times the measured CPU error at
# 512/1024 spp (about .0006 wide and .0001 close) and a small fraction of every Cycles effect.
TOLERANCE = dict(wide=.004, close=.002)


def packed(name, rgb):
    """Pack a 2x2 constant Non-Color image."""
    import bpy

    image = bpy.data.images.new(name, 2, 2)
    image.colorspace_settings.name = "Non-Color"
    image.pixels[:] = [*rgb, 1] * 4
    image.filepath_raw = str(ROOT / (name + ".png"))
    image.file_format = "PNG"
    image.save()
    loaded = bpy.data.images.load(image.filepath_raw)
    loaded.colorspace_settings.name = "Non-Color"
    loaded.pack()
    Path(image.filepath_raw).unlink()
    return loaded


def normal_map(tree, case):
    import bpy

    image = tree.nodes.new("ShaderNodeTexImage")
    image.interpolation = "Closest"
    node = tree.nodes.new("ShaderNodeNormalMap")
    if case in ("object_normal", "steel"):
        image.image = packed("object_tilt", OBJECT_TILT)
        node.space = "OBJECT"
        relief = tree.nodes.new("ShaderNodeAttribute")
        relief.attribute_type, relief.attribute_name = "GEOMETRY", "Relief"
        tree.links.new(relief.outputs["Fac"], node.inputs["Strength"])
    else:
        image.image = packed("tilt", TILT)
        node.space = "TANGENT"
    tree.links.new(image.outputs["Color"], node.inputs["Color"])
    return node


def bump_node(tree, case):
    p = STEEL if case == "steel" else COARSE
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0 if case == "layered_zero" else p["strength"]
    bump.inputs["Distance"].default_value = p["distance"]
    bump.inputs["Filter Width"].default_value = p["width"]
    bump.invert = case == "layered_invert"
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions, noise.noise_type, noise.normalize = "3D", "FBM", True
    for k, v in (("Scale", p["scale"]), ("Detail", p["detail"]), ("Roughness", p["rough"]),
                 ("Lacunarity", 2), ("Distortion", 0)):
        noise.inputs[k].default_value = v
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Object"], noise.inputs["Vector"])
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    return bump


def generate(case, spp):
    import bpy
    from mathutils import Vector
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (.06, .06, .06, 1)
    scene.world = world
    bpy.ops.object.camera_add(location=(.3, -.2, 5) if case in CLOSE else (0, 0, 5))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 400 if case in CLOSE else 50
    mesh = bpy.data.meshes.new("panel")
    mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for loop, co in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop.uv = co
    mesh.attributes.new("Relief", "FLOAT", "CORNER").data.foreach_set("value", RELIEF)
    panel = bpy.data.objects.new("panel", mesh)
    scene.collection.objects.link(panel)
    # Tilted toward the light with nonuniform scale so world dP/du and dP/dv differ and object-space
    # Noise coordinates are not world coordinates.
    panel.scale = (1.5, 1.1, 1)
    panel.rotation_euler = (.45, -.3, .25)
    location = Vector((1.2, -.6, 3.5))
    if case in CLOSE:
        # A grazing light, 75 degrees off the panel normal at the framed point, so that the small
        # steel tilts change the diffuse image measurably.
        bpy.context.view_layer.update()
        n = (panel.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        eye = scene.camera.location
        target = eye - Vector((0, 0, eye.dot(n) / n.z))
        side = Vector((1, -.5, 0))
        side = (side - side.dot(n) * n).normalized()
        location = target + 3 * (math.cos(math.radians(75)) * n + math.sin(math.radians(75)) * side)
    bpy.ops.object.light_add(type="POINT", location=location)
    light = bpy.context.object.data
    light.energy, light.shadow_soft_size = 1200 if case in CLOSE else 450, 0

    mat = bpy.data.materials.new(case)
    mesh.materials.append(mat)
    tree = mat.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (.7, .7, .7, 1)
    tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    normal = None if case in ("plain", "bump") else normal_map(tree, case)
    if case in ("normal", "object_normal"):
        tree.links.new(normal.outputs[0], diffuse.inputs["Normal"])
    elif case != "plain":
        bump = bump_node(tree, case)
        if normal:
            tree.links.new(normal.outputs[0], bump.inputs["Normal"])
        tree.links.new(bump.outputs[0], diffuse.inputs["Normal"])

    scene.render.filepath = str(ROOT / (case + ".exr"))
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / (case + ".blend")))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    np.save(ROOT / (case + ".npy"), np.array(image.pixels[:], np.float32).reshape(H, W, 4)[:, :, :3])
    (ROOT / (case + ".json")).write_text(json.dumps(dict(key=key(spp), blender=bpy.app.version_string)))


def key(spp):
    return "%d %s" % (spp, hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def prepare(case, ref_spp, blender):
    """Render the Cycles reference (cached per spp and script) and export the scene with this checkout."""
    meta = ROOT / (case + ".json")
    if not meta.exists() or json.loads(meta.read_text()).get("key") != key(ref_spp):
        result = subprocess.run([blender, "-b", "-t", "8", "--python-exit-code", "1", "-P", __file__, "--",
                                 case, str(ref_spp)], capture_output=True, text=True)
        assert result.returncode == 0, "Cycles reference %s failed:\n%s" % (case, result.stderr[-4000:])
    scene = ROOT / (case + ".br")
    result = subprocess.run([blender, "-b", ROOT / (case + ".blend"), "--python-exit-code", "1",
                             "-P", "tools/export_blender.py", "--", scene], check=True, capture_output=True, text=True)
    lines = scene.read_text().splitlines()
    bumps = sum(" bump " in line for line in lines if line.startswith("tri "))
    expected = 0 if case in CONTROLS else 2
    assert bumps == expected, "%s: %d bump records, expected %d\n%s" % (case, bumps, expected, result.stderr)
    return scene


def modes(exe):
    return ("auto",) if Path(exe).name == "br" else ("linear", "bvh")


def render(exe, scene, out, mode, spp):
    env = dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode)
    result = subprocess.run([exe, scene, out, str(W), str(H), str(spp), "4", "37"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, "%s %s failed:\n%s" % (exe, scene, result.stderr)
    return out.read_bytes()


def main():
    import numpy as np
    from verify import read

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exes", nargs="*", default=["build/br"])
    parser.add_argument("--cases", default=",".join(CONTROLS + tuple(EFFECTS)))
    parser.add_argument("--baseline", action="append", default=[], metavar="NEW=OLD")
    parser.add_argument("--spp", type=int, default=512)
    parser.add_argument("--ref-spp", type=int, default=1024)
    parser.add_argument("--separation", type=float, default=8, help="minimum Cycles effect / case tolerance")
    args = parser.parse_args()
    cases = [c for c in args.cases.split(",") if c]
    unknown = set(cases) - set(CONTROLS) - set(EFFECTS)
    assert not unknown, "unknown cases %s" % sorted(unknown)
    pairs = [b.split("=", 1) for b in args.baseline]
    blender = os.environ.get("BLENDER", "blender")
    ROOT.mkdir(parents=True, exist_ok=True)

    needed = set(cases) | {d for c in cases if c in EFFECTS for d in EFFECTS[c]} | {"plain"}
    scenes, refs = {}, {}
    for case in sorted(needed):
        scenes[case] = prepare(case, args.ref_spp, blender)
        refs[case] = np.load(ROOT / (case + ".npy"))
    # Surface mask per framing: quad pixels, brighter than the constant world.
    masks = {c: refs["object_normal" if c in CLOSE else "plain"].mean(-1) > .07 for c in needed}

    def rel(x, y, case):
        mask = masks[case]
        return float(np.linalg.norm((x - y)[mask]) / np.linalg.norm(y[mask]))
    failures = []
    if "layered_zero" in cases:
        # Cycles returns the Normal input for Strength 0, so this only measures reference noise.
        print("layered_zero Cycles vs normal", round(rel(refs["normal"], refs["layered_zero"], "normal"), 5))
    for case in cases:
        tolerance = TOLERANCE["close" if case in CLOSE else "wide"]
        if case in EFFECTS:
            for other in EFFECTS[case]:
                effect = rel(refs[other], refs[case], case)
                print(case, "Cycles vs", other, round(effect, 4), "= %.1f x tolerance" % (effect / tolerance), flush=True)
                if effect < args.separation * tolerance:
                    failures.append("%s: Cycles differs from %s by %.4f, under %g x tolerance %g" % (
                        case, other, effect, args.separation, tolerance))
        for exe in args.exes:
            previous = None
            for mode in modes(exe):
                out = ROOT / ("%s.%s.pfm" % (case, Path(exe).name))
                image = render(exe, scenes[case], out, mode, args.spp)
                error = rel(np.array(read(out, W, H)).reshape(H, W, 3), refs[case], case)
                print(exe, mode, case, "surface relative L2", round(error, 5), flush=True)
                if not error < tolerance:
                    failures.append("%s %s %s: %.5f >= %g" % (exe, mode, case, error, tolerance))
                if previous not in (None, image):
                    failures.append("%s %s: linear and BVH bytes differ" % (exe, case))
                previous = image
    for case in [c for c in cases if c in CONTROLS]:
        for new, old in pairs:
            for mode in modes(new):
                a = render(new, scenes[case], ROOT / "new.pfm", mode, 16)
                b = render(old, scenes[case], ROOT / "old.pfm", mode, 16)
                print(new, old, mode, case, "identical" if a == b else "DIFFERENT", flush=True)
                if a != b:
                    failures.append("%s %s %s: bytes differ from %s" % (new, mode, case, old))
    assert not failures, "\n".join(failures)
    print("layered bump checks passed", flush=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        generate(sys.argv[-2], int(sys.argv[-1]))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        main()
