"""Seeded texture and color graphs against Blender 5.3 linear emission tiles."""
import argparse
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
SEED = 28171
SIZE = 8


def create(folder, seed):
    import bpy

    rng = random.Random(seed)
    scene = bpy.context.scene
    scene.world = None
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    scene.camera.location = (0, 0, 2)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.lens = scene.camera.data.sensor_width = 36
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = SIZE
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.seed, scene.cycles.samples = seed, 4

    for i in range(SIZE**2):
        row, col = divmod(i, SIZE)
        bpy.ops.mesh.primitive_plane_add(size=.25, location=(col/4-.875, row/4-.875, 0))
        mat = bpy.data.materials.new(f"Pattern{i:02}")
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new
        emission = new("ShaderNodeEmission")
        link(emission.outputs[0], new("ShaderNodeOutputMaterial").inputs["Surface"])
        src = new("ShaderNodeCombineXYZ")
        for s in src.inputs:
            s.default_value = rng.randrange(-12, 19)/16
        vector = src.outputs[0]

        if row < 5:
            tex = new("ShaderNodeTex" + ("Gradient", "Checker", "Brick", "Magic", "WhiteNoise")[row])
            if row == 0:
                tex.gradient_type = ("LINEAR", "QUADRATIC", "EASING", "DIAGONAL", "RADIAL",
                                     "QUADRATIC_SPHERE", "SPHERICAL", "EASING")[col]
                if col >= 5:
                    for j, s in enumerate(src.inputs):
                        s.default_value = (j+1)/8
            if row in (1, 2):
                tex.inputs["Color1"].default_value = (.75, .1, .45, 1)
                tex.inputs["Color2"].default_value = (.125, .625, .9, 1)
                tex.inputs["Scale"].default_value = 1.61
            if row == 2:
                tex.offset_frequency, tex.squash_frequency = 2, 3
                tex.squash, tex.offset = .7, .33
                tex.inputs["Mortar Size"].default_value = .075
                tex.inputs["Mortar Smooth"].default_value = .9
                tex.inputs["Bias"].default_value = -.125
            if row == 3:
                tex.turbulence_depth = (0, 1, 2, 3, 4, 5, 8, 10)[col]
                tex.inputs["Distortion"].default_value = .75
            if row == 4:
                tex.noise_dimensions = f"{1+col//2}D"
                tex.inputs[1].default_value = -1.25
            if row == 4 and col == 5:
                tex.inputs["Vector"].default_value = (.75, -.125, .5)
            elif row != 4 or col >= 2:
                link(vector, tex.inputs["Vector"])
            output = tex.outputs["Color" if col%2 == 0 else "Value" if row == 4 else "Fac"]
        elif row == 5:
            rgb = new("ShaderNodeRGB")
            rgb.outputs[0].default_value = (.12, .375, .81, 1)
            invert = new("ShaderNodeInvert")
            link(rgb.outputs[0], invert.inputs["Color"])
            invert.inputs[0].default_value = col/8
            gamma = new("ShaderNodeGamma")
            link(invert.outputs[0], gamma.inputs[0])
            gamma.inputs[1].default_value = .5 + col/4
            bright = new("ShaderNodeBrightContrast")
            link(gamma.outputs[0], bright.inputs[0])
            bright.inputs[1].default_value = .125
            bright.inputs[2].default_value = .4
            bw = new("ShaderNodeRGBToBW")
            link(bright.outputs[0], bw.inputs[0])
            separate = new("ShaderNodeSeparateColor")
            link(bright.outputs[0], separate.inputs[0])
            clamp = new("ShaderNodeClamp")
            link(separate.outputs[1], clamp.inputs[0])
            clamp.inputs[1].default_value = .4
            mix = new("ShaderNodeMix")
            link(clamp.outputs[0], mix.inputs[0])
            link(bw.outputs[0], mix.inputs[2])
            link(separate.outputs[2], mix.inputs[3])
            output = mix.outputs[0]
        elif row == 6:
            rotate = new("ShaderNodeVectorRotate")
            rotate.rotation_type = ("X_AXIS", "Y_AXIS", "AXIS_ANGLE", "EULER_XYZ")[col//2]
            rotate.invert = bool(col%2)
            rotate.inputs[3].default_value = .57
            rotate.inputs[2].default_value = (.5, -.75, 1)
            rotate.inputs[4].default_value = (.1, .4, -.75)
            rotate.inputs["Center"].default_value = (.5, .3, .2)
            link(vector, rotate.inputs[0])
            transform = new("ShaderNodeVectorTransform")
            transform.vector_type = "POINT"
            transform.convert_from, transform.convert_to = "OBJECT", "WORLD"
            link(rotate.outputs[0], transform.inputs["Vector"])
            output = transform.outputs[0]
        else:
            normal = new("ShaderNodeNormal")
            normal.outputs[0].default_value = (.48, .64, .6)
            link(vector, normal.inputs[0])
            output = normal.outputs[col%2]
        link(output, emission.inputs["Color"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "patterns.blend"))
    r.filepath = str(folder / "patterns.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath, check_existing=False)
    pixels = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
    (folder / "cycles.rgb").write_bytes(struct.pack("<192f", *pixels))

    # A shared UV field drives a discontinuous mask, a smoothly changing
    # mortar size and a second texture used as a brick color.
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=2)
    mat = bpy.data.materials.new("PatternField")
    mat.use_nodes = True
    bpy.context.object.data.materials.append(mat)
    tree = mat.node_tree
    tree.nodes.clear()
    new, link = tree.nodes.new, tree.links.new
    emission = new("ShaderNodeEmission")
    link(emission.outputs[0], new("ShaderNodeOutputMaterial").inputs["Surface"])
    uv = new("ShaderNodeTexCoord").outputs["UV"]
    gradient = new("ShaderNodeTexGradient")
    gradient.gradient_type = "DIAGONAL"
    link(uv, gradient.inputs[0])
    amount = new("ShaderNodeMath")
    amount.operation = "MULTIPLY"
    amount.inputs[1].default_value = .06
    link(gradient.outputs["Fac"], amount.inputs[0])
    magic = new("ShaderNodeTexMagic")
    magic.inputs["Scale"].default_value = 1.375
    link(uv, magic.inputs[0])
    checker = new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = 4
    link(uv, checker.inputs[0])
    link(magic.outputs["Color"], checker.inputs["Color1"])
    link(gradient.outputs["Color"], checker.inputs["Color2"])
    brick = new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 1.25
    brick.inputs["Mortar Smooth"].default_value = .7
    link(uv, brick.inputs[0])
    link(amount.outputs[0], brick.inputs["Mortar Size"])
    link(checker.outputs["Color"], brick.inputs["Color1"])
    link(magic.outputs["Color"], brick.inputs["Color2"])
    link(brick.outputs["Color"], emission.inputs["Color"])
    scene.cycles.samples = 1024
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "field.blend"))
    r.filepath = str(folder / "field.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath, check_existing=False)
    pixels = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
    (folder / "field.rgb").write_bytes(struct.pack("<192f", *pixels))


    # Paired transforms of the same generated coordinates should give the
    # same linear image when stored in the texture or in a Mapping node.
    tree.nodes.clear()
    source = new("ShaderNodeTexCoord").outputs["UV"]
    emit = new("ShaderNodeEmission")
    link(emit.outputs[0], new("ShaderNodeOutputMaterial").inputs["Surface"])
    combine = new("ShaderNodeCombineXYZ")
    link(combine.outputs[0], emit.inputs["Color"])
    for kind, mode, dst in zip(("Gradient", "Noise", "Magic"), ("POINT", "VECTOR", "TEXTURE"), combine.inputs):
        tex = new("ShaderNodeTex"+kind)
        mapping = tex.texture_mapping
        mapping.vector_type = mode
        mapping.translation = (.19, .12, .23)
        mapping.rotation = (.06, -.15, .32)
        mapping.scale = (.82, 1.15, .96)
        link(source, tex.inputs["Vector"])
        link(tex.outputs["Fac"], dst)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "embedded.blend"))
    r.filepath = str(folder / "embedded.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
    (folder / "embedded.rgb").write_bytes(struct.pack("<192f", *(v for i, v in enumerate(pixels) if i%4 != 3)))
    # Force a visible difference if clipping is applied. Blender 5.3
    # leaves these switches out of its Cycles node translation.
    textures = [n for n in tree.nodes if n.type in {"TEX_GRADIENT", "TEX_NOISE", "TEX_MAGIC"}]
    for tex in textures:
        mapping = tex.texture_mapping
        mapping.use_min = mapping.use_max = True
        mapping.min = (.41, .42, .43)
        mapping.max = (.42, .43, .44)
        mapping.mapping_x, mapping.mapping_y, mapping.mapping_z = "Y", "NONE", "X"
        if tex.type == "TEX_NOISE":
            mapping.vector_type = "NORMAL"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "axes.blend"))
    r.filepath = str(folder / "axes.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
    (folder / "axes.rgb").write_bytes(struct.pack("<192f", *(v for i, v in enumerate(pixels) if i%4 != 3)))
    for tex in textures:
        mapping = tex.texture_mapping
        mapping.use_min = mapping.use_max = False
        mapping.mapping_x, mapping.mapping_y, mapping.mapping_z = "X", "Y", "Z"
        if tex.type == "TEX_NOISE":
            mapping.vector_type = "VECTOR"
    for tex in [n for n in tree.nodes if n.type in {"TEX_GRADIENT", "TEX_NOISE", "TEX_MAGIC"}]:
        mapping = tex.texture_mapping
        explicit = new("ShaderNodeMapping")
        explicit.vector_type = mapping.vector_type
        for socket, attr, default in (("Location", "translation", (0,)*3), ("Rotation", "rotation", (0,)*3),
                                      ("Scale", "scale", (1,)*3)):
            if socket in explicit.inputs:
                explicit.inputs[socket].default_value = getattr(mapping, attr)
            setattr(mapping, attr, default)
        mapping.vector_type = "POINT"
        link(source, explicit.inputs["Vector"])
        link(explicit.outputs[0], tex.inputs["Vector"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "explicit.blend"))


def check(args, folder):
    from cycles_parity import read_pfm

    def run(name, *cmd):
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        log = result.stdout + result.stderr
        (folder / (name + ".log")).write_text(shlex.join(map(str, cmd)) + "\n" + log)
        assert result.returncode == 0, log[-1500:]
        return log

    blender = [args.blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    scene, frame = folder / "patterns.br", folder / "patterns.pfm"
    run("cycles", *blender, "-P", __file__, "--", folder, str(args.seed))
    log = run("export", *blender, scene.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py", "--", scene)
    assert "warning: material Pattern" not in log, log[-2000:]
    run("render", args.exe, scene, frame, "8", "8", "4", "1", str(args.seed))
    got = [v for p in read_pfm(frame, SIZE, SIZE) for v in p]
    target = struct.unpack("<192f", (folder / "cycles.rgb").read_bytes())
    # Row 6 feeds transformed vectors. Keep the original clipped-color
    # comparison as a second CLI render using the same graph.
    assert max(abs(got[i]-target[i]) for i in range(6*24, 7*24)) < .00025
    clipped = folder / "clipped.br"
    clipped.write_text(scene.read_text().replace(" emission_vector ", " emission_color "))
    run("clipped", args.exe, clipped, frame, "8", "8", "4", "1", str(args.seed))
    got = [v for p in read_pfm(frame, SIZE, SIZE) for v in p]
    errors = [abs(a-max(0, b)) for a, b in zip(got, target, strict=True)]
    for row in range(SIZE):
        i = max(range(row*24, row*24+24), key=errors.__getitem__)
        print("patterns", row, "max absolute Cycles error", errors[i])
        assert errors[i] < .00025, (i//3, i%3, got[i], target[i])

    scene, frame = folder / "field.br", folder / "field.pfm"
    log = run("export-field", *blender, scene.with_suffix(".blend"), "-P",
              ROOT / "tools/export_blender.py", "--", scene)
    assert "warning: material PatternField" not in log, log[-2000:]
    run("render-field", args.exe, scene, frame, "8", "8", "1024", "1", str(args.seed))
    got = [v for p in read_pfm(frame, SIZE, SIZE) for v in p]
    target = struct.unpack("<192f", (folder / "field.rgb").read_bytes())
    errors = [abs(a-b) for a, b in zip(got, target, strict=True)]
    assert max(target) - min(target) > .35
    print("pattern field MAE", sum(errors)/len(errors), "maximum", max(errors))
    assert sum(errors)/len(errors) < .004 and max(errors) < .025

    scene = folder / "axes.br"
    log = run("export-axes", *blender, scene.with_suffix(".blend"), "-P",
              ROOT / "tools/export_blender.py", "--", scene)
    assert "warning: material PatternField" not in log, log[-2000:]
    run("render-axes", args.exe, scene, frame, "8", "8", "1024", "1", str(args.seed))
    got = [v for p in read_pfm(frame, SIZE, SIZE) for v in p]
    target = struct.unpack("<192f", (folder / "axes.rgb").read_bytes())
    assert max(target[::3]) - min(target[::3]) > .4
    errors = [abs(a-b) for a, b in zip(got, target, strict=True)]
    print("embedded axes MAE", sum(errors)/len(errors), "maximum", max(errors))
    assert sum(errors)/len(errors) < .004 and max(errors) < .025

    target = struct.unpack("<192f", (folder / "embedded.rgb").read_bytes())
    frames = []
    for name in ("embedded", "explicit"):
        scene = folder / f"{name}.br"
        log = run("export-"+name, *blender, scene.with_suffix(".blend"), "-P",
                  ROOT / "tools/export_blender.py", "--", scene)
        assert "warning: material PatternField" not in log, log[-2000:]
        run("render-"+name, args.exe, scene, frame, "8", "8", "1024", "1", str(args.seed))
        frames.append([v for p in read_pfm(frame, SIZE, SIZE) for v in p])
    assert max(abs(a-b) for a,b in zip(*frames)) < .0001
    errors = [abs(a-b) for a, b in zip(frames[0], target, strict=True)]
    print("embedded mapping MAE", sum(errors)/len(errors), "maximum", max(errors))
    assert sum(errors)/len(errors) < .004 and max(errors) < .025


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--artifacts", type=Path, default=Path("build/blackbox-failures"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            check(args, Path(tmp))
        except Exception:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            out = failure_dir(args.artifacts, f"shader-patterns-{args.seed}-")
            shutil.copytree(tmp, out, dirs_exist_ok=True)
            print(f"artifacts {out}\nreplay {shlex.join([sys.executable, *sys.argv])}", file=sys.stderr)
            raise


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
