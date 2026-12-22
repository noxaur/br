"""Live Cycles and public exporter controls for composed, shared and unsupported links."""
import argparse
import math
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SEED = 7293
FALLBACKS = ("BsdfAnisotropic", "BsdfHair", "BsdfHairPrincipled", "BsdfMetallic", "BsdfRefraction",
             "BsdfSheen", "BsdfToon", "BsdfTranslucent", "BsdfTransparent", "Holdout",
             "SubsurfaceScattering", "AddShader", "MixShader", "BsdfRayPortal")


def math_cases():
    a, b = (-2.25, -.5, 2.25), (2, 0, -2)
    for vector in (False, True):
        for op in ("FLOOR", "CEIL", "SINE", "COSINE", "MODULO", "POWER"):
            yield op, vector, a, b
        yield "FRACTION" if vector else "FRACT", vector, a, b
        yield "POWER", vector, (-2, -2, -2), (3, .5, -3)
        yield "POWER", vector, (0, 0, -2), (-1, 0, 1.9999999)
        yield "POWER", vector, (-1, -2, -2), (-.5, 2.00001, 3.000001)
    for op in ("SQRT", "FLOORED_MODULO", "PINGPONG", "TRUNC", "LESS_THAN", "GREATER_THAN"):
        yield op, False, a, b
    yield "COMPARE", False, (1, 2, 0), (1, 2.25, 2 ** -24)
    for op in ("LENGTH", "DISTANCE", "NORMALIZE"):
        yield op, True, a, b


def create_math(folder):
    import bpy

    scene = bpy.context.scene
    scene.world = None
    for obj in list(scene.objects):
        if obj != scene.camera:
            bpy.data.objects.remove(obj, do_unlink=True)
    # Each material covers the center of a 3x3 tile in a six-by-six grid.
    scene.camera.location = (0, 0, 6)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.lens = scene.camera.data.sensor_width = 36
    for index, (op, vector, a, b) in enumerate(math_cases()):
        bpy.ops.mesh.primitive_plane_add(size=.9, location=(index % 6 - 2.5, index // 6 - 2.5, 0))
        mat = bpy.data.materials.new(f"Probe{index}")
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new
        sep = new("ShaderNodeSeparateXYZ")
        link(new("ShaderNodeNewGeometry").outputs["Position"], sep.inputs[0])
        # Position Z is zero, keeping operands dynamic. Bias the result to see negative values.
        if vector:
            source = new("ShaderNodeVectorMath")
            source.operation = "ADD"
            link(sep.outputs[2], source.inputs[0])
            source.inputs[1].default_value = a
            node = new("ShaderNodeVectorMath")
            node.operation = op
            link(source.outputs[0], node.inputs[0])
            node.inputs[1].default_value = b
        else:
            node = new("ShaderNodeCombineXYZ")
            for i in range(3):
                source = new("ShaderNodeMath")
                source.operation = "ADD"
                link(sep.outputs[2], source.inputs[0])
                source.inputs[1].default_value = a[i]
                scalar = new("ShaderNodeMath")
                scalar.operation = op
                link(source.outputs[0], scalar.inputs[0])
                scalar.inputs[1].default_value = b[i]
                if op == "COMPARE":
                    scalar.inputs[2].default_value = 0
                link(scalar.outputs[0], node.inputs[i])
        bias = new("ShaderNodeVectorMath")
        bias.operation = "ADD"
        link(node.outputs["Value" if op in ("LENGTH", "DISTANCE") else 0], bias.inputs[0])
        bias.inputs[1].default_value = (10, 10, 10)
        lamp = new("ShaderNodeEmission")
        link(bias.outputs[0], lamp.inputs[0])
        link(lamp.outputs[0], new("ShaderNodeOutputMaterial").inputs[0])
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = 18
    r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.filepath = str(folder / "math.exr")
    c = scene.cycles
    c.use_adaptive_sampling = c.use_denoising = False
    c.pixel_filter_type = "BOX"
    c.samples, c.seed = 1, SEED
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "math.blend"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath, check_existing=False)
    rgb = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
    (folder / "math.rgb").write_bytes(struct.pack("<972f", *rgb))


def create(folder):
    import bpy

    scene = bpy.context.scene
    scene.world = None
    for obj in list(scene.objects):
        if obj != scene.camera:
            bpy.data.objects.remove(obj, do_unlink=True)
    scene.camera.location = (0, 0, 2)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.lens = scene.camera.data.sensor_width = 36
    bpy.ops.object.light_add(type="SUN")
    light = bpy.context.object.data
    light.energy, light.angle = math.pi, 0

    # Only the translated diffuse plane is in view. The other objects exercise
    # binding reuse and failure isolation in the very same exported scene.
    for index, name in enumerate(("Field", "Shared", "Unsupported")):
        bpy.ops.mesh.primitive_plane_add(size=4, location=(index * 6, 0, .25))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new
        out = new("ShaderNodeOutputMaterial")
        shader = new("ShaderNodeBsdfPrincipled" if index else "ShaderNodeBsdfDiffuse")
        link(shader.outputs[0], out.inputs["Surface"])
        source = new("ShaderNodeNewGeometry")
        separate = new("ShaderNodeSeparateXYZ")
        link(source.outputs["Position"], separate.inputs[0])
        scale = new("ShaderNodeMath")
        scale.operation = "MULTIPLY_ADD"
        link(separate.outputs["X"], scale.inputs[0])
        scale.inputs[1].default_value = .5
        scale.inputs[2].default_value = .5
        scale.use_clamp = True
        if index:
            link(scale.outputs[0], shader.inputs["Metallic"])
            link(scale.outputs[0], shader.inputs["Roughness"])
        combine = new("ShaderNodeCombineXYZ")
        link(scale.outputs[0], combine.inputs[0])
        absolute = new("ShaderNodeMath")
        absolute.operation = "SINH" if name == "Unsupported" else "ABSOLUTE"
        link(separate.outputs["Y"], absolute.inputs[0])
        link(absolute.outputs[0], combine.inputs[1])
        link(separate.outputs["Z"], combine.inputs[2])
        mix = new("ShaderNodeMixRGB")
        link(scale.outputs[0], mix.inputs[0])
        link(combine.outputs[0], mix.inputs[1])
        mix.inputs[2].default_value = (.125, .625, .875, 1)
        reroute = new("NodeReroute")
        link(mix.outputs[0], reroute.inputs[0])
        base = shader.inputs["Base Color" if index else "Color"]
        base.default_value = (.375, .5, .125, 1)
        link(reroute.outputs[0], base)
        if index:
            link(reroute.outputs[0], shader.inputs["Emission Color"])
            link(scale.outputs[0], shader.inputs["Emission Strength"])
        else:
            field = tree, shader, scale, out

    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = 8
    r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.filepath = str(folder / "field.exr")
    c = scene.cycles
    c.use_adaptive_sampling = c.use_denoising = False
    c.pixel_filter_type = "BOX"
    c.samples, c.seed = 128, SEED
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "field.blend"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath, check_existing=False)
    rgb = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
    (folder / "cycles.rgb").write_bytes(struct.pack("<192f", *rgb))

    # Replace the visible diffuse closure by a pure emitter. The same
    # position ramp drives its HDR color and strength, through different sockets.
    tree, diffuse, scale, out = field
    tree.nodes.remove(diffuse)
    lamp = tree.nodes.new("ShaderNodeEmission")
    tint = tree.nodes.new("ShaderNodeVectorMath")
    tint.operation = "SCALE"
    tint.inputs[0].default_value = (.5, 2, 4)
    tree.links.new(scale.outputs[0], tint.inputs["Scale"])
    tree.links.new(tint.outputs[0], lamp.inputs["Color"])
    tree.links.new(scale.outputs[0], lamp.inputs["Strength"])
    tree.links.new(lamp.outputs[0], out.inputs["Surface"])
    r.filepath = str(folder / "lamp.exr")
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "lamp.blend"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath, check_existing=False)
    rgb = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
    (folder / "lamp.rgb").write_bytes(struct.pack("<192f", *rgb))

    # Share each material across objects. Renaming the node must not obscure its type.
    for index, kind in enumerate(FALLBACKS):
        mat = bpy.data.materials.new(f"Fallback{index}")
        mat.use_nodes = True
        mat.diffuse_color = (.25, .5, .75, 1)
        tree = mat.node_tree
        tree.nodes.clear()
        shader = tree.nodes.new("ShaderNode" + kind)
        shader.name = "Custom surface"
        if kind == "BsdfHairPrincipled":
            shader.model, shader.parametrization = "HUANG", "COLOR"
        if kind in {"BsdfTransparent", "BsdfAnisotropic", "BsdfSheen", "SubsurfaceScattering",
                    "BsdfToon", "BsdfTranslucent", "BsdfMetallic", "BsdfRefraction", "BsdfHair", "BsdfHairPrincipled", "BsdfRayPortal"}:
            # Unsupported live tint must still fall back once per shared material.
            ray = tree.nodes.new("ShaderNodeLightPath")
            unsupported = tree.nodes.new("ShaderNodeMath")
            unsupported.operation = "SINH"
            tree.links.new(ray.outputs["Is Singular Ray"], unsupported.inputs[0])
            if kind == "BsdfRefraction":
                shader.distribution = "BECKMANN"
            if kind == "BsdfMetallic":
                shader.fresnel_type = "F82"
                shader.inputs["Edge Tint"].default_value = (1, 1, 1, 1)
            tree.links.new(unsupported.outputs[0], shader.inputs["Base Color" if kind == "BsdfMetallic" else "Color"])
        if kind in {"MixShader", "AddShader"}:
            for socket in list(shader.inputs)[-2:]:
                branch = tree.nodes.new("ShaderNodeBsdfDiffuse")
                branch.inputs["Color"].default_value = (.125, .25, .375, 1)
                # A Roughness driven by an unsupported Math operation keeps the graph out of the
                # surface program subset, so the legacy fallback still applies.
                sinh = tree.nodes.new("ShaderNodeMath")
                sinh.operation = "SINH"
                sinh.inputs[0].default_value = .5
                tree.links.new(sinh.outputs[0], branch.inputs["Roughness"])
                tree.links.new(branch.outputs[0], socket)
        tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        for y in (0, 3):
            bpy.ops.mesh.primitive_plane_add(location=(20 + index * 3, y, 0))
            bpy.context.object.data.materials.append(mat)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "fallback.blend"))


def check(args, folder):
    from cycles_parity import read_pfm

    def run(name, cmd):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        (folder / (name + ".log")).write_text(shlex.join(map(str, cmd)) + "\n" + p.stdout + p.stderr)
        assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
        return p.stderr

    blender = [args.blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    run("cycles", [*blender, "-P", __file__, "--", folder])
    scene = folder / "math.br"
    err = run("math-export", [*blender, folder / "math.blend", "-P", ROOT / "tools/export_blender.py",
                              "--", scene])
    assert "material Probe" not in err, err
    frame = folder / "math.pfm"
    run("math-candidate", [args.exe, scene, frame, "18", "18", "1", "1", str(SEED)])
    pixels = read_pfm(frame, 18, 18)
    target = struct.unpack("<972f", (folder / "math.rgb").read_bytes())
    for i, case in enumerate(math_cases()):
        # Compare the center pixel of each 3x3 tile, away from silhouette jitter.
        n = (i // 6 * 3 + 1) * 18 + i % 6 * 3 + 1
        want = target[3*n:3*n+3]
        assert min(want) > 1 and max(abs(a-b) for a, b in zip(pixels[n], want)) < 2e-5, (
            case, pixels[n], want)

    scene = folder / "field.br"
    err = run("export", [*blender, folder / "field.blend", "-P", ROOT / "tools/export_blender.py",
                         "--", scene])
    assert any("Unsupported" in line and "SINH" in line and "using default value" in line
               for line in err.splitlines()), err
    assert not any("material Field:" in line or "material Shared:" in line for line in err.splitlines()), err
    records = [line.split() for line in scene.read_text().splitlines() if line.strip()]
    for name, expected in (("Field", {"base_color"}), ("Shared", {"base_color", "metallic", "roughness",
                                                               "emission_color", "emission_strength"}),
                           ("Unsupported", {"metallic", "roughness"})):
        mat, = [r for r in records if r[0] == "mat" and r[1].endswith("_" + name)]
        bindings = {r[2]: r[3] for r in records if r[:2] == ["bind", mat[1]]}
        assert set(bindings) == expected, (mat, bindings)
        if "metallic" in bindings:
            assert bindings["metallic"] == bindings["roughness"], bindings
        if name == "Shared":
            assert bindings["base_color"] == bindings["emission_color"], bindings
            assert bindings["metallic"] == bindings["emission_strength"], bindings
        if name == "Unsupported":
            assert "emission" not in mat and "ignoring emission" in err, (mat, err)
            assert list(map(float, mat[2:5])) == [.375, .5, .125], mat
    frame = folder / "field.pfm"
    run("candidate", [args.exe, scene, frame, "8", "8", "128", "2", str(SEED)])
    pixels = [v for p in read_pfm(frame, 8, 8) for v in p]
    target = struct.unpack("<192f", (folder / "cycles.rgb").read_bytes())
    assert max(target) - min(target) > .4, "Cycles field has insufficient contrast"
    # Box-filtered samples differ between engines. Compare each pixel, retaining
    # both the horizontal gradient and the two halves of the absolute Y field.
    for i, (got, want) in enumerate(zip(pixels, target, strict=True)):
        assert abs(got - want) < .025, (i // 3 % 8, i // 24, i % 3, got, want)

    scene = folder / "lamp.br"
    err = run("lamp-export", [*blender, folder / "lamp.blend", "-P", ROOT / "tools/export_blender.py",
                              "--", scene])
    assert "material Field:" not in err, err
    run("lamp-candidate", [args.exe, scene, frame, "8", "8", "128", "1", str(SEED)])
    pixels = [v for p in read_pfm(frame, 8, 8) for v in p]
    target = struct.unpack("<192f", (folder / "lamp.rgb").read_bytes())
    assert max(target) > 3
    for i, (got, want) in enumerate(zip(pixels, target, strict=True)):
        assert abs(got - want) < .06, (i // 3 % 8, i // 24, i % 3, got, want)

    scene = folder / "fallback.br"
    err = run("fallback-export", [*blender, folder / "fallback.blend", "-P", ROOT / "tools/export_blender.py",
                                  "--", scene])
    records = [line.split() for line in scene.read_text().splitlines() if line.startswith("mat ")]
    for index, kind in enumerate(FALLBACKS):
        name = f"Fallback{index}"
        warnings = [line for line in err.splitlines() if f"warning: material {name}:" in line]
        if kind == "Holdout":
            assert not warnings, warnings
            mat, = [r for r in records if r[1].endswith("_" + name)]
            assert any(line.startswith("node " + mat[1] + " ") and line.endswith(" closure_holdout")
                       for line in scene.read_text().splitlines())
            continue
        assert len(warnings) == 1, (kind, warnings)
        if kind in {"BsdfTransparent", "BsdfAnisotropic", "BsdfSheen", "SubsurfaceScattering",
                    "BsdfToon", "BsdfTranslucent", "BsdfMetallic", "BsdfRefraction", "BsdfHair", "BsdfHairPrincipled", "BsdfRayPortal"}:
            assert "SINH" in warnings[0], warnings
        if kind == "BsdfRayPortal":
            # Portal errors retain both closure context and the failed instruction.
            assert "unsupported Ray Portal graph" in warnings[0], warnings
        else:
            assert "Custom surface" in warnings[0] and "ShaderNode" + kind in warnings[0], warnings
            assert "fallback" in warnings[0], warnings
        mat, = [r for r in records if r[1].endswith("_" + name)]
        expected = [.125, .25, .375] if kind in {"MixShader", "AddShader"} else [.25, .5, .75]
        assert list(map(float, mat[2:])) == expected, mat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--artifacts", type=Path, default=Path("build/blackbox-failures"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            check(args, Path(tmp))
        except Exception:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            out = failure_dir(args.artifacts, f"shader-exports-{SEED}-")
            shutil.copytree(tmp, out, dirs_exist_ok=True)
            print(f"artifacts {out}\nreplay {shlex.join([sys.executable, *sys.argv])}", file=sys.stderr)
            raise


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-1]))
        create_math(Path(sys.argv[-1]))
    else:
        main()
