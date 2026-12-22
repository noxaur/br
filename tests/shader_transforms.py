"""Check composed Blender coordinate transforms, ranges and ramps in linear light."""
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
SEED = 8461
VALUES = (-.5, 0, .125, .25, .5, .625, 1, 1.5)
STOPS = ((.125, (1, 0, 0, .25)), (.5, (0, 1, 0, .75)), (1., (0, 0, 1, 1)))
BAD = {"Normal": "Mapping type NORMAL", "Linked": "linked Mapping Rotation",
       "Repeated": "coincident Color Ramp stops",
       "Spline": "Color Ramp RGB B_SPLINE"}


PROMOTED = ("Steps", "Hue", "Noise4D", "NoiseColor", "NoiseMode", "NoiseRaw", "NoiseLac", "NoiseLink")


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
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = 8
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.seed = SEED

    def reference(stem, samples):
        scene.cycles.samples = samples
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (stem + ".blend")))
        r.filepath = str(folder / (stem + ".exr"))
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        pixels = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
        (folder / (stem + ".rgb")).write_bytes(struct.pack("<192f", *pixels))

    def plane(name, x, y, size, diffuse=False):
        bpy.ops.mesh.primitive_plane_add(size=size, location=(x, y, 0))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        shader = tree.nodes.new("ShaderNodeBsdfDiffuse" if diffuse else "ShaderNodeEmission")
        tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        return tree.nodes.new, tree.links.new, shader.inputs["Color"]

    def ramp(new, mode):
        node = new("ShaderNodeValToRGB")
        cr = node.color_ramp
        cr.interpolation = mode
        cr.elements.new(.5)
        for element, (p, color) in zip(list(cr.elements), STOPS):
            element.position, element.color = p, color
        return node

    # A varying field through all three nodes, including linked transform
    # parameters and a spatially varying range bound.
    new, link, target = plane("Field", 0, 0, 4, True)
    field = bpy.context.object
    pos = new("ShaderNodeNewGeometry").outputs["Position"]
    m = new("ShaderNodeMapping")
    link(pos, m.inputs["Vector"])
    m.inputs["Rotation"].default_value = (.25, -.45, .7)
    for socket, vector in (("Location", (.25, .25, .125)), ("Scale", (-.75, 1.25, 2))):
        v = new("ShaderNodeCombineXYZ")
        for s, value in zip(v.inputs, vector):
            s.default_value = value
        link(v.outputs[0], m.inputs[socket])
    xyz = new("ShaderNodeSeparateXYZ")
    link(m.outputs[0], xyz.inputs[0])
    bounds = new("ShaderNodeSeparateXYZ")
    link(new("ShaderNodeTexCoord").outputs["UV"], bounds.inputs[0])
    remap = new("ShaderNodeMapRange")
    remap.inputs["From Min"].default_value = -1
    link(bounds.outputs[1], remap.inputs["From Max"])
    link(xyz.outputs[0], remap.inputs["Value"])
    cr = ramp(new, "LINEAR")
    link(remap.outputs[0], cr.inputs[0])
    link(cr.outputs[0], target)
    bpy.ops.object.light_add(type="SUN")
    bpy.context.object.data.energy, bpy.context.object.data.angle = math.pi, 0
    reference("field", 256)
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    bpy.data.objects.remove(field, do_unlink=True)

    # The same material on two translated instances. Red is the default
    # Generated noise, green a mapped, distorted field with linked inputs,
    # blue a Color Ramp applied to a remapped Fac.
    new, link, target = plane("Grain", -.5, 0, 2)
    left = bpy.context.object
    left.scale.x = .5
    right = left.copy()
    right.location.x = .5
    bpy.context.collection.objects.link(right)
    default = new("ShaderNodeTexNoise")
    coords = new("ShaderNodeTexCoord")
    mapping = new("ShaderNodeMapping")
    link(coords.outputs["Object"], mapping.inputs["Vector"])
    mapping.inputs["Location"].default_value = (.3, -.4, .25)
    mapping.inputs["Scale"].default_value = (.5, .25, .5)
    uv = new("ShaderNodeSeparateXYZ")
    link(coords.outputs["UV"], uv.inputs[0])
    noise = new("ShaderNodeTexNoise")
    link(mapping.outputs[0], noise.inputs["Vector"])
    scale = new("ShaderNodeMath")
    scale.operation = "SUBTRACT"
    link(uv.outputs[1], scale.inputs[0])
    scale.inputs[1].default_value = 3
    link(scale.outputs[0], noise.inputs["Scale"])
    link(default.outputs["Fac"], noise.inputs["Detail"])
    link(uv.outputs[0], noise.inputs["Roughness"])
    link(uv.outputs[1], noise.inputs["Distortion"])
    remap = new("ShaderNodeMapRange")
    link(noise.outputs["Fac"], remap.inputs[0])
    remap.inputs["From Min"].default_value = .33
    remap.inputs["From Max"].default_value = .65
    cr = new("ShaderNodeValToRGB")
    link(remap.outputs[0], cr.inputs[0])
    xyz = new("ShaderNodeCombineXYZ")
    for source, dest in zip((default.outputs["Fac"], noise.outputs["Fac"], cr.outputs[0]), xyz.inputs):
        link(source, dest)
    link(xyz.outputs[0], target)
    reference("grain", 1024)
    for obj in (left, right):
        bpy.data.objects.remove(obj, do_unlink=True)

    for row in range(8):
        for col, x in enumerate(VALUES):
            new, link, target = plane(f"Tile{row}{col}", col/4 - .875, row/4 - .875, .25)
            if row < 4:
                cr = ramp(new, ("LINEAR", "EASE", "CONSTANT", "LINEAR")[row])
                v = new("ShaderNodeValue")
                v.outputs[0].default_value = x
                link(v.outputs[0], cr.inputs[0])
                link(cr.outputs[1 if row == 3 else 0], target)
            elif row < 7:
                node = new("ShaderNodeMapRange")
                node.data_type = "FLOAT_VECTOR"
                node.interpolation_type = ("LINEAR", "SMOOTHSTEP", "SMOOTHERSTEP")[row - 4]
                node.clamp = row != 4
                for s, value in zip([s for s in node.inputs if s.enabled],
                                    [(x, x, x), (1, 0, .5), (0, 1, .5), (.5, 1, .25), (1.5, 0, 1)]):
                    s.default_value = value
                link(node.outputs["Vector"], target)
            else:
                m = new("ShaderNodeMapping")
                m.vector_type = "TEXTURE"
                m.inputs["Vector"].default_value = (x, .75, .5)
                m.inputs["Rotation"].default_value = (0, 0, math.pi/2)
                m.inputs["Scale"].default_value = (2, -1, 0)
                m.inputs["Location"].default_value = (-.5, .25, 0)
                vector = new("ShaderNodeMapping")
                vector.vector_type = "VECTOR"
                vector.inputs["Scale"].default_value = (2, .5, 1)
                link(m.outputs[0], vector.inputs["Vector"])
                link(vector.outputs[0], target)
    for index, name in enumerate((*BAD, *PROMOTED)):
        new, link, target = plane(name, 5 + index, 0, .25, True)
        target.default_value = (.125, .25, .375, 1)
        if name.startswith("Noise"):
            node = new("ShaderNodeTexNoise")
            if name == "Noise4D":
                node.noise_dimensions = "4D"
            elif name == "NoiseMode":
                node.noise_type = "RIDGED_MULTIFRACTAL"
            elif name == "NoiseRaw":
                node.normalize = False
            elif name == "NoiseLac":
                node.inputs["Lacunarity"].default_value = 3
            elif name == "NoiseLink":
                link(new("ShaderNodeValue").outputs[0], node.inputs["Lacunarity"])
            link(node.outputs["Color" if name == "NoiseColor" else "Fac"], target)
            continue
        if name in {"Normal", "Linked"}:
            node = new("ShaderNodeMapping")
            if name == "Normal":
                node.vector_type = "NORMAL"
            else:
                link(new("ShaderNodeCombineXYZ").outputs[0], node.inputs["Rotation"])
        elif name == "Steps":
            node = new("ShaderNodeMapRange")
            node.interpolation_type = "STEPPED"
        else:
            node = ramp(new, "B_SPLINE" if name == "Spline" else "LINEAR")
            if name == "Repeated":
                node.color_ramp.elements[0].position = .5
            if name == "Hue":
                node.color_ramp.color_mode = "HSV"
        link(node.outputs[0], target)
    reference("tiles", 4)
    for obj in list(scene.objects):
        if obj != scene.camera:
            bpy.data.objects.remove(obj, do_unlink=True)
    # Generated varies across a subdivided plane. The color socket feeds
    # Surface directly, which Blender implicitly converts to emission.
    new, link, target = plane("Palette", 0, 0, 2.1)
    obj = bpy.context.object
    modifier = obj.modifiers.new("Subdivide", "SUBSURF")
    modifier.subdivision_type = "SIMPLE"
    modifier.render_levels = 2
    xyz = new("ShaderNodeSeparateXYZ")
    link(new("ShaderNodeTexCoord").outputs["Generated"], xyz.inputs[0])
    band = ramp(new, "LINEAR")
    band.color_ramp.color_mode = "HSV"
    band.color_ramp.hue_interpolation = "CW"
    link(xyz.outputs[0], band.inputs[0])
    output = next(n for n in obj.active_material.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    link(band.outputs[0], output.inputs["Surface"])
    reference("palette", 1024)
    # The same float-to-surface conversion applies to view-layer inputs.
    bpy.context.view_layer["level"] = .625
    attr = new("ShaderNodeAttribute")
    attr.attribute_type = "VIEW_LAYER"
    attr.attribute_name = "level"
    link(attr.outputs["Fac"], output.inputs["Surface"])
    reference("layer", 4)


def expected(row, x):
    if row < 4:
        left, right = STOPS[0:2] if x < .5 else STOPS[1:3]
        t = min(1, max(0, (x - left[0]) / (right[0] - left[0])))
        if row == 1:
            t = 3*t**2 - 2*t**3
        elif row == 2:
            t = int(t == 1)
        rgba = [(1-t)*a + t*b for a, b in zip(left[1], right[1])]
        return [rgba[3]] * 3 if row == 3 else rgba[:3]
    if row == 7:
        return (.5, (x+.5)/2, 0)
    t = min(1, max(0, x))
    f = (x, 3*t**2 - 2*t**3, 6*t**5 - 15*t**4 + 10*t**3)[row-4]
    return (1.5-f, max(0, 1-f), .25)


def check(args, folder):
    from cycles_parity import read_pfm

    def run(name, cmd):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        (folder / (name + ".log")).write_text(shlex.join(map(str, cmd)) + "\n" + p.stdout + p.stderr)
        assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
        return p.stderr

    blender = [args.blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    run("cycles", [*blender, "-P", __file__, "--", folder])
    for stem in ("field", "tiles", "grain", "palette", "layer"):
        scene = folder / (stem + ".br")
        err = run("export-" + stem, [*blender, scene.with_suffix(".blend"), "-P",
                                     ROOT / "tools/export_blender.py", "--", scene])
        assert "material Field:" not in err and "material Tile" not in err, err
        records = [line.split() for line in scene.read_text().splitlines() if line.strip()]
        if stem == "tiles":
            for name in PROMOTED:
                assert f"material {name}:" not in err, err
                assert any(r[0] == "bind" and r[1].endswith("_" + name) for r in records), name
            for name, reason in BAD.items():
                assert any(f"material {name}: Color:" in line and "using default value" in line
                           and reason in line for line in err.splitlines()), (name, err)
                mat, = [r for r in records if r[0] == "mat" and r[1].endswith("_" + name)]
                assert list(map(float, mat[2:5])) == [.125, .25, .375], mat
                assert not any(r[:2] == ["bind", mat[1]] for r in records)
        if stem == "palette":
            assert "export_blender: warning:" not in err, err
        if stem == "grain":
            assert "material Grain:" not in err, err
            assert len({r[1] for r in records if r[0] == "node" and r[3] == "noise"}) == 2
        frame = scene.with_suffix(".pfm")
        samples = dict(field="256", tiles="4", grain="1024", palette="1024", layer="4")[stem]
        run(stem, [args.exe, scene, frame, "8", "8", samples, "1", str(SEED)])
        got = [v for p in read_pfm(frame, 8, 8) for v in p]
        target = struct.unpack("<192f", scene.with_suffix(".rgb").read_bytes())
        if stem == "grain":
            for channel in range(3):
                plane = target[channel::3]
                assert max(plane) - min(plane) > .07, (channel, plane)
        elif stem == "layer":
            assert max(abs(x - .625) for x in target) < 1e-5
        else:
            assert max(target) - min(target) > .75
        if stem == "tiles":
            # Compare the untouched export against the signed Cycles image.
            assert max(abs(a-b) for a, b in zip(got, target, strict=True)) < .005
            clipped = folder / "clipped.br"
            clipped.write_text(scene.read_text().replace(" emission_vector ", " emission_color "))
            run("clipped", [args.exe, clipped, frame, "8", "8", samples, "1", str(SEED)])
            got = [v for p in read_pfm(frame, 8, 8) for v in p]
            analytic = [v for row in range(8) for x in VALUES for v in expected(row, x)]
            for i, (v, want) in enumerate(zip(got, analytic, strict=True)):
                assert abs(v - want) < 2e-5, (i // 24, i // 3 % 8, i % 3, v, want)
            # Cycles can emit negative light. The public br emission contract
            # clips only after evaluation. Check the signed range separately.
            assert target[(4*8+7)*3+1] == -.5
            target = [max(0, v) for v in target]
        errors = [abs(a-b) for a, b in zip(got, target, strict=True)]
        i = errors.index(max(errors))
        print(stem, "maximum absolute Cycles error", errors[i])
        tolerance = dict(field=.025, tiles=.005, grain=.01, palette=.005, layer=.00001)[stem]
        assert errors[i] < tolerance, (i // 24, i // 3 % 8, i % 3, got[i], target[i])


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
            out = failure_dir(args.artifacts, f"shader-transforms-{SEED}-")
            shutil.copytree(tmp, out, dirs_exist_ok=True)
            print(f"artifacts {out}\nreplay {shlex.join([sys.executable, *sys.argv])}", file=sys.stderr)
            raise


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-1]))
    else:
        main()
