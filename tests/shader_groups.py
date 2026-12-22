"""Exercise reusable Blender groups against Cycles and hand-written flat CLI records."""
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
SEED = 7029


def create(folder):
    import bpy

    def group(name, inputs, outputs):
        tree = bpy.data.node_groups.new(name, "ShaderNodeTree")
        for direction, sockets in (("INPUT", inputs), ("OUTPUT", outputs)):
            for label, kind in sockets:
                tree.interface.new_socket(name=label, in_out=direction, socket_type="NodeSocket" + kind)
        return tree, tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")

    def instance(tree, definition):
        node = tree.nodes.new("ShaderNodeGroup")
        node.node_tree = definition
        return node

    def plane(name, index):
        bpy.ops.mesh.primitive_plane_add(size=4, location=(index * 6, 0, 0))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        shader = tree.nodes.new("ShaderNodeBsdfPrincipled" if index else "ShaderNodeBsdfDiffuse")
        tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        return tree, shader

    scene = bpy.context.scene
    scene.world = None
    for obj in list(scene.objects):
        if obj != scene.camera:
            bpy.data.objects.remove(obj, do_unlink=True)
    scene.camera.location = (0, 0, 2)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.lens = scene.camera.data.sensor_width = 36
    bpy.ops.object.light_add(type="SUN")
    bpy.context.object.data.energy, bpy.context.object.data.angle = math.pi, 0

    # Duplicate names require identifier-based lookup. Both outer instances
    # share the same inner node, but read different offsets at the call site.
    scalar = ("Value", "Float")
    inner, source, out = group("Affine", [scalar, scalar], [scalar])
    math_node = inner.nodes.new("ShaderNodeMath")
    math_node.operation = "MULTIPLY_ADD"
    math_node.inputs[1].default_value = .25
    inner.links.new(source.outputs[0], math_node.inputs[0])
    inner.links.new(source.outputs[1], math_node.inputs[2])
    inner.links.new(math_node.outputs[0], out.inputs[0])

    outer, source, inactive = group("Field", [("Point", "Vector"), scalar], [scalar] * 3)
    out = outer.nodes.new("NodeGroupOutput")
    out.is_active_output = True
    out.inputs[1].default_value = .625
    separate = outer.nodes.new("ShaderNodeSeparateXYZ")
    child = instance(outer, inner)
    outer.links.new(source.outputs[0], separate.inputs[0])
    outer.links.new(separate.outputs[0], child.inputs[0])
    outer.links.new(source.outputs[1], child.inputs[1])
    outer.links.new(child.outputs[0], out.inputs[0])
    unsupported = outer.nodes.new("ShaderNodeMath")
    unsupported.operation = "SINH"
    outer.links.new(unsupported.outputs[0], out.inputs[2])
    outer.links.new(unsupported.outputs[0], inactive.inputs[0])

    tree, shader = plane("Nested", 0)
    pos = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    rgb = tree.nodes.new("ShaderNodeCombineColor")
    for channel, offset in enumerate((.25, .75)):
        field = instance(tree, outer)
        tree.links.new(pos, field.inputs[0])
        field.inputs[1].default_value = offset
        tree.links.new(field.outputs[0], rgb.inputs[channel])
    tree.links.new(field.outputs[1], rgb.inputs[2])
    tree.links.new(rgb.outputs[0], shader.inputs["Color"])

    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = 8
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.samples, scene.cycles.seed = 128, SEED

    def reference(stem):
        r.filepath = str(folder / (stem + ".exr"))
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        pixels = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
        (folder / (stem + ".rgb")).write_bytes(struct.pack("<192f", *pixels))

    reference("groups")

    # A named UV map crosses the group boundary, then arithmetic changes
    # both the coordinates and the result of sampling the image.
    sample, source, out = group("Tint", [("UV", "Vector")], [("Tinted", "Color")])
    coords = sample.nodes.new("ShaderNodeVectorMath")
    coords.operation = "ADD"
    coords.inputs[1].default_value = (.0625, -.0625, 0)
    sample.links.new(source.outputs[0], coords.inputs[0])
    tex = sample.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.new("Corners", 2, 2, float_buffer=True)
    tex.image.colorspace_settings.name = "Non-Color"
    tex.image.pixels.foreach_set([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1])
    tex.image.pack()
    tex.extension, tex.interpolation = "EXTEND", "Linear"
    sample.links.new(coords.outputs[0], tex.inputs["Vector"])
    tint = sample.nodes.new("ShaderNodeVectorMath")
    tint.operation = "MULTIPLY"
    tint.inputs[1].default_value = (.75, 1, .5)
    sample.links.new(tex.outputs[0], tint.inputs[0])
    sample.links.new(tint.outputs[0], out.inputs[0])
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    grouped = instance(tree, sample)
    tree.links.new(uv.outputs[0], grouped.inputs[0])
    tree.links.new(grouped.outputs[0], shader.inputs["Color"])
    reference("tint")
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "tint.blend"))

    # Sample across multiple reflected periods, then rotate hue per hit.
    tex.extension, tex.interpolation = "MIRROR", "Cubic"
    coords.operation = "MULTIPLY"
    coords.inputs[1].default_value = (5, -4, 1)
    hsv = tree.nodes.new("ShaderNodeHueSaturation")
    tree.links.new(grouped.outputs[0], hsv.inputs["Color"])
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(uv.outputs[0], split.inputs[0])
    tree.links.new(split.outputs[0], hsv.inputs["Hue"])
    tree.links.new(hsv.outputs[0], shader.inputs["Color"])
    reference("mirror")
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "mirror.blend"))
    tree.links.new(rgb.outputs[0], shader.inputs["Color"])

    # A renderer-only snapshot must evaluate a spatial closure mix. A flat
    # viewport colour or a baked factor cannot match both sides of the plane.
    surface = tree.get_output_node("CYCLES").inputs["Surface"]
    mix = tree.nodes.new("ShaderNodeMixShader")
    x = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(pos, x.inputs[0])
    factor = tree.nodes.new("ShaderNodeMath")
    factor.operation = "MULTIPLY_ADD"
    factor.inputs[1].default_value = factor.inputs[2].default_value = .5
    tree.links.new(x.outputs[0], factor.inputs[0])
    tree.links.new(factor.outputs[0], mix.inputs[0])
    for index, color in enumerate(((1, .125, 0, 1), (0, .25, 1, 1)), 1):
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = color
        tree.links.new(emission.outputs[0], mix.inputs[index])
    tree.links.new(mix.outputs[0], surface)
    reference("snapshot")
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "snapshot.blend"))
    # A packed alpha channel controls whether the camera sees emission
    # or the checker world through the transparent side of the mix.
    mask = tree.nodes.new("ShaderNodeTexImage")
    mask.image = bpy.data.images.new("Mask", 2, 1, alpha=True, float_buffer=True)
    mask.image.alpha_mode = "CHANNEL_PACKED"
    mask.image.pixels.foreach_set([0, 1, 0, 0, 0, 1, 0, 1])
    mask.image.pack()
    mask.interpolation = "Closest"
    tree.links.new(mask.outputs["Alpha"], mix.inputs[0])
    tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    scene.world = bpy.data.worlds.new("Projected")
    scene.world.use_nodes = True
    world = scene.world.node_tree
    checker = world.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = 4
    checker.inputs["Color1"].default_value = (.75, .5, 0, 1)
    checker.inputs["Color2"].default_value = (.125, .25, 0, 1)
    world.links.new(world.nodes.new("ShaderNodeTexCoord").outputs["Window"], checker.inputs["Vector"])
    world.links.new(checker.outputs[0], world.nodes["Background"].inputs["Color"])
    reference("alpha")
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "alpha.blend"))
    scene.world = None
    tree.links.new(shader.outputs[0], surface)

    # Uniform probes still pass through linked sockets. Compare to the
    # renderer's linear EXR, including non-default alpha and hue semantics.
    probe = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(probe.outputs[0], surface)

    def save_probe(name, color):
        tree.links.new(color, probe.inputs["Color"])
        reference(name)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))

    import zlib

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    png = folder / "straight.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 1, 1, 8, 6, 0, 0, 0)) +
                    chunk(b"IDAT", zlib.compress(bytes([0, 128, 64, 32, 128]))) + chunk(b"IEND", b""))
    partial = tree.nodes.new("ShaderNodeTexImage")
    partial.image = bpy.data.images.load(str(png))
    partial.image.alpha_mode = "STRAIGHT"
    tree.links.new(partial.outputs["Alpha"], probe.inputs["Strength"])
    save_probe("straight", partial.outputs["Color"])
    tree.links.remove(probe.inputs["Strength"].links[0])

    combine = tree.nodes.new("ShaderNodeCombineColor")
    combine.mode = "HSV"
    hue = tree.nodes.new("ShaderNodeValue")
    hue.outputs[0].default_value = 1.5
    tree.links.new(hue.outputs[0], combine.inputs[0])
    combine.inputs[1].default_value = combine.inputs[2].default_value = 1
    save_probe("hue", combine.outputs[0])

    curves = tree.nodes.new("ShaderNodeRGBCurve")
    curves.mapping.black_level = (.25,) * 3
    curves.inputs["Color"].default_value = (.5, .5, .5, 1)
    save_probe("levels", curves.outputs[0])

    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_type, attr.attribute_name = "OBJECT", "pair"
    for name, values in (("pair", [.2, .6]), ("single", [.2])):
        bpy.context.object["pair"] = values
        save_probe(name, attr.outputs["Color"])
    tree.links.new(shader.outputs[0], surface)

    # Add failure controls out of view after rendering the Cycles reference.
    for index, name in enumerate(("Unsupported", "Large", "Cycle", "Expanded", "Depth"), 1):
        tree, shader = plane(name, index)
        shared = instance(tree, outer)
        shared.inputs[1].default_value = .375
        for key in ("Metallic", "Roughness"):
            tree.links.new(shared.outputs[0], shader.inputs[key])
        base = shader.inputs["Base Color"]
        base.default_value = (.375, .5, .125, 1)
        if name == "Unsupported":
            bad = shared.outputs[2]
        elif name == "Large":
            large, _, out = group(name, [], [scalar])
            previous = large.nodes.new("ShaderNodeValue").outputs[0]
            for _ in range(65):
                add = large.nodes.new("ShaderNodeMath")
                add.operation = "ADD"
                large.links.new(previous, add.inputs[0])
                previous = add.outputs[0]
            large.links.new(previous, out.inputs[0])
            bad = instance(tree, large).outputs[0]
        elif name == "Depth":
            bad = shared.outputs[0]
            for _ in range(50):
                chained = instance(tree, inner)
                tree.links.new(bad, chained.inputs[0])
                bad = chained.outputs[0]
        elif name == "Cycle":
            a, b = instance(tree, inner), instance(tree, inner)
            tree.links.new(a.outputs[0], b.inputs[0])
            tree.links.new(b.outputs[0], a.inputs[0])
            bad = a.outputs[0]
        else:
            # Repeated equal expressions expand to thousands of instances
            # while the flattened arithmetic would use only a dozen nodes.
            previous, _, out = group("Leaf", [], [scalar])
            for _ in range(12):
                branch, _, out = group(name, [], [scalar])
                add = branch.nodes.new("ShaderNodeMath")
                add.operation = "ADD"
                for target in add.inputs[:2]:
                    branch.links.new(instance(branch, previous).outputs[0], target)
                branch.links.new(add.outputs[0], out.inputs[0])
                previous = branch
            bad = instance(tree, previous).outputs[0]
        tree.links.new(bad, base)
    # The failed branch has already sampled an image before it requests
    # a conflicting layer. Neither that image nor its layer should escape.
    tree, shader = plane("Conflict", 6)
    first = tree.nodes.new("ShaderNodeUVMap")
    first.uv_map = "Unused"
    sample_node = instance(tree, sample)
    tree.links.new(first.outputs[0], sample_node.inputs[0])
    add = tree.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    tree.links.new(sample_node.outputs[0], add.inputs[0])
    active = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    tree.links.new(active, add.inputs[1])
    tree.links.new(add.outputs[0], shader.inputs["Base Color"])
    shader.inputs["Base Color"].default_value = (.375, .5, .125, 1)
    for key in ("Metallic", "Roughness"):
        tree.links.new(active, shader.inputs[key])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "groups.blend"))


def check(args, folder):
    from cycles_parity import read_pfm

    def run(name, cmd):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        (folder / (name + ".log")).write_text(shlex.join(map(str, cmd)) + "\n" + p.stdout + p.stderr)
        assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
        return p.stderr

    blender = [args.blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    run("cycles", [*blender, "-P", __file__, "--", folder])

    def export(stem):
        scene = folder / (stem + ".br")
        err = run("export-" + stem, [*blender, scene.with_suffix(".blend"), "-P",
                                     ROOT / "tools/export_blender.py", "--", scene])
        records = [line.split() for line in scene.read_text().splitlines() if line.strip()]
        assert "material Nested:" not in err, err
        return scene, records, err

    scene, records, err = export("groups")
    assert not any(r[0] == "tex" for r in records), "unused texture escaped failed binding"
    assert "missing graph UV layer" not in err, err
    for name, reason in (("Conflict", "multiple graph UV layers"), ("Depth", "128 nested links"),
                         ("Unsupported", "SINH"), ("Large", "64 instructions"),
                         ("Cycle", "cycle at|inactive shader link"), ("Expanded", "4096 expanded outputs")):
        assert any(f"material {name}: Base Color:" in line and "using default value" in line and
                   any(term in line for term in reason.split("|")) for line in err.splitlines()), err
        mat, = [r for r in records if r[0] == "mat" and r[1].endswith("_" + name)]
        assert list(map(float, mat[2:5])) == [.375, .5, .125], mat
        bindings = {r[2]: r[3] for r in records if r[:2] == ["bind", mat[1]]}
        assert set(bindings) == {"metallic", "roughness"} and len(set(bindings.values())) == 1, bindings

    def render(path):
        frame = path.with_suffix(".pfm")
        run(path.stem, [args.exe, path, frame, "8", "8", "128", "2", str(SEED)])
        return [v for p in read_pfm(frame, 8, 8) for v in p]

    def compare(scene, records, program):
        material, = [r[1] for r in records if r[0] == "mat" and r[1].endswith("_Nested")]
        assert any(r[:3] == ["bind", material, "base_color"] for r in records)
        flat = folder / (scene.stem + "-flat.br")
        lines = [" ".join(r) for r in records if r[0] not in {"node", "bind"} or r[1] != material]
        lines += [f"node {material} {op}" for op in program] + [f"bind {material} base_color rgb"]
        flat.write_text("\n".join(lines) + "\n")

        pixels = render(scene)
        assert pixels == render(flat), "grouped and flat linear images differ"
        target = struct.unpack("<192f", scene.with_suffix(".rgb").read_bytes())
        assert max(target) - min(target) > .6
        for i, (got, want) in enumerate(zip(pixels, target, strict=True)):
            assert abs(got - want) < .025, (i // 3 % 8, i // 24, i % 3, got, want)

    program = ["p position", "x x p", "a value 0.25", "b value 0.75", "blue value 0.625",
               "t mul x a", "red add t a", "green add t b", "rgb combine red green blue"]
    compare(scene, records, program)
    scene, records, _ = export("tint")
    texture, = [r[1] for r in records if r[0] == "tex"]
    assert all(r[11] == "graph_uv" for r in records if r[0] == "tri")
    compare(scene, records, ["uv uv", "delta color 0.0625 -0.0625 0", "pos add uv delta",
                             f"sample image {texture} linear_extend pos", "tint color 0.75 1 0.5",
                             "rgb mul sample tint"])
    scene, _, _ = export("mirror")
    target = struct.unpack("<192f", scene.with_suffix(".rgb").read_bytes())
    assert max(target) - min(target) > .35
    for i, (got, want) in enumerate(zip(render(scene), target, strict=True)):
        assert abs(got - want) < .04, (i, got, want)

    scene, _, log = export("alpha")
    assert "world color is linked" not in log
    target = struct.unpack("<192f", scene.with_suffix(".rgb").read_bytes())
    assert min(target[::3]) < .01 and max(target[::3]) > .7
    for i, (got, want) in enumerate(zip(render(scene), target, strict=True)):
        assert abs(got - want) < .025, (i, got, want)

    differences = {}
    for stem in ("straight", "hue", "levels", "pair", "single"):
        scene, _, _ = export(stem)
        target = struct.unpack("<192f", scene.with_suffix(".rgb").read_bytes())
        pixels = render(scene)
        if max(abs(x - y) for x, y in zip(pixels, target, strict=True)) > .002:
            differences[stem] = (pixels[:3], target[:3])
    assert not differences, differences

    ingest = [sys.executable, ROOT / "tools/ingest.py"]
    package = folder / "package"
    run("capture", [*ingest, "capture", folder / "snapshot.blend", package, "--blender", args.blender])
    scene = folder / "snapshot.br"
    run("snapshot-export", [*ingest, "export", package, scene, "--snapshot-only", "--report", folder / "snapshot.json"])
    target = struct.unpack("<192f", scene.with_suffix(".rgb").read_bytes())
    assert max(target) - min(target) > .8
    for i, (got, want) in enumerate(zip(render(scene), target, strict=True)):
        assert abs(got - want) < .025, (i, got, want)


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
            out = failure_dir(args.artifacts, f"shader-groups-{SEED}-")
            shutil.copytree(tmp, out, dirs_exist_ok=True)
            print(f"artifacts {out}\nreplay {shlex.join([sys.executable, *sys.argv])}", file=sys.stderr)
            raise


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-1]))
    else:
        main()
