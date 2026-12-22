"""Replay linked shader domains through live Cycles, the exporter and a renderer CLI."""
import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 40, 12
SEEDS = (743, 61937)  # development and held-out


def generate(folder, seed):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r, c = scene.render, scene.cycles
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = WIDTH, HEIGHT, 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    c.samples, c.seed, c.max_bounces = 512, seed, 5
    c.use_adaptive_sampling = c.use_denoising = False
    c.pixel_filter_type, c.sample_clamp_indirect, c.blur_glossy = "BOX", 0, 0
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    scene.camera.data.type, scene.camera.data.ortho_scale = "ORTHO", 4
    rng = random.Random(seed)

    def node(tree, kind, *inputs):
        n = tree.nodes.new("ShaderNode" + kind)
        for target, value in zip(n.inputs, inputs):
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, target)
            elif value is not None:
                target.default_value = value
        return n.outputs[0]

    def tree(owner, kind):
        owner.use_nodes = True
        t = owner.node_tree
        t.nodes.clear()
        return t, t.nodes.new("ShaderNodeOutput" + kind).inputs["Surface"]

    # Shared groups must resolve sockets against the actual instance and
    # convert a vector to a scalar at the outer group's boundary.
    inner = None
    for name in ("Gain", "Nested"):
        g = bpy.data.node_groups.new(name, "ShaderNodeTree")
        for direction in ("INPUT", "OUTPUT"):
            g.interface.new_socket(name="Gain", in_out=direction, socket_type="NodeSocketFloat")
        gain = g.nodes.new("NodeGroupInput").outputs[0]
        if inner:
            ref = g.nodes.new("ShaderNodeGroup")
            ref.node_tree = inner
            g.links.new(gain, ref.inputs[0])
            gain = ref.outputs[0]
        gain = node(g, "Math", gain, rng.uniform(.25, .5))
        g.links.new(gain, g.nodes.new("NodeGroupOutput").inputs[0])
        inner = g

    def nested(t, socket):
        ref = t.nodes.new("ShaderNodeGroup")
        ref.node_tree = inner
        t.links.new(socket, ref.inputs[0])
        return ref.outputs[0]

    scene.world = bpy.data.worlds.new("Branches")
    t, output = tree(scene.world, "World")
    path = t.nodes.new("ShaderNodeLightPath").outputs
    direction = t.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    mapped = node(t, "Mapping", direction, (.1, 0, .2), (0, .2, 0), (.25, .25, .25))
    gain = nested(t, mapped)
    reflect = node(t, "Background", (.15, .55, .2, 1), gain)
    transmit = node(t, "Background", (.05, .1, .85, 1), gain)
    indirect = node(t, "MixShader", path["Is Transmission Ray"], reflect, transmit)
    primary = node(t, "Background", (.85, .08, .2, 1), 1.25)
    t.links.new(node(t, "MixShader", path["Is Camera Ray"], indirect, primary), output)

    for i, kind in enumerate(("diffuse", "mirror", "glass")):
        if kind == "glass":
            bpy.ops.mesh.primitive_cube_add(size=2, location=(i-1.5, 0, -.05))
            bpy.context.object.scale.z = .05
        else:
            bpy.ops.mesh.primitive_plane_add(size=2, location=(i-1.5, 0, 0))
        bpy.context.object.scale.x = .5
        mat = bpy.data.materials.new(kind)
        bpy.context.object.data.materials.append(mat)
        t, output = tree(mat, "Material")
        if kind == "diffuse":
            a = node(t, "BsdfDiffuse", (.7, .1, .15, 1), 0)
            b = node(t, "BsdfDiffuse", (.1, .65, .4, 1), 0)
            # Add and mix share a child. A varying path through >64 operations
            # cannot be collapsed to a constant or represented by the old limit.
            y = node(t, "SeparateXYZ", t.nodes.new("ShaderNodeNewGeometry").outputs["Position"]).node.outputs["Y"]
            fac = node(t, "Math", y, .35)
            for _ in range(68):
                fac = node(t, "Math", fac, .002)
            root = node(t, "MixShader", fac, node(t, "AddShader", a, b), b)
        elif kind == "mirror":
            root = node(t, "BsdfAnisotropic")
            root.node.inputs["Color"].default_value = (.92, .92, .92, 1)
            root.node.inputs["Roughness"].default_value = 0
        else:
            root = node(t, "BsdfGlass")
            root.node.inputs["Roughness"].default_value = 0
            root.node.inputs["IOR"].default_value = 1.45
        t.links.new(root, output)

    bpy.ops.object.light_add(type="AREA", location=(-1.5, 0, 1.1))
    lamp = bpy.context.object
    lamp.visible_camera = False
    lamp.data.size, lamp.data.energy = .9, 9
    t, output = tree(lamp.data, "Light")
    uv = t.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    depth = t.nodes.new("ShaderNodeLightPath").outputs["Ray Depth"]
    depth_gain = node(t, "Math", depth, .25)
    depth_gain.node.operation = "MULTIPLY"
    strength = node(t, "Math", nested(t, uv), depth_gain)
    rgb = node(t, "Mapping", uv, (.15, .2, .35))
    emission = node(t, "Emission", rgb, strength)
    t.links.new(node(t, "AddShader", emission, node(t, "Emission", (.03, .02, .05, 1), 1)), output)

    def reference(label):
        r.filepath = str(folder / (label + ".exr"))
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        px = list(image.pixels)
        (folder / (label + ".json")).write_text(json.dumps([px[i:i+3] for i in range(0, len(px), 4)]))

    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "domains.blend"))
    for label, power in (("on", 9), ("off", 0), ("reflected", 9)):
        lamp.data.energy = power
        if label == "reflected":
            lamp.location.x = -.5
            bpy.ops.wm.save_as_mainfile(filepath=str(folder / "reflected.blend"))
        reference(label)

    # Directional UVs for analytic emitters have different projections.
    # Keep a single diffuse receiver and compare the whole linear image.
    if seed == SEEDS[-1]:
        for ob in list(scene.objects):
            if ob != scene.camera:
                bpy.data.objects.remove(ob, do_unlink=True)
        scene.world = None
        scene.camera.data.ortho_scale = 2
        bpy.ops.mesh.primitive_plane_add(size=4)
        mat = bpy.data.materials.new("Receiver")
        bpy.context.object.data.materials.append(mat)
        t, output = tree(mat, "Material")
        t.links.new(node(t, "BsdfDiffuse"), output)
        for kind in ("POINT", "SPOT", "SUN"):
            bpy.ops.object.light_add(type=kind, location=(0, 0, 2))
            ob = bpy.context.object
            light = ob.data
            light.energy = 2 if kind == "SUN" else 70
            if kind == "SUN":
                light.angle = .12
            else:
                light.shadow_soft_size = 0
            if kind == "SPOT":
                light.spot_size = 1.4
            t, output = tree(light, "Light")
            uv = t.nodes.new("ShaderNodeTexCoord").outputs["UV"]
            t.links.new(node(t, "Emission", uv, 1), output)
            bpy.ops.wm.save_as_mainfile(filepath=str(folder / (kind + ".blend")))
            reference(kind)
            bpy.data.objects.remove(ob, do_unlink=True)

        # With no scattering or lights the camera sample alone determines
        # the radiance. A moving threshold exposes even subpixel differences.
        t, output = tree(mat, "Material")
        window = t.nodes.new("ShaderNodeTexCoord").outputs["Window"]
        gate = node(t, "Math", node(t, "SeparateXYZ", window), rng.uniform(.3, .7))
        gate.node.operation = "GREATER_THAN"
        t.links.new(gate, output)
        c.sampling_pattern = "AUTOMATIC"
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "RASTER.blend"))
        reference("RASTER")
        c.pixel_filter_type = "GAUSSIAN"
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "FILTER.blend"))
        c.pixel_filter_type = "BOX"

        # A non-integral tile count, an asymmetric packed photometric
        # profile and a Unicode string exercise three domains in one graph.
        t, output = tree(mat, "Material")
        text = t.nodes.new("FunctionNodeInputString")
        text.string = "aø木"
        length = t.nodes.new("FunctionNodeStringLength")
        t.links.new(text.outputs[0], length.inputs[0])
        tile = t.nodes.new("ShaderNodeRadialTiling")
        tile.normalize = True
        tile.inputs["Sides"].default_value = rng.uniform(4.25, 5.75)
        tile.inputs["Roundness"].default_value = rng.uniform(.25, .75)
        position = t.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        t.links.new(position, tile.inputs["Vector"])
        ies = t.nodes.new("ShaderNodeTexIES")
        ies.mode = "INTERNAL"
        ies.ies = bpy.data.texts.new("test.ies")
        ies.ies.write("IESNA:LM-63-1995\nTILT=NONE\n1 100 1 3 3 1 1 0 0 0\n1 1 10\n"
                      "0 90 180\n0 90 180\n1 2 1\n1 4 1\n1 3 1\n")
        t.links.new(length.outputs[0], ies.inputs["Strength"])
        t.links.new(tile.outputs["Segment Coordinates"], ies.inputs["Vector"])
        t.links.new(ies.outputs[0], output)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "PROFILE.blend"))
        reference("PROFILE")

        for ob in list(scene.objects):
            if ob != scene.camera:
                bpy.data.objects.remove(ob, do_unlink=True)
        scene.world = bpy.data.worlds.new("Depth and Window")
        t, output = tree(scene.world, "World")
        window = t.nodes.new("ShaderNodeTexCoord").outputs["Window"]
        x = node(t, "SeparateXYZ", window)
        hdr = node(t, "Math", x, 2)
        curve = node(t, "RGBCurve", 1, hdr)
        curve.node.mapping.extend = "EXTRAPOLATED"
        depth = t.nodes.new("ShaderNodeLightPath").outputs["Ray Depth"]
        background = node(t, "Background", curve, depth)
        t.links.new(background, output)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "WINDOW.blend"))
        reference("WINDOW")

        # A balanced graph keeps recursion shallow but exceeds lane storage.
        t.links.remove(background.node.inputs["Color"].links[0])
        leaves = []
        for i in range(64):
            noise = t.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 10 + i
            leaves.append(noise.outputs["Fac"])
        while len(leaves) > 1:
            leaves = [node(t, "Math", a, b) for a, b in zip(leaves[::2], leaves[1::2])]
        t.links.new(leaves[0], background.node.inputs["Strength"])
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "capacity.blend"))


def verify(exe, blender, folder, seed):
    from cycles_parity import read_pfm
    from portal_mirror import export
    command = [blender, "-b", "-Y", "--factory-startup", "-t", "3", "--python-exit-code", "1",
               "-P", __file__, "--", folder, str(seed)]
    with (folder / "cycles.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    path = folder / "domains.br"
    code, log, warnings = export(blender, ROOT / "tools/export_blender.py", folder / "domains.blend", path)
    (folder / "export.log").write_text(log)
    assert not code and not warnings, (code, warnings, log[-500:])
    records = path.read_text()
    assert "shade world " in records and "shade lamp " in records
    assert "closure_mix" in records and "closure_add" in records

    def render(label, text, valid=True):
        scene = folder / (label + ".br")
        scene.write_text(text)
        frame = scene.with_suffix(".pfm")
        result = subprocess.run([exe, scene, frame, str(WIDTH), str(HEIGHT), "512", "6", str(seed)],
                                capture_output=True, text=True)
        if not valid:
            assert result.returncode and "shader" in result.stderr, result.stderr
            return
        assert not result.returncode, result.stderr
        return list(read_pfm(frame, WIDTH, HEIGHT))

    def means(px):
        for i in range(4):
            for half in (0, 6):
                region = [px[y*WIDTH+x] for y in range(half+1, half+5) for x in range(i*10+2, i*10+8)]
                yield tuple(sum(a)/len(a) for a in zip(*region))

    on = render("on", records)
    off = render("off", "\n".join(l for l in records.splitlines() if not l.startswith(("area ", "shade lamp "))))
    mirror = folder / "mirror.br"
    code, log, warnings = export(blender, ROOT / "tools/export_blender.py", folder / "reflected.blend", mirror)
    assert not code and not warnings, (code, warnings, log[-500:])
    reflected = render("reflected", mirror.read_text())
    assert list(means(reflected))[2][0] > list(means(off))[2][0] + .15
    for label, px in (("on", on), ("off", off), ("reflected", reflected)):
        reference = json.loads((folder / (label + ".json")).read_text())
        for i, (got, want) in enumerate(zip(means(px), means(reference), strict=True)):
            assert all(abs(a-b) <= .025+.09*abs(b) for a, b in zip(got, want)), (seed, label, i, got, want)
    lit, dark = list(means(on)), list(means(off))
    assert lit[0][0] > dark[0][0]+.12 and lit[0][0] > lit[1][0]+.05, lit
    assert dark[2][1] > dark[2][0]*2 and dark[4][2] > dark[4][1]*3 and dark[6][0] > .9, dark
    if seed == SEEDS[-1]:
        filtered = folder / "FILTER.br"
        code, log, warnings = export(blender, ROOT / "tools/export_blender.py",
                                     filtered.with_suffix(".blend"), filtered)
        assert not code and not warnings and "sampler " not in filtered.read_text(), (warnings, log[-500:])
        for kind in ("POINT", "SPOT", "SUN", "WINDOW", "RASTER", "PROFILE"):
            path = folder / (kind + ".br")
            code, log, warnings = export(blender, ROOT / "tools/export_blender.py", path.with_suffix(".blend"), path)
            (folder / (kind + ".log")).write_text(log)
            assert not code and not warnings, (kind, warnings, log[-500:])
            if kind == "RASTER":
                assert "sampler cycles_5_3_box" in path.read_text()
            result = render(kind, path.read_text())
            reference = json.loads(path.with_suffix(".json").read_text())
            errors = [(a-b)**2 for p, q in zip(result, reference, strict=True) for a, b in zip(p, q)]
            rmse = (sum(errors)/len(errors))**.5
            assert rmse < .004, (kind, rmse)
        code, log, warnings = export(blender, ROOT / "tools/export_blender.py",
                                     folder / "capacity.blend", folder / "capacity.br")
        assert not code and any("register file exhausted" in w for w in warnings), log[-1000:]
        fog = """camera 0 0 2 0 0 0 0 1 0 30
world 1 1 1 nocamera
mat sky 0 0 0
node sky flag camera_ray
node sky rgb combine flag flag flag
node sky root closure_radiance rgb
bind sky surface root
shade world sky
medium -1 -1 -1 1 1 1 .45 .45 .45 0 .1 .2 .55 0
"""
        assert max(max(p) for p in render("fog-camera", fog)) == 0
        control = fog.replace("flag camera_ray", "flag value 1")
        assert max(max(p) for p in render("fog-lit", control)) > .1

    # Negative controls fail if a missing binding silently turns into a constant.
    bad = "mat test 0 0 0\nnode test c color 1 1 1\nnode test d closure_diffuse c\nbind test surface d\n"
    render("wrong-domain", records.replace("shade world world_program", bad+"shade world test"), False)
    render("duplicate", records+"\nshade world world_program\n", False)
    overflow = "".join(f"node large v{i} color 1 2 3\n" for i in range(90))
    render("overflow", records+"\nmat large 0 0 0\n"+overflow, False)
    print("shader domains", seed, "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--blender", default="blender")
    args = parser.parse_args()
    if args.artifacts:
        args.artifacts.mkdir(parents=True, exist_ok=True)
    for seed in args.seed or SEEDS:
        from saved_artifacts import failure_dir
        folder = failure_dir(args.artifacts, f"domains-{seed}-").resolve()
        try:
            verify(args.exe.resolve(), args.blender, folder, seed)
        except Exception:
            print("saved replay", folder, "seed", seed, file=sys.stderr)
            raise
        shutil.rmtree(folder)


if __name__ == "__main__":
    if "--" in sys.argv:
        generate(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
