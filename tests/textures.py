"""Compare packed Blender textures and normal maps on split UVs against scene-linear Cycles.

Normal maps: 0 none, 1 tangent space, 2 object space with a corner Attribute strength."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path("build/textures").resolve()
W, H = 120, 96


def generate(scale, mapped):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 256
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type="POINT", location=(1, -.5, 4))
    light = bpy.context.object.data
    light.energy, light.shadow_soft_size = 500, 0

    mesh = bpy.data.meshes.new("seam")
    mesh.from_pydata([(x, y, (.3*abs(x) if mapped else .17*x + .09*y) if scale else 0) for y in (-1, 1) for x in (-1, 0, 1)], [],
                     [(0, 1, 4, 3), (1, 2, 5, 4)])
    obj = bpy.data.objects.new("mirrored", mesh)
    scene.collection.objects.link(obj)
    obj.scale = (-1.4, .95, 1.2)
    obj.rotation_euler = (.35, .17, -.2)
    mesh.polygons[0].use_smooth = mapped and bool(scale)
    mesh.polygons[1].use_smooth = True
    if mapped == 2:
        # Liberty Prime drives object-space strength from a corner float attribute.
        relief = mesh.attributes.new("Relief", "FLOAT", "CORNER")
        relief.data.foreach_set("value", [.2, 1.3, .7, 0, .45, 1.6, .9, 1])
    layer = mesh.uv_layers.new(name="paint")
    for loop, uv in zip(layer.data, [(-.2, 0), (.9, .1), (.9, 1), (-.2, 1),
                                     (.35, 1.1), (1, 1), (1, 0), (.35, -.1)]):
        loop.uv = uv
    mesh.uv_layers.new(name="unused", do_init=False)
    layer.active_render = True

    path = ROOT / "source.png"
    source = bpy.data.images.new("pattern", width=3, height=2)
    source.pixels[:] = [.5, .2, .8, 1, .1, .7, .3, 1, .9, .4, .1, 1,
                        .3, .8, .5, 1, .6, .1, .4, 1, .2, .3, .9, 1]
    source.filepath_raw = str(path)
    source.file_format = "PNG"
    source.save()
    if mapped:
        relief = bpy.data.images.new("Relief", width=3, height=2)
        relief.colorspace_settings.name = "Non-Color"
        relief.pixels[:] = [.8, .7, .85, 1, .3, .8, .85, 1, .7, .8, .85, 1,
                            .6, .25, .9, 1, .2, .3, .85, 1, .7, .75, .9, 1]
        relief.filepath_raw = str(ROOT / "relief.png")
        relief.file_format = "PNG"
        relief.save()
        packed = bpy.data.images.load(relief.filepath_raw)
        packed.colorspace_settings.name = "Non-Color"
        packed.pack()
        Path(relief.filepath_raw).unlink()
    for i, space in enumerate(("sRGB", "Non-Color")):
        mat = bpy.data.materials.new(space)
        mesh.materials.append(mat)
        mesh.polygons[i].material_index = i
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(path), check_existing=False)
        tex.image.colorspace_settings.name = space
        tex.image.pack()
        if i:
            tex.interpolation = "Closest"
            uv = tree.nodes.new("ShaderNodeUVMap")
            uv.uv_map = "paint"
            tree.links.new(uv.outputs[0], tex.inputs["Vector"])
        color = tex.outputs["Color"]
        if scale:
            tex.extension = "EXTEND"
            mix = tree.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "OVERLAY"
            mix.inputs[0].default_value = .42
            noise = tree.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = scale
            noise.inputs["Detail"].default_value = 2
            noise.inputs["Roughness"].default_value = .65
            coords = tree.nodes.new("ShaderNodeTexCoord")
            tree.links.new(coords.outputs["Object"], noise.inputs["Vector"])
            tree.links.new(color, mix.inputs[1])
            tree.links.new(noise.outputs[0], mix.inputs[2])
            color = mix.outputs[0]
        if mapped:
            image = tree.nodes.new("ShaderNodeTexImage")
            image.image = packed
            normal = tree.nodes.new("ShaderNodeNormalMap")
            normal.inputs["Strength"].default_value = .65 if i else 1.15
            if mapped == 2:
                normal.space = "OBJECT"
                attribute = tree.nodes.new("ShaderNodeAttribute")
                attribute.attribute_type, attribute.attribute_name = "GEOMETRY", "Relief"
                tree.links.new(attribute.outputs["Fac"], normal.inputs["Strength"])
            elif i:
                normal.uv_map = "paint"
                image.extension = "EXTEND"
                image.interpolation = "Closest"
                tree.links.new(uv.outputs[0], image.inputs["Vector"])
            tree.links.new(image.outputs["Color"], normal.inputs["Color"])
            tree.links.new(normal.outputs[0], diffuse.inputs["Normal"])
        if not mapped or scale or i:
            tree.links.new(color, diffuse.inputs["Color"])
        tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    path.unlink()
    scene.render.filepath = str(ROOT / "ref.exr")
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "seam.blend"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    np.save(ROOT / "ref.npy", np.array(image.pixels[:]).reshape(H, W, 4)[:, :, :3])

    if mapped == 2:
        object_regressions(scene, tree, normal, diffuse)
    if scale == 3 and not mapped:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import export_blender as exporter

        # Exercise the named UV, image, Object, noise and Mix links individually.
        for socket in (tex.inputs["Vector"], mix.inputs[1], noise.inputs["Vector"],
                       mix.inputs[2], diffuse.inputs["Color"], tree.get_output_node("CYCLES").inputs["Surface"]):
            link = socket.links[0]
            link.is_muted = True
            assert exporter.material(mat, {})[1] is None
            link.is_muted = False
        noise.texture_mapping.translation = (.3, .6, .9)
        assert exporter.material(mat, {})[1] is None
        noise.texture_mapping.translation = (0, 0, 0)
        assert exporter.material(mat, {})[1] is not None
        noise.inputs["Scale"].default_value = 1e31
        _, tris, _, _ = exporter.collect_for_render(scene)
        assert sum(" uv " in line for line in tris) == 2


def object_regressions(scene, tree, normal, diffuse):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import export_blender as exporter

    def objects():
        _, tris, _, _ = exporter.collect_for_render(scene)
        return [line[line.index(" object_normal "):] for line in tris if " object_normal " in line]

    direct = objects()
    assert len(direct) == 4
    # Strengths are per corner, object normals unit length and columns finite.
    values = [[float(x) for x in line.split()[3:]] for line in direct]
    assert all(len(v) == 27 for v in values)
    assert {round(x, 4) for v in values for x in v[6:9]} == {.2, 1.3, .7, 0, .45, 1.6, .9, 1}
    assert all(abs(sum(c*c for c in v[i:i+3]) - 1) < 1e-4 for v in values for i in (9, 12, 15))
    # Bevel and Bump effects are unsupported but their Normal inputs pass through.
    bevel = tree.nodes.new("ShaderNodeBevel")
    bump = tree.nodes.new("ShaderNodeBump")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    tree.links.new(normal.outputs[0], bevel.inputs["Normal"])
    tree.links.new(bevel.outputs[0], bump.inputs["Normal"])
    tree.links.new(noise.outputs[0], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], diffuse.inputs["Normal"])
    assert objects() == direct
    # A muted passthrough drops the map. A missing attribute reads as zero
    # strength in Cycles, so any exported map must be inert.
    tree.links.new(normal.outputs[0], bevel.inputs["Normal"]).is_muted = True
    assert len(objects()) == 2
    tree.links.new(normal.outputs[0], bevel.inputs["Normal"])
    assert objects() == direct
    attribute = normal.inputs["Strength"].links[0].from_node
    attribute.attribute_name = "Missing"
    missing = objects()
    assert len(missing) == 2 or all(float(x) == 0 for line in missing[2:] for x in line.split()[9:12])
    attribute.attribute_name = "Relief"
    assert objects() == direct


def compare(exes, scale, mapped=0):
    from verify import read

    ROOT.mkdir(parents=True, exist_ok=True)
    scene = ROOT / "seam.br"
    subprocess.run(["blender", "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__, "--", str(scale), str(mapped)], check=True)
    subprocess.run(["blender", "-b", ROOT / "seam.blend", "--python-exit-code", "1",
                    "-P", "tools/export_blender.py", "--", scene], check=True)
    lines = scene.read_text().splitlines()
    assert sum(line.startswith("tex ") for line in lines) == 2 + int(mapped and bool(scale))
    assert sum(" uv " in line for line in lines) == (2 if mapped and not scale else 4)
    assert sum(" normal " in line for line in lines) == (4 if mapped == 1 else 0)
    assert sum(" object_normal " in line for line in lines) == (4 if mapped == 2 else 0)
    if scale:
        assert sum("overlay_linear_extend" in line for line in lines) == 2
        assert sum("overlay_closest_extend" in line for line in lines) == 2
    ref = np.load(ROOT / "ref.npy")
    for exe in exes:
        previous = None
        for mode in ("linear", "bvh") if Path(exe).name != "br" else ("auto",):
            out = ROOT / (Path(exe).name + ".pfm")
            env = dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode)
            subprocess.run([exe, scene, out, str(W), str(H), "256", "2", "37"], env=env, check=True)
            rgb = np.array(read(out, W, H)).reshape(H, W, 3)
            error = np.linalg.norm(rgb-ref) / np.linalg.norm(ref)
            print(exe, mode, "normal map", mapped, "noise scale", scale, "relative L2", error, flush=True)
            # Mapped normals tilt toward the crease, so interreflection must follow
            # Cycles' diffuse bump shadowing term to stay near the noise floor.
            assert error < (.008 if mapped else .02)
            if previous is not None:
                assert np.array_equal(rgb, previous)
            previous = rgb


if __name__ == "__main__":
    if "bpy" in sys.modules:
        generate(int(sys.argv[-2]), int(sys.argv[-1]))
    else:
        for mapped in (1, 2):
            for scale in (0, 3):
                compare(sys.argv[1:] or ["build/br"], scale, mapped)
        # Coarse noise exposes wrong transforms or skipped Overlay even after filtering.
        for scale in (0, 3, 148):
            compare(sys.argv[1:] or ["build/br"], scale)
