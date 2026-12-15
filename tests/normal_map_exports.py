"""Blender normal map export regressions: n-gon tangents, mixed-sign strengths and invalid frames.

  python3 tests/normal_map_exports.py [build/br build/br-metal ...]

A cylinder with n-gon caps carries a tangent-space map and a plane carries an object-space map whose
corner strengths change sign. Both are compared with Cycles. Objects behind the camera hold invalid
UVs, strengths and an extreme scale: the exporter must warn and the loader must still accept the scene.
"""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path("build/normal_map_exports").resolve()
W, H = 120, 96
CYLINDER_TRIS = 32 * 2 + 2 * 30  # quads split in two, 32-gon caps fan into 30 triangles


def normal_material(name, packed, space, strength=None):
    import bpy

    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (.8, .8, .8, 1)
    image = tree.nodes.new("ShaderNodeTexImage")
    image.image = packed
    normal = tree.nodes.new("ShaderNodeNormalMap")
    normal.space = space
    if strength:
        attribute = tree.nodes.new("ShaderNodeAttribute")
        attribute.attribute_type, attribute.attribute_name = "GEOMETRY", strength
        tree.links.new(attribute.outputs["Fac"], normal.inputs["Strength"])
    tree.links.new(image.outputs["Color"], normal.inputs["Color"])
    tree.links.new(normal.outputs[0], diffuse.inputs["Normal"])
    tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    return mat


def generate():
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
    bpy.ops.object.camera_add(location=(0, -6, 4), rotation=(.98, 0, 0))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type="POINT", location=(2, -3, 5))
    light = bpy.context.object.data
    light.energy, light.shadow_soft_size = 1500, 0

    relief = bpy.data.images.new("Relief", width=4, height=4)
    relief.colorspace_settings.name = "Non-Color"
    rng = np.random.default_rng(7)
    pixels = np.concatenate([rng.uniform(.15, .85, (16, 2)), rng.uniform(.75, 1, (16, 1)), np.ones((16, 1))], 1)
    relief.pixels[:] = pixels.ravel().tolist()
    relief.filepath_raw = str(ROOT / "relief.png")
    relief.file_format = "PNG"
    relief.save()
    packed = bpy.data.images.load(relief.filepath_raw)
    packed.colorspace_settings.name = "Non-Color"
    packed.pack()
    Path(relief.filepath_raw).unlink()

    # Blender 5.3 calc_tangents rejects any n-gon; the default cylinder caps are 32-gons.
    bpy.ops.mesh.primitive_cylinder_add(location=(-1.1, 0, 1), rotation=(.5, .3, 0))
    cylinder = bpy.context.object
    cylinder.name = "ngon"
    bpy.ops.object.shade_smooth_by_angle()
    cylinder.data.materials.append(normal_material("tangent", packed, "TANGENT"))

    # Corner strengths change sign inside triangles; one triangle is entirely nonpositive.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=2, size=2.4, location=(1.4, .4, 0))
    plane = bpy.context.object
    plane.name = "mixed"
    plane.rotation_euler = (.25, -.2, .3)
    strengths = plane.data.attributes.new("Mixed", "FLOAT", "CORNER")
    values = [1.4, -.8, .6, -1.5, -.3, -.6, -.2, -.9, 2.2, -.4, .9, .5]
    strengths.data.foreach_set("value", (values * 2)[:len(strengths.data)])
    plane.data.materials.append(normal_material("object", packed, "OBJECT", "Mixed"))

    # Hidden from the camera: invalid inputs must be dropped per triangle, never rejected scene-wide.
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, location=(0, -12, 0))
    broken = bpy.context.object
    broken.name = "broken"
    broken.data.uv_layers.active.data[0].uv = (float("nan"), 0)
    broken.data.materials.append(bpy.data.materials["tangent"])
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2, location=(3, -12, 0))
    poisoned = bpy.context.object
    poisoned.name = "poisoned"
    bad = poisoned.data.attributes.new("Mixed", "FLOAT", "CORNER")
    bad.data.foreach_set("value", [float("nan")] + [1] * (len(bad.data) - 1))
    poisoned.data.materials.append(bpy.data.materials["object"])
    # An inverse transpose beyond the loader's 1e12 limit must be rescaled.
    bpy.ops.mesh.primitive_plane_add(location=(-3, -12, 0))
    bpy.context.object.name = "tiny"
    bpy.context.object.scale = (1e-13, 1, 1e13)  # unit determinant, inverse column 1e13
    bpy.context.object.data.materials.append(bpy.data.materials["object"])
    bpy.context.object.data.attributes.new("Mixed", "FLOAT", "CORNER").data.foreach_set("value", [1] * 4)

    scene.render.filepath = str(ROOT / "ref.exr")
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "scene.blend"))
    check_exporter(scene)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    np.save(ROOT / "ref.npy", np.array(image.pixels[:]).reshape(H, W, 4)[:, :, :3])


def suffix_values(line, name):
    return [float(x) for x in line[line.index(" %s " % name):].split()[3:]]


def check_exporter(scene):
    import bpy

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import export_blender as exporter

    _, tris, _, _ = exporter.collect_for_render(scene)
    # Objects behind the camera sit near y = -12.
    hidden = lambda line: float(line.split()[3]) < -10
    material = lambda line, name: line.split()[1].endswith("_" + name)
    tangent = [line for line in tris if " normal " in line]
    # Visible cylinder: every triangle, caps included, gets unit tangents and unit base normals.
    assert sum(not hidden(line) for line in tangent) == CYLINDER_TRIS
    # The NaN UV drops only the triangles that use it.
    broken = [line for line in tris if hidden(line) and material(line, "tangent")]
    assert 0 < sum(" normal " in line for line in broken) < len(broken), broken
    for line in tangent:
        v = np.array(suffix_values(line, "normal"))
        frames, bases = v[7:19].reshape(3, 4), v[19:28].reshape(3, 3)
        assert np.allclose(np.linalg.norm(frames[:, :3], axis=1), 1, atol=1e-6)
        assert np.all(np.abs(frames[:, 3]) == 1)
        assert np.allclose(np.linalg.norm(bases, axis=1), 1, atol=1e-6)
        assert np.all(np.abs(np.sum(frames[:, :3] * bases, 1)) < 1e-3)

    # The triangulated fallback matches calc_tangents wherever both apply. An ico sphere has only
    # triangles, so loop triangles and polygons share corners; sharp edges, flat faces and the UV seam
    # exercise split normals and welding.
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2)
    ico = bpy.context.object
    ico.data.polygons.foreach_set("use_smooth", [i % 7 != 0 for i in range(len(ico.data.polygons))])
    ico.data.edges[3].use_edge_sharp = ico.data.edges[11].use_edge_sharp = True
    me = ico.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    me.calc_loop_triangles()
    basis = me.uv_layers.active.name
    triangles = exporter.triangle_tangents(me, basis, me.corner_normals)
    me.calc_tangents(uvmap=basis)
    for t in me.loop_triangles:
        for j, i in enumerate(t.loops):
            v, sign = triangles[3 * t.index + j]
            assert (v - me.loops[i].tangent).length < 2e-3 and sign == me.loops[i].bitangent_sign, (t.index, j)
    ico.to_mesh_clear()
    bpy.data.objects.remove(ico)

    # Raw strengths keep their sign; only all-nonpositive triangles are dropped.
    plane = bpy.data.objects["mixed"].evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    plane.calc_loop_triangles()
    raw = plane.attributes["Mixed"].data
    expected = sorted(tuple(round(raw[i].value, 4) for i in t.loops) for t in plane.loop_triangles
                      if any(raw[i].value > 0 for i in t.loops))
    bpy.data.objects["mixed"].to_mesh_clear()
    visible = [line for line in tris if not hidden(line) and material(line, "object")]
    mixed = sorted(tuple(round(x, 4) for x in suffix_values(line, "object_normal")[6:9])
                   for line in visible if " object_normal " in line)
    assert mixed == expected, (mixed, expected)
    assert any(x < 0 for v in mixed for x in v) and len(mixed) < len(visible)
    # The NaN corner drops the two triangles of its quad; the tiny plane's columns are rescaled, not rejected.
    hidden_objects = [line for line in tris if hidden(line) and material(line, "object")]
    assert sum(" object_normal " in line for line in hidden_objects) == len(hidden_objects) - 2
    assert sum(abs(float(line.split()[2]) + 3) < 1e-6 and " object_normal " in line for line in hidden_objects) == 2
    for line in hidden_objects:
        if " object_normal " in line:
            columns = suffix_values(line, "object_normal")[18:27]
            assert max(abs(c) for c in columns) == 1, columns
    print("exporter checks passed", flush=True)


def compare(exes):
    from verify import read

    ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["blender", "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__, "--", "generate"], check=True)
    scene = ROOT / "scene.br"
    result = subprocess.run(["blender", "-b", ROOT / "scene.blend", "--python-exit-code", "1",
                             "-P", "tools/export_blender.py", "--", scene], check=True, capture_output=True, text=True)
    assert result.stderr.count("invalid normal frame") == 2, result.stderr
    assert "cannot compute tangents" not in result.stderr, result.stderr
    ref = np.load(ROOT / "ref.npy")
    for exe in exes:
        out = ROOT / (Path(exe).name + ".pfm")
        subprocess.run([exe, scene, out, str(W), str(H), "256", "2", "37"], check=True)
        rgb = np.array(read(out, W, H)).reshape(H, W, 3)
        error = np.linalg.norm(rgb - ref) / np.linalg.norm(ref)
        print(exe, "relative L2", error, flush=True)
        assert error < .02


if __name__ == "__main__":
    if "bpy" in sys.modules:
        generate()
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        compare(sys.argv[1:] or ["build/br"])
