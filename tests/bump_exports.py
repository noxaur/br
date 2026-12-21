"""Blender Bump export regressions: record layout, guards, warnings and the Liberty Prime Weathered steel.

  python3 tests/bump_exports.py [path/to/Liberty Prime.blend]

The synthetic scene always runs. It covers a standalone Bump, a Bump layered over Bevel and an object-space
Normal Map, Invert, zero strength, clamping, unsupported sources and invalid coordinates or transforms.
The Liberty Prime file is checked only when given as the argument or in BR_LIBERTY_PRIME; a given path
that does not exist is an error. Nothing is rendered or uploaded. Set BLENDER to choose the Blender executable.
"""
import contextlib
import io
import math
import os
from pathlib import Path
import subprocess
import sys

BUMP_VALUES = 5 + 9 + 9  # strength distance filter_width detail rough, positions, rows


def exporter():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import export_blender

    return export_blender


def collect(scene):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        _, tris, _, _ = exporter().collect_for_render(scene)
    return tris, err.getvalue()


def unsupported_radius(tree, bevel):
    unsupported = tree.nodes.new("ShaderNodeMath")
    unsupported.operation = "SINH"
    tree.links.new(tree.nodes.new("ShaderNodeLightPath").outputs["Ray Depth"], unsupported.inputs[0])
    tree.links.new(unsupported.outputs[0], bevel.inputs["Radius"])


def bump_values(line):
    """Return the numbers after ' bump ', checking that it ends the record."""
    values = line[line.index(" bump ") + 6:].split()
    assert len(values) == BUMP_VALUES, line
    return [float(x) for x in values]


def suffix(line, name):
    """Return the record suffix from ' name ' up to ' bump ' (or the end)."""
    rest = line[line.index(" %s " % name):]
    return rest[:rest.index(" bump ")] if " bump " in rest else rest


def owned(tris, material):
    return [line for line in tris if line.split()[1].endswith("_" + material)]


def noise(tree, scale=7.0, detail=3.0, rough=.4):
    node = tree.nodes.new("ShaderNodeTexNoise")
    node.noise_dimensions, node.noise_type, node.normalize = "3D", "FBM", True
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    node.inputs["Roughness"].default_value = rough
    coords = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(coords.outputs["Object"], node.inputs["Vector"])
    return node


def bump_material(name, layered=False, strength=.6, distance=.05, invert=False, width=None, inner=False, **kw):
    """Diffuse <- Bump(Height <- noise) [<- Bevel <- object Normal Map]; returns (material, nodes)."""
    import bpy

    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.name = "Outer bump"
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    bump.invert = invert
    if width is not None:
        bump.inputs["Filter Width"].default_value = width
    tex = noise(tree, **kw)
    tree.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], diffuse.inputs["Normal"])
    nodes = {"bump": bump, "noise": tex, "diffuse": diffuse}
    if layered:
        bevel = tree.nodes.new("ShaderNodeBevel")
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.space = "OBJECT"
        image = tree.nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images["Relief"]
        tree.links.new(image.outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs[0], bevel.inputs["Normal"])
        below = bevel
        if inner:
            deeper = tree.nodes.new("ShaderNodeBump")
            deeper.name = "Inner bump"
            tree.links.new(tex.outputs["Fac"], deeper.inputs["Height"])
            tree.links.new(bevel.outputs[0], deeper.inputs["Normal"])
            below = deeper
        tree.links.new(below.outputs[0], bump.inputs["Normal"])
        nodes.update(bevel=bevel, normal=normal)
    return mat, nodes


def plane(name, mat, location, rotation=(.3, -.2, .5), scale=(1.5, .7, 1.2), cuts=1):
    import bpy

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts + 1, y_subdivisions=cuts + 1, location=location)
    ob = bpy.context.object
    ob.name = name
    ob.rotation_euler, ob.scale = rotation, scale
    ob.data.materials.append(mat)
    return ob


def check_record(line, ob, me, t, scale, strength, distance, width, detail, rough):
    v = bump_values(line)
    assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(v[:5], (strength, distance, width, detail, rough))), line
    assert float(v[3]).is_integer() == float(detail).is_integer()
    expected = [scale * c for i in t.vertices for c in me.vertices[i].co]
    assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(v[5:14], expected)), (v[5:14], expected)
    rows = ob.matrix_world.to_3x3().inverted()
    expected = [scale * c for row in rows.row for c in row]
    assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(v[14:], expected)), (v[14:], expected)
    # rows @ dP_world is the noise-space offset of a world-space offset.
    from mathutils import Matrix, Vector
    m = Matrix([v[14:17], v[17:20], v[20:23]])
    d = Vector((.01, -.02, .03))
    world = ob.matrix_world.to_3x3() @ d
    assert ((m @ world) - scale * d).length < 1e-5


def synthetic():
    import bpy
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 64, 48
    bpy.ops.object.camera_add(location=(0, -8, 3), rotation=(1.2, 0, 0))
    scene.camera = bpy.context.object
    relief = bpy.data.images.new("Relief", width=2, height=2)
    relief.colorspace_settings.name = "Non-Color"
    relief.pixels[:] = np.tile([.6, .5, .9, 1], 4).tolist()

    cases = {}
    cases["standalone"] = bump_material("standalone", strength=.6, distance=.05, scale=7, detail=3, rough=.4)
    cases["layered"] = bump_material("layered", layered=True, strength=.33, distance=.0015, scale=148, detail=2, rough=.65)
    cases["invert"] = bump_material("invert", invert=True, distance=.2, width=.3)
    cases["zero"] = bump_material("zero", layered=True, strength=0)
    cases["huge"] = bump_material("huge", strength=1e20, distance=-1e20)
    cases["inner"] = bump_material("inner", layered=True, inner=True)
    cases["ramp"] = bump_material("ramp", layered=True)
    cases["detail"] = bump_material("detail", layered=True, detail=9)
    cases["fractional"] = bump_material("fractional", layered=True, detail=3.2)
    cases["linked"] = bump_material("linked", layered=True)
    cases["uv"] = bump_material("uv", layered=True)
    cases["width"] = bump_material("width", layered=True, width=0)
    cases["far"] = bump_material("far", scale=1e29)
    cases["singular"] = bump_material("singular")
    cases["nonormal"] = bump_material("nonormal", layered=True)

    # Unsupported Height source: a Color Ramp between Noise and Bump.
    tree = cases["ramp"][0].node_tree
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    tree.links.new(cases["ramp"][1]["noise"].outputs["Fac"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], cases["ramp"][1]["bump"].inputs["Height"])
    # Linked Strength.
    tree = cases["linked"][0].node_tree
    value = tree.nodes.new("ShaderNodeValue")
    tree.links.new(value.outputs[0], cases["linked"][1]["bump"].inputs["Strength"])
    # Noise on UV coordinates.
    tree = cases["uv"][0].node_tree
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["UV"], cases["uv"][1]["noise"].inputs["Vector"])
    # Unsupported Normal Map under a supported Bump: the Bump stays.
    cases["nonormal"][1]["normal"].space = "WORLD"

    objects = {}
    for i, (name, (mat, _)) in enumerate(cases.items()):
        objects[name] = plane(name, mat, ((i % 5) * 3 - 6, (i // 5) * 3, 0))
        if name in ("layered", "zero", "inner", "ramp", "detail", "linked", "uv", "width"):
            objects[name].data.attributes.new("unused", "FLOAT", "CORNER")
    # Object coordinates of 20 times noise Scale 1e29 exceed 1e30; rows (Scale / 20) stay in range.
    from mathutils import Matrix
    objects["far"].data.transform(Matrix.Scale(20, 4))
    objects["far"].scale = (1 / 20,) * 3
    objects["singular"].scale = (1, 0, 1)
    # A second instance shares the material and keeps object-space coordinates.
    twin = plane("twin", cases["standalone"][0], (5, 6, 2), rotation=(-.4, .9, 0), scale=(-2, 1, .5))

    # Exercise the original chains first, then require the older partial
    # export behavior when the Bevel itself has an unsupported live radius.
    records, diagnostics = collect(scene)
    for name, count in (("layered", 1), ("inner", 2), ("fractional", 1)):
        nodes = [line.split() for line in records if line.startswith("node ") and
                 line.split()[1].endswith("_" + name)]
        assert sum(row[3] == "bevel" for row in nodes) == 1, (name, diagnostics)
        assert sum(row[3] == "bump" for row in nodes) == count, (name, diagnostics)
        assert not any(f"material {name}:" in line for line in diagnostics.splitlines()), diagnostics
    for mat, nodes in cases.values():
        if "bevel" in nodes:
            unsupported_radius(mat.node_tree, nodes["bevel"])

    tris, err = collect(scene)
    print(err, end="")
    lines = {name: owned(tris, name) for name in cases}
    deps = bpy.context.evaluated_depsgraph_get()

    def verify(name, ob, *params):
        me = ob.evaluated_get(deps).to_mesh()
        me.calc_loop_triangles()
        expected = {f_tri(ob, me, t): t for t in me.loop_triangles}
        seen = 0
        for line in lines[name]:
            key = tuple(round(float(x), 4) for x in line.split()[2:11])
            if key in expected:
                check_record(line, ob, me, expected[key], *params)
                seen += 1
        assert seen == len(me.loop_triangles), (name, seen)
        ob.to_mesh_clear()

    verify("standalone", objects["standalone"], 7, .6, .05, .1, 3, .4)
    verify("standalone", twin, 7, .6, .05, .1, 3, .4)
    assert all(" object_normal " not in line and " normal " not in line for line in lines["standalone"])
    verify("layered", objects["layered"], 148, .33, .0015, .1, 2, .65)
    # Bump follows the preserved object-space map, which matches the same map without Bump.
    assert all(line.index(" object_normal ") < line.index(" bump ") for line in lines["layered"])
    verify("fractional", objects["fractional"], 7, .6, .05, .1, 3.2, .4)
    verify("invert", objects["invert"], 7, .6, -.2, .3, 3, .4)
    verify("huge", objects["huge"], 7, 1e12, -1e12, .1, 3, .4)
    # Outer Bump kept over an inner Bump that is dropped.
    assert all(" bump " in line and " object_normal " in line for line in lines["inner"])
    assert "material inner: Inner bump effect omitted" in err
    assert "material layered: Bevel effect omitted, following its Normal input" in err
    # The unsupported Normal Map is dropped, the Bump kept.
    assert all(" bump " in line and " object_normal " not in line for line in lines["nonormal"])
    assert "material nonormal: unsupported normal map, ignoring normal map" in err
    # Zero strength is a silent no-op; the map is identical to the layered one.
    assert lines["zero"] and all(" bump " not in line and " object_normal " in line for line in lines["zero"])
    assert "material zero: Outer bump" not in err
    reference = sorted(suffix(line, "object_normal") for line in lines["layered"])
    for name, reason in (("ramp", "unsupported Bump height noise"), ("detail", "unsupported Bump height parameters"),
                         ("linked", "unsupported Bump parameter link"), ("uv", "unsupported Bump height coordinates"),
                         ("width", "unsupported Bump filter width")):
        assert all(" bump " not in line and " object_normal " in line for line in lines[name]), name
        assert "material %s: Outer bump: %s, effect omitted" % (name, reason) in err, (name, err)
    # Unsupported Bumps preserve the same underlying map (same object placement aside).
    assert all(len(suffix(line, "object_normal").split()) == 30 for line in lines["ramp"])
    assert reference and all(len(r.split()) == 30 for r in reference)
    # Coordinates beyond 1e30 or a singular transform drop only the Bump.
    assert lines["far"] and all(" bump " not in line for line in lines["far"])
    assert "_far, ignoring bump on affected faces" in err and err.count("invalid bump coordinates") == 1
    assert lines["singular"] and all(" bump " not in line for line in lines["singular"])
    assert "object singular: invalid bump transform, ignoring bump" in err
    # Every bump record obeys the loader limits.
    for line in tris:
        if " bump " in line:
            v = bump_values(line)
            assert 0 < v[0] <= 1e12 and abs(v[1]) <= 1e12 and v[2] > 0 and 0 <= v[3] <= 8 and 0 <= v[4] <= 1
            assert all(math.isfinite(c) and abs(c) <= 1e30 for c in v[5:])
    print("synthetic bump export checks passed", flush=True)


def f_tri(ob, me, t):
    return tuple(round(float("%.9g" % c), 4) for i in t.vertices for c in ob.matrix_world @ me.vertices[i].co)


def liberty():
    import bpy

    scene = bpy.context.scene
    records, diagnostics = collect(scene)
    ops = {w[3] for line in records if line.startswith("node ") and
           "Weathered_steel" in (w := line.split())[1]}
    assert {"bevel", "bump"} <= ops, diagnostics
    assert "Weathered steel: Bevel effect omitted" not in diagnostics
    # Retain the property-record checks for an explicitly unsupported radius.
    for mat in bpy.data.materials:
        if mat.name.startswith("Weathered steel") and mat.node_tree:
            for bevel in list(mat.node_tree.nodes):
                if bevel.type == "BEVEL":
                    unsupported_radius(mat.node_tree, bevel)
    tris, err = collect(scene)
    steel = [line for line in tris if "Weathered_steel" in line.split()[1]]
    assert steel, "no Weathered steel triangles"
    mapped = [line for line in steel if " bump " in line]
    assert len(mapped) == len(steel), (len(mapped), len(steel))
    for line in mapped:
        v = bump_values(line)
        assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(v[:5], (.33, .0015, .1, 2, .65))), v[:5]
        assert all(math.isfinite(c) and abs(c) <= 1e30 for c in v[5:])
        # Rows are Scale times the inverse world 3x3: never zero for visible instances.
        assert any(abs(c) > 0 for c in v[14:])
    layered = [line for line in mapped if " object_normal " in line]
    assert layered and all(line.index(" object_normal ") < line.index(" bump ") for line in layered)
    assert "Weathered steel: Bevel effect omitted, following its Normal input" in err, err
    # Basalt's Bump reads a non-integer Detail Noise and retains its fractional octave.
    basalt = [line for line in tris if "Basalt" in line.split()[1]]
    assert basalt and all(" bump " in line and not bump_values(line)[3].is_integer() for line in basalt)
    assert not any("Basalt" in line and "unsupported Bump height parameters" in line for line in err.splitlines())
    print("Liberty Prime: %d Weathered steel triangles with bump, %d over object normals" % (len(mapped), len(layered)))
    print("liberty prime bump export checks passed", flush=True)


def run(*args):
    blender = os.environ.get("BLENDER", "blender")
    subprocess.run([blender, "-b", *args[:-1], "--python-exit-code", "1", "-P", __file__, "--", args[-1]], check=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        synthetic() if sys.argv[-1] == "synthetic" else liberty()
    else:
        run("synthetic")
        given = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BR_LIBERTY_PRIME")
        if not given:
            print("skipping Liberty Prime: pass its .blend path or set BR_LIBERTY_PRIME")
        elif not Path(given).is_file():
            sys.exit("Liberty Prime file not found: %s" % given)
        else:
            run(given, "liberty")
