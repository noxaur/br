"""Blender volume-only material export regressions (synthetic, nothing is rendered).

  python3 tests/volume_exports.py [--exporter tools/export_blender.py]

A material whose Cycles output has a Volume link but no Surface link renders in Cycles as a transparent
boundary around the volume, so its faces must be omitted rather than exported as opaque default-gray diffuse.
Unsupported volumes warn; supported ones (closed convex volumes, constant Volume Scatter, Volume Absorption
or Add Shader) export a medium record instead. Checked cases:
  volume_only    every face volume-only: no triangles, one warning naming the material
  mixed_slots    one object, faces split between a diffuse slot and a volume-only slot: only the diffuse
                 faces export, with the diffuse color
  surface        diffuse surface, no volume: all faces, no warning
  surface_volume diffuse surface plus volume: all faces with the surface color and the volume
  eevee_surface  EEVEE output has a Surface, the active Cycles output is volume-only: omitted
  cycles_surface Cycles output has a Surface, an EEVEE output is volume-only: all faces
  inactive_out   two All outputs, the active one is volume-only: omitted
Medium cases (no triangles; the record or the warning reason is checked):
  hg_box         Henyey-Greenstein scatter on a scaled box turned 90 degrees: medium, alpha 0
  rotated_box    local bounds and world transform for a rotated box
  sphere         all 80 outward hull planes on a convex mesh
  draine_add     Add Shader of Draine scatter and absorption: both coefficients, g and alpha
  absorb_only    absorption with a reroute and a negative-density scatter on the other Add input: g 0, alpha 0
  g_clamp        anisotropy 1 is clamped to 0.999 as in Cycles
  nonconvex      complete triangle shell with matching world bounds
  open_box, flipped: warn, no medium. Linked density and mixed phases become fields.
Also: lights hidden from volume scatter end in novolume (Light.volume_factor is ignored), surface and world volumes both export.
Set BLENDER to choose the Blender executable.
"""
import argparse
import contextlib
import io
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CUBE = 12
RGB = (0.2, 0.5, 0.7)


def collect(exporter_path, scene):
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_blender", exporter_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        mats, tris, records, _ = mod.collect_for_render(scene)
        mod.world_rgb(scene)
    return mats, tris, records, err.getvalue()


def volume_material(name, closures):
    """closures: list of (kind, color, density, phase, g, alpha) Add-ed together; kind "scatter" or "absorb";
    a density of None links a Noise Texture to it."""
    import bpy

    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    socket = out.inputs["Volume"]
    for i, (kind, color, density, phase, g, alpha) in enumerate(closures):
        if kind == "principled":
            n = tree.nodes.new("ShaderNodeVolumePrincipled")
        else:
            n = tree.nodes.new("ShaderNodeVolumeScatter" if kind == "scatter" else "ShaderNodeVolumeAbsorption")
            n.inputs["Color"].default_value = (*color, 1)
            if density is None:
                tree.links.new(tree.nodes.new("ShaderNodeTexNoise").outputs[0], n.inputs["Density"])
            else:
                n.inputs["Density"].default_value = density
            if kind == "scatter":
                n.phase = phase
                n.inputs["Anisotropy"].default_value = g
                if phase == "DRAINE":
                    n.inputs["Alpha"].default_value = alpha
        if i + 1 < len(closures):
            if name == "weighted":
                add = tree.nodes.new("ShaderNodeMixShader")
                factor = tree.nodes.new("ShaderNodeValue")
                factor.outputs[0].default_value = .25
                tree.links.new(factor.outputs[0], add.inputs[0])
            else:
                add = tree.nodes.new("ShaderNodeAddShader")
            tree.links.new(add.outputs[0], socket)
            tree.links.new(n.outputs[0], add.inputs[-2])
            socket = add.inputs[-1]
        elif kind == "absorb":  # route the last closure through a reroute
            r = tree.nodes.new("NodeReroute")
            tree.links.new(r.outputs[0], socket)
            tree.links.new(n.outputs[0], r.inputs[0])
        else:
            tree.links.new(n.outputs[0], socket)
    return mat


SCATTER = ("scatter", (0.392, 0.681, 0.88), 0.012, "HENYEY_GREENSTEIN", 0.31, 0)
DRAINE = ("scatter", (0.392, 0.681, 0.88), 0.012, "DRAINE", 0.31, 0.61)
ABSORB = ("absorb", (0.72, 0.91, 1.0), 0.112, None, 0, 0)


def medium_cases():
    """object: (closures, mesh kind, location, scale, z rotation, expected medium values or None = warns)."""
    hg = [0.004704, 0.008172, 0.01056, 0, 0, 0, 0.31, 0]
    return {
        # unit cube scaled (2, 3, 4) and turned 90 degrees about z spans 3 x 2 x 4
        "hg_box": ([SCATTER], "cube", (1, 20, 2), (2, 3, 4), math.pi / 2,
                   [-0.5, 19, 0] + [2.5, 21, 4] + hg),
        "weighted": ([SCATTER, ABSORB], "cube", (5, 20, 0), (1, 1, 1), 0,
                     [4.5, 19.5, -.5, 5.5, 20.5, .5, .003528, .006129, .00792, .00784, .00252, 0, .31, 0]),
        "draine_add": ([DRAINE, ABSORB], "cube", (10, 20, 0), (1, 1, 1), 0,
                       [9.5, 19.5, -0.5, 10.5, 20.5, 0.5, 0.004704, 0.008172, 0.01056, 0.03136, 0.01008, 0, 0.31, 0.61]),
        "absorb_only": ([("scatter", (1, 1, 1), -1.0, "DRAINE", 0.5, 0.5), ABSORB], "cube", (20, 20, 0), (1, 1, 1), 0,
                        [19.5, 19.5, -0.5, 20.5, 20.5, 0.5, 0, 0, 0, 0.03136, 0.01008, 0, 0, 0]),
        "g_clamp": ([("scatter", (1, 1, 1), 0.5, "HENYEY_GREENSTEIN", 1.0, 0)], "cube", (30, 20, 0), (1, 1, 1), 0,
                    [29.5, 19.5, -0.5, 30.5, 20.5, 0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0.999, 0]),
        "linked_density": ([("scatter", (1, 1, 1), None, "HENYEY_GREENSTEIN", 0, 0)], "cube", (0, 30, 0), (1, 1, 1), 0,
                           "field 1"),
        "rotated_box": ([SCATTER], "cube", (10, 30, 0), (1, 1, 1), 0.5,
                        [-.5] * 3 + [.5] * 3 + hg + [math.cos(.5), -math.sin(.5), 0, 10,
                                                     math.sin(.5), math.cos(.5), 0, 30, 0, 0, 1, 0]),
        "sphere": ([SCATTER], "sphere", (20, 30, 0), (1, 1, 1), 0,
                   [19.5, 29.5, -.5, 20.5, 30.5, .5] + hg),
        "nonconvex": ([SCATTER], "dent", (20, 40, 0), (1, 1, 1), 0, [19.5, 39.5, -.5, 20.5, 40.5, .5] + hg),
        "open_box": ([SCATTER], "open", (30, 30, 0), (1, 1, 1), 0, "box faces are missing"),
        "flipped": ([SCATTER], "flipped", (40, 30, 0), (1, 1, 1), 0, "flipped normals"),
        "mixed_phase": ([SCATTER, DRAINE], "cube", (50, 30, 0), (1, 1, 1), 0, "field 2"),
        "hidden": ([SCATTER], "cube", (60, 30, 0), (1, 1, 1), 0, [59.5, 29.5, -.5, 60.5, 30.5, .5] + hg),
        "principled_add": ([SCATTER, ("principled",) + (None,) * 5], "cube", (70, 30, 0), (1, 1, 1), 0,
                           "field 2"),
    }


def medium_object(name, mat, kind, location, scale, rot):
    import bmesh
    import bpy

    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    if kind == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=6, radius=0.5)
    else:
        bmesh.ops.create_cube(bm, size=1.0)
        if kind == "dent":
            bm.verts.ensure_lookup_table()
            bm.verts[0].co *= -.4
        if kind == "open":
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES_ONLY")
        if kind == "flipped":
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.location, ob.scale, ob.rotation_euler = location, scale, (0, 0, rot)
    if name == "hidden":
        ob.visible_shadow = False
    bpy.context.scene.collection.objects.link(ob)
    return ob


def material(name, surface=True, volume=False, outputs=None):
    """outputs: list of (target, surface, volume, active); default is one All output."""
    import bpy

    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (*RGB, 1)
    vol = tree.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = 2.0
    vol.inputs["Blackbody Intensity"].default_value = 1.0
    if name != "surface_volume":
        # Keep a genuinely unsupported linked input as a diagnostic control.
        tree.links.new(tree.nodes.new("ShaderNodeLightPath").outputs["Ray Depth"], vol.inputs["Density"])
    made = []
    for target, s, v, active in outputs or [("ALL", surface, volume, True)]:
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        out.target = target
        if s:
            tree.links.new(diffuse.outputs[0], out.inputs["Surface"])
        if v:
            tree.links.new(vol.outputs[0], out.inputs["Volume"])
        made.append((out, active))
    for out, active in made:
        out.is_active_output = active
    return mat


def cube(name, mats, location, split=False):
    import bmesh
    import bpy

    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    if split:  # faces 0..2 -> slot 0, faces 3..5 -> slot 1
        for i, p in enumerate(me.polygons):
            p.material_index = 0 if i < 3 else 1
    ob = bpy.data.objects.new(name, me)
    ob.location = location
    bpy.context.scene.collection.objects.link(ob)
    return ob


def synthetic(exporter_path):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    bpy.ops.object.camera_add(location=(0, -12, 4), rotation=(1.25, 0, 0))
    scene.camera = bpy.context.object

    cases = {
        # object: (materials, split, expected triangles per material, volume-only material that warns)
        "volume_only": ([material("volume_only", surface=False, volume=True)], False, {"volume_only": 0}, "volume_only"),
        "mixed_slots": ([material("mixed_surface"), material("mixed_volume", surface=False, volume=True)], True,
                        {"mixed_surface": 6, "mixed_volume": 0}, "mixed_volume"),
        "surface": ([material("surface")], False, {"surface": CUBE}, None),
        "surface_volume": ([material("surface_volume", volume=True)], False, {"surface_volume": CUBE}, None),
        "eevee_surface": ([material("eevee_surface", outputs=[("EEVEE", True, False, True), ("CYCLES", False, True, True)])],
                          False, {"eevee_surface": 0}, "eevee_surface"),
        "cycles_surface": ([material("cycles_surface", outputs=[("CYCLES", True, False, True), ("EEVEE", False, True, True)])],
                           False, {"cycles_surface": CUBE}, None),
        "inactive_out": ([material("inactive_out", outputs=[("ALL", True, False, False), ("ALL", False, True, True)])],
                         False, {"inactive_out": 0}, "inactive_out"),
    }
    for i, (name, (mats, split, _, _)) in enumerate(cases.items()):
        cube(name, mats, (3 * (i - 3), 0, 0), split)
    # sanity on the fixture: Cycles must select the output this test means
    for name in ("eevee_surface", "cycles_surface", "inactive_out"):
        out = bpy.data.materials[name].node_tree.get_output_node("CYCLES")
        assert out is not None, name
        want = name == "cycles_surface"
        assert out.inputs["Surface"].is_linked == want, (name, out.target)
        assert out.inputs["Volume"].is_linked != want, (name, out.target)

    media = medium_cases()
    for name, (closures, kind, location, scale, rot, _) in media.items():
        medium_object(name, volume_material(name, closures), kind, location, scale, rot)
    # lights: hidden from volume scatter -> novolume; Light.volume_factor alone changes nothing
    for name, kind, hidden, factor in (("lamp_hidden", "POINT", True, 1.0), ("lamp_factor", "POINT", False, 0.0),
                                       ("panel_hidden", "AREA", True, 1.0)):
        light = bpy.data.lights.new(name, kind)
        light.volume_factor = factor
        ob = bpy.data.objects.new(name, light)
        ob.visible_volume_scatter = not hidden
        scene.collection.objects.link(ob)
    world = bpy.data.worlds.new("hazy")
    if world.node_tree is None:
        world.use_nodes = True
    output = next(n for n in world.node_tree.nodes if n.type == "OUTPUT_WORLD")
    world.node_tree.links.new(world.node_tree.nodes.new("ShaderNodeVolumeScatter").outputs[0], output.inputs["Volume"])
    scene.world = world

    mats, tris, records, err = collect(exporter_path, scene)
    counts = {}
    for line in tris:
        if line.startswith("tri "):
            counts[line.split()[1]] = counts.get(line.split()[1], 0) + 1
    # (object, material) pairs named by the exporter's volume-only warning; any other stderr is printed below
    warned = set(re.findall(r"^export_blender: warning: object (\S+): material (\S+) is volume-only \(Volume linked, "
                            r"Surface unlinked\), omitting \d+ triangles", err, re.M))
    reasons = dict(re.findall(r"^export_blender: warning: object (\S+): material \S+ is volume-only .*?; its volume is "
                              r"not exported \((.*)\), so these faces render transparent$", err, re.M))
    stray_warn = {w for w in warned if w[0] not in cases and w[0] not in media}
    failed = 0
    total_expected = 0
    for name, (_, _, expect, warns) in cases.items():
        for suffix, want in expect.items():
            total_expected += want
            got = sum(n for m, n in counts.items() if m.split("_", 1)[-1] == suffix)
            ok = got == want
            if want and ok:
                mid = next(m for m in counts if m.split("_", 1)[-1] == suffix)
                # Each mats entry is the rest of the mat record, starting with the RGB color.
                color = [float(x) for x in mats[mid].split()[:3]]
                if len(color) != 3 or any(abs(a - b) > 1e-6 for a, b in zip(color, RGB)):
                    ok = False
                    print("  %s exported color %s, expected %s" % (suffix, color, RGB))
            failed += not ok
            print("%-15s %-15s triangles %3d expected %3d %s" % (name, suffix, got, want, "ok" if ok else "FAIL"))
        want_warn = {(name, warns)} if warns else set()
        got_warn = {w for w in warned if w[0] == name}
        ok = got_warn == want_warn
        failed += not ok
        print("%-15s %-15s volume warnings %s expected %s %s"
              % (name, "", sorted(m for _, m in got_warn), sorted(m for _, m in want_warn), "ok" if ok else "FAIL"))
    got_media, fields, worlds = [], [], []
    for record in records:
        if record.startswith("medium "):
            values = record.split()[1:]
            if "field" in values:
                fields.append(values)
                continue
            if float(values[0]) <= -1e15:
                worlds.append(values)
                continue
            if "hidden" in values:
                assert values[-2:] == ["hidden", "32"] and float(values[0]) == 59.5
                values = values[:-2]
            if "shell" in values:
                assert values[14:16] == ["shell", "12"] and len(values) == 16 + 9*12
                assert len(set(zip(*[iter(values[16:])]*3))) == 8
                values = values[:14]
            elif "hull" in values:
                assert values[14:16] == ["hull", "80"]
                assert len(values) == 16 + 4*80
                for i in range(16, len(values), 4):
                    x, y, z, h = map(float, values[i:i+4])
                    assert .4 < h - 20*x - 30*y <= .5
                values = values[:14]
            elif len(values) > 14:
                assert values.pop(14) == "transform"
            got_media.append([float(x) for x in values])
    want_media = [m[-1] for m in media.values() if not isinstance(m[-1], str)]
    for name, m in media.items():
        want = m[-1]
        if isinstance(want, str) and want.startswith("field"):
            matches = [v for v in fields if float(v[0]) == m[2][0]-.5 and float(v[1]) == m[2][1]-.5]
            ok = len(matches) == int(want.split()[1]) and (name, name) not in warned
            if not ok:
                print(name, "missing fields", matches)
        elif isinstance(want, str):
            ok = (name, name) in warned and want in reasons.get(name, "")
            print("%-15s warns: %s %s" % (name, reasons.get(name), "ok" if ok else "FAIL (want %r)" % want))
        else:
            hit = [g for g in got_media if len(g) == len(want) and all(abs(a - b) <= 1e-6 * max(1, abs(b))
                                                                        for a, b in zip(g, want))]
            ok = len(hit) == 1 and (name, name) not in warned
            print("%-15s medium %s %s" % (name, " ".join("%.6g" % x for x in want), "ok" if ok else "FAIL"))
        failed += not ok
    if len(got_media) != len(want_media):
        failed += 1
        print("medium records %d expected %d FAIL" % (len(got_media), len(want_media)))
    # Each homogeneous volume-only world-aligned box needs its own
    # coincident-exit marker immediately after the medium it qualifies.
    marked = [records[i-1].split() for i, line in enumerate(records) if line == "volume_exit_priority"]
    assert all(row[0] == "medium" for row in marked), marked
    assert sorted(round(float(row[1]), 6) for row in marked) == [-.5, 4.5, 9.5, 19.5, 29.5, 59.5], marked
    lamps = {line.split()[0] + (" novolume" if line.endswith(" novolume") else "") for line in records
             if line != "volume_exit_priority" and not line.startswith(("medium ", "volume_node "))}
    expect = [r for r in records if r.endswith(" novolume")]
    ok = len(expect) == 2 and sum(r.startswith("point ") for r in records) == 2 and lamps == {
        "point", "point novolume", "area novolume"}
    failed += not ok
    print("novolume on the two hidden lights only: %s %s" % (sorted(lamps), "ok" if ok else "FAIL"))
    assert len(worlds) == 1 and float(worlds[0][6]) > 0, worlds
    assert len(fields) == 6 and any(float(v[0]) == -.5 and "emission" in v for v in fields), fields
    assert "unsupported volume light path Ray Depth" in err
    assert "material surface_volume:" not in err and "world volume is not exported" not in err
    if stray_warn:
        failed += 1
        print("volume warnings for unknown objects: %s FAIL" % sorted(stray_warn))
    stray = sum(counts.values()) - total_expected
    if stray:
        failed += 1
        print("unexpected extra triangles (e.g. default material): %d FAIL %s" % (stray, counts))
    if err.strip():
        print("exporter stderr:\n" + err.rstrip())
    if failed:
        sys.exit("%d volume export check(s) failed" % failed)
    print("volume export checks passed", flush=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        synthetic(sys.argv[sys.argv.index("--") + 1])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
        a = p.parse_args()
        blender = os.environ.get("BLENDER", "blender")
        subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--",
                        str(Path(a.exporter).resolve())], check=True)
