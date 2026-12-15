"""Blender volume-only material export regressions (synthetic, nothing is rendered).

  python3 tests/volume_exports.py [--exporter tools/export_blender.py]

br has no volumetrics. A material whose Cycles output has a Volume link but no Surface link renders in Cycles
as a transparent boundary around the volume, so its faces must be omitted, with a warning, rather than
exported as opaque default-gray diffuse. Checked cases:
  volume_only    every face volume-only: no triangles, one warning naming the material
  mixed_slots    one object, faces split between a diffuse slot and a volume-only slot: only the diffuse
                 faces export, with the diffuse color
  surface        diffuse surface, no volume: all faces, no warning
  surface_volume diffuse surface plus volume: all faces with the surface color (volume ignored)
  eevee_surface  EEVEE output has a Surface, the active Cycles output is volume-only: omitted
  cycles_surface Cycles output has a Surface, an EEVEE output is volume-only: all faces
  inactive_out   two All outputs, the active one is volume-only: omitted
Set BLENDER to choose the Blender executable.
"""
import argparse
import contextlib
import io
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
        mats, tris, _, _ = mod.collect_for_render(scene)
    return mats, tris, err.getvalue()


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

    mats, tris, err = collect(exporter_path, scene)
    counts = {}
    for line in tris:
        if line.startswith("tri "):
            counts[line.split()[1]] = counts.get(line.split()[1], 0) + 1
    # (object, material) pairs named by the exporter's volume-only warning; any other stderr is printed below
    warned = set(re.findall(r"^export_blender: warning: object (\S+): material (\S+) is volume-only \(Volume linked, "
                            r"Surface unlinked\), omitting \d+ triangles", err, re.M))
    stray_warn = {w for w in warned if w[0] not in cases}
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
