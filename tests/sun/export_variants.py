"""Blender scenes for tests/sun.py's live exporter variants (one .blend per variant).

Usage: blender -b --factory-startup --python export_variants.py -- OUTDIR
Writes OUTDIR/VARIANT.blend and OUTDIR/expected.json. Each variant changes one Sun setting of the
same small scene. Expected values come from Blender's own data, not from the exporter:
the Sun shines along its object's world -Z, so the record's direction is the world +Z axis.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

OUT = Path(sys.argv[sys.argv.index("--") + 1])
# Settings that change a Cycles render of this scene but have no .br representation. Measured with
# Blender 5.3 Cycles, 16x12 at 64 spp, mean red: base 0.274, Diffuse visibility off 0.004,
# 3000 K temperature 0.485, light node Emission Strength 5 gives 1.369.
SILENT = ("diffuse_off", "temperature", "light_nodes")
VARIANTS = ("base", "camera_visible", "novolume", "exposure", "parented", "hidden", "two", *SILENT)


def build(variant):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
    bpy.ops.mesh.primitive_plane_add(size=4)
    mat = bpy.data.materials.new("Floor")
    mat.use_nodes = True
    mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.5, .5, .5, 1)
    bpy.context.object.data.materials.append(mat)
    bpy.ops.object.camera_add(location=(0, -5, 3))
    cam = bpy.context.object
    cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    sun.name = "Sun"
    sun.rotation_euler = Vector((-.38, -.24, .894)).to_track_quat("Z", "Y").to_euler()
    sun.data.energy = 3
    sun.data.angle = .08
    sun.data.color = (1, .62, .31)
    sun.visible_camera = variant == "camera_visible"
    suns = [sun]
    if variant == "novolume":
        sun.visible_volume_scatter = False
    elif variant == "exposure":
        sun.data.exposure = 1.0
    elif variant == "parented":
        bpy.ops.object.empty_add(location=(1, 2, 3))
        parent = bpy.context.object
        parent.rotation_euler = (.3, .2, .1)
        sun.parent = parent
    elif variant == "hidden":
        sun.hide_render = True
        suns = []
    elif variant == "two":
        bpy.ops.object.light_add(type="SUN")
        second = bpy.context.object
        second.name = "Sun2"
        second.rotation_euler = Vector((.5, .1, .8)).to_track_quat("Z", "Y").to_euler()
        second.data.energy = 1.5
        second.data.angle = .2
        suns.append(second)
    elif variant == "diffuse_off":
        sun.visible_diffuse = False
    elif variant == "temperature":
        sun.data.use_temperature = True
        sun.data.temperature = 3000
    elif variant == "light_nodes":
        sun.data.use_nodes = True
        sun.data.node_tree.nodes.get("Emission").inputs["Strength"].default_value = 5
    bpy.context.view_layer.update()
    records = []
    for ob in suns:
        axis = ob.matrix_world.to_3x3().col[2].normalized()
        energy = ob.data.energy * 2 ** ob.data.exposure
        records.append({"name": ob.name, "direction": list(axis), "angle": ob.data.angle,
                        "irradiance": [c * energy for c in ob.data.color],
                        "camera": ob.visible_camera, "volume": ob.visible_volume_scatter})
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{variant}.blend"))
    return {"suns": records, "silent": variant in SILENT}


expected = {variant: build(variant) for variant in VARIANTS}
(OUT / "expected.json").write_text(json.dumps(expected))
