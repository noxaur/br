# SPDX-License-Identifier: MIT
"""Generate controlled Blender inputs for the CPU corpus investigation, without external assets."""
from pathlib import Path
import sys

import bpy


def scene(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.name = name
    sc.render.resolution_x = sc.render.resolution_y = 16
    sc.world = bpy.data.worlds.new("Dim")
    sc.world.color = (.05, .05, .05)
    bpy.ops.object.camera_add(location=(0, 0, 3))
    sc.camera = bpy.context.object
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = 1
    bpy.ops.object.light_add(type="POINT", location=(0, 0, 2))
    bpy.context.object.data.energy = 48
    bpy.context.object.data.shadow_soft_size = 0
    if name.startswith("point"):
        data = bpy.data.pointclouds.new("one")
        data.resize(1)
        data.points[0].co = (0, 0, 0)
        data.attributes.new("radius", "FLOAT", "POINT").data[0].value = .8
        ob = bpy.data.objects.new("one", data)
        sc.collection.objects.link(ob)
    else:
        bpy.ops.mesh.primitive_plane_add(size=4)
        ob = bpy.context.object
    sc.render.film_transparent = name.startswith("catcher")
    ob.is_shadow_catcher = name == "catcher-on"
    mat = bpy.data.materials.new("subject")
    mat.use_nodes = True
    ob.data.materials.append(mat)
    tree = mat.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    if name == "point-volume":
        volume = tree.nodes.new("ShaderNodeVolumePrincipled")
        tree.links.new(volume.outputs[0], output.inputs["Volume"])
    elif name != "empty-output":
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        tree.links.new(diffuse.outputs[0], output.inputs["Surface"])
    bpy.ops.wm.save_as_mainfile(filepath=str(out / (name + ".blend")))


out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out.mkdir(parents=True, exist_ok=False)
for case in ("point-volume", "point-diffuse", "empty-output", "diffuse", "catcher-on", "catcher-off"):
    scene(case)
