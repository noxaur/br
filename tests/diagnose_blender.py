# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate a noisy control and a packed shader with irrelevant geometry."""
import bpy
from pathlib import Path
import sys

root = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.resolution_x = scene.render.resolution_y = 32
bpy.ops.object.camera_add(location=(0, 0, 4))
scene.camera = bpy.context.object
bpy.ops.mesh.primitive_plane_add(size=8)
plane = bpy.context.object
material = bpy.data.materials.new("Test")
material.use_nodes = True
plane.data.materials.append(material)
tree = material.node_tree
tree.nodes.clear()
output = tree.nodes.new("ShaderNodeOutputMaterial")
diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
tree.links.new(diffuse.outputs[0], output.inputs[0])
bpy.ops.object.light_add(type="AREA", location=(0, 0, 3))
lamp = bpy.context.object
lamp.data.energy = 60
lamp.data.shape = "DISK"
lamp.data.size = 3
bpy.ops.wm.save_as_mainfile(filepath=str(root / "noise.blend"))
# Ordinary spreads are supported. A tiny nonzero spread still requires an export warning.
lamp.data.spread = 1e-6
bpy.ops.wm.save_as_mainfile(filepath=str(root / "warning.blend"))
bpy.data.objects.remove(lamp, do_unlink=True)
for i in range(3):
    bpy.ops.mesh.primitive_cube_add(location=(12+i*3, 0, 0))
emission = tree.nodes.new("ShaderNodeEmission")
tree.links.new(emission.outputs[0], output.inputs[0])
texture = tree.nodes.new("ShaderNodeTexImage")
texture.image = bpy.data.images.new("RGBA", width=2, height=2, alpha=True)
texture.image.pixels[:] = [.24, .55, .73, .8, .32, .26, .61, .9] * 2
texture.image.pack()
texture.extension = "MIRROR"
texture.interpolation = "Cubic"
tree.links.new(texture.outputs["Color"], emission.inputs["Color"])
emission.inputs["Strength"].default_value = .8
tree.links.new(texture.outputs["Alpha"], emission.inputs["Strength"])
bpy.ops.wm.save_as_mainfile(filepath=str(root / "packed.blend"))
# A bright red channel has a larger absolute error in the injected test but
# only green exceeds its local effect floor.
for link in list(tree.links):
    if link.to_node == emission:
        tree.links.remove(link)
emission.inputs["Color"].default_value = (10, .1, .1, 1)
emission.inputs["Strength"].default_value = 1
bpy.ops.wm.save_as_mainfile(filepath=str(root / "bright.blend"))
