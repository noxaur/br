# SPDX-License-Identifier: MIT
"""Small animated scene with external IDs and a generated fog grid. Run inside Blender."""
from pathlib import Path
import random
import shutil
import sys
import wave

import bpy

root = Path(sys.argv[-2]).resolve()
root.mkdir(parents=True)
rng = random.Random(int(sys.argv[-1]))
scene = bpy.context.scene
cube = bpy.data.objects["Cube"]
cube.keyframe_insert("location", frame=1)
cube.location.x = rng.uniform(1, 3)
cube.keyframe_insert("location", frame=3)
twin = cube.copy()
twin.animation_data_clear()
scene.collection.objects.link(twin)
twin.location.x = 4
scene.frame_set(1)

# Keep absolute paths to exercise replay with an unavailable original.
resources = Path(bpy.utils.resource_path("LOCAL")) / "datafiles"
shutil.copytree(resources / "colormanagement", root / "color")
with (root / "color/config.ocio").open("a") as stream:
    stream.write("\n# custom configuration for seed %s\n" % sys.argv[-1])
shutil.copy(resources / "fonts/Inter.woff2", root / "type.woff2")
bpy.ops.object.text_add()
bpy.context.object.data.font = bpy.data.fonts.load(str(root / "type.woff2"))
with wave.open(str(root / "tone.wav"), "w") as sound:
    sound.setparams((1, 2, 8000, 0, "NONE", "NONE"))
    sound.writeframes(b"\0\0" * 8000)
bpy.data.sounds.load(str(root / "tone.wav")).use_fake_user = True
bpy.ops.wm.alembic_export(filepath=str(root / "shape.abc"), start=1, end=1, selected=True)
bpy.ops.cachefile.open(filepath=str(root / "shape.abc"))
cache = bpy.data.cache_files[0]
cache.filepath = str(root / "shape.abc")
cache.use_fake_user = True

fog = bpy.data.materials.new("Fog")
fog.use_nodes = True
tree = fog.node_tree
tree.nodes.clear()
volume = tree.nodes.new("ShaderNodeVolumePrincipled")
volume.inputs["Density"].default_value = rng.uniform(.25, .9)
volume.inputs["Color Attribute"].default_value = ""
tree.links.new(volume.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
bpy.ops.mesh.primitive_cube_add()
ob = bpy.context.object
ob.name = "Generated"
ob.data.materials.append(fog)
tree = bpy.data.node_groups.new("Grid", "GeometryNodeTree")
tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
ob.modifiers.new("Fog", "NODES").node_group = tree
grid = tree.nodes.new("GeometryNodeVolumeCube")
for axis in "XYZ":
    grid.inputs["Resolution " + axis].default_value = 6
grid.inputs["Density"].default_value = .75
assign = tree.nodes.new("GeometryNodeSetMaterial")
assign.inputs["Material"].default_value = fog
tree.links.new(grid.outputs[0], assign.inputs[0])
tree.links.new(assign.outputs[0], tree.nodes.new("NodeGroupOutput").inputs[0])
bpy.ops.wm.save_as_mainfile(filepath=str(root / "motion.blend"), relative_remap=False)
