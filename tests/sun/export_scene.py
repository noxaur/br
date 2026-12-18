"""Tiny Blender scene used by sun.py's live exporter contract check."""
import bpy
import sys
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.world.color = (0, 0, 0)
scene.world.use_nodes = True
scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
bpy.ops.mesh.primitive_plane_add(size=4)
mat = bpy.data.materials.new("Floor")
mat.diffuse_color = (.5, .5, .5, 1)
mat.use_nodes = True
mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.5,.5,.5,1)
bpy.context.object.data.materials.append(mat)
bpy.ops.object.camera_add(location=(0,-5,3))
cam = bpy.context.object
cam.rotation_euler = (Vector((0,0,0))-cam.location).to_track_quat("-Z","Y").to_euler()
scene.camera = cam
bpy.ops.object.light_add(type="SUN")
light = bpy.context.object
light.rotation_euler = Vector((-.38,-.24,.894)).to_track_quat("Z","Y").to_euler()
light.data.energy = 3
light.visible_camera = False
light.data.angle = .08
light.data.color = (1,.62,.31)
bpy.ops.wm.save_as_mainfile(filepath=out)
