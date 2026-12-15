"""Build two independent Cycles references and save their source .blend files."""
import bpy
import math
import numpy as np
from mathutils import Vector
from pathlib import Path

out = Path("build").resolve()
out.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.cycles.samples = 512
s.cycles.use_denoising = False
s.cycles.use_adaptive_sampling = False
s.cycles.max_bounces = s.cycles.diffuse_bounces = 3
s.cycles.pixel_filter_type = "BOX"
s.render.resolution_x, s.render.resolution_y = 96, 72
s.render.resolution_percentage = 100
s.render.image_settings.file_format = 'OPEN_EXR'
s.render.image_settings.color_depth = '32'
s.world = bpy.data.worlds.new("black")
s.world.color = (0,0,0)
s.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (0,0,0,1)

def box(location, scale, rgb):
    bpy.ops.mesh.primitive_cube_add(location=location)
    obj = bpy.context.object
    obj.scale = scale
    m = bpy.data.materials.new("mat")
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    nodes.clear()
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (*rgb, 1)
    m.node_tree.links.new(diffuse.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
    obj.data.materials.append(m)
    return obj

gray = (.7,.7,.7)
box((0,0,-.1),(2,3,.1),gray)
box((0,2.1,1.5),(2,.1,1.5),gray)
box((-2.1,0,1.5),(.1,2,1.5),(.85,.035,.025))
block = box((.15,.05,.6),(.45,.45,.6),gray)
bpy.ops.object.light_add(type="POINT", location=(-.95,-.65,2.55))
light = bpy.context.object
light.data.energy = 80
light.data.shadow_soft_size = 0
bpy.ops.object.camera_add(location=(0,-6,2.4))
s.camera = bpy.context.object
s.camera.rotation_euler = (Vector((0,0,1))-s.camera.location).to_track_quat('-Z','Y').to_euler()
s.camera.data.lens = 42
for name in ("room","offset"):
    if name == "offset":
        block.location.x = -.65
        block.rotation_euler.z = .55
        light.location.x = .75
    s.render.filepath = str(out / (name+".exr"))
    bpy.ops.wm.save_as_mainfile(filepath=str(out / (name+".blend")))
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(s.render.filepath)
    rgb = np.array(img.pixels[:],dtype='<f4').reshape(72,96,4)[:,:,:3]
    with (out/(name+".pfm")).open("wb") as f:
        f.write(b"PF\n96 72\n-1.0\n")
        rgb.tofile(f)
    print(name, rgb.mean(), rgb.max())
