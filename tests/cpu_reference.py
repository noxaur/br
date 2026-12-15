"""Build dense-geometry CPU benchmark scenes and independent Cycles references.

Usage (project root):
  blender -b -t 0 --python-exit-code 1 -P tests/cpu_reference.py -- build SAMPLES [scene ...]

Scenes:
  dense    tuning scene: room shell, 328k-triangle icosphere and 33k-triangle
           torus, black world, one point light.
  heldout  held-out scene, never used while choosing candidates: different
           camera, constant blue-gray world, two point lights, subdivided
           Suzanne, a tessellated cylinder and a green wall.
Each scene writes NAME.blend, NAME.exr and NAME.pfm (128x96, linear RGB,
bottom row first) into the output directory. Export with tools/export_blender.py.
"""
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

W, H = 128, 96
args = sys.argv[sys.argv.index("--") + 1:]
out = Path(args[0]).resolve()
samples = int(args[1])
names = args[2:] or ["dense", "heldout"]
out.mkdir(parents=True, exist_ok=True)


def reset(world):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = samples
    s.cycles.use_denoising = False
    s.cycles.use_adaptive_sampling = False
    s.cycles.max_bounces = s.cycles.diffuse_bounces = 3
    s.cycles.glossy_bounces = s.cycles.transmission_bounces = 0
    s.cycles.transparent_max_bounces = s.cycles.volume_bounces = 0
    s.cycles.sample_clamp_direct = s.cycles.sample_clamp_indirect = 0
    s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
    s.cycles.use_light_tree = False
    s.cycles.seed = 7
    s.cycles.pixel_filter_type = "BOX"
    s.render.resolution_x, s.render.resolution_y = W, H
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"
    s.view_settings.view_transform = "Standard"
    s.world = bpy.data.worlds.new("world")
    s.world.color = world
    s.world.use_nodes = True
    bg = s.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*world, 1)
    bg.inputs["Strength"].default_value = 1
    return s


def material(rgb):
    m = bpy.data.materials.new("mat")
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    nodes.clear()
    d = nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (*rgb, 1)
    d.inputs["Roughness"].default_value = 0
    m.node_tree.links.new(d.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
    return m


def assign(obj, rgb):
    obj.data.materials.append(material(rgb))
    return obj


def box(location, scale, rgb, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(location=location, rotation=rot)
    obj = bpy.context.object
    obj.scale = scale
    return assign(obj, rgb)


def light(location, watts):
    bpy.ops.object.light_add(type="POINT", location=location)
    lt = bpy.context.object
    lt.data.energy = watts
    lt.data.shadow_soft_size = 0
    return lt


def camera(s, location, target, lens):
    bpy.ops.object.camera_add(location=location)
    s.camera = bpy.context.object
    s.camera.rotation_euler = (Vector(target) - s.camera.location).to_track_quat("-Z", "Y").to_euler()
    s.camera.data.lens = lens
    s.camera.data.sensor_fit = "AUTO"


def apply_mods(obj):
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def dense(s):
    gray, red = (.7, .7, .7), (.85, .035, .025)
    box((0, 0, -.1), (2, 3, .1), gray)
    box((0, 2.1, 1.5), (2, .1, 1.5), gray)
    box((-2.1, 0, 1.5), (.1, 2, 1.5), red)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=8, radius=.7, location=(.35, .2, .7))
    assign(bpy.context.object, gray)
    bpy.ops.mesh.primitive_torus_add(major_segments=256, minor_segments=64, major_radius=.45,
                                     minor_radius=.14, location=(-1.05, -.55, .14))
    assign(bpy.context.object, (.6, .55, .45))
    light((-.95, -.65, 2.55), 80)
    camera(s, (0, -6, 2.4), (0, 0, 1), 42)


def heldout(s):
    gray, green = (.65, .65, .6), (.1, .55, .15)
    box((0, 0, -.1), (3, 3, .1), gray)
    box((2.6, .6, 1.2), (.1, 2.2, 1.2), green, rot=(0, 0, .35))
    bpy.ops.mesh.primitive_monkey_add(location=(-.2, .3, .85), rotation=(.2, 0, .5))
    monkey = bpy.context.object
    monkey.scale = (.8, .8, .8)
    monkey.modifiers.new("sub", "SUBSURF").levels = 4
    apply_mods(monkey)
    assign(monkey, (.8, .7, .5))
    bpy.ops.mesh.primitive_cylinder_add(vertices=2500, radius=.35, depth=1.6, location=(1.3, -.6, .8))
    assign(bpy.context.object, (.5, .5, .75))
    light((1.6, -2.2, 3.0), 120)
    light((-2.2, 1.0, 1.6), 40)
    camera(s, (-3.2, -5.2, 2.0), (.3, .2, .7), 38)


world = {"dense": (0, 0, 0), "heldout": (.25, .3, .4)}
for name in names:
    s = reset(world[name])
    {"dense": dense, "heldout": heldout}[name](s)
    s.render.filepath = str(out / (name + ".exr"))
    bpy.ops.wm.save_as_mainfile(filepath=str(out / (name + ".blend")))
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(s.render.filepath)
    rgb = np.array(img.pixels[:], dtype="<f4").reshape(H, W, 4)[:, :, :3]
    with (out / (name + ".pfm")).open("wb") as f:
        f.write(b"PF\n%d %d\n-1.0\n" % (W, H))
        rgb.tofile(f)
    tris = sum(len(o.data.polygons) for o in s.objects if o.type == "MESH")
    print(name, "faces", tris, "mean", rgb.mean(), "max", rgb.max(), flush=True)
