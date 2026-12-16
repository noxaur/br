"""Blender script for tests/shading_parity: build case scenes and render Cycles references.

  blender -b --factory-startup --python-exit-code 1 -P generate.py -- scenes cases.json OUTDIR [NAME ...]
  blender -b CASE.blend --python-exit-code 1 -P generate.py -- cycles OUTPREFIX SPP DEPTH SEED [SEED ...]

scenes writes OUTDIR/NAME.blend for each case: a 60 m plane at z = 0, a perspective camera "cam" in the XZ plane
aimed at the origin from theta_v degrees off the normal, and one rectangle light on the far side, facing the
origin and hidden from camera rays, under a black world. cycles renders the open file on the CPU once per
seed, with no denoising, adaptive sampling, clamping, light threshold or glossy filter, a 1 px box filter and
32-bit scene-linear EXR output. It writes OUTPREFIX.SEED.pfm (RGB, bottom row first).
"""
import json
import math
import os
import sys

import bpy
from mathutils import Vector


def look(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def build(doc, case):
    d = doc["defaults"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = doc["width"], doc["height"]
    scene.render.resolution_percentage = 100
    scene.frame_set(doc["frame"])
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    scene.world = world

    h = d["plane_half"]
    me = bpy.data.meshes.new("plane")
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    me.update()
    plane = bpy.data.objects.new("plane", me)
    scene.collection.objects.link(plane)

    m = case["material"]
    mat = bpy.data.materials.new("surf")
    mat.use_nodes = True
    nt = mat.node_tree
    out = nt.nodes["Material Output"]
    for n in [n for n in nt.nodes if n != out]:
        nt.nodes.remove(n)
    if m["kind"] == "diffuse":
        sh = nt.nodes.new("ShaderNodeBsdfDiffuse")
        sh.inputs["Color"].default_value = (*m["base"], 1)
    else:
        sh = nt.nodes.new("ShaderNodeBsdfPrincipled")  # IOR 1.5, Specular IOR Level 0.5, white Specular Tint
        sh.distribution = m.get("distribution", d["distribution"])
        sh.inputs["Base Color"].default_value = (*m["base"], 1)
        sh.inputs["Metallic"].default_value = m["metallic"]
        sh.inputs["Roughness"].default_value = m["roughness"]
    nt.links.new(sh.outputs[0], out.inputs["Surface"])
    me.materials.append(mat)

    tv = math.radians(case["theta_v"])
    cam = bpy.data.cameras.new(doc["camera"])
    cam.sensor_fit = "VERTICAL"
    cam.angle_y = math.radians(d["fov_y"])
    camo = bpy.data.objects.new(doc["camera"], cam)
    camo.location = (d["cam_dist"] * math.sin(tv), 0.0, d["cam_dist"] * math.cos(tv))
    scene.collection.objects.link(camo)
    look(camo, (0, 0, 0))
    scene.camera = camo

    L = dict(d["light"], **case.get("light", {}))
    tl = math.radians(case["theta_v"] if L["theta"] is None else L["theta"])
    light = bpy.data.lights.new("rect", "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y, light.energy = L["w"], L["h"], L["power"]
    lo = bpy.data.objects.new("rect", light)
    lo.location = (-L["dist"] * math.sin(tl), 0.0, L["dist"] * math.cos(tl))
    lo.visible_camera = False
    scene.collection.objects.link(lo)
    look(lo, (0, 0, 0))


def cycles(prefix, spp, depth, seeds):
    import numpy as np
    scene = bpy.context.scene
    c = scene.cycles
    c.device = "CPU"
    c.samples = spp
    c.use_adaptive_sampling = c.use_denoising = c.use_animated_seed = False
    c.sample_clamp_direct = c.sample_clamp_indirect = c.light_sampling_threshold = c.blur_glossy = 0.0
    c.max_bounces = c.diffuse_bounces = c.glossy_bounces = depth
    c.pixel_filter_type = "BOX"
    scene.render.filter_size = 1.0
    vs = scene.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = "Standard", "None", 0.0, 1.0
    im = scene.render.image_settings
    im.file_format, im.color_mode, im.color_depth, im.exr_codec = "OPEN_EXR", "RGB", "32", "NONE"
    for seed in seeds:
        c.seed = seed
        exr = "%s.%d.exr" % (prefix, seed)
        scene.render.filepath = exr
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(exr)
        w, h = img.size
        px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
        bpy.data.images.remove(img)
        os.remove(exr)
        with open("%s.%d.pfm" % (prefix, seed), "wb") as f:
            f.write(b"PF\n%d %d\n-1\n" % (w, h) + px.astype("<f4").tobytes())


argv = sys.argv[sys.argv.index("--") + 1:]
if argv[0] == "scenes":
    doc = json.load(open(argv[1]))
    for case in doc["cases"]:
        if len(argv) > 3 and case["name"] not in argv[3:]:
            continue
        build(doc, case)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(argv[2], case["name"] + ".blend"))
elif argv[0] == "cycles":
    cycles(argv[1], int(argv[2]), int(argv[3]), [int(s) for s in argv[4:]])
else:
    raise SystemExit("generate.py: unknown mode %r" % argv[0])
