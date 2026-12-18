"""Blender scenes for the second set of independent Cycles Sun controls (see regenerate.py).

Each case is rendered by Cycles with a box pixel filter and max_bounces = br depth - 1, then
reduced to block means. scene.py keeps building the original six controls unchanged.
Usage: blender -b --factory-startup --python cases.py -- CASE BLEND METRICS SEED
"""
import json
import math
import sys

import bpy
from mathutils import Vector

# Per case: resolution, block size, br depth, sun direction toward the source, angle, irradiance.
CASES = {
    # Plate occluder above a floor seen from straight below the plate: column means resolve the penumbra.
    "penumbra": dict(res=(64, 8), block=(1, 8), depth=1, sun=(.1, .05, 1), angle=.3, energy=2.0,
                     color=(1, .8, .6)),
    # Camera looks at the solar disk above a distant floor.
    "camera_disk": dict(res=(32, 24), block=(2, 2), depth=1, sun=(0, 1, math.tan(math.radians(20))),
                        angle=.35, energy=1.5, color=(1, .7, .4)),
    "camera_hidden": dict(res=(32, 24), block=(2, 2), depth=1, sun=(0, 1, math.tan(math.radians(20))),
                          angle=.35, energy=1.5, color=(1, .7, .4), camera=False),
    # Elevation 10 degrees with a 40 degree disk: part of the disk is below the floor's horizon.
    "horizon": dict(res=(32, 24), block=(4, 4), depth=1, sun=(-1, -.3, math.tan(math.radians(10))),
                    angle=.7, energy=4.0, color=(.6, .8, 1)),
    # Rough metal highlight and a mirror reflection of the disk.
    "glossy": dict(res=(32, 24), block=(4, 4), depth=1, sun=(-1, 0, 1), angle=.1, energy=3.0,
                   color=(1, 1, 1)),
    "mirror": dict(res=(32, 24), block=(4, 4), depth=1, sun=(-1, 0, 1), angle=.3, energy=3.0,
                   color=(1, 1, 1)),
    # Sun light reaching the floor after one diffuse bounce off a green wall.
    "indirect": dict(res=(32, 24), block=(4, 4), depth=2, sun=(-.7, -.5, .6), angle=.05, energy=3.0,
                     color=(1, 1, 1)),
}


# The reflected ray crosses both faces of a slab before reaching the disk.
for name in ("mirror_glass", "mirror_opaque", "mirror_no_sun", "mirror_no_transmission"):
    CASES[name] = dict(CASES["mirror"], depth=4, angle=.02, energy=.015)


def glass():
    mat = bpy.data.materials.new("glass")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.remove(nodes.get("Principled BSDF"))
    node = nodes.new("ShaderNodeBsdfGlass")
    node.inputs["Roughness"].default_value = 0
    node.inputs["IOR"].default_value = 1.5
    node.inputs["Color"].default_value = (1, 1, 1, 1)
    mat.node_tree.links.new(node.outputs["BSDF"], nodes.get("Material Output").inputs["Surface"])
    return mat


def diffuse(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.remove(nodes.get("Principled BSDF"))
    node = nodes.new("ShaderNodeBsdfDiffuse")
    node.inputs["Color"].default_value = (*color, 1)
    mat.node_tree.links.new(node.outputs["BSDF"], nodes.get("Material Output").inputs["Surface"])
    return mat


def metal(name, color, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    p = mat.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Metallic"].default_value = 1
    p.inputs["Roughness"].default_value = roughness
    return mat


def quad(name, corners, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(corners, [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def camera(eye, target, up=(0, 0, 1), vfov=None, hfov=None):
    data = bpy.data.cameras.new("Cam")
    ob = bpy.data.objects.new("Cam", data)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = eye
    fwd = (Vector(target) - Vector(eye)).normalized()
    # Straight down keeps Blender's default orientation: image right is +X and image up is +Y.
    ob.rotation_euler = (0, 0, 0) if fwd.z < -.99 else fwd.to_track_quat("-Z", "Y").to_euler()
    data.lens_unit = "FOV"
    if hfov is not None:
        data.sensor_fit = "HORIZONTAL"
        data.angle = hfov
    else:
        data.sensor_fit = "VERTICAL"
        data.angle = vfov
    bpy.context.scene.camera = ob


def build(case):
    spec = CASES[case]
    floor = diffuse("floor", (.8, .8, .8))
    if case == "penumbra":
        quad("Floor", [(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)], floor)
        quad("Plate", [(-50, -50, 1), (0, -50, 1), (0, 50, 1), (-50, 50, 1)], diffuse("plate", (0, 0, 0)))
        camera((0, 0, .6), (0, 0, 0), hfov=2 * math.atan(.4 / .6))
    elif case.startswith("camera_"):
        quad("Floor", [(-60, -60, -1), (60, -60, -1), (60, 60, -1), (-60, 60, -1)], floor)
        camera((0, 0, 0), spec["sun"], vfov=math.radians(50))
    elif case == "horizon":
        quad("Floor", [(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], diffuse("floor", (.7, .6, .5)))
        camera((0, -3, 3), (0, 0, 0), vfov=math.radians(40))
    elif case == "glossy" or case.startswith("mirror"):
        rough = .25 if case == "glossy" else 0
        quad("Floor", [(-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0)], metal("metal", (.9, .7, .5), rough))
        # Camera at the mirror direction of the Sun about the floor normal, aimed at the origin.
        camera((4, 0, 4), (0, 0, 0), vfov=math.radians(3 if case.startswith("mirror_") else 45))
        if case.startswith("mirror_"):
            bpy.ops.mesh.primitive_cube_add(size=1, location=(-3, 0, 3))
            pane = bpy.context.object
            pane.dimensions = (4, 4, .1)
            pane.rotation_euler.y = -math.pi / 4
            pane.data.materials.append(diffuse("black", (0, 0, 0)) if case == "mirror_opaque" else glass())
            if case == "mirror_no_sun":
                return spec
    elif case == "indirect":
        quad("Floor", [(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)], floor)
        # A green wall in the plane x = 1 facing -X, lit by a Sun from the -X side.
        quad("Wall", [(1, -3, 0), (1, 3, 0), (1, 3, 3), (1, -3, 3)], diffuse("wall", (.2, .8, .3)))
        camera((-4, -3, 3), (.5, .5, .4), vfov=math.radians(45))
    bpy.ops.object.light_add(type="SUN")
    light = bpy.context.object
    light.name = "Sun"
    light.rotation_euler = Vector(spec["sun"]).normalized().to_track_quat("Z", "Y").to_euler()
    light.data.energy = spec["energy"]
    light.data.color = spec["color"]
    light.data.angle = spec["angle"]
    light.visible_camera = spec.get("camera", True)
    light.visible_transmission = case != "mirror_no_transmission"
    return spec


def main():
    case, blend, metrics, seed = sys.argv[sys.argv.index("--") + 1:]
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    scene = bpy.context.scene
    spec = build(case)
    w, h = spec["res"]
    bw, bh = spec["block"]
    sc = scene.cycles
    scene.render.engine = "CYCLES"
    sc.device = "CPU"
    sc.samples = 2048
    sc.seed = int(seed)
    sc.use_adaptive_sampling = sc.use_denoising = False
    sc.max_bounces = sc.diffuse_bounces = sc.glossy_bounces = spec["depth"] - 1
    sc.transparent_max_bounces = sc.transmission_bounces = sc.volume_bounces = 0
    if case.startswith("mirror_"):
        sc.transmission_bounces = 2
    sc.sample_clamp_direct = sc.sample_clamp_indirect = 0
    sc.pixel_filter_type, sc.filter_width = "BOX", 1.0
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = metrics + ".exr"
    bpy.ops.render.render(write_still=True)
    px = list(bpy.data.images.load(scene.render.filepath, check_existing=False).pixels)
    blocks = []
    for by in range(h // bh):
        for bx in range(w // bw):
            s = [0.0, 0.0, 0.0]
            for y in range(by * bh, (by + 1) * bh):
                for x in range(bx * bw, (bx + 1) * bw):
                    off = 4 * ((h - 1 - y) * w + x)  # EXR rows are bottom first; blocks are top-left first.
                    for c in range(3):
                        s[c] += px[off + c]
            blocks.append([v / (bw * bh) for v in s])
    with open(metrics, "w") as f:
        json.dump({"case": case, "blocks": blocks, "resolution": [w, h], "block": [bw, bh],
                   "depth": spec["depth"], "cycles_max_bounces": spec["depth"] - 1}, f)
    bpy.ops.wm.save_as_mainfile(filepath=blend)


main()
