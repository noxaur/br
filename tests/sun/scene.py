"""Create the small independent Cycles Sun controls used by regenerate.py."""
import bpy
import json
import math
import sys
from mathutils import Vector

CASE, BLEND, METRICS, SEED = sys.argv[sys.argv.index("--") + 1:]
SEED = int(SEED)
W, H = 32, 24
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 2048
scene.cycles.seed = SEED
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 2
scene.cycles.sample_clamp_direct = 0
scene.cycles.sample_clamp_indirect = 0
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.render.image_settings.color_mode = "RGB"
scene.camera = None
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

# A black world isolates the Sun. The broad diffuse floor gives stable linear means.
scene.world.color = (0, 0, 0)
scene.world.use_nodes = True
background = scene.world.node_tree.nodes.get("Background")
background.inputs["Color"].default_value = (0, 0, 0, 1)
background.inputs["Strength"].default_value = 0
mat = bpy.data.materials.new("floor")
mat.diffuse_color = (.55, .38, .22, 1)
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
mat.node_tree.nodes.remove(bsdf)
diff = mat.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
diff.inputs["Color"].default_value = (.55, .38, .22, 1)
out = mat.node_tree.nodes.get("Material Output")
mat.node_tree.links.new(diff.outputs["BSDF"], out.inputs["Surface"])
bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
bpy.context.object.name = "Floor"
bpy.context.object.data.materials.append(mat)

if CASE in ("blocked", "angle_narrow", "angle_wide"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .72))
    blocker = bpy.context.object
    blocker.name = "Blocker"
    blocker.dimensions = (.75, .75, 1.44)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    blockmat = bpy.data.materials.new("blocker")
    blockmat.diffuse_color = (.01, .01, .01, 1)
    blockmat.use_nodes = True
    blockmat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.01, .01, .01, 1)
    blocker.data.materials.append(blockmat)

bpy.ops.object.camera_add(location=(4.8, -6.4, 5.3))
cam = bpy.context.object
cam.name = "SunCam"
cam.rotation_euler = (Vector((0, 0, .3)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = 40
scene.camera = cam

if CASE != "no_sun":
    bpy.ops.object.light_add(type="SUN")
    light = bpy.context.object
    light.name = "Sun"
    # Direction toward source. Blender's local +Z is the source direction here.
    direction = Vector((-.48, -.12, .869)).normalized()
    light.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    light.data.energy = 3.0 if CASE != "double" else 6.0
    light.data.color = (1.0, .62, .31)
    light.data.angle = {"angle_narrow": .015, "angle_wide": 1.0}.get(CASE, .08)

scene.render.filepath = "/tmp/br-sun-cycles.exr"
bpy.ops.render.render(write_still=True)
image = bpy.data.images.load(scene.render.filepath, check_existing=False)
px = list(image.pixels)
# 8x6 image blocks expose the blocker shadow and penumbra, not just whole-image energy.
blocks = []
for by in range(6):
    for bx in range(8):
        vals = [0.0, 0.0, 0.0]
        for y in range(by*4, by*4+4):
            for x in range(bx*4, bx*4+4):
                off = 4*((H-1-y)*W+x)
                for c in range(3): vals[c] += px[off+c]
        blocks.append([v/16 for v in vals])
with open(METRICS, "w") as f:
    json.dump({"blocks": blocks, "resolution": [W, H], "case": CASE}, f)
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
