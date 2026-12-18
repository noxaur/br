"""Blender scenes for the perspective camera shift references in tests/camera_shift.py.

Every case is the same small room-scale set: a 0.8 grey Diffuse floor, a red box on the left, a tall green box on
the right and a small blue box at the back, lit by one 1500 W point light of radius 0 in a black world. The camera
(ShiftCam, 50 mm lens) looks down at the boxes. Landscape cases render 48x32 and portrait cases 32x48. Within an
orientation the framing without shift is identical: Sensor Fit Auto uses a 36 mm sensor on the larger side, and the
Horizontal and Vertical fit cases use a 24 mm sensor on the smaller side. Only Shift X / Shift Y and the fit change.
Cycles max bounces is 0, so only direct light reaches the camera and Cycles matches renderer depth 1. Sample
clamping, adaptive sampling, light tree and denoising are off and the pixel filter is a one-pixel box.

Blender measures both shifts in units of the sensor-fit side (the larger side under Auto). The renderer's `shift X Y`
measures X in frame widths and Y in frame heights. regenerate.py takes the expected renderer values from Blender's
own camera view frame (VIEW_FRAME_SHIFT) and checks them against the pixel displacement of the boxes between each
shifted Cycles reference and its unshifted control.

Importable without Blender for the case table and conversion. Inside Blender:

  blender -b --factory-startup -noaudio --python scene.py -- CASE SEED SPP OUT.pfm [SAVE.blend [ZERO.blend]]

builds CASE, optionally saves the .blend (and a copy with both shifts set to zero), renders Cycles CPU with SEED at
SPP samples (SPP 0 skips the render) and writes the scene-linear RGB frame as a PFM (bottom row first, the
renderer's output contract). It prints `BLENDER_VERSION v` and `VIEW_FRAME_SHIFT x y`, the shift measured from
Blender's own camera view frame in the renderer's units, which regenerate.py freezes and checks.
"""
import sys

FRAME, CAMERA, DEPTH = 1, "ShiftCam", 1
LANDSCAPE, PORTRAIT = (48, 32), (32, 48)

# name: (frame size, sensor fit, Blender shift_x, Blender shift_y). The two zero cases are the unshifted controls.
CASES = {
    "landscape_zero": (LANDSCAPE, "AUTO", 0.0, 0.0),
    "landscape_right": (LANDSCAPE, "AUTO", 0.25, 0.0),
    "landscape_down": (LANDSCAPE, "AUTO", 0.0, -0.12),
    "landscape_diag": (LANDSCAPE, "AUTO", -0.15, 0.08),
    "landscape_vfit": (LANDSCAPE, "VERTICAL", 0.2, -0.1),
    "portrait_zero": (PORTRAIT, "AUTO", 0.0, 0.0),
    "portrait_left": (PORTRAIT, "AUTO", -0.15, 0.0),
    "portrait_up": (PORTRAIT, "AUTO", 0.0, 0.18),
    "portrait_diag": (PORTRAIT, "AUTO", 0.1, -0.12),
    "portrait_hfit": (PORTRAIT, "HORIZONTAL", -0.1, 0.2),
}
CONTROL = {LANDSCAPE: "landscape_zero", PORTRAIT: "portrait_zero"}

EYE, LOOK = (0.0, -10.0, 5.0), (0.0, 0.2, 0.6)
LIGHT, POWER = (2.0, -2.5, 5.0), 1500.0
# name: (centre, full size, colour); boxes stand on the floor at z = 0.
BOXES = {
    "red": ((-0.9, 0.0, 0.4), (0.8, 0.8, 0.8), (0.8, 0.1, 0.1)),
    "green": ((0.8, 0.3, 0.7), (0.5, 0.5, 1.4), (0.1, 0.7, 0.15)),
    "blue": ((0.0, 1.2, 0.3), (0.6, 0.6, 0.6), (0.1, 0.2, 0.8)),
}


def control(case):
    return CONTROL[CASES[case][0]]


def _diffuse(bpy, name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    dif.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(dif.outputs["BSDF"], nt.nodes["Material Output"].inputs["Surface"])
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    return mat


def build(case):
    import bpy
    from mathutils import Vector
    (w, h), fit, sx, sy = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.frame_set(FRAME)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.use_light_tree = False
    sc.cycles.max_bounces = DEPTH - 1
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0.0
    sc.cycles.pixel_filter_type, sc.cycles.filter_width = "BOX", 1.0
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.world = world

    bpy.ops.mesh.primitive_plane_add(size=40.0)
    bpy.context.object.data.materials.append(_diffuse(bpy, "floor", (0.8, 0.8, 0.8)))
    for name, (centre, size, color) in BOXES.items():
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=centre)
        box = bpy.context.object
        box.name = name
        box.scale = size
        box.data.materials.append(_diffuse(bpy, name, color))

    cam_data = bpy.data.cameras.new(CAMERA)
    cam_data.type = "PERSP"
    cam_data.sensor_fit, cam_data.lens = fit, 50.0
    if fit == "AUTO":
        cam_data.sensor_width = 36.0
    elif fit == "HORIZONTAL":
        cam_data.sensor_width = 36.0 if w >= h else 24.0
    else:
        cam_data.sensor_height = 36.0 if h >= w else 24.0
    cam_data.shift_x, cam_data.shift_y = sx, sy
    cam = bpy.data.objects.new(CAMERA, cam_data)
    sc.collection.objects.link(cam)
    cam.location = EYE
    cam.rotation_euler = (Vector(LOOK) - Vector(EYE)).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    light = bpy.data.lights.new("Key", "POINT")
    light.energy, light.shadow_soft_size = POWER, 0.0
    obj = bpy.data.objects.new("Key", light)
    sc.collection.objects.link(obj)
    obj.location = LIGHT
    bpy.context.view_layer.update()
    return sc


def view_frame_shift(sc):
    """Shift of the camera view frame centre in frame widths and heights, from Blender's own geometry."""
    frame = sc.camera.data.view_frame(scene=sc)
    xs, ys = [v.x for v in frame], [v.y for v in frame]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    return (max(xs) + min(xs)) / 2 / width, (max(ys) + min(ys)) / 2 / height


def write_pfm(path, rows, w, h):
    """rows: H x W x 3 floats, bottom row first."""
    import struct
    with open(path, "wb") as out:
        out.write(f"PF\n{w} {h}\n-1\n".encode())
        out.write(struct.pack(f"<{w * h * 3}f", *(float(v) for row in rows for px in row for v in px)))


def main(argv):
    import bpy
    import numpy as np
    import os
    case, seed, spp, out = argv[0], int(argv[1]), int(argv[2]), argv[3]
    sc = build(case)
    print("VIEW_FRAME_SHIFT %.9g %.9g" % view_frame_shift(sc))
    print("BLENDER_VERSION", bpy.app.version_string)
    if len(argv) > 4:
        bpy.ops.wm.save_as_mainfile(filepath=argv[4])
    if len(argv) > 5:
        sc.camera.data.shift_x = sc.camera.data.shift_y = 0.0
        bpy.ops.wm.save_as_mainfile(filepath=argv[5], copy=True)
        sc.camera.data.shift_x, sc.camera.data.shift_y = CASES[case][2:]
    if spp <= 0:
        return
    (w, h), _, _, _ = CASES[case]
    sc.cycles.seed = seed
    sc.cycles.samples = spp
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    img.colorspace_settings.name = "Non-Color"
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]  # Blender stores bottom row first
    os.remove(sc.render.filepath)
    write_pfm(out, px.tolist(), w, h)


if __name__ == "__main__" and "--" in sys.argv:
    main(sys.argv[sys.argv.index("--") + 1:])
