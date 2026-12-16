"""Held-out diffuse floors under an analytic rectangle light, for tests/panel_parity.py (scratch, not for the repo).

Derived from tests/panel_parity/scene.py at b5b800b: same camera, resolution, depth, black world, Cycles settings,
white Diffuse BSDF floor (0.8) and panel power. diffuse_panel is the frozen case, built by the unchanged code path.
Held-out cases vary panel distance (dist), tilt about the panel's own horizontal axis (tilt, degrees, applied after
it faces the frame centre), size and aspect, and add the original half-panel black occluder (occluder) with an
unblocked matched control (control). The build fails if any panel corner is not above the floor.

Importable without Blender for the case table. Inside Blender:

  blender -b --factory-startup -noaudio --python scene.py -- CASE SEED SPP OUT.pfm [SAVE.blend]

builds CASE, optionally saves the .blend before rendering, renders Cycles CPU with SEED at SPP samples and writes
the scene-linear RGB frame as a PFM (bottom row first, the renderer's output contract). The world is black and
every surface other than the floor is black Lambertian, so only direct lighting from the panel reaches the camera
(including its glossy reflection) and Cycles' single bounce matches renderer depth 2. Sample clamping, adaptive
sampling, light tree and denoising are off; the pixel filter is a one-pixel box.
"""
import math
import sys

FRAME, CAMERA, W, H, DEPTH = 1, "FloorCam", 96, 64, 2
STEEL, GOLD = (0.56, 0.57, 0.58), (1.0, 0.766, 0.336)
WHITE, DARK = (0.8, 0.8, 0.8), (0.05, 0.05, 0.05)

# kind: metal (Principled Metallic 1), glossy (Principled Metallic 0, default specular layer, dark base) or diffuse
# (Diffuse BSDF). view: N.V of the camera ray to the frame centre. az: degrees the light is rotated about the floor
# normal from the mirror direction of that ray (0 = panel reflection centred in frame). size: panel edges in
# Blender units at DIST from the frame centre, facing it. occluder: a black plate halfway to the panel over one
# side of the panel, which shadows the floor and cuts into the panel reflection. role: failing = known noisy
# panel reflection family; holdout = same family, never used to choose limits; control = expected to pass today.
PANEL, SMALL, DIST, POWER = (2.0, 1.0), (0.1, 0.05), 2.5, 100.0
D = dict(kind="diffuse", base=WHITE, rough=0.5, view=0.2, az=0.0)
CASES = {
    "diffuse_panel": dict(role="control", **D, size=PANEL),  # anchor: the frozen case unchanged
    "near": dict(role="holdout", **D, size=(2.0, 0.5), dist=1.5),
    "far": dict(role="holdout", **D, size=PANEL, dist=4.0),
    "tilt_p30": dict(role="holdout", **D, size=PANEL, dist=3.0, tilt=30.0),
    "tilt_m30": dict(role="holdout", **D, size=PANEL, dist=3.0, tilt=-30.0),
    "small": dict(role="holdout", **D, size=(0.5, 0.5)),
    "wide": dict(role="holdout", **D, size=(3.0, 0.5)),
    "tall": dict(role="holdout", **D, size=(0.4, 0.9)),
    "occluded": dict(role="holdout", **D, size=PANEL, occluder=True, control="diffuse_panel"),
    "far_occluded": dict(role="holdout", **D, size=PANEL, dist=4.0, occluder=True, control="far"),
}


def build(case):
    import bpy
    from mathutils import Vector
    c = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.frame_set(FRAME)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.use_light_tree = False
    sc.cycles.max_bounces = DEPTH - 1
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0.0
    sc.cycles.blur_glossy = 0.0
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = True
    sc.cycles.pixel_filter_type, sc.cycles.filter_width = "BOX", 1.0
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.world = world

    bpy.ops.mesh.primitive_plane_add(size=400.0)
    floor = bpy.context.object
    mat = bpy.data.materials.new("floor")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if c["kind"] == "diffuse":
        dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
        dif.inputs["Color"].default_value = (*c["base"], 1.0)
        nt.links.new(dif.outputs["BSDF"], nt.nodes["Material Output"].inputs["Surface"])
        nt.nodes.remove(bsdf)
    else:
        bsdf.distribution = "GGX"
        bsdf.inputs["Base Color"].default_value = (*c["base"], 1.0)
        bsdf.inputs["Metallic"].default_value = 1.0 if c["kind"] == "metal" else 0.0
        bsdf.inputs["Roughness"].default_value = c["rough"]
    floor.data.materials.append(mat)

    th = math.acos(c["view"])
    eye = Vector((0.0, -5.0 * math.sin(th), 5.0 * math.cos(th)))
    cam_data = bpy.data.cameras.new(CAMERA)
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(30.0)
    cam = bpy.data.objects.new(CAMERA, cam_data)
    sc.collection.objects.link(cam)
    cam.location = eye
    cam.rotation_euler = (-eye).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    az = math.radians(c["az"])
    d = Vector((math.sin(az) * math.sin(th), math.cos(az) * math.sin(th), math.cos(th)))
    rot = (-d).to_track_quat("-Z", "Y").to_euler()
    light = bpy.data.lights.new("Panel", "AREA")
    light.shape, light.size, light.size_y, light.energy = "RECTANGLE", *c["size"], POWER
    obj = bpy.data.objects.new("Panel", light)
    sc.collection.objects.link(obj)
    dist = c.get("dist", DIST)
    obj.location = dist * d
    obj.rotation_euler = rot
    if c.get("tilt"):
        from mathutils import Matrix
        obj.rotation_euler = (rot.to_matrix() @ Matrix.Rotation(math.radians(c["tilt"]), 3, "X")).to_euler()
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector((sx * c["size"][0] / 2, sy * c["size"][1] / 2, 0.0))
               for sx in (-1, 1) for sy in (-1, 1)]
    if min(p.z for p in corners) <= 0.0:
        raise SystemExit(f"{case}: panel corner below the floor: {[tuple(p) for p in corners]}")
    obj.visible_camera = False  # the renderer's analytic lights are invisible to camera rays

    if c.get("occluder"):
        # Halfway to the panel, so half its size covers it; extends past the left edge and top and bottom.
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        plate = bpy.context.object
        plate.scale = (0.5 * c["size"][0] * 0.5 + 0.1, 0.5 * c["size"][1] + 0.2, 1.0)
        plate.rotation_euler = rot
        bpy.context.view_layer.update()
        left = plate.matrix_world.to_3x3().col[0].normalized()
        plate.location = 0.5 * dist * d - left * (0.5 * plate.scale[0])
        black = bpy.data.materials.new("occluder")
        black.use_nodes = True
        bn = black.node_tree
        dif = bn.nodes.new("ShaderNodeBsdfDiffuse")
        dif.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bn.links.new(dif.outputs["BSDF"], bn.nodes["Material Output"].inputs["Surface"])
        bn.nodes.remove(bn.nodes["Principled BSDF"])
        plate.data.materials.append(black)
    bpy.context.view_layer.update()
    return sc


def write_pfm(path, rows):
    """rows: H x W x 3 floats, bottom row first."""
    import struct
    with open(path, "wb") as out:
        out.write(f"PF\n{W} {H}\n-1\n".encode())
        out.write(struct.pack(f"<{W * H * 3}f", *(float(v) for row in rows for px in row for v in px)))


def main(argv):
    import bpy
    import numpy as np
    import os
    case, seed, spp, out = argv[0], int(argv[1]), int(argv[2]), argv[3]
    sc = build(case)
    if len(argv) > 4:
        bpy.ops.wm.save_as_mainfile(filepath=argv[4])
    sc.cycles.seed = seed
    sc.cycles.samples = spp
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    img.colorspace_settings.name = "Non-Color"
    px = np.array(img.pixels[:], dtype=np.float64).reshape(H, W, 4)[:, :, :3]  # Blender stores bottom row first
    os.remove(sc.render.filepath)
    write_pfm(out, px.tolist())
    print("BLENDER_VERSION", bpy.app.version_string)


if __name__ == "__main__" and "--" in sys.argv:
    main(sys.argv[sys.argv.index("--") + 1:])
