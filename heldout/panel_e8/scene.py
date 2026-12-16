"""Held-out generator: large analytic rectangular lamps reflected in steel and glossy floors.

Under Blender:
  blender -b --factory-startup --python-exit-code 1 -P scene.py -- CASE SEED OUT.pfm [OUT.blend]
renders one linear Cycles CPU frame (bottom row first, like br; "-" skips the render) and optionally saves
OUT.blend for export. Scenes are original, built from primitives only (no external assets).

Every case: 20 x 20 floor at z = 0, Principled (plain GGX) floor, one or two RECTANGLE area lamps invisible to
camera rays, aimed so their mirror reflection lands in view. Variation: lamp size (0.6 to 5 m), aim, roll about
the lamp normal, near-grazing lamp, partial blocker between lamp and highlight, nonblack world, two lamps,
rough (0.45) steel.
"""
import math
import sys

W, H, DEPTH, FRAME, CAMERA = 128, 96, 4, 1, "PanelCam"
SPP = 4096
EYE, LOOK, LENS, SENSOR = (0.0, -6.0, 2.2), (0.0, 0.5, 0.0), 35.0, 36.0

STEEL = dict(base=(0.56, 0.57, 0.58), metallic=1.0)
GLOSSY = dict(base=(0.10, 0.09, 0.08), metallic=0.0)

# lamp: (center, (size_x, size_y), aim point on floor, roll degrees, energy W, rgb)
CASES = {
    "steel_tilt":    dict(mat=STEEL, rough=0.18, lamps=[((0.0, 3.0, 2.5), (2.4, 0.8), (0.0, -1.2, 0), 25, 300, (1, 1, 1))]),
    "glossy_wide":   dict(mat=GLOSSY, rough=0.10, lamps=[((1.2, 2.5, 2.0), (3.5, 0.5), (0.2, -1.0, 0), 70, 400, (1, .95, .9))]),
    "steel_small":   dict(mat=STEEL, rough=0.06, lamps=[((-0.8, 3.0, 2.2), (0.6, 0.6), (-0.3, -1.5, 0), 45, 60, (1, 1, 1))]),
    "steel_rough":   dict(mat=STEEL, rough=0.45, lamps=[((0.3, 2.8, 2.4), (2.0, 1.2), (0.0, -1.4, 0), -30, 400, (1, 1, 1))]),
    "glossy_blocker": dict(mat=GLOSSY, rough=0.12, lamps=[((0.0, 3.0, 2.5), (2.5, 1.0), (0.0, -1.8, 0), 0, 400, (1, 1, 1))],
                           blocker=((0.75, 2.28, 2.12), (1.5, 0.08, 0.5))),
    "steel_world":   dict(mat=STEEL, rough=0.20, lamps=[((0.5, 4.0, 1.2), (3.0, 1.0), (0.0, -1.0, 0), 10, 400, (1, 1, 1))],
                          world=(0.25, 0.30, 0.40)),
    "glossy_twolamp": dict(mat=GLOSSY, rough=0.10, lamps=[((-1.5, 2.8, 2.3), (2.0, 0.7), (-0.6, -1.3, 0), 35, 300, (1, .7, .4)),
                                                          ((1.6, 3.5, 2.0), (1.0, 1.0), (0.7, -0.8, 0), -20, 250, (.4, .6, 1))]),
    "steel_large":   dict(mat=STEEL, rough=0.12, lamps=[((0.0, 5.0, 3.0), (5.0, 2.0), (0.0, -1.0, 0), 0, 1200, (1, 1, 1))]),
}


def blender_main(case, seed, out_pfm, out_blend=None):
    import bpy
    import numpy as np
    from mathutils import Euler, Vector

    c = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    rgb = c.get("world", (0.0, 0.0, 0.0))
    bg.inputs["Color"].default_value = (*rgb, 1.0)
    bg.inputs["Strength"].default_value = 1.0 if "world" in c else 0.0
    s.world = world

    bpy.ops.mesh.primitive_plane_add(size=20)
    floor = bpy.context.object
    m = bpy.data.materials.new("Floor")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.distribution = "GGX"
    b.inputs["Base Color"].default_value = (*c["mat"]["base"], 1.0)
    b.inputs["Metallic"].default_value = c["mat"]["metallic"]
    b.inputs["Roughness"].default_value = c["rough"]
    floor.data.materials.append(m)

    if "blocker" in c:
        (loc, dims) = c["blocker"]
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        blk = bpy.context.object
        blk.scale = dims
        bm = bpy.data.materials.new("Blocker")
        bm.use_nodes = True
        bb = bm.node_tree.nodes["Principled BSDF"]
        bb.inputs["Base Color"].default_value = (0.3, 0.3, 0.3, 1.0)
        bb.inputs["Roughness"].default_value = 1.0
        blk.data.materials.append(bm)

    for i, (center, size, aim, roll, energy, color) in enumerate(c["lamps"]):
        ld = bpy.data.lights.new(f"Panel{i}", "AREA")
        ld.shape, ld.size, ld.size_y = "RECTANGLE", size[0], size[1]
        ld.energy, ld.color = energy, color
        obj = bpy.data.objects.new(f"Panel{i}", ld)
        s.collection.objects.link(obj)
        obj.location = center
        q = (Vector(aim) - Vector(center)).to_track_quat("-Z", "Y")
        q = q @ Euler((0, 0, math.radians(roll))).to_quaternion()
        obj.rotation_euler = q.to_euler()
        obj.visible_camera = False

    cd = bpy.data.cameras.new(CAMERA)
    cd.lens, cd.sensor_width, cd.sensor_fit = LENS, SENSOR, "AUTO"
    cam = bpy.data.objects.new(CAMERA, cd)
    s.collection.objects.link(cam)
    cam.location = EYE
    cam.rotation_euler = (Vector(LOOK) - Vector(EYE)).to_track_quat("-Z", "Y").to_euler()
    s.camera = cam
    s.frame_set(FRAME)

    r, cy = s.render, s.cycles
    r.engine, cy.device = "CYCLES", "CPU"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.film_transparent = r.use_compositing = r.use_sequencer = False
    cy.samples, cy.seed, cy.use_animated_seed = SPP, seed, False
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type = "BOX"
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = DEPTH
    cy.transparent_max_bounces = DEPTH
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.blur_glossy = 0.0
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
    cy.light_sampling_threshold = 0.0
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    if out_pfm == "-":
        return
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_pfm + ".exr"
    bpy.ops.render.render(write_still=True)
    ex = bpy.data.images.load(r.filepath)
    ex.colorspace_settings.name = "Non-Color"
    px = np.array(ex.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3]
    assert np.isfinite(px).all()
    with open(out_pfm, "wb") as f:
        f.write(f"PF\n{W} {H}\n-1\n".encode())
        f.write(px.astype("<f4").tobytes())


if __name__ == "__main__" and "--" in sys.argv:
    a = sys.argv[sys.argv.index("--") + 1:]
    blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
