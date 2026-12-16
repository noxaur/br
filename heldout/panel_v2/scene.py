"""Held-out set v2 generator: rectangular area lamps reflected in metal and glossy dielectric floors.

Independent of set v1 (different camera, resolution, lamps, materials). Under Blender:
  blender -b --factory-startup --python-exit-code 1 -P scene.py -- CASE SEED OUT.pfm [OUT.blend]
renders one linear Cycles CPU frame (bottom row first; "-" skips the render) and optionally saves OUT.blend for
export. As a plain module (no Blender) `python3 scene.py --check` prints, per lamp, the analytic pixel where the
lamp centre's mirror reflection lands, to confirm framing. Primitives only, no external assets.

Cycles: BOX pixel filter of width 1 px (set explicitly), clamp off, light threshold 0, adaptive sampling and
denoising off, Standard view transform.
"""
import math
import sys

W, H, DEPTH, FRAME, CAMERA = 160, 120, 4, 1, "PanelCamV2"
SPP = 4096
EYE, LOOK, LENS, SENSOR = (1.4, -5.6, 1.7), (-0.3, 0.6, 0.0), 30.0, 36.0

STEEL = dict(base=(0.56, 0.57, 0.58), metallic=1.0)
GOLDISH = dict(base=(0.90, 0.72, 0.45), metallic=1.0)
DARKGLOSS = dict(base=(0.05, 0.06, 0.08), metallic=0.0)

# lamp: (center, (size_x, size_y), aim point on floor, roll degrees, energy W, rgb)
CASES = {
    "v2_a": dict(mat=STEEL, rough=0.03, lamps=[((-0.6, 2.6, 2.1), (1.5, 0.5), (-0.4, -1.4, 0), 60, 150, (1, 1, 1))]),
    "v2_b": dict(mat=STEEL, rough=0.07, lamps=[((0.8, 3.2, 2.4), (3.0, 0.4), (0.3, -1.2, 0), -15, 350, (1, .97, .93))]),
    "v2_c": dict(mat=GOLDISH, rough=0.30, lamps=[((0.2, 2.4, 2.6), (2.0, 1.0), (0.0, -1.0, 0), 20, 500, (1, 1, 1))]),
    "v2_d": dict(mat=DARKGLOSS, rough=0.15, lamps=[((-0.2, 3.0, 2.3), (2.2, 0.9), (-0.1, -1.5, 0), -40, 450, (1, 1, 1))],
                 blocker=((-0.75, 2.35, 1.95), (1.2, 0.08, 0.45))),
    "v2_e": dict(mat=DARKGLOSS, rough=0.05, lamps=[((1.0, 2.9, 2.0), (1.2, 0.8), (0.5, -1.1, 0), 30, 220, (1, .9, .8))],
                 world=(0.30, 0.25, 0.20)),
    "v2_f": dict(mat=STEEL, rough=0.14, lamps=[((-1.3, 3.0, 2.2), (1.6, 0.6), (-0.7, -1.3, 0), 75, 260, (.5, .7, 1)),
                                               ((1.4, 2.4, 2.5), (0.9, 0.9), (0.6, -1.4, 0), 0, 240, (1, .75, .45))]),
    "v2_g": dict(mat=STEEL, rough=0.10, lamps=[((-0.2, 4.6, 0.9), (2.6, 0.8), (-0.1, -1.0, 0), 5, 380, (1, 1, 1))]),
    "v2_h": dict(mat=STEEL, rough=0.22, lamps=[((2.2, 1.8, 2.0), (1.8, 0.7), (1.3, -2.0, 0), -55, 380, (1, 1, 1))]),
}


def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _norm(a): return tuple(x / math.sqrt(_dot(a, a)) for x in a)


def mirror_pixel(center):
    """Pixel (x right, y down from top) where the lamp centre's mirror image in the z=0 floor is seen."""
    f = _norm(_sub(LOOK, EYE))
    r = _norm(_cross(f, (0, 0, 1)))
    u = _cross(r, f)
    q = _sub((center[0], center[1], -center[2]), EYE)
    tan_h = SENSOR / 2 / LENS
    tan_v = tan_h * H / W
    x = _dot(q, r) / _dot(q, f) / tan_h
    y = _dot(q, u) / _dot(q, f) / tan_v
    return (1 + x) * W / 2, (1 - y) * H / 2


def check():
    for case, c in CASES.items():
        for center, *_ in c["lamps"]:
            x, y = mirror_pixel(center)
            print(case, f"mirror pixel x={x:.1f} y={y:.1f}", "in frame" if 8 <= x <= W - 8 and 8 <= y <= H - 8
                  else "OUT OF FRAME")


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

    bpy.ops.mesh.primitive_plane_add(size=24)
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
        loc, dims = c["blocker"]
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        blk = bpy.context.object
        blk.scale = dims
        bm = bpy.data.materials.new("Blocker")
        bm.use_nodes = True
        bb = bm.node_tree.nodes["Principled BSDF"]
        bb.inputs["Base Color"].default_value = (0.25, 0.25, 0.25, 1.0)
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
    cy.pixel_filter_type, cy.filter_width = "BOX", 1.0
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


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--" in sys.argv:
        a = sys.argv[sys.argv.index("--") + 1:]
        blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
