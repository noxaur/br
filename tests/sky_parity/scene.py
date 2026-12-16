"""Generator for tests/sky_parity: original image-emission scenes built in Blender.

As a module it defines the cases and the pixel ROIs (rois). Under Blender,

  blender -b --factory-startup --python-exit-code 1 -P tests/sky_parity/scene.py -- CASE SEED OUT.json [OUT.blend]

builds the scene, renders one linear Cycles CPU frame and writes its ROI means to OUT.json;
regenerate.py exports OUT.blend with tools/export_blender.py.

Scene: black world, diffuse floor and side wall, one emissive quad facing the camera with UVs past [0, 1]. Image
cases use Emission Color = Vector Math Multiply(Image Texture Color, same Color) of a 4x4 Non-Color, Linear,
Extend texture, and Strength = Maximum(Add(Multiply(Light Path Diffuse Depth, scale), bias), floor), or a
constant Strength. The image emitter is hit-only in Cycles (Emission Sampling None). control is a constant
Emission for comparison. No external assets.
"""
import json
import math
import struct
import sys

W, H, DEPTH, FRAME, CAMERA = 48, 36, 4, 1, "SkyCam"
EYE, LOOK, LENS, SENSOR = (-0.6, -3.2, 1.6), (0.2, 2.0, 0.6), 28.0, 36.0
UV0, UV1 = -1.0, 2.0
EMITTER = [(-1.0, 2.0, 0.3), (1.0, 2.0, 0.3), (1.0, 2.0, 1.8), (-1.0, 2.0, 1.8)]
FLOOR = [(-3.0, -2.0, 0.0), (3.0, -2.0, 0.0), (3.0, 3.0, 0.0), (-3.0, 3.0, 0.0)]
WALL = [(1.6, -2.0, 0.0), (1.6, 3.0, 0.0), (1.6, 3.0, 2.5), (1.6, -2.0, 2.5)]
FLOOR_RGB, WALL_RGB = (0.7, 0.7, 0.7), (0.6, 0.5, 0.8)

# name: constant RGB emission (control) or image_emission (scale, bias, floor); strength = max(floor, bias + scale*d)
CASES = {
    "control": dict(rgb=(0.75, 0.4375, 0.25)),
    "constant": dict(image=(0.0, 1.5, 0.0)),
    "falling": dict(image=(-0.5, 2.0, 0.25)),
    "floored": dict(image=(-3.0, 1.5, 0.2)),
    "rising": dict(image=(0.75, 0.5, 0.0)),
}

# ROI centres in world space; boxes are (x0, y0, x1, y1) pixels, y down from the top row.
ROI_POINTS = {"emitter": ((0.0, 2.0, 1.05), 2), "extend": ((-0.67, 2.0, 1.05), 1),
              "floor_near": ((0.0, 1.0, 0.0), 3), "floor_far": ((-0.9, -0.6, 0.0), 3),
              "wall": ((1.6, 0.6, 1.0), 2)}


def texels():
    """Bottom row first, RGB bytes as Blender decodes them (float32 byte x float32(1/255)). Neighbours alternate
    so squaring after filtering differs from filtering squared texels."""
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    inv = f32(1 / 255)
    rows = []
    for y in range(4):
        row = []
        for x in range(4):
            hi = (x + y) % 2
            row.append(tuple(f32(k * inv) for k in (230 if hi else 25, 40 + 60 * x, 200 - 50 * y if hi else 60)))
        rows.append(row)
    return rows


def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _norm(a): return tuple(x / math.sqrt(_dot(a, a)) for x in a)
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def camera():
    """Blender's track-to (-Z forward, Y up) basis and vertical field of view for a horizontal sensor fit."""
    f = _norm(_sub(LOOK, EYE))
    up = _norm(tuple(z - _dot((0, 0, 1), f) * c for z, c in zip((0, 0, 1), f)))
    tan_h = SENSOR / 2 / LENS
    return f, up, _cross(f, up), tan_h, tan_h * H / W


def rois():
    f, up, right, tan_h, tan_v = camera()
    out = {}
    for name, (p, r) in ROI_POINTS.items():
        d = _sub(p, EYE)
        x = (0.5 + _dot(d, right) / _dot(d, f) / (2 * tan_h)) * W
        y = (0.5 - _dot(d, up) / _dot(d, f) / (2 * tan_v)) * H
        cx, cy = int(x), int(y)
        out[name] = (cx - r, cy - r, cx + r + 1, cy + r + 1)
    return out


def blender_main(case, seed, out_json, out_blend=None):
    import bpy
    import numpy as np
    from mathutils import Vector
    c = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("Black")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

    def mesh(label, verts, mat, uvs=None):
        me = bpy.data.meshes.new(label)
        me.from_pydata(verts, [], [(0, 1, 2, 3)])
        if uvs:
            layer = me.uv_layers.new(name="UVMap")
            for li, loop in enumerate(me.loops):
                layer.data[li].uv = uvs[loop.vertex_index]
        me.materials.append(mat)
        s.collection.objects.link(bpy.data.objects.new(label, me))

    def material(label):
        m = bpy.data.materials.new(label)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        return m, m.node_tree, m.node_tree.nodes.new("ShaderNodeOutputMaterial")

    for label, verts, rgb in (("Floor", FLOOR, FLOOR_RGB), ("Wall", WALL, WALL_RGB)):
        m, nt, o = material(label)
        b = nt.nodes.new("ShaderNodeBsdfDiffuse")
        b.inputs["Color"].default_value = (*rgb, 1)
        b.inputs["Roughness"].default_value = 0.0
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        mesh(label, verts, m)

    m, nt, o = material("SkyEmit")
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    if "image" in c:
        m.cycles.emission_sampling = "NONE"
        img = bpy.data.images.new("SkyTex", 4, 4, alpha=False, float_buffer=False)
        img.colorspace_settings.name = "Non-Color"
        img.pixels = [v for row in texels() for px in row for v in (*px, 1.0)]
        img.pack()
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image, t.interpolation, t.extension, t.projection = img, "Linear", "EXTEND", "FLAT"
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY"
        nt.links.new(t.outputs["Color"], vm.inputs[0])
        nt.links.new(t.outputs["Color"], vm.inputs[1])
        nt.links.new(vm.outputs["Vector"], e.inputs["Color"])
        scale, bias, floor = c["image"]
        lp = nt.nodes.new("ShaderNodeLightPath")
        ops = []
        for op, value in (("MULTIPLY", scale), ("ADD", bias), ("MAXIMUM", floor)):
            n = nt.nodes.new("ShaderNodeMath")
            n.operation = op
            n.inputs[1].default_value = value
            nt.links.new(ops[-1].outputs[0] if ops else lp.outputs["Diffuse Depth"], n.inputs[0])
            ops.append(n)
        nt.links.new(ops[-1].outputs[0], e.inputs["Strength"])
        mesh("Emitter", EMITTER, m, uvs=[(UV0, UV0), (UV1, UV0), (UV1, UV1), (UV0, UV1)])
    else:
        e.inputs["Color"].default_value = (*c["rgb"], 1)
        e.inputs["Strength"].default_value = 1.0
        mesh("Emitter", EMITTER, m)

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
    cy.samples, cy.seed, cy.use_animated_seed = 1024, seed, False
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type = "BOX"
    cy.max_bounces = cy.diffuse_bounces = DEPTH
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_json + ".exr"
    bpy.ops.render.render(write_still=True)
    ex = bpy.data.images.load(r.filepath)
    ex.colorspace_settings.name = "Non-Color"
    px = np.array(ex.pixels[:], dtype=np.float64).reshape(H, W, 4)[::-1, :, :3]  # top row first
    assert np.isfinite(px).all()
    means = {k: px[y0:y1, x0:x1].mean(axis=(0, 1)).tolist() for k, (x0, y0, x1, y1) in rois().items()}
    json.dump(dict(case=case, seed=seed, spp=cy.samples, blender=bpy.app.version_string,
                   frame_mean=px.mean(axis=(0, 1)).tolist(), rois=means), open(out_json, "w"))


if __name__ == "__main__" and "--" in sys.argv:
    a = sys.argv[sys.argv.index("--") + 1:]
    blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
