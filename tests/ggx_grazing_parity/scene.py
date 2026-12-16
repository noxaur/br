"""Principled floor under a finite rectangular area light, for tests/ggx_grazing_parity.py.

Importable without Blender for the case table and ROIs. Inside Blender:

  blender -b --factory-startup -noaudio --python scene.py -- CASE SEED OUT.json [SAVE.blend]

builds CASE, optionally saves the .blend before rendering, renders Cycles CPU at SPP with SEED and writes the
scene-linear mean of every ROI. The floor is one large plane facing +Z with a black world, so only direct
lighting reaches the camera and Cycles' bounce limit does not change the image.
"""
import json
import math
import sys

FRAME, CAMERA, W, H, DEPTH, SPP = 1, "FloorCam", 64, 48, 2, 512
WHITE, BLACK, PAINT = (0.8, 0.8, 0.8), (0.0, 0.0, 0.0), (0.6, 0.55, 0.5)

# view: N.V of the ray to the frame centre. light: "off" places the light 70 degrees around the normal from
# the mirror direction, so the frame sees diffuse with only the GGX tail; "mirror" centres the highlight.
# role: failing = plain GGX grazing diffuse (known residual); control = expected to match; holdout = a failing-
# family case never used to choose limits. pair names the same geometry with a black base, which isolates the
# diffuse response as white minus black (metallic 0.001 keeps F0 at 0.04 either way).
CASES = {
    "ggx_v20_r105": dict(role="failing", dist="GGX", base=WHITE, metallic=0.001, rough=0.105, view=0.2,
                         light="off", rois=("near", "mid", "far"), pair="ggx_v20_r105_black"),
    "ggx_v50_r105": dict(role="failing", dist="GGX", base=WHITE, metallic=0.001, rough=0.105, view=0.5,
                         light="off", rois=("near", "mid", "far"), pair="ggx_v50_r105_black"),
    "ggx_v20_r500": dict(role="failing", dist="GGX", base=WHITE, metallic=0.001, rough=0.5, view=0.2,
                         light="off", rois=("near", "mid", "far"), pair="ggx_v20_r500_black"),
    "ggx_v30_r250_paint": dict(role="holdout", dist="GGX", base=PAINT, metallic=0.37, rough=0.25, view=0.3,
                               light="off", rois=("near", "mid", "far"), pair=None),
    "ggx_v90_r105": dict(role="control", dist="GGX", base=WHITE, metallic=0.001, rough=0.105, view=0.9,
                         light="off", rois=("near", "mid", "far"), pair="ggx_v90_r105_black"),
    "ms_v20_r105": dict(role="control", dist="MULTI_GGX", base=WHITE, metallic=0.001, rough=0.105, view=0.2,
                        light="off", rois=("near", "mid", "far"), pair=None),
    "spec_ggx_v50": dict(role="control", dist="GGX", base=BLACK, metallic=0.001, rough=0.105, view=0.5,
                         light="mirror", rois=("peak",), pair=None),
    "lambert_v20": dict(role="control", dist=None, base=WHITE, metallic=0.0, rough=0.5, view=0.2,
                        light="off", rois=("near", "mid", "far"), pair=None),
    # Rough grazing pure metal: no diffuse or dielectric layer, so only the GGX microfacet lobe is compared.
    "metal_ggx_v20_r500": dict(role="control", dist="GGX", base=WHITE, metallic=1.0, rough=0.5, view=0.2,
                               light="off", rois=("near", "mid", "far"), pair=None),
}
for _name in [c["pair"] for c in CASES.values() if c["pair"]]:
    _src = next(c for c in CASES.values() if c["pair"] == _name)
    CASES[_name] = dict(_src, role="pair", base=BLACK, pair=None)


def rois():
    """[x0, y0, x1, y1] in pixels, y from the top of the frame."""
    return {"far": [4, 18, 60, 24], "mid": [4, 28, 60, 36], "near": [4, 38, 60, 46], "peak": [20, 18, 44, 30]}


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
    sc.cycles.samples = SPP
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = DEPTH - 1
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0.0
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
    if c["dist"] is None:
        dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
        dif.inputs["Color"].default_value = (*c["base"], 1.0)
        nt.links.new(dif.outputs["BSDF"], nt.nodes["Material Output"].inputs["Surface"])
        nt.nodes.remove(bsdf)
    else:
        bsdf.inputs["Base Color"].default_value = (*c["base"], 1.0)
        bsdf.inputs["Metallic"].default_value = c["metallic"]
        bsdf.inputs["Roughness"].default_value = c["rough"]
        bsdf.distribution = c["dist"]
    floor.data.materials.append(mat)

    th = math.acos(c["view"])
    eye = Vector((0.0, -5.0 * math.sin(th), 5.0 * math.cos(th)))
    cam_data = bpy.data.cameras.new(CAMERA)
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(16.0)
    cam = bpy.data.objects.new(CAMERA, cam_data)
    sc.collection.objects.link(cam)
    cam.location = eye
    cam.rotation_euler = (-eye).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    az = math.radians(70.0 if c["light"] == "off" else 0.0)
    d = Vector((math.sin(az) * math.sin(th), math.cos(az) * math.sin(th), math.cos(th)))
    light = bpy.data.lights.new("Area", "AREA")
    light.shape, light.size, light.size_y, light.energy = "RECTANGLE", 1.0, 0.5, 100.0
    obj = bpy.data.objects.new("Area", light)
    sc.collection.objects.link(obj)
    obj.location = 2.0 * d
    obj.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    obj.visible_camera = False  # the renderer's analytic lights are invisible to camera rays
    bpy.context.view_layer.update()
    return sc


def main(argv):
    import bpy
    import numpy as np
    case, seed, out = argv[0], int(argv[1]), argv[2]
    sc = build(case)
    if len(argv) > 3:
        bpy.ops.wm.save_as_mainfile(filepath=argv[3])
    sc.cycles.seed = seed
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    img.colorspace_settings.name = "Non-Color"
    px = np.array(img.pixels[:], dtype=np.float64).reshape(H, W, 4)[::-1, :, :3]  # top row first
    import os
    os.remove(sc.render.filepath)
    result = {name: [round(float(v), 7) for v in px[y0:y1, x0:x1].mean(axis=(0, 1))]
              for name, (x0, y0, x1, y1) in rois().items()}
    json.dump(dict(blender=bpy.app.version_string, rois=result), open(out, "w"))


if __name__ == "__main__" and "--" in sys.argv:
    main(sys.argv[sys.argv.index("--") + 1:])
