# SPDX-License-Identifier: GPL-3.0-or-later
"""Render a synthetic Kelvin chart in scene-linear Rec.709 with Blender 5.3."""
from pathlib import Path
import sys

import bpy
import numpy as np

folder = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
folder.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scene.world = None
for ob in list(scene.objects):
    if ob != scene.camera:
        bpy.data.objects.remove(ob, do_unlink=True)
scene.camera.location = (0, 0, 2)
scene.camera.rotation_euler = (0, 0, 0)
scene.camera.data.type = "ORTHO"
scene.camera.data.ortho_scale = 2
r = scene.render
r.engine = "CYCLES"
r.resolution_x, r.resolution_y = 16384, 4
r.resolution_percentage = 100
r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
scene.cycles.pixel_filter_type = "BOX"
scene.cycles.seed, scene.cycles.samples = 237, 1
bpy.ops.mesh.primitive_plane_add(size=2)
mat = bpy.data.materials.new("Kelvin")
mat.use_nodes = True
bpy.context.object.data.materials.append(mat)
tree = mat.node_tree
tree.nodes.clear()
new, link = tree.nodes.new, tree.links.new
source = new("ShaderNodeSeparateXYZ")
link(new("ShaderNodeTexCoord").outputs["UV"], source.inputs[0])
mul = new("ShaderNodeMath")
mul.operation = "MULTIPLY"
link(source.outputs[0], mul.inputs[0])
mul.inputs[1].default_value = 16384
quantize = new("ShaderNodeMath")
quantize.operation = "FLOOR"
link(mul.outputs[0], quantize.inputs[0])
blackbody = new("ShaderNodeBlackbody")
link(quantize.outputs[0], blackbody.inputs[0])
emit = new("ShaderNodeEmission")
link(blackbody.outputs[0], emit.inputs[0])
link(emit.outputs[0], new("ShaderNodeOutputMaterial").inputs["Surface"])
bpy.ops.wm.save_as_mainfile(filepath=str(folder / "chart.blend"))
r.filepath = str(folder / "chart.exr")
bpy.ops.render.render(write_still=True)
image = bpy.data.images.load(r.filepath, check_existing=False)
rgb = np.array(image.pixels[:]).reshape(-1, r.resolution_x, 4)[:, :, :3]
rgb = np.median(rgb, axis=0)
np.savetxt(folder / "chart.txt", rgb, fmt="%.10g")
# Changes in second differences locate piecewise boundaries. Use kilokelvin
# to keep coefficients near unity. Clipped samples do not constrain a fit.
bounds = (800, 965, 1167, 1449, 1902, 3315, 6365, 12000)
for lo, hi in zip(bounds, bounds[1:]):
    x = np.arange(lo, hi) / 1000
    rg = np.stack([1 / x, np.ones_like(x), x], axis=1)
    blue = np.vander(x, 4, increasing=True)
    row = []
    for c in range(3):
        y = rgb[lo:hi, c]
        basis = rg if c < 2 else blue
        valid = y > 0
        if valid.sum() < basis.shape[1]:
            # Blue first becomes nonzero at 1901 K, just before a boundary.
            params = np.zeros(basis.shape[1])
            if valid.any():
                params[1] = y[-1] * 2000
                params[0] = y[-1] - params[1] * x[-1]
        else:
            params = np.linalg.lstsq(basis[valid], y[valid], rcond=None)[0]
        error = np.max(np.abs(np.maximum(basis @ params, 0) - y))
        if error > 2e-6:
            raise RuntimeError(f"Check fit for {lo}..{hi} K, channel {c}, residual {error}")
        row.extend(params)
    print(hi, ", ".join(np.format_float_positional(np.float32(v), trim=".") for v in row))
