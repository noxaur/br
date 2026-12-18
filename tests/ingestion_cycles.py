# SPDX-License-Identifier: MIT
"""Render the open .blend with Cycles on the CPU into a linear RGB PFM. Runs inside Blender:

    blender -b --factory-startup --disable-autoexec SCENE.blend -P tests/ingestion_cycles.py -- OUT.pfm SPP SEED

Uses the scene's own camera, frame, resolution and bounces; only the sample count,
seed, device and output format are overridden, and denoising is turned off.
"""
from pathlib import Path
import struct
import sys

import bpy

out, spp, seed = sys.argv[sys.argv.index("--") + 1:]
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples, scene.cycles.seed = int(spp), int(seed)
scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
scene.render.image_settings.exr_codec = "NONE"
exr = Path(out).with_suffix(".exr")
scene.render.filepath = str(exr)
bpy.ops.render.render(write_still=True)
image = bpy.data.images.load(str(exr))
w, h = image.size
rgba = image.pixels[:]
with open(out, "wb") as stream:
    stream.write(b"PF\n%d %d\n-1\n" % (w, h))
    stream.write(b"".join(struct.pack("<fff", *rgba[4 * i:4 * i + 3]) for i in range(w * h)))
print("ingestion_cycles: wrote", out, w, h)
