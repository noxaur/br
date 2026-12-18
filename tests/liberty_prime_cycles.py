"""Blender subprocess for a private Liberty Prime reference, invoked by liberty_prime.py."""
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    output, edge, samples, seed, depth = args[:5]
    dest = Path(output)
    scene = bpy.context.scene
    r, c = scene.render, scene.cycles
    if not scene.camera or scene.camera.data.type != "PERSP":
        raise ValueError("a saved active perspective camera is required")
    if r.pixel_aspect_x != r.pixel_aspect_y or r.use_border:
        raise ValueError("expected square pixels and uncropped frame")
    if bpy.utils.blend_paths(absolute=True, packed=False):
        raise ValueError("pack external dependencies before freezing references")
    orig = r.resolution_x, r.resolution_y
    divisor = math.gcd(*orig)
    scale = int(edge) // (max(orig) // divisor)
    if not scale:
        raise ValueError("increase --edge to preserve the source aspect ratio")
    w, h = (v // divisor * scale for v in orig)
    metadata = dict(blender=bpy.app.version_string, scene=scene.name, frame=scene.frame_current,
                    camera=scene.camera.name, original_size=orig, width=w, height=h,
                    depth=int(depth), color_space="scene-linear")
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.use_compositing = r.use_sequencer = False
    r.use_motion_blur = False
    c.use_adaptive_sampling = c.use_denoising = c.use_animated_seed = False
    c.samples = int(samples)
    c.seed = int(seed)
    c.max_bounces = int(depth) - 1
    c.sample_clamp_direct = c.sample_clamp_indirect = 0
    c.pixel_filter_type = "BOX"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.image_settings.color_mode = "RGB"
    r.image_settings.exr_codec = "ZIP"
    r.filepath = str(dest / "cycles.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath, check_existing=False)
    if tuple(image.size) != (w, h):
        raise ValueError("unexpected Cycles dimensions")
    pixels = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    rgb = pixels.reshape(h, w, 4)[:, :, :3]
    if not np.isfinite(rgb).all() or not np.any(rgb > 0):
        raise ValueError("invalid or empty Cycles image")
    with (dest / "cycles.pfm").open("xb") as stream:
        stream.write(f"PF\n{w} {h}\n-1.0\n".encode())
        stream.write(rgb.astype("<f4").tobytes())
    (dest / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
