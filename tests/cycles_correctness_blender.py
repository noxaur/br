#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Live Cycles values for the cases of tests/cycles_correctness.py that have no exact closed form.

  python3 tests/cycles_correctness_blender.py build/br [--blender blender] [--keep DIR] [--only TEXT]

Each case builds the scene of the matching tests/cycles_correctness.py case in Blender, renders it with Cycles,
renders the same scene with br through the public CLI and compares the central pixels. Blender is run as
`blender -b --factory-startup -P this-file -- DIR NAME`. The measured values are written to DIR/values.json so that
the tolerances in tests/cycles_correctness.py can be checked against them.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SIZE = 8


def tilted_plane(degrees):
    """A white metal of roughness 0.1, its custom normal tilted about +y, under a unit world (B6)."""
    import bpy
    angle = math.radians(degrees)
    bpy.ops.mesh.primitive_plane_add(size=8)
    mesh = bpy.context.object.data
    mesh.normals_split_custom_set([(math.sin(angle), 0., math.cos(angle))] * len(mesh.loops))
    mat = bpy.data.materials.new("Metal")
    mesh.materials.append(mat)
    mat.use_nodes = True
    inputs = mat.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = (1, 1, 1, 1)
    inputs["Metallic"].default_value = 1
    inputs["Roughness"].default_value = .1


# name: (Blender scene builder, br scene, br depth, Cycles samples, br samples)
def br_tilted(degrees):
    n = "%.9g 0 %.9g" % (math.sin(math.radians(degrees)), math.cos(math.radians(degrees)))
    rows = []
    for a, b, c in (((-4, -4, 0), (4, -4, 0), (4, 4, 0)), ((-4, -4, 0), (4, 4, 0), (-4, 4, 0))):
        rows.append("tri m %s n %s %s %s" % (" ".join("%g" % v for p in (a, b, c) for v in p), n, n, n))
    return "camera 0 0 6 0 0 0 0 1 0 .004\nworld 1 1 1\nmat m 1 1 1 principled 1 .1\n" + "\n".join(rows) + "\n"


CASES = {
    "glossy-normal-55deg": (lambda: tilted_plane(55), br_tilted(55), 3, 4096, 4096),
    "glossy-normal-20deg": (lambda: tilted_plane(20), br_tilted(20), 3, 1024, 1024),
}


def generate(root, name):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.seed = 361
    build, _, depth, samples, _ = CASES[name]
    scene.cycles.samples = samples
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
    scene.cycles.max_bounces = depth - 1
    scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = scene.cycles.transmission_bounces = depth - 1
    scene.cycles.blur_glossy = 0
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    bpy.ops.object.camera_add(location=(0, 0, 6))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 2000
    build()
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(root / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
    (root / f"{name}.cycles.json").write_text(json.dumps([pixels[i] for i in range(0, len(pixels), 4)]))


def centre(values, width):
    """Mean of the four central pixels' first channel; values are rows of red values."""
    h = len(values) // width
    return sum(values[y * width + x] for y in (h // 2 - 1, h // 2) for x in (width // 2 - 1, width // 2)) / 4


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("exe")
    p.add_argument("--blender", default="blender")
    p.add_argument("--keep", type=Path)
    p.add_argument("--only", default="")
    p.add_argument("--seed", type=int, default=4409)
    args = p.parse_args()
    names = [n for n in CASES if args.only in n]
    root = args.keep or Path(tempfile.mkdtemp(prefix="br-cycles-live-"))
    root.mkdir(parents=True, exist_ok=True)
    values, failed = {}, []
    for name in names:
        subprocess.run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--",
                        str(root), name], check=True, stdin=subprocess.DEVNULL, capture_output=True)
        cycles = centre(json.loads((root / f"{name}.cycles.json").read_text()), SIZE)
        _, scene, depth, _, spp = CASES[name]
        path = root / f"{name}.br"
        path.write_text(scene)
        frame = path.with_suffix(".pfm")
        subprocess.run([args.exe, str(path), str(frame), str(SIZE), str(SIZE), str(spp), str(depth), str(args.seed)],
                       check=True, stdin=subprocess.DEVNULL, capture_output=True)
        body = frame.read_bytes().split(b"\n", 3)[3]
        flat = struct.unpack("<%df" % (3 * SIZE * SIZE), body)
        br = centre(flat[0::3], SIZE)
        values[name] = dict(cycles=cycles, br=br)
        ok = abs(br - cycles) <= .05 * max(abs(cycles), .02)
        failed += [] if ok else [name]
        print("%-4s %-22s br %.5g cycles %.5g" % ("ok" if ok else "FAIL", name, br, cycles), flush=True)
    (root / "values.json").write_text(json.dumps(values, indent=1) + "\n")
    if not args.keep:
        shutil.rmtree(root)
    return 1 if failed else 0


if __name__ == "__main__":
    if "--" in sys.argv:
        out, case = sys.argv[sys.argv.index("--") + 1:][:2]
        generate(Path(out), case)
    else:
        sys.exit(main())
