"""Signed point colors, compact Blender export and per-instance attribute validation."""
import argparse
import os
from pathlib import Path
import random
import shlex
import shutil
import tempfile

from cycles_parity import Render
from portal_mirror import ROOT, blender_run, export

ASSET = """camera 0 0 2 0 0 0 0 1 0 53.13010235
mat m 0 0 0 emission 1 1 1
node m a attribute 0
node m b attribute 1
node m color mul a b
node m emit closure_radiance color
bind m surface emit
asset patch
tri m -1 -2 0 1 -2 0 1 2 0 graph_attr 2 1 3 1 2 1 3 1 2 1 3 1
tri m -1 -2 0 1 2 0 -1 2 0 graph_attr 2 1 3 1 2 1 3 1 2 1 3 1
endasset
"""
LEFT = "instance patch 1 0 0 -1 0 1 0 0 0 0 1 0"
RIGHT = "instance patch -1 0 0 1 0 1 0 0 0 0 1 0"

BLENDER = """
import bpy, json, sys
from pathlib import Path
spec = Path(sys.argv[-1])
colors = json.loads(spec.read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.render.resolution_x = scene.render.resolution_y = 64
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = 8
cam.location = (4, 4, 10)
cloud = bpy.data.pointclouds.new("points")
cloud.resize(len(colors))
for i, point in enumerate(cloud.points):
    point.co = (i % 8 + .5, i // 8 + .5, 0)
cloud.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", [.4] * len(colors))
field = cloud.attributes.new("tint", "FLOAT_COLOR", "POINT")
field.data.foreach_set("color", [v for rgb in colors for v in (*rgb, 1)])
scene.collection.objects.link(bpy.data.objects.new("points", cloud))
mat = bpy.data.materials.new("signed")
mat.use_nodes = True
cloud.materials.append(mat)
tree = mat.node_tree
tree.nodes.clear()
tint = tree.nodes.new("ShaderNodeAttribute")
tint.attribute_name = "tint"
emit = tree.nodes.new("ShaderNodeEmission")
emit.inputs["Strength"].default_value = 2
tree.links.new(tint.outputs["Color"], emit.inputs["Color"])
tree.links.new(emit.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
bpy.ops.wm.save_as_mainfile(filepath=str(spec.with_suffix(".blend")))
"""


def check(render, args, folder):
    rng = random.Random(args.seed)
    colors = [(rng.uniform(-2, -.1), rng.uniform(.1, 2), rng.uniform(-1, 1)) for _ in range(64)]
    scene = ASSET + "".join(f"{row} instance_attr {r} {g} {b} 1\n"
                            for row, (r, g, b) in zip((LEFT, RIGHT), colors))
    (folder / "patches.br").write_text(scene)
    for pixel, (r, g, b) in zip(render(scene, 2, 1, 8, 2, args.seed), colors):
        assert max(abs(x-y) for x, y in zip(pixel, (2*r, g, 3*b))) < 1e-5, pixel
    for bad in (" instance_attr 1 2 3", " instance_attr nan 0 0 1", " instance_attr 1 1 1 1" * 8):
        render.reject(ASSET + LEFT + bad + "\n", 2, 1, 1, 1, args.seed)
    if args.blender == "none":
        return
    script = folder / "points.py"
    script.write_text(BLENDER)
    blender_run(args.blender, script, colors, folder, "points")
    path = folder / "points.br"
    code, log, warnings = export(args.blender, args.exporter, path.with_suffix(".blend"), path)
    assert not code and not warnings, warnings or log[-800:]
    assert path.stat().st_size < 1024 * 1024, "64 points should fit in a 1 MiB scene"
    pixels = render.file(path, 64, 64, 4, 2, args.seed)
    for i, rgb in enumerate(colors):
        pixel = pixels[(8*(i//8)+4)*64 + 8*(i%8)+4]
        assert max(abs(x-2*y) for x, y in zip(pixel, rgb)) < 1e-5, (i, pixel, rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer")
    parser.add_argument("--seed", type=int, default=5731)
    parser.add_argument("--blender", default=shutil.which(os.getenv("BLENDER", "blender")) or "none")
    parser.add_argument("--exporter", default=ROOT / "tools/export_blender.py")
    args = parser.parse_args()
    with Render(args.renderer) as render, tempfile.TemporaryDirectory() as temp:
        try:
            check(render, args, Path(temp))
        except Exception:
            dst = Path(os.getenv("ARTIFACTS") or "build/blackbox-failures") / "point-instances" / str(args.seed)
            shutil.copytree(temp, dst, dirs_exist_ok=True)
            replay = shlex.join(["python3", "tests/point_instances.py", args.renderer, "--seed", str(args.seed),
                                 "--blender", args.blender, "--exporter", str(args.exporter)])
            (dst / "replay.txt").write_text(replay + "\n")
            print(f"Saved {dst}. Replay with {replay}")
            raise
        print(f"point_instances seed {args.seed}: {render.calls} CLI checks passed")


if __name__ == "__main__":
    main()
