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


MOTION = """
import bpy, json, sys
from pathlib import Path
spec = Path(sys.argv[-1])
distance = json.loads(spec.read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.render.resolution_x = s.render.resolution_y = 64
s.render.use_motion_blur, s.render.motion_blur_shutter = True, 1
s.cycles_curves.shape = 'RIBBONS'
bpy.ops.object.camera_add(location=(0, 0, 3))
s.camera = bpy.context.object
s.camera.data.type, s.camera.data.ortho_scale = "ORTHO", 2
for kind, y in (("points", -.5), ("curves", .5)):
    if kind == "points":
        data = bpy.data.pointclouds.new(kind)
        data.resize(1)
        data.points[0].co = (0, y, 0)
    else:
        data = bpy.data.hair_curves.new(kind)
        data.add_curves([2])
        for i,p in enumerate(data.points):
            p.position = (0, y + (i-.5)*.45, 0)
    radius = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
    for v in radius.data:
        v.value = .12
    ob = bpy.data.objects.new(kind, data)
    s.collection.objects.link(ob)
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    tree = mat.node_tree
    emit = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(emit.outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])
    data.materials.append(mat)
    group = bpy.data.node_groups.new(kind, "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        group.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
    pos = group.nodes.new("GeometryNodeSetPosition")
    group.links.new(group.nodes.new("NodeGroupInput").outputs[0], pos.inputs[0])
    group.links.new(pos.outputs[0], group.nodes.new("NodeGroupOutput").inputs[0])
    ob.modifiers.new("deform", "NODES").node_group = group
    for frame,x in ((1.5,-distance), (2,0), (2.5,distance)):
        pos.inputs["Offset"].default_value = (x,0,0)
        pos.inputs["Offset"].keyframe_insert("default_value", frame=frame)
s.frame_set(2)
bpy.ops.wm.save_as_mainfile(filepath=str(spec.with_suffix(".blend")))
for ob in s.objects:
    if ob.type in {"POINTCLOUD", "CURVES"}:
        ob.cycles.use_deform_motion = False
bpy.ops.wm.save_as_mainfile(filepath=str(spec.with_name("frozen.blend")))
"""

DENSE = """
import bpy, sys
from pathlib import Path
import numpy as np
spec = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.render.resolution_x = s.render.resolution_y = 16
bpy.ops.object.camera_add(location=(0, 0, 3))
s.camera = bpy.context.object
s.camera.data.type, s.camera.data.ortho_scale = "ORTHO", 2
data = bpy.data.pointclouds.new("large")
n = 838861
data.resize(n)
xyz = np.zeros((n, 3), dtype=np.float32)
xyz[:-1,0] = 2 + np.arange(n-1)*.01
data.attributes["position"].data.foreach_set("vector", xyz.ravel())
radius = data.attributes.get("radius") or data.attributes.new("radius", "FLOAT", "POINT")
radius.data.foreach_set("value", np.full(n, .25, dtype=np.float32))
s.collection.objects.link(bpy.data.objects.new("large", data))
mat = bpy.data.materials.new("white")
mat.use_nodes = True
tree = mat.node_tree
tree.links.new(tree.nodes.new("ShaderNodeEmission").outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])
data.materials.append(mat)
bpy.ops.wm.save_as_mainfile(filepath=str(spec.with_suffix(".blend")))
"""


def dense(render, args, folder):
    script = folder / "large.py"
    script.write_text(DENSE)
    blender_run(args.blender, script, None, folder, "large")
    path = folder / "large.br"
    code, log, warnings = export(args.blender, args.exporter, path.with_suffix(".blend"), path)
    assert not code and not warnings, warnings or log[-800:]
    with path.open() as stream:
        assert sum(row.startswith("sphere ") for row in stream) == 838861
    pixels = render.file(path, 16, 16, 8, 2, args.seed)
    assert pixels[8*16+8][0] == 1 and pixels[0][0] == 0
    path.unlink()
    path = folder / "large-hair.br"
    with path.open("w") as out:
        out.write("camera 0 0 2 0 0 0 0 1 0 53.13010235\northographic 2\nmat m 0 0 0 emission 1 1 1\n")
        for i in range(10000):
            x = 0 if i == 9999 else 2 + i*.01
            keys = " ".join(f"{x} {(j-40)/40} 0 .125" for j in range(81))
            out.write(f"strand m 4 81 {keys} round\n")
    pixels = render.file(path, 16, 16, 8, 2, args.seed)
    assert pixels[8*16+8][0] == 1 and pixels[0][0] == 0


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

    script.write_text(MOTION)
    distance = rng.uniform(.5, .7)
    blender_run(args.blender, script, distance, folder, "moving")
    for name in ("moving", "frozen"):
        path = folder / (name + ".br")
        code, log, warnings = export(args.blender, args.exporter, path.with_suffix(".blend"), path)
        assert not code and not warnings, warnings or log[-800:]
        pixels = render.file(path, 64, 64, 256, 2, args.seed)
        for y in (16, 48):
            row = [p[0] for p in pixels[y*64:(y+1)*64]]
            if name == "moving":
                for x in (24, 32, 40):
                    assert abs(row[x] - .12/distance) < .08, (name, x, y, row[x])
            else:
                assert row[24] == row[40] == 0 and row[32] == 1, (name, y, row)
    if args.dense:
        dense(render, args, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer")
    parser.add_argument("--dense", action="store_true", help="also exercise 838861 points and 800000 round spans")
    parser.add_argument("--seed", type=int, default=5731)
    parser.add_argument("--blender", default=shutil.which(os.getenv("BLENDER", "blender")) or "none")
    parser.add_argument("--exporter", default=ROOT / "tools/export_blender.py")
    args = parser.parse_args()
    with Render(args.renderer) as render, tempfile.TemporaryDirectory() as temp:
        try:
            check(render, args, Path(temp))
        except Exception:
            from saved_artifacts import failure_dir
            dst = failure_dir(Path(os.getenv("ARTIFACTS") or "build/blackbox-failures") / "point-instances", f"{args.seed}-")
            shutil.copytree(temp, dst, dirs_exist_ok=True)
            replay = shlex.join(["python3", "tests/point_instances.py", args.renderer, "--seed", str(args.seed),
                                 "--blender", args.blender, "--exporter", str(args.exporter)] + (["--dense"] if args.dense else []))
            (dst / "replay.txt").write_text(replay + "\n")
            print(f"Saved {dst}. Replay with {replay}")
            raise
        print(f"point_instances seed {args.seed}: {render.calls} CLI checks passed")


if __name__ == "__main__":
    main()
