"""Run python3 tests/area_lights.py build/br [build/br-metal build/br-cuda].

Compare linear energy and partial shadow transmission against paired Cycles
renders. Pass --reuse to run on another machine with a copy of build/area.
"""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path("build/area").resolve()
W, H = 80, 60
CASES = ("rectangle", "square", "ellipse", "disk")


def references():
    import bpy
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1024
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    bpy.ops.object.camera_add(location=(0, 0, 7))
    scene.camera = bpy.context.object
    bpy.ops.mesh.primitive_plane_add(size=12)
    mat = bpy.data.materials.new("diffuse")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs[0].default_value = (.65, .55, .8, 1)
    mat.node_tree.links.new(diffuse.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
    bpy.context.object.data.materials.append(mat)
    bpy.ops.mesh.primitive_cube_add(location=(-.6, 0, 1.15))
    blocker = bpy.context.object
    blocker.scale = (.28, .58, .1)
    blocker.data.materials.append(mat)
    bpy.ops.object.light_add(type="AREA", location=(-2.4, -.3, 3))
    lamp = bpy.context.object
    lamp.data.energy = 45
    lamp.data.color = (.9, .65, .35)
    lamp.data.exposure = .75
    for name in CASES:
        lamp.data.shape = name.upper()
        lamp.data.normalize = name in ("rectangle", "disk")
        if name in ("rectangle", "ellipse"):
            lamp.data.size, lamp.data.size_y = 1.7, .65
            lamp.rotation_euler = (.13, -.46, .32)
            lamp.scale = (-1.2, .8, 1)
        else:
            lamp.data.size = 1.25
            lamp.rotation_euler = (-.18, -.28, -.72)
            lamp.scale = (1.1, 1.4, 1)
        for blocked in (False, True):
            blocker.hide_render = not blocked
            stem = name if blocked else name + "-open"
            scene.render.filepath = str(ROOT / (stem + ".exr"))
            bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / (stem + ".blend")))
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(scene.render.filepath)
            rgb = np.array(image.pixels[:], dtype="<f4").reshape(H, W, 4)[:, :, :3]
            with (ROOT / (stem + ".pfm")).open("wb") as f:
                f.write(f"PF\n{W} {H}\n-1.0\n".encode())
                rgb.tofile(f)


def compare(exe, name):
    from verify import read, error

    def render(stem, mode):
        path = ROOT / (stem + ".out.pfm")
        subprocess.run([exe, ROOT / (stem + ".br"), path, str(W), str(H), "512", "1", "37"],
                       env=dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode), check=True)
        return read(path, W, H)

    clear = render(name + "-open", "linear")
    shadow = render(name, "linear")
    assert shadow == render(name, "bvh")
    ref = read(ROOT / (name + ".pfm"), W, H)
    open_ref = read(ROOT / (name + "-open.pfm"), W, H)
    energy = sum(clear) / sum(open_ref)
    # Only the receiver to the right of the blocker, away from its silhouette.
    partial = [i for i in range(0, len(ref), 3) if i // 3 % W >= W // 2
               and .1 < ref[i] / open_ref[i] < .9]
    assert len(partial) >= 40
    mae = sum(abs(shadow[i] / clear[i] - ref[i] / open_ref[i]) for i in partial) / len(partial)
    print(exe, name, "energy ratio", energy, "relative L2", error(shadow, ref),
          "penumbra pixels", len(partial), "transmission MAE", mae, flush=True)
    assert abs(energy - 1) < .01 and error(shadow, ref) < .025 and mae < .02


if __name__ == "__main__":
    if "bpy" in sys.modules:
        references()
    else:
        args = sys.argv[1:]
        if "--reuse" in args:
            args.remove("--reuse")
        else:
            ROOT.mkdir(parents=True, exist_ok=True)
            subprocess.run(["blender", "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__], check=True)
            for name in CASES:
                for stem in (name, name + "-open"):
                    subprocess.run(["blender", "-b", ROOT / (stem + ".blend"), "--python-exit-code",
                                    "1", "-P", "tools/export_blender.py", "--", ROOT / (stem + ".br")], check=True)
        for exe in args or ["build/br"]:
            for name in CASES:
                compare(exe, name)
