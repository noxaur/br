"""Compare packed Blender textures on split UVs against scene-linear Cycles."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path("build/textures").resolve()
W, H = 120, 96


def generate():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 256
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type="POINT", location=(1, -.5, 4))
    light = bpy.context.object.data
    light.energy, light.shadow_soft_size = 500, 0

    mesh = bpy.data.meshes.new("seam")
    mesh.from_pydata([(x, y, 0) for y in (-1, 1) for x in (-1, 0, 1)], [],
                     [(0, 1, 4, 3), (1, 2, 5, 4)])
    obj = bpy.data.objects.new("mirrored", mesh)
    scene.collection.objects.link(obj)
    obj.scale = (-1.4, .95, 1.2)
    obj.rotation_euler = (.35, .17, -.2)
    mesh.polygons[1].use_smooth = True
    layer = mesh.uv_layers.new(name="paint")
    for loop, uv in zip(layer.data, [(-.2, 0), (.9, .1), (.9, 1), (-.2, 1),
                                     (.35, 1.1), (1, 1), (1, 0), (.35, -.1)]):
        loop.uv = uv
    mesh.uv_layers.new(name="unused", do_init=False)
    layer.active_render = True

    path = ROOT / "source.png"
    source = bpy.data.images.new("pattern", width=3, height=2)
    source.pixels[:] = [.5, .2, .8, 1, .1, .7, .3, 1, .9, .4, .1, 1,
                        .3, .8, .5, 1, .6, .1, .4, 1, .2, .3, .9, 1]
    source.filepath_raw = str(path)
    source.file_format = "PNG"
    source.save()
    for i, space in enumerate(("sRGB", "Non-Color")):
        mat = bpy.data.materials.new(space)
        mesh.materials.append(mat)
        mesh.polygons[i].material_index = i
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(path), check_existing=False)
        tex.image.colorspace_settings.name = space
        tex.image.pack()
        if i:
            tex.interpolation = "Closest"
            uv = tree.nodes.new("ShaderNodeUVMap")
            uv.uv_map = "paint"
            tree.links.new(uv.outputs[0], tex.inputs["Vector"])
        tree.links.new(tex.outputs["Color"], diffuse.inputs["Color"])
        tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    path.unlink()
    scene.render.filepath = str(ROOT / "ref.exr")
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "seam.blend"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    np.save(ROOT / "ref.npy", np.array(image.pixels[:]).reshape(H, W, 4)[:, :, :3])


def compare(exes):
    from verify import read

    ROOT.mkdir(parents=True, exist_ok=True)
    scene = ROOT / "seam.br"
    subprocess.run(["blender", "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__], check=True)
    subprocess.run(["blender", "-b", ROOT / "seam.blend", "--python-exit-code", "1",
                    "-P", "tools/export_blender.py", "--", scene], check=True)
    lines = scene.read_text().splitlines()
    assert sum(line.startswith("tex ") for line in lines) == 2
    assert sum(" uv " in line for line in lines) == 4
    ref = np.load(ROOT / "ref.npy")
    for exe in exes:
        previous = None
        for mode in ("linear", "bvh") if Path(exe).name != "br" else ("auto",):
            out = ROOT / (Path(exe).name + ".pfm")
            env = dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode)
            subprocess.run([exe, scene, out, str(W), str(H), "256", "2", "37"], env=env, check=True)
            rgb = np.array(read(out, W, H)).reshape(H, W, 3)
            error = np.linalg.norm(rgb-ref) / np.linalg.norm(ref)
            print(exe, mode, "relative L2", error, flush=True)
            assert error < .02
            if previous is not None:
                assert np.array_equal(rgb, previous)
            previous = rgb


if __name__ == "__main__":
    if "bpy" in sys.modules:
        generate()
    else:
        compare(sys.argv[1:] or ["build/br"])
