"""Compare smooth and flat shading against linear Cycles images.

Run from repo root with numpy, Blender and built backends:
python3 tests/smooth_normals.py build/br build/br-metal
"""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

ROOT = Path("build/normals").resolve()


def make_torus():
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = 1024
    s.cycles.seed = 123
    s.cycles.use_denoising = s.cycles.use_adaptive_sampling = False
    s.cycles.max_bounces = s.cycles.diffuse_bounces = 3
    s.cycles.pixel_filter_type = "BOX"
    s.render.resolution_x, s.render.resolution_y = 128, 96
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"
    bpy.ops.mesh.primitive_torus_add(major_segments=18, minor_segments=9, minor_radius=.34)
    obj = bpy.context.object
    obj.scale = (-1.2, .85, 1.4)
    mesh = obj.data
    for poly in mesh.polygons:
        poly.use_smooth = True
    # Split one ring across the tube so coincident corners have different normals.
    for edge in mesh.edges:
        edge.use_edge_sharp = all(i < 9 for i in edge.vertices)
    mat = bpy.data.materials.new("clay")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (.75, .42, .22, 1)
    nt.links.new(diffuse.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    mesh.materials.append(mat)
    bpy.ops.object.light_add(type="POINT", location=(3, -2, 4))
    lamp = bpy.context.object.data
    lamp.energy, lamp.shadow_soft_size = 450, 0
    bpy.ops.object.camera_add(location=(2, -4, 3))
    s.camera = bpy.context.object
    s.camera.rotation_euler = (-Vector(s.camera.location)).to_track_quat("-Z", "Y").to_euler()
    s.render.filepath = str(ROOT / "torus.exr")
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "torus.blend"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(s.render.filepath)
    rgb = np.array(image.pixels[:], dtype="<f4").reshape(96, 128, 4)[:, :, :3]
    np.save(ROOT / "torus.npy", rgb)


def compare(exes, blend, reference, mask=None):
    from fidelity_heldout import read_pfm, rel_l2

    scene = ROOT / (blend.stem + ".br")
    subprocess.run(["blender", "-b", blend, "--python-exit-code", "1", "-P",
                    "tools/export_blender.py", "--", scene], check=True)
    flat = scene.with_suffix(".flat.br")
    lines = scene.read_text().splitlines()
    corners = {}
    for line in lines:
        t = line.split()
        if t[:1] != ["tri"] or len(t) == 11:
            continue
        assert len(t) == 21 and t[11] == "n"
        for i in range(3):
            pos = tuple(t[2+3*i:5+3*i])
            normal = tuple(map(float, t[12+3*i:15+3*i]))
            assert abs(np.linalg.norm(normal) - 1) < 1e-5
            corners.setdefault(pos, set()).add(normal)
    assert corners
    if blend.stem == "torus":
        assert any(len(ns) > 1 for ns in corners.values())
    flat.write_text("".join(line.split(" n ")[0] + "\n" for line in lines))
    h, w, _ = reference.shape
    for exe in exes:
        errors = []
        for path in (flat, scene):
            out = ROOT / f"{path.stem}.{Path(exe).name}.pfm"
            subprocess.run([exe, path, out, str(w), str(h), "512", "4", "37"], check=True)
            errors.append(rel_l2(read_pfm(out), reference, mask))
        print(blend.stem, exe, "relative L2 flat %.6f smooth %.6f" % tuple(errors), flush=True)
        assert errors[1] < errors[0]
        if Path(exe).name == "br-metal" and blend.stem == "torus":
            # Exercise both Metal intersection paths on the same split normals.
            for mode in ("linear", "bvh"):
                subprocess.run([exe, scene, ROOT / f"{mode}.pfm", str(w), str(h), "32", "4", "37"],
                               env=dict(os.environ, BR_ACCEL=mode), check=True)
            assert (ROOT / "linear.pfm").read_bytes() == (ROOT / "bvh.pfm").read_bytes()


def run(exes):
    from fidelity_heldout import read_pfm

    ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["blender", "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__], check=True)
    compare(exes, ROOT / "torus.blend", np.load(ROOT / "torus.npy"))
    work = ROOT / "heldout"
    for step in ("build", "freeze", "refs"):
        subprocess.run([sys.executable, "tests/fidelity_heldout.py", step, "--work", work,
                        "--spp", "1024"], check=True)
    refs = work / "refs"
    ref = (read_pfm(refs / "foundry.refA.pfm") + read_pfm(refs / "foundry.refB.pfm")) / 2
    pipe = abs(read_pfm(refs / "foundry.refA.id.pfm")[:, :, 0] - 14) < .02
    assert pipe.sum() > 20
    compare(exes, work / "scenes/foundry.blend", ref, pipe)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        make_torus()
    else:
        run(sys.argv[1:] or ["build/br"])
