"""Public Cycles Pixel Jitter controls, including sample ranges and lens shift."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SEED = 9541
PANEL = """camera 0 0 16 0 0 15 0 1 0 53.13010235{}
world 0 0 0
mat panel 0 0 0 emission 1 1 1
tri panel -5.23 -2.11 0 2.18 -2.11 0 2.18 3.34 0
tri panel -5.23 -2.11 0 2.18 3.34 0 -5.23 3.34 0
"""
# Counts on the nine constant regions of the white rectangle's linear
# image, from bottom left to top right, measured in Blender 5.3 CPU.
FROZEN = {
    ("pixel_jitter", 8): [0, 7, 7, 1, 8, 7, 1, 1, 0],
    ("pixel_jitter guided", 1): [0, 0, 0, 1, 1, 0, 1, 1, 0],
    ("pixel_jitter guided", 8): [3, 7, 4, 4, 8, 4, 4, 4, 0],
    ("pixel_jitter guided", 32): [15, 23, 16, 24, 32, 20, 20, 24, 12],
    ("pixel_jitter guided", 64): [31, 43, 24, 48, 64, 40, 37, 49, 32],
}


def render(exe, scene, count, start=None, invalid=False):
    output = scene.with_suffix(".pfm")
    output.unlink(missing_ok=True)
    options = [] if start is None else ["--sample-range", str(start), "64"]
    p = subprocess.run([exe, *options, scene, output, "16", "16", str(count), "2", str(SEED)],
                       text=True, capture_output=True)
    if invalid:
        assert p.returncode > 0 and "line 1" in p.stderr and not output.exists(), p.stderr
        return
    assert not p.returncode, p.stderr
    with output.open("rb") as f:
        assert f.readline().strip() == b"PF" and f.readline().split() == [b"16", b"16"]
        assert float(f.readline()) == -1
        return struct.unpack("<768f", f.read())


def compare(actual, expected, label):
    for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert abs(got - want) < 1e-5, (label, SEED, i // 3 % 16, i // 48, got, want)


def cli(exe, folder):
    scene = folder / "panel.br"
    for (mode, spp), counts in FROZEN.items():
        scene.write_text(PANEL.format(" " + mode))
        def expected(x, y):
            if x < 3 or x > 10 or y < 6 or y > 11:
                return 0.
            row = 0 if y == 6 else 2 if y == 11 else 1
            col = 0 if x == 3 else 2 if x == 10 else 1
            return counts[row*3 + col] / spp
        reference = [expected(x, y) for y in range(16) for x in range(16) for _ in range(3)]
        compare(render(exe, scene, spp), reference, (mode, spp))
    scene.write_text(PANEL.format(" pixel_jitter guided"))
    reference = render(exe, scene, 64)
    a, b = render(exe, scene, 13, 0), render(exe, scene, 51, 13)
    compare([(x*13 + y*51)/64 for x, y in zip(a, b)], reference, "split")
    scene.write_text(PANEL.format(" shift .0625 -.0625 pixel_jitter guided"))
    shifted = [reference[((y-1)*16+x+1)*3+k] if y and x < 15 else 0.
               for y in range(16) for x in range(16) for k in range(3)]
    compare(render(exe, scene, 64), shifted, "shift")
    # A custom jitter puts every sample at one subpixel position: offset X Y moves the raster by -X, -Y,
    # so a whole-pixel jitter change of (-1, +1) samples one pixel over in each axis, as the shift above does.
    scene.write_text(PANEL.format(" pixel_jitter offset -.5 -.5"))
    centered = render(exe, scene, 4)
    scene.write_text(PANEL.format(" pixel_jitter offset -1.5 .5"))
    moved = [centered[((y-1)*16+x+1)*3+k] if y and x < 15 else 0.
             for y in range(16) for x in range(16) for k in range(3)]
    compare(render(exe, scene, 4), moved, "custom offset")
    for bad in (" guided", "pixel_jitter", " pixel_jitter extra", " pixel_jitter pixel_jitter",
                " pixel_jitter offset", " pixel_jitter offset 1", " pixel_jitter offset nan 0",
                " pixel_jitter offset 0 inf", " pixel_jitter offset 1001 0", " pixel_jitter offset 0 0 0",
                " pixel_jitter guided offset 0 0 extra"):
        scene.write_text(PANEL.format(bad))
        render(exe, scene, 1, invalid=True)


def create(folder):
    import bpy
    scene = bpy.context.scene
    scene.world = None
    for obj in list(scene.objects):
        if obj != scene.camera:
            bpy.data.objects.remove(obj, do_unlink=True)
    scene.camera.location = (0, 0, 16)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.lens = scene.camera.data.sensor_width = 36
    r = scene.render
    r.resolution_x = r.resolution_y = 16
    r.resolution_percentage = 100
    r.engine = "CYCLES"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    c = scene.cycles
    if not hasattr(c, "use_pixel_jitter"):
        print("Blender lacks Cycles Pixel Jitter, skipping live check")
        return
    c.use_adaptive_sampling = c.use_denoising = False
    c.seed = SEED
    c.pixel_filter_type = "BOX"
    c.use_pixel_jitter = c.use_deterministic_guiding = True
    c.guiding_training_samples = 16
    bpy.ops.mesh.primitive_plane_add(size=2, location=(-1.525, .615, 0))
    obj = bpy.context.object
    obj.scale = (3.705, 2.725, 1)
    mat = bpy.data.materials.new("panel")
    mat.use_nodes = True
    tree = mat.node_tree
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(emission.outputs[0], tree.nodes["Material Output"].inputs[0])
    obj.data.materials.append(mat)
    for name, guided, spp in (("plain", False, 8), ("guided", True, 64)):
        c.use_guiding, c.samples = guided, spp
        r.filepath = str(folder / (name + ".exr"))
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        rgb = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
        (folder / (name + ".rgb")).write_bytes(struct.pack("<768f", *rgb))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cli(args.exe, folder)
        if args.blender == "none":
            return
        cmd = [args.blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
        result = subprocess.run([*cmd, "-P", __file__, "--", tmp], check=True, text=True,
                                stdout=subprocess.PIPE)
        if "Blender lacks Cycles Pixel Jitter" in result.stdout:
            print("Skipping live comparison because this Blender lacks Cycles Pixel Jitter")
            return
        for name, spp in (("plain", 8), ("guided", 64)):
            path = folder / (name + ".br")
            p = subprocess.run([*cmd, path.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py",
                                "--", path], check=True, capture_output=True, text=True)
            suffix = " pixel_jitter guided" if name == "guided" else " pixel_jitter"
            assert any(line.startswith("camera ") and line.endswith(suffix)
                       for line in path.read_text().splitlines()), path.read_text()
            assert ("Pixel Jitter update timing" in p.stderr) == (name == "plain"), p.stderr
            ref = struct.unpack("<768f", path.with_suffix(".rgb").read_bytes())
            compare(render(args.exe, path, spp), ref, name)


if __name__ == "__main__":
    if "--" in sys.argv:
        create(Path(sys.argv[-1]))
    else:
        main()
