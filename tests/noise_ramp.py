"""Public CLI and live Cycles controls for Object Noise Fac, two-stop RGB ramps and Bump."""
import argparse
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

SIZE = 32
SEED = 6157
# The abrupt Constant ramp transition needs more samples than a linear blend.
STEP_SAMPLES = 2048
ROOT = Path(__file__).resolve().parents[1]


def blender_scene(dest):
    import bpy
    scene = bpy.context.scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    bpy.ops.object.camera_add(location=(0, 0, 3))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type='SUN', rotation=(0, .8, 0))
    lamp = bpy.context.object.data
    lamp.energy, lamp.angle = math.pi, 0
    bpy.ops.mesh.primitive_plane_add(size=4)
    obj = bpy.context.object
    obj.scale = (1.4, .86, 1.)
    obj.rotation_euler.z = .32
    for layer in list(obj.data.uv_layers):
        obj.data.uv_layers.remove(layer)
    mat = bpy.data.materials.new("Procedural")
    obj.data.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    nodes.clear()
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (.35, .35, .35, 1)
    link(diffuse.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.1
    noise.inputs["Detail"].default_value = 1.65
    noise.inputs["Roughness"].default_value = .74
    link(nodes.new("ShaderNodeTexCoord").outputs["Object"], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    link(noise.outputs["Fac"], ramp.inputs[0])
    for stop, pos, rgb in zip(ramp.color_ramp.elements, (.32, .68), ((.05, .8, .3), (.92, .1, .5))):
        stop.position, stop.color = pos, (*rgb, 1)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .65
    bump.inputs["Distance"].default_value = .16
    link(noise.outputs["Fac"], bump.inputs["Height"])
    scene.world = None
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = SIZE
    r.resolution_percentage = 100
    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_depth = '32'
    c = scene.cycles
    c.samples, c.max_bounces, c.seed = 256, 1, SEED
    c.use_denoising = c.use_adaptive_sampling = False
    c.pixel_filter_type = 'BOX'
    for name in ("ramp", "both", "bump", "constant", "unsupported"):
        if name in ("ramp", "constant"):
            link(ramp.outputs["Color"], diffuse.inputs["Color"])
        if name == "both":
            link(bump.outputs[0], diffuse.inputs["Normal"])
        if name == "bump":
            tree.links.remove(diffuse.inputs["Color"].links[0])
        if name == "constant":
            # Align the step with a Cycles table boundary.
            ramp.color_ramp.elements[1].position = .6875
            c.samples = STEP_SAMPLES
            ramp.color_ramp.interpolation = 'CONSTANT'
        if name == "unsupported":
            ramp.color_ramp.interpolation = 'B_SPLINE'
        bpy.ops.wm.save_as_mainfile(filepath=str(dest / (name + ".blend")))
        if name != "unsupported":
            r.filepath = str(dest / (name + ".exr"))
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(r.filepath)
            values = [v for i, v in enumerate(img.pixels[:]) if i % 4 != 3]
            (dest / (name + ".rgb")).write_bytes(struct.pack(f"<{len(values)}f", *values))


def run(br, path, invalid=False, samples=256):
    out = path.with_suffix(".pfm")
    out.unlink(missing_ok=True)
    p = subprocess.run([br, path, out, str(SIZE), str(SIZE), str(samples), "2", str(SEED)],
                       capture_output=True, text=True)
    if invalid:
        assert p.returncode > 0 and "line " in p.stderr and not out.exists(), (path.read_text(), p.stderr)
        return
    assert not p.returncode, p.stderr
    with out.open("rb") as stream:
        assert stream.readline().strip() == b"PF"
        assert stream.readline().split() == [str(SIZE).encode()]*2 and float(stream.readline()) == -1
        pixels = struct.unpack(f"<{SIZE*SIZE*3}f", stream.read())
    assert all(math.isfinite(v) for v in pixels)
    return pixels


def cli(br, folder):
    path = folder / "test.br"
    base = """camera 0 0 2 0 0 0 0 1 0 45
world 0 0 0
sun 0 0 1 0 3.14159265 3.14159265 3.14159265
mat a 0 0 0
tri a -4 -4 0 4 -4 0 0 4 0 """
    suffix = "noise_ramp 1.5 .7 .25 .1 .4 .9 .75 .5 .2 .7" + " 0 0 0"*3
    # At a lattice point all octaves give Fac=.5 and the ramp gives its exact midpoint.
    path.write_text(base + suffix + "\n")
    pixels = run(br, path)
    assert max(abs(v - (.3, .3, .8)[i % 3]) for i, v in enumerate(pixels)) < 2e-5
    # Fractional detail interpolates normalized fBM results, including on GPU jobs without Blender.
    # Use one unclipped ramp and the same sample seed for all three renders.
    samples = []
    for detail in (1, 1.5, 2):
        path.write_text(base + f"noise_ramp {detail} .8 0 0 0 0 1 1 1 1 -4 -4 .3 4 -4 .3 0 4 .3\n")
        samples.append(run(br, path))
    lo, mid, hi = samples
    assert max(abs(x-y) for x, y in zip(lo, hi)) > .02
    assert max(abs((x+y)*.5-z) for x, y, z in zip(lo, hi, mid)) < 2e-5
    # A Bump with a constant base color must respond to detail between consecutive integers too.
    bumped = []
    for detail in (1, 1.5, 2):
        path.write_text(base + suffix + f" bump .7 .3 .1 {detail} .8 -4 -4 .3 4 -4 .3 0 4 .3 1 0 0 0 1 0 0 0 1\n")
        bumped.append(run(br, path))
    assert all(max(abs(x-y) for x, y in zip(bumped[1], other)) > .003 for other in (bumped[0], bumped[2]))
    for bad in (suffix.replace("1.5", "8.1"), suffix.replace(".25", ".75"), suffix.replace(".4", "nan"),
                suffix[:-2], suffix + " " + suffix, suffix + " bump 1 .5 .1 8.2 .5" + " 0"*18):
        path.write_text(base + bad + "\n")
        run(br, path, invalid=True)


def live(blender, br, folder):
    cmd = [blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    subprocess.run([*cmd, "-P", __file__, "--", folder], check=True, stdout=subprocess.DEVNULL)
    for name in ("ramp", "both", "bump", "constant", "unsupported"):
        scene = folder / (name + ".br")
        p = subprocess.run([*cmd, folder / (name + ".blend"), "-P", ROOT / "tools/export_blender.py",
                            "--", scene], check=True, capture_output=True, text=True)
        tris = [line for line in scene.read_text().splitlines() if line.startswith("tri ")]
        assert len(tris) == 2 and all((" noise_ramp " in t) == (name in ("ramp", "both"))
                                      and (" bump " in t) == (name != "ramp") for t in tris), (tris, p.stderr)
        if name == "unsupported":
            assert "unsupported base color ramp" in p.stderr and "using default value" in p.stderr
            assert "Color Ramp RGB B_SPLINE" in p.stderr and "bind " not in scene.read_text()
            assert run(br, scene) == bump_pixels
            continue
        assert "warning: material Procedural" not in p.stderr, p.stderr
        pixels = run(br, scene, samples=STEP_SAMPLES if name == "constant" else 256)
        if name == "bump":
            bump_pixels = pixels
        if name == "constant":
            assert " base_color " in scene.read_text() and " noise " in scene.read_text()
        ref = struct.unpack(f"<{len(pixels)}f", scene.with_suffix(".rgb").read_bytes())
        rmse = math.sqrt(sum((a-b)**2 for a, b in zip(pixels, ref))/len(ref))
        print(f"{name} Cycles RMSE {rmse:.6g}", flush=True)
        assert rmse < .0015, (name, rmse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("br")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as dest:
        cli(args.br, Path(dest))
        if args.blender != "none" and shutil.which(args.blender):
            live(args.blender, args.br, Path(dest))
        else:
            print("Skipping live Noise Ramp controls, Blender unavailable or disabled")


if __name__ == "__main__":
    if "--" in sys.argv:
        blender_scene(Path(sys.argv[-1]))
    else:
        main()
