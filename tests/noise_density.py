"""CLI radial attenuation, sun scatter and a live Cycles comparison for procedural fog."""
import argparse
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

SIZE = 16
SEED = 4853
ROOT = Path(__file__).resolve().parents[1]


def blender_scene(dest):
    import bpy
    scene = bpy.context.scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    bpy.ops.object.camera_add(location=(0, 0, 4))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 76
    bpy.ops.object.light_add(type='SUN', rotation=(0, .8, 0))
    lamp = bpy.context.object.data
    lamp.energy, lamp.angle = 4 * math.pi, 0
    bpy.ops.mesh.primitive_cube_add(size=2)
    obj = bpy.context.object
    obj.scale = (1.2, .9, .85)
    mat = bpy.data.materials.new("Fog")
    obj.data.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    nodes.clear()
    scatter = nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Color"].default_value = (.45, .7, 1, 1)
    scatter.inputs["Anisotropy"].default_value = .2
    link(scatter.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
    uvw = nodes.new("ShaderNodeTexCoord").outputs["Generated"]

    def vector(op, value):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = op
        link(uvw, node.inputs[0])
        node.inputs[1].default_value = value
        return node.outputs["Value" if op == "DISTANCE" else "Vector"]

    def remap(src, values):
        node = nodes.new("ShaderNodeMapRange")
        node.clamp = True
        link(src, node.inputs["Value"])
        for socket, value in zip(node.inputs[1:5], values):
            socket.default_value = value
        return node.outputs[0]

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.7
    noise.inputs["Detail"].default_value = 2.5
    noise.inputs["Roughness"].default_value = .56
    noise.inputs["Distortion"].default_value = .35
    link(vector("MULTIPLY", (2.3, 1.5, .8)), noise.inputs["Vector"])
    product = nodes.new("ShaderNodeMath")
    product.operation = "MULTIPLY"
    link(remap(vector("DISTANCE", (.42, .6, .52)), (.1, .47, 1, 0)), product.inputs[0])
    link(remap(noise.outputs["Fac"], (.36, .66, 0, .38)), product.inputs[1])
    link(product.outputs[0], scatter.inputs["Density"])
    scene.world = None
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = SIZE
    r.resolution_percentage = 100
    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_depth = '32'
    c = scene.cycles
    c.samples, c.max_bounces, c.volume_bounces, c.seed = 2048, 2, 0, SEED
    c.use_denoising = c.use_adaptive_sampling = False
    c.pixel_filter_type = 'BOX'
    bpy.ops.wm.save_as_mainfile(filepath=str(dest / "fog.blend"))
    r.filepath = str(dest / "fog.exr")
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(r.filepath)
    values = [v for i, v in enumerate(img.pixels[:]) if i % 4 != 3]
    (dest / "fog.rgb").write_bytes(struct.pack(f"<{len(values)}f", *values))
    for scale in (16, 64):
        noise.inputs["Scale"].default_value = scale
        bpy.ops.wm.save_as_mainfile(filepath=str(dest / f"fog{scale}.blend"))
        r.filepath = str(dest / f"fog{scale}.exr")
        bpy.ops.render.render(write_still=True)
        pixels = bpy.data.images.load(r.filepath).pixels[:]
        rgb = [v for i, v in enumerate(pixels) if i % 4 != 3]
        (dest / f"fog{scale}.rgb").write_bytes(struct.pack(f"<{len(rgb)}f", *rgb))
    noise.inputs["Scale"].default_value = 1.7
    product.operation = "ADD"
    bpy.ops.wm.save_as_mainfile(filepath=str(dest / "add.blend"))
    link(nodes.new("ShaderNodeLightPath").outputs["Ray Depth"], scatter.inputs["Density"])
    bpy.ops.wm.save_as_mainfile(filepath=str(dest / "unsupported.blend"))


def render(br, path, size, samples, invalid=False):
    out = path.with_suffix(".pfm")
    out.unlink(missing_ok=True)
    p = subprocess.run([br, path, out, str(size), str(size), str(samples), "2", str(SEED)],
                       capture_output=True, text=True)
    if invalid:
        assert p.returncode > 0 and "line " in p.stderr and not out.exists(), (path.read_text(), p.stderr)
        return
    assert not p.returncode, p.stderr
    with out.open("rb") as stream:
        assert stream.readline().strip() == b"PF"
        assert stream.readline().split() == [str(size).encode()]*2 and float(stream.readline()) == -1
        pixels = struct.unpack(f"<{size*size*3}f", stream.read())
    assert all(math.isfinite(v) for v in pixels)
    return pixels


def cli(br, folder):
    path = folder / "radial.br"
    # Narrow axial beam. Fac=.5 at the origin, and the radial tent
    # integrates to one along the diameter. Optical depth is sigma/2.
    base = """camera 0 0 3 0 0 0 0 1 0 0.01
medium -1 -1 -1 1 1 1 .2 .5 1 0 0 0 0 0 noise_density """
    field = "0 0 0 2 .5 0 0 1 0 1 .5 .5 .5 0 .5 1 0"
    trans = [math.exp(-s / 2) for s in (.2, .5, 1)]
    path.write_text(base + field + "\nworld 1 1 1 novolume\n")
    assert max(abs(a-b) for a, b in zip(render(br, path, 1, 4), trans)) < .0003
    # Coaxial light on the camera side: both paths to x see the same extinction.
    # Integrate exp(-2*tau) d(tau), with unit irradiance times isotropic phase.
    path.write_text(base + field + "\nworld 0 0 0\nsun 0 0 1 0 12.56637 12.56637 12.56637\n")
    got = render(br, path, 1, 4096)
    assert max(abs(a-(1-b*b)/2) for a, b in zip(got, trans)) < .0005, got
    # Blender 5.3 linear means of 4x4 blocks from the live scene below,
    # starting at bottom left. Also exercise an asymmetric fog field on workers.
    path.write_text("""camera 0 0 4 0 0 3 0 1 0 26.6490619
world 0 0 0
sun .717356086 0 .696706712 0 12.566371 12.566371 12.566371 nocamera
medium -1.2 -.9 -.85 1.2 .9 .85 .171 .266 .38 0 0 0 .2 0 noise_density 3.91 2.55 1.36 2.5 .56 .35 .36 .66 0 1 .42 .6 .52 .1 .47 1 0
""")
    pixels = render(br, path, SIZE, 256)
    means = [sum(pixels[(y*SIZE+x)*3+k] for y in range(i, i+4) for x in range(j, j+4)
                 for k in range(3))/48 for i in range(0, SIZE, 4) for j in range(0, SIZE, 4)]
    expected = [.0002821, .0032288, .0021603, .000003, .0279541, .0267864, .0284641, .0044614,
                .0476828, .039031, .0380004, .0030065, .0158624, .0182517, .015719, .0005747]
    assert max(abs(a-b) for a, b in zip(means, expected)) < .001, means
    for bad in (field[:-2], field.replace("2 .5", "9 .5"), field.replace(".5", "nan"),
                field.replace("0 1 0 1", "0 0 0 1"), field + " extra"):
        path.write_text(base + bad + "\n")
        render(br, path, 1, 1, invalid=True)


def live(blender, br, folder):
    cmd = [blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    subprocess.run([*cmd, "-P", __file__, "--", folder], check=True, stdout=subprocess.DEVNULL)
    for name in ("unsupported", "add", "fog", "fog16", "fog64"):
        scene = folder / (name + ".br")
        p = subprocess.run([*cmd, folder / (name + ".blend"), "-P", ROOT / "tools/export_blender.py",
                            "--", scene], check=True, capture_output=True, text=True)
        media = [line for line in scene.read_text().splitlines() if line.startswith("medium ")]
        if name == "unsupported":
            assert not media and "unsupported volume light path Ray Depth" in p.stderr, p.stderr
            continue
        if name == "add":
            assert len(media) == 1 and " field " in media[0] and "warning:" not in p.stderr, p.stderr
            assert max(render(br, scene, SIZE, 64)) > .02
            continue
        assert len(media) == 1 and " noise_density " in media[0], (media, p.stderr)
        pixels = render(br, scene, SIZE, 1024)
        ref = struct.unpack(f"<{len(pixels)}f", scene.with_suffix(".rgb").read_bytes())
        rms = math.sqrt(sum(a*a for a in ref)/len(ref))
        rmse = math.sqrt(sum((a-b)**2 for a, b in zip(pixels, ref))/len(ref))
        if name != "fog":
            bias = sum(x-y for x,y in zip(pixels, ref))/len(ref)
            print(f"{name} seed {SEED} RMS {rms:.6g} RMSE {rmse:.6g} relative {rmse/rms:.3%} bias {bias:.6g}")
        else:
            print(f"fog seed {SEED} Cycles RMS {rms:.6g}, RMSE {rmse:.6g}", flush=True)
        assert rms > .02 and rmse < .05*rms, (rms, rmse)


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
            print("Skipping live procedural volume controls, Blender unavailable or disabled")


if __name__ == "__main__":
    if "--" in sys.argv:
        blender_scene(Path(sys.argv[-1]))
    else:
        main()
