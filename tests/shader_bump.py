"""Check typed height graphs against signed analytic slopes and live Cycles normal layers."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("Wavelet", "Layered", "Tangent", "Mixed", "Object", "Nested", "Curvature")
WIDTH, HEIGHT, SAMPLES = len(NAMES)*8, 16, 256


def controls(args, folder, render):
    # Analytic oracle. With unit strength the surface normal of an affine
    # height ax+by is normalize((-a*d,-b*d,1)), independent of filter width.
    head = """camera 0 0 2 0 0 0 0 1 0 53.13010235
sun 0 0 1 0 3.14159265 3.14159265 3.14159265
mat m 1 1 1
node m n normal
node m p position
node m x x p
node m y y p
node m one value 1
node m half value .5
node m bias color .5 .5 .5
"""
    plane = "tri m -4 -4 0 4 -4 0 4 4 0\ntri m -4 -4 0 4 4 0 -4 4 0\n"
    rng = random.Random(args.seed)
    worst = 0
    for i in range(8):
        a, b = [rng.randrange(-8, 9)/8 for _ in range(2)]
        d = (-1)**i * rng.randrange(1, 12)/8
        program = head + f"""node m a value {a}
node m b value {b}
node m d value {d}
node m width value {rng.randrange(1, 8)/16}
node m ax mul a x
node m by mul b y
node m h add ax by
node m bumpn bump h one d width n
"""
        scale = 1 / math.sqrt(1 + d*d*(a*a+b*b))
        if i % 3 == 0:
            program += "bind m normal bumpn\n"
            want = (scale,)*3
        elif i % 3 == 1:
            program += "node m white color 1 1 1\nnode m leaf closure_diffuse white bumpn\nbind m surface leaf\n"
            want = (scale,)*3
        else:
            program += ("node m rgb mul half bumpn\nnode m enc add bias rgb\n"
                        "node m light closure_emission enc one\nbind m surface light\n")
            want = tuple(.5 + .5*scale*v for v in (-a*d, -b*d, 1))
        path = folder / f"slope-{i}.br"
        path.write_text(program + plane)
        pixels = render.file(path, 6, 6, 2, 1, args.seed)
        error = max(abs(c-w) for pixel in pixels for c, w in zip(pixel, want, strict=True))
        assert error < .0001, (path, error, pixels[0], want)
        worst = max(worst, error)
    # For h=x², the first normal's x/z ratio is -2x plus a constant
    # finite-difference offset. The second bump sees slope -2 exactly.
    program = head + """node m h mul x x
node m inner bump h one one half n
node m nx x inner
node m nz z inner
node m slope div nx nz
node m outer bump slope one half one n
node m rgb mul half outer
node m enc add bias rgb
node m light closure_emission enc one
bind m surface light
"""
    path = folder / "curvature.br"
    path.write_text(program + plane)
    pixels = render.file(path, 6, 6, 4, 1, args.seed)
    want = (.5+.5/math.sqrt(2), .5, .5+.5/math.sqrt(2))
    assert max(abs(c-w) for pixel in pixels for c,w in zip(pixel,want)) < .0001, pixels[0]
    # The UV layer spans eight world units. This height has derivative four
    # in U, therefore one half in world X. Use a non-unit transformed tangent
    # in a second closure so treating the frame as orthonormal also fails.
    uv = ("tri m -4 -4 0 4 -4 0 4 4 0 graph_uv 0 0 1 0 1 1\n"
          "tri m -4 -4 0 4 4 0 -4 4 0 graph_uv 0 0 1 1 0 1\n")
    program = head + """node m uv uv
node m u x uv
node m four value 4
node m h mul u four
node m relief bump h one one half n
node m t color 2 0 0
node m b color 0 1 0
node m rgb color .75 .5 1
node m mapped tangent_normal rgb one t b n
node m red color 1 0 0
node m blue color 0 0 1
node m a closure_diffuse red relief
node m c closure_diffuse blue mapped
node m mix closure_mix half a c
bind m surface mix
"""
    path = folder / "mixed.br"
    path.write_text(program + uv)
    pixels = render.file(path, 6, 6, 256, 1, args.seed)
    mean = tuple(sum(c)/len(c) for c in zip(*pixels))
    want = (1/math.sqrt(5), 0, .5/math.sqrt(2))
    assert max(abs(x-y) for x, y in zip(mean, want, strict=True)) < .006, (mean, want)
    # Equivalent attribute and UV coordinates must induce the same world-space
    # slope, including on the other side of the triangle diagonal.
    attrib = ("tri m -4 -4 0 4 -4 0 4 4 0 graph_attr 0 0 0 1 1 0 0 1 1 1 0 1\n"
              "tri m -4 -4 0 4 4 0 -4 4 0 graph_attr 0 0 0 1 1 1 0 1 0 1 0 1\n")
    path = folder / "attributes.br"
    path.write_text(program.replace("node m uv uv", "node m uv attribute 0") + attrib)
    other = render.file(path, 6, 6, 256, 1, args.seed)
    assert max(abs(x-y) for a, b in zip(other, pixels) for x, y in zip(a, b)) < .0001
    for i, invalid in enumerate(("node m b bump p one one half n", "node m b bump x one one half one",
                                 "node m b tangent_normal half one n n n", "node m b closure_diffuse n x",
                                 "bind m normal x", "bind m normal n\nbind m normal n")):
        scene = head + invalid + "\n" + plane
        (folder / f"invalid-{i}.br").write_text(scene)
        error = render.reject(scene, 1, 1, 1, 1, args.seed)
        assert "shader m:" in error, error
    print(f"shader bump seed={args.seed}, analytic max error {worst:.7g}", flush=True)


def create(folder, seed):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = WIDTH, HEIGHT, 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.samples, scene.cycles.seed = SAMPLES, seed
    scene.cycles.pixel_filter_type = "BOX"
    bpy.ops.object.camera_add(location=(0, 0, 2))
    scene.camera = bpy.context.object
    scene.camera.data.lens = scene.camera.data.sensor_width
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 3), rotation=(.15, .55, 0))
    sun = bpy.context.object.data
    sun.energy, sun.angle = math.pi, 0

    def op(kind, source, value=None):
        m = new("ShaderNodeMath")
        m.operation = kind
        link(source, m.inputs[0])
        if value is not None:
            m.inputs[1].default_value = value
        return m.outputs[0]

    def bump(height, distance, base=None, invert=False):
        node = new("ShaderNodeBump")
        node.invert = invert
        link(height, node.inputs["Height"])
        node.inputs["Distance"].default_value = distance
        link(op("ADD", op("MULTIPLY", y, .15), .8), node.inputs["Strength"])
        node.inputs["Filter Width"].default_value = .21 if invert else .14
        if base is not None:
            link(base, node.inputs["Normal"])
        return node.outputs[0]

    def diffuse(normal, color):
        node = new("ShaderNodeBsdfDiffuse")
        node.inputs["Color"].default_value = (*color, 1)
        link(normal, node.inputs["Normal"])
        return node.outputs[0]

    for i, name in enumerate(NAMES):
        bpy.ops.mesh.primitive_plane_add(location=((2*i+1)/len(NAMES)-1, 0, 0))
        bpy.context.object.scale.x = 1/len(NAMES)
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new
        pos = new("ShaderNodeNewGeometry").outputs["Position"]
        sep = new("ShaderNodeSeparateXYZ")
        link(pos, sep.inputs[0])
        x, y = sep.outputs[:2]
        h = op("SINE", op("MULTIPLY", x, 10))
        if name == "Wavelet":
            normal = bump(h, .07)
        elif name == "Curvature":
            # Height is the inner normal's x component, so the outer
            # shading normal depends on the second derivative of x².
            inner = bump(op("POWER", x, 2), .35)
            slope = new("ShaderNodeSeparateXYZ")
            link(inner, slope.inputs[0])
            normal = bump(slope.outputs[0], .4)
        elif name == "Layered":
            noise = new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 1.9
            noise.inputs["Detail"].default_value = 1.25
            noise.inputs["Distortion"].default_value = .13
            link(pos, noise.inputs["Vector"])
            normal = bump(op("MULTIPLY", noise.outputs["Fac"], 1.75), .11, bump(h, .04), True)
        elif name in {"Tangent", "Object"}:
            node = new("ShaderNodeNormalMap")
            node.space = name.upper()
            node.inputs["Color"].default_value = (.62, .38, .96, 1)
            link(op("ADD", y, .8), node.inputs["Strength"])
            normal = node.outputs[0]
            if name == "Tangent":
                uv = new("ShaderNodeSeparateXYZ")
                link(new("ShaderNodeTexCoord").outputs["UV"], uv.inputs[0])
                normal = bump(op("COSINE", op("MULTIPLY", uv.outputs[0], 5)), .04, normal)
        if name == "Nested":
            # A common coordinate field drives both lobes. The two Bumps
            # must re-evaluate the linked textures at their own offsets.
            noise = new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 1.25
            noise.inputs["Detail"].default_value = 1.5
            link(pos, noise.inputs["Vector"])
            wave = new("ShaderNodeTexWave")
            wave.inputs["Scale"].default_value = .9
            link(noise.outputs["Color"], wave.inputs["Vector"])
            mix = new("ShaderNodeMixShader")
            link(noise.outputs["Fac"], mix.inputs[0])
            link(diffuse(bump(wave.outputs["Fac"], .035), (.85, .4, .25)), mix.inputs[1])
            link(diffuse(bump(noise.outputs["Color"], .2, invert=True), (.15, .55, .8)), mix.inputs[2])
            result = mix.outputs[0]
        elif name == "Mixed":
            mix = new("ShaderNodeMixShader")
            mix.inputs[0].default_value = .375
            link(diffuse(bump(x, .6), (.8, .15, .1)), mix.inputs[1])
            link(diffuse(bump(x, .65, invert=True), (.1, .25, .9)), mix.inputs[2])
            result = mix.outputs[0]
        else:
            result = diffuse(normal, (.9, .5, .25))
        link(result, new("ShaderNodeOutputMaterial").inputs["Surface"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "atlas.blend"))
    r.filepath = str(folder / "atlas.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
    (folder / "cycles.json").write_text(json.dumps([pixels[i:i+3] for i in range(0, len(pixels), 4)]))


def live(args, folder, render):
    from portal_mirror import export
    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    (folder / "cycles.log").write_text(proc.stdout + proc.stderr)
    assert not proc.returncode, proc.stdout[-1000:] + proc.stderr[-1000:]
    path = folder / "atlas.br"
    code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py", folder / "atlas.blend", path)
    (folder / "export.log").write_text(log)
    assert not code and not warnings, warnings or log[-1000:]
    got = render.file(path, WIDTH, HEIGHT, SAMPLES, 2, args.seed)
    (folder / "render.json").write_text(json.dumps(got))
    ref = json.loads((folder / "cycles.json").read_text())
    for i, name in enumerate(NAMES):
        diffs = [abs(x-y) for j, (a, b) in enumerate(zip(got, ref, strict=True))
                 if 1 <= j % WIDTH - 8*i <= 6 for x, y in zip(a, b, strict=True)]
        mae, worst = sum(diffs)/len(diffs), max(diffs)
        print(f"{name} Cycles MAE {mae:.6f}, max {worst:.6f}", flush=True)
        assert mae < .002 and worst < .015, (name, mae, worst)


def main():
    from cycles_parity import Render
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--seed", type=int, default=32017)
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = parser.parse_args()
    with Render(args.exe) as render, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            controls(args, folder, render)
            if args.blender != "none":
                live(args, folder, render)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"shader-bump-{args.seed}-")
            replay = shlex.join([sys.executable, *sys.argv])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"shader_bump: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
