"""Seeded procedural and integer shader graphs against Blender 5.3 linear tiles."""
import argparse
import os
from pathlib import Path
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SEED = 32941
SIZE = 8


INTEGER_OPS = ("add", "subtract", "multiply", "multiply_add", "divide", "divide_floor",
               "divide_ceil", "divide_round", "modulo", "floored_modulo", "power", "minimum",
               "maximum", "absolute", "negate", "sign", "gcd", "lcm")


def create(folder, seed):
    extra = folder.name == "extended"
    import bpy

    rng = random.Random(seed)
    scene = bpy.context.scene
    scene.world = None
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    scene.camera.location = (0, 0, 2)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.lens = scene.camera.data.sensor_width = 36
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = SIZE
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.seed, scene.cycles.samples = seed, 4

    for i in range(SIZE**2):
        row, col = divmod(i, SIZE)
        bpy.ops.mesh.primitive_plane_add(size=.25, location=(col/4-.875, row/4-.875, 0))
        mat = bpy.data.materials.new(f"Proc{i:02}")
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new
        if folder.name == "integer":
            # Connect directly to Surface to test signed implicit emission.
            op = new("FunctionNodeIntegerMath")
            op.operation = INTEGER_OPS[i % len(INTEGER_OPS)].upper()
            a, b = ((-7.75, 2), (7.75, -2), (-3.25, 0), (3.5, 3))[i // len(INTEGER_OPS)]
            source = new("ShaderNodeValue")
            source.outputs[0].default_value = a
            link(source.outputs[0], op.inputs[0])
            op.inputs[1].default_value = b
            op.inputs[2].default_value = -5
            link(op.outputs[0], new("ShaderNodeOutputMaterial").inputs["Surface"])
            continue
        emission = new("ShaderNodeEmission")
        link(emission.outputs[0], new("ShaderNodeOutputMaterial").inputs["Surface"])
        src = new("ShaderNodeCombineXYZ")
        for s in src.inputs:
            s.default_value = rng.randrange(-12, 19)/16
        vector = src.outputs[0]

        if not extra and row < 2:
            tex = new("ShaderNodeTexNoise")
            tex.noise_type = ("FBM", "MULTIFRACTAL", "RIDGED_MULTIFRACTAL", "HYBRID_MULTIFRACTAL",
                              "HETERO_TERRAIN", "FBM", "FBM", "FBM")[col]
            tex.normalize = col != 5
            if col >= 5:
                tex.noise_dimensions = ("2D", "1D", "4D")[col - 5]
                tex.inputs[1].default_value = .3125
            tex.inputs["Detail"].default_value = 2.375
            tex.inputs["Roughness"].default_value = .625
            tex.inputs[6].default_value = .75
            tex.inputs[7].default_value = 1.25
            tex.inputs["Distortion"].default_value = .3125
            lac = new("ShaderNodeValue")
            lac.outputs[0].default_value = 1.75
            link(lac.outputs[0], tex.inputs["Lacunarity"])
            output = tex.outputs["Color" if row == 0 else "Fac"]
        elif not extra and row == 2:
            tex = new("ShaderNodeTexWave")
            tex.wave_type = "BANDS" if col < 4 else "RINGS"
            tex.bands_direction = ("X", "Y", "Z", "DIAGONAL")[col % 4]
            tex.rings_direction = ("X", "Y", "Z", "SPHERICAL")[col % 4]
            tex.wave_profile = ("SIN", "SAW", "TRI")[col % 3]
            tex.inputs["Distortion"].default_value = .75
            tex.inputs["Detail"].default_value = 1.5
            tex.inputs["Detail Scale"].default_value = .875
            tex.inputs["Detail Roughness"].default_value = .625
            tex.inputs["Phase Offset"].default_value = .25
            output = tex.outputs[col % 2]
        elif not extra and row == 3:
            tex = new("ShaderNodeTexGabor")
            tex.gabor_type = "3D" if col % 2 else "2D"
            tex.inputs["Frequency"].default_value = 1.25
            tex.inputs["Anisotropy"].default_value = .375
            tex.inputs[4].default_value = .25
            tex.inputs[5].default_value = (.5, .25, .75)
            channels = new("ShaderNodeCombineXYZ")
            for channel, target in zip(tex.outputs, channels.inputs):
                link(channel, target)
            output = channels.outputs[0]
        else:
            tex = new("ShaderNodeTexVoronoi")
            tex.voronoi_dimensions = (("1D", "4D") if extra else ("2D", "3D"))[row % 2]
            tex.feature = ("F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE", "N_SPHERE_RADIUS",
                           "F1", "F2", "SMOOTH_F1")[col]
            metric = col + (row // 2 if extra else 0)
            tex.distance = ("EUCLIDEAN", "MANHATTAN", "CHEBYCHEV", "MINKOWSKI")[metric % 4]
            tex.normalize = col in (1, 3, 5, 7)
            tex.inputs[6].default_value = .625
            tex.inputs[3].default_value = 1.5 if col != 0 else 0
            tex.inputs[4].default_value = .625
            tex.inputs[5].default_value = 1.75
            tex.inputs[7].default_value = 1.75
            tex.inputs["Randomness"].default_value = .875
            if extra:
                w = new("ShaderNodeValue")
                w.outputs[0].default_value = rng.randrange(-31, 32) / 16
                link(w.outputs[0], tex.inputs["W"])
                channel = ("Distance", "Color", "W", "Position" if row % 2 else "Distance")[row//2]
                output = tex.outputs["Radius" if col == 4 else "Distance" if col == 3 else channel]
            elif col == 4:
                output = tex.outputs["Radius"]
            elif row < 6 or col == 3:
                output = tex.outputs["Distance"]
            else:
                output = tex.outputs["Position" if col in (1, 5) else "Color"]
        tex.inputs["Scale"].default_value = 2.25
        if not extra and col == 7 and row in (1, 3):
            # Exercise a nonconstant connection between two texture nodes.
            inner = new("ShaderNodeTexWave")
            link(vector, inner.inputs["Vector"])
            link(inner.outputs["Fac"], tex.inputs["Scale"])
        if getattr(tex, "voronoi_dimensions", "") != "1D" and getattr(tex, "noise_dimensions", "") != "1D":
            link(vector, tex.inputs["Vector"])
        link(output, emission.inputs["Color"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "procedural.blend"))
    r.filepath = str(folder / "procedural.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath, check_existing=False)
    pixels = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
    (folder / "cycles.rgb").write_bytes(struct.pack("<192f", *pixels))


def controls(args, folder, run, read_pfm):
    # Public CLI reproduction of tiles sampled from the live Cycles
    # render at seed 32941. Keep the independent EXR values available on
    # workers that do not have Blender.
    cases = [
        ("-.0625 .0625 .125", "fractal_color 8 p s d r l b g t", (.39327371, .47877586, .36890280)),
        ("-.4375 .125 -.1875", "fractal_color 2 p s d r l b g t", (.06736585, .48291603, .04549405)),
        (".25 .25 -.625", "wave 0 p s b f j r q", (.16605860,) * 3),
        ("-.25 -.5 -.1875", "gabor 0 p s g a u", (.38851181, .21271038, .22923975)),
        (".625 1 .1875", "gabor 1 p s g a v", (.50941354, .51217395, .24637492)),
        ("0 .5625 -.75", "voronoi 105 p s f r l r l j", (.20637853,) * 3),
        ("-.1875 .6875 .9375", "voronoi_color 0 p s z r l r l j", (.62825263, .53655744, .97402751)),
        ("-.6875 -.4375 -.375", "voronoi 0 p s z r l r l j", (.58094811,) * 3),
        ("-.125 0 0", "voronoi1 73 p s f r l r l j", (.47653544,) * 3),
        ("-.625 0 0", "voronoi1 4 p s f r l r l j", (.51870006,) * 3),
        ("-1 0 0", "voronoi1_color 8 p s z r l r l j", (.07574295, .30710980, .03465866)),
        ("1.3125 0 0", "voronoi1_w 2 p s f r l r l j", (1.33026695,) * 3),
        ("1.125 -.4375 .5625", "voronoi4 73 p s f r l r l j k", (.15976423,) * 3),
        ("-.6875 -.4375 -.375", "voronoi4_color 8 p s z r l r l j h", (.58166450, .32401174, .08152980)),
        ("-.0625 .375 -.4375", "voronoi4_w 2 p s f r l r l j r", (.57161331,) * 3),
        ("-.375 .375 .4375", "voronoi4_position 65 p s f r l r l j w", (0, .37769964, .52581322)),
    ]
    lines = ["camera 0 0 2 0 0 0 0 1 0 53.13010235"]
    for i, (p, op, _) in enumerate(cases):
        mat = f"tile{i}"
        lines.append(f"mat {mat} 0 0 0 emission 1 1 1")
        for name, value in zip("sdrlbgtfjqazkhw", (2.25, 2.375, .625, 1.75, .75, 1.25, .3125,
                                               1.5, .875, .25, .375, 0, -.875, -1.375, .6875), strict=True):
            lines.append(f"node {mat} {name} value {value}")
        lines += [f"node {mat} p color {p}", f"node {mat} u color .25 0 0",
                  f"node {mat} v color .5 .25 .75", f"node {mat} result {op}"]
        if op.split()[0] in {"wave", "voronoi", "voronoi1", "voronoi4", "voronoi1_w", "voronoi4_w"}:
            lines += [f"node {mat} rgb combine result result result", f"bind {mat} emission_color rgb"]
        else:
            lines.append(f"bind {mat} emission_color result")
        x, y = (i % 8) / 4 - 1, (i % 8 + 1) / 4 - 1
        lo, hi = (-1, 0) if i < 8 else (0, 1)
        lines += [f"tri {mat} {x} {lo} 0 {y} {lo} 0 {y} {hi} 0", f"tri {mat} {x} {lo} 0 {y} {hi} 0 {x} {hi} 0"]
    src, dst = folder / "control.br", folder / "control.pfm"
    src.write_text("\n".join(lines) + "\n")
    run("control", args.exe, src, dst, "8", "8", "4", "1", str(args.seed))
    errors = [abs(got - ref) for i, pixel in enumerate(read_pfm(dst, 8, 8))
              for got, ref in zip(pixel, cases[i % 8 + 8 * (i // 32)][2], strict=True)]
    assert all(e < .00025 for e in errors), max(errors)
    print("procedural controls max absolute Cycles error", max(errors))
    # Compare all four 4D outputs in one graph to four independent searches.
    # Change the mode and then one input to exercise both kinds of mismatch.
    source = (ROOT / "tests" / "renderer_math" / "voronoi.br").read_text()
    for variant, graph in enumerate((
        source,
        source.replace("voronoi4_color 2", "voronoi4_color 65")
              .replace("voronoi4_position 2 p s", "voronoi4_position 2 p l"),
    )):
        def view(name, text):
            path = folder / f"voronoi-{variant}-{name}.br"
            path.write_text(text)
            run(path.stem, args.exe, path, dst, "8", "8", "1", "1", str(SEED))
            return read_pfm(dst, 8, 8)

        combined = view("total", graph)
        parts = []
        for output, keep in (("b0", {"a0", "b0"}), ("a1", {"a1"}),
                             ("a2", {"a2"}), ("b3", {"a3", "b3"})):
            prefix, rest = graph.split("node m a0 ", 1)
            nodes, triangles = ("node m a0 " + rest).split("bind m emission_color total\n")
            nodes = "".join(line for line in nodes.splitlines(True) if line.split()[2] in keep)
            parts.append(view(output, prefix + nodes + f"bind m emission_color {output}\n" + triangles))
        error = max(abs(pixel[c] - sum(part[i][c] for part in parts))
                    for i, pixel in enumerate(combined) for c in range(3))
        assert error < 2e-6, (variant, SEED, error)

    for index, (expr, reason) in enumerate((("integer 2147483648", "invalid integer"),
                                           ("integer -2147483649", "invalid integer"),
                                           ("int_add s", "invalid operation or arity"),
                                           ("int_gcd p s", "expected scalar"),
                                           ("voronoi4_w 4 p s f r l r l j t", "invalid mode"),
                                           ("voronoi1 32 p s f r l r l j", "invalid mode"),
                                           ("voronoi4_color 0 p s f r l r l j", "invalid arity"),
                                           ("gabor 2 p s g a u", "invalid mode"),
                                           ("gabor 0 p s g a q", "expected triple"),
                                           ("gabor 0 p s g a", "invalid arity"))):
        invalid = folder / f"invalid{index}.br"
        invalid.write_text(src.read_text().replace(cases[3][1], expr))
        result = subprocess.run([args.exe, invalid, dst, "8", "8", "4", "1", str(args.seed)],
                                capture_output=True, text=True, timeout=90)
        (folder / f"invalid{index}.log").write_text(result.stdout + result.stderr)
        assert result.returncode > 0 and reason in result.stderr, result.stderr


def check(args, folder):
    from cycles_parity import read_pfm

    def run(name, *cmd):
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        log = result.stdout + result.stderr
        (folder / (name + ".log")).write_text(shlex.join(map(str, cmd)) + "\n" + log)
        assert result.returncode == 0, log[-1500:]
        return log

    controls(args, folder, run, read_pfm)
    # Hand-calculated signed controls also run on Blender-free workers.
    expected = (-5, -9, -14, -19, -3, -4, -3, -4, -1, 1, 49, -7, 2, 7, 7, -1, 1, 14)
    src, dst = folder / "integer.br", folder / "integer.pfm"
    tiles = ["camera 0 0 2 0 0 0 0 1 0 28.07248694"]
    for i, op in enumerate(INTEGER_OPS):
        m = f"int{i}"
        operands = "a" if op in {"absolute", "negate", "sign"} else "a b c" if op == "multiply_add" else "a b"
        x, y = (i % 6 - 3) / 3, (i % 6 - 2) / 3
        lo, hi = (i // 6 - 1.5) / 3, (i // 6 - .5) / 3
        tiles += [f"mat {m} 0 0 0 emission 1 1 1", f"node {m} a value -7.75", f"node {m} b value 2",
                  f"node {m} c value -5", f"node {m} result int_{op} {operands}",
                  f"node {m} rgb combine result result result", f"node {m} light closure_radiance rgb",
                  f"bind {m} surface light", f"tri {m} {x} {lo} 0 {y} {lo} 0 {y} {hi} 0",
                  f"tri {m} {x} {lo} 0 {y} {hi} 0 {x} {hi} 0"]
    src.write_text("\n".join(tiles) + "\n")
    run("integer-cli", args.exe, src, dst, "6", "3", "4", "1", str(args.seed))
    for got, ref in zip(read_pfm(dst, 6, 3), expected, strict=True):
        assert max(abs(v - ref) for v in got) < .0001, (got, ref)
    # Exact constants, a wide intermediate and a negative bit pattern that
    # would be a NaN if interpreted as a floating-point number.
    src.write_text("""camera 0 0 2 0 0 0 0 1 0 28
mat m 0 0 0 emission 1 1 1
node m a integer 16777217
node m b integer 16777216
node m two integer 2
node m four integer 4
node m minus integer -1
node m x int_subtract a b
node m sum int_add a two
node m y int_modulo sum four
node m z int_negate minus
node m rgb combine x y z
node m light closure_radiance rgb
bind m surface light
tri m -4 -4 0 4 -4 0 0 4 0
""")
    run("wide-integers", args.exe, src, dst, "2", "2", "4", "1", str(args.seed))
    for pixel in read_pfm(dst, 2, 2):
        assert tuple(pixel) == (1., 3., 1.), pixel
    if args.blender == "none":
        return
    blender = [args.blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    for chart in ("original", "extended", "integer"):
        out = folder / chart
        out.mkdir()
        scene, frame = out / "procedural.br", out / "procedural.pfm"
        run(chart+"-cycles", *blender, "-P", __file__, "--", out, str(args.seed))
        log = run(chart+"-export", *blender, scene.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py", "--", scene)
        assert "warning: material Proc" not in log, log[-2000:]
        run(chart+"-render", args.exe, scene, frame, "8", "8", "4", "1", str(args.seed))
        got = [v for p in read_pfm(frame, SIZE, SIZE) for v in p]
        target = struct.unpack("<192f", (out / "cycles.rgb").read_bytes())
        # Voronoi Position is signed. Also replay the same chart with
        # clipped color bindings to preserve the original controls.
        if chart != "integer":
            positions = (49, 53, 57, 61) if chart == "original" else (56, 57, 58, 61, 62, 63)
            for pixel in positions:
                for i in range(3*pixel, 3*pixel+3):
                    assert abs(got[i]-target[i]) < .00025, (chart, i, got[i], target[i])
            clipped = out / "clipped.br"
            clipped.write_text(scene.read_text().replace(" emission_vector ", " emission_color "))
            run(chart+"-clipped", args.exe, clipped, frame, "8", "8", "4", "1", str(args.seed))
            got = [v for p in read_pfm(frame, SIZE, SIZE) for v in p]
            target = [max(0, v) for v in target]
        errors = [abs(a-b) for a, b in zip(got, target, strict=True)]
        for row in range(SIZE):
            i = max(range(row*24, row*24+24), key=errors.__getitem__)
            print("procedural", chart, row, "max absolute Cycles error", errors[i])
            assert errors[i] < .00025, (i//3, i%3, got[i], target[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--artifacts", type=Path, default=Path("build/blackbox-failures"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            check(args, Path(tmp))
        except Exception:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            out = failure_dir(args.artifacts, f"shader-procedural-{args.seed}-")
            shutil.copytree(tmp, out, dirs_exist_ok=True)
            print(f"artifacts {out}\nreplay {shlex.join([sys.executable, *sys.argv])}", file=sys.stderr)
            raise


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
