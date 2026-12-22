"""Seeded Mix Shader and Add Shader controls. Pass --blender none for the public graph alone."""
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
SUN = (1, .5, .25)
# Each column covers four pixels. Sample only the two interior pixels.
NAMES = ("Blend", "Reverse", "Diffuse", "Emit", "Sum", "Double", "Bright", "Zero",
         "One", "Empty", "Position", "Clamped", "Shared", "Nested", "Reroute", "Strength",
         "NestedSum", "LinkedColor")
SIZE = len(NAMES) * 4


def inputs(seed):
    rng = random.Random(seed)

    def rgb():
        return tuple(rng.randint(1, 7) / 8 for _ in range(3))

    return (.875, .25, .5), rgb(), rgb(), rgb(), rng.randint(1, 7) / 8


def expected(seed, high, lit):
    # Compute each probe as a linear combination of the four leaf radiances.
    a, b, c, d, t = inputs(seed)
    f = .75 if high else .25
    h = int(high)
    weights = [
        (1-t, 0, t, 0), (0, t, 0, 1-t), (t, 1-t, 0, 0), (0, 0, 1-t, t),
        (1, 0, 1, 0), (2, 0, 0, 0), (0, 0, 1, 1), (1, 0, 0, 0),
        (0, 0, 0, 1), (0, 0, t, 0), (1-f, 0, f, 0), (0, h, 0, 1-h),
        (0, 1-f, 0, f), (1-f, f, f, 1-f), (0, 1, 1, 0), (1-f, 0, f*f/8, 0),
        (2*(1-f), f, f, 0), (0, 1, f*f/8, 0),
    ]
    return [tuple((wa*x + wb*y)*s*lit + wc*z*8 + wd*w*3 for x, y, z, w, s in zip(a, b, c, d, SUN))
            for wa, wb, wc, wd in weights]


def create(folder, seed):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = sc.render.resolution_y = SIZE
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
    sc.cycles.samples = 8
    sc.cycles.pixel_filter_type = "BOX"
    bpy.ops.object.camera_add(location=(0, 0, 2))
    sc.camera = bpy.context.object
    sc.camera.data.lens = sc.camera.data.sensor_width
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 4))
    sun = bpy.context.object.data
    sun.energy, sun.angle, sun.color = math.pi, 0, SUN
    a, b, c, d, t = inputs(seed)

    def connect(src, dst):
        if isinstance(src, bpy.types.NodeSocket):
            link(src, dst)
        elif src is not None:
            dst.default_value = src

    def node(kind, *args):
        n = new("ShaderNode" + kind)
        for value, socket in zip(args, n.inputs):
            connect(value, socket)
        return n.outputs[0]

    def op(kind, value, k):
        out = node("Math", value, k)
        out.node.operation = kind
        return out

    def mix(factor, first, second):
        return node("MixShader", factor, first, second)

    def add(first, second):
        return node("AddShader", first, second)

    for i, name in enumerate(NAMES):
        bpy.ops.mesh.primitive_plane_add(location=((2*i+1)/len(NAMES)-1, 0, 0))
        bpy.context.object.scale.x = 1/len(NAMES)
        mat = bpy.data.materials.new(name)
        bpy.context.object.data.materials.append(mat)
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new

        x, y = node("BsdfDiffuse", (*a, 1), 0), node("BsdfDiffuse", (*b, 1), 0)
        u, v = node("Emission", (*c, 1), 8), node("Emission", (*d, 1), 3)
        sep = node("SeparateXYZ", new("ShaderNodeNewGeometry").outputs["Position"])
        raw = op("MULTIPLY", sep.node.outputs["Y"], 4)
        raw.node.use_clamp = True
        f = op("ADD", op("MULTIPLY", raw, .5), .25)
        if name == "Reroute":
            route = new("NodeReroute")
            link(y, route.inputs[0])
            root = add(route.outputs[0], u)
        elif name == "LinkedColor":
            tint = node("VectorMath", c, f)
            tint.node.operation = "MULTIPLY"
            root = add(y, node("Emission", tint, f))
        elif name == "Shared":
            shared = mix(f, y, v)
            root = mix(t, shared, shared)
        else:
            root = {
                "Blend": lambda: mix(t, x, u), "Reverse": lambda: mix(t, v, y),
                "Diffuse": lambda: mix(t, y, x), "Emit": lambda: mix(t, u, v),
                "Sum": lambda: add(x, u), "Double": lambda: add(x, x), "Bright": lambda: add(u, v),
                "Zero": lambda: mix(0, x, node("BsdfTransparent")),
                "One": lambda: mix(1, node("BsdfTransparent"), v),
                "Empty": lambda: mix(t, None, u), "Position": lambda: mix(f, x, u),
                "Clamped": lambda: mix(op("SUBTRACT", op("MULTIPLY", raw, 3), 1), v, y),
                "Nested": lambda: mix(f, add(v, x), add(y, u)),
                "NestedSum": lambda: mix(f, add(x, x), add(y, u)),
                "Strength": lambda: mix(f, x, node("Emission", (*c, 1), f)),
            }[name]()
        link(root, new("ShaderNodeOutputMaterial").inputs["Surface"])
    # A valid emitter next to an unsupported branch must never leak into the fallback.
    for i, name in enumerate(("Rough", "Normal", "Transparent", "Factor")):
        bpy.ops.mesh.primitive_plane_add(location=(4+i*3, 0, 0))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        new, link = tree.nodes.new, tree.links.new
        diffuse = node("BsdfDiffuse", (.125, .25, .375, 1), .5 if name == "Rough" else 0)
        if name == "Normal":
            bevel = new("ShaderNodeBevel")
            link(op("SINH", new("ShaderNodeLightPath").outputs["Ray Depth"], 0), bevel.inputs["Normal"])
            link(bevel.outputs["Normal"], diffuse.node.inputs["Normal"])
        unsupported = op("SINH", new("ShaderNodeLightPath").outputs["Is Singular Ray"], 0)
        if name == "Rough":
            # Constant roughness now exports as Oren-Nayar. Keep this failure
            # atomicity probe live with the same unsupported link as Factor.
            link(unsupported, diffuse.node.inputs["Roughness"])
        if name == "Transparent":
            diffuse = add(diffuse, node("BsdfTransparent", unsupported))
        factor = unsupported if name == "Factor" else .25
        root = mix(factor, node("Emission", (*c, 1), 12), diffuse)
        link(root, new("ShaderNodeOutputMaterial").inputs["Surface"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "atlas.blend"))
    for lit in (True, False):
        if not lit:
            sun.energy = 0
        sc.render.filepath = str(folder / f"{lit}.exr")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(sc.render.filepath, check_existing=False)
        px = list(image.pixels)
        (folder / f"{lit}.json").write_text(json.dumps([px[i:i+3] for i in range(0, len(px), 4)]))


def check(pixels, seed, lit, label, column=None):
    for high, rows in [(False, range(6, 20)), (True, range(SIZE-20, SIZE-6))]:
        for i, want in enumerate(expected(seed, high, lit)):
            if column and NAMES[i] != column:
                continue
            for y in rows:
                for x in (4*i+1, 4*i+2):
                    got = pixels[y*SIZE+x]
                    if not all(abs(a-b) < 3e-5 for a, b in zip(got, want)):
                        raise AssertionError(f"{label} {NAMES[i]} lit={lit} ({x},{y}) {got} != {want}")


def live(args, folder, render):
    from portal_mirror import export

    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    (folder / "blender.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode:
        raise AssertionError(proc.stdout[-1000:] + proc.stderr[-1000:])
    for lit in (True, False):
        check(json.loads((folder / f"{lit}.json").read_text()), args.seed, lit, "Cycles")
    path = folder / "atlas.br"
    code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py", folder / "atlas.blend", path)
    (folder / "export.log").write_text(log)
    if code:
        raise AssertionError(log[-1000:])
    records = [line.split() for line in path.read_text().splitlines() if line.strip()]
    for name, reason in [("Rough", "Roughness"), ("Normal", "Normal"), ("Transparent", "SINH"),
                         ("Factor", "SINH")]:
        warning, = [w for w in warnings if f"material {name}:" in w and "unsupported Surface shader" in w]
        if reason not in warning or "fallback" not in warning:
            raise AssertionError(warning)
        warnings.remove(warning)
        mat, = [r for r in records if r[0] == "mat" and r[1].endswith("_" + name)]
        if len(mat) != 5 or tuple(map(float, mat[2:])) != (.125, .25, .375) or any(
                r[:2] == ["bind", mat[1]] for r in records):
            raise AssertionError(f"partial export of {name}: {mat}")
    # The legacy normal exporter can add its own independent diagnostic.
    warnings = [w for w in warnings if "material Normal: unsupported normal surface" not in w]
    if warnings:
        raise AssertionError(warnings)
    dark = folder / "dark.br"
    dark.write_text("".join(line for line in path.read_text().splitlines(True) if not line.startswith("sun ")))
    for lit, scene in [(True, path), (False, dark)]:
        check(render.file(scene, SIZE, SIZE, 4, 2, args.seed), args.seed, lit, "export")


def graph(seed, lit, *, double=False):
    """Distribute the Nested probe over two independent channels with complementary weights."""
    def rgb(values):
        return " ".join(map(str, values))

    a, b, c, d, _ = inputs(seed)
    sun = "sun 0 0 1 0 " + rgb(x*math.pi for x in SUN) if lit else ""
    head = f"""camera 0 0 2 0 0 0 0 1 0 53.13010235
{sun}
mat m 0 0 0
"""
    plane = """tri m -2 -2 0 2 -2 0 2 2 0
tri m -2 -2 0 2 2 0 -2 2 0
"""
    if double:
        return head + f"node m a color {rgb(a)}\nnode m total add a a\nbind m diffuse_weight total\n" + plane
    return head + f"""node m p position
node m y y p
node m two value 2
node m lo value .25
node m hi value .75
node m one value 1
node m scale mul two y
node m raw add scale lo
node m f clamp raw lo hi
node m g sub one f
node m a color {rgb(a)}
node m b color {rgb(b)}
node m c color {rgb(8*x for x in c)}
node m d color {rgb(3*x for x in d)}
node m ax mul g a
node m bx mul f b
node m base add ax bx
node m emission mix g c d
bind m base_color base
bind m emission_color emission
""" + plane


def mixed_scene(folder, seed):
    """A group with a spatially varying metal/glass mix, plus unattenuated emission."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = sc.render.resolution_y = 24
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
    sc.cycles.samples, sc.cycles.seed = 512, seed
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.blur_glossy = 0
    sc.world = bpy.data.worlds.new("White")
    sc.world.color = (1, 1, 1)
    bpy.ops.object.camera_add(location=(0, 0, 2))
    sc.camera = bpy.context.object
    sc.camera.data.lens = sc.camera.data.sensor_width
    bpy.ops.mesh.primitive_plane_add(size=6)
    mat = bpy.data.materials.new("Alloy")
    mat.use_nodes = True
    bpy.context.object.data.materials.append(mat)
    tree = mat.node_tree
    tree.nodes.clear()
    group = bpy.data.node_groups.new("Layer", "ShaderNodeTree")
    group.interface.new_socket("Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    group.interface.new_socket("A", in_out="INPUT", socket_type="NodeSocketShader")
    new, link = group.nodes.new, group.links.new
    mix = new("ShaderNodeMixShader")
    sep = new("ShaderNodeSeparateXYZ")
    link(new("ShaderNodeNewGeometry").outputs["Position"], sep.inputs[0])
    link(sep.outputs["X"], mix.inputs[0])
    link(new("NodeGroupInput").outputs[0], mix.inputs[1])
    metal = new("ShaderNodeBsdfPrincipled")
    metal.inputs["Metallic"].default_value = 1
    metal.inputs["Roughness"].default_value = .22
    metal.inputs["Base Color"].default_value = (.85, .25, .1, 1)
    link(metal.outputs[0], mix.inputs[2])
    link(mix.outputs[0], new("NodeGroupOutput").inputs[0])
    new, link = tree.nodes.new, tree.links.new
    layer = new("ShaderNodeGroup")
    layer.node_tree = group
    glass = new("ShaderNodeBsdfGlass")
    glass.distribution = "GGX"
    glass.inputs["Roughness"].default_value = 0
    glass.inputs["Color"].default_value = (.125, .5, .875, 1)
    link(glass.outputs[0], layer.inputs[0])
    glow = new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (.125, .0625, 0, 1)
    add = new("ShaderNodeAddShader")
    link(layer.outputs[0], add.inputs[0])
    link(glow.outputs[0], add.inputs[1])
    link(add.outputs[0], new("ShaderNodeOutputMaterial").inputs[0])
    def reference(name):
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{name}.blend"))
        sc.render.filepath = str(folder / f"{name}.exr")
        bpy.ops.render.render(write_still=True)
        px = list(bpy.data.images.load(sc.render.filepath, check_existing=False).pixels)
        (folder / f"{name}.json").write_text(json.dumps([px[i:i+3] for i in range(0, len(px), 4)]))

    reference("mixed")
    # One signal drives both the selection probability and both scattering widths.
    group.interface.new_socket("Mask", in_out="INPUT", socket_type="NodeSocketFloat")
    source = next(n for n in group.nodes if n.type == "GROUP_INPUT").outputs["Mask"]
    group.links.new(source, mix.inputs[0])
    group.links.new(source, metal.inputs["Roughness"])
    noise = new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2
    link(new("ShaderNodeNewGeometry").outputs["Position"], noise.inputs["Vector"])
    link(noise.outputs["Fac"], layer.inputs["Mask"])
    link(noise.outputs["Fac"], glass.inputs["Roughness"])
    reference("noise-mixed")


def mean(pixels):
    return tuple(sum(channel)/len(pixels) for channel in zip(*pixels))


def compare(label, got, want, tolerance):
    if not all(abs(x-y) <= tolerance for x, y in zip(got, want, strict=True)):
        raise AssertionError(f"{label}: {got} != {want} within {tolerance}")


def closure_programs(args, folder, render):
    # Independent oracle: compare a mixture with the weighted outputs of standalone materials.
    head = "camera 0 0 2 0 0 0 0 1 0 35\nworld .9 .6 .8\n"
    plane = "tri m -3 -3 0 3 -3 0 3 3 0\ntri m -3 -3 0 3 3 0 -3 3 0\n"
    def run(name, body):
        path = folder / (name + ".br")
        path.write_text(head + body + "\n" + plane)
        return mean(render.file(path, 10, 10, 512, 3, args.seed))
    metal = run("metal", "mat m .85 .25 .1 principled 1 .32 multiscatter")
    glass = run("glass", "mat m .125 .5 .875 glass 1.45 roughness .28")
    nodes = """mat m 0 0 0
node m blue color .125 .5 .875
node m red color .85 .25 .1
node m ior value 1.45
node m one value 1
node m r value .32
node m g value .28
node m p closure_principled_multi red one r
node m q closure_glass blue ior g
node m e closure_emission red one
node m unused closure_transparent red
"""
    # Front and back illumination distinguish transmitted diffuse light from reflection.
    blue = (.125, .5, .875)
    for side in (-1, 1):
        path = folder / f"backlight-{side}.br"
        path.write_text(head.split("world")[0] + f"sun 0 0 {side} 0 {math.pi} {math.pi} {math.pi}\n"
                        + nodes + "node m t closure_translucent blue\nbind m surface t\n" + plane)
        compare("translucent", mean(render.file(path, 10, 10, 32, 2, args.seed)),
                blue if side < 0 else (0, 0, 0), .0001)
    for angle in (0, 30, 60):
        z = math.cos(math.radians(angle))
        path = folder / f"toon-{angle}.br"
        path.write_text(head.split("world")[0] + f"sun {math.sin(math.radians(angle))} 0 {z} 0 1 1 1\n"
                        + nodes + "node m half value .5\nnode m zero value 0\n"
                        + "node m t closure_toon blue half zero\nbind m surface t\n" + plane)
        factor = 1/(2*math.pi*(1-math.sqrt(.5))) if angle < 45 else 0
        compare("toon", mean(render.file(path, 10, 10, 32, 2, args.seed)),
                tuple(v*factor for v in blue), .0001)
    clear = nodes + "node m zero value 0\nnode m t closure_refraction_beckmann blue ior zero\nbind m surface t"
    compare("pure refraction", run("refract", clear), (.125*.9, .5*.6, .875*.8), .0001)
    for i, factor in enumerate([-.1, 1.2, random.Random(args.seed).uniform(.25, .75)]):
        body = nodes + f"""node m f value {factor}
node m mix closure_mix f p q
node m twice closure_add mix mix
node m root closure_add twice e
bind m surface root"""
        t = min(1, max(0, factor))
        want = tuple(2*((1-t)*a+t*b)+c for a, b, c in zip(metal, glass, (.85, .25, .1)))
        compare(f"mixed {factor}", run(f"mixed-{i}", body), want, .012)
    # Random shared subgraphs, including an image alongside closure instructions.
    # A constant world makes the expected result a sum of independent leaf radiances.
    rng = random.Random(args.seed)
    for case in range(8):
        program = nodes + """tex tex 1 1 linear
row 3f0000003f8000003e800000
node m uv uv
node m pixel image tex closest uv
node m filter closure_transparent pixel
node m matte closure_diffuse red
"""
        values = {"p": metal, "q": glass, "e": (.85, .25, .1),
                  "filter": (.45, .6, .2), "matte": (.85*.9, .25*.6, .1*.8)}
        pool = list(values)
        rng.shuffle(pool)
        last = pool.pop()
        for j in range(8):
            other = pool.pop() if pool else rng.choice(list(values))
            name = f"branch{j}"
            if j in (2, 5):
                program += f"node m {name} closure_add {last} {other}\n"
                values[name] = tuple(x+y for x, y in zip(values[last], values[other]))
            else:
                f = rng.randint(1, 7)/8
                program += f"node m f{j} value {f}\nnode m {name} closure_mix f{j} {last} {other}\n"
                values[name] = tuple((1-f)*x+f*y for x, y in zip(values[last], values[other]))
            last = name
        label = f"generated-{case}"
        compare(label, run(label, program + f"bind m surface {last}"), values[last], .012)

    for i, suffix in enumerate(["node m x closure_refraction_beckmann blue one", "node m x closure_translucent one",
                                "node m x closure_toon blue red one", "bind m surface blue", "node m x add p p", "node m x closure_mix red p q",
                                "node m x closure_add p missing", "node m x closure_glass blue p g",
                                "bind m surface p\nbind m base_color blue", "bind m surface p\nbind m surface q",
                                "node m p value 1", "node m x closure_mix one p x"]):
        scene = head + nodes + suffix + "\n" + plane
        (folder / f"invalid-{i}.br").write_text(scene)
        render.reject(scene, 1, 1, 1, 1, args.seed)


def mixed_live(args, folder, render, name):
    from portal_mirror import export
    path = folder / f"{name}.br"
    code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py", folder / f"{name}.blend", path)
    (folder / f"{name}-export.log").write_text(log)
    if code or warnings:
        raise AssertionError(warnings or log[-1000:])
    got = render.file(path, 24, 24, 512, 3, args.seed)
    ref = json.loads((folder / f"{name}.json").read_text())
    worst = 0
    for x in range(0, 24, 4):
        a, b = [mean([pixel for i, pixel in enumerate(frame) if x <= i % 24 < x+4]) for frame in (got, ref)]
        compare(f"Cycles mixed column {x}", a, b, .012)
        worst = max(worst, max(abs(u-v) for u,v in zip(a,b)))
    print(f"{name} glass/metal group + emission: worst strip mean error {worst:.6f}")


def main():
    from cycles_parity import Render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--seed", type=int, default=831)
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = parser.parse_args()
    with Render(args.exe) as render, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            closure_programs(args, folder, render)
            for lit in (True, False):
                path = folder / f"equivalent-{lit}.br"
                path.write_text(graph(args.seed, lit))
                check(render.file(path, SIZE, SIZE, 4, 2, args.seed), args.seed, lit, "graph", "Nested")
            # Exercise the same unclipped sum as the Double column on Blender-free workers.
            path = folder / "double.br"
            path.write_text(graph(args.seed, True, double=True))
            check(render.file(path, SIZE, SIZE, 4, 2, args.seed), args.seed, True, "graph", "Double")
            if args.blender != "none":
                live(args, folder, render)
                for name in ("mixed", "noise-mixed"):
                    mixed_live(args, folder, render, name)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"shader-closures-{args.seed}-")
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed), "--blender",
                                 args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"shader_closures: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
        mixed_scene(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
