"""Seeded Transparent BSDF path and shadow controls with optional live Cycles strips."""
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
SIZE = 8
WHITE = (1, 1, 1)
BLACK = (0, 0, 0)
LAMP = (2, .5, 1)
DIFFUSE = (.25, .75, .5)


def tint(seed):
    rng = random.Random(seed)
    return (.875, rng.randint(2, 6)/8, .25)


def check_rgb(label, got, want, tolerance=3e-5):
    if not all(abs(x-y) <= tolerance for x, y in zip(got, want, strict=True)):
        raise AssertionError(f"{label}: {got} != {want} within {tolerance}")


def cli(args, folder, render):
    from water_paths import plane

    color = tint(args.seed)
    head = "camera 0 0 2 0 0 0 0 1 0 53.13010235\n"
    mat = "mat m 0 0 0\nnode m t color %g %g %g\nbind m transparent_weight t\n" % color
    sun = "sun 0 0 1 0 " + " ".join(str(math.pi*x) for x in LAMP) + "\n"

    def card(name, z):
        return "\n".join(plane(name, z)) + "\n"

    screen = card("m", 1)
    floor = "mat floor 1 1 1\n" + card("floor", 0)
    sky = "world 2 .5 1"
    lamp = "mat lamp 0 0 0 emission 2 .5 1\n" + card("lamp", 0)

    def power(n):
        return tuple(x**n*y for x, y in zip(color, LAMP))

    def test(name, body, target, depth=1, spp=4, tolerance=3e-5):
        scene = folder / f"{name}.br"
        scene.write_text(head + body + "\n")
        pixels = render.file(scene, SIZE, SIZE, spp, depth, args.seed)
        for i, pixel in enumerate(pixels):
            check_rgb(f"{name} pixel {i}", pixel, target(i) if callable(target) else target, tolerance)

    # Transparent crossings leave the original ray category intact.
    test("camera", mat + screen + sky + " nodiffuse notransmission", power(1))
    test("hidden", mat + screen + sky + " nocamera", BLACK)
    mirror = "mat mirror 1 1 1 principled 1 0 multiscatter\n" + card("mirror", 0) + sky + " nocamera notransmission"
    bare = render(head + mirror + "\n", SIZE, SIZE, 4, 1, args.seed)
    if min(min(rgb) for rgb in bare) < .4:
        raise AssertionError("unfiltered glossy control is dark")
    # The glossy lobe can send directions close to the horizon. Cover the whole hemisphere.
    canopy = "tri m -10000 -10000 3 10000 -10000 3 0 10000 3\n"
    test("mirror", mat + canopy + mirror, lambda i: tuple(x*y for x, y in zip(color, bare[i])))
    test("lamp", mat + screen + lamp, power(1))
    test("zero", mat + screen + lamp + "transparent_bounces 0", BLACK)
    test("opaque", "mat m 0 0 0\n" + screen + lamp, BLACK)
    for n in (2, 8, 9):
        stack = mat + "".join(card("m", i/8) for i in range(1, n+1))
        test(f"default-{n}", stack + lamp, power(n) if n <= 8 else BLACK)
        test(f"exact-{n}", stack + lamp + f"transparent_bounces {n}\nsurface_bounces 0 0 0", power(n))
        test(f"short-{n}", stack + lamp + f"transparent_bounces {n-1}", BLACK, depth=12)
    test("shadow", mat + card("m", 3) + floor + sun, power(1))
    test("roundtrip", mat + screen + floor + sun + "transparent_bounces 2", power(2))
    test("spent", mat + screen + floor + sun + "transparent_bounces 1", BLACK)
    test("shadow-stack", mat + card("m", 3) + card("m", 4) + floor + sun, power(2))
    # Position Y changes sign halfway up the film. The split is evaluated at the shadow hit.
    field = mat.replace("bind m transparent_weight t", """node m p position
node m y y p
node m h ceil y
node m weight mul h t
bind m transparent_weight weight""")
    for name, z, body in [("eye-field", 1, lamp), ("shadow-field", 3, floor + sun)]:
        test(name, field + card("m", z) + body, lambda i: power(1) if i >= SIZE*SIZE//2 else BLACK)
    # With the sun and world disabled, only the local emission and the filtered lamp survive.
    bright = mat.replace("mat m 0 0 0", "mat m 0 0 0 emission .25 .5 1")
    test("local", bright + screen + lamp, tuple(x+y for x, y in zip(power(1), (.25, .5, 1))))
    test("amplify", mat.replace("bind m transparent_weight t", "node m sum add t t\nbind m transparent_weight sum")
         + screen + lamp, tuple(2*x for x in power(1)))
    # Mix(Add(Diffuse, Emission), Transparent, f) with all three channels active.
    f = random.Random(args.seed).randint(2, 6)/8
    mixed = mat.replace("bind m transparent_weight t", f"""node m f value {f}
node m opaque value {1-f}
node m base color .25 .75 .5
node m d mul opaque base
node m e mul opaque t
node m trans mul f t
bind m diffuse_weight d
bind m emission_color e
bind m transparent_weight trans""")
    for lit in (False, True):
        scene = folder / f"mixed-{lit}.br"
        scene.write_text(head + mixed + screen + lamp + (sun if lit else ""))
        pixels = render.file(scene, SIZE, SIZE, 1024, 1, args.seed)
        mean = tuple(sum(channel)/len(pixels) for channel in zip(*pixels))
        want = tuple((1-f)*(d*light*lit + x) + f*x*light for d, x, light in zip(DIFFUSE, color, LAMP))
        check_rgb(scene.name, mean, want, .02)
    bad = [mat + "transparent_bounces " + x for x in ("-1", "1.5", "1025", "0 extra", "1\ntransparent_bounces 2")]
    bad.extend([mat + "bind m transparent_weight t", mat.replace("color %g %g %g" % color, "value 1"),
                mat.replace("mat m 0 0 0", "mat m 0 0 0 glass 1.5")])
    for i, body in enumerate(bad):
        scene = head + body + "\n" + screen
        (folder / f"reject-{i}.br").write_text(scene)
        render.reject(scene, 1, 1, 1, 1, args.seed)


COLUMNS = ("Pure", "Twice", "Position", "Zero", "One", "Mix", "Add", "Sum", "Nested", "Linked")
SIDE = 4*len(COLUMNS)


def create(folder, seed):
    import bpy

    for shadow in (False, True):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        sc.render.resolution_x = sc.render.resolution_y = SIDE
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        c = sc.cycles
        c.use_adaptive_sampling = c.use_denoising = False
        c.samples, c.seed = 256, seed
        c.max_bounces = 1
        c.pixel_filter_type = "BOX"
        bpy.ops.object.camera_add(location=(0, 0, 2))
        sc.camera = bpy.context.object
        sc.camera.data.lens = sc.camera.data.sensor_width
        bpy.ops.object.light_add(type="SUN", location=(0, 0, 5))
        sun = bpy.context.object.data
        sun.energy, sun.angle = math.pi, 0

        def material(name):
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            tree = mat.node_tree
            tree.nodes.clear()
            return mat, tree.nodes.new, tree.links.new

        def node(kind, *values):
            n = new("ShaderNode" + kind)
            for socket, value in zip(n.inputs, values):
                if isinstance(value, bpy.types.NodeSocket):
                    link(value, socket)
                else:
                    socket.default_value = value
            return n.outputs[0]

        def panel(x, z, width):
            bpy.ops.mesh.primitive_plane_add(location=(x, 0, z))
            bpy.context.object.scale = (width, 2, 1)
            bpy.context.object.data.materials.append(mat)

        mat, new, link = material("Receiver")
        root = node("BsdfDiffuse", (*WHITE, 1), 0) if shadow else node("Emission", (*LAMP, 1), 1)
        link(root, new("ShaderNodeOutputMaterial").inputs["Surface"])
        panel(0, 0 if shadow else -1, 2)
        for i, name in enumerate(COLUMNS):
            mat, new, link = material(name)
            a = node("BsdfTransparent", (*tint(seed), 1))
            d = node("BsdfDiffuse", (*DIFFUSE, 1), 0)
            y = node("SeparateXYZ", new("ShaderNodeNewGeometry").outputs["Position"]).node.outputs["Y"]
            f = node("Math", y, 4)
            f.node.operation = "MULTIPLY"
            f.node.use_clamp = True
            linked = node("VectorMath", tint(seed), f)
            linked.node.operation = "MULTIPLY"
            other = d if shadow else node("Emission", (*DIFFUSE, 1), 1)
            if name == "Position":
                root = node("BsdfTransparent", linked)
            elif name in ("Zero", "One"):
                root = node("MixShader", float(name == "One"), d, a)
            elif name == "Mix":
                root = node("MixShader", .375, a, d)
            elif name == "Add":
                root = node("AddShader", a, d)
            elif name == "Sum":
                root = node("AddShader", a, a)
            elif name == "Nested":
                root = node("MixShader", f, node("AddShader", a, other), d)
            elif name == "Linked":
                rich = node("VectorMath", tint(seed), (2, 2, 2))
                rich.node.operation = "MULTIPLY"
                root = node("BsdfTransparent", rich)
            else:
                root = a
            link(root, new("ShaderNodeOutputMaterial").inputs["Surface"])
            x = (2*i+1)/len(COLUMNS)-1
            panel(x, 3 if shadow else 0, 1/len(COLUMNS))
            if name == "Twice":
                scale = 1 if shadow else .75
                panel(x*scale, 4 if shadow else .5, scale/len(COLUMNS))
        for cap in (1, 2):
            c.transparent_max_bounces = cap
            path = folder / f"{'shadow' if shadow else 'camera'}-{cap}"
            bpy.ops.wm.save_as_mainfile(filepath=str(path.with_suffix(".blend")))
            sc.render.filepath = str(path.with_suffix(".exr"))
            bpy.ops.render.render(write_still=True)
            values = bpy.data.images.load(sc.render.filepath, check_existing=False).pixels[:]
            path.with_suffix(".json").write_text(json.dumps([values[i:i+3] for i in range(0, len(values), 4)]))


def compare(label, pixels, seed, shadow, cap):
    for high, rows in [(False, range(2, 13)), (True, range(SIDE-13, SIDE-2))]:
        for i, name in enumerate(COLUMNS):
            # In shadow strips the cards sit behind the camera. Only their transmission counts.
            trans, local = {
                "Pure": (1, 0), "Twice": (int(cap >= 2), 0), "Position": (int(high), 0),
                "Zero": (0, 1), "One": (1, 0), "Mix": (.625, .375), "Add": (1, 1),
                "Sum": (2, 0), "Nested": (int(not high), 1), "Linked": (2, 0),
            }[name]
            target = tuple(trans * x**(2 if name == "Twice" else 1) * light + local*d*(not shadow)
                           for x, light, d in zip(tint(seed), WHITE if shadow else LAMP, DIFFUSE))
            samples = [pixels[y*SIDE+x] for y in rows for x in (4*i+1, 4*i+2)]
            tag = f"{label} shadow={shadow} cap={cap} high={high} {name}"
            if not shadow and name in ("Mix", "Add"):
                # A continuation can choose either diffuse reflection or straight transmission.
                mean = tuple(sum(channel)/len(samples) for channel in zip(*samples))
                check_rgb(tag, mean, target, .055)
            else:
                for sample in samples:
                    check_rgb(tag, sample, target)


def live(args, folder, render):
    from portal_mirror import export

    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    (folder / "cycles.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise AssertionError(result.stdout[-800:] + result.stderr[-800:])
    for shadow in (False, True):
        for cap in (1, 2):
            path = folder / f"{'shadow' if shadow else 'camera'}-{cap}"
            compare("Cycles", json.loads(path.with_suffix(".json").read_text()), args.seed, shadow, cap)
            scene = path.with_suffix(".br")
            code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py",
                                         path.with_suffix(".blend"), scene)
            path.with_suffix(".log").write_text(log)
            if code or warnings:
                raise AssertionError(warnings or log[-800:])
            records = scene.read_text().splitlines()
            if f"transparent_bounces {cap}" not in records:
                raise AssertionError(f"{scene} missing crossing limit {cap}")
            pixels = render.file(scene, SIDE, SIDE, 512, 1, args.seed)
            compare("export", pixels, args.seed, shadow, cap)


def main():
    from cycles_parity import Render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--seed", type=int, default=517)
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = parser.parse_args()
    with Render(args.exe) as render, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            cli(args, folder, render)
            if args.blender != "none":
                live(args, folder, render)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"transparent-{args.seed}-")
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed),
                                 "--blender", args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"transparent: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
