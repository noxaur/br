"""Live Blender Cycles controls for Principled Coat.

python3 tests/coat_blender.py build/br --keep build/coat-live
"""
import argparse
import math
import os
from pathlib import Path
import shlex
import shutil
import struct
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SIZE = 8
WHITE = (1., 1., 1.)
TINT = (.25, .5, .875)
BASE = (.125, .5, .75)


def cases():
    # The unit white environment isolates directional albedo, including
    # attenuation of the base. The point source resolves the highlight.
    for base in ("diffuse", "metal"):
        for angle in (0, 75):
            for label, weight, rough, ior, tint in (
                ("bare", 0, .6, 2., TINT),
                ("sharp", 1, 0, 1.5, WHITE),
                ("tinted", 1, 0, 1.5, TINT),
                ("partial", .4, .25, 1.8, TINT),
                ("rough", 1, .85, 1.5, WHITE),
            ):
                yield f"{base}-{angle}-{label}", base, angle, weight, rough, ior, tint, None
        for rough in (.35, .65):
            for light in (0, 35):
                yield f"{base}-point-{rough}-{light}", base, 0, .75, rough, 1.65, TINT, light
    for angle in (0, 75):
        # Index matching removes the reflection, leaving only the absorption.
        yield f"index-matched-{angle}", "diffuse", angle, 1., .85, 1., TINT, None
        # Hide the world from one ray class at a time to measure the base
        # contribution independently of the light reflected by the coat.
        for hidden in ("glossy", "diffuse"):
            yield f"hide-{hidden}-{angle}", "diffuse", angle, .4, 0., 1.8, TINT, None
    # Keep the default dielectric layer on beneath the coat.
    yield "plastic", "plastic", 0, 1., .3, 1.5, TINT, None
    yield "plastic-grazing", "plastic", 75, 1., .3, 1.5, TINT, None

    # The saved default of a connected socket is intentionally unrelated to
    # the active input. Use a zero weight default to catch accidental omission.
    yield "map-weight", "diffuse", 0, 0., .42, 1.65, TINT, 0
    yield "map-rough", "metal", 0, .8, .1, 1.65, TINT, 0
    yield "map-both", "diffuse", 0, .125, .85, 1.65, TINT, 0
    yield "map-srgb", "diffuse", 0, 0., .45, 1.65, TINT, 0
    yield "map-grazing", "diffuse", 75, 0., .25, 1.8, TINT, None
    yield "map-fallback-alpha", "diffuse", 0, .75, .42, 1.65, TINT, 0
    yield "map-fallback-generated", "diffuse", 0, .75, .42, 1.65, TINT, 0
    yield "map-disabled", "diffuse", 0, 0., .25, 1.65, TINT, 0


def configure_maps(name, mat, mesh):
    import bpy
    import numpy as np

    # Expand UVs to show one tile across the 54 mm camera footprint.
    # The named layer flips U and extends past the image on both sides.
    active = mesh.uv_layers.active
    other = mesh.uv_layers.new(name="CoatUV")
    for src, dst in zip(active.data, other.data):
        u, v = ((c - .5) * 10 / .054 for c in src.uv)
        src.uv = (.5 + u, .5 + v)
        dst.uv = (.5 - 2*u, .5 + v)
    active.active_render = True
    tree = mat.node_tree
    inputs = tree.nodes["Principled BSDF"].inputs

    def image(rgb, named=False):
        im = bpy.data.images.new("Layer", 2, 2)
        im.colorspace_settings.name = "sRGB" if name == "map-srgb" else "Non-Color"
        rgba = np.ones((4, 4), dtype=np.float32)
        rgba[:, :3] = rgb
        im.pixels.foreach_set(rgba.ravel())
        im.pack()
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = im
        if named:
            uv = tree.nodes.new("ShaderNodeUVMap")
            uv.uv_map = other.name
            tree.links.new(uv.outputs["UV"], node.inputs["Vector"])
            node.extension = "EXTEND"
        elif name != "map-srgb":
            node.interpolation = "Closest"
        return node.outputs["Color"]

    if name.startswith("map-fallback-"):
        node = image((.25, .5, .875)).node
        if name == "map-fallback-alpha":
            tree.links.new(node.outputs["Alpha"], inputs["Coat Weight"])
        else:
            coord = tree.nodes.new("ShaderNodeTexCoord")
            tree.links.new(coord.outputs["Generated"], node.inputs["Vector"])
            tree.links.new(node.outputs["Color"], inputs["Coat Roughness"])
        return
    if name not in ("map-rough", "map-disabled"):
        color = image([(0., .9, .25), (.75, .5, 1.), (1., .25, .125), (.375, 0., .75)])
        if name != "map-srgb":
            separate = tree.nodes.new("ShaderNodeSeparateColor")
            tree.links.new(color, separate.inputs[0])
            color = separate.outputs["Red"]
        tree.links.new(color, inputs["Coat Weight"])
    if name in ("map-rough", "map-both", "map-disabled"):
        color = image([(.25, 0., .65), (.125, 1., .45), (.875, .25, .5), (.5, .75, .75)], named=True)
        separate = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(color, separate.inputs[0])
        tree.links.new(separate.outputs["Z"], inputs["Coat Roughness"])


def generate(root):
    import bpy
    for name, base, angle, weight, rough, ior, tint, light in cases():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.seed = 361
        scene.cycles.samples = 4096 if light is None else 128
        scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
        scene.render.resolution_x = scene.render.resolution_y = SIZE
        scene.render.resolution_percentage = 100
        scene.world = bpy.data.worlds.new("Sky")
        scene.world.use_nodes = True
        if name.startswith("hide-"):
            setattr(scene.world.cycles_visibility, name.split("-")[1], False)
        background = scene.world.node_tree.nodes["Background"]
        background.inputs["Color"].default_value = (*WHITE, 1)
        if light is not None:
            background.inputs["Strength"].default_value = 0
            a = math.radians(light)
            bpy.ops.object.light_add(type="POINT", location=(2*math.sin(a), 0, 2*math.cos(a)))
            lamp = bpy.context.object.data
            lamp.energy = 16*math.pi
            lamp.shadow_soft_size = 0
        bpy.ops.object.camera_add(location=(0, 0, 3))
        scene.camera = bpy.context.object
        scene.camera.data.lens = 2000
        bpy.ops.mesh.primitive_plane_add(size=10, rotation=(0, math.radians(angle), 0))
        mat = bpy.data.materials.new("Sample")
        bpy.context.object.data.materials.append(mat)
        mat.use_nodes = True
        inputs = mat.node_tree.nodes["Principled BSDF"].inputs
        inputs["Base Color"].default_value = (*BASE, 1)
        inputs["Metallic"].default_value = float(base == "metal")
        inputs["Roughness"].default_value = .5
        inputs["Specular IOR Level"].default_value = 0 if base == "diffuse" else .5
        inputs["Coat Weight"].default_value = weight
        inputs["Coat Roughness"].default_value = rough
        inputs["Coat IOR"].default_value = ior
        inputs["Coat Tint"].default_value = (*tint, 1)
        if name.startswith("map-"):
            configure_maps(name, mat, bpy.context.object.data)
            scene.cycles.samples = 8192 if light is None else 2048
        bpy.ops.wm.save_as_mainfile(filepath=str(root / f"{name}.blend"))
        if name.startswith("map-fallback-"):
            # Only the saved input has the unsupported link. Measure br's
            # documented fallback against a deliberately bare Cycles render.
            for link in list(inputs["Coat Weight"].links):
                mat.node_tree.links.remove(link)
            inputs["Coat Weight"].default_value = 0
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        scene.render.filepath = str(root / f"{name}.exr")
        bpy.ops.render.render(write_still=True)
        pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
        with (root / f"{name}.pfm").open("wb") as file:
            file.write(f"PF\n{SIZE} {SIZE}\n-1\n".encode())
            file.write(struct.pack(f"<{3*SIZE*SIZE}f", *(v for i, v in enumerate(pixels) if i % 4 != 3)))


def compare(renderer, root, blender):
    from environment import SEED, means, read, render, run
    root.mkdir(exist_ok=True, parents=True)
    run(blender, "-b", "--factory-startup", "--python-exit-code", 1, "-P", __file__, "--", root)
    failures = []
    for name, _, _, weight, *_, light in cases():
        path = root / f"{name}.br"
        path.unlink(missing_ok=True)
        log = run(blender, "-b", path.with_suffix(".blend"), "--python-exit-code", 1, "-P",
                  HERE.parent / "tools/export_blender.py", "--", path)
        mat, = [line for line in path.read_text().splitlines() if line.startswith("mat ")]
        enabled = bool(weight) or name in ("map-weight", "map-srgb", "map-grazing")
        if name.startswith("map-fallback-"):
            socket = "Coat Weight" if name.endswith("alpha") else "Coat Roughness"
            if "export_blender: warning:" not in log or socket + " link" not in log:
                raise AssertionError(f"{path}: expected unsupported {socket} warning\n{log}")
            enabled = False
        elif "export_blender: warning:" in log:
            raise AssertionError(f"{path}: unexpected warning\n{log}")
        if ("coat" in mat.split()) != enabled:
            raise AssertionError(f"{path}: unexpected export\n{mat}\n{log}")
        ref = read(path.with_suffix(".pfm"), SIZE)
        spp = 2048 if name.startswith("map-") else 128
        actual = render(renderer, path, SIZE, 8192 if light is None else spp)
        errors = [a-b for a, b in zip(actual, ref)]
        rmse = math.sqrt(sum(x*x for x in errors)/len(errors))
        bias = max(map(abs, means(errors)))
        print(f"coat {name}: Cycles RMSE {rmse:.6g}, max channel mean error {bias:.6g}", flush=True)
        # Delta point lights isolate direct evaluation with very little
        # sampling noise. Allow for the GGX directional albedo approximation
        # and stochastic bounce sampling under the uniform environment.
        tolerance = .003 if light is None else .001
        if rmse > tolerance or bias > tolerance:
            failures.append(f"{path}: seed {SEED}, got {means(actual)}, expected {means(ref)}")
    if failures:
        raise AssertionError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--keep", type=Path)
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    args = parser.parse_args()
    if args.keep:
        compare(args.renderer.resolve(), args.keep.resolve(), args.blender)
    else:
        with tempfile.TemporaryDirectory() as root:
            try:
                compare(args.renderer.resolve(), Path(root), args.blender)
            except Exception as error:
                failures = Path("build/blackbox-failures")
                failures.mkdir(parents=True, exist_ok=True)
                from saved_artifacts import failure_dir
                saved = failure_dir(failures, "coat-live-361-")
                shutil.copytree(root, saved, dirs_exist_ok=True)
                replay = shlex.join([sys.executable, *sys.argv, "--keep", str(saved / "replay")])
                (saved / "failure.txt").write_text(f"{error}\n{replay}\n")
                raise SystemExit(f"{error}\nSaved scenes in {saved}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "--" in sys.argv:
        generate(Path(sys.argv[sys.argv.index("--") + 1]))
    else:
        main()
