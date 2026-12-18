"""Live world visibility comparisons invoked by tests/environment.py --live."""
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
SIZE = 12
# Each pair isolates the world seen on a particular outgoing path. The camera
# and scatter flags exercise combinations with the existing visibility controls.
CASES = (
    ("camera", ("diffuse", "glossy", "transmission", "scatter")),
    ("diffuse", ("diffuse",)),
    ("mirror", ("glossy",)),
    ("glass", ("camera", "diffuse", "glossy")),
    ("glass", ("transmission", "scatter")),
    ("mixed", ()),
    ("mixed", ("diffuse",)),
    ("mixed", ("glossy",)),
    ("tinted", ()),
    ("tinted", ("diffuse",)),
    ("tinted", ("glossy",)),
    ("mirror-diffuse", ("diffuse",)),
    ("mirror-diffuse", ("glossy",)),
    ("diffuse-mirror", ("diffuse",)),
    ("diffuse-mirror", ("glossy",)),
)


def cases(root):
    for mapped in (False, True):
        for subject, hidden in CASES:
            name = "-".join(("mapped" if mapped else "constant", subject, *hidden))
            yield root / f"{name}.br", mapped, subject, hidden


def surface(kind):
    import bpy
    if kind == "glass":
        # Closed slab. Reflections on the inside can still exit by transmission.
        bpy.ops.mesh.primitive_cube_add(size=1)
        bpy.context.object.scale = (8, 8, .1)
    else:
        bpy.ops.mesh.primitive_plane_add(size=8)
    obj = bpy.context.object
    mat = bpy.data.materials.new(kind)
    obj.data.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    if kind in ("mirror", "mixed", "tinted"):
        node = tree.nodes["Principled BSDF"]
        node.inputs["Base Color"].default_value = (.25, .5, .875, 1) if kind == "tinted" else (1, 1, 1, 1)
        node.inputs["Metallic"].default_value = 1 if kind == "mirror" else .25
        node.inputs["Roughness"].default_value = 0 if kind == "mirror" else .5
    else:
        node = tree.nodes.new("ShaderNodeBsdfGlass" if kind == "glass" else "ShaderNodeBsdfDiffuse")
        node.inputs["Color"].default_value = (1, 1, 1, 1)
        node.inputs["Roughness"].default_value = 0
        if kind == "glass":
            node.inputs["IOR"].default_value = 1.5
        tree.links.new(node.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    return obj


def generate(root):
    import bpy
    for path, mapped, subject, hidden in cases(root):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.seed = 361
        scene.cycles.samples = 8192
        scene.cycles.blur_glossy = 0  # Keep mirrors sharp even after diffuse bounces.
        scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
        scene.cycles.pixel_filter_type = "BOX"
        # br depth 8 includes the camera ray.
        scene.cycles.max_bounces = scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = 7
        scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
        scene.render.resolution_x = scene.render.resolution_y = SIZE
        scene.render.resolution_percentage = 100
        scene.world = bpy.data.worlds.new("Sky")
        scene.world.use_nodes = True
        for flag in hidden:
            setattr(scene.world.cycles_visibility, flag, False)
        tree = scene.world.node_tree
        color = tree.nodes["Background"].inputs["Color"]
        color.default_value = (1, .75, .5, 1)
        if mapped:
            image = bpy.data.images.new("Sky", width=8, height=4, float_buffer=True)
            image.pixels[:] = [v for y in range(4) for x in range(8)
                               for v in ((1+x)/8, (1+y)/4, (1+(x+3*y)%5)/4, 1)]
            image.filepath_raw = str(root / "sky.exr")
            image.file_format = "OPEN_EXR"
            image.save()
            env = tree.nodes.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(image.filepath_raw)
            env.image.pack()
            Path(image.filepath_raw).unlink()
            coords = tree.nodes.new("ShaderNodeTexCoord")
            mapping = tree.nodes.new("ShaderNodeMapping")
            mapping.inputs["Rotation"].default_value = (.2, .9, .5)
            tree.links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
            tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
            tree.links.new(env.outputs["Color"], color)
        bpy.ops.object.camera_add(location=(0, 0, 3))
        scene.camera = bpy.context.object
        scene.camera.data.lens = 120
        if "-" in subject:
            # The tilted plane faces the second plane. Paths can bounce back
            # and forth, changing ray class before leaving for the world.
            first, second = subject.split("-")
            surface(first).rotation_euler[1] = math.pi/4
            wall = surface(second)
            wall.location.x = 3
            wall.rotation_euler[1] = -math.pi/2
        elif subject != "camera":
            surface(subject)
        bpy.ops.wm.save_as_mainfile(filepath=str(path.with_suffix(".blend")))
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        scene.render.filepath = str(path.with_suffix(".exr"))
        bpy.ops.render.render(write_still=True)
        pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
        with path.with_suffix(".pfm").open("wb") as file:
            file.write(f"PF\n{SIZE} {SIZE}\n-1\n".encode())
            file.write(struct.pack(f"<{3*SIZE*SIZE}f", *(v for i, v in enumerate(pixels) if i % 4 != 3)))


def live(renderer, root, blender):
    from environment import SEED, means, read, render, run
    root.mkdir(exist_ok=True, parents=True)
    run(blender, "-b", "--factory-startup", "--python-exit-code", 1, "-P", HERE / "visibility.py", "--", root)
    for path, mapped, subject, hidden in cases(root):
        path.unlink(missing_ok=True)
        log = run(blender, "-b", path.with_suffix(".blend"), "--python-exit-code", 1, "-P",
                  HERE.parents[1] / "tools/export_blender.py", "--", path)
        world, = [s for s in path.read_text().splitlines() if s.startswith("world ")]
        flags = ["no" + ("volume" if f == "scatter" else f) for f in hidden]
        options = world.partition(" environment ")[0].split()[4:]
        if "export_blender: warning:" in log or options != flags or mapped != (" mapping " in world):
            raise AssertionError(f"{path}: unexpected export\n{world}\n{log}")
        ref = read(path.with_suffix(".pfm"), SIZE)
        actual = render(renderer, path, SIZE, 8192)
        errors = [a-b for a, b in zip(actual, ref)]
        rmse = math.sqrt(sum(x*x for x in errors)/len(errors))
        bias = max(map(abs, means(errors)))
        print(f"world visibility {path.stem}: Cycles RMSE {rmse:.6g}, max channel mean error {bias:.6g}")
        if rmse > .008 or bias > .0025 or (subject in ("diffuse", "mirror") and any(actual)):
            raise AssertionError(f"{path}: seed {SEED}, got {means(actual)}, expected {means(ref)}")


if __name__ == "__main__":
    generate(Path(sys.argv[sys.argv.index("--") + 1]))
