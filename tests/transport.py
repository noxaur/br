"""Public transport controls. Pass --blender none for CLI-only workers."""
import argparse
import json
import math
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CAM = "camera 0 0 6 0 0 0 0 1 0 .01\n"
GLASS = "mat a 1 1 1 glass 1 shadow 1 1 1 medium\nmat b 1 1 1 glass 1 shadow 1 1 1 medium\n"


def plane(mat, z, enter=True):
    corners = ((-8, -8), (8, -8), (0, 8))
    return f"tri {mat} " + " ".join(f"{x} {y} {z}" for x, y in (corners if enter else reversed(corners))) + "\n"


def create(folder, seed):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 128
    sc.cycles.seed = seed
    sc.cycles.use_denoising = sc.cycles.use_adaptive_sampling = False
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.min_light_bounces = 8
    sc.cycles.blur_glossy = 0
    sc.cycles.sample_clamp_indirect = 0
    sc.render.resolution_x = sc.render.resolution_y = 8
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.world = bpy.data.worlds.new("Sky")
    sc.world.color = (1, 1, 1)
    bpy.ops.object.camera_add(location=(0, 0, 5))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 300
    for index, size in enumerate((4, 2)):
        bpy.ops.mesh.primitive_cube_add(size=size)
        mat = bpy.data.materials.new("Slab%d" % index)
        bpy.context.object.data.materials.append(mat)
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        glass = tree.nodes.new("ShaderNodeBsdfGlass")
        glass.inputs["IOR"].default_value = 1
        glass.inputs["Roughness"].default_value = 0
        tree.links.new(glass.outputs[0], output.inputs["Surface"])
        fog = tree.nodes.new("ShaderNodeVolumeAbsorption")
        fog.inputs["Color"].default_value = ((0, 1, 1, 1), (1, 0, 1, 1))[index]
        fog.inputs["Density"].default_value = (.2, .4)[index]
        tree.links.new(fog.outputs[0], output.inputs["Volume"])
    def reference(name):
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))
        sc.render.filepath = str(folder / (name + ".exr"))
        bpy.ops.render.render(write_still=True)
        px = list(bpy.data.images.load(sc.render.filepath, check_existing=False).pixels)
        (folder / (name + ".json")).write_text(json.dumps([px[i:i+3] for i in range(0, len(px), 4)]))

    for name, z in (("nested", 5), ("inside", .5)):
        sc.camera.location.z = z
        reference(name)
    cubes = [obj for obj in sc.objects if obj.type == "MESH"]
    for obj in cubes:
        bpy.data.objects.remove(obj, do_unlink=True)
    # The same shell with two different placements needs two independent
    # boundaries. Mirror one copy to exercise winding and transmission.
    sc.camera.location.z = 5
    bpy.ops.mesh.primitive_cube_add(size=2)
    shell = bpy.context.object
    shell.data.materials.append(mat)
    shell.scale.z = .5
    shell.location.z = 1.5
    other = shell.copy()
    sc.collection.objects.link(other)
    other.scale.x = -1
    other.location.z = -1.5
    reference("instances")
    bpy.data.objects.remove(shell, do_unlink=True)
    bpy.data.objects.remove(other, do_unlink=True)
    sc.camera.location.z = 5
    sc.camera.data.lens = 800
    sc.world = None
    sc.cycles.samples = 2048
    sc.cycles.max_bounces = 0
    bpy.ops.mesh.primitive_plane_add(size=10)
    mat = bpy.data.materials.new("Diffuse")
    bpy.context.object.data.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
    tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    bpy.ops.object.light_add(type="POINT", location=(0, 0, 2))
    lamp = bpy.context.object
    lamp.data.energy = 16 * math.pi**2
    lamp.data.shadow_soft_size = 1
    reference("radius")
    lamp.visible_diffuse = False
    reference("hidden")
    # A camera-visible analytic lamp still evaluates its own emission with
    # Is Camera Ray false in Cycles 5.3. A mesh emitter behaves differently.
    lamp.visible_camera = True
    lamp.data.use_nodes = True
    tree = lamp.data.node_tree
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = (1, 0, 0, 1)
    mix.inputs[7].default_value = (0, 1, 0, 1)
    tree.links.new(tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
    emission = next(n for n in tree.nodes if n.type == "EMISSION")
    tree.links.new(mix.outputs[2], emission.inputs["Color"])
    reference("camera_lamp")


def live(folder, args, render):
    def run(name, *cmd):
        result = subprocess.run(list(map(str, cmd)), text=True, capture_output=True, timeout=180)
        log = result.stdout + result.stderr
        (folder / (name + ".log")).write_text(log)
        if result.returncode or "export_blender: warning:" in log:
            raise AssertionError(log[-2500:])

    run("cycles", args.blender, "-b", "--factory-startup", "--python-exit-code", 1, "-P", __file__, "--", folder, args.seed)
    for name in ("nested", "inside", "instances", "radius", "hidden", "camera_lamp"):
        scene = folder / (name + ".br")
        run(name, args.blender, "-b", scene.with_suffix(".blend"), "--python-exit-code", 1,
            "-P", ROOT / "tools/export_blender.py", "--", scene)
        lines = scene.read_text().splitlines()
        bounds = [r for r in lines if r.startswith("boundary ")]
        if name == "instances":
            assets = [r for r in lines if r.startswith("asset ")]
            placements = [r for r in lines if r.startswith("instance ")]
            if len(assets) != 1 or len(placements) != 2 or " boundary " not in placements[1]:
                raise AssertionError(lines)
        if name in ("radius", "hidden", "camera_lamp"):
            points = [r for r in lines if r.startswith("point ")]
            if len(points) != 1 or " radius 1" not in points[0] or (" nodiffuse" in points[0]) != (name != "radius"):
                raise AssertionError(points)
        elif (len(bounds) != 2 or sum(r.endswith(" camera") for r in bounds) != (2 if name == "inside" else 0)
                or "roulette 8" not in lines):
            raise AssertionError(lines)
        expected = json.loads(scene.with_suffix(".json").read_text())
        got = render.file(scene, 8, 8, 2048, 1, args.seed) if not bounds else render.file(scene, 8, 8, 128, 8, args.seed)
        rmse = math.sqrt(sum((x-y)**2 for a,b in zip(got, expected) for x,y in zip(a,b)) / 192)
        print(f"{name}: Cycles RMSE {rmse:.6g}, br {got[0]}, Cycles {expected[0]}")
        if rmse > (.002 if bounds else .005):
            raise AssertionError(f"{name}: differing transport")


def controls(args, render):
    rng = random.Random(args.seed)

    def check(scene, rgb, spp=4, tolerance=.0005, depth=8):
        for pixel in render(scene, 2, 2, spp, depth, args.seed):
            if max(abs(x-y) for x,y in zip(pixel, rgb)) > tolerance:
                raise AssertionError(f"{pixel} != {rgb}\n{scene}")

    lamp = CAM + "world 0 0 0\npoint 0 0 2 0 0 0 radius 1 camera_power 0 3.14159265 0\n"
    check(lamp, (0, 1, 0))
    check(lamp + "mat block 0 0 0\n" + plane("block", 4), (0, 0, 0))
    check(lamp.replace(" camera_power 0 3.14159265 0", ""), (0, 0, 0))
    for i in range(8):
        a,b = (rng.uniform(.05, .5) for _ in range(2))
        # All AABBs overlap completely. The path, not the AABB, controls
        # when each channel starts and stops absorbing or emitting.
        bounds = ["boundary a 1", "boundary b 2"]
        rng.shuffle(bounds)
        medium = (f"medium -8 -8 -8 8 8 12 0 0 0 {a} 0 0 0 0 interior\n"
                  f"medium -8 -8 -8 8 8 12 0 0 0 0 {b} 0 0 0 interior emission 0 0 .25\n")
        start = i % 3 == 1
        overlap = i % 3 == 2
        if start:
            bounds = [s + " camera" for s in bounds]
        header = CAM + GLASS + "\n".join(bounds) + "\n" + medium
        faces = "" if start else plane("a", 5) + plane("b", 4)
        faces += plane("a", 3 if overlap else 2, False) + plane("b", 2 if overlap else 3, False)
        length = (4, 3) if start else (2, 2) if overlap else (3, 1)
        check(header + "world 1 1 0\n" + faces,
              (math.exp(-length[0]*a), math.exp(-length[1]*b), length[1]/4))
        if not start:
            shadow = (header + "world 0 0 0\nmat floor 1 1 1\nsun 0 0 1 0 3.14159265 3.14159265 0\n"
                      + plane("floor", 0) + plane("a", 7, False) + plane("b", 8, False)
                      + plane("b", 9) + plane("a", 10))
            check(shadow + "transparent_bounces 4\n", (math.exp(-3*a), math.exp(-b), 0), depth=1)
            check(shadow + "transparent_bounces 3\n", (0,0,0), depth=1)
    shell = (CAM + GLASS + "world 1 1 1\nboundary a 1\nboundary b 2\n"
             "medium -8 -8 -8 8 8 12 0 0 0 .2 0 0 0 0 interior\n"
             "medium -8 -8 -8 8 8 12 0 0 0 0 .4 0 0 0 interior\n"
             "asset slab\n" + plane("a", 1) + plane("a", 0, False) + "endasset\n"
             "instance slab 1 0 0 0 0 1 0 0 0 0 1 3\n"
             "instance slab -1 0 0 0 0 1 0 0 0 0 1 0 boundary b\n")
    check(shell, (math.exp(-.2), math.exp(-.4), 1))
    render.reject(shell.replace("boundary b\n", "boundary unknown\n"), 1, 1, 1, 1, args.seed)
    floor = CAM + "world 0 0 0\nmat floor 1 1 1\n" + plane("floor", 0)
    for lamp in ("sun 0 0 1 0 3 3 3", "point 0 0 2 4 4 4", "area 0 0 2 4 0 0 0 4 0 30 30 30"):
        check(floor + lamp + " nodiffuse\n", (0,)*3)
    # Camera visibility is independent of the shadow mask. Two coincident
    # lamps expose swapped groups and accidental global shadow disabling.
    pair = ("point 0 0 2 12.5663706 0 0 blocker 1\n"
            "point 0 0 2 0 12.5663706 0 blocker 7\n")
    for mask, rgb in ((1, (1, 0, 0)), (64, (0, 1, 0)), (65, (1, 1, 0))):
        panel = f"object 3 unblock {mask} nocamera\nmat block 0 0 0\n" + plane("block", 1)
        check(floor + panel + pair, rgb, depth=1)
        check(floor + panel.replace(" nocamera", "") + pair, (0,)*3, depth=1)
    # A unit-radiance disk of angular radius pi/4. For roughness 1 and
    # white metal, the single-scatter GGX BRDF is 1/(2 pi (1+cos theta)).
    # Integrate it over the disk independently of both sampling strategies.
    c = math.sqrt(.5)
    ggx = 1-c-math.log(2/(1+c))
    metal = floor.replace("mat floor 1 1 1", "mat floor 1 1 1 principled 1 1")
    mirror = metal.replace("principled 1 1", "principled 1 .06")
    for lamp in ("point 0 0 2 12.5663706 12.5663706 12.5663706 radius 2",
                 "ellipse 0 0 2 4 0 0 0 4 0 39.478418 39.478418 39.478418"):
        check(floor + lamp + "\n", (.5,)*3, 4096, .001, depth=1)
        check(metal + lamp + "\n", (ggx,)*3, 8192, .001, depth=1)
        check(mirror + lamp + "\n", (1.,)*3, 4096, .004, depth=1)
        check(metal + lamp + " noglossy\n", (0,)*3)
    # One of four paths survives at sqrt(.0625). The surviving weight
    # is .25 and a hit clamp of .125 halves the unclamped mean.
    rr = CAM + "world 1 1 1\nmat x .0625 .0625 .0625 glass 1\n" + plane("x", 2) + "hit_clamp .125 .125\n"
    check(rr + "roulette 0\n", (.03125,)*3, 1024)
    check(rr + "roulette 1\n", (.0625,)*3, 1024)
    for bad in ("object 2 unblock 128", "object 2 blocker 0", "object 2 blocker 8",
                "point 0 0 2 1 1 1 blocker 8", "point 0 0 2 1 1 1 camera_power 0 1 0",
                "point 0 0 2 1 1 1 radius 1 camera_power 0 -1 0",
                "point 0 0 2 1 1 1 radius 1 camera_power 0 nan 0",
                "point 0 0 2 1 1 1 radius 1 camera_power 0 1",
                "roulette -1", "roulette +2", "roulette 1025", "roulette 1\nroulette 1",
                "boundary a 0", "boundary a 1", "boundary absent 1", "boundary a 33", "boundary a 1 garbage"):
        render.reject(CAM + GLASS + bad + "\n", 1, 1, 1, 1, args.seed)


def main():
    from cycles_parity import Render
    p = argparse.ArgumentParser()
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=2297)
    p.add_argument("--blender", default="blender")
    p.add_argument("--artifacts", type=Path, default=Path("build/blackbox-failures"))
    args = p.parse_args()
    with Render(args.exe) as render:
        try:
            controls(args, render)
            if args.blender != "none":
                live(render.root, args, render)
        except Exception:
            args.artifacts.mkdir(exist_ok=True, parents=True)
            folder = Path(tempfile.mkdtemp(prefix=f"transport-{args.seed}-", dir=args.artifacts))
            shutil.copytree(render.root, folder, dirs_exist_ok=True)
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed), "--blender", args.blender])
            (folder / "replay.txt").write_text(replay + "\n")
            print(f"FAIL artifacts {folder}, replay {replay}", file=sys.stderr)
            raise
        print(f"transport {args.exe}: {render.calls} CLI controls passed, seed {args.seed}")


if __name__ == "__main__":
    if "--" in sys.argv:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
