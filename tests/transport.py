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
    bpy.data.objects.remove(lamp, do_unlink=True)
    receiver = next(obj for obj in sc.objects if obj.type == "MESH")
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, 1))
    panel = bpy.context.object
    panel.visible_camera = False
    blockers = bpy.data.collections.new("Excluded panel")
    blockers.objects.link(panel)
    blockers.collection_objects[0].light_linking.link_state = "EXCLUDE"
    receivers = bpy.data.collections.new("Excluded floor")
    receivers.objects.link(receiver)
    receivers.collection_objects[0].light_linking.link_state = "EXCLUDE"
    for color in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        bpy.ops.object.light_add(type="SUN")
        sun = bpy.context.object
        sun.data.angle = 0
        sun.data.energy = math.pi
        sun.data.color = color
        if not color[2]:
            sun.light_linking.blocker_collection = blockers
        if color[1]:
            sun.light_linking.receiver_collection = receivers
    reference("linked_suns")
    for obj in list(sc.objects):
        if obj.type == "LIGHT" and not obj.data.color[0]:
            bpy.data.objects.remove(obj, do_unlink=True)
    sc.cycles.sample_clamp_direct = .125
    reference("clamped_sun")
    sc.cycles.sample_clamp_direct = 0
    for obj in list(sc.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    panel.visible_diffuse = panel.visible_volume_scatter = False
    emitter = bpy.data.materials.new("Hidden mesh light")
    panel.data.materials.append(emitter)
    emitter.use_nodes = True
    tree = emitter.node_tree
    tree.links.new(tree.nodes.new("ShaderNodeEmission").outputs[0], tree.nodes["Material Output"].inputs[0])
    reference("hidden_mesh")


def live(folder, args, render):
    def run(name, *cmd):
        result = subprocess.run(list(map(str, cmd)), text=True, capture_output=True, timeout=180)
        log = result.stdout + result.stderr
        (folder / (name + ".log")).write_text(log)
        if result.returncode or "export_blender: warning:" in log:
            raise AssertionError(log[-2500:])

    run("cycles", args.blender, "-b", "--factory-startup", "--python-exit-code", 1, "-P", __file__, "--", folder, args.seed)
    for name in ("nested", "inside", "instances", "radius", "hidden", "camera_lamp", "linked_suns", "clamped_sun", "hidden_mesh"):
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
        if name == "hidden_mesh":
            if not any("nocamera nodiffuse novolume" in line for line in lines):
                raise AssertionError(lines)
        elif name == "clamped_sun":
            if "hit_clamp 0.125 0" not in lines:
                raise AssertionError(lines)
        elif name == "linked_suns":
            suns = [line for line in lines if line.startswith("sun ")]
            if sum(" blocker " in line for line in suns) != 2 or sum(" link " in line for line in suns) != 1:
                raise AssertionError(lines)
        elif name in ("radius", "hidden", "camera_lamp"):
            points = [r for r in lines if r.startswith("point ")]
            if len(points) != 1 or " radius 1" not in points[0] or (" nodiffuse" in points[0]) != (name != "radius"):
                raise AssertionError(points)
        elif (len(bounds) != 2 or sum(r.endswith(" camera") for r in bounds) != (2 if name == "inside" else 0)
                or "roulette 8" not in lines):
            raise AssertionError(lines)
        expected = json.loads(scene.with_suffix(".json").read_text())
        if name == "linked_suns" and any(abs(r-1) > .005 or g or b for r,g,b in expected):
            raise AssertionError(f"invalid Cycles linking control {expected[0]}")
        if name == "hidden_mesh" and any(max(rgb) > .0001 for rgb in expected):
            raise AssertionError(f"invalid Cycles mesh visibility control {expected[0]}")
        if name == "clamped_sun" and abs(expected[0][0] - .375) > .005:
            raise AssertionError((lines, expected[0]))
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
    # Neither receiver membership nor shadow exclusions may bleed into
    # another light. Exercise both mask endpoints and an unrestricted light.
    for seed in (args.seed, args.seed + 1, args.seed + 37):
        pair = ("point 0 0 2 12.5663706 0 0 link 1\n"
                "sun 0 0 1 0 0 3.14159265 0 link 16\n"
                "sun 0 0 1 0 0 0 3.14159265\n")
        for mask in (1, 32768, 32769, 2):
            scene = floor.replace("tri floor", f"object 2 exclude {mask}\ntri floor") + pair
            rgb = (not mask & 1, not mask & 32768, 1)
            for pixel in render(scene, 2, 2, 32, 1, seed):
                if max(abs(x-y) for x,y in zip(pixel, rgb)) > .0005:
                    raise AssertionError((seed, mask, pixel, rgb))
    panel = "object 3 unblock 1 nocamera\nmat block 0 0 0\n" + plane("block", 1)
    for source in ("sun 0 0 1 0", "point 0 0 2"):
        pair = f"{source} 4 0 0 blocker 1\n{source} 0 4 0 blocker 2\n"
        for medium in ("", "medium -2 -2 .1 2 2 .9 .4 .4 .4 0 0 0 0 0\n"):
            for mat in ("1 1 1", "1 1 1 glass 1.5 roughness .5"):
                scene = floor.replace("mat floor 1 1 1", "mat floor " + mat) + panel + pair + medium
                for r,g,b in render(scene, 2, 2, 64, 1, args.seed):
                    if r <= .001 or g or b:
                        raise AssertionError((scene, r,g,b))
    # The finite disk is reached by a delta transmission ray, with no
    # direct light sample to compensate a missed connection.
    glass = CAM + "world 0 0 0\nmat clear 1 1 1 glass 1\n" + plane("clear", 3)
    disk = math.pi * math.sin(.25)**2
    check(glass + panel + f"sun 0 0 -1 .5 {disk} 0 0 blocker 1\nsun 0 0 -1 .5 0 {disk} 0 blocker 2\n",
          (1, 0, 0), depth=1)
    # A per-light cap preserves chromaticity, even when two bright
    # connections land in the same film sample.
    bright = "sun 0 0 1 0 200 100 0\nsun 0 0 1 0 0 0 300\n"
    cap = "hit_clamp .2 0\n"
    check(floor + bright + cap, (.4, .2, .6), depth=1)
    check(CAM + "world 0 30 0\n" + bright.replace("0 0 1 0 ", "0 0 -1 .5 ") + cap,
          (.4, .8, .6), depth=1)
    fog = CAM + "world 0 0 0\nmedium -2 -2 .1 2 2 .9 .4 .4 .4 0 0 0 0 0\n"
    check(fog + bright + cap, (.4, .2, .6), spp=64, depth=1)
    check(CAM + "world 0 0 0\nmedium -2 -2 .1 2 2 .9 0 0 0 0 0 0 0 0 emission 20 10 0\n" + cap,
          (.4, .2, 0), depth=1)
    # Separate volume emission sampling from a phase ray escaping to the world.
    for suffix in ("", " novolume"):
        emitter = f"object 4 nocamera{suffix}\nmat e 0 0 0 emission 1 1 1\n" + plane("e", 2)
        for pixel in render(fog + emitter, 2, 2, 2048, 1, args.seed):
            if (max(pixel) != 0 if suffix else min(pixel) < .02):
                raise AssertionError((suffix, pixel))
    phase = fog.replace("world 0 0 0", "world 1 1 1 nocamera")
    wall = "object 5 nocamera\nmat block 0 0 0\n" + plane("block", 1)
    def phase_mean(scene):
        return sum(r for r, _, _ in render(scene, 2, 2, 2048, 1, args.seed))/4
    clear = phase_mean(phase)
    if clear < .1 or phase_mean(phase + wall) > .8*clear:
        raise AssertionError("phase blocker failed")
    if abs(phase_mean(phase + wall.replace("nocamera", "nocamera novolume")) - clear) > .001:
        raise AssertionError("phase ray hit an excluded object")
    # Mesh-light and BSDF proposals must agree on the emitter's ray mask.
    for suffix in ("", " nodiffuse", " noglossy"):
        emitter = f"object 4 nocamera{suffix}\nmat e 0 0 0 emission 1 1 1\n" + plane("e",2)
        for glossy in (False, True):
            material = floor.replace("mat floor 1 1 1", "mat floor 1 1 1 principled 1 .5") if glossy else floor
            hidden = suffix == (" noglossy" if glossy else " nodiffuse")
            for pixel in render(material+emitter, 2, 2, 1024, 2, args.seed):
                if (max(pixel) != 0 if hidden else min(pixel) < .1):
                    raise AssertionError((suffix,glossy,pixel))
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
    check(rr + "roulette 0 after_emission\n", (.0625,)*3, 1024)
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
            from saved_artifacts import failure_dir
            folder = failure_dir(args.artifacts, f"transport-{args.seed}-")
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
