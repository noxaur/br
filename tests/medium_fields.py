"""Sparse density, oriented shells, Principled Volume and dielectric regression gates."""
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
N = 16
CAM = "camera 0 0 2 0 0 0 0 1 0 53.13010235\northographic 2\nworld 1 1 1\n"


def near(got, expected, tol=.0004):
    if not abs(got-expected) <= tol:
        raise AssertionError(f"{got} != {expected} within {tol}")


def checks(args, folder, render):
    from water_paths import box, interior, plane
    rng = random.Random(args.seed)

    def image(name, text, spp=4, depth=6):
        path = folder / f"{name}.br"
        path.write_text(text)
        return render.file(path, 4, 4, spp, depth, args.seed)

    def shell(lo, hi):
        return " ".join(line.split(" ", 2)[2] for line in box("fog", lo, hi))

    for i in range(4):
        a, b = [rng.uniform(.05, 1.25) for _ in range(2)]
        # Two disconnected components of a single boundary with a vacuum gap.
        header = f"medium -2 -2 -1 2 2 1 0 0 0 {a} 0 0 0 0 emission 0 {b} 0 shell 24 "
        body = (header + shell((-2,-2,-1), (2,2,-.5)) + " " +
                shell((-2,-2,.25), (2,2,1)) + "\n")
        for p in image(f"shell{i}", CAM + body):
            near(p[0], math.exp(-1.25*a))
            near(p[1], 1 + 1.25*b)
        # A triangular tent in z, missing samples are zero. Nonuniform scale
        # changes physical length, not density in index space.
        samples = " ".join(f"{j} {b}" for j in range(4,8))
        sparse = (f"medium 0 0 0 1 1 2 0 0 0 {a} 0 0 0 0 sparse_density 2 2 3 4 {samples}"
                  " transform 0 -4 0 2 4 0 0 -2 0 0 1.5 -1.5\n")
        for p in image(f"sparse{i}", CAM + sparse):
            near(p[0], math.exp(-1.5*a*b))
            near(p[1], 1)
    # More placements than material definitions, with coincident and
    # mirrored instances. Every chord contributes in world units.
    transforms = ["1 0 0 0 0 1 0 0 0 0 %g 0" % (.5 if i%2 else -1) for i in range(33)]
    copies = ("medium -2 -2 -1 2 2 1 0 0 0 .02 0 0 0 0 shell 12 "
              + shell((-2,-2,-1), (2,2,1)) + " placements 33 " + " ".join(transforms) + "\n")
    for p in image("placements", CAM + copies):
        near(p[0], math.exp(-1))
    render.reject(CAM + copies.replace("placements 33", "placements 0"), 1, 1, 1, 1, args.seed)
    # Interpolate grid inputs before applying d*(1-d). All eight original
    # site values of this nonlinear closure are zero. The integral is 1/6.
    nonlinear = ("volume_node z color 0 0 0\nvolume_node d attribute 0\n"
                 "volume_node one value 1\nvolume_node inv sub one d\nvolume_node k mul d inv\n"
                 "medium -2 -2 0 2 2 1 0 0 0 1 1 1 0 0 field 2 2 2 z k z 1 8 scalar "
                 + " ".join(f"{j} {j//4}" for j in range(8)) + "\n")
    for p in image("nonlinear", CAM + nonlinear):
        near(p[0], math.exp(-1/6))
    # A shared source and extinction preserve unit white at every distance,
    # including diagonal chords and mixed integration rates.
    balanced = ("camera 2 2 2 0 0 0 0 1 0 .1\nworld 1 1 1\n"
                "volume_node z color 0 0 0\nvolume_node k attribute 0\n"
                "medium 0 0 0 1 1 1 0 0 0 1 1 1 0 0 emission 1 1 1 field 2 2 2 z k k 1 1 7 1 1 1\n")
    for p in image("balanced", balanced):
        near(p[0], 1)
    portal = ("mat gate 1 1 1 portal 10 0 0\n" + "\n".join(plane("gate", 0)) + "\n"
              "medium 8 -2 -2 12 2 -1 0 0 0 1 1 1 0 0 hidden 1\n")
    for p in image("portal-camera", CAM + portal):
        near(p[0], 1)
    # A diffuse continuation can hit the finite emitter directly. Enable
    # red absorption only on that path, then hide it from diffuse rays too.
    area = ("camera 0 0 2 0 0 0 0 1 0 2\northographic 1\nmat d 1 1 1 principled 0 .5\n"
            + "\n".join(plane("d", 0)) + "\narea 0 0 3 6 0 0 0 6 0 100 100 100\n"
            "medium -10 -10 1 10 10 2 0 0 0 4 0 0 0 0 hidden ")
    for mask in (37, 39):
        pixels = image(f"diffuse-lamp-{mask}", area + str(mask) + "\n", 128, 3)
        red, green = (sum(p[i] for p in pixels)/len(pixels) for i in range(2))
        assert green > .01, (red, green)
        if mask == 39:
            near(red, green)
        else:
            assert red < .95*green, (red, green)
    # Two adjacent linear tents share one sparse domain. The source
    # integrates to one. Only a foreground tent attenuates it.
    nodes = ("volume_node zero color 0 0 0\nvolume_node a attribute 0\n"
             "volume_node e attribute 1\n")
    header = (nodes + "medium 0 0 0 1 1 4 0 0 0 1 1 1 0 0 emission 1 1 1"
              " transform 0 -4 0 2 4 0 0 -2 0 0 1 -2 field 2 2 5 zero a e 2 ")
    for front in (True, False):
        samples = []
        for j in (*range(4, 8), *range(12, 16)):
            row = "1 .5 0 0 0 0" if (j >= 12) == front else "0 0 0 1 1 1"
            samples.append(f"{j} {row}")
        field = header + "8 " + " ".join(samples) + "\n"
        for p in image(f"layers-{front}", CAM + field):
            for x, k in zip(p, (1, .5, 0)):
                near(x, math.exp(-k) + (math.exp(-k) if front else 1))
        # Overlap a homogeneous blocker with the entire near tent.
        block = "medium -3 -3 0 3 3 3 0 0 0 .4 0 0 0 0\n"
        if front:
            for p in image("overlap", CAM + field + block):
                near(p[0], 2*math.exp(-1.8))
    for bad in ("1 20 1 1 1 1 1 1", "1 0 nan 0 0 1 1 1", "2 1 1 1 1 1 1 1 1 0 0 0 0 0 0"):
        render.reject(CAM + header + bad + "\n", 1, 1, 1, 1, args.seed)
    for suffix in ("shell 4 0", "sparse_density 2 2 3 1 12 1", "sparse_density 2 2 3 2 7 1 7 1",
                   "sparse_density 2 2 3 1 5 -1", "sparse_density 1 2 3 2 1 1 2 1"):
        text = CAM + "medium -2 -2 -2 2 2 2 1 0 0 0 0 0 0 0 " + suffix + "\n"
        render.reject(text, 1, 1, 1, 1, args.seed)
    # The orthographic camera straddles the glass edge. Each origin needs its
    # own mask, even if the scene's old static camera hint says inside.
    lo, hi = (-4,-4,1), (0,4,3)
    glass = ["mat a 1 1 1 glass 1 medium", "boundary a 1 closed camera", interior(lo, hi, (.8,0,0))]
    for i, p in enumerate(image("straddle", CAM + "\n".join(glass + box("a", lo, hi)) + "\n")):
        near(p[0], math.exp(-.8) if i%4 < 2 else 1)
    # A field inside dielectric glass needs the same per-origin mask.
    glass[2] = ("volume_node a color .8 0 0\nvolume_node z color 0 0 0\n"
                + interior(lo, hi, (.8,0,0)) + " field 2 2 2 z a z 0 0")
    for i, p in enumerate(image("field-straddle", CAM + "\n".join(glass + box("a", lo, hi)) + "\n")):
        near(p[0], math.exp(-.8) if i%4 < 2 else 1)
    render.reject(CAM + header.replace("attribute 1", "attribute 2") + "1 0 1 1 1 1 1 1\n",
                  1, 1, 1, 1, args.seed)
    # The collinear forward sun sees a constant combined chord of one unit.
    # Its delta direction cannot be reached by the phase continuation.
    for g, alpha in ((.5, 0), (0, 1), (-.25, 2)):
        scene = ("camera 0 0 2 0 0 0 0 1 0 2\northographic 2\nvolume_bounces 0\n"
                 f"sun 0 0 -1 0 {4*math.pi} 0 0 nocamera\n"
                 f"medium -4 -4 0 4 4 1 .3 0 0 .2 0 0 {g} {alpha}\n")
        phase = (1+g)/(1-g)**2 * (1+alpha)/(1+alpha*(1+2*g*g)/3)
        pixels = image(f"phase-{g}", scene, 256, 2)
        near(sum(p[0] for p in pixels)/len(pixels), .3*math.exp(-.5)*phase, .006)
    # Equal absolute indices cancel at an internal interface. Seen from
    # inside at 53 degrees it would otherwise create total internal reflection.
    scene = "camera 0 0 0 4 0 -3 0 1 0 .01\n"
    for i, size in enumerate((3,1)):
        name = f"g{i}"
        lo, hi = (-8,-8,-size), (8,8,size)
        scene += "\n".join([f"mat {name} 1 1 1 glass 1.6 medium", f"boundary {name} {i+1} closed",
                             interior(lo,hi,(0,0,0))] + box(name,lo,hi)) + "\n"
    scene += "mat e 0 0 0 emission 1 0 0\n" + "\n".join(plane("e",-2)) + "\n"
    for p in image("matched", scene):
        near(p[0], 1)
    # Linked lamps sharing a material on two instances. The spot is wide
    # enough to illuminate both receivers without the collection mask.
    camera = "camera 0 0 2 0 0 0 0 1 0 2\northographic 2\n"
    floor = "mat d 1 1 1\n"
    for i in range(2):
        floor += f"object {i} exclude {1<<i}\n" + "\n".join(plane("d",0,i-1,i)) + "\n"
    spot = "spot 0 0 2 1 0 0 0 1 0 0 0 -1 180 0 0 4 0 radius .75 link 2\n"
    lamps = f"sun 0 0 1 0 {math.pi} 0 0 link 1\n" + spot
    point = lamps.replace(spot, "point 0 0 2 0 4 0 radius .75 link 2\n")
    linked = image("linked", camera+floor+lamps, 128, 1)
    control = image("point", camera+floor+point, 128, 1)
    for i, (p,q) in enumerate(zip(linked,control)):
        near(p[0], float(i%4>=2))
        near(p[1], q[1])
        assert (p[1]>.1) == (i%4<2)
    for suffix in ("object 1 exclude 65536", "point 0 0 1 1 1 1 link 0",
                   "sun 0 0 1 0 1 1 1 link 17", spot.replace(".75","-1")):
        render.reject(camera+suffix+"\n", 1, 1, 1, 1, args.seed)
    # A shadow ray from the diffuse floor sees one effective bounce.
    graph = ("mat filter 0 0 0\nnode filter x depth\nnode filter y shadow_ray\n"
             "node filter z glossy_ray\nnode filter rgb combine x y z\nbind filter transparent_weight rgb\n")
    white = f"sun 0 0 1 0 {math.pi} {math.pi} {math.pi}\n"
    for mask, distance in ((1, 1), (32, 1), (33, 0), (2, 2)):
        fog = f"medium -4 -4 .5 4 4 1.5 0 0 0 .7 0 0 0 0 hidden {mask}\n"
        scene = camera + "mat d 1 1 1\n" + white + fog + "\n".join(plane("d", 0)) + "\n"
        for p in image(f"visibility-{mask}", scene, 4, 1):
            near(p[0], math.exp(-.7*distance))
    scene = (camera+"mat d 1 1 1\n"+graph+white+"\n".join(plane("d",0)+plane("filter",3))+"\n")
    for p in image("shadow-depth", scene, 4, 1):
        for x, want in zip(p,(1,1,0)):
            near(x,want)
    # A delta transmission followed by a portal keeps the original event.
    probe = ("mat e 0 0 0 emission 1 1 1\nnode e x singular_ray\nnode e y portal_depth\n"
             "node e z transmission_depth\nnode e rgb combine x y z\nbind e emission_color rgb\n")
    scene = (camera+probe+"mat a 1 1 1 glass 1\nmat b 1 1 1 portal 0 0 -1\n"
             +"\n".join(plane("a",1)+plane("b",0)+plane("e",-2))+"\n")
    for p in image("portal-depth", scene):
        for x in p:
            near(x,1)
    # An almost infinite canopy selects only phase rays. Its red channel
    # must equal a white filter and its green channel an opaque blocker.
    phase = (camera+"world 1 1 1 nocamera\nmedium -2 -2 -.5 2 2 .5 .3 .3 .3 0 0 0 0 0\n"
             "mat f 0 0 0\nnode f x volume_ray\nnode f y shadow_ray\nnode f z value 1\n"
             "node f rgb combine x y z\nbind f transparent_weight rgb\n"
             "tri f -10000 -10000 3 10000 -10000 3 0 10000 3\n")
    for p in image("phase-filter",phase,128,2):
        near(p[0],p[2])
        assert p[0] > p[1]+.04
    print(f"medium fields seed {args.seed}: {render.calls} CLI checks passed")


def create(folder, seed):
    import bpy
    import openvdb
    scene = bpy.context.scene
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    scene.world = bpy.data.worlds.new("white")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (1,1,1,1)
    scene.camera.location = (0,0,2)
    scene.camera.rotation_euler = (0,0,0)
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 2
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = N
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.seed, scene.cycles.samples = seed, 256

    def reference(name):
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))
        r.filepath = str(folder / (name + ".exr"))
        bpy.ops.render.render(write_still=True)
        data = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
        (folder / (name + ".json")).write_text(json.dumps([data[i:i+3] for i in range(0,len(data),4)]))

    # An X gradient of absorption should darken only the right side.
    bpy.ops.mesh.primitive_cube_add(size=2)
    box = bpy.context.object
    gradient = bpy.data.materials.new("gradient")
    box.data.materials.append(gradient)
    gradient.use_nodes = True
    tree = gradient.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    absorb = tree.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (0, 0, 0, 1)
    xyz = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"], xyz.inputs[0])
    tree.links.new(xyz.outputs[0], absorb.inputs["Density"])
    tree.links.new(absorb.outputs[0], output.inputs["Volume"])
    reference("gradient")
    vector = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    for _ in range(90):
        add = tree.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.inputs[1].default_value = (.1, .2, .3)
        tree.links.new(vector, add.inputs[0])
        vector = add.outputs[0]
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(vector, emission.inputs["Color"])
    tree.links.new(emission.outputs[0], output.inputs["Volume"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "oversized.blend"))
    bpy.data.objects.remove(box, do_unlink=True)

    mat = bpy.data.materials.new("fog")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    node = tree.nodes.new("ShaderNodeVolumePrincipled")
    node.inputs["Color"].default_value = (0,0,0,1)
    node.inputs["Density"].default_value = 1.3
    node.inputs["Absorption Color"].default_value = (0,.25,1,1)
    node.inputs["Emission Strength"].default_value = .3
    node.inputs["Emission Color"].default_value = (.25,.5,1,1)
    tree.links.new(node.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
    bpy.ops.mesh.primitive_torus_add(major_segments=20, minor_segments=10, major_radius=.61, minor_radius=.24)
    ob = bpy.context.object
    ob.rotation_euler.x = 1.12
    ob.data.materials.append(mat)
    reference("torus")
    bpy.data.objects.remove(ob, do_unlink=True)
    node.inputs["Emission Strength"].default_value = 0
    grid = openvdb.FloatGrid()
    grid.name = "density"
    grid.gridClass = openvdb.GridClass.FOG_VOLUME
    grid.transform = openvdb.createLinearTransform(voxelSize=.1)
    grid.fill((-6,-5,-4), (-1,5,4), 1.)
    grid.fill((2,-3,-3), (6,3,2), .55)
    path = folder / "fog.vdb"
    openvdb.write(str(path), grids=[grid])
    data = bpy.data.volumes.new("smoke")
    data.filepath = str(path)
    data.materials.append(mat)
    ob = bpy.data.objects.new("smoke", data)
    ob.rotation_euler.z = .42
    scene.collection.objects.link(ob)
    reference("smoke")
    node.inputs["Color"].default_value = (.12, .12, .12, 1)
    node.inputs["Color Attribute"].default_value = "color"
    node.inputs["Temperature Attribute"].default_value = "temperature"
    node.inputs["Temperature"].default_value = 1500
    node.inputs["Blackbody Intensity"].default_value = .4
    ob.scale = (.85, 1.2, .7)
    data.is_sequence = True
    data.frame_duration = 2
    for frame in (1, 2):
        tint = openvdb.Vec3SGrid()
        temp = openvdb.FloatGrid()
        tint.name, temp.name = "color", "temperature"
        tint.transform = temp.transform = grid.transform
        tint.fill((-6,-5,-4), (-1,5,4), (.2, .4, .9))
        temp.fill((-6,-5,-4), (-1,5,4), .75*frame)
        path = folder / f"sequence{frame:04d}.vdb"
        unused = openvdb.FloatGrid()
        unused.name, unused.transform = "unused", grid.transform
        unused.fill((15, 4, 0), (19, 5, 3), 1.)
        openvdb.write(str(path), grids=[unused, temp, grid, tint])
    node.inputs["Emission Strength"].default_value = .15
    data.filepath = str(folder / "sequence0001.vdb")
    for frame, space in enumerate(("OBJECT", "WORLD"), 1):
        scene.frame_set(frame)
        data.render.space = space
        reference(f"sequence{frame}")
    node.inputs["Density Attribute"].default_value = "missing_fog"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "missing.blend"))
    bpy.data.objects.remove(ob, do_unlink=True)
    scene.world = None
    scene.cycles.max_bounces = 1
    receiver = bpy.data.collections.new("receiver")
    matte = bpy.data.materials.new("matte")
    matte.use_nodes = True
    tree = matte.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (1,1,1,1)
    tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    for x in (-.5,.5):
        bpy.ops.mesh.primitive_plane_add(size=1,location=(x,0,0))
        ob = bpy.context.object
        ob.scale.y = 2
        ob.data.materials.append(matte)
        if x < 0:
            receiver.objects.link(ob)
    bpy.ops.object.light_add(type="SPOT",location=(0,0,2))
    lamp = bpy.context.object
    lamp.data.energy = 45
    lamp.data.spot_size = math.pi
    lamp.data.spot_blend = 0
    lamp.data.shadow_soft_size = .35
    lamp.light_linking.receiver_collection = receiver
    reference("linked-spot")


def live(args, folder, render):
    from portal_mirror import export
    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    (folder / "cycles.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise AssertionError(result.stdout[-800:] + result.stderr[-800:])
    code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py",
                                 folder / "missing.blend", folder / "missing.br")
    assert not code and any("missing volume grid 'missing_fog'" in w for w in warnings), log[-1200:]
    code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py",
                                 folder / "oversized.blend", folder / "oversized.br")
    assert not code and any("register capacity" in w for w in warnings), warnings or log[-1200:]
    for name, token in (("sequence1", " field "), ("sequence2", " field "), ("gradient", " sparse_density "), ("torus", " shell "), ("smoke", " sparse_density "), ("linked-spot", " link 1")):
        scene = folder / (name + ".br")
        code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py",
                                     scene.with_suffix(".blend"), scene)
        scene.with_suffix(".log").write_text(log)
        if code or warnings or token not in scene.read_text():
            raise AssertionError(warnings or log[-1200:])
        pixels = render.file(scene, N, N, 256, 4, args.seed)
        if name == "sequence2":
            package = folder / "captured"
            def ingest(*args):
                result = subprocess.run([ROOT / "br", "ingest", *args], capture_output=True, text=True, timeout=120)
                if result.returncode:
                    raise AssertionError(result.stdout[-1000:] + result.stderr[-1000:])
            ingest("capture", scene.with_suffix(".blend"), package, "--root", folder, "--blender", args.blender)
            for mode, flags in (("snapshot", ["--snapshot-only"]), ("replay", ["--blender", args.blender])):
                path = folder / (mode + ".br")
                ingest("export", package, path, "--report", path.with_suffix(".json"), *flags)
                assert " field " in path.read_text()
                replayed = render.file(path, N, N, 256, 4, args.seed)
                for p, q in zip(pixels, replayed):
                    for a, b in zip(p, q):
                        near(a, b, .001)
        ref = json.loads(scene.with_suffix(".json").read_text())
        if name == "gradient":
            assert ref[0][0] > .85 and ref[N-1][0] < .2
        elif name.startswith("sequence"):
            assert max(p[0] for p in ref) - min(p[0] for p in ref) > .2
            if name == "sequence1":
                first = pixels
            else:
                assert max(abs(p[0]-q[0]) for p, q in zip(first, pixels)) > .1
        elif name == "linked-spot":
            assert " exclude 1" in scene.read_text() and " radius " in scene.read_text()
            assert max(p[0] for i,p in enumerate(ref) if i%N >= N//2) < .01
            assert max(p[0] for p in ref) > .2
        else:
            assert min(p[0] for p in ref) < .6 and max(p[0] for p in ref) > .95
        rmse = math.sqrt(sum((a-b)**2 for p, q in zip(pixels, ref) for a, b in zip(p, q))/(N*N*3))
        print(f"{name} Cycles linear RGB RMSE {rmse:.6f}")
        near(rmse, 0, .025)
def main():
    from cycles_parity import Render
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=7519)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp, Render(args.exe) as render:
        folder = Path(tmp)
        try:
            checks(args, folder, render)
            if args.blender != "none":
                live(args, folder, render)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            dst = tempfile.mkdtemp(prefix=f"medium-fields-{args.seed}-", dir=args.artifacts)
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed),
                                 "--blender", args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"medium-fields: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
