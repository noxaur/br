"""Public geometry grammar, analytic coverage and optional Blender Cycles comparison."""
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
N = 24
HEADER = """camera 0 0 2 0 0 0 0 1 0 53.130102354
mat m 0 0 0 emission 1 .5 .25
"""
IDENTITY = "1 0 0 0 0 1 0 0 0 0 1 0"
CARD = "patch m 2 -.5 -2 0 .5 -2 0 .5 2 0 -.5 2 0"
ASSET = "asset card\n" + CARD + "\nendasset\n"


def near(value, expected, tol=2e-5):
    if not abs(value - expected) <= tol:
        raise AssertionError(f"{value} != {expected} within {tol}")


def checks(args, folder, render):
    rng = random.Random(args.seed)

    def image(name, body, spp=16):
        scene = folder / f"{name}.br"
        scene.write_text(HEADER + body + "\n")
        return render.file(scene, N, N, spp, 1, args.seed)

    # The camera covers two world units at z=0. A center pixel spans 2/width.
    width_scene = folder / "pixel-width.br"
    width_scene.write_text(HEADER + """node m w pixel_width
node m rgb combine w w w
bind m emission_color rgb
tri m -4 -4 0 4 -4 0 0 4 0
""")
    for width in (25, 51):
        frame = render.file(width_scene, width, width, 4, 1, args.seed)
        near(frame[len(frame)//2][0], 2/width, .0003)

    # A reflected copy must keep winding and corner attributes paired.
    for i in range(4):
        k = rng.uniform(.2, .85)
        x = rng.uniform(-.35, .35)
        shear = rng.uniform(-.35, .35)
        graph = """node m p attribute 0
bind m emission_color p
"""
        points = [(-2, -2), (2, -2), (0, 2)]
        attrs = [(0, 1, 0, 1), (1, 0, 0, 1), (.25, .5, 1, 1)]

        def tri(pts, colors):
            return "tri m " + " ".join(f"{a} {b} 0" for a, b in pts) + " graph_attr " + " ".join(
                str(c) for rgb in colors for c in rgb)

        local = graph + "asset mesh\n" + tri(points, attrs) + "\nendasset\n"
        transform = f"{-k} {shear} 0 {x} 0 1 0 0 0 0 1 0"
        inst = image(f"instance-{i}", local + "instance mesh " + transform)
        order = [0, 2, 1]
        expected = [(-k*a + shear*b + x, b) for a, b in points]
        flat = image(f"legacy-{i}", graph + tri([expected[j] for j in order], [attrs[j] for j in order]))
        assert max(c[0] for c in flat) > .5
        near(sum(abs(a-b) for p, q in zip(inst, flat) for a, b in zip(p, q)) / len(inst), 0, .0003)

    left = "1 0 0 -.5 0 1 0 0 0 0 1 0"
    right = "1 0 0 .5 0 1 0 0 0 0 1 0"
    panel = image("shared", ASSET + "instance card " + left + "\ninstance card " + right)
    for p in panel:
        near(p[0], 1)
    moving = image("motion", ASSET + "instance card " + left + " motion " + right, 128)
    # The shutter integrates a unit-width strip translating one unit.
    for x in range(N):
        coverage = sum(moving[y*N+x][0] for y in range(N))/N
        near(coverage, 1-abs(2*(x+.5)/N-1), .038)
    # At the midpoint of a half-turn a vertical strip becomes horizontal.
    rotated = image("rotation", ASSET + "instance card " + IDENTITY + " motion -1 0 0 0 0 -1 0 0 0 0 1 0", 1)
    for i, p in enumerate(rotated):
        near(p[0], float(N//4 <= i//N < 3*N//4))
    # A translated patch moves in front of the blocker only with displacement.
    blocker = "mat b 0 0 0\npatch b 0 -3 -3 .1 3 -3 .1 3 3 .1 -3 3 .1\n"
    for d in (0, .5):
        frame = image(f"patch-{d}", blocker + CARD + " displace" + f" {d}"*4)
        near(sum(c[0] for c in frame)/len(frame), 2/3 if d else 0, .002)
    strand = image("strand", "strand m 12 3 0 -2 0 .12 0 0 0 .12 0 2 0 .12", 64)
    near(sum(p[0] for p in strand)/len(strand), .12, .004)
    # A constant strand U must survive tessellation without changing V.
    strand_graph = "node m uv0 uv\nnode m f x uv0\nnode m tint combine f f f\nbind m emission_color tint\n"
    value = rng.uniform(.15, .85)
    shaded = image("strand-u", strand_graph + f"strand m 12 3 0 -2 0 .12 0 0 0 .12 0 2 0 .12 strand_u {value}", 64)
    for before, after in zip(strand, shaded):
        near(after[0], before[0] * value)
    attr_graph = "node m tint attribute 0\nbind m emission_color tint\n"
    colored = image("strand-attr", attr_graph + "strand m 12 3 0 -2 0 .12 0 0 0 .12 0 2 0 .12 strand_attr"
                    + f" {value} .4 .2 1"*3, 64)
    for before, after in zip(strand, colored):
        for channel, gain in zip(after, (value, .4, .2)):
            near(channel, before[0] * gain)
    # Orthogonal rotation and nonuniform scale of a local unit box.
    # The transformed slab is 1.5 units thick in world space.
    medium = "medium -.5 -.5 -.5 .5 .5 .5 0 0 0 1 .25 0 0 0 transform "
    slab = image("volume", "world 1 1 1\n" + medium + "0 0 10 0 0 10 0 0 -1.5 0 0 0")
    for k, p in enumerate(slab):
        x, y = k % N, k // N
        length = 1.5*math.hypot((x+.5)/N-.5, (y+.5)/N-.5, 1.)
        for got, extinction in zip(p, (1, .25, 0)):
            near(got, math.exp(-length*extinction), .003)
    # Clip a bright slab across x=0. A bounding-box approximation lights both halves.
    hull = "medium -3 -3 -.5 3 3 .5 0 0 0 0 0 0 0 0 emission 1 0 0 hull "
    clipped = image("hull", hull + "1 1 0 0 0")
    for i, p in enumerate(clipped):
        if i % N < N//2:
            assert 1 <= p[0] <= 1.23
        else:
            near(p[0], 0.)
    for i, invalid in enumerate([
            "asset empty\nendasset", "asset nested\nasset child", "endasset",
            "asset open\n" + CARD, ASSET + "asset card", "instance missing " + IDENTITY,
            ASSET + "instance card 1 0 0 0", ASSET + "instance card " + IDENTITY + " motion nan",
            "strand m 8 2 0 1 0 1 0 2 0 1 strand_u -1", "strand m 8 2 0 1 0 1 0 2 0 1 strand_u nan",
            "strand m 8 2 0 1 0 1 0 2 0 1 strand_attr 0 1 0 1",
            "strand m 8 2 0 1 0 1 0 2 0 1 strand_attr 0 nan 0 1 1 1 1 1",
            "strand m 1 2 0 1 0 1 0 2 0 1", "strand m 8 2 0 1 0 -1 0 2 0 1",
            CARD.replace("m 2 ", "m 100 "), CARD + " displace 1 1 1 inf", medium + "0 " * 12,
            hull + "0", hull + "257", hull + "1 0 0 0 1", hull + "1 1 1 1 nan"]):
        text = HEADER + invalid + "\n"
        (folder / f"reject-{i}.br").write_text(text)
        render.reject(text, 1, 1, 1, 1, args.seed)
    print(f"geometry seed {args.seed}: {render.calls} public CLI checks passed")


def create(folder, seed):
    import bpy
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
    r.resolution_x = r.resolution_y = N
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.seed, scene.cycles.samples = seed, 256

    def material(name, rgb):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        shader = tree.nodes.new("ShaderNodeEmission")
        shader.inputs["Color"].default_value = (*rgb, 1)
        tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        return mat

    def reference(stem):
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (stem + ".blend")))
        r.filepath = str(folder / (stem + ".exr"))
        bpy.ops.render.render(write_still=True)
        data = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
        (folder / (stem + ".json")).write_text(json.dumps([data[i:i+3] for i in range(0, len(data), 4)]))

    bpy.ops.mesh.primitive_plane_add(size=.6, location=(-.45, .25, 0))
    first = bpy.context.object
    mat = material("panel", (1, .25, .5))
    first.data.materials.append(mat)
    mat.displacement_method = "DISPLACEMENT"
    tree = mat.node_tree
    displace = tree.nodes.new("ShaderNodeDisplacement")
    height = tree.nodes.new("ShaderNodeMath")
    height.operation = "MULTIPLY"
    height.inputs[0].default_value, height.inputs[1].default_value = .5, 1.5
    tree.links.new(height.outputs[0], displace.inputs["Height"])
    displace.inputs["Scale"].default_value = 1
    tree.links.new(displace.outputs[0], tree.get_output_node("CYCLES").inputs["Displacement"])
    mod = first.modifiers.new("Simple", "SUBSURF")
    mod.subdivision_type, mod.render_levels = "SIMPLE", 2
    second = first.copy()
    scene.collection.objects.link(second)
    second.location.x = .45
    second.scale.x = -1
    hair = bpy.data.hair_curves.new("strand")
    hair.add_curves([3])
    hair.attributes.new("radius", "FLOAT", "POINT")
    for i, point in enumerate(hair.points):
        point.position = (-.8 + .8*i, -.5, 0)
        point.radius = .075
    hair.materials.append(material("fiber", (.25, .75, .5)))
    scene.collection.objects.link(bpy.data.objects.new("fiber", hair))
    reference("linked")
    first.location.x = -.75
    first.keyframe_insert("location", frame=1)
    first.location.x = -.15
    first.keyframe_insert("location", frame=2)
    r.use_motion_blur, r.motion_blur_shutter = True, 1
    scene.frame_set(1, subframe=.5)
    reference("animated")
    r.use_motion_blur = False
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    # The emitter's surface visibility is independent of its particle paths.
    bpy.ops.mesh.primitive_plane_add(size=.3, location=(-.6, 0, 0), rotation=(0, math.pi/2, 0))
    emitter = bpy.context.object
    emitter.data.materials.append(material("hidden", (1, 0, 0)))
    emitter.data.materials.append(material("paths", (0, 1, .5)))
    emitter.show_instancer_for_render = False
    bpy.ops.object.particle_system_add()
    settings = emitter.particle_systems[0].settings
    settings.type, settings.count, settings.hair_length = "HAIR", 1, 1.2
    settings.material, settings.render_step = 2, 3
    settings.root_radius, settings.tip_radius, settings.radius_scale = 1, .5, .2
    settings.use_close_tip = False
    r.hair_type = "STRAND"
    reference("particles")
    emitter.scale = (.75,) * 3
    settings.use_close_tip = True
    settings.shape = .6
    reference("taper")
    emitter.scale = (1,) * 3
    settings.use_close_tip = False
    settings.shape = 0
    tree = emitter.data.materials[1].node_tree
    info = tree.nodes.new("ShaderNodeHairInfo")
    tree.links.new(info.outputs["Intercept"], tree.nodes["Emission"].inputs["Color"])
    r.hair_subdiv = 1
    r.hair_type = "STRIP"
    reference("ribbon")
    r.hair_type = "STRAND"
    settings.child_type, settings.rendered_child_count = "SIMPLE", 4
    settings.use_parent_particles = False
    reference("children")
    tree.links.new(info.outputs["Random"], tree.nodes["Emission"].inputs["Color"])
    reference("hair-random")
    for socket, name in (("Length", "length"), ("Thickness", "width"), ("Tangent Normal", "normal")):
        tree.links.new(info.outputs[socket], tree.nodes["Emission"].inputs["Color"])
        reference("hair-" + name)
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CARDINAL"
    ramp.color_ramp.elements.new(.4).color = (1, .2, .4, 1)
    tree.links.new(info.outputs["Intercept"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], tree.nodes["Emission"].inputs["Color"])
    reference("hair-ramp")
    # The general render setting and Cycles curve shape are independent.
    r.hair_type = "STRIP"
    scene.cycles_curves.shape = "THICK"
    tree.links.new(info.outputs["Length"], tree.nodes["Emission"].inputs["Color"])
    reference("hair-thick")
    emitter.modifiers[-1].show_render = False
    reference("disabled")
    bpy.data.objects.remove(emitter, do_unlink=True)
    scene.world = bpy.data.worlds.new("white")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (1, 1, 1, 1)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=.66)
    fog = bpy.data.materials.new("fog")
    fog.use_nodes = True
    bpy.context.object.data.materials.append(fog)
    tree = fog.node_tree
    tree.nodes.clear()
    absorb = tree.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (0, .5, 1, 1)
    absorb.inputs["Density"].default_value = 1
    tree.links.new(absorb.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
    reference("volume")
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    scene.world = None
    bpy.ops.mesh.primitive_plane_add(size=.8)
    plane = bpy.context.object
    mat = material("raised", (.25, .75, .5))
    plane.data.materials.append(mat)
    mat.displacement_method = "DISPLACEMENT"
    tree = mat.node_tree
    out = tree.get_output_node("CYCLES").inputs["Displacement"]
    vector = tree.nodes.new("ShaderNodeVectorDisplacement")
    vector.space = "TANGENT"
    vector.inputs["Vector"].default_value = (.8, .65, .5, 1)
    vector.inputs["Midlevel"].default_value = .5
    vector.inputs["Scale"].default_value = 1
    tree.links.new(vector.outputs[0], out)
    reference("tangent")

    # A height field observed directly through the displaced world Z coordinate.
    plane.scale.x = plane.scale.y = 3
    mod = plane.modifiers.new("Grid", "SUBSURF")
    mod.subdivision_type, mod.render_levels = "SIMPLE", 3
    height = tree.nodes.new("ShaderNodeDisplacement")
    height.inputs["Scale"].default_value = .6
    height.inputs["Midlevel"].default_value = 0
    noise = tree.nodes.new("ShaderNodeTexNoise")
    tree.links.new(noise.outputs["Fac"], height.inputs["Height"])
    tree.links.new(height.outputs[0], out)
    separate = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"], separate.inputs[0])
    tree.links.new(separate.outputs["Z"], tree.nodes.get("Emission").inputs["Color"])
    reference("height")
    mod.use_adaptive_subdivision = True
    mod.adaptive_pixel_size = 2
    scene.cycles.dicing_rate = 1
    camera = scene.camera.copy()
    scene.collection.objects.link(camera)
    scene.cycles.dicing_camera = camera
    for stem, position, scale in (("near", (0, 0, 2), 1), ("far", (0, 0, 16), 1),
                                  ("off", (5, 0, 2), 4), ("full", (5, 0, 2), 1)):
        camera.location = position
        scene.cycles.offscreen_dicing_scale = scale
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (stem + ".blend")))

    # A linear slope is represented exactly by the triangles. Applying it a
    # second time through the bump normal would darken the whole plane.
    mod.use_adaptive_subdivision = False
    scene.cycles.dicing_camera = None
    mat.displacement_method = "BOTH"
    gradient = tree.nodes.new("ShaderNodeTexGradient")
    tree.links.new(gradient.outputs["Fac"], height.inputs["Height"])
    height.inputs["Scale"].default_value = 1.2
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
    tree.links.new(diffuse.outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object.data
    sun.energy, sun.angle = math.pi, 0
    reference("slope")


def live(args, folder, render):
    from portal_mirror import export
    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    (folder / "cycles.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise AssertionError(result.stdout[-800:] + result.stderr[-800:])
    counts = {}
    for name in ("linked", "animated", "volume", "particles", "taper", "children", "hair-random", "hair-length", "hair-width",
                 "hair-normal", "hair-ramp", "hair-thick", "ribbon", "disabled",
                 "tangent", "height", "slope", "near", "far", "off", "full"):
        scene = folder / (name + ".br")
        code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py",
                                     scene.with_suffix(".blend"), scene)
        scene.with_suffix(".log").write_text(log)
        if code or warnings:
            raise AssertionError(warnings or log[-1200:])
        lines = scene.read_text().splitlines()
        if name in ("near", "far", "off", "full"):
            counts[name] = sum(l.startswith("tri ") for l in lines)
            continue
        if name in ("tangent", "height", "slope"):
            assert sum(l.startswith("tri ") for l in lines) == (2 if name == "tangent" else 128)
        elif name.startswith("hair-") or name in ("particles", "taper", "children", "ribbon", "disabled"):
            assert not any(l.startswith("tri ") for l in lines), "hidden emitter exported"
            strands = [l.split() for l in lines if l.startswith("strand ")]
            expected = 4 if name.startswith("hair-") or name == "children" else 1
            assert len(strands) == (0 if name == "disabled" else expected)
            assert all(("ribbon" in row) == (name != "hair-thick") for row in strands)
            if name == "ribbon":
                assert int(strands[0][3]) == 33  # Eight spans subdivided twice.
        elif name == "volume":
            assert any(" hull 80 " in l for l in lines)
        else:
            assert sum(l.startswith("asset ") for l in lines) == 2, "expected shared mesh and strand"
            assert sum(l.startswith("tri ") for l in lines) == 32, "expected render subdivision level two"
            assert sum(l.startswith("instance ") for l in lines) == 3, "missing instance"
            assert any(l.startswith("strand ") for l in lines), "missing curves"
            assert any(" motion " in l for l in lines) == (name == "animated"), "wrong shutter samples"
        pixels = render.file(scene, N, N, 256, 2, args.seed)
        ref = json.loads(scene.with_suffix(".json").read_text())
        if name == "slope":
            near(ref[N*N//2 + N//2][0], 1/math.sqrt(1.25), .005)
        elif name == "height":
            assert max(p[0] for p in ref) - min(p[0] for p in ref) > .1
        elif name == "tangent":
            assert sum((i % N - N/2)*p[1] for i, p in enumerate(ref)) > 100
        elif name.startswith("hair-"):
            assert all(max(map(max, frame)) > .1 for frame in (ref, pixels)), name
        elif name == "disabled":
            assert not any(max(p) for p in ref + list(pixels)), "hidden particle system emitted light"
        elif name == "volume":
            assert min(p[0] for p in ref) < .35 and max(p[0] for p in ref) > .95
        else:
            assert max(p[1] for p in ref) > .65, "Cycles missed strand"
        rmse = math.sqrt(sum((a-b)**2 for p, q in zip(pixels, ref) for a, b in zip(p, q))/(N*N*3))
        print(f"{name} Cycles linear RGB RMSE {rmse:.6f}")
        near(rmse, 0, .035 if name == "animated" else .025)

    assert counts["near"] > counts["far"] > 0, counts
    assert counts["full"] > counts["off"] > 0, counts
    print("Dicing triangle counts", counts)


def main():
    from cycles_parity import Render
    import ribbons
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=8261)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp, Render(args.exe) as render:
        folder = Path(tmp)
        try:
            checks(args, folder, render)
            ribbons.checks(args, folder, render)
            if args.blender != "none":
                live(args, folder, render)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"geometry-{args.seed}-")
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed),
                                 "--blender", args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"geometry: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
