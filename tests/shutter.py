"""Sampled shutter scenes through the public CLI, Blender exporter and Cycles."""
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
CAM = "camera 0 0 2 0 0 0 0 1 0 53.130102354\n"
BASE = CAM + "mat m 0 0 0 emission 1 1 1\nnode m paint attribute 0\nbind m emission_color paint\n"


def split(args, folder, scene, frame, spp):
    from cycles_parity import read_pfm
    # The split is deliberately inside a shutter interval.
    cut = spp // 3
    parts = []
    for start, length in ((0, cut), (cut, spp-cut)):
        out = folder / f"part-{start}.pfm"
        cmd = [args.exe, "--sample-range", start, spp, scene, out, N, N, length, 3, args.seed]
        subprocess.run(list(map(str, cmd)), capture_output=True, check=True, timeout=120)
        parts.append(read_pfm(out, N, N))
    error = max(abs((a*cut + b*(spp-cut))/spp - c) for p, q, r in zip(*parts, frame)
                for a, b, c in zip(p, q, r))
    assert error < 2e-5, error


def public(args, folder, render):
    rng = random.Random(args.seed)
    for steps in (2, 4, 8, 16):
        # Moving camera follows the deformed edge. Distinct corner colors
        # ensure each stratum contributes with the same weight as its pose.
        scene = folder / f"attributes-{steps}.br"
        body = f"shutter {steps}\n" + BASE
        colors = []
        for k in range(steps):
            x = rng.uniform(-2., 2.)
            rgb = tuple(rng.uniform(.01, 1.) for _ in range(3))
            colors.append(rgb)
            attr = " graph_attr" + (" %s %s %s 1" % rgb) * 3
            body += f"stratum {k}\nemit camera {x} 0 2 {x} 0 0 0 1 0 53.130102354\ncopy 1 3\n"
            body += f"emit tri m {x} -4 0 {x+5} -4 0 {x} 4 0{attr}\n"
        scene.write_text(body)
        frame = render.file(scene, N, N, 64, 3, args.seed)
        average = [sum(channel)/steps for channel in zip(*colors)]
        for i, pixel in enumerate(frame):
            expected = average if i % N >= N//2 else (0.,)*3
            assert max(abs(a-b) for a, b in zip(pixel, expected)) < .0001, (i, pixel, expected)
        if steps == 16:
            split(args, folder, scene, frame, 64)
            odd = render.file(scene, N, N, 17, 3, args.seed)
            # floor(i*17/16) assigns one extra sample to the final bin.
            expected = [(16*x+y)/17 for x, y in zip(average, colors[-1])]
            assert max(abs(a-b) for a, b in zip(odd[N//2], expected)) < .0001
            split(args, folder, scene, odd, 17)
    # A complete change of topology, illumination and projection at mid-exposure.
    body = ("shutter 2\n" + CAM + "world 1 .5 .25\nstratum 0\ncopy 0 2\n"
            "stratum 1\ncopy 0 1\nemit orthographic 2\nemit mat m 1 0 0\n"
            "emit patch m 1 -2 -2 0 2 -2 0 2 2 0 -2 2 0\nemit sun 0 0 1 0 3.14159265 0 0\n")
    scene = folder / "switch.br"
    scene.write_text(body)
    for pixel in render.file(scene, 8, 8, 32, 1, args.seed):
        assert max(abs(a-b) for a, b in zip(pixel, (1., .25, .125))) < .001, pixel
    # Readout starts at the top. The bottom scanline samples the end.
    rolling = folder / "rolling.br"
    rolling.write_text(body.replace("shutter 2", "shutter 2 rolling 0 .25 .75"))
    pixels = render.file(rolling, N, N, 32, 1, args.seed)
    for i, pixel in enumerate(pixels):
        expected = (1., 0., 0.) if i // N <= N // 2 else (1., .5, .25)
        assert max(abs(a-b) for a, b in zip(pixel, expected)) < .001, (i, pixel)
    split(args, folder, rolling, pixels, 32)
    for i, bad in enumerate([
            *(body.replace("shutter 2", "shutter 2 rolling " + tail)
              for tail in ("nan .25 .75", "1.1 .25 .75", ".5 .25", ".5 .75 .25", ".5 .25 .75 1")),
            body.replace("shutter 2", "shutter 3"), body.replace("stratum 0", "stratum 1"),
            body.replace("copy 0 2", "copy 0 3"), body.replace("copy 0 2", "copy 0 0"),
            body.replace("copy 0 2", "copy 0 1\ncopy 0 2"), body.replace("copy 0 2", "copy 1 18446744073709551615"),
            body.replace("copy 0 2", "emit shutter 2"), body.replace("copy 0 2", "emit bogus"),
            body.split("stratum 1")[0], body + "emit film_transparent\n", body + "emit film_exposure 2\n",
            body + "emit pixel_aspect 2\n", body + "stratum 2\n"]):
        (folder / f"reject-{i}.br").write_text(bad)
        diagnostic = render.reject(bad, 1, 1, 1, 1, args.seed)
        assert "shutter" in diagnostic or "stratum" in diagnostic, diagnostic
    print(f"shutter seed {args.seed}, {render.calls} CLI cases and split exposure passed")


def create(folder, seed):
    import bpy
    s = bpy.context.scene
    s.world = None
    for ob in list(s.objects):
        if ob != s.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    cam = s.camera
    cam.location, cam.rotation_euler = (0, 0, 2), (0, 0, 0)
    cam.data.lens = cam.data.sensor_width = 36
    r = s.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = N
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    r.use_motion_blur, r.motion_blur_shutter = True, 1
    s.cycles.use_adaptive_sampling = s.cycles.use_denoising = False
    s.cycles.pixel_filter_type = "BOX"
    s.cycles.seed, s.cycles.samples = seed, 256
    s.cycles.sample_clamp_indirect = 0

    def save(name, render=True):
        s.frame_set(2)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))
        if render:
            r.filepath = str(folder / (name + ".exr"))
            bpy.ops.render.render(write_still=True)
            data = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
            (folder / (name + ".json")).write_text(json.dumps([data[i:i+3] for i in range(0, len(data), 4)]))

    # A stationary, rotated mesh must not flicker due to interpolation. A
    # subdivided mesh exercises both transform and deformation motion keys.
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=.63)
    sphere = bpy.context.object
    sphere.rotation_euler = (.2721, .8167, random.Random(seed).uniform(.3, 1.2))
    sphere.scale = (.8534, 1.215, .7611)
    sphere.location = (.0834, -.0471, .1149)
    sphere.modifiers.new("smooth", "SUBSURF").render_levels = 1
    mat = bpy.data.materials.new("Still")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (.7, .3, .1, 1.)
    mat.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.
    sphere.data.materials.append(mat)
    save("still", False)
    bpy.data.objects.remove(sphere, do_unlink=True)

    bpy.ops.mesh.primitive_plane_add(size=.72, location=(-.47, .35, 0))
    panel = bpy.context.object
    panel.cycles.motion_steps = 2
    mat = bpy.data.materials.new("Paint")
    mat.use_nodes = True
    panel.data.materials.append(mat)
    colors = panel.data.color_attributes.new(name="Paint", type="FLOAT_COLOR", domain="CORNER")
    for corner, color in zip(colors.data, ((.8,.1,.2),(.25,.9,.1),(.3,.2,.9),(.1,.8,.8))):
        corner.color = (*color, 1.)
    tree = mat.node_tree
    tree.nodes.clear()
    paint = tree.nodes.new("ShaderNodeVertexColor")
    paint.layer_name = "Paint"
    light = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(paint.outputs["Color"], light.inputs["Color"])
    tree.links.new(light.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    # Authored velocities are local units per second. Decouple their
    # magnitude from the FPS and from the number of object motion keys.
    panel.cycles.motion_steps = 7
    speed = random.Random(seed).uniform(5, 9)
    velocity = panel.data.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
    for point in velocity.data:
        point.vector = (speed, -speed * .5, 0)
    save("velocity")
    panel.cycles.use_motion_blur = False
    save("velocity_off")
    panel.cycles.use_motion_blur = True
    panel.cycles.motion_steps = 2
    panel.data.attributes.remove(velocity)
    panel.shape_key_add(name="Basis")
    key = panel.shape_key_add(name="Fold")
    for pt in key.data:
        pt.co.x += .8 * pt.co.y
        pt.co.z += .35 * pt.co.x
    linked = panel.copy()
    linked.location.x, linked.scale.x = .47, -1
    s.collection.objects.link(linked)
    for frame, value in ((1.5, 0), (2, 1), (2.5, 0)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
        cam.location.y = .16 * value
        cam.keyframe_insert("location", frame=frame)
    save("fold")

    # A single rotating bone influences only one edge of the lower panel.
    bpy.ops.mesh.primitive_plane_add(size=.7, location=(0, -.43, 0))
    lower = bpy.context.object
    lower.data.materials.append(mat)
    colors = lower.data.color_attributes.new(name="Paint", type="FLOAT_COLOR", domain="CORNER")
    for corner in colors.data:
        corner.color = (.8, .2, .6, 1.)
    bpy.ops.object.armature_add(location=(0, -.43, 0))
    rig = bpy.context.object
    bone = rig.pose.bones[0]
    bone.rotation_mode = "XYZ"
    group = lower.vertex_groups.new(name=bone.name)
    group.add([1, 3], 1., "REPLACE")
    lower.modifiers.new("Bend", "ARMATURE").object = rig
    for frame, angle in ((1.5, -1.), (2.5, 1.)):
        bone.rotation_euler.y = angle
        bone.keyframe_insert("rotation_euler", frame=frame)
    curve = r.motion_blur_shutter_curve
    for point, y in zip(curve.curves[0].points, (.05, .525, 1)):
        point.location.y = y
        point.handle_type = "VECTOR"
    curve.update()
    save("armature")
    # The generated coordinates must follow undeformed mesh points even
    # though the linked panels and the rig move independently.
    texture = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(texture.outputs["Generated"], light.inputs["Color"])
    save("generated")
    subdiv = panel.modifiers.new("Subdivide", "SUBSURF")
    subdiv.subdivision_type, subdiv.render_levels = "SIMPLE", 2
    save("rest_topology")
    panel.modifiers.remove(subdiv)
    tree.links.new(paint.outputs["Color"], light.inputs["Color"])

    # Animate camera optics and a linked surface in phase. Cycles can hold
    # shading values at frame time, so compare the integrated public radiance
    # against independent static Blender samples below.
    for ob in (panel, linked, lower):
        ob.cycles.motion_steps = 4
    cam.animation_data_clear()
    cam.location.y = .06
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = 1.
    for frame, value in ((1.5, 0), (2.5, 1)):
        cam.data.lens = 30 + 10 * value
        cam.data.keyframe_insert("lens", frame=frame)
        cam.data.dof.aperture_fstop = .25 + value
        cam.data.dof.keyframe_insert("aperture_fstop", frame=frame)
        light.inputs["Strength"].default_value = .2 + 2 * value
        light.inputs["Strength"].keyframe_insert("default_value", frame=frame)
    save("optics", False)
    r.use_motion_blur = False
    s.cycles.samples = 64
    total = [0.] * (N*N*4)
    for k in range(16):
        # Linear shutter response 0.05 + 0.95*t, analytically inverted.
        t = (math.sqrt(.05**2 + 2*.95*.525*(k+.5)/16)-.05)/.95
        s.frame_set(math.floor(1.5+t), subframe=(1.5+t)%1)
        s.cycles.seed = (seed + 7919*k) % 2147483647
        r.filepath = str(folder / "optics.exr")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        total = [a+b/16 for a, b in zip(total, image.pixels[:])]
        bpy.data.images.remove(image)
    (folder / "optics.json").write_text(json.dumps([total[i:i+3] for i in range(0, len(total), 4)]))
    r.use_motion_blur = True
    # Film settings apply to the integrated image. The exporter must identify
    # animation that cannot be represented by one exposure and alpha policy.
    for frame, value in ((1.5, 0), (2, 1), (2.5, 0)):
        s.cycles.film_exposure = 1. + value
        s.cycles.keyframe_insert("film_exposure", frame=frame)
        r.film_transparent = bool(value)
        r.keyframe_insert("film_transparent", frame=frame)
    save("film", False)

    # A collection instance crosses several cells during a shaped exposure.
    # Its source is outside the scene, so only the animated instance contributes.
    for ob in list(s.objects):
        if ob != cam:
            bpy.data.objects.remove(ob, do_unlink=True)
    s.animation_data_clear()
    cam.data.animation_data_clear()
    cam.data.dof.use_dof = False
    cam.data.lens = 36
    cam.location.y = 0
    r.film_transparent = False
    s.cycles.film_exposure = 1.6
    s.cycles.samples = 512
    bars = bpy.data.collections.new("grid")
    grid = bpy.data.meshes.new("bars")
    verts, faces = [], []
    for x in (-.6, -.2, .2, .6):
        for y in (-.8, -.4, 0, .4, .8):
            i = len(verts)
            verts.extend((x+dx, y+dy, 0) for dx, dy in ((-.09,-.15),(.09,-.15),(.09,.15),(-.09,.15)))
            faces.append((i, i+1, i+2, i+3))
    grid.from_pydata(verts, [], faces)
    source = bpy.data.objects.new("tiles", grid)
    bars.objects.link(source)
    grid.materials.append(mat)
    tree.animation_data_clear()
    tree.links.remove(light.inputs["Color"].links[0])
    light.inputs["Color"].default_value = (1, .5, .25, 1)
    light.inputs["Strength"].default_value = 1
    mover = bpy.data.objects.new("fast", None)
    mover.instance_type, mover.instance_collection = "COLLECTION", bars
    s.collection.objects.link(mover)
    source.cycles.motion_steps = mover.cycles.motion_steps = 4
    for frame, x in ((1.5, -.58), (2.5, .58)):
        mover.location.x = x
        mover.keyframe_insert("location", frame=frame)
    save("fast")
    s.cycles.rolling_shutter_type = "TOP"
    s.cycles.rolling_shutter_duration = .55
    save("rolling")
    s.cycles.rolling_shutter_type = "NONE"
    # A Build modifier changes the visible triangle set. Integrate independent
    # static Cycles snapshots because Cycles itself freezes changing topology.
    build = source.modifiers.new("Reveal", "BUILD")
    build.frame_start, build.frame_duration = 1., 2.
    save("topology", False)
    r.use_motion_blur = False
    s.cycles.samples = 64
    total = [0.] * (N*N*4)
    for k in range(16):
        t = (math.sqrt(.05**2 + 2*.95*.525*(k+.5)/16)-.05)/.95
        s.frame_set(math.floor(1.5+t), subframe=(1.5+t)%1)
        r.filepath = str(folder / "topology.exr")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        total = [a+b/16 for a, b in zip(total, image.pixels[:])]
        bpy.data.images.remove(image)
    (folder / "topology.json").write_text(json.dumps([total[i:i+3] for i in range(0, len(total), 4)]))


def live(args, folder, render):
    def run(label, *cmd, warnings=False):
        proc = subprocess.run([args.blender, "-b", "--factory-startup", "-t", "4",
                               "--python-exit-code", "1", *cmd], capture_output=True, text=True, timeout=240)
        log = proc.stdout + proc.stderr
        (folder / (label+".log")).write_text(log)
        if proc.returncode or (not warnings and "export_blender: warning:" in log):
            raise AssertionError(log[-1600:])
    run("cycles", "-P", __file__, "--", folder, str(args.seed))
    scene = folder / "still.br"
    run("still", scene.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py", "--", scene)
    text = scene.read_text()
    base, *samples = text.split("\nstratum ")
    assert len(samples) == 16 and base.count("\ntri ") > 100
    assert "emit tri " not in text, "stationary geometry drifted during exposure"
    frame = render.file(scene, N, N, 16, 2, args.seed)
    assert max(map(max, frame)) > .6, "stationary mesh disappeared"
    for name in ("velocity", "velocity_off", "fold", "armature", "generated", "rest_topology", "optics"):
        scene = folder / (name + ".br")
        run(name, scene.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py", "--", scene)
        text = scene.read_text()
        assert text.startswith("shutter 16\n") and "graph_attr" in text
        assert text.count("\nstratum ") == 16
        if name == "rest_topology":
            assert text.split("\nstratum ", 1)[0].count("\ntri ") >= 32
        if name == "optics":
            assert len({row for row in text.splitlines() if row.startswith("emit lens ")}) == 16
        frame = render.file(scene, N, N, 256, 3, args.seed)
        ref = json.loads(scene.with_suffix(".json").read_text())
        assert max(map(max, ref)) > .7
        rmse = math.sqrt(sum((a-b)**2 for p, q in zip(frame, ref) for a, b in zip(p, q))/(N*N*3))
        print(f"{name} seed {args.seed} Cycles linear RGB RMSE {rmse:.6f}", flush=True)
        assert rmse < .015, rmse
        if name == "optics":
            split(args, folder, scene, frame, 256)
    for name in ("fast", "rolling", "topology"):
        scene = folder / (name + ".br")
        run(name, scene.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py", "--", scene)
        text = scene.read_text()
        assert (" rolling " in text.splitlines()[0]) == (name == "rolling")
        assert "film_exposure 1.6" in text and text.count("\nstratum ") == 16
        frame = render.file(scene, N, N, 256, 3, args.seed)
        ref = json.loads(scene.with_suffix(".json").read_text())
        rmse = math.sqrt(sum((a-b)**2 for p, q in zip(frame, ref) for a, b in zip(p, q))/(N*N*3))
        print(f"{name} seed {args.seed} Cycles linear RGB RMSE {rmse:.6f}", flush=True)
        assert max(map(max, ref)) > .45 and rmse < (.045 if name == "rolling" else .03), rmse
        if name == "rolling":
            global_ref = json.loads((folder / "fast.json").read_text())
            assert sum(abs(p[0]-q[0]) for p, q in zip(frame, global_ref))/(N*N) > .10
            split(args, folder, scene, frame, 256)
    scene = folder / "film.br"
    report = folder / "film.report.json"
    run("film", scene.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py", "--", scene,
        "--report", report, warnings=True)
    warnings = json.loads(report.read_text())["warnings"]
    for feature in ("film exposure", "film transparency"):
        assert any(f"animated {feature}" in message for message in warnings), warnings
    assert "film_exposure 2\n" in scene.read_text()
    assert "film_transparent\n" in scene.read_text()
    render.file(scene, 4, 4, 16, 2, args.seed)


def main():
    from cycles_parity import Render
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=4573)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp, Render(args.exe) as render:
        folder = Path(tmp)
        try:
            public(args, folder, render)
            if args.blender != "none":
                live(args, folder, render)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"shutter-{args.seed}-")
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed),
                                 "--blender", args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"shutter: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
