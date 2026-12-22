"""Observable camera, shutter, film and EXR contracts. Live mode renders public synthetic Cycles controls."""
import argparse
import json
import math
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
SIZE = 24
SCENE = """camera 0 0 5 0 0 0 0 1 0 53.13010235
world .1 .2 .3
mat p 0 0 0 emission 1 .5 .25
tri p -1 -1 0 1 -1 0 1 1 0
tri p -1 -1 0 1 1 0 -1 1 0
"""


def create(folder, seed):
    import bpy
    scene = bpy.context.scene
    scene.world = None
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    cam = scene.camera
    cam.location, cam.rotation_euler = (0, 0, 5), (0, 0, 0)
    cam.data.lens = cam.data.sensor_width = 36
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = SIZE
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    r.film_transparent = True
    c = scene.cycles
    c.use_adaptive_sampling = c.use_denoising = False
    c.pixel_filter_type = "BOX"
    c.seed, c.samples = seed, 256
    bpy.ops.mesh.primitive_plane_add(size=2, location=(.45, .25, 0))
    mat = bpy.data.materials.new("panel")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.links.new(tree.nodes.new("ShaderNodeEmission").outputs[0], tree.nodes["Material Output"].inputs[0])
    bpy.context.object.data.materials.append(mat)
    for name, projection in (("ortho", "ORTHO"), ("wide", "ORTHO"), ("exposure", "ORTHO"), ("panorama", "PANO"),
                             ("spherical", "PANO"), ("fisheye", "PANO"), ("lens", "PERSP"),
                             ("blades", "PERSP"), ("moving", "PERSP")):
        c.film_exposure = 1.75 if name == "exposure" else 1.
        r.pixel_aspect_x = 1.5 if name == "wide" else 1.
        cam.data.type = projection
        cam.data.ortho_scale = 4
        cam.data.panorama_type = "FISHEYE_EQUIDISTANT" if name == "fisheye" else "EQUIRECTANGULAR"
        cam.data.dof.use_dof = name in ("lens", "blades", "spherical", "fisheye")
        cam.data.dof.aperture_blades = 5 if name == "blades" else 0
        cam.data.dof.aperture_ratio = 2. if name == "blades" else 1.
        cam.data.dof.aperture_rotation = .4
        cam.data.dof.aperture_fstop = .25
        cam.data.dof.focus_distance = .7
        if name == "moving":
            r.use_motion_blur = True
            r.motion_blur_shutter = 1.
            for frame, x in ((1, -1.), (3, 1.)):
                cam.location.x = x
                cam.keyframe_insert("location", frame=frame)
            scene.frame_set(2)
        r.filepath = str(folder / (name + ".exr"))
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        (folder / (name + ".json")).write_text(json.dumps(image.pixels[:][::4]))


def read_exr(raw):
    """Read public OpenEXR scanline offsets and planar float samples, including row order."""
    assert struct.unpack_from("<II", raw) == (20000630, 2)
    pos, attrs = 8, {}
    while raw[pos]:
        name, kind, _ = raw[pos:].split(b"\0", 2)
        pos += len(name) + len(kind) + 2
        size, = struct.unpack_from("<I", raw, pos)
        attrs[name] = raw[pos+4:pos+4+size]
        pos += 4 + size
    assert attrs[b"compression"] == bytes(1)
    assert struct.unpack("<4i", attrs[b"dataWindow"]) == (0, 0, SIZE-1, SIZE-1)
    channels, description = {}, attrs[b"channels"]
    while description != bytes(1):
        name, rest = description.split(b"\0", 1)
        assert struct.unpack_from("<4i", rest) == (2, 0, 1, 1)
        channels[name.decode()] = []
        description = rest[16:]
    offsets = struct.unpack_from(f"<{SIZE}Q", raw, pos+1)
    for y, start in enumerate(offsets):
        assert struct.unpack_from("<ii", raw, start) == (y, len(channels)*4*SIZE)
        for i, plane in enumerate(channels.values()):
            plane.extend(struct.unpack_from(f"<{SIZE}f", raw, start+8+i*4*SIZE))
    return channels


def check(args, folder):
    def run(cmd, invalid=False):
        cmd = list(map(str, cmd))
        with (folder / "commands.txt").open("a") as f:
            print(shlex.join(cmd), file=f)
        p = subprocess.run(cmd, capture_output=True, text=True)
        if invalid:
            assert p.returncode > 0 and p.stderr, (cmd, p.stderr)
        elif p.returncode:
            raise AssertionError((cmd, p.stdout[-2000:], p.stderr[-2000:]))

    def render(extra="", *flags, spp=32, invalid=False, scene=None, exr=False):
        if scene is None:
            scene = folder / "test.br"
            scene.write_text(SCENE + extra + "\n")
        out = folder / ("result.exr" if exr else "result.pfm")
        out.unlink(missing_ok=True)
        run([args.exe, *flags, scene, out, SIZE, SIZE, spp, 2, args.seed], invalid)
        if invalid:
            assert not out.exists()
            return
        if exr:
            return out.read_bytes()
        magic, shape, scale, body = out.read_bytes().split(b"\n", 3)
        assert (magic, shape, scale) == (b"PF", b"24 24", b"-1.0")
        pixels = struct.unpack("<1728f", body)
        assert all(map(math.isfinite, pixels))
        return pixels

    # A raster-dependent camera response must scale individual radiance
    # samples, preserving unweighted geometry and coverage channels.
    gain = random.Random(args.seed ^ 0xA35).uniform(.25, .85)
    response = f"camera_response 0 1 {gain} 1 0 0 0 -1 0"
    weighted = folder / "response.br"
    weighted.write_text("camera 0 0 1 0 0 0 0 1 0 45 pixel_jitter offset -.5 -.5\n"
                        "world 1 1 1\n" + response + "\n")
    pixels = render(scene=weighted, spp=1)
    for i in range(SIZE*SIZE):
        y, x = divmod(i, SIZE)
        expected = ((x+.5)/SIZE, 1-(y+.5)/SIZE, gain)
        assert math.dist(pixels[3*i:3*i+3], expected) < 2e-6, (i, pixels[3*i:3*i+3], expected)
    assert render(response, "--pass", "normal") == render("", "--pass", "normal")
    for invalid in (response+"\n"+response, "camera_response 1 1 1 0 -2 0 0 0 0", "camera_response 0 0"):
        render(invalid, invalid=True)

    # A rotated Gaussian under an orthographic camera. The degree-one
    # coefficient changes red alone, independent of stochastic coverage.
    theta = random.Random(args.seed ^ 0x5350).uniform(.18, .48)
    c, s = math.cos(theta), math.sin(theta)
    axes = f"{c} {s} 0 {-s} {c} 0"
    harmonics = "1 0 0 0 1 0 0 0 1 " + "0 0 0 "*2 + ".5 0 0 " + "0 0 0 "*13
    splat = folder / "splat.br"
    scene = ("camera 0 0 5 0 0 0 0 1 0 45\northographic 4\nworld 0 0 0\n"
             "mat g 0 0 0 emission 1 1 1\nnode g sh splat_color\nbind g emission_color sh\n"
             f"splat g 0 0 0 .54 .16 .04 {axes} .85 harmonics {harmonics}\n")
    splat.write_text(scene)
    rgb = render(scene=splat, spp=64)
    mass = along = across = 0.
    for i, green in enumerate(rgb[1::3]):
        y, x = divmod(i, SIZE)
        u, v = (x+.5)/SIZE-.5, (y+.5)/SIZE-.5
        mass += green
        along += green*(u*c+v*s)**2
        across += green*(v*c-u*s)**2
        assert abs(rgb[3*i] - green*(1-.488602512)) < 2e-5
    assert 5 < mass < 12 and along > 6*across, (mass, along, across)
    for bad in (scene.replace(axes, "1 0 0 1 0 0"), scene.replace(".54 .16", "0 .16"),
                scene.replace(".85 harmonics", "1.5 harmonics"), scene.rstrip().rsplit(" ", 1)[0]):
        splat.write_text(bad)
        render(scene=splat, invalid=True)
    splat.write_text(scene)

    # With orthographic incidence at the normal, the Burley response
    # relative to Lambert depends only on the sun angle and roughness.
    rough = random.Random(args.seed ^ 0x4255).uniform(.5, .95)
    diffuse = folder / "diffuse.br"
    base = ("camera 0 0 5 0 0 0 0 1 0 45\northographic 2\nworld 0 0 0\n"
            "sun .96 0 .28 0 4 4 4\nmat p .6 .3 .2\n"
            "tri p -4 -4 0 4 -4 0 0 4 0\n")
    diffuse.write_text(base)
    ordinary = sum(render(scene=diffuse, spp=1))
    diffuse.write_text(base + f"node p c color .6 .3 .2\nnode p r value {rough}\n"
                       "node p lobe closure_burley c r\nbind p surface lobe\n")
    actual = sum(render(scene=diffuse, spp=1))
    assert ordinary > 1 and abs(actual/ordinary - (1+(1.28*rough-.5)*.72**5)) < 2e-5, (ordinary, actual)

    # Red and green lights are colocated between parallel diffuse planes.
    # With depth two, a limit of one must reproduce unrestricted sampling.
    # A zero limit must remove only red indirect illumination.
    room = """camera 0 0 1 0 0 0 0 1 0 38
world 0 0 0
mat wall .8 .8 .8
tri wall -12 -12 0 12 -12 0 0 12 0
tri wall -12 -12 2 0 12 2 12 -12 2
"""
    x = random.Random(args.seed).uniform(-.3, .3)
    for clamp in ("", "hit_clamp 5 5\n"):
        frames = []
        for limit in ("", " max_bounces 1", " max_bounces 0"):
            source = folder / f"bounce-{len(frames)}.br"
            source.write_text(room + clamp + f"point {x} 0 1 1 0 0{limit}\npoint {x} 0 1 0 1 0\n")
            frames.append(render(scene=source, spp=64))
        full, one, direct = frames
        assert full == one and direct[1::3] == full[1::3]
        assert sum(direct[::3]) < .95 * sum(full[::3])
        assert min(direct[::3]) > 0 and full[::3] == full[1::3]
    ortho = "orthographic 4"
    mask = [float(6 <= x < 18 and 6 <= y < 18) for y in range(SIZE) for x in range(SIZE)]
    for name, rgb in (("alpha", (1, 1, 1)), ("normal", (0, 0, 1)), ("depth", (5, 5, 5)),
                      ("combined", (1, .5, .25))):
        pixels = render(ortho, "--pass", name, "--transparent")
        assert max(abs(v - mask[i//3]*rgb[i%3]) for i, v in enumerate(pixels)) < 1e-5, name
    assert render(ortho, "--denoise", "--view", "srgb", "--exposure", "1")[0] > .48
    raw = render(ortho, "--multilayer", "--transparent", exr=True)
    channels = read_exr(raw)
    for channel, value in (("Combined.A", 1), ("Combined.R", 1), ("Combined.G", .5), ("Combined.B", .25),
                           ("Normal.X", 0), ("Normal.Y", 0), ("Normal.Z", 1), ("Depth.Z", 5)):
        assert max(abs(x-y*value) for x,y in zip(channels["ViewLayer."+channel], mask)) < 1e-5
    shifted = folder / "shifted.br"
    shifted.write_text(SCENE.replace("53.13010235", "53.13010235 shift 0 .25") + ortho + "\n")
    rgba = read_exr(render("", "--transparent", scene=shifted, exr=True))
    assert rgba["A"] == [float(6 <= x < 18 and 12 <= y < 24) for y in range(SIZE) for x in range(SIZE)]
    assert rgba["R"] == rgba["A"]
    tinted = folder / "tinted.br"
    tinted.write_text(SCENE.replace(" emission 1 .5 .25", "\nnode p c color .25 .5 .75\nbind p transparent_weight c")
                      + ortho + "\n")
    trans = render("", "--pass", "alpha", scene=tinted)
    assert max(abs(x-y*.5) for x,y in zip(trans[::3], mask)) < 1e-5
    # Alpha Threshold sees .7 transparency, but the closure draw competes
    # with .3 times the diffuse albedo. The normal behind the veil is +Z.
    veil = folder / "veil.br"
    veil.write_text(SCENE + ortho + """
mat veil 0 0 0
node veil gray color .5 .5 .5
node veil white color 1 1 1
node veil diffuse closure_diffuse gray
node veil clear closure_transparent white
node veil f value .7
node veil mixed closure_mix f diffuse clear
bind veil surface mixed
tri veil -3 -3 1 3 -3 1 3 3 1
tri veil -3 -3 1 3 3 1 -3 3 1
""")
    z = render("", "--pass", "normal", scene=veil, spp=128)[2::3]
    mean = sum(z) / sum(mask)
    assert abs(mean - .7 / (.7 + .3 * .5)) < .015, mean
    plain = veil.read_text()
    veil.write_text(plain.replace("node veil diffuse closure_diffuse gray",
                                  "node veil rough value .5\nnode veil diffuse closure_oren_nayar gray rough"))
    z = render("", "--pass", "normal", scene=veil, spp=128)[2::3]
    assert abs(sum(z) / sum(mask) - .7 / .85) < .015
    # The .000009 diffuse closure falls below the sampling cutoff.
    veil.write_text(plain.replace("gray color .5 .5 .5", "gray color 1.8e-5 1.8e-5 1.8e-5")
                    .replace("white color 1 1 1", "white color 2.2e-5 2.2e-5 2.2e-5")
                    .replace("f value .7", "f value .5") + "pass_alpha_threshold .999995\n")
    assert render("", "--pass", "normal", scene=veil)[2::3] == tuple(mask)
    # Clamp alpha per channel. The red veil has alpha 2/3, above .6.
    veil.write_text(plain.replace("white color 1 1 1", "white color 2 0 0")
                    .replace("f value .7", "f value .75") + "pass_alpha_threshold .6\n")
    assert min(render("", "--pass", "normal", scene=veil)[2::3]) > .999
    veil.write_text(plain)
    # The veil has alpha .3, so at .25 it writes its own normal everywhere.
    veil.write_text(veil.read_text() + "pass_alpha_threshold .25\n")
    assert min(render("", "--pass", "normal", scene=veil)[2::3]) > .999
    # A faint, noisy silhouette should smooth, while flat areas stay fixed.
    noisy = folder / "noisy.br"
    noisy.write_text(SCENE.replace("1 .5 .25", ".15 .25 .35"))
    raw = render(scene=noisy, spp=2)
    clean = render("", "--denoise", scene=noisy, spp=2)
    assert raw != clean and abs(clean[0]-raw[0]) < 1e-6
    assert render("lens .5 5") == render()
    assert render("lens .5 2") != render()
    pano = render("panorama -180 180 -90 90", "--pass", "alpha", spp=128)[::3]
    assert 3 < sum(pano) < 6 and max(pano) > .6, sum(pano)
    # Project the centered square analytically. In a fisheye its edges
    # curve inward, so bound the projected area by its edge extrema.
    for projection, area in (("fisheye 180", (8, 10)), ("equiangular", (35, 38)),
                             ("cylindrical -90 90 -1 1", (13, 16))):
        frame = render(projection, "--pass", "alpha", spp=128)[::3]
        assert area[0] < sum(frame) < area[1], (projection, sum(frame))
        assert frame[0] == 0 and frame[12*SIZE+12] == 1
    # The four equatorial faces and two poles fill exactly half the film.
    # Only the front face sees the square. Its projected width and height
    # are one fifth of the face dimensions at any uncropped scale.
    scales = [1., random.Random(args.seed).uniform(.65, .95)]
    for scale in scales:
        cross = f"cube_cross {scale}"
        alpha = render(cross, "--pass", "alpha", spp=256)[::3]
        area = SIZE ** 2 / (12 * 25 * scale ** 2)
        assert abs(sum(alpha) - area) < .25, (scale, sum(alpha), area)
        assert all(abs((i % SIZE + .5)*scale/SIZE - .375) < .06
                   for i, a in enumerate(alpha) if a), scale
    pixels = render("cube_cross 1")[::3]
    assert sum(v > .05 for v in pixels) == SIZE ** 2 // 2
    for record in ("cube_cross 0", "cube_cross -1", "cube_cross 1\nmirrorball"):
        render(record, invalid=True)
    # Equivalent radial laws, including a saved near-edge aperture replay.
    # The polynomial gives theta = pi*r/2 on a two-unit square sensor.
    for lens, equivalent in (("mirrorball", "equisolid 360 2 2 .5"),
                              ("fisheye 180", "fisheye_polynomial 180 2 2 0 -1.57079632679 0 0 0")):
        for extra in ("", "\nlens .035 3\nstereo .04 3 .6 1.4"):
            a, b = (render(l + extra, "--pass", "alpha", spp=64) for l in (lens, equivalent))
            assert max(abs(x-y) for x, y in zip(a, b)) <= 1/64, (lens, extra)
            assert max(a) > 0 and min(a) == 0
    for invalid in ("equisolid 180 36 24 0", "stereo .1 -1 0 1", "stereo .1 2 1 .5",
                    "mirrorball\nequisolid 90 36 24 12", "fisheye_polynomial 180 2 2 0 -1 0 0"):
        render(invalid, invalid=True)
    rng = random.Random(args.seed)
    for _ in range(3):
        separation = rng.uniform(.1, .5)
        eyes = [render(f"stereo {sign*separation} 0 -1 -1", "--pass", "alpha")[::3]
                for sign in (-1, 1)]
        centers = [sum((i % SIZE)*x for i, x in enumerate(eye))/sum(eye) for eye in eyes]
        assert abs(centers[0]-centers[1] - 2*separation*SIZE/5) < .25, centers
    for sign in (-1, 1):
        path = folder / f"mirror-{sign}.br"
        path.write_text(SCENE.replace("0 0 5 0 0 0", "1 0 5 1 0 0") + ortho
                        + ("\nmirror_x" if sign < 0 else "") + "\n")
        frame = render("", "--pass", "alpha", scene=path)[::3]
        assert all(x == float(6 <= i//SIZE < 18 and (i%SIZE < 12) == (sign > 0))
                   for i, x in enumerate(frame))
    motion = ortho + "\ncamera_motion -1 0 5 0 0 -1 0 1 0 1 0 5 0 0 -1 0 1 0"
    frame = render(motion, "--pass", "alpha", spp=32)
    a, b = (render(motion, "--sample-range", str(i), "32", "--pass", "alpha", spp=n)
            for i, n in ((0, 11), (11, 21)))
    assert any(.2 < x < .8 for x in frame)
    view = render(motion, "--transparent", "--view", "srgb", spp=32)
    assert max(abs(x-y) for x,y in zip(view[::3], frame[::3])) < 1e-5
    rgba = read_exr(render(motion, "--transparent", "--view", "srgb", spp=32, exr=True))
    green = 1.055 * .5**(1/2.4) - .055
    assert max(abs(g-green*a) for g,a in zip(rgba["G"], rgba["A"])) < 1e-5
    assert max(abs(x-(11*y+21*z)/32) for x, y, z in zip(frame, a, b)) < 1e-5
    rng = random.Random(args.seed)
    for _ in range(4):
        height = rng.uniform(2.2, 6.)
        p = render(f"orthographic {height}", "--pass", "alpha", spp=128)
        assert abs(sum(p[::3])/SIZE**2 - (2/height)**2) < .005
    for bad in ("film_exposure -1", "pixel_aspect 0", "pixel_aspect inf", "lens .1 2 aperture 1.5 1 1", "lens .1 2 aperture 65 1 1", "lens .1 2 aperture 3 0 0", "lens 0 4", "lens nan 1", "panorama -170 160 -95 60", "orthographic -1",
                "fisheye 0", "fisheye 361", "cylindrical 0 0 -1 1", "cylindrical -90 90 1 -1",
                "equiangular\nfisheye 180", "mirror_x\nmirror_x", "camera_motion 0 0 1", "orthographic 2\npanorama -180 180 -90 90", "lens 1 2\nlens 1 2"):
        render(bad, invalid=True)
    # kernel/camera/camera.h: Clip End is a camera depth for perspective and orthographic views, so the
    # whole plane at depth 5 is kept by 5.01 even where the rays are 1.2 times longer, and gone at 4.99.
    plane = render("", "--pass", "alpha")
    for view in ("", "orthographic 2\n"):
        kept = render(view + "clip_end 5.01", "--pass", "alpha")
        assert kept == render(view.strip(), "--pass", "alpha"), view
        assert max(render(view + "clip_end 4.99", "--pass", "alpha")) == 0, view
        world = render(view + "clip_end 4.99")
        assert max(abs(v - (.1, .2, .3)[i % 3]) for i, v in enumerate(world)) < 1e-6, view
    assert max(plane) == 1
    # A record past the plane changes nothing; an invalid or repeated one is refused.
    assert render("clip_end 1e6") == render("")
    for bad in ("clip_end 0", "clip_end -1", "clip_end nan", "clip_end 5\nclip_end 6"):
        render(bad, invalid=True)
    # blender/camera.cpp: fewer than three blades is a circular aperture (B21), whatever the rotation.
    circle = render("lens .1 2", spp=16)
    for blades in (1, 2):
        assert render("lens .1 2 aperture %d .7 1" % blades, spp=16) == circle, blades
    render("", "--pass", "unknown", invalid=True)
    render("", "--multilayer", invalid=True)
    if args.blender == "none":
        return
    cmd = [args.blender, "-b", "-Y", "--factory-startup", "-t", "4", "--python-exit-code", "1"]
    run([*cmd, "-P", __file__, "--", folder, args.seed])
    for name, token in (("ortho", "orthographic"), ("wide", "pixel_aspect"), ("exposure", "film_exposure"), ("panorama", "panorama"),
                        ("spherical", "lens"), ("fisheye", "lens"), ("lens", "lens"), ("blades", "lens"), ("moving", "camera_motion")):
        scene = folder / (name + ".br")
        run([*cmd, scene.with_suffix(".blend"), "-P", ROOT / "tools/export_blender.py", "--", scene])
        assert "\n" + token + " " in scene.read_text() and "\nfilm_transparent\n" in scene.read_text()
        ref = json.loads(scene.with_suffix(".json").read_text())
        got = render(scene=scene, spp=256)[::3]
        rmse = math.sqrt(sum((a-b)**2 for a, b in zip(got, ref, strict=True))/len(got))
        if name in {"spherical", "fisheye"}:
            pinhole = folder / (name + "-pinhole.br")
            pinhole.write_text("".join(line for line in scene.read_text().splitlines(True) if not line.startswith("lens ")))
            sharp = render(scene=pinhole, spp=256)[::3]
            assert sum((a-b)**2 for a, b in zip(sharp, ref)) > 4 * len(ref) * rmse**2
        print(f"{name} seed={args.seed} linear RMSE={rmse:.6f}", flush=True)
        assert sum(ref) > 2 and rmse < .025 and abs(sum(got)/sum(ref)-1) < .08, (name, sum(got), sum(ref))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=6203)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--artifacts", default=os.environ.get("ARTIFACTS") or "build/blackbox-failures")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            check(args, Path(tmp))
        except Exception:
            Path(args.artifacts).mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"camera-film-{args.seed}-")
            shutil.copytree(tmp, dst, dirs_exist_ok=True)
            print("Replay", shlex.join([sys.executable, *sys.argv, "--seed", str(args.seed)]), "saved", dst)
            raise


if __name__ == "__main__":
    if "--" in sys.argv:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
