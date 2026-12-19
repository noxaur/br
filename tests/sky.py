"""Public black-box checks of Sky Texture worlds: the sky as radiance per direction and its Sun disc.

Usage: python3 tests/sky.py RENDERER [--exporter PATH] [--blender EXE|none] [--corpus DIR] [--cases N] [--seed S]

RENDERER is build/br, build/br-cuda or build/br-metal. Two parts:

1. Renderer properties (no Blender). Seeded random `sun ... disc` records in a black world:
   - a camera sees, inside the disc, the uniform disk radiance times the documented gradient between the
     bottom and top colours and the limb darkening, and nothing at or below the horizon elevation or
     outside the disc;
   - that image integrates to the same flux as the documented profile;
   - a diffuse floor under the same Sun has radiance albedo / pi times the profile's cosine-weighted flux,
     also when the horizon cuts the disc;
   - `nocamera` hides the disc from the camera and leaves the floor unchanged;
   - `environment NAME poles` shows the top and bottom texture rows at the zenith and nadir, where the
     default filter blends them;
   - malformed `disc` and `poles` records are rejected with a diagnostic and no image.
   A failure prints its seed; replay it with --seed S --cases 1.
2. Live Cycles (needs Blender, or pass --blender none to skip it explicitly). Sky Texture worlds are built
   in Blender, rendered by Cycles with two seeds, exported by the exporter and rendered by RENDERER:
   - the settings of the public texture/sky_single_default and sky_single_increased_disc_ozone scenes, then
     seeded random Sun elevation, rotation, size, intensity, altitude and densities for every sky model the
     Blender build offers, directly into the World Output or through a Background with a Strength;
   - four views of each world alone: at the Sun, along the horizon, up and down. Smooth pixels and 4 x 4
     pixel blocks (which carry the Sun's flux and the horizon) must match Cycles within 2% plus three times
     the seed-to-seed difference of each renderer;
   - a diffuse floor lit by each world, and the same floor with the world hidden from the camera;
   - a Sky Texture with a Mapping on its Vector must produce an exporter warning, not a sky;
   - with --corpus DIR (default build/corpus/cache/blender/texture, skipped with a note when absent) the two
     public scenes themselves: the export has no warning, and every pixel where Cycles sees only the world
     (its render does not change when the meshes are removed) matches Cycles.
   No rendered camera image is ever used as an input: both renderers evaluate the exported world.
"""
import argparse
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render

ROOT = Path(__file__).resolve().parents[1]
W, H = 48, 36
HFOV = math.radians(30)
VFOV = 2 * math.degrees(math.atan(math.tan(HFOV / 2) * H / W))
PUBLIC = ("sky_single_default", "sky_single_increased_disc_ozone")


def normalize(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def camera_basis(forward):
    up_hint = [0, 0, 1] if abs(forward[2]) < .95 else [0, 1, 0]
    right = normalize(cross(forward, up_hint))
    return right, cross(right, forward)


def film_direction(x, y, forward, right, up):
    """Unit direction through film position (x, y) in pixels. PFM row 0 is the bottom of the film."""
    t = math.tan(HFOV / 2)
    a = (x / W * 2 - 1) * t
    b = (y / H * 2 - 1) * t * H / W
    return normalize([f + a * r + b * u for f, r, u in zip(forward, right, up)])


def pixel_solid_angle(i):
    s = 2 * math.tan(HFOV / 2) / W
    x = (i % W + .5 - W / 2) * s
    y = (i // W + .5 - H / 2) * s
    return s * s / (1 + x * x + y * y) ** 1.5


def fmt(*values):
    return " ".join(f"{v:.9g}" for v in values)


def profile(d, sun, angle, bottom, top, horizon):
    """The documented `disc` factor on the uniform disk radiance toward unit d, or None outside the disk."""
    off = math.acos(max(-1., min(1., dot(d, sun))))
    if off >= angle / 2:
        return None
    elevation = math.asin(max(-1., min(1., d[2])))
    if elevation <= horizon:
        return [0., 0., 0.]
    limb = 1 - .6 * (1 - math.sqrt(max(0., 1 - (2 * off / angle) ** 2)))
    y = (elevation - math.asin(sun[2])) / angle + .5
    return [max(0., b + (t - b) * y) * limb for b, t in zip(bottom, top)]


def profile_flux(sun, angle, bottom, top, horizon, normal=None, steps=160):
    """Integral of the factor over the disk, weighted by max(0, d . normal) when a normal is given."""
    right, up = camera_basis(sun)
    total = [0., 0., 0.]
    for i in range(steps):
        a = (i + .5) / steps * angle / 2
        ring = math.sin(a) * (angle / 2 / steps) * (2 * math.pi / steps)
        for j in range(steps):
            p = (j + .5) / steps * 2 * math.pi
            d = normalize([s * math.cos(a) + (r * math.cos(p) + u * math.sin(p)) * math.sin(a)
                           for s, r, u in zip(sun, right, up)])
            value = profile(d, sun, angle, bottom, top, horizon)
            weight = ring * (max(0., dot(d, normal)) if normal else 1.)
            for c in range(3):
                total[c] += value[c] * weight
    return total


def disc_case(rng, low=False):
    angle = rng.uniform(.12, .3)
    elevation = rng.uniform(.3, 1.) if low else rng.uniform(-.6, .9)
    azimuth = rng.uniform(0, 2 * math.pi)
    sun = [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
    energy = rng.uniform(.5, 4)
    bottom = [rng.uniform(0, 1.2) for _ in range(3)]
    top = [rng.uniform(.2, 1.5) for _ in range(3)]
    horizon = elevation + rng.uniform(-.3, .3) * angle if rng.random() < .6 else -2.
    record = f"sun {fmt(*sun)} {angle:.9g} {fmt(energy, energy, energy)} disc {fmt(*bottom, *top, horizon)}"
    return sun, angle, energy, bottom, top, horizon, record


def disc_seen(render, rng, seed, label):
    sun, angle, energy, bottom, top, horizon, record = disc_case(rng)
    right, up = camera_basis(sun)
    room = math.radians(VFOV) / 2 - angle / 2 - 2 * HFOV / W
    ox, oy = rng.uniform(-room, room), rng.uniform(-room, room)
    forward = normalize([s - math.tan(ox) * r - math.tan(oy) * u for s, r, u in zip(sun, right, up)])
    right, up = camera_basis(forward)
    head = f"camera 0 0 0 {fmt(*forward)} {fmt(*up)} {VFOV:.9g}\nworld 0 0 0\n"
    pixels = render(head + record + "\n", W, H, 256, 1, seed)
    radiance = energy / (math.pi * math.sin(angle / 2) ** 2)
    failures, inside, outside, cut = [], 0, 0, 0
    margin = 2 * HFOV / W
    for i, p in enumerate(pixels):
        centre = film_direction(i % W + .5, i // W + .5, forward, right, up)
        off = math.acos(max(-1., min(1., dot(centre, sun))))
        gap = math.asin(max(-1., min(1., centre[2]))) - horizon
        if off > angle / 2 + margin or gap < -margin:
            outside += 1
            cut += off < angle / 2
            if any(p):
                failures.append(f"{label}: pixel {i} outside the disc or below its horizon is {p}, expected black")
                break
        elif off < angle / 2 - margin and gap > margin:
            inside += 1
            samples = [profile(film_direction(i % W + (a + .5) / 4, i // W + (b + .5) / 4, forward, right, up),
                               sun, angle, bottom, top, horizon) for a in range(4) for b in range(4)]
            expected = [radiance * sum(s[c] for s in samples) / 16 for c in range(3)]
            if any(abs(p[c] - expected[c]) > .02 * expected[c] + .004 * radiance for c in range(3)):
                failures.append(f"{label}: pixel {i} inside the disc is {p}, expected {expected}")
                break
    if not inside or not outside:
        failures.append(f"{label}: test geometry has {inside} interior and {outside} exterior pixels")
    flux = [radiance * v for v in profile_flux(sun, angle, bottom, top, horizon)]
    got = [sum(p[c] * pixel_solid_angle(i) for i, p in enumerate(pixels)) for c in range(3)]
    if any(abs(got[c] - flux[c]) > .02 * flux[c] + 1e-3 * max(flux) for c in range(3)):
        failures.append(f"{label}: the disc image integrates to {got}, its profile to {flux}")
    hidden = render(head + record + " nocamera\n", W, H, 16, 1, seed)
    if any(any(p) for p in hidden):
        failures.append(f"{label}: nocamera left the disc visible to the camera")
    return failures


def disc_floor(render, rng, seed, label):
    sun, angle, energy, bottom, top, horizon, record = disc_case(rng, low=True)
    albedo = [rng.uniform(.2, .9) for _ in range(3)]
    view = rng.uniform(0, 2 * math.pi)
    eye, target = [0, 0, 3], [4 * math.cos(view), 4 * math.sin(view), 0]
    forward = normalize([t - e for t, e in zip(target, eye)])
    right, up = camera_basis(forward)
    head = (f"camera {fmt(*eye)} {fmt(*target)} {fmt(*up)} {VFOV:.9g}\nworld 0 0 0\nmat floor {fmt(*albedo)}\n"
            "tri floor -100 -100 0 100 -100 0 100 100 0\ntri floor -100 -100 0 100 100 0 -100 100 0\n")
    radiance = energy / (math.pi * math.sin(angle / 2) ** 2)
    flux = profile_flux(sun, angle, bottom, top, horizon, normal=[0, 0, 1])
    expected = [a / math.pi * radiance * v for a, v in zip(albedo, flux)]
    floor = [i for i in range(W * H) if film_direction(i % W + .5, i // W + .5, forward, right, up)[2] < -.05]
    if not floor:
        return [f"{label}: camera sees no floor"]
    failures = []
    images = [render(head + record + suffix + "\n", W, H, 256, 1, seed) for suffix in ("", " nocamera")]
    for name, pixels in zip(("floor", "nocamera floor"), images):
        mean = [sum(pixels[i][c] for i in floor) / len(floor) for c in range(3)]
        if any(abs(mean[c] - expected[c]) > .015 * expected[c] + 2e-3 * max(expected) + 1e-6 for c in range(3)):
            failures.append(f"{label}: {name} radiance is {mean}, the disc profile gives {expected}")
    return failures


def texture(name, rows):
    """A linear texture record; rows from the bottom, each a list of RGB triples."""
    import struct
    return (f"tex {name} {len(rows[0])} {len(rows)} linear\n"
            + "".join("row " + b"".join(struct.pack(">fff", *p) for p in row).hex() + "\n" for row in rows))


def poles(render, rng, seed, label):
    low = [rng.uniform(.05, .45) for _ in range(3)]
    high = [rng.uniform(.55, 1) for _ in range(3)]
    gain = rng.uniform(.5, 3)
    tex = texture("sky", [[low] * 4, [high] * 4])
    failures = []
    for direction, row, other in (([0, 0, 1], high, low), ([0, 0, -1], low, high)):
        head = f"camera 0 0 0 {fmt(*direction)} 0 1 0 {VFOV:.9g}\n" + tex
        clamped = render(head + f"world {fmt(gain, gain, gain)} environment sky poles\n", W, H, 16, 1, seed)
        expected = [gain * v for v in row]
        for i, p in enumerate(clamped):
            if any(abs(p[c] - expected[c]) > 1e-4 * expected[c] for c in range(3)):
                failures.append(f"{label}: with poles, pixel {i} toward z={direction[2]} is {p}, expected the "
                                f"pole row {expected}")
                break
        wrapped = render(head + f"world {fmt(gain, gain, gain)} environment sky\n", W, H, 16, 1, seed)
        centre = wrapped[(H // 2) * W + W // 2]
        blend = [gain * (a + b) / 2 for a, b in zip(row, other)]
        if any(abs(centre[c] - blend[c]) > .03 * blend[c] for c in range(3)):
            failures.append(f"{label}: without poles the pole toward z={direction[2]} is {centre}, expected the "
                            f"wrapped blend {blend}")
    return failures


def rejections(render):
    head = "camera 0 0 0 0 1 0 0 0 1 30\nworld 0 0 0\n"
    sun = "sun 0 1 0 0.2 1 1 1"
    tex = texture("sky", [[[.5, .5, .5]] * 2] * 2)
    bad = {
        "disc on a zero-angle Sun": head + "sun 0 1 0 0 1 1 1 disc 1 1 1 1 1 1 -2\n",
        "disc without numbers": head + sun + " disc\n",
        "disc with six numbers": head + sun + " disc 1 1 1 1 1 1\n",
        "disc with a non-finite colour": head + sun + " disc nan 1 1 1 1 1 -2\n",
        "disc with an infinite colour": head + sun + " disc 1 1 1 inf 1 1 -2\n",
        "disc with a non-finite horizon": head + sun + " disc 1 1 1 1 1 1 nan\n",
        "disc with a horizon outside [-2, 2]": head + sun + " disc 1 1 1 1 1 1 3\n",
        "disc after the visibility flags": head + sun + " nocamera disc 1 1 1 1 1 1 -2\n",
        "disc twice": head + sun + " disc 1 1 1 1 1 1 -2 disc 1 1 1 1 1 1 -2\n",
        "poles without an environment": "camera 0 0 0 0 1 0 0 0 1 30\nworld 1 1 1 poles\n",
        "poles twice": "camera 0 0 0 0 1 0 0 0 1 30\n" + tex + "world 1 1 1 environment sky poles poles\n",
        "poles before mapping": ("camera 0 0 0 0 1 0 0 0 1 30\n" + tex
                                 + "world 1 1 1 environment sky poles mapping 0 1 0 0 1 0 0 0 0 0 1 0\n"),
    }
    failures = []
    for name, scene in bad.items():
        try:
            render.reject(scene, 8, 8, 1, 1, 1)
        except AssertionError as error:
            failures.append(f"{name}: {error}")
    return failures


def renderer_properties(render, seed, cases):
    failures = rejections(render)
    for k in range(cases):
        case_seed = seed + k
        for name, check in (("disc", disc_seen), ("floor", disc_floor), ("poles", poles)):
            label = f"{name} seed {case_seed}"
            try:
                failures += check(render, random.Random(f"{name}-{case_seed}"), case_seed, label)
            except AssertionError as error:
                failures.append(f"{label}: {error}")
    return failures


BLENDER_SCENE = r'''
import bpy, json, math, sys
from mathutils import Vector
spec, folder = sys.argv[sys.argv.index("--") + 1:]
spec = json.load(open(spec))
W, H = spec["size"]


def settings(sc, spp):
    r, c = sc.render, sc.cycles
    r.engine, c.device = "CYCLES", "CPU"
    c.samples, c.use_adaptive_sampling, c.use_denoising = spp, False, False
    c.pixel_filter_type = "BOX"
    c.max_bounces = spec["depth"] - 1
    c.sample_clamp_direct = c.sample_clamp_indirect = 0
    r.use_compositing = r.use_sequencer = r.use_border = False
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth, r.image_settings.color_mode = "32", "RGB"


def shoot(sc, name, seeds=(3, 4)):
    out = []
    for seed in seeds:
        sc.cycles.seed = seed
        sc.render.filepath = "%s/%s-%d.exr" % (folder, name, seed)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(sc.render.filepath, check_existing=False)
        px, ch = list(image.pixels), image.channels
        w, h = image.size
        out.append([px[i*ch:i*ch+3] for i in range(w * h)])  # bottom row first, as in PFM
        bpy.data.images.remove(image)
    return out


result = {}
if "blend" in spec:
    # A public scene: as it is, then with every mesh removed so only its world remains.
    bpy.ops.wm.open_mainfile(filepath=spec["blend"])
    sc = bpy.context.scene
    scale = spec["size"][0] / max(sc.render.resolution_x, sc.render.resolution_y)
    sc.render.resolution_x = round(sc.render.resolution_x * scale)
    sc.render.resolution_y = round(sc.render.resolution_y * scale)
    sc.render.resolution_percentage = 100
    settings(sc, spec["spp"])
    result["size"] = [sc.render.resolution_x, sc.render.resolution_y]
    bpy.ops.wm.save_as_mainfile(filepath=folder + "/full.blend", copy=True)
    result["full"] = shoot(sc, "full")
    for ob in [o for o in bpy.data.objects if o.type == "MESH"]:
        bpy.data.objects.remove(ob, do_unlink=True)
    result["world"] = shoot(sc, "world")
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    settings(sc, spec["spp"])
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    output = nt.nodes.new("ShaderNodeOutputWorld")
    sky = nt.nodes.new("ShaderNodeTexSky")
    models = [e.identifier for e in sky.bl_rna.properties["sky_type"].enum_items]
    result["models"] = models
    wanted = spec["sky"].pop("sky_type", None)
    if wanted is not None:
        sky.sky_type = models[wanted % len(models)] if isinstance(wanted, int) else wanted
    for key, value in spec["sky"].items():
        if hasattr(sky, key):
            setattr(sky, key, value)
    result["sky_type"] = sky.sky_type
    result["node"] = [sky.sun_elevation, sky.sun_rotation, sky.sun_size, bool(getattr(sky, "sun_disc", False))]
    if spec.get("strength") is None:
        nt.links.new(sky.outputs["Color"], output.inputs["Surface"])
    else:
        background = nt.nodes.new("ShaderNodeBackground")
        background.inputs["Strength"].default_value = spec["strength"]
        nt.links.new(sky.outputs["Color"], background.inputs["Color"])
        nt.links.new(background.outputs["Background"], output.inputs["Surface"])
    if spec.get("mapping"):
        mapping = nt.nodes.new("ShaderNodeMapping")
        coords = nt.nodes.new("ShaderNodeTexCoord")
        mapping.inputs["Rotation"].default_value = (0.3, 0, 0.5)
        nt.links.new(coords.outputs[spec.get("coordinates", "Generated")], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], sky.inputs[0])
    world.cycles_visibility.camera = not spec.get("hidden")
    if spec.get("floor"):
        mesh = bpy.data.meshes.new("Floor")
        mesh.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
        floor = bpy.data.objects.new("Floor", mesh)
        sc.collection.objects.link(floor)
        material = bpy.data.materials.new("floor")
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Color"].default_value = (*spec["floor"], 1)
        diffuse.inputs["Roughness"].default_value = 0
        tree.links.new(diffuse.outputs["BSDF"], out.inputs["Surface"])
        mesh.materials.append(material)
    for name, (eye, look) in spec["views"].items():
        data = bpy.data.cameras.new(name)
        camera = bpy.data.objects.new(name, data)
        sc.collection.objects.link(camera)
        camera.location = eye
        camera.rotation_euler = Vector(look).to_track_quat("-Z", "Y").to_euler()
        data.sensor_fit, data.angle = "HORIZONTAL", spec["hfov"]
        sc.camera = camera
        bpy.ops.wm.save_as_mainfile(filepath="%s/%s.blend" % (folder, name), copy=True)
        if spec.get("render", True):
            result[name] = shoot(sc, name)
json.dump(result, open(folder + "/result.json", "w"))
'''

LIVE_SPP, BLOCK, DEPTH = 1024, 4, 4


def compare(label, images, runs, width, height, keep=None):
    """Smooth pixels one by one and BLOCK x BLOCK blocks, which also carry the Sun's flux and the horizon,
    against the first Cycles seed. The second seed of each renderer measures its noise. keep selects pixels."""
    ref, other = runs
    got, again = images
    scale = max(max(p) for p in ref) or 1.
    keep = keep if keep is not None else [True] * (width * height)

    def around(i):
        x, y = i % width, i // width
        return [min(max(y + dy, 0), height - 1) * width + min(max(x + dx, 0), width - 1)
                for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

    smooth = 0
    for i in range(width * height):
        near = [sum(ref[j]) for j in around(i)]
        if not all(keep[j] for j in around(i)) or max(near) > 1.25 * min(near) + 1e-4 * scale:
            continue
        smooth += 1
        for c in range(3):
            limit = (.02 * ref[i][c] + 2e-4 * scale + 3 * abs(ref[i][c] - other[i][c])
                     + 3 * abs(got[i][c] - again[i][c]))
            if abs(got[i][c] - ref[i][c]) > limit:
                return [f"{label}: pixel ({i % width},{i // width}) channel {c} is {got[i][c]:.5g}, Cycles "
                        f"{ref[i][c]:.5g} (limit {limit:.3g})"]
    blocks = 0
    for by in range(height // BLOCK):
        for bx in range(width // BLOCK):
            cells = [(by * BLOCK + y) * width + bx * BLOCK + x for y in range(BLOCK) for x in range(BLOCK)]
            if not all(keep[j] for j in cells):
                continue
            blocks += 1
            for c in range(3):
                a, b, o, e = (sum(image[j][c] for j in cells) / len(cells) for image in (got, ref, other, again))
                limit = .02 * b + 2e-4 * scale + 3 * abs(b - o) + 3 * abs(a - e)
                if abs(a - b) > limit:
                    return [f"{label}: block ({bx},{by}) channel {c} is {a:.5g}, Cycles {b:.5g} (limit {limit:.3g})"]
    if not blocks or (keep.count(True) == len(keep) and not smooth):
        return [f"{label}: nothing to compare ({smooth} smooth pixels, {blocks} blocks)"]
    return []


def sky_cases(seed, cases):
    out = [("public default", dict(sky_type="SINGLE_SCATTERING", sun_disc=True, sun_size=0.009512044489383698,
                                   sun_intensity=1.0, sun_elevation=0.03490658476948738,
                                   sun_rotation=-0.5061454772949219), None),
           ("public increased disc and ozone", dict(sky_type="SINGLE_SCATTERING", sun_disc=True,
                                                    sun_size=0.6535385251045227, sun_intensity=5.0,
                                                    sun_elevation=0.03490658476948738,
                                                    sun_rotation=-0.5061454772949219, ozone_density=5.0), None)]
    for k in range(cases):
        rng = random.Random(f"sky-{seed + k}")
        sky = dict(sky_type=k, sun_disc=rng.random() < .8, sun_size=math.exp(rng.uniform(math.log(.02), math.log(.5))),
                   sun_intensity=rng.uniform(.3, 3), sun_elevation=rng.uniform(.03, 1.1),
                   sun_rotation=rng.uniform(-math.pi, math.pi), altitude=rng.uniform(0, 3000),
                   air_density=rng.uniform(.3, 3), aerosol_density=rng.uniform(.3, 3),
                   ozone_density=rng.uniform(.3, 3), turbidity=rng.uniform(2, 6), ground_albedo=rng.uniform(0, 1))
        out.append((f"sky seed {seed + k}", sky, rng.choice((None, rng.uniform(.3, 3)))))
    return out


def blender(exe, *args):
    return subprocess.run([exe, "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", *map(str, args)],
                          capture_output=True, text=True, timeout=900)


def export(exe, exporter, blend, scene):
    proc = blender(exe, blend, "--python", exporter, "--", scene)
    log = proc.stdout + proc.stderr
    if proc.returncode or not Path(scene).exists():
        raise AssertionError(f"exporter failed: {log[-800:]}")
    return [line for line in log.splitlines() if "export_blender: warning" in line]


def records(scene, kind):
    with open(scene, encoding="utf-8") as stream:
        return [line.rstrip("\n") for line in stream if line.startswith(kind + " ")]


def live_world(render, exe, exporter, tmp, label, sky, strength):
    """One Sky Texture world against Cycles: four views of it alone and a floor it lights."""
    script = tmp / "scene.py"
    script.write_text(BLENDER_SCENE)
    failures = []
    elevation, rotation = sky["sun_elevation"], sky["sun_rotation"]
    sun = [math.cos(elevation) * math.sin(rotation), math.cos(elevation) * math.cos(rotation), math.sin(elevation)]
    side = [math.cos(rotation + 2.), -math.sin(rotation + 2.), 0.]
    near = normalize([s + .08 * a for s, a in zip(sun, side)])
    views = {"sun": near if abs(near[2]) < .9 else [side[0], side[1], .3],
             "horizon": [side[0], side[1], .02],
             "up": normalize([-side[1] * .6, side[0] * .6, .8]),
             "down": normalize([-side[0], -side[1], -.4])}
    albedo = [.8, .55, .3]
    jobs = (("dome", dict(views={k: ([0, 0, 0], v) for k, v in views.items()})),
            ("lit", dict(views={"floor": ([0, 0, 4], [.02, .01, -1])}, floor=albedo)),
            ("hidden", dict(views={"dark": ([0, 0, 0], views["horizon"]), "unseen": ([0, 0, 4], [.02, .01, -1])},
                            floor=albedo, hidden=True)))
    disc = None
    for job, extra in jobs:
        folder = tmp / f"{abs(hash(label)) % 10**8}-{job}"
        folder.mkdir()
        spec = dict(size=[W, H], spp=LIVE_SPP, depth=DEPTH, hfov=HFOV, sky=dict(sky), strength=strength, **extra)
        (folder / "spec.json").write_text(json.dumps(spec))
        proc = blender(exe, "--python", script, "--", folder / "spec.json", folder)
        if proc.returncode:
            return [f"{label}: Cycles scene failed: {(proc.stdout + proc.stderr)[-800:]}"]
        result = json.loads((folder / "result.json").read_text())
        disc = result["node"][3] and "SCATTERING" in result["sky_type"]
        where = f"{label} ({result['sky_type']})"
        for name in extra["views"]:
            scene = folder / f"{name}.br"
            try:
                warnings = export(exe, exporter, folder / f"{name}.blend", scene)
                if warnings:
                    failures.append(f"{where} {name}: exporter warned: {'; '.join(warnings)}")
                world = records(scene, "world")
                if len(world) != 1 or not world[0].endswith(" environment sky poles"):
                    failures.append(f"{where} {name}: expected one world record with a baked sky, got {world}")
                suns = [line for line in records(scene, "sun") if " disc " in line]
                if name in ("sun", "floor") and disc and sky.get("sun_elevation", 0) > .02 and len(suns) != 1:
                    failures.append(f"{where} {name}: expected one sun record with a disc, got {len(suns)}")
                if suns and extra.get("hidden") and " nocamera" not in suns[0]:
                    failures.append(f"{where} {name}: the Sun of a world hidden from the camera lacks nocamera")
                got, again = (render.file(scene, W, H, LIVE_SPP, DEPTH, seed) for seed in (17, 18))
                runs = [[tuple(p) for p in run] for run in result[name]]
                if name == "dark":
                    if any(any(p) for p in runs[0]):
                        failures.append(f"{where}: control is wrong, Cycles shows a hidden world to the camera")
                    if any(any(p) for p in got):
                        failures.append(f"{where}: a world hidden from the camera is visible")
                else:
                    if not any(any(p) for p in runs[0]):
                        failures.append(f"{where} {name}: control is wrong, the Cycles render is black")
                    failures += compare(f"{where} {name}", (got, again), runs, W, H)
            except AssertionError as error:
                failures.append(f"{where} {name}: {error}")
    return failures


def live_mapping(exe, exporter, tmp):
    """A Sky Texture the exporter cannot express must be reported, not silently approximated. The baked
    world holds a mapping of the ray direction, but Window coordinates follow the camera. Only the
    Preetham and Hosek-Wilkie skies have a Vector input in Blender 5.3."""
    folder = tmp / "mapping"
    folder.mkdir()
    spec = dict(size=[W, H], spp=1, depth=DEPTH, hfov=HFOV, sky=dict(sky_type="PREETHAM"), strength=None,
                mapping=True, coordinates="Window", render=False, views={"view": ([0, 0, 0], [0, 1, 0])})
    (folder / "spec.json").write_text(json.dumps(spec))
    proc = blender(exe, "--python", tmp / "scene.py", "--", folder / "spec.json", folder)
    if proc.returncode:
        return [f"mapped sky: Blender scene failed: {(proc.stdout + proc.stderr)[-800:]}"]
    try:
        warnings = export(exe, exporter, folder / "view.blend", folder / "view.br")
    except AssertionError as error:
        return [f"mapped sky: {error}"]
    failures = []
    if not any("Sky Texture" in line for line in warnings):
        failures.append(f"mapped sky: expected a Sky Texture warning, got {warnings}")
    if any(" environment " in line for line in records(folder / "view.br", "world")):
        failures.append("mapped sky: a Sky Texture with a mapped Vector was baked without the mapping")
    return failures


def live_public(render, exe, exporter, tmp, corpus):
    """The public scenes: pixels where Cycles sees only the world, found from Cycles alone."""
    failures = []
    for name in PUBLIC:
        blend = corpus / f"{name}.blend"
        if not blend.is_file():
            print(f"sky: public scene {name} skipped ({blend} is not cached)")
            continue
        folder = tmp / name
        folder.mkdir()
        (folder / "spec.json").write_text(json.dumps(dict(size=[64, 64], spp=LIVE_SPP, depth=9, blend=str(blend))))
        proc = blender(exe, "--python", tmp / "scene.py", "--", folder / "spec.json", folder)
        if proc.returncode:
            failures.append(f"{name}: Cycles scene failed: {(proc.stdout + proc.stderr)[-800:]}")
            continue
        result = json.loads((folder / "result.json").read_text())
        width, height = result["size"]
        full = [[tuple(p) for p in run] for run in result["full"]]
        world = [tuple(p) for p in result["world"][0]]
        scale = max(max(p) for p in world)
        keep = [all(abs(a - b) <= 2e-3 * b + 1e-5 * scale for a, b in zip(p, q)) for p, q in zip(full[0], world)]
        if keep.count(True) < width * height // 4 or all(keep):
            failures.append(f"{name}: control is wrong, {keep.count(True)} of {width * height} pixels see only the world")
            continue
        try:
            warnings = export(exe, exporter, folder / "full.blend", folder / "full.br")
            if warnings:
                failures.append(f"{name}: exporter warned: {'; '.join(warnings)}")
            images = [render.file(folder / "full.br", width, height, LIVE_SPP, 9, seed) for seed in (17, 18)]
            failures += compare(name, images, full, width, height, keep)
        except AssertionError as error:
            failures.append(f"{name}: {error}")
    return failures


def live_cycles(render, exe, exporter, corpus, seed, cases):
    failures = []
    with tempfile.TemporaryDirectory(prefix="br-sky-") as tmp:
        tmp = Path(tmp)
        for label, sky, strength in sky_cases(seed, cases):
            failures += live_world(render, exe, exporter, tmp, label, sky, strength)
        failures += live_mapping(exe, exporter, tmp)
        failures += live_public(render, exe, exporter, tmp, corpus)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("renderer")
    parser.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
    parser.add_argument("--blender", default="blender", help="Blender executable, or 'none' to skip part 2")
    parser.add_argument("--corpus", type=Path, default=ROOT / "build" / "corpus" / "cache" / "blender" / "texture",
                        help="folder holding the public sky_single_*.blend scenes")
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    failures = []
    with Render(args.renderer) as render:
        failures += renderer_properties(render, args.seed, args.cases)
        if args.blender == "none":
            print("sky: live Cycles part skipped (--blender none)")
        elif not shutil.which(args.blender):
            failures.append(f"Blender not found as {args.blender!r}; pass --blender none to skip the Cycles part")
        else:
            failures += live_cycles(render, args.blender, args.exporter, args.corpus, args.seed, args.cases)
    for failure in failures:
        print(failure)
    print(f"sky: {'FAIL' if failures else 'ok'} ({len(failures)} failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
