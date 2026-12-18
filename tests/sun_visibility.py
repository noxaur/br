"""Public black-box checks of the camera-visible Sun disk and per-object shadow visibility.

Usage: python3 tests/sun_visibility.py RENDERER [--exporter PATH] [--blender EXE|none] [--cases N] [--seed S]

RENDERER is build/br, build/br-cuda or build/br-metal. Two parts:

1. Renderer properties (no Blender). Seeded random Sun records seen by a camera in a black world:
   - the disk's radiance integrated over the image equals the Sun's perpendicular irradiance per channel;
   - pixels well inside the disk have the uniform radiance E / (pi sin^2(angle/2)), which Cycles uses;
   - pixels well outside the disk, every pixel with "nocamera" and every pixel of a zero-angle Sun are black;
   - "nocamera" leaves a diffuse floor lit by the Sun unchanged;
   - an opaque box whose material ends in "noshadow" casts no Sun shadow (the floor is rho E cos / pi), the
     same box without it casts one, and "noshadow" on the floor alone keeps that shadow.
   A failure prints its seed; replay it with --seed S --cases 1.
2. Live Cycles (needs Blender, or pass --blender none to skip it explicitly). Synthetic local scenes are
   built, rendered by Cycles, exported by the exporter and rendered by RENDERER:
   - disk visible, hidden from the camera (Ray Visibility > Camera off) and zero angle;
   - a finite-angle Sun shadow from a cube that casts shadows, from the same cube with Ray Visibility >
     Shadow off (Cycles drops its shadow) and with the floor's own Shadow visibility off (Cycles keeps the
     shadow it receives).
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
DEPTH = 3  # Cycles Max Bounces 2


def normalize(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def camera_basis(forward):
    """Right and up vectors of a camera looking along forward with world +Z roughly up."""
    up_hint = [0, 0, 1] if abs(forward[2]) < .95 else [0, 1, 0]
    right = normalize(cross(forward, up_hint))
    return right, cross(right, forward)


def pixel_direction(i, forward, right, up):
    """Unit direction through pixel i's centre. PFM pixel 0 is the bottom-left corner."""
    t = math.tan(HFOV / 2)
    x = ((i % W + .5) / W * 2 - 1) * t
    y = ((i // W + .5) / H * 2 - 1) * t * H / W
    return normalize([f + x * r + y * u for f, r, u in zip(forward, right, up)])


def pixel_solid_angle(i):
    s = 2 * math.tan(HFOV / 2) / W
    x = (i % W + .5 - W / 2) * s
    y = (i // W + .5 - H / 2) * s
    return s * s / (1 + x * x + y * y) ** 1.5


def disk_integral(pixels):
    return [sum(p[c] * pixel_solid_angle(i) for i, p in enumerate(pixels)) for c in range(3)]


def disk_radiance(irradiance, angle):
    return [e / (math.pi * math.sin(angle / 2) ** 2) for e in irradiance]


def fmt(*values):
    return " ".join(f"{v:.9g}" for v in values)


def property_case(rng):
    forward = normalize([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-.3, 1)])
    right, up = camera_basis(forward)
    angle = rng.uniform(.12, .3)
    # Keep the whole disk, plus two pixels, inside the vertical field of view.
    room = math.radians(VFOV) / 2 - angle / 2 - 2 * HFOV / W
    ox, oy = rng.uniform(-room, room), rng.uniform(-room, room)
    sun = normalize([f + math.tan(ox) * r + math.tan(oy) * u for f, r, u in zip(forward, right, up)])
    irradiance = [rng.uniform(.05, 4) for _ in range(3)]
    return forward, right, up, sun, angle, irradiance


def sky_scene(forward, up, sun, angle, irradiance, suffix=""):
    return (f"camera 0 0 0 {fmt(*forward)} {fmt(*up)} {VFOV:.9g}\nworld 0 0 0\n"
            f"sun {fmt(*sun)} {angle:.9g} {fmt(*irradiance)}{suffix}\n")


def check_disk(pixels, forward, right, up, sun, angle, irradiance, label):
    failures = []
    integral = disk_integral(pixels)
    for c in range(3):
        if abs(integral[c] - irradiance[c]) > .015 * irradiance[c] + 1e-4:
            failures.append(f"{label}: integrated disk channel {c} is {integral[c]:.5g}, Sun irradiance "
                            f"{irradiance[c]:.5g}")
            break
    expected = disk_radiance(irradiance, angle)
    margin = 2 * HFOV / W  # pixel footprint plus reconstruction filter
    inside = outside = 0
    for i, p in enumerate(pixels):
        off = math.acos(max(-1, min(1, dot(pixel_direction(i, forward, right, up), sun))))
        if off < angle / 2 - margin:
            inside += 1
            if any(abs(p[c] - expected[c]) > 5e-3 * expected[c] for c in range(3)):
                failures.append(f"{label}: pixel {i} inside the disk is {p}, expected {expected}")
                break
        elif off > angle / 2 + margin:
            outside += 1
            if any(p):
                failures.append(f"{label}: pixel {i} outside the disk is {p}, expected black")
                break
    if not inside or not outside:
        failures.append(f"{label}: test geometry has {inside} interior and {outside} exterior pixels")
    return failures


def renderer_properties(render, seed, cases):
    failures = []
    for k in range(cases):
        case_seed = seed + k
        rng = random.Random(case_seed)
        forward, right, up, sun, angle, irradiance = property_case(rng)
        label = f"property seed {case_seed}"
        visible = sky_scene(forward, up, sun, angle, irradiance)
        got = []
        try:
            pixels = render(visible, W, H, 16, DEPTH, case_seed)
            got = check_disk(pixels, forward, right, up, sun, angle, irradiance, label)
            for suffix, what in ((" nocamera", "nocamera"), (" nocamera novolume", "nocamera novolume")):
                if any(any(p) for p in render(sky_scene(forward, up, sun, angle, irradiance, suffix),
                                              W, H, 4, DEPTH, case_seed)):
                    got.append(f"{label}: {what} Sun is visible to the camera")
            zero = sky_scene(forward, up, sun, 0, irradiance)
            if any(any(p) for p in render(zero, W, H, 4, DEPTH, case_seed)):
                got.append(f"{label}: zero-angle Sun is visible to the camera")
            got += floor_unchanged(render, rng, case_seed, label)
            got += noncasting_blocker(render, rng, case_seed, label)
        except AssertionError as e:
            got.append(f"{label}: {e}")
        if got:
            got.append(f"{label}: replay with --seed {case_seed} --cases 1; scene:\n{visible}")
        failures += got
    return failures


def box_triangles(material, lo, hi):
    """Twelve outward-wound triangles of an axis-aligned box."""
    corner = lambda i: [hi[a] if i >> a & 1 else lo[a] for a in range(3)]
    faces = ((0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6), (0, 1, 3, 2), (4, 6, 7, 5))
    out = ""
    for a, b, c, d in faces:
        for tri in ((a, b, c), (a, c, d)):
            out += f"tri {material} " + " ".join(fmt(*corner(i)) for i in tri) + "\n"
    return out


def hits_box(origin, direction, lo, hi):
    near, far = -math.inf, math.inf
    for a in range(3):
        if abs(direction[a]) < 1e-12:
            if not lo[a] <= origin[a] <= hi[a]:
                return False
            continue
        t0, t1 = sorted(((lo[a] - origin[a]) / direction[a], (hi[a] - origin[a]) / direction[a]))
        near, far = max(near, t0), min(far, t1)
    return near <= far and far > 0


def noncasting_blocker(render, rng, seed, label):
    """An opaque box over a floor under a finite Sun, direct lighting only (depth 1).

    With `noshadow` on the box's material record (Cycles: object Ray Visibility > Shadow off), every floor pixel
    the camera sees past the box is fully lit, rho E cos(theta) / pi, while the same box without `noshadow`
    casts a visible shadow. `noshadow` on the floor alone keeps that shadow, as Cycles does."""
    angle = rng.uniform(.02, .2)
    elevation = rng.uniform(.6, 1.2)
    azimuth = rng.uniform(0, 2 * math.pi)
    sun = [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
    irradiance = [rng.uniform(.5, 3) for _ in range(3)]
    albedo = [rng.uniform(.2, .9) for _ in range(3)]
    size = rng.uniform(.4, .8)
    lo, hi = [-size, -size, .2], [size, size, .2 + 2 * size]
    # The shadow falls away from the Sun; look at it from the side so the box hides little of it.
    reach = hi[2] / math.tan(elevation)
    centre = [-sun[0] / math.cos(elevation) * reach * .6, -sun[1] / math.cos(elevation) * reach * .6, 0]
    side = [-math.sin(azimuth), math.cos(azimuth), 0]
    eye = [centre[0] + 7 * side[0], centre[1] + 7 * side[1], 4.5]
    forward = normalize([c - e for c, e in zip(centre, eye)])
    right, up = camera_basis(forward)
    if rng.random() < .5:
        blocker = f"{fmt(*[rng.uniform(.05, .9) for _ in range(3)])}"
    else:
        blocker = f"{fmt(*[rng.uniform(.05, .9) for _ in range(3)])} principled {rng.uniform(0, 1):.6g} " \
                  f"{rng.uniform(.1, 1):.6g}"

    def scene(floor_suffix, blocker_suffix):
        return (f"camera {fmt(*eye)} {fmt(*centre)} {fmt(*up)} {VFOV:.9g}\nworld 0 0 0\n"
                f"mat floor {fmt(*albedo)}{floor_suffix}\nmat blocker {blocker}{blocker_suffix}\n"
                "tri floor -100 -100 0 100 -100 0 100 100 0\ntri floor -100 -100 0 100 100 0 -100 100 0\n"
                + box_triangles("blocker", lo, hi) + f"sun {fmt(*sun)} {angle:.9g} {fmt(*irradiance)}\n")

    # Floor pixels whose whole neighbourhood (one pixel beyond the footprint) misses the box.
    floor = []
    for i in range(W * H):
        rays = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                j = (min(max(i // W + dy, 0), H - 1)) * W + min(max(i % W + dx, 0), W - 1)
                rays.append(pixel_direction(j, forward, right, up))
        if all(d[2] < -.05 and not hits_box(eye, d, lo, hi) for d in rays):
            floor.append(i)
    expected = [r * e * sun[2] / math.pi for r, e in zip(albedo, irradiance)]
    caster = render(scene("", ""), W, H, 64, 1, seed)
    shadowed = [i for i in floor if sum(caster[i]) < .3 * sum(expected)]
    if len(shadowed) < 20:
        return [f"{label}: noncasting test geometry shows only {len(shadowed)} shadowed floor pixels"]
    failures = []
    hidden = render(scene("", " noshadow"), W, H, 64, 1, seed)
    for i in floor:
        if any(abs(hidden[i][c] - expected[c]) > .02 * expected[c] + 1e-6 for c in range(3)):
            failures.append(f"{label}: floor pixel {i} under a noshadow blocker is {hidden[i]}, expected "
                            f"{expected} (with the blocker casting: {caster[i]})")
            break
    receiver = render(scene(" noshadow", ""), W, H, 64, 1, seed)
    for i in floor:
        if any(abs(receiver[i][c] - caster[i][c]) > .02 * expected[c] + 1e-6 for c in range(3)):
            failures.append(f"{label}: noshadow on the floor changed floor pixel {i}: {receiver[i]} vs {caster[i]}")
            break
    return failures


def floor_unchanged(render, rng, seed, label):
    """A camera sees a lit floor and the Sun disk above it; nocamera must only remove the disk."""
    angle = rng.uniform(.05, .3)
    elevation = rng.uniform(.5, 1.2)
    azimuth = rng.uniform(0, 2 * math.pi)
    sun = [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
    irradiance = [rng.uniform(.5, 3) for _ in range(3)]
    albedo = [rng.uniform(.1, .9) for _ in range(3)]
    view = rng.uniform(0, 2 * math.pi)
    eye = [0, 0, 3]
    target = [4 * math.cos(view), 4 * math.sin(view), 0]
    forward = normalize([t - e for t, e in zip(target, eye)])
    right, up = camera_basis(forward)
    floor = (f"mat floor {fmt(*albedo)}\n"
             "tri floor -100 -100 0 100 -100 0 100 100 0\ntri floor -100 -100 0 100 100 0 -100 100 0\n")
    head = f"camera {fmt(*eye)} {fmt(*target)} {fmt(*up)} {VFOV:.9g}\nworld 0 0 0\n" + floor
    record = f"sun {fmt(*sun)} {angle:.9g} {fmt(*irradiance)}"
    a = render(head + record + "\n", W, H, 64, DEPTH, seed)
    b = render(head + record + " nocamera\n", W, H, 64, DEPTH, seed)
    floor_pixels = [i for i in range(W * H) if dot(pixel_direction(i, forward, right, up), [0, 0, 1]) < -.05]
    expected = [r * e * sun[2] / math.pi for r, e in zip(albedo, irradiance)]
    failures = []
    for i in floor_pixels:
        for c in range(3):
            if abs(a[i][c] - b[i][c]) > .01 * expected[c] + 1e-6:
                return [f"{label}: nocamera changed floor pixel {i} channel {c}: {a[i][c]:.6g} vs {b[i][c]:.6g}"]
            # Without occluders the floor sees the whole disk: E cos(elevation) up to the disk's own extent.
            if abs(b[i][c] - expected[c]) > .02 * expected[c] + 1e-6:
                return [f"{label}: floor pixel {i} channel {c} is {b[i][c]:.6g}, expected {expected[c]:.6g}"]
    if not floor_pixels:
        return [f"{label}: camera sees no floor"]
    return failures


BLENDER_SCENE = r'''
import bpy, json, math, sys
from mathutils import Vector
case, blend, out, seed = sys.argv[sys.argv.index("--") + 1:]
W, H = %(W)d, %(H)d
sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = %(SPP)d
sc.cycles.seed = int(seed)
sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = False
sc.cycles.max_bounces = 2
sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.color_mode = "RGB"
sc.view_settings.view_transform = "Standard"
sc.world.use_nodes = True
bg = sc.world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0, 0, 0, 1)
bg.inputs["Strength"].default_value = 0

def diffuse(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (*rgb, 1)
    nt.links.new(d.outputs["BSDF"], nt.nodes["Material Output"].inputs["Surface"])
    return m

sun_dir = Vector((-.35, .2, .915)).normalized()
bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.rotation_euler = sun_dir.to_track_quat("Z", "Y").to_euler()
sun.data.color = (1, .7, .4)
if case.startswith("disk"):
    sun.data.energy = 2.0
    sun.data.angle = 0 if case == "disk_zero" else .2
    sun.visible_camera = case != "disk_nocamera"
    bpy.ops.object.camera_add(location=(0, 0, 0))
    cam = bpy.context.object
    look = (sun_dir + Vector((.05, -.03, 0))).normalized()  # disk off the image centre
    cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.angle = math.radians(30)
else:
    sun.data.energy = 3.0
    sun.data.angle = .1
    sun.visible_camera = False
    bpy.ops.mesh.primitive_plane_add(size=10)
    floor = bpy.context.object
    floor.name = "Floor"
    floor.data.materials.append(diffuse("floor", (.6, .6, .6)))
    if case != "shadow_none":
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .8))
        block = bpy.context.object
        block.name = "Blocker"
        block.data.materials.append(diffuse("block", (.2, .5, .8)))
        block.visible_shadow = case != "shadow_blocker_hidden"
    floor.visible_shadow = case != "shadow_receiver_hidden"
    bpy.ops.object.camera_add(location=(3.5, -4.5, 4.2))
    cam = bpy.context.object
    cam.rotation_euler = (Vector((0, 0, .2)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 35
sc.camera = cam
bpy.ops.wm.save_as_mainfile(filepath=blend)
sc.render.filepath = out + ".exr"
bpy.ops.render.render(write_still=True)
image = bpy.data.images.load(sc.render.filepath, check_existing=False)
px, ch = list(image.pixels), image.channels
# Bottom row first, as in PFM.
json.dump([px[i*ch:i*ch+3] for i in range(W*H)], open(out, "w"))
'''

LIVE_CASES = ("disk_visible", "disk_nocamera", "disk_zero",
              "shadow_none", "shadow_caster", "shadow_blocker_hidden", "shadow_receiver_hidden")
CYCLES_SPP, BR_SPP, BLOCK = 1024, 1024, 6


def blocks(pixels):
    out = []
    for by in range(H // BLOCK):
        for bx in range(W // BLOCK):
            out.append([sum(pixels[(by*BLOCK + y)*W + bx*BLOCK + x][c] for y in range(BLOCK) for x in range(BLOCK))
                        / BLOCK**2 for c in range(3)])
    return out


def live_cycles(render, blender, exporter):
    failures = []
    with tempfile.TemporaryDirectory(prefix="br-sun-visibility-") as tmp:
        tmp = Path(tmp)
        script = tmp / "scene.py"
        script.write_text(BLENDER_SCENE % {"W": W, "H": H, "SPP": CYCLES_SPP})
        base = [blender, "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1"]
        refs, spreads, exported, warnings = {}, {}, {}, {}
        for case in LIVE_CASES:
            runs = []
            for seed in (3, 4):
                blend, out = tmp / f"{case}.blend", tmp / f"{case}-{seed}.json"
                proc = subprocess.run([*base, "--python", str(script), "--", case, str(blend), str(out), str(seed)],
                                      capture_output=True, text=True, timeout=300)
                if proc.returncode:
                    return [f"{case}: Cycles scene failed: {(proc.stdout + proc.stderr)[-800:]}"]
                runs.append([tuple(p) for p in json.loads(out.read_text())])
            refs[case] = runs[0]
            spreads[case] = [max(abs(a[c] - b[c]) for c in range(3)) for a, b in zip(blocks(runs[0]), blocks(runs[1]))]
            scene = tmp / f"{case}.br"
            proc = subprocess.run([*base, str(tmp / f"{case}.blend"), "--python", str(exporter), "--", str(scene)],
                                  capture_output=True, text=True, timeout=300)
            log = proc.stdout + proc.stderr
            if proc.returncode or not scene.exists():
                failures.append(f"{case}: exporter failed: {log[-800:]}")
                continue
            exported[case] = scene
            warnings[case] = [l for l in log.splitlines() if "export_blender: warning" in l]
            if warnings[case]:
                failures.append(f"{case}: exporter warned: {'; '.join(warnings[case])}")

        def ours(case):
            return render.file(exported[case], W, H, BR_SPP, DEPTH, 17)

        try:
            if "disk_visible" in exported:
                got, ref = disk_integral(ours("disk_visible")), disk_integral(refs["disk_visible"])
                for c in range(3):
                    if abs(got[c] - ref[c]) > .01 * ref[c]:
                        failures.append(f"disk_visible: integrated disk channel {c} {got[c]:.5g} vs Cycles {ref[c]:.5g}")
                        break
                peak, cpeak = max(p[0] for p in ours("disk_visible")), max(p[0] for p in refs["disk_visible"])
                if abs(peak - cpeak) > .005 * cpeak:
                    failures.append(f"disk_visible: disk radiance {peak:.5g} vs Cycles {cpeak:.5g}")
            for case in ("disk_nocamera", "disk_zero"):
                if any(any(p) for p in refs[case]):
                    failures.append(f"{case}: control is wrong, Cycles shows the Sun to the camera")
                if case in exported and any(any(p) for p in ours(case)):
                    failures.append(f"{case}: br shows the Sun to the camera; Cycles does not")
            for case in LIVE_CASES[3:]:
                if case not in exported:
                    continue
                got = blocks(ours(case))
                for i, (a, b, s) in enumerate(zip(got, blocks(refs[case]), spreads[case])):
                    limit = .006 + .02 * max(b) + 3 * s
                    worst = max(range(3), key=lambda c: abs(a[c] - b[c]))
                    if abs(a[worst] - b[worst]) > limit:
                        failures.append(f"{case}: block {i} channel {worst} is {a[worst]:.4g}, Cycles {b[worst]:.4g} "
                                        f"(limit {limit:.3g}); exporter warnings: {len(warnings[case])}")
                        break
            # The controls must actually exercise shadow visibility in Cycles.
            caster, hidden = blocks(refs["shadow_caster"]), blocks(refs["shadow_blocker_hidden"])
            if max(abs(a[c] - b[c]) for a, b in zip(caster, hidden) for c in range(3)) < .05:
                failures.append("control is wrong: hiding the blocker from shadow rays did not change Cycles")
        except AssertionError as e:
            failures.append(f"live render: {e}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("renderer")
    parser.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
    parser.add_argument("--blender", default="blender", help="Blender executable, or 'none' to skip part 2")
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    failures = []
    with Render(args.renderer) as render:
        failures += renderer_properties(render, args.seed, args.cases)
        if args.blender == "none":
            print("sun_visibility: live Cycles part skipped (--blender none)")
        elif not shutil.which(args.blender):
            failures.append(f"Blender not found as {args.blender!r}; pass --blender none to skip the Cycles part")
        else:
            failures += live_cycles(render, args.blender, args.exporter)
    for failure in failures:
        print(failure)
    print(f"sun_visibility: {'FAIL' if failures else 'ok'} ({len(failures)} failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
