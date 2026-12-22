"""Black-box direct-light parity for a normalized rectangular lamp over a Lambertian floor.

Run python3 tests/rectangle_light_parity.py build/br [--blender none] [--seed N] [--cases N].
Live mode requires Blender 5.3 or newer and compares scene-linear Cycles, the real Blender
exporter followed by br, and independent irradiance integration. Blender-free mode exercises
the public scene format and br against the same integral. Failures retain the inputs, frames
and diagnostics under build/blackbox-failures and print a command to replay the case.
"""
import argparse
from array import array
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import runpy
import shlex
import shutil
from statistics import fmean
import subprocess
import sys
import tempfile


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[1]
if "bpy" not in sys.modules:
    import cold_call
    from cycles_parity import read_pfm

W, H = 28, 20
EYE_Z, FILM_HALF_WIDTH = 4.8, 1.75
FILM_HALF_HEIGHT = FILM_HALF_WIDTH * H / W
FOV = math.degrees(2 * math.atan(FILM_HALF_HEIGHT / EYE_Z))
ALBEDO = (.65, .52, .79)
LAMP_COLOR = (.89, .63, .41)
POWER_FACTOR = 2.75
BR_SPP, CYCLES_SPP = 2048, 1024
REGIONS = ("umbra", "penumbra", "lit")
VARIANTS = ("open", "blocked", "boosted")
# Gauss–Legendre rules on [-1, 1]. The light rule is applied after clipping the
# integration interval at the shadow boundary, so it never samples a step.
GAUSS_8 = tuple(sorted((sign * x, w) for x, w in (
    (.1834346424956498, .3626837833783620),
    (.5255324099163290, .3137066458778873),
    (.7966664774136267, .2223810344533745),
    (.9602898564975363, .1012285362903763),
) for sign in (-1, 1)))
GAUSS_3 = ((-math.sqrt(3 / 5), 5 / 9), (0, 8 / 9), (math.sqrt(3 / 5), 5 / 9))


@dataclass(frozen=True)
class Case:
    center: tuple
    width: float
    height: float
    yaw: float
    tilt: float
    watts: float
    blocker_edge: float
    blocker_z: float
    seed: int
    smooth: float = 0.0

    def axes(self):
        """Full edge vectors, with U cross V pointing away from the floor."""
        cosine, sine = math.cos(self.yaw), math.sin(self.yaw)
        pitch = math.cos(self.tilt)
        return ((self.width * cosine * pitch, self.width * sine * pitch,
                 -self.width * math.sin(self.tilt)),
                (-self.height * sine, self.height * cosine, 0.0))

    def blocker(self):
        edge, z = self.blocker_edge, self.blocker_z
        return ((edge, -8, z), (8, -8, z), (8, 8, z), (edge, 8, z))


def make_case(seed, index):
    rng = random.Random(f"rectangle-light/{seed}/{index}")
    render_seed = rng.randrange(1, 2**31)
    if index == 0:
        return Case((3.10, .30, 2.22), 3.20, .58, .21, .19, 42, 1.51, .75, render_seed)
    wide, narrow = rng.uniform(1.96, 3.15), rng.uniform(.45, .81)
    width, height = (wide, narrow) if index % 2 else (narrow, wide)
    blocker_z = rng.uniform(.74, .82)
    blocker_edge = FILM_HALF_WIDTH * (1 - blocker_z / EYE_Z) + .035
    return Case((rng.uniform(3.16, 3.46), rng.choice((-1, 1)) * rng.uniform(.20, .76),
                 rng.uniform(2.16, 2.38)),
                width, height, rng.uniform(-.40, .40), rng.choice((-1, 1)) * rng.uniform(.10, .27),
                rng.uniform(20, 59), blocker_edge, blocker_z, render_seed)


def integral(case, blocked):
    """Integrate cosine(source) * cosine(receiver) / distance² over each pixel and lamp.

    A one-sided Lambertian source has radiance P/(pi*A), and the diffuse receiver
    has BRDF albedo/pi. Parameterizing the lamp with full edge vectors makes the
    area Jacobian cancel A. For a receiver point (x,y,0) and lamp point (X,Y,Z),
    the shadow ray is blocked precisely when x + blocker_z*(X-x)/Z >= blocker_edge.
    The fixture's finite plate extends beyond all such ray crossings.
    """
    u, v = case.axes()
    cx, cy, cz = case.center
    nx = math.sin(case.tilt) * math.cos(case.yaw)
    ny = math.sin(case.tilt) * math.sin(case.yaw)
    nz = math.cos(case.tilt)
    rgb = tuple(case.watts * a * l / math.pi**2 for a, l in zip(ALBEDO, LAMP_COLOR))
    v_samples = [(cx + v[0] * s / 2, cy + v[1] * s / 2, w / 2) for s, w in GAUSS_8]
    pixels = []
    for row in range(H):
        for col in range(W):
            irradiance = 0.0
            for dy, wy in GAUSS_3:
                y = (2 * (row + .5 + dy / 2) / H - 1) * FILM_HALF_HEIGHT
                for dx, wx in GAUSS_3:
                    x = (2 * (col + .5 + dx / 2) / W - 1) * FILM_HALF_WIDTH
                    source_cosine_numerator = max(0, nx * (cx - x) + ny * (cy - y) + nz * cz)
                    edge = x - case.blocker_edge
                    slope = edge * u[2] + case.blocker_z * u[0]
                    for vx, vy, wv in v_samples:
                        lo, hi = -.5, .5
                        if blocked:
                            offset = edge * cz + case.blocker_z * (vx - x)
                            if slope > 0:
                                hi = min(hi, -offset / slope)
                            elif slope < 0:
                                lo = max(lo, -offset / slope)
                            elif offset >= 0:
                                continue
                        half = (hi - lo) / 2
                        if half <= 0:
                            continue
                        mid = (hi + lo) / 2
                        for su, wu in GAUSS_8:
                            t = mid + su * half
                            lx, ly, lz = vx + u[0] * t - x, vy + u[1] * t - y, cz + u[2] * t
                            r2 = lx * lx + ly * ly + lz * lz
                            irradiance += (wx * wy / 4 * wu * wv * half *
                                           source_cosine_numerator * lz / (r2 * (r2 + case.smooth)))
            pixels.append(tuple(irradiance * channel for channel in rgb))
    return pixels


def record(name, *numbers):
    return name + " " + " ".join(f"{number:.12g}" for number in numbers)


def scene_text(case, variant):
    lines = [record("camera", 0, 0, EYE_Z, 0, 0, 0, 0, 1, 0, FOV), "world 0 0 0",
             record("mat receiver", *ALBEDO)]
    floor = ((-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0))
    surfaces = [("receiver", floor)]
    if variant != "open":
        lines.append("mat blocker 0 0 0")
        surfaces.append(("blocker", case.blocker()))
    for material, (a, b, c, d) in surfaces:
        lines.extend((record(f"tri {material}", *a, *b, *c), record(f"tri {material}", *a, *c, *d)))
    u, v = case.axes()
    power = case.watts * (POWER_FACTOR if variant == "boosted" else 1)
    lines.append(record("area", *case.center, *u, *v, *(power * c for c in LAMP_COLOR))
                 + (f" falloff {case.smooth}" if case.smooth else ""))
    return "\n".join(lines) + "\n"


def blender_scene(case, variant, directory):
    """Called only inside Blender. Use the actual exporter entry point on the scene rendered."""
    import bpy
    from mathutils import Matrix

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = scene.cycles.use_light_tree = False
    scene.cycles.samples, scene.cycles.seed = CYCLES_SPP, case.seed
    scene.cycles.max_bounces = 0
    scene.cycles.pixel_filter_type, scene.cycles.filter_width = "BOX", 1.0
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0.0
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
    scene.world = bpy.data.worlds.new("Black world")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0

    camera = bpy.data.cameras.new("Camera")
    camera.sensor_fit = "VERTICAL"
    camera.angle_y = math.radians(FOV)
    scene.camera = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(scene.camera)
    scene.camera.location = (0, 0, EYE_Z)

    def surface(name, vertices, color):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], [(0, 1, 2, 3)])
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        diffuse = nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Color"].default_value = (*color, 1)
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(diffuse.outputs["BSDF"], output.inputs["Surface"])
        obj.data.materials.append(material)

    surface("Receiver", ((-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0)), ALBEDO)
    if variant != "open":
        surface("Blocker", case.blocker(), (0, 0, 0))
    lamp = bpy.data.lights.new("Rectangle", "AREA")
    lamp.shape = "RECTANGLE"
    lamp.size, lamp.size_y = case.width, case.height
    lamp.energy = case.watts * (POWER_FACTOR if variant == "boosted" else 1)
    lamp.color = LAMP_COLOR
    lamp.normalize = True
    if case.smooth:
        lamp.use_nodes = True
        tree = lamp.node_tree
        emission = next(n for n in tree.nodes if n.type == "EMISSION")
        falloff = tree.nodes.new("ShaderNodeLightFalloff")
        falloff.inputs["Strength"].default_value = 1
        falloff.inputs["Smooth"].default_value = case.smooth
        tree.links.new(falloff.outputs["Quadratic"], emission.inputs["Strength"])
    light = bpy.data.objects.new("Rectangle", lamp)
    scene.collection.objects.link(light)
    light.location = case.center
    light.rotation_euler = (Matrix.Rotation(case.yaw, 3, "Z") @
                            Matrix.Rotation(case.tilt, 3, "Y")).to_euler()
    light.visible_camera = False
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(directory / f"{variant}.blend"))

    exporter = REPO / "tools" / "export_blender.py"
    old_argv = sys.argv
    try:
        sys.argv = [str(exporter), "--", str(directory / f"{variant}.export.br")]
        runpy.run_path(str(exporter), run_name="__main__")
    finally:
        sys.argv = old_argv

    scene.render.image_settings.file_format, scene.render.image_settings.color_depth = "OPEN_EXR", "32"
    exr = directory / f"{variant}.exr"
    scene.render.filepath = str(exr)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(exr))
    image.colorspace_settings.name = "Non-Color"
    rgba = array("f", [0]) * (W * H * 4)
    image.pixels.foreach_get(rgba)
    rgb = array("f", (value for i, value in enumerate(rgba) if i % 4 != 3))
    if sys.byteorder != "little":
        rgb.byteswap()
    (directory / f"{variant}.cycles.pfm").write_bytes(f"PF\n{W} {H}\n-1\n".encode() + rgb.tobytes())


def blender_main(directory):
    import bpy

    if bpy.app.version < (5, 3, 0):
        raise RuntimeError(f"Blender 5.3 or newer required, found {bpy.app.version_string}")
    print(f"RECTANGLE_CYCLES_VERSION {bpy.app.version_string}", flush=True)
    case = Case(**json.loads((directory / "case.json").read_text())["geometry"])
    for variant in VARIANTS:
        blender_scene(case, variant, directory)


def run(command, log, timeout):
    with log.open("w+", encoding="utf-8", errors="replace") as output:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, timeout=timeout)
        output.seek(0)
        stdout = output.read()
    if result.returncode:
        raise AssertionError(f"{shlex.join(map(str, command))} exited {result.returncode}\n{stdout[-2500:]}")
    return stdout


def render(executable, scene, output, seed):
    command = [executable, scene, output, str(W), str(H), str(BR_SPP), "1", str(seed)]
    log = output.with_suffix(".log")
    with log.open("w+", encoding="utf-8", errors="replace") as stream:
        # The first call may compile GPU kernels (tests/cold_call.py).
        result = cold_call.run(command, 120, retry=lambda: (stream.seek(0), stream.truncate()),
                               stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        stream.seek(0)
        stdout = stream.read()
    if result.returncode:
        raise AssertionError(f"{shlex.join(map(str, command))} exited {result.returncode}\n{stdout[-2500:]}")
    return read_frame(output)


def read_frame(output):
    pixels = read_pfm(output, W, H)
    if any(channel < 0 for pixel in pixels for channel in pixel):
        raise AssertionError(f"{output.name}: negative linear RGB")
    return pixels


def relative_l2(actual, expected):
    return math.sqrt(sum((a - e)**2 for p, q in zip(actual, expected) for a, e in zip(p, q)) /
                     sum(e * e for pixel in expected for e in pixel))


def mean_error(actual, expected):
    totals = [sum(q[c] for q in expected) for c in range(3)]
    if min(totals) <= 0:
        raise AssertionError(f"reference energy must be positive in each RGB channel, got {totals!r}")
    return max(abs(sum(p[c] - q[c] for p, q in zip(actual, expected))) / total
               for c, total in enumerate(totals))


def scaled(pixels, factor):
    return [tuple(factor * v for v in p) for p in pixels]


def ratios(blocked, clear):
    light = [sum(pixel) for pixel in clear]
    for i, energy in enumerate(light):
        if energy <= 0:
            raise AssertionError(f"open fixture has no light at pixel ({i % W}, {i // W})")
    return [sum(pixel) / energy for pixel, energy in zip(blocked, light)]


def verify(label, frames, reference, masks, limits):
    for name in VARIANTS:
        if not any(any(pixel) for pixel in frames[name]):
            raise AssertionError(f"{label}: {name} frame is entirely black")
        if not any(any(pixel) for pixel in reference[name]):
            raise AssertionError(f"{label}: {name} reference is entirely black")
    l2 = max(relative_l2(frames[name], reference[name]) for name in VARIANTS)
    energy = max(mean_error(frames[name], reference[name]) for name in VARIANTS)
    measured = ratios(frames["blocked"], frames["open"])
    expected = ratios(reference["blocked"], reference["open"])
    umbra, penumbra, lit = masks
    shadow = fmean(abs(measured[i] - expected[i]) for i in penumbra)
    dark = fmean(measured[i] for i in umbra)
    bright = fmean(abs(1 - measured[i]) for i in lit)
    power = relative_l2(frames["boosted"], scaled(frames["blocked"], POWER_FACTOR))
    stats = (l2, energy, shadow, dark, bright, power)
    names = ("RGB L2", "RGB energy", "penumbra MAE", "umbra leakage", "lit loss", "power L2")
    print("  " + label + " " + ", ".join(f"{name} {value:.5f}" for name, value in zip(names, stats)), flush=True)
    failed = [f"{name} {value:.5f} > {limit:.5f}" for name, value, limit in zip(names, stats, limits) if value > limit]
    if failed:
        raise AssertionError(f"{label}: {', '.join(failed)}")


def check_case(args, index, directory):
    case = make_case(args.seed, index)
    if args.smooth:
        case = replace(case, smooth=2.75)
    (directory / "case.json").write_text(json.dumps(dict(seed=args.seed, index=index, geometry=asdict(case)), indent=2))
    clear, blocked = integral(case, False), integral(case, True)
    reference = dict(open=clear, blocked=blocked, boosted=scaled(blocked, POWER_FACTOR))
    transmission = ratios(blocked, clear)
    masks = [[i for i, value in enumerate(transmission) if criterion(value)] for criterion in (
        lambda value: value <= .001, lambda value: .15 <= value <= .85, lambda value: value >= .999)]
    if any(len(mask) < 8 for mask in masks):
        raise AssertionError(f"fixture requires at least 8 pixels in each of {', '.join(REGIONS)}")
    print(f"case {index} br-seed {case.seed}, aspect {case.width / case.height:.3f}, "
          + ", ".join(f"{name} {len(mask)} px" for name, mask in zip(REGIONS, masks)), flush=True)
    frames = {}
    for variant in VARIANTS:
        scene = directory / f"{variant}.br"
        scene.write_text(scene_text(case, variant))
        frames[variant] = render(args.renderer, scene, directory / f"{variant}.br.pfm", case.seed)
    verify("br / quadrature", frames, reference, masks, (.023, .008, .015, .006, .012, .00002))

    if index == 0:
        wrong = replace(case, width=case.height, height=case.width)
        mutation = directory / "wrong-swapped-edges.br"
        mutation.write_text(scene_text(wrong, "blocked"))
        wrong_frame = render(args.renderer, mutation, directory / "wrong-swapped-edges.pfm", case.seed)
        wrong_loss = relative_l2(wrong_frame, blocked)
        print(f"  deliberate swapped-edge mutation RGB L2 {wrong_loss:.5f}", flush=True)
        if wrong_loss < .12:
            raise AssertionError("the fixture must reject an equal-area rectangle with swapped edges")

    if args.blender != "none":
        log = run([args.blender, "-b", "--factory-startup", "-noaudio", "-t", "4",
                   "--python-exit-code", "1", "--python", SCRIPT, "--", directory],
                  directory / "blender.log", timeout=300)
        version = next((line.removeprefix("RECTANGLE_CYCLES_VERSION ") for line in log.splitlines()
                        if line.startswith("RECTANGLE_CYCLES_VERSION ")), None)
        if not version:
            raise AssertionError("Blender did not report the Cycles reference version")
        warnings = [line for line in log.splitlines() if "export_blender: warning" in line]
        if warnings:
            raise AssertionError("\n".join(warnings))
        cycles = {variant: read_frame(directory / f"{variant}.cycles.pfm") for variant in VARIANTS}
        exported = {}
        for variant in VARIANTS:
            scene = directory / f"{variant}.export.br"
            area = [line.split() for line in scene.read_text().splitlines() if line.startswith("area ")]
            if len(area) != 1:
                raise AssertionError(f"expected exactly one rectangle export, got {area!r}")
            exported[variant] = render(args.renderer, scene, directory / f"{variant}.export.pfm", case.seed)
        verify(f"Cycles {version} / quadrature", cycles, reference, masks, (.030, .009, .020, .006, .012, .005))
        verify("exported br / quadrature", exported, reference, masks, (.023, .008, .015, .006, .012, .00002))
        verify("exported br / Cycles", exported, cycles, masks, (.035, .010, .025, .006, .012, .00002))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=lambda path: Path(path).resolve(strict=True))
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"), help="Blender executable or 'none'")
    parser.add_argument("--seed", type=int, default=57283)
    parser.add_argument("--smooth", action="store_true", help="exercise quadratic Light Falloff smoothing")
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--case-index", type=int, help="replay a single generated case")
    args = parser.parse_args()
    if args.cases < 1 or (args.case_index is not None and args.case_index < 0):
        parser.error("case count must be positive and case index nonnegative")
    indices = range(args.cases) if args.case_index is None else [args.case_index]
    print(f"rectangle light parity seed {args.seed} ({len(indices)} cases, Blender {args.blender})", flush=True)
    for index in indices:
        with tempfile.TemporaryDirectory(prefix="br-rectangle-light-") as path:
            directory = Path(path)
            try:
                check_case(args, index, directory)
                if index == 0 and not args.smooth:
                    args.smooth = True
                    check_case(args, index, directory)
                    args.smooth = False
            except (AssertionError, OSError, subprocess.TimeoutExpired) as failure:
                failures = Path(os.environ.get("ARTIFACTS") or REPO / "build/blackbox-failures")
                failures.mkdir(parents=True, exist_ok=True)
                from saved_artifacts import failure_dir
                destination = failure_dir(failures, f"rectangle-{args.seed}-{index}-")
                shutil.copytree(directory, destination, dirs_exist_ok=True)
                replay = shlex.join([sys.executable, str(SCRIPT), str(args.renderer), "--blender", args.blender,
                                     "--seed", str(args.seed), "--case-index", str(index)] + (["--smooth"] if args.smooth else []))
                (destination / "failure.txt").write_text(f"{failure}\n{replay}\n")
                print(f"FAIL case {index}: {failure}\nArtifacts: {destination}\nReplay: {replay}", file=sys.stderr)
                return 1
    print(f"PASS {len(indices)} rectangle light cases", flush=True)
    return 0


if __name__ == "__main__":
    if "bpy" in sys.modules:
        blender_main(Path(sys.argv[sys.argv.index("--") + 1]))
    else:
        sys.exit(main())
