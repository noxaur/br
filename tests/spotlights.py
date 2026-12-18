"""Check spot lights against the closed form that Cycles uses.

  python3 tests/spotlights.py build/br [build/br-metal build/br-cuda]
  python3 tests/spotlights.py --blender [-v] [--update] [build/br ...]

The first form needs only Python 3 and the given executables. It renders each fixture in tests/spotlights at
64x64, 256 spp, depth 1 and seed 37, with BR_ACCEL and BR_CUDA_ACCEL set to linear and then bvh, and requires
identical frames. Each frame is compared with this closed form, evaluated from the fixture's own camera,
material and spot records:

    radiance = albedo / pi * I * smoothstep(0, 1, (cos t - cos a) / ((1 - cos a) * blend)) * cos r / d^2

I is the record's RGB intensity, a is half the spot angle, d is the distance to the light and r is the
receiver angle. t is the angle from the spot direction after mapping the light-to-point vector through the
inverse of the record's U, V, -D axes, so non-uniform object scale makes an elliptical cone. Blend 0 is a
hard edge. The model box-filters each pixel and tests every sample for shadowing by the fixture's triangles.
Success prints nothing. A failure prints the executable, case, measurement and limit, then exits with status 1.

  cone       60 degrees, blend 0: flat intensity inside, black outside
  blend      90 degrees, blend 1: smoothstep from the axis to the edge
  wide       150 degrees, blend 0.3, low over the floor
  tilt       rotated and offset, partial blend
  ellipse    non-uniform, mirrored X scale with a Z rotation
  flip       180 degree X rotation with Z scale -1, still pointing down
  near, far  one light at heights 1.5 and 3, with color and exposure: inverse-square falloff
  shadow     a thin box between the light and the floor

--blender rebuilds the scenes in Blender (set BLENDER to choose the executable), renders 256 spp Cycles CPU
references into build/spotlights, exports them with tools/export_blender.py and checks the Cycles frames
against the closed form of the exported records. Every export must be free of warnings and match the
committed fixture. --update rewrites the fixtures instead. Executables given with --blender are also
compared with the Cycles frames. -v prints the measurements.
"""
from pathlib import Path
import math
import os
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "spotlights"
BUILD = REPO / "build" / "spotlights"
W = H = 64
SPP = 256
DEG = math.pi / 180
# name: spot size, blend, location, rotation (degrees), scale, energy, color, exposure, blocker
CASES = {
    "cone": (60, 0, (0, 0, 2), (0, 0, 0), (1, 1, 1), 100, (1, 1, 1), 0, False),
    "blend": (90, 1, (0, 0, 2), (0, 0, 0), (1, 1, 1), 100, (1, 1, 1), 0, False),
    "wide": (150, .3, (.2, -.1, .7), (0, 0, 0), (1, 1, 1), 40, (1, 1, 1), 0, False),
    "tilt": (50, .25, (-.6, .4, 2.2), (30, 0, 45), (1, 1, 1), 120, (1, 1, 1), 0, False),
    "ellipse": (70, .2, (.3, 0, 2), (0, 0, 30), (-1.6, .8, 1), 100, (1, 1, 1), 0, False),
    "flip": (60, .1, (0, .3, 2), (180, 0, 0), (1, 1, -1), 100, (1, 1, 1), 0, False),
    "near": (120, 0, (0, 0, 1.5), (0, 0, 0), (1, 1, 1), 50, (1, .6, .3), .5, False),
    "far": (120, 0, (0, 0, 3), (0, 0, 0), (1, 1, 1), 50, (1, .6, .3), .5, False),
    "shadow": (80, .1, (0, 0, 2.5), (0, 0, 0), (1, 1, 1), 150, (1, 1, 1), 0, True),
}
# Closed-form limits: mean and worst relative error on fully lit pixels away from steep edges, light on
# pixels the model leaves entirely dark (relative to the brightest pixel), and the energy ratio.
MEAN, WORST, DARK, ENERGY = .005, .02, 1e-3, .01


def blender_scenes():
    """Runs inside Blender: build each case, save it and render the Cycles reference."""
    import bpy
    import numpy as np

    for name, (size, blend, loc, rot, scale, energy, color, exposure, blocked) in CASES.items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = SPP
        scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 0
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 1
        scene.cycles.seed = 37
        scene.render.resolution_x, scene.render.resolution_y = W, H
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        bpy.ops.object.camera_add(location=(0, 0, 8), rotation=(0, 0, 0))
        scene.camera = bpy.context.object
        bpy.ops.mesh.primitive_plane_add(size=60)
        mat = bpy.data.materials.new("floor")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        nodes.clear()
        diffuse = nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs[0].default_value = (.8, .8, .8, 1)
        mat.node_tree.links.new(diffuse.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
        bpy.context.object.data.materials.append(mat)
        if blocked:
            bpy.ops.mesh.primitive_cube_add(location=(.35, -.2, 1), rotation=(0, 0, .4))
            bpy.context.object.scale = (.3, .2, .05)
            bpy.context.object.data.materials.append(mat)
        bpy.ops.object.light_add(type="SPOT", location=loc, rotation=tuple(a * DEG for a in rot))
        lamp = bpy.context.object
        lamp.scale = scale
        light = lamp.data
        light.spot_size, light.spot_blend = size * DEG, blend
        light.energy, light.color, light.exposure = energy, color, exposure
        light.shadow_soft_size = 0
        scene.render.filepath = str(BUILD / (name + ".exr"))
        bpy.ops.wm.save_as_mainfile(filepath=str(BUILD / (name + ".blend")))
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        rgb = np.array(image.pixels[:], dtype="<f4").reshape(H, W, 4)[:, :, :3]
        with (BUILD / (name + ".cycles.pfm")).open("wb") as f:
            f.write(f"PF\n{W} {H}\n-1.0\n".encode())
            rgb.tofile(f)


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(dot(a, a))
    return [a[0] / n, a[1] / n, a[2] / n]


def hit(origin, direction, tris, far=math.inf):
    """Nearest (distance, triangle) along a ray, two-sided, ignoring hits at or beyond far."""
    best = (far, None)
    for tri in tris:
        a, e1, e2 = tri[1], tri[2], tri[3]
        p = cross(direction, e2)
        det = dot(e1, p)
        if abs(det) < 1e-12:
            continue
        s = sub(origin, a)
        u = dot(s, p) / det
        if u < 0 or u > 1:
            continue
        q = cross(s, e1)
        v = dot(direction, q) / det
        if v < 0 or u + v > 1:
            continue
        t = dot(e2, q) / det
        if 1e-6 < t < best[0]:
            best = (t, tri)
    return best


def model(path):
    """Closed-form frame for a fixture: per pixel the box-filtered RGB mean and the min and max of a scalar
    radiance over the pixel's corners and quarter points, which bound whether a pixel is fully lit or dark."""
    mats, tris, spot, camera = {}, [], None, None
    for line in path.read_text().splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] == "camera":
            camera = list(map(float, words[1:]))
        elif words[0] == "mat":
            mats[words[1]] = list(map(float, words[2:5]))
        elif words[0] == "tri":
            a, b, c = (list(map(float, words[i:i + 3])) for i in (2, 5, 8))
            tris.append((mats[words[1]], a, sub(b, a), sub(c, a)))
        elif words[0] == "spot":
            assert spot is None, "one spot light per fixture"
            spot = list(map(float, words[1:]))
        elif words == "surface_bounces 4 4 12".split():
            continue
        elif words[0] != "world":
            raise ValueError("%s: unexpected record %s" % (path, words[0]))
    eye, fwd = camera[:3], unit(sub(camera[3:6], camera[:3]))
    right = unit(cross(fwd, camera[6:9]))
    up = cross(right, fwd)
    tan_half = math.tan(camera[9] * DEG / 2)
    pos, axes = spot[:3], [spot[3:6], spot[6:9], [-x for x in spot[9:12]]]  # object X, Y, Z columns
    # Rows of the inverse 3x3 whose columns are axes.
    rows = [cross(axes[1], axes[2]), cross(axes[2], axes[0]), cross(axes[0], axes[1])]
    det = dot(axes[0], rows[0])
    cos_a = math.cos(spot[12] * DEG / 2)
    smooth = (1 - cos_a) * spot[13]
    intensity = spot[14:17]

    def radiance(px, py):
        """Scalar radiance per unit intensity, and the albedo, at a film position in pixels."""
        sx, sy = tan_half * (2 * px / W - 1), tan_half * (2 * py / H - 1)
        ray = unit([fwd[i] + sx * right[i] + sy * up[i] for i in range(3)])
        t, tri = hit(eye, ray, tris)
        if tri is None:
            return 0., (0, 0, 0)
        p = [eye[i] + t * ray[i] for i in range(3)]
        to_light = sub(pos, p)
        dist = math.sqrt(dot(to_light, to_light))
        wi = [x / dist for x in to_light]
        if hit(p, wi, tris, dist)[1] is not None:
            return 0., tri[0]
        out = [-x for x in to_light]
        local = [dot(r, out) / det for r in rows]
        x = -local[2] / math.sqrt(dot(local, local)) - cos_a
        if smooth:
            x = min(max(x / smooth, 0), 1)
            mask = x * x * (3 - 2 * x)
        else:
            mask = float(x > 0)
        normal = unit(cross(tri[2], tri[3]))
        return mask * abs(dot(normal, wi)) / (math.pi * dist * dist), tri[0]

    # Quarter-pixel lattice for the bounds and quarter-cell midpoints for the 4x4 box-filter mean.
    lattice = [[radiance(i / 4, j / 4)[0] for i in range(4 * W + 1)] for j in range(4 * H + 1)]
    frame = []
    for y in range(H):  # PFM rows run bottom to top, as does the film's Y.
        for x in range(W):
            mean = [0., 0., 0.]
            for j in range(4):
                for i in range(4):
                    value, albedo = radiance(x + (i + .5) / 4, y + (j + .5) / 4)
                    for c in range(3):
                        mean[c] += value * albedo[c] * intensity[c] / 16
            bound = [lattice[4 * y + j][4 * x + i] for j in range(5) for i in range(5)]
            frame.append((mean, min(bound), max(bound)))
    return frame


def measure(rgb, frame):
    """Closed-form errors of a frame, as a dict of measurements."""
    peak = max(max(p[0]) for p in frame)
    peak_scalar = max(p[2] for p in frame)
    lit = [i for i, (_, low, high) in enumerate(frame) if low > .02 * peak_scalar and high - low < .2 * low]
    dark = [i for i, p in enumerate(frame) if p[2] == 0]
    errors = [abs(rgb[3 * i + c] / frame[i][0][c] - 1) for i in lit for c in range(3) if frame[i][0][c]]
    total = sum(sum(p[0]) for p in frame)
    return {"lit pixels": len(lit), "dark pixels": len(dark),
            "mean rel": sum(errors) / max(len(errors), 1), "max rel": max(errors, default=0),
            "max dark": max((rgb[3 * i + c] for i in dark for c in range(3)), default=0) / peak,
            "energy ratio": sum(rgb) / total}


def problems(m):
    out = []
    if m["lit pixels"] < 50:
        out.append("only %d fully lit pixels, expected at least 50" % m["lit pixels"])
    if m["mean rel"] > MEAN:
        out.append("mean relative error %.5f on lit pixels exceeds %g" % (m["mean rel"], MEAN))
    if m["max rel"] > WORST:
        out.append("worst relative error %.5f on lit pixels exceeds %g" % (m["max rel"], WORST))
    if m["max dark"] > DARK:
        out.append("light outside the cone or in shadow: %.5f of peak exceeds %g" % (m["max dark"], DARK))
    if abs(m["energy ratio"] - 1) > ENERGY:
        out.append("energy ratio %.5f differs from 1 by more than %g" % (m["energy ratio"], ENERGY))
    return out


def read(path):
    import array

    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", "%s is not an RGB PFM" % path
        assert list(map(int, f.readline().split())) == [W, H], "%s is not %dx%d" % (path, W, H)
        assert float(f.readline()) == -1, "%s is not little-endian" % path
        rgb = array.array("f", f.read())
    assert len(rgb) == W * H * 3, "%s is truncated" % path
    return rgb


def render(exe, scene, out):
    frames = []
    for mode in ("linear", "bvh"):
        # Append rather than replace the suffix: out ends in the executable name (cone.br, cone.br-cuda),
        # so with_suffix would give every backend the same file and overwrite earlier failures.
        path = out.with_name(out.name + "." + mode + ".pfm")
        result = subprocess.run([exe, scene, path, str(W), str(H), str(SPP), "1", "37"], capture_output=True,
                                text=True, env=dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode))
        if result.returncode:
            raise RuntimeError("%s exited with %d: %s" % (exe, result.returncode, result.stderr.strip()[-800:]))
        frames.append(read(path))
    if frames[0] != frames[1]:
        raise RuntimeError("linear and BVH traversal produced different frames")
    return frames[0]


def export(name):
    blender = os.environ.get("BLENDER", "blender")
    out = BUILD / (name + ".br")
    result = subprocess.run([blender, "-b", BUILD / (name + ".blend"), "--python-exit-code", "1", "-P",
                             REPO / "tools" / "export_blender.py", "--", out], capture_output=True, text=True)
    found = []
    if result.returncode:
        found.append("export failed: " + (result.stderr + result.stdout).strip()[-800:])
    found += [line for line in result.stderr.splitlines() if "export_blender: warning" in line]
    if not found and ", 1 lights, 0 media ->" not in result.stdout:
        found.append("export did not produce exactly one light")
    return out, found


def main(argv):
    verbose = "-v" in argv
    use_blender = "--blender" in argv
    update = "--update" in argv
    exes = [a for a in argv if not a.startswith("-")]
    if not exes and not use_blender or update and not use_blender:
        sys.exit(__doc__)
    failures = []

    def report(label, m, extra=()):
        found = problems(m) + list(extra)
        if verbose:
            print(label, " ".join("%s %.5g" % kv for kv in m.items()), flush=True)
        failures.extend("%s: %s" % (label, p) for p in found)

    BUILD.mkdir(parents=True, exist_ok=True)
    if use_blender:
        blender = os.environ.get("BLENDER", "blender")
        result = subprocess.run([blender, "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__],
                                capture_output=True, text=True)
        if result.returncode:
            sys.exit("spotlights: Blender reference renders failed:\n" + (result.stderr + result.stdout)[-2000:])
        FIXTURES.mkdir(exist_ok=True)
        for name in CASES:
            exported, found = export(name)
            fixture = FIXTURES / (name + ".br")
            if not found and update:
                fixture.write_text(exported.read_text())
            elif not found and (not fixture.exists() or fixture.read_text() != exported.read_text()):
                found.append("export differs from %s; review and rerun with --update"
                             % fixture.relative_to(REPO))
            cycles = read(BUILD / (name + ".cycles.pfm"))
            report("cycles " + name, measure(cycles, model(exported)), found)
    for exe in exes:
        if not os.access(exe, os.X_OK):
            sys.exit("spotlights: %s is not an executable; build it first, for example make %s" % (exe, exe))
    for name in CASES:
        scene = FIXTURES / (name + ".br")
        if not exes:
            break
        frame = model(scene)
        for exe in exes:
            label = "%s %s" % (exe, name)
            try:
                rgb = render(exe, scene, BUILD / ("%s.%s" % (name, Path(exe).name)))
            except (RuntimeError, AssertionError) as e:
                failures.append("%s: %s" % (label, e))
                continue
            extra = []
            if use_blender:
                cycles = read(BUILD / (name + ".cycles.pfm"))
                ratio = sum(rgb) / sum(cycles)
                l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(rgb, cycles)) / sum(b * b for b in cycles))
                if verbose:
                    print(label, "Cycles energy ratio %.5f relative L2 %.5f" % (ratio, l2), flush=True)
                if abs(ratio - 1) > ENERGY or l2 > .03:
                    extra.append("Cycles energy ratio %.5f, relative L2 %.5f (limits %g, 0.03)"
                                 % (ratio, l2, ENERGY))
            report(label, measure(rgb, frame), extra)
    if failures:
        print("\n".join("spotlights: FAIL " + f for f in failures), file=sys.stderr)
        print("spotlights: frames are in %s; rerun with -v for all measurements" % BUILD.relative_to(REPO),
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        blender_scenes()
    else:
        main(sys.argv[1:])
