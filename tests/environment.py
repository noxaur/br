"""Public environment checks. Add --live for Blender export and Cycles comparison.

python3 tests/environment.py build/br --live --keep build/atlas
"""
import argparse
import math
from pathlib import Path
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SEED = 361
# Blender 5.3 linear RGB means, generated with environment_blender/generate.py.
FROZEN = {
    "floor": (.656261, .675088, .725405),
    "fog": (.480233, .093932, .173541),
    "absorb": (.530233, .131915, .173522),
    "rotated-floor": (.656260, .421872, .728623),
    "rotated-metal": (.656267, .421870, .656261),
    "rotated-fog": (.480280, .169264, .178925),
}
FLAGS = {case: " novolume" if case == "absorb" else " nocamera" for case in FROZEN}
IDENTITY = " mapping 1 0 0 0 0 1 0 0 0 0 1 0"
ROTATE_Y = " mapping 0 0 1 0 0 1 0 0 -1 0 0 0"
MEDIUM = "medium -1 -1 -1 1 1 1 .45 .45 .45 0 .1 .2 .55 0\n"
FLOOR = ("mat floor .5 .75 1\ntri floor -4 -4 0 4 -4 0 4 4 0\n"
         "tri floor -4 -4 0 4 4 0 -4 4 0\n")


def run(*args, reject=False):
    result = subprocess.run(list(map(str, args)), capture_output=True, text=True, timeout=180)
    log = result.stdout + result.stderr
    if (not reject and result.returncode) or (reject and (result.returncode <= 0 or not result.stderr.strip())):
        raise AssertionError(f"{args} exited {result.returncode}\n{log}")
    return log


def read(path, size):
    with path.open("rb") as f:
        if (f.readline().strip() != b"PF" or list(map(int, f.readline().split())) != [size, size]
                or float(f.readline()) != -1):
            raise AssertionError(f"bad PFM header {path}")
        values = struct.unpack(f"<{size * size * 3}f", f.read())
        if not all(map(math.isfinite, values)):
            raise AssertionError(f"nonfinite values in {path}")
        return values


def render(renderer, scene, size=16, spp=2048):
    path = scene.with_suffix(".actual.pfm")
    path.unlink(missing_ok=True)
    run(renderer, scene, path, size, size, spp, 8, SEED)
    return read(path, size)


def means(values):
    return tuple(sum(values[i::3]) * 3 / len(values) for i in range(3))


def close(name, actual, target, tolerance):
    if max(abs(a-b) for a, b in zip(actual, target)) > tolerance:
        raise AssertionError(f"{name}, seed {SEED}: got {actual}, expected {target} within {tolerance}")


def texel(x, y):
    return (x / 8, y / 8, ((x + 3*y) % 5) / 8)


def sample(x, y):
    left, bottom = math.floor(x-.5), math.floor(y-.5)
    expected = [0.] * 3
    for i in (left, left+1):
        for j in (bottom, bottom+1):
            weight = (1-abs(i+.5-x)) * (1-abs(j+.5-y))
            for c, value in enumerate(texel(i % 8, j % 4)):
                expected[c] += weight * value * (3-c)
    return expected


def visibility(renderer, root, header):
    # Split one frame into disjoint classes of escaping rays. Isolate each
    # with every other visibility switch off, including camera and scatter.
    flags = ("camera", "diffuse", "glossy", "transmission", "volume")

    def material(suffix):
        return FLOOR.replace("1\n", "1 " + suffix + "\n", 1)

    # The tilted diffuse plane and mirror can exchange several bounces.
    # Frozen red means from environment_blender/visibility.py (Blender 5.3).
    corner = ("mat ramp 1 1 1\n"
              "tri ramp -2.828427 -4 2.828427 2.828427 -4 -2.828427 2.828427 4 -2.828427\n"
              "tri ramp -2.828427 -4 2.828427 2.828427 4 -2.828427 -2.828427 4 2.828427\n"
              "mat mirror 1 1 1 principled 1 0 multiscatter\n"
              "tri mirror 3 -4 -4 3 -4 4 3 4 4\n"
              "tri mirror 3 -4 -4 3 4 4 3 4 -4\n")
    corner_means = {"diffuse": .621902, "glossy": .375892}
    white = material("principled .25 .5 multiscatter").replace(".5 .75 1", "1 1 1")
    mixed_means = {"diffuse": .731831, "glossy": .268247}
    for kind, env in (("constant", ""), ("mapped", " environment sky" + ROTATE_Y)):
        def frame(name, geometry, enabled):
            scene = root / f"visibility-{kind}-{name}.br"
            hidden = "".join(" no" + f for f in flags if f not in enabled)
            scene.write_text(header + f"world 1 1 1{hidden}{env}\n" + geometry)
            return render(renderer, scene, 6, 1024)

        for name, geometry, paths in (
                ("camera", "", ("camera",)),
                ("portal", material("portal 0 0 -1"), ("camera",)),
                ("corner", corner, ("diffuse", "glossy")),
                ("diffuse", FLOOR, ("diffuse",)),
                ("metal", material("principled 1 .27 multiscatter"), ("glossy",)),
                ("glass", material("glass 1.5"), ("glossy", "transmission")),
                ("white", white, ("diffuse", "glossy")),
                ("layered", material("principled .35 .4 multiscatter"), ("diffuse", "glossy")),
                ("fog", MEDIUM, ("camera", "volume"))):
            full = frame(name, geometry, flags)
            excluded = frame(name + "-hidden", geometry, set(flags) - set(paths))
            close((kind, name, "hidden"), excluded, [0.] * len(full), 0)
            parts = []
            for path in paths:
                part = frame(name + "-" + path, geometry, [path])
                if min(means(part)) < .001:
                    raise AssertionError(f"{kind} {name} {path} missing at seed {SEED}")
                if name == "corner" and kind == "constant":
                    close(path, means(part), (corner_means[path],) * 3, .006)
                if name == "white" and kind == "constant":
                    close(path, means(part), (mixed_means[path],) * 3, .004)
                if name == "glass" and kind == "constant":
                    # Near normal incidence at IOR 1.5, 4% reflects and 96% refracts.
                    weight = .04 if path == "glossy" else .96
                    close(path, means(part), (.5 * weight, .75 * weight, weight), .004)
                parts.append(part)
            close((kind, name, "sum"), means(list(map(sum, zip(*parts)))), means(full), .002)

        # World visibility cannot switch off unrelated light sources.
        emissive = material("emission .25 .5 1")
        close(kind, means(frame("emitter", emissive, [])), (.25, .5, 1), 1e-6)
    print(f"world visibility: constant and mapped path partitions and emission passed, seed {SEED}")


def sky_patch(renderer, root):
    # An isolated texel has a bilinear tent in longitude and latitude.
    # Integrate that tent times cos(latitude)*sin(latitude) over the
    # upper hemisphere, then divide by pi for the white Lambertian floor.
    w, h, x, y = 128, 64, 37, 47
    step = math.pi / h
    theta = (y+.5)*step - math.pi/2
    expected = 4096 * math.sin(2*theta) * step/w * (math.sin(step)/step)**2
    rows = [["0"*24]*w for _ in range(h)]
    rows[y][x] = struct.pack(">3f", 1, 1, 1).hex()
    scene = root / "sky-patch.br"
    scene.write_text("camera 0 0 1 0 0 0 0 1 0 30\n" + f"tex sky {w} {h} linear\n"
                     + "".join("row " + "".join(row) + "\n" for row in rows)
                     + "world 4096 4096 4096 environment sky poles\n"
                     + FLOOR.replace(".5 .75 1", "1 1 1"))
    pixels = render(renderer, scene, 8, 64)
    close("diffuse sky patch", means(pixels), (expected,)*3, .08)
    assert min(pixels) > 0, "bright sky patch missed by an entire pixel"

    # An unclipped unit contribution must stay at one under a unit clamp.
    # Applying the clamp to proposal weights darkens this constant sky.
    scene = root / "sky-clamp.br"
    scene.write_text("camera 0 0 1 0 0 0 0 1 0 30\ntex sky 1 1 linear\nrow " +
                     "3f800000"*3 + "\nworld 1 1 1 environment sky poles\nhit_clamp 1 0\n" +
                     FLOOR.replace(".5 .75 1", "1 1 1"))
    close("clamped sky", means(render(renderer, scene, 4, 256)), (1,)*3, 1e-5)


def properties(renderer, root):
    sky_patch(renderer, root)
    # The atlas is half the radiance of the packed EXR, with twice the strength.
    atlas = "tex sky 8 4 linear\n"
    for y in range(4):
        atlas += "row " + "".join(struct.pack(">3f", *texel(x, y)).hex() for x in range(8)) + "\n"
    # Aim the camera at known points in texture space, including both sides
    # of the seam and within a half texel of each pole.
    rng = random.Random(SEED)
    probes = [(0, 2), (.15, 1.5), (7.8, 2.5), (2, 2), (6, 2), (4, 2),
              (4.5, .08), (3.5, 3.92), (1.5, .5)]
    probes.extend((rng.random()*8, rng.uniform(.1, 3.9)) for _ in range(5))
    for index, (x, y) in enumerate(probes):
        az = (4 - x) * math.pi / 4
        el = (y - 2) * math.pi / 4
        dx, dy = math.cos(el)*math.cos(az), math.cos(el)*math.sin(az)
        scene = root / f"probe-{index}.br"
        scene.write_text(f"camera 0 0 0 {dx} {dy} {math.sin(el)} 0 0 1 .01\n" + atlas
                         + "world 3 2 1 environment sky\n")
        close(scene, render(renderer, scene, 1, 64), sample(x, y), .002)

    # Use non-unit camera targets so translation depends on normalizing the ray first.
    mapped = [
        (IDENTITY, lambda x, y, z: (x, y, z)),
        (ROTATE_Y, lambda x, y, z: (z, y, -x)),
        (" mapping 0 -1 0 0 1 0 0 0 0 0 1 0", lambda x, y, z: (-y, x, z)),
        (" mapping 0 0 -2 .3 0 .5 0 -.2 1 0 0 .1", lambda x, y, z: (.3-2*z, .5*y-.2, x+.1)),
        (" mapping" + " 0"*12, lambda x, y, z: (0, 0, 0)),
    ]
    for index, (suffix, transform) in enumerate(mapped):
        for j, target in enumerate(((2, -3, 4), (-4, 5, -1))):
            scene = root / f"mapped-{index}-{j}.br"
            scene.write_text("camera 0 0 0 %s %s %s 0 0 1 .01\n" % target + atlas
                             + f"world 3 2 1 environment sky{suffix}\n")
            x, y, z = transform(*(v / math.hypot(*target) for v in target))
            u = 4 - 4 * math.atan2(y, x) / math.pi
            v = 2 + 4 * math.atan2(z, math.hypot(x, y)) / math.pi
            close(scene, render(renderer, scene, 1, 64), sample(u, v), .002)

    header = "camera 0 0 3 0 0 2 0 1 0 17.0615316\n" + atlas
    visibility(renderer, root, header)
    for case, target in FROZEN.items():
        scene = root / f"frozen-{case}.br"
        suffix = ROTATE_Y if case.startswith("rotated-") else ""
        geometry = FLOOR if case.endswith("floor") else MEDIUM
        if case == "rotated-metal":
            geometry = FLOOR.replace("1\n", "1 principled 1 0 multiscatter\n", 1)
        scene.write_text(header + f"world 3 3 3{FLAGS[case]} environment sky{suffix}\n" + geometry)
        close(scene, means(render(renderer, scene)), target, .0025)
    for name, record in (("dark", "0 0 0"), ("hidden", "3 3 3 nocamera novolume")):
        scene = root / f"{name}.br"
        scene.write_text(header + f"world {record} environment sky\n" + MEDIUM)
        close(scene, means(render(renderer, scene, 4, 32)), (0, 0, 0), 0)
    invalid = ["environment", "environment missing", "environment sky extra",
               "environment sky nocamera", "environment sky environment sky", IDENTITY,
               "environment sky mapping", "environment sky" + IDENTITY[:-2],
               "environment sky" + IDENTITY + " 1", "environment sky" + IDENTITY + ROTATE_Y]
    invalid.extend(("nodiffuse nodiffuse", "noglossy noglossy", "notransmission notransmission",
                    "noglossy nodiffuse", "notransmission noglossy", "nodiffuse nocamera",
                    "novolume notransmission", "environment sky nodiffuse"))
    invalid.extend("environment sky" + IDENTITY[:-1] + x for x in ("nan", "inf", "1e30", "junk"))
    for index, suffix in enumerate(invalid):
        scene = root / f"bad-{index}.br"
        scene.write_text(header + f"world 1 1 1 {suffix}\n")
        output = scene.with_suffix(".pfm")
        output.unlink(missing_ok=True)
        run(renderer, scene, output, 1, 1, 1, 1, SEED, reject=True)
        if output.exists():
            raise AssertionError(f"invalid {scene} left a frame")
    print(f"environment: {len(probes)} directional and {2*len(mapped)} mapped probes, "
          f"{len(FROZEN)} frozen Cycles means, 2 dark and {len(invalid)} invalid controls passed")


def live(renderer, root, blender):
    from environment_blender.visibility import live as live_visibility
    live_visibility(renderer, root / "visibility", blender)
    run(blender, "-b", "--factory-startup", "--python-exit-code", 1, "-P",
        HERE / "environment_blender/generate.py", "--", root)
    unsupported = {"varying-strength": "world strength is linked", "linked": "world color is linked",
                   "wrong-input": "world color is linked", "mirror": "world color is linked"}
    cameras = ("strength", "seam", "east", "north", "south", "generated", "identity")
    transforms = ("point", "vector", "texture", "normal")
    programs = tuple(unsupported)
    unsupported = {"unsupported-" + case: diagnostic for case, diagnostic in unsupported.items()}
    for case in (*cameras, *transforms, *FROZEN, *programs, *unsupported):
        scene = root / f"{case}.br"
        log = run(blender, "-b", scene.with_suffix(".blend"), "--python-exit-code", 1, "-P",
                  HERE.parent / "tools/export_blender.py", "--", scene)
        world, = [line for line in scene.read_text().splitlines() if line.startswith("world ")]
        if case in unsupported:
            if "export_blender: warning: " + unsupported[case] not in log or len(world.split()) != 4:
                raise AssertionError(f"{case}: expected warning and fallback\n{world}\n{log}")
            continue
        prefix, _, mapping = world.partition(" mapping ")
        transformed = case in transforms or case.startswith("rotated-")
        if case in programs:
            if "export_blender: warning:" in log or "shade world " not in scene.read_text():
                raise AssertionError(f"{case}: expected executable world graph\n{world}\n{log}")
        elif ("export_blender: warning:" in log or prefix.split()[4:-1] != FLAGS.get(case, "").split() + ["environment"]
                or len(mapping.split()) != (12 if transformed else 0)):
            raise AssertionError(f"{case}: unexpected export\n{world}\n{log}")
        ref = read(scene.with_suffix(".pfm"), 16)
        if case in FROZEN:
            close(case, means(ref), FROZEN[case], .001)
        errors = [a-b for a, b in zip(render(renderer, scene), ref)]
        rmse = math.sqrt(sum(x*x for x in errors) / len(errors))
        bias = max(map(abs, means(errors)))
        print(f"environment {case}: Cycles RMSE {rmse:.6g}, max channel mean error {bias:.6g}")
        if rmse > .008 or bias > .0025:
            raise AssertionError(f"{scene}: differs from Cycles, seed {SEED}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--keep", type=Path)
    args = parser.parse_args()
    root = (args.keep or Path(tempfile.mkdtemp())).resolve()
    try:
        root.mkdir(exist_ok=True, parents=True)
        properties(args.renderer, root)
        if args.live:
            live(args.renderer, root, args.blender)
    except Exception:
        print(f"Environment failure, seed {SEED}. Scenes and renders saved in {root}")
        print("Replay with", shlex.join([sys.executable, *sys.argv]))
        raise
    if not args.keep:
        shutil.rmtree(root)
