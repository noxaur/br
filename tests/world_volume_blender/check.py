"""Check public world visibility, volume bounce limits and linear images against Blender.

python3 tests/world_volume_blender/check.py build/br [build/br-metal ...] [--keep DIR]
Use --keep to retain the exported scenes and linear images alongside each Blender fixture.
"""
import argparse
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
EXPORTER = HERE.parents[1] / "tools/export_blender.py"
CASES = ("single", "double", "multiple", "nocamera", "novolume", "blocked")


def run(*cmd):
    result = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    log = result.stdout + result.stderr
    if result.returncode:
        raise AssertionError(f"{cmd} exited {result.returncode}\n{log}")
    return log


def read(path):
    with path.open("rb") as file:
        if file.readline().strip() != b"PF" or file.readline().split() != [b"16", b"16"] or float(file.readline()) != -1:
            raise AssertionError(f"{path}: unexpected PFM header")
        rgb = struct.unpack("<768f", file.read())
        if not all(math.isfinite(x) for x in rgb):
            raise AssertionError(f"{path}: nonfinite RGB")
        return rgb


def means(values):
    return tuple(sum(values[c::3]) / 256 for c in range(3))


def integrate():
    """Uniform film, uniform depth along each chord and isotropic solid angle in the cube."""
    rng = random.Random(920)
    samples = 150_000
    direct, one, two, blocked = ([0.] * 3 for _ in range(4))

    def chord(p):
        mu, phi = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)
        r = math.sqrt(1 - mu * mu)
        direction = (r * math.cos(phi), r * math.sin(phi), mu)
        length = min((math.copysign(1, d) - a) / d for a, d in zip(p, direction) if d)
        return direction, length

    for _ in range(samples):
        x, y = rng.uniform(-.15, .15), rng.uniform(-.15, .15)
        stretch = math.hypot(x, y, 1)
        z = rng.uniform(0, 2)
        p = (x * (2 + z), y * (2 + z), 1 - z)
        direction, length = chord(p)
        hidden = direction[2] < 0 and all(
            abs(p[i] + direction[i] * (-1.25 - p[2]) / direction[2]) <= 8 for i in range(2))
        t = rng.uniform(0, length)
        _, last = chord(tuple(a + d*t for a, d in zip(p, direction)))
        for c, (sky, k) in enumerate(zip((.625, .9375, 1.25), (.6, 1.1, 2.6))):
            direct[c] += sky * math.exp(-2 * stretch * k)
            weight = 2 * stretch * .6 * sky * math.exp(-z * stretch * k)
            first = weight * math.exp(-k * length)
            one[c] += first
            if not hidden:
                blocked[c] += first
            two[c] += weight * length * .6 * math.exp(-k * (t + last))
    terms = {"single": (direct, one), "double": (direct, one, two),
             "nocamera": (one,), "novolume": (direct,), "blocked": (blocked,)}
    return {case: tuple(sum(v) / samples for v in zip(*parts)) for case, parts in terms.items()}


def export(scene):
    case = scene.stem
    log = run("blender", "-b", scene.with_suffix(".blend"), "--python-exit-code", 1, "-P", EXPORTER, "--", scene)
    lines = scene.read_text().splitlines()
    world = [line.split() for line in lines if line.startswith("world ")]
    flags = [case] if case in ("nocamera", "novolume") else []
    limits = [line for line in lines if line.startswith("volume_bounces ")]
    bounces = {"double": 1, "multiple": 6}.get(case, 0)
    expected = [] if case == "novolume" else [f"volume_bounces {bounces}"]
    if ("export_blender: warning:" in log or len(world) != 1 or world[0][4:] != flags
            or tuple(map(float, world[0][1:4])) != (.625, .9375, 1.25) or limits != expected):
        raise AssertionError(f"{case}: unexpected world or bounce settings\n{lines}\n{log}")


def compare(renderer, scene, ref):
    path = scene.with_suffix(f".{renderer.name}.pfm")
    run(renderer, scene, path, 16, 16, 4096, 8, 451)
    errors = [v - r for v, r in zip(read(path), ref)]
    rmse = math.sqrt(sum(e*e for e in errors) / len(errors))
    bias = max(map(abs, means(errors)))
    print(f"{renderer} {scene.stem} Cycles RMSE {rmse:.6g}, max channel mean error {bias:.6g}")
    if rmse > .009 or bias > .0015:
        raise AssertionError(f"{path}: world radiance differs from Cycles, seed 451")


def check(root, renderers):
    run("blender", "-b", "--factory-startup", "--python-exit-code", 1, "-P", HERE / "generate.py", "--", root)
    predictions = integrate()
    for case in CASES:
        scene = root / f"{case}.br"
        export(scene)
        reference = read(scene.with_suffix(".pfm"))
        print(case, "Cycles", means(reference), "independent", predictions.get(case))
        if case in predictions and max(abs(a-b) for a, b in zip(means(reference), predictions[case])) > .002:
            raise AssertionError(f"{case}: Cycles differs from independent integration, seed 920")
        for renderer in renderers:
            compare(renderer, scene, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderers", nargs="+", type=Path)
    parser.add_argument("--keep", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check((args.keep or Path(tmp)).resolve(), args.renderers)
