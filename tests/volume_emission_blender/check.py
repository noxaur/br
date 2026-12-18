"""Compare public exports and linear br images to Cycles on synthetic homogeneous slabs.

python3 tests/volume_emission_blender/check.py build/br [build/br-metal ...] [--keep DIR]
Keep the Blender scenes, references, exports and renders for replay with the same command.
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
CASES = ("clear", "absorb", "add", "glass", "scatter", "single", "double", "indirect", "dark", "linked")
LIGHT_CASES = tuple(f"{kind}_{order}" for kind in ("point", "sun", "mesh") for order in ("single", "double", "indirect")) + ("hidden_single",)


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


def check_export(case, path, log):
    media = [line.split() for line in path.read_text().splitlines() if line.startswith("medium ")]
    warnings = [line for line in log.splitlines() if "export_blender: warning:" in line]
    if case == "linked":
        if media or not any("Emission Coefficients is linked" in line for line in warnings):
            raise AssertionError(f"{case}: expected warning and omission, got {media} {warnings}")
        return
    limits = [line.split() for line in path.read_text().splitlines() if line.startswith("volume_bounces ")]
    expected = {"single": "0", "double": "1", "indirect": "6", "scatter": "6"}
    order = case.rpartition("_")[2]
    if case == "hidden_single":
        order = ""
        lines = path.read_text().splitlines()
        hidden = {line.split()[1] for line in lines if line.startswith("mat ") and line.endswith(" novolume")}
        faces = [line.split()[1] for line in lines if line.startswith("tri ")]
        if len(faces) != 2 or set(faces) != hidden:
            raise AssertionError(f"{case}: expected two volume-hidden triangles, got {faces}, {hidden}")
    if limits != ([["volume_bounces", expected[order]]] if order in expected else []):
        raise AssertionError(f"{case}: unexpected volume bounce export {limits}")
    suffix = ["interior"] if case == "glass" else []
    if case != "dark" and case not in LIGHT_CASES:
        rgb = {"add": [.375, .625, 1.25], "scatter": [0, .5, 1.25]}.get(case, [.125, .5, 1.25])
        suffix += ["emission", *map(str, rgb)]
    if warnings or len(media) != 1 or media[0][15:] != suffix:
        raise AssertionError(f"{case}: expected one medium with suffix {suffix}, got {media} {warnings}")


def check_reference(case, reference):
    """Confirm Blender's bounce setting against independent integration of the unit-half-width cube."""
    rng = random.Random(1)
    samples = 100_000
    total = [0., 0., 0.]
    kind, _, order = case.rpartition("_")

    def lighting(p):
        # Incident irradiance times isotropic phase, and shadow distance
        # within the cube. The point exits through the x or z face.
        x, y, z = p
        if kind == "mesh":
            # The sampled point lies on x=2 within the cube's y,z bounds.
            # The chord leaves through x=1. Radiance 2, area 4, cosine (2-x)/r.
            r = math.hypot(2-x, rng.uniform(-1, 1)-y, rng.uniform(-1, 1)-z)
            return 8 * (2-x) / (4 * math.pi * r**3), r * (1-x) / (2-x)
        if kind == "sun":
            return 2 / (4 * math.pi), 1 - z
        r2 = (2-x)**2 + y*y + (2-z)**2
        exit_fraction = min((1-x)/(2-x), (1-z)/(2-z))
        return 128 / ((4 * math.pi)**2 * r2), math.sqrt(r2) * exit_fraction

    def isotropic_chord(p):
        mu, phi = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)
        r = math.sqrt(1 - mu * mu)
        direction = (r * math.sin(phi), r * math.cos(phi), mu)
        return direction, min((math.copysign(1, d) - a) / d for a, d in zip(p, direction) if d)

    for _ in range(samples):
        # Uniform film, uniform vertical depth and isotropic direction.
        x, y = rng.uniform(-.15, .15), rng.uniform(-.15, .15)
        stretch = math.hypot(x, y, 1)
        z = rng.uniform(0, 2)
        p = (x * (2 + z), y * (2 + z), 1 - z)
        direction, chord = isotropic_chord(p)
        if order == "double":
            # Uniform second vertex on the chord.
            t = rng.uniform(0, chord)
            q = tuple(a + d*t for a, d in zip(p, direction))
            if kind:
                second, shadow2 = lighting(q)
            else:
                _, last = isotropic_chord(q)
        if kind:
            first, shadow1 = lighting(p)
            for c, k in enumerate((.6, 1.1, 2.6)):
                incident = first * math.exp(-k * shadow1)
                if order == "double":
                    incident += chord * .6 * second * math.exp(-k * (t + shadow2))
                total[c] += 2 * stretch * .6 * math.exp(-z * stretch * k) * incident
            continue
        for c, (k, j) in enumerate(zip((.3, .8, 2.3), (.125, .5, 1.25))):
            direct = j / k * -math.expm1(-2 * stretch * k)
            incident = j / k * -math.expm1(-chord * k)
            if case == "double":
                incident += chord * .3 * math.exp(-t*k) * j / k * -math.expm1(-last*k)
            total[c] += direct + 2 * stretch * .3 * math.exp(-z * stretch * k) * incident
    print(f"{case} independent RGB means", *(round(v / samples, 6) for v in total))
    for c in range(3):
        mean = sum(reference[c::3]) / 256
        if abs(mean - total[c] / samples) > (.0008 if kind else .002):
            raise AssertionError(f"{case}: Cycles channel {c} mean {mean}, expected {total[c] / samples}")


def compare(case, renderer, scene, reference):
    path = scene.with_suffix(f".{renderer.name}.pfm")
    run(renderer, scene, path, 16, 16, 4096 if case in LIGHT_CASES or case in ("single", "double") else 512, 8, 43)
    got = read(path)
    error = [x - y for x, y in zip(got, reference)]
    rmse = math.sqrt(sum(x*x for x in error) / len(error))
    bias = max(abs(sum(error[c::3]) / 256) for c in range(3))
    # Random walks and Fresnel branching add noise. Bound both pixel error and systematic color shift.
    noisy = case in ("glass", "scatter")
    print(f"{renderer} {case}: Cycles RMSE {rmse:.5g}, max channel mean error {bias:.5g}")
    # The original 512 spp six-bounce Cycles image has higher pixel noise.
    limits = {"single": (.004, .001), "double": (.005, .001), "indirect": (.009, .0015)}
    max_rmse, max_bias = limits.get(case, (.03, .008) if noisy else (.001, .0003))
    if case in LIGHT_CASES:
        max_rmse, max_bias = .0015, .00035
    if rmse > max_rmse or bias > max_bias:
        raise AssertionError(f"{path}: volume radiance differs from Cycles, seed 43")


def check(root, renderers):
    root.mkdir(parents=True, exist_ok=True)
    if not all((root / f"{case}.blend").exists() and (case == "linked" or (root / f"{case}.pfm").exists())
               for case in CASES + LIGHT_CASES):
        run("blender", "-b", "--factory-startup", "--python-exit-code", 1, "-P", HERE / "generate.py", "--", root)
    for case in CASES + LIGHT_CASES:
        scene = root / f"{case}.br"
        log = run("blender", "-b", scene.with_suffix(".blend"), "--python-exit-code", 1, "-P", EXPORTER, "--", scene)
        check_export(case, scene, log)
        if case != "linked":
            reference = read(scene.with_suffix(".pfm"))
            if case != "hidden_single" and case.rpartition("_")[2] in ("single", "double"):
                check_reference(case, reference)
            if (max(reference) == 0) != (case in ("dark", "hidden_single")):
                raise AssertionError(f"{case}: unexpected Cycles brightness")
            for renderer in renderers:
                compare(case, renderer, scene, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderers", nargs="+", type=Path)
    parser.add_argument("--keep", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check((args.keep or Path(tmp)).resolve(), args.renderers)
