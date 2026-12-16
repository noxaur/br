"""Smooth dielectric parity against frozen Cycles ROI metrics, using only the public renderer CLI.

  python3 tests/glass_paths.py path/to/renderer [CASE ...]

Renders the frozen tests/glass_paths/CASE.br exports of closed, outward-wound glass meshes in front of a warm
emitter under a cool world (see tests/glass_paths/scene.py): Fresnel at normal incidence and, with the slab turned
75 and 86 degrees, at about 76 and 87 degrees along the ROI rays; matched Glass BSDF and Principled full-
transmission tints at 0 and 75 degrees (Glass tints reflection and both transmissions by Color, Principled reflects
white and tints each transmission by sqrt(Base Color)); IOR 1 and 1.001 at 60 degrees; and a right-angle prism
whose hypotenuse is met from inside at 45 degrees, beyond the critical angle at IOR 1.5 and 1.45 and just inside it
at 1.38. control has no glass. area_* cases light the glass only with a camera-invisible rectangular or elliptical
Blender Area light, seen through a normal-incidence slab (also at 2.5 times the power, turned away, behind a black
occluder, and without glass) and in a 75 degree slab's reflection. Cycles adds power x color / (pi x area) to the
world behind the light.

Each case fails if the exporter warned when it was frozen, if any pixel is negative or above the brightest source
times BOUND (the frozen per-case bound: the camera is outside every glass object, tints are at most one, and an
Area light adds to the world behind it), or if a channel of an ROI mean lies outside REL x |Cycles| + ABS + 3 x the
Cycles seed-to-seed spread. No Blender is needed; tests/glass_paths/regenerate.py rebuilds the files. Silent on
parity; one line per failure otherwise, exit status 1.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "glass_paths"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "GlassCam", 48, 36, 8
SPP, SEED = 8192, 7  # br may be less stratified than Cycles; keep its ROI noise well inside the limits
LIMITS = {"glass": (0.01, 1e-3), "frame": (0.02, 1e-3)}
BOUND = 1.02  # times the brightest source radiance, with room for per-pixel sampling noise


def check_inputs(render):
    # Two oppositely wound faces of a slab covering the camera. An index-matched
    # interface transmits every ray, but each crossing still costs a depth step.
    scene = """camera 0 0 3 0 0 0 0 1 0 5
world 1 1 1
mat slab .25 1 .5 glass {}
tri slab -2 -2 1 2 -2 1 0 2 1
tri slab -2 -2 0 0 2 0 2 -2 0
"""
    for suffix, tint in [("1", (.0625, 1, .25)), ("1 principled noshadow", (.25, 1, .5))]:
        for depth, expected in [(1, (0, 0, 0)), (2, tint)]:
            for pixel in render(scene.format(suffix), 3, 3, 4, depth, 7):
                assert max(abs(a - b) for a, b in zip(pixel, expected)) < 1e-5, (suffix, depth, pixel)
    for suffix in ("", "nan", "inf", "0", "-1", ".099", "10.01", "1 emission 1 1 1", "1 principled 0 .5"):
        render.reject(scene.format(suffix), 3, 3, 1, 2, 7)


def check_regions(renderer, only, *, root, camera, spp, tolerances, inputs=None):
    metrics_path = root / "metrics.json"
    assert metrics_path.is_file(), f"no frozen metrics; run {root}/regenerate.py"
    metrics = json.loads(metrics_path.read_text())
    require_match(metrics["reference"], provenance(root / "scene.py", frame=FRAME, camera=camera, width=WIDTH,
                                                   height=HEIGHT, depth=DEPTH, inputs=()))
    unknown = set(only) - set(metrics["cases"])
    assert not unknown, f"unknown cases {sorted(unknown)}"
    w, h, failures = WIDTH, HEIGHT, []
    with Render(renderer) as render:
        if inputs and not only:
            inputs(render)
        for case, frozen in metrics["cases"].items():
            if only and case not in only:
                continue
            scene = root / f"{case}.br"
            assert hashlib.sha256(scene.read_bytes()).hexdigest() == frozen["candidate_sha256"], \
                f"{scene.name} changed since regeneration"
            for warning in frozen["export_warnings"]:
                failures.append(f"{case}: exporter warned: {warning}")
            try:
                pixels = render.file(scene, w, h, spp, DEPTH, SEED)
            except AssertionError as error:
                failures.append(f"{case}: {error}")
                continue
            low, high = min(min(p) for p in pixels), max(max(p) for p in pixels)
            if low < 0 or high > BOUND * frozen["bound"]:
                failures.append(f"{case}: pixel range [{low:.5g}, {high:.5g}] "
                                f"outside [0, {BOUND * frozen['bound']:.5g}]")
            for name, roi in frozen["rois"].items():
                x0, y0, x1, y1 = roi["box"]
                got = [sum(pixels[(h - 1 - y) * w + x][c] for y in range(y0, y1) for x in range(x0, x1))
                       / ((x1 - x0) * (y1 - y0)) for c in range(3)]
                rel, abs_ = tolerances[name]
                limits = [rel * abs(v) + abs_ + 3 * roi["spread"] for v in roi["rgb"]]
                if any(abs(g - v) > lim for g, v, lim in zip(got, roi["rgb"], limits)):
                    failures.append(f"{case} {name}: got {[round(v, 5) for v in got]}, "
                                    f"Cycles {[round(v, 5) for v in roi['rgb']]}, "
                                    f"limit {[round(v, 5) for v in limits]}")
    for line in failures:
        print(line)
    return 1 if failures else 0


def main(renderer, only=()):
    return check_regions(renderer, only, root=HERE, camera=CAMERA, spp=SPP, tolerances=LIMITS, inputs=check_inputs)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
