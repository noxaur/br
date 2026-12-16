"""Hit-only image emission parity against frozen Cycles ROI metrics, using only the public renderer CLI.

  python3 tests/sky_parity.py path/to/renderer

Renders the frozen tests/sky_parity/CASE.br files: an emitter whose radiance is the square of a bilinear,
Extend-clamped linear texture times max(floor, bias + scale x diffuse depth), seen directly and lighting a
diffuse floor and wall, plus a constant-emission control. Cycles references use the same Blender graph
(Vector Math Multiply of one Image Texture Color by itself, Light Path Diffuse Depth through Math Multiply, Add
and Maximum) with Emission Sampling None. Each channel of each ROI mean must lie within REL x |reference| + ABS
+ 3 x the Cycles seed-to-seed spread. Directly seen emitter ROIs are tight; floor and wall ROIs allow path noise.
No Blender is needed; tests/sky_parity/regenerate.py rebuilds the files. Silent on parity; one line per failing
ROI otherwise, exit status 1.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "sky_parity"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "SkyCam", 48, 36, 4
SPP, SEED = 1024, 7
LIMITS = {"emitter": (0.01, 1e-4), "extend": (0.01, 1e-4),
          "floor_near": (0.04, 2e-4), "floor_far": (0.04, 2e-4), "wall": (0.04, 2e-4)}


def main(renderer):
    metrics_path = HERE / "metrics.json"
    assert metrics_path.is_file(), "no frozen metrics; run tests/sky_parity/regenerate.py"
    metrics = json.loads(metrics_path.read_text())
    ref = metrics["reference"]
    require_match(ref, provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH, height=HEIGHT,
                                  depth=DEPTH, inputs=()))
    w, h, failures = WIDTH, HEIGHT, []
    with Render(renderer) as render:
        for case, frozen in metrics["cases"].items():
            scene = HERE / f"{case}.br"
            assert hashlib.sha256(scene.read_bytes()).hexdigest() == frozen["candidate_sha256"], \
                f"{scene.name} changed since regeneration"
            try:
                pixels = render.file(scene, w, h, SPP, DEPTH, SEED)
            except AssertionError as error:
                failures.append(f"{case}: {error}")
                continue
            for name, (x0, y0, x1, y1) in metrics["rois"].items():
                got = [sum(pixels[(h - 1 - y) * w + x][c] for y in range(y0, y1) for x in range(x0, x1))
                       / ((x1 - x0) * (y1 - y0)) for c in range(3)]
                *want, spread = frozen["rois"][name]
                rel, abs_ = LIMITS[name]
                limits = [rel * abs(v) + abs_ + 3 * spread for v in want]
                if any(abs(g - v) > lim for g, v, lim in zip(got, want, limits)):
                    failures.append(f"{case} {name}: got {[round(v, 5) for v in got]}, "
                                    f"Cycles {[round(v, 5) for v in want]}, limit {[round(v, 5) for v in limits]}")
    for line in failures:
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
