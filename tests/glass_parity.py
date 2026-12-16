"""Smooth glass parity against frozen Cycles ROI references, using only the public renderer CLI.

  python3 tests/glass_parity.py path/to/renderer

Renders the frozen exports in tests/glass_parity/exports.tar.xz: Glass BSDF slabs (IOR 1, 1.33, 1.5 and 1.9,
thickness 0.1 to 1.5, turned 0 to 60 degrees), smooth spheres (IOR 1 to 1.9) and a 1.63 sphere holding a closed
air bubble of relative IOR 1/1.63, all in front of a grid of colored emissive tiles with a bright key quad placed
where a dielectric reflects it. Each ROI mean (see tests/glass_parity/scene.py) must lie, per channel, within
REL x |Cycles| + ABS + 3 x (Cycles seed-to-seed spread + renderer seed-to-seed spread), comparing
the mean of two renderer seeds with the mean of two Cycles seeds. No Blender is needed;
tests/glass_parity/regenerate.py rebuilds the files. Silent on parity; one line per failing ROI otherwise, exit
status 1.
"""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "glass_parity"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "GlassCam", 96, 72, 8
SPP, SEEDS = 1024, (11, 12)
# The direct backdrop is noiseless. Transmission picks Fresnel reflection at random, so its means carry a little
# noise; the key is reflected with probability F of a few percent, so it carries the most.
LIMITS = {"direct": (0.01, 1e-3), "t_near": (0.03, 2e-3), "t_far": (0.03, 2e-3), "t_shift": (0.04, 3e-3),
          "key": (0.08, 5e-3)}


def main(renderer):
    metrics_path = HERE / "metrics.json"
    assert metrics_path.is_file(), "no frozen metrics; run tests/glass_parity/regenerate.py"
    metrics = json.loads(metrics_path.read_text())
    require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH,
                                                   height=HEIGHT, depth=DEPTH, inputs=()))
    with tarfile.open(HERE / "exports.tar.xz", "r:xz") as archive:
        exports = {m.name.removesuffix(".br"): archive.extractfile(m).read() for m in archive.getmembers()}
    assert exports.keys() == metrics["cases"].keys(), "exports.tar.xz and metrics.json list different cases"
    w, h, failures = WIDTH, HEIGHT, []
    with Render(renderer) as render:
        for case, frozen in metrics["cases"].items():
            data = exports[case]
            assert hashlib.sha256(data).hexdigest() == frozen["candidate_sha256"], \
                f"{case}.br changed since regeneration"
            scene = render.root / f"{case}.br"
            scene.write_bytes(data)
            try:
                frames = [render.file(scene, w, h, SPP, DEPTH, seed) for seed in SEEDS]
            except AssertionError as error:
                failures.append(f"{case}: {error}")
                continue
            for name, (x0, y0, x1, y1) in frozen["boxes"].items():
                a, b = ([sum(px[(h - 1 - y) * w + x][c] for y in range(y0, y1) for x in range(x0, x1))
                         / ((x1 - x0) * (y1 - y0)) for c in range(3)] for px in frames)
                got = [(u + v) / 2 for u, v in zip(a, b)]
                ours = max(abs(u - v) for u, v in zip(a, b))
                *want, spread = frozen["rois"][name]
                rel, abs_ = LIMITS[name]
                limits = [rel * abs(v) + abs_ + 3 * (spread + ours) for v in want]
                if any(abs(g - v) > lim for g, v, lim in zip(got, want, limits)):
                    failures.append(f"{case} {name}: got {[round(v, 4) for v in got]}, "
                                    f"Cycles {[round(v, 4) for v in want]}, limit {[round(v, 4) for v in limits]}")
    for line in failures:
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
