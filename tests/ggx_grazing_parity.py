"""Principled GGX shading parity on a floor under a finite area light, against frozen Cycles ROI metrics.

  python3 tests/ggx_grazing_parity.py path/to/renderer

Renders the frozen tests/ggx_grazing_parity/CASE.br files through the public CLI. Failing-family cases are plain
GGX (Distribution GGX) Principled floors seen at grazing N.V 0.2-0.5 with the light 70 degrees off the mirror
direction, so the diffuse lobe dominates. A held-out case (tinted, Metallic 0.37, roughness 0.25, N.V 0.3) was
not used to set limits. Controls: Multiscatter GGX in the same geometry, plain GGX at N.V 0.9, a black-base
plain GGX highlight at N.V 0.5 (specular only), a Diffuse BSDF floor, and black-base twins of the failing cases.
Each channel of each ROI mean must lie within REL x |reference| + ABS + 3 x the Cycles seed-to-seed stdev.
Silent on parity; one line per failing ROI otherwise, then the white-minus-black diffuse ratio of each failing
pair, exit status 1. tests/ggx_grazing_parity/regenerate.py rebuilds the files with Blender.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "ggx_grazing_parity"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "FloorCam", 64, 48, 2
SPP, SEED = 1024, 7
REL, ABS = 0.02, 1e-5


def main(renderer):
    metrics_path = HERE / "metrics.json"
    assert metrics_path.is_file(), "no frozen metrics; run tests/ggx_grazing_parity/regenerate.py"
    metrics = json.loads(metrics_path.read_text())
    require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH,
                                                   height=HEIGHT, depth=DEPTH, inputs=()))
    w, h, failures, got_all = WIDTH, HEIGHT, [], {}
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
            for name, entry in frozen["rois"].items():
                x0, y0, x1, y1 = metrics["rois"][name]
                got = [sum(pixels[(h - 1 - y) * w + x][c] for y in range(y0, y1) for x in range(x0, x1))
                       / ((x1 - x0) * (y1 - y0)) for c in range(3)]
                got_all[case, name] = got
                *want, spread = entry
                limits = [REL * abs(v) + ABS + 3 * spread for v in want]
                if any(abs(g - v) > lim for g, v, lim in zip(got, want, limits)):
                    ratio = sum(got) / sum(want) if sum(want) else float("inf")
                    failures.append(f"{case} [{frozen['role']}] {name}: got {[round(v, 5) for v in got]}, "
                                    f"Cycles {[round(v, 5) for v in want]}, limit {[round(v, 5) for v in limits]}, "
                                    f"ratio {ratio:.3f}")
    for line in failures:
        print(line)
    if failures:
        for case, frozen in metrics["cases"].items():
            twin = frozen.get("pair")
            if not twin or twin not in metrics["cases"]:
                continue
            for name, entry in frozen["rois"].items():
                if (case, name) in got_all and (twin, name) in got_all:
                    diffuse = sum(got_all[case, name]) - sum(got_all[twin, name])
                    ref = sum(entry[:3]) - sum(metrics["cases"][twin]["rois"][name][:3])
                    print(f"{case} {name}: diffuse (white - black) ratio {diffuse / ref:.3f}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
