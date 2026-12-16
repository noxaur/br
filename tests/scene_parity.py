"""Ray Portal BSDF parity against frozen Cycles ROI metrics, using only the public renderer CLI.

  python3 tests/scene_parity.py path/to/renderer

Renders the frozen tests/scene_parity/CASE-{portal,control}.br files (translated portals with tint over several
offsets, a moved scene origin and an oblique camera, each beside a nonportal control that places the tinted
emitter where the portal should show it) and compares inner-ROI means with Cycles. No Blender is needed;
tests/scene_parity/regenerate.py rebuilds the files. Silent on parity; one line per failing ROI otherwise.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "scene_parity"
# Chosen here, not read from metrics.json, so require_match compares two independent records.
FRAME, CAMERA, SIZE, DEPTH, SPP, SEED = 1, "cam", 64, 4, 64, 7
REL, ABS = 0.03, 0.01


def main(renderer):
    metrics_path = HERE / "metrics.json"
    assert metrics_path.is_file(), "no frozen metrics; run tests/scene_parity/regenerate.py"
    metrics = json.loads(metrics_path.read_text())
    require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=SIZE,
                                                   height=SIZE, depth=DEPTH, inputs=()))
    n, failures = SIZE, []
    with Render(renderer) as render:
        for fixture, frozen in metrics["fixtures"].items():
            scene = HERE / f"{fixture.replace('/', '-')}.br"
            assert hashlib.sha256(scene.read_bytes()).hexdigest() == frozen["br_sha256"], \
                f"{scene.name} changed since regeneration"
            pixels = render.file(scene, n, n, SPP, DEPTH, SEED)
            for name, (x0, y0, x1, y1) in metrics["rois"].items():
                got = [sum(pixels[(n - 1 - y) * n + x][c] for y in range(y0, y1) for x in range(x0, x1))
                       / ((x1 - x0) * (y1 - y0)) for c in range(3)]
                want = frozen["rois"][name]
                if any(abs(g - w) > REL * abs(w) + ABS for g, w in zip(got, want)):
                    failures.append(f"{fixture}/{name}: br {[round(g, 3) for g in got]} "
                                    f"vs Cycles {[round(w, 3) for w in want]}")
    assert not failures, "Ray Portal parity gap:\n  " + "\n  ".join(failures)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: scene_parity.py path/to/renderer")
    main(sys.argv[1])
