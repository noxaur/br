"""Partial Cycles sample clamping against frozen Cycles ROI metrics, using only the public renderer CLI.

  python3 tests/hit_clamp.py path/to/renderer [CASE ...]

Renders the frozen tests/hit_clamp/CASE.br exports (tools/export_blender.py --sample-clamp; scenes in
tests/hit_clamp/scene.py). Hit cases see emissive quads, the world and camera-invisible point and rectangle lights
through zero to four IOR 1 glass crossings, alone and overlapping, at direct/indirect caps 0/0, 2/0, 0/2, 1/3,
3/1 and 50/50, with the camera outside or inside a glass box. Portal cases see an emitter through one or two
Ray Portals, then also through glass, with the direct or the indirect cap at 1. Cycles scales each contribution
whose RGB mean exceeds the cap down to it; portals do not count as scattering events.

A case fails if the exporter warned about anything but the requested clamp, or if a channel of an ROI mean lies
outside ABS + REL x |Cycles| + the frozen Cycles seed and in-ROI pixel spread. Failures are labelled clamped when
Cycles differs there from the same scene without a cap, control otherwise. Inputs: explicit zero limits render
the same bytes as no record, and malformed limits are rejected. No Blender is needed;
tests/hit_clamp/regenerate.py rebuilds the files. Silent on parity; one line per failure otherwise, exit status 1.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "hit_clamp"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "HitCam", 240, 144, 8
SPP, SEED = 8, 7  # straight IOR 1 crossings of flat emitters: every sample of an ROI pixel sees the same sources
ABS, REL = 2e-3, 2e-3


def check_inputs(render):
    base = (HERE / "portal1-off.br").read_text()
    head, tail = base.split("\nworld 0 0 0\n")
    with_line = lambda line: f"{head}\nworld 0 0 0\n{line}\n{tail}"  # noqa: E731
    assert render(with_line("hit_clamp 0 0"), 8, 8, 2, DEPTH, SEED) == render(base, 8, 8, 2, DEPTH, SEED), \
        "hit_clamp 0 0 changed the image"
    # All channels are finite float32 values, but adding them directly would overflow.
    bright = "camera 0 0 1 0 0 0 0 1 0 45\nworld 3e38 2e38 1e38\nhit_clamp 1 0\n"
    pixel, = render(bright, 1, 1, 1, 1, SEED)
    assert max(abs(a - b) for a, b in zip(pixel, (1.5, 1., .5))) < 1e-5, pixel
    # Red overflows before the shared clamp. Green must keep its ratio.
    point = """camera 0 0 1 0 0 0 0 1 0 1
point 0 0 0 0 0 0 radius .25 camera_power 1e38 5e37 0
hit_clamp 1 0
"""
    pixel, = render(point, 1, 1, 1, 1, SEED)
    assert max(abs(a-b) for a,b in zip(pixel, (2., 1., 0.))) < 1e-5, pixel
    # A representable mean can have an overflowing running sum, or
    # individual point-light samples above float32 range. Compare the
    # same rays with unit power and check the other channels unchanged.
    world = "camera 0 0 1 0 0 0 0 1 0 45\nworld 3e38 .5 0\n"
    (red, green, blue), = render(world, 1, 1, 128, 1, SEED)
    assert abs(red/3e38-1) < 1e-5 and green == .5 and blue == 0
    floor = """camera 0 0 1 0 0 0 0 1 0 45
orthographic 2
mat floor .8 .8 .8
tri floor -5 -5 0 5 -5 0 5 5 0
tri floor -5 -5 0 5 5 0 -5 5 0
point 0 0 .2 {} 1 0
"""
    for seed in (873, 874):
        unit, = render(floor.format(1), 1, 1, 128, 1, seed)
        hot, = render(floor.format("3e38"), 1, 1, 128, 1, seed)
        assert 0 < unit[0] < 1 and abs(hot[0]/3e38-unit[0]) < 1e-5, (unit, hot)
        assert unit[1:] == hot[1:], (unit, hot)
    for line in ("hit_clamp", "hit_clamp 1", "hit_clamp -1 0", "hit_clamp 0 nan", "hit_clamp inf 1",
                 "hit_clamp 1 2e12", "hit_clamp 1 2 3", "hit_clamp 1 1\nhit_clamp 1 1"):
        render.reject(with_line(line), 8, 8, 1, DEPTH, SEED)


def main(renderer, only=()):
    metrics = json.loads((HERE / "metrics.json").read_text())
    require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH,
                                                   height=HEIGHT, depth=DEPTH,
                                                   inputs=(HERE.parent / "scene_parity" / "scene.py",)))
    cases = metrics["cases"]
    unknown = set(only) - set(cases)
    assert not unknown, f"unknown cases {sorted(unknown)}"
    w, h, failures = WIDTH, HEIGHT, []
    with Render(renderer) as render:
        if not only:
            check_inputs(render)
        for case, frozen in cases.items():
            if only and case not in only:
                continue
            scene = HERE / f"{case}.br"
            assert hashlib.sha256(scene.read_bytes()).hexdigest() == frozen["candidate_sha256"], \
                f"{scene.name} changed since regeneration"
            caps = "direct %g, indirect %g" % tuple(frozen["clamp"])
            for warning in frozen["export_warnings"]:
                if not any(frozen["clamp"]) or f"clamp ({caps})" not in warning:
                    failures.append(f"{case}: exporter warned: {warning}")
            try:
                pixels = render.file(scene, w, h, SPP, DEPTH, SEED)
            except AssertionError as error:
                failures.append(f"{case}: {error}")
                continue
            unclamped = cases[case.rsplit("-", 1)[0] + "-off"]["rois"]
            for name, roi in frozen["rois"].items():
                x0, y0, x1, y1 = roi["box"]
                got = [sum(pixels[(h - 1 - y) * w + x][c] for y in range(y0, y1) for x in range(x0, x1))
                       / ((x1 - x0) * (y1 - y0)) for c in range(3)]
                limits = [ABS + REL * abs(v) + roi["spread"] for v in roi["rgb"]]
                if any(abs(g - v) > lim for g, v, lim in zip(got, roi["rgb"], limits)):
                    off = unclamped[name]["rgb"]
                    clamped = any(abs(v - u) > ABS + REL * abs(u) + roi["spread"] for v, u in zip(roi["rgb"], off))
                    kind = "clamped" if clamped else "control"
                    failures.append(f"{case} {name} ({kind}): got {[round(v, 5) for v in got]}, "
                                    f"Cycles {[round(v, 5) for v in roi['rgb']]}, "
                                    f"limit {[round(v, 5) for v in limits]}")
    for line in failures:
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
