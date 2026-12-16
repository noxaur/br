"""Cycles sample-clamp parity of `--sample-clamp` exports against frozen Cycles CPU ROI metrics, public CLI only.

  python3 tests/clamp_paths.py path/to/renderer            # SUPPORTED cases: silent on parity
  python3 tests/clamp_paths.py path/to/renderer --repro    # REPRO cases: one line each
  python3 tests/clamp_paths.py path/to/renderer --all      # every case: one line each

Every mode exits 1 when any case it renders mismatches or fails to render, and 0 only when all of them match.

The renderer is any public executable (build/br, build/br-cuda, build/br-metal); no Blender is needed.
tests/clamp_paths/scene.py describes the held-out scenes and tests/clamp_paths/regenerate.py rebuilds the frozen
exports (tools/export_blender.py -- OUT --sample-clamp) and the Cycles references. Each case renders at two seeds;
a channel of an ROI mean matches when it lies within REL x |Cycles| + ABS + 3 x (Cycles seed spread + renderer
seed spread). REL and ABS are one pair for every case.

SUPPORTED cases are every clamp-off control and the clamped scenes whose whole signal reaches the camera through
ray hits on lights and the world (Fresnel reflection and IOR != 1 refraction, direct vs indirect, world escape)
with roulette suppressed or unable to act. REPRO cases are clamped scenes whose clamp-off controls match, so each
nonzero gap isolates one stated limitation; --repro fails while any of them mismatches.
"""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "clamp_paths"
# Candidate settings, chosen here independently of the frozen reference record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "ClampCam", 48, 36, 8
SPP, SEEDS = 4096, (7, 8)
REL, ABS = 0.02, 2e-3

SUPPORTED = {
    **{f"{s}_off": "unclamped control" for s in (
        "refract133", "refract150", "refract190", "reflect150", "world", "roulette_on", "roulette_suppressed",
        "mesh_mis", "mesh_nomis", "area_mis", "area_nomis")},
    "refract133": "Area light seen through two IOR 1.33 interfaces, Clamp Indirect binds",
    "refract150": "Area light seen through two IOR 1.5 interfaces, Clamp Indirect binds",
    "refract190": "Area light seen through two IOR 1.9 interfaces, Clamp Indirect binds",
    "reflect150": "Area light in one IOR 1.5 Fresnel reflection, Clamp Direct binds",
    "reflect150_indirect": "Indirect limit affects internal bounces but leaves the first Fresnel reflection alone",
    "world": "bright world seen directly and through a 30 degree slab, both clamps bind",
    "roulette_suppressed": "six grey interfaces, Clamp Indirect binds, Min Light Bounces = depth",
}
REPRO = {
    "roulette_on": "Cycles roulette boosts survivors by 1/p before clamping; the renderer has no roulette",
    "mesh_mis": "light samples of the mesh emitter stay unclamped; only its MIS-weighted BSDF hits are clamped",
    "mesh_nomis": "Emission Sampling None is not exported: the renderer still light-samples (unclamped) with MIS",
    "area_mis": "Area light samples stay unclamped and Cycles' clamped MIS BSDF hits on the light are not traced",
    "area_nomis": "Area light samples stay unclamped",
}


def measure(renderer, only=()):
    metrics = json.loads((HERE / "metrics.json").read_text())
    require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA, width=WIDTH,
                                                   height=HEIGHT, depth=DEPTH, inputs=()))
    assert SUPPORTED.keys() | REPRO.keys() == metrics["cases"].keys() and not SUPPORTED.keys() & REPRO.keys(), \
        "every frozen case must be SUPPORTED or REPRO, not both"
    with tarfile.open(HERE / "exports.tar.xz", "r:xz") as archive:
        exports = {m.name.removesuffix(".br"): archive.extractfile(m).read() for m in archive.getmembers()}
    assert exports.keys() == metrics["cases"].keys(), "exports.tar.xz and metrics.json list different cases"
    w, h = WIDTH, HEIGHT
    with Render(renderer) as render:
        for case, frozen in metrics["cases"].items():
            if only and case not in only:
                continue
            data = exports[case]
            assert hashlib.sha256(data).hexdigest() == frozen["candidate_sha256"], f"{case}.br changed"
            scene = render.root / f"{case}.br"
            scene.write_bytes(data)
            try:
                frames = [render.file(scene, w, h, SPP, DEPTH, seed) for seed in SEEDS]
            except AssertionError as error:
                yield case, None, str(error)
                continue
            for name, (x0, y0, x1, y1) in frozen["boxes"].items():
                a, b = ([sum(px[(h - 1 - y) * w + x][c] for y in range(y0, y1) for x in range(x0, x1))
                         / ((x1 - x0) * (y1 - y0)) for c in range(3)] for px in frames)
                got = [(u + v) / 2 for u, v in zip(a, b)]
                ours = max(abs(u - v) for u, v in zip(a, b))
                *want, spread = frozen["rois"][name]
                limits = [REL * abs(v) + ABS + 3 * (spread + ours) for v in want]
                ok = all(abs(g - v) <= lim for g, v, lim in zip(got, want, limits))
                yield case, ok, (f"{name}: got {[round(v, 4) for v in got]}, Cycles {[round(v, 4) for v in want]}, "
                                 f"limit {[round(v, 4) for v in limits]}")


def main(renderer, mode):
    failed = False
    only = SUPPORTED if mode == "supported" else REPRO if mode == "repro" else ()
    for case, ok, detail in measure(renderer, only):
        failed |= not ok
        if mode == "supported" and ok:
            continue
        status = "match" if ok else "MISMATCH" if ok is False else "ERROR"
        reason = f" ({REPRO[case]})" if case in REPRO and not ok else ""
        print(f"{'SUPPORTED' if case in SUPPORTED else 'REPRO'} {case} {status}{reason} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    flags = {"--repro": "repro", "--all": "all"}
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in flags):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], flags.get(sys.argv[2], "supported") if len(sys.argv) == 3 else "supported"))
