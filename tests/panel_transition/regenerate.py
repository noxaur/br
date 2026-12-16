"""Rebuild tests/panel_transition/*.br, *.ref.pf and metrics.json. Needs Blender 5.3+ with Cycles (BLENDER overrides).

  python3 tests/panel_transition/regenerate.py [CASE ...]

Same procedure as tests/panel_parity/regenerate.py, at 64x48: for each case in scene.py, renders Cycles CPU at
REF_SPP for each of REF_SEEDS and freezes the channel mean of every pixel averaged over them (CASE.ref.pf,
single-channel PFM, bottom row first), each ROI's per-channel mean and standard error, each 8x8 tile's and each
strip's standard error. Then renders Cycles at NOISE_SPP for NOISE_SEEDS (disjoint from REF_SEEDS) and freezes
Cycles' own RMS and tail error against that reference with the functions tests/panel_transition.py applies to br.
The .blend (temporary) is exported by tools/export_blender.py (BR_EXPORTER overrides it), which must not warn.
BLENDER_THREADS (default 8) limits Cycles threads; TMPDIR holds scratch frames. Naming cases regenerates only those
and keeps the others' records, which must share the current provenance. Refuses a Blender older than 5.3.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
EXPORTER = Path(os.environ.get("BR_EXPORTER", HERE.parents[1] / "tools" / "export_blender.py"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import scene  # noqa: E402
import panel_parity as pp  # noqa: E402
import panel_transition as pt  # noqa: E402
from cycles_parity import provenance, read_pfm  # noqa: E402

REF_SEEDS, REF_SPP = (5101, 6203, 7307, 8501), 8192
NOISE_SEEDS, NOISE_SPP = (911, 1913, 2917, 3919), 256
MIN_BLENDER = (5, 3)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()  # noqa: E731


def blender(*args):
    for attempt in range(2):  # one retry: Cycles occasionally hands back an empty image under load
        proc = subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "-noaudio",
                               "-t", os.environ.get("BLENDER_THREADS", "8"), "--python-exit-code", "1", *args],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if not proc.returncode:
            break
        print(f"blender exited {proc.returncode}, attempt {attempt + 1}", file=sys.stderr, flush=True)
    if proc.returncode:
        sys.exit(f"blender {' '.join(args)} exited {proc.returncode}:\n{proc.stderr[-1200:]}")
    return proc.stdout + proc.stderr


def render(tmp, case, seed, spp, blend=None):
    out = Path(tmp) / f"{case}-{seed}-{spp}.pfm"
    log = blender("--python", str(HERE / "scene.py"), "--", case, str(seed), str(spp), str(out),
                  *([str(blend)] if blend else []))
    version = re.search(r"BLENDER_VERSION (\S+)", log).group(1)
    if tuple(int(x) for x in re.findall(r"\d+", version)[:2]) < MIN_BLENDER:
        sys.exit(f"Blender {version} is older than {'.'.join(map(str, MIN_BLENDER))}")
    return read_pfm(out, scene.W, scene.H), version


def regenerate(tmp, case, spec):
    blend, target = Path(tmp) / f"{case}.blend", HERE / f"{case}.br"
    refs = []
    for i, seed in enumerate(REF_SEEDS):
        frame, version = render(tmp, case, seed, REF_SPP, blend if i == 0 else None)
        refs.append(frame)
    log = blender(str(blend), "--python", str(EXPORTER), "--", str(target))
    warnings = [line for line in log.splitlines() if "export_blender: warning" in line]
    if warnings:
        sys.exit(f"{case}: exporter warned: {warnings}")
    n = scene.W * scene.H
    mean = [[statistics.fmean(f[i][c] for f in refs) for c in range(3)] for i in range(n)]
    pp.write_grey_pfm(HERE / f"{case}.ref.pf", pp.grey(mean), scene.W, scene.H)
    ref = pp.read_grey_pfm(HERE / f"{case}.ref.pf", scene.W, scene.H)  # float32, exactly as the test reads it
    masks, top = pp.rois(ref)
    greys = [pp.grey(f) for f in refs]
    noisy = [pp.grey(render(tmp, case, seed, NOISE_SPP)[0]) for seed in NOISE_SEEDS]
    rois = {}
    for name, idx in masks.items():
        if not idx:
            continue
        per_seed = [pp.roi_means(f, idx) for f in refs]
        rms, tail = pp.noise(noisy, ref, idx)
        rois[name] = dict(pixels=len(idx),
                          mean=[round(statistics.fmean(s[c] for s in per_seed), 7) for c in range(3)],
                          se=[round(statistics.stdev(s[c] for s in per_seed) / len(refs) ** 0.5, 8)
                              for c in range(3)],
                          cycles_rms=round(rms, 6), cycles_tail=round(tail, 6))

    def se_of(regions):
        return {key: round(statistics.stdev(sum(g[i] for i in idx) / len(idx) for g in greys)
                           / len(refs) ** 0.5, 8) for key, idx in regions}
    return version, dict(sweep=spec["sweep"], pose=spec["pose"], selection=scene.selection(spec),
                         candidate_sha256=sha(target), reference_sha256=sha(HERE / f"{case}.ref.pf"),
                         top=round(top, 6), rois=rois, tile_se=se_of(pp.tiles(ref, top, scene.W, scene.H)),
                         strip_se=se_of(pt.strips(ref, top)))


def main(names):
    unknown = set(names) - set(scene.CASES)
    if unknown:
        sys.exit(f"unknown cases {sorted(unknown)}")
    record = dict(reference=provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                                       height=scene.H, depth=scene.DEPTH, inputs=()),
                  exporter_sha256=sha(EXPORTER), ref_seeds=list(REF_SEEDS), ref_spp=REF_SPP,
                  noise_seeds=list(NOISE_SEEDS), noise_spp=NOISE_SPP, cases={})
    old = HERE / "metrics.json"
    if names and old.is_file():
        prior = json.loads(old.read_text())
        if {k: v for k, v in prior.items() if k not in ("cases", "blender")} != record:
            sys.exit("provenance changed since the last full regeneration; regenerate every case")
        record = prior
    with tempfile.TemporaryDirectory(prefix="panel-transition-") as tmp:
        for case, spec in scene.CASES.items():
            if names and case not in names:
                continue
            record["blender"], record["cases"][case] = regenerate(tmp, case, spec)
            print(case, "ok", flush=True)
    record["cases"] = {k: record["cases"][k] for k in scene.CASES if k in record["cases"]}
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]",
                  json.dumps(record, indent=1))
    old.write_text(text + "\n")


if __name__ == "__main__":
    if any(a.startswith("-") for a in sys.argv[1:]):
        sys.exit(__doc__)
    main(sys.argv[1:])
