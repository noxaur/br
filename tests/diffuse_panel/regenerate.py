"""Rebuild tests/diffuse_panel/*.br, *.ref.pf, metrics.json and dark.json. Needs Blender 5.3+ with Cycles.

  python3 tests/diffuse_panel/regenerate.py

For each case in scene.py: renders Cycles CPU at REF_SPP for each of REF_SEEDS and freezes the channel mean of
every pixel averaged over them (CASE.ref.pf, single-channel PFM, bottom row first), each ROI's per-channel mean
and standard error and each tile's standard error. Then renders Cycles at NOISE_SPP for each of NOISE_SEEDS (disjoint
from REF_SEEDS) and freezes Cycles' own RMS and tail error against that reference with the same functions
tests/diffuse_panel.py applies to br, so br's noise bounds are relative to Cycles at equal sample count. The .blend
(kept only in a temporary directory) is exported by tools/export_blender.py (BR_EXPORTER overrides it), which must
not warn. BLENDER_THREADS (default 8) limits Cycles threads; TMPDIR holds the temporary frames; BLENDER chooses the
Blender executable. Every case is always regenerated, because dark.json (dark.py) derives the shadow masks of the
occluded cases from their controls' references; the script takes no arguments. It fails closed: metrics.json is
deleted before the first render and written last, after dark.json, with dark.json's sha256 (dark_sha256), so an
interrupted run leaves no metrics.json and tests/diffuse_panel.py refuses to run.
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
import dark  # noqa: E402
import diffuse_panel as pp  # noqa: E402
from cycles_parity import provenance, read_pfm  # noqa: E402

REF_SEEDS, REF_SPP = (5101, 6203, 7307, 8501), 8192
NOISE_SEEDS, NOISE_SPP = (911, 1913, 2917, 3919, 4931, 5939), 64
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
    ref = pp.grey(mean)
    pp.write_grey_pfm(HERE / f"{case}.ref.pf", ref, scene.W, scene.H)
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
    tile_se = {key: round(statistics.stdev(sum(g[i] for i in idx) / len(idx) for g in greys)
                          / len(refs) ** 0.5, 8) for key, idx in pp.tiles(ref, top)}
    return (refs, noisy), version, dict(role=spec["role"], candidate_sha256=sha(target),
                         reference_sha256=sha(HERE / f"{case}.ref.pf"), top=round(top, 6), rois=rois, tile_se=tile_se)


def main():
    record = dict(reference=provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                                       height=scene.H, depth=scene.DEPTH, inputs=()),
                  exporter_sha256=sha(EXPORTER), ref_seeds=list(REF_SEEDS), ref_spp=REF_SPP,
                  noise_seeds=list(NOISE_SEEDS), noise_spp=NOISE_SPP, cases={})
    (HERE / "metrics.json").unlink(missing_ok=True)  # fail closed until every file below is consistent
    frames = {}
    with tempfile.TemporaryDirectory(prefix="diffuse-panel-") as tmp:
        for case, spec in scene.CASES.items():
            frames[case], record["blender"], record["cases"][case] = regenerate(tmp, case, spec)
            print(case, "ok", flush=True)
    record["dark_sha256"] = dark.write(HERE, record, frames)
    # Numeric arrays on one line. Written last and atomically.
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]",
                  json.dumps(record, indent=1))
    (HERE / "metrics.json.tmp").write_text(text + "\n")
    os.replace(HERE / "metrics.json.tmp", HERE / "metrics.json")


if __name__ == "__main__":
    if sys.argv[1:]:
        sys.exit(f"regenerate.py takes no arguments; every case is regenerated\n\n{__doc__}")
    main()
