"""Dark and shadow masks with Cycles statistics for tests/diffuse_panel, written to dark.json by regenerate.py.

ROIs cover frame, panel (>= 0.25 x top) and falloff (0.01 to 0.25 x top), where top is the reference's 99.5th
percentile; pixels below 0.01 x top are in no ROI but frame. Masks, from the frozen grey reference CASE.ref.pf
(bottom row first, index = row * 96 + column):

  dark      reference < FALLOFF_CUT x top (0.01)
  shadow    occluded cases only: control reference >= FALLOFF_CUT x control top and occluded reference < 0.5 x
            control reference (the occluder's shadow on lit floor), from the matched unblocked control

For each mask: pixels, run-length index ranges, per-channel mean and standard error over the reference seeds, and
Cycles' own noise at the noise sample count over the noise seeds against the reference: absolute RMS and 99th
percentile of |error| (grey), plus both relative to the reference mask mean when it is positive.
"""
import hashlib
import json
import math
import os
import statistics

import diffuse_panel as pp
import scene


def ranges(idx):
    out, start = [], None
    for i, v in enumerate(idx):
        if start is None:
            start = v
        if i + 1 == len(idx) or idx[i + 1] != v + 1:
            out.append([start, v + 1])
            start = None
    return out


def stats(ref, refs, noisy, idx):
    """refs: RGB frames at the reference spp, noisy: grey frames at the noise spp, ref: the grey reference."""
    per_seed = [pp.roi_means(f, idx) for f in refs]
    scale = sum(ref[i] for i in idx) / len(idx)
    rms = statistics.fmean(math.sqrt(sum((g[i] - ref[i]) ** 2 for i in idx) / len(idx)) for g in noisy)
    errs = sorted(abs(g[i] - ref[i]) for g in noisy for i in idx)
    p99 = errs[min(len(errs) - 1, int(0.99 * len(errs)))]
    return dict(pixels=len(idx), ranges=ranges(idx),
                mean=[statistics.fmean(s[c] for s in per_seed) for c in range(3)],
                se=[statistics.stdev(s[c] for s in per_seed) / len(refs) ** 0.5 for c in range(3)],
                ref_grey_mean=scale, cycles_abs_rms=rms, cycles_abs_p99=p99,
                cycles_rel_rms=rms / scale if scale > 0 else None, cycles_rel_p99=p99 / scale if scale > 0 else None)


def write(here, record, frames):
    """Write dark.json atomically and return its sha256. frames[case] = (reference RGB frames, noise grey frames)
    for every case in scene.CASES."""
    W, H = scene.W, scene.H
    out = dict(note=__doc__.split("\n\n", 1)[1].strip(), falloff_cut=pp.FALLOFF_CUT, ref_seeds=record["ref_seeds"],
               ref_spp=record["ref_spp"], noise_seeds=record["noise_seeds"], noise_spp=record["noise_spp"], cases={})
    for case, spec in scene.CASES.items():
        ref = pp.read_grey_pfm(here / f"{case}.ref.pf", W, H)
        _, top = pp.rois(ref)
        masks = dict(dark=[i for i, v in enumerate(ref) if v < pp.FALLOFF_CUT * top])
        if spec.get("control"):
            cref = pp.read_grey_pfm(here / f"{spec['control']}.ref.pf", W, H)
            _, ctop = pp.rois(cref)
            masks["shadow"] = [i for i in range(W * H) if cref[i] >= pp.FALLOFF_CUT * ctop and ref[i] < 0.5 * cref[i]]
        refs, noisy = frames[case]
        out["cases"][case] = dict(top=top, control=spec.get("control"),
                                  masks={k: stats(ref, refs, noisy, idx) for k, idx in masks.items() if idx})
    text = json.dumps(out, indent=1) + "\n"
    tmp = here / "dark.json.tmp"
    tmp.write_text(text)
    os.replace(tmp, here / "dark.json")
    return hashlib.sha256(text.encode()).hexdigest()
