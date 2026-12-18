"""Rebuild tests/camera_shift/*.br, *.ref.pfm and metrics.json. Needs Blender 5.3+ with Cycles and NumPy.

  python3 tests/camera_shift/regenerate.py

For each case in scene.py, Cycles renders first: CPU at REF_SPP for each of REF_SEEDS. The first render also saves
the case's .blend and a copy with zero shift, kept only in a temporary directory. The mean frame is frozen as
CASE.ref.pfm (RGB, bottom row first, the renderer's PFM contract). metrics.json records the per-seed ROI channel
means and standard errors, each box's colour centroid and the expected renderer shift measured from Blender's view
frame. The script also stores each case's provenance.

The candidate CASE.br then comes from the public exporter (tools/export_blender.py, BR_EXPORTER overrides it):

  exported     the exporter wrote `shift X Y` matching Blender's view frame within SHIFT_TOL, its other camera
               fields match the zero-shift export within CAMERA_TOL and its other lines exactly, with no warning.
               CASE.br is the exporter's file.
  pre-feature  the exporter wrote no shift, a wrong shift or warned (an exporter older than camera shift support).
               CASE.br is the warning-free zero-shift export with ` shift X Y` (%.9g of the measured view frame
               shift) appended to the camera line. A line on stderr says so, and metrics.json records it per case.
               Run the script again once the exporter supports shift. tests/camera_shift/export_check.py
               checks the exporter separately.

The renders do not depend on the exporter, so regeneration works before and after the exporter change.

Before writing metrics.json the script checks the references themselves. Each box must lie inside the frame in
every case. In each shifted case, every box's centroid must have moved from the unshifted control by
(-X x width, -Y x height) pixels within SELF_PX. This confirms the measured X, Y and the orientation conventions
against Cycles' pixels. metrics.json is deleted before the first render and written last. An interrupted or failed
run leaves no metrics.json, and tests/camera_shift.py --group cycles then refuses to run.

Environment: BLENDER (Blender executable, default blender), BLENDER_THREADS (default 8), TMPDIR.
"""
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
EXPORTER = Path(os.environ.get("BR_EXPORTER", HERE.parents[1] / "tools" / "export_blender.py"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import scene  # noqa: E402
import camera_shift as cs  # noqa: E402
from cycles_parity import provenance, read_pfm  # noqa: E402

REF_SEEDS, REF_SPP = (4101, 5209, 6317, 7411), 4096
SHIFT_TOL = 1e-6  # exporter shift vs Blender's view frame, in frame widths or heights
CAMERA_TOL = 1e-6  # exporter camera fields, shifted vs zero-shift export, relative
SELF_PX = 0.3 # reference self-consistency: centroid displacement vs expected, pixels
sha = cs.sha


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


def write_pfm(path, frame, w, h):
    Path(path).write_bytes(f"PF\n{w} {h}\n-1\n".encode()
                           + struct.pack(f"<{3 * w * h}f", *(v for p in frame for v in p)))


def export(blend, target):
    log = blender(str(blend), "--python", str(EXPORTER), "--", str(target))
    warnings = [line for line in log.splitlines() if "export_blender: warning" in line]
    return Path(target).read_text().splitlines(), warnings


def camera_split(lines):
    """(index of the camera record, its fields before any shift, shift values or None)."""
    for i, line in enumerate(lines):
        fields = line.split("#")[0].split()
        if fields and fields[0] == "camera":
            if "shift" in fields:
                k = fields.index("shift")
                return i, fields[:k], [float(v) for v in fields[k + 1:]]
            return i, fields, None
    sys.exit("exported scene has no camera record")


def candidate(tmp, case, blend, zero_blend, measured):
    """(candidate lines, status, exporter warnings) for CASE; see the module docstring."""
    zero_lines, zero_warn = export(zero_blend, Path(tmp) / f"{case}-zero.br")
    if zero_warn:
        sys.exit(f"{case}: exporter warned on the zero-shift scene: {zero_warn}")
    zi, zcam, zshift = camera_split(zero_lines)
    if zshift is not None:
        sys.exit(f"{case}: zero-shift export wrote a shift: {zero_lines[zi]}")
    lines, warnings = export(blend, Path(tmp) / f"{case}.br")
    i, cam, shift = camera_split(lines)
    nonzero = any(measured)
    # The view frame is float32, so a shifted frame can move the exported field of view in its last digits.
    same_cam = len(cam) == len(zcam) and all(abs(float(a) - float(b)) <= CAMERA_TOL * max(1.0, abs(float(b)))
                                             for a, b in zip(cam[1:], zcam[1:]))
    ok = (not warnings and same_cam and lines[:i] + lines[i + 1:] == zero_lines[:zi] + zero_lines[zi + 1:]
          and (shift is None if not nonzero else
               shift is not None and len(shift) == 2
               and all(abs(a - b) <= SHIFT_TOL for a, b in zip(shift, measured))))
    if ok:
        return lines, "exported", []
    fixed = list(zero_lines)
    if nonzero:
        fixed[zi] = " ".join(zcam) + " shift %.9g %.9g" % tuple(measured)
    return fixed, "pre-feature", warnings or [lines[i]]


def render(tmp, case, seed, spp, *save):
    out = Path(tmp) / f"{case}-{seed}.pfm"
    log = blender("--python", str(HERE / "scene.py"), "--", case, str(seed), str(spp), str(out), *map(str, save))
    version = re.search(r"BLENDER_VERSION (\S+)", log).group(1)
    shift = [float(v) for v in re.search(r"VIEW_FRAME_SHIFT (\S+) (\S+)", log).groups()]
    (w, h) = scene.CASES[case][0]
    return read_pfm(out, w, h), version, shift


def box_centroids(frame, w):
    out = {}
    for name, c in cs.boxes().items():
        got = cs.centroid(frame, w, lambda p, c=c: cs.chroma(p, c))
        if got is None:
            sys.exit(f"no {name} box in the reference")
        out[name] = [round(got[0], 6), round(got[1], 6)]
    return out


def edge_clear(frame, w, h):
    """True when no box colour touches the outermost pixel ring."""
    for i, p in enumerate(frame):
        x, r = i % w, i // w
        if x in (0, w - 1) or r in (0, h - 1):
            if any(cs.chroma(p, c) > 0.02 * max(p[c], 1e-9) and p[c] > 1e-3 for c in range(3)):
                return False
    return True


def regenerate(tmp, case):
    (w, h), fit, bx, by = scene.CASES[case]
    blend, zero_blend = Path(tmp) / f"{case}.blend", Path(tmp) / f"{case}-zero.blend"
    refs = []
    for i, seed in enumerate(REF_SEEDS):
        frame, version, measured = render(tmp, case, seed, REF_SPP, *((blend, zero_blend) if i == 0 else ()))
        refs.append(frame)
    lines, status, notes = candidate(tmp, case, blend, zero_blend, measured)
    if status != "exported":
        print(f"camera_shift: {case}: exporter did not write the expected shift ({notes}); expected before the "
              f"exporter change. Froze the zero-shift export plus the measured shift instead.",
              file=sys.stderr, flush=True)
    target = HERE / f"{case}.br"
    target.write_text("\n".join(lines) + "\n")
    n = w * h
    mean = [tuple(statistics.fmean(f[i][c] for f in refs) for c in range(3)) for i in range(n)]
    write_pfm(HERE / f"{case}.ref.pfm", mean, w, h)
    ref = read_pfm(HERE / f"{case}.ref.pfm", w, h)  # float32, exactly as the test reads it
    if not edge_clear(ref, w, h):
        sys.exit(f"{case}: a box touches the frame edge; centroids would be clipped")
    masks, top = cs.rois(ref)
    rois = {}
    for name, idx in masks.items():
        if not idx:
            sys.exit(f"{case}: ROI {name} is empty")
        per_seed = [cs.roi_means(f, idx) for f in refs]
        rois[name] = dict(pixels=len(idx),
                          mean=[round(statistics.fmean(s[c] for s in per_seed), 7) for c in range(3)],
                          se=[round(statistics.stdev(s[c] for s in per_seed) / len(refs) ** 0.5, 8)
                              for c in range(3)])
    record = dict(reference=provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=w,
                                       height=h, depth=scene.DEPTH),
                  width=w, height=h, sensor_fit=fit, blender_shift=[bx, by],
                  shift=[float("%.9g" % v) + 0.0 for v in measured], control=scene.control(case),
                  exporter=status, candidate_sha256=sha(target), reference_sha256=sha(HERE / f"{case}.ref.pfm"),
                  top=round(top, 6), rois=rois, centroids=box_centroids(ref, w))
    return record, version


def self_check(cases):
    for case, rec in cases.items():
        base = cases[rec["control"]]
        x, y = rec["shift"]
        for name, (cx, cy) in rec["centroids"].items():
            bx, by = base["centroids"][name]
            want = (bx - x * rec["width"], by - y * rec["height"])
            if abs(cx - want[0]) > SELF_PX or abs(cy - want[1]) > SELF_PX:
                sys.exit(f"{case}: Cycles {name} box at ({cx:.3f}, {cy:.3f}), expected ({want[0]:.3f}, "
                         f"{want[1]:.3f}) from control {rec['control']} and shift {x:g} {y:g}")


def main():
    record = dict(scene_sha256=sha(HERE / "scene.py"), exporter_sha256=sha(EXPORTER), ref_seeds=list(REF_SEEDS),
                  ref_spp=REF_SPP, cases={})
    (HERE / "metrics.json").unlink(missing_ok=True)  # fail closed until every file below is consistent
    with tempfile.TemporaryDirectory(prefix="camera-shift-") as tmp:
        for case in scene.CASES:
            record["cases"][case], record["blender"] = regenerate(tmp, case)
            print(case, record["cases"][case]["exporter"], flush=True)
    self_check(record["cases"])
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]",
                  json.dumps(record, indent=1))
    (HERE / "metrics.json.tmp").write_text(text + "\n")
    os.replace(HERE / "metrics.json.tmp", HERE / "metrics.json")


if __name__ == "__main__":
    if sys.argv[1:]:
        sys.exit(f"regenerate.py takes no arguments; every case is regenerated\n\n{__doc__}")
    main()
