"""Perspective camera shift through the public CLI: syntax, limits, framing properties and frozen Cycles references.

  python3 tests/camera_shift.py path/to/renderer [--group NAME ...] [--spp S] [--seeds K] [--seed N] [--verbose]

The scene format's camera record takes an optional `shift X Y` after the vertical field of view. X is a fraction of
the full frame width and Y of the full frame height, positive toward camera right and up, so the scene moves left
and down in the image. Everything here uses only the scene format, the command line, exit status, stderr and the
linear RGB PFM; no Blender, NumPy or renderer internals. Groups (all by default):

  syntax    accepted forms render a frame; malformed forms (missing, extra or non-numeric values, nan, inf, beyond
            the documented |v| <= 1e6, a repeated or misplaced suffix, `40shift`, `SHIFT`) exit nonzero with a
            diagnostic and leave no frame
  zero      no suffix, `shift 0 0`, `shift -0 -0` and `shift 0.0 0e9` give byte-identical frames, in landscape and
            portrait, with the same seed
  framing   an emissive marker scene (black world, depth 1) shifted by a whole number of pixels is the unshifted frame
            translated left for +X and down for +Y, by X x width and Y x height pixels, in landscape and portrait,
            at two resolutions; the translated-the-wrong-way frame must not match; shift +-1.5 empties the frame
  cycles    each frozen tests/camera_shift/CASE.br (exported from Blender with Cycles shift) rendered over K seeds
            matches its frozen Cycles reference: per-ROI channel means (each box, the floor and a dark control)
            within REL x reference + ABS + Z x combined standard error, and each box's colour centroid within
            CENTROID_PX pixels; every shifted case must also be far from its unshifted control, so ignoring the
            shift cannot pass

Silent on pass. Otherwise one line per failure and exit status 1. tests/camera_shift/regenerate.py rebuilds the
frozen files with Blender; tests/camera_shift/export_check.py checks the live exporter. See docs/camera-shift.md.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import provenance, read_pfm, require_match  # noqa: E402
import cold_call  # noqa: E402

HERE = Path(__file__).resolve().parent / "camera_shift"
TIMEOUT = 1800  # seconds per frame, GPU queue wait included
# Cycles comparison bounds.
REL, ABS, Z = 0.03, 2e-3, 5.0
CENTROID_PX = 0.35
DISCRIMINATE = 0.15  # a shifted case must differ from its control by at least this much relative ROI error
# Framing bounds: mean |difference| over the overlap, relative to the frame's mean, and marker centroid error.
OVERLAP_REL, MARKER_PX = 0.03, 0.15
SPP, SEEDS, MASTER = 128, 4, 20261217
GROUPS = ("syntax", "zero", "framing", "cycles")


# --------------------------------------------------------------------------------------------------- helpers
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mean_se(values):
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def boxes():
    """Box colour name -> channel index, as in tests/camera_shift/scene.py (red, green and blue boxes)."""
    return {"red": 0, "green": 1, "blue": 2}


def chroma(pixel, c):
    """How much channel c exceeds the other two: zero on grey floor and black, large inside box c."""
    return max(0.0, pixel[c] - max(pixel[(c + 1) % 3], pixel[(c + 2) % 3]))


def centroid(frame, width, weight):
    """Weighted centroid (x, row from the bottom) in pixel centres, or None when the weight vanishes."""
    total = sx = sy = 0.0
    for i, p in enumerate(frame):
        w = weight(p)
        if w > 0:
            total += w
            sx += w * (i % width + 0.5)
            sy += w * (i // width + 0.5)
    return (sx / total, sy / total) if total > 0 else None


def rois(ref):
    """Pixel indices of each ROI, from a reference frame: each box, the lit floor and the dark control."""
    top = sorted(sum(p) / 3 for p in ref)[int(0.99 * (len(ref) - 1))]
    out = {name: [] for name in boxes()}
    out.update(floor=[], dark=[])
    for i, p in enumerate(ref):
        grey = sum(p) / 3
        for name, c in boxes().items():
            if chroma(p, c) > 0.5 * p[c] and p[c] > 0.05 * top:
                out[name].append(i)
                break
        else:
            if grey < 0.01 * top:
                out["dark"].append(i)
            elif max(p) <= 1.15 * min(p) and grey > 0.1 * top:
                out["floor"].append(i)
    return out, top


def roi_means(frame, idx):
    return [sum(frame[i][c] for i in idx) / len(idx) for c in range(3)]


class Runner:
    """Fresh output path per call; renderer WIDTH HEIGHT SPP DEPTH SEED, as documented in the README."""

    def __init__(self, exe):
        self.exe = Path(exe).resolve(strict=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="br-camera-shift-")
        self.root = Path(self.tmp.name)
        self.calls = 0

    def run(self, scene_text, width, height, spp, depth, seed):
        self.calls += 1
        scene = self.root / f"scene-{self.calls}.br"
        scene.write_text(scene_text, encoding="utf-8")
        return self.run_file(scene, width, height, spp, depth, seed)

    def run_file(self, scene, width, height, spp, depth, seed):
        self.calls += 1
        out = self.root / f"frame-{self.calls}.pfm"
        try:
            # The first call may compile GPU kernels (tests/cold_call.py); later calls get the ordinary limit.
            proc = cold_call.run([str(self.exe), str(Path(scene).resolve()), str(out), str(width), str(height),
                                  str(spp), str(depth), str(seed)], TIMEOUT, cold=max(TIMEOUT, cold_call.COLD) + 300,
                                 retry=lambda: out.unlink(missing_ok=True), stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, errors="replace")
        except subprocess.TimeoutExpired as exc:
            raise AssertionError(f"renderer did not finish within {exc.timeout:g} s "
                                 f"({cold_call.stage(exc.stderr)})") from None
        return proc, out

    def frame(self, scene_text, width, height, spp, depth, seed):
        proc, out = self.run(scene_text, width, height, spp, depth, seed)
        if proc.returncode:
            raise AssertionError(f"valid scene exited {proc.returncode}: {proc.stderr.strip()[-240:]}")
        if not out.is_file():
            raise AssertionError("successful render produced no PFM")
        return out

    def pixels(self, scene_text, width, height, spp, depth, seed):
        return read_pfm(self.frame(scene_text, width, height, spp, depth, seed), width, height)


# ------------------------------------------------------------------------------------------- marker scene
# An emissive set on the z = 0 plane seen head-on from z = 5: a white backdrop square, an asymmetric red
# marker up and to the right, and a small blue dot left and down. Emission only, black world, depth 1, so only
# edge pixels are noisy and nothing depends on lighting.
FOV = 40.0


def quad(mat, x0, y0, x1, y1, z=0.0):
    return (f"tri {mat} {x0} {y0} {z} {x1} {y0} {z} {x1} {y1} {z}\n"
            f"tri {mat} {x0} {y0} {z} {x1} {y1} {z} {x0} {y1} {z}\n")


def marker_scene(camera_suffix=""):
    return ("camera 0 0 5 0 0 0 0 1 0 %g%s\n" % (FOV, camera_suffix)
            + "mat back 0 0 0 emission 0.2 0.2 0.2\n"
            + "mat red 0 0 0 emission 1 0 0\n"
            + "mat blue 0 0 0 emission 0 0 1\n"
            + quad("back", -0.9, -0.6, 0.9, 0.6, -0.01)
            + quad("red", 0.3, 0.1, 0.7, 0.5)
            + quad("blue", -0.6, -0.45, -0.4, -0.25))


def marker_centroid(frame, width, c):
    return centroid(frame, width, lambda p: chroma(p, c))


# ----------------------------------------------------------------------------------------------- groups
CAMERA = "camera 0 0 5 0 0 0 0 1 0 40"
BODY = "mat e 0 0 0 emission 1 1 1\n" + quad("e", -1, -1, 1, 1)
ACCEPT = {
    "zero": " shift 0 0",
    "negative-zero": " shift -0 -0",
    "fraction": " shift 0.25 -0.125",
    "exponent": " shift 2.5e-1 -1E-1",
    "plus-sign": " shift +0.1 +0.1",
    "tiny": " shift 1e-300 -1e-300",
    "limit": " shift 1e6 -1e6",
    "tabs": "\tshift\t0.1\t0.2",
    "comment": " shift 0.1 0.2 # trailing comment",
}
REJECT = {
    "keyword-only": " shift",
    "one-value": " shift 0.1",
    "three-values": " shift 0.1 0.2 0.3",
    "word-x": " shift x 0",
    "word-y": " shift 0 y",
    "nan": " shift nan 0",
    "inf": " shift 0 inf",
    "neg-inf": " shift -inf 0",
    "overflow": " shift 1e400 0",
    "beyond-limit-x": " shift 1000001 0",
    "beyond-limit-y": " shift 0 -1.000001e6",
    "repeated": " shift 0 0 shift 0 0",
    "glued-to-fov": "shift 0 0",  # `40shift 0 0`
    "uppercase": " SHIFT 0 0",
    "comma": " shift 0.1,0.2",
    "unknown-suffix": " shift 0 0 tilt",
}


def check_syntax(run, args, fail):
    for name, suffix in ACCEPT.items():
        try:
            run.frame(f"{CAMERA}{suffix}\n{BODY}", 8, 6, 1, 1, 1)
        except AssertionError as e:
            fail(f"syntax accept {name} ({suffix.strip()!r}): {e}")
    for name, suffix in REJECT.items():
        proc, out = run.run(f"{CAMERA}{suffix}\n{BODY}", 8, 6, 1, 1, 1)
        if proc.returncode <= 0 or not proc.stderr.strip() or out.exists():
            fail(f"syntax reject {name} ({(CAMERA[-2:] + suffix).strip()!r}): exit {proc.returncode}, "
                 f"diagnostic={bool(proc.stderr.strip())}, frame={out.exists()}")
    # The suffix belongs to the camera record and only after the field of view.
    misplaced = {
        "before-fov": "camera 0 0 5 0 0 0 0 1 0 shift 0 0 40\n" + BODY,
        "own-record": f"{CAMERA}\nshift 0.1 0\n{BODY}",
        "on-world": f"{CAMERA}\nworld 0 0 0 shift 0.1 0\n{BODY}",
    }
    for name, text in misplaced.items():
        proc, out = run.run(text, 8, 6, 1, 1, 1)
        if proc.returncode <= 0 or not proc.stderr.strip() or out.exists():
            fail(f"syntax reject {name}: exit {proc.returncode}, diagnostic={bool(proc.stderr.strip())}, "
                 f"frame={out.exists()}")


def check_zero(run, args, fail):
    for label, (w, h) in (("landscape", (24, 16)), ("portrait", (16, 24))):
        frames = {}
        for suffix in ("", " shift 0 0", " shift -0 -0", " shift 0.0 0e9"):
            try:
                frames[suffix] = run.frame(marker_scene(suffix), w, h, 16, 1, 7).read_bytes()
            except AssertionError as e:
                fail(f"zero {label} {suffix.strip() or 'no suffix'!r}: {e}")
        base = frames.get("")
        for suffix, data in frames.items():
            if base is not None and data != base:
                fail(f"zero {label}: {suffix.strip()!r} frame differs from the frame without a suffix")


def translate_error(a, b, width, height, dx, dy):
    """Mean |a(x, r) - b(x + dx, r + dy)| over the overlap, relative to b's mean (rows from the bottom)."""
    num = 0.0
    n = 0
    for r in range(height):
        for x in range(width):
            xs, rs = x + dx, r + dy
            if 0 <= xs < width and 0 <= rs < height:
                pa, pb = a[r * width + x], b[rs * width + xs]
                num += sum(abs(pa[c] - pb[c]) for c in range(3))
                n += 1
    den = sum(sum(p) for p in b) / len(b)
    return num / max(n, 1) / max(den, 1e-12)


def check_framing(run, args, fail):
    spp = 64
    for label, (w, h) in (("landscape", (48, 32)), ("portrait", (32, 48)), ("landscape-2x", (96, 64))):
        base = run.pixels(marker_scene(), w, h, spp, 1, 11)
        anchors = {c: marker_centroid(base, w, c) for c in (0, 2)}
        if None in anchors.values():
            fail(f"framing {label}: unshifted marker scene shows no red or blue marker")
            continue
        # Whole-pixel shifts: (kx, ky) pixels, both signs on each axis and one diagonal.
        k = max(1, w // 8)
        for kx, ky in ((k, 0), (-k, 0), (0, k), (0, -k), (k, -k)):
            sx, sy = kx / w, ky / h
            shifted = run.pixels(marker_scene(f" shift {sx!r} {sy!r}"), w, h, spp, 1, 11)
            # +X moves the scene left by kx pixels; +Y moves it down by ky rows (rows count from the bottom).
            err = translate_error(shifted, base, w, h, kx, ky)
            wrong = translate_error(shifted, base, w, h, -kx, -ky)
            tag = f"framing {label} shift {sx:g} {sy:g}"
            if err > OVERLAP_REL:
                fail(f"{tag}: frame is not the unshifted frame moved by ({-kx}, {-ky}) px: "
                     f"overlap error {err:.4f} > {OVERLAP_REL}")
            if wrong <= 4 * OVERLAP_REL:
                fail(f"{tag}: moving the other way also matches ({wrong:.4f}); the case cannot detect a sign error")
            for c, name in ((0, "red"), (2, "blue")):
                got = marker_centroid(shifted, w, c)
                ax, ay = anchors[c]
                want = (ax - kx, ay - ky)
                if got is None or math.hypot(got[0] - want[0], got[1] - want[1]) > MARKER_PX:
                    fail(f"{tag}: {name} marker centroid {got} expected {want[0]:.3f}, {want[1]:.3f} "
                         f"(unshifted {ax:.3f}, {ay:.3f})")
    # Far shifts move every marker out of the 48x32 frame: only black remains.
    for sx, sy in ((1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5)):
        frame = run.pixels(marker_scene(f" shift {sx} {sy}"), 48, 32, 4, 1, 3)
        peak = max(max(p) for p in frame)
        if peak != 0.0:
            fail(f"framing shift {sx} {sy}: expected an empty frame, peak {peak:g}")


def load_metrics():
    path = HERE / "metrics.json"
    if not path.is_file():
        raise AssertionError(f"{path} missing; run tests/camera_shift/regenerate.py")
    return json.loads(path.read_text())


def seeds(master, k):
    rng = random.Random(master)
    return [rng.randrange(1, 2 ** 31 - 1) for _ in range(k)]


def check_cycles(run, args, fail):
    metrics = load_metrics()
    if sha(HERE / "scene.py") != metrics["scene_sha256"]:
        fail("cycles: tests/camera_shift/scene.py changed since the references were frozen; regenerate them")
        return
    k = args.seeds
    seed_list = seeds(args.seed, k)
    refs = {}
    for case, rec in metrics["cases"].items():
        w, h = rec["width"], rec["height"]
        ref_path, br_path = HERE / f"{case}.ref.pfm", HERE / f"{case}.br"
        for path, key in ((ref_path, "reference_sha256"), (br_path, "candidate_sha256")):
            if not path.is_file() or sha(path) != rec[key]:
                fail(f"cycles {case}: {path.name} missing or changed since it was frozen")
                break
        else:
            refs[case] = read_pfm(ref_path, w, h)
    for case, rec in metrics["cases"].items():
        if case not in refs:
            continue
        w, h = rec["width"], rec["height"]
        # Candidate settings, chosen here and checked against the reference record before any pixel is scored.
        candidate = provenance(HERE / "scene.py", frame=1, camera="ShiftCam", width=w, height=h, depth=1)
        try:
            require_match(rec["reference"], candidate)
        except AssertionError as e:
            fail(f"cycles {case}: {e}")
            continue
        ref = refs[case]
        masks, top = rois(ref)
        frames = []
        for s in seed_list:
            try:
                proc, out = run.run_file(HERE / f"{case}.br", w, h, args.spp, 1, s)
                if proc.returncode or not out.is_file():
                    raise AssertionError(f"exit {proc.returncode}: {proc.stderr.strip()[-240:]}")
                frames.append(read_pfm(out, w, h))
            except AssertionError as e:
                fail(f"cycles {case} seed {s}: {e}")
                break
        if len(frames) < k:
            continue
        for name, ref_roi in rec["rois"].items():
            idx = masks.get(name, [])
            if len(idx) != ref_roi["pixels"]:
                fail(f"cycles {case} {name}: ROI has {len(idx)} pixels, frozen {ref_roi['pixels']}")
                continue
            per_seed = [roi_means(f, idx) for f in frames]
            for c in range(3):
                got, se = mean_se([m[c] for m in per_seed])
                want, ref_se = ref_roi["mean"][c], ref_roi["se"][c]
                # The dark control has no relative scale; bound it by the frame's brightness instead.
                scale = top if name == "dark" else want
                bound = REL * scale + ABS * top + Z * math.hypot(se, ref_se)
                if abs(got - want) > bound:
                    fail(f"cycles {case} {name} channel {'RGB'[c]}: br {got:.5f} Cycles {want:.5f} "
                         f"|diff| {abs(got - want):.5f} > {bound:.5f}")
        mean = [[sum(f[i][c] for f in frames) / k for c in range(3)] for i in range(w * h)]
        for name, c in boxes().items():
            want = rec["centroids"].get(name)
            got = centroid(mean, w, lambda p, c=c: chroma(p, c))
            if want is None:
                continue
            if got is None or math.hypot(got[0] - want[0], got[1] - want[1]) > CENTROID_PX:
                fail(f"cycles {case} {name} box centroid: br {got}, Cycles ({want[0]:.3f}, {want[1]:.3f}), "
                     f"limit {CENTROID_PX} px")
        control = rec.get("control")
        if control and control != case and control in refs:
            # The frozen control must be clearly wrong for this case, or the case cannot catch an ignored shift.
            other = refs[control]
            worst = max(abs(roi_means(other, masks[n])[c] - rec["rois"][n]["mean"][c])
                        / max(rec["rois"][n]["mean"][c], 1e-9)
                        for n in boxes() if n in rec["rois"] for c in range(3) if rec["rois"][n]["mean"][c] > 0.02)
            if worst < DISCRIMINATE:
                fail(f"cycles {case}: unshifted control {control} is within {worst:.3f} of this reference")


# ------------------------------------------------------------------------------------------------- main
def spp_count(text):
    n = int(text)
    if not 1 <= n <= 1000000:
        raise argparse.ArgumentTypeError(f"samples per pixel must be 1 to 1000000, got {n}")
    return n


def seed_count(text):
    n = int(text)
    if not 2 <= n <= 64:
        raise argparse.ArgumentTypeError(f"seeds must be 2 to 64, got {n}")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("renderer")
    parser.add_argument("--group", action="append", choices=GROUPS, help="run only these groups (repeatable)")
    parser.add_argument("--spp", type=spp_count, default=SPP, help=f"Cycles group samples per pixel ({SPP})")
    parser.add_argument("--seeds", type=seed_count, default=SEEDS, help=f"Cycles group seeds ({SEEDS})")
    parser.add_argument("--seed", type=int, default=MASTER, help=f"master seed for the Cycles group ({MASTER})")
    parser.add_argument("--verbose", action="store_true", help="name each group as it passes")
    args = parser.parse_args()
    failures = []
    run = Runner(args.renderer)
    try:
        for group in args.group or GROUPS:
            before = len(failures)
            try:
                globals()[f"check_{group}"](run, args, failures.append)
            except AssertionError as e:
                failures.append(f"{group}: {e}")
            if args.verbose:
                print(f"{group}: {'ok' if len(failures) == before else 'FAIL'}", flush=True)
    finally:
        run.tmp.cleanup()
    if failures:
        for line in failures:
            print(line)
        print(f"camera_shift: {len(failures)} failure(s); replay: python3 tests/camera_shift.py {args.renderer} "
              f"--seed {args.seed} --spp {args.spp} --seeds {args.seeds}")
        sys.exit(1)


if __name__ == "__main__":
    main()
