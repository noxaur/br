"""Black-box checks for CUDA --fp64-accum: per-pixel sample sums kept in double, rounded to float32 once.

usage: python3 tests/cuda_fp64.py [EXE]      (br run --backend cuda --fixture cuda_fp64)

EXE defaults to build/br-cuda. Silent on success. On failure it prints each failing case with replay
commands, keeps the scenes and frames, and exits 1.

  EXE [--grouped-lights] --fp64-accum [--sample-range START TOTAL] scene.br out.pfm w h spp depth seed

Every case runs plain and with --grouped-lights, and as an uneven original-sequence split
(--sample-range chunks merged as sum(count * chunk) / total in double, rounded once to float32).
  control    world (1.5, 0.25, 0): every value is exactly that.
  world_sum  world (3e37, 0.5, 0) at 64 spp: each sample and the mean are float32, a float32 running sum
             of 64 is not. Every pixel must be (float32(3e37), 0.5, 0); G and B are masked channels.
  world_max  world 3e38 on all channels at 1000 spp, split 1 + 611 + 388.
  point_sum  a (3e38, 1, 0) point light 1 above a floor: no sample overflows, the sum does. R must be
             3e38 x the unit-light frame (linearity), G the unit frame's G, B exactly 0, nothing +inf.
  point_hot  the same light 0.02 above the floor: samples are not float32. Pixels whose reference
             exceeds FLT_MAX must be +inf; no NaN, -inf or negative anywhere.
  noisy      a noisy lit box: --fp64-accum matches the default frame, repeats byte for byte, its split
             matches its unsplit frame, and a duplicated chunk does not (the tolerance is not vacuous).
Sample-range limits are unchanged by --fp64-accum: each range is accepted or rejected exactly as without
it. Misplaced or repeated flags exit 2 with a diagnostic and no frame.
"""
import array
import itertools
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

EXE = sys.argv[1] if len(sys.argv) > 1 else 'build/br-cuda'
FP64, GROUPED, RANGE = '--fp64-accum', '--grouped-lights', '--sample-range'
FLT_MAX = 3.4028234663852886e38
ENV = {k: v for k, v in os.environ.items() if not k.startswith('BR_')}  # no ambient renderer overrides
TEMP = Path(tempfile.mkdtemp(prefix='br-cuda-fp64-'))
outputs = (TEMP / f'frame{i}.pfm' for i in itertools.count(1))
failures = []


def f32(x):
    return array.array('f', [x])[0]


def scene(name, text):
    path = TEMP / f'{name}.br'
    path.write_text(text)
    return path


FAR = 'camera 0 0 1 0 0 0 0 1 0 40\n'
SPECK = 'mat m 0.5 0.5 0.5\ntri m 0 0 5 0.01 0 5 0 0.01 5\n'  # behind the camera, never seen
FLOOR = ('mat floor 0.9 0.9 0.9\ntri floor -50 -50 0 50 -50 0 50 50 0\n'
         'tri floor -50 -50 0 50 50 0 -50 50 0\nworld 0 0 0\n')
NOISY = scene('noisy', '\n'.join([
    'camera 0.4 -3.2 2.1 0 0.2 0.35 0 0 1 42', 'world 0.06 0.08 0.11',
    'mat floor 0.7 0.65 0.6', 'mat red 0.8 0.15 0.1', 'mat gloss 0.3 0.5 0.8 principled 0 0.35',
    'tri floor -4 -4 0 4 -4 0 4 4 0', 'tri floor -4 -4 0 4 4 0 -4 4 0',
    'tri red -0.9 -0.3 0 -0.1 -0.3 0 -0.1 -0.3 0.9', 'tri red -0.9 -0.3 0 -0.1 -0.3 0.9 -0.9 -0.3 0.9',
    'tri gloss 0.2 -0.6 0 1.4 -0.2 0.1 0.6 0.6 1.3', 'tri gloss 0.2 -0.6 0 0.6 0.6 1.3 -0.2 0.1 1.1',
    'point 1.5 -1.4 1.6 3 2.6 2.2', 'point -1.6 -0.9 1.9 1.2 1.6 2.4', 'point 0.3 1.8 2.2 2 2 2',
    'point -0.4 -0.1 0.3 0.4 0.3 0.2', 'point 0.8 0.9 0.5 1 0.5 0.3', 'area 0 0 2.6 1.2 0 0 0 0.8 0 9 8 7', '']))


class Frame:
    def __init__(self, replay):
        self.replay, self.rgb, self.bytes = replay, None, None


def fail(label, message, *frames):
    failures.append(f'{label}: {message}' + ''.join(f'\n  replay: {f.replay}' for f in frames))


def invoke(args, timeout=600):
    """Run EXE with args; return (status, stderr, replay command)."""
    cmd = [EXE, *map(str, args)]
    proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True, errors='replace',
                          stdin=subprocess.DEVNULL, timeout=timeout)
    unset = [arg for k in sorted(os.environ) if k.startswith('BR_') for arg in ('-u', k)]
    return proc.returncode, proc.stderr.strip(), shlex.join((['env', *unset] if unset else []) + cmd)


def read(path, w, h):
    """PFM values as floats, allowing +inf and NaN (verify.read rejects them)."""
    data = path.read_bytes()
    head = data.split(b'\n', 3)
    assert head[0] == b'PF' and list(map(int, head[1].split())) == [w, h] and float(head[2]) == -1, \
        'malformed PFM header'
    rgb = array.array('f', head[3])
    assert len(rgb) == 3 * w * h, 'short PFM'
    return data, list(rgb)


def render(label, sc, w, h, spp, depth, seed, grouped=False, fp64=True, rng=None):
    out = next(outputs)
    args = [GROUPED] * grouped + [FP64] * fp64 + ([RANGE, *rng] if rng else []) + \
        [sc, out, w, h, spp, depth, seed]
    status, stderr, replay = invoke(args)
    frame = Frame(replay)
    try:
        assert not status, f'exit {status}: {stderr[-240:]}'
        frame.bytes, frame.rgb = read(out, w, h)
    except (OSError, ValueError, AssertionError) as e:
        return fail(label, f'render failed ({e})', frame)
    bad = [x for x in frame.rgb if x != x or x < 0]
    if bad:
        fail(label, f'{len(bad)} NaN, -inf or negative values, e.g. {bad[0]}', frame)
    return frame


def split(label, sc, w, h, counts, depth, seed, grouped):
    """Merged original-sequence chunks as one float32 frame (Frame with .parts), or None."""
    total, start, parts = sum(counts), 0, []
    for n in counts:
        parts.append((n, render(label, sc, w, h, n, depth, seed, grouped, rng=(start, total))))
        start += n
    if not all(f for _, f in parts):
        return None
    merged = Frame('; '.join(f.replay for _, f in parts))
    merged.rgb = [f32(sum(n * f.rgb[i] for n, f in parts) / total) for i in range(len(parts[0][1].rgb))]
    return merged


def close(x, want, rel=2e-5, abs_=2e-6):
    return math.isfinite(x) and abs(x - want) <= abs_ + rel * abs(want)


def modes(label, sc, w, h, spp, depth, seed, counts):
    """(mode label, frame) for plain, grouped and an original-sequence split of each."""
    for grouped in (False, True):
        tag = f'{label}{" grouped" * grouped}'
        yield tag, render(tag, sc, w, h, spp, depth, seed, grouped)
        yield f'{tag} split {counts}', split(f'{tag} split', sc, w, h, counts, depth, seed, grouped)


def world(label, rgb, spp, counts):
    sc = scene(label, FAR + f'world {rgb[0]} {rgb[1]} {rgb[2]}\n' + SPECK)
    want = [f32(c) for c in rgb]
    for tag, f in modes(label, sc, 7, 5, spp, 1, 5, counts):
        if f:
            bad = [(i // 3, 'RGB'[i % 3], x) for i, x in enumerate(f.rgb)
                   if not (x == want[i % 3] if want[i % 3] == 0 else close(x, want[i % 3]))]
            if bad:
                fail(tag, f'{len(bad)} of {len(f.rgb)} values are not {tuple(want)}, e.g. pixel '
                          f'{bad[0][0]} {bad[0][1]} = {bad[0][2]!r}', f)


def point(label, height, cam, spp, hot):
    lit = scene(label, cam + FLOOR + f'point 0 0 {height} 3e38 1 0\n')
    unit = scene(label + '-unit', cam + FLOOR + f'point 0 0 {height} 1 1 0\n')
    units = dict(modes(label + ' unit', unit, 5, 5, spp, 1, 9, [spp // 2 + 3, spp - spp // 2 - 3]))
    for (tag, f), u in zip(modes(label, lit, 5, 5, spp, 1, 9, [spp // 2 + 3, spp - spp // 2 - 3]),
                           units.values()):
        if not (f and u):
            continue
        unrep = 0
        for p in range(0, len(f.rgb), 3):
            ref, (r, g, b) = 3e38 * u.rgb[p], f.rgb[p:p + 3]
            if ref > FLT_MAX * (1 + 1e-4):  # not float32: must saturate to +inf
                unrep += 1
                ok = r == math.inf
            elif ref < FLT_MAX * (1 - 1e-4):  # finite: must match, never +inf
                ok = close(r, ref, 1e-4, 1e-30)
            else:  # within rounding of FLT_MAX: either is right
                ok = r >= ref * (1 - 1e-4)
            if not (ok and close(g, u.rgb[p + 1]) and b == 0):
                fail(tag, f'pixel {p // 3} is {(r, g, b)}, want R {"+inf" if ref > FLT_MAX else ref}, '
                          f'G {u.rgb[p + 1]}, B 0', f, u)
                break
        if hot and not unrep:
            fail(tag, 'no pixel exceeds FLT_MAX; the +inf case is not exercised', f, u)
        if not hot and unrep:
            fail(tag, f'{unrep} pixels exceed FLT_MAX; the finite case is invalid', f, u)


def noisy():
    w, h, d, s, counts = 9, 7, 3, 37, [1, 611, 388]
    for grouped in (False, True):
        tag = 'noisy' + ' grouped' * grouped
        base = render(tag, NOISY, w, h, 1000, d, s, grouped, fp64=False)
        whole = render(tag, NOISY, w, h, 1000, d, s, grouped)
        again = render(tag, NOISY, w, h, 1000, d, s, grouped)
        merged = split(tag + ' split', NOISY, w, h, counts, d, s, grouped)
        half = render(tag, NOISY, w, h, 500, d, s, grouped, rng=(0, 1000))
        if not (base and whole and again and merged and half):
            continue
        if whole.bytes != again.bytes:
            fail(tag, 'repeating the --fp64-accum render changed the frame', whole, again)
        for message, x, y in [('--fp64-accum differs from the default frame', whole, base),
                              (f'merged chunks {counts} differ from the unsplit frame', merged, whole)]:
            bad = sum(not close(a, b) for a, b in zip(x.rgb, y.rgb))
            if bad:
                fail(tag, f'{message} in {bad} of {len(y.rgb)} values', x, y)
        if sum(not close(a, b) for a, b in zip(half.rgb, whole.rgb)) < len(whole.rgb) // 2:
            fail(tag, 'a duplicated half (chunk 0+500 of 1000) passes parity; the tolerance is vacuous', half)


def limits():
    """Each range is accepted or rejected as without --fp64-accum; bad flags exit 2 with no frame."""
    frame = [NOISY, 'OUT', 3, 2]
    ranges = [(0, 1, 1), (9, 10, 1), (999999, 1000000, 1), (3, 10, 7), (10, 10, 1), (9, 10, 2),
              (0, 10, 11), (0, 0, 1), (0, 1000001, 1), (-1, 10, 1), (1.5, 10, 1), (0, 'ten', 1)]
    cases = [([RANGE, a, b, *frame, n, 2, 37], [FP64, RANGE, a, b, *frame, n, 2, 37]) for a, b, n in ranges]
    cases += [([GROUPED, RANGE, 0, 10, *frame, 5, 2, 37], [GROUPED, FP64, RANGE, 0, 10, *frame, 5, 2, 37])]
    for plain, fp64 in cases:
        results = []
        for case in (plain, fp64):
            out = next(outputs)
            status, stderr, replay = invoke([out if a == 'OUT' else a for a in case], timeout=120)
            results.append((status == 0, out.exists(), bool(stderr) or not status, replay))
        if results[0][:3] != results[1][:3]:
            fail('limits', f'{shlex.join(map(str, fp64[:5]))}: accepted/frame/diagnostic {results[1][:3]} '
                           f'but {results[0][:3]} without {FP64}', *(Frame(r[3]) for r in results))
    tail = [NOISY, 'OUT', 3, 2, 4, 2, 37]
    bad = [[RANGE, 0, 4, FP64, *tail],         # after the range
           [FP64, GROUPED, *tail],             # before --grouped-lights
           [*tail[:2], FP64, *tail[2:]],       # after the scene
           [*tail, FP64],                      # at the end
           [FP64, FP64, *tail],                # twice
           [GROUPED, FP64, FP64, *tail],       # twice, grouped
           [FP64, RANGE, 0, 4, FP64, *tail],   # around the range
           ['--fp64-accum=1', *tail]]          # with a value
    for case in bad:
        out = next(outputs)
        status, stderr, replay = invoke([out if a == 'OUT' else a for a in case], timeout=120)
        if status != 2 or not stderr or out.exists():
            fail('bad flags', f'{shlex.join(map(str, case))}: exit {status}, stderr {stderr[-120:]!r}, '
                              f'frame written: {out.exists()}', Frame(replay))


def main():
    try:
        world('control', (1.5, 0.25, 0.0), 64, [5, 59])
        world('world_sum', (3e37, 0.5, 0.0), 64, [5, 59])
        world('world_max', (3e38, 3e38, 3e38), 1000, [1, 611, 388])
        point('point_sum', 1.0, 'camera 0 0 10 0 0 0 0 1 0 20\n', 64, hot=False)
        point('point_hot', 0.02, 'camera 0 0 1 0 0 0 0 1 0 10\n', 16, hot=True)
        noisy()
        limits()
    finally:
        if failures:
            print(f'cuda_fp64: {len(failures)} failing case(s) on {EXE}; files kept in {TEMP}',
                  *failures, sep='\n', file=sys.stderr)
        else:
            shutil.rmtree(TEMP, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
