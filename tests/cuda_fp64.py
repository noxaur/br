"""Black-box checks for CUDA --fp64-accum: per-pixel sample sums in double, rounded once to float32.

  python3 tests/cuda_fp64.py [EXE]    (br run --backend cuda --fixture cuda_fp64; EXE: build/br-cuda)
  EXE [--grouped-lights] --fp64-accum [--sample-range START TOTAL] scene.br out.pfm w h spp depth seed

Each case runs plain, grouped and as uneven original-sequence chunks merged in double: exact worlds
(odd wide 347x5 control, 3e37 whose float32 running sum overflows, 3e38 at 1000 spp); a (3e38, 1, 0)
point light equal to 3e38 x a unit light in R, unit G, 0 B, +inf only past FLT_MAX, never NaN or
negative; a noisy box matching the default frame, repeating, splitting exactly, rejecting a duplicated
chunk. A one-sample 347x31 floor under colored lights, varying in every row and column, keeps the
default bytes under --fp64-accum. Range limits match runs without the flag; misplaced or repeated
flags exit 2 with no frame.
Silent on success; on failure prints each case with replay commands, keeps its files and exits 1.
"""
import array, itertools, math, os, shlex, shutil, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as Frame

EXE = sys.argv[1] if len(sys.argv) > 1 else 'build/br-cuda'
FP64, GROUPED, RANGE = '--fp64-accum', '--grouped-lights', '--sample-range'
FLT_MAX = 3.4028234663852886e38
ENV = {k: v for k, v in os.environ.items() if not k.startswith('BR_')}  # no ambient renderer overrides
TEMP = Path(tempfile.mkdtemp(prefix='br-cuda-fp64-'))
outputs = (TEMP / f'frame{i}.pfm' for i in itertools.count(1))
failures = []


def scene(name, text):
    (TEMP / f'{name}.br').write_text(text)
    return TEMP / f'{name}.br'


SPECK = 'mat m 0.5 0.5 0.5\ntri m 0 0 5 0.01 0 5 0 0.01 5\n'  # behind the camera, never seen
FLOOR = ('mat floor 0.9 0.9 0.9\ntri floor -50 -50 0 50 -50 0 50 50 0\n'
         'tri floor -50 -50 0 50 50 0 -50 50 0\nworld 0 0 0\n')
NOISY = scene('noisy', '\n'.join([  # noisy box: 5 point lights (a full and a partial group), an area light
    'camera 0.4 -3.2 2.1 0 0.2 0.35 0 0 1 42', 'world 0.06 0.08 0.11', 'mat floor 0.7 0.65 0.6',
    'mat red 0.8 0.15 0.1', 'mat gloss 0.3 0.5 0.8 principled 0 0.35', 'tri floor -4 -4 0 4 -4 0 4 4 0',
    'tri floor -4 -4 0 4 4 0 -4 4 0', 'tri red -0.9 -0.3 0 -0.1 -0.3 0 -0.1 -0.3 0.9',
    'tri red -0.9 -0.3 0 -0.1 -0.3 0.9 -0.9 -0.3 0.9', 'tri gloss 0.2 -0.6 0 1.4 -0.2 0.1 0.6 0.6 1.3',
    'tri gloss 0.2 -0.6 0 0.6 0.6 1.3 -0.2 0.1 1.1', 'point 1.5 -1.4 1.6 3 2.6 2.2',
    'point -1.6 -0.9 1.9 1.2 1.6 2.4', 'point 0.3 1.8 2.2 2 2 2', 'point -0.4 -0.1 0.3 0.4 0.3 0.2',
    'point 0.8 0.9 0.5 1 0.5 0.3', 'area 0 0 2.6 1.2 0 0 0 0.8 0 9 8 7', '']))


def fail(label, message, *frames):
    failures.append(f'{label}: {message}' + ''.join(f'\n  replay: {f.replay}' for f in frames))


def invoke(args, timeout=600):
    """Run EXE with args ('OUT' becomes a fresh frame path); return (status, stderr, replay, out)."""
    out = next(outputs)
    cmd = [EXE, *(str(out if a == 'OUT' else a) for a in args)]
    proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True, errors='replace',
                          stdin=subprocess.DEVNULL, timeout=timeout)
    unset = [arg for k in sorted(os.environ) if k.startswith('BR_') for arg in ('-u', k)]
    return proc.returncode, proc.stderr.strip(), shlex.join((['env', *unset] if unset else []) + cmd), out


def close(x, y, rel=2e-5, abs_=2e-6):
    """Symmetric float32 parity, as in tests/split_sequence.py; never true for inf or NaN."""
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= abs_ + rel * max(abs(x), abs(y))


def render(label, sc, w, h, spp, depth, seed, grouped=False, fp64=True, rng=None):
    status, stderr, replay, out = invoke([GROUPED] * grouped + [FP64] * fp64 + ([RANGE, *rng] if rng else [])
                                         + [sc, 'OUT', w, h, spp, depth, seed])
    frame = Frame(replay=replay)
    try:  # PFM read by hand: verify.read rejects +inf
        assert not status, f'exit {status}: {stderr[-240:]}'
        head = out.read_bytes().split(b'\n', 3)
        assert head[:3] == [b'PF', b'%d %d' % (w, h), b'-1.0'], 'malformed PFM header'
        frame.bytes, frame.rgb = head[3], list(array.array('f', head[3]))
        assert len(frame.rgb) == 3 * w * h, 'short PFM'
    except (OSError, ValueError, AssertionError) as e:
        return fail(label, f'render failed ({e})', frame)
    if any(x != x or x < 0 for x in frame.rgb):
        fail(label, 'NaN, -inf or negative values', frame)
    return frame


def split(label, sc, w, h, counts, depth, seed, grouped):
    """Original-sequence chunks merged in double and rounded once to float32, or None."""
    total, starts = sum(counts), itertools.accumulate([0, *counts[:-1]])
    parts = [(n, render(label, sc, w, h, n, depth, seed, grouped, rng=(s, total)))
             for s, n in zip(starts, counts)]
    if all(f for _, f in parts):
        return Frame(replay='; '.join(f.replay for _, f in parts), rgb=list(array.array(
            'f', (sum(n * f.rgb[i] for n, f in parts) / total for i in range(3 * w * h)))))


def modes(label, sc, w, h, spp, depth, seed, counts):
    for grouped in (False, True):
        tag = f'{label}{" grouped" * grouped}'
        yield tag, render(tag, sc, w, h, spp, depth, seed, grouped)
        yield f'{tag} split {counts}', split(f'{tag} split', sc, w, h, counts, depth, seed, grouped)


def world(label, rgb, spp, counts, w=7, h=5):
    want = list(array.array('f', rgb))
    sc = scene(label, 'camera 0 0 1 0 0 0 0 1 0 40\n' + f'world {rgb[0]} {rgb[1]} {rgb[2]}\n' + SPECK)
    for tag, f in modes(label, sc, w, h, spp, 1, 5, counts):
        bad = f and [(i // 3, 'RGB'[i % 3], x) for i, x in enumerate(f.rgb)
                     if not (x == 0 if want[i % 3] == 0 else close(x, want[i % 3]))]
        if bad:
            fail(tag, f'{len(bad)} of {len(f.rgb)} values are not {tuple(want)}, e.g. pixel '
                      f'{bad[0][0]} {bad[0][1]} = {bad[0][2]!r}', f)


def spatial():
    """One sample, plain and grouped: two --fp64-accum frames keep the default bytes of a varied image."""
    w, h, row = 347, 31, 12 * 347
    sc = scene('spatial', 'camera 0.3 -0.2 6 0 0 0 0 1 0 60\n' + FLOOR + 'point -2 1 1 5 1 0.5\n'
               'point 1.5 -0.7 0.6 0.3 2 4\npoint 0.4 1.8 1.2 1 0.2 3\n')
    for grouped in (False, True):
        tag = 'spatial' + ' grouped' * grouped
        base, *fp64 = (render(tag, sc, w, h, 1, 1, 7, grouped, flag) for flag in (False, True, True))
        if not (base and all(fp64)):
            continue
        rows = [base.bytes[y * row:(y + 1) * row] for y in range(h)]
        if (len(set(rows)) < h or any(len({r[x:x + 12] for x in range(0, row, 12)}) < 2 for r in rows)
                or all(base.rgb[i] == base.rgb[i + 1] == base.rgb[i + 2] for i in range(0, 3 * w * h, 3))):
            fail(tag, 'rows repeat, a row is uniform or the frame is gray; the control does not vary', base)
        for f in fp64:
            if f.bytes != base.bytes:
                fail(tag, '--fp64-accum changes the one-sample default frame bytes', f, base)


def point(label, height, cam, spp, hot):
    counts = [spp // 2 + 3, spp - spp // 2 - 3]
    lit, unit = (scene(label + tag, cam + FLOOR + f'point 0 0 {height} {r} 1 0\n') for tag, r in
                 (('', '3e38'), ('-unit', 1)))
    for (tag, f), (_, u) in zip(modes(label, lit, 5, 5, spp, 1, 9, counts),
                                list(modes(label + ' unit', unit, 5, 5, spp, 1, 9, counts))):
        if not (f and u):
            continue
        unrep = 0
        for p in range(0, len(f.rgb), 3):
            ref, (r, g, b) = 3e38 * u.rgb[p], f.rgb[p:p + 3]
            unrep += ref > FLT_MAX * (1 + 1e-4)  # +inf if not float32, finite if below, either at the edge
            ok = (r == math.inf if ref > FLT_MAX * (1 + 1e-4) else close(r, ref, 1e-4, 1e-30)
                  if ref < FLT_MAX * (1 - 1e-4) else r >= ref * (1 - 1e-4))
            if not (ok and close(g, u.rgb[p + 1]) and b == 0):
                fail(tag, f'pixel {p // 3} is {(r, g, b)}, want R {"+inf" if ref > FLT_MAX else ref}, '
                          f'G {u.rgb[p + 1]}, B 0', f, u)
                break
        if hot != bool(unrep):
            fail(tag, f'{unrep} pixels exceed FLT_MAX; want {"some" if hot else "none"}', f, u)


def noisy():
    w, h, d, s, counts = 9, 7, 3, 37, [1, 611, 388]
    for grouped in (False, True):
        tag = 'noisy' + ' grouped' * grouped
        base = render(tag, NOISY, w, h, 1000, d, s, grouped, fp64=False)
        whole, again = (render(tag, NOISY, w, h, 1000, d, s, grouped) for _ in range(2))
        merged = split(tag + ' split', NOISY, w, h, counts, d, s, grouped)
        half = render(tag, NOISY, w, h, 500, d, s, grouped, rng=(0, 1000))
        if not all((base, whole, again, merged, half)):
            continue
        if whole.bytes != again.bytes:
            fail(tag, 'repeating the --fp64-accum render changed the frame', whole, again)
        for message, x, y in [('--fp64-accum differs from the default frame', whole, base),
                              (f'merged chunks {counts} differ from the unsplit frame', merged, whole)]:
            bad = sum(not close(a, b) for a, b in zip(x.rgb, y.rgb))
            if bad:
                fail(tag, f'{message} in {bad} of {len(y.rgb)} values', x, y)
        if all(map(close, half.rgb, whole.rgb)):
            fail(tag, 'a duplicated half (chunk 0+500 of 1000) passes parity; the tolerance is vacuous', half)


def limits():
    """Range edges are accepted or rejected as without --fp64-accum; bad flags exit 2 with no frame."""
    for pre, a, b, n in [([], 999999, 1000000, 1), ([], 9, 10, 2), ([], 0, 1000001, 1),
                         ([GROUPED], 3, 10, 7)]:
        runs = [invoke([*pre, *flag, RANGE, a, b, NOISY, 'OUT', 3, 2, n, 2, 37], 120)
                for flag in ([], [FP64])]
        seen = [(status == 0, out.exists(), bool(stderr) or not status) for status, stderr, _, out in runs]
        if seen[0] != seen[1]:
            fail('limits', f'range {a} {b} count {n}: accepted/frame/diagnostic {seen[1]} with {FP64}, '
                           f'{seen[0]} without', *(Frame(replay=r[2]) for r in runs))
    tail = [NOISY, 'OUT', 3, 2, 4, 2, 37]
    # After the range, before --grouped-lights, after the scene, last, twice, around the range, a value.
    for case in [[RANGE, 0, 4, FP64, *tail], [FP64, GROUPED, *tail], [*tail[:2], FP64, *tail[2:]],
                 [*tail, FP64], [FP64, FP64, *tail], [GROUPED, FP64, FP64, *tail],
                 [FP64, RANGE, 0, 4, FP64, *tail], ['--fp64-accum=1', *tail]]:
        status, stderr, replay, out = invoke(case, 120)
        if status != 2 or not stderr or out.exists():
            fail('bad flags', f'{shlex.join(map(str, case))}: exit {status}, stderr {stderr[-120:]!r}, '
                              f'frame written: {out.exists()}', Frame(replay=replay))


if __name__ == '__main__':
    try:
        world('control', (1.5, 0.25, 0.0625), 64, [5, 59], 347, 5)
        spatial()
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
    sys.exit(1 if failures else 0)
