"""Black-box checks that contiguous sample chunks of one render merge into the unsplit frame.

usage: python3 tests/split_sequence.py [EXE]

EXE defaults to build/br and may be build/br-cuda or build/br-metal. Silent on success. On
failure it prints one line per failing case with a replay command and keeps the generated
files; the exit status is 1.

The renderer CLI under test is

  EXE [--grouped-lights] --sample-range START TOTAL scene.br output.pfm w h COUNT depth seed [threads]

which renders samples START .. START+COUNT-1 of the TOTAL-sample sequence that an unsplit
`EXE scene.br output.pfm w h TOTAL depth seed` render takes, and writes their mean. So for
contiguous chunks that cover 0 .. TOTAL-1 exactly once,

  sum over chunks of COUNT_k * chunk_k / TOTAL  (in double precision, rounded once to float32)

must equal the unsplit frame up to float32 rounding of each chunk mean, and a single chunk
0 TOTAL must write the unsplit frame's bytes. Only the public CLI and PFM output are used.

The checks also show the comparison can fail: the scene is noisy at these sample counts,
different chunks and seeds give different frames, and both a duplicated chunk and an
independent re-seeded split (each part its own seed, as `br run --split` does) must fail
the same parity comparison. Invalid ranges must fail with a diagnostic and leave no frame.
On CUDA and Metal the parity cases are repeated with --grouped-lights.
"""
import array
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

EXE = sys.argv[1] if len(sys.argv) > 1 else 'build/br'
GPU = any(tag in Path(EXE).name for tag in ('cuda', 'metal'))
RANGE = '--sample-range'
GROUPED = '--grouped-lights'
GOLDEN, SEEDS = 2654435761, 1 << 31
# Each chunk mean is rounded to float32 once (relative 2^-24), the merge once more, the unsplit
# frame once: a few 1e-7 relative on CPU. GPUs may add in another order and in float32.
REL, ABS = (2e-5, 2e-6) if GPU else (1e-6, 1e-12)
# Ambient renderer overrides (BR_ACCEL, BR_SLICES, ...) must not change what is compared.
ENV = {k: v for k, v in os.environ.items() if not k.startswith('BR_')}
TEMP = Path(tempfile.mkdtemp(prefix='br-split-sequence-'))
SCENE = TEMP / 'scene.br'

# Non-flat diffuse and glossy geometry under four point lights (enough to fill a light group),
# one area light and a dim world: every pixel mixes direct, shadowed and indirect light, so
# frames at these sample counts are visibly noisy and chunks of the sequence differ.
SCENE.write_text('\n'.join([
    'camera 0.4 -3.2 2.1 0 0.2 0.35 0 0 1 42',
    'world 0.06 0.08 0.11',
    'mat floor 0.7 0.65 0.6',
    'mat red 0.8 0.15 0.1',
    'mat gloss 0.3 0.5 0.8 principled 0 0.35',
    'tri floor -4 -4 0 4 -4 0 4 4 0',
    'tri floor -4 -4 0 4 4 0 -4 4 0',
    # A box 0.9 tall, four faces and a lid.
    'tri red -0.9 -0.3 0 -0.1 -0.3 0 -0.1 -0.3 0.9',
    'tri red -0.9 -0.3 0 -0.1 -0.3 0.9 -0.9 -0.3 0.9',
    'tri red -0.1 -0.3 0 -0.1 0.5 0 -0.1 0.5 0.9',
    'tri red -0.1 -0.3 0 -0.1 0.5 0.9 -0.1 -0.3 0.9',
    'tri red -0.9 -0.3 0.9 -0.1 -0.3 0.9 -0.1 0.5 0.9',
    'tri red -0.9 -0.3 0.9 -0.1 0.5 0.9 -0.9 0.5 0.9',
    'tri red -0.9 0.5 0 -0.9 -0.3 0 -0.9 -0.3 0.9',
    'tri red -0.9 0.5 0 -0.9 -0.3 0.9 -0.9 0.5 0.9',
    # A tilted glossy panel leaning over the floor.
    'tri gloss 0.2 -0.6 0 1.4 -0.2 0.1 0.6 0.6 1.3',
    'tri gloss 0.2 -0.6 0 0.6 0.6 1.3 -0.2 0.1 1.1',
    'point 1.5 -1.4 1.6 3 2.6 2.2',
    'point -1.6 -0.9 1.9 1.2 1.6 2.4',
    'point 0.3 1.8 2.2 2 2 2',
    'point -0.4 -0.1 0.3 0.4 0.3 0.2',
    'area 0 0 2.6 1.2 0 0 0 0.8 0 9 8 7',
    '']))

failures = []


def fail(label, message, *commands):
    failures.append(f'{label}: {message}' + ''.join(f'\n  replay: {c}' for c in commands))


def replay(cmd):
    unset = [f'-u {k}' for k in sorted(os.environ) if k.startswith('BR_')]
    return ' '.join((['env', *unset] if unset else []) + [shlex.quote(str(c)) for c in cmd])


counter = 0


def output():
    global counter
    counter += 1
    return TEMP / f'frame{counter}.pfm'


def read_pfm(path, w, h):
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'PF', 'not an RGB PFM'
        assert list(map(int, f.readline().split())) == [w, h], 'wrong size'
        assert float(f.readline()) == -1, 'not little-endian scale -1'
        data = f.read()
    assert len(data) == 12 * w * h, 'wrong pixel byte count'
    rgb = array.array('f', data)
    if sys.byteorder != 'little':
        rgb.byteswap()
    assert all(math.isfinite(v) and v >= 0 for v in rgb), 'non-finite or negative value'
    return data, rgb


class Render:
    """One renderer invocation; .ok, .bytes, .rgb, .error and .replay after run()."""

    def __init__(self, w, h, count, depth, seed, threads=None, start=None, total=None, grouped=False):
        self.out = output()
        self.w, self.h = w, h
        prefix = [GROUPED] if grouped else []
        if start is not None:
            prefix += [RANGE, str(start), str(total)]
        tail = [] if threads is None or GPU else [str(threads)]
        self.cmd = [EXE, *prefix, str(SCENE), str(self.out), str(w), str(h), str(count), str(depth),
                    str(seed), *tail]
        self.replay = replay(self.cmd)
        proc = subprocess.run(self.cmd, env=ENV, capture_output=True, text=True, errors='replace',
                              stdin=subprocess.DEVNULL, timeout=600)
        self.status, self.stderr = proc.returncode, proc.stderr.strip()
        self.ok, self.error = False, None
        if proc.returncode:
            self.error = f'exit {proc.returncode}: {self.stderr[-240:]}'
            return
        try:
            self.bytes, self.rgb = read_pfm(self.out, w, h)
            self.ok = True
        except (OSError, AssertionError) as e:
            self.error = f'bad output frame ({e})'


def merge(parts, total):
    """float32 frame of sum(count * frame) / total, accumulated in double precision."""
    acc = [0.0] * len(parts[0][1])
    for count, rgb in parts:
        for i, v in enumerate(rgb):
            acc[i] += count * v
    return array.array('f', (v / total for v in acc))


def worst(a, b):
    """(number of values beyond tolerance, largest |a-b| / tolerance)."""
    bad, peak = 0, 0.0
    for x, y in zip(a, b):
        tol = ABS + REL * max(abs(x), abs(y))
        ratio = abs(x - y) / tol
        bad += ratio > 1
        peak = max(peak, ratio)
    return bad, peak


def chunked(label, w, h, total, counts, depth, seed, threads=None, grouped=False):
    """Render the chunks of counts over 0 .. total-1; return the merged frame or None."""
    assert sum(counts) == total and all(c > 0 for c in counts)
    parts, start = [], 0
    for count in counts:
        r = Render(w, h, count, depth, seed, threads, start, total, grouped)
        if not r.ok:
            fail(label, f'chunk {start}+{count} of {total} failed: {r.error}', r.replay)
            return None
        parts.append((count, r.rgb))
        start += count
    return merge(parts, total)


def parity(label, w, h, total, counts, depth, seed, threads=None, grouped=False):
    base = Render(w, h, total, depth, seed, threads, grouped=grouped)
    if not base.ok:
        fail(label, f'unsplit render failed: {base.error}', base.replay)
        return
    whole = Render(w, h, total, depth, seed, threads, 0, total, grouped)
    if not whole.ok:
        fail(label, f'single chunk 0+{total} of {total} failed: {whole.error}', whole.replay)
    elif whole.bytes != base.bytes:
        fail(label, f'single chunk 0+{total} of {total} differs from the unsplit frame',
             whole.replay, base.replay)
    merged = chunked(label, w, h, total, counts, depth, seed, threads, grouped)
    if merged is None:
        return
    bad, peak = worst(merged, base.rgb)
    if bad:
        fail(label, f'merged chunks {counts} differ from the unsplit frame in {bad} of {len(merged)} '
                    f'values, worst {peak:.3g} x tolerance', base.replay)


# Odd and uneven frames, chunks of every size, chunk edges on and across powers of two
# (8|8 of 16, 16|1 of 17, aligned 1,1,1,1,4,8,16 of 32, 3|13|8 crossing 16 of 24), a large
# uneven total, edge seeds and, on the CPU, several thread counts.
CASES = [
    # w, h, total, counts, depth, seed, threads
    (9, 7, 13, [5, 1, 7], 3, 37, None),
    (5, 3, 16, [8, 8], 2, 0, 1),
    (5, 3, 17, [16, 1], 2, 2147483647, 3),
    (7, 5, 32, [1, 1, 1, 1, 4, 8, 16], 1, 1, 2),
    (6, 5, 24, [3, 13, 8], 4, 2147483646, None),
    (1, 1, 7, [2, 2, 3], 4, 2147483647, 1),
    (1, 6, 5, [1, 1, 1, 1, 1], 2, 0, 4),
    (3, 2, 1000, [1, 511, 1, 487], 2, 91, None),
    (2, 2, 2, [1, 1], 128, 5, 1),
]


def controls():
    """The comparison must reject wrong merges; this needs only the plain CLI."""
    w, h, total, depth, seed = 9, 7, 24, 3, 37
    base = Render(w, h, total, depth, seed)
    if not base.ok:
        fail('control', f'unsplit render failed: {base.error}', base.replay)
        return
    # Independent re-seeded split, the br run --split plan: part k renders its share of the
    # samples with seed (seed + k * 2654435761) mod 2^31 from sample 0.
    for parts in (2, 3):
        shares = [total // parts + (k < total % parts) for k in range(parts)]
        frames = [Render(w, h, n, depth, (seed + k * GOLDEN) % SEEDS) for k, n in enumerate(shares)]
        broken = [r for r in frames if not r.ok]
        if broken:
            fail('control', f'part render failed: {broken[0].error}', broken[0].replay)
            continue
        bad, peak = worst(merge([(n, r.rgb) for n, r in zip(shares, frames)], total), base.rgb)
        if bad < len(base.rgb) // 2 or peak < 1000:
            fail('control', f'an independent re-seeded {parts}-part split passes parity ({bad} values '
                            f'beyond tolerance, worst {peak:.3g} x); the tolerance or scene is vacuous',
                 base.replay)
    # Reusing samples: the first half twice is not the whole sequence.
    half = Render(w, h, total // 2, depth, seed)
    if half.ok:
        bad, peak = worst(merge([(total // 2, half.rgb)] * 2, total), base.rgb)
        if bad < len(base.rgb) // 2:
            fail('control', f'a duplicated half passes parity ({bad} values beyond tolerance)', half.replay)
    # Seeds must matter, or the edge-seed cases test nothing.
    other = Render(w, h, total, depth, seed + 1)
    if other.ok and worst(other.rgb, base.rgb)[0] < len(base.rgb) // 2:
        fail('control', 'seed 37 and 38 frames agree within tolerance', other.replay, base.replay)


def sensitivity(grouped=False):
    """Chunks must render the samples their range names, not just any COUNT samples."""
    tag = ' grouped' if grouped else ''
    w, h, total, depth, seed = 9, 7, 24, 3, 37
    a = Render(w, h, 8, depth, seed, None, 0, total, grouped)
    b = Render(w, h, 8, depth, seed, None, 8, total, grouped)
    c = Render(w, h, 8, depth, seed, None, 16, total, grouped)
    plain = Render(w, h, 8, depth, seed, grouped=grouped)
    for r in (a, b, c, plain):
        if not r.ok:
            fail('sensitivity' + tag, f'render failed: {r.error}', r.replay)
            return
    n = len(a.rgb) // 2
    if worst(a.rgb, b.rgb)[0] < n or worst(b.rgb, c.rgb)[0] < n:
        fail('sensitivity' + tag, 'chunks 0+8, 8+8 and 16+8 of 24 do not differ', a.replay, b.replay, c.replay)
    if worst(b.rgb, plain.rgb)[0] < n or worst(c.rgb, plain.rgb)[0] < n:
        fail('sensitivity' + tag, 'a chunk starting past sample 0 matches a fresh 8-sample render',
             b.replay, plain.replay)
    again = Render(w, h, 8, depth, seed, None, 8, total, grouped)
    if not again.ok or again.bytes != b.bytes:
        fail('sensitivity' + tag, 'repeating chunk 8+8 of 24 changed the frame', again.replay, b.replay)
    if not GPU:
        for threads in (1, 5):
            t = Render(w, h, 8, depth, seed, threads, 8, total)
            if not t.ok or t.bytes != b.bytes:
                fail('sensitivity', f'chunk 8+8 of 24 changes with {threads} threads', t.replay, b.replay)


def invalid():
    """Bad ranges fail with a diagnostic and no frame; their valid neighbours succeed."""
    w, h, depth, seed = 3, 2, 2, 37
    good = [  # start, total, count: valid, at the edges of the accepted ranges
        (0, 1, 1), (9, 10, 1), (0, 10, 10), (999999, 1000000, 1), (3, 10, 7)]
    bad = [  # (switches before the scene, sample count, arguments after the seed); each must be rejected
        ([RANGE, '10', '10'], '1', []),            # start == total
        ([RANGE, '9', '10'], '2', []),             # chunk runs past total
        ([RANGE, '0', '10'], '11', []),            # count above total
        ([RANGE, '0', '10'], '0', []),             # empty chunk
        ([RANGE, '0', '0'], '1', []),              # empty sequence
        ([RANGE, '0', '1000001'], '1', []),        # total above the spp limit
        ([RANGE, '-1', '10'], '1', []),            # negative start
        ([RANGE, '1.5', '10'], '1', []),           # non-integer start
        ([RANGE, '0', 'ten'], '1', []),            # non-numeric total
        ([RANGE, '18446744073709551617', '10'], '1', []),  # overflowing start
        ([RANGE, '0', '10'], '1', [RANGE]),        # stray switch at the end
        ([RANGE, '0', '10', RANGE, '0', '10'], '1', []),  # given twice
        ([RANGE, '0'], '1', []),                   # total missing
    ]
    for start, total, count in good:
        r = Render(w, h, count, depth, seed, None, start, total)
        if not r.ok:
            fail('valid range', f'{RANGE} {start} {total} with count {count} failed: {r.error}', r.replay)
    for before, count, after in bad:
        out = output()
        cmd = [EXE, *before, str(SCENE), str(out), str(w), str(h), count, str(depth), str(seed), *after]
        args = before + ['...', count, '...'] + after
        proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True, errors='replace',
                              stdin=subprocess.DEVNULL, timeout=120)
        if proc.returncode not in (1, 2) or not proc.stderr.strip() or out.exists():
            fail('invalid range', f'{shlex.join(args)}: exit {proc.returncode}, '
                                  f'stderr {proc.stderr.strip()[-120:]!r}, frame written: {out.exists()}',
                 replay(cmd))
    # The range switch goes before the scene, after --grouped-lights; the CPU has no grouping.
    out = output()
    cmd = [EXE, str(SCENE), str(out), RANGE, '0', '4', str(w), str(h), '4', str(depth), str(seed)]
    proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)
    if proc.returncode not in (1, 2) or out.exists():
        fail('invalid range', f'misplaced {RANGE} accepted (exit {proc.returncode})', replay(cmd))
    if not GPU:
        out = output()
        cmd = [EXE, GROUPED, RANGE, '0', '4', str(SCENE), str(out), str(w), str(h), '4', str(depth), str(seed)]
        proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)
        if proc.returncode != 2 or out.exists():
            fail('invalid range', f'CPU accepted {GROUPED} with {RANGE} (exit {proc.returncode})', replay(cmd))


def main():
    controls()
    for w, h, total, counts, depth, seed, threads in CASES:
        parity(f'{w}x{h} total={total} chunks={counts} depth={depth} seed={seed} threads={threads}',
               w, h, total, counts, depth, seed, threads)
    sensitivity()
    invalid()
    if GPU:
        for w, h, total, counts, depth, seed, _ in CASES[:6]:
            parity(f'grouped {w}x{h} total={total} chunks={counts} depth={depth} seed={seed}',
                   w, h, total, counts, depth, seed, grouped=True)
        sensitivity(grouped=True)
    if failures:
        print(f'split_sequence: {len(failures)} failing case(s) on {EXE}; files kept in {TEMP}', file=sys.stderr)
        for f in failures:
            print(f, file=sys.stderr)
        return 1
    shutil.rmtree(TEMP, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
