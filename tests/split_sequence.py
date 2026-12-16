"""Black-box checks that contiguous sample chunks of one render merge into the unsplit frame.

usage: python3 tests/split_sequence.py [EXE]

EXE defaults to build/br and may be build/br-cuda or build/br-metal. Silent on success. On failure it
prints each failing case with replay commands, keeps the scene and frames, and exits 1.

  EXE [--grouped-lights] --sample-range START TOTAL scene.br out.pfm w h COUNT depth seed [threads]

renders samples START .. START+COUNT-1 of the TOTAL-sample sequence of the unsplit render
`EXE scene.br out.pfm w h TOTAL depth seed` and writes their mean. So chunks covering 0 .. TOTAL-1
once, merged as sum(COUNT_k * chunk_k) / TOTAL, must match the unsplit frame up to float32 rounding,
and the single chunk 0 TOTAL must write its exact bytes. Controls show the comparison can fail: a
duplicated half and a split whose parts use unrelated seeds must not pass, and chunks at different
offsets differ. Invalid ranges must fail with a diagnostic and no frame. GPUs also run --grouped-lights.
"""
import itertools
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from verify import read

EXE = sys.argv[1] if len(sys.argv) > 1 else 'build/br'
GPU = any(tag in Path(EXE).name for tag in ('cuda', 'metal'))
RANGE, GROUPED = '--sample-range', '--grouped-lights'
# Chunk means, the merge and the unsplit frame each round to float32 once: a few 1e-7 relative on
# the CPU. GPUs may also sum in another order and in float32.
REL, ABS = (2e-5, 2e-6) if GPU else (1e-6, 1e-12)
ENV = {k: v for k, v in os.environ.items() if not k.startswith('BR_')}  # no ambient renderer overrides
TEMP = Path(tempfile.mkdtemp(prefix='br-split-sequence-'))
SCENE = TEMP / 'scene.br'
# Diffuse box, glossy panel, four point lights (a full light group), an area light and a dim world:
# every pixel mixes direct, shadowed and indirect light, so these sample counts are visibly noisy.
QUADS = [  # material and corners a b c d, written as triangles a b c and a c d
    ('floor', '-4 -4 0', '4 -4 0', '4 4 0', '-4 4 0'),
    ('red', '-0.9 -0.3 0', '-0.1 -0.3 0', '-0.1 -0.3 0.9', '-0.9 -0.3 0.9'),
    ('red', '-0.1 -0.3 0', '-0.1 0.5 0', '-0.1 0.5 0.9', '-0.1 -0.3 0.9'),
    ('red', '-0.9 -0.3 0.9', '-0.1 -0.3 0.9', '-0.1 0.5 0.9', '-0.9 0.5 0.9'),
    ('red', '-0.9 0.5 0', '-0.9 -0.3 0', '-0.9 -0.3 0.9', '-0.9 0.5 0.9'),
    ('gloss', '0.2 -0.6 0', '1.4 -0.2 0.1', '0.6 0.6 1.3', '-0.2 0.1 1.1'),
]
SCENE.write_text('\n'.join([
    'camera 0.4 -3.2 2.1 0 0.2 0.35 0 0 1 42', 'world 0.06 0.08 0.11',
    'mat floor 0.7 0.65 0.6', 'mat red 0.8 0.15 0.1', 'mat gloss 0.3 0.5 0.8 principled 0 0.35',
    *(f'tri {m} {a} {b} {c}\ntri {m} {a} {c} {d}' for m, a, b, c, d in QUADS),
    'point 1.5 -1.4 1.6 3 2.6 2.2', 'point -1.6 -0.9 1.9 1.2 1.6 2.4',
    'point 0.3 1.8 2.2 2 2 2', 'point -0.4 -0.1 0.3 0.4 0.3 0.2',
    'area 0 0 2.6 1.2 0 0 0 0.8 0 9 8 7', '']))
failures, outputs = [], (TEMP / f'frame{i}.pfm' for i in itertools.count(1))


def fail(label, message, *frames):
    failures.append(f'{label}: {message}' + ''.join(f'\n  replay: {f.replay}' for f in frames))


def invoke(args, timeout=600):
    """Run EXE with args (the output frame is the first .pfm path); return (status, stderr, replay)."""
    cmd = [EXE, *map(str, args)]
    proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True, errors='replace',
                          stdin=subprocess.DEVNULL, timeout=timeout)
    unset = [arg for k in sorted(os.environ) if k.startswith('BR_') for arg in ('-u', k)]
    return proc.returncode, proc.stderr.strip(), shlex.join((['env', *unset] if unset else []) + cmd)


def render(label, w, h, count, depth, seed, threads=None, rng=None, grouped=False):
    """One frame as .bytes, .rgb and .replay, or None after recording the failure."""
    out = next(outputs)
    args = [GROUPED] * grouped + ([RANGE, *rng] if rng else []) + [SCENE, out, w, h, count, depth, seed]
    status, stderr, replay = invoke(args + ([threads] if threads and not GPU else []))
    frame = SimpleNamespace(replay=replay)
    try:
        assert not status, f'exit {status}: {stderr[-240:]}'
        frame.bytes, frame.rgb = out.read_bytes(), read(out, w, h)
        return frame
    except (OSError, ValueError, AssertionError) as e:
        fail(label, f'{"" if rng is None else f"chunk {rng[0]}+{count} of {rng[1]} "}render failed '
                    f'({str(e) or "malformed or negative PFM"})', frame)


def beyond(a, b):
    """(number of values differing beyond tolerance, largest difference / tolerance)."""
    ratios = [abs(x - y) / (ABS + REL * max(abs(x), abs(y))) for x, y in zip(a, b)]
    return sum(r > 1 for r in ratios), max(ratios)


def merge(parts, total):
    return [sum(n * f.rgb[i] for n, f in parts) / total for i in range(len(parts[0][1].rgb))]


def parity(w, h, total, counts, depth, seed, threads=None, grouped=False):
    label = f'{"grouped " * grouped}{w}x{h} total={total} chunks={counts} depth={depth} seed={seed}' \
            f' threads={threads}'
    base = render(label, w, h, total, depth, seed, threads, grouped=grouped)
    whole = render(label, w, h, total, depth, seed, threads, (0, total), grouped)
    if base and whole and whole.bytes != base.bytes:
        fail(label, f'single chunk 0+{total} differs from the unsplit frame', whole, base)
    starts = [sum(counts[:k]) for k in range(len(counts))]
    parts = [(n, render(label, w, h, n, depth, seed, threads, (s, total), grouped))
             for s, n in zip(starts, counts)]
    if base and all(f for _, f in parts):
        bad, peak = beyond(merge(parts, total), base.rgb)
        if bad:
            fail(label, f'merged chunks differ from the unsplit frame in {bad} of {len(base.rgb)} values, '
                        f'worst {peak:.3g} x tolerance', base, *(f for _, f in parts))


# Odd frames down to 1x1; chunks of size 1, uneven sizes, edges on and across powers of two; a
# 1000-sample total; edge seeds; deep paths; and on the CPU several thread counts.
CASES = [  # w, h, total, counts, depth, seed, threads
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


def sensitivity(grouped=False):
    """The comparison rejects wrong merges, and chunks render the samples their range names."""
    label = 'sensitivity' + ' grouped' * grouped
    w, h, d = 9, 7, 3
    frames = [render(label, w, h, n, d, seed, None, rng, grouped) for n, seed, rng in [
        (24, 37, None), (12, 37, None), (8, 37, (0, 24)), (8, 37, (8, 24)), (8, 37, (16, 24)),
        (8, 37, (8, 24)), (8, 37, None), (24, 1234, None), (8, 501, None), (8, 9001, None)]]
    if not all(frames):
        return
    base, half, a, b, c, again, plain, other, *mixed = frames
    checks = [  # (failure message, frame, reference): each pair must differ in most values
        ('a duplicated half passes parity; the tolerance is vacuous', merge([(12, half)] * 2, 24), base),
        ('a split of unrelated seeds passes parity; the tolerance is vacuous',
         merge([(8, plain)] + [(8, f) for f in mixed], 24), base),
        ('seeds 37 and 1234 give the same frame; the scene is not noisy', other.rgb, base),
        ('chunks 0+8 and 8+8 of 24 agree', a.rgb, b),
        ('chunks 8+8 and 16+8 of 24 agree', b.rgb, c),
        ('chunk 8+8 of 24 equals a fresh 8-sample render', b.rgb, plain)]
    for message, x, y in checks:
        if beyond(x, y.rgb)[0] < len(y.rgb) // 2:
            fail(label, message, y)
    if again.bytes != b.bytes:
        fail(label, 'repeating chunk 8+8 of 24 changed the frame', again, b)
    for threads in () if GPU else (1, 5):
        t = render(label, w, h, 8, d, 37, threads, (8, 24))
        if t and t.bytes != b.bytes:
            fail(label, f'chunk 8+8 of 24 changes with {threads} threads', t, b)


def invalid():
    """Valid ranges at the accepted edges succeed; bad ones fail with a diagnostic and no frame."""
    for start, total, count in [(0, 1, 1), (9, 10, 1), (0, 10, 10), (999999, 1000000, 1), (3, 10, 7)]:
        render('valid range', 3, 2, count, 2, 37, rng=(start, total))
    frame = [SCENE, 'OUT', 3, 2, 1, 2, 37]  # OUT stands for the output path
    cases = [
        [RANGE, 10, 10, *frame],                       # start == total
        [RANGE, 9, 10, *frame[:4], 2, *frame[5:]],     # chunk runs past total
        [RANGE, 0, 10, *frame[:4], 11, *frame[5:]],    # count above total
        [RANGE, 0, 10, *frame[:4], 0, *frame[5:]],     # empty chunk
        [RANGE, 0, 0, *frame],                         # empty sequence
        [RANGE, 0, 1000001, *frame],                   # total above the spp limit
        [RANGE, -1, 10, *frame],                       # negative start
        [RANGE, 1.5, 10, *frame],                      # non-integer start
        [RANGE, 0, 'ten', *frame],                     # non-numeric total
        [RANGE, 18446744073709551617, 10, *frame],     # overflowing start
        [RANGE, 0, 10, *frame, RANGE],                 # stray switch at the end
        [RANGE, 0, 10, RANGE, 0, 10, *frame],          # given twice
        [RANGE, 0, *frame],                            # total missing
        [*frame[:2], RANGE, 0, 1, *frame[2:]],         # switch after the scene
    ] + [[GROUPED, RANGE, 0, 1, *frame]] * (not GPU)   # the CPU has no light grouping
    for case in cases:
        out = next(outputs)
        status, stderr, replay = invoke([out if a == 'OUT' else a for a in case], timeout=120)
        if status not in (1, 2) or not stderr or out.exists():
            args = shlex.join(str(a).replace(str(TEMP), '$TEMP') for a in case)
            fail('invalid range', f'{args}: exit {status}, stderr {stderr[-120:]!r}, '
                                  f'frame written: {out.exists()}',
                 SimpleNamespace(replay=replay))


def main():
    try:
        sensitivity()
        for case in CASES:
            parity(*case)
        invalid()
        if GPU:
            for w, h, total, counts, depth, seed, _ in CASES[:6]:
                parity(w, h, total, counts, depth, seed, grouped=True)
            sensitivity(grouped=True)
    finally:
        if failures:
            print(f'split_sequence: {len(failures)} failing case(s) on {EXE}; files kept in {TEMP}',
                  *failures, sep='\n', file=sys.stderr)
        else:
            shutil.rmtree(TEMP, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
