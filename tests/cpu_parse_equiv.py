"""Differential test: a candidate CPU executable must parse scenes exactly like a reference build.

Usage: python3 tests/cpu_parse_equiv.py REFERENCE_EXE CANDIDATE_EXE [CASES] [--parser-only]

Generates scenes from a valid base scene by replacing single fields with edge
tokens (signs, exponents, overflow, underflow, glued tokens, junk, comments,
CR line ends, missing trailing newline, duplicate and unknown records). For
each case both executables render a 4x3 frame at 1 spp. Exit codes, error
messages and frame bytes must match. Deterministic for a given CASES count.
Use --parser-only across different samplers to compare status and diagnostics
without requiring the same random stream. For pixel checks use verify.py.
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = ['camera 0 1 -4 0 1 0 0 1 0 45', 'world .1 .2 .3', 'mat g .7 .7 .7', 'mat r .8 .1 .1',
        'tri g -2 0 -2 2 0 -2 2 0 2', 'tri r -1 0 1 1 0 1 0 2 1', 'point 0 3 -1 5 5 5']
TOKENS = ['0', '-0', '+1', '1.', '.5', '-.5', '+.5', '1e3', '1E-3', '1e+2', '1e', '1e+', 'e5', '.', '-', '+',
          '+-1', '--1', '1.5.2', '1-2', '1+2', '0x10', 'inf', 'nan', '1e400', '-1e400', '1e-400', '4.9e-324',
          '2.2250738585072014e-308', '1.7976931348623157e308', '00012.5000', '1,5', '1.5abc', 'abc', '#', '1#2',
          '\t2', '3\r', '\v4', '1e0005', '9' * 40, '0.' + '0' * 30 + '1', '1' + '0' * 330, '-' + '1' * 320]


def cases(n):
    rnd = random.Random(1234)
    out = [('\n'.join(BASE) + '\n').encode(), '\n'.join(BASE).encode(), ('\r\n'.join(BASE) + '\r\n').encode(),
           ('\n'.join(BASE + ['camera 0 0 0 0 0 1 0 1 0 45'])).encode(),
           ('\n'.join(BASE + ['mat g .1 .1 .1'])).encode(), ('\n'.join(BASE + ['tri x 0 0 0 1 0 0 0 1 0'])).encode(),
           ('\n'.join(['# only comments', '   ', ''] + BASE + ['bogus 1'])).encode(), b'', b'\n\n',
           ('\n'.join(BASE + ['tri g 0 0 0 1 0 0 2 0 0'])).encode(), ('\n'.join(BASE + ['point 1 2 3 1 1'])).encode(),
           ('\n'.join(BASE + ['point 1 2 3 1 1 1 extra'])).encode(), ('\n'.join(BASE + ['world 0 0 -1'])).encode()]
    for _ in range(n):
        lines = [l.split(' ') for l in BASE]
        for _ in range(rnd.choice([1, 1, 2])):
            l = rnd.randrange(len(lines))
            f = rnd.randrange(1, len(lines[l]))
            lines[l][f] = rnd.choice(TOKENS + [lines[l][f] + rnd.choice(TOKENS)])
        if rnd.random() < .2:
            l = rnd.randrange(len(lines))
            lines[l].insert(rnd.randrange(1, len(lines[l]) + 1), rnd.choice(TOKENS))
        sep = rnd.choice(['\n', '\n', '\r\n'])
        out.append((sep.join(' '.join(x) for x in lines) + rnd.choice(['', sep])).encode())
    return out


def run(exe, scene, frame):
    p = subprocess.run([exe, scene, frame, '4', '3', '1', '2', '7', '1'], capture_output=True)
    err = [l for l in p.stderr.decode(errors='replace').splitlines() if l.startswith('error:')]
    return p.returncode, err, Path(frame).read_bytes() if p.returncode == 0 else b''


def main():
    ref, cand = sys.argv[1], sys.argv[2]
    args = [arg for arg in sys.argv[3:] if arg != '--parser-only']
    n = int(args[0]) if args else 400
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        scene, fa, fb = (str(Path(tmp) / x) for x in ('s.br', 'a.pfm', 'b.pfm'))
        all_cases = cases(n)
        for i, text in enumerate(all_cases):
            Path(scene).write_bytes(text)
            a, b = run(ref, scene, fa), run(cand, scene, fb)
            if '--parser-only' in sys.argv[3:]:
                a, b = a[:2], b[:2]
            if a != b:
                bad += 1
                print('MISMATCH case', i, repr(text[:200]), a[:2], b[:2])
        missing = run(cand, str(Path(tmp) / 'missing.br'), fb)
        if missing != run(ref, str(Path(tmp) / 'missing.br'), fa):
            bad += 1
            print('MISMATCH missing file')
    ok = sum(1 for t in all_cases)
    print('cases', ok + 1, 'mismatches', bad)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
