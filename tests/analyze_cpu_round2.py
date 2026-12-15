"""Summarise bench_cpu_round2.py trials: cost, quality, bias and pixel identity.

Usage: python3 tests/analyze_cpu_round2.py OUT REFS [BASE_VARIANT]

Per scene and variant it prints medians of the full-job costs, the median
per-seed wall ratio against BASE_VARIANT (default: first variant in the CSV)
with the win count, and quality measured on linear RGB:
  relL2     mean relative L2 of single frames against the Cycles reference
  noise     relative RMS standard deviation of one frame, from the variance
            across seeds (independent of the reference)
  meanL2    relative L2 of the seed-averaged frame against the reference
  bias_r    sum (mean_v - mean_base)^2 / sum (var_v + var_base)/K; close to 1
            when the variant and BASE have the same expected image
  eff       (noise_base^2 * render_base) / (noise^2 * render): render-time
            efficiency at matched noise, >1 is better
  same      frames bit-identical to BASE for the same seed
Requires numpy.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'PF'
        w, h = map(int, f.readline().split())
        assert float(f.readline()) == -1
        a = np.frombuffer(f.read(), dtype='<f4').astype(np.float64)
    assert a.size == w * h * 3 and np.isfinite(a).all() and (a >= 0).all()
    return a


def main():
    out, refs = Path(sys.argv[1]), Path(sys.argv[2])
    rows = list(csv.DictReader(open(out / 'trials.csv')))
    variants = list(dict.fromkeys(r['variant'] for r in rows))
    base = sys.argv[3] if len(sys.argv) > 3 else variants[0]
    by = defaultdict(list)
    for r in rows:
        by[r['scene'], r['variant']].append(r)
    for scene in dict.fromkeys(r['scene'] for r in rows):
        ref = read(refs / (scene + '.pfm'))
        rn = np.sqrt((ref ** 2).sum())
        stats = {}
        for v in variants:
            rs = sorted(by[scene, v], key=lambda r: int(r['seed']))
            frames = np.stack([read(out / 'frames' / ('%s-%s-%s.pfm' % (v, scene, r['seed']))) for r in rs])
            mean, var = frames.mean(0), frames.var(0, ddof=1)
            stats[v] = dict(rows=rs, mean=mean, var=var, k=len(rs),
                            noise=np.sqrt(var.sum()) / rn,
                            relL2=np.mean([np.sqrt(((f - ref) ** 2).sum()) / rn for f in frames]),
                            meanL2=np.sqrt(((mean - ref) ** 2).sum()) / rn,
                            render=statistics.median(float(r['render_ms']) for r in rs))
        b = stats[base]
        bseed = {r['seed']: r for r in b['rows']}
        print('\n== %s (base %s)' % (scene, base))
        print('%-8s %5s %4s %7s %8s %7s %7s %8s %9s %11s %8s %8s %8s %8s %7s %6s %5s' % (
            'variant', 'spp', 'n', 'cmp_ms', 'wall_ms', 'parse', 'bvh', 'render', 'rss_MiB',
            'wall_ratio', 'relL2', 'noise', 'meanL2', 'bias_r', 'eff', 'wins', 'same'))
        for v in variants:
            s, rs = stats[v], stats[v]['rows']
            med = lambda k: statistics.median(float(r[k]) for r in rs)
            ratios = [float(r['wall_ms']) / float(bseed[r['seed']]['wall_ms']) for r in rs if r['seed'] in bseed]
            wins = sum(x < 1 for x in ratios)
            same = sum(r['frame_sha256'] == bseed[r['seed']]['frame_sha256'] for r in rs if r['seed'] in bseed)
            k = min(s['k'], b['k'])
            den = ((s['var'] / s['k']) + (b['var'] / b['k'])).sum()
            bias_r = ((s['mean'] - b['mean']) ** 2).sum() / den if den > 0 else float('nan')
            eff = (b['noise'] ** 2 * b['render']) / (s['noise'] ** 2 * s['render'])
            print('%-8s %5s %4d %7s %8.1f %7.1f %7.1f %8.1f %9.1f %11.3f %8.5f %8.5f %8.5f %8.3f %7.2f %3d/%-2d %2d/%d' % (
                v, rs[0]['spp'], len(rs), rs[0]['compile_ms'], med('wall_ms'), med('parse_ms'), med('bvh_ms'),
                med('render_ms'), med('peak_rss_kib') / 1024, statistics.median(ratios), s['relL2'], s['noise'],
                s['meanL2'], bias_r, eff, wins, len(ratios), same, k))


if __name__ == '__main__':
    main()
