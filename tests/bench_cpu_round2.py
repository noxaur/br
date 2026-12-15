"""Paired full-job CPU benchmark (Linux and macOS).

Usage (project root):
  python3 tests/bench_cpu_round2.py OUT REFS SCENES SPP SEEDS THREADS name=executable ...

  OUT      new directory for executables, raw frames and trials.csv
  REFS     directory holding SCENE.br and SCENE.pfm (independent Cycles references)
  SCENES   comma list, e.g. room,offset,dense
  SPP      samples per pixel, or name:spp,... to give variants different counts
  SEEDS    first:count, e.g. 101:8
Pass compiled executables or legacy .cpp sources. Only the latter report compile_ms.
For every scene and seed all variants render back to back, in an order
that rotates with the seed. Every row is one process launch: wall_ms covers
launch, parse, BVH, render and PFM write; peak_rss_kib comes from wait4. Frames
are kept as OUT/frames/VARIANT-SCENE-SEED.pfm.
"""
import csv
import hashlib
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.compute_queue import run_job

FLAGS = ['-O3', '-std=c++17', '-Wall', '-Wextra', '-pthread']


def size(pfm):
    with open(pfm, 'rb') as f:
        f.readline()
        return list(map(int, f.readline().split()))


def main():
    out, refs = Path(sys.argv[1]), Path(sys.argv[2])
    scenes = sys.argv[3].split(',')
    spp_arg, (seed0, nseed), threads = sys.argv[4], map(int, sys.argv[5].split(':')), sys.argv[6]
    variants = dict(a.split('=', 1) for a in sys.argv[7:])
    spp = ({k: v for k, v in (x.split(':') for x in spp_arg.split(','))} if ':' in spp_arg
           else {k: spp_arg for k in variants})
    (out / 'frames').mkdir(parents=True)
    exe, compile_ms = {}, {}
    for name, src in variants.items():
        if Path(src).suffix != '.cpp':
            exe[name] = Path(src).resolve()
            compile_ms[name] = ''
            continue
        exe[name] = out / ('br-' + name)
        times = []
        for _ in range(3):
            exe[name].unlink(missing_ok=True)
            _, elapsed = run_job('cpu', ['c++', *FLAGS, src, '-o', exe[name]], check=True)
            times.append(elapsed * 1000)
        compile_ms[name] = round(statistics.median(times), 1)
        print('compiled', name, compile_ms[name], 'ms', flush=True)
    names = list(variants)
    with open(out / 'trials.csv', 'w', newline='') as fh:
        table = csv.writer(fh, lineterminator='\n')
        table.writerow('scene variant seed spp threads compile_ms wall_ms parse_ms bvh_ms render_ms '
                       'peak_rss_kib frame_sha256'.split())
        for scene in scenes:
            w, h = size(refs / (scene + '.pfm'))
            for seed in range(seed0, seed0 + nseed):
                k = seed % len(names)
                for name in names[k:] + names[:k]:
                    frame = out / 'frames' / ('%s-%s-%d.pfm' % (name, scene, seed))
                    cmd = [exe[name], refs / (scene + '.br'), frame, str(w), str(h), spp[name], '4',
                           str(seed), threads]
                    # rusage=True: run_job also returns the os.wait4 rusage (peak RSS).
                    p, elapsed, ru = run_job('cpu', cmd, rusage=True, stderr=subprocess.PIPE)
                    err = p.stderr.decode()
                    wall = elapsed * 1000
                    if p.returncode:
                        raise SystemExit('%s failed: %s' % (cmd, err))
                    ms = dict(re.findall(r'(parse|bvh|render) ([\d.]+) ms', err))
                    table.writerow([scene, name, seed, spp[name], threads, compile_ms[name], round(wall, 2),
                                    ms['parse'], ms['bvh'], ms['render'], ru.ru_maxrss // 1024 if sys.platform == 'darwin' else ru.ru_maxrss,
                                    hashlib.sha256(frame.read_bytes()).hexdigest()])
                    fh.flush()
            print('done', scene, flush=True)


if __name__ == '__main__':
    main()
