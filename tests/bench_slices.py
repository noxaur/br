"""Paired A/B for Metal sample slicing. Run after make references.

usage: python3 tests/bench_slices.py [BASELINE_EXE]
A = BASELINE_EXE (e.g. an unmodified build/br-metal copy), or build/br-metal with BR_SLICES=1.
B = build/br-metal with automatic slicing. ABBA order per seed, medians of wall and gpu ms.
Accept: B median wall and gpu each <= 0.90*A on room and offset, B deterministic,
B relative L2 within 5% of A, and tests/verify.py passes on B.
"""
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from verify import read, error, check

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from tools.compute_queue import run_job

dest = Path('build')
run_job('cpu',['make','-B','build/br-metal'],check=True)
cand = 'build/br-metal'
base = sys.argv[1] if len(sys.argv)>1 else None
variants = {'A': (base or cand, {} if base else {'BR_SLICES':'1'}), 'B': (cand, {})}
ok = True
with (dest/'slices.csv').open('w') as log:
    table = csv.writer(log,lineterminator='\n')
    table.writerow('scene variant seed slices wall_ms gpu_ms relative_l2'.split())
    def trial(scene, v, seed):
        exe, env = variants[v]
        path = dest/'slices.pfm'
        proc,elapsed = run_job('gpu',[exe,dest/(scene+'.br'),path,'96','72','512','4',str(seed)],
                               env=dict(os.environ,**env),check=True,stderr=subprocess.PIPE,text=True)
        wall = 1000*elapsed
        gpu = float(re.search(r'gpu_ms=([\d.]+)',proc.stderr)[1])
        slices = (re.search(r'slices=(\d+)',proc.stderr) or [0,'-'])[1]
        pixels = read(path)
        l2 = error(pixels,read(dest/(scene+'.pfm')))
        table.writerow([scene,v,seed,slices,round(wall,3),gpu,round(l2,6)])
        log.flush()
        return pixels,wall,gpu,l2
    for scene,seeds in [('room',range(11,19)),('offset',range(31,39))]:
        trial(scene,'A',0); trial(scene,'B',0)  # warm caches
        s = {'A':[], 'B':[]}
        for i,seed in enumerate(seeds):
            for v in ('AB' if i%2==0 else 'BA'):
                s[v].append(trial(scene,v,seed))
        assert trial(scene,'B',seeds[0])[0]==s['B'][0][0], 'B not deterministic'
        med = {v:[statistics.median(x[k] for x in s[v]) for k in (1,2,3)] for v in s}
        ratio = [med['B'][k]/med['A'][k] for k in (0,1)]
        good = ratio[0]<=.90 and ratio[1]<=.90 and med['B'][2]<=med['A'][2]*1.05
        ok &= good
        print(scene,'median wall/gpu/L2 A',[round(x,4) for x in med['A']],'B',[round(x,4) for x in med['B']],
              'B/A wall %.3f gpu %.3f'%tuple(ratio),'PASS' if good else 'FAIL',flush=True)
check(cand)
print('slicing accepted' if ok else 'slicing rejected')
sys.exit(0 if ok else 1)
