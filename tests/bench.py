"""Paired full-process Metal trials. Run after make references."""
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from verify import read, error

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from tools.compute_queue import run_job

dest = Path('build')
_,compile_s = run_job('cpu',['make','-B','build/br-metal'],check=True)
compile_ms = 1000*compile_s
print('host compile ms',compile_ms)
with (dest/'trials.csv').open('w') as log:
    table = csv.writer(log,lineterminator='\n')
    table.writerow('scene variant seed compile_ms wall_ms gpu_ms metal_bytes peak_rss_bytes relative_l2'.split())
    def trial(scene, variant, seed):
        path = dest/'trial.pfm'
        env = dict(os.environ,BR_GROUP=str(variant[0]),BR_BLACK=str(variant[1]))
        proc,elapsed = run_job('gpu',['/usr/bin/time','-l','build/br-metal',dest/(scene+'.br'),path,
                                      '96','72','512','4',str(seed)],env=env,check=True,
                               stderr=subprocess.PIPE,text=True)
        wall = 1000*elapsed
        def get(pattern):
            return re.search(pattern,proc.stderr)[1]
        gpu = float(get(r'gpu_ms=([\d.]+)'))
        pixels = read(path)
        table.writerow([scene,'%s-%s'%variant,seed,round(compile_ms,2),round(wall,3),gpu,
                        get(r'allocated=(\d+)'),get(r'(\d+)\s+maximum resident set size'),
                        round(error(pixels,read(dest/(scene+'.pfm'))),6)])
        log.flush()
        return pixels,wall,gpu

    def compare(scene,a,b,seeds):
        samples={a:[],b:[]}
        for i,seed in enumerate(seeds):
            paired=[]
            for v in ([a,b] if i%2==0 else [b,a]):
                pixels,wall,gpu=trial(scene,v,seed)
                paired.append(pixels)
                samples[v].append((wall,gpu))
            assert paired[0]==paired[1]
        med={v:tuple(round(statistics.median(x),3) for x in zip(*vals))
             for v,vals in samples.items()}
        print(scene,'wall, gpu ms',med,flush=True)
        return b if all(y<x*.98 for x,y in zip(med[a],med[b])) else a

    base=(64,0)
    trial('room',base,0)
    winner=compare('room',base,(64,1),range(11,19))
    for group in [32,128,256]:
        winner=compare('room',winner,(group,winner[1]),range(11,19))
    if winner==base:
        compare('offset',base,(64,1),range(31,39))
    else:
        winner=compare('offset',base,winner,range(31,39))
    print('validated choice',winner)
