"""Compare terminal-ray elimination with the generic CPU integrator on macOS."""
import csv
from pathlib import Path
import re
import statistics
import shutil
import subprocess
import sys
from verify import read, error

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from tools.compute_queue import run_job

build = Path('build')
compile_ms = {}
for name,flags in [('base',['--features','trace-black']),('skip',[])]:
    _,elapsed = run_job('cpu',['cargo','build','--release','--locked','--bin','br','--target-dir','target',*flags],check=True)
    shutil.copy2('target/release/br',build/name)
    compile_ms[name] = round(elapsed*1000,2)
with open(build/'cpu.csv','w') as f:
    table = csv.writer(f,lineterminator='\n')
    table.writerow('scene variant seed compile_ms wall_ms render_ms peak_rss_bytes relative_l2'.split())
    for scene,first in [('room',11),('offset',31)]:
        times = {'base':[], 'skip':[]}
        for seed in range(first,first+8):
            pair = []
            for name in (['base','skip'] if seed%2 else ['skip','base']):
                frame = build/'cpu.pfm'
                proc,elapsed = run_job('cpu',['/usr/bin/time','-l',build/name,build/(scene+'.br'),frame,
                                              '96','72','256','1',str(seed),'4'],check=True,
                                       stderr=subprocess.PIPE,text=True)
                ms = round(elapsed*1000,3)
                times[name].append(ms)
                pixels = read(frame)
                pair.append(pixels)
                table.writerow([scene,name,seed,compile_ms[name],ms,
                                re.search(r'render ([\d.]+)',proc.stderr)[1],
                                re.search(r'(\d+)\s+maximum resident set size',proc.stderr)[1],
                                round(error(pixels,read(build/(scene+'.pfm'))),6)])
            assert pair[0]==pair[1]
        print(scene,{k:statistics.median(v) for k,v in times.items()})
