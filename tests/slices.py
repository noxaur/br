"""Focused checks for Metal sample slicing. Needs no references; run from the repo root.

usage: python3 tests/slices.py [EXE [BASE_EXE]]
EXE defaults to build/br-metal. BASE_EXE, if given, is an unsliced build (e.g. a copy of the
pre-slicing br-metal); BR_SLICES=1 and one-slice jobs must then match it bit for bit.
"""
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from verify import read

exe = sys.argv[1] if len(sys.argv)>1 else 'build/br-metal'
base = sys.argv[2] if len(sys.argv)>2 else None
scene = 'tests/plane.br'
scratch = tempfile.TemporaryDirectory()
temp = Path(scratch.name)


def run(w, h, spp, depth=1, seed=37, exe=exe, **env):
    out = temp/'s.pfm'
    proc = subprocess.run([exe,scene,out,str(w),str(h),str(spp),str(depth),str(seed)],
                          env=dict(os.environ,**env),stderr=subprocess.PIPE,text=True)
    assert proc.returncode==0, proc.stderr
    m = re.search(r'slices=(\d+)',proc.stderr)
    return (int(m[1]) if m else None), out.read_bytes()


def expected(w, h, spp):
    s = 1
    while s<64 and 2*s<=spp and w*h*s<1<<17:
        s *= 2
    return s


# Auto count: power of two, never above spp (including non-powers), grid stays below 2^18 threads.
for w,h,spp in [(1,1,1),(1,1,2),(1,1,3),(1,1,5),(1,1,63),(1,1,64),(1,1,1000),(33,33,7),
                (33,33,100),(96,72,512),(363,361,2),(400,400,2),(640,480,2)]:
    slices,_ = run(w,h,spp)
    assert slices==expected(w,h,spp), (w,h,spp,slices)
    assert slices<=spp and slices&(slices-1)==0 and (slices==1 or w*h*slices<1<<18), (w,h,spp,slices)

# BR_SLICES=1 is the only accepted override; anything else is rejected before rendering.
assert run(33,33,64,BR_SLICES='1')[0]==1
for bad in ['0','2','64','65','x','']:
    proc = subprocess.run([exe,scene,temp/'s.pfm','33','33','64','1','37'],
                          env=dict(os.environ,BR_SLICES=bad),capture_output=True)
    assert proc.returncode>0, bad

# One slice reproduces the unsliced kernel exactly.
if base:
    for spp,env in [(64,{'BR_SLICES':'1'}),(1,{})]:
        assert run(33,33,spp,**env)[1]==run(33,33,spp,exe=base)[1], (spp,env)

# Uneven splits (spp not a multiple of slices) still weight every sample by 1/spp: plane center is analytic.
for spp in [3,5,7,100]:
    slices,_ = run(33,33,spp)
    assert spp%slices, (spp,slices)
    rgb = read(temp/'s.pfm',33,33)
    center = len(rgb)//2-1
    for i,world in enumerate([.2,.4,.8]):
        assert abs(rgb[center+i]-.5*(world+1/math.pi)) < .002, (spp,i,rgb[center+i])

# Sliced output is deterministic and independent of threadgroup size.
ref = run(96,72,64,depth=4)[1]
for group in ['32','64','256']:
    assert run(96,72,64,depth=4,BR_GROUP=group)[1]==ref, group
print(exe,'slices ok')
