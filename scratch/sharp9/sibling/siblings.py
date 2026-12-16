"""Run with python3 -I siblings.py /path/to/br-gpu /path/to/1f3637c/scratch/sharp_steel.
Only public single-light cases. Compare unchanged lanes as raw float bits.
"""
import sys,subprocess as sp,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
import overflow_props as p
def render(root,c,g,i,mask):
 src=p.scene(c,1.)
 t=src.splitlines()
 a=t[-1].split()
 for ch in range(3):
  if mask & (1<<ch):
   a[-3+ch]=str(float(a[-3+ch])*5e37)
 t[-1]=' '.join(a)
 scene=root/'in.br'
 out=root/'out.pfm'
 scene.write_text('\n'.join(t)+'\n')
 out.unlink(missing_ok=True)
 args=[sys.argv[1]]+(['--grouped-lights'] if g else [])+['--fp64-accum']+([] if i<0 else ['--sample-range',str(i),'16'])
 sp.run(args+[str(scene),str(out),str(p.W),str(p.H),str(16 if i<0 else 1),'2','20261217'],stdout=sp.DEVNULL,stderr=sp.DEVNULL,check=True,timeout=30)
 header,shape,scale,raw=out.read_bytes().split(b'\n',3)
 assert header==b'PF' and list(map(int,shape.split()))==[p.W,p.H] and float(scale)==-1 and len(raw)==12*p.W*p.H
 return raw

def check(root):
 failures=0
 for c in p.cases():
  for g in [False,True]:
   baseline={}
   for mask in range(1,7):
    drift=[0,0]
    errors=0
    for i in (range(-1,16) if c['name']=='rect/r0.100' and mask==1 else [-1]):
     if i not in baseline:
      baseline[i]=render(root,c,g,i,0)
     x,y=baseline[i],render(root,c,g,i,mask)
     for k in range(3):
      if mask & (1<<k):
       n=p.classify(memoryview(x).cast('f')[k::3],memoryview(y).cast('f')[k::3],5e37)
       errors+=sum(n[key] for key in ('nan','nan_base','bad_finite','want_inf_got_finite','want_finite_got_inf'))
      else:
       drift[int(i>=0)]+=sum(u!=v for u,v in zip(memoryview(x).cast('I')[k::3],memoryview(y).cast('I')[k::3]))
    fail=bool(sum(drift)+errors)
    failures+=int(fail)
    print('FAIL' if fail else 'ok',c['name'],g,mask,'sibling bits',drift,'scale faults',errors,flush=True)
 return failures

if __name__=='__main__':
 assert sys.byteorder=='little'
 with tempfile.TemporaryDirectory() as tmp:
  sys.exit(int(check(Path(tmp))!=0))
