"""Replay public x translations and tilt tests using the renderer CLI only.
Use --controls to point to scratch/sharp_steel from scratch pin 1f3637c.
"""
import argparse
import math
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

def rotate(text,c,s):
 out=[]
 for line in text.splitlines():
  w=line.split()
  for j in {'tri':(2,5,8),'camera':(1,4,7),'area':(1,4,7)}.get(w[0],()):
   y,z=map(float,w[j+1:j+3]);w[j+1:j+3]=[str(c*y-s*z),str(s*y+c*z)]
  out.append(' '.join(w))
 return '\n'.join(out)+'\n'

def move(src,shift):
 lines=[]
 for line in src.splitlines():
  v=line.split()
  for j in {'camera':(1,4),'tri':(2,5,8),'area':(1,)}.get(v[0],()):
   v[j]=str(float(v[j])+shift)
  lines.append(' '.join(v))
 return '\n'.join(lines)+'\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--controls', type=Path, required=True)
    ap.add_argument('--renderer', required=True)
    ap.add_argument('--seed', type=int, default=100671738)
    ap.add_argument('--spp', type=int, default=64)
    args = ap.parse_args()
    sys.path.insert(0, str(args.controls.resolve()))
    import residue_controls as R
    import edge_controls as E

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / 'panel.br'
        frame = Path(td) / 'panel.pfm'

        def render(scene):
            path.write_text(scene)
            frame.unlink(missing_ok=True)
            subprocess.run([*shlex.split(args.renderer),str(path),str(frame),'192','256',str(args.spp),'2',str(args.seed)],
                           check=True,timeout=60,stdout=subprocess.DEVNULL)
            magic,dim,scale,data=frame.read_bytes().split(b'\n',3)
            if magic != b'PF' or dim.split()!=[b'192',b'256'] or float(scale)!=-1:
                raise ValueError('unexpected frame')
            rgb=struct.unpack('<147456f',data)
            if not all(map(math.isfinite,rgb)):
                raise ValueError('nonfinite pixel')
            return rgb

        clear=dict(E.scenes())['clear']
        for rough in ('0.001','0.05'):
            src=clear.replace('principled 1 0.001','principled 1 '+rough)
            base=render(src)
            for shift in (128,65536,4194304):
                img=render(move(src,shift))
                print('lamp',rough,shift,'E ratio',sum(img)/sum(base),'relL1',
                      sum(abs(a-b) for a,b in zip(base,img))/sum(base),flush=True)
        for c,s in [(1.,0.),(.8,.6),(.6,-.8),(math.sqrt(.5),math.sqrt(.5))]:
            for shift in (0,65536,4194304):
                for kind in (('clear','before','behind') if shift==4194304 else ('clear',)):
                    src=R.scene(next(t for t in R.cases() if t['name']==f'stress/{shift}/{kind}'))
                    single=src.splitlines()
                    single[3:5]=[f'tri floor {shift-40} -20 0 {shift+40} -20 0 {shift} 40 0']
                    pair=[sum(render(rotate(t,c,s)))/3 for t in (src,'\n'.join(single)+'\n')]
                    print('receiver',c,s,shift,kind,'two/one energies',*pair,flush=True)

if __name__ == '__main__':
    main()
