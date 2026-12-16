"""Output checks for Metal sample slicing. Needs no references; run from the repo root.

usage: python3 tests/slices.py [EXE [BASE_EXE]]
EXE defaults to build/br-metal. BASE_EXE, if given, is an unsliced build (e.g. a copy of the
pre-slicing br-metal); BR_SLICES=1 and one-sample jobs must then match it bit for bit.

Only the shipped CLI and its documented switches are used: BR_SLICES=1 (the one accepted
override, README) and BR_GROUP (threadgroup size, results/README). The frames come from a
generated scene whose every pixel has an analytic bound, so the checks don't depend on how
many slices a job gets. Other executables (build/br, build/br-cuda) ignore both switches;
they run every check except the override rejection, which is Metal's alone.

On failure the generated scenes are kept and the message names the case and the command
that replays it.
"""
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from verify import read

exe = sys.argv[1] if len(sys.argv)>1 else 'build/br-metal'
base = sys.argv[2] if len(sys.argv)>2 else None
metal = Path(exe).name=='br-metal'
# Ambient overrides must not turn the default render into its own control.
environment = {k:v for k,v in os.environ.items() if not k.startswith('BR_')}
temp = Path(tempfile.mkdtemp(prefix='br-slices-'))

# Camera looking obliquely down at a diffuse half-plane z=0, lit by a close point light and a
# constant sky. The half-plane edge crosses the frame, so pixels see plane, sky or both. Nothing
# can occlude the plane and bounces leave into the sky, so at any depth a ray through image point
# (u,v) returns exactly radiance(u,v): albedo*world + albedo/pi * I cos/r^2 on the plane, world off it.
EYE, TARGET, UP, FOV = (.3,-1.2,3.), (0.,.2,0.), (0.,1.,0.), 40.
WORLD, ALBEDO = (.2,.4,.8), (.6,.5,.4)
LIGHT, POWER = (.4,-.2,.8), (3.,2.,1.5)
EDGE = (.3,.4)  # plane covers y < .3 x + .4 (one triangle; its other edges lie far out of view)
FAR = 60.
fmt = lambda v: ' '.join(map(repr,v))
analytic = temp/'analytic.br'
analytic.write_text(f'camera {fmt(EYE)} {fmt(TARGET)} {fmt(UP)} {FOV}\nworld {fmt(WORLD)}\n'
                    f'mat m {fmt(ALBEDO)}\n'
                    f'tri m {-FAR} {EDGE[0]*-FAR+EDGE[1]} 0 {FAR} {EDGE[0]*FAR+EDGE[1]} 0 0 {-3*FAR} 0\n'
                    f'point {fmt(LIGHT)} {fmt(POWER)}\n')
# Same view plus a tilted diffuse blocker: depth-4 transport with occlusion, for exact replays.
blocked = temp/'blocked.br'
blocked.write_text(analytic.read_text()+'mat r 0.8 0.2 0.1\ntri r -.6 -.4 0 .2 -.5 .9 .1 .5 .3\n')


def sub(a, b): return [x-y for x,y in zip(a,b)]
def dot(a, b): return sum(x*y for x,y in zip(a,b))
def unit(a): return [x/math.sqrt(dot(a,a)) for x in a]
def cross(a, b): return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
FW = unit(sub(TARGET,EYE))
RIGHT = unit(cross(FW,UP))
UPV = cross(RIGHT,FW)


def radiance(w, h, x, y):
    """Exact radiance (rgb) through image point (x,y) in pixel units, y down from the top."""
    th = math.tan(FOV*math.pi/360)
    px, py = (2*x/w-1)*th*w/h, (1-2*y/h)*th
    d = [f+r*px+u*py for f,r,u in zip(FW,RIGHT,UPV)]
    t = -EYE[2]/d[2]
    p = [e+t*c for e,c in zip(EYE,d)]
    if t<=0 or p[1]>=EDGE[0]*p[0]+EDGE[1]:
        return WORLD
    l = sub(LIGHT,p)
    r2 = dot(l,l)
    return [a*s+a/math.pi*i*l[2]/r2**1.5 for a,s,i in zip(ALBEDO,WORLD,POWER)]


def bounds(w, h):
    """Per pixel and channel (low, high): the range of radiance over the pixel square, with slack
    for extrema between lattice points and float32 rendering."""
    k = max(1, math.ceil(48/max(w,h)))
    lattice = [[radiance(w,h,i/k,j/k) for i in range(k*w+1)] for j in range(k*h+1)]
    out = []
    for y in reversed(range(h)):  # PFM rows run bottom to top
        for x in range(w):
            pts = [lattice[j][i] for j in range(k*y,k*y+k+1) for i in range(k*x,k*x+k+1)]
            if any(p is WORLD for p in pts) and not all(p is WORLD for p in pts):
                # The plane edge crosses this pixel: its plane part can hold extrema the
                # lattice misses, so sample it finely.
                pts += [radiance(w,h,x+i/16,y+j/16) for j in range(17) for i in range(17)]
            for c in range(3):
                lo, hi = min(p[c] for p in pts), max(p[c] for p in pts)
                slack = .25*(hi-lo)+2e-4*hi+1e-5
                out.append((lo-slack,hi+slack))
    return out


def fail(case, message):
    print(f'slices: {case.label}: {message}\n  replay: {case.replay()}\n  scenes kept in {temp}',
          file=sys.stderr)
    sys.exit(1)


class Case:
    def __init__(self, w, h, spp, depth=1, seed=37, scene=analytic, exe=exe, **env):
        self.w, self.h, self.spp, self.depth, self.seed, self.scene, self.exe, self.env = \
            w, h, spp, depth, seed, scene, exe, env
        tags = ' '.join(f'{k}={v!r}' for k,v in env.items()) or 'auto'
        self.label = f'{Path(exe).name} {Path(scene).stem} {w}x{h} spp={spp} depth={depth} seed={seed} {tags}'
        self.out = temp/'out.pfm'

    def command(self):
        return [self.exe,str(self.scene),str(self.out),*map(str,(self.w,self.h,self.spp,self.depth,self.seed))]

    def replay(self):
        return 'env -u BR_SLICES -u BR_GROUP -u BR_ACCEL ' + ' '.join([*(f'{k}={shlex.quote(v)}' for k,v in self.env.items()),*map(shlex.quote,self.command())])

    def run(self):
        self.out.unlink(missing_ok=True)
        proc = subprocess.run(self.command(),env=dict(environment,**self.env),capture_output=True,text=True)
        if proc.returncode:
            fail(self,f'exit {proc.returncode}: {proc.stderr.strip()[-300:]}')
        data = self.out.read_bytes()
        try:
            return data, read(self.out,self.w,self.h)
        except AssertionError:
            fail(self,'output is not a finite non-negative PFM of the requested size')


def compare(case, rgb, other, ref, exact):
    bad = [i for i,(a,b) in enumerate(zip(rgb,ref))
           if (a!=b if exact else abs(a-b) > 2e-6+2e-5*max(abs(a),abs(b)))]
    if bad:
        i = bad[0]
        fail(case,f'{len(bad)} values differ {"" if exact else "beyond rounding "}from {other.label}; '
                  f'first pixel {i//3} channel {i%3}: {rgb[i]} vs {ref[i]}; replay that with: {other.replay()}')


# Every old edge resolution and sample count: sample-count edges (1, 2, 3, 5, 63, 64, 1000 spp),
# uneven splits, grid-size limits around 2^17 and 2^18 pixel-samples, and the analytic center
# frame. Each must stay within the per-pixel analytic bounds (a lost, doubled or misweighted
# sample, or a partial sum written to the wrong pixel, leaves them) and match BR_SLICES=1, which
# uses the same sample indices, up to the rounding of summation order.
CASES = [(1,1,1),(1,1,2),(1,1,3),(1,1,5),(1,1,63),(1,1,64),(1,1,1000),(33,33,7),(33,33,100),
         (96,72,512),(363,361,2),(400,400,2),(640,480,2),(33,33,3),(33,33,5),(33,33,64)]
span = 0
for w,h,spp in CASES:
    auto = Case(w,h,spp)
    data, rgb = auto.run()
    lim = bounds(w,h)
    bad = [i for i,(v,(lo,hi)) in enumerate(zip(rgb,lim)) if not lo<=v<=hi]
    if bad:
        i = bad[0]
        fail(auto,f'{len(bad)} values outside analytic bounds; first pixel {i//3} channel {i%3}: '
                  f'{rgb[i]} not in [{lim[i][0]:.6g}, {lim[i][1]:.6g}]')
    one = Case(w,h,spp,BR_SLICES='1')
    one_data, one_rgb = one.run()
    compare(auto,rgb,one,one_rgb,exact=spp==1)
    if base:
        ref = Case(w,h,spp,exe=base)
        ref_data = ref.run()[0]
        if one_data!=ref_data:
            fail(one,f'differs from the unsliced build; replay that with: {ref.replay()}')
        if spp==1 and data!=ref_data:
            fail(auto,f'one-sample job differs from the unsliced build; replay that with: {ref.replay()}')
    # Nonvacuity: the frame has structure, and the bounds reject it moved by one pixel.
    if w*h>=33*33:
        lum = rgb[0::3]
        span = max(span,max(lum)-min(lum))
        shifted = sum(not lo<=v<=hi for v,(lo,hi) in zip(rgb[3:],lim[:-3]))
        if shifted < len(rgb)//20:
            fail(auto,f'bounds too loose: only {shifted} values reject a one-pixel shift')
if span < .3:
    fail(Case(33,33,64),f'frames are nearly flat (red range {span:.3g})')

# Keep the tight center-pixel test for uneven sample counts. At the origin
# the point light contributes 4 / 2**2 and the sky contributes WORLD.
plane = Path('tests/plane.br')
for spp in (3,5,7,100):
    case = Case(33,33,spp,scene=plane)
    _, rgb = case.run()
    center = 3*(16*33+16)
    for i,sky in enumerate((.2,.4,.8)):
        expected = .5*(sky+1/math.pi)
        if abs(rgb[center+i]-expected) >= .002:
            fail(case,f'center channel {i}: {rgb[center+i]} expected {expected} within .002')

if base:
    for spp,env in [(64,{'BR_SLICES':'1'}),(1,{})]:
        case = Case(33,33,spp,scene=plane,**env)
        ref = Case(33,33,spp,scene=plane,exe=base)
        if case.run()[0]!=ref.run()[0]:
            fail(case,f'plane differs from the unsliced build, replay with {ref.replay()}')

# Exact replays: same job, same bytes; independent of threadgroup size. Sliced-size jobs with
# occlusion and depth-4 transport, so the frames carry real noise; a different seed must move them.
for w,h,spp,depth in [(1,1,1000,1),(33,33,100,4),(96,72,64,4)]:
    ref = Case(w,h,spp,depth,scene=blocked)
    data = ref.run()[0]
    if Case(w,h,spp,depth,scene=blocked).run()[0]!=data:
        fail(ref,'repeat run differs')
    if Case(w,h,spp,depth,seed=38,scene=blocked).run()[0]==data:
        fail(ref,'seed 38 gives the same bytes as seed 37 (replay check would be vacuous)')
    for group in ['32','64','256']:
        case = Case(w,h,spp,depth,scene=blocked,BR_GROUP=group)
        if case.run()[0]!=data:
            fail(case,'differs from the default threadgroup size')

# BR_SLICES=1 is the only accepted override; anything else is rejected before any output.
if metal:
    for bad in ['0','2','64','65','x','']:
        case = Case(33,33,64,BR_SLICES=bad)
        case.out.unlink(missing_ok=True)
        proc = subprocess.run(case.command(),env=dict(environment,**case.env),capture_output=True)
        if proc.returncode<=0:
            fail(case,f'accepted (exit {proc.returncode})')
        if case.out.exists():
            fail(case,'rejected but still wrote a frame')

shutil.rmtree(temp)
print(exe,'slices ok')
