"""Check linear RGB, visibility, indirect transport and Cycles agreement."""
from pathlib import Path
import array
import math
import subprocess
import sys


def read(path, w=96, h=72):
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'PF'
        assert list(map(int, f.readline().split())) == [w,h]
        assert float(f.readline()) == -1
        rgb = array.array('f', f.read())
    assert len(rgb) == w*h*3 and all(math.isfinite(v) and v>=0 for v in rgb)
    return rgb


def error(rgb, ref):
    return math.sqrt(sum((x-y)**2 for x,y in zip(rgb,ref))/sum(y*y for y in ref))


def check(exe):
    path = Path('build') / (Path(exe).name+'.pfm')
    def run(scene, depth, spp=128, size=(96,72)):
        subprocess.run([exe,scene,path,*map(str,size),str(spp),str(depth),'37'],check=True)
        return read(path,*size)
    rgb = run('tests/plane.br',1,64,(33,33))
    center = len(rgb)//2-1
    for i,world in enumerate([.2,.4,.8]):
        assert abs(rgb[center+i]-.5*(world+1/math.pi)) < .002
    for name in ['room','offset']:
        scene = 'build/'+name+'.br'
        ref = read('build/'+name+'.pfm')
        direct = run(scene,1,16)
        assert direct == run(scene,1,16)
        rgb = run(scene,4)
        nrmse = error(rgb,ref)
        print(exe,name,'relative L2',round(nrmse,5),flush=True)
        assert nrmse < .085
        assert error(direct,ref) > nrmse*2
        # Count gray surfaces receiving reflected red light, away from red paint.
        bleed = sum(direct[i]>.04 and abs(direct[i]-direct[i+1])<.001
                    and rgb[i]-rgb[i+1]>.025 and ref[i]-ref[i+1]>.025
                    for i in range(0,len(rgb),3))
        assert bleed>30, bleed
        if name=='room':
            # Floor behind the block, and adjacent unobstructed floor.
            for x,y,lit in [(69,20,False),(36,20,True)]:
                v=direct[3*(y*96+x)]
                assert (v>.04)==lit,(x,y,v)


if __name__=='__main__':
    for exe in sys.argv[1:] or ['build/br']:
        check(exe)
