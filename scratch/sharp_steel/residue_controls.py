"""Diagnostic public scenes. Run like segment_controls.py, with --only residue or stress."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segment_controls as S

C, O, P = S.C, S.O, S.P


def cases():
    template = next(O.cases())
    for kind in ('original', 'one', 'flip', 'overlap', 'wide', 'far', 'single_bounce'):
        yield dict(template, name='residue/'+kind, group='residue', kind=kind,
                   test='before', scale=1., move=False, depth=1 if kind == 'single_bounce' else 2)
    for shift in (0, 128, 1024, 65536, 4194304):
        for kind in ('clear', 'before', 'halfway', 'behind'):
            yield dict(template, name=f'stress/{shift}/{kind}', group='stress', kind=kind,
                       test='clear', scale=1., move=False, shift=shift)


def scene(c):
    kind = c['kind']
    lines = S.scene(c).splitlines()
    if kind in ('original', 'single_bounce'):
        return '\n'.join(lines)+'\n'
    shift = c.get('shift', 0)
    if c['group'] == 'stress':
        # Translate perpendicular to the blocker normal. All blocker/light y and z values stay fixed.
        # The wide axis keeps the screen vertices distinct even when x spacing reaches 0.5.
        for i,line in enumerate(lines):
            v = line.split()
            if v[0] == 'area':
                v[4] = '-8'
                v[-3:] = [str(float(k)*8/P.length(c["u"])) for k in v[-3:]]
            for j in {'camera':(1,4), 'area':(1,), 'tri':(2,5,8)}.get(v[0], ()):
                v[j] = str(float(v[j])+shift)
            lines[i] = ' '.join(v)
        if kind == 'clear':
            return '\n'.join(lines)+'\n'
        lines.append('mat screen 0 0 0')
    else:
        lines = lines[:-2]
    z, y = .2, math.sqrt(.96)
    length = {'far':2.49, 'halfway':1.25, 'behind':2.50005}.get(kind,2.49995)
    def vertex(x,h):
        return P.fmt((x+shift,length*y-z*h,length*z+y*h))
    def tri(a,b,d):
        lines.append('tri screen '+' '.join(vertex(*p) for p in (a,b,d)))
    if kind == 'one':
        tri((-.2,-.1),(.2,-.1),(0,.2))
    elif kind == 'flip':
        tri((-.1,-.1),(.1,-.1),(-.1,.1))
        tri((.1,-.1),(.1,.1),(-.1,.1))
    else:
        w = 8 if c['group']=='stress' else .1
        h = .5 if kind=='wide' else .1
        a,b,d,e = (-w,-h),(w,-h),(w,h),(-w,h)
        tri(a,b,d)
        tri(a,d,e)
        if kind == 'overlap':
            tri(a,b,e)
            tri(b,d,e)
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    C.cases, C.scene_text = cases, scene
    C.main()
