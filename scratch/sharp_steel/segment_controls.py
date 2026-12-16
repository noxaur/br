"""Additional public CLI controls for panel visibility. Same render arguments as origin_controls.py."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import origin_controls as O

C, P, D = O.C, O.P, O.D


def cases():
    template = next(O.cases())
    for scale in (.01, 1., 10.):
        for name in ("clear", "grazing", "grazing_contact", "thin", "sealed"):
            yield dict(template, name=f"translated/{name}/{scale}", test=name, scale=scale, move=True)
        for name in ("before", "at", "behind"):
            yield dict(template, name=f"endpoint/{name}/{scale}", test=name, scale=scale, move=False)
        yield dict(template, name=f"contact/grazing/{scale}", test="grazing_contact", scale=scale, move=False)


def scene(c):
    test, scale = c["test"], c["scale"]
    endpoint = test in ("before", "at", "behind")
    base = "clear" if endpoint else "grazing" if test == "grazing_contact" else test
    lines = O.scene(dict(c, test=base)).splitlines()
    if endpoint or test == "grazing_contact":
        lines.append("mat screen 0 0 0")
        if endpoint:
            # Opaque plane parallel to the analytic panel. Only the upstream one can occlude it.
            z, y = .2, math.sqrt(.96)
            length = 2.5 + dict(before=-.00005, at=0., behind=.00005)[test]
            points = [(x, length*y-z*h, length*z+y*h) for x,h in
                      ((-.1,-.1),(.1,-.1),(.1,.1),(-.1,.1))]
        else:
            # Vertical half-screen touching the receiver on the reflected side.
            points = [(x, 1., h) for x,h in ((0,0),(2,0),(2,1),(0,1))]
        a,b,d,e = [P.fmt(P.mul(p,scale)) for p in points]
        lines += [f"tri screen {a} {b} {d}", f"tri screen {a} {d} {e}"]
    if c["move"]:
        # Rigid transform of every position, with rotation only on directions and light axes.
        theta = math.radians(31)
        co, si = math.cos(theta), math.sin(theta)
        for i,line in enumerate(lines):
            v = line.split()
            for j in {"camera": (1,4,7), "tri": (2,5,8), "area": (1,4,7)}.get(v[0], ()):
                x,y,z = map(float,v[j:j+3])
                p = (co*x-si*z, y, si*x+co*z)
                if v[0] == "tri" or j == 1 or (v[0] == "camera" and j == 4):
                    p = P.add(p, P.mul((32.,-16.,8.),scale))
                v[j:j+3] = [format(n, ".17g") for n in p]
            lines[i] = " ".join(v)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    C.cases, C.scene_text = cases, scene
    C.main()
