"""Public contact diagnostics using the origin_controls render CLI."""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import origin_controls as O

C, P = O.C, O.P


def cases():
    template = next(O.cases())
    for test in ("clear", "grazing", "sealed", "grazing_sealed"):
        for layout in ("single", "grid", "rotated", "translated"):
            yield dict(template, name=f"{test}/{layout}", test=test, scale=.1, layout=layout)
    for layout in ("reorder", "lower", "gap", "forward", "back"):
        yield dict(template, name=f"sealed/{layout}", test="sealed", scale=.1, layout=layout)


def scene(c):
    lines = O.scene(c).splitlines()
    layout = c["layout"]
    if layout == "reorder":
        return "\n".join(lines[:3] + lines[5:] + lines[3:5])+"\n"
    if layout in ("lower", "gap"):
        for i in (-1,-2):
            v = lines[i].split()
            for j in (4,7,10):
                if float(v[j]) == 0:
                    v[j] = "-0.01" if layout == "lower" else "0.0001"
            lines[i] = " ".join(v)
    if layout in ("forward", "back"):
        v = lines[0].split()
        for j in (2,5):
            v[j] = str(float(v[j]) + (1 if layout=="forward" else -1)*.0001)
        lines[0] = " ".join(v)
    if layout == "single":
        lines[3:5] = ["tri floor -4 -3 0 4 -3 0 0 5 0"]
    if layout in ("grid", "rotated", "translated"):
        # A flat receiver with many adjacent faces through the central highlight.
        grid = []
        edges = [-2.] + [j*.0125 for j in range(-4,5)] + [2.]
        for x0,x1 in zip(edges,edges[1:]):
            for y0,y1 in zip(edges,edges[1:]):
                a,b,d,e = [P.fmt((x,y,0)) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))]
                grid += [f"tri floor {a} {b} {d}", f"tri floor {a} {d} {e}"]
        lines[3:5] = grid
    if layout in ("rotated", "translated"):
        co,si = math.cos(.53), math.sin(.53)
        for i,line in enumerate(lines):
            v = line.split()
            for j in {"camera":(1,4,7), "tri":(2,5,8), "area":(1,4,7)}.get(v[0], ()):
                x,y,z = map(float,v[j:j+3])
                p = (x,co*y-si*z,si*y+co*z)
                if layout=="translated" and (j==1 or v[0]=="tri" or (v[0]=="camera" and j==4)):
                    p = P.add(p, (3.2,-1.6,.8))
                v[j:j+3] = [format(n, ".17g") for n in p]
            lines[i] = " ".join(v)
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    C.cases, C.scene_text = cases, scene
    C.main()
