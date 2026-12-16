"""Public single-panel visibility controls. Run alongside cycles_controls.py with the same render arguments."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cycles_controls as C

P, D = C.P, C.D
original = C.cases


def cases():
    template = next(c for c in original() if c["name"] == "tiny/metal/k1.0/r0.001")
    for scale in (0.01, 0.1, 1., 10.):
        for test in ("clear", "contact", "sealed", "thin", "grazing", "grazing_sealed"):
            yield dict(template, name=f"{test}/{scale}", test=test, scale=scale)


def scene(c):
    scale, test = c["scale"], c["test"]
    def point(x, y, z):
        return P.fmt(P.mul((x, y, z), scale))

    # Unit tangent and normal keep the mirror aimed at the centre as incidence changes.
    z = .05 if test.startswith("grazing") else .2
    y = math.sqrt(1 - z*z)
    side = P.length(c["u"])
    power = c["lights"][0]["power"] * scale**2
    lines = [
        f"camera {point(0,-5*y,5*z)} 0 0 0 0 {z} {y} 8",
        "world 0 0 0", "mat floor 0.56 0.57 0.58 principled 1 0.001",
        f"tri floor {point(-20,-20,0)} {point(20,-20,0)} {point(20,20,0)}",
        f"tri floor {point(-20,-20,0)} {point(20,20,0)} {point(-20,20,0)}",
        f"area {point(0,2.5*y,2.5*z)} {point(-side,0,0)} {point(0,-side*z,side*y)} {power} {power} {power}",
    ]
    if test not in ("clear", "grazing"):
        # A zero-thickness opaque screen, with one edge on the floor for the contact tests.
        x0, y0, lo, hi = -2., 1.25*y, 0., 1.
        if test == "contact":
            x0, y0 = 0., .32
        if test == "thin":
            lo, hi = 1.25*z - .003, 1.25*z + .003
        a,b,d,e = (point(x,y0,h) for x,h in ((x0,lo),(2,lo),(2,hi),(x0,hi)))
        lines += ["mat bar 0 0 0", f"tri bar {a} {b} {d}", f"tri bar {a} {d} {e}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    C.cases = cases
    C.scene_text = scene
    C.main()
