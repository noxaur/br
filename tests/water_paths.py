"""Renderer-only water light-path gate: synthetic .br scenes through br's public CLI, analytic expectations.

Usage: python3 tests/water_paths.py EXE [EXE ...] [--keep DIR]
Needs only Python and br executables (no Blender, no NumPy), so it runs on CPU, Metal and CUDA hosts alike.

Ripple cases view submerged emission stripes through glass with one or two Bump layers against frozen
Cycles measurements. Each other scene is a diffuse receiver under a vertical delta Sun (angle 0) in a black world, seen by a camera
looking straight down. Direct light on the bare receiver is albedo x E / pi exactly. Left of x = 0 the Sun's
shadow rays cross a test occluder; right of it they reach the Sun unobstructed and serve as the control.
Scene format: tools/export_blender.py. Shadow-transparent water glass ("glass IOR shadow r g b [medium]") and
interior media ("medium ... interior") follow the Cycles Light Path "Is Shadow Ray" Glass/Transparent mix:
camera rays refract, shadow rays pass each crossing tinted by the Transparent color and attenuated by the
interior medium only while inside the glass.
"""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

W = H = 32
SPP, DEPTH, SEED = 16, 6, 7
FOV = 20.0
CAM_Z = 5.0
E = 2.0                      # Sun irradiance per channel
TINT = (0.5, 0.8, 0.9)       # Transparent BSDF color
SIGMA_A = (0.6, 0.3, 0.1)    # interior absorption per unit length
IOR = 1.333


def box(mat, lo, hi):
    """12 outward-wound triangles of an axis-aligned box."""
    def c(i, j, k):
        return (hi[0] if i else lo[0], hi[1] if j else lo[1], hi[2] if k else lo[2])
    faces = [((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
             ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
             ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))]
    out = []
    for q in faces:
        p = [c(*v) for v in q]
        for t in ((p[0], p[1], p[2]), (p[0], p[2], p[3])):
            out.append(f"tri {mat} " + " ".join(f"{x:g} {y:g} {z:g}" for x, y, z in t))
    return out


def plane(mat, z, x0=-4.0, x1=4.0):
    return [f"tri {mat} {x0:g} -4 {z:g} {x1:g} -4 {z:g} {x1:g} 4 {z:g}",
            f"tri {mat} {x0:g} -4 {z:g} {x1:g} 4 {z:g} {x0:g} 4 {z:g}"]


def scene(albedo, *body, light=f"sun 0 0 1 0 {E:g} {E:g} {E:g}"):
    lines = [f"camera 0 0 {CAM_Z:g} 0 0 0 0 1 0 {FOV:g}", "world 0 0 0", "mat floor %g %g %g" % albedo]
    for item in body:
        lines += item if isinstance(item, list) else [item]
    return "\n".join(lines + [light]) + "\n"


def water_mat(name, tint=TINT, medium=False):
    return f"mat {name} 1 1 1 glass {IOR:g} shadow %g %g %g%s" % (*tint, " medium" if medium else "")


def interior(lo, hi, sigma_a=SIGMA_A):
    return "medium %g %g %g %g %g %g 0 0 0 %g %g %g 0 0 interior" % (*lo, *hi, *sigma_a)


ALBEDO = (0.2, 0.2, 0.2)
POINT = "point 0 0 40 3000 3000 3000"
SUBMERGED_ALBEDO = (0.05, 0.05, 0.05)   # low, so paths trapped by total internal reflection stay small
# Occluders above the camera: shadow rays from the floor at x < 0 cross them, camera rays never do.
SLAB = ((-4, -4, 5.5), (0, 4, 5.6))
SCENES = {
    "bare": scene(ALBEDO, plane("floor", 0)),
    "black": scene(ALBEDO, "mat black 0 0 0", plane("floor", 0), plane("black", 6, -4, 0)),
    "glass": scene(ALBEDO, f"mat glass 1 1 1 glass {IOR:g}", plane("floor", 0), box("glass", *SLAB)),
    "shadow": scene(ALBEDO, water_mat("water"), plane("floor", 0), box("water", *SLAB)),
    "white": scene(ALBEDO, water_mat("water", (1, 1, 1)), plane("floor", 0), box("water", *SLAB)),
    "stack": scene(ALBEDO, water_mat("water"), plane("floor", 0),
                   *[box("water", (-4, -4, 5.5 + 0.3 * i), (0, 4, 5.6 + 0.3 * i)) for i in range(3)]),
    "absorb": scene(ALBEDO, water_mat("water", medium=True), plane("floor", 0),
                    box("water", (-4, -4, 5.5), (0, 4, 6.5)), interior((-4, -4, 5.5), (0, 4, 6.5))),
    # The medium box is the glass mesh's bounding box, as for a wavy top: above the thin glass slab the
    # shadow ray is outside the water though inside the box, and must not be attenuated there.
    "aabb": scene(ALBEDO, water_mat("water", medium=True), plane("floor", 0),
                  box("water", *SLAB), interior((-4, -4, 5.5), (0, 4, 7.0))),
    # The legacy global medium (no interior flag) still attenuates every ray inside its box.
    "global": scene(ALBEDO, plane("floor", 0), "medium -4 -4 5.5 0 4 6.5 0 0 0 %g %g %g 0 0" % SIGMA_A),
    # Submerged receivers: the plate is inside the water, so camera rays refract in and its shadow rays start
    # inside the medium and leave through the top face once.
    "sub_white": scene(SUBMERGED_ALBEDO, water_mat("water", (1, 1, 1)), plane("floor", 0.5),
                       box("water", (-4, -4, 0), (4, 4, 1))),
    "sub_tint": scene(SUBMERGED_ALBEDO, water_mat("water"), plane("floor", 0.5),
                      box("water", (-4, -4, 0), (4, 4, 1))),
    "sub_absorb": scene(SUBMERGED_ALBEDO, water_mat("water", (1, 1, 1), True), plane("floor", 0.5),
                        box("water", (-4, -4, 0), (4, 4, 1)), interior((-4, -4, 0), (4, 4, 1))),
    # A point light high above: shadow glass must tint every light kind, compared with the same light bare.
    "point_bare": scene(ALBEDO, plane("floor", 0), light=POINT),
    "point_shadow": scene(ALBEDO, water_mat("water"), plane("floor", 0), box("water", *SLAB), light=POINT),
    "sub_glass": scene(SUBMERGED_ALBEDO, f"mat glass 1 1 1 glass {IOR:g}", plane("floor", 0.5),
                       box("glass", (-4, -4, 0), (4, 4, 1))),
}


# Saturate each independent limit. Only the last box of each kind crosses the left
# shadow ray. The glass interior and the global box each attenuate one unit.
INTERIORS = [interior((i, -4, 5.5), (i + 1, 4, 6.5)) for i in range(10, 41)]
INTERIORS.append(interior((-4, -4, 5.5), (0, 4, 6.5)))
GLOBALS = [m.removesuffix(" interior") for m in INTERIORS[-16:]]
for order, records in (("global_first", GLOBALS + INTERIORS), ("interior_first", INTERIORS + GLOBALS)):
    SCENES[order] = scene(ALBEDO, water_mat("water", medium=True), plane("floor", 0),
                          box("water", (-4, -4, 5.5), (0, 4, 6.5)), records)

# The 25th interior surrounds the submerged receiver. A global volume added
# last lies above the camera and attenuates only the left Sun shadow rays.
SCENES["sub_many"] = scene(SUBMERGED_ALBEDO, water_mat("water", (1, 1, 1), True), plane("floor", 0.5),
                           box("water", (-4, -4, 0), (4, 4, 1)), INTERIORS[:24],
                           interior((-4, -4, 0), (4, 4, 1)), GLOBALS[-1])


def read_pfm(path):
    with open(path, "rb") as f:
        header = [f.readline().split() for _ in range(3)]
        if header[:2] != [[b"PF"], [str(W).encode(), str(H).encode()]] or float(header[2][0]) >= 0:
            raise AssertionError(f"bad PFM header in {path}: {header}")
        data = f.read()
    if len(data) != W * H * 12:
        raise AssertionError(f"bad PFM length in {path}: {len(data)}")
    v = struct.unpack("<" + "f" * (W * H * 3), data)
    return [[v[3 * (y * W + x):3 * (y * W + x) + 3] for x in range(W)] for y in range(H)]


def pixel_dir(x, y):
    """Camera ray direction through the pixel center (camera looks down -z, right = +x, up = +y)."""
    t = math.tan(math.radians(FOV) / 2)
    u, v = (2 * (x + 0.5) / W - 1) * t, (2 * (y + 0.5) / H - 1) * t
    n = math.sqrt(u * u + v * v + 1)
    return u / n, v / n, -1 / n


def columns(side):
    # Keep clear of the shadow edge under x = 0.
    return range(0, W // 2 - 2) if side == "left" else range(W // 2 + 2, W)


def mean(img, side, weight=None):
    s, n = [0.0, 0.0, 0.0], 0
    for y in range(H):
        for x in columns(side):
            w = weight(x, y) if weight else (1, 1, 1)
            for c in range(3):
                s[c] += img[y][x][c] / w[c]
            n += 1
    return [v / n for v in s]


def close(got, want, rel, absolute):
    return all(abs(g - w) <= absolute + rel * abs(w) for g, w in zip(got, want))


def fmt(v):
    return "(" + ", ".join(f"{x:.5g}" for x in v) + ")"


def check_ripples(exe, tag, root, failures):
    """Renderer-only version of water/generate.py's submerged stripes at 32x32."""
    fine = " world_bump .195 .00161 .1 13.889 26.999 15.846 2.34 .56 .105"
    coarse = " world_bump .201 .025 .1 2.7778 5.3998 3.1692 2.68 .56 .26"
    stripes = [tri for i in range(-5, 6) for tri in plane("stripe", -2, i * .14 - .035, i * .14 + .035)]
    images = {}
    for name, layers in (("flat", ""), ("fine", fine), ("coarse", coarse), ("both", fine + coarse)):
        lines = ["camera 0 0 2.25 0 0 0 0 1 0 17.0615316", "world 0 0 0",
                 "mat stripe 0 0 0 emission 1 1 1", *stripes,
                 "mat water .955 .992 .999 glass 1.333 shadow .858 .939 .967" + layers,
                 *box("water", (-1.2, -1.2, -2.25), (1.2, 1.2, .25))]
        path = root / f"ripples_{name}.br"
        path.write_text("\n".join(lines) + "\n")
        out = root / f"ripples_{name}-{tag}.pfm"
        subprocess.run([exe, path, out, str(W), str(H), "512", str(DEPTH), "17"], check=True)
        images[name] = read_pfm(out)

    # Cycles 512 spp, seed 17, water/generate.py with SIZE=32. In addition to
    # whole-frame effect size, check the direction of stripe motion on both
    # sides of each edge. Each sample averages three rows, bottom row first.
    both = images["both"]
    for x, y, want in ((29, 22, .411), (10, 23, .231), (27, 28, .627), (31, 30, .596),
                       (0, 15, .810), (25, 8, .125), (31, 28, .713), (4, 26, .750)):
        got = sum(both[y + j][x][0] for j in (-1, 0, 1)) / 3
        if not abs(got - want) < .025:
            failures.append(f"{tag}: stripe red at ({x},{y}) {got:.5g}, expected Cycles {want}")
    for name, want in (("flat", .05574), ("fine", .05369), ("coarse", .01351)):
        other = images[name]
        diff = math.sqrt(sum((both[y][x][0] - other[y][x][0]) ** 2
                             for y in range(H) for x in range(W)) / (W * H))
        if not abs(diff - want) < .004:
            failures.append(f"{tag}: ripple red RMSE both vs {name} {diff:.5g}, expected Cycles {want}")
        print(f"{tag}: ripple red RMSE both vs {name} {diff:.5g}, Cycles {want}")


def check(exe, tag, root, failures):
    check_ripples(exe, tag, root, failures)
    img = {}
    for name, text in SCENES.items():
        path = root / f"{name}.br"
        path.write_text(text)
        out = root / f"{name}-{tag}.pfm"
        p = subprocess.run([exe, str(path), str(out), str(W), str(H), str(SPP), str(DEPTH), str(SEED)],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if p.returncode:
            failures.append(f"{tag} {name}: exit {p.returncode}: {(p.stdout + p.stderr).strip()[:300]}")
            continue
        img[name] = read_pfm(out)

    sheet = [water_mat("water", medium=True), *plane("water", 1), interior(*SLAB) + " open"]
    for kind, records, diagnostic in (
            ("too_many_global", [*GLOBALS, GLOBALS[0]], "too many media"),
            ("too_many_interior", [*INTERIORS, INTERIORS[0]], "too many interior media"),
            ("unbound_sheet", sheet, "requires a named boundary"),
            ("closed_sheet", [*sheet, "boundary water 1 closed"], "open glass cannot"),
            ("submerged_sheet", [*sheet, "boundary water 1 camera"], "open glass cannot"),
            ("emitting_sheet", [*sheet[:-1], sheet[-1] + " emission 1 0 0", "boundary water 1"],
             "open glass requires constant absorption")):
        path = root / f"{kind}.br"
        path.write_text(scene(ALBEDO, plane("floor", 0), records))
        p = subprocess.run([exe, str(path), str(path.with_suffix(".pfm")), "1", "1", "1", "1", str(SEED)],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if p.returncode == 0 or diagnostic not in p.stderr:
            failures.append(f"{tag} {path.name}: expected rejection with {diagnostic!r}, got {p.stderr[:300]!r}")

    def expect(name, side, want, rel=0.015, absolute=2e-4, why=""):
        if name not in img:
            return
        got = mean(img[name], side)
        if not close(got, want, rel, absolute):
            failures.append(f"{tag} {name} {side}: {fmt(got)}, expected {fmt(want)} {why}".rstrip())

    lit = [a * E / math.pi for a in ALBEDO]
    for name in ("bare", "black", "glass", "shadow", "white", "stack", "absorb", "aabb", "global"):
        expect(name, "right", lit, why="(unoccluded control: albedo x E / pi)")
    for name in ("global_first", "interior_first"):
        expect(name, "right", lit)
        expect(name, "left", [l * t * t * math.exp(-2 * s) for l, t, s in zip(lit, TINT, SIGMA_A)],
               why="(one global and one interior box at full capacity)")
    expect("bare", "left", lit, why="(no occluder)")
    expect("black", "left", [0, 0, 0], why="(opaque occluder)")
    expect("glass", "left", [0, 0, 0], why="(plain glass blocks shadow rays, as in Cycles)")
    expect("white", "left", lit, why="(white Transparent shadow: no change)")
    expect("shadow", "left", [l * t * t for l, t in zip(lit, TINT)], why="(two crossings: tint^2)")
    expect("stack", "left", [l * t ** 6 for l, t in zip(lit, TINT)], why="(three slabs: tint^6)")
    expect("absorb", "left", [l * t * t * math.exp(-s) for l, t, s in zip(lit, TINT, SIGMA_A)],
           why="(tint^2 x exp(-sigma_a x 1))")
    expect("aabb", "left", [l * t * t * math.exp(-0.1 * s) for l, t, s in zip(lit, TINT, SIGMA_A)],
           why="(only the 0.1 inside the glass attenuates, not the whole medium box)")
    expect("global", "left", [l * math.exp(-s) for l, s in zip(lit, SIGMA_A)], why="(legacy medium box)")

    # Submerged receivers. Plain glass: no direct light reaches the plate (delta Sun, no caustics).
    if "sub_glass" in img and "sub_white" in img:
        g, w = mean(img["sub_glass"], "left"), mean(img["sub_white"], "left")
        if not all(a <= 0.01 * b + 1e-5 for a, b in zip(g, w)):
            failures.append(f"{tag} sub_glass: plate under plain glass {fmt(g)} is lit "
                            f"(white shadow glass gives {fmt(w)})")
        if not all(0.5 * l * a / ALBEDO[0] < b < 1.1 * l * a / ALBEDO[0]
                   for l, a, b in zip(lit, SUBMERGED_ALBEDO, w)):
            failures.append(f"{tag} sub_white: plate seen through water {fmt(w)} is not a Fresnel-reduced "
                            f"fraction of {fmt([l * a / ALBEDO[0] for l, a in zip(lit, SUBMERGED_ALBEDO)])}")
    if "point_bare" in img and "point_shadow" in img:
        for side, want in (("left", [t * t for t in TINT]), ("right", [1, 1, 1])):
            r = [a / b for a, b in zip(mean(img["point_shadow"], side), mean(img["point_bare"], side))]
            if not close(r, want, 0.015, 1e-3):
                failures.append(f"{tag} point_shadow/point_bare {side}: {fmt(r)}, expected {fmt(want)} "
                                "(point light through shadow glass: tint^2 left, unchanged right)")
    for side in ("left", "right"):
        if "sub_many" in img and "sub_absorb" in img:
            control = mean(img["sub_absorb"], side)
            want = [v * math.exp(-s) for v, s in zip(control, SIGMA_A)] if side == "left" else control
            expect("sub_many", side, want, why="(25 glass interiors followed by one global volume)")
        if "sub_tint" in img and "sub_white" in img:
            # Every light path ends with one shadow ray from inside the water through the top face.
            r = [a / b for a, b in zip(mean(img["sub_tint"], side), mean(img["sub_white"], side))]
            if not close(r, TINT, 0.01, 1e-3):
                failures.append(f"{tag} sub_tint/sub_white {side}: {fmt(r)}, expected tint {fmt(TINT)} "
                                "(one crossing from a submerged receiver)")
        if "sub_absorb" in img and "sub_white" in img:
            # Direct light: shadow path 0.5 straight up plus the refracted camera path 0.5 / cos(theta_t).
            def direct(x, y):
                d = pixel_dir(x, y)
                cos_t = math.sqrt(1 - (1 - d[2] * d[2]) / IOR ** 2)
                return [math.exp(-s * (0.5 + 0.5 / cos_t)) for s in SIGMA_A]
            got = [a / b for a, b in zip(mean(img["sub_absorb"], side), mean(img["sub_white"], side))]
            want = [sum(direct(x, y)[c] for y in range(H) for x in columns(side)) /
                    (H * len(columns(side))) for c in range(3)]
            # Paths trapped by total internal reflection travel further; the low albedo keeps them small.
            if not close(got, want, 0.03, 1e-3):
                failures.append(f"{tag} sub_absorb/sub_white {side}: {fmt(got)}, expected about {fmt(want)} "
                                "(interior medium on camera and shadow segments inside the water)")
    print(f"{tag}: {len(img)}/{len(SCENES)} scenes rendered")
    for name, im in img.items():
        print(f"  {name:10s} left {fmt(mean(im, 'left'))} right {fmt(mean(im, 'right'))}")
    return img


def main(argv):
    exes, keep = [], None
    it = iter(argv)
    for a in it:
        if a == "--keep":
            keep = Path(next(it))
        else:
            exes.append(a)
    if not exes:
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="br-water-paths-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        failures, images = [], {}
        # Label each executable by its last two path parts, so build/br and another/br stay distinct.
        tags = ["-".join(Path(e).resolve().parts[-2:]) for e in exes]
        for exe, tag in zip(exes, tags):
            images[exe] = check(exe, tag, root, failures)
        first, *rest = exes
        name_of = dict(zip(exes, tags))
        for other in rest:
            for name in SCENES:
                if name in images[first] and name in images[other]:
                    a, b = mean(images[first][name], "left"), mean(images[other][name], "left")
                    if not close(a, b, 0.02, 2e-4):
                        failures.append(f"{name}: {name_of[first]} {fmt(a)} vs {name_of[other]} {fmt(b)}")
        if failures:
            raise AssertionError("water light-path gate failed:\n  " + "\n  ".join(failures) +
                                 f"\nreplay: python3 tests/water_paths.py {' '.join(exes)} --keep "
                                 f"{root if keep else 'DIR'}")
    print("water light-path gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
