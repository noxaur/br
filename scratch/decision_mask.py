"""Which pixels of a panel_parity scene can change the rectangle-bypass decision between b5b800b (global
VNDF peak) and e7f067d/cf71cc1 (cone bound), and do two frames differ only there? Pure Python, no NumPy.

  python3 -I decision_mask.py SCENE.br W H [A.pfm B.pfm]

Geometry only, independent of the renderer code: camera rays (k x k jitter per pixel, the CPU camera model)
hit the z = 0 floor (the one principled material) with n = +z, unless another triangle (an occluder) is
hit first; each hit evaluates both criteria in float64 from the scene's camera, light and
material. G: global peak keeps MIS; C: cone keeps MIS (C implies G). "switch" pixels have a sample with G and
not C. With two frames, prints how many differing pixels lie inside the switch set: all inside means the
difference is the intended support change; any outside points at float codegen or another cause."""
import math, struct, sys
K = 8
def vec(t): return [float(x) for x in t]
def sub(a, b): return [a[i] - b[i] for i in range(3)]
def add(a, b): return [a[i] + b[i] for i in range(3)]
def mul(a, s): return [x * s for x in a]
def dot(a, b): return sum(a[i] * b[i] for i in range(3))
def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def unit(a): l = math.sqrt(dot(a, a)); return mul(a, 1 / l)
scene, W, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
# br records: one per line, "#" comment lines and blank lines skipped. mat NAME R G B [principled M R ...].
recs = [l.split() for l in open(scene) if l.strip() and not l.lstrip().startswith("#")]
cams = [r for r in recs if r[0] == "camera"]; areas = [r for r in recs if r[0] == "area"]
if len(cams) != 1 or len(areas) != 1:
    sys.exit(f"{scene}: need exactly one camera and one area light, got {len(cams)} and {len(areas)}")
cam = vec(cams[0][1:11]); eye, tgt, upv, fov = cam[0:3], cam[3:6], cam[6:9], cam[9]
ar = vec(areas[0][1:10]); pos, lu, lv = ar[0:3], ar[3:6], ar[6:9]
principled = {r[1]: r for r in recs if r[0] == "mat" and "principled" in r}
if len(principled) > 1:
    sys.exit(f"{scene}: {len(principled)} principled materials; this check expects one (the floor)")
floor = next(iter(principled), None)
tris = [(r[1], vec(r[2:11])) for r in recs if r[0] == "tri"]
if floor is not None and any(v[2] != 0 or v[5] != 0 or v[8] != 0 for m, v in tris if m == floor):
    sys.exit(f"{scene}: principled triangles off the z = 0 floor; this check assumes a flat +z floor")
blockers = [v for m, v in tris if m != floor]  # e.g. a Lambertian occluder plate seen before the floor
rough = float(principled[floor][principled[floor].index("principled") + 2]) if floor else 1.0
a2 = max(rough * rough, 0.01) ** 2
nrm = cross(lu, lv); area = math.sqrt(dot(nrm, nrm)); back = unit(nrm)
rad = 0.5 * (math.sqrt(dot(lu, lu)) + math.sqrt(dot(lv, lv)))
fw = unit(sub(tgt, eye)); right = unit(cross(fw, upv)); up = cross(right, fw)
th = math.tan(fov * math.pi / 360); tw = th * W / H
def blocked(d, tmax):
    for v in blockers:
        a, b, c = v[0:3], v[3:6], v[6:9]
        e1, e2 = sub(b, a), sub(c, a); pv = cross(d, e2); det = dot(e1, pv)
        if abs(det) < 1e-300: continue
        tv = sub(eye, a); u = dot(tv, pv) / det
        if u < 0 or u > 1: continue
        qv = cross(tv, e1); w = dot(d, qv) / det
        if w < 0 or u + w > 1: continue
        if 0 < dot(e2, qv) / det < tmax: return True
    return False
def decisions(x, y, jx, jy):
    d = add(add(fw, mul(right, (2 * (x + jx) / W - 1) * tw)), mul(up, (1 - 2 * (y + jy) / H) * th))
    if floor is None or d[2] >= 0 or blocked(d, -eye[2] / d[2]): return None
    p = add(eye, mul(d, -eye[2] / d[2])); view = unit(mul(d, -1)); n = [0., 0., 1.]
    nv = dot(n, view)
    if not nv > 0: return (False, False)
    c = sub(pos, p); dc = math.sqrt(dot(c, c))
    dd = max(dc - rad, abs(dot(back, c)))
    lam = nv + math.sqrt(a2 + (1 - a2) * nv * nv)
    g = not (dd > 0 and area <= dd * dd * 2 * math.pi * a2 * lam)
    if not g: return (False, False)
    if not (dd > 0 and dc > rad): return (True, True)
    sb = rad / dc; ca = dot(c, sub(mul(n, 2 * nv), view)) / dc; cb = math.sqrt(max(0, 1 - sb * sb))
    if not ca < cb: return (True, True)
    s2 = min(1, max(0, 0.5 * (1 - (ca * cb + math.sqrt(max(0, 1 - ca * ca)) * sb))))
    k = a2 + (1 - a2) * s2
    return (True, not (area <= dd * dd * 2 * math.pi * lam * k * k / a2))
switch, gpix = set(), set()
for y in range(H):
    for x in range(W):
        for i in range(K):
            for j in range(K):
                r = decisions(x, y, (i + .5) / K, (j + .5) / K)
                if r and r[0]: gpix.add((x, y))
                if r and r[0] and not r[1]: switch.add((x, y))
print(f"{scene}: floor {floor or 'not principled (no MIS)'} a2={a2:.3g} area={area:.4g} rad={rad:.4g} "
      f"blockers={len(blockers)}; pixels with any global-MIS sample: {len(gpix)}; "
      f"switch pixels (global MIS, cone bypass): {len(switch)}")
xs = [p[0] for p in switch]; ys = [p[1] for p in switch]
print(f"  switch box x {min(xs)}..{max(xs)}, y(top=0) {min(ys)}..{max(ys)}" if switch else "  switch box: none")
def pfm(path):
    # br writes "PF\nW H\n-1.0\n" (negative scale: little-endian), then rows bottom first.
    b = open(path, "rb").read(); parts = b.split(b"\n", 3)
    if len(parts) != 4 or parts[0] != b"PF" or parts[1].split() != [str(W).encode(), str(H).encode()] \
            or not float(parts[2]) < 0 or len(parts[3]) != 12 * W * H:
        sys.exit(f"{path}: expected a little-endian {W}x{H} RGB PFM (PF, negative scale)")
    return struct.unpack(f"<{3*W*H}f", parts[3])
if len(sys.argv) == 6:
    a, b = pfm(sys.argv[4]), pfm(sys.argv[5])
    diff = {}
    for r in range(H):
        for x in range(W):
            for ch in range(3):
                i = 3 * (r * W + x) + ch
                if a[i] != b[i]: diff.setdefault((x, H - 1 - r), []).append(abs(a[i] - b[i]))
    chans = sum(len(v) for v in diff.values()); inside = [p for p in diff if p in switch]
    print(f"  differing: {chans} channels in {len(diff)} pixels; inside switch set: {len(inside)}; "
          f"outside: {len(diff) - len(inside)}")
    for p in sorted(diff, key=lambda q: -max(diff[q]))[:10]:
        print(f"    x={p[0]} y(top)={p[1]} max|d|={max(diff[p]):.3g} {'switch' if p in switch else 'OUTSIDE'}")
