#!/usr/bin/env python3
"""Dense-scene regression for the Metal renderer (Python stdlib only, no timing).

Run on the Mac from the repo root:   python3 tests/metal_dense.py [build/br-metal] [--keep DIR]
Local modes without Metal:           --ref-only  (generate scenes, run the Python reference, check coverage)
                                     --cpu       (EXE is the CPU build: skips Metal-only tie-break, light-count, tile and bad-env checks)

The synthetic scene is a 10x10 checker ground (z=0) with exact-tie and near-tie duplicate materials, layered
sheets 1e-3 above/below the ground, a shadow slab, a vertical wall in the x=0 plane (contains the camera, so it
is edge-on), an off-screen blocker whose shadow lands on screen, two point lights, and ~130 off-screen decoys
(far cluster, huge under-plane, geometry behind the camera) that must not change a single visible pixel.
An independent brute-force Python tracer predicts, per pixel, material and per-light visibility; only pixels whose
3x3 neighbourhood is unambiguous are asserted. Shadowed pixels must be exactly 0.0.
Checks: auto vs BR_ACCEL=linear vs bvh byte-identical (also at depth 3), default vs BR_SLICES=1 per pixel within a
float32 reassociation bound (see slice_tolerance), scene prefixes of 1..129 triangles, repeated seeds, seed
sensitivity, exact HDR background, near-axis needle camera, bad env values rejected. Only decoded PFM output and
exit status are asserted; which accel or slice count the renderer picks is not. On Metal it then runs
tests/metal_grouped.py (--grouped-lights) on the same executable.
All scenes, seeds and arguments are fixed, so every run replays exactly: a failure prints the command and env,
and --keep DIR keeps the scene files it names.
Rays cannot be made exactly axis-parallel through the CLI (pixel jitter), so the needle camera (fov 0.002 deg)
gives near-axis rays instead."""
import argparse, array, math, os, shlex, subprocess, sys, tempfile, traceback
from collections import Counter
from pathlib import Path

W, H = 48, 36
U = 2.0 ** -24  # float32 unit roundoff
FAILS = []


def check(ok, msg):
    if not ok:
        FAILS.append(msg)
        print('FAIL:', msg, flush=True)
    return ok


# ---------------------------------------------------------------- scene
CELL, N = 1.5, 10
G0 = -N * CELL / 2
MATS = dict(g0=(.8, .7, .6), g1=(.3, .5, .7), red=(.9, 0, 0), green=(0, .9, 0), blue=(0, 0, .9), blk=(.9, .9, 0),
            blk2=(0, .9, .9), wall=(.5, .5, .5), under=(1, 1, 1), d0=(.2, .4, .6), d1=(.9, .5, .1),
            d2=(.1, .9, .5), d3=(.7, .2, .8))
LIGHTS = (((2, -1.5, 7), (60, 60, 60)), ((-9, 1, 6), (160, 120, 80)))
CAM = ((0, 0, 12), (0, 0, 0), (0, 1, 0), 40)


def quad(m, z, x0, y0, x1, y1, tag):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return [(m, a, b, c, tag), (m, a, c, d, tag)]


def core():
    """Everything that can influence the visible image. Tris are (material, a, b, c, tag)."""
    t = []
    for j in range(N):
        for i in range(N):
            x0, y0 = G0 + i * CELL, G0 + j * CELL
            box = (x0, y0, x0 + CELL, y0 + CELL)
            m = 'g0' if (i + j) % 2 == 0 else 'g1'
            if (i, j) == (3, 4):    # identical triangles, red first: exact distance tie, lowest index (red) wins
                t += quad('red', 0, *box, 'tie') + quad(m, 0, *box, 'dup')
            elif (i, j) == (6, 3):  # identical triangles, ground first: ground wins, green never shows
                t += quad(m, 0, *box, 'tie') + quad('green', 0, *box, 'dup')
            elif (i, j) == (7, 5):  # same plane, reversed winding first: distances tie only up to rounding
                g = quad(m, 0, *box, 'neartie')
                t += [('blue', a, c, b, 'neartie') for _, a, b, c, _ in g] + g
            elif (i, j) == (2, 4):  # nearer sheet declared later still wins
                t += quad(m, 0, *box, 'dup') + quad('green', 1e-3, *box, 'above')
            elif (i, j) == (6, 6):  # farther sheet declared earlier loses
                t += quad('red', -1e-3, *box, 'dup') + quad(m, 0, *box, 'beat')
            else:
                t += quad(m, 0, *box, 'ground')
    t += quad('blk', 3, -1.5, .5, .5, 2.5, 'blk')          # shadow slab seen from above
    t += quad('blk2', 4, -6.5, -1, -5.5, 1, 'blk2')        # outside the frustum, shadows light B onto the screen
    a, b, c, d = (0, -4, 0), (0, -2, 0), (0, -2, 2), (0, -4, 2)
    t += [('wall', a, b, c, 'wall'), ('wall', a, c, d, 'wall')]  # plane x=0, contains the camera
    return t


def far():
    """Off-screen decoys, listed before the core so core indices all shift."""
    t = [('under', (-1000, -1000, -.5), (1000, -1000, -.5), (1000, 1000, -.5), 'far'),
         ('under', (-1000, -1000, -.5), (1000, 1000, -.5), (-1000, 1000, -.5), 'far')]
    s = [12345]

    def rnd():
        s[0] = (s[0] * 1103515245 + 12345) & 0x7fffffff
        return s[0] / 2 ** 31
    for k in range(120):
        c = (20 + 8 * rnd(), -6 + 12 * rnd(), 5 * rnd())
        t.append(('d%d' % (k % 4),) + tuple(tuple(round(c[a] + .6 * (rnd() - .5), 4) for a in range(3))
                                            for _ in range(3)) + ('far',))
    for k in range(5):   # behind the camera
        c = (-3 + 6 * rnd(), -3 + 6 * rnd(), 20)
        t.append(('d0',) + tuple((round(c[0] + rnd(), 4), round(c[1] + rnd(), 4), 20) for _ in range(3)) + ('far',))
    return t


CORE = core()
FULL = far() + CORE


def write_scene(path, tris, cam=CAM, world=(0, 0, 0), lights=LIGHTS):
    f = lambda v: ' '.join(repr(float(x)) for x in v)
    L = ['camera %s %s %s %r' % (f(cam[0]), f(cam[1]), f(cam[2]), float(cam[3])), 'world ' + f(world)]
    L += ['mat %s %s' % (k, f(v)) for k, v in MATS.items()]
    L += ['tri %s %s %s %s' % (m, f(a), f(b), f(c)) for m, a, b, c, _ in tris]
    L += ['point %s %s' % (f(p), f(i)) for p, i in lights]
    Path(path).write_text('\n'.join(L) + '\n')


# ---------------------------------------------------------------- independent reference
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def unit(a): l = math.sqrt(dot(a, a)); return (a[0] / l, a[1] / l, a[2] / l)


def hits(T, o, d):
    """All (t, index) with t > 1e-5, using the renderer's Moller-Trumbore formulation."""
    ox, oy, oz = o
    dx, dy, dz = d
    out = []
    for i, (ax, ay, az, ex, ey, ez, fx, fy, fz) in enumerate(T):
        px = dy * fz - dz * fy; py = dz * fx - dx * fz; pz = dx * fy - dy * fx
        det = ex * px + ey * py + ez * pz
        if -1e-12 < det < 1e-12: continue
        tx = ox - ax; ty = oy - ay; tz = oz - az
        u = (tx * px + ty * py + tz * pz) / det
        if u < 0 or u > 1: continue
        qx = ty * ez - tz * ey; qy = tz * ex - tx * ez; qz = tx * ey - ty * ex
        v = (dx * qx + dy * qy + dz * qz) / det
        if v < 0 or u + v > 1: continue
        t = (fx * qx + fy * qy + fz * qz) / det
        if t > 1e-5: out.append((t, i))
    return out


def reference(tris, cam, w, h, neigh=True, cpu=False):
    """Returns ({(x, y): (rgb, sig)}, seen_tags). y counts from the top. Only unambiguous pixels are kept: all 4
    sub-samples agree on (material, tag, per-light visibility) and, if neigh, so does the whole 3x3 neighbourhood."""
    T = [(*a, *sub(b, a), *sub(c, a)) for _, a, b, c, _ in tris]
    eye, tgt, up, fov = cam
    fw = unit(sub(tgt, eye)); rt = unit(cross(fw, up)); uv = cross(rt, fw)
    th = math.tan(math.radians(fov) / 2); tw = th * w / h
    S, seen = {}, set()
    for y in range(h):
        for x in range(w):
            rgb, sigs, bad = [0., 0., 0.], set(), False
            for sy in (.25, .75):
                for sx in (.25, .75):
                    px, py = (2 * (x + sx) / w - 1) * tw, (1 - 2 * (y + sy) / h) * th
                    d = unit(tuple(fw[k] + rt[k] * px + uv[k] * py for k in range(3)))
                    hs = hits(T, eye, d)
                    if not hs:
                        sigs.add(('sky',)); continue
                    t, i = min(hs)  # lowest index wins exact ties
                    m, tag = tris[i][0], tris[i][4]
                    tie = False
                    for t2, i2 in hs:
                        if i2 != i and tris[i2][0] != m and t2 - t <= 1e-6 * (1 + t):
                            if t2 == t and 'neartie' not in (tag, tris[i2][4]): tie = True
                            else: bad = True
                    bad |= tie and cpu  # the CPU BVH reorders, so exact ties are unspecified there
                    seen.add(tag)
                    e, f = T[i][3:6], T[i][6:9]
                    n = unit(cross(e, f))
                    if dot(n, d) > 0: n = (-n[0], -n[1], -n[2])
                    o = tuple(eye[k] + d[k] * t + n[k] * 1e-4 for k in range(3))
                    vis = []
                    for lp, li in LIGHTS:
                        wv = sub(lp, o); r = math.sqrt(dot(wv, wv)); l = tuple(c / r for c in wv); c = dot(n, l)
                        ok = c > 0 and not any(t3 < r for t3, _ in hits(T, o, l))
                        vis.append(ok)
                        if ok:
                            for k in range(3): rgb[k] += MATS[m][k] * li[k] * c / (math.pi * r * r)
                    sigs.add((m, tag, tuple(vis), tie))
            S[(x, y)] = (tuple(c / 4 for c in rgb), None if bad or len(sigs) != 1 else next(iter(sigs)))
    C = {}
    for (x, y), (rgb, sig) in S.items():
        if sig is None: continue
        if neigh and not all(0 <= x + a < w and 0 <= y + b < h and S[(x + a, y + b)][1] == sig
                             for a in (-1, 0, 1) for b in (-1, 0, 1)): continue
        C[(x, y)] = (rgb, sig)
    return C, seen


def coverage(C, seen, cpu):
    """The expected image must be nontrivial, otherwise agreement proves little."""
    n = Counter(s for _, s in C.values())
    states = Counter(s[2] for s in n.elements() if s[0] != 'sky')
    for vis in ((True, True), (True, False), (False, True)):
        check(states[vis] >= 8, 'reference has %d certain pixels with light visibility %s' % (states[vis], vis))
    for m, tag in (('red', 'tie'), ('g1', 'tie'), ('green', 'above'), ('blk', 'blk')):
        if cpu and tag == 'tie': continue
        got = sum(c for s, c in n.items() if s[0] == m and s[1] == tag)
        check(got >= 3, 'reference has %d pixels of %s/%s' % (got, m, tag))
    check(sum(c for s, c in n.items() if s[1] == 'beat') >= 3, 'reference has no pixels where the nearer ground beats a lower-index sheet')
    check(not {'dup', 'blk2', 'far', 'wall'} & seen, 'reference sees tags that must stay hidden: %s' % sorted({'dup', 'blk2', 'far', 'wall'} & seen))
    check({'tie', 'above', 'beat', 'blk'} <= seen, 'reference misses tags %s' % sorted({'tie', 'above', 'beat', 'blk'} - seen))
    print('reference: %d certain pixels of %d; light-visibility states %s' % (len(C), W * H, dict(states)), flush=True)


# ---------------------------------------------------------------- runner
class Runner:
    def __init__(self, exe, cpu, tmp):
        self.exe, self.cpu, self.tmp, self.n = exe, cpu, Path(tmp), 0

    def scene(self, name, tris, lights=LIGHTS, **kw):
        """Returns (path, light count). Light count feeds slice_tolerance."""
        p = self.tmp / (name + '.br')
        write_scene(p, tris, lights=lights, **kw)
        return p, len(lights)

    def env(self, accel=None, slices=None):
        e = {k: v for k, v in os.environ.items() if not k.startswith('BR_')}
        if accel: e['BR_ACCEL'] = accel
        if slices: e['BR_SLICES'] = str(slices)
        return e

    def run(self, sc, w, h, spp, depth, seed, accel=None, slices=None):
        """Returns (raw file bytes, floats, replay command) or None after recording a failure."""
        path = sc[0]
        self.n += 1
        out = self.tmp / ('%d.pfm' % self.n)
        argv = [str(self.exe), str(path), str(out), *map(str, (w, h, spp, depth, seed))]
        replay = '(other BR_* unset) ' + ' '.join(['%s=%s' % kv for kv in (('BR_ACCEL', accel), ('BR_SLICES', slices)) if kv[1]]
                          + [shlex.quote(x) for x in argv])
        label = '%s %dx%d spp=%d depth=%d seed=%d accel=%s slices=%s' % (path.stem, w, h, spp, depth, seed, accel, slices)
        p = subprocess.run(argv, env=self.env(accel, slices), capture_output=True, text=True, timeout=900)
        if not check(p.returncode == 0, '%s exit %d: %s\n  replay: %s' % (label, p.returncode, p.stderr.strip()[-300:], replay)): return None
        raw, hdr = out.read_bytes(), b'PF\n%d %d\n-1.0\n' % (w, h)
        if not check(raw.startswith(hdr) and len(raw) == len(hdr) + 12 * w * h, label + ': bad PFM header or size\n  replay: ' + replay): return None
        arr = array.array('f')
        arr.frombytes(raw[len(hdr):])
        if sys.byteorder == 'big': arr.byteswap()
        check(all(math.isfinite(v) and v >= 0 for v in arr), label + ': non-finite or negative pixel\n  replay: ' + replay)
        return raw, arr, replay


ACCELS, SLICES = (None, 'linear', 'bvh'), (None, 1)
SLICE_CHECKS = Counter()  # 'odd' / 'even' / 'one' spp -> default vs BR_SLICES=1 comparisons made


def slice_tolerance(spp, depth, nlights):
    """Relative per-channel bound on |default - BR_SLICES=1| for one decoded pixel.

    Documented contract (README): both modes use the same sample indices; only the order of addition differs.
    Per pixel and channel the frame is S / spp, where S is a float32 sum of at most
    K = spp * (depth + 1) * (nlights + 2) addends (each path vertex adds one shadow-ray term per point light plus at
    most one emission or background term), all >= 0 (radiance). Splitting regroups that sum into per-slice partials
    plus a resolve, i.e. another summation tree over the same leaves. Any summation tree over K nonnegative terms
    is within gamma_K * S of the exact sum (gamma_K = K u / (1 - K u), u = 2^-24), and the division by spp adds
    one rounding, so the two frames differ by at most 2 (gamma_K + u) S_exact / spp, with
    S_exact / spp <= max(a, b) / (1 - gamma_K - u). Exceeding it cannot be rounding: the sample sets or weights
    differ. At the sizes used here it is ~5e-6..2e-4 relative, far below the Monte Carlo noise a wrong split
    produces at these spp."""
    n = spp * (depth + 1) * (nlights + 2)
    g = n * U / (1 - n * U) + U
    return 2 * g / (1 - g)


def slice_agreement(label, a, b, w, spp, depth, nlights):
    """a: default frame, b: BR_SLICES=1 frame, both (raw, floats, replay) of width w."""
    tol = slice_tolerance(spp, depth, nlights)
    SLICE_CHECKS['odd' if spp % 2 and spp > 1 else 'even' if spp > 1 else 'one'] += 1
    worst, bad = (0., None), 0
    for i, (x, y) in enumerate(zip(a[1], b[1])):
        if x == y: continue
        m = max(x, y)
        r = abs(x - y) / m
        if r > worst[0]: worst = (r, i)
        if abs(x - y) > tol * m: bad += 1
    if bad:
        r, i = worst
        px, row, ch = i // 3 % w, i // 3 // w, 'rgb'[i % 3]  # PFM rows run bottom to top
        check(False, '%s: default vs BR_SLICES=1 differ beyond rounding (spp=%d depth=%d lights=%d, tol %.3g relative) in '
              '%d channels; worst %.3g at PFM pixel x=%d row-from-bottom=%d %s (default %r, BR_SLICES=1 %r)'
              '\n  replay: %s\n  replay: %s' % (label, spp, depth, nlights, tol, bad, r, px, row, ch, a[1][i], b[1][i], a[2], b[2]))
    return not bad


def modes(R, sc, w, h, spp, depth, seed, label, sls=SLICES):
    """Every accel mode per slices mode; auto/linear/bvh must be byte-identical, default and BR_SLICES=1 equal up
    to slice_tolerance. Returns {slices: (raw, floats, replay)}."""
    out = {}
    for sl in sls:
        rs = [R.run(sc, w, h, spp, depth, seed, ac, sl) for ac in ACCELS]
        if None in rs: continue
        bad = [ACCELS[k] for k in (1, 2) if rs[k][0] != rs[0][0]]
        check(not bad, '%s slices=%s: output of auto differs from accel %s\n  replay: %s' % (
            label, sl, bad, '\n  replay: '.join(rs[k][2] for k in [0] + [ACCELS.index(x) for x in bad])))
        out[sl] = rs[0]
    if len(out) == 2:
        slice_agreement(label, out[None], out[1], w, spp, depth, sc[1])
    return out


def compare(label, arr, C, w, h, tol, floor=False):
    bad = []
    for (x, y), (exp, sig) in C.items():
        i = ((h - 1 - y) * w + x) * 3  # PFM stores the bottom row first
        got = arr[i:i + 3]
        if floor: ok = all(g >= e * (1 - tol) - 2e-4 for g, e in zip(got, exp))
        else: ok = all(g == 0 if e == 0 else abs(g - e) <= tol * e + 2e-4 for g, e in zip(got, exp))
        if not ok: bad.append(((x, y), sig[:3], tuple(round(g, 5) for g in got), tuple(round(e, 5) for e in exp)))
    check(not bad, '%s: %d of %d certain pixels off, first %s' % (label, len(bad), len(C), bad[:3]))


# ---------------------------------------------------------------- tests
def test_dense(R, sc, C):
    raws = {}
    for seed in (0, 5, 2 ** 31 - 1):
        o = modes(R, sc, W, H, 64, 1, seed, 'dense seed %d' % seed)
        for sl, (raw, arr, _) in o.items(): compare('dense seed %d slices=%s' % (seed, sl), arr, C, W, H, .03)
        again = R.run(sc, W, H, 64, 1, seed)
        if again and None in o: check(again[0] == o[None][0], 'seed %d: rerun is not reproducible' % seed)
        if None in o: raws[seed] = o[None][0]
    check(len(set(raws.values())) == len(raws), 'different seeds produced identical images')
    for spp, seed, tol in ((37, 3, .03), (63, 13, .03), (1, 9, .12)):  # odd spp: uneven slice ranges / no split
        o = modes(R, sc, W, H, spp, 1, seed, 'dense spp %d' % spp)
        for sl, (raw, arr, _) in o.items(): compare('dense spp %d slices=%s' % (spp, sl), arr, C, W, H, tol)
        if spp == 1 and len(o) == 2: check(o[None][0] == o[1][0], 'spp=1: default and BR_SLICES=1 differ')


def test_depth3(R, C):
    sc = R.scene('dense_sky', FULL, world=(.3, .3, .4))
    o = modes(R, sc, W, H, 32, 3, 11, 'dense depth 3')
    for sl, (raw, arr, _) in o.items():
        compare('depth 3 slices=%s direct lower bound' % sl, arr, C, W, H, .03, floor=True)
        dark = [(x, y) for (x, y), (e, _) in C.items() if not any(e) and sum(arr[((H - 1 - y) * W + x) * 3:][:3]) == 0]
        check(not dark, 'depth 3 slices=%s: %d shadowed pixels got no sky or bounce light' % (sl, len(dark)))
    if len(o) == 2:
        a, b = (sum(o[k][1]) / len(o[k][1]) for k in (None, 1))
        check(abs(a - b) <= .03 * a, 'depth 3: split mean %.5f vs unsplit mean %.5f' % (a, b))


NEEDLES = (((-.5, 1.5), 'slab', (True, True)), ((3.75, 2.25), 'ground', (True, True)),
           ((.5, -.5), 'b_shadow', (True, False)), ((-2.25, 2.25), 'a_shadow', (False, True)))


def test_needle(R):
    for (tx, ty), name, want in NEEDLES:
        cam = ((tx, ty, 12), (tx, ty, 0), (0, 1, 0), .002)
        C, _ = reference(CORE, cam, 2, 2, neigh=False, cpu=R.cpu)
        if not check(len(C) == 4 and {s[2] for _, s in C.values()} == {want}, 'needle %s: reference states %s, expected %s' % (
                name, sorted({s[2] for _, s in C.values()}), want)): continue
        o = modes(R, R.scene('needle_' + name, FULL, cam=cam), 2, 2, 16, 1, 4, 'needle ' + name)
        for sl, (raw, arr, _) in o.items(): compare('needle %s slices=%s' % (name, sl), arr, C, 2, 2, .03)


def test_prefixes(R):
    # Scene sizes from a single triangle through small trees up to just past the README's Metal BVH size; only
    # agreement between modes is asserted, never which traversal auto picked.
    for n in (1, 4, 5, 9, 127, 128, 129):
        modes(R, R.scene('prefix%d' % n, CORE[:n], world=(.2, .3, .5)), 8, 6, 4, 2, 7, 'first %d triangles' % n, sls=(None,))


def test_many_lights(R):
    # Cross the nine-light leaf-size threshold with mixed shadows and odd sample counts.
    lights = tuple(((i % 7 - 3, i // 7 - 2, 3 + i % 4), (1 + i, 2, 32 - i)) for i in range(32))
    for count in (8, 9, 32):
        sc = R.scene('lights%d' % count, FULL, lights=lights[:count])
        modes(R, sc, 32, 24, 7, 4, 101, '%d lights' % count)


def test_tile_edges(R, scene):
    # The linear kernel is the raster-order control. Include a full RGB block,
    # a short tail, and dimensions that prevent tiling along just one axis.
    for w, h in ((64, 64), (65, 64), (64, 65), (65, 65), (8, 4)):
        modes(R, scene, w, h, 7, 3, 37, 'tile boundary %dx%d' % (w, h))


def test_background(R):
    o = modes(R, R.scene('sky', [], world=(6, .125, .75)), 8, 6, 16, 2, 1, 'no triangles')
    for sl, (raw, arr, _) in o.items():
        check(arr == array.array('f', [6, .125, .75] * 48), 'no triangles slices=%s: pixels are not the exact linear HDR world' % sl)


def test_errors(R, sc):
    for env in ({'BR_SLICES': '2'}, {'BR_ACCEL': 'bogus'}):
        e = R.env()
        e.update(env)
        p = subprocess.run([str(R.exe), str(sc[0]), str(R.tmp / 'bad.pfm'), '8', '6', '4', '1', '1'], env=e, capture_output=True, text=True)
        check(p.returncode != 0, 'invalid %s was accepted' % env)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('exe', nargs='?', default='build/br-metal')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--ref-only', action='store_true')
    ap.add_argument('--keep', help='keep scenes and PFMs in this directory')
    a = ap.parse_args()
    C, seen = reference(CORE, CAM, W, H, cpu=a.cpu)
    coverage(C, seen, a.cpu)
    print('scene: %d triangles (%d visible-relevant, %d decoys)' % (len(FULL), len(CORE), len(FULL) - len(CORE)), flush=True)
    # Fixture sizes are part of the regression (dense enough for the README's BVH size, decoys first).
    check((len(FULL), len(CORE)) == (343, 216), 'scene has %d triangles, %d visible-relevant; expected 343, 216' % (len(FULL), len(CORE)))
    if a.ref_only:
        for (tx, ty), name, want in NEEDLES:
            Cn, _ = reference(CORE, ((tx, ty, 12), (tx, ty, 0), (0, 1, 0), .002), 2, 2, neigh=False)
            check(len(Cn) == 4 and {s[2] for _, s in Cn.values()} == {want}, 'needle %s states %s, expected %s' % (name, {s[2] for _, s in Cn.values()}, want))
    else:
        if a.keep: Path(a.keep).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            R = Runner(a.exe, a.cpu, a.keep or tmp)
            dense = R.scene('dense', FULL)
            tests = [lambda: test_dense(R, dense, C), lambda: test_depth3(R, C), lambda: test_needle(R),
                     lambda: test_prefixes(R), lambda: test_background(R)]
            if not a.cpu:
                tests.extend([lambda: test_many_lights(R), lambda: test_tile_edges(R, dense), lambda: test_errors(R, dense)])
            for t in tests:
                try: t()
                except Exception: check(False, 'test crashed:\n' + traceback.format_exc())
            print('%d renderer runs; default vs BR_SLICES=1 compared at odd spp > 1: %d, even: %d, spp 1: %d' % (
                R.n, SLICE_CHECKS['odd'], SLICE_CHECKS['even'], SLICE_CHECKS['one']), flush=True)
            check(SLICE_CHECKS['odd'] >= 2, 'only %d default vs BR_SLICES=1 comparisons at odd spp > 1' % SLICE_CHECKS['odd'])
            if not a.cpu:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                try:
                    import metal_grouped
                    metal_grouped.main([a.exe])
                except Exception: check(False, 'metal_grouped failed:\n' + traceback.format_exc())
    print('FAILED: %d checks' % len(FAILS) if FAILS else 'PASS')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
