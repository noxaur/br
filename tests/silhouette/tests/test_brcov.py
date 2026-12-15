"""Regression tests for brcov (stdlib unittest + numpy; portable).  Run:
    python3 -m unittest discover -s tests -v          (from tests/silhouette)
Independent references used:
  * exact rational (fractions.Fraction) Sutherland-Hodgman clipping for areas/centroids, incl. painter-order
    occlusion of depth-separated layers;
  * an independent float64 Moller-Trumbore ray caster over the raw (unmerged) triangles with stratified
    jittered sampling for occlusion-aware coverage on the frozen scenes and held-out geometry.
Held-out geometry: silhouette/held/unit.br (provided independently; never used to develop brcov) and random
box scenes with pre-declared seeds HELD_SEEDS below (chosen before the first run, not tuned)."""
import math
import os
import random
import sys
import unittest
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import brcov  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SCENES = {s: os.path.join(ROOT, "build", f"{s}.br") for s in ("room", "offset")}
UNIT = os.path.join(ROOT, "tests", "silhouette", "held", "unit.br")
HELD_SEEDS = (9101, 9102, 9103)


# ---------------------------------------------------------------- exact rational geometry (independent)
def clip_half(poly, a, b, c):  # keep a x + b y + c >= 0 ; all Fractions
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def poly_halfplanes(V):  # CCW polygon -> inward half-planes (unnormalised, exact)
    k = len(V)
    return [(-(V[(i + 1) % k][1] - V[i][1]), V[(i + 1) % k][0] - V[i][0],
             -(-(V[(i + 1) % k][1] - V[i][1]) * V[i][0] + (V[(i + 1) % k][0] - V[i][0]) * V[i][1])) for i in range(k)]


def clip_poly(P, Q):  # P intersect convex Q
    for h in poly_halfplanes(Q):
        P = clip_half(P, *h)
        if not P:
            return []
    return P


def area_moments(P):
    A = mx = my = Fr(0)
    n = len(P)
    for i in range(n):
        x0, y0 = P[i]
        x1, y1 = P[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        A += cr
        mx += (x0 + x1) * cr
        my += (y0 + y1) * cr
    return A / 2, mx / 6, my / 6


def box(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def make_face(fid, V, plane, obj=0):
    """brcov.Face directly in pixel space (V CCW float, plane = (A,B,C) inverse depth)."""
    f = brcov.Face(fid, obj, f"o{obj}", np.zeros((3, 3)), [fid])
    V = np.asarray(V, float)
    if brcov._area2(V) < 0:
        V = V[::-1].copy()
    k = len(V)
    E = np.zeros((k, 3))
    for i in range(k):
        a, b = V[i], V[(i + 1) % k]
        nx, ny = -(b[1] - a[1]), b[0] - a[0]
        ln = math.hypot(nx, ny)
        E[i] = (nx / ln, ny / ln, -(nx * a[0] + ny * a[1]) / ln)
    f.V, f.E, f.plane = V, E, np.asarray(plane, float)
    f.bbox = (V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max())
    return f


def rand_convex(rng, cx, cy, r, k):
    ang = sorted(rng.uniform(0, 2 * math.pi) for _ in range(k))
    return [(cx + r * rng.uniform(0.4, 1) * math.cos(a), cy + r * rng.uniform(0.4, 1) * math.sin(a)) for a in ang]


def convex_hull_ccw(pts):
    return [tuple(p) for p in brcov._hull2(np.array(pts))]


# --------------------------------------------------------------- independent Monte Carlo ray caster
class RayCaster:
    def __init__(self, path, W, H):
        d = brcov.load_br(path)
        names = sorted({m for m, _ in d["tris"]})
        self.mid = np.array([names.index(m) for m, _ in d["tris"]])
        T = np.array([t for _, t in d["tris"]])
        self.A, self.E1, self.E2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        cam = d["camera"]
        eye, tgt, upv = np.array(cam[:3]), np.array(cam[3:6]), np.array(cam[6:9])
        fw = (tgt - eye) / np.linalg.norm(tgt - eye)
        rt = np.cross(fw, upv)
        rt /= np.linalg.norm(rt)
        self.eye, self.fw, self.rt, self.up = eye, fw, rt, np.cross(rt, fw)
        self.th = math.tan(math.radians(cam[9]) / 2)
        self.tw = self.th * W / H
        self.W, self.H, self.n = W, H, len(names)

    def obj_at(self, u, v):  # u,v arrays of continuous pixel coords (v from bottom)
        px = (2 * u / self.W - 1) * self.tw
        py = (2 * v / self.H - 1) * self.th
        d = self.fw + px[:, None] * self.rt + py[:, None] * self.up
        best = np.full(len(u), -1)
        tb = np.full(len(u), np.inf)
        s = self.eye - self.A
        for i in range(len(self.A)):
            p = np.cross(d, self.E2[i])
            det = p @ self.E1[i]
            ok = np.abs(det) > 1e-14
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            uu = (p @ s[i]) * inv
            q = np.cross(s[i], self.E1[i])
            vv = (d @ q) * inv
            t = np.full(len(u), q @ self.E2[i]) * inv
            hit = ok & (uu >= 0) & (uu <= 1) & (vv >= 0) & (uu + vv <= 1) & (t > 0) & (t < tb)
            tb = np.where(hit, t, tb)
            best = np.where(hit, i, best)
        return np.where(best >= 0, self.mid[np.maximum(best, 0)], -1)

    def coverage(self, r, c, N, rng, filt=1.0):
        g = (np.arange(N) + 0.5) / N
        jx = rng.random((N, N)) / N - 0.5 / N
        jy = rng.random((N, N)) / N - 0.5 / N
        U = c + 0.5 - filt / 2 + filt * (g[None, :] + jx)
        V = r + 0.5 - filt / 2 + filt * (g[:, None] + jy)
        o = self.obj_at(U.ravel(), V.ravel())
        return np.array([(o == k).mean() for k in range(self.n)] + [(o == -1).mean()])


def write_random_scene(path, seed):
    """Held-out random geometry: floor + 3 randomly rotated/scaled boxes (may interpenetrate) + random camera."""
    rng = random.Random(seed)
    L = []
    eye = (rng.uniform(-1, 1), rng.uniform(-7, -5), rng.uniform(1.5, 3.5))
    tgt = (rng.uniform(-.3, .3), 0.0, rng.uniform(.3, 1.2))
    L.append("camera %r %r %r %r %r %r 0 0 1 %r" % (*eye, *tgt, rng.uniform(25, 45)))
    L.append("world 0 0 0")

    def boxtris(name, c, s, ang):
        ca, sa = math.cos(ang), math.sin(ang)
        P = {}
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    x, y = (ix - .5) * s[0], (iy - .5) * s[1]
                    P[ix, iy, iz] = (c[0] + ca * x - sa * y, c[1] + sa * x + ca * y, c[2] + iz * s[2])
        quads = [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)],
                 [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)], [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
                 [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], [(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)]]
        out = []
        for q in quads:
            a, b, cc, d = (P[k] for k in q)
            out.append("tri %s %r %r %r %r %r %r %r %r %r" % (name, *a, *b, *cc))
            out.append("tri %s %r %r %r %r %r %r %r %r %r" % (name, *a, *cc, *d))
        return out

    names = ["fl", "b0", "b1", "b2"]
    for n in names:
        L.append("mat %s 0.5 0.5 0.5" % n)
    L += boxtris("fl", (0, 0, -.2), (4, 6, .2), 0.0)
    for n in names[1:]:
        L += boxtris(n, (rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0),
                     (rng.uniform(.2, 1), rng.uniform(.2, 1), rng.uniform(.3, 1.5)), rng.uniform(0, math.pi))
    L.append("point 0 -1 3 1 1 1")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# ======================================================================================== tests
class ExactBoxRational(unittest.TestCase):
    def test_single_polygon_area_and_centroid(self):
        rng = random.Random(1)
        for _ in range(200):
            V = convex_hull_ccw(rand_convex(rng, rng.uniform(-1, 2), rng.uniform(-1, 2), rng.uniform(.2, 2), rng.randint(3, 7)))
            if len(V) < 3:
                continue
            f = make_face(0, V, (0, 0, 1))
            x0, y0 = rng.uniform(-1, 1), rng.uniform(-1, 1)
            w = rng.choice([1.0, 1.5, 0.37])
            got = brcov.exact_box(x0, x0 + w, y0, y0 + w, [f]).get(0, [0, 0, 0])
            Pc = clip_poly([(Fr(a), Fr(b)) for a, b in V], box(Fr(x0), Fr(x0 + w), Fr(y0), Fr(y0 + w)))
            a, mx, my = area_moments(Pc) if len(Pc) >= 3 else (0, 0, 0)
            self.assertAlmostEqual(got[0], float(a), delta=1e-12)
            self.assertAlmostEqual(got[1], float(mx), delta=1e-11)
            self.assertAlmostEqual(got[2], float(my), delta=1e-11)

    def test_occlusion_painter_layers(self):
        """3 depth-separated overlapping layers: visible area of layer k = |P_k \\ union(nearer)| cap box,
        exact via inclusion-exclusion over convex intersections in Fractions."""
        rng = random.Random(2)
        for _ in range(60):
            polys = [convex_hull_ccw(rand_convex(rng, rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(.3, 1.2), 5)) for _ in range(3)]
            ws = sorted(rng.sample([1.0, 2.0, 3.0, 4.0], 3), reverse=True)  # layer 0 nearest
            faces = [make_face(k, polys[k], (rng.uniform(-1e-3, 1e-3), rng.uniform(-1e-3, 1e-3), ws[k])) for k in range(3)]
            B = box(Fr(0), Fr(1), Fr(0), Fr(1))
            got = brcov.exact_box(0.0, 1.0, 0.0, 1.0, faces)
            F = [[(Fr(a), Fr(b)) for a, b in p] for p in polys]

            def A(*idx):
                P = B
                for i in idx:
                    P = clip_poly(P, F[i])
                    if not P:
                        return Fr(0)
                return area_moments(P)[0] if len(P) >= 3 else Fr(0)

            exp = [A(0), A(1) - A(0, 1), A(2) - A(0, 2) - A(1, 2) + A(0, 1, 2)]
            for k in range(3):
                self.assertAlmostEqual(got.get(k, [0])[0], float(exp[k]), delta=1e-12)

    def test_interpenetrating_planes(self):
        """Two full-box faces whose depth order flips along a slanted line: exact split."""
        rng = random.Random(3)
        for _ in range(100):
            a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
            c = -(a * rng.uniform(0, 1) + b * rng.uniform(0, 1))
            big = [(-5, -5), (5, -5), (5, 5), (-5, 5)]
            f0 = make_face(0, big, (a, b, 2 + c))
            f1 = make_face(1, big, (0, 0, 2))
            got = brcov.exact_box(0.0, 1.0, 0.0, 1.0, [f0, f1])
            P = clip_half(box(Fr(0), Fr(1), Fr(0), Fr(1)), Fr(a), Fr(b), Fr(c))
            exp = float(area_moments(P)[0]) if len(P) >= 3 else 0.0
            self.assertAlmostEqual(got.get(0, [0])[0], exp, delta=1e-12)
            self.assertAlmostEqual(got.get(0, [0])[0] + got.get(1, [0])[0], 1.0, delta=1e-12)


class ControlledSubpixel(unittest.TestCase):
    """A fronto-parallel quad whose projected left edge sits at a chosen sub-pixel position."""

    def scene_with_edge(self, u_edge, W=64, H=48):
        cam = brcov.Camera.look_at((0, 0, 0), (0, 1, 0), (0, 0, 1), 0.5, 0.375, W, H)
        z = 3.0
        x_edge = (2 * u_edge / W - 1) * cam.tw * z
        tris = [("m", np.array([[x_edge, z, -10], [10, z, -10], [10, z, 10]])),
                ("m", np.array([[x_edge, z, -10], [10, z, 10], [x_edge, z, 10]]))]
        sc = brcov.Scene(cam, brcov.merge_faces(tris, {"m": 0}), ["m"], {"m": (1, 1, 1)})
        return sc.project()

    def test_edge_fraction_and_shift(self):
        for frac in (0.0, 0.013, 0.25, 0.5, 0.777, 0.99):
            sc = self.scene_with_edge(20 + frac)
            cov = brcov.coverage_map(sc)
            self.assertAlmostEqual(cov.obj_cov[10, 20, 0], 1 - frac, delta=1e-12)
            self.assertAlmostEqual(cov.obj_cov[10, 19, 0], 0.0, delta=1e-12)
            for dx in (0.01, 0.05, -0.037):
                cs = brcov.coverage_map(sc, shift=(dx, 0.0), roi=np.zeros((48, 64), bool) | (np.arange(64) == 20)[None])
                self.assertAlmostEqual(cs.obj_cov[10, 20, 0], min(1, max(0, 1 - frac + dx)), delta=1e-12)

    def test_wide_filter(self):
        sc = self.scene_with_edge(20.3)
        cov = brcov.coverage_map(sc, filt=1.5)
        self.assertAlmostEqual(cov.obj_cov[10, 20, 0], (21.25 - 20.3) / 1.5, delta=1e-12)
        self.assertAlmostEqual(cov.obj_cov[10, 19, 0], (20.25 - 20.3 < 0) * 0 + max(0, 20.25 - 20.3) / 1.5, delta=1e-12)


class FrozenScenes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cov = {}
        for s, p in list(SCENES.items()) + [("unit", UNIT)]:
            if os.path.exists(p):
                sc = brcov.build_scene(p, 640, 480)
                cls.cov[s] = (sc, brcov.coverage_map(sc))

    def scenes(self):
        missing = [p for p in SCENES.values() if not os.path.exists(p)]
        if missing:
            self.skipTest("missing %s; run make references" % ", ".join(os.path.relpath(p, ROOT) for p in missing))
        return SCENES.items()

    def test_partition_of_unity_and_ties(self):
        for s, (sc, cov) in self.cov.items():
            tot = cov.obj_cov.sum(-1)
            self.assertLess(np.abs(tot - 1).max(), 1e-9, s)
            self.assertGreaterEqual(cov.obj_cov.min(), -1e-12, s)
            self.assertLess(cov.ties, 1e-6, s)

    def test_merge_invariance(self):
        for s, p in self.scenes():
            a = self.cov[s][1]
            b = brcov.coverage_map(brcov.build_scene(p, 640, 480, merge=False), roi=a.mixed)
            self.assertLess(np.abs(a.obj_cov[a.mixed] - b.obj_cov[a.mixed]).max(), 1e-9, s)

    def test_camera_matches_independent_blender_camera(self):
        for s, p in self.scenes():
            r = brcov.camera_comparison(p, 640, 480)
            self.assertLess(r["max_disp_px_in_image"], 1e-4, s)

    def _mc_check(self, path, sc, cov, npix, seed, N=96):
        rc = RayCaster(path, 640, 480)
        rng = np.random.default_rng(seed)
        keys = sorted(cov.face_cov)
        pick = rng.choice(len(keys), size=min(npix, len(keys)), replace=False)
        worst = 0.0
        for i in pick:
            r, c = keys[i]
            mc = rc.coverage(r, c, N, rng)
            ex = cov.obj_cov[r, c]
            # stratified jittered estimator: per-stratum Bernoulli only on edge strata -> SE <= sqrt(n_edge)/N^2
            tol = 6 * math.sqrt(8 * N) / N ** 2
            worst = max(worst, np.abs(mc - ex).max() / tol)
            self.assertLess(np.abs(mc - ex).max(), tol, f"{path} pixel {(r, c)} mc={mc} exact={ex}")
        return worst

    def test_monte_carlo_frozen(self):
        for s, p in self.scenes():
            sc, cov = self.cov[s]
            self._mc_check(p, sc, cov, 25, 11)

    def test_monte_carlo_held_out_unit(self):
        if "unit" not in self.cov:
            self.skipTest("held-out unit.br not present")
        sc, cov = self.cov["unit"]
        self._mc_check(UNIT, sc, cov, 40, 12)


class HeldOutRandomGeometry(unittest.TestCase):
    def test_random_scenes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            for seed in HELD_SEEDS:
                p = os.path.join(td, f"rand{seed}.br")
                write_random_scene(p, seed)
                sc = brcov.build_scene(p, 160, 120)
                cov = brcov.coverage_map(sc)
                self.assertLess(np.abs(cov.obj_cov.sum(-1) - 1).max(), 1e-9)
                rc = RayCaster(p, 160, 120)
                rng = np.random.default_rng(seed)
                keys = sorted(cov.face_cov)
                for i in rng.choice(len(keys), size=min(20, len(keys)), replace=False):
                    r, c = keys[i]
                    N = 96
                    mc = rc.coverage(r, c, N, rng)
                    self.assertLess(np.abs(mc - cov.obj_cov[r, c]).max(), 6 * math.sqrt(8 * N) / N ** 2, (seed, r, c))


if __name__ == "__main__":
    unittest.main()
