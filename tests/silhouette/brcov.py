#!/usr/bin/env python3
"""brcov -- exact analytic sub-pixel visibility / coverage oracle for .br scenes.

Portable: Python >= 3.8 + numpy only (no scipy, no GPU, no Blender).  Linux and macOS.

What it computes
  For every pixel footprint (an axis-aligned box filter of width `filt` px centred on the pixel centre,
  optionally shifted by (dx, dy) px) the exact area fraction covered by each visible planar face,
  with occlusion resolved analytically (nearest surface wins), plus the first moments (centroid) of
  each face's visible part.  Background (no surface) is what is left.

Method (no sampling)
  * Triangles of one material that are coplanar and edge-connected are merged into convex polygons
    when their union is convex (box faces -> quads); otherwise triangles are kept.
  * Polygons are clipped in 3D against a near plane, projected with the pinhole camera into continuous
    pixel coordinates.  Inverse camera depth w = 1/z is affine in (u, v) for a planar face, so
    "which face is nearest" changes only across straight depth-equality lines.
  * Inside a footprint box the visible arrangement is bounded by polygon edges, depth-equality lines
    and the box sides.  Every y at which that arrangement can change (vertices, pairwise line
    intersections, line/box-side crossings) is an event.  Between two events each face's covered
    length on a scanline is linear in y, its x-moment quadratic, so 2-point Gauss-Legendre per slab
    integrates area and first moments exactly (float64 round-off only).
  * Pixels whose footprint lies inside one face that is in front of everything else overlapping the
    footprint (tested exactly at the 4 corners, since depth differences are affine) are classified
    analytically and skip the slab integration.

Conventions (identical to the br CLI and the frozen analysis masks)
  continuous pixel coords (u, v): u in [0, W] left->right, v in [0, H] bottom->top.
  Array index [r, c] = PFM storage order (row 0 = bottom); pixel (r, c) is the box [c, c+1] x [r, r+1].
  Object id = index of the material name in sorted(material names), -1 = background.

CLI (see README.md):
  brcov.py pixel  scene.br ROW COL [--size 640 480] [--filt 1.0] [--shift DX DY] [--camera br|blender]
  brcov.py map    scene.br out.npz [--size 640 480] [--filt 1.0] [--shift DX DY] [--camera br|blender]
  brcov.py camera scene.br [--size 640 480]       # .br camera vs independently derived Blender camera
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["load_br", "Camera", "Face", "Scene", "Coverage", "build_scene", "pixel_coverage",
           "coverage_map", "blender_reference_camera", "exact_box"]

NEAR = 1e-6


# --------------------------------------------------------------------------------------------- parsing
def load_br(path: str) -> dict:
    """Parse a .br scene with the same record grammar as the CLI (comments '#', first camera wins)."""
    cam, mats, tris, lights, world = None, {}, [], [], (0.0, 0.0, 0.0)
    with open(path) as f:
        for line in f:
            t = line.split("#")[0].split()
            if not t:
                continue
            if t[0] == "camera" and cam is None:
                cam = [float(x) for x in t[1:11]]
            elif t[0] == "mat":
                mats[t[1]] = tuple(float(x) for x in t[2:5])
            elif t[0] == "tri":
                tris.append((t[1], np.array([float(x) for x in t[2:11]], dtype=np.float64).reshape(3, 3)))
            elif t[0] == "point":
                lights.append([float(x) for x in t[1:7]])
            elif t[0] == "world":
                world = tuple(float(x) for x in t[1:4])
    if cam is None:
        raise ValueError("missing camera")
    return dict(camera=cam, mats=mats, tris=tris, lights=lights, world=world)


# ---------------------------------------------------------------------------------------------- camera
@dataclass
class Camera:
    eye: np.ndarray
    fw: np.ndarray
    rt: np.ndarray
    up: np.ndarray
    tw: float  # tan(half horizontal fov)
    th: float  # tan(half vertical fov)
    W: int
    H: int

    @staticmethod
    def from_br(cam: Sequence[float], W: int, H: int) -> "Camera":
        eye = np.array(cam[0:3], float)
        tgt = np.array(cam[3:6], float)
        upv = np.array(cam[6:9], float)
        fov = float(cam[9])
        fw = tgt - eye
        fw /= np.linalg.norm(fw)
        rt = np.cross(fw, upv)
        rt /= np.linalg.norm(rt)
        up = np.cross(rt, fw)
        th = math.tan(math.radians(fov) / 2)
        return Camera(eye, fw, rt, up, th * W / H, th, W, H)

    @staticmethod
    def look_at(eye, target, world_up, tw: float, th: float, W: int, H: int) -> "Camera":
        eye = np.asarray(eye, float)
        fw = np.asarray(target, float) - eye
        fw /= np.linalg.norm(fw)
        rt = np.cross(fw, np.asarray(world_up, float))
        rt /= np.linalg.norm(rt)
        return Camera(eye, fw, rt, np.cross(rt, fw), float(tw), float(th), W, H)

    def to_cam(self, P: np.ndarray) -> np.ndarray:
        q = np.asarray(P, float) - self.eye
        return np.stack([q @ self.rt, q @ self.up, q @ self.fw], -1)

    def cam_to_px(self, C: np.ndarray) -> np.ndarray:
        C = np.asarray(C, float)
        u = self.W / 2 * (1 + C[..., 0] / (C[..., 2] * self.tw))
        v = self.H / 2 * (1 + C[..., 1] / (C[..., 2] * self.th))
        return np.stack([u, v], -1)

    def project(self, P: np.ndarray) -> np.ndarray:
        return self.cam_to_px(self.to_cam(P))


def blender_reference_camera(W: int, H: int, location=(0.0, -6.0, 2.4), target=(0.0, 0.0, 1.0),
                             lens_mm: float = 42.0, sensor_mm: float = 36.0) -> Camera:
    """Camera of tools/ref_hires.py derived independently of the .br export: Blender to_track_quat('-Z','Y')
    look-at (world up +Z), sensor_fit AUTO (sensor spans the larger image dimension), no shift."""
    half = sensor_mm / 2 / lens_mm
    tw, th = (half, half * H / W) if W >= H else (half * W / H, half)
    return Camera.look_at(location, target, (0, 0, 1), tw, th, W, H)


# ----------------------------------------------------------------------------------------------- faces
@dataclass
class Face:
    fid: int
    obj: int                 # object id (sorted material index)
    mat: str
    verts3: np.ndarray       # (n,3) convex planar polygon, world space
    tris: List[int]          # source triangle indices
    # projected (filled by Scene.project)
    V: Optional[np.ndarray] = None       # (k,2) CCW polygon in pixel coords after near clip
    E: Optional[np.ndarray] = None       # (k,3) half-planes a u + b v + c >= 0 inside, (a,b) unit
    plane: Optional[np.ndarray] = None   # (3,) inverse depth w = A u + B v + C
    bbox: Optional[Tuple[float, float, float, float]] = None


def _hull2(P: np.ndarray) -> np.ndarray:
    idx = sorted(range(len(P)), key=lambda i: (P[i, 0], P[i, 1]))
    pts = [P[i] for i in idx]

    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cr(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return np.array(lo[:-1] + hi[:-1])


def _area2(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def merge_faces(tris: List[Tuple[str, np.ndarray]], obj_of: Dict[str, int], merge: bool = True) -> List[Face]:
    faces: List[Face] = []
    if not merge:
        for i, (m, T) in enumerate(tris):
            faces.append(Face(len(faces), obj_of[m], m, T.copy(), [i]))
        return faces
    # group by (material, unsigned plane)
    groups: Dict[tuple, List[int]] = {}
    planes = []
    for i, (m, T) in enumerate(tris):
        n = np.cross(T[1] - T[0], T[2] - T[0])
        nn = np.linalg.norm(n)
        if nn == 0:
            planes.append(None)
            continue
        n = n / nn
        k = int(np.argmax(np.abs(n)))
        if n[k] < 0:
            n = -n
        d = float(n @ T[0])
        planes.append((n, d))
        placed = False
        for key, lst in groups.items():
            if key[0] != m:
                continue
            n2, d2 = planes[lst[0]]
            if abs(abs(float(n @ n2)) - 1) < 1e-9 and abs(d - d2) < 1e-6 * max(1.0, abs(d)):
                lst.append(i)
                placed = True
                break
        if not placed:
            groups[(m, i)] = [i]
    for (m, _), lst in groups.items():
        # edge-connected components by shared (rounded) vertices
        key = lambda p: tuple(np.round(p, 6))
        parent = {i: i for i in lst}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        vmap: Dict[tuple, List[int]] = {}
        for i in lst:
            for p in tris[i][1]:
                vmap.setdefault(key(p), []).append(i)
        for i in lst:
            for j in lst:
                if j <= i:
                    continue
                shared = sum(1 for p in tris[i][1] if j in vmap[key(p)])
                if shared >= 2:
                    parent[find(i)] = find(j)
        comps: Dict[int, List[int]] = {}
        for i in lst:
            comps.setdefault(find(i), []).append(i)
        for comp in comps.values():
            n, d = planes[comp[0]]
            a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            a /= np.linalg.norm(a)
            b = np.cross(n, a)
            pts3 = np.concatenate([tris[i][1] for i in comp])
            P2 = np.stack([pts3 @ a, pts3 @ b], 1)
            hull = _hull2(P2)
            tri_area = sum(abs(_area2(np.stack([tris[i][1] @ a, tris[i][1] @ b], 1))) for i in comp)
            if len(comp) > 1 and len(hull) >= 3 and abs(abs(_area2(hull)) - tri_area) <= 1e-9 * max(tri_area, 1e-30):
                # map hull 2D points back to 3D on the plane
                v3 = hull[:, :1] * a + hull[:, 1:2] * b + n * d
                faces.append(Face(len(faces), obj_of[m], m, v3, sorted(comp)))
            else:
                for i in comp:
                    faces.append(Face(len(faces), obj_of[m], m, tris[i][1].copy(), [i]))
    return faces


def _clip_near(C: np.ndarray, near: float) -> np.ndarray:
    out = []
    n = len(C)
    for i in range(n):
        p, q = C[i], C[(i + 1) % n]
        pin, qin = p[2] >= near, q[2] >= near
        if pin:
            out.append(p)
        if pin != qin:
            t = (near - p[2]) / (q[2] - p[2])
            out.append(p + t * (q - p))
    return np.array(out) if out else np.zeros((0, 3))


@dataclass
class Scene:
    cam: Camera
    faces: List[Face]
    names: List[str]
    mats: Dict[str, tuple]
    lights: list = field(default_factory=list)

    def project(self, dx: float = 0.0, dy: float = 0.0, scale: float = 1.0, center=None) -> "Scene":
        """(Re)project every face.  Optional image-space similarity (scale about `center`, then shift)
        for controlled displacement studies; scale=1, dx=dy=0 is the plain camera."""
        cx, cy = (self.cam.W / 2, self.cam.H / 2) if center is None else center
        for f in self.faces:
            C = _clip_near(self.cam.to_cam(f.verts3), NEAR)
            if len(C) < 3:
                f.V = None
                continue
            uv = self.cam.cam_to_px(C)
            uv = np.stack([cx + (uv[:, 0] - cx) * scale + dx, cy + (uv[:, 1] - cy) * scale + dy], 1)
            w = 1.0 / C[:, 2]
            # drop duplicate consecutive vertices
            keep = [0] + [i for i in range(1, len(uv)) if np.hypot(*(uv[i] - uv[i - 1])) > 1e-12]
            uv, w = uv[keep], w[keep]
            if len(uv) >= 3 and np.hypot(*(uv[-1] - uv[0])) <= 1e-12:
                uv, w = uv[:-1], w[:-1]
            if len(uv) < 3 or abs(_area2(uv)) < 1e-14:
                f.V = None  # edge-on: zero projected area
                continue
            if _area2(uv) < 0:
                uv, w = uv[::-1].copy(), w[::-1].copy()
            # affine inverse depth through the (well-spread) vertices: least squares is exact for planar faces
            M = np.stack([uv[:, 0], uv[:, 1], np.ones(len(uv))], 1)
            f.plane = np.linalg.lstsq(M, w, rcond=None)[0]
            k = len(uv)
            E = np.zeros((k, 3))
            for i in range(k):
                a, b = uv[i], uv[(i + 1) % k]
                nx, ny = -(b[1] - a[1]), (b[0] - a[0])  # inward normal for CCW
                ln = math.hypot(nx, ny)
                nx, ny = nx / ln, ny / ln
                E[i] = (nx, ny, -(nx * a[0] + ny * a[1]))
            f.V, f.E = uv, E
            f.bbox = (uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max())
        return self

    def grow(self, obj: int, h: float) -> "Scene":
        """Offset every projected edge of object `obj`'s faces outward by h px (call after project()).
        Used as the 'outward silhouette displacement of one object' perturbation; project() undoes it."""
        for f in self.faces:
            if f.V is None or f.obj != obj:
                continue
            E = f.E.copy()
            E[:, 2] += h
            k = len(E)
            V = np.zeros((k, 2))
            for i in range(k):  # vertex i lies between edge i-1 and edge i
                a1, b1, c1 = E[i - 1]
                a2, b2, c2 = E[i]
                det = a1 * b2 - a2 * b1
                V[i] = ((b1 * c2 - b2 * c1) / det, (a2 * c1 - a1 * c2) / det)
            f.E, f.V = E, V
            f.bbox = (V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max())
        return self

    @property
    def live(self) -> List[Face]:
        return [f for f in self.faces if f.V is not None]


def build_scene(path_or_dict, W: int = 640, H: int = 480, camera: str = "br", merge: bool = True) -> Scene:
    d = load_br(path_or_dict) if isinstance(path_or_dict, str) else path_or_dict
    names = sorted({m for m, _ in d["tris"]})
    obj_of = {n: i for i, n in enumerate(names)}
    if camera == "br":
        cam = Camera.from_br(d["camera"], W, H)
    elif camera == "blender":
        cam = blender_reference_camera(W, H)
    elif isinstance(camera, Camera):
        cam = camera
    else:
        raise ValueError("camera must be 'br', 'blender' or a Camera")
    sc = Scene(cam, merge_faces(d["tris"], obj_of, merge), names, {n: d["mats"].get(n) for n in names}, d["lights"])
    return sc.project()


# -------------------------------------------------------------------------------------- exact box core
_G = 0.5 / math.sqrt(3.0)


def _inside(E: np.ndarray, x: float, y: float) -> bool:
    for a, b, c in E:
        if a * x + b * y + c < 0:
            return False
    return True


def exact_box(x0: float, x1: float, y0: float, y1: float, polys: Sequence[Face], with_ties: bool = False):
    """Exact visible area (and first moments) of each face inside the box [x0,x1]x[y0,y1].
    Returns dict fid -> [area, int u dA, int v dA]; background = box area - sum(areas)."""
    P = [(f.fid, [tuple(e) for e in f.E], tuple(f.plane), f.V) for f in polys]
    lines: List[Tuple[float, float, float]] = []
    yev = [y0, y1]
    for _, E, _, V in P:
        lines.extend(E)
        yev.extend(float(vy) for vy in V[:, 1] if y0 < vy < y1)
    corners = ((x0, y0), (x1, y0), (x0, y1), (x1, y1))
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            A = tuple(P[i][2][k] - P[j][2][k] for k in range(3))
            s = [A[0] * x + A[1] * y + A[2] for x, y in corners]
            if min(s) < 0 < max(s):
                n = math.hypot(A[0], A[1])
                if n > 0:
                    lines.append((A[0] / n, A[1] / n, A[2] / n))
    allL = lines + [(1.0, 0.0, -x0), (1.0, 0.0, -x1)]
    nl = len(lines)
    for i in range(len(allL)):
        a1, b1, c1 = allL[i]
        for j in range(i + 1, len(allL)):
            if i >= nl and j >= nl:
                continue
            a2, b2, c2 = allL[j]
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-15:
                continue
            y = (a2 * c1 - a1 * c2) / det
            if y0 < y < y1:
                x = (b1 * c2 - b2 * c1) / det
                if x0 - 1e-9 <= x <= x1 + 1e-9:
                    yev.append(y)
    yev.sort()
    acc: Dict[int, List[float]] = {}
    ties = 0.0
    xl = [(a, b, c) for (a, b, c) in lines if abs(a) > 1e-300]
    for k in range(len(yev) - 1):
        ya, yb = yev[k], yev[k + 1]
        dy = yb - ya
        if dy <= 0:
            continue
        ym = 0.5 * (ya + yb)
        for y in (ym - _G * dy, ym + _G * dy):
            wgt = 0.5 * dy
            xs = [x0, x1]
            for a, b, c in xl:
                x = -(b * y + c) / a
                if x0 < x < x1:
                    xs.append(x)
            xs.sort()
            for s in range(len(xs) - 1):
                xa, xb = xs[s], xs[s + 1]
                if xb <= xa:
                    continue
                xm = 0.5 * (xa + xb)
                best, bw, second = None, -math.inf, -math.inf
                for fid, E, pl, _ in P:
                    if _inside(E, xm, y):
                        w = pl[0] * xm + pl[1] * y + pl[2]
                        if w > bw:
                            best, bw, second = fid, w, bw
                        elif w > second:
                            second = w
                if best is None:
                    continue
                L = xb - xa
                if with_ties and bw - second <= 1e-12 * abs(bw):
                    ties += L * wgt  # visible area (px^2) where the two nearest faces are at equal depth
                r = acc.setdefault(best, [0.0, 0.0, 0.0])
                r[0] += L * wgt
                r[1] += 0.5 * (xb * xb - xa * xa) * wgt
                r[2] += L * y * wgt
    return (acc, ties) if with_ties else acc


# ------------------------------------------------------------------------------------ coverage maps
@dataclass
class Coverage:
    W: int
    H: int
    filt: float
    shift: Tuple[float, float]
    nobj: int
    obj_cov: np.ndarray            # (H, W, nobj+1) area fractions; last channel = background
    front_face: np.ndarray         # (H, W) face id when the footprint is a single face, -1 background, -2 mixed
    mixed: np.ndarray              # (H, W) bool: footprint integrated exactly (more than one visible face/background)
    face_cov: Dict[Tuple[int, int], Dict[int, Tuple[float, float, float]]]  # mixed pixels: fid -> (frac, cu, cv)
    face_obj: np.ndarray           # fid -> obj
    ties: float = 0.0  # px^2 of footprint area with an exact depth tie between the two nearest faces
    names: List[str] = field(default_factory=list)

    def save(self, path: str):
        keys = sorted(self.face_cov)
        rows, fids, vals = [], [], []
        for k in keys:
            for fid, v in self.face_cov[k].items():
                rows.append(k)
                fids.append(fid)
                vals.append(v)
        np.savez_compressed(path, obj_cov=self.obj_cov.astype(np.float64), front_face=self.front_face, mixed=self.mixed,
                            mixed_rc=np.array(rows, dtype=np.int32).reshape(-1, 2), mixed_fid=np.array(fids, dtype=np.int32),
                            mixed_val=np.array(vals, dtype=np.float64).reshape(-1, 3), face_obj=self.face_obj,
                            meta=json.dumps(dict(W=self.W, H=self.H, filt=self.filt, shift=list(self.shift), nobj=self.nobj,
                                                 names=self.names, ties=self.ties,
                                                 conventions="row 0 = bottom (PFM order); channel nobj = background")))


def _corner_grid(W, H, filt, dx, dy, rows):
    h = filt / 2
    cu = np.arange(W) + 0.5 + dx
    cv = rows + 0.5 + dy
    return cu - h, cu + h, cv - h, cv + h


def coverage_map(scene: Scene, filt: float = 1.0, shift=(0.0, 0.0), roi: Optional[np.ndarray] = None,
                 progress: bool = False) -> Coverage:
    """Exact coverage for every pixel (or only pixels where roi is True; others get front_face=-3, zeros)."""
    W, H = scene.cam.W, scene.cam.H
    dx, dy = shift
    faces = scene.live
    nobj = len(scene.names)
    face_obj = np.array([f.obj for f in scene.faces], dtype=np.int32)
    obj_cov = np.zeros((H, W, nobj + 1))
    front = np.full((H, W), -3, dtype=np.int32)
    mixed = np.zeros((H, W), bool)
    face_cov = {}
    rows_all = np.arange(H)
    u0, u1, v0, v1 = _corner_grid(W, H, filt, dx, dy, rows_all)
    U0, V0 = np.meshgrid(u0, v0)
    U1, V1 = np.meshgrid(u1, v1)
    corners = [(U0, V0), (U1, V0), (U0, V1), (U1, V1)]
    # pass 1: per face overlap / containment / corner depths
    nF = len(faces)
    overlap = np.zeros((nF, H, W), bool)
    contain = np.zeros((nF, H, W), bool)
    wc = np.zeros((nF, 4, H, W))
    for k, f in enumerate(faces):
        bx0, bx1, by0, by1 = f.bbox
        ov = (U1 > bx0) & (U0 < bx1) & (V1 > by0) & (V0 < by1)
        inn = np.ones((H, W), bool)
        for a, b, c in f.E:
            ds = [a * cu + b * cv + c for cu, cv in corners]
            mx = np.maximum(np.maximum(ds[0], ds[1]), np.maximum(ds[2], ds[3]))
            mn = np.minimum(np.minimum(ds[0], ds[1]), np.minimum(ds[2], ds[3]))
            ov &= mx > 0
            inn &= mn >= 0
        overlap[k], contain[k] = ov, inn & ov
        A, B, C = f.plane
        for j, (cu, cv) in enumerate(corners):
            wc[k, j] = A * cu + B * cv + C
    nov = overlap.sum(0)
    # candidate front face: containing face with largest centre depth
    wcen = wc.mean(1)
    score = np.where(contain, wcen, -np.inf)
    cand = np.argmax(score, 0)
    has = np.isfinite(score.max(0))
    candw = np.take_along_axis(wc, cand[None, None], 0)[0]  # (4,H,W)
    ok = has.copy()
    for k in range(nF):
        other = overlap[k] & (cand != k)
        behind = np.all(wc[k] < candw - 1e-12 * np.abs(candw), axis=0)
        ok &= ~other | behind
    trivial_bg = nov == 0
    trivial_face = ok
    sel = np.ones((H, W), bool) if roi is None else roi.astype(bool)
    fids = np.array([f.fid for f in faces])
    tf = sel & trivial_face
    front[tf] = fids[cand[tf]]
    obj_cov[tf, face_obj[fids[cand[tf]]]] = 1.0
    tb = sel & trivial_bg & ~trivial_face
    front[tb] = -1
    obj_cov[tb, nobj] = 1.0
    todo = np.argwhere(sel & ~trivial_face & ~trivial_bg)
    ties = 0.0
    area = filt * filt
    for n, (r, c) in enumerate(todo):
        ks = np.nonzero(overlap[:, r, c])[0]
        # occlusion culling: drop faces entirely behind a face that contains the footprint
        cont = [k for k in ks if contain[k, r, c]]
        keep = []
        for k in ks:
            if any(k2 != k and np.all(wc[k, :, r, c] < wc[k2, :, r, c]) for k2 in cont):
                continue
            keep.append(k)
        polys = [faces[k] for k in keep]
        acc, t = exact_box(u0[c], u1[c], v0[r], v1[r], polys, with_ties=True)
        ties += t
        cu0, cv0 = u0[c] + filt / 2, v0[r] + filt / 2
        d = {}
        tot = 0.0
        for fid, (a, mu, mv) in acc.items():
            if a <= 0:
                continue
            d[fid] = (a / area, mu / a - cu0, mv / a - cv0)
            obj_cov[r, c, face_obj[fid]] += a / area
            tot += a / area
        obj_cov[r, c, nobj] = max(0.0, 1.0 - tot)
        face_cov[(int(r), int(c))] = d
        front[r, c] = -2
        mixed[r, c] = True
        if progress and n % 2000 == 0:
            print(f"  exact {n}/{len(todo)}", file=sys.stderr)
    return Coverage(W, H, filt, (dx, dy), nobj, obj_cov, front, mixed, face_cov, face_obj, ties, list(scene.names))


def pixel_coverage(scene: Scene, row: int, col: int, filt: float = 1.0, shift=(0.0, 0.0)) -> dict:
    """Exact coverage of one pixel footprint: {'objects': {name: frac}, 'background': frac, 'faces': [...]}."""
    h = filt / 2
    cu, cv = col + 0.5 + shift[0], row + 0.5 + shift[1]
    x0, x1, y0, y1 = cu - h, cu + h, cv - h, cv + h
    polys = [f for f in scene.live if f.bbox[0] < x1 and f.bbox[1] > x0 and f.bbox[2] < y1 and f.bbox[3] > y0]
    acc = exact_box(x0, x1, y0, y1, polys)
    area = filt * filt
    objs: Dict[str, float] = {}
    faces = []
    for fid, (a, mu, mv) in sorted(acc.items()):
        if a <= 0:
            continue
        f = scene.faces[fid]
        objs[f.mat] = objs.get(f.mat, 0.0) + a / area
        faces.append(dict(fid=fid, obj=f.obj, mat=f.mat, frac=a / area, centroid_du=mu / a - cu, centroid_dv=mv / a - cv))
    return dict(row=row, col=col, filt=filt, shift=list(shift), objects=objs,
                background=max(0.0, 1.0 - sum(objs.values())), faces=faces)


# ------------------------------------------------------------------------------- boundary classification
def classify_pairs(scene: Scene, cov: Coverage, crease_px: float = 0.75) -> Dict[Tuple[int, int], str]:
    """Per mixed pixel: 'bg' (background visible), 'occlusion' (two objects, not in contact),
    'crease' (two objects whose surfaces meet inside/near the footprint: depth-equality line of the pair
    passes within crease_px of the pixel centre), 'internal' (only faces of one object)."""
    out = {}
    for (r, c), d in cov.face_cov.items():
        objs = {scene.faces[f].obj for f in d}
        if sum(v[0] for v in d.values()) < 1 - 1e-9:
            out[(r, c)] = "bg"
            continue
        if len(objs) <= 1:
            out[(r, c)] = "internal"
            continue
        cu, cv = c + 0.5 + cov.shift[0], r + 0.5 + cov.shift[1]
        lab = "occlusion"
        fl = list(d)
        for i in range(len(fl)):
            for j in range(i + 1, len(fl)):
                fi, fj = scene.faces[fl[i]], scene.faces[fl[j]]
                if fi.obj == fj.obj:
                    continue
                A = fi.plane - fj.plane
                n = math.hypot(A[0], A[1])
                if n > 0 and abs(A[0] * cu + A[1] * cv + A[2]) / n <= crease_px:
                    lab = "crease"
        out[(r, c)] = lab
    return out


# -------------------------------------------------------------------------------------------- camera cmp
def camera_comparison(path: str, W: int, H: int) -> dict:
    """Pixel displacement between the .br camera and the independently derived Blender camera,
    evaluated at every scene vertex in front of the camera."""
    d = load_br(path)
    cb, cr = blender_reference_camera(W, H), Camera.from_br(d["camera"], W, H)
    P = np.concatenate([T for _, T in d["tris"]])
    Cb = cb.to_cam(P)
    m = Cb[:, 2] > NEAR
    db = cr.project(P[m]) - cb.project(P[m])
    inimg = (cb.project(P[m])[:, 0] >= 0) & (cb.project(P[m])[:, 0] <= W) & (cb.project(P[m])[:, 1] >= 0) & (cb.project(P[m])[:, 1] <= H)
    nrm = np.hypot(db[:, 0], db[:, 1])
    return dict(tw_br=cr.tw, th_br=cr.th, tw_blender=cb.tw, th_blender=cb.th,
                rel_focal_diff=cr.th / cb.th - 1,
                eye_diff=(cr.eye - cb.eye).tolist(), fw_angle_rad=float(math.acos(min(1, float(cr.fw @ cb.fw)))),
                rt_angle_rad=float(math.acos(min(1, float(cr.rt @ cb.rt)))),
                max_disp_px_in_image=float(nrm[inimg].max()) if inimg.any() else None,
                mean_disp_px_in_image=db[inimg].mean(0).tolist() if inimg.any() else None,
                n_vertices_in_image=int(inimg.sum()))


# --------------------------------------------------------------------------------------------------- CLI
def _main(argv=None):
    ap = argparse.ArgumentParser(prog="brcov", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("scene")
        p.add_argument("--size", nargs=2, type=int, default=(640, 480), metavar=("W", "H"))
        p.add_argument("--filt", type=float, default=1.0, help="box filter width in px (CLI=1.0)")
        p.add_argument("--shift", nargs=2, type=float, default=(0.0, 0.0), metavar=("DX", "DY"),
                       help="footprint shift in px (+x right, +y up)")
        p.add_argument("--camera", choices=("br", "blender"), default="br")
        p.add_argument("--no-merge", action="store_true", help="do not merge coplanar triangles")

    p = sub.add_parser("pixel", help="exact coverage of one pixel (JSON)")
    common(p)
    p.add_argument("row", type=int, help="row, 0 = bottom (PFM order)")
    p.add_argument("col", type=int)
    p = sub.add_parser("map", help="exact coverage of all pixels -> .npz")
    common(p)
    p.add_argument("out")
    p = sub.add_parser("camera", help=".br camera vs independently derived Blender camera")
    p.add_argument("scene")
    p.add_argument("--size", nargs=2, type=int, default=(640, 480))
    a = ap.parse_args(argv)
    if a.cmd == "camera":
        print(json.dumps(camera_comparison(a.scene, *a.size), indent=1))
        return 0
    sc = build_scene(a.scene, *a.size, camera=a.camera, merge=not a.no_merge)
    if a.cmd == "pixel":
        print(json.dumps(pixel_coverage(sc, a.row, a.col, a.filt, tuple(a.shift)), indent=1))
    else:
        cov = coverage_map(sc, a.filt, tuple(a.shift), progress=True)
        cov.save(a.out)
        print(json.dumps(dict(out=a.out, mixed_pixels=int(cov.mixed.sum()), ties=cov.ties,
                              object_area_px={n: float(cov.obj_cov[..., i].sum()) for i, n in enumerate(cov.names)},
                              background_area_px=float(cov.obj_cov[..., -1].sum()))))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
