"""Generator for tests/glass_parity: original smooth glass slabs, spheres and a nested air bubble.

As a module it defines the cases and picks pixel ROIs with a small analytic tracer (rois). Under Blender,

  blender -b --factory-startup --python-exit-code 1 -P tests/glass_parity/scene.py -- CASE SEED OUT.pfm [OUT.blend]

builds the scene, renders one linear Cycles CPU frame to OUT.pfm (bottom row first, like the renderer; "-" skips
the render) and optionally saves OUT.blend for tools/export_blender.py.

Scene: dim constant world, an 8 x 6 grid of unit emissive tiles at y = 4 in eight colors, one bright emissive key
quad outside the view, and Glass BSDF objects (roughness 0, tint GLASS_RGB) at the origin: a box of width 2.4,
height 1.8 and the case thickness turned about Z, or a smooth UV sphere. The bubble case nests a closed sphere of
relative IOR 1/1.63 inside a 1.63 sphere. The key sits along the mirror reflection of the camera at a chosen
point on the outer surface, so a dielectric shows it there. No external assets.

ROIs (x0, y0, x1, y1 pixels, y down from the top row) are blocks whose sub-samples, traced analytically through
every interface by Snell's law, all take one path to the interior of one tile and never reach the key by the
first reflection at any interface:
  direct   3 x 3, misses the glass (camera, exporter and backdrop control)
  t_near   3 x 3, transmitted, nearest the glass centre (bubble case: 1 x 1 through the bubble)
  t_far    3 x 3 (1 x 1 if none fits), transmitted, far from t_near
  t_shift  1 x 1, transmitted to a tile of another color than the alternative path: the straight line through
           the glass, or for the bubble case the same sphere without its bubble. Omitted if none exists.
  key      3 x 3, mirror reflection off the outer surface lands inside the key (when the key is out of view)
The tracer only chooses ROIs; expected values come from Cycles.
"""
import math
import sys

W, H, DEPTH, FRAME, CAMERA = 96, 72, 8, 1, "GlassCam"
SPP = 512
EYE, LOOK, LENS, SENSOR = (0.0, -7.0, 0.6), (0.0, 0.0, 0.2), 40.0, 36.0
WORLD_RGB = (0.02, 0.02, 0.03)
GLASS_RGB = (0.85, 0.92, 1.0)
PALETTE = [(.9, .1, .05), (.1, .8, .15), (.1, .2, .9), (.95, .85, .1), (.8, .1, .8), (.1, .8, .85),
           (.95, .95, .95), (.05, .05, .05)]
DARK = 7
TILE_Y, TILES_X, TILES_Z = 4.0, 8, 6  # tile (i, j) spans x in [i - 4, i - 3], z in [j - 3, j - 2]
KEY_RGB, KEY_STRENGTH = (1.0, 0.95, 0.9), 20.0
KEY = {"slab": (6.0, (0.8, 0.6)), "sphere": (4.0, (2.0, 1.5))}  # distance from target, half extents
SLAB_HALF_W, SLAB_HALF_H = 1.2, 0.9
SPHERE_R, BUBBLE_R, SPHERE_SEGMENTS, SPHERE_RINGS = 1.1, 0.55, 48, 24
SLAB_KEY_UV, SPHERE_KEY_N = (0.45, 0.45), (-0.45, -0.8, 0.4)
TILE_MARGIN, SHIFT_MARGIN, SUB = 0.12, 0.04, 4
BUBBLE_IOR = 1.63

# name: (shape, ior, angle degrees about Z, slab thickness)
CASES = {
    "slab_ior100": ("slab", 1.0, 40, 0.6), "slab_ior133": ("slab", 1.33, 40, 0.6),
    "slab_ior150": ("slab", 1.5, 40, 0.6), "slab_ior190": ("slab", 1.9, 40, 0.6),
    "slab_thin": ("slab", 1.5, 40, 0.1), "slab_thick": ("slab", 1.5, 40, 1.5),
    "slab_a00": ("slab", 1.5, 0, 0.6), "slab_a20": ("slab", 1.5, 20, 0.6), "slab_a60": ("slab", 1.5, 60, 0.6),
    "sphere_ior100": ("sphere", 1.0, 0, 0), "sphere_ior133": ("sphere", 1.33, 0, 0),
    "sphere_ior150": ("sphere", 1.5, 0, 0), "sphere_ior190": ("sphere", 1.9, 0, 0),
    "bubble": ("bubble", BUBBLE_IOR, 0, 0),  # outer 1.63, inner closed sphere 1/1.63 (glass to air)
}


def tile_index(i, j):
    return (i * 3 + j * 5) % 8


def _add(a, b): return tuple(x + y for x, y in zip(a, b))
def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _mul(a, s): return tuple(x * s for x in a)
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _norm(a): return _mul(a, 1 / math.sqrt(_dot(a, a)))
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _reflect(d, n): return _sub(d, _mul(n, 2 * _dot(d, n)))


def _refract(d, n, eta):
    """d unit, n facing against d, eta = n_from / n_to. None on total internal reflection."""
    c = -_dot(d, n)
    k = 1 - eta * eta * (1 - c * c)
    return None if k < 0 else _norm(_add(_mul(d, eta), _mul(n, eta * c - math.sqrt(k))))


def camera():
    """Blender's track-to (-Z forward, Y up) basis and half-angle tangents for a horizontal sensor fit."""
    f = _norm(_sub(LOOK, EYE))
    up = _norm(_sub((0, 0, 1), _mul(f, f[2])))
    tan_h = SENSOR / 2 / LENS
    return f, up, _cross(f, up), tan_h, tan_h * H / W


class Slab:
    def __init__(self, angle, thick):
        a = math.radians(angle)
        self.c, self.s = math.cos(a), math.sin(a)
        self.half = (SLAB_HALF_W, thick / 2, SLAB_HALF_H)

    def _local(self, v): return (self.c * v[0] + self.s * v[1], -self.s * v[0] + self.c * v[1], v[2])
    def _world(self, v): return (self.c * v[0] - self.s * v[1], self.s * v[0] + self.c * v[1], v[2])

    def hit(self, o, d):
        """Nearest crossing after o: (t, outward normal, face) or None."""
        lo, ld = self._local(o), self._local(d)
        t0, t1, f0, f1 = -1e30, 1e30, None, None
        for k in range(3):
            if abs(ld[k]) < 1e-12:
                if abs(lo[k]) > self.half[k]:
                    return None
                continue
            a, b = (-self.half[k] - lo[k]) / ld[k], (self.half[k] - lo[k]) / ld[k]
            fa, fb = (k, -1), (k, 1)
            if a > b:
                a, b, fa, fb = b, a, fb, fa
            if a > t0:
                t0, f0 = a, fa
            if b < t1:
                t1, f1 = b, fb
        if t0 > t1:
            return None
        t, face = (t0, f0) if t0 > 1e-6 else (t1, f1)
        if t <= 1e-6:
            return None
        n = [0.0, 0.0, 0.0]
        n[face[0]] = float(face[1])
        return t, self._world(n), face

    def key_target(self):
        u, v = SLAB_KEY_UV
        return self._world((u * self.half[0], -self.half[1], v * self.half[2])), self._world((0, -1, 0))


class Sphere:
    def __init__(self, radius, label="outer"):
        self.r, self.label = radius, label

    def hit(self, o, d):
        b = _dot(o, d)
        disc = b * b - (_dot(o, o) - self.r ** 2)
        if disc < 0:
            return None
        for t in (-b - math.sqrt(disc), -b + math.sqrt(disc)):
            if t > 1e-6:
                return t, _norm(_add(o, _mul(d, t))), (self.label, 1 if _dot(_add(o, _mul(d, t)), d) > 0 else -1)
        return None

    def key_target(self):
        n = _norm(SPHERE_KEY_N)
        return _mul(n, self.r), n


def objects(case, bubble=True):
    """(geometry, relative IOR) for every closed glass surface."""
    shape, ior, angle, thick = CASES[case]
    if shape == "slab":
        return [(Slab(angle, thick), ior)]
    out = [(Sphere(SPHERE_R), ior)]
    if shape == "bubble" and bubble:
        out.append((Sphere(BUBBLE_R, "bubble"), 1 / ior))
    return out


def _nearest(objs, o, d):
    best = None
    for g, ior in objs:
        h = g.hit(o, d)
        if h and (best is None or h[0] < best[0][0]):
            best = (h, ior)
    return best


def _walk(objs, o, d, corners, first_reflection_ok, check=True):
    """Follow refraction through every interface. Returns (path, final origin, final direction), or None when the
    path is ambiguous: TIR on a checked path, or the first reflection at any interface could reach the key. The
    reflected probes (check unset) follow TIR deterministically, so they also find key light trapped by TIR."""
    path = []
    while True:
        hit = _nearest(objs, o, d)
        if hit is None:
            return tuple(path), o, d
        (t, n, face), ior = hit
        p = _add(o, _mul(d, t))
        entering = _dot(d, n) < 0
        facing = n if entering else _mul(n, -1)
        if check and not (first_reflection_ok and not path):
            refl = _walk(objs, p, _reflect(d, facing), corners, True, False)
            if refl is None or _hits_key(refl[1], refl[2], corners):
                return None
        refracted = _refract(d, facing, 1 / ior if entering else ior)
        if len(path) > 12 or (refracted is None and check):
            return None
        d = refracted or _reflect(d, facing)
        path.append(face)
        o = p


def key_quad(case):
    """Key centre and corners along the mirror reflection of the camera at the target point, or above the camera
    when that would be in view. The flag says whether the key reflection check applies."""
    shape = CASES[case][0]
    dist, half = KEY["slab" if shape == "slab" else "sphere"]
    p, n = objects(case)[0][0].key_target()
    r = _reflect(_norm(_sub(p, EYE)), n)
    centre = _add(p, _mul(r, dist))
    quad = _corners(centre, r, half)
    if any(_in_view(c) for c in quad) or any(_hits_key(EYE, _ray(x + 0.5, y + 0.5), quad)
                                             for y in range(0, H, 2) for x in range(0, W, 2)):
        above = (0.0, -5.5, 3.5)
        return above, _corners(above, _norm(_mul(above, -1)), half), False
    return centre, quad, True


def _corners(centre, facing, half):
    u = _norm(_cross(facing, (0, 0, 1)) if abs(facing[2]) < 0.99 else _cross(facing, (1, 0, 0)))
    v = _cross(u, facing)
    return [_add(centre, _add(_mul(u, su * half[0]), _mul(v, sv * half[1])))
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _in_view(p):
    f, up, right, tan_h, tan_v = camera()
    d = _sub(p, EYE)
    z = _dot(d, f)
    return z > 0 and abs(_dot(d, right) / z) < tan_h * 1.05 and abs(_dot(d, up) / z) < tan_v * 1.05


def _hits_key(o, d, corners, inset=0.0):
    a, b, c = corners[0], corners[1], corners[3]
    e1, e2 = _sub(b, a), _sub(c, a)
    n = _cross(e1, e2)
    den = _dot(d, n)
    if abs(den) < 1e-12:
        return False
    t = _dot(_sub(a, o), n) / den
    if t <= 1e-6:
        return False
    q = _sub(_add(o, _mul(d, t)), a)
    s, u = _dot(q, e1) / _dot(e1, e1), _dot(q, e2) / _dot(e2, e2)
    return inset - 0.05 < s < 1.05 - inset and inset - 0.05 < u < 1.05 - inset


def _tile(o, d, margin):
    """Palette index where the ray meets the backdrop at least margin from tile edges, else None."""
    if d[1] <= 1e-9:
        return None
    t = (TILE_Y - o[1]) / d[1]
    x, z = o[0] + d[0] * t + 4, o[2] + d[2] * t + 3
    i, j = math.floor(x), math.floor(z)
    if not (0 <= i < TILES_X and 0 <= j < TILES_Z) or min(x - i, i + 1 - x, z - j, j + 1 - z) < margin:
        return None
    return tile_index(i, j)


def trace(case, d, corners, margin=TILE_MARGIN):
    """Classify one camera ray: ('direct', tile), ('trans', tile, path, alternative tile) or ('key',), else None."""
    objs = objects(case)
    hit = _nearest(objs, EYE, d)
    if hit is None:
        tile = _tile(EYE, d, margin)
        return None if tile is None else ("direct", tile)
    (t, n, _), _ = hit
    if _hits_key(_add(EYE, _mul(d, t)), _reflect(d, n), corners, inset=0.15):
        return ("key",)
    walked = _walk(objs, EYE, d, corners, False)
    if walked is None:
        return None
    path, o, out = walked
    tile = _tile(o, out, margin)
    if tile is None:
        return None
    if CASES[case][0] == "bubble":
        alt = _walk(objects(case, bubble=False), EYE, d, corners, False)
        alt_tile = None if alt is None else _tile(alt[1], alt[2], 0.0)
    else:
        alt_tile = _tile(EYE, d, 0.0)
    return ("trans", tile, path, alt_tile)


def _ray(fx, fy):
    f, up, right, tan_h, tan_v = camera()
    return _norm(_add(f, _add(_mul(right, (2 * fx / W - 1) * tan_h), _mul(up, (1 - 2 * fy / H) * tan_v))))


def _block(case, cx, cy, corners, size=3, margin=TILE_MARGIN, keep=3):
    """One shared class (first keep fields) for every sub-sample of the size x size block at top-left (cx, cy)."""
    first = None
    for sy in range(size * SUB):
        for sx in range(size * SUB):
            r = trace(case, _ray(cx + (sx + 0.5) / SUB, cy + (sy + 0.5) / SUB), corners, margin)
            r = r and r[:keep]
            if r is None or (first is not None and r != first):
                return None
            first = r
    return first


def rois(case):
    """Pick the case ROIs. Deterministic; only uses this file's constants."""
    _, corners, reflected = key_quad(case)
    bubble = CASES[case][0] == "bubble"
    centre_px = _project((0.0, 0.0, 0.0))
    key_px = _project(objects(case)[0][0].key_target()[0])
    cheb = lambda a, b: max(abs(a[0] - b[0]), abs(a[1] - b[1]))  # noqa: E731
    centres = {}
    for cy in range(1, H - 1):
        for cx in range(1, W - 1):
            r = trace(case, _ray(cx + 0.5, cy + 0.5), corners)
            if r is not None and r[1:2] != (DARK,):
                centres.setdefault(r[0], []).append((cx, cy))
    block = lambda p: _block(case, p[0] - 1, p[1] - 1, corners)  # noqa: E731
    box = lambda p: [p[0] - 1, p[1] - 1, p[0] + 2, p[1] + 2]  # noqa: E731
    out = {"direct": box(next(p for p in sorted(centres["direct"], key=lambda p: (p[1], p[0])) if block(p)))}
    taken = []
    if reflected:
        key = next((p for p in sorted(centres.get("key", []), key=lambda p: cheb(p, key_px)) if block(p)), None)
        if key:
            out["key"] = box(key)
            taken.append(key)
    trans = sorted((p for p in centres["trans"] if all(cheb(p, q) >= 4 for q in taken)),
                   key=lambda p: cheb(p, centre_px))
    want = (lambda b: "bubble" in [f[0] for f in b[2] if isinstance(f[0], str)]) if bubble else (lambda b: True)
    if bubble:  # the bubble minifies the backdrop to about 3 pixels per tile: single pixels only
        near = next(p for p in trans if (b := _block(case, p[0], p[1], corners, 1)) and want(b))
        out["t_near"] = [near[0], near[1], near[0] + 1, near[1] + 1]
    else:
        near = next(p for p in trans if (b := block(p)) and want(b))
        out["t_near"] = box(near)
    far = next((p for p in sorted(trans, key=lambda p: -cheb(p, near)) if cheb(p, near) >= 6 and block(p)), None)
    if far:
        out["t_far"] = box(far)
    else:  # bubble shell: single pixel
        far = next(p for p in sorted(trans, key=lambda p: -cheb(p, near))
                   if cheb(p, near) >= 6 and _block(case, p[0], p[1], corners, 1))
        out["t_far"] = [far[0], far[1], far[0] + 1, far[1] + 1]
    for p in trans:
        if p == near:
            continue
        r = trace(case, _ray(p[0] + 0.5, p[1] + 0.5), corners, SHIFT_MARGIN)
        if r and r[3] is not None and PALETTE[r[1]] != PALETTE[r[3]] and r[1] != DARK \
                and _block(case, p[0], p[1], corners, 1, SHIFT_MARGIN, 4):
            out["t_shift"] = [p[0], p[1], p[0] + 1, p[1] + 1]
            break
    return out


def _project(p):
    f, up, right, tan_h, tan_v = camera()
    d = _sub(p, EYE)
    z = _dot(d, f)
    return (int((0.5 + _dot(d, right) / z / (2 * tan_h)) * W), int((0.5 - _dot(d, up) / z / (2 * tan_v)) * H))


def blender_main(case, seed, out_pfm, out_blend=None):
    import bpy
    import numpy as np
    from mathutils import Vector
    shape, ior, angle, thick = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("Dim")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs["Color"].default_value = (*WORLD_RGB, 1)
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0

    def material(label):
        m = bpy.data.materials.new(label)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        return m, m.node_tree, m.node_tree.nodes.new("ShaderNodeOutputMaterial")

    def emissive(label, rgb, strength):
        m, nt, o = material(label)
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*rgb, 1)
        e.inputs["Strength"].default_value = strength
        nt.links.new(e.outputs[0], o.inputs["Surface"])
        return m

    def quad(label, verts, mat):
        me = bpy.data.meshes.new(label)
        me.from_pydata(verts, [], [(0, 1, 2, 3)])
        me.materials.append(mat)
        s.collection.objects.link(bpy.data.objects.new(label, me))

    def glass(label, obj, value):
        m, nt, o = material(label)
        b = nt.nodes.new("ShaderNodeBsdfGlass")
        b.inputs["Color"].default_value = (*GLASS_RGB, 1)
        b.inputs["IOR"].default_value = value
        b.inputs["Roughness"].default_value = 0.0
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        obj.name = label
        obj.data.materials.append(m)

    def sphere(radius):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=SPHERE_SEGMENTS, ring_count=SPHERE_RINGS, radius=radius)
        bpy.ops.object.shade_smooth()
        return bpy.context.object

    tiles = [emissive(f"Tile{k}", rgb, 1.0) for k, rgb in enumerate(PALETTE)]
    for i in range(TILES_X):
        for j in range(TILES_Z):
            x0, z0 = i - 4, j - 3
            quad(f"Tile_{i}_{j}", [(x0, TILE_Y, z0), (x0 + 1, TILE_Y, z0), (x0 + 1, TILE_Y, z0 + 1),
                                   (x0, TILE_Y, z0 + 1)], tiles[tile_index(i, j)])
    _, corners, _ = key_quad(case)
    quad("Key", corners, emissive("Key", KEY_RGB, KEY_STRENGTH))

    if shape == "slab":
        bpy.ops.mesh.primitive_cube_add(size=1)
        g = bpy.context.object
        g.scale = (2 * SLAB_HALF_W, thick, 2 * SLAB_HALF_H)
        g.rotation_euler = (0, 0, math.radians(angle))
    else:
        g = sphere(SPHERE_R)
    glass("Glass", g, ior)
    if shape == "bubble":
        glass("Bubble", sphere(BUBBLE_R), 1 / ior)

    cd = bpy.data.cameras.new(CAMERA)
    cd.lens, cd.sensor_width, cd.sensor_fit = LENS, SENSOR, "AUTO"
    cam = bpy.data.objects.new(CAMERA, cd)
    s.collection.objects.link(cam)
    cam.location = EYE
    cam.rotation_euler = (Vector(LOOK) - Vector(EYE)).to_track_quat("-Z", "Y").to_euler()
    s.camera = cam
    s.frame_set(FRAME)

    r, cy = s.render, s.cycles
    r.engine, cy.device = "CYCLES", "CPU"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.film_transparent = r.use_compositing = r.use_sequencer = False
    cy.samples, cy.seed, cy.use_animated_seed = SPP, seed, False
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type = "BOX"
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = DEPTH
    cy.transparent_max_bounces = DEPTH
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.blur_glossy = 0.0
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    if out_pfm == "-":
        return
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_pfm + ".exr"
    bpy.ops.render.render(write_still=True)
    ex = bpy.data.images.load(r.filepath)
    ex.colorspace_settings.name = "Non-Color"
    px = np.array(ex.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3]  # bottom row first
    assert np.isfinite(px).all()
    with open(out_pfm, "wb") as f:
        f.write(f"PF\n{W} {H}\n-1\n".encode())
        f.write(px.astype("<f4").tobytes())


if __name__ == "__main__" and "--" in sys.argv:
    a = sys.argv[sys.argv.index("--") + 1:]
    blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
