"""Generator for tests/glass_points: original Point light scenes seen only through or in smooth glass, in Blender.

As a module it defines the cases, the pixel ROIs (rois), a frozen pixel bound (bound) and a first-order analytic
estimate (estimate) that regenerate.py prints next to Cycles as a layout check. Under Blender,

  blender -b --factory-startup --python-exit-code 1 -P tests/glass_points/scene.py -- CASE SEED OUT.json [OUT.blend]
  blender -b --factory-startup --python-exit-code 1 -P tests/glass_points/scene.py -- CASE build OUT.blend

builds the scene and either renders one linear Cycles CPU frame and writes its ROI means to OUT.json, or only
saves OUT.blend; regenerate.py exports OUT.blend (tools/export_blender.py unless EXPORTER is set).

Every scene has a cool constant world and no diffuse surface except an optional black occluder, so the ROIs are
lit through specular paths only. Glass objects are closed, outward-wound, flat-shaded boxes with one smooth Glass
BSDF (white, IOR 1.5, roughness 0). Lights are Blender Point lights with a finite Radius (shadow_soft_size),
Soft Falloff on, exposure 0 and explicit per-ray visibility; Cycles clamping is off.

Measured Cycles 5.3 behaviour these cases pin down: a ray that may see the light gains color x power /
(4 pi^2 R^2) from a disc of radius R through the light centre facing the ray. The light occludes nothing, so
the world behind it adds. Camera rays need Camera visibility (bpy.data.objects.new leaves it off, so every case
sets all five flags), rays leaving a refraction need Transmission and rays leaving a reflection need Glossy;
internal reflections that leave by refraction count as transmission. A ray starting past the centre plane
misses the light even within R of its centre, R = 0 is never seen, and overlapping lights add.

air: no glass and the lamp is hidden from camera rays; slab: a 6 x 0.4 x 2 box at normal incidence (two crossings)
with the light 4 m behind; box: a 3 x 3 x 2 glass box containing the light (one crossing); offset: a 6 x 1.6 x 2
box turned 50 degrees, which shifts the light's image sideways by about six pixels (ghost is where the light
would appear without glass); reflect: a 0.4 m slab turned 75 degrees with the light 3 m along the ROI's mirror
direction; past: the light centre 0.15 m in front of the slab, so transmitted rays start inside its radius but
past its centre; occluded: a black diffuse quad between slab and light; pair: two overlapping lights of
different radius and color. No external assets.
"""
import json
import math
import sys

W, H, DEPTH, FRAME, CAMERA = 48, 36, 8, 1, "PointCam"
EYE, LOOK, LENS, SENSOR = (0.0, -8.0, 1.0), (0.0, 0.0, 1.0), 85.0, 36.0
WORLD = (0.1, 0.25, 0.6)
WARM, ORANGE, AZURE = (1.0, 0.6, 0.25), (1.0, 0.5, 0.0), (0.0, 0.5, 1.0)
IOR = 1.5
BEHIND = (0.0, 4.0, 1.0)
VIS = ("camera", "diffuse", "glossy", "transmission", "volume_scatter")
# Isolate light hits after glass. Direct camera visibility is outside the supported subset.
ALL = set(VIS) - {"camera"}
NO_TRANSMISSION, NO_GLOSSY, NONE = ALL - {"transmission"}, ALL - {"glossy"}, set()
# Glass: (size x y z, centre, angle about +Z in degrees). The ROI targets the front face centre.
SLAB = ((6.0, 0.4, 2.0), (0.0, 0.0, 1.0), 0.0)
BOX = ((3.0, 3.0, 2.0), (0.0, 1.5, 1.0), 0.0)
THICK = ((6.0, 1.6, 2.0), (0.0, 0.0, 1.0), 50.0)
TURNED = ((6.0, 0.4, 2.0), (0.0, 0.0, 1.0), 75.0)
OCCLUDER = [(-2.0, 3.0, 0.0), (2.0, 3.0, 0.0), (2.0, 3.0, 2.0), (-2.0, 3.0, 2.0)]


def light(where=BEHIND, radius=0.5, power=100.0, rgb=WARM, vis=ALL):
    return dict(where=where, radius=radius, power=power, rgb=rgb, vis=vis)


# name: (glass or None, [lights], view "transmit" or "reflect", black occluder). where "reflect" places the light
# 3 m along the ROI's mirror direction.
CASES = {
    "point_air": (None, [light()], "transmit", False),
    "point_slab": (SLAB, [light()], "transmit", False),
    "point_small": (SLAB, [light(radius=0.35)], "transmit", False),
    "point_bright": (SLAB, [light(power=250.0)], "transmit", False),
    "point_zero": (SLAB, [light(radius=0.0)], "transmit", False),
    "point_box": (BOX, [light(where=(0.0, 1.5, 1.0))], "transmit", False),
    "point_no_transmission": (SLAB, [light(vis=NO_TRANSMISSION)], "transmit", False),
    "point_no_glossy": (SLAB, [light(vis=NO_GLOSSY)], "transmit", False),
    "point_disabled": (SLAB, [light(vis=NONE)], "transmit", False),
    "point_reflect": (TURNED, [light(where="reflect")], "reflect", False),
    "point_reflect_no_glossy": (TURNED, [light(where="reflect", vis=NO_GLOSSY)], "reflect", False),
    "point_past": (SLAB, [light(where=(0.0, -0.35, 1.0))], "transmit", False),
    "point_offset": (THICK, [light(radius=0.3)], "transmit", False),
    "point_occluded": (SLAB, [light()], "transmit", True),
    "point_pair": (SLAB, [light(where=(0.2, 4.0, 1.0), rgb=ORANGE),
                          light(where=(0.0, 4.0, 1.0), radius=0.4, power=60.0, rgb=AZURE)], "transmit", False),
}
ROI_RADIUS = 1


def _add(a, b, k=1.0): return tuple(x + k * y for x, y in zip(a, b))
def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _norm(a): return tuple(x / math.sqrt(_dot(a, a)) for x in a)
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def camera():
    """Blender's track-to (-Z forward, Y up) basis and vertical field of view for a horizontal sensor fit."""
    f = _norm(_sub(LOOK, EYE))
    up = _norm(tuple(z - _dot((0, 0, 1), f) * c for z, c in zip((0, 0, 1), f)))
    tan_h = SENSOR / 2 / LENS
    return f, up, _cross(f, up), tan_h, tan_h * H / W


def glass_frame(glass):
    """(front face centre, outward front normal, thickness) of a glass box turned about +Z."""
    size, centre, angle = glass
    a = math.radians(angle)
    n = (math.sin(a), -math.cos(a), 0.0)
    return _add(centre, n, size[1] / 2), n, size[1]


def target(case):
    glass = CASES[case][0] or SLAB
    return glass_frame(glass)[0]


def mirror(case):
    p, n, _ = glass_frame(CASES[case][0])
    d = _norm(_sub(p, EYE))
    return _add(d, n, -2 * _dot(d, n))


def position(case, spec):
    if spec["where"] == "reflect":
        return _add(target(case), mirror(case), 3.0)
    return spec["where"]


def radiance(spec):
    """Cycles' Point light radiance for a ray that sees it."""
    r = spec["radius"]
    return tuple(spec["power"] * c / (4 * math.pi ** 2 * r * r) if r > 0 else 0.0 for c in spec["rgb"])


def pixel_ray(px, py):
    f, up, right, tan_h, tan_v = camera()
    sx, sy = (2 * (px + 0.5) / W - 1) * tan_h, (1 - 2 * (py + 0.5) / H) * tan_v
    return _norm(tuple(a + sx * b + sy * c for a, b, c in zip(f, right, up)))


def through(glass, d):
    """Origin and direction of the eye ray d after crossing a glass box's front and back faces (parallel exit)."""
    p, n, t = glass_frame(glass)
    s = _dot(_sub(p, EYE), n) / _dot(d, n)
    hit = _add(EYE, d, s)
    cos_i = -_dot(d, n)
    k = 1 / IOR
    inner = _norm(_add(tuple(k * x for x in d), n, k * cos_i - math.sqrt(1 - k * k * (1 - cos_i * cos_i))))
    back = _add(hit, inner, t / -_dot(inner, n))
    return back, d


def miss(origin, d, centre):
    """Distance from centre to the ray, or inf when centre lies behind the origin."""
    v = _sub(centre, origin)
    s = _dot(v, d)
    return math.sqrt(max(_dot(v, v) - s * s, 0.0)) if s > 0 else math.inf


def _box(cx, cy):
    r = ROI_RADIUS
    return (cx - r, cy - r, cx + r + 1, cy + r + 1)


def _project(point):
    f, up, right, tan_h, tan_v = camera()
    d = _sub(point, EYE)
    return (int((0.5 + _dot(d, right) / _dot(d, f) / (2 * tan_h)) * W),
            int((0.5 - _dot(d, up) / _dot(d, f) / (2 * tan_v)) * H))


def rois(case):
    """Pixel boxes (x0, y0, x1, y1), y down from the top row: glass, whole frame and, for offset, ghost."""
    glass, lights, _, _ = CASES[case]
    out = {"glass": _box(*_project(target(case))), "frame": (0, 0, W, H)}
    if case == "point_offset":
        centre = position(case, lights[0])
        best = min(((miss(*through(glass, pixel_ray(x, y)), centre), x, y) for x in range(W) for y in range(H)))
        out["glass"], out["ghost"] = _box(best[1], best[2]), _box(*_project(centre))
    return out


def fresnel(cos_i, eta):
    g2 = eta * eta - 1 + cos_i * cos_i
    if g2 < 0:
        return 1.0
    g = math.sqrt(g2)
    a = (g - cos_i) / (g + cos_i)
    b = (cos_i * (g + cos_i) - 1) / (cos_i * (g - cos_i) + 1)
    return 0.5 * a * a * (1 + b * b)


def bound(case):
    """Brightest radiance a ray can carry back: every light seen once, plus one internal Fresnel return, over the
    world."""
    f0 = fresnel(1.0, IOR)
    total = [w for w in WORLD]
    for spec in CASES[case][1]:
        total = [t + (1 + f0) * l for t, l in zip(total, radiance(spec))]
    return max(total)


def estimate(case):
    """Leading-order glass ROI radiance along the ray to target(case); a layout check, never frozen or scored."""
    glass, lights, view, occluded = CASES[case]
    seen = [0.0, 0.0, 0.0]
    if glass is None:
        seen = [w for w in WORLD]
        for spec in lights:
            if "camera" in spec["vis"]:
                seen = [a + b for a, b in zip(seen, radiance(spec))]
        return seen
    p, n, _ = glass_frame(glass)
    d = _norm(_sub(p, EYE))
    f = fresnel(-_dot(d, n), IOR)
    single = glass is BOX
    t = 1 - f if single else (1 - f) ** 2 / (1 - f * f)
    r = f if single else 2 * f / (1 + f)
    behind, front = [0.0] * 3, [0.0] * 3
    for spec in lights:
        if case == "point_offset":
            continue  # the target is not on the light's image here
        c = position(case, spec)
        if view == "reflect" or _dot(_sub(c, p), n) > 0:
            if "glossy" in spec["vis"]:
                front = [a + b for a, b in zip(front, radiance(spec))]
        elif "transmission" in spec["vis"] and not occluded:
            behind = [a + b for a, b in zip(behind, radiance(spec))]
    for i, w in enumerate(WORLD):
        seen[i] = r * (front[i] + w) + t * (behind[i] + (0.0 if occluded else w))
    return seen


def box_mesh(size):
    x, y, z = (s / 2 for s in size)
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    return v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def blender_main(case, seed, out_json, out_blend=None):
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Vector
    glass, lights, _, occluded = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("Sky")
    s.world.use_nodes = True
    bg = s.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*WORLD, 1)
    bg.inputs["Strength"].default_value = 1.0

    def material(label):
        m = bpy.data.materials.new(label)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        return m, m.node_tree, m.node_tree.nodes.new("ShaderNodeOutputMaterial")

    for i, spec in enumerate(lights):
        ld = bpy.data.lights.new(f"Point{i}", "POINT")
        ld.energy, ld.color, ld.shadow_soft_size = spec["power"], spec["rgb"], spec["radius"]
        ld.use_soft_falloff, ld.exposure = True, 0.0
        ob = bpy.data.objects.new(f"Point{i}", ld)
        ob.location = position(case, spec)
        for ray in VIS:
            setattr(ob, "visible_" + ray, ray in spec["vis"])
        s.collection.objects.link(ob)

    if occluded:
        m, nt, o = material("Occluder")
        b = nt.nodes.new("ShaderNodeBsdfDiffuse")
        b.inputs["Color"].default_value = (0, 0, 0, 1)
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        me = bpy.data.meshes.new("Occluder")
        me.from_pydata(OCCLUDER, [], [(0, 1, 2, 3)])
        me.materials.append(m)
        s.collection.objects.link(bpy.data.objects.new("Occluder", me))

    if glass:
        size, centre, angle = glass
        m, nt, o = material("Glass")
        b = nt.nodes.new("ShaderNodeBsdfGlass")
        b.distribution = "GGX"
        b.inputs["Color"].default_value = (1, 1, 1, 1)
        b.inputs["Roughness"].default_value = 0.0
        b.inputs["IOR"].default_value = IOR
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        me = bpy.data.meshes.new("Glass")
        verts, faces = box_mesh(size)
        me.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(me)
        before = [f.normal.copy() for f in bm.faces]
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        assert all(a.dot(f.normal) > 0.99 for a, f in zip(before, bm.faces)), "glass is not wound outward"
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = False
        me.materials.append(m)
        ob = bpy.data.objects.new("Glass", me)
        ob.location, ob.rotation_euler = centre, (0, 0, math.radians(angle))
        s.collection.objects.link(ob)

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
    cy.samples, cy.seed, cy.use_animated_seed = 1024, seed or 1, False
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type, cy.filter_width = "BOX", 1.0
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = DEPTH
    cy.blur_glossy = 0.0
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    s.view_settings.exposure, s.view_settings.gamma = 0.0, 1.0
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    if seed is None:
        return
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_json + ".exr"
    bpy.ops.render.render(write_still=True)
    ex = bpy.data.images.load(r.filepath)
    ex.colorspace_settings.name = "Non-Color"
    px = np.array(ex.pixels[:], dtype=np.float64).reshape(H, W, 4)[::-1, :, :3]  # top row first
    assert np.isfinite(px).all()
    means = {k: px[y0:y1, x0:x1].mean(axis=(0, 1)).tolist() for k, (x0, y0, x1, y1) in rois(case).items()}
    json.dump(dict(case=case, seed=seed, spp=cy.samples, blender=bpy.app.version_string,
                   frame_max=float(px.max()), rois=means), open(out_json, "w"))


if __name__ == "__main__" and "--" in sys.argv:
    a = sys.argv[sys.argv.index("--") + 1:]
    if a[1] == "build":
        blender_main(a[0], None, None, a[2])
    else:
        blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
