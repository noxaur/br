"""Generator for tests/hit_clamp: original Cycles sample-clamp scenes built in Blender (no external assets).

As a module it defines CASES, the pixel ROIs (rois, y down from the top row) and, for the hit cases, which
emitters each ROI ray crosses (EXPECT, verified at import by layout_check). Under Blender,

  blender -b --factory-startup --python-exit-code 1 -P tests/hit_clamp/scene.py -- CASE SEED OUT.json [OUT.blend]
  blender -b --factory-startup --python-exit-code 1 -P tests/hit_clamp/scene.py -- CASE build OUT.blend

builds the scene and either renders one linear CPU Cycles frame and writes its ROI means and in-ROI pixel spread
to OUT.json, or only saves OUT.blend; regenerate.py exports OUT.blend with tools/export_blender.py --hit-clamp.
Every case sets Sample Clamp Direct and Indirect (0 is off) and disables roulette with min bounces at DEPTH.

Hit cases ({open, shell}-CAPS). Every glass object is a closed, outward-wound, flat-shaded box with a smooth Glass
BSDF of IOR 1, so camera rays go straight, each face crossed is one transmission and every hit is noise free.
The world is colored. Emitters face the camera; analytic lights are hidden from camera rays and seen only after
glass. Top row, one column each, emission EMIT unless noted:
  c0  emissive quad seen by the camera                          (0 transmissions)
  c1  emissive quad inside a glass slab                         (1)
  c2  emissive quad behind a glass slab                         (2)
  c3  emissive quad inside a second slab behind a first slab   (3)
  c2t emissive quad HOT_EMIT behind a TINT slab                 (2; the tint precedes the clamp)
  w2  world through an empty glass slab                         (2)
w0 is the world seen by the camera, dark the black diffuse wall behind the bottom row. The bottom row has four
panels, each a glass slab with a colored rectangle Area light (a), a colored sphere Point light (p) and a colored
emissive backdrop over the lower half (b), overlapping so the ROIs see a, p, b, a+b, a+p, p+b, a+p+b or none (n).
p1/p3 hold them inside the slab (1 transmission), p2/p4 behind it (2). Each p1/p2 source has radiance mean 0.8,
below every cap while their sums exceed some; p3/p4 are HOT times brighter. shell encloses the camera in a glass
box, adding one transmission to every path.

Portal cases (portalN-CAP) reuse the scene_parity base Ray Portal scene with a 20 W/m2 white emitter: N=1 sees it
through the tinted portal, N=2 through a second copy of the portal, N=3 also through an IOR 1 glass box enclosing
the emitter. A portal translates the ray without counting as a scattering event. CAP is off, direct (1) or
indirect (1).
"""
import json
import math
from pathlib import Path
import sys

W, H, DEPTH, FRAME, CAMERA = 240, 144, 8, 1, "HitCam"
SPP = 64
EYE, LENS, SENSOR = (0.0, -30.0, 0.0), 150.0, 36.0
WORLD = (4.5, 2.25, 0.9)
EMIT = (4.0, 2.0, 1.0)
HOT_EMIT = (8.0, 8.0, 8.0)
TINT = (1.0, 0.6, 0.3)
AREA_L, POINT_L, BACK_L = (1.6, 0.6, 0.2), (0.2, 0.6, 1.6), (0.4, 1.6, 0.4)
HOT = 5.0
POINT_R = 0.32
TOP_Z, BOT_Z = 1.2, -1.0
COLS = {"c0": -3.0, "c1": -1.8, "c2": -0.6, "c3": 0.6, "c2t": 1.8, "w2": 3.0}
PANELS = {"p1": (-2.7, 0.0, 1.0), "p2": (-0.9, 1.0, 1.0), "p3": (0.9, 0.0, HOT), "p4": (2.7, 1.0, HOT)}
WALL_Y = 2.5
SHELL = 0.6  # half size of the glass box around the camera
PORTAL_RADIANCE = 20.0

# name: (kind, shell or portal count, sample_clamp_direct, sample_clamp_indirect)
CAPS = {"off": (0.0, 0.0), "d2": (2.0, 0.0), "i2": (0.0, 2.0), "d1i3": (1.0, 3.0), "d3i1": (3.0, 1.0),
        "sub": (50.0, 50.0)}
CASES = {f"{('open', 'shell')[shell]}-{k}": ("hits", shell, *v) for shell in (0, 1) for k, v in CAPS.items()}
CASES.update({f"portal{n}-{k}": ("portal", n, *v) for n in (1, 2, 3)
              for k, v in {"off": (0.0, 0.0), "direct": (1.0, 0.0), "indirect": (0.0, 1.0)}.items()})


def panel_elements(x0, y, k):
    """Slab box (xmin xmax ymin ymax zmin zmax), area and backdrop rects (tag, xmin, xmax, zmin, zmax, y), sphere."""
    zc = BOT_Z
    slab = (x0 - 0.75, x0 + 0.75, -0.5, 0.5, zc - 0.75, zc + 0.75)
    area = ("a", x0 - 0.65, x0 + 0.25, zc - 0.65, zc + 0.65, -0.3 + y)
    back = ("b", x0 - 0.7, x0 + 0.7, zc - 0.7, zc, 0.35 + y)
    return slab, area, back, ((x0 + 0.25, y, zc), POINT_R)


def column_elements(name):
    """(emitter rect (xmin, xmax, zmin, zmax, y) or None, slab boxes) for a top-row column."""
    x = COLS[name]
    box = lambda y0, y1: (x - 0.45, x + 0.45, y0, y1, TOP_Z - 0.6, TOP_Z + 0.6)  # noqa: E731
    quad = lambda y: (x - 0.35, x + 0.35, TOP_Z - 0.45, TOP_Z + 0.45, y)  # noqa: E731
    return {"c0": (quad(0.0), []), "c1": (quad(0.0), [box(-0.3, 0.3)]), "c2": (quad(1.0), [box(-0.3, 0.3)]),
            "c3": (quad(1.3), [box(-0.3, 0.3), box(1.0, 1.6)]), "c2t": (quad(1.0), [box(-0.3, 0.3)]),
            "w2": (None, [box(-0.3, 0.3)])}[name]


def _box(p, r=1):
    """3x3 pixel box around the projection of world point p; the camera looks along +Y, horizontal sensor fit."""
    tan_h = SENSOR / 2 / LENS
    d = p[1] - EYE[1]
    x = int((0.5 + (p[0] - EYE[0]) / d / (2 * tan_h)) * W)
    y = int((0.5 - (p[2] - EYE[2]) / d / (2 * tan_h * H / W)) * H)
    return (x - r, y - r, x + r + 1, y + r + 1)


HIT_ROIS = {name: _box((x, 0.0, TOP_Z)) for name, x in COLS.items()}
EXPECT = {name: {"world"} if name == "w2" else {"e"} for name in COLS}
HIT_ROIS["w0"], EXPECT["w0"] = _box((0.0, 0.0, 0.25)), {"world"}
HIT_ROIS["dark"], EXPECT["dark"] = _box((-1.8, WALL_Y, BOT_Z)), set()
for _p, (_x, _y, _) in PANELS.items():
    for _tag, _dx, _dz in (("a", -0.45, 0.4), ("ab", -0.45, -0.4), ("ap", 0.1, 0.13), ("apb", 0.1, -0.13),
                           ("p", 0.37, 0.13), ("pb", 0.37, -0.13), ("b", 0.6, -0.55), ("n", 0.6, 0.55)):
        HIT_ROIS[f"{_p}.{_tag}"] = _box((_x + _dx, _y, BOT_Z + _dz))
        EXPECT[f"{_p}.{_tag}"] = set(_tag) - {"n"}
PORTAL_ROIS = {"centre": (W // 2 - 2, H // 2 - 2, W // 2 + 2, H // 2 + 2)}


def rois(case):
    return HIT_ROIS if CASES[case][0] == "hits" else PORTAL_ROIS


def layout_check():
    """Every corner ray of every hit ROI crosses exactly the expected emitters and lies inside its slabs."""
    tan_h = SENSOR / 2 / LENS
    for name, (x0, y0, x1, y1) in HIT_ROIS.items():
        for px in (x0, x1):
            for py in (y0, y1):
                d = ((2 * px / W - 1) * tan_h, 1.0, (1 - 2 * py / H) * tan_h * H / W)
                at = lambda y: (EYE[0] + d[0] * (y - EYE[1]), EYE[2] + d[2] * (y - EYE[1]))  # noqa: E731
                inside = lambda r, y: r[0] < at(y)[0] < r[1] and r[2] < at(y)[1] < r[3]  # noqa: E731
                slabs, hit = [], set()
                if name in COLS:
                    quad, slabs = column_elements(name)
                    hit = {"e"} if quad and inside(quad[:4], quad[4]) else {"world"}
                elif name == "w0":
                    hit = {"world"}
                    for c in COLS:
                        for b in column_elements(c)[1]:
                            assert not inside((b[0], b[1], b[4], b[5]), b[2]), name
                elif name != "dark":
                    slab, area, back, (c, r) = panel_elements(*PANELS[name.split(".")[0]])
                    slabs = [slab]
                    hit = {rect[0] for rect in (area, back) if inside(rect[1:5], rect[5])}
                    n = math.sqrt(sum(v * v for v in d))
                    w = [ci - oi for ci, oi in zip(c, EYE)]
                    t = sum(a * b / n for a, b in zip(w, d))
                    if sum(v * v for v in w) - t * t < r * r:
                        hit.add("p")
                for b in slabs:
                    face = (b[0], b[1], b[4], b[5])
                    assert inside(face, b[2]) and inside(face, b[3]), (name, "leaves its slab")
                assert hit == EXPECT[name], (name, px, py, hit, EXPECT[name])


layout_check()


def blender_main(case, seed, out_json, out_blend=None):
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    kind, count, cap_d, cap_i = CASES[case]

    def material(label):
        m = bpy.data.materials.new(label)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        return m, m.node_tree, m.node_tree.nodes.new("ShaderNodeOutputMaterial")

    def emission(label, rgb):
        m, nt, o = material(label)
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*rgb, 1)
        nt.links.new(e.outputs[0], o.inputs["Surface"])
        return m

    def glass(label, rgb):
        m, nt, o = material(label)
        b = nt.nodes.new("ShaderNodeBsdfGlass")
        b.distribution = "GGX"
        b.inputs["Color"].default_value = (*rgb, 1)
        b.inputs["Roughness"].default_value = 0.0
        b.inputs["IOR"].default_value = 1.0
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        return m

    def add(label, verts, faces, m):
        me = bpy.data.meshes.new(label)
        me.from_pydata(verts, [], faces)
        for p in me.polygons:
            p.use_smooth = False
        me.materials.append(m)
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(label, me))
        return me

    def box(label, b, m):
        x0, x1, y0, y1, z0, z1 = b
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        me = add(label, v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m)
        bm = bmesh.new()
        bm.from_mesh(me)
        before = [f.normal.copy() for f in bm.faces]
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        assert all(a.dot(f.normal) > 0.99 for a, f in zip(before, bm.faces)), f"{label} is not wound outward"
        bm.free()

    def quad(label, x0, x1, z0, z1, y, m):
        add(label, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [(0, 1, 2, 3)], m)

    def light(label, kind, rgb, energy):
        ld = bpy.data.lights.new(label, kind)
        ld.color = [c / max(rgb) for c in rgb]
        ld.energy = max(rgb) * energy
        ob = bpy.data.objects.new(label, ld)
        ob.visible_camera = False
        bpy.context.scene.collection.objects.link(ob)
        return ob

    if kind == "portal":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scene_parity"))
        import scene as portal_scene
        portal_scene.RADIANCE = PORTAL_RADIANCE
        portal_scene.main("base", "portal", out_blend or str(Path(out_json).with_suffix(".blend")))
        s = bpy.context.scene
        s.camera.name = CAMERA
        if count >= 2:  # a second copy of the portal 1 below where the first one sends the central ray
            ob = s.objects["portal"].copy()
            ob.location = (10, 0, -1)
            s.collection.objects.link(ob)
            s.objects["target"].location.x += 10
        if count == 3:  # the emitter at z = -2 lies inside the box
            box("Box", (16, 24, -4, 4, -3.5, -1.5), glass("Clear", (1, 1, 1)))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s = bpy.context.scene
        s.world = bpy.data.worlds.new("Sky")
        s.world.use_nodes = True
        s.world.node_tree.nodes["Background"].inputs["Color"].default_value = (*WORLD, 1)
        clear, tinted = glass("Clear", (1, 1, 1)), glass("Tinted", TINT)
        lamp, hot_lamp = emission("Lamp", EMIT), emission("HotLamp", HOT_EMIT)
        for name in COLS:
            q, boxes = column_elements(name)
            for i, b in enumerate(boxes):
                box(f"{name}-slab{i}", b, tinted if name == "c2t" else clear)
            if q:
                quad(f"{name}-emit", *q, hot_lamp if name == "c2t" else lamp)
        wall, nt, o = material("Wall")
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (0, 0, 0, 1)
        nt.links.new(d.outputs[0], o.inputs["Surface"])
        quad("Wall", -6.0, 6.0, -3.0, -0.1, WALL_Y, wall)
        for p, (x0, y, k) in PANELS.items():
            slab, area, back, (centre, r) = panel_elements(x0, y, k)
            box(f"{p}-slab", slab, clear)
            quad(f"{p}-back", *back[1:], emission(f"{p}-backdrop", [k * c for c in BACK_L]))
            # Rectangle Area light, Normalize, spread 180: radiance = power x color / (pi x area).
            sx, sz = area[2] - area[1], area[4] - area[3]
            ob = light(f"{p}-area", "AREA", [k * c for c in AREA_L], math.pi * sx * sz)
            ob.data.shape, ob.data.size, ob.data.size_y = "RECTANGLE", sx, sz
            ob.data.normalize, ob.data.spread = True, math.pi
            # Local -Z faces the camera (-Y): local X = +X, local Y = -Z, local Z = +Y.
            ob.matrix_world = (Matrix.Translation(((area[1] + area[2]) / 2, area[5], (area[3] + area[4]) / 2))
                               @ Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0))).to_4x4())
            # Sphere Point light: radiance = power x color / (4 pi x pi r^2).
            ob = light(f"{p}-point", "POINT", [k * c for c in POINT_L], 4 * math.pi * math.pi * r * r)
            ob.data.shadow_soft_size = r
            ob.location = centre
        if count:
            box("Shell", tuple(e + sign * SHELL for e in EYE for sign in (-1, 1)), clear)
        cd = bpy.data.cameras.new(CAMERA)
        cd.lens, cd.sensor_width, cd.sensor_fit, cd.clip_start = LENS, SENSOR, "HORIZONTAL", 0.05
        cam = bpy.data.objects.new(CAMERA, cd)
        s.collection.objects.link(cam)
        cam.location = EYE
        cam.rotation_euler = Vector((0, 1, 0)).to_track_quat("-Z", "Z").to_euler()
        s.camera = cam
    s.frame_set(FRAME)
    r, cy = s.render, s.cycles
    r.engine, cy.device = "CYCLES", "CPU"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.film_transparent = r.use_compositing = r.use_sequencer = False
    cy.samples, cy.seed, cy.use_animated_seed = SPP, seed or 1, False
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type, cy.filter_width = "BOX", 1.0
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = DEPTH
    cy.transparent_max_bounces = cy.min_light_bounces = cy.min_transparent_bounces = DEPTH
    cy.blur_glossy = 0.0
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.use_light_tree = True
    cy.sample_clamp_direct, cy.sample_clamp_indirect = cap_d, cap_i
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    if seed is None:
        return
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_json + ".exr"
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(r.filepath)
    image.colorspace_settings.name = "Non-Color"
    px = np.array(image.pixels[:], dtype=np.float64).reshape(H, W, 4)[::-1, :, :3]  # top row first
    Path(r.filepath).unlink()
    assert np.isfinite(px).all()
    cells = {k: px[y0:y1, x0:x1] for k, (x0, y0, x1, y1) in rois(case).items()}
    json.dump(dict(case=case, seed=seed, blender=bpy.app.version_string,
                   rois={k: v.mean(axis=(0, 1)).tolist() for k, v in cells.items()},
                   pixel_spread={k: float((v.max(axis=(0, 1)) - v.min(axis=(0, 1))).max()) for k, v in cells.items()}),
              open(out_json, "w"))


if __name__ == "__main__" and "--" in sys.argv:
    a = sys.argv[sys.argv.index("--") + 1:]
    if a[1] == "build":
        blender_main(a[0], None, None, a[2])
    else:
        blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
