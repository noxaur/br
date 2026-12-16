"""Generator for tests/glass_paths: original smooth-dielectric scenes built in Blender.

As a module it defines the cases, the pixel ROIs (rois) and a first-order analytic estimate (estimate) that
regenerate.py prints next to Cycles as a check of the scene layout. Under Blender,

  blender -b --factory-startup --python-exit-code 1 -P tests/glass_paths/scene.py -- CASE SEED OUT.json [OUT.blend]
  blender -b --factory-startup --python-exit-code 1 -P tests/glass_paths/scene.py -- CASE build OUT.blend

builds the scene and either renders one linear Cycles CPU frame and writes its ROI means to OUT.json, or only
saves OUT.blend; regenerate.py exports OUT.blend with tools/export_blender.py.

Every scene has a cool constant world, which is what reflections see, and one warm two-sided emissive quad,
which is placed to catch transmitted rays only. Glass objects are closed, consistently outward-wound, flat-shaded
meshes with one smooth (roughness 0) material: a Glass BSDF, or a Principled BSDF with Transmission Weight 1,
Metallic 0 and default white Specular Tint. There are no diffuse surfaces, so every ROI is lit through specular
paths only. Glass BSDF Color tints reflection and each transmission; Principled reflection is white and each
transmission is tinted by sqrt(Base Color). The tint pairs at 0 degrees (mostly transmission) and 75 degrees
(strong reflection) separate the two.

slab cases: a 6 x 0.4 x 2 box turned by the given angle about +Z (the ROI rays meet its front face about
1.4 degrees more obliquely);
transmission leaves parallel to the incident ray and lands on the emitter, reflection leaves to the side or back
and sees the world. prism cases: a closed right-angle prism. The camera ray enters a leg face at normal incidence,
meets the hypotenuse from inside at 45 degrees, and with total internal reflection leaves through the other leg
onto the emitter; when the hypotenuse transmits, the ray escapes to the world. The critical angle is 41.8 degrees
at IOR 1.5, 43.6 at 1.45 and 46.4 at 1.38. control has no glass.

area_* cases replace the emissive quad with one Blender Area light (LIGHTS), default Normalize, Spread 180 degrees
and camera visibility off, so it is seen only through or in the glass. Cycles gives a smooth-glass ray that meets
its front a radiance of power x color / (pi x area), with area |U||V| for a rectangle and pi/4 |U||V| for an
ellipse; the light occludes nothing, so the world behind it adds, and its back shows only the world. behind
lights sit 4 m beyond a normal-incidence slab facing the camera; reflect lights sit 3 m from a 75 degree slab
along the ROI's mirror direction, facing the glass. area_occluded puts a black diffuse quad between the slab and
the light, area_back turns the light away and area_air removes the glass. No external assets.
"""
import json
import math
import sys

W, H, DEPTH, FRAME, CAMERA = 48, 36, 8, 1, "GlassCam"
EYE, LOOK, LENS, SENSOR = (0.0, -8.0, 1.0), (0.0, 0.0, 1.0), 85.0, 36.0
WORLD = (0.1, 0.25, 0.6)
EMIT = (1.0, 0.6, 0.25)
TINT = (0.9, 0.6, 0.3)
CLEAR = (0.8, 0.7, 0.5)
WHITE = (1.0, 1.0, 1.0)
SLAB = (6.0, 0.4, 2.0)  # x width, y thickness, z height; centred at (0, 0, 1) before rotation about +Z
PRISM_LEG = 2.0
# Slab emitter: catches parallel transmitted rays (shifted towards -x) but no reflection (which leaves towards +x).
SLAB_EMITTER = [(-3.0, 4.0, 0.6), (0.45, 4.0, 0.6), (0.45, 4.0, 1.4), (-3.0, 4.0, 1.4)]
# Prism emitter: on the -x side, where totally reflected rays leave the second leg.
PRISM_EMITTER = [(-5.0, -2.5, -1.0), (-5.0, 2.5, -1.0), (-5.0, 2.5, 3.0), (-5.0, -2.5, 3.0)]

# name: (shape, angle in degrees for slabs, material) with material None, ("glass", rgb, ior) or
# ("principled", base rgb, ior).
CASES = {
    "control": ("slab", 0.0, None),
    "normal": ("slab", 0.0, ("glass", WHITE, 1.5)),
    "grazing": ("slab", 75.0, ("glass", WHITE, 1.5)),
    "near_grazing": ("slab", 86.0, ("glass", WHITE, 1.5)),
    "tint": ("slab", 0.0, ("glass", TINT, 1.5)),
    "principled_tint": ("slab", 0.0, ("principled", TINT, 1.5)),
    "tint_grazing": ("slab", 75.0, ("glass", TINT, 1.5)),
    "principled_grazing": ("slab", 75.0, ("principled", TINT, 1.5)),
    "ior_one": ("slab", 60.0, ("glass", CLEAR, 1.0)),
    "ior_near_one": ("slab", 60.0, ("glass", CLEAR, 1.001)),
    "tir": ("prism", 0.0, ("glass", WHITE, 1.5)),
    "tir_edge": ("prism", 0.0, ("glass", TINT, 1.45)),
    "subcritical": ("prism", 0.0, ("glass", WHITE, 1.38)),
}
# Area light cases: (Blender shape, power in W, "behind" or "reflect", faces the glass, black occluder).
AREA_RGB, AREA_SIZE = (1.0, 0.6, 0.25), (1.6, 0.8)
LIGHTS = {
    "area_air": ("RECTANGLE", 10.0, "behind", True, False),
    "area_rect": ("RECTANGLE", 10.0, "behind", True, False),
    "area_ellipse": ("ELLIPSE", 10.0, "behind", True, False),
    "area_rect_bright": ("RECTANGLE", 25.0, "behind", True, False),
    "area_back": ("RECTANGLE", 10.0, "behind", False, False),
    "area_occluded": ("RECTANGLE", 10.0, "behind", True, True),
    "area_reflect_rect": ("RECTANGLE", 10.0, "reflect", True, False),
    "area_reflect_ellipse": ("ELLIPSE", 10.0, "reflect", True, False),
}
CASES.update({
    "area_air": ("slab", 0.0, None),
    "area_rect": ("slab", 0.0, ("glass", WHITE, 1.5)),
    "area_ellipse": ("slab", 0.0, ("glass", WHITE, 1.5)),
    "area_rect_bright": ("slab", 0.0, ("glass", WHITE, 1.5)),
    "area_back": ("slab", 0.0, ("glass", WHITE, 1.5)),
    "area_occluded": ("slab", 0.0, ("glass", WHITE, 1.5)),
    "area_reflect_rect": ("slab", 75.0, ("glass", WHITE, 1.5)),
    "area_reflect_ellipse": ("slab", 75.0, ("glass", WHITE, 1.5)),
})
OCCLUDER = [(-2.0, 3.0, 0.0), (2.0, 3.0, 0.0), (2.0, 3.0, 2.0), (-2.0, 3.0, 2.0)]
ROI_RADIUS = 1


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


def target(case):
    """World point the glass ROI is centred on: the front face centre of the slab or the prism entry leg."""
    shape, angle, _ = CASES[case]
    if shape == "prism":
        return (0.0, -PRISM_LEG / 2, 1.0)
    a = math.radians(angle)
    return (SLAB[1] / 2 * math.sin(a), -SLAB[1] / 2 * math.cos(a), 1.0)


def rois(case):
    """Pixel boxes (x0, y0, x1, y1), y down from the top row: the glass ROI and the whole frame."""
    f, up, right, tan_h, tan_v = camera()
    d = _sub(target(case), EYE)
    cx = int((0.5 + _dot(d, right) / _dot(d, f) / (2 * tan_h)) * W)
    cy = int((0.5 - _dot(d, up) / _dot(d, f) / (2 * tan_v)) * H)
    r = ROI_RADIUS
    return {"glass": (cx - r, cy - r, cx + r + 1, cy + r + 1), "frame": (0, 0, W, H)}


def slab_normal(case):
    a = math.radians(CASES[case][1])
    return (math.sin(a), -math.cos(a), 0.0)


def area_light(case):
    """(centre, emission direction, radiance RGB) of the case's Area light in Cycles' convention."""
    shape, power, place, facing, _ = LIGHTS[case]
    if place == "behind":
        centre, emit = (0.0, 4.0, 1.0), (0.0, -1.0, 0.0)
    else:
        p, d, n = target(case), _norm(_sub(target(case), EYE)), slab_normal(case)
        mirror = tuple(x - 2 * _dot(d, n) * y for x, y in zip(d, n))
        centre, emit = tuple(a + 3.0 * b for a, b in zip(p, mirror)), tuple(-x for x in mirror)
    if not facing:
        emit = tuple(-x for x in emit)
    area = AREA_SIZE[0] * AREA_SIZE[1] * (math.pi / 4 if shape == "ELLIPSE" else 1.0)
    return centre, emit, tuple(power * c / (math.pi * area) for c in AREA_RGB)


def bound(case):
    """Brightest radiance any ray can carry back: the emissive quad hides the world, an Area light adds to it."""
    if case in LIGHTS:
        return max(l + w for l, w in zip(area_light(case)[2], WORLD))
    return max(max(EMIT), max(WORLD))


def fresnel(cos_i, eta):
    """Unpolarized dielectric reflectance for a ray meeting a boundary with relative IOR eta (transmitted side over
    incident side)."""
    g2 = eta * eta - 1 + cos_i * cos_i
    if g2 < 0:
        return 1.0
    g = math.sqrt(g2)
    a = (g - cos_i) / (g + cos_i)
    b = (cos_i * (g + cos_i) - 1) / (cos_i * (g - cos_i) + 1)
    return 0.5 * a * a * (1 + b * b)


def estimate(case):
    """Analytic glass ROI radiance along the ray to target(case): geometric series for the slab, leading paths for
    the prism.
    Only for checking the layout against Cycles; never frozen or scored."""
    shape, angle, mat = CASES[case]
    if case in LIGHTS:
        _, _, place, facing, occluded = LIGHTS[case]
        light = area_light(case)[2] if facing else (0.0, 0.0, 0.0)
        if mat is None:
            return list(WORLD)
        f = fresnel(-_dot(_norm(_sub(target(case), EYE)), slab_normal(case)), mat[2])
        t, r = (1 - f) ** 2 / (1 - f * f), 2 * f / (1 + f)
        if place == "reflect":
            return [r * (l + w) + t * w for l, w in zip(light, WORLD)]
        return [r * w + (0.0 if occluded else t * (l + w)) for l, w in zip(light, WORLD)]
    if mat is None:
        return list(EMIT)
    kind, rgb, ior = mat
    out = []
    for c, a_c, w_c in zip(rgb, EMIT, WORLD):
        refl, trans = (1.0, math.sqrt(c)) if kind == "principled" else (c, c)
        if shape == "slab":
            a = math.radians(angle)
            f = fresnel(-_dot(_norm(_sub(target(case), EYE)), (math.sin(a), -math.cos(a), 0.0)), ior)
            loop = 1 - (refl * f) ** 2
            t = trans * trans * (1 - f) ** 2 / loop
            r = refl * f + trans * trans * (1 - f) ** 2 * refl * f / loop
            out.append(t * a_c + r * w_c)
        else:
            f0 = fresnel(1.0, ior)
            fh = fresnel(math.cos(math.radians(45)), 1 / ior)
            # Back to the world: entry reflection, hypotenuse transmission, and the exit leg's internal reflection
            # returning through the hypotenuse and the entry leg.
            back = (refl * f0 + trans * trans * (1 - f0) * (1 - fh)
                    + trans * trans * refl ** 3 * (1 - f0) ** 2 * f0 * fh * fh)
            out.append(trans * trans * refl * (1 - f0) ** 2 * fh * a_c + back * w_c)
    return out


def box_mesh(size):
    x, y, z = (s / 2 for s in size)
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    return v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def prism_mesh(leg):
    h = leg / 2
    tri = [(-h, -h), (h, -h), (-h, h)]  # right angle at (-h, -h); hypotenuse faces +x+y
    v = [(x, y, -h) for x, y in tri] + [(x, y, h) for x, y in tri]
    return v, [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]


def blender_main(case, seed, out_json, out_blend=None):
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    shape, angle, mat = CASES[case]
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

    def closed(label, verts, faces, m, location=(0, 0, 0), rotation=(0, 0, 0)):
        me = bpy.data.meshes.new(label)
        me.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(me)
        assert all(e.is_manifold for e in bm.edges) and all(len(e.link_faces) == 2 for e in bm.edges), label
        before = [f.normal.copy() for f in bm.faces]
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        assert all(a.dot(f.normal) > 0.99 for a, f in zip(before, bm.faces)), f"{label} is not wound outward"
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = False
        me.materials.append(m)
        ob = bpy.data.objects.new(label, me)
        ob.location, ob.rotation_euler = location, rotation
        s.collection.objects.link(ob)

    def quad(label, verts, m):
        me = bpy.data.meshes.new(label)
        me.from_pydata(verts, [], [(0, 1, 2, 3)])
        me.materials.append(m)
        s.collection.objects.link(bpy.data.objects.new(label, me))

    if case in LIGHTS:
        light_shape, power, _, _, occluded = LIGHTS[case]
        centre, emit, _ = area_light(case)
        ld = bpy.data.lights.new("Area", "AREA")
        ld.shape, ld.energy, ld.color = light_shape, power, AREA_RGB
        ld.size, ld.size_y = AREA_SIZE
        ld.normalize, ld.spread = True, math.pi
        ob = bpy.data.objects.new("Area", ld)
        ob.visible_camera = False
        z = Vector(emit).normalized() * -1  # Blender lights emit along local -Z
        x = Vector((0, 0, 1)).cross(z).normalized()
        ob.matrix_world = Matrix.Translation(centre) @ Matrix((x, z.cross(x), z)).transposed().to_4x4()
        s.collection.objects.link(ob)
        if occluded:
            m, nt, o = material("Occluder")
            b = nt.nodes.new("ShaderNodeBsdfDiffuse")
            b.inputs["Color"].default_value = (0, 0, 0, 1)
            nt.links.new(b.outputs[0], o.inputs["Surface"])
            quad("Occluder", OCCLUDER, m)
    else:
        m, nt, o = material("Lamp")
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*EMIT, 1)
        e.inputs["Strength"].default_value = 1.0
        nt.links.new(e.outputs[0], o.inputs["Surface"])
        quad("Lamp", SLAB_EMITTER if shape == "slab" else PRISM_EMITTER, m)

    if mat:
        kind, rgb, ior = mat
        m, nt, o = material("Glass")
        if kind == "glass":
            b = nt.nodes.new("ShaderNodeBsdfGlass")
            b.distribution = "GGX"
            b.inputs["Color"].default_value = (*rgb, 1)
        else:
            b = nt.nodes.new("ShaderNodeBsdfPrincipled")
            b.inputs["Base Color"].default_value = (*rgb, 1)
            b.inputs["Metallic"].default_value = 0.0
            b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["Roughness"].default_value = 0.0
        b.inputs["IOR"].default_value = ior
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        if shape == "slab":
            closed("Slab", *box_mesh(SLAB), m, (0, 0, 1), (0, 0, math.radians(angle)))
        else:
            closed("Prism", *prism_mesh(PRISM_LEG), m, (0, 0, 1))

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
