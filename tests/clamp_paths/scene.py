"""Generator for tests/clamp_paths: original Cycles sample-clamp scenes built in Blender, no external assets.

As a module it defines CASES and the pixel ROIs (rois). Under Blender,

  blender -b --factory-startup --python-exit-code 1 -P tests/clamp_paths/scene.py -- CASE SEED OUT.json [OUT.blend]
  blender -b --factory-startup --python-exit-code 1 -P tests/clamp_paths/scene.py -- CASE build OUT.blend

builds the scene and either renders one linear Cycles CPU frame and writes its ROI means to OUT.json, or only
saves OUT.blend; regenerate.py exports OUT.blend with tools/export_blender.py -- OUT.br --hit-clamp.

Each case sets Cycles Clamp Direct and Clamp Indirect (0 is off) and, independently, Russian roulette (on is
Cycles' default Min Light Bounces 0; suppressed is Min Light Bounces = DEPTH) and emitter MIS (a mesh
emitter's Emission Sampling Front and Back or None; an Area light's Multiple Importance on or off).

Specular scenes (cool constant world, no diffuse surface, so every ROI is lit through smooth dielectric paths):
  refract*: a 0.4 thick Glass BSDF slab of the given IOR at normal incidence with a camera-invisible Area light
    4 m behind it, seen through two interfaces;
  reflect*: the same slab turned 75 degrees about +Z with the Area light 3 m along the ROI's mirror direction,
    seen in one Fresnel reflection;
  world*: a bright world seen directly beside a slab turned 30 degrees (ROI "beside") and through it ("glass");
  roulette*: three 0.2 thick slabs with a 0.55 grey Glass Color (six interfaces) in front of a bright Area light.
Diffuse scenes (black world): a white diffuse wall 1.2 m behind a small bright emitter facing it, either a
camera-visible two-sided emissive mesh quad (mesh*) or a camera-invisible Area light of the same size and
radiance (area*); the ROI is wall lit beside the emitter.
"""
import json
import math
import sys

W, H, DEPTH, FRAME, CAMERA = 48, 36, 8, 1, "ClampCam"
EYE, LOOK, LENS, SENSOR = (0.0, -8.0, 1.0), (0.0, 0.0, 1.0), 85.0, 36.0
SPP = 1024
WORLD = (0.1, 0.25, 0.6)
BRIGHT_WORLD = (8.0, 6.0, 4.0)
LIGHT_RGB, LIGHT_SIZE = (1.0, 0.6, 0.25), (1.6, 0.8)
GREY = (0.55, 0.55, 0.55)
EMITTER, EMIT_RADIANCE, WALL_Y, WALL_ALBEDO = 0.4, 100.0, 2.0, 0.8

# name: dict(scene=..., clamp=(direct, indirect), roulette, mis, and per-scene parameters).
CASES = {}
for ior in (1.33, 1.5, 1.9):
    tag = "%03d" % round(ior * 100)
    for clamp in ((0.0, 0.0), (100.0, 2.0)):
        CASES[f"refract{tag}" + ("" if clamp[0] else "_off")] = dict(
            scene="refract", ior=ior, power=40.0, clamp=clamp, roulette=True, mis=True)
for clamp, suffix in (((0.0, 0.0), "_off"), ((2.0, 100.0), ""), ((100.0, 2.0), "_indirect")):
    CASES["reflect150" + suffix] = dict(scene="reflect", ior=1.5, power=160.0, clamp=clamp, roulette=True, mis=True)
for clamp, suffix in (((0.0, 0.0), "_off"), ((3.0, 1.5), "")):
    CASES["world" + suffix] = dict(scene="world", ior=1.5, clamp=clamp, roulette=True, mis=True)
for clamp, cs in (((0.0, 0.0), "_off"), ((100.0, 0.5), "")):
    for roulette, rs in ((True, "_on"), (False, "_suppressed")):
        CASES["roulette" + rs + cs] = dict(scene="roulette", ior=1.5, power=400.0, clamp=clamp, roulette=roulette,
                                           mis=True)
for kind in ("mesh", "area"):
    for clamp, cs in (((0.0, 0.0), "_off"), ((0.3, 0.3), "")):
        for mis, ms in ((True, "_mis"), (False, "_nomis")):
            CASES[kind + ms + cs] = dict(scene=kind, clamp=clamp, roulette=True, mis=mis)

SLAB = (6.0, 0.4, 2.0)


def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _add(a, b): return tuple(x + y for x, y in zip(a, b))
def _mul(a, s): return tuple(x * s for x in a)
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _norm(a): return _mul(a, 1 / math.sqrt(_dot(a, a)))
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def camera():
    """Blender's track-to (-Z forward, Y up) basis and the half-extents of a horizontal sensor fit."""
    f = _norm(_sub(LOOK, EYE))
    up = _norm(tuple(z - _dot((0, 0, 1), f) * c for z, c in zip((0, 0, 1), f)))
    tan_h = SENSOR / 2 / LENS
    return f, up, _cross(f, up), tan_h, tan_h * H / W


def pixel(p):
    f, up, right, tan_h, tan_v = camera()
    d = _sub(p, EYE)
    return (int((0.5 + _dot(d, right) / _dot(d, f) / (2 * tan_h)) * W),
            int((0.5 - _dot(d, up) / _dot(d, f) / (2 * tan_v)) * H))


def slabs(case):
    """[(centre, z rotation in degrees, size)] of the glass slabs."""
    scene = CASES[case]["scene"]
    if scene in ("refract", "reflect"):
        return [((0.0, 0.0, 1.0), 75.0 if scene == "reflect" else 0.0, SLAB)]
    if scene == "world":
        return [((2.6, 0.0, 1.0), 30.0, SLAB)]
    if scene == "roulette":
        return [((0.0, y, 1.0), 0.0, (6.0, 0.2, 2.0)) for y in (-1.0, 0.0, 1.0)]
    return []


def front(case):
    """World point on the camera side of the first glass the ROI ray meets, or the lit wall point."""
    scene = CASES[case]["scene"]
    if scene in ("mesh", "area"):
        return (1.0, WALL_Y, 1.0)
    if scene == "world":
        return (0.9, -1.2, 1.0)  # in front of the turned slab, which spans x 0 to 5.2 and y -1.5 to 1.5
    (cx, cy, cz), angle, size = slabs(case)[0]
    a = math.radians(angle)
    return (cx + size[1] / 2 * math.sin(a), cy - size[1] / 2 * math.cos(a), cz)


def rois(case):
    """Pixel boxes (x0, y0, x1, y1), y down from the top row."""
    x, y = pixel(front(case))
    out = {"glass" if CASES[case]["scene"] not in ("mesh", "area") else "wall": (x - 1, y - 1, x + 2, y + 2)}
    if CASES[case]["scene"] == "world":
        bx, by = pixel((-1.2, 0.0, 1.0))
        out["beside"] = (bx - 1, by - 1, bx + 2, by + 2)
    return out


def light_frame(case):
    """(centre, emission direction) of the Area light or emitter quad."""
    scene = CASES[case]["scene"]
    if scene in ("refract", "roulette"):
        return (0.0, 4.0, 1.0), (0.0, -1.0, 0.0)
    if scene == "reflect":
        (cx, cy, cz), angle, _ = slabs(case)[0]
        a = math.radians(angle)
        n, p = (math.sin(a), -math.cos(a), 0.0), front(case)
        d = _norm(_sub(p, EYE))
        mirror = _sub(d, _mul(n, 2 * _dot(d, n)))
        return _add(p, _mul(mirror, 3.0)), _mul(mirror, -1)
    if scene in ("mesh", "area"):
        return (0.0, WALL_Y - 1.2, 1.0), (0.0, 1.0, 0.0)
    return None


def box_mesh(size):
    x, y, z = (s / 2 for s in size)
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    return v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def blender_main(case, seed, out_json, out_blend=None):
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    spec = CASES[case]
    scene = spec["scene"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("Sky")
    s.world.use_nodes = True
    bg = s.world.node_tree.nodes["Background"]
    world = (0.0, 0.0, 0.0) if scene in ("mesh", "area") else BRIGHT_WORLD if scene == "world" else WORLD
    bg.inputs["Color"].default_value = (*world, 1)
    bg.inputs["Strength"].default_value = 1.0

    def material(label):
        m = bpy.data.materials.new(label)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        return m, m.node_tree, m.node_tree.nodes.new("ShaderNodeOutputMaterial")

    def mesh(label, verts, faces, m, matrix=Matrix()):
        me = bpy.data.meshes.new(label)
        me.from_pydata(verts, [], faces)
        for p in me.polygons:
            p.use_smooth = False
        me.materials.append(m)
        ob = bpy.data.objects.new(label, me)
        ob.matrix_world = matrix
        s.collection.objects.link(ob)
        return ob

    def oriented(centre, emit):
        z = Vector(emit).normalized() * -1  # Blender lights emit along local -Z
        x = Vector((0, 0, 1)).cross(z).normalized()
        return Matrix.Translation(centre) @ Matrix((x, z.cross(x), z)).transposed().to_4x4()

    if scene in ("refract", "reflect", "roulette", "area"):
        centre, emit = light_frame(case)
        ld = bpy.data.lights.new("Area", "AREA")
        ld.shape, ld.color = "RECTANGLE", LIGHT_RGB
        if scene == "area":
            ld.size = ld.size_y = EMITTER
            ld.energy = EMIT_RADIANCE * math.pi * EMITTER * EMITTER  # radiance Color x 100, as the mesh quad
        else:
            ld.size, ld.size_y = LIGHT_SIZE
            ld.energy = spec["power"]
        ld.normalize, ld.spread = True, math.pi
        ld.cycles.use_multiple_importance_sampling = spec["mis"]
        ob = bpy.data.objects.new("Area", ld)
        ob.visible_camera = False
        ob.matrix_world = oriented(centre, emit)
        s.collection.objects.link(ob)
    if scene == "mesh":
        m, nt, o = material("Lamp")
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*LIGHT_RGB, 1)
        e.inputs["Strength"].default_value = EMIT_RADIANCE
        nt.links.new(e.outputs[0], o.inputs["Surface"])
        m.cycles.emission_sampling = "FRONT_BACK" if spec["mis"] else "NONE"
        h = EMITTER / 2
        centre, emit = light_frame(case)
        mesh("Lamp", [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [(0, 1, 2, 3)], m, oriented(centre, emit))
    if scene in ("mesh", "area"):
        m, nt, o = material("Wall")
        b = nt.nodes.new("ShaderNodeBsdfDiffuse")
        b.inputs["Color"].default_value = (WALL_ALBEDO,) * 3 + (1,)
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        mesh("Wall", [(-4, WALL_Y, -2), (4, WALL_Y, -2), (4, WALL_Y, 4), (-4, WALL_Y, 4)], [(0, 3, 2, 1)], m)
    if slabs(case):
        m, nt, o = material("Glass")
        b = nt.nodes.new("ShaderNodeBsdfGlass")
        b.distribution = "GGX"
        b.inputs["Color"].default_value = (*(GREY if scene == "roulette" else (1.0, 1.0, 1.0)), 1)
        b.inputs["Roughness"].default_value = 0.0
        b.inputs["IOR"].default_value = spec["ior"]
        nt.links.new(b.outputs[0], o.inputs["Surface"])
        for i, (centre, angle, size) in enumerate(slabs(case)):
            mesh(f"Slab{i}", *box_mesh(size), m,
                 Matrix.Translation(centre) @ Matrix.Rotation(math.radians(angle), 4, "Z"))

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
    cy.samples, cy.seed, cy.use_animated_seed = SPP, seed or 1, False
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type, cy.filter_width = "BOX", 1.0
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = DEPTH
    cy.blur_glossy = 0.0
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.min_light_bounces = 0 if spec["roulette"] else DEPTH
    cy.sample_clamp_direct, cy.sample_clamp_indirect = spec["clamp"]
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
    json.dump(dict(case=case, seed=seed, spp=cy.samples, blender=bpy.app.version_string, rois=means),
              open(out_json, "w"))


if __name__ == "__main__" and "--" in sys.argv:
    a = sys.argv[sys.argv.index("--") + 1:]
    if a[1] == "build":
        blender_main(a[0], None, None, a[2])
    else:
        blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
