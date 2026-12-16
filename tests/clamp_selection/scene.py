"""Scenes for the sampled-light clamp fixture. Pure Python except blender_main, which runs inside Blender.

A perspective camera looks straight down at a white Lambert floor lit by point lights of zero radius.
Each light is placed by its nominal unclamped radiance at the floor origin, so a configuration states
what an unclamped renderer must produce. Families:

  direct  bare floor: light samples land on the first scatter vertex (Clamp Direct).
  glass   floor, lights and cards sit inside a closed IOR-1 smooth glass box. The camera ray enters its
          top face first, so the same light samples land on the second vertex (Clamp Indirect) and no
          shadow ray crosses glass.

A blocked light has a black card just below it that hides it from the whole viewed patch.

ORIGINAL is the matrix of #38 (tests/clamp_selection.py at a2ebe0d) with its names and settings unchanged.
HELDOUT varies powers, distances and heights, one to three lights (including two on one ray from the
patch), colour, input order, a near-zero-probability source, blockers of the strong or the dim source, the light tree and the cap: off, 0.5, 2 and 8 on
the family's own class. Cases ending -thr0 set Light Threshold to 0 (default 0.01).

  blender -b --factory-startup -P scene.py -- CASE SEED OUT.json [OUT.blend]   render Cycles ROI means
  blender -b --factory-startup -P scene.py -- CASE build OUT.blend             build the scene only
"""
import json
import math
import sys
from pathlib import Path

W, H, DEPTH, FRAME, CAMERA = 16, 16, 4, 1, "SelectionCam"
EYE, LENS, SENSOR = (0.0, 0.0, 5.0), 500.0, 36.0
BOX = ((-7.0, -7.0, -0.5), (7.0, 7.0, 3.0))  # glass family, closed and wound outward
CARD_GAP, CARD_HALF = 0.1, 0.25
SPP = 1024
# Pixel rectangles (x0, y0, x1, y1), top row first. The whole frame sees the lit floor patch.
ROIS = dict(frame=(0, 0, W, H), left=(0, 0, W // 2, H), right=(W // 2, 0, W, H))

WHITE = (1.0, 1.0, 1.0)
# name: list of (position, nominal radiance at the floor origin, colour, blocked)
_L, _R, _Y = (-1.0, 0.0, 2.0), (1.0, 0.0, 2.0), (0.0, 1.0, 2.0)
_NEAR, _FAR = (-0.5, 0.0, 1.0), (1.5, 0.0, 2.5)  # unequal distance and obliquity
_IN1, _IN2 = (0.75, 0.0, 1.5), (1.25, 0.0, 2.5)  # one ray from the patch centre
LIGHTS = {
    # ORIGINAL splits
    "one": [(_L, 1.8, WHITE, False)],
    "equal": [(_L, 0.9, WHITE, False), (_R, 0.9, WHITE, False)],
    "unequal": [(_L, 1.5, WHITE, False), (_R, 0.3, WHITE, False)],
    "blocked": [(_L, 1.5, WHITE, True), (_R, 0.3, WHITE, False)],
    # HELDOUT
    "dim": [(_L, 0.6, WHITE, False)],
    "pair31": [(_L, 1.2, WHITE, False), (_R, 0.4, WHITE, False)],
    "pair31blockdim": [(_L, 1.2, WHITE, False), (_R, 0.4, WHITE, True)],
    "inline": [(_IN1, 0.6, WHITE, False), (_IN2, 0.6, WHITE, False)],
    "inlineblockfar": [(_IN1, 0.6, WHITE, False), (_IN2, 0.6, WHITE, True)],
    "nearfar": [(_NEAR, 0.9, WHITE, False), (_FAR, 0.9, WHITE, False)],
    "dimnear": [(_NEAR, 0.3, WHITE, False), (_FAR, 1.5, WHITE, False)],
    "dimnearblockdim": [(_NEAR, 0.3, WHITE, True), (_FAR, 1.5, WHITE, False)],
    "dimfar": [(_NEAR, 1.5, WHITE, False), (_FAR, 0.3, WHITE, False)],
    "dimfarblockdim": [(_NEAR, 1.5, WHITE, False), (_FAR, 0.3, WHITE, True)],
    "dimfarblockbright": [(_NEAR, 1.5, WHITE, True), (_FAR, 0.3, WHITE, False)],
    "dimnearswap": [(_FAR, 1.5, WHITE, False), (_NEAR, 0.3, WHITE, False)],  # dimnear, input order reversed
    "faint": [(_L, 1.8, WHITE, False), (_R, 0.003, WHITE, False)],  # near-zero tree selection probability
    "faintblockbright": [(_L, 1.8, WHITE, True), (_R, 0.003, WHITE, False)],
    "triple": [(_L, 0.9, WHITE, False), (_R, 0.6, WHITE, False), (_Y, 0.3, WHITE, False)],
    "tripleblockstrong": [(_L, 0.9, WHITE, True), (_R, 0.6, WHITE, False), (_Y, 0.3, WHITE, False)],
    "tint": [(_L, 1.8, (1.0, 0.5, 0.25), False)],
    "tintpair": [(_NEAR, 1.2, (1.0, 0.25, 0.25), False), (_FAR, 0.6, (0.25, 0.25, 1.0), False)],
    "tintpairswap": [(_FAR, 0.6, (0.25, 0.25, 1.0), False), (_NEAR, 1.2, (1.0, 0.25, 0.25), False)],
}
FAMILIES = ("direct", "glass")
ORIGINAL_SPLITS, ORIGINAL_CAPS = ("one", "equal", "unequal", "blocked"), ("off", "own", "other")
HELDOUT_CAPS = ("off", "own0.5", "own2", "own8")


def _cap(family, cap):
    """(Clamp Direct, Clamp Indirect); 0 is off. 'own' is 1 on the family's class, 'other' 1 on the other."""
    if cap == "off":
        return 0.0, 0.0
    own_is_direct = family == "direct"
    if cap in ("own", "other"):
        value, on_direct = 1.0, own_is_direct == (cap == "own")
    else:
        value, on_direct = float(cap.removeprefix("own")), own_is_direct
    return (value, 0.0) if on_direct else (0.0, value)


CASES = {}
for _f in FAMILIES:
    for _s in ORIGINAL_SPLITS:
        for _t in (0, 1):
            for _c in ORIGINAL_CAPS:
                CASES[f"{_f}-{_s}-tree{_t}-cap{_c}"] = dict(set="original", family=_f, lights=_s, tree=_t,
                                                           clamp=_cap(_f, _c))
for _f in FAMILIES:
    for _s in LIGHTS:
        if _s in ORIGINAL_SPLITS:
            continue
        for _t in (0, 1):
            for _c in HELDOUT_CAPS:
                CASES[f"{_f}-{_s}-tree{_t}-{_c}"] = dict(set="heldout", family=_f, lights=_s, tree=_t,
                                                        clamp=_cap(_f, _c))
# Tree off with Light Threshold 0 instead of the default 0.01, for the near-zero-probability source.
for _f in FAMILIES:
    for _s in ("faint", "faintblockbright"):
        for _c in ("off", "own0.5"):
            CASES[f"{_f}-{_s}-tree0-{_c}-thr0"] = dict(set="heldout", family=_f, lights=_s, tree=0,
                                                      clamp=_cap(_f, _c), threshold=0.0)


def energy(position, radiance):
    """Point light power giving Lambert floor radiance `radiance` at the origin: E cos / (4 pi^2 d^2)."""
    x, y, z = position
    d2 = x * x + y * y + z * z
    return radiance * 4 * math.pi ** 2 * d2 ** 1.5 / z


def blender_main(case, seed, out_json, out_blend):
    import bpy
    spec = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("Black")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

    def material(label, kind, **inputs):
        m = bpy.data.materials.new(label)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        b = nt.nodes.new(kind)
        for k, v in inputs.items():
            b.inputs[k].default_value = v
        nt.links.new(b.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        return m

    def quad(label, centre, half, m):
        x, y, z = centre
        me = bpy.data.meshes.new(label)
        me.from_pydata([(x - half, y - half, z), (x + half, y - half, z), (x + half, y + half, z),
                        (x - half, y + half, z)], [], [(0, 1, 2, 3)])
        me.materials.append(m)
        s.collection.objects.link(bpy.data.objects.new(label, me))

    quad("Floor", (0, 0, 0), 6.0, material("White", "ShaderNodeBsdfDiffuse", Color=(1, 1, 1, 1)))
    if spec["family"] == "glass":
        import bmesh
        from mathutils import Vector
        (x0, y0, z0), (x1, y1, z1) = BOX
        verts = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        me = bpy.data.meshes.new("Box")
        me.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(me)
        centre = Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        if not (all(len(e.link_faces) == 2 for e in bm.edges)
                and all(f.normal.dot(f.calc_center_median() - centre) > 0 for f in bm.faces)):
            raise SystemExit("glass box is not closed and wound outward")
        bm.free()
        me.materials.append(material("Glass", "ShaderNodeBsdfGlass", Color=(1, 1, 1, 1), Roughness=0.0, IOR=1.0))
        s.collection.objects.link(bpy.data.objects.new("Box", me))
    black = material("Black", "ShaderNodeBsdfDiffuse", Color=(0, 0, 0, 1))
    for i, (position, radiance, colour, blocked) in enumerate(LIGHTS[spec["lights"]]):
        x, y, z = position
        if blocked:
            quad(f"Card{i}", (x, y, z - CARD_GAP), CARD_HALF, black)
        ld = bpy.data.lights.new(f"Point{i}", "POINT")
        ld.shadow_soft_size, ld.normalize = 0.0, True
        ld.color, ld.energy = colour, energy(position, radiance)
        ob = bpy.data.objects.new(f"Point{i}", ld)
        ob.location = position
        s.collection.objects.link(ob)

    cd = bpy.data.cameras.new(CAMERA)
    cd.lens, cd.sensor_width, cd.sensor_fit = LENS, SENSOR, "AUTO"
    cam = bpy.data.objects.new(CAMERA, cd)
    cam.location = EYE
    s.collection.objects.link(cam)
    s.camera = cam
    s.frame_set(FRAME)

    r, cy = s.render, s.cycles
    r.engine, cy.device = "CYCLES", "CPU"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.film_transparent = r.use_compositing = r.use_sequencer = False
    cy.samples, cy.seed, cy.use_animated_seed = SPP, seed, False
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type, cy.filter_width = "BOX", 1.0
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = DEPTH
    cy.blur_glossy = 0.0
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.use_light_tree = bool(spec["tree"])
    if "threshold" in spec:
        cy.light_sampling_threshold = spec["threshold"]
    cy.sample_clamp_direct, cy.sample_clamp_indirect = spec["clamp"]
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    if seed is None:
        return
    import numpy as np
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_json + ".exr"
    bpy.ops.render.render(write_still=True)
    ex = bpy.data.images.load(r.filepath)
    ex.colorspace_settings.name = "Non-Color"
    px = np.array(ex.pixels[:], dtype=np.float64).reshape(H, W, 4)[::-1, :, :3]  # top row first
    if not np.isfinite(px).all():
        raise SystemExit("Cycles produced non-finite pixels")
    means = {k: px[y0:y1, x0:x1].mean(axis=(0, 1)).tolist() for k, (x0, y0, x1, y1) in ROIS.items()}
    Path(out_json).write_text(json.dumps(means))


if __name__ == "__main__" and "--" in sys.argv:
    case, seed, out, *blend = sys.argv[sys.argv.index("--") + 1:]
    if seed == "build":
        blender_main(case, None, None, out)
    else:
        blender_main(case, int(seed), out, blend[0] if blend else None)
