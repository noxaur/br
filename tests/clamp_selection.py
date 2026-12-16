"""Live Cycles differential for sampled-light clamp counterexamples.

A perspective camera looks straight down at a white Lambert floor lit by point
lights of zero radius. Nominal unclamped radiance of the viewed patch is 1.8
for every split. Families:

  direct  bare floor: light samples land on the first scatter vertex.
  glass   the floor, lights and card sit inside a closed IOR-1 smooth glass
          box. The camera ray enters its top face first, so the same light
          samples land on the second vertex and no shadow ray crosses glass.

Splits (nominal radiance per light): one (1.8), equal (0.9, 0.9),
unequal (1.5, 0.3) and blocked (1.5, 0.3 with the 1.5 light occluded from the
floor by a black card, nominal 0.3). Each combines with the light tree off or
on and a cap mode: off, own (cap 1 on the family's class: direct for direct,
indirect for glass) or other (cap 1 on the opposite class only).

Run python3 tests/clamp_selection.py RENDERER. Needs Blender 5.3. Returns nonzero for any mismatch.
The hit-only option deliberately leaves sampled lights unchanged. Expect 14 failures in 48 cases.
"""
import json
import math
import sys
from pathlib import Path

W, H, DEPTH, FRAME, CAMERA = 16, 16, 4, 1, "SelectionCam"
EYE, LENS, SENSOR = (0.0, 0.0, 5.0), 500.0, 36.0
LIGHT_Z, CARD_Z = 2.0, 1.9
BOX = ((-7.0, -7.0, -0.5), (7.0, 7.0, 3.0))  # glass family, closed and wound outward
LIGHT_X = (-1.0, 1.0)
CAP = 1.0
SPP = 1024
SPLITS = dict(one=(1.8,), equal=(0.9, 0.9), unequal=(1.5, 0.3), blocked=(1.5, 0.3))
FAMILIES = ("direct", "glass")
CAPS = ("off", "own", "other")
CASES = [f"{f}-{s}-tree{t}-cap{c}" for f in FAMILIES for s in SPLITS for t in (0, 1) for c in CAPS]
# Pixel rectangles (x0, y0, x1, y1), top row first. The whole frame sees the lit floor patch.
ROIS = dict(frame=(0, 0, W, H), left=(0, 0, W // 2, H), right=(W // 2, 0, W, H))


def parse(case):
    family, split, tree, cap = case.split("-")
    return family, split, int(tree[4:]), cap[3:]


def blender_main(case, seed, out_json, out_blend):
    import bpy
    import numpy as np
    family, split, tree, cap = parse(case)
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
    if family == "glass":
        import bmesh
        from mathutils import Vector
        (x0, y0, z0), (x1, y1, z1) = BOX
        verts = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        me = bpy.data.meshes.new("Box")
        me.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(me)
        assert all(len(e.link_faces) == 2 for e in bm.edges)
        assert all(f.normal.dot(f.calc_center_median() - Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))) > 0
                   for f in bm.faces), "box is not wound outward"
        bm.free()
        me.materials.append(material("Glass", "ShaderNodeBsdfGlass", Color=(1, 1, 1, 1), Roughness=0.0, IOR=1.0))
        s.collection.objects.link(bpy.data.objects.new("Box", me))
    if split == "blocked":
        quad("Card", (LIGHT_X[0], 0, CARD_Z), 0.25, material("Black", "ShaderNodeBsdfDiffuse",
                                                              Color=(0, 0, 0, 1)))
    for i, radiance in enumerate(SPLITS[split]):
        d2 = LIGHT_X[i] ** 2 + LIGHT_Z ** 2
        ld = bpy.data.lights.new(f"Point{i}", "POINT")
        ld.shadow_soft_size, ld.normalize = 0.0, True
        # Lambert floor radiance = energy cos / (4 pi^2 d^2), cos = z / d.
        ld.energy = radiance * 4 * math.pi ** 2 * d2 ** 1.5 / LIGHT_Z
        ob = bpy.data.objects.new(f"Point{i}", ld)
        ob.location = (LIGHT_X[i], 0, LIGHT_Z)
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
    cy.use_light_tree = bool(tree)
    own = "sample_clamp_direct" if family == "direct" else "sample_clamp_indirect"
    other = "sample_clamp_indirect" if family == "direct" else "sample_clamp_direct"
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
    if cap != "off":
        setattr(cy, own if cap == "own" else other, CAP)
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_json + ".exr"
    bpy.ops.render.render(write_still=True)
    ex = bpy.data.images.load(r.filepath)
    ex.colorspace_settings.name = "Non-Color"
    px = np.array(ex.pixels[:], dtype=np.float64).reshape(H, W, 4)[::-1, :, :3]  # top row first
    assert np.isfinite(px).all()
    means = {k: px[y0:y1, x0:x1].mean(axis=(0, 1)).tolist() for k, (x0, y0, x1, y1) in ROIS.items()}
    Path(out_json).write_text(json.dumps(means))


def compare(exe):
    import tempfile
    from cycles_parity import Render
    from glass_regenerate import EXPORTER, blender

    failed = 0
    with tempfile.TemporaryDirectory() as tmp, Render(exe) as render:
        blend, target = Path(tmp) / "input.blend", Path(tmp) / "scene.br"
        for case in CASES:
            refs = []
            for seed in (101, 202):
                out = Path(tmp) / f"{case}-{seed}.json"
                blender("--python", __file__, "--", case, str(seed), str(out), str(blend))
                refs.append(json.loads(out.read_text()))
            blender(str(blend), "--python", str(EXPORTER), "--", str(target), "--hit-clamp")
            runs = [render.file(target, W, H, SPP, DEPTH, seed) for seed in (7, 8)]
            match = True
            for region, (x0, y0, x1, y1) in ROIS.items():
                for channel in range(3):
                    a, b = (ref[region][channel] for ref in refs)
                    c, d = (sum(px[(H - 1 - y) * W + x][channel]
                                for y in range(y0, y1) for x in range(x0, x1))
                            / ((x1 - x0) * (y1 - y0)) for px in runs)
                    limit = .001 + .01 * abs((a + b) / 2) + 3 * (abs(a - b) + abs(c - d))
                    if abs((a + b - c - d) / 2) > limit:
                        match = False
            failed += not match
            want = sum(ref["frame"][0] for ref in refs) / 2
            got = sum(p[0] for px in runs for p in px) / (2 * W * H)
            print(case, f"Cycles {want:.5f} renderer {got:.5f}", "match" if match else "MISMATCH", flush=True)
    print(f"{failed}/{len(CASES)} mismatches")
    return int(failed != 0)


if __name__ == "__main__":
    if "--" in sys.argv:
        name, seed, output, scene = sys.argv[sys.argv.index("--") + 1:]
        blender_main(name, int(seed), output, scene)
    elif len(sys.argv) == 2:
        sys.exit(compare(sys.argv[1]))
    else:
        sys.exit(__doc__)
