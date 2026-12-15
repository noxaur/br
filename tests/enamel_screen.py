"""Liberty Prime Enamel: legacy Screen of a Raycast/AO Color Ramp over the Overlay base color, against Cycles.

  python3 tests/enamel_screen.py [build/br build/br-metal build/br-cuda ...] [--cases overlay,enamel,...]
      [--exporter tools/export_blender.py] [--baseline NEW=OLD ...] [--report-only] [--json out.json]
      [--spp N] [--ref-spp N] [--blend PATH]

The authored base color of Liberty Prime / Weathered steel (frame 24) is

  Screen(0.048, Overlay(.42, Image, Noise Fac), ColorRamp(T))
  T = IsHit * MapRange_clamped(HitDistance*IsHit; .022..19 -> 1..0) * |dot(HitNormal, TrueNormal)| * AO
  Raycast(Position = P - .003 TrueNormal, Direction = -TrueNormal, Length .64, only_local)
  AO(Distance .16, 3 samples, only_local, outside), ramp linear 0 -> black, .85 -> (.43, .777, .964)

Math.004 (T) also feeds Coat Weight and Thin Film Thickness, the Overlay image an AOV and Separate XYZ
drives roughness, metallic and emission; a diffuse renderer must ignore those fan-outs. Each case renders
one closed object with a wedge-shaped slab (inward ray distance sweeps .007-.237, across both Map Range
clamps), a smooth kinked underside (|dot| near .79, interpolated Hit Normal) and a fin shell (local AO),
next to a separate thin occluder object with the same material that only_local Raycast and AO must ignore:
  overlay       Overlay alone into Diffuse Color                                          (control)
  enamel        authored graph on a Diffuse BSDF, Screen factor .048
  enamel_full   authored graph with Screen factor 1, which amplifies the ramp so subterm errors show
  principled    authored graph on the authored Principled BSDF; export only: its triangle records must
                equal `enamel`'s, so coat, thin film, AOV and roughness fan-outs do not perturb base color

Gates per rendered case and executable: surface relative L2 against Cycles under TOLERANCE and, on effect
cases, the Screen effect recovery (projection of br's case-minus-overlay difference onto Cycles') within
RECOVERY of 1. A renderer that drops Screen recovers 0; one that ignores only_local, the Map Range clamp or
AO misses the amplified case. In Cycles each effect must differ from `overlay` by SEPARATION tolerances.
Exports must not warn about the fixture material. GPU linear and BVH renders must match byte for byte.
--baseline NEW=OLD renders the control with both binaries on this checkout's export and requires identical
bytes. --report-only prints metrics (and --json writes them) without asserting, to quantify a renderer or
exporter that lacks the feature, e.g. before/after:
  python3 tests/enamel_screen.py OLD/br --exporter OLD/tools/export_blender.py --report-only
--blend checks the fixture graph against the authored material in a .blend (read only, never saved).
Scenes and cached Cycles references live in build/enamel_screen; set BLENDER for the Blender executable.
Needs numpy, e.g. `uv run --with numpy python3 tests/enamel_screen.py ...`.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("build/enamel_screen").resolve()
W, H = 160, 120
CASES = ("overlay", "enamel", "enamel_full", "principled")
RENDERED = ("overlay", "enamel", "enamel_full")
SCREEN = dict(enamel=.048, enamel_full=1.0, principled=.048)
# Relative L2 over surface pixels. Several times the CPU error measured on the Overlay control at the
# default sample counts, and well under every Cycles effect below.
TOLERANCE = .012
SEPARATION = 3
# Allowed |recovery - 1|. The .048 effect is about 2% of the surface, so its projection is noisier.
RECOVERY = dict(enamel=.25, enamel_full=.06)
WORLD = .05
MATERIAL = "Liberty Prime   /   Weathered steel"
RAMP = ((0, (0, 0, 0, 1)), (.85, (.43, .777, .964, 1)))


def blender():
    return os.environ.get("BLENDER", "blender")


def slab_mesh():
    """Closed wedge slab with a kinked underside plus an open-bottomed fin shell, one mesh."""
    import bmesh
    import bpy

    bm = bmesh.new()
    xs = [-1 + .25*i for i in range(9)]
    ys = (-.6, -.3, 0, .1, .25, .6)

    def bottom(x, y):
        # Inward distance from the top face .01-.24 across x; a .8 slope between y .1 and .25.
        return -(.01 + .23*(x + 1)/2) - .8*min(max(y - .1, 0), .15)

    top = [[bm.verts.new((x, y, 0)) for x in xs] for y in ys]
    low = [[bm.verts.new((x, y, bottom(x, y))) for x in xs] for y in ys]
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            bm.faces.new((top[j][i], top[j][i+1], top[j+1][i+1], top[j+1][i]))
            # Smooth underside: Raycast Hit Normal interpolates across the kink.
            bm.faces.new((low[j][i], low[j+1][i], low[j+1][i+1], low[j][i+1])).smooth = True
    ring = ([(0, i) for i in range(len(xs))] + [(j, len(xs) - 1) for j in range(1, len(ys))] +
            [(len(ys) - 1, i) for i in range(len(xs) - 2, -1, -1)] + [(j, 0) for j in range(len(ys) - 2, 0, -1)])
    for (j0, i0), (j1, i1) in zip(ring, ring[1:] + ring[:1]):
        bm.faces.new((top[j0][i0], low[j0][i0], low[j1][i1], top[j1][i1]))
    # Fin: x -.47..-.4, y -.6..-.05, rising to .35 from just inside the slab, no bottom face.
    corners = [(-.47, -.6), (-.4, -.6), (-.4, -.05), (-.47, -.05)]
    a = [bm.verts.new((x, y, -.005)) for x, y in corners]
    b = [bm.verts.new((x, y, .35)) for x, y in corners]
    for k in range(4):
        bm.faces.new((a[k], a[(k+1) % 4], b[(k+1) % 4], b[k]))
    bm.faces.new(b)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            x, y, _ = loop.vert.co
            loop[uv].uv = ((x + 1)/2, (y + .6)/1.2)
    mesh = bpy.data.meshes.new("slab")
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def image(name, pixels, space):
    import bpy

    source = bpy.data.images.new(name, width=3, height=2)
    source.pixels[:] = pixels
    path = ROOT / (name + ".png")
    source.filepath_raw = str(path)
    source.file_format = "PNG"
    source.save()
    loaded = bpy.data.images.load(str(path), check_existing=False)
    loaded.colorspace_settings.name = space
    loaded.pack()
    path.unlink()
    return loaded


def material(case):
    """Rebuild the authored Weathered steel graph, named as in the source file."""
    import bpy

    mat = bpy.data.materials.new(case)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    new = tree.nodes.new
    link = tree.links.new

    def node(kind, name, **inputs):
        n = new(kind)
        n.name = name
        for key, value in inputs.items():
            n.inputs[key].default_value = value
        return n

    out = node("ShaderNodeOutputMaterial", "Material Output")
    uvmap = node("ShaderNodeUVMap", "UV Map")
    enamel = node("ShaderNodeTexImage", "Image Texture")
    enamel.image = image("enamel", [.5, .2, .1, 1, .08, .3, .2, 1, .25, .12, .05, 1,
                                    .15, .35, .3, 1, .3, .06, .12, 1, .1, .1, .4, 1], "sRGB")
    enamel.extension = "EXTEND"
    link(uvmap.outputs["UV"], enamel.inputs["Vector"])
    coords = node("ShaderNodeTexCoord", "Texture Coordinate")
    noise = node("ShaderNodeTexNoise", "Noise Texture", Scale=6., Detail=2., Roughness=.65,
                 Lacunarity=2., Distortion=0.)
    link(coords.outputs["Object"], noise.inputs["Vector"])
    overlay = node("ShaderNodeMixRGB", "Mix (Legacy)")
    overlay.blend_type = "OVERLAY"
    overlay.inputs["Fac"].default_value = .42
    link(enamel.outputs["Color"], overlay.inputs["Color1"])
    link(noise.outputs["Fac"], overlay.inputs["Color2"])
    if case == "overlay":
        diffuse = node("ShaderNodeBsdfDiffuse", "Diffuse BSDF")
        link(overlay.outputs["Color"], diffuse.inputs["Color"])
        link(diffuse.outputs[0], out.inputs["Surface"])
        return mat

    geometry = node("ShaderNodeNewGeometry", "Geometry")
    inward = node("ShaderNodeVectorMath", "Vector Math")
    inward.operation = "SCALE"
    inward.inputs["Scale"].default_value = -1
    link(geometry.outputs["True Normal"], inward.inputs[0])
    offset = node("ShaderNodeVectorMath", "Vector Math.001")
    offset.operation = "SCALE"
    offset.inputs["Scale"].default_value = .003
    link(inward.outputs["Vector"], offset.inputs[0])
    start = node("ShaderNodeVectorMath", "Vector Math.002")
    start.operation = "ADD"
    link(geometry.outputs["Position"], start.inputs[0])
    link(offset.outputs["Vector"], start.inputs[1])
    ray = node("ShaderNodeRaycast", "Raycast", Length=.64)
    ray.only_local = True
    link(start.outputs["Vector"], ray.inputs["Position"])
    link(inward.outputs["Vector"], ray.inputs["Direction"])
    facing = node("ShaderNodeVectorMath", "Vector Math.003")
    facing.operation = "DOT_PRODUCT"
    link(ray.outputs["Hit Normal"], facing.inputs[0])
    link(geometry.outputs["True Normal"], facing.inputs[1])

    def math(name, operation, a, b=None, value=None):
        n = node("ShaderNodeMath", name)
        n.operation = operation
        link(a, n.inputs[0])
        if b is not None:
            link(b, n.inputs[1])
        if value is not None:
            n.inputs[1].default_value = value
        return n.outputs[0]

    absolute = math("Math", "ABSOLUTE", facing.outputs["Value"])
    distance = math("Math.001", "MULTIPLY", ray.outputs["Hit Distance"], ray.outputs["Is Hit"])
    near = node("ShaderNodeMapRange", "Map Range.001")
    near.clamp = True
    for key, value in (("From Min", .022), ("From Max", .19), ("To Min", 1.), ("To Max", 0.)):
        near.inputs[key].default_value = value
    link(distance, near.inputs["Value"])
    hit = math("Math.002", "MULTIPLY", ray.outputs["Is Hit"], near.outputs["Result"])
    ao = node("ShaderNodeAmbientOcclusion", "Ambient Occlusion", Distance=.16)
    ao.samples, ao.inside, ao.only_local = 3, False, True
    occlusion = math("Math.003", "MULTIPLY", absolute, ao.outputs["AO"])
    thickness = math("Math.004", "MULTIPLY", hit, occlusion)
    ramp = node("ShaderNodeValToRGB", "Color Ramp")
    elements = ramp.color_ramp.elements
    elements[0].position, elements[0].color = RAMP[0]
    elements[1].position, elements[1].color = RAMP[1]
    link(thickness, ramp.inputs["Fac"])
    screen = node("ShaderNodeMixRGB", "Mix (Legacy).001")
    screen.blend_type = "SCREEN"
    screen.inputs["Fac"].default_value = SCREEN[case]
    link(overlay.outputs["Color"], screen.inputs["Color1"])
    link(ramp.outputs["Color"], screen.inputs["Color2"])
    for name, socket, source in (("AOV Output", "Color", enamel.outputs["Color"]),
                                 ("AOV Output.001", "Value", distance),
                                 ("AOV Output.002", "Color", ramp.outputs["Color"])):
        link(source, node("ShaderNodeOutputAOV", name).inputs[socket])
    if case != "principled":
        diffuse = node("ShaderNodeBsdfDiffuse", "Diffuse BSDF")
        link(screen.outputs["Color"], diffuse.inputs["Color"])
        link(diffuse.outputs[0], out.inputs["Surface"])
        return mat

    # The authored shader with its non-color fan-outs; a diffuse exporter keeps only Base Color.
    bsdf = node("ShaderNodeBsdfPrincipled", "Principled BSDF", **{"Coat Roughness": .23, "Thin Film IOR": 1.31})
    link(screen.outputs["Color"], bsdf.inputs["Base Color"])
    link(math("Math.006", "ADD", math("Math.005", "MULTIPLY", thickness, value=.325), value=.24),
         bsdf.inputs["Coat Weight"])
    link(math("Math.007", "MULTIPLY", thickness, value=460.), bsdf.inputs["Thin Film Thickness"])
    surface = node("ShaderNodeTexImage", "Image Texture.002")
    surface.image = image("surface", [.4, .1, .5, 1] * 6, "Non-Color")
    surface.extension = "EXTEND"
    link(uvmap.outputs["UV"], surface.inputs["Vector"])
    split = node("ShaderNodeSeparateXYZ", "Separate XYZ")
    link(surface.outputs["Color"], split.inputs["Vector"])
    link(split.outputs["X"], bsdf.inputs["Roughness"])
    link(split.outputs["Y"], bsdf.inputs["Metallic"])
    link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def generate(case, spp, render):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    # br depth 2 shades the camera hit and one bounce.
    scene.cycles.max_bounces = scene.cycles.diffuse_bounces = 1
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (WORLD, WORLD, WORLD, 1)
    scene.world = world
    bpy.ops.object.camera_add(location=(.2, -2.3, 2.4), rotation=(.78, 0, .06))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type="POINT", location=(.8, -1.2, 3.5))
    light = bpy.context.object.data
    light.energy, light.shadow_soft_size = 450, 0

    slab = bpy.data.objects.new("slab", slab_mesh())
    slab.location, slab.rotation_euler = (.05, .05, 0), (0, 0, .12)
    scene.collection.objects.link(slab)
    slab.data.materials.append(material(case))
    # A separate occluder within AO reach of the thin edge, sharing the material: only_local rays from
    # either object must ignore the other, so locality follows objects rather than materials.
    bpy.ops.mesh.primitive_cube_add(location=(-1.07, 0, .05))
    wall = bpy.context.object
    wall.scale = (.04, .75, .35)
    wall.parent = slab
    wall.data.uv_layers[0].name = "UVMap"
    wall.data.materials.append(slab.data.materials[0])

    ROOT.joinpath(case).mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / case / "scene.blend"))
    if render:
        import numpy as np

        scene.render.filepath = str(ROOT / case / "ref.exr")
        bpy.ops.render.render(write_still=True)
        pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
        np.save(ROOT / case / "ref.npy", np.array(pixels).reshape(H, W, 4)[:, :, :3])


def signature(tree):
    """Canonical nodes, settings and links of a material graph, independent of fixture-only values."""
    nodes = {}
    for n in tree.nodes:
        settings = {a: getattr(n, a) for a in ("blend_type", "use_clamp", "operation", "clamp", "data_type",
                                                 "only_local", "samples", "inside", "space", "interpolation",
                                                 "extension", "noise_dimensions", "noise_type", "normalize")
                    if hasattr(n, a)}
        if n.bl_idname == "ShaderNodeValToRGB":
            r = n.color_ramp
            settings["ramp"] = (r.interpolation, r.color_mode,
                                [(round(e.position, 4), [round(c, 4) for c in e.color]) for e in r.elements])
        values = {s.identifier: (round(s.default_value, 4) if isinstance(s.default_value, float) else s.default_value)
                  for s in n.inputs if s.enabled and not s.is_linked and hasattr(s, "default_value") and
                  isinstance(s.default_value, (float, int, bool))}
        nodes[n.name] = (n.bl_idname, settings, values)
    links = sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier)
                   for l in tree.links if l.is_valid and not l.is_muted)
    return nodes, links


def check_authored(fixture, authored):
    """Every color-path node and link of the authored material matches the fixture, except Noise Scale."""
    import bpy

    bpy.context.scene.frame_set(24)
    mine = signature(bpy.data.materials[fixture].node_tree)
    theirs = signature(bpy.data.materials[authored].node_tree)
    shared = set(mine[0]) & set(theirs[0])
    color = {"UV Map", "Image Texture", "Texture Coordinate", "Noise Texture", "Mix (Legacy)", "Geometry",
             "Vector Math", "Vector Math.001", "Vector Math.002", "Raycast", "Vector Math.003", "Math",
             "Math.001", "Map Range.001", "Math.002", "Ambient Occlusion", "Math.003", "Math.004",
             "Color Ramp", "Mix (Legacy).001", "Principled BSDF", "Math.005", "Math.006", "Math.007"}
    assert color <= shared, color - shared
    mismatched = []
    for name in sorted(color):
        kind, settings, values = mine[0][name]
        other = theirs[0][name]
        if name == "Noise Texture":
            values = dict(values, Scale=other[2]["Scale"])
        if name == "Principled BSDF":
            values = {k: v for k, v in values.items() if k in ("Coat Roughness", "Thin Film IOR")}
            other = (other[0], other[1], {k: v for k, v in other[2].items() if k in values})
        if (kind, settings, values) != other:
            mismatched.append((name, (kind, settings, values), other))
    assert not mismatched, mismatched
    links = {l for l in mine[1] if l[0] in color and l[2] in color}
    missing = links - set(theirs[1])
    assert not missing, missing
    authored_links = {l for l in theirs[1] if l[0] in color and l[2] in color}
    assert authored_links <= set(mine[1]) | {l for l in authored_links if l[2] == "Principled BSDF" and
                                                 l[3] in ("Normal", "Roughness", "Metallic")}, authored_links - set(mine[1])
    print("authored color graph matches fixture", len(color), "nodes", len(links), "links")


def export(exporter, case):
    scene = ROOT / case / "scene.br"
    run = subprocess.run([blender(), "-b", ROOT / case / "scene.blend", "--python-exit-code", "1",
                          "-P", exporter, "--", scene], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    warnings = [line for line in (run.stdout + run.stderr).splitlines()
                if "export_blender: warning" in line and "material " + case in line]
    return scene, warnings


def cached_reference(case, spp, regenerate):
    """Generate the scene and Cycles reference once per (fixture source, case, spp, Blender)."""
    version = subprocess.run([blender(), "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    # Key on the scene-building code only, so editing gates or metrics does not rerender Cycles.
    source = "".join(inspect.getsource(fn) for fn in (slab_mesh, image, material, generate))
    constants = repr((W, H, SCREEN, RAMP, WORLD))
    key = hashlib.sha256((source + constants + case + str(spp) + version).encode()).hexdigest()[:16]
    stamp = ROOT / case / "key"
    render = case in RENDERED
    if regenerate or not stamp.exists() or stamp.read_text() != key or (render and not (ROOT / case / "ref.npy").exists()):
        subprocess.run([blender(), "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__, "--",
                        "generate", case, str(spp), str(int(render))], check=True, stdout=subprocess.DEVNULL)
        stamp.write_text(key)


def render(exe, scene, out, spp, mode):
    env = os.environ.copy()
    for key in ("BR_ACCEL", "BR_CUDA_ACCEL"):
        if mode == "auto":
            env.pop(key, None)
        else:
            env[key] = mode
    subprocess.run([exe, scene, out, str(W), str(H), str(spp), "2", "37"], env=env, check=True,
                   stderr=subprocess.DEVNULL)
    from verify import read
    import numpy as np

    return np.array(read(out, W, H)).reshape(H, W, 3)[::-1]


def main():
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("exes", nargs="*", default=["build/br"])
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--exporter", default="tools/export_blender.py")
    parser.add_argument("--baseline", action="append", default=[])
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--json")
    parser.add_argument("--spp", type=int, default=512)
    parser.add_argument("--ref-spp", type=int, default=2048)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--blend")
    args = parser.parse_args()
    cases = args.cases.split(",")
    assert set(cases) <= set(CASES), cases
    ROOT.mkdir(parents=True, exist_ok=True)
    gate = not args.report_only
    report = {"exporter": args.exporter, "spp": args.spp, "ref_spp": args.ref_spp, "cases": {}}
    failures = []

    def check(ok, message):
        print(("ok    " if ok else "FAIL  ") + message, flush=True)
        if not ok:
            failures.append(message)

    needed = list(dict.fromkeys((["overlay"] if set(cases) & {"enamel", "enamel_full"} else []) + cases))
    for case in needed:
        cached_reference(case, args.ref_spp, args.regenerate)
    if args.blend:
        subprocess.run([blender(), "-b", args.blend, "--python-exit-code", "1", "-P", __file__, "--",
                        "authored", str(ROOT / "principled" / "scene.blend")], check=True)
    refs = {c: np.load(ROOT / c / "ref.npy")[::-1] for c in needed if c in RENDERED}
    # Surface pixels: anything Cycles shades differently from the directly visible constant world.
    mask = np.abs(refs["overlay"] - WORLD).max(-1) > 1e-3 if "overlay" in refs else None
    exports = {}
    for case in needed:
        scene, warnings = export(args.exporter, case)
        exports[case] = scene
        report["cases"].setdefault(case, {})["warnings"] = warnings
        check(not warnings or not gate, "%s export warnings %s" % (case, warnings))
    if "principled" in needed and "enamel" in needed:
        def records(case):
            return [l.split(None, 2)[2] for l in exports[case].read_text().splitlines() if l.startswith("tri ")]
        same = records("principled") == records("enamel")
        report["cases"]["principled"]["records_match_enamel"] = same
        check(same, "principled triangle records equal enamel's")
    for case in RENDERED:
        if case in needed:
            report["cases"][case]["cycles_vs_overlay"] = float(
                np.linalg.norm((refs[case] - refs["overlay"])[mask]) / np.linalg.norm(refs["overlay"][mask]))
            if case != "overlay":
                sep = report["cases"][case]["cycles_vs_overlay"]
                check(sep > SEPARATION*TOLERANCE * (.25 if case == "enamel" else 1),
                      "Cycles %s differs from overlay by %.4f" % (case, sep))
    for exe in args.exes:
        name = Path(exe).name
        images = {}
        for case in [c for c in needed if c in RENDERED]:
            previous = None
            for mode in ("linear", "bvh") if name != "br" else ("auto",):
                rgb = render(exe, exports[case], ROOT / case / (name + ".pfm"), args.spp, mode)
                if previous is not None:
                    check(np.array_equal(rgb, previous), "%s %s linear and BVH identical" % (exe, case))
                previous = rgb
            images[case] = rgb
            ref = refs[case]
            error = float(np.linalg.norm((rgb - ref)[mask]) / np.linalg.norm(ref[mask]))
            entry = report["cases"][case].setdefault(exe, {})
            entry["relative_l2"] = error
            check(error < TOLERANCE, "%s %s relative L2 %.5f < %.3f" % (exe, case, error, TOLERANCE))
            if case != "overlay":
                cycles = (ref - refs["overlay"])[mask]
                mine = (rgb - images["overlay"])[mask]
                recovery = float((mine*cycles).sum() / (cycles*cycles).sum())
                # Residual of the effect after projection, relative to the effect itself.
                residual = float(np.linalg.norm(mine - cycles) / np.linalg.norm(cycles))
                entry.update(recovery=recovery, effect_residual=residual,
                             mean_effect_cycles=float(cycles.mean()), mean_effect_br=float(mine.mean()))
                check(abs(recovery - 1) < RECOVERY[case],
                      "%s %s Screen effect recovery %.3f (residual %.3f)" % (exe, case, recovery, residual))
        for pair in args.baseline:
            new, old = pair.split("=")
            if new != exe:
                continue
            a = render(new, exports["overlay"], ROOT / "overlay" / "new.pfm", args.spp, "auto")
            b = render(old, exports["overlay"], ROOT / "overlay" / "old.pfm", args.spp, "auto")
            check(np.array_equal(a, b), "%s overlay control matches %s byte for byte" % (new, old))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    if failures and gate:
        sys.exit("%d failed: %s" % (len(failures), "; ".join(failures)))


if __name__ == "__main__":
    if "bpy" in sys.modules:
        argv = sys.argv[sys.argv.index("--") + 1:]
        if argv[0] == "generate":
            generate(argv[1], int(argv[2]), argv[3] == "1")
        else:
            import bpy

            with bpy.data.libraries.load(argv[1]) as (src, dst):
                dst.materials = ["principled"]
            check_authored("principled", MATERIAL)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        main()
