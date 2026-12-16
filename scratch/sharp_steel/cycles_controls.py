#!/usr/bin/env python3
"""Independent Cycles CPU controls for non-pure metal, multiscatter and tiny lamps (scratch, public only).

Each case is one generated public scene: the steel_roughness_diag camera and floor, a black world, depth 2,
and a rectangle light that the camera never sees. The same case description is written as a br scene
(`render`) and is also built directly in Blender with bpy (`cycles`, no exporter). Both commands write the
JSON layout of vndf_props.py `render` (per-seed half profiles), so the result compares directly:

  python3 -I cycles_controls.py list
  python3 -I cycles_controls.py cycles OUT.json [--blender blender] [--threads 8] [--only G] [--match RE]
                                       [--spp 1024] [--seeds 2] [--seed N]
  python3 -I cycles_controls.py render OUT.json --renderer "CMD ..." --label NAME [same selection options]
  python3 -I vndf_props.py compare CYCLES.json BR.json      # Cycles first; flags at REL 2 %, Z 5

Groups:
  mat     strip light (2 x 0.05, the frozen radiance) at r 0, .001, .05, .08, .1, .2 for five floors:
          metal (metallic 1, steel base), tint37 (metallic .37, base .8 .45 .2), dielectric (metallic 0,
          base .5), ms_metal and ms_tint37 (the same with br `multiscatter` = Cycles Multiscatter GGX).
  mixed   grouped_props' first six lights (point, spot, strip, ellipse, rectangle, point) on the steel floor at
          r .001 .05 .1 .3 and the tint37 floor at .05 .1: an independent reference for mixed-light renders,
          exhaustive or --grouped-lights. Points and spots are W/sr in br and 4 pi x that in Blender watts.
  tiny    squares of side sqrt(k A*) at k .5, 1, 2, where A* is vndf_props.bypass_area(r) (b5b800b's VNDF
          bypass area at the frame centre), the strip's radiance, r .001, .05, .1, floors metal and tint37.

Cycles settings follow steel_roughness_diag: CPU, fixed seed per frame, no adaptive sampling, denoising,
light tree, clamping or filter glossy; box filter of width 1; Standard view transform; max bounces depth - 1;
Principled IOR 1.5 with the default Specular IOR Level; light invisible to the camera. The script asserts
nothing. Pure standard-library Python outside Blender.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steel_roughness_diag as D  # noqa: E402
import vndf_props as P  # noqa: E402

W, H, DEPTH = D.W, D.H, 2
FLOORS = {
    "metal": dict(metallic=1.0, base=D.BASE, ms=False),
    "tint37": dict(metallic=0.37, base=(0.8, 0.45, 0.2), ms=False),
    "dielectric": dict(metallic=0.0, base=(0.5, 0.5, 0.5), ms=False),
    "ms_metal": dict(metallic=1.0, base=D.BASE, ms=True),
    "ms_tint37": dict(metallic=0.37, base=(0.8, 0.45, 0.2), ms=True),
}
MAT_ROUGH = (0.0, 0.001, 0.05, 0.08, 0.10, 0.20)
TINY_ROUGH = (0.001, 0.05, 0.10)
TINY_K = (0.5, 1.0, 2.0)


def mixed_lights():
    """Rectangles, an ellipse, a point and a spot in grouped_props scene order (br powers; Cycles W below)."""
    ell_u, ell_v = P.mul(D.norm(D.U), 0.6), P.mul(D.V_DIR, 0.1)
    c_u, c_v = P.mul(D.U, 0.3), P.mul(D.V_DIR, 0.3)
    rad = P.STRIP_L * math.pi
    return [dict(kind="point", c=(-1.5, 1.0, 1.5), power=3.0),
            dict(kind="spot", c=(0.8, 0.5, 1.5), angle=70.0, blend=0.2, power=3.0),
            dict(kind="area", c=D.CENTRE, u=D.U, v=P.STRIP_V, power=rad * P.length(D.cross(D.U, P.STRIP_V))),
            dict(kind="ellipse", c=P.add(D.CENTRE, (-0.7, 0, 0.1)), u=ell_u, v=ell_v,
                 power=rad * P.area_of("ellipse", ell_u, ell_v)),
            dict(kind="area", c=P.add(D.CENTRE, (0.7, 0, 0.2)), u=c_u, v=c_v, power=rad * P.length(D.cross(c_u, c_v))),
            dict(kind="point", c=(1.2, 0.2, 0.8), power=2.0)]


def cases():
    out = []
    for fname, f in FLOORS.items():
        for r in MAT_ROUGH:
            out.append(dict(name=f"mat/{fname}/r{r:.3f}", group="mat", rough=r, floor=fname, **f,
                            u=D.U, v=P.STRIP_V, radiance=P.STRIP_L))
    for fname in ("metal", "tint37"):
        for r in TINY_ROUGH:
            for k in TINY_K:
                side = math.sqrt(k * P.bypass_area(r))
                out.append(dict(name=f"tiny/{fname}/k{k}/r{r:.3f}", group="tiny", rough=r, floor=fname,
                                **FLOORS[fname], u=P.mul(D.norm(D.U), side), v=P.mul(D.V_DIR, side),
                                radiance=P.STRIP_L))
    for c in out:
        c["lights"] = [dict(kind="area", c=D.CENTRE, u=c["u"], v=c["v"],
                            power=c["radiance"] * math.pi * P.length(D.cross(c["u"], c["v"])))]
    for fname, rs in (("metal", (0.001, 0.05, 0.10, 0.30)), ("tint37", (0.05, 0.10))):
        for r in rs:
            out.append(dict(name=f"mixed/{fname}/r{r:.3f}", group="mixed", rough=r, floor=fname, **FLOORS[fname],
                            lights=mixed_lights()))
    for c in out:
        c["depth"] = DEPTH
    return out


def light_record(l):
    if l["kind"] == "point":
        return "point %s %s" % (P.fmt(l["c"]), P.fmt([l["power"]] * 3))
    if l["kind"] == "spot":  # aims down -Z with unit object axes, as the exporter writes an unrotated spot
        return "spot %s 1 0 0 0 1 0 0 0 -1 %r %r %s" % (P.fmt(l["c"]), l["angle"], l["blend"], P.fmt([l["power"]] * 3))
    return "%s %s %s %s %s" % (l["kind"], P.fmt(l["c"]), P.fmt(l["u"]), P.fmt(l["v"]), P.fmt([l["power"]] * 3))


def scene_text(c):
    mat = "mat floor %s principled %r %r%s" % (P.fmt(c["base"]), c["metallic"], c["rough"],
                                               " multiscatter" if c["ms"] else "")
    return "\n".join([
        "# cycles_controls: generated public scene",
        "camera %s %s %s %r" % (P.fmt(D.EYE), P.fmt(D.TARGET), P.fmt(D.UP), D.VFOV), "world 0 0 0", mat,
        "tri floor -200 -200 0 200 -200 0 200 200 0", "tri floor -200 -200 0 200 200 0 -200 200 0",
    ] + [light_record(l) for l in c["lights"]]) + "\n"


def select(args):
    only = set(args.only.split(",")) if args.only else None
    return [c for c in cases() if (not only or c["group"] in only) and (not args.match or re.search(args.match, c["name"]))]


def run(args, label, renderer, one):
    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    seeds = [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]
    result = dict(label=label, renderer=renderer, master_seed=master, seeds=seeds, spp=args.spp, size=[W, H],
                  halves=P.HALVES, cases={})
    with tempfile.TemporaryDirectory(prefix="cycles-controls-") as tmp:
        root = Path(args.keep) if args.keep else Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        for c in select(args):
            stem = c["name"].replace("/", "_")
            per = []
            for s in seeds:
                frame = root / f"{stem}-{s}.pfm"
                frame.unlink(missing_ok=True)
                one(c, root / f"{stem}.br", frame, s)
                per.append([[float("%.9g" % x) for x in h] for h in P.half_profiles(D.read_pfm(frame))])
                if not args.keep:
                    frame.unlink()
            meta = {k: c[k] for k in ("group", "depth", "rough", "floor", "metallic", "ms")}
            result["cases"][c["name"]] = dict(meta, halves=per)
            m = P.stats(per)
            print(f"{label} {c['name']}: E {m['E'][0]:.4f}±{m['E'][1]:.4f}", flush=True)
    Path(args.out).write_text(json.dumps(result) + "\n")
    print(f"{label}: master seed {master}, {len(seeds)} x {args.spp} spp, wrote {args.out}")


def check(proc, what):
    if proc.returncode:
        raise SystemExit(f"{what} exited {proc.returncode}: {proc.stderr.strip()[-400:]}")


def cmd_render(args):
    base = shlex.split(args.renderer)

    def one(c, scene, frame, seed):
        scene.write_text(scene_text(c))
        proc = subprocess.run([*base, str(scene), str(frame), str(W), str(H), str(args.spp), str(c["depth"]), str(seed)],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                              timeout=args.timeout)
        check(proc, c["name"])
    run(args, args.label, args.renderer, one)


def cmd_cycles(args):
    def one(c, scene, frame, seed):
        scene.write_text(scene_text(c))  # kept with --keep for inspection; Blender does not read it
        spec = {k: c[k] for k in ("rough", "metallic", "base", "ms", "lights", "depth")}
        proc = subprocess.run([args.blender, "-b", "--factory-startup", "-noaudio", "-t", str(args.threads),
                               "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
                               "bpy-render", json.dumps(spec), str(seed), str(args.spp), str(frame)],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                              timeout=args.timeout)
        check(proc, f"blender {c['name']}")
    run(args, args.label or "cycles", f"{args.blender} (Cycles CPU via bpy)", one)


def bpy_render(argv):
    """Inside Blender: the same case built directly with bpy, Cycles CPU, written as an RGB PFM."""
    import bpy
    from mathutils import Matrix, Vector
    spec, seed, spp, out = json.loads(argv[0]), int(argv[1]), int(argv[2]), argv[3]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    sc.cycles.samples, sc.cycles.seed = spp, seed
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = sc.cycles.use_light_tree = False
    sc.cycles.max_bounces = spec["depth"] - 1
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0.0
    sc.cycles.blur_glossy = 0.0
    sc.cycles.pixel_filter_type, sc.cycles.filter_width = "BOX", 1.0
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.world = world
    bpy.ops.mesh.primitive_plane_add(size=400.0)
    mat = bpy.data.materials.new("floor")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.distribution = "MULTI_GGX" if spec["ms"] else "GGX"
    bsdf.inputs["Base Color"].default_value = (*spec["base"], 1.0)
    bsdf.inputs["Metallic"].default_value = spec["metallic"]
    bsdf.inputs["Roughness"].default_value = spec["rough"]
    bsdf.inputs["IOR"].default_value = 1.5
    bpy.context.object.data.materials.append(mat)
    f, r, u = D.camera_basis()
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.sensor_fit, cam_data.angle_y = "VERTICAL", math.radians(D.VFOV)
    cam = bpy.data.objects.new("Cam", cam_data)
    sc.collection.objects.link(cam)
    cam.matrix_world = Matrix(((r[0], u[0], -f[0], D.EYE[0]), (r[1], u[1], -f[1], D.EYE[1]),
                               (r[2], u[2], -f[2], D.EYE[2]), (0, 0, 0, 1)))
    sc.camera = cam
    for i, l in enumerate(spec["lights"]):
        c = tuple(l["c"])
        if l["kind"] in ("point", "spot"):
            # br point/spot power is W/sr (the exporter's energy / 4 pi); zero radius, as the exporter assumes
            light = bpy.data.lights.new(f"L{i}", l["kind"].upper())
            light.energy, light.shadow_soft_size = l["power"] * 4 * math.pi, 0.0
            if l["kind"] == "spot":
                light.spot_size, light.spot_blend = math.radians(l["angle"]), l["blend"]
            obj = bpy.data.objects.new(f"L{i}", light)
            obj.matrix_world = Matrix.Translation(Vector(c))  # identity axes: the spot aims down -Z
        else:
            lu, lv = tuple(l["u"]), tuple(l["v"])
            x, y = Vector(D.norm(lu)), Vector(D.norm(lv))
            z = x.cross(y)  # the light emits along local -Z = -(u x v), as br's area and ellipse records
            light = bpy.data.lights.new(f"L{i}", "AREA")
            light.shape = "ELLIPSE" if l["kind"] == "ellipse" else "RECTANGLE"
            light.size, light.size_y, light.energy = P.length(lu), P.length(lv), l["power"]
            obj = bpy.data.objects.new(f"L{i}", light)
            obj.matrix_world = Matrix(((x[0], y[0], z[0], c[0]), (x[1], y[1], z[1], c[1]),
                                       (x[2], y[2], z[2], c[2]), (0, 0, 0, 1)))
        sc.collection.objects.link(obj)
        obj.visible_camera = False
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    img.colorspace_settings.name = "Non-Color"
    flat = img.pixels[:]
    os.remove(sc.render.filepath)
    import struct
    with open(out, "wb") as fh:
        fh.write(f"PF\n{W} {H}\n-1\n".encode())
        fh.write(struct.pack(f"<{W * H * 3}f", *(flat[4 * i + ch] for i in range(W * H) for ch in range(3))))


def main():
    if "--" in sys.argv and "bpy-render" in sys.argv:
        return bpy_render(sys.argv[sys.argv.index("bpy-render") + 1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("render", "cycles"):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("--label")
        p.add_argument("--only")
        p.add_argument("--match")
        p.add_argument("--spp", type=int, default=1024)
        p.add_argument("--seeds", type=int, default=2)
        p.add_argument("--seed", type=int)
        p.add_argument("--keep")
        p.add_argument("--timeout", type=float, default=1800)
        if name == "render":
            p.add_argument("--renderer", required=True)
        else:
            p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
            p.add_argument("--threads", type=int, default=8)
    sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "list":
        for c in cases():
            print(c["name"], [(l["kind"], round(l["power"], 6)) for l in c["lights"]])
        return
    if args.cmd == "render" and not args.label:
        ap.error("render needs --label")
    {"render": cmd_render, "cycles": cmd_cycles}[args.cmd](args)


if __name__ == "__main__":
    main()
