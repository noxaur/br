#!/usr/bin/env python3
"""Steel floor reflecting a narrow strip light: highlight width and core/tail energy vs roughness (public CLI only).

Scratch diagnostic, not a test: it asserts nothing about representation, code paths or sample sequences and
never passes or fails. It writes one generated public .br scene per roughness and renders each through any
renderer command that takes "scene.br frame.pfm width height spp depth seed" (build/br, ./br cpu, ./br cuda,
./br metal, ./br run --device ... --backend ... --commit SHA). Optionally it renders the same scene description
in Cycles CPU, built directly with bpy and without the exporter, for an independent reference.

  python3 steel_roughness_diag.py render OUT.json --renderer "CMD ..." [--label NAME] [--spp 256] [--seeds 4]
                                   [--seed N] [--rough 0.02,0.05,...] [--keep DIR]
  python3 steel_roughness_diag.py cycles OUT.json [--blender blender] [--threads 8] [same options]
  python3 steel_roughness_diag.py compare A.json B.json [...]      (first file is the baseline)

Geometry: the camera position and panel orientation of the frozen tests/panel_parity/steel_r05_mirror scene
(grazing N.V 0.2, light at the mirror direction 2.5 units from the frame centre). The panel is narrowed to a
2 x STRIP strip with the same radiance, and the vertical field of view is VFOV, so the reflected strip is a
horizontal band a few pixels high in a mirror. Floor: Principled metal (Metallic 1, GGX) with base 0.56 0.57
0.58. Black world, no other surfaces, depth 2 (direct lighting only).

Measured per roughness on the column-mean vertical profile of the central half of the columns, over K fresh
seeds (mean and standard error over seeds): E = integrated band energy (radiance x rows), peak and peak row,
FWHM, w50 and w90 (rows holding the central 50 and 90 percent of E), core = share of E within +-CORE rows of
the peak, tail = 1 - core. mirror_px is the strip's analytic height in a perfect mirror. Widths are also given
in degrees. Pure standard-library Python outside Blender.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shlex
import struct
import subprocess
import sys
import tempfile

W, H, DEPTH, VFOV = 192, 256, 2, 8.0
EYE, TARGET, UP = (0.0, -4.89897966, 1.0), (0.0, 0.0, 0.0), (0.0, 0.8, 0.2)
CENTRE = (0.0, 2.44948959, 0.5)
U = (-2.0, 0.0, 0.0)                         # full panel edge, as in the frozen export
V_DIR = (0.0, -0.199999645, 0.979795992)     # unit; the frozen panel's V edge is 1.0 long
STRIP, FULL_V, FULL_POWER = 0.05, 1.0, 100.0
POWER = FULL_POWER * STRIP / FULL_V          # same radiance as the frozen 2 x 1 panel
BASE = (0.56, 0.57, 0.58)
ROUGH = (0.02, 0.04, 0.06, 0.08, 0.09, 0.10, 0.11, 0.12, 0.15, 0.20, 0.30)
COLS = (W // 4, 3 * W // 4)
CORE = 3


def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def norm(a): return tuple(x / math.sqrt(dot(a, a)) for x in a)


def scene_text(rough):
    v = tuple(STRIP * c for c in V_DIR)
    return "\n".join([
        "# steel_roughness_diag: generated public scene",
        "camera %s %s %s %r" % (" ".join(map(repr, EYE)), " ".join(map(repr, TARGET)), " ".join(map(repr, UP)), VFOV),
        "world 0 0 0",
        "mat floor %r %r %r principled 1 %r" % (*BASE, rough),
        "tri floor -200 -200 0 200 -200 0 200 200 0",
        "tri floor -200 -200 0 200 200 0 -200 200 0",
        "area %s %s %s %r %r %r" % (" ".join(map(repr, CENTRE)), " ".join(map(repr, U)), " ".join(map(repr, v)),
                                    POWER, POWER, POWER),
    ]) + "\n"


def camera_basis():
    f = norm(sub(TARGET, EYE))
    r = norm(cross(f, UP))
    return f, r, cross(r, f)


def mirror_px():
    """Image rows (from the top) of the strip's top and bottom edges seen in a perfect mirror floor."""
    f, r, u = camera_basis()
    t = math.tan(math.radians(VFOV) / 2)
    rows = []
    for s in (-0.5, 0.5):
        p = tuple(c + s * STRIP * d for c, d in zip(CENTRE, V_DIR))
        q = sub((p[0], p[1], -p[2]), EYE)  # virtual image below the floor
        y = dot(q, u) / dot(q, f) / t
        rows.append((1 - y) * H / 2)
    return sorted(rows)


def read_pfm(path):
    with open(path, "rb") as fh:
        head = [fh.readline().split() for _ in range(3)]
        if head[0] != [b"PF"] or head[1] != [str(W).encode(), str(H).encode()] or float(head[2][0]) >= 0:
            raise SystemExit(f"{path}: expected {W}x{H} little-endian RGB PFM, got {head}")
        data = fh.read()
    if len(data) != 12 * W * H:
        raise SystemExit(f"{path}: {len(data)} bytes of pixel data, want {12 * W * H}")
    px = list(struct.iter_unpack("<fff", data))
    if not all(math.isfinite(c) for p in px for c in p):
        raise SystemExit(f"{path}: non-finite pixels")
    return px


def profile(px):
    """Column-mean channel-mean radiance per image row, top row first."""
    out = []
    for row in range(H):
        y = H - 1 - row  # PFM rows are bottom first
        vals = [sum(px[y * W + x]) / 3 for x in range(*COLS)]
        out.append(sum(vals) / len(vals))
    return out


def measure(prof, peak_row=None):
    e = sum(prof)
    peak_row = max(range(H), key=prof.__getitem__) if peak_row is None else peak_row
    peak = prof[peak_row]
    half = peak / 2

    def edge(step):
        i = peak_row
        while 0 <= i + step < H and prof[i + step] > half:
            i += step
        j = i + step
        if not 0 <= j < H:
            return float(i)
        return i + step * (prof[i] - half) / (prof[i] - prof[j]) if prof[i] != prof[j] else float(i)

    def interval(frac):
        if e <= 0:
            return 0.0
        acc, lo, hi = 0.0, None, None
        for i, v in enumerate(prof):
            acc += v
            if lo is None and acc >= e * (1 - frac) / 2:
                lo = i
            if hi is None and acc >= e * (1 + frac) / 2:
                hi = i
        return float(hi - lo + 1)

    core = sum(prof[max(0, peak_row - CORE):peak_row + CORE + 1])
    return dict(E=e, peak=peak, peak_row=peak_row, fwhm=edge(1) - edge(-1), w50=interval(0.5), w90=interval(0.9),
                core=core / e if e > 0 else 0.0, tail=1 - core / e if e > 0 else 0.0)


def summarise(profiles):
    k = len(profiles)
    mean = [sum(p[i] for p in profiles) / k for i in range(H)]
    peak_row = max(range(H), key=mean.__getitem__)
    per = [measure(p, peak_row) for p in profiles]
    out = dict(of_mean=measure(mean))
    for key in per[0]:
        vals = [m[key] for m in per]
        mu = sum(vals) / k
        out[key] = [mu, math.sqrt(sum((v - mu) ** 2 for v in vals) / (k - 1) / k) if k > 1 else 0.0]
    out["deg_per_px"] = VFOV / H
    out["profile"] = [round(v, 6) for v in mean]
    return out


def seeds_from(args):
    master = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(master)
    return master, [rng.randrange(2 ** 31 - 1) for _ in range(args.seeds)]


def run(args, render_one, label):
    master, seeds = seeds_from(args)
    rough = [float(r) for r in args.rough.split(",")]
    lo, hi = mirror_px()
    result = dict(label=label, master_seed=master, seeds=seeds, spp=args.spp, size=[W, H], vfov=VFOV,
                  strip=STRIP, power=POWER, cols=list(COLS), core_rows=CORE, mirror_rows=[lo, hi],
                  mirror_px=hi - lo, cases={})
    keep = Path(args.keep) if args.keep else None
    with tempfile.TemporaryDirectory(prefix="steel-diag-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        for r in rough:
            scene = root / f"steel_r{r:.3f}.br"
            scene.write_text(scene_text(r))
            profs = []
            for s in seeds:
                frame = root / f"steel_r{r:.3f}-{s}.pfm"
                if frame.exists():
                    frame.unlink()
                render_one(scene, frame, r, s)
                profs.append(profile(read_pfm(frame)))
                if not keep:
                    frame.unlink()
            result["cases"][f"{r:.3f}"] = summarise(profs)
            print_row(label, r, result["cases"][f"{r:.3f}"])
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"{label}: mirror strip {hi - lo:.2f} px; master seed {master} ({len(seeds)} x {args.spp} spp); "
          f"wrote {args.out}")


def print_row(label, r, m):
    f = lambda k, d=3: f"{m[k][0]:.{d}f}±{m[k][1]:.{d}f}"  # noqa: E731
    print(f"{label} r={r:.3f}  E {f('E')}  peak {f('peak')} @{m['of_mean']['peak_row']}  fwhm {f('fwhm', 2)}px  "
          f"w50 {f('w50', 1)} w90 {f('w90', 1)}  core {f('core')} tail {f('tail')}", flush=True)


def cmd_render(args):
    base = shlex.split(args.renderer)

    def one(scene, frame, r, seed):
        proc = subprocess.run([*base, str(scene), str(frame), str(W), str(H), str(args.spp), str(DEPTH), str(seed)],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                              timeout=args.timeout)
        if proc.returncode or not frame.is_file():
            raise SystemExit(f"renderer exited {proc.returncode} on r={r}: {proc.stderr.strip()[-400:]}")
    run(args, one, args.label or Path(base[0]).name)


def cmd_cycles(args):
    def one(scene, frame, r, seed):
        proc = subprocess.run([args.blender, "-b", "--factory-startup", "-noaudio", "-t", str(args.threads),
                               "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
                               "bpy-render", str(r), str(seed), str(args.spp), str(frame)],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                              timeout=args.timeout)
        if proc.returncode or not frame.is_file():
            raise SystemExit(f"blender exited {proc.returncode} on r={r}: {proc.stderr.strip()[-400:]}")
    run(args, one, args.label or "cycles")


def cmd_compare(args):
    runs = [json.loads(Path(p).read_text()) for p in args.files]
    base = runs[0]
    print(f"baseline {base['label']} ({base['spp']} spp x {len(base['seeds'])}); ratios other/baseline")
    for key in base["cases"]:
        b = base["cases"][key]
        parts = [f"r={key} base E {b['E'][0]:.3f} fwhm {b['fwhm'][0]:.2f}px core {b['core'][0]:.3f}"]
        for o in runs[1:]:
            c = o["cases"].get(key)
            if not c:
                parts.append(f"{o['label']}: missing")
                continue
            ratio = lambda k: c[k][0] / b[k][0] if b[k][0] else math.inf  # noqa: E731
            parts.append(f"{o['label']}: E x{ratio('E'):.3f} fwhm x{ratio('fwhm'):.2f} w90 x{ratio('w90'):.2f} "
                         f"core {c['core'][0]:.3f} tail {c['tail'][0]:.3f}")
        print(" | ".join(parts))


def bpy_render(argv):
    """Inside Blender: build the same scene description directly (no exporter) and render Cycles CPU."""
    import bpy
    from mathutils import Matrix, Vector
    rough, seed, spp, out = float(argv[0]), int(argv[1]), int(argv[2]), argv[3]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    sc.cycles.samples, sc.cycles.seed = spp, seed
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = sc.cycles.use_light_tree = False
    sc.cycles.max_bounces = DEPTH - 1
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
    bsdf.distribution = "GGX"
    bsdf.inputs["Base Color"].default_value = (*BASE, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = rough
    bpy.context.object.data.materials.append(mat)
    f, r, u = camera_basis()
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.sensor_fit, cam_data.angle_y = "VERTICAL", math.radians(VFOV)
    cam = bpy.data.objects.new("Cam", cam_data)
    sc.collection.objects.link(cam)
    cam.matrix_world = Matrix(((r[0], u[0], -f[0], EYE[0]), (r[1], u[1], -f[1], EYE[1]),
                               (r[2], u[2], -f[2], EYE[2]), (0, 0, 0, 1)))
    sc.camera = cam
    x, y = Vector(norm(U)), Vector(V_DIR)
    z = x.cross(y)  # the light emits along local -Z = -(U x V)
    light = bpy.data.lights.new("Strip", "AREA")
    light.shape, light.size, light.size_y, light.energy = "RECTANGLE", math.sqrt(dot(U, U)), STRIP, POWER
    obj = bpy.data.objects.new("Strip", light)
    sc.collection.objects.link(obj)
    obj.matrix_world = Matrix(((x[0], y[0], z[0], CENTRE[0]), (x[1], y[1], z[1], CENTRE[1]),
                               (x[2], y[2], z[2], CENTRE[2]), (0, 0, 0, 1)))
    obj.visible_camera = False
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    img.colorspace_settings.name = "Non-Color"
    flat = img.pixels[:]  # bottom row first, RGBA, matching the PFM row order
    os.remove(sc.render.filepath)
    with open(out, "wb") as fh:
        fh.write(f"PF\n{W} {H}\n-1\n".encode())
        fh.write(struct.pack(f"<{W * H * 3}f", *(flat[4 * i + c] for i in range(W * H) for c in range(3))))


def main():
    if "--" in sys.argv and "bpy-render" in sys.argv:
        return bpy_render(sys.argv[sys.argv.index("bpy-render") + 1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub_ = ap.add_subparsers(dest="cmd", required=True)
    for name in ("render", "cycles"):
        p = sub_.add_parser(name)
        p.add_argument("out")
        p.add_argument("--label")
        p.add_argument("--spp", type=int, default=256)
        p.add_argument("--seeds", type=int, default=4)
        p.add_argument("--seed", type=int, help="master seed to replay")
        p.add_argument("--rough", default=",".join(map(str, ROUGH)))
        p.add_argument("--keep", help="keep scenes and frames in this directory")
        p.add_argument("--timeout", type=float, default=1800)
        if name == "render":
            p.add_argument("--renderer", required=True, help="command prefix, e.g. './br cpu' or 'build/br'")
        else:
            p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
            p.add_argument("--threads", type=int, default=8)
    p = sub_.add_parser("compare")
    p.add_argument("files", nargs="+")
    args = ap.parse_args()
    {"render": cmd_render, "cycles": cmd_cycles, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
