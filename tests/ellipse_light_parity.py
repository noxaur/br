"""Direct diffuse illumination, independent quadrature and Blender 5.3 parity.

python3 tests/ellipse_light_parity.py build/br --blender none --cases 12
python3 tests/ellipse_light_parity.py build/br --cases 3
Failures save inputs, rendered frames and a replay command under build/blackbox-failures.
Replay any printed seed with --seed N --cases 1. No external Python packages.
"""
import argparse
from math import asin, atan, cos, degrees, isfinite, pi, sin, sqrt
import os
from pathlib import Path
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

N = 16
SPP = 4096
RHO = (.65, .5, .8)
COLOR = (1., .75, .375)
VARIANTS = ("open", "shadow", "double")
REPO = Path(__file__).resolve().parents[1]
EXPORT = REPO / "tools/export_blender.py"


def geometry(seed):
    r = random.Random(seed)
    return (r.choice((-1, 1)) * r.uniform(.45, 1.2), r.uniform(-1, 1),
            r.uniform(1.05, 1.65), r.uniform(.28, .88), r.uniform(20, 60))


def integral(x, y, case, blocked):
    """Integral of cos_i cos_o / distance^2 over the visible light.

    A black card at z=1.2 covers x >= cx/2. At this halfway point a ray
    to (cx+u,cy+v,2.4) survives iff u < -x. Integrate u=a*sin(t),
    then integrate 2.4^2/(d^2+w^2)^2 analytically along the vertical chord.
    """
    cx, cy, a, b, _ = case
    if blocked and x >= a:
        return 0.
    end = asin(-x / a) if blocked and x > -a else pi / 2
    step = (end + pi / 2) / 32
    total = 0.
    for i in range(32):
        t = (i + .5) * step - pi / 2
        d2 = 2.4**2 + (cx + a * sin(t) - x)**2
        d = sqrt(d2)
        lo = cy - y - b * cos(t)
        hi = cy - y + b * cos(t)
        chord = (hi / (d2 + hi*hi) - lo / (d2 + lo*lo)
                 + (atan(hi/d) - atan(lo/d)) / d) / (2*d2)
        total += chord * a * cos(t)
    return total * step * 2.4**2


def reference(case):
    # Camera z=1 with 4-unit square footprint, PFM rows start at bottom.
    # Power / (pi * area) gives emitter radiance. Lambertian BRDF = rho/pi.
    _, _, a, b, power = case
    scale = power / (pi**3 * a * b)
    coords = [[4 * (i + (j + .5)/4) / N - 2 for j in range(4)] for i in range(N)]
    images = {}
    for variant in ("open", "shadow"):
        rgb = []
        for ys in coords:
            for xs in coords:
                k = sum(integral(x, y, case, variant == "shadow") for x in xs for y in ys)
                rgb.extend(scale * k / 16 * r * c for r, c in zip(RHO, COLOR))
        images[variant] = rgb
    images["double"] = [2*x for x in images["open"]]
    return images


def scene(case, variant):
    cx, cy, a, b, power = case
    power *= 2 if variant == "double" else 1
    lines = [f"camera 0 0 1 0 0 0 0 1 0 {degrees(2*atan(2))}", "world 0 0 0",
             "mat floor " + " ".join(map(str, RHO)), "mat card 0 0 0",
             "tri floor -6 -6 0 6 -6 0 6 6 0", "tri floor -6 -6 0 6 6 0 -6 6 0"]
    if variant == "shadow":
        e = cx/2
        lines.extend([f"tri card {e} -6 1.2 {e+12} -6 1.2 {e+12} 6 1.2",
                      f"tri card {e} -6 1.2 {e+12} 6 1.2 {e} 6 1.2"])
    lines.append(f"ellipse {cx} {cy} 2.4 {2*a} 0 0 0 {2*b} 0 "
                 + " ".join(str(power*c) for c in COLOR))
    return "\n".join(lines) + "\n"


def blender_scene(root, seed):
    import bpy
    if bpy.app.version[:2] != (5, 3):
        raise RuntimeError(f"expected Blender 5.3, found {bpy.app.version_string}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = SPP
    s.cycles.seed = seed
    s.cycles.max_bounces = 0
    s.cycles.use_adaptive_sampling = s.cycles.use_denoising = False
    s.cycles.pixel_filter_type = "BOX"
    s.render.resolution_x = s.render.resolution_y = N
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"
    bpy.ops.object.camera_add(location=(0, 0, 1))
    s.camera = bpy.context.object
    s.camera.data.lens = s.camera.data.sensor_width / 4

    def plane(location, color):
        bpy.ops.mesh.primitive_plane_add(size=12, location=location)
        obj = bpy.context.object
        m = bpy.data.materials.new("mat")
        m.use_nodes = True
        tree = m.node_tree
        tree.nodes.clear()
        bsdf = tree.nodes.new("ShaderNodeBsdfDiffuse")
        bsdf.inputs["Color"].default_value = (*color, 1)
        tree.links.new(bsdf.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
        obj.data.materials.append(m)
        return obj

    cx, cy, a, b, power = geometry(seed)
    plane((0, 0, 0), RHO)
    card = plane((6 + cx/2, 0, 1.2), (0, 0, 0))
    bpy.ops.object.light_add(type="AREA", location=(cx, cy, 2.4))
    lamp = bpy.context.object.data
    lamp.shape = "ELLIPSE"
    lamp.size, lamp.size_y = 2*a, 2*b
    lamp.normalize = True
    lamp.color = COLOR
    for v in VARIANTS:
        lamp.energy = power * (2 if v == "double" else 1)
        card.hide_render = v != "shadow"
        s.render.filepath = str(root / (v + ".exr"))
        bpy.ops.wm.save_as_mainfile(filepath=str(root / (v + ".blend")))
        bpy.ops.render.render(write_still=True)
        pixels = bpy.data.images.load(s.render.filepath).pixels[:]
        rgb = [x for i, x in enumerate(pixels) if i % 4 != 3]
        (root / (v + ".rgb")).write_bytes(struct.pack(f"<{3*N*N}f", *rgb))


def run(*args):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    if p.returncode or "export_blender: warning:" in p.stdout:
        raise RuntimeError(f"{args} returned {p.returncode}\n{p.stdout[-3000:]}")


def decode(data):
    rgb = struct.unpack(f"<{3*N*N}f", data)
    if not all(isfinite(x) and x >= 0 for x in rgb):
        raise ValueError("invalid linear RGB")
    return rgb


def render(exe, src, seed):
    out = src.with_suffix(".pfm")
    run(exe, src, out, str(N), str(N), str(SPP), "1", str(seed))
    with out.open("rb") as f:
        if [f.readline().strip() for _ in range(3)] != [b"PF", f"{N} {N}".encode(), b"-1.0"]:
            raise ValueError(f"invalid PFM header in {out}")
        return decode(f.read())


def relative(image, ref):
    return sqrt(sum((x-y)**2 for x, y in zip(image, ref)) / sum(y*y for y in ref))


def metrics(images, ref, partial):
    errors = [relative(images[v], ref[v]) for v in VARIANTS]
    def transmission(data, i):
        return data["shadow"][i] / data["open"][i]
    mae = sum(abs(transmission(images, i) - transmission(ref, i)) for i in partial) / len(partial)
    scaling = relative(images["double"], [2*x for x in images["open"]])
    return (*errors, mae, scaling)


# Relative L2 over all linear RGB pixels, absolute transmission error on
# partially shadowed pixels, and relative L2 for the same-seed power pair.
LIMITS = (.012, .018, .012, .012, .003)


def check(args, root, seed):
    case = geometry(seed)
    print(f"seed={seed} cx,cy,a,b,power={case}", flush=True)
    ref = reference(case)
    partial = [i for i in range(0, 3*N*N, 3) if .1 < ref["shadow"][i]/ref["open"][i] < .9]
    if len(partial) < 32:
        raise AssertionError("insufficient penumbra coverage")
    failures = []

    def compare(label, images, target=ref, reject=False):
        values = metrics(images, target, partial)
        print(f"  {label:19s}", " ".join(f"{v:.6f}" for v in values), flush=True)
        if any(x > lim for x, lim in zip(values, LIMITS)) != reject:
            failures.append(label)

    direct, wrong = {}, {}
    for v in VARIANTS:
        src = root / (v + ".direct.br")
        src.write_text(scene(case, v))
        direct[v] = render(args.exe, src, seed)
        src = root / (v + ".rectangle.br")
        src.write_text(scene(case, v).replace("ellipse ", "area "))
        wrong[v] = render(args.exe, src, seed)
    compare("br/reference", direct)
    compare("rectangle (reject)", wrong, reject=True)
    if args.blender != "none":
        command = (args.blender, "-b", "-t", "4", "--python-exit-code", "1")
        run(*command, "-P", Path(__file__).resolve(), "--", root, str(seed))
        cycles, exported = {}, {}
        for v in VARIANTS:
            cycles[v] = decode((root / (v + ".rgb")).read_bytes())
            src = root / (v + ".br")
            run(*command, root / (v + ".blend"), "-P", EXPORT, "--", src)
            if sum(line.startswith("ellipse ") for line in src.read_text().splitlines()) != 1:
                raise AssertionError(f"{v}: expected one exported ellipse")
            exported[v] = render(args.exe, src, seed)
        compare("Cycles/reference", cycles)
        compare("export/reference", exported)
        compare("export/Cycles", exported, cycles)
    if failures:
        raise AssertionError(f"unexpected gate result: {failures}, limits={LIMITS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"), help="Blender 5.3 executable or none")
    parser.add_argument("--seed", type=int, default=41129)
    parser.add_argument("--cases", type=int, default=3)
    args = parser.parse_args()
    if args.cases < 1 or args.seed < 0 or args.seed + args.cases > 2**31:
        parser.error("provide positive case count and seeds in 0..2147483647")
    print("  comparison          open L2  shade L2 double L2 pen. MAE power L2")
    for seed in range(args.seed, args.seed + args.cases):
        with tempfile.TemporaryDirectory(prefix="ellipse-") as tmp:
            try:
                check(args, Path(tmp), seed)
            except Exception as failure:
                replay = shlex.join([sys.executable, __file__, args.exe, "--blender", args.blender,
                                     "--seed", str(seed), "--cases", "1"])
                failures = Path(os.environ.get("ARTIFACTS") or REPO / "build/blackbox-failures")
                failures.mkdir(parents=True, exist_ok=True)
                from saved_artifacts import failure_dir
                destination = failure_dir(failures, f"ellipse-{seed}-")
                shutil.copytree(tmp, destination, dirs_exist_ok=True)
                (destination / "failure.txt").write_text(f"{failure}\n{replay}\n")
                print(f"FAIL seed {seed}: {failure}\nArtifacts: {destination}\nReplay: {replay}", file=sys.stderr)
                return 1
    print(f"PASS {args.cases} cases, blender={args.blender}")


if __name__ == "__main__":
    if "bpy" in sys.modules:
        blender_scene(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        sys.exit(main())
