"""Public differential controls for the rectangle-lamp core deficit: one fixed camera, one floor, one lamp.

Generated public inputs only (no held-out geometry or seeds). Factors, each varied against a common metal GGX row:
  roughness  metal GGX at 0.02 0.05 0.08 0.10 0.12 0.20 (below / across / above 0.1)
  shader     at 0.05 and 0.20: multiscatter GGX metal, Principled dielectric, Principled metallic 0.5
  geometry   at 0.05 and 0.20: lamp rolled 40 degrees about its normal (same camera)
  emitter    at 0.05 and 0.20: emissive mesh quad instead of the analytic area lamp (same place and size;
             emission strength P / A, so radiance matches the area lamp's P / (pi A) in Cycles)
  control    Diffuse BSDF floor (no roughness)

Modes
  python3 controls.py --check                 analytic perfect-mirror footprint of every lamp corner (no Blender)
  BLENDER=... python3 controls.py OUT_DIR     Cycles CPU references (2 seeds) + exporter .br for every case
  blender -b --factory-startup --python-exit-code 1 -P controls.py -- CASE SEED OUT.pfm [OUT.blend]
Run from the repository root (tests/cycles_parity.py and tools/export_blender.py of this commit are used).
Cycles: BOX 1 px filter, clamp off, light threshold 0, light tree off, adaptive and denoise off, max bounces
DEPTH - 1 (direct light only, as tests' strip diagnostic does), Standard view.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

W, H, DEPTH, FRAME, CAMERA, SPP = 128, 96, 2, 1, "CtlCam", 2048
SEEDS = (1201, 2402)
EYE, LOOK, LENS, SENSOR = (0.0, -5.0, 1.6), (0.0, -2.2, 0.0), 35.0, 36.0
LAMP_C, LAMP_SIZE, LAMP_P = (0.0, 3.0, 3.0), (1.6, 0.6), 160.0
BASE_METAL, BASE_DIEL = (0.56, 0.57, 0.58), (0.05, 0.05, 0.05)

CASES = {}
for r in (0.02, 0.05, 0.08, 0.10, 0.12, 0.20):
    CASES[f"m_r{r:.2f}"] = dict(shader="metal", rough=r, roll=0, emitter="area")
for r in (0.05, 0.20):
    CASES[f"ms_r{r:.2f}"] = dict(shader="metal_ms", rough=r, roll=0, emitter="area")
    CASES[f"d_r{r:.2f}"] = dict(shader="dielectric", rough=r, roll=0, emitter="area")
    CASES[f"mx_r{r:.2f}"] = dict(shader="mixed", rough=r, roll=0, emitter="area")
    CASES[f"rot_r{r:.2f}"] = dict(shader="metal", rough=r, roll=40, emitter="area")
    CASES[f"mesh_r{r:.2f}"] = dict(shader="metal", rough=r, roll=0, emitter="mesh")
CASES["diffuse"] = dict(shader="diffuse", rough=None, roll=0, emitter="area")


def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _add(a, b): return tuple(x + y for x, y in zip(a, b))
def _mul(a, s): return tuple(x * s for x in a)
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _norm(a): return _mul(a, 1 / math.sqrt(_dot(a, a)))


def mirror_point():
    """Floor point where the lamp centre is seen in a perfect mirror; the lamp is aimed at it."""
    m = (LAMP_C[0], LAMP_C[1], -LAMP_C[2])
    t = EYE[2] / (EYE[2] - m[2])
    return _add(EYE, _mul(_sub(m, EYE), t))


def lamp_frame(roll):
    """Unit (x, y, n) of the lamp as Blender builds it: -Z (emission) toward the aim point, Y up, rolled."""
    n = _norm(_sub(mirror_point(), LAMP_C))          # emission direction (local -Z)
    z = _mul(n, -1)
    up = (0.0, 0.0, 1.0)
    x = _norm(_cross(up, z))
    y = _cross(z, x)
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    return _add(_mul(x, c), _mul(y, s)), _add(_mul(y, c), _mul(x, -s)), n


def corners(roll):
    x, y, _ = lamp_frame(roll)
    hx, hy = LAMP_SIZE[0] / 2, LAMP_SIZE[1] / 2
    return [_add(LAMP_C, _add(_mul(x, sx * hx), _mul(y, sy * hy))) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def project(p):
    """Pixel (x right, y down from the top row) of world point p, Blender camera with horizontal sensor fit."""
    f = _norm(_sub(LOOK, EYE))
    r = _norm(_cross(f, (0, 0, 1)))
    u = _cross(r, f)
    q = _sub(p, EYE)
    tan_h = SENSOR / 2 / LENS
    tan_v = tan_h * H / W
    return (1 + _dot(q, r) / _dot(q, f) / tan_h) * W / 2, (1 - _dot(q, u) / _dot(q, f) / tan_v) * H / 2


def footprint(roll):
    """Perfect-mirror image of the lamp: projected corners of the lamp reflected in z = 0."""
    return [project((c[0], c[1], -c[2])) for c in corners(roll)]


def check():
    for roll in (0, 40):
        fp = footprint(roll)
        print(f"roll {roll}: mirror footprint corners (px) {[(round(x, 1), round(y, 1)) for x, y in fp]}; "
              f"lamp centre direct view {tuple(round(v, 1) for v in project(LAMP_C))} (outside frame: "
              f"{not (0 <= project(LAMP_C)[1] < H)})")


def blender_main(case, seed, out_pfm, out_blend=None):
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector

    c = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    s.world = world

    bpy.ops.mesh.primitive_plane_add(size=40)
    floor = bpy.context.object
    m = bpy.data.materials.new("Floor")
    m.use_nodes = True
    nt = m.node_tree
    if c["shader"] == "diffuse":
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
        nt.links.new(d.outputs["BSDF"], nt.nodes["Material Output"].inputs["Surface"])
    else:
        b = nt.nodes["Principled BSDF"]
        b.distribution = "MULTI_GGX" if c["shader"] == "metal_ms" else "GGX"
        base, metal = {"metal": (BASE_METAL, 1.0), "metal_ms": (BASE_METAL, 1.0), "dielectric": (BASE_DIEL, 0.0),
                       "mixed": (BASE_METAL, 0.5)}[c["shader"]]
        b.inputs["Base Color"].default_value = (*base, 1.0)
        b.inputs["Metallic"].default_value = metal
        b.inputs["Roughness"].default_value = c["rough"]
    floor.data.materials.append(m)

    x, y, n = (Vector(v) for v in lamp_frame(c["roll"]))
    z = -n
    mat = Matrix(((x[0], y[0], z[0], LAMP_C[0]), (x[1], y[1], z[1], LAMP_C[1]), (x[2], y[2], z[2], LAMP_C[2]),
                  (0, 0, 0, 1)))
    if c["emitter"] == "area":
        ld = bpy.data.lights.new("Panel", "AREA")
        ld.shape, ld.size, ld.size_y, ld.energy = "RECTANGLE", LAMP_SIZE[0], LAMP_SIZE[1], LAMP_P
        obj = bpy.data.objects.new("Panel", ld)
        s.collection.objects.link(obj)
        obj.matrix_world = mat
        obj.visible_camera = False
    else:
        bpy.ops.mesh.primitive_plane_add(size=1)
        q = bpy.context.object
        q.matrix_world = mat @ Matrix.Diagonal((LAMP_SIZE[0], LAMP_SIZE[1], 1, 1))
        em = bpy.data.materials.new("Emitter")
        em.use_nodes = True
        ent = em.node_tree
        ent.nodes.remove(ent.nodes["Principled BSDF"])
        e = ent.nodes.new("ShaderNodeEmission")
        e.inputs["Strength"].default_value = LAMP_P / (LAMP_SIZE[0] * LAMP_SIZE[1])
        ent.links.new(e.outputs["Emission"], ent.nodes["Material Output"].inputs["Surface"])
        q.data.materials.append(em)
        # plane normal is local +Z; flip so the emitting front face points along n (local -Z of the lamp frame)
        q.matrix_world = q.matrix_world @ Matrix.Diagonal((1, -1, -1, 1))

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
    cy.samples, cy.seed, cy.use_animated_seed = SPP, seed, False
    cy.use_adaptive_sampling = cy.use_denoising = cy.use_light_tree = False
    cy.pixel_filter_type, cy.filter_width = "BOX", 1.0
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = DEPTH - 1
    cy.transparent_max_bounces = DEPTH - 1
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.blur_glossy = 0.0
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
    cy.light_sampling_threshold = 0.0
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    if out_pfm == "-":
        return
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode, im.exr_codec = "OPEN_EXR", "32", "RGB", "NONE"
    r.filepath = out_pfm + ".exr"
    bpy.ops.render.render(write_still=True)
    ex = bpy.data.images.load(r.filepath)
    ex.colorspace_settings.name = "Non-Color"
    px = np.array(ex.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3]
    assert np.isfinite(px).all()
    with open(out_pfm, "wb") as f:
        f.write(f"PF\n{W} {H}\n-1\n".encode())
        f.write(px.astype("<f4").tobytes())
    os.remove(r.filepath)


def driver(out):
    here = Path(__file__).resolve()
    root = Path.cwd()
    sys.path.insert(0, str(root / "tests"))
    from cycles_parity import provenance, read_pfm
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    blender = os.environ.get("BLENDER", "blender")
    exporter = root / "tools" / "export_blender.py"
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    ver = subprocess.run([blender, "-b", "--factory-startup", "--python-expr",
                          "import bpy; print('VERSION', bpy.app.version_string)"], capture_output=True, text=True).stdout
    rec = dict(provenance=provenance(here, frame=FRAME, camera=CAMERA, width=W, height=H, depth=DEPTH),
               generator_sha256=sha(here), exporter_sha256=sha(exporter),
               blender=re.search(r"^VERSION (.+)$", ver, re.M).group(1), host=platform.platform(),
               machine=platform.machine(), spp=SPP, cycles_seeds=list(SEEDS), filter="BOX 1px", clamp=0.0,
               files={}, exports={}, seconds={}, export_logs={})
    for case in CASES:
        for i, seed in enumerate(SEEDS):
            pfm = out / f"{case}-{i}.pfm"
            t = time.time()
            p = subprocess.run([blender, "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "-P",
                                str(here), "--", case, str(seed), str(pfm),
                                *([str(out / f"{case}.blend")] if i == 0 else [])],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if p.returncode:
                sys.exit(f"{case} seed {seed}: {p.stderr[-800:]}")
            read_pfm(pfm, W, H)
            rec["files"][pfm.name] = sha(pfm)
            rec["seconds"][pfm.name] = round(time.time() - t, 1)
            print(case, i, "ok", rec["seconds"][pfm.name], "s", flush=True)
        blend, target = out / f"{case}.blend", out / f"{case}.br"
        p = subprocess.run([blender, "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", str(blend),
                            "--python", str(exporter), "--", str(target)],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        log = p.stdout + p.stderr
        warn = [l for l in log.splitlines() if "export_blender: warning" in l]
        if p.returncode or not target.is_file():
            sys.exit(f"{case}: export failed:\n{log[-800:]}")
        rec["export_logs"][case] = warn  # recorded, not fatal: mesh emitters may warn; analysed separately
        blend.unlink()
        rec["exports"][target.name] = sha(target)
    (out / "refs.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("done", out)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--" in sys.argv:
        a = sys.argv[sys.argv.index("--") + 1:]
        blender_main(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
    elif len(sys.argv) == 2:
        driver(sys.argv[1])
    else:
        sys.exit(__doc__)
