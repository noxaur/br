"""Pose sweeps of a rectangle light reflected by a rough steel floor, for tests/panel_transition.py.

Importable without Blender for the case table and the selection map. Inside Blender (5.3+, Cycles CPU):

  blender -b --factory-startup -noaudio --python scene.py -- CASE SEED SPP OUT.pfm [SAVE.blend]

builds CASE, optionally saves the .blend before rendering, renders Cycles CPU with SEED at SPP samples and writes
scene-linear RGB as a PFM (bottom row first). Conventions follow tests/panel_parity/scene.py: black world, only the
floor is lit, depth 2 (one Cycles bounce), clamping, adaptive sampling, light tree, denoising and glossy blur off,
one-pixel box filter, the light invisible to camera rays.

Without Blender:

  python3 scene.py --select

prints, per case, the share of lobe pixels on each side of the predicted geometric bypass crossing. That
prediction is used ONLY to choose the poses below so every sweep spans the crossing; nothing scores against it.

  R = (|u| + |v|) / 2, c = light centre - hit, d = max(|c| - R, |c . n_light|)
  theta_min = max(0, angle(c, mirror) - asin(R / |c|)) / 2 outside the bounding sphere (|c| > R), else 0
  q = A D_GGX(theta_min) / (2 (n.v + sqrt(a2 + (1 - a2) (n.v)^2))) / d^2, crossing at q = 1, a2 = alpha^2

Sweeps (four adjacent poses each, one parameter varied):
  tangent  near-tangent view (n.v 0.12), mirror-centred panel moved outwards
  sphere   wide low panel tilted towards the floor, so near hits lie inside its bounding sphere, moved outwards
  thin     thin panel spun about its own normal and tilted (rotated thin panel); R and A stay fixed
  azimuth  panel swung off the mirror direction about the floor normal
"""
import math
import sys

FRAME, CAMERA, W, H, DEPTH = 1, "FloorCam", 64, 48, 2
FOV_Y, EYE_DIST = 30.0, 5.0
STEEL = (0.56, 0.57, 0.58)
POWER = 60.0

# rough: Principled roughness (alpha = rough^2, all safely above the 0.1 alpha floor's roughness).
# view: n.v of the camera ray to the frame centre. dist: panel centre from the frame centre. az: degrees about the
# floor normal from the mirror direction. elev: degrees added to the mirror elevation. spin: degrees about the
# panel normal. tilt: degrees the panel normal is turned away from the frame centre (about the panel's x edge).
_BASE = dict(kind="metal", base=STEEL, az=0.0, elev=0.0, spin=0.0, tilt=0.0)
SWEEPS = {
    "tangent": [dict(rough=0.2, view=0.12, size=(1.6, 0.3), dist=x) for x in (2.0, 2.8, 3.8, 5.0)],
    "sphere": [dict(rough=0.3, view=0.3, size=(2.6, 0.6), dist=x, tilt=-30.0) for x in (1.0, 1.5, 2.2, 3.2)],
    "thin": [dict(rough=0.15, view=0.2, size=(1.8, 0.06), dist=2.4, elev=15.0, spin=s, tilt=t)
             for s, t in ((0.0, 0.0), (30.0, 10.0), (60.0, 20.0), (90.0, 30.0))],
    "azimuth": [dict(rough=0.25, view=0.25, size=(1.2, 0.6), dist=2.2, az=a) for a in (0.0, 12.0, 24.0, 36.0)],
}
CASES = {f"{sweep}_{i}": dict(_BASE, sweep=sweep, pose=i, **p)
         for sweep, poses in SWEEPS.items() for i, p in enumerate(poses)}


# Pure-Python geometry shared by Blender construction and the selection map.
def add(a, b): return tuple(x + y for x, y in zip(a, b))
def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def mul(a, s): return tuple(x * s for x in a)
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def norm(a): return math.sqrt(dot(a, a))
def unit(a): return mul(a, 1.0 / norm(a))


def rotate(v, axis, deg):
    """Rodrigues rotation of v about unit axis."""
    t = math.radians(deg)
    return add(add(mul(v, math.cos(t)), mul(cross(axis, v), math.sin(t))), mul(axis, dot(axis, v) * (1 - math.cos(t))))


def camera(c):
    """(eye, x, y, z) with Blender's camera convention: looks along -z, up +y."""
    th = math.acos(c["view"])
    eye = (0.0, -EYE_DIST * math.sin(th), EYE_DIST * math.cos(th))
    z = unit(eye)
    x = unit(cross((0.0, 0.0, 1.0), z))
    return eye, x, cross(z, x), z


def panel(c):
    """(centre, x edge unit, y edge unit, emission direction) of the rectangle light."""
    th = math.acos(c["view"])
    el = math.radians(90.0 - math.degrees(th) + c["elev"])
    az = math.radians(c["az"])
    d = (math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))
    p = mul(d, c["dist"])
    ez = unit(p)  # local +Z points away from the frame centre; the light emits along -Z
    ex = unit(cross((0.0, 0.0, 1.0), ez))
    ey = cross(ez, ex)
    ex, ey = rotate(ex, ez, c["spin"]), rotate(ey, ez, c["spin"])
    ey, ez = rotate(ey, ex, c["tilt"]), rotate(ez, ex, c["tilt"])
    return p, ex, ey, mul(ez, -1.0)


def pixel_ray(c, px, py):
    """Ray through pixel (px, py), py = 0 at the top row."""
    eye, x, y, z = camera(c)
    t = math.tan(math.radians(FOV_Y) / 2)
    u = (2 * (px + 0.5) / W - 1) * t * W / H
    v = (1 - 2 * (py + 0.5) / H) * t
    return eye, unit(add(add(mul(x, u), mul(y, v)), mul(z, -1.0)))


def ggx_d(alpha2, cos_t):
    k = (alpha2 - 1) * cos_t * cos_t + 1
    return alpha2 / (math.pi * k * k)


def predict(c, px, py):
    """(q, theta_min) at the floor hit of pixel (px, py), or None off the floor. Selection only."""
    eye, r = pixel_ray(c, px, py)
    if r[2] >= 0:
        return None
    hit = add(eye, mul(r, -eye[2] / r[2]))
    view = unit(sub(eye, hit))
    nv = view[2]
    mirror = (-view[0], -view[1], view[2])
    centre, ex, ey, emit = panel(c)
    sx, sy = c["size"]
    rad, area = (sx + sy) / 2, sx * sy
    cc = sub(centre, hit)
    lc = norm(cc)
    dist = max(lc - rad, abs(dot(cc, emit)))
    if lc > rad:
        ang = math.acos(max(-1.0, min(1.0, dot(cc, mirror) / lc)))
        theta = max(0.0, ang - math.asin(rad / lc)) / 2
    else:
        theta = 0.0
    a2 = max(c["rough"] ** 2, 0.01) ** 2
    pdf = area * ggx_d(a2, math.cos(theta)) / (2 * (nv + math.sqrt(a2 + (1 - a2) * nv * nv)))
    return (pdf / (dist * dist) if dist > 0 else math.inf), theta


def lowest_corner(c):
    centre, ex, ey, _ = panel(c)
    sx, sy = c["size"]
    return min(centre[2] + a * sx / 2 * ex[2] + b * sy / 2 * ey[2] for a in (-1, 1) for b in (-1, 1))


def selection(c):
    """Lobe pixels (theta_min within 3 atan(alpha)) predicted on each side, inside the bounding sphere, q range."""
    alpha = max(c["rough"] ** 2, 0.01)
    lobe = [p for p in (predict(c, x, y) for y in range(H) for x in range(W)) if p and p[1] <= 3 * math.atan(alpha)]
    qs = [q for q, _ in lobe]
    return dict(lobe=len(qs), mis=sum(q > 1 for q in qs), bypass=sum(q <= 1 for q in qs),
                inside=sum(t == 0.0 for _, t in lobe), q_min=min(qs, default=math.nan),
                q_max=max(qs, default=math.nan), low=lowest_corner(c))


def build(case):
    import bpy
    from mathutils import Matrix
    c = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.frame_set(FRAME)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.use_light_tree = False
    sc.cycles.max_bounces = DEPTH - 1
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0.0
    sc.cycles.blur_glossy = 0.0
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = True
    sc.cycles.pixel_filter_type, sc.cycles.filter_width = "BOX", 1.0
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.world = world

    bpy.ops.mesh.primitive_plane_add(size=400.0)
    floor = bpy.context.object
    mat = bpy.data.materials.new("floor")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.distribution = "GGX"
    bsdf.inputs["Base Color"].default_value = (*c["base"], 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = c["rough"]
    floor.data.materials.append(mat)

    def place(obj, origin, x, y, z):
        obj.matrix_world = Matrix(((x[0], y[0], z[0], origin[0]), (x[1], y[1], z[1], origin[1]),
                                   (x[2], y[2], z[2], origin[2]), (0.0, 0.0, 0.0, 1.0)))

    eye, x, y, z = camera(c)
    cam_data = bpy.data.cameras.new(CAMERA)
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(FOV_Y)
    cam = bpy.data.objects.new(CAMERA, cam_data)
    sc.collection.objects.link(cam)
    place(cam, eye, x, y, z)
    sc.camera = cam

    centre, ex, ey, emit = panel(c)
    light = bpy.data.lights.new("Panel", "AREA")
    light.shape, light.size, light.size_y, light.energy = "RECTANGLE", *c["size"], POWER
    obj = bpy.data.objects.new("Panel", light)
    sc.collection.objects.link(obj)
    place(obj, centre, ex, ey, mul(emit, -1.0))
    obj.visible_camera = False  # the renderer's analytic lights are invisible to camera rays
    bpy.context.view_layer.update()
    return sc


def write_pfm(path, rows):
    """rows: H x W x 3 floats, bottom row first."""
    import struct
    with open(path, "wb") as out:
        out.write(f"PF\n{W} {H}\n-1\n".encode())
        out.write(struct.pack(f"<{W * H * 3}f", *(float(v) for row in rows for px in row for v in px)))


def main(argv):
    import bpy
    import numpy as np
    import os
    case, seed, spp, out = argv[0], int(argv[1]), int(argv[2]), argv[3]
    sc = build(case)
    if len(argv) > 4:
        bpy.ops.wm.save_as_mainfile(filepath=argv[4])
    sc.cycles.seed = seed
    sc.cycles.samples = spp
    sc.render.image_settings.file_format, sc.render.image_settings.color_depth = "OPEN_EXR", "32"
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    img.colorspace_settings.name = "Non-Color"
    px = np.array(img.pixels[:], dtype=np.float64).reshape(H, W, 4)[:, :, :3]  # Blender stores bottom row first
    os.remove(sc.render.filepath)
    write_pfm(out, px.tolist())
    print("BLENDER_VERSION", bpy.app.version_string)


if __name__ == "__main__" and "--" in sys.argv:
    main(sys.argv[sys.argv.index("--") + 1:])
elif __name__ == "__main__" and sys.argv[1:] == ["--select"]:
    bad = []
    for name, spec in CASES.items():
        s = selection(spec)
        print(f"{name:10s} lobe {s['lobe']:4d}  mis {s['mis']:4d}  bypass {s['bypass']:4d}  "
              f"inside {s['inside']:4d}  q {s['q_min']:.3g}..{s['q_max']:.3g}  lowest corner {s['low']:.2f}")
        if min(s["mis"], s["bypass"]) < 0.02 * s["lobe"] or s["low"] < 0.05:
            bad.append(name)
    sys.exit(f"poses without both sides or touching the floor: {bad}" if bad else 0)
