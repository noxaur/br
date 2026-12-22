"""Hair BSDF and Principled Hair (Chiang and Huang) through the public CLI and live Cycles.

python3 tests/hair.py EXE [--seed S] [--blender PATH|none]

The analytic part lights one ray-facing ribbon with a zero-angle Sun or a uniform
world and compares the frame with an independent evaluation of the Cycles 5.3
closures. The live part exports Curves and particle hair from Blender and compares the
frame with a fresh Cycles render.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
N = 32
PI = math.pi
LIVE = ("reflection", "transmission", "mixed", "color", "melanin", "absorption", "linked", "curves", "curves-chiang", "bent", "round", "arc", "huang")


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def unit(a):
    length = math.sqrt(dot(a, a))
    return tuple(x/length for x in a)


def along(a, b, s):
    return tuple(x + y*s for x, y in zip(a, b))


def clamp(x, low=-1., high=1.):
    return max(low, min(high, x))


def legacy(kind, offset, u, v, tangent, normal, wi, wo):
    """PDF of the Cycles Hair BSDF, which is also its value over the color."""
    if (dot(normal, wo) >= 0) != (kind == "reflection"):
        return 0.
    u, v = clamp(u, .001), clamp(v, .001)
    offset = -offset
    iz, oz = dot(tangent, wi), dot(tangent, wo)
    side = unit(along(wi, tangent, -iz))
    theta_r, theta_i = PI/2 - math.acos(clamp(iz)), PI/2 - math.acos(clamp(oz))
    cos_phi = dot(unit(along(wo, tangent, -oz)), side)
    if PI/2 - abs(theta_i) < .001 or (kind == "reflection" and cos_phi < 0):
        return 0.
    a = math.atan(((PI/2 + theta_r)/2 - offset) / u)
    b = math.atan(((-PI/2 + theta_r)/2 - offset) / u)
    t = (theta_i + theta_r)/2 - offset
    theta_pdf = u / (2*(t*t + u*u)*(a-b)*math.cos(theta_i))
    phi = math.acos(clamp(cos_phi))
    if kind == "reflection":
        return math.cos(min(phi/v, PI)/2) * .25/v * theta_pdf
    c = 2*math.atan(PI/2/v)
    return v / (c*((PI-phi)**2 + v*v)) * theta_pdf


def bessel(x):
    x *= x
    value, power, factorial, four = 1 + x/4, x*x, 1, 16
    for i in range(2, 10):
        factorial *= i*i
        value += power/(four*factorial)
        power *= x
        four *= 4
    return value


def longitudinal(sin_i, cos_i, sin_o, cos_o, v):
    c, s = cos_i*cos_o/v, sin_i*sin_o/v
    if v <= .1:
        log_i0 = c + .5*(1/(8*c) - math.log(2*PI) - math.log(c)) if c > 12 else math.log(bessel(c))
        return math.exp(log_i0 - s - 1/v + .6931 + math.log(.5/v))
    return math.exp(-s)*bessel(c) / (math.sinh(1/v)*2*v)


def trimmed_logistic(x, s):
    x = (x + PI) % (2*PI) - PI
    e = math.exp(-abs(x)/s)
    return e/(s*(1+e)**2) / (1 - 2/(1 + math.exp(PI/s)))


def fresnel(c, eta):
    c = abs(c)
    g = eta*eta - 1 + c*c
    if g <= 0:
        return 1.
    g = math.sqrt(g)
    a, b = (g-c)/(g+c), (c*(g+c)-1)/(c*(g-c)+1)
    return .5*a*a*(1 + b*b)


def chiang(sigma, roughness, radial, coat, ior, offset, tangent, wi, wo, h):
    """RGB value of the Cycles Chiang closure, cosine included, at ribbon offset h."""
    def variance(x):
        return (.726*x + .812*x*x + 3.7*x**20)**2

    v, s = clamp(roughness, .001), clamp(radial, .001)
    m0 = variance(clamp((1 - clamp(coat, 0)) * v, .001))
    v = variance(v)
    s = (.265*s + 1.194*s*s + 5.372*s**22) * math.sqrt(PI/8)
    alpha = -offset
    y = unit(cross(tangent, wi))
    z = unit(cross(tangent, y))
    sin_o = dot(wi, tangent)
    cos_o = math.sqrt(max(0, 1 - sin_o**2))
    phi_o = math.atan2(dot(wi, z), dot(wi, y))
    cos_t = math.sqrt(max(0, 1 - (sin_o/ior)**2))
    cos_gamma_o = math.sqrt(max(0, 1 - h*h))
    sin_gamma_t = h*cos_o / math.sqrt(ior*ior - sin_o**2)
    cos_gamma_t = math.sqrt(max(0, 1 - sin_gamma_t**2))
    gamma_o, gamma_t = math.asin(clamp(h)), math.asin(clamp(sin_gamma_t))
    f = fresnel(cos_o*cos_gamma_o, ior)
    lobes = []
    for absorb in sigma:
        t = math.exp(-absorb * 2*cos_gamma_t/cos_t)
        tt = (1-f)**2 * t
        trt = tt*t*f
        lobes.append((f, tt, trt, trt * t*f/(1 - t*f)))
    sin_i = dot(wo, tangent)
    cos_i = math.sqrt(max(0, 1 - sin_i**2))
    phi = math.atan2(dot(wo, z), dot(wo, y)) - phi_o
    s1 = math.sin(alpha)
    c1 = math.sqrt(1 - s1*s1)
    s2, c2 = 2*s1*c1, c1*c1 - s1*s1
    s4, c4 = 2*s2*c2, c2*c2 - s2*s2
    tilted = ((sin_o*c2 - cos_o*s2, abs(cos_o*c2 + sin_o*s2), m0),
              (sin_o*c1 + cos_o*s1, abs(cos_o*c1 - sin_o*s1), v/4),
              (sin_o*c4 + cos_o*s4, abs(cos_o*c4 - sin_o*s4), 4*v))
    terms = [longitudinal(sin_i, cos_i, so, co, var)
             * trimmed_logistic(phi - (2*p*gamma_t - 2*gamma_o + p*PI), s)
             for p, (so, co, var) in enumerate(tilted)]
    terms.append(longitudinal(sin_i, cos_i, sin_o, cos_o, 4*v) / (2*PI))
    return tuple(sum(a*m for a, m in zip(lobe, terms)) for lobe in lobes)


def checks(args, folder, render):
    rng = random.Random(args.seed)
    start = render.calls
    camera = "camera 0 0 2 0 0 0 0 1 0 53.13010235\northographic 2\n"
    # Rays leaving a ribbon within 30 degrees of its axis can meet it again beyond
    # twice its radius. A strand this short ends before they do, so one scatter is exact.
    rows, half = range(14, 18), .27

    def image(label, text, spp):
        scene = folder / f"hair-{label}.br"
        scene.write_text(camera + text + "\n")
        return render.file(scene, N, N, spp, 2, args.seed)

    def column(pixels, x):
        return tuple(sum(pixels[y*N + x][c] for y in rows) / len(rows) for c in range(3))

    def near(label, got, want, tol):
        assert all(abs(a-b) <= tol for a, b in zip(got, want)), (label, args.seed, got, want, tol)

    def strand(tilt):
        t = (0., math.cos(tilt), math.sin(tilt))
        ends = " ".join("%.9g %.9g %.9g .25" % tuple(k*x for x in t) for k in (-half, half))
        return t, f"strand m 8 2 {ends} ribbon"

    def direction(tangent, front=None):
        while True:
            d = unit([rng.gauss(0, 1) for _ in range(3)])
            if abs(dot(d, tangent)) < .85 and (front is None or (d[2] > .87) == front and abs(d[2]) > .87):
                return d

    def material(closure, *values):
        lines = ["mat m 0 0 0"]
        names = []
        for i, value in enumerate(values):
            name = f"v{i}"
            names.append(name)
            if isinstance(value, tuple):
                lines.append(f"node m {name} color " + " ".join("%.9g" % x for x in value))
            else:
                lines.append(f"node m {name} value {value:.9g}")
        lines += [f"node m h closure_{closure} " + " ".join(names), "bind m surface h"]
        return "\n".join(lines) + "\n"

    # A zero-angle Sun has no sampling noise beyond the position inside a pixel.
    for case in range(args.cases):
        tilt = rng.uniform(-.5, .5)
        tangent, geometry = strand(tilt)
        wi = (0., 0., 1.)
        side, up = (1., 0., 0.), (0., -math.sin(tilt), math.cos(tilt))
        power = rng.uniform(1, 4)
        color = tuple(rng.uniform(.2, 1) for _ in range(3))
        for kind in ("reflection", "transmission"):
            offset, u, v = rng.uniform(-.2, .2), rng.uniform(.1, .9), rng.uniform(.2, 1)
            sun = direction(tangent, kind == "reflection")
            text = (material("hair_" + kind, color, offset, u, v) + geometry
                    + "\nsun %.9g %.9g %.9g 0 %.9g %.9g %.9g" % (*sun, *(power,)*3))
            pixels = image(f"{kind}-{case}", text, 256)
            total = 0
            for k in range(512):
                x = -1 + (k+.5)/256
                normal = along(tuple(s*x for s in side), up, math.sqrt(1 - x*x))
                total += legacy(kind, offset, u, v, tangent, normal, wi, sun) / 512
            got = tuple(sum(column(pixels, x)[c] for x in range(12, 20)) / 8 for c in range(3))
            want = tuple(c*power*total for c in color)
            near(f"{kind} sun", got, want, .01 + .02*max(want))
            assert not any(max(pixels[16*N + x]) for x in (4, 27)), "hair lit pixels outside the ribbon"
            # Every sampled direction carries exactly the color.
            pixels = image(f"{kind}-world-{case}", material("hair_" + kind, color, offset, u, v) + geometry
                           + "\nworld 1 1 1", 256)
            for x in range(13, 19):
                near(f"{kind} furnace", column(pixels, x), color, .02)
        sigma = tuple(rng.uniform(0, 2) for _ in range(3))
        params = (rng.uniform(.3, .8), rng.uniform(.3, .8), rng.uniform(0, 1), rng.uniform(1.3, 1.8),
                  rng.uniform(-.1, .1))
        sun = direction(tangent)
        chi = material("hair_chiang", sigma, *params) + geometry
        # Cycles samples the primary lobe with Roughness but weighs it with the Coat
        # roughness, so its estimate only equals the integral below without Coat.
        gentle = (*params[:2], 0., *params[3:])
        smooth = material("hair_chiang", sigma, *gentle) + geometry
        pixels = image(f"chiang-{case}", chi + "\nsun %.9g %.9g %.9g 0 %.9g %.9g %.9g" % (*sun, *(power,)*3), 256)
        for x in range(12, 20):
            want = [0.]*3
            for k in range(32):
                h = -(-1 + (x-12)/4 + (k+.5)/128)
                value = chiang(sigma, *params, tangent, wi, sun, h)
                want = [w + power*f/32 for w, f in zip(want, value)]
            near(f"chiang sun column {x}", column(pixels, x), want, .004 + .03*max(want))
        # Sampling integrates the same function. Without absorption the fibre loses nothing.
        steps = (16, 96, 192)
        want = [0.]*3
        for i in range(steps[0]):
            h = -1 + (i+.5)*2/steps[0]
            for j in range(steps[1]):
                theta = -PI/2 + (j+.5)*PI/steps[1]
                weight = math.cos(theta) * PI/steps[1] * 2*PI/steps[2] / steps[0]
                for k in range(steps[2]):
                    phi = (k+.5)*2*PI/steps[2]
                    wo = along(along(tuple(x*math.sin(theta) for x in tangent), side, math.cos(theta)*math.cos(phi)),
                               up, math.cos(theta)*math.sin(phi))
                    want = [w + f*weight for w, f in zip(want, chiang(sigma, *gentle, tangent, wi, wo, h))]
        pixels = image(f"chiang-world-{case}", smooth + "\nworld 1 1 1", 2048)
        got = tuple(sum(column(pixels, x)[c] for x in range(12, 20)) / 8 for c in range(3))
        near("chiang world", got, want, .015)
        clear = material("hair_chiang", (0., 0., 0.), *params) + geometry + "\nworld 1 1 1"
        pixels = image(f"chiang-furnace-{case}", clear, 2048)
        got = tuple(sum(column(pixels, x)[c] for x in range(12, 20)) / 8 for c in range(3))
        near("chiang furnace", got, (1, 1, 1), .02)
        darker = material("hair_chiang", tuple(2*s + .5 for s in sigma), *params) + geometry + "\nworld 1 1 1"
        deep = image(f"chiang-dark-{case}", darker, 256)
        assert all(sum(column(deep, x)[c] for x in range(12, 20)) / 8 < got[c] for c in range(3)), "absorption brightened hair"

    # Away from curves Cycles follows dPdv of the triangle and ignores Offset.
    color, power = (.75, .5, .25), 2.
    u, v = rng.uniform(.1, .9), rng.uniform(.2, 1)
    sun = direction((0., 1., 0.), True)
    text = (material("hair_reflection", color, .15, u, v) + "tri m -4 -4 0 4 -4 0 -4 4 0\n"
            + "sun %.9g %.9g %.9g 0 %.9g %.9g %.9g" % (*sun, *(power,)*3))
    pixels = image("triangle", text, 16)
    value = legacy("reflection", 0., u, v, (0., 1., 0.), (0., 0., 1.), (0., 0., 1.), sun)
    near("triangle", pixels[15*N + 10], tuple(c*power*value for c in color), 1e-3 + 1e-3*power*value)

    # A tessellated tube has circumferential and diagonal edges. Both halves
    # of each quad must use the longitudinal axis and keep the hair offset.
    tube = strand(0.)[1].removesuffix(" ribbon").replace("m 8 ", "m 32 ")
    text = (material("hair_reflection", color, .15, u, v) + tube
            + "\nsun %.9g %.9g %.9g 0 1 1 1" % sun)
    pixels = image("tube", text, 256)
    for x in (15, 16):
        h = (x + .5 - N/2)/4
        value = legacy("reflection", .15, u, v, (0., 1., 0.), (h, 0., math.sqrt(1-h*h)), (0., 0., 1.), sun)
        near("tube", column(pixels, x), tuple(c*value for c in color), .005 + .025*value)

    # A linked Tangent replaces the strand axis and keeps the offset.
    tangent, geometry = strand(0.)
    axis = unit((0., 1., .5))
    offset, sun = rng.uniform(-.2, .2), direction(axis, True)
    lines = ["mat m 0 0 0", "node m c color .5 .5 .5", f"node m o value {offset:.9g}", f"node m u value {u:.9g}",
             f"node m v value {v:.9g}", "node m t color %.9g %.9g %.9g" % axis,
             "node m h closure_hair_reflection c o u v t", "bind m surface h", geometry,
             "sun %.9g %.9g %.9g 0 1 1 1" % sun]
    pixels = image("tangent", "\n".join(lines), 256)
    total = sum(legacy("reflection", offset, u, v, axis,
                       (-1 + (k+.5)/256, 0., math.sqrt(1 - (-1 + (k+.5)/256)**2)), (0., 0., 1.), sun)
                for k in range(512)) / 512
    got = sum(column(pixels, x)[0] for x in range(12, 20)) / 8
    near("tangent", (got,), (.5*total,), .005 + .02*total)

    # A front-lit Huang strand with only R enabled scales with the R weight.
    # A render with no world isolates the direct evaluation on both devices.
    def highlight(weight):
        bsdf = material("hair_huang", (.2, .3, .5), .35, .8, 1.55, .03, (weight, 0., 0.))
        pixels = image(f"huang-{weight}", bsdf + geometry + "\nsun 0 0 1 0 1 1 1", 16)
        return column(pixels, 16)

    full = highlight(1.)
    assert min(full) > .001, full
    near("Huang reflection", highlight(.25), tuple(x*.25 for x in full), 1e-5)
    near("Huang disabled", highlight(0.), (0., 0., 0.), 1e-6)

    head = camera + "mat m 0 0 0\nnode m c color 1 1 1\nnode m s value .5\n"
    for bad in ("closure_hair_reflection c s s", "closure_hair_transmission c s s s c c",
                "closure_hair_chiang c s s s s", "closure_hair_chiang s s s s s s", "closure_hair_huang c s s s s s"):
        render.reject(head + f"node m h {bad}\nbind m surface h\ntri m 0 0 0 1 0 0 0 1 0\n", 1, 1, 1, 1, args.seed)
    print(f"hair seed {args.seed}: {render.calls-start} public CLI checks passed")


def create(folder, seed):
    import bpy

    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = N
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.seed, scene.cycles.samples = seed, 1024
    scene.cycles.max_bounces = 8
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (.3, .35, .4, 1)
    scene.world = world
    bpy.ops.object.camera_add(location=(0, 0, 4))
    scene.camera = bpy.context.object
    scene.camera.data.type, scene.camera.data.ortho_scale = "ORTHO", 2
    bpy.ops.object.light_add(type="SUN", rotation=(.5, .4, 0))
    sun = bpy.context.object
    sun.data.energy, sun.data.angle = 3, 0
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(-.75, 0, 0), rotation=(0, math.pi/2, 0))
    emitter = bpy.context.object
    emitter.show_instancer_for_render = False
    mat = bpy.data.materials.new("hair")
    mat.use_nodes = True
    emitter.data.materials.append(mat)
    bpy.ops.object.particle_system_add()
    settings = emitter.particle_systems[0].settings
    settings.type, settings.count, settings.hair_length = "HAIR", 40, 1.5
    settings.render_step = 3
    settings.root_radius, settings.tip_radius, settings.radius_scale = 1, .5, .08
    settings.use_close_tip = False
    r.hair_type, r.hair_subdiv = "STRIP", 1
    tree = mat.node_tree
    output = tree.get_output_node("CYCLES")

    def rgb():
        return (*(rng.uniform(.3, .9) for _ in range(3)), 1)

    def legacy_node(component):
        node = tree.nodes.new("ShaderNodeBsdfHair")
        node.component = component
        node.inputs["Color"].default_value = rgb()
        node.inputs["Offset"].default_value = rng.uniform(-.15, .15)
        node.inputs["RoughnessU"].default_value = rng.uniform(.15, .6)
        node.inputs["RoughnessV"].default_value = rng.uniform(.3, 1)
        return node

    def principled(parametrization, model="CHIANG"):
        node = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
        node.model, node.parametrization = model, parametrization
        # Blender hides the sockets of the other parametrizations and models.
        values = {"Color": rgb(), "Melanin": rng.uniform(.2, .8), "Melanin Redness": rng.uniform(0, 1),
                  "Tint": (*(rng.uniform(.7, 1) for _ in range(3)), 1),
                  "Absorption Coefficient": [rng.uniform(.1, 1.5) for _ in range(3)],
                  "Roughness": rng.uniform(.25, .6), "Radial Roughness": rng.uniform(.25, .6),
                  "Coat": rng.uniform(0, .8), "IOR": rng.uniform(1.4, 1.7), "Offset": rng.uniform(0, .1)}
        for name, value in values.items():
            socket = node.inputs.get(name)
            if socket:
                socket.default_value = value
        return node

    def reference(stem, node, render=True):
        tree.links.new(node.outputs[0], output.inputs["Surface"])
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (stem + ".blend")))
        if not render:
            return
        r.filepath = str(folder / (stem + ".exr"))
        bpy.ops.render.render(write_still=True)
        data = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
        (folder / (stem + ".json")).write_text(json.dumps([data[i:i+3] for i in range(0, len(data), 4)]))

    reflection, transmission = legacy_node("Reflection"), legacy_node("Transmission")
    reference("reflection", reflection)
    reference("transmission", transmission)
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = rng.uniform(.3, .7)
    tree.links.new(reflection.outputs[0], mix.inputs[1])
    tree.links.new(transmission.outputs[0], mix.inputs[2])
    reference("mixed", mix)
    reference("color", principled("COLOR"))
    reference("melanin", principled("MELANIN"))
    reference("absorption", principled("ABSORPTION"))
    huang = principled("COLOR", "HUANG")
    huang.inputs["Aspect Ratio"].default_value = 1
    huang.inputs["Color"].default_value = (.11, .22, .35, 1)
    reference("huang", huang)
    linked = principled("COLOR")
    ramp = tree.nodes.new("ShaderNodeRGB")
    tree.links.new(ramp.outputs[0], linked.inputs["Color"])
    ramp.outputs[0].default_value = rgb()
    reference("linked", linked)
    bpy.data.objects.remove(emitter, do_unlink=True)
    curves = bpy.data.hair_curves.new("curves")
    curves.add_curves([3]*12)
    curves.attributes.new("radius", "FLOAT", "POINT")
    for i, p in enumerate(curves.points):
        p.position = ((i%3-1)*.85, (i//3-5.5)*.15, 0)
        p.radius = .055
    curves.materials.append(mat)
    scene.collection.objects.link(bpy.data.objects.new("curves", curves))
    scene.cycles_curves.shape = "RIBBONS"
    reference("curves", reflection)
    melanin = principled("MELANIN")
    tree.links.new(ramp.outputs[0], melanin.inputs["Tint"])
    amount = tree.nodes.new("ShaderNodeValue")
    amount.outputs[0].default_value = .35
    tree.links.new(amount.outputs[0], melanin.inputs["Melanin"])
    reference("curves-chiang", melanin)
    for i, p in enumerate(curves.points):
        p.position.y += .12 if i%3 == 1 else -.04
        p.radius = (.067, .05, .03)[i%3]
    scene.cycles_curves.subdivisions = 3
    reference("bent", reflection)
    emission = tree.nodes.new("ShaderNodeEmission")
    reference("arc", emission)
    scene.cycles_curves.shape = "THICK"
    reference("round", reflection)

    # A white camera background behind unlit hair isolates the projected
    # ellipse. Rotate the tangent out of the film plane and then vary tilt.
    scene.cycles_curves.shape = "RIBBONS"
    scene.cycles.samples = 256
    sun.hide_render = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.cycles_visibility.glossy = world.cycles_visibility.transmission = False
    world.cycles_visibility.diffuse = False
    huang.inputs["Aspect Ratio"].default_value = .35
    tilt = curves.attributes.new("tilt", "FLOAT", "POINT")
    bpy.data.objects["curves"].rotation_euler.y = rng.uniform(.35, .55)
    for i, p in enumerate(curves.points):
        p.position = ((i%3-1)*.85, (i//3-5.5)*.15, 0)
        p.radius = .06
    for name, angle in (("wide", 0.), ("oblique", .75), ("narrow", PI/2)):
        for t in tilt.data:
            t.value = angle
        curves.update_tag()
        reference("ellipse-" + name, huang)
    for key in ("R lobe", "TT lobe", "TRT lobe"):
        huang.inputs[key].default_value = 0
    reference("ellipse-disabled", huang)
    huang.inputs["R lobe"].default_value = 1
    sun.hide_render = False
    sun.rotation_euler = (0, 0, 0)
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    reference("ellipse-highlight", huang)
    sun.hide_render = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    normal_mode = curves.attributes.new("normal_mode", "INT8", "CURVE")
    for entry in normal_mode.data:
        entry.value = 2  # Free
    curves.attributes.new("custom_normal", "FLOAT_VECTOR", "POINT")
    curves.update_tag()
    reference("ellipse-free", huang)


def live(args, folder, render):
    from portal_mirror import export
    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    (folder / "cycles.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise AssertionError(result.stdout[-800:] + result.stderr[-800:])
    exporter = ROOT / "tools/export_blender.py"
    for name in LIVE:
        scene = folder / (name + ".br")
        code, log, warnings = export(args.blender, exporter, scene.with_suffix(".blend"), scene)
        scene.with_suffix(".log").write_text(log)
        if code or warnings:
            raise AssertionError(warnings or log[-1200:])
        lines = scene.read_text().splitlines()
        strands = [line for line in lines if line.startswith("strand ")]
        assert len(strands) == (12 if name.startswith("curves") or name in ("bent", "round", "arc") else 40), name
        assert all(line.endswith(" round" if name == "round" else " ribbon") for line in strands), name
        closures = [line.split()[3] for line in lines if line.startswith("node ") and "closure_hair_" in line]
        expected = {"arc": [], "huang": ["closure_hair_huang"], "bent": ["closure_hair_reflection"], "round": ["closure_hair_reflection"],
                    "curves": ["closure_hair_reflection"], "reflection": ["closure_hair_reflection"], "transmission": ["closure_hair_transmission"],
                    "mixed": ["closure_hair_reflection", "closure_hair_transmission"]}.get(name, ["closure_hair_chiang"])
        assert sorted(closures) == expected, (name, closures)
        ref = json.loads(scene.with_suffix(".json").read_text())
        covered = sum(max(abs(a-b) for a, b in zip(p, ref[0])) > .03 for p in ref) / len(ref)
        assert covered > .25, ("Cycles missed the hair", name, covered)
        pixels = render.file(scene, N, N, 1024, 9, args.seed)
        rmse = math.sqrt(sum((a-b)**2 for p, q in zip(pixels, ref) for a, b in zip(p, q))/(N*N*3))
        rms = math.sqrt(sum(a*a for p in ref for a in p)/(N*N*3))
        print(f"{name} Cycles linear RGB RMSE {rmse:.6f} of RMS {rms:.4f}")
        if name == "arc":
            def flux(image):
                return sum(p[0] - image[0][0] for p in image)
            assert abs(flux(pixels)/flux(ref) - 1) < .005, (flux(pixels), flux(ref))
        assert rmse <= .006 + .015*rms, (name, rmse, rms)


    coverage = []
    for label in ("wide", "oblique", "narrow", "disabled", "highlight", "free"):
        scene = folder / ("ellipse-" + label + ".br")
        code, log, warnings = export(args.blender, exporter, scene.with_suffix(".blend"), scene)
        scene.with_suffix(".log").write_text(log)
        if code or warnings:
            raise AssertionError(warnings or log[-1200:])
        ref = json.loads(scene.with_suffix(".json").read_text())
        pixels = render.file(scene, N, N, 256, 9, args.seed)
        def opacity(image):
            return sum(1 - p[0] for p in image)/len(image)
        got, expected = opacity(pixels), opacity(ref)
        error = math.sqrt(sum((p[0]-q[0])**2 for p, q in zip(pixels, ref))/len(ref))
        print(f"Huang {label} coverage {got:.5f} Cycles {expected:.5f} RMSE {error:.5f}")
        if label == "highlight":
            assert 1-expected > .0001 and abs(got-expected) < .08*(1-expected), (label, got, expected)
            continue
        assert abs(got-expected) < .01 and error < .045, (label, got, expected, error)
        coverage.append(expected)
    assert abs(coverage[3]-coverage[0]) < .01, coverage
    assert coverage[0] > coverage[1] + .05 and coverage[1] > coverage[2] + .1 and coverage[2] > .1, coverage


def main():
    sys.path.insert(0, str(ROOT / "tests"))
    from cycles_parity import Render
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=5309)
    p.add_argument("--cases", type=int, default=3)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp, Render(args.exe) as render:
        folder = Path(tmp)
        try:
            checks(args, folder, render)
            if args.blender != "none":
                live(args, folder, render)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"hair-{args.seed}-")
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed),
                                 "--cases", str(args.cases), "--blender", args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"hair: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
