"""Check emissive surfaces against a closed form and a small Cycles reference.

  python3 tests/emission.py build/br [build/br-metal build/br-cuda]
  python3 tests/emission.py --blender [-v] [--update] [build/br ...]

The first form needs only Python 3 and the given executables. It renders each fixture in tests/emission at
64x64, 1024 spp and seed 37, at depths 1 and 4, with BR_ACCEL and BR_CUDA_ACCEL set to linear and then bvh.
The two traversals must give identical frames. No fixture has a path that reflects light more than once, so
both depths have the same expected value. Depth 1 checks that an emitter hit by the last traced ray still
counts. Each frame is compared with a closed form evaluated from the fixture's records:

    emitter seen by the camera:  E
    diffuse receiver:            E_own + albedo / pi * (sum over emitters of L * P + sum over points of I cos / d^2)

E is the record's emission RGB, i.e. Blender's Color x Strength. P is the cosine-weighted solid angle of an
emitting triangle, from Lambert's polygon formula. Emission is two-sided and never reflects off an Emission
shader, which exports base color 0. Pixels that see only an emitter must equal E within 5e-4. Pixels that see
nothing must be black. On receivers, 8x8 blocks and the whole frame must agree with the model within 5
standard deviations of BSDF sampling plus 0.2%. Each frame's 8x8 block means must also agree with the 1024
spp Cycles CPU means in tests/emission/cycles.json, within 2% relative L2 and 1% total energy.

  camera   Emission shader and a metallic Principled BSDF with emission, black world, no lights: exact
  pure     an Emission shader under a point light, over a diffuse floor: the emitter must not reflect
  bounce   a tilted Emission quad lighting a diffuse floor: indirect emission only
  reflect  a Principled floor with constant emission that also reflects a tilted Emission quad
  mask     Liberty Prime's textured form: Principled Emission Strength = clamped Map Range of the blue
           channel of the Closest-filtered metallic-roughness texture, black world: exact per texel

Success prints nothing. A failure prints the executable, case, measurement and limit, then exits with status 1.

--blender rebuilds the scenes in Blender (set BLENDER to choose the executable), renders 1024 spp Cycles CPU
references into build/emission, exports them with tools/export_blender.py and checks the Cycles frames
against the closed form. Every export must be free of warnings and match the committed fixture, and the
Cycles block means must match cycles.json. It also exports two materials with linked Emission inputs that
the exporter cannot evaluate (a hyperbolic sine strength and an image-alpha-driven Principled strength) and requires a
warning for each and no emission on either. --update rewrites the fixtures and cycles.json instead.
Executables given with --blender are also compared with the full Cycles frames. -v prints the measurements.
"""
from pathlib import Path
import json
import math
import os
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "emission"
CYCLES = FIXTURES / "cycles.json"
BUILD = REPO / "build" / "emission"
W = H = 64
SPP = 1024
SEED = 37
DEPTHS = (1, 4)
BLOCK = 8
DEG = math.pi / 180
CASES = ("camera", "pure", "bounce", "reflect", "mask")
# Blue channel of the mask case's 4x4 metallic-roughness texture, bottom row first: below, inside and above
# the Map Range 0.195..0.957 that Liberty Prime's Weathered steel uses.
MASK = (0, .1, .195, .2, .3, .4, .5, .6, .7, .8, .9, .957, .97, 1, .25, .58)
# Limits: emitter pixels, black pixels, standard deviations and relative bias on receivers, Cycles blocks.
EXACT, BLACK, SIGMAS, BIAS, BLOCKS_L2, ENERGY = 5e-4, 1e-6, 5, .002, .02, .01


def blender_scenes():
    """Runs inside Blender: build each case, save it and render the Cycles reference."""
    import bpy
    import numpy as np

    def material(name, kind, **k):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        if kind == "emission":
            n = nodes.new("ShaderNodeEmission")
            n.inputs["Color"].default_value = k["color"] + (1,)
            n.inputs["Strength"].default_value = k["strength"]
        elif kind == "diffuse":
            n = nodes.new("ShaderNodeBsdfDiffuse")
            n.inputs["Color"].default_value = k["color"] + (1,)
        else:
            n = nodes.new("ShaderNodeBsdfPrincipled")
            n.inputs["Base Color"].default_value = k["color"] + (1,)
            n.inputs["Metallic"].default_value = k["metallic"]
            n.inputs["Roughness"].default_value = k["roughness"]
            # Without the dielectric specular layer Cycles' Principled diffuse is Lambertian like br's.
            n.inputs["Specular IOR Level"].default_value = 0
            n.inputs["Emission Color"].default_value = k["emission"] + (1,)
            n.inputs["Emission Strength"].default_value = k["strength"]
        links.new(n.outputs[0], out.inputs["Surface"])
        return mat

    def plane(mat, size, location, rotation=(0, 0, 0), scale=(1, 1, 1)):
        bpy.ops.mesh.primitive_plane_add(size=size, location=location, rotation=tuple(a * DEG for a in rotation))
        bpy.context.object.scale = scale
        bpy.context.object.data.materials.append(mat)

    def floor():
        plane(material("floor", "diffuse", color=(.8, .8, .8)), 60, (0, 0, 0))

    def panel(name="panel"):
        mat = material(name, "emission", color=(1, .8, .5), strength=4)
        plane(mat, 1, (.9, .3, 1.2), (0, 35, 15), (2, 1.2, 1))

    for name in CASES + ("linked",):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = SPP
        scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
        scene.cycles.max_bounces = scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = 1
        scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 1
        scene.cycles.seed = SEED
        scene.render.resolution_x, scene.render.resolution_y = W, H
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        bpy.ops.object.camera_add(location=(0, 0, 8), rotation=(0, 0, 0))
        scene.camera = bpy.context.object
        if name == "camera":
            plane(material("glow", "emission", color=(1, .5, .25), strength=3), 1.6, (-1, 0, .5))
            plane(material("eye", "principled", color=(.9, .6, .3), metallic=1, roughness=.4,
                           emission=(.2, .6, 1), strength=2.5), 1.6, (1, 0, .5))
        elif name == "pure":
            floor()
            plane(material("glow", "emission", color=(.4, 1, .6), strength=2), 1.2, (-.5, .4, 1), (0, 0, 20))
            bpy.ops.object.light_add(type="POINT", location=(-.5, .4, 2))
            bpy.context.object.data.energy = 200
            bpy.context.object.data.shadow_soft_size = 0
        elif name == "bounce":
            floor()
            panel()
        elif name == "mask":
            mat = material("steel", "principled", color=(.8, .8, .8), metallic=0, roughness=.5,
                           emission=(.09, .8, 1), strength=0)
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            image = bpy.data.images.new("surface", 4, 4, float_buffer=True)
            image.colorspace_settings.name = "Non-Color"
            image.pixels = [v for i, b in enumerate(MASK) for v in (.5, i % 2, b, 1)]
            image.pack()
            tex = nodes.new("ShaderNodeTexImage")
            tex.image, tex.interpolation = image, "Closest"
            split = nodes.new("ShaderNodeSeparateXYZ")
            remap = nodes.new("ShaderNodeMapRange")
            remap.clamp = True
            for key, value in zip(("From Min", "From Max", "To Min", "To Max"), (.195, .957, 0, 7.2)):
                remap.inputs[key].default_value = value
            bsdf = nodes["Principled BSDF"]
            links.new(tex.outputs["Color"], split.inputs[0])
            links.new(split.outputs["X"], bsdf.inputs["Roughness"])
            links.new(split.outputs["Y"], bsdf.inputs["Metallic"])
            links.new(split.outputs["Z"], remap.inputs["Value"])
            links.new(remap.outputs["Result"], bsdf.inputs["Emission Strength"])
            plane(mat, 3.2, (0, 0, 0))
        elif name == "reflect":
            plane(material("floor", "principled", color=(.7, .75, .8), metallic=0, roughness=.5,
                           emission=(.3, .2, .1), strength=1.5), 60, (0, 0, 0))
            panel()
        else:
            # Unsupported inputs: hyperbolic sine and an image-alpha-driven
            # Principled strength. Both should warn and export no emission.
            mat = material("path", "emission", color=(.5, .21, .08), strength=12)
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            source = nodes.new("ShaderNodeMath")
            source.operation = "SINH"
            links.new(source.outputs[0], nodes["Emission"].inputs["Strength"])
            plane(mat, 1, (-1, 0, 0))
            mat = material("direct", "principled", color=(.8, .8, .8), metallic=0, roughness=.5,
                           emission=(.09, .8, 1), strength=0)
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            image = bpy.data.images.new("direct", 4, 4)
            image.colorspace_settings.name = "Non-Color"
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = image
            links.new(tex.outputs["Color"], nodes["Principled BSDF"].inputs["Emission Strength"])
            alpha = mat.copy()
            alpha.name = "alpha"
            nodes, links = alpha.node_tree.nodes, alpha.node_tree.links
            links.new(nodes["Image Texture"].outputs["Alpha"], nodes["Principled BSDF"].inputs["Emission Strength"])
            plane(alpha, 1, (0, 0, 0))
            plane(mat, 1, (1, 0, 0))
            image.pack()
            bpy.ops.wm.save_as_mainfile(filepath=str(BUILD / (name + ".blend")))
            continue
        scene.render.filepath = str(BUILD / (name + ".exr"))
        bpy.ops.wm.save_as_mainfile(filepath=str(BUILD / (name + ".blend")))
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        rgb = np.array(image.pixels[:], dtype="<f4").reshape(H, W, 4)[:, :, :3]
        with (BUILD / (name + ".cycles.pfm")).open("wb") as f:
            f.write(f"PF\n{W} {H}\n-1.0\n".encode())
            rgb.tofile(f)


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(dot(a, a))
    return [a[0] / n, a[1] / n, a[2] / n]


def hit(origin, direction, tris, far=math.inf):
    """Nearest (distance, triangle, u, v) along a ray, two-sided, ignoring hits at or beyond far."""
    best = (far, None, 0, 0)
    for tri in tris:
        a, e1, e2 = tri["a"], tri["e1"], tri["e2"]
        p = cross(direction, e2)
        det = dot(e1, p)
        if abs(det) < 1e-12:
            continue
        s = sub(origin, a)
        u = dot(s, p) / det
        if u < 0 or u > 1:
            continue
        q = cross(s, e1)
        v = dot(direction, q) / det
        if v < 0 or u + v > 1:
            continue
        t = dot(e2, q) / det
        if 1e-6 < t < best[0]:
            best = (t, tri, u, v)
    return best


def projected_solid_angle(p, n, verts):
    """Cosine-weighted solid angle of a polygon seen from p with normal n (Lambert's formula)."""
    heights = [dot(sub(v, p), n) for v in verts]
    if max(heights) <= 1e-9:
        return 0.  # behind or in the receiver's plane
    if min(heights) <= 0:
        raise ValueError("emitter crosses the receiver's horizon; the closed form needs it fully above")
    rs = [unit(sub(v, p)) for v in verts]
    total = 0.
    for i, r in enumerate(rs):
        q = rs[(i + 1) % len(rs)]
        c = cross(r, q)
        length = math.sqrt(dot(c, c))
        if length:
            total += math.atan2(length, dot(r, q)) * dot(n, c) / length
    return abs(total) / 2


def map_range(b, from_min, from_max, to_min, to_max, clamp):
    value = to_min + (b - from_min) / (from_max - from_min) * (to_max - to_min)
    return min(max(value, min(to_min, to_max)), max(to_min, to_max)) if clamp else value


def sample(texture, mapping, u, v):
    """RGB of a texture at barycentric (u, v), as src/cpu/texture.rs samples it."""
    width, height, pixels = texture
    filter, uv = mapping
    closest, extend = filter.startswith("closest"), filter.endswith("_extend")

    def coord(k, size):
        x = uv[k] + (uv[k + 2] - uv[k]) * u + (uv[k + 4] - uv[k]) * v
        x = (min(max(x, 0.), 1.) if extend else x - math.floor(x)) * size - (0 if closest else .5)
        return min(max(x, 0.), size - 1.) if extend else x

    x, y = coord(0, width), coord(1, height)
    i, j = math.floor(x), math.floor(y)

    def pixel(a, b):
        return pixels[(b % height) * width + a % width]

    if closest:
        return pixel(i, j)
    fx, fy = x - i, y - j
    return tuple((pixel(i, j)[c] * (1 - fx) + pixel(i + 1, j)[c] * fx) * (1 - fy)
                 + (pixel(i, j + 1)[c] * (1 - fx) + pixel(i + 1, j + 1)[c] * fx) * fy for c in range(3))


def parse(path):
    import struct

    mats, tris, points, camera, world, textures = {}, [], [], None, (0, 0, 0), {}
    lines = iter(path.read_text().splitlines())
    for line in lines:
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] == "tex":
            width, height = int(words[2]), int(words[3])
            if words[4] != "linear":
                raise ValueError("%s: the closed form reads only linear textures" % path)
            pixels = []
            for _ in range(height):
                row = bytes.fromhex(next(lines).split()[1])
                values = struct.unpack(">%df" % (3 * width), row)
                pixels += [values[3 * i:3 * i + 3] for i in range(width)]
            textures[words[1]] = (width, height, pixels)
            continue
        if words[0] == "camera":
            camera = list(map(float, words[1:]))
        elif words[0] == "world":
            world = tuple(map(float, words[1:4]))
        elif words[0] == "mat":
            rest, emission, principled = words[5:], (0., 0., 0.), None
            while rest:
                if rest[0] == "principled":
                    principled, rest = tuple(map(float, rest[1:3])), rest[3:]
                elif rest[0] == "multiscatter" and principled:
                    rest = rest[1:]  # GGX energy compensation; no effect on the closed form's receivers
                elif rest[0] == "emission" and rest[4:5] == ["blue"]:
                    emission = tuple(map(float, rest[1:4])) + (tuple(map(float, rest[5:10])),)
                    rest = rest[10:]
                elif rest[0] == "emission":
                    emission, rest = tuple(map(float, rest[1:4])), rest[4:]
                else:
                    raise ValueError("%s: unexpected material field %s" % (path, rest[0]))
            if len(emission) == 4 and not principled:
                raise ValueError("%s: textured emission without a principled material" % path)
            mats[words[1]] = {"albedo": tuple(map(float, words[2:5])), "emission": emission,
                              "principled": principled}
        elif words[0] == "tri":
            a, b, c = (list(map(float, words[i:i + 3])) for i in (2, 5, 8))
            extra = words[11:]
            if set(extra) & {"n", "uv", "screen", "normal", "object_normal", "bump"}:
                raise ValueError("%s: the closed form reads only flat triangles with an optional mr" % path)
            mr = None
            if extra[:1] == ["mr"]:
                mr = (textures[extra[1]], (extra[2], tuple(map(float, extra[3:9]))))
            elif extra:
                raise ValueError("%s: unexpected triangle fields %s" % (path, extra))
            tris.append({"mat": mats[words[1]], "name": words[1], "a": a, "e1": sub(b, a), "e2": sub(c, a),
                         "verts": (a, b, c), "normal": unit(cross(sub(b, a), sub(c, a))), "mr": mr})
        elif words[0] == "point":
            values = list(map(float, words[1:7]))
            points.append((values[:3], values[3:]))
        elif words in (["surface_bounces", "1", "1", "12"], ["filter_glossy", "1"]):
            continue
        elif words[0] != "object":
            raise ValueError("%s: unexpected record %s" % (path, words[0]))
    if any(world):
        raise ValueError("%s: the closed form needs a black world" % path)
    return mats, tris, points, camera


def emitted(tri, u, v):
    """Emitted RGB of a triangle at barycentric (u, v)."""
    e = tri["mat"]["emission"]
    if len(e) == 3:
        return list(e)
    if tri["mr"] is None:
        return [0., 0., 0.]
    strength = map_range(sample(*tri["mr"], u, v)[2], *e[3])
    return [x * strength for x in e[:3]]


def model(path):
    """Closed-form frame for a fixture. Per pixel: kind ("miss", "exact" or "lit"), box-filtered RGB mean over
    a 4x4 grid and the per-sample variance of a cosine-sampled path, plus the min and max scalar radiance over
    the pixel's corners and quarter points to find pixels that are fully inside one surface or shadow."""
    mats, tris, points, camera = parse(path)
    emitters = [t for t in tris if any(t["mat"]["emission"][:3])]
    if any(len(t["mat"]["emission"]) == 4 for t in emitters if t["mat"]["albedo"] != (0, 0, 0)) and points:
        raise ValueError("%s: no closed form for lit textured emitters" % path)
    eye, fwd = camera[:3], unit(sub(camera[3:6], camera[:3]))
    right = unit(cross(fwd, camera[6:9]))
    up = cross(right, fwd)
    tan_half = math.tan(camera[9] * DEG / 2)

    def radiance(px, py):
        """(key, RGB, variance RGB per path) at a film position in pixels."""
        sx, sy = tan_half * (2 * px / W - 1), tan_half * (2 * py / H - 1)
        ray = unit([fwd[i] + sx * right[i] + sy * up[i] for i in range(3)])
        t, tri, u, v = hit(eye, ray, tris)
        if tri is None:
            return None, (0., 0., 0.), (0., 0., 0.)
        m = tri["mat"]
        rgb, var = emitted(tri, u, v), [0., 0., 0.]
        key = (tri["name"], tuple(round(x, 9) for x in rgb))
        if not any(m["albedo"]):
            return key + (False,), tuple(rgb), tuple(var)
        p = [eye[i] + t * ray[i] for i in range(3)]
        n = tri["normal"] if dot(tri["normal"], ray) < 0 else [-x for x in tri["normal"]]
        mean, square, lit = [0.] * 3, [0.] * 3, False
        for e in emitters:
            if e is tri:
                continue
            f = projected_solid_angle(p, n, e["verts"]) / math.pi  # probability of a cosine sample hitting
            if f and len(e["mat"]["emission"]) == 4:
                raise ValueError("%s: no closed form for light from textured emitters" % path)
            for c in range(3):
                mean[c] += f * e["mat"]["emission"][c]
                square[c] += f * e["mat"]["emission"][c] ** 2
            lit = lit or f > 0
        for c in range(3):
            rgb[c] += m["albedo"][c] * mean[c]
            var[c] = m["albedo"][c] ** 2 * (square[c] - mean[c] ** 2)
        for pos, intensity in points:
            w = sub(pos, p)
            d = math.sqrt(dot(w, w))
            wi = [x / d for x in w]
            if hit(p, wi, tris, d)[1] is not None or dot(n, wi) <= 0:
                continue
            lit = True
            for c in range(3):
                rgb[c] += m["albedo"][c] / math.pi * intensity[c] * dot(n, wi) / (d * d)
        if lit and m["principled"] and m["principled"][0] > 0:
            raise ValueError("%s: no closed form for lit metallic receivers" % path)
        return key + (lit,), tuple(rgb), tuple(var)

    lattice = [[radiance(i / 4, j / 4) for i in range(4 * W + 1)] for j in range(4 * H + 1)]
    frame = []
    for y in range(H):  # PFM rows run bottom to top, as does the film's Y.
        for x in range(W):
            mean, var, means = [0.] * 3, [0.] * 3, []
            for j in range(4):
                for i in range(4):
                    _, rgb, v = radiance(x + (i + .5) / 4, y + (j + .5) / 4)
                    means.append(rgb)
                    for c in range(3):
                        mean[c] += rgb[c] / 16
                        var[c] += v[c] / 16
            for c in range(3):  # pixel jitter adds the spread of radiance within the pixel
                var[c] += sum((r[c] - mean[c]) ** 2 for r in means) / 16
            corners = [lattice[4 * y + j][4 * x + i] for j in range(5) for i in range(5)]
            keys = {k for k, _, _ in corners}
            scalar = [sum(rgb) for _, rgb, _ in corners]
            if keys == {None}:
                kind = "miss"
            elif len(keys) == 1 and not next(iter(keys))[2]:
                kind = "exact"
            elif len(keys) == 1 and max(scalar) - min(scalar) < .2 * min(scalar):
                kind = "lit"
            else:
                kind = "edge"
            frame.append((kind, mean, var))
    return frame


def blocks(rgb):
    """8x8 block means of an RGB frame, row-major from the bottom row."""
    out = []
    for by in range(0, H, BLOCK):
        for bx in range(0, W, BLOCK):
            s = [0., 0., 0.]
            for y in range(by, by + BLOCK):
                for x in range(bx, bx + BLOCK):
                    for c in range(3):
                        s[c] += rgb[3 * (y * W + x) + c]
            out.append([v / BLOCK ** 2 for v in s])
    return out


def measure(rgb, frame, spp):
    """Closed-form errors of a frame, as (measurements, problems)."""
    m, found = {}, []
    exact = [(i, c) for i, p in enumerate(frame) if p[0] == "exact" for c in range(3) if p[1][c]]
    m["exact pixels"] = len({i for i, _ in exact})
    m["max exact rel"] = max((abs(rgb[3 * i + c] / frame[i][1][c] - 1) for i, c in exact), default=0)
    miss = [i for i, p in enumerate(frame) if p[0] == "miss"]
    m["max black"] = max((abs(rgb[3 * i + c]) for i in miss for c in range(3)), default=0)
    if m["max exact rel"] > EXACT:
        found.append("emitter pixels differ from the exported emission by %.6f, limit %g"
                     % (m["max exact rel"], EXACT))
    if m["max black"] > BLACK:
        found.append("pixels that see nothing reach %.6g, limit %g" % (m["max black"], BLACK))
    lit = [i for i, p in enumerate(frame) if p[0] == "lit"]
    m["lit pixels"] = len(lit)
    worst, groups = 0., {}
    for i in lit:
        groups.setdefault(((i // W) // BLOCK, (i % W) // BLOCK), []).append(i)
    groups["frame"] = lit
    for key, members in groups.items():
        if len(members) < BLOCK * BLOCK // 4 and key != "frame":
            continue
        for c in range(3):
            want = sum(frame[i][1][c] for i in members)
            if not want:
                continue
            sigma = math.sqrt(sum(frame[i][2][c] for i in members) / spp)
            got = sum(rgb[3 * i + c] for i in members)
            score = abs(got - want) / (SIGMAS * sigma + BIAS * want)
            if key == "frame":
                m["frame bias %s" % "rgb"[c]] = got / want - 1
            if score > worst:
                worst, m["worst block"] = score, "%s %s: %.5f vs %.5f" % (key, "rgb"[c], got / len(members),
                                                                          want / len(members))
    m["worst score"] = worst
    if lit and len(lit) < 200:
        found.append("only %d lit receiver pixels, expected at least 200" % len(lit))
    if worst > 1:
        found.append("receiver radiance outside %g sigma + %g: %s" % (SIGMAS, BIAS, m["worst block"]))
    return m, found


def compare_blocks(rgb, reference):
    """Relative L2 and energy ratio of 8x8 block means against Cycles block means."""
    got = blocks(rgb)
    num = sum((a - b) ** 2 for g, r in zip(got, reference) for a, b in zip(g, r))
    den = sum(b * b for r in reference for b in r)
    ratio = sum(map(sum, got)) / sum(map(sum, reference))
    return math.sqrt(num / den), ratio


def read(path):
    import array

    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", "%s is not an RGB PFM" % path
        assert list(map(int, f.readline().split())) == [W, H], "%s is not %dx%d" % (path, W, H)
        assert float(f.readline()) == -1, "%s is not little-endian" % path
        rgb = array.array("f", f.read())
    assert len(rgb) == W * H * 3, "%s is truncated" % path
    return rgb


def render(exe, scene, out, depth):
    frames = []
    for mode in ("linear", "bvh"):
        path = out.with_name("%s.d%d.%s.pfm" % (out.name, depth, mode))
        result = subprocess.run([exe, scene, path, str(W), str(H), str(SPP), str(depth), str(SEED)],
                                capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode))
        if result.returncode:
            raise RuntimeError("%s exited with %d: %s" % (exe, result.returncode, result.stderr.strip()[-800:]))
        frames.append(read(path))
    if frames[0] != frames[1]:
        raise RuntimeError("depth %d: linear and BVH traversal produced different frames" % depth)
    return frames[0]


def export(name):
    blender = os.environ.get("BLENDER", "blender")
    out = BUILD / (name + ".br")
    result = subprocess.run([blender, "-b", BUILD / (name + ".blend"), "--python-exit-code", "1", "-P",
                             REPO / "tools" / "export_blender.py", "--", out], capture_output=True, text=True,
                            stdin=subprocess.DEVNULL)
    warnings = [line for line in result.stderr.splitlines() if "export_blender: warning" in line]
    if result.returncode:
        return out, warnings, ["export failed: " + (result.stderr + result.stdout).strip()[-800:]]
    return out, warnings, []


def check_linked():
    """Linked emission inputs the exporter cannot evaluate must warn and export no emission."""
    out, warnings, found = export("linked")
    if found:
        return found
    for name in ("path", "alpha"):
        if not any(name in w and "emission" in w.lower() for w in warnings):
            found.append("no emission warning for material %s (warnings: %s)" % (name, warnings or "none"))
    records = out.read_text().splitlines()
    if not any(line.startswith("bind ") and "_direct emission_strength " in line for line in records):
        found.append("missing image-driven Principled Emission Strength")
    for line in records:
        if line.startswith("mat ") and "_direct " not in line and " emission " in line + " ":
            found.append("unsupported emission was exported: " + line)
    return found


def main(argv):
    verbose = "-v" in argv
    use_blender = "--blender" in argv
    update = "--update" in argv
    unknown = [a for a in argv if a.startswith("-") and a not in ("-v", "--blender", "--update")]
    exes = [a for a in argv if not a.startswith("-")]
    if unknown or not exes and not use_blender or update and not use_blender:
        sys.exit(__doc__)
    for exe in exes:
        if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
            sys.exit("emission: %s is not an executable; build it first, for example make %s" % (exe, exe))
    failures = []

    def report(label, m, found):
        if verbose:
            print(label, " ".join("%s %s" % (k, "%.5g" % v if isinstance(v, float) else v)
                                  for k, v in m.items()), flush=True)
        failures.extend("%s: %s" % (label, p) for p in found)

    BUILD.mkdir(parents=True, exist_ok=True)
    reference = json.loads(CYCLES.read_text()) if CYCLES.exists() else {}
    if use_blender:
        blender = os.environ.get("BLENDER", "blender")
        result = subprocess.run([blender, "-b", "-t", "4", "--python-exit-code", "1", "-P", __file__],
                                capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if result.returncode:
            sys.exit("emission: Blender reference renders failed:\n" + (result.stderr + result.stdout)[-2000:])
        FIXTURES.mkdir(exist_ok=True)
        fresh = {"spp": SPP, "seed": SEED, "block": BLOCK, "note": "Cycles CPU 8x8 block means, bottom row first"}
        for name in CASES:
            exported, warnings, found = export(name)
            found += ["unexpected " + w for w in warnings]
            fixture = FIXTURES / (name + ".br")
            if not found and update:
                fixture.write_text(exported.read_text())
            elif not found and (not fixture.exists() or fixture.read_text() != exported.read_text()):
                found.append("export differs from %s; review and rerun with --update"
                             % fixture.relative_to(REPO))
            cycles = read(BUILD / (name + ".cycles.pfm"))
            fresh[name] = [[float("%.6g" % v) for v in b] for b in blocks(cycles)]
            m, problems = measure(cycles, model(exported), SPP) if not found else ({}, [])
            if not update and name in reference:
                l2, ratio = compare_blocks(cycles, reference[name])
                m["cycles.json L2"] = l2
                if l2 > BLOCKS_L2 / 2:
                    problems.append("Cycles blocks moved from cycles.json by relative L2 %.5f" % l2)
            report("cycles " + name, m, found + problems)
        report("linked", {}, check_linked())
        if update and not failures:
            CYCLES.write_text(json.dumps(fresh, indent=None, separators=(",", ":")) + "\n")
            reference = fresh
    for name in CASES if exes else ():
        scene = FIXTURES / (name + ".br")
        try:
            frame = model(scene)
        except (OSError, ValueError, KeyError, IndexError) as e:
            failures.append("%s: cannot evaluate the closed form: %s" % (name, e))
            continue
        for exe in exes:
            for depth in DEPTHS:
                label = "%s %s depth %d" % (exe, name, depth)
                try:
                    rgb = render(exe, scene, BUILD / ("%s.%s" % (name, Path(exe).name)), depth)
                except (RuntimeError, AssertionError) as e:
                    failures.append("%s: %s" % (label, e))
                    continue
                m, found = measure(rgb, frame, SPP)
                if name not in reference:
                    found.append("no Cycles blocks in %s; run --blender --update" % CYCLES.relative_to(REPO))
                else:
                    l2, ratio = compare_blocks(rgb, reference[name])
                    m["cycles L2"], m["cycles energy"] = l2, ratio
                    if l2 > BLOCKS_L2 or abs(ratio - 1) > ENERGY:
                        found.append("Cycles block relative L2 %.5f, energy ratio %.5f (limits %g, %g)"
                                     % (l2, ratio, BLOCKS_L2, ENERGY))
                if use_blender:
                    cycles = read(BUILD / (name + ".cycles.pfm"))
                    m["cycles frame energy"] = sum(rgb) / sum(cycles)
                    if abs(m["cycles frame energy"] - 1) > ENERGY:
                        found.append("Cycles frame energy ratio %.5f, limit %g"
                                     % (m["cycles frame energy"], ENERGY))
                report(label, m, found)
    if failures:
        print("\n".join("emission: FAIL " + f for f in failures), file=sys.stderr)
        print("emission: frames are in %s; rerun with -v for all measurements" % BUILD.relative_to(REPO),
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        blender_scenes()
    else:
        main(sys.argv[1:])
