"""Check emissive meshes as lights against a closed form and small Cycles references.

  python3 tests/mesh_lights.py [-v] build/br [build/br-metal build/br-cuda]
  python3 tests/mesh_lights.py --compare [-v] [--seeds N] [--spp N] BASE_EXE CANDIDATE_EXE
  python3 tests/mesh_lights.py --blender [-v] [--update]

The first form needs only Python 3 and the given executables, so ./br run --fixture mesh_lights runs it on
any backend. It renders each fixture in tests/mesh_lights at 64x64, 1024 spp and seed 37, with BR_ACCEL and
BR_CUDA_ACCEL set to linear and then bvh, which must give identical frames. Success prints nothing. A failure
prints the executable, case, measurement and limit, then exits with status 1.

  small   a 0.1 x 0.1 quad of radiance (400, 320, 200) at height 1 whose winding faces away from the floor,
          and a dim 0.6 x 0.4 panel facing it. Checks two-sided emission, unequal emitters and a small
          bright emitter. Depths 1 and 4.
  shadow  a 0.4 x 0.4 emitter at height 2 over a black blocker at height 1. Checks occlusion: an exact
          penumbra and a black umbra. Depths 1 and 4.
  corner  a small emitter between the floor and a leaning diffuse wall. Checks the depth limit on light
          that bounces: depths 1, 2 and 4 against Cycles at Max Bounces 0, 1 and 3.

The first form also runs tests/mesh_light_endpoint.py on the same executables: a black cover 2e-5 of the
shadow ray length in front of an emitter must hide it, and an emitter split into triangles must not shadow
itself.

small and shadow have only paths that reflect once, so depths 1 and 4 have the same expected value. For them
every frame is compared with a closed form from the fixture's records. On the floor this is albedo / pi times
the sum over emitters of radiance times the cosine-weighted solid angle of the emitter's visible part, which
is found by clipping each axis-aligned emitter rectangle against the blocker's shadow (Lambert's polygon
formula). Pixels that see only an emitter must equal its radiance within 5e-4, and pixels that see only the
blocker or the umbra must be black. On lit floor pixels, 8x8 blocks and the whole frame must agree with the
closed form within 5 standard deviations of BSDF sampling plus 0.2%. Light counted twice (by a light sample
and again by the BSDF ray that hits the emitter) or lost (one-sided light sampling of the small quad) fails
this. On small, the lit pixels' total must also be within 1% of the closed form, and their relative L2 error
at most 0.5 times the error expected from independent BSDF samples, so a renderer that finds emitters only
with BSDF rays fails (d878460 measures 0.90). Every frame's 8x8 block means must agree with 4096 spp Cycles
CPU means in tests/mesh_lights/cycles.json within 2% relative L2 and 1% total energy.

--compare measures noise at matched wall time on small and shadow at depth 4. It times both executables at 1
spp and at --spp (default 1024), gives the candidate the sample count that takes the baseline's time at --spp,
then renders --seeds (default 8) seeds with the baseline, the candidate at that count and the candidate at
--spp, alternating the order. It prints spp, the 1 spp wall time, median wall time, the RMS over seeds of the
relative L2 error of the lit pixels against the closed form, and mean squared error times median wall time
relative to the baseline (below 1 is better). The closed form is each pixel's mean over 4x4 points, which
puts a floor of about 6e-4 (small) and 1e-4 (shadow) under the error, measured on 4096 spp Cycles frames.
Wall time covers the whole process, including startup and the PFM write.

--blender rebuilds each fixture in Blender from its records (set BLENDER to choose the executable), renders
4096 spp Cycles CPU frames into build/mesh_lights, and checks small and shadow against the closed form. Its
block means must match cycles.json within 1% relative L2; --update rewrites cycles.json instead.
-v prints the measurements.
"""
from pathlib import Path
import array
import json
import math
import os
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "mesh_lights"
CYCLES = FIXTURES / "cycles.json"
BUILD = REPO / "build" / "mesh_lights"
W = H = 64
SPP = 1024
CYCLES_SPP = 4096
SEED = 37
BLOCK = 8
DEG = math.pi / 180
# Case: (br depth, Cycles Max Bounces) pairs. small and shadow have no paths that reflect twice.
CASES = {"small": ((1, 0), (4, 0)), "shadow": ((1, 0), (4, 0)), "corner": ((1, 0), (2, 1), (4, 3))}
CLOSED = ("small", "shadow")
# Limits: emitter pixels, black pixels, standard deviations and relative bias on lit floor pixels, the noise
# on small relative to BSDF sampling alone, Cycles block relative L2 and energy, Cycles against cycles.json.
EXACT, BLACK, SIGMAS, BIAS, NOISE, BLOCKS_L2, ENERGY, REFRESH = 5e-4, 1e-6, 5, .002, .5, .02, .01, .01


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(dot(a, a))
    return [a[0] / n, a[1] / n, a[2] / n]


def parse(path):
    """(materials, triangles, camera) of a fixture: name -> (albedo, emission) and dicts per triangle."""
    mats, tris, camera = {}, [], None
    for line in path.read_text().splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] == "camera":
            camera = list(map(float, words[1:]))
        elif words[0] == "world":
            if any(map(float, words[1:4])):
                raise ValueError("%s: the closed form needs a black world" % path)
        elif words[0] == "mat":
            if len(words) not in (5, 9) or len(words) == 9 and words[5] != "emission":
                raise ValueError("%s: only diffuse materials with optional constant emission: %s" % (path, line))
            mats[words[1]] = (tuple(map(float, words[2:5])), tuple(map(float, words[6:9])) or (0., 0., 0.))
        elif words[0] == "tri" and len(words) == 11:
            a, b, c = (list(map(float, words[i:i + 3])) for i in (2, 5, 8))
            tris.append({"name": words[1], "albedo": mats[words[1]][0], "emission": mats[words[1]][1],
                         "a": a, "e1": sub(b, a), "e2": sub(c, a), "verts": (a, b, c)})
        else:
            raise ValueError("%s: unexpected record %s" % (path, line))
    return mats, tris, camera


def hit(origin, direction, tris):
    """Nearest (distance, triangle) along a ray, two-sided."""
    best = (math.inf, None)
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
            best = (t, tri)
    return best


def rectangles(path, tris, names):
    """Horizontal axis-aligned rectangles (x0, x1, y0, y1, z) of each named material, checked exactly."""
    out = {}
    for name in names:
        group = [t for t in tris if t["name"] == name]
        pts = [v for t in group for v in t["verts"]]
        xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], {p[2] for p in pts}
        area = sum(math.sqrt(dot(c, c)) / 2 for c in (cross(t["e1"], t["e2"]) for t in group))
        r = (min(xs), max(xs), min(ys), max(ys), zs.pop() if len(zs) == 1 else None)
        if r[4] is None or abs(area - (r[1] - r[0]) * (r[3] - r[2])) > 1e-9:
            raise ValueError("%s: %s is not one horizontal axis-aligned rectangle" % (path, name))
        out[name] = r
    return out


def minus(r, s):
    """Rectangle r without rectangle s, as at most four rectangles."""
    x0, x1, y0, y1, z = r
    a0, a1, b0, b1 = max(s[0], x0), min(s[1], x1), max(s[2], y0), min(s[3], y1)
    if a0 >= a1 or b0 >= b1:
        return [r]
    pieces = [(x0, a0, y0, y1, z), (a1, x1, y0, y1, z), (a0, a1, y0, b0, z), (a0, a1, b1, y1, z)]
    return [q for q in pieces if q[1] > q[0] and q[3] > q[2]]


def projected_solid_angle(p, n, r):
    """Cosine-weighted solid angle of a rectangle seen from p with normal n (Lambert's formula)."""
    x0, x1, y0, y1, z = r
    verts = ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))
    if min(dot(sub(v, p), n) for v in verts) <= 0:
        raise ValueError("an emitter crosses a receiver's horizon; the closed form needs it fully above")
    rs = [unit(sub(v, p)) for v in verts]
    total = 0.
    for i, a in enumerate(rs):
        c = cross(a, rs[(i + 1) % 4])
        length = math.sqrt(dot(c, c))
        total += math.atan2(length, dot(a, rs[(i + 1) % 4])) * dot(n, c) / length
    return abs(total) / 2


def model(path):
    """Closed-form frame: per pixel (kind, mean RGB, per-path variance RGB of cosine sampling). kind is exact
    (only an emitter or the blocker), dark (only umbra), lit (smooth floor radiance) or edge (skipped)."""
    mats, tris, camera = parse(path)
    emitters = [k for k, m in mats.items() if any(m[1])]
    blockers = [k for k, m in mats.items() if not any(m[0]) and not any(m[1])]
    rects = rectangles(path, tris, emitters + blockers)
    for t in tris:
        if t["name"] not in rects and {v[2] for v in t["verts"]} != {0.}:
            raise ValueError("%s: the closed form needs every receiver in the plane z = 0" % path)
    eye, fwd = camera[:3], unit(sub(camera[3:6], camera[:3]))
    right = unit(cross(fwd, camera[6:9]))
    up = cross(right, fwd)
    tan_half = math.tan(camera[9] * DEG / 2)

    def radiance(px, py):
        sx, sy = tan_half * (2 * px / W - 1), tan_half * (2 * py / H - 1)
        ray = unit([fwd[i] + sx * right[i] + sy * up[i] for i in range(3)])
        t, tri = hit(eye, ray, tris)
        if tri is None:
            return ("miss",), (0., 0., 0.), (0., 0., 0.)
        if tri["name"] in rects:
            return (tri["name"],), tri["emission"], (0., 0., 0.)
        p, n = [eye[i] + t * ray[i] for i in range(3)], [0., 0., 1.]
        mean, square, seen = [0.] * 3, [0.] * 3, []
        for e in emitters:
            visible, full = [rects[e]], projected_solid_angle(p, n, rects[e])
            for b in blockers:
                x0, x1, y0, y1, zb = rects[b]
                if 0 < zb < rects[e][4]:
                    k = rects[e][4] / zb  # the blocker's shadow on the emitter's plane, seen from p
                    shadow = (p[0] + (x0 - p[0]) * k, p[0] + (x1 - p[0]) * k, p[1] + (y0 - p[1]) * k,
                              p[1] + (y1 - p[1]) * k)
                    visible = [q for r in visible for q in minus(r, shadow)]
            f = sum(projected_solid_angle(p, n, r) for r in visible) / math.pi
            seen.append("full" if abs(f * math.pi - full) < 1e-12 else "none" if not f else "part")
            for c in range(3):
                mean[c] += f * mats[e][1][c]
                square[c] += f * mats[e][1][c] ** 2
        a = tri["albedo"]
        return ((tri["name"],) + tuple(seen), tuple(a[c] * mean[c] for c in range(3)),
                tuple(a[c] ** 2 * (square[c] - mean[c] ** 2) for c in range(3)))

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
            key = next(iter(keys))
            if len(keys) > 1:
                kind = "edge"
            elif key[0] in ("miss",) or key[0] in blockers or key[1:] and set(key[1:]) == {"none"}:
                kind = "dark"
            elif len(key) == 1:
                kind = "exact"
            elif max(scalar) - min(scalar) < .2 * min(scalar):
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


def error(rgb, frame):
    """Relative L2 error of the lit pixels against the closed form."""
    lit = [i for i, p in enumerate(frame) if p[0] == "lit"]
    num = sum((rgb[3 * i + c] - frame[i][1][c]) ** 2 for i in lit for c in range(3))
    return math.sqrt(num / sum(frame[i][1][c] ** 2 for i in lit for c in range(3)))


def measure(rgb, frame, spp, noise):
    """Closed-form errors of a frame, as (measurements, problems)."""
    m, found = {}, []
    exact = [(i, c) for i, p in enumerate(frame) if p[0] == "exact" for c in range(3) if p[1][c]]
    m["exact pixels"] = len({i for i, _ in exact})
    m["max exact rel"] = max((abs(rgb[3 * i + c] / frame[i][1][c] - 1) for i, c in exact), default=0)
    dark = [i for i, p in enumerate(frame) if p[0] == "dark" or p[0] == "exact" and not any(p[1])]
    m["black pixels"] = len(dark)
    m["max black"] = max((abs(rgb[3 * i + c]) for i in dark for c in range(3)), default=0)
    if m["max exact rel"] > EXACT:
        found.append("emitter pixels differ from the emission by %.6f, limit %g" % (m["max exact rel"], EXACT))
    if m["max black"] > BLACK:
        found.append("blocker and umbra pixels reach %.6g, limit %g" % (m["max black"], BLACK))
    lit = [i for i, p in enumerate(frame) if p[0] == "lit"]
    m["lit pixels"] = len(lit)
    worst, groups = 0., {"frame": lit}
    for i in lit:
        groups.setdefault(((i // W) // BLOCK, (i % W) // BLOCK), []).append(i)
    for key, members in groups.items():
        if len(members) < BLOCK * BLOCK // 4 and key != "frame":
            continue
        for c in range(3):
            want = sum(frame[i][1][c] for i in members)
            sigma = math.sqrt(sum(frame[i][2][c] for i in members) / spp)
            got = sum(rgb[3 * i + c] for i in members)
            score = abs(got - want) / (SIGMAS * sigma + BIAS * want)
            if key == "frame":
                m["frame bias %s" % "rgb"[c]] = got / want - 1
            if score > worst:
                worst, m["worst block"] = score, "%s %s: %.5f vs %.5f" % (
                    key, "rgb"[c], got / len(members), want / len(members))
    m["worst score"] = worst
    if len(lit) < 500:
        found.append("only %d lit floor pixels, expected at least 500" % len(lit))
    if worst > 1:
        found.append("floor radiance outside %g sigma + %g: %s" % (SIGMAS, BIAS, m["worst block"]))
    bias = max((m["frame bias %s" % c] for c in "rgb"), key=abs, default=0)
    if noise and abs(bias) > ENERGY:
        found.append("lit floor energy is off by %+.4f, limit %g" % (bias, ENERGY))
    m["lit rel L2"] = error(rgb, frame)
    bsdf = math.sqrt(sum(frame[i][2][c] for i in lit for c in range(3)) / spp
                     / sum(frame[i][1][c] ** 2 for i in lit for c in range(3)))
    m["noise vs BSDF only"] = m["lit rel L2"] / bsdf
    if noise and m["noise vs BSDF only"] > NOISE:
        found.append("lit relative L2 %.4f is %.2f times the %.4f expected from BSDF sampling alone, limit %g; "
                     "emitters are not sampled as lights" % (m["lit rel L2"], m["noise vs BSDF only"], bsdf, NOISE))
    return m, found


def compare_blocks(rgb, reference):
    """Relative L2 and energy ratio of 8x8 block means against reference block means."""
    got = blocks(rgb)
    num = sum((a - b) ** 2 for g, r in zip(got, reference) for a, b in zip(g, r))
    den = sum(b * b for r in reference for b in r)
    return math.sqrt(num / den), sum(map(sum, got)) / sum(map(sum, reference))


def read(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", "%s is not an RGB PFM" % path
        assert list(map(int, f.readline().split())) == [W, H], "%s is not %dx%d" % (path, W, H)
        assert float(f.readline()) == -1, "%s is not little-endian" % path
        rgb = array.array("f", f.read())
    assert len(rgb) == W * H * 3, "%s is truncated" % path
    return rgb


def run(exe, scene, path, spp, depth, seed, mode=None):
    """Render one frame; returns (RGB, wall seconds)."""
    env = dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode) if mode else None
    start = time.perf_counter()
    result = subprocess.run([exe, scene, path, str(W), str(H), str(spp), str(depth), str(seed)],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
    wall = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError("%s exited with %d: %s" % (exe, result.returncode, result.stderr.strip()[-800:]))
    return read(path), wall


def render(exe, name, depth):
    frames = []
    for mode in ("linear", "bvh"):
        path = BUILD / ("%s.%s.d%d.%s.pfm" % (name, Path(exe).name, depth, mode))
        frames.append(run(exe, FIXTURES / (name + ".br"), path, SPP, depth, SEED, mode)[0])
    if frames[0] != frames[1]:
        raise RuntimeError("linear and BVH traversal produced different frames")
    return frames[0]


def check(exes, verbose):
    reference = json.loads(CYCLES.read_text())
    failures = []
    for name, depths in CASES.items():
        try:
            frame = model(FIXTURES / (name + ".br")) if name in CLOSED else None
        except (OSError, ValueError, KeyError) as e:
            failures.append("%s: cannot evaluate the closed form: %s" % (name, e))
            continue
        for exe in exes:
            for depth, bounces in depths:
                label = "%s %s depth %d" % (exe, name, depth)
                try:
                    rgb = render(exe, name, depth)
                except (RuntimeError, AssertionError, OSError) as e:
                    failures.append("%s: %s" % (label, e))
                    continue
                m, found = measure(rgb, frame, SPP, name == "small") if frame else ({}, [])
                key = "%s.b%d" % (name, bounces)
                l2, ratio = compare_blocks(rgb, reference[key])
                m["cycles L2"], m["cycles energy"] = l2, ratio
                if l2 > BLOCKS_L2 or abs(ratio - 1) > ENERGY:
                    found.append("Cycles (Max Bounces %d) block relative L2 %.5f, energy ratio %.5f (limits %g, %g)"
                                 % (bounces, l2, ratio, BLOCKS_L2, ENERGY))
                report(label, m, verbose)
                failures.extend("%s: %s" % (label, p) for p in found)
    return failures


def report(label, m, verbose):
    if verbose:
        print(label, " ".join("%s %s" % (k, "%.5g" % v if isinstance(v, float) else v) for k, v in m.items()),
              flush=True)


def compare(base, cand, seeds, spp):
    """Noise of two executables at matched wall time; prints a table."""
    print("case    run        spp  fixed ms  median ms  RMS rel L2  [min, max]          MSE x time vs base")
    for name in CLOSED:
        scene, frame = FIXTURES / (name + ".br"), model(FIXTURES / (name + ".br"))
        out = BUILD / ("compare.%s.pfm" % name)

        def median_wall(exe, n, runs=5):
            run(exe, scene, out, n, 4, 1)  # warm the file cache and any GPU state
            return statistics.median(run(exe, scene, out, n, 4, 1 + k)[1] for k in range(runs))

        cost = {}
        for exe in (base, cand):
            fixed = median_wall(exe, 1)
            cost[exe] = (fixed, max(median_wall(exe, spp) - fixed, 1e-6) / spp)
        budget = cost[base][0] + cost[base][1] * spp
        matched = max(1, round((budget - cost[cand][0]) / cost[cand][1]))
        plan = list(dict.fromkeys([(base, spp), (cand, matched), (cand, spp)]))
        rows = {p: ([], []) for p in plan}
        for k in range(seeds):
            for exe, n in (plan if k % 2 == 0 else plan[::-1]):
                rgb, wall = run(exe, scene, out, n, 4, 1000 + k)
                rows[(exe, n)][0].append(wall)
                rows[(exe, n)][1].append(error(rgb, frame))
        base_mse = statistics.fmean(e * e for e in rows[plan[0]][1])
        for (exe, n), (walls, errs) in rows.items():
            mse = statistics.fmean(e * e for e in errs)
            gain = mse * statistics.median(walls) / (base_mse * statistics.median(rows[plan[0]][0]))
            role = "base" if exe == base else "cand" + ("=time" if n == matched else "") + ("=spp" if n == spp else "")
            print("%-7s %-9s %5d %9.1f %10.1f  %10.5f  [%.5f, %.5f]  %.3g" % (
                name, role, n, 1000 * cost[exe][0], 1000 * statistics.median(walls), math.sqrt(mse), min(errs),
                max(errs), gain), flush=True)


def blender_scenes():
    """Runs inside Blender: build each fixture from its records and render the Cycles references."""
    import bpy
    import numpy as np

    for name, depths in CASES.items():
        mats, tris, camera = parse(FIXTURES / (name + ".br"))
        for bounces in sorted({b for _, b in depths}):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
            scene.cycles.samples = CYCLES_SPP
            scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
            scene.cycles.max_bounces = scene.cycles.diffuse_bounces = bounces
            scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
            scene.cycles.pixel_filter_type = "BOX"
            scene.cycles.filter_width = 1
            scene.cycles.seed = SEED
            scene.render.resolution_x, scene.render.resolution_y = W, H
            scene.render.resolution_percentage = 100
            scene.render.image_settings.file_format = "OPEN_EXR"
            scene.render.image_settings.color_depth = "32"
            if camera[:9] != [0, 0, 8, 0, 0, 7, 0, 1, 0] or abs(camera[9] - 2 * math.atan(18 / 50) / DEG) > 1e-5:
                raise ValueError("%s: Blender's default camera must look down -z from (0, 0, 8)" % name)
            bpy.ops.object.camera_add(location=(0, 0, 8), rotation=(0, 0, 0))
            scene.camera = bpy.context.object
            for key, (albedo, emission) in mats.items():
                mat = bpy.data.materials.new(key)
                mat.use_nodes = True
                nodes = mat.node_tree.nodes
                nodes.clear()
                if any(emission):
                    shader = nodes.new("ShaderNodeEmission")
                    strength = max(emission)
                    shader.inputs["Color"].default_value = tuple(c / strength for c in emission) + (1,)
                    shader.inputs["Strength"].default_value = strength
                else:
                    shader = nodes.new("ShaderNodeBsdfDiffuse")
                    shader.inputs["Color"].default_value = albedo + (1,)
                mat.node_tree.links.new(shader.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
                group = [t["verts"] for t in tris if t["name"] == key]
                mesh = bpy.data.meshes.new(key)
                mesh.from_pydata([v for t in group for v in t], [], [(3 * i, 3 * i + 1, 3 * i + 2)
                                                                    for i in range(len(group))])
                mesh.materials.append(mat)
                scene.collection.objects.link(bpy.data.objects.new(key, mesh))
            scene.render.filepath = str(BUILD / ("%s.b%d.exr" % (name, bounces)))
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(scene.render.filepath)
            rgb = np.array(image.pixels[:], dtype="<f4").reshape(H, W, 4)[:, :, :3]
            with (BUILD / ("%s.b%d.cycles.pfm" % (name, bounces))).open("wb") as f:
                f.write(b"PF\n%d %d\n-1.0\n" % (W, H))
                rgb.tofile(f)


def references(update, verbose):
    blender = os.environ.get("BLENDER", "blender")
    result = subprocess.run([blender, "-b", "-t", "8", "--python-exit-code", "1", "-P", __file__],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode:
        sys.exit("mesh_lights: Blender reference renders failed:\n" + (result.stderr + result.stdout)[-2000:])
    old = json.loads(CYCLES.read_text()) if CYCLES.exists() else {}
    fresh = {"spp": CYCLES_SPP, "seed": SEED, "block": BLOCK,
             "note": "Cycles CPU 8x8 block means, bottom row first; NAME.bN is Max Bounces N"}
    failures = []
    for name, depths in CASES.items():
        frame = model(FIXTURES / (name + ".br")) if name in CLOSED else None
        for bounces in sorted({b for _, b in depths}):
            key = "%s.b%d" % (name, bounces)
            rgb = read(BUILD / (key + ".cycles.pfm"))
            fresh[key] = [[float("%.6g" % v) for v in b] for b in blocks(rgb)]
            m, found = measure(rgb, frame, CYCLES_SPP, False) if frame else ({}, [])
            if key in old and not update:
                m["cycles.json L2"], _ = compare_blocks(rgb, old[key])
                if m["cycles.json L2"] > REFRESH:
                    found.append("Cycles blocks moved from cycles.json by relative L2 %.5f" % m["cycles.json L2"])
            elif not update:
                found.append("no %s in cycles.json; rerun with --update" % key)
            report("cycles " + key, m, verbose)
            failures.extend("cycles %s: %s" % (key, p) for p in found)
    if update and not failures:
        CYCLES.write_text(json.dumps(fresh, separators=(",", ":")) + "\n")
    return failures


def endpoint(exes, verbose):
    """Run tests/mesh_light_endpoint.py on the same executables, so the fixture covers shadow-ray endpoints."""
    script = REPO / "tests" / "mesh_light_endpoint.py"
    result = subprocess.run([sys.executable, str(script)] + (["-v"] if verbose else []) + exes,
                            capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if verbose and result.stdout:
        print(result.stdout, end="")
    if result.returncode == 0:
        return []
    lines = [l.removeprefix("mesh_light_endpoint: FAIL ") for l in result.stderr.strip().splitlines()]
    return ["endpoint " + l for l in lines] or ["endpoint exited with %d" % result.returncode]


def main(argv):
    flags = {"-v", "--blender", "--update", "--compare"}
    args, options = [], {}
    it = iter(argv)
    for a in it:
        if a in ("--seeds", "--spp"):
            options[a] = int(next(it, "0"))
        elif a in flags or not a.startswith("-"):
            args.append(a)
        else:
            sys.exit(__doc__)
    exes = [a for a in args if a not in flags]
    verbose, blender, update, comparing = (f in args for f in ("-v", "--blender", "--update", "--compare"))
    if (update and not blender or blender and (exes or comparing) or comparing and len(exes) != 2
            or not (exes or blender) or min(options.values(), default=1) < 1):
        sys.exit(__doc__)
    for exe in exes:
        if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
            sys.exit("mesh_lights: %s is not an executable; build it first, for example make %s" % (exe, exe))
    BUILD.mkdir(parents=True, exist_ok=True)
    if comparing:
        return compare(*exes, options.get("--seeds", 8), options.get("--spp", SPP))
    failures = references(update, verbose) if blender else check(exes, verbose) + endpoint(exes, verbose)
    if failures:
        print("\n".join("mesh_lights: FAIL " + f for f in failures), file=sys.stderr)
        print("mesh_lights: frames are in %s; rerun with -v for all measurements" % BUILD.relative_to(REPO),
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        blender_scenes()
    else:
        main(sys.argv[1:])
