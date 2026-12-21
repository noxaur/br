"""Export synthetic glass scenes and compare their linear frames to live Cycles."""
import math
from pathlib import Path
from statistics import stdev
import struct
import sys

SIZE = 8
BASE = (.125, .5, .875)
PRINCIPLED_WARNINGS = {"rough": "Roughness", "metal": "Metallic", "coat": "Coat Weight",
                       "linked": "Transmission Weight", "open": "closed", "subsurface": "Subsurface Weight"}


# Glass BSDF: roughness, angle of incidence, IOR and Cycles bounce cap.
# Paired sharp and rough views use the same finite lamp. At the edge
# of the frame the lamp can only be seen through a scattered ray.
GGX = {
    "reflect-sharp": (0, 0, 1.5, 1),
    "reflect-blur": (.375, 0, 1.5, 1),
    "refract-sharp": (0, 0, 1.5, 2),
    "refract-blur": (.375, 0, 1.5, 2),
    "energy": (.5, 0, 1.5, 8),
    "grazing": (.625, 76, 1.33, 8),
    "polished": (.044, 45, 1.45, 8),
    "multi": (.044, 45, 1.45, 8),
    "multi-smooth": (0, 45, 1.45, 8),
    "single-white": (1, 68, 1.47, 6),
    "multi-white": (1, 68, 1.47, 6),
    # At near-matched indices Cycles retains compensation even when
    # refraction becomes singular. The furnace can exceed unity.
    "multi-matched": (1, 68, 1.000099, 6),
    "multi-unmatched": (1, 68, 1.0001, 6),
    # At two bounces, glossy sees the front face and transmission
    # sees paths that crossed both interfaces. Their sum is the slab.
    "multi-glossy": (.83, 57, 1.62, 2),
    "multi-transmit": (.83, 57, 1.62, 2),
    "multi-slab": (.83, 57, 1.62, 2),
    "multi-tint": (.71, 0, 1.32, 8),
    "multi-inside": (.59, 52, 1.5, 1),
    "multi-low-index": (.47, 28, .8, 6),
    "multi-point": (.74, 0, 1.75, 1),
    "multi-exit-point": (.93, 0, 1.75, 1),
    "beckmann": (.375, 0, 1.5, 2),
    "linked": (.375, 0, 1.5, 2),
}
WHITE_GLASS = {"ggx-single-white", "ggx-multi-white", "ggx-multi-matched", "ggx-multi-unmatched"}
GLASS_POINTS = {"ggx-multi-point", "ggx-multi-exit-point"}
POINT_SPLITS = {f"{base}-{split}": base for base in sorted(GLASS_POINTS) for split in ("center", "flip")}
for variant, base in POINT_SPLITS.items():
    GGX[variant[4:]] = GGX[base[4:]]


def samples_for_glass(name):
    if name in GLASS_POINTS or name in POINT_SPLITS:
        return 4096
    return 65536 if name.startswith("ggx-multi-") or name in WHITE_GLASS else 16384


GRAPH_CASES = {"rough", "metal", "coat", "linked", "subsurface", "ggx-linked"}
WARNINGS = {"unsupported": "SINH"}


# Exercise each budget independently. Leave unrelated limits high enough
# that only the selected event can terminate a path before global depth.
LIMITS = {
    "limit-diffuse": (0, 8, 8),
    "limit-glossy": (8, 0, 8),
    "limit-transmit": (8, 8, 0),
    "limit-cross": (8, 8, 1),
}

# Each filtered case changes only Filter Glossy relative to its control.
FILTERS = {
    "low-default": ("low-default-limits", 1),
    "low-oblique-filtered": ("low-oblique-limits", .5),
    "low-shallow-filtered": ("low-shallow-limits", 10),
    "point-filtered": ("point", 1),
    "point-weak": ("point", .125),
    "point-held-filtered": ("point-held", 1),
    "point-held-weak": ("point-held", .125),
    "point-short-filtered": ("point-short", 1),
}


# Each variant reuses a lamp setup, overriding the reflective and
# refractive caustics switches independently.
CAUSTICS = {
    "lamp-no-refract": ("lamp-delta", 1, 0),
    "lamp-no-reflect": ("lamp-reflect", 0, 1),
    "lamp-only-refract": ("lamp-delta", 0, 1),
    "lamp-only-reflect": ("lamp-reflect", 1, 0),
    "lamp-partial-off": ("lamp-reflect", 0, 0),
    "lamp-glass-off": ("lamp-delta", 0, 0),
}


def default_limits(name):
    return FILTERS.get(name, (name, 0))[0].endswith("-limits")


def cases():
    # Finite depth isolates the first two interfaces. Also compare deeper
    # paths, including diffuse scattering and internal reflection.
    yield "opaque", 0, 0, 1.5, 8
    yield "clear", 1, 50, 1.5, 8
    for name in ("low", "low-default-limits", "low-default"):
        yield name, .125, 0, 1.33, 8
    for suffix in ("", "-limits", "-filtered"):
        yield "low-oblique" + suffix, .1875, 30, 1.42, 6
        yield "low-shallow" + suffix, .3125, 15, 1.25, 8
    for name in LIMITS:
        yield name, .625, 55, 1.5, 8
    # See the same back face from below and above the glass critical angle.
    # Even at 60 degrees the opaque fraction still receives diffuse light.
    for angle in (30, 60):
        yield f"inside-{angle}", .125, angle, 1.5, 0
    yield "high", .875, 65, 1.8, 8
    yield "matched", .5, 45, 1, 2
    for kind in ("all", "glossy", "diffuse", "transmission", "point", "point-direct", "point-filtered", "point-weak"):
        yield kind, .625, 55, 1.5, 0 if kind == "point-direct" else 2
    for kind in ("point-held", "point-held-filtered", "point-held-weak"):
        yield kind, .4375, 25, 1.4, 2
    for kind in ("point-short", "point-short-filtered"):
        yield kind, .625, 55, 1.5, 1
    yield "unsupported", .375, 0, 1.5, 2
    for name in PRINCIPLED_WARNINGS:
        yield name, .375, 0, 1.5, 2
    for kind in ("sharp", "area", "disk", "sphere", "delta", "spot", "sun", "reflect",
                 "partial", "glass", "blocked", "hidden", "spot-hidden", "partial-hidden",
                 "no-transmission", "no-glossy"):
        yield "lamp-" + kind, .625 if kind.startswith("partial") else 1, 0, 1.5, 1
    for name in CAUSTICS:
        yield name, .625 if name == "lamp-partial-off" else 1, 0, 1.5, 1
    for kind, (_, angle, ior, depth) in GGX.items():
        yield "ggx-" + kind, 1, angle, ior, depth


def lamp_scene(bpy, scene, name):
    # Looking down at a white diffuse floor *inside* a closed glass box
    # forces one low-density scatter before the exit interface. Only that
    # interface can see the lamp. Flip the area light below it for reflection.
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
    bpy.ops.mesh.primitive_plane_add(size=20)
    floor = bpy.data.materials.new("Floor")
    floor.use_nodes = True
    bpy.context.object.data.materials.append(floor)
    tree = floor.node_tree
    bsdf = tree.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (1, 1, 1, 1)
    tree.links.new(bsdf.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    if name == "lamp-blocked":
        bpy.ops.mesh.primitive_plane_add(size=22, location=(0, 0, 1.5))
        bpy.context.object.data.materials.append(floor)

    reflect = name in ("lamp-reflect", "lamp-no-glossy", "lamp-hidden", "lamp-partial-hidden")
    kind = {"lamp-spot": "SPOT", "lamp-spot-hidden": "SPOT", "lamp-sphere": "POINT",
            "lamp-delta": "POINT", "lamp-sun": "SUN"}.get(name, "AREA")
    bpy.ops.object.light_add(type=kind, location=(.45, 0, .35 if reflect else 2),
                             rotation=(math.pi if reflect else 0, 0, 0))
    obj = bpy.context.object
    obj.visible_transmission = not name.endswith("-hidden") and name != "lamp-no-transmission"
    obj.visible_glossy = not name.endswith("-hidden") and name != "lamp-no-glossy"
    light = obj.data
    if kind == "AREA":
        light.energy = math.pi * (4 if reflect else 1)
        light.size = 1.5
        if name == "lamp-disk":
            light.shape = "DISK"
    elif kind == "SUN":
        light.energy = .25
        light.angle = .75
    else:
        light.energy = 4*math.pi
        light.shadow_soft_size = .5 if name == "lamp-sphere" else 0
        if kind == "SPOT":
            light.spot_size = 2
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.scale = (10, 10, 1)


def generate(root, seed):
    import bpy

    for name, weight, angle, ior, depth in cases():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.seed = seed
        # A weak filter creates a narrow peak in the indirect point light.
        scene.cycles.samples = 16384 if name == "point-weak" else 4096
        room = name.startswith("lamp-")
        ggx = name.startswith("ggx-")
        if ggx:
            scene.cycles.samples = samples_for_glass(name)
        elif room:
            scene.cycles.samples = 16384
        scene.cycles.max_bounces = depth
        if name in LIMITS:
            scene.cycles.diffuse_bounces, scene.cycles.glossy_bounces, scene.cycles.transmission_bounces = LIMITS[name]
        elif not default_limits(name):
            scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = scene.cycles.transmission_bounces = depth
        scene.cycles.blur_glossy = FILTERS.get(name, (name, 0))[1]
        if room:
            scene.cycles.blur_glossy = int(name != "lamp-sharp")
        scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
        scene.render.resolution_x = scene.render.resolution_y = SIZE
        scene.render.resolution_percentage = 100
        scene.world = bpy.data.worlds.new("Sky")
        scene.world.use_nodes = True
        background = scene.world.node_tree.nodes["Background"]
        background.inputs["Color"].default_value = (1, 1, 1, 1)
        classes = ("diffuse", "glossy", "transmission")
        if name == "ggx-multi-glossy":
            scene.world.cycles_visibility.transmission = False
        if name == "ggx-multi-transmit":
            scene.world.cycles_visibility.glossy = False
        if name in classes:
            for kind in classes:
                setattr(scene.world.cycles_visibility, kind, name == kind)
        base = POINT_SPLITS.get(name, name)
        inside = name.startswith("inside-") or base in ("ggx-multi-inside", "ggx-multi-exit-point")
        if name.startswith(("point", "inside-")) or base in GLASS_POINTS:
            background.inputs["Strength"].default_value = 0
            z = -.5 if name.startswith("inside-") else 2
            bpy.ops.object.light_add(type="POINT", location=(0, 0, z))
            lamp = bpy.context.object.data
            lamp.energy = 4 * math.pi * z*z
            lamp.shadow_soft_size = 0

        theta = math.radians(angle) + (math.pi if inside else 0)
        r = .25 if room else .75 if inside else 3
        bpy.ops.object.camera_add(location=(r*math.sin(theta), 0, r*math.cos(theta)),
                                  rotation=(0, theta, 0))
        scene.camera = bpy.context.object
        scene.camera.data.lens = 2000
        if name.startswith(("ggx-reflect-", "ggx-refract-")):
            background.inputs["Strength"].default_value = 0
            scene.camera.data.lens = 200
            reflect = name.startswith("ggx-reflect-")
            bpy.ops.object.light_add(type="AREA", location=(0, 0, 4 if reflect else -2),
                                     rotation=(0 if reflect else math.pi, 0, 0))
            lamp = bpy.context.object.data
            lamp.size = .5
            lamp.energy = math.pi * lamp.size**2 * (10 if reflect else 1)
        if room:
            setup, reflective, refractive = CAUSTICS.get(name, (name, 1, 1))
            scene.cycles.caustics_reflective = bool(reflective)
            scene.cycles.caustics_refractive = bool(refractive)
            lamp_scene(bpy, scene, setup)
        elif name == "open":
            bpy.ops.mesh.primitive_plane_add(size=10)
        else:
            # Keep an offset reference alongside the original centered
            # slab and the same cube with the top split the other way.
            bpy.ops.mesh.primitive_cube_add(location=(2 if name in GLASS_POINTS else 0, 0, -.5))
            bpy.context.object.scale = (10, 10, .5)
            if name in POINT_SPLITS and name.endswith("-flip"):
                mesh = bpy.context.object.data
                top, = [face for face in mesh.polygons if face.normal.z > .9]
                vertices = list(top.vertices)
                top.vertices = vertices[1:] + vertices[:1]
                mesh.update()
        mat = bpy.data.materials.new("Slab")
        bpy.context.object.data.materials.append(mat)
        mat.use_nodes = True
        tree = mat.node_tree
        inputs = tree.nodes["Principled BSDF"].inputs
        inputs["Base Color"].default_value = (1, 1, 1, 1) if name == "opaque" else (*BASE, 1)
        inputs["IOR"].default_value = ior
        inputs["Roughness"].default_value = .3 if name == "rough" else 0
        inputs["Transmission Weight"].default_value = weight
        if ggx or name in ("lamp-glass", "lamp-glass-off"):
            glass = tree.nodes.new("ShaderNodeBsdfGlass")
            glass.inputs["Color"].default_value = (*BASE, 1)
            glass.inputs["IOR"].default_value = ior
            glass.inputs["Roughness"].default_value = 0
            if ggx:
                glass.distribution = "BECKMANN" if name == "ggx-beckmann" else "GGX"
                if name.startswith("ggx-multi"):
                    glass.distribution = "MULTI_GGX"
                if name in WHITE_GLASS:
                    glass.inputs["Color"].default_value = (1, 1, 1, 1)
                glass.inputs["Roughness"].default_value = GGX[name[4:]][0]
                if name == "ggx-linked":
                    value = tree.nodes.new("ShaderNodeValue")
                    tree.links.new(value.outputs[0], glass.inputs["Roughness"])
            tree.links.new(glass.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
        elif name == "unsupported":
            bad = tree.nodes.new("ShaderNodeMath")
            bad.operation = "SINH"
            tree.links.new(bad.outputs[0], inputs["Transmission Weight"])
        elif name == "linked":
            value = tree.nodes.new("ShaderNodeValue")
            value.outputs[0].default_value = .8
            tree.links.new(value.outputs[0], inputs["Transmission Weight"])
        elif name in ("metal", "coat", "subsurface"):
            inputs[PRINCIPLED_WARNINGS[name]].default_value = .25
        path = root / name
        bpy.ops.wm.save_as_mainfile(filepath=str(path.with_suffix(".blend")))
        if name in WARNINGS:
            continue
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        scene.render.filepath = str(path.with_suffix(".exr"))
        bpy.ops.render.render(write_still=True)
        pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
        with path.with_suffix(".pfm").open("wb") as file:
            file.write(f"PF\n{SIZE} {SIZE}\n-1\n".encode())
            file.write(struct.pack(f"<{3*SIZE*SIZE}f", *(v for i, v in enumerate(pixels) if i % 4 != 3)))


def compare(args, root):
    from environment import means, read, run

    def metrics(actual, reference):
        errors = [a-b for a, b in zip(actual, reference)]
        rmse = math.sqrt(sum(x*x for x in errors)/len(errors))
        return errors, rmse, max(map(abs, means(errors)))

    def region(image, indices):
        # Mean blue radiance in the four central or corner pixels.
        return sum(image[3*(y*SIZE+x)+2] for y in indices for x in indices)/4

    exporter = Path(__file__).resolve().parents[1] / "tools/export_blender.py"
    run(args.blender, "-b", "--factory-startup", "--python-exit-code", 1, "-P", __file__,
        "--", root, args.seed)
    failures = []
    for name, weight, angle, ior, depth in cases():
        scene = root / f"{name}.br"
        scene.unlink(missing_ok=True)
        log = run(args.blender, "-b", scene.with_suffix(".blend"), "--python-exit-code", 1,
                  "-P", exporter, "--", scene)
        lines = scene.read_text().splitlines()
        used = {line.split()[1] for line in lines if line.startswith("tri ")}
        room = name.startswith("lamp-")
        optical = {line.split()[1] for line in lines if line.startswith("node ") and
                   line.split()[3].startswith(("closure_glass", "closure_transmission"))}
        mat, = [line.split() for line in lines if line.startswith("mat ") and line.split()[1] in used
                and (not room or line.split()[1] in optical or "glass" in line.split())]
        warnings = [line for line in log.splitlines() if "export_blender: warning:" in line]
        if name in WARNINGS:
            if not any(WARNINGS[name] in line for line in warnings) or "glass" in mat or mat[1] in optical:
                failures.append(f"{name}: expected fallback warning for {WARNINGS[name]}, got {warnings}, {mat}")
            continue
        ggx = name.startswith("ggx-")
        if weight and not ggx and name not in GRAPH_CASES and name not in ("lamp-glass", "lamp-glass-off"):
            tail = [] if weight == 1 else ["transmission", str(weight)]
            valid = (mat[5:6] == ["glass"] and mat[7:] == ["principled", *tail]
                     and abs(float(mat[6])-ior) < 1e-6)
        elif not weight and name not in GRAPH_CASES:
            valid = mat[5:] == ["principled", "0", "0", "multiscatter"]
        else:
            nodes = {parts[2]: parts[3:] for line in lines if line.startswith(f"node {mat[1]} ")
                     for parts in [line.split()]}
            roots = [line.split()[3] for line in lines if line.startswith(f"bind {mat[1]} surface ")]
            kind = "closure_transmission"
            if ggx or name in ("lamp-glass", "lamp-glass-off"):
                kind = "closure_glass"
                if name == "ggx-beckmann":
                    kind += "_beckmann"
                elif name.startswith("ggx-multi") or not ggx:
                    kind += "_multi"
            leaves = [v for v in nodes.values() if v[0] == kind]
            valid = len(roots) == 1 and len(leaves) == 1
            if valid:
                leaf = leaves[0]
                valid = abs(float(nodes[leaf[2]][1])-ior) < 1e-6
                if ggx and name != "ggx-linked":
                    valid &= abs(float(nodes[leaf[3]][1])-GGX[name[4:]][0]) < 1e-6
                if kind == "closure_transmission":
                    expected = .8 if name == "linked" else weight
                    valid &= any(v[0] == "closure_mix" and nodes[v[3]] == leaf and
                                 abs(float(nodes[v[1]][1])-expected) < 1e-6 for v in nodes.values())
                if name in {"coat", "subsurface"}:
                    valid &= any(v[0] == "closure_" + name for v in nodes.values())
        if warnings or not valid:
            failures.append(f"{name}: unexpected export {mat}, {warnings}")
            continue
        caps = LIMITS.get(name, (depth,)*3)
        if default_limits(name):
            caps = (4, 4, 12)
        records = [line.split()[1:] for line in lines if line.startswith("surface_bounces ")]
        if records != [list(map(str, caps))]:
            failures.append(f"{name}: expected surface_bounces {caps}, got {records}")
        control, strength = FILTERS.get(name, (name, 0))
        if room:
            strength = int(name != "lamp-sharp")
        records = [line.split()[1:] for line in lines if line.startswith("filter_glossy ")]
        if len(records) != 1 or len(records[0]) != 1 or float(records[0][0]) != strength:
            failures.append(f"{name}: expected filter_glossy {strength}, got {records}")
        if name in CAUSTICS:
            _, reflective, refractive = CAUSTICS[name]
            records = [line.split()[1:] for line in lines if line.startswith("glass_caustics ")]
            if records != [[str(reflective), str(refractive)]]:
                failures.append(f"{name}: unexpected glass_caustics {records}")
        ref = read(scene.with_suffix(".pfm"), SIZE)
        output = scene.with_suffix(".actual.pfm")
        output.unlink(missing_ok=True)
        samples = 16384 if room or name == "point-weak" else 8192
        if name in GRAPH_CASES:
            samples = 32768
        elif ggx:
            samples = samples_for_glass(name)
        run(args.exe, scene, output, SIZE, SIZE, samples, depth + 1, args.seed)
        actual = read(output, SIZE)
        errors, rmse, bias = metrics(actual, ref)
        print(f"transmission {name}: Cycles RMSE {rmse:.6g}, max channel mean error {bias:.6g}, "
              f"blue error {means(errors)[2]:+.6g}", flush=True)
        if ggx:
            print(f"  Cycles {means(ref)}, br {means(actual)}", flush=True)
            if name in POINT_SPLITS:
                # In Cycles 5.3 the discrepancy follows the face split,
                # even at 16K samples. Check every br pixel against both
                # offset renders, and the live pair away from the seam.
                base = POINT_SPLITS[name]
                offset = read(root / f"{base}.pfm", SIZE)
                control = read(root / f"{base}.actual.pfm", SIZE)
                # Identify the shared edge independent of triangle order
                # and winding. A changed tessellator could undo the flip.
                top = []
                for line in lines:
                    if line.startswith("tri "):
                        xyz = list(map(float, line.split()[2:11]))
                        if all(z == 0 for z in xyz[2::3]):
                            top.append(set(zip(xyz[::3], xyz[1::3])))
                flip = name.endswith("-flip")
                expected = {(-10, 10), (10, -10)} if flip else {(-10, -10), (10, 10)}
                if len(top) != 2 or top[0] & top[1] != expected:
                    failures.append(f"{name}: expected diagonal {expected}, exported top {top}")
                reverse = (base == "ggx-multi-exit-point") != flip
                off_seam = max(abs(errors[3*(y*SIZE+x)+c])
                               for y in range(SIZE) for x in range(SIZE) for c in range(3)
                               if y != (SIZE-1-x if reverse else x))
                change = max(abs(v-u) for v, u in zip(actual, control))
                peak = max(abs(v-u) for v, u in zip(actual, offset))
                print(f"  Peak error vs Cycles {max(map(abs, errors)):.6g}, off seam {off_seam:.6g}, "
                      f"vs offset Cycles {peak:.6g}, vs offset br {change:.6g}", flush=True)
                if change > 1e-6 or max(peak, off_seam) > .0001:
                    failures.append(f"{name}: br change {change}, offset error {peak}, off seam {off_seam}")
                continue
            # The point light has no directional sampling noise. Detect
            # the smaller compensation on first-surface reflection too.
            limit = .0001 if name in GLASS_POINTS else .002
            if min(means(ref)) <= 0 or min(actual) < 0 or bias > limit or rmse > .006:
                failures.append(f"{name}: got {means(actual)}, Cycles {means(ref)}")
            if name.endswith("-blur"):
                for suffix, frame in ((".pfm", ref), (".actual.pfm", actual)):
                    sharp = read(root / (name.replace("-blur", "-sharp") + suffix), SIZE)
                    if not (region(frame, (3, 4)) < .8*region(sharp, (3, 4)) and
                            region(frame, (0, 7)) > region(sharp, (0, 7)) + .001):
                        failures.append(f"{name}{suffix}: expected dimmer center and brighter corners")
            continue
        if room:
            print(f"  Cycles {means(ref)}, br {means(actual)}", flush=True)
            # Hiding both glass lobes leaves the diffuse component
            # visible when Transmission Weight is below one.
            if name in ("lamp-blocked", "lamp-hidden", "lamp-spot-hidden",
                        "lamp-no-refract", "lamp-no-reflect", "lamp-glass-off"):
                if any(actual) or any(ref):
                    failures.append(f"{name}: expected black, got {means(actual)}, Cycles {means(ref)}")
            elif min(means(ref)) <= 0 or bias > .001 or rmse > .004:
                failures.append(f"{name}: got {means(actual)}, Cycles {means(ref)}")
            continue
        if strength or name == "low-default-limits":
            if not strength:
                control = "low"
            else:
                other = (root / f"{control}.br").read_text().splitlines()
                if ([s for s in lines if not s.startswith("filter_glossy ")] !=
                        [s for s in other if not s.startswith("filter_glossy ")]):
                    failures.append(f"{name}: unrelated export changes vs {control}")
            sharp = read(root / f"{control}.pfm", SIZE)
            prior = read(root / f"{control}.actual.pfm", SIZE)
            delta = means(ref)[2] - means(sharp)[2]
            change = means(actual)[2] - means(prior)[2]
            print(f"  Blue change vs {control}: Cycles {delta:+.6g}, br {change:+.6g}", flush=True)
            if name.startswith("low") and max(delta, change) >= 0:
                failures.append(f"{name}: expected reduced blue vs {control}")
            # The small grazing tail on the second view is distinguishable
            # from zero even though its mean is below the frame RMSE cap.
            limit = .0001 if name == "point-held-weak" else .001
            if name.startswith("point") and abs(change - delta) > limit:
                failures.append(f"{name}: indirect blue change {change}, Cycles {delta}")
        # Compare the mixed subsurface/transmission random walk with
        # independently sampled Cycles at a two-bounce cap.
        tolerance = .015 if name == "subsurface" else .006
        if name.startswith("low"):
            # Nearly uniform slabs. Use six estimated standard errors of
            # paired pixel differences, floored at the direct-light tolerance.
            # Keep the fixed RMSE cap even on noisy frames.
            for i, mean in enumerate(means(errors)):
                limit = max(.001, 6*stdev(errors[i::3])/SIZE)
                if abs(mean) > limit:
                    failures.append(f"{name}: channel {i} bias {mean} exceeds {limit}")
        if name in ("glossy", "diffuse") or name.startswith(("inside-", "point")):
            tolerance = .001
        if rmse > tolerance or bias > tolerance:
            failures.append(f"{name}: got {means(actual)}, Cycles {means(ref)}")
    if failures:
        raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    if "--" in sys.argv:
        root, seed = sys.argv[sys.argv.index("--") + 1:]
        generate(Path(root), int(seed))
    else:
        from transmission import main
        main(compare, __doc__, live=True)
