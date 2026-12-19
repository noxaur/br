"""Generate compact Cycles water fixtures and linear references; all scene content is synthetic.

Usage: blender -b --factory-startup -P tests/water/generate.py -- OUT_DIR [CASE ...]

Writes CASE.blend, CASE.pfm (linear Cycles, bottom row first) and CASE.mask.json (per pixel, top row first:
"w" where the camera ray first hits the water, "f" for the lit floor, "" otherwise) for each rendered case.
The volume_overflow export control writes only a .blend file.
"""
from pathlib import Path
import json
import math
import struct
import sys

import bpy
from mathutils import Euler, Vector

args = sys.argv[sys.argv.index("--") + 1:]
out = Path(args[0]).resolve()
out.mkdir(parents=True, exist_ok=True)
SIZE = 64

# The original cases view the water against an emissive backdrop with no light, so shadow rays play no part.
BACKDROP_CASES = ("mixed", "glass", "volume", "many_interiors")
# Lit cases put a Sun-lit diffuse floor under the water, so direct light reaches the floor only through the
# water's shadow-ray behavior. Each case changes one property of the shadow-mix water used in real scenes.
LIT_CASES = (
    "lit_glass",      # plain glass: Cycles blocks the Sun's shadow rays, so the floor under water is unlit
    "lit_shadow",     # Is Shadow Ray mix with a white Transparent BSDF: shadow rays pass unchanged
    "lit_tint",       # the same with a tinted Transparent BSDF: shadow rays are tinted once per crossing
    "lit_volume",     # lit_shadow plus a homogeneous Volume Absorption inside the closed box
    "lit_scatter",    # lit_shadow plus Volume Absorption and a Draine Volume Scatter
    "lit_coeffs",     # lit_scatter written as one Volume Coefficients node (same Cycles image)
    "lit_bump0",      # lit_shadow with a noise Bump at Strength 0, which Cycles renders as lit_shadow
    "lit_bump",       # lit_shadow with a visible noise Bump on the glass Normal
    "lit_reversed",   # Mix inputs swapped: camera rays see Transparent, shadow rays see Glass
    "lit_wavy",       # lit_volume on a closed slab whose top is displaced, so it is not an axis-aligned box
    "lit_caustics",   # lit_shadow with real-water roughness 0.021 and a 2 degree Sun, so caustics form
)
# Other lit cases use a delta Sun (angle 0), roughness 0 glass and Cycles caustics off, so neither renderer
# has a path that reaches the Sun through the glass and the floor under water isolates the water's shadow
# rays. (With caustics on, Cycles still finds the Sun through a flat slab in rare, noisy hits.)
RIPPLES = ("ripples_flat", "ripples_fine", "ripples_coarse", "ripples_both")
CASES = BACKDROP_CASES + RIPPLES + LIT_CASES + ("volume_overflow",)
TINT = (0.858, 0.939, 0.967)
ABSORB = (0.342, 0.082, 0.102)          # absorption coefficients per meter
SCATTER = (0.024, 0.061, 0.07)          # scattering coefficients per meter
PHASE_G, PHASE_ALPHA = 0.45, 0.68


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 512
    scene.cycles.seed = 17
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
    scene.render.resolution_x = SIZE
    scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    return scene, world.node_tree.nodes["Background"]


def camera(scene):
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    cam.location = (0, -3.5, 3.6)
    cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 52
    scene.camera = cam


def slab(z, height):
    # Closed, consistently wound water slab (volume boundary and glass surface).
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, z))
    water = bpy.context.object
    water.name = "Synthetic water"
    water.dimensions = (2.4, 2.4, height)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return water


def setup():
    scene, bg = reset()
    bg.inputs["Color"].default_value = (0.03, 0.04, 0.06, 1)
    bg.inputs["Strength"].default_value = 1
    camera(scene)

    # Emissive colored surface behind the water makes transmission directly observable.
    bpy.ops.mesh.primitive_plane_add(size=5, location=(0, 0, -1.1))
    backdrop = bpy.context.object
    backdrop.name = "Colored backdrop"
    backdrop_mat = bpy.data.materials.new("Backdrop emission")
    backdrop_mat.diffuse_color = (0.05, 0.7, 0.25, 1)
    backdrop_mat.use_nodes = True
    nt = backdrop_mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.04, 0.8, 0.24, 1)
    em.inputs["Strength"].default_value = 1
    nt.links.new(em.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    backdrop.data.materials.append(backdrop_mat)
    return scene, slab(0, 0.18)


def lit_setup(kind):
    scene, bg = reset()
    bg.inputs["Color"].default_value = (0.04, 0.05, 0.07, 1)
    camera(scene)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 3
    if kind == "lit_caustics":
        scene.cycles.max_bounces = 12
    sun.data.angle = math.radians(2) if kind == "lit_caustics" else 0
    scene.cycles.caustics_refractive = scene.cycles.caustics_reflective = kind == "lit_caustics"
    sun.rotation_euler = Euler((math.radians(25), math.radians(10), 0))
    bpy.ops.mesh.primitive_plane_add(size=5, location=(0, 0, -0.6))
    floor = bpy.context.object
    floor.name = "Lit floor"
    m = bpy.data.materials.new("Floor diffuse")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (0.7, 0.6, 0.45, 1)
    nt.links.new(diffuse.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    floor.data.materials.append(m)
    water = slab(-0.25, 0.5)
    if kind == "lit_wavy":
        # Subdivide and displace only the top face inward, keeping the slab closed above the floor.
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.subdivide(number_cuts=12)
        bpy.ops.object.mode_set(mode="OBJECT")
        for v in water.data.vertices:
            if v.co.z > 0.249:
                v.co.z -= 0.03 * (1 + math.sin(5 * v.co.x) * math.cos(4 * v.co.y))
    return scene, water


def ripple_setup():
    # Resolve both noise scales with a long lens. Submerged emission stripes reveal
    # refraction after just one crossing. No Sun, diffuse receiver or caustics.
    scene, bg = reset()
    bg.inputs["Strength"].default_value = 0
    scene.cycles.caustics_refractive = scene.cycles.caustics_reflective = False
    camera(scene)
    scene.camera.location = (0, 0, 2.25)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.lens = 120
    material = bpy.data.materials.new("Stripes")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(emission.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    for i in range(-5, 6):
        bpy.ops.mesh.primitive_plane_add(size=1, location=(i * .14, 0, -2))
        stripe = bpy.context.object
        stripe.dimensions = (.07, 2, 0)
        stripe.data.materials.append(material)
    return scene, slab(-1, 2.5)


def ripple_normal(nt, glass, kind):
    multiply = nt.nodes.new("ShaderNodeVectorMath")
    multiply.operation = "MULTIPLY"
    nt.links.new(nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"], multiply.inputs[0])
    multiply.inputs[1].default_value = (.731, 1.421, .834)
    normal = None
    for layer, scale, detail, distortion, strength, distance in (
            ("fine", 19, 2.34, .105, .195, .00161),
            ("coarse", 3.8, 2.68, .26, .201, .025)):
        if kind not in ("ripples_both", "ripples_" + layer):
            continue
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.noise_dimensions, noise.noise_type, noise.normalize = "3D", "FBM", True
        nt.links.new(multiply.outputs["Vector"], noise.inputs["Vector"])
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = detail
        noise.inputs["Roughness"].default_value = .56
        noise.inputs["Distortion"].default_value = distortion
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = strength
        bump.inputs["Distance"].default_value = distance
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        if normal:
            nt.links.new(normal, bump.inputs["Normal"])
        normal = bump.outputs["Normal"]
    if normal:
        nt.links.new(normal, glass.inputs["Normal"])


def water_material(kind):
    m = bpy.data.materials.new("Water " + kind)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    outnode = nt.nodes.new("ShaderNodeOutputMaterial")
    if kind in RIPPLES or kind in ("mixed", "glass") or kind.startswith("lit_"):
        glass = nt.nodes.new("ShaderNodeBsdfGlass")
        glass.inputs["Color"].default_value = (0.88, 0.98, 1, 1)
        glass.inputs["IOR"].default_value = 1.333
        glass.inputs["Roughness"].default_value = (
            0 if kind.startswith("lit_") and kind != "lit_caustics" else 0.021 if kind == "lit_caustics" else 0.02)
        if kind in RIPPLES:
            glass.inputs["Color"].default_value = (.955, .992, .999, 1)
            glass.inputs["Roughness"].default_value = .021
            ripple_normal(nt, glass, kind)
        if kind in ("lit_bump0", "lit_bump"):
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 6
            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0 if kind == "lit_bump0" else 0.6
            bump.inputs["Distance"].default_value = 0.05
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], glass.inputs["Normal"])
        if kind in RIPPLES or kind == "mixed" or kind.startswith("lit_") and kind != "lit_glass":
            transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
            if kind == "lit_tint" or kind in RIPPLES:
                transparent.inputs["Color"].default_value = (*TINT, 1)
            light_path = nt.nodes.new("ShaderNodeLightPath")
            mix = nt.nodes.new("ShaderNodeMixShader")
            first, second = (transparent, glass) if kind == "lit_reversed" else (glass, transparent)
            nt.links.new(light_path.outputs["Is Shadow Ray"], mix.inputs["Fac"])
            nt.links.new(first.outputs["BSDF"], mix.inputs[1])
            nt.links.new(second.outputs["BSDF"], mix.inputs[2])
            nt.links.new(mix.outputs["Shader"], outnode.inputs["Surface"])
        else:
            nt.links.new(glass.outputs["BSDF"], outnode.inputs["Surface"])
    if kind in ("mixed", "volume"):
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = (0.18, 0.72, 0.82, 1)
        vol.inputs["Density"].default_value = 0.35
        nt.links.new(vol.outputs["Volume"], outnode.inputs["Volume"])
    if kind in ("lit_volume", "lit_scatter", "lit_wavy"):
        density = max(ABSORB)
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = (*[1 - a / density for a in ABSORB], 1)
        vol.inputs["Density"].default_value = density
        if kind == "lit_scatter":
            density_s = max(SCATTER)
            scatter = nt.nodes.new("ShaderNodeVolumeScatter")
            scatter.phase = "DRAINE"
            scatter.inputs["Color"].default_value = (*[s / density_s for s in SCATTER], 1)
            scatter.inputs["Density"].default_value = density_s
            scatter.inputs["Anisotropy"].default_value = PHASE_G
            scatter.inputs["Alpha"].default_value = PHASE_ALPHA
            add = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(vol.outputs[0], add.inputs[0])
            nt.links.new(scatter.outputs[0], add.inputs[1])
            nt.links.new(add.outputs[0], outnode.inputs["Volume"])
        else:
            nt.links.new(vol.outputs["Volume"], outnode.inputs["Volume"])
    if kind == "lit_coeffs":
        vol = nt.nodes.new("ShaderNodeVolumeCoefficients")
        vol.phase = "DRAINE"
        vol.inputs["Absorption Coefficients"].default_value = ABSORB
        vol.inputs["Scatter Coefficients"].default_value = SCATTER
        vol.inputs["Anisotropy"].default_value = PHASE_G
        vol.inputs["Alpha"].default_value = PHASE_ALPHA
        vol.inputs["Emission Coefficients"].default_value = (0, 0, 0)
        nt.links.new(vol.outputs["Volume"], outnode.inputs["Volume"])
    return m


def write_mask(scene, water, path):
    """First camera-ray hit per pixel center, from Blender's own ray cast."""
    cam = scene.camera
    dg = bpy.context.evaluated_depsgraph_get()
    frame = cam.data.view_frame(scene=scene)   # top right, bottom right, bottom left, top left
    m = cam.matrix_world
    rows = []
    for y in range(SIZE):
        row = ""
        for x in range(SIZE):
            u, v = (x + 0.5) / SIZE, (y + 0.5) / SIZE
            p = frame[3].lerp(frame[0], u).lerp(frame[2].lerp(frame[1], u), v)
            hit, _, _, _, ob, _ = scene.ray_cast(dg, m.translation, (m.to_3x3() @ p).normalized())
            row += "w" if hit and ob.name == water.name else "f" if hit and ob.name == "Lit floor" else "."
        rows.append(row)
    path.write_text(json.dumps(rows) + "\n")


def render_and_export(kind):
    if kind in RIPPLES:
        scene, water = ripple_setup()
    else:
        scene, water = lit_setup(kind) if kind.startswith("lit_") else setup()
    if kind in ("many_interiors", "volume_overflow"):
        # The visible slab and its off-camera copies must not displace the foreground volume.
        water.data.materials.append(water_material("mixed"))
        for i in range(32 if kind == "volume_overflow" else 15):
            copy = water.copy()
            copy.location.x = 10 + 3 * i
            scene.collection.objects.link(copy)
        foreground = slab(1.6, 0.8)
        foreground.dimensions = (10, 10, 0.8)
        fog = water_material("volume")
        fog.node_tree.nodes["Volume Absorption"].inputs["Density"].default_value = 3
        foreground.data.materials.append(fog)
        if kind == "volume_overflow":
            # One extra of each kind exercises both warnings in a single export.
            for i in range(16):
                copy = foreground.copy()
                copy.location.x = -12 * (i + 1)
                scene.collection.objects.link(copy)
            bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{kind}.blend"))
            return
    else:
        water.data.materials.append(water_material(kind))
    scene.render.filepath = str(out / f"{kind}.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    pixels = list(image.pixels[:])
    w, h = image.size
    pfm = out / f"{kind}.pfm"
    with pfm.open("wb") as f:
        f.write(f"PF\n{w} {h}\n-1\n".encode())
        f.write(struct.pack("<" + "f" * (w * h * 3), *[
            pixels[4 * (y * w + x) + c] for y in range(h) for x in range(w) for c in range(3)
        ]))
    image.user_clear()
    image.filepath = ""
    bpy.data.images.remove(image)
    write_mask(scene, water, out / f"{kind}.mask.json")
    blend = out / f"{kind}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))


for case in args[1:] or CASES:
    if case not in CASES:
        raise SystemExit(f"unknown case {case}; expected one of {', '.join(CASES)}")
    render_and_export(case)
