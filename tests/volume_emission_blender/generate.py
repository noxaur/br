"""Generate synthetic Volume Coefficients slabs, including linear Cycles references.

blender -b --factory-startup --python-exit-code 1 -P tests/volume_emission_blender/generate.py -- DIR
"""
from pathlib import Path
import struct
import sys

import bpy

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out.mkdir(parents=True, exist_ok=True)
zero = (0, 0, 0)


def coefficients(tree, emission, absorption=zero, scatter=zero):
    node = tree.nodes.new("ShaderNodeVolumeCoefficients")
    node.phase = "HENYEY_GREENSTEIN"
    node.inputs["Emission Coefficients"].default_value = emission
    node.inputs["Absorption Coefficients"].default_value = absorption
    node.inputs["Scatter Coefficients"].default_value = scatter
    node.inputs["Anisotropy"].default_value = 0
    return node


def generate(case):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 512 if case in ("glass", "scatter", "indirect", "linked") else 32
    kind, _, order = case.rpartition("_")
    if kind or case in ("single", "double"):
        scene.cycles.samples = 4096
    scene.cycles.seed = 43
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
    # In Blender 5.3 the first scattered ray still integrates emission at the bounce
    # limit. Zero gives one scattering event (mean RGB .2392/.6011/.5942, matching
    # single-scatter integration). One includes a second event (.2518/.6206/.6002).
    scene.cycles.volume_bounces = {"single": 0, "double": 1}.get(order, 6)
    scene.render.resolution_x = scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Dark")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
    bpy.ops.object.camera_add(location=(0, 0, 3))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 120  # Every primary ray crosses both faces of the two-unit slab.
    bpy.ops.mesh.primitive_cube_add(size=2)
    mat = bpy.data.materials.new("Slab")
    bpy.context.object.data.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    absorption = zero if case == "clear" else (0, .5, 2)
    scatter = (.3, .3, .3) if case in ("single", "double", "indirect") else zero
    emission = zero if case == "dark" else (.125, .5, 1.25)
    if case == "scatter":
        # Red scatters but has no source. Green and blue emit but cannot scatter.
        scatter, emission = (.3, 0, 0), (0, .5, 1.25)
    if kind:
        scatter, emission = (.6, .6, .6), zero
        if kind in ("mesh", "hidden"):
            bpy.ops.mesh.primitive_plane_add(size=2, location=(2, 0, 0), rotation=(0, -1.57079632679, 0))
            panel = bpy.context.object
            panel.visible_volume_scatter = kind != "hidden"
            lamp = bpy.data.materials.new("Emitter")
            panel.data.materials.append(lamp)
            lamp.use_nodes = True
            nodes = lamp.node_tree.nodes
            source = nodes.new("ShaderNodeEmission")
            source.inputs["Strength"].default_value = 2
            lamp.node_tree.links.new(source.outputs[0], nodes["Material Output"].inputs["Surface"])
        else:
            bpy.ops.object.light_add(type={"disk": "POINT", "cone": "SUN"}.get(kind, kind.upper()), location=(2, 0, 2))
            light = bpy.context.object.data
            if kind in ("point", "disk"):
                light.energy = 128
                light.shadow_soft_size = .45 if kind == "disk" else 0
            else:
                light.energy = 2
                light.angle = .3 if kind == "cone" else 0
    volume = coefficients(tree, emission, absorption, scatter)
    if case == "add":
        other = coefficients(tree, (.25, .125, 0), (.5, .5, 0))
        add = tree.nodes.new("ShaderNodeAddShader")
        tree.links.new(volume.outputs[0], add.inputs[0])
        tree.links.new(other.outputs[0], add.inputs[1])
        volume = add
    if case == "glass":
        glass = tree.nodes.new("ShaderNodeBsdfGlass")
        glass.inputs["Roughness"].default_value = 0
        glass.inputs["IOR"].default_value = 1.5
        tree.links.new(glass.outputs[0], output.inputs["Surface"])
    if case == "linked":
        noise = tree.nodes.new("ShaderNodeTexNoise")
        tree.links.new(noise.outputs["Color"], volume.inputs["Emission Coefficients"])
    tree.links.new(volume.outputs[0], output.inputs["Volume"])
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{case}.blend"))
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(out / f"{case}.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    pixels = image.pixels[:]
    with (out / f"{case}.pfm").open("wb") as file:
        file.write(b"PF\n16 16\n-1\n")
        file.write(struct.pack("<768f", *(v for i, v in enumerate(pixels) if i % 4 != 3)))


for name in ("clear", "absorb", "add", "glass", "scatter", "single", "double", "indirect", "dark", "linked"):
    generate(name)
generate("hidden_single")
for source in ("point", "sun", "mesh", "disk", "cone"):
    for order in ("single", "double", "indirect"):
        generate(f"{source}_{order}")
