"""Generate public Blender fixtures with linear, full-float Cycles references."""

from pathlib import Path
import struct
import sys

import bpy

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out.mkdir(exist_ok=True, parents=True)


def generate(name, bounces=0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.seed = 451
    scene.cycles.samples = 4096
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
    scene.cycles.volume_bounces = bounces
    scene.render.resolution_x = scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (.5, .75, 1, 1)
    background.inputs["Strength"].default_value = 1.25
    scene.world.cycles_visibility.camera = name != "nocamera"
    scene.world.cycles_visibility.scatter = name != "novolume"

    bpy.ops.object.camera_add(location=(0, 0, 3))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 120

    bpy.ops.mesh.primitive_cube_add(size=2)
    fog = bpy.data.materials.new("Fog")
    bpy.context.object.data.materials.append(fog)
    fog.use_nodes = True
    tree = fog.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    coeff = tree.nodes.new("ShaderNodeVolumeCoefficients")
    coeff.phase = "HENYEY_GREENSTEIN"
    coeff.inputs["Anisotropy"].default_value = 0
    coeff.inputs["Emission Coefficients"].default_value = (0, 0, 0)
    coeff.inputs["Absorption Coefficients"].default_value = (0, .5, 2)
    coeff.inputs["Scatter Coefficients"].default_value = (.6, .6, .6)
    tree.links.new(coeff.outputs[0], output.inputs["Volume"])

    if name == "blocked":
        # This opaque absorber cuts off the direct background and much of the lower hemisphere.
        bpy.ops.mesh.primitive_plane_add(size=16, location=(0, 0, -1.25))
        black = bpy.data.materials.new("Black")
        bpy.context.object.data.materials.append(black)
        black.use_nodes = True
        tree = black.node_tree
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Color"].default_value = (0, 0, 0, 1)
        tree.links.new(diffuse.outputs[0], tree.nodes["Material Output"].inputs["Surface"])

    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{name}.blend"))
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(out / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
    with (out / f"{name}.pfm").open("wb") as file:
        file.write(b"PF\n16 16\n-1\n")
        file.write(struct.pack("<768f", *(v for i, v in enumerate(pixels) if i % 4 != 3)))


generate("single")
generate("double", 1)
generate("multiple", 6)
generate("nocamera")
generate("novolume")
generate("blocked")
