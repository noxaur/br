"""Create packed, asymmetric HDR skies and full-float Cycles references."""
from math import pi
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector

root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
root.mkdir(parents=True, exist_ok=True)


def generate(name, direction):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.seed = 361
    subject = name.removeprefix("rotated-")
    scene.cycles.samples = 4096 if subject in ("fog", "floor") else 512
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0
    scene.cycles.volume_bounces = 0
    scene.render.resolution_x = scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Atlas")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    background = tree.nodes["Background"]
    background.inputs["Strength"].default_value = 1.5
    scene.world.cycles_visibility.camera = subject not in ("fog", "floor", "metal")
    scene.world.cycles_visibility.scatter = name != "absorb"

    # Longitude ramp in red, latitude ramp in green, non-separable blue.
    source = bpy.data.images.new("atlas", width=8, height=4, float_buffer=True)
    source.pixels[:] = [c for y in range(4) for x in range(8)
                       for c in (x / 4, y / 4, ((x + 3*y) % 5) / 4, 1)]
    source.filepath_raw = str(root / "atlas.exr")
    source.file_format = "OPEN_EXR"
    source.save()
    env = tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(source.filepath_raw)
    env.image.pack()
    Path(source.filepath_raw).unlink()
    tree.links.new(env.outputs["Color"], background.inputs["Color"])
    if name == "mirror":
        env.projection = "MIRROR_BALL"
    if name in ("generated", "identity", "point", "vector", "texture", "normal",
                "linked", "wrong-input") or name.startswith("rotated-"):
        coords = tree.nodes.new("ShaderNodeTexCoord")
        vector = coords.outputs["Object" if name == "wrong-input" else "Generated"]
        if name != "generated":
            mapping = tree.nodes.new("ShaderNodeMapping")
            tree.links.new(vector, mapping.inputs["Vector"])
            vector = mapping.outputs["Vector"]
            if name.startswith("rotated-"):
                mapping.inputs["Rotation"].default_value = (0, pi/2, 0)
            elif name == "linked":
                tree.links.new(coords.outputs["Normal"], mapping.inputs["Rotation"])
            elif name in ("point", "vector", "normal", "texture"):
                mapping.vector_type = name.upper()
                mapping.inputs["Rotation"].default_value = (.35, -.87, 1.26)
                mapping.inputs["Scale"].default_value = (-.65, 1.4, .8)
                if name in ("point", "texture"):
                    mapping.inputs["Location"].default_value = (.4, -.25, .3)
        tree.links.new(vector, env.inputs["Vector"])
    if name == "strength":
        value = tree.nodes.new("ShaderNodeValue")
        value.outputs[0].default_value = .625
        tree.links.new(value.outputs[0], background.inputs["Strength"])
    if name == "varying-strength":
        coords = tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(coords.outputs["Generated"], background.inputs["Strength"])

    bpy.ops.object.camera_add(location=(0, 0, 3))
    scene.camera = bpy.context.object
    scene.camera.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.lens = 120 if subject in ("fog", "absorb", "floor", "metal") else 28

    if subject in ("fog", "absorb"):
        bpy.ops.mesh.primitive_cube_add(size=2)
        material = bpy.data.materials.new("Mist")
        bpy.context.object.data.materials.append(material)
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        coeff = tree.nodes.new("ShaderNodeVolumeCoefficients")
        coeff.phase = "HENYEY_GREENSTEIN"
        coeff.inputs["Anisotropy"].default_value = .55
        coeff.inputs["Emission Coefficients"].default_value = (0, 0, 0)
        coeff.inputs["Absorption Coefficients"].default_value = (0, .1, .2)
        coeff.inputs["Scatter Coefficients"].default_value = (.45, .45, .45)
        tree.links.new(coeff.outputs[0], output.inputs["Volume"])
    if subject in ("floor", "metal"):
        bpy.ops.mesh.primitive_plane_add(size=8)
        material = bpy.data.materials.new("Floor")
        bpy.context.object.data.materials.append(material)
        material.use_nodes = True
        tree = material.node_tree
        if subject == "metal":
            shader = tree.nodes["Principled BSDF"]
            shader.inputs["Base Color"].default_value = (.5, .75, 1, 1)
            shader.inputs["Metallic"].default_value = 1
            shader.inputs["Roughness"].default_value = 0
        else:
            diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
            diffuse.inputs["Color"].default_value = (.5, .75, 1, 1)
            tree.links.new(diffuse.outputs[0], tree.nodes["Material Output"].inputs["Surface"])

    bpy.ops.wm.save_as_mainfile(filepath=str(root / f"{name}.blend"))
    if name in ("linked", "wrong-input", "mirror", "varying-strength"):
        # Keep the fallback controls with an unavailable mesh attribute,
        # and render the original graph independently against live Cycles.
        attr = tree.nodes.new("ShaderNodeAttribute")
        target = background.inputs["Strength"] if name == "varying-strength" else env.inputs["Vector"]
        original = target.links[0].from_socket if target.is_linked else None
        link = tree.links.new(attr.outputs["Vector"], target)
        bpy.ops.wm.save_as_mainfile(filepath=str(root / f"unsupported-{name}.blend"))
        tree.links.remove(link)
        if original:
            tree.links.new(original, target)
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(root / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
    with (root / f"{name}.pfm").open("wb") as file:
        file.write(b"PF\n16 16\n-1\n")
        file.write(struct.pack("<768f", *(v for i, v in enumerate(pixels) if i % 4 != 3)))


generate("seam", (-1, 0, 0))
generate("east", (0, 1, 0))
generate("north", (0, 0, 1))
for case in ("south", "floor", "fog", "absorb", "rotated-floor", "rotated-fog", "rotated-metal",
             "linked", "wrong-input", "mirror", "strength", "varying-strength"):
    generate(case, (0, 0, -1))
for case in ("generated", "identity", "point", "vector", "texture", "normal"):
    generate(case, (1, -.4, .7))
