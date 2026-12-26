#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Live Blender scenes for Cycles parity: build, render with Cycles, export, render with br, compare.

  python3 tests/cycles_live.py build/br [--blender blender] [--only TEXT] [--keep DIR] [--seed N] [--list]
  python3 tests/cycles_live.py build/br --replay DIR [--only TEXT]

Each case builds a small public scene in Blender 5.3 (factory settings), renders it with Cycles on the CPU,
exports it with tools/export_blender.py and renders the export through the br CLI. Only observable outputs are
compared: exporter warnings, records and linear images. Images are compared as means over 4 x 4 pixel blocks;
a block passes when |br - Cycles| <= abs + rel |Cycles|, with the tolerances of the case. A failure keeps the
.blend, the export, both images and a replay line under build/blackbox-failures/.

Run as `blender -b --factory-startup -P tests/cycles_live.py -- DIR CASE` to build one case.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZE = 32
CASES = {}


def case(samples=1024, spp=None, depth=6, size=SIZE, abs_tol=.02, rel_tol=.06, warn=None, records=(),
         absent=(), open=None, step=4):
    """Register a scene builder. warn: required warning text; records: required record prefixes; absent:
    record prefixes that must not be exported. open: the backlog id of a known difference
    (docs/cycles-correctness.md); the case is reported OPEN and fails only with --strict, or FIXED when it
    matches."""
    def register(build):
        CASES[build.__name__.replace("_", "-")] = dict(build=build, samples=samples, spp=spp or samples,
                                                       depth=depth, size=size, abs=abs_tol, rel=rel_tol,
                                                       warn=warn, records=records, absent=absent, open=open,
                                                       step=step)
        return build
    return register


# ---------------------------------------------------------------- scene helpers (run inside Blender)

def setup(depth, size, samples, seed):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.device = "CPU"
    cy.seed, cy.samples = seed, samples
    cy.use_denoising = cy.use_adaptive_sampling = False
    cy.pixel_filter_type = "BOX"
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = depth - 1
    cy.blur_glossy = 0
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    world(0, 0, 0)
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 50
    return scene


def world(r, g, b, strength=1.):
    import bpy
    node = bpy.context.scene.world.node_tree.nodes["Background"]
    node.inputs["Color"].default_value = (r, g, b, 1)
    node.inputs["Strength"].default_value = strength


def material(ob, kind="Principled", **inputs):
    """A material whose Surface is one node of type ShaderNode<kind>, its inputs set by name."""
    import bpy
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    node = tree.nodes.new("ShaderNodeBsdfPrincipled" if kind == "Principled" else "ShaderNode" + kind)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(node.outputs[0], out.inputs["Surface"])
    for name, value in inputs.items():
        socket = node.inputs[name.replace("_", " ")]
        socket.default_value = (*value, 1) if isinstance(value, tuple) and len(value) == 3 else value
    ob.data.materials.append(mat)
    return node


def plane(size=4., location=(0, 0, 0), rotation=(0, 0, 0)):
    import bpy
    bpy.ops.mesh.primitive_plane_add(size=size, location=location, rotation=rotation)
    return bpy.context.object


def lamp(kind, location=(0, 0, 3), energy=100., **props):
    import bpy
    bpy.ops.object.light_add(type=kind, location=location)
    ob = bpy.context.object
    ob.data.energy = energy
    for key, value in props.items():
        setattr(ob.data.cycles if key in ("is_portal", "max_bounces") else ob.data, key, value)
    return ob


def graph(ob, name="Graph"):
    """An empty node material on ob; returns (tree, output node)."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    ob.data.materials.append(mat)
    return tree, out


def node(tree, kind, **inputs):
    n = tree.nodes.new("ShaderNode" + kind)
    for key, value in inputs.items():
        if key.startswith("_"):
            setattr(n, key[1:], value)
            continue
        socket = n.inputs[key.replace("_", " ")]
        socket.default_value = (*value, 1) if isinstance(value, tuple) and len(value) == 3 and \
            socket.type == "RGBA" else value
    return n


def link(tree, a, b, out=0, into=0):
    tree.links.new(a.outputs[out], b.inputs[into])


def sphere(radius=1., location=(0, 0, 0), subdivisions=4, smooth=True):
    import bpy
    bpy.ops.mesh.primitive_ico_sphere_add(radius=radius, location=location, subdivisions=subdivisions)
    if smooth:
        bpy.ops.object.shade_smooth()
    return bpy.context.object


# ---------------------------------------------------------------- cases

@case(records=("clip_end",))
def clip_end():
    """kernel/camera/camera.h: camera rays end at camera depth Clip End (#57). The far plane is beyond the
    clip, the near one in front of it, and the world shows behind the clipped plane."""
    import bpy
    world(.2, .3, .5)
    material(plane(3, (0, 0, 0)), "Emission", Color=(1, .6, .2), Strength=1.)
    material(plane(1.2, (.4, .2, 2)), "Emission", Color=(.2, .9, .4), Strength=1.)
    bpy.context.scene.camera.data.clip_end = 4.


@case(absent=("area ", "ellipse "))
def portal_light():
    """scene/light.cpp: a portal light adds nothing; it only guides world sampling (B15)."""
    world(.8, .8, .8)
    material(plane(4), "BsdfDiffuse", Color=(.7, .7, .7))
    lamp("AREA", (0, 0, 2), 50., size=1., is_portal=True)


@case(records=("point ",))
def cast_shadow_off():
    """scene/light.cpp: Cast Shadow off sends no shadow ray, so the floor under a blocker is lit (B15)."""
    world(0, 0, 0)
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    material(plane(1.5, (0, 0, 1)), "BsdfDiffuse", Color=(.8, .2, .2))
    lamp("POINT", (0, 0, 2.5), 300., shadow_soft_size=0., use_shadow=False)
    lamp("POINT", (1.5, 1., 2.5), 100., shadow_soft_size=0.)


@case(depth=4, samples=2048, abs_tol=.01, rel_tol=.08)
def light_max_bounces():
    """kernel/light/light.h: with Max Bounces 0 an area light is sampled only at the first hit, so the room
    beyond it keeps only BSDF-sampled hits of the lamp (B15)."""
    import bpy
    world(0, 0, 0)
    bpy.context.scene.camera.location = (0, 0, 2.2)
    bpy.context.scene.camera.data.lens = 18
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    material(plane(6, (0, 0, 3), (math.pi, 0, 0)), "BsdfDiffuse", Color=(.6, .7, .8))
    lamp("AREA", (.5, 0, 2.9), 200., size=.8, max_bounces=0)
    lamp("AREA", (-.8, .3, 2.9), 60., size=.5, max_bounces=1)


@case(records=("spot ",), samples=512, abs_tol=.03, rel_tol=.06)
def spot_camera():
    """kernel/light/spot.h: camera rays see a spot light of nonzero radius, its radiance masked by the cone,
    one spot facing the camera and one tilted into its blend (B15)."""
    world(.05, .05, .05)
    material(plane(6), "BsdfDiffuse", Color=(.5, .5, .5))
    lamp("SPOT", (-.5, 0, 1.5), 40., shadow_soft_size=.25, spot_size=math.radians(70), spot_blend=.3)
    import bpy
    bpy.context.object.rotation_euler = (math.pi, 0, 0)
    bpy.context.object.visible_camera = True
    lamp("SPOT", (.6, .2, 1.5), 40., shadow_soft_size=.2, spot_size=math.radians(70), spot_blend=.6)
    bpy.context.object.rotation_euler = (math.pi - math.radians(28), 0, 0)
    bpy.context.object.visible_camera = True


@case(depth=5, samples=2048, abs_tol=.015, rel_tol=.1)
def mixed_multiscatter_caustics():
    """kernel/svm/closure.h: with Reflective Caustics off, a Mix of Multiscatter GGX Glossy and Diffuse drops
    its glossy part after a diffuse bounce, so the floor sees the ceiling's diffuse half only (#12, B1)."""
    import bpy
    bpy.context.scene.cycles.caustics_reflective = False
    bpy.context.scene.camera.location = (0, 0, 1.9)
    bpy.context.scene.camera.data.lens = 18
    material(plane(8), "BsdfDiffuse", Color=(.9, .9, .9))
    ceiling = plane(8, (0, 0, 2), (math.pi, 0, 0))
    tree, out = graph(ceiling)
    glossy = node(tree, "BsdfAnisotropic", Color=(.9, .7, .5), Roughness=.35, _distribution="MULTI_GGX")
    diffuse = node(tree, "BsdfDiffuse", Color=(.4, .5, .6))
    mix = node(tree, "MixShader", Fac=.5)
    link(tree, glossy, mix, 0, 1)
    link(tree, diffuse, mix, 0, 2)
    link(tree, mix, out)
    lamp("POINT", (0, 0, 1.2), 60., shadow_soft_size=0.)
    bpy.context.object.visible_diffuse = False


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def bump_metal_glass_mix():
    """Independent Bump normals on the two halves of a metal/glass Mix (#14)."""
    world(.6, .7, .9)
    material(plane(8, (0, 0, -1.2)), "BsdfDiffuse", Color=(.5, .45, .4))
    ob = sphere(1.)
    tree, out = graph(ob)
    metal = node(tree, "BsdfPrincipled", Base_Color=(.9, .6, .3), Metallic=1., Roughness=.25)
    glass = node(tree, "BsdfGlass", Color=(.8, .9, 1.), Roughness=0., IOR=1.45)
    for target, scale in ((metal, 6.), (glass, 13.)):
        noise = node(tree, "TexNoise", Scale=scale, Detail=2.)
        bump = node(tree, "Bump", Strength=.4, Distance=.05)
        link(tree, noise, bump, 0, "Height")
        link(tree, bump, target, 0, "Normal")
    mix = node(tree, "MixShader", Fac=.45)
    link(tree, metal, mix, 0, 1)
    link(tree, glass, mix, 0, 2)
    link(tree, mix, out)


@case(samples=128, abs_tol=.008, rel_tol=.015)
def subdivision_generated():
    """The limit positions of a subdivided quad differ from a linear corner field."""
    import bpy
    ob = plane(4)
    mod = ob.modifiers.new("Round corners", "SUBSURF")
    mod.levels = mod.render_levels = 4
    tree, out = graph(ob)
    coord = node(tree, "TexCoord")
    emit = node(tree, "Emission", Strength=1.)
    link(tree, coord, emit, "Generated", "Color")
    link(tree, emit, out)


@case(samples=128, abs_tol=.008, rel_tol=.015)
def subdivision_generated_linked():
    """The same quad in a read-only library cannot acquire a rest attribute."""
    import bpy
    subdivision_generated()
    ob = bpy.context.object
    name = ob.name
    root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    path = str(root / "subdivision-generated-library.blend")
    bpy.data.libraries.write(path, {ob})
    bpy.data.objects.remove(ob, do_unlink=True)
    with bpy.data.libraries.load(path, link=True) as (_, library):
        library.objects = [name]
    bpy.context.scene.collection.objects.link(library.objects[0])


@case(samples=128, abs_tol=.008, rel_tol=.015)
def subdivision_generated_height():
    """Read back the actual displacement from the geometry position."""
    ob = plane(4)
    mod = ob.modifiers.new("Round corners", "SUBSURF")
    mod.levels = mod.render_levels = 4
    tree, out = graph(ob)
    ob.active_material.displacement_method = "DISPLACEMENT"
    height = node(tree, "SeparateXYZ")
    link(tree, node(tree, "TexCoord"), height, "Generated", 0)
    move = node(tree, "Displacement", Scale=1., Midlevel=0.)
    link(tree, height, move, "X", "Height")
    link(tree, move, out, 0, "Displacement")
    xyz = node(tree, "SeparateXYZ")
    link(tree, node(tree, "NewGeometry"), xyz, "Position", 0)
    emit = node(tree, "Emission", Color=(1., 1., 1.))
    link(tree, xyz, emit, "Z", "Strength")
    link(tree, emit, out)


@case(samples=512, abs_tol=.02, rel_tol=.06)
def wireframe_grazing():
    """svm/wireframe.h: a pixel-size Wireframe on a plane seen at a grazing angle (#18)."""
    import bpy
    world(.1, .1, .1)
    ob = plane(4, (0, 0, 0), (math.radians(78), 0, 0))
    bpy.ops.object.modifier_add(type="SUBSURF")
    ob.modifiers[0].subdivision_type = "SIMPLE"
    ob.modifiers[0].levels = ob.modifiers[0].render_levels = 3
    tree, out = graph(ob)
    wire = node(tree, "Wireframe", Size=1.5, _use_pixel_size=True)
    emit = node(tree, "Emission", Strength=1.)
    ramp = node(tree, "MixRGB", Color1=(.05, .1, .2), Color2=(1., .8, .3))
    link(tree, wire, ramp, 0, "Fac")
    link(tree, ramp, emit, 0, "Color")
    link(tree, emit, out)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def coat_normal():
    """Principled Coat Normal linked to its own Bump, independent of the base normal (#20)."""
    world(.8, .85, .9)
    ob = sphere(1.2)
    tree, out = graph(ob)
    bsdf = node(tree, "BsdfPrincipled", Base_Color=(.2, .4, .8), Roughness=.5, Coat_Weight=1., Coat_Roughness=.05)
    noise = node(tree, "TexNoise", Scale=9., Detail=1.)
    bump = node(tree, "Bump", Strength=.6, Distance=.05)
    link(tree, noise, bump, 0, "Height")
    link(tree, bump, bsdf, 0, "Coat Normal")
    link(tree, bsdf, out)
    lamp("POINT", (2, -2, 3), 400., shadow_soft_size=.3)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def coat_tint_grazing():
    """A linked Coat Tint on rough metal seen at grazing angles (#21)."""
    import bpy
    world(.9, .9, .9)
    bpy.context.scene.camera.location = (0, -4.6, 1.2)
    bpy.context.scene.camera.rotation_euler = (math.radians(78), 0, 0)
    ob = plane(10, (0, 0, 0))
    tree, out = graph(ob)
    bsdf = node(tree, "BsdfPrincipled", Base_Color=(.9, .9, .9), Metallic=1., Roughness=.6, Coat_Weight=1.,
                Coat_Roughness=.1, Coat_IOR=1.6)
    tint = node(tree, "TexChecker", Color1=(.9, .3, .2), Color2=(.2, .5, .9), Scale=4.)
    link(tree, tint, bsdf, 0, "Coat Tint")
    link(tree, bsdf, out)


@case(depth=5, samples=2048, abs_tol=.015, rel_tol=.08)
def steel_coat_indirect():
    """Textured coated steel lit only by light bounced off a diffuse wall (#22)."""
    import bpy
    bpy.context.scene.camera.location = (0, -3, 2.5)
    bpy.context.scene.camera.rotation_euler = (math.radians(50), 0, 0)
    ob = plane(4)
    tree, out = graph(ob)
    bsdf = node(tree, "BsdfPrincipled", Metallic=1., Roughness=.35, Coat_Weight=.8, Coat_Roughness=.1)
    checker = node(tree, "TexChecker", Color1=(.75, .75, .78), Color2=(.45, .46, .5), Scale=5.)
    link(tree, checker, bsdf, 0, "Base Color")
    link(tree, bsdf, out)
    material(plane(4, (0, 2, 1.5), (math.radians(90), 0, 0)), "BsdfDiffuse", Color=(.9, .85, .8))
    lamp("SPOT", (0, -1, 3), 600., shadow_soft_size=.1, spot_size=math.radians(30))
    bpy.context.object.rotation_euler = (math.radians(50), 0, 0)
    bpy.context.object.visible_glossy = False


@case(depth=6, samples=2048, abs_tol=.015, rel_tol=.08)
def mixed_bounce_limits():
    """Separate Diffuse 1 and Glossy 3 limits on a Mix of Diffuse and Glossy in a closed box (#23)."""
    import bpy
    cy = bpy.context.scene.cycles
    cy.diffuse_bounces, cy.glossy_bounces = 1, 3
    bpy.context.scene.camera.location = (0, 0, 1.5)
    bpy.context.scene.camera.data.lens = 16
    for loc, rot in (((0, 0, 0), (0, 0, 0)), ((0, 0, 2), (math.pi, 0, 0)), ((1, 0, 1), (0, -math.pi / 2, 0)),
                     ((-1, 0, 1), (0, math.pi / 2, 0)), ((0, 1, 1), (math.pi / 2, 0, 0)),
                     ((0, -1, 1), (-math.pi / 2, 0, 0))):
        ob = plane(2, loc, rot)
        tree, out = graph(ob)
        mix = node(tree, "MixShader", Fac=.4)
        link(tree, node(tree, "BsdfDiffuse", Color=(.8, .8, .8)), mix, 0, 1)
        link(tree, node(tree, "BsdfAnisotropic", Color=(.8, .8, .8), Roughness=.3), mix, 0, 2)
        link(tree, mix, out)
    lamp("POINT", (.3, .2, 1.6), 30., shadow_soft_size=0.)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def mapped_sky_mixed():
    """A mixed Diffuse and Glossy sphere under a rotated environment texture (#24)."""
    import bpy
    tree = bpy.context.scene.world.node_tree
    background = tree.nodes["Background"]
    gradient = tree.nodes.new("ShaderNodeTexGradient")
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (.4, 0, .9)
    coord = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    tree.links.new(mapping.outputs[0], gradient.inputs["Vector"])
    tree.links.new(gradient.outputs["Color"], background.inputs["Color"])
    ob = sphere(1.3)
    t, out = graph(ob)
    mix = node(t, "MixShader", Fac=.5)
    link(t, node(t, "BsdfDiffuse", Color=(.8, .6, .4)), mix, 0, 1)
    link(t, node(t, "BsdfAnisotropic", Color=(.8, .8, .8), Roughness=.2), mix, 0, 2)
    link(t, mix, out)


def ao_witness(local=False, inside=False, shadow=True):
    import bpy
    world(1, 1, 1)
    bpy.ops.mesh.primitive_cube_add(size=1.6, location=(0, 0, .8))
    bpy.context.object.visible_shadow = shadow
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    ob = plane(6, (0, 0, .001))
    ob.data.materials.clear()
    tree, out = graph(ob)
    ao = node(tree, "AmbientOcclusion", Distance=1.5, _samples=16)
    ao.only_local = local
    ao.inside = inside
    emit = node(tree, "Emission", Strength=1.)
    link(tree, ao, emit, "AO", "Color")
    link(tree, emit, out)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def ao_coarse_mesh():
    """Per-hit Ambient Occlusion on a coarse low-poly mesh (#27)."""
    ao_witness()


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def ao_local():
    """Local occlusion ignores a neighboring object."""
    ao_witness(local=True)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def ao_inside():
    """Inside occlusion sees the floor immediately below the shading point."""
    ao_witness(inside=True)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def ao_shadow():
    """A shadow-invisible cube cannot darken its surroundings."""
    ao_witness(shadow=False)


def query_ribbon(visible, field=None):
    import bpy
    scene = bpy.context.scene
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 2
    scene.cycles_curves.shape = "RIBBONS"
    hair = bpy.data.hair_curves.new("target")
    hair.add_curves([2])
    hair.attributes.new("radius", "FLOAT", "POINT")
    for i, point in enumerate(hair.points):
        point.position = (0, 4*i-2, -1)
        point.radius = .25
    color = hair.attributes.new("coat_color", "FLOAT_COLOR", "CURVE")
    color.data[0].color = (1, 0, 0, 1)
    target = bpy.data.objects.new("target", hair)
    target.visible_raycast = visible
    scene.collection.objects.link(target)
    tree, out = graph(target)
    diffuse = node(tree, "BsdfDiffuse")
    link(tree, node(tree, "Attribute", _attribute_name="coat_color"), diffuse, "Color", "Color")
    link(tree, diffuse, out)
    tree, out = graph(plane(4))
    ray = node(tree, "Raycast", Length=3.)
    # Start just below the receiver to isolate target visibility from
    # the receiver's own zero-distance intersections.
    origin = node(tree, "VectorMath", _operation="ADD")
    origin.inputs[1].default_value = (0, 0, -.01)
    link(tree, node(tree, "NewGeometry"), origin, "Position", 0)
    link(tree, origin, ray, 0, "Position")
    link(tree, node(tree, "CombineXYZ", Z=-1.), ray, 0, "Direction")
    emit = node(tree, "Emission")
    if field:
        ray.sample_attribute_items.new("RGBA", "sample")
        ray.inputs[3].default_value = field
    link(tree, ray, emit, 5 if field else "Is Hit", "Color")
    link(tree, emit, out)


@case(size=16, samples=64, abs_tol=.002, rel_tol=.01, records=("strand ",))
def query_ribbon_visible():
    """The ribbon below the receiver fills four columns."""
    query_ribbon(True)


@case(size=16, samples=64, abs_tol=.002, rel_tol=.01, records=("strand ",))
def query_ribbon_hidden():
    """Raycast visibility is independent of the target's camera visibility."""
    query_ribbon(False)


@case(size=16, samples=64, abs_tol=.002, rel_tol=.01, records=("strand ",))
def query_ribbon_missing():
    """A missing named field must not read the material's red channel."""
    query_ribbon(True, "probe")


@case(size=16, samples=64, abs_tol=.002, rel_tol=.01, records=("strand ",))
def query_ribbon_attribute():
    """A named hit attribute reads the red curve color."""
    query_ribbon(True, "coat_color")


def ao_ceiling(height, samples):
    import bpy
    bpy.context.scene.camera.data.type = "ORTHO"
    bpy.context.scene.camera.data.ortho_scale = 1
    plane(6, (0, 0, height)).visible_camera = False
    tree, out = graph(plane(6))
    ao = node(tree, "AmbientOcclusion", Distance=1., _samples=samples)
    emit = node(tree, "Emission")
    link(tree, ao, emit, "AO", "Color")
    link(tree, emit, out)


@case(size=8, samples=1024, abs_tol=.02, rel_tol=.06)
def ao_single_sample():
    """One cosine-weighted sample still spans the whole hemisphere."""
    ao_ceiling(.8, 1)


@case(size=8, samples=128, abs_tol=.002, rel_tol=.01)
def ao_close_blocker():
    """A separate blocker two micrometers away is not a self hit."""
    ao_ceiling(.000002, 16)


@case(depth=10, samples=2048, abs_tol=.02, rel_tol=.08)
def nested_absorbing_shells():
    """Glass inside glass, each with Volume Absorption, the outer Transmission Weight linked (#46)."""
    world(.9, .9, .9)
    material(plane(8, (0, 0, -1.3)), "BsdfDiffuse", Color=(.6, .6, .6))
    for radius, color, density in ((1.2, (.9, .5, .3), .3), (.6, (.3, .6, .9), .8)):
        ob = sphere(radius)
        tree, out = graph(ob)
        glass = node(tree, "BsdfPrincipled", Base_Color=(1, 1, 1), Roughness=0., IOR=1.4)
        if radius > 1:
            value = node(tree, "Value")
            value.outputs[0].default_value = .9
            link(tree, value, glass, 0, "Transmission Weight")
        else:
            glass.inputs["Transmission Weight"].default_value = 1.
        absorb = node(tree, "VolumeAbsorption", Color=color, Density=density)
        link(tree, glass, out)
        link(tree, absorb, out, 0, "Volume")


def glass_bump_width(blur):
    """Measure the footprint after GGX transmission via a signed bump normal."""
    import bpy
    bpy.context.scene.cycles.blur_glossy = blur
    glass = material(plane(12, (0, 0, 2)), "BsdfGlass", Color=(1., 1., 1.), Roughness=.45, IOR=1.45)
    glass.distribution = "GGX"
    tree, out = graph(plane(16))
    coord = node(tree, "TexCoord")
    noise = node(tree, "TexNoise", Scale=12., Detail=2.)
    link(tree, coord, noise, "Object", "Vector")
    bump = node(tree, "Bump", Strength=1., Distance=.15)
    link(tree, noise, bump, 0, "Height")
    emission = node(tree, "Emission", Strength=1.)
    link(tree, bump, emission, "Normal", "Color")
    link(tree, emission, out)


@case(samples=1024, depth=4)
def glass_bump_width_zero():
    """Filter Glossy off preserves the incoming ray spread through rough glass."""
    glass_bump_width(0.)


@case(samples=1024, depth=4)
def glass_bump_width_one():
    """At full strength the rough glass broadens the footprint on the second plane."""
    glass_bump_width(1.)


@case(depth=8, samples=1024, abs_tol=.02, rel_tol=.08)
def glass_noise_generated():
    """Layered glass with a Noise Bump on Generated coordinates (#47)."""
    world(.7, .8, .9)
    material(plane(8, (0, 0, -1)), "BsdfDiffuse", Color=(.7, .6, .5))
    ob = sphere(1.)
    tree, out = graph(ob)
    glass = node(tree, "BsdfGlass", Color=(.95, .95, 1.), Roughness=0., IOR=1.5)
    coord = node(tree, "TexCoord")
    noise = node(tree, "TexNoise", Scale=4., Detail=3.)
    tree.links.new(coord.outputs["Generated"], noise.inputs["Vector"])
    bump = node(tree, "Bump", Strength=.3, Distance=.05)
    link(tree, noise, bump, 0, "Height")
    link(tree, bump, glass, 0, "Normal")
    link(tree, glass, out)


def sediment_sheet(reverse=False, scatter=False):
    world(0., 0., 0.)
    material(plane(12, (0, 0, -1)), "Emission", Color=(1., 1., 1.), Strength=1.)
    tree, out = graph(plane(6, rotation=(math.pi if reverse else 0, 0, 0)))
    volume = node(tree, "VolumeScatter" if scatter else "VolumeAbsorption", Color=(0., .5, 1.), Density=1.)
    link(tree, volume, out, 0, "Volume")


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_sediment_front():
    sediment_sheet()


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_sediment_back():
    sediment_sheet(True)


@case(samples=8192, abs_tol=.02, rel_tol=.05)
def open_sediment_scatter():
    sediment_sheet(scatter=True)


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_sediment_zero_transparent():
    import bpy
    sediment_sheet()
    bpy.context.scene.cycles.transparent_max_bounces = 0


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_sediment_world():
    world(1., 1., 1.)
    tree, out = graph(plane(6))
    link(tree, node(tree, "VolumeAbsorption", Color=(0., .5, 1.), Density=1.), out, 0, "Volume")


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_sediment_two():
    sediment_sheet()
    tree, out = graph(plane(6, (0, 0, -.5)))
    link(tree, node(tree, "VolumeAbsorption", Color=(0., .5, 1.), Density=1.), out, 0, "Volume")


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_sediment_shadow():
    world(0., 0., 0.)
    material(plane(12, (0, 0, -1)), "BsdfDiffuse", Color=(1., 1., 1.))
    lamp("POINT", (0, 0, 2), 100.)
    tree, out = graph(plane(6))
    link(tree, node(tree, "VolumeAbsorption", Color=(0., .5, 1.), Density=1.), out, 0, "Volume")


@case(samples=8192, abs_tol=.02, rel_tol=.05)
def open_sediment_phase():
    world(0., 0., 0.)
    material(plane(12, (0, 0, -1)), "Emission", Color=(1., 1., 1.), Strength=1.)
    tree, out = graph(plane(6))
    volume = node(tree, "VolumeScatter", _phase="FOURNIER_FORAND", Color=(.5, .75, 1.),
                  Density=.3, IOR=3., Backscatter=.1)
    link(tree, volume, out, 0, "Volume")


@case(samples=256, abs_tol=.02, rel_tol=.05)
def open_water_field():
    _, tree, out, _ = absorbing_sheet()
    volume = node(tree, "VolumeCoefficients", _phase="FOURNIER_FORAND",
                  Scatter_Coefficients=(0., 0., 0.), Emission_Coefficients=(0., 0., 0.))
    position = node(tree, "NewGeometry")
    absolute = node(tree, "VectorMath", _operation="ABSOLUTE")
    link(tree, position, absolute, "Position", 0)
    link(tree, absolute, volume, 0, "Absorption Coefficients")
    link(tree, volume, out, 0, "Volume")


@case(samples=128, abs_tol=.015, rel_tol=.03, records=("boundary volume_sheet",))
def open_sediment_unused_slot():
    import bpy
    sediment_sheet()
    bpy.context.object.data.materials.append(bpy.data.materials.new("Unused"))


@case(samples=128, abs_tol=.015, rel_tol=.03, records=("boundary volume_sheet",))
def open_sediment_near():
    material(plane(12, (0, 0, -.00005)), "Emission", Color=(1., 1., 1.), Strength=1.)
    tree, out = graph(plane(6))
    link(tree, node(tree, "VolumeAbsorption", Color=(0., .5, 1.), Density=1.), out, 0, "Volume")


@case(samples=128, abs_tol=.015, rel_tol=.03, records=("boundary volume_sheet",))
def open_sediment_mirror():
    import bpy
    camera = bpy.context.scene.camera.data
    camera.type, camera.ortho_scale = "ORTHO", 2.
    material(plane(6, rotation=(0, math.pi/4, 0)), "Principled",
             Base_Color=(1., 1., 1.), Metallic=1., Roughness=0.)
    lamp("AREA", (4, 0, 0), 50., size=4.).rotation_euler.y = math.pi/2
    tree, out = graph(plane(6, (2, 0, 0), (0, math.pi/2, 0)))
    link(tree, node(tree, "VolumeAbsorption", Color=(0., .5, 1.), Density=1.), out, 0, "Volume")


@case(samples=256, abs_tol=.02, rel_tol=.05)
def open_water_distant():
    _, tree, out, _ = absorbing_sheet()
    volume = node(tree, "VolumeCoefficients", Scatter_Coefficients=(0., 0., 0.),
                  Emission_Coefficients=(0., 0., 0.))
    position = node(tree, "NewGeometry")
    square = node(tree, "VectorMath", _operation="MULTIPLY")
    for i in (0, 1):
        link(tree, position, square, "Position", i)
    link(tree, square, volume, 0, "Absorption Coefficients")
    link(tree, volume, out, 0, "Volume")
    material(plane(12, (0, 0, -10000)), "BsdfDiffuse", Color=(1., 1., 1.))


def absorbing_sheet(reverse=False, backdrop=True):
    world(1., 1., 1.)
    if backdrop:
        material(plane(12, (0, 0, -1)), "Emission", Color=(1., 1., 1.), Strength=1.)
    sheet = plane(6, rotation=(math.pi if reverse else 0, 0, 0))
    tree, out = graph(sheet)
    absorb = node(tree, "VolumeAbsorption", Color=(0., .5, 1.), Density=1.)
    link(tree, absorb, out, 0, "Volume")
    glass = node(tree, "BsdfGlass", Color=(1., 1., 1.), Roughness=0., IOR=1.)
    link(tree, glass, out)
    return sheet, tree, out, glass


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_mirror():
    sheet, *_ = absorbing_sheet()
    sheet.scale.x = -1


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_mixed():
    _, tree, out, glass = absorbing_sheet()
    mix = node(tree, "MixShader", Fac=.5)
    link(tree, glass, mix, 0, 1)
    link(tree, node(tree, "BsdfTransparent"), mix, 0, 2)
    link(tree, mix, out)


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_volume():
    import bpy
    absorbing_sheet(backdrop=False)
    world(0., 0., 0.)
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, -2), scale=(6, 6, 1))
    tree, out = graph(bpy.context.object)
    link(tree, node(tree, "VolumeCoefficients", Emission_Coefficients=(1., 1., 1.),
                         Scatter_Coefficients=(0., 0., 0.), Absorption_Coefficients=(0., 0., 0.)), out, 0, "Volume")


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_other_slot():
    import bpy
    sheet, *_ = absorbing_sheet()
    other = plane(2, (12, 0, 0))
    material(other, "BsdfDiffuse")
    sheet.select_set(True)
    bpy.context.view_layer.objects.active = sheet
    bpy.ops.object.join()


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_closed_component():
    import bpy
    sheet, *_ = absorbing_sheet()
    sheet.location.x = 12
    bpy.ops.mesh.primitive_cube_add(size=4, location=(0, 0, 5))
    bpy.context.object.data.materials.append(sheet.active_material)
    sheet.select_set(True)
    bpy.ops.object.join()


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_front():
    absorbing_sheet()


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_back():
    absorbing_sheet(reverse=True)


@case(samples=128, abs_tol=.015, rel_tol=.03)
def open_water_world():
    absorbing_sheet(backdrop=False)


@case(depth=8, samples=1024, abs_tol=.02, rel_tol=.08)
def sharp_glass_slab():
    """A sharp glass slab seen across its diagonal, offset from the camera axis (#49)."""
    import bpy
    world(.5, .6, .8)
    material(plane(8, (0, 0, -1)), "BsdfDiffuse", Color=(.8, .8, .8))
    bpy.ops.mesh.primitive_cube_add(size=1., location=(.4, -.2, 0), rotation=(.3, .5, .7), scale=(1.4, .8, .3))
    material(bpy.context.object, "BsdfGlass", Color=(1, 1, 1), Roughness=0., IOR=1.5)


@case(samples=1024, abs_tol=.02, rel_tol=.06)
def fractional_emission_mix():
    """Fractional and endpoint Mix factors between Emission and Diffuse (#52)."""
    world(.3, .3, .3)
    for i, fac in enumerate((0., .25, .5, .75, 1.)):
        ob = plane(.7, (-1.6 + .8 * i, 0, 0))
        tree, out = graph(ob)
        mix = node(tree, "MixShader", Fac=fac)
        link(tree, node(tree, "Emission", Color=(1., .5, .2), Strength=2.), mix, 0, 1)
        link(tree, node(tree, "BsdfDiffuse", Color=(.2, .8, .4)), mix, 0, 2)
        link(tree, mix, out)


@case(depth=5, samples=1024, abs_tol=.015, rel_tol=.08)
def translucent_bounces():
    """kernel/closure/bsdf_diffuse.h: Translucent scatter is a transmission bounce on a diffuse, transmitted
    ray. With Diffuse bounces 0 the light still passes the leaf, and a world hidden from transmission is
    hidden from it (B17, #36)."""
    import bpy
    cy = bpy.context.scene.cycles
    cy.diffuse_bounces, cy.transmission_bounces = 0, 3
    world(.9, .8, .7)
    bpy.context.scene.world.cycles_visibility.transmission = False
    leaf = plane(3, (0, 0, 1))
    material(leaf, "BsdfTranslucent", Color=(.6, .9, .4))
    material(plane(8), "BsdfDiffuse", Color=(.8, .8, .8))
    lamp("SUN", energy=2.)
    bpy.context.object.rotation_euler = (.35, .2, 0)


@case(samples=1024, abs_tol=.015, rel_tol=.06)
def bump_glossy_terminator():
    """kernel/closure/bsdf.h bump_shadowing_term: only diffuse closures are softened near the terminator, so a
    bumped rough metal under a grazing lamp keeps its highlight while a bumped diffuse half darkens (B18)."""
    import bpy
    for x, metal in ((-.8, 1.), (.8, 0.)):
        ob = plane(1.5, (x, 0, 0))
        tree, out = graph(ob)
        bsdf = node(tree, "BsdfPrincipled", Base_Color=(.8, .8, .8), Metallic=metal, Roughness=.4)
        noise = node(tree, "TexNoise", Scale=7., Detail=2.)
        bump = node(tree, "Bump", Strength=.8, Distance=.1)
        link(tree, noise, bump, 0, "Height")
        link(tree, bump, bsdf, 0, "Normal")
        link(tree, bsdf, out)
    lamp("SUN", energy=4.)
    bpy.context.object.rotation_euler = (math.radians(80), 0, math.radians(90))


@case(samples=512, abs_tol=.01, rel_tol=.05)
def glossy_fresnel():
    """kernel/svm/closure.h:596: Glossy BSDF has no Fresnel, so a dark Color stays dark at grazing angles. br
    should retain that color at the rim of a sphere under a white world."""
    world(1, 1, 1)
    material(sphere(1.4), "BsdfAnisotropic", Color=(.3, .3, .3), Roughness=.2)


@case(samples=2048, abs_tol=.02, rel_tol=.06)
def glossy_anisotropy():
    """Opposite signs swap the narrow and wide axes of the Glossy highlight."""
    world(.05, .05, .05)
    lamp("POINT", (0., -2., 3.), 120., shadow_soft_size=.35)
    for x, amount in ((-.8, -.55), (.8, .55)):
        tree, out = graph(sphere(.75, (x, 0, 0)))
        bsdf = node(tree, "BsdfAnisotropic", Color=(.3, .6, .9), Roughness=.45,
                    Anisotropy=amount, Rotation=.125, _distribution="GGX")
        bsdf.inputs["Tangent"].default_value = (1., 0., 0.)
        link(tree, bsdf, out)


@case(samples=1024, abs_tol=.02, rel_tol=.04, step=1, records=("pixel_filter",))
def pixel_filter():
    """scene/film.cpp filter_table: the default Blackman-Harris 1.5 px filter spreads an edge into the next
    pixels, compared per pixel. The default filter is kept here instead of the Box the other cases use (B10)."""
    import bpy
    bpy.context.scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    bpy.context.scene.cycles.filter_width = 1.5
    world(0, 0, 0)
    material(plane(1.1, (.03, .02, 0)), "Emission", Color=(1, 1, 1), Strength=1.)


@case(samples=1024, abs_tol=.02, rel_tol=.04, step=1, records=("pixel_filter gaussian",))
def pixel_filter_gaussian():
    """A 2.5 px Gaussian pixel filter on a small emitter, compared per pixel (B10)."""
    import bpy
    bpy.context.scene.cycles.pixel_filter_type = "GAUSSIAN"
    bpy.context.scene.cycles.filter_width = 2.5
    world(0, 0, 0)
    material(plane(.35, (-.07, .05, 0)), "Emission", Color=(1, .5, .2), Strength=3.)


@case(samples=1024, abs_tol=.02, rel_tol=.04, step=1, absent=("pixel_filter",))
def pixel_filter_box_width():
    """blender/sync.cpp: Box always has width 1, whatever Filter Width the scene stores (B10)."""
    import bpy
    bpy.context.scene.cycles.filter_width = 2.5
    world(0, 0, 0)
    material(plane(.35, (-.07, .05, 0)), "Emission", Color=(1, .5, .2), Strength=3.)


@case(samples=64, abs_tol=.003, rel_tol=.005, records=("world ",))
def maketx_environment():
    """Blender maketx stores linear RGBA as R, channel1, channel2 and channel3."""
    import bpy
    import numpy as np
    import OpenImageIO as oiio
    root = Path(sys.argv[sys.argv.index("--") + 1])
    path = root / "sky.exr"
    spec = oiio.ImageSpec(64, 32, 4, oiio.HALF)
    spec.channelnames = ("R", "channel1", "channel2", "channel3")
    spec.tile_width = spec.tile_height = 32
    spec.attribute("Software", "Blender maketx v0")
    spec.attribute("blender:SourceColorSpace", "scene_linear")
    pixels = np.empty((32, 64, 4), dtype=np.float32)
    pixels[:] = (2., .25, .75, 1.)
    pixels[:, :, 1] += np.arange(32)[:, None] / 32
    output = oiio.ImageOutput.create(str(path))
    if not output.open(str(path), spec) or not output.write_image(pixels) or not output.close():
        raise RuntimeError(output.geterror())
    path = path.rename(path.with_suffix(".tx"))
    scene = bpy.context.scene
    scene.camera.rotation_euler.x = math.pi/2
    tree = scene.world.node_tree
    env = tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(path))
    env.image.colorspace_settings.name = "Linear Rec.709"
    tree.links.new(env.outputs["Color"], tree.nodes["Background"].inputs["Color"])


@case(samples=64, abs_tol=.003, rel_tol=.005)
def maketx_environment_graph():
    """Ray-dependent strength routes the environment through the shader graph."""
    import bpy
    maketx_environment()
    tree = bpy.context.scene.world.node_tree
    path = tree.nodes.new("ShaderNodeLightPath")
    tree.links.new(path.outputs["Is Camera Ray"], tree.nodes["Background"].inputs["Strength"])


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def area_spread():
    """scene/light.cpp normalize_spread, kernel/light/area.h: an area light with a 30 degree Spread lights a
    narrow patch of the floor and nothing beyond its cone (B11)."""
    world(0, 0, 0)
    material(plane(8), "BsdfDiffuse", Color=(.8, .8, .8))
    lamp("AREA", (0, 0, 1.5), 60., size=.6, spread=math.radians(30))


def area_tile(mode):
    import bpy
    import numpy as np
    import OpenImageIO as oiio
    root = Path(sys.argv[sys.argv.index("--") + 1])
    path = root / (mode + ".tif")
    spec = oiio.ImageSpec(64, 64, 4, oiio.FLOAT)
    spec.tile_width = spec.tile_height = 32
    pixels = np.empty((64, 64, 4), dtype=np.float32)
    if mode == "midpoint":
        pixels[:] = (0., 0., 0., 1.)
        pixels[:, 32:] = (1., 1., 1., 1.)
    else:
        pixels[:] = (1., 0., 0., .25)
    output = oiio.ImageOutput.create(str(path))
    if not output.open(str(path), spec) or not output.write_image(pixels) or not output.close():
        raise RuntimeError(output.geterror())
    path = path.rename(path.with_suffix(".tx"))
    light = lamp("AREA", (0, 0, 2), 16., size=2.)
    light.rotation_euler.x = math.pi
    light.visible_camera = True
    light.data.use_nodes = True
    tree = light.data.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path))
    tex.image.colorspace_settings.name = "sRGB"
    tex.image.alpha_mode = "STRAIGHT"
    if mode == "packed":
        tex.image.pack()
    vector = tree.nodes.new("ShaderNodeCombineXYZ")
    vector.inputs[0].default_value = vector.inputs[1].default_value = .5
    tree.links.new(vector.outputs[0], tex.inputs["Vector"])
    emission = tree.nodes["Emission"]
    tree.links.new(tex.outputs["Color"], emission.inputs["Color"])
    if mode == "alpha":
        tree.links.new(tex.outputs["Alpha"], emission.inputs["Strength"])


@case(samples=256, abs_tol=.008, rel_tol=.025, records=("shade lamp ",))
def mirrored_area_midpoint():
    """Filter adjacent black and white TIFF texels in encoded space."""
    area_tile("midpoint")


@case(samples=256, abs_tol=.008, rel_tol=.025, records=("shade lamp ",))
def mirrored_area_alpha():
    """Unassociate a linked alpha before converting the filtered sample to linear RGB."""
    area_tile("alpha")


@case(samples=256, abs_tol=.008, rel_tol=.025, records=("shade lamp ",))
def mirrored_area_packed():
    """A packed TIFF follows Blender's image-buffer path."""
    area_tile("packed")


def reflected_area(camera):
    light = lamp("AREA", (0, 0, 1.5), 12., shape="RECTANGLE", size=2., size_y=1.5)
    light.scale.x = -1
    light.visible_camera = camera
    if camera:
        light.rotation_euler.x = math.pi
    else:
        material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    light.data.use_nodes = True
    tree = light.data.node_tree
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    tree.links.new(uv, tree.nodes["Emission"].inputs["Color"])


@case(samples=512, abs_tol=.012, rel_tol=.04, records=("shade lamp ",))
def mirrored_area_camera():
    """A reflected rectangular emitter shows the authored UV gradient to the camera."""
    reflected_area(True)


@case(samples=1024, abs_tol=.006, rel_tol=.04, records=("shade lamp ",))
def mirrored_area_floor():
    """The same UV gradient lights a diffuse receiver from the opposite side."""
    reflected_area(False)


def ellipse_witness(degrees, mis):
    import bpy
    camera = bpy.context.scene.camera.data
    camera.type = "ORTHO"
    camera.ortho_scale = 2
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    light = lamp("AREA", (0, 0, 1.5), 6., shape="ELLIPSE", size=1.5, size_y=.75,
                 spread=math.radians(degrees))
    light.visible_camera = False
    light.data.cycles.use_multiple_importance_sampling = mis


@case(size=16, samples=2048, depth=3, records=("ellipse ",))
def ellipse_wide_mis():
    """Unequal ellipse axes, 180 degree spread, MIS enabled."""
    ellipse_witness(180, True)


@case(size=16, samples=2048, depth=3, records=("ellipse ",))
def ellipse_wide_no_mis():
    """Unequal ellipse axes, 180 degree spread, MIS disabled."""
    ellipse_witness(180, False)


@case(size=16, samples=2048, depth=3, records=("ellipse ",))
def ellipse_narrow_mis():
    """Unequal ellipse axes, 10 degree spread, MIS enabled."""
    ellipse_witness(10, True)


@case(size=16, samples=2048, depth=3, records=("ellipse ",))
def ellipse_narrow_no_mis():
    """Unequal ellipse axes, 10 degree spread, MIS disabled."""
    ellipse_witness(10, False)


@case(size=16, samples=2048, depth=3, records=("ellipse ",))
def ellipse_collimated_mis():
    """Unequal ellipse axes, 0 degree spread, MIS enabled."""
    ellipse_witness(0, True)


@case(size=16, samples=2048, depth=3, records=("ellipse ",))
def ellipse_collimated_no_mis():
    """Unequal ellipse axes, 0 degree spread, MIS disabled."""
    ellipse_witness(0, False)


@case(samples=512, abs_tol=.01, rel_tol=.05, open="B14")
def conductor_fresnel():
    """kernel/svm/closure.h:564: the Metallic BSDF Physical Conductor uses the complex Fresnel of n and k. br
    folds n and k into a Schlick F0, which is 29% too bright for iron at grazing angles."""
    world(1, 1, 1)
    bsdf = material(sphere(1.4), "BsdfMetallic", Roughness=.15)
    bsdf.fresnel_type = "PHYSICAL_CONDUCTOR"
    bsdf.inputs["IOR"].default_value = (2.9, 2.9, 2.9)
    bsdf.inputs["Extinction"].default_value = (3.0, 3.0, 3.0)


@case(size=24, samples=2048, abs_tol=.008, rel_tol=.04)
def sheen_grazing_tint():
    """Grazing microfiber sheen, isolated and layered over a dark Principled base."""
    import bpy
    sc = bpy.context.scene
    sc.camera.location = (0, -5, 1)
    sc.camera.rotation_euler = (math.atan(5), 0, 0)
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = 2
    world(.9, .9, .9)
    for x, roughness, tint in ((-.5, .32, (.1, .6, .95)), (.5, .72, (.9, .28, .1))):
        for y in (-3., 3.):
            ob = plane(1, (x, y, 0))
            ob.scale.y = 6
            if y < 0:
                bsdf = material(ob, "BsdfSheen", Color=tint, Roughness=roughness)
                bsdf.distribution = "MICROFIBER"
            else:
                material(ob, Base_Color=(.06, .04, .08), Specular_IOR_Level=0.,
                         Sheen_Weight=.9, Sheen_Roughness=roughness, Sheen_Tint=tint)


@case(size=24, samples=2048, abs_tol=.008, rel_tol=.04)
def sheen_grazing_lamp():
    """A finite lamp probes the angular response of grazing microfiber and Principled sheen."""
    sheen_grazing_tint()
    world(0., 0., 0.)
    lamp("AREA", (0., 4., 2.), 140., size=2.)


def photometric_lamp(directional):
    import bpy
    world(0., 0., 0.)
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    light = lamp("POINT", (.2, -.1, 1.5), 1., shadow_soft_size=0.)
    light.data.use_nodes = True
    tree = light.data.node_tree
    ies = tree.nodes.new("ShaderNodeTexIES")
    ies.mode = "INTERNAL"
    ies.ies = bpy.data.texts.new("calibration.ies")
    # Type C. The isotropic 177.83 cd reference corresponds to 1 W/sr
    # at Cycles' D65 luminous efficacy. The second profile has distinct
    # vertical and horizontal lobes and non-unit calibration factors.
    if directional:
        light.rotation_euler = (0., 0., .37)
        angles = "0 30 60 90 180\n0 90 180 270 360\n"
        rows = "200 180 130 50 0\n200 350 210 80 0\n200 140 90 40 0\n200 75 50 20 0\n200 180 130 50 0\n"
        body = "1 2000 1.5 5 5 1 1 0 0 0\n.8 .9 10\n" + angles + rows
    else:
        body = "1 2235 1 3 1 1 1 0 0 0\n1 1 10\n0 90 180\n0\n177.83 177.83 177.83\n"
    ies.ies.write("IESNA:LM-63-1995\nTILT=NONE\n" + body)
    tree.links.new(ies.outputs["Fac"], tree.nodes.get("Emission").inputs["Strength"])


@case(size=24, samples=128, abs_tol=.0003, rel_tol=.01)
def ies_calibrated():
    """An isotropic candela reference lights a diffuse receiver."""
    photometric_lamp(False)


@case(size=24, samples=128, abs_tol=.0003, rel_tol=.01)
def ies_rotated():
    """Non-axisymmetric Type C photometry follows the point light's local axes."""
    photometric_lamp(True)


@case(samples=512, abs_tol=.01, rel_tol=.05)
def specular_tint_grazing():
    """kernel/svm/closure.h Principled: Specular Tint scales F0 only, f90 stays white, so a black tint still
    reflects at grazing angles; the metallic F82 edge tint comes from Specular Tint too."""
    world(1, 1, 1)
    for x, metal in ((-.8, 0.), (.8, 1.)):
        bsdf = material(sphere(.75, (x, 0, 0)), "BsdfPrincipled", Base_Color=(.1, .1, .1), Metallic=metal,
                        Roughness=.2, Specular_Tint=(0., .3, 1.))


@case(samples=128, abs_tol=.005, rel_tol=.02)
def map_range_equal():
    """A scalar Map Range whose From Min equals From Max, on a varying input. Pinned Cycles renders To Min here,
    as br does, although kernel/svm/map_range.h:32 alone would return 0 (B20)."""
    world(0, 0, 0)
    ob = plane(3)
    tree, out = graph(ob)
    # A varying input, so Blender's constant folding does not replace the kernel.
    coord = node(tree, "TexCoord")
    value = node(tree, "SeparateXYZ")
    tree.links.new(coord.outputs["Object"], value.inputs[0])
    remap = node(tree, "MapRange", From_Min=.3, From_Max=.3, To_Min=.7, To_Max=.9)
    link(tree, value, remap, 0, "Value")
    emit = node(tree, "Emission", Color=(1, 1, 1))
    link(tree, remap, emit, 0, "Strength")
    link(tree, emit, out)


@case(samples=1024, size=64, abs_tol=.012, rel_tol=.01, step=1)
def constant_ramp():
    """kernel/svm/ramp.h rgb_ramp_lookup: a Constant Color Ramp is read from a 256-entry table, so its steps
    land on multiples of 1/256. Generated X sweeps four stops across the image (B20)."""
    world(0, 0, 0)
    import bpy
    bpy.context.scene.camera.data.type = "ORTHO"
    bpy.context.scene.camera.data.ortho_scale = 2.
    ob = plane(2)
    tree, out = graph(ob)
    coord = node(tree, "TexCoord")
    xyz = node(tree, "SeparateXYZ")
    tree.links.new(coord.outputs["Generated"], xyz.inputs[0])
    ramp = node(tree, "ValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].color = (.1, .2, .9, 1)
    ramp.color_ramp.elements[1].position = .3017
    ramp.color_ramp.elements[1].color = (.9, .6, .1, 1)
    for position, rgb in ((.6994, (.2, .9, .3)), (.1234, (.5, .1, .6)), (.8888, (.7, .7, .9))):
        element = ramp.color_ramp.elements.new(position)
        element.color = (*rgb, 1)
    link(tree, xyz, ramp, 0, "Fac")
    emit = node(tree, "Emission", Strength=1.)
    link(tree, ramp, emit, 0, "Color")
    link(tree, emit, out)


@case(samples=512, abs_tol=.01, rel_tol=.05)
def bump_negative_strength():
    """kernel/svm/bump.h: Cycles clamps a negative Bump Strength to 0, which returns the input normal (B20)."""
    world(.9, .9, .9)
    ob = sphere(1.3)
    tree, out = graph(ob)
    bsdf = node(tree, "BsdfPrincipled", Base_Color=(.8, .5, .3), Roughness=.3, Metallic=1.)
    noise = node(tree, "TexNoise", Scale=8.)
    bump = node(tree, "Bump", Strength=-.7, Distance=.2)
    link(tree, noise, bump, 0, "Height")
    link(tree, bump, bsdf, 0, "Normal")
    link(tree, bsdf, out)


@case(samples=64, size=64, abs_tol=.01, rel_tol=.03, step=2)
def texture_limit():
    """scene/image_cache.cpp: Simplify's texture limit box-downscales an 8-bit sRGB image by a power of two in
    its stored bytes, before decoding. One-pixel black and white stripes average to byte 128, not to the
    mean linear radiance (#44)."""
    import bpy
    world(0, 0, 0)
    scene = bpy.context.scene
    scene.render.use_simplify = True
    scene.cycles.texture_limit_render = "128"
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 2.
    w, h = 512, 256
    image = bpy.data.images.new("Stripes", w, h, alpha=False)
    pixels = []
    for y in range(h):
        for x in range(w):
            v = (x + y // 64) % 2 * (.25 + .75 * (x // 128 % 2)) if x < 384 else (x / w) ** 2
            pixels += (v, v * .5, 1 - v, 1.)
    image.pixels = pixels
    image.pack()
    ob = plane(2)
    tree, out = graph(ob)
    tex = node(tree, "TexImage")
    tex.image = image
    tex.interpolation = "Closest"
    emit = node(tree, "Emission", Strength=1.)
    link(tree, tex, emit, 0, "Color")
    link(tree, emit, out)


@case(depth=6, samples=1024, abs_tol=.02, rel_tol=.08)
def light_path_tinted_shadow():
    """A leaf that is transparent and tinted for shadow rays only, above a floor inside scattering fog, so
    Light Path flags are read after phase connections and through tinted shadows (#17)."""
    import bpy
    world(.05, .05, .05)
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    leaf = plane(1.6, (0, 0, 1.2))
    tree, out = graph(leaf)
    flags = node(tree, "LightPath")
    mix = node(tree, "MixShader")
    link(tree, flags, mix, "Is Shadow Ray", "Fac")
    link(tree, node(tree, "BsdfDiffuse", Color=(.2, .6, .2)), mix, 0, 1)
    link(tree, node(tree, "BsdfTransparent", Color=(.9, .4, .2)), mix, 0, 2)
    link(tree, mix, out)
    bpy.ops.mesh.primitive_cube_add(size=3, location=(0, 0, 1.))
    fog = bpy.context.object
    fog.display_type = "BOUNDS"
    ftree, fout = graph(fog, "Fog")
    scatter = node(ftree, "VolumeScatter", Density=.08)
    link(ftree, scatter, fout, 0, "Volume")
    lamp("POINT", (.3, .2, 2.6), 300., shadow_soft_size=.1)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def mirrored_uv_tangents():
    """A tangent-space normal map on a plane whose UVs are mirrored, with split normals and nonuniform scale
    (#19)."""
    import bpy
    world(.6, .7, .8)
    lamp("SUN", energy=3., angle=.1).rotation_euler = (.5, .3, 0)
    ob = plane(2)
    ob.scale = (1.5, .6, 1)
    for loop in ob.data.uv_layers.active.data:
        loop.uv.x = 1 - loop.uv.x
    ob.data.normals_split_custom_set([(0, .2, 1), (0, -.1, 1), (.1, 0, 1), (0, 0, 1)])
    tree, out = graph(ob)
    bsdf = node(tree, "BsdfPrincipled", Base_Color=(.8, .5, .3), Roughness=.35)
    coord = node(tree, "TexCoord")
    wave = node(tree, "TexWave", Scale=3., Distortion=0.)
    tree.links.new(coord.outputs["UV"], wave.inputs["Vector"])
    color = node(tree, "CombineXYZ", Z=1.)
    link(tree, wave, color, "Fac", "X")
    normal = node(tree, "NormalMap", Strength=1.)
    tree.links.new(color.outputs[0], normal.inputs["Color"])
    link(tree, normal, bsdf, 0, "Normal")
    link(tree, bsdf, out)


@case(samples=1024, abs_tol=.02, rel_tol=.08)
def mirror_powered_sun():
    """An exact mirror sees a powered Sun with a small angle and the lit floor beyond it (#25)."""
    import bpy
    world(.02, .02, .03)
    scene = bpy.context.scene
    scene.camera.location = (0, -4, 2)
    scene.camera.rotation_euler = (math.radians(65), 0, 0)
    material(plane(8), "BsdfDiffuse", Color=(.7, .7, .7))
    material(plane(3, (0, 1.5, 1.5), (math.radians(90), 0, 0)), "BsdfPrincipled", Base_Color=(.95, .95, .95),
             Metallic=1., Roughness=0.)
    sun = lamp("SUN", energy=5., angle=math.radians(.6))
    sun.rotation_euler = (math.radians(-50), 0, 0)


def hidden_glass(tree_on):
    import bpy
    world(.3, .3, .3)
    bpy.context.scene.cycles.use_light_tree = tree_on
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    ball = sphere(.8, (0, 0, .8))
    material(ball, "BsdfGlass", Color=(.9, .7, .5), Roughness=.05, IOR=1.45)
    ball.visible_transmission = False
    lamp("POINT", (1., -.5, 2.5), 200., shadow_soft_size=.2)
    lamp("AREA", (-1., .5, 2.5), 80., size=.6)


@case(depth=8, samples=1024, abs_tol=.02, rel_tol=.08)
def hidden_glass_light_tree():
    """Filtered glass hidden from transmission rays, lit by two lamps with the Light Tree on (#48).
    kernel/integrator/path_state.h path_state_ray_visibility: a refracted ray tests transmission visibility
    only, so it passes through the glass that refracted it."""
    hidden_glass(True)


@case(depth=8, samples=1024, abs_tol=.02, rel_tol=.08)
def hidden_glass_no_light_tree():
    """Filtered glass hidden from transmission rays, lit by two lamps with the Light Tree off (#48)."""
    hidden_glass(False)


@case(depth=10, samples=1024, abs_tol=.02, rel_tol=.08)
def thin_lens_nested_glass():
    """A thin-lens camera focused on nested glass spheres that move during the exposure (#50)."""
    import bpy
    world(.7, .75, .8)
    scene = bpy.context.scene
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 1.
    cam = scene.camera.data
    cam.dof.use_dof = True
    cam.dof.focus_distance = 5.
    cam.dof.aperture_fstop = 1.4
    material(plane(8, (0, 0, -1)), "BsdfDiffuse", Color=(.5, .3, .2))
    outer = sphere(1.)
    material(outer, "BsdfGlass", Color=(.9, .9, 1.), Roughness=0., IOR=1.5)
    inner = sphere(.5)
    material(inner, "BsdfGlass", Color=(1., .8, .6), Roughness=0., IOR=1.33)
    for ob in (outer, inner):
        scene.frame_set(1)
        ob.location.x = -.2
        ob.keyframe_insert("location", frame=1)
        ob.location.x = .2
        ob.keyframe_insert("location", frame=2)
    scene.frame_set(1)


def cloud_witness(volume):
    import bpy
    scene = bpy.context.scene
    scene.camera.location = (0, 0, 3)
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 1
    world(.05, .05, .05)
    lamp("POINT", (0, 0, 2), 48., shadow_soft_size=0.)
    cloud = bpy.data.pointclouds.new("one")
    points = [((0, 0, 0), .8)]
    if isinstance(volume, list):
        scene.camera.data.ortho_scale = .1
        points = [((0, 0, z), r) for z, r in volume]
        volume = "absorb"
    if volume == "pair":
        points = [((-.25, 0, .4), .22), ((.25, 0, -.2), .18)]
    cloud.resize(len(points))
    radii = cloud.attributes.new("radius", "FLOAT", "POINT")
    for i, (position, radius) in enumerate(points):
        cloud.points[i].co = position
        radii.data[i].value = radius
    ob = bpy.data.objects.new("one", cloud)
    scene.collection.objects.link(ob)
    tree, out = graph(ob)
    if volume:
        if volume in ("absorb", "pair"):
            medium = node(tree, "VolumeAbsorption", Color=(0., 0., 0.), Density=1.)
            material(plane(4, (0, 0, -2)), "Emission", Color=(1., 1., 1.))
        else:
            medium = node(tree, "VolumePrincipled")
        if volume == "dense":
            medium.inputs["Density"].default_value = 8.
            medium.inputs["Emission Strength"].default_value = 2.
            material(plane(4, (0, 0, -1)), "Emission", Color=(.15, .4, .7))
        link(tree, medium, out, 0, "Volume")
    else:
        link(tree, node(tree, "BsdfDiffuse"), out)


@case(size=16, samples=2048, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume():
    """A volume-only point seen against a dim world."""
    cloud_witness(True)


@case(size=16, samples=256, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_dense():
    """A dense emitting point in front of a colored panel."""
    cloud_witness("dense")


@case(size=16, samples=64, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_absorption():
    """The far panel measures the length of a point volume along each camera ray."""
    cloud_witness("absorb")


@case(size=16, samples=2048, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_pair():
    """Two different front depths and a vacuum gap in the same point cloud."""
    cloud_witness("pair")


@case(size=4, samples=64, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_overlap():
    cloud_witness([(0.25, 0.75), (-0.25, 0.75)])


@case(size=4, samples=64, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_nested():
    cloud_witness([(0, 0.5), (0, 1.0)])


@case(size=4, samples=64, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_separate():
    cloud_witness([(0.8, 0.5), (-0.8, 0.5)])


@case(size=4, samples=64, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_inside():
    import bpy
    cloud_witness([(0, 0.5)])
    bpy.context.scene.camera.location = (0, 0, 0)


@case(size=4, samples=64, depth=9, abs_tol=.002, rel_tol=.01)
def point_volume_inside_overlap():
    import bpy
    cloud_witness([(0, 0.5), (-0.7, 0.5)])
    bpy.context.scene.camera.location = (0, 0, 0)


@case(size=16, samples=2048, depth=9, abs_tol=.002, rel_tol=.01)
def point_diffuse():
    """The same point with a visible diffuse surface."""
    cloud_witness(False)


@case(depth=6, samples=1024, abs_tol=.02, rel_tol=.08)
def fog_on_floor():
    """A volume exit and a lit floor occupy exactly the same plane."""
    floor_box(1.5)


@case(depth=6, samples=1024, abs_tol=.02, rel_tol=.08)
def fog_above_floor():
    """A narrow gap separates the volume exit and the floor."""
    floor_box(1.501)


@case(depth=6, samples=1024, abs_tol=.02, rel_tol=.08)
def fog_below_floor():
    """The floor lies just inside the volume."""
    floor_box(1.499)


def floor_box(height):
    import bpy
    world(.05, .05, .05)
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    bpy.ops.mesh.primitive_cube_add(size=3, location=(0, 0, height))
    fog = bpy.context.object
    ftree, fout = graph(fog, "Fog")
    scatter = node(ftree, "VolumeScatter", Density=.08)
    link(ftree, scatter, fout, 0, "Volume")
    lamp("POINT", (.3, .2, 2.6), 300., shadow_soft_size=.1)


@case(depth=4, samples=1024, abs_tol=.01, rel_tol=.04)
def oren_nayar():
    """kernel/closure/bsdf_oren_nayar.h: a Diffuse BSDF with Roughness is Cycles' energy-conserving Oren-Nayar,
    flatter than Lambert near the rim and brighter in retroreflection. A low Sun behind the camera and a dim
    world light three spheres of roughness 0.5, 1 and a Noise-driven roughness (#54)."""
    import bpy
    world(.15, .18, .2)
    sun = lamp("SUN", energy=3., angle=.05)
    sun.rotation_euler = (math.radians(20), 0, math.radians(10))
    material(plane(8, (0, 0, -.8)), "BsdfDiffuse", Color=(.5, .5, .5), Roughness=.8)
    for x, rough in ((-1.3, .5), (0., 1.)):
        material(sphere(.6, (x, 0, 0)), "BsdfDiffuse", Color=(.9, .4, .2), Roughness=rough)
    ob = sphere(.6, (1.3, 0, 0))
    tree, out = graph(ob)
    bsdf = node(tree, "BsdfDiffuse", Color=(.3, .7, .9))
    noise = node(tree, "TexNoise", Scale=4.)
    link(tree, noise, bsdf, "Fac", "Roughness")
    link(tree, bsdf, out)


@case(samples=2048, abs_tol=.02, rel_tol=.06, records=("bind ",))
def principled_diffuse_roughness():
    """Check both a rough base below a dielectric layer and a linked, specular-free base."""
    world(.12, .15, .18)
    sun = lamp("SUN", energy=3., angle=.05)
    sun.rotation_euler = (math.radians(20), 0, math.radians(10))
    material(sphere(.75, (-.8, 0, 0)), Base_Color=(.9, .4, .2), Diffuse_Roughness=1.)
    tree, out = graph(sphere(.75, (.8, 0, 0)))
    bsdf = node(tree, "BsdfPrincipled", Base_Color=(.3, .7, .9), Specular_IOR_Level=0.)
    link(tree, node(tree, "TexNoise", Scale=4.), bsdf, "Fac", "Diffuse Roughness")
    link(tree, bsdf, out)


@case(samples=16, size=16, abs_tol=.002, rel_tol=.002, step=1, records=("camera ",))
def pixel_jitter_offset():
    """blender/sync.cpp override_pixel_jitter_sample: a two-float scene property replaces the Halton Pixel
    Jitter, so every sample of a pixel lands at the same subpixel position. The edges of an emissive panel
    seen by an orthographic camera fall where the custom jitter puts them (#61)."""
    import bpy
    world(0, 0, 0)
    scene = bpy.context.scene
    scene.cycles.use_pixel_jitter = True
    scene["override_pixel_jitter_sample"] = (.3, -.2)
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 2.
    ob = plane(1.1, (.137, -.093, 0), (0, 0, .4))
    tree, out = graph(ob)
    emit = node(tree, "Emission", Color=(1, .6, .3), Strength=1.)
    link(tree, emit, out)


def mapped_sky(kind, mode):
    import bpy
    scene = bpy.context.scene
    scene.camera.location = (0, -6, 1.6)
    scene.camera.rotation_euler = (math.radians(78), 0, 0)
    tree = scene.world.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputWorld")
    background = tree.nodes.new("ShaderNodeBackground")
    sky = tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = kind
    sky.sun_elevation, sky.sun_rotation = .45, .3
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.vector_type = mode
    mapping.inputs["Rotation"].default_value = (.4, -.2, 2.6)
    mapping.inputs["Scale"].default_value = (1., 1.3, .8)
    coords = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
    tree.links.new(mapping.outputs["Vector"], sky.inputs[0])  # Blender 5.3 does not find it by name
    tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    # A constant Strength through a Value node folds to one number.
    value = tree.nodes.new("ShaderNodeValue")
    value.outputs[0].default_value = .5
    tree.links.new(value.outputs[0], background.inputs["Strength"])
    tree.links.new(background.outputs[0], out.inputs["Surface"])
    material(plane(40), "BsdfDiffuse", Color=(.6, .6, .6))
    material(sphere(1., (0, 0, 1.)), "BsdfDiffuse", Color=(.8, .5, .3))


@case(depth=4, samples=512, abs_tol=.02, rel_tol=.08, records=("world ",))
def sky_mapped_preetham():
    """A Preetham Sky Texture read through a rotating, scaling Mapping of Generated coordinates, with a
    Value-linked Background Strength. The baked sky holds the mapping (#56)."""
    mapped_sky("PREETHAM", "VECTOR")


@case(depth=4, samples=512, abs_tol=.02, rel_tol=.08, records=("world ",))
def sky_mapped_hosek_texture():
    """As sky-mapped-preetham with a Hosek-Wilkie sky and a Texture-type Mapping (#56)."""
    mapped_sky("HOSEK_WILKIE", "TEXTURE")




@case(depth=4, samples=1024, abs_tol=.02, rel_tol=.08, records=("shade world ",))
def sky_ray_strength():
    """A mapped sky is dark on camera rays but still lights the diffuse ground and sphere."""
    import bpy
    mapped_sky("PREETHAM", "VECTOR")
    tree = bpy.context.scene.world.node_tree
    path = tree.nodes.new("ShaderNodeLightPath")
    background = next(n for n in tree.nodes if n.type == "BACKGROUND")
    tree.links.new(path.outputs["Is Diffuse Ray"], background.inputs["Strength"])


@case(depth=4, samples=1024, abs_tol=.02, rel_tol=.08, records=("shade world ", "shade sun "))
def sky_ray_disc():
    """A scattering sky and its separate disc light the ground only on diffuse paths."""
    import bpy
    scene = bpy.context.scene
    tree = scene.world.node_tree
    background = tree.nodes["Background"]
    sky = tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "SINGLE_SCATTERING"
    sky.sun_disc = True
    sky.sun_size, sky.sun_elevation = .15, 1.
    tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    path = tree.nodes.new("ShaderNodeLightPath")
    tree.links.new(path.outputs["Is Diffuse Ray"], background.inputs["Strength"])
    material(plane(2.5), "BsdfDiffuse", Color=(.8, .5, .3))


@case(samples=16, abs_tol=.002, rel_tol=.002)
def exact_integers():
    """Integer nodes keep 32-bit values beyond float32's 2^24: 16777217 - 16777216 is 1 and 16777219 mod 4 is
    3, where float arithmetic would give 0 and 0 (#15)."""
    import bpy
    world(0, 0, 0)
    scene = bpy.context.scene
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 2.
    ob = plane(2)
    tree, out = graph(ob)

    def integer(value):
        n = tree.nodes.new("FunctionNodeInputInt")
        n.integer = value
        return n

    def math(operation, a, b):
        n = tree.nodes.new("FunctionNodeIntegerMath")
        n.operation = operation
        tree.links.new(a.outputs[0], n.inputs[0])
        tree.links.new(b.outputs[0], n.inputs[1])
        return n

    difference = math("SUBTRACT", integer(16777217), integer(16777216))
    remainder = math("MODULO", integer(16777219), integer(4))
    color = tree.nodes.new("ShaderNodeCombineColor")
    tree.links.new(difference.outputs[0], color.inputs[0])
    tree.links.new(remainder.outputs[0], color.inputs[1])
    color.inputs[2].default_value = .25
    emit = node(tree, "Emission", Strength=.25)
    link(tree, color, emit, 0, "Color")
    link(tree, emit, out)


def build(root, name, seed):
    import bpy
    spec = CASES[name]
    scene = setup(spec["depth"], spec["size"], spec["samples"], seed)
    spec["build"]()
    bpy.ops.wm.save_as_mainfile(filepath=str(root / f"{name}.blend"))
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(root / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
    # Blender stores rows bottom first, as PFM does.
    (root / f"{name}.cycles.json").write_text(json.dumps([pixels[i:i + 3] for i in range(0, len(pixels), 4)]))


# ---------------------------------------------------------------- comparison (run outside Blender)

def blocks(rgb, size, step=4):
    out = []
    for by in range(0, size, step):
        for bx in range(0, size, step):
            cells = [rgb[y * size + x] for y in range(by, by + step) for x in range(bx, bx + step)]
            out.append(tuple(sum(c[k] for c in cells) / len(cells) for k in range(3)))
    return out


def read_pfm(path, size):
    head, shape, scale, body = path.read_bytes().split(b"\n", 3)
    flat = struct.unpack("<%df" % (3 * size * size), body)
    return [flat[i:i + 3] for i in range(0, len(flat), 3)]


def compare(spec, cycles, br):
    worst = (0., None)
    a, b = blocks(cycles, spec["size"], spec["step"]), blocks(br, spec["size"], spec["step"])
    for i, (c, r) in enumerate(zip(a, b)):
        for k in range(3):
            excess = abs(r[k] - c[k]) - (spec["abs"] + spec["rel"] * abs(c[k]))
            if excess > worst[0] or worst[1] is None:
                worst = (max(excess, worst[0]), (i, k, r[k], c[k]))
    mean = lambda img: sum(sum(p) for p in img) / (3 * len(img))  # noqa: E731
    return worst, mean(br), mean(cycles)


def prepare(args, root, name, spec):
    subprocess.run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__,
                    "--", str(root), name, str(args.seed)], check=True, stdin=subprocess.DEVNULL,
                   capture_output=True, timeout=1800)
    scene = root / f"{name}.br"
    log = subprocess.run([args.blender, "-b", str(root / f"{name}.blend"), "--python-exit-code", "1",
                          "-P", args.exporter, "--", str(scene)], check=True, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=1800).stderr
    warnings = [line for line in log.splitlines() if "export_blender: warning:" in line]
    records = scene.read_text().splitlines()
    if spec["warn"] and not any(spec["warn"] in w for w in warnings):
        raise AssertionError("expected a warning containing %r, got %s" % (spec["warn"], warnings))
    if not spec["warn"] and warnings:
        raise AssertionError("unexpected warnings: %s" % warnings)
    for prefix in spec["records"]:
        if not any(r.startswith(prefix) for r in records):
            raise AssertionError("no %r record exported" % prefix)
    if name.startswith("ellipse-"):
        lights = [r.split() for r in records if r.startswith("ellipse ")]
        if len(lights) != 1 or ("nomis" in lights[0]) != name.endswith("-no-mis"):
            raise AssertionError(f"wrong ellipse MIS setting for {name}: {lights}")
    for prefix in spec["absent"]:
        if any(r.startswith(prefix) for r in records):
            raise AssertionError("unexpected %r record exported" % prefix)


def fingerprints(root, name):
    return [hashlib.sha256((root / f"{name}.{suffix}").read_bytes()).hexdigest()
            for suffix in ("br", "cycles.json")]


def restore(args, root, names, suite):
    """Only replay pairs that passed the live exporter checks. Never write into the original run."""
    data = json.loads((args.replay / "cycles-live.json").read_text())
    if not isinstance(data, dict) or data.get("suite") != suite or type(data.get("seed")) is not int:
        raise ValueError("different or invalid Cycles suite, run live again")
    if args.seed is not None and args.seed != data["seed"]:
        raise ValueError(f"saved seed is {data['seed']}")
    args.seed = data["seed"]
    pairs = data.get("pairs")
    if not isinstance(pairs, dict) or not pairs or pairs.keys() - CASES.keys():
        raise ValueError("invalid or empty replay set")
    if not args.only:
        names = [name for name in names if pairs.get(name)]
        if not names:
            raise ValueError("no saved pairs passed export checks")
        missing = [name for name in pairs if not pairs[name]]
        if missing:
            print("No saved pair after export checks for " + ", ".join(missing), file=sys.stderr)
    for name in names:
        if not pairs.get(name):
            raise ValueError(f"no saved pair for {name}")
        for suffix in ("br", "cycles.json"):
            path = args.replay / f"{name}.{suffix}"
            shutil.copyfile(path, root / path.name)
        if fingerprints(root, name) != pairs[name]:
            raise ValueError(f"changed scene or reference for {name}")
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("exe", nargs="?")
    p.add_argument("--blender", default="blender")
    p.add_argument("--exporter", default=str(ROOT / "tools/export_blender.py"))
    p.add_argument("--only", action="append", default=[])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--keep", type=Path)
    mode.add_argument("--replay", type=Path, help="rerender saved pairs from --keep without running Blender")
    p.add_argument("--seed", type=int, help="default 361, or the saved seed on replay")
    p.add_argument("--list", action="store_true")
    p.add_argument("--strict", action="store_true", help="also fail while an open difference remains")
    p.add_argument("--artifacts", type=Path, default=ROOT / "build/blackbox-failures")
    args = p.parse_args()
    names = [n for n in CASES if not args.only or any(o in n for o in args.only)]
    if args.list:
        print("\n".join("%-28s %s" % (n, (CASES[n]["build"].__doc__ or "").split("\n")[0]) for n in names))
        return 0
    if not args.exe or not names:
        p.error("give a renderer and at least one matching case")
    root = args.keep or Path(tempfile.mkdtemp(prefix="br-cycles-live-"))
    root.mkdir(parents=True, exist_ok=True)
    saved = dict.fromkeys(names)
    suite = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.replay:
        try:
            names = restore(args, root, names, suite)
        except (OSError, ValueError) as exc:
            shutil.rmtree(root, ignore_errors=True)
            p.error(f"cannot replay: {exc}")
        print(f"Renderer replay, saved Cycles references at seed {args.seed}", flush=True)
    elif args.seed is None:
        args.seed = 361
    failed = []
    for name in names:
        spec = CASES[name]
        detail = ""
        try:
            scene = root / f"{name}.br"
            if not args.replay:
                prepare(args, root, name, spec)
                if args.keep:
                    saved[name] = fingerprints(root, name)
            frame = root / f"{name}.pfm"
            proc = subprocess.run([args.exe, str(scene), str(frame), str(spec["size"]), str(spec["size"]),
                                   str(spec["spp"]), str(spec["depth"]), str(args.seed)], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=1800)
            if proc.returncode:
                raise AssertionError("br exit %d: %s" % (proc.returncode, proc.stderr.strip()[-300:]))
            cycles = json.loads((root / f"{name}.cycles.json").read_text())
            (excess, where), br_mean, cy_mean = compare(spec, cycles, read_pfm(frame, spec["size"]))
            ok = excess <= 0
            if where:
                detail = "worst block %d channel %d br %.4g cycles %.4g, means br %.4g cycles %.4g" % (
                    *where, br_mean, cy_mean)
        except (AssertionError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            ok = False
            detail = str(exc)[-400:] if not isinstance(exc, subprocess.CalledProcessError) else \
                (exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(errors="replace"))[-400:]
        known = spec["open"]
        status = ("FIXED" if ok else "OPEN") if known else ("ok" if ok else "FAIL")
        print("%-5s %-28s %s%s" % (status, name, "[%s] " % known if known else "", detail), flush=True)
        if not ok and (not known or args.strict):
            failed.append(name)
    if args.keep:
        manifest = dict(suite=suite, seed=args.seed, pairs=saved)
        (root / "cycles-live.json").write_text(json.dumps(manifest, indent=2) + "\n")
    replay = shlex.join(["python3", "tests/cycles_live.py", str(args.exe), "--seed", str(args.seed)]
                        + (["--replay", str(args.replay)] if args.replay else [])
                        + (["--strict"] if args.strict else [])
                        + [x for n in failed for x in ("--only", n)])
    if failed and not args.keep:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        from saved_artifacts import failure_dir
        keep = failure_dir(args.artifacts, "cycles-live-%d-" % args.seed)
        shutil.copytree(root, keep, dirs_exist_ok=True)
        (keep / "failure.json").write_text(json.dumps(dict(failed=failed, replay=replay), indent=1) + "\n")
        print("saved %s, replay: %s" % (keep, replay), file=sys.stderr)
    if not args.keep:
        shutil.rmtree(root, ignore_errors=True)
    print("cycles_live %s: %d cases, %d failed" % (args.exe, len(names), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    if "--" in sys.argv:
        out, name, seed = sys.argv[sys.argv.index("--") + 1:][:3]
        build(Path(out), name, int(seed))
    else:
        sys.exit(main())
