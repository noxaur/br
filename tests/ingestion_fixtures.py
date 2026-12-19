# SPDX-License-Identifier: MIT
"""Build synthetic .blend fixtures for tests/ingestion.py. Runs inside Blender:

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
        -P tests/ingestion_fixtures.py -- ROOT OUTSIDE SENTINEL SEED

ROOT receives the project tree that capture may package. OUTSIDE receives files
that only the escape variants reference. SENTINEL is a path that a text block
and a scripted driver in the scenes would write if any tool ran their Python.
SEED varies colours, transforms and attribute values so a replay rebuilds the
same scene. Every file is synthetic. Layout under ROOT:

  scenes/main.blend        active scene "Shot" (a decoy scene "Alt" sorts first),
                           frame 7 of an animated transform, collection instances,
                           linked duplicates, corner colour and point float
                           attributes, one local node group shared by two
                           materials, a linked node group that nests a group from
                           a second-level library, an external and a packed
                           texture, a retained Hair BSDF branch, a registered text
                           block and a scripted driver.
  scenes/plain.blend       the same scene without the Hair BSDF branch, the text
                           block or the driver. Used for the live Cycles check.
  scenes/missing.blend     plain, but its checker texture names a missing file.
  scenes/escape.blend      plain, but its checker texture is an absolute path in
                           OUTSIDE.
  scenes/symlink.blend     plain, but its checker texture is a symbolic link in
                           ROOT that resolves into OUTSIDE.
  scenes/libescape.blend   plain, plus an object linked from OUTSIDE/far.blend.
  scenes/dotdot.blend      plain, but its checker texture is a relative path
                           that climbs out of ROOT.
  scenes/paths.blend       plain plus three cards whose textures use a non-ASCII
                           path with spaces, a second checker.png under alt/, and
                           //../textures/./checker.png.
  libs/props.blend         linked object LibProp, material LibMat with a texture
                           at //../textures/lib_tex.png relative to the library,
                           node group SharedGrain that nests BaseTone.
  libs/nested/base.blend   node group BaseTone (an indirect library of main).
  textures/checker.png, textures/lib_tex.png, textures/alt/checker.png,
  textures/ünï cödé/chécker sp.png
"""
import math
import os
from pathlib import Path
import random
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
ROOT, OUTSIDE, SENTINEL = (Path(a).resolve() for a in argv[:3])
SEED = int(argv[3])
rng = random.Random(SEED)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def save(path, copy=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), relative_remap=True, compress=path.name == 'base.blend', copy=copy)


def texture(path, w, h, fn):
    image = bpy.data.images.new(path.stem, w, h, alpha=False)
    pixels = []
    for y in range(h):
        for x in range(w):
            pixels.extend((*fn(x, y), 1.0))
    image.pixels = pixels
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save()
    bpy.data.images.remove(image)


def colour():
    return tuple(round(rng.uniform(0.15, 0.9), 3) for _ in range(3))


def group_tone():
    """BaseTone: Color -> Color * Tint, a shader-free colour group."""
    g = bpy.data.node_groups.new("BaseTone", "ShaderNodeTree")
    g.interface.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
    g.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    i, o = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    mix = g.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    mix.inputs[7].default_value = (*colour(), 1.0)
    g.links.new(i.outputs[0], mix.inputs[6])
    g.links.new(mix.outputs[2], o.inputs[0])
    return g


def principled(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    return nt, nt.nodes["Principled BSDF"]


# Textures and the second-level library.
texture(ROOT / "textures/checker.png", 8, 8,
        lambda x, y: (0.85, 0.2, 0.1) if (x // 2 + y // 2) % 2 else (0.1, 0.3, 0.8))
lib_rgb = colour()
texture(ROOT / "textures/lib_tex.png", 4, 4, lambda x, y: lib_rgb if (x + y) % 2 else (0.9, 0.9, 0.2))
texture(OUTSIDE / "outside.png", 4, 4, lambda x, y: (0.0, 1.0, 0.0))
texture(OUTSIDE / "decoy.png", 8, 8, lambda x, y: (1.0, 0.0, 1.0))
link = ROOT / "textures/link.png"
if link.is_symlink() or link.exists():
    link.unlink()
link.symlink_to(OUTSIDE / "outside.png")

reset()
group_tone()
bpy.data.node_groups["BaseTone"].use_fake_user = True
save(ROOT / "libs/nested/base.blend")

# First-level library: SharedGrain nests the linked BaseTone, LibProp uses a library-relative texture.
reset()
with bpy.data.libraries.load(str(ROOT / "libs/nested/base.blend"), link=True, relative=True) as (src, dst):
    dst.node_groups = ["BaseTone"]
tone = dst.node_groups[0]
g = bpy.data.node_groups.new("SharedGrain", "ShaderNodeTree")
g.interface.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
g.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
inner = g.nodes.new("ShaderNodeGroup")
inner.node_tree = tone
g.links.new(gi.outputs[0], inner.inputs[0])
g.links.new(inner.outputs[0], go.inputs[0])
g.use_fake_user = True
bpy.ops.mesh.primitive_cube_add(size=0.6, location=(0, 0, 0.3))
prop = bpy.context.object
prop.name = "LibProp"
mat = bpy.data.materials.new("LibMat")
nt, bsdf = principled(mat)
img = nt.nodes.new("ShaderNodeTexImage")
img.image = bpy.data.images.load(str(ROOT / "textures/lib_tex.png"))
img.image.filepath = "//../textures/lib_tex.png"
img.interpolation = "Closest"
nt.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 1.0
prop.data.materials.append(mat)
coll = bpy.data.collections.new("Props")
bpy.context.scene.collection.children.link(coll)
coll.objects.link(prop)
bpy.context.scene.collection.objects.unlink(prop)
save(ROOT / "libs/props.blend")

# A library outside ROOT for the library escape variant.
reset()
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.3)
bpy.context.object.name = "FarProp"
save(OUTSIDE / "far.blend")

# Main scene.
reset()
alt = bpy.data.scenes.new("Alt")  # sorts before "Shot"; holds a different camera and no geometry
alt_cam = bpy.data.objects.new("AltCam", bpy.data.cameras.new("AltCam"))
alt.collection.objects.link(alt_cam)
alt.camera = alt_cam
alt_cam.location = (0, -2, 8)
scene = bpy.data.scenes.new("Shot")
bpy.context.window.scene = scene
for s in (alt, scene):
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 48, 36, 100
    s.cycles.samples, s.cycles.use_denoising, s.cycles.use_adaptive_sampling = 64, False, False
    s.cycles.max_bounces = 4
    s.view_settings.view_transform = "Standard"
scene.frame_start, scene.frame_end = 1, 12
scene.frame_set(7)
world = bpy.data.worlds.new("World")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.06, 0.08, 1)
scene.world = world
col = scene.collection


def obj(name, data, location=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), parent=col):
    o = bpy.data.objects.new(name, data)
    o.location, o.rotation_euler, o.scale = location, rotation, scale
    parent.objects.link(o)
    return o


cam = obj("Cam", bpy.data.cameras.new("Cam"), (0.4, -5.2, 3.1), (math.radians(62), 0, math.radians(4)))
cam.data.lens = 38
cam.data.shift_x = round(rng.uniform(-0.05, 0.05), 3)
scene.camera = cam
sun = obj("Sun", bpy.data.lights.new("Sun", "SUN"), rotation=(math.radians(35), math.radians(15), 0))
sun.data.energy, sun.data.angle = 3.0, math.radians(2)
area = obj("Fill", bpy.data.lights.new("Fill", "AREA"), (-2.5, -2.0, 3.0), (math.radians(50), 0, math.radians(-40)))
area.data.energy, area.data.size = 120.0, 1.2

# A local node group used by two materials.
shared = bpy.data.node_groups.new("LocalShared", "ShaderNodeTree")
shared.interface.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
shared.interface.new_socket("Gain", in_out="INPUT", socket_type="NodeSocketFloat")
shared.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
si, so = shared.nodes.new("NodeGroupInput"), shared.nodes.new("NodeGroupOutput")
scale_node = shared.nodes.new("ShaderNodeMix")
scale_node.data_type, scale_node.blend_type = "RGBA", "MULTIPLY"
scale_node.inputs["Factor"].default_value = 1.0
shared.links.new(si.outputs["Color"], scale_node.inputs[6])
comb = shared.nodes.new("ShaderNodeCombineColor")
for k in range(3):
    shared.links.new(si.outputs["Gain"], comb.inputs[k])
shared.links.new(comb.outputs[0], scale_node.inputs[7])
shared.links.new(scale_node.outputs[2], so.inputs["Color"])

with bpy.data.libraries.load(str(ROOT / "libs/props.blend"), link=True, relative=True) as (src, dst):
    dst.node_groups = ["SharedGrain"]
    dst.collections = ["Props"]
grain = dst.node_groups[0]
props = dst.collections[0]

# Floor: corner colour and point float attributes drive the base colour through LocalShared.
n = 6
verts = [(x * 1.2 - 3.0, y * 1.2 - 2.0, 0.0) for y in range(n) for x in range(n)]
faces = [(y * n + x, y * n + x + 1, (y + 1) * n + x + 1, (y + 1) * n + x) for y in range(n - 1) for x in range(n - 1)]
floor_mesh = bpy.data.meshes.new("Floor")
floor_mesh.from_pydata(verts, [], faces)
tint = floor_mesh.color_attributes.new("tint", "FLOAT_COLOR", "CORNER")
for k, loop in enumerate(tint.data):
    loop.color = (*colour(), 1.0)
wear = floor_mesh.attributes.new("wear", "FLOAT", "POINT")
for v in wear.data:
    v.value = round(rng.uniform(0.4, 1.0), 3)
floor_mesh.update()
floor = obj("Floor", floor_mesh)
mat_a = bpy.data.materials.new("FloorMat")
nt, bsdf = principled(mat_a)
bsdf.inputs["Roughness"].default_value = 1.0
attr_tint = nt.nodes.new("ShaderNodeAttribute")
attr_tint.attribute_name = "tint"
attr_wear = nt.nodes.new("ShaderNodeAttribute")
attr_wear.attribute_name = "wear"
use = nt.nodes.new("ShaderNodeGroup")
use.node_tree = shared
nt.links.new(attr_tint.outputs["Color"], use.inputs["Color"])
nt.links.new(attr_wear.outputs["Fac"], use.inputs["Gain"])
nt.links.new(use.outputs["Color"], bsdf.inputs["Base Color"])
floor_mesh.materials.append(mat_a)

# Textured pillars in a collection, instanced twice plus a linked duplicate.
pillars = bpy.data.collections.new("Pillars")
bpy.data.scenes["Shot"].collection.children.link(pillars)
pillars.hide_render = False
bpy.ops.mesh.primitive_cube_add(size=1.0)
cube = bpy.context.object
for c in cube.users_collection:
    c.objects.unlink(cube)
pillars.objects.link(cube)
cube.name, cube.data.name = "Pillar", "PillarMesh"
cube.scale = (0.35, 0.35, 0.9)
cube.location = (1.6, 0.8, 0.9)
mat_b = bpy.data.materials.new("PillarMat")
nt, bsdf = principled(mat_b)
bsdf.inputs["Roughness"].default_value = 1.0
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(str(ROOT / "textures/checker.png"))
tex.image.name = "checker"
tex.interpolation = "Closest"
use = nt.nodes.new("ShaderNodeGroup")
use.node_tree = shared
nt.links.new(tex.outputs["Color"], use.inputs["Color"])
use.inputs["Gain"].default_value = round(rng.uniform(0.7, 1.0), 3)
grain_use = nt.nodes.new("ShaderNodeGroup")
grain_use.node_tree = grain
nt.links.new(use.outputs["Color"], grain_use.inputs[0])
nt.links.new(grain_use.outputs[0], bsdf.inputs["Base Color"])
cube.data.materials.append(mat_b)
pillars_hidden = scene.view_layers[0].layer_collection.children["Pillars"]
pillars_hidden.exclude = True  # only the instances render
for k, (loc, rz) in enumerate((((-2.2, 1.0, 0), 20), ((0.2, 1.8, 0), -35))):
    e = obj(f"PillarSet{k}", None, loc, (0, 0, math.radians(rz + rng.uniform(-5, 5))))
    e.instance_type, e.instance_collection = "COLLECTION", pillars
twin = obj("PillarTwin", cube.data, (2.4, -0.6, 0.5), (0, 0, math.radians(15)), (0.3, 0.3, 0.5))

# A packed texture on a sphere whose location is animated; frame 7 is the frame that must survive.
packed = bpy.data.images.new("packed_stripes", 4, 4, alpha=False)
stripe = colour()
packed.pixels = [v for y in range(4) for x in range(4) for v in ((*stripe, 1) if x % 2 else (0.95, 0.95, 0.95, 1))]
packed.pack()
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, segments=16, ring_count=8)
ball = bpy.context.object
for c in ball.users_collection:
    c.objects.unlink(ball)
col.objects.link(ball)
ball.name = "Ball"
mat_c = bpy.data.materials.new("BallMat")
nt, bsdf = principled(mat_c)
bsdf.inputs["Roughness"].default_value = 1.0
ptex = nt.nodes.new("ShaderNodeTexImage")
ptex.image, ptex.interpolation = packed, "Closest"
nt.links.new(ptex.outputs["Color"], bsdf.inputs["Base Color"])
ball.data.materials.append(mat_c)
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
ball.location = (-1.0, -1.2, 0.5)
ball.keyframe_insert("location", frame=1)
ball.location = (-1.0 + 2.4, -1.2, 1.4)
ball.keyframe_insert("location", frame=12)

# The linked library collection, instanced with a non-trivial transform.
lib_inst = obj("LibPropSet", None, (1.1, -1.4, 0), (0, 0, math.radians(30)), (1.4, 1.4, 1.4))
lib_inst.instance_type, lib_inst.instance_collection = "COLLECTION", props

scene.frame_set(7)
save(ROOT / "scenes/plain.blend", copy=True)

# Variants of plain that the capture must refuse.
checker = bpy.data.images["checker"]
for name, path in (("missing", "//../textures/absent.png"), ("escape", str(OUTSIDE / "decoy.png")),
                   ("symlink", "//../textures/link.png"), ("dotdot", "//../../" + os.path.relpath(OUTSIDE / "decoy.png", ROOT.parent))):
    checker.filepath = path
    save(ROOT / f"scenes/{name}.blend", copy=True)
checker.filepath = "//../textures/checker.png"
checker.reload()

# paths: plain plus three textured cards whose images use a non-ASCII path with spaces, a second file that shares
# the basename checker.png, and a second spelling of textures/checker.png.
texture(ROOT / "textures/ünï cödé/chécker sp.png", 4, 4, lambda x, y: (0.9, 0.5, 0.1) if x < 2 else (0.2, 0.7, 0.3))
texture(ROOT / "textures/alt/checker.png", 4, 4, lambda x, y: (0.6, 0.1, 0.7) if y < 2 else (0.1, 0.8, 0.8))
cards = []
for k, (name, rel) in enumerate((("uni", "//../textures/ünï cödé/chécker sp.png"), ("dup", "//../textures/alt/checker.png"),
                                 ("spell", "//../textures/./checker.png"))):
    mesh = bpy.data.meshes.new(f"Card_{name}")
    mesh.from_pydata([(-0.3, 0, 0), (0.3, 0, 0), (0.3, 0, 0.6), (-0.3, 0, 0.6)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for loop, coord in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop.uv = coord
    card = obj(f"Card_{name}", mesh, (-2.0 + 0.8 * k, -2.4, 0.05))
    m = bpy.data.materials.new(f"CardMat_{name}")
    nt, bsdf = principled(m)
    bsdf.inputs["Roughness"].default_value = 1.0
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(str(ROOT / "textures" / ("ünï cödé/chécker sp.png" if name == "uni" else
                                                         "alt/checker.png" if name == "dup" else "checker.png")),
                                   check_existing=False)
    t.image.name = f"card_{name}"
    t.image.filepath = rel
    t.interpolation = "Closest"
    nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(m)
    cards.append((card, mesh, m, t.image))
save(ROOT / "scenes/paths.blend", copy=True)
for card, mesh, m, image in cards:
    bpy.data.objects.remove(card)
    bpy.data.meshes.remove(mesh)
    bpy.data.materials.remove(m)
    bpy.data.images.remove(image)

# main: plain plus a retained unsupported branch and Python that must never run.
bsdf = mat_b.node_tree.nodes["Principled BSDF"]
out = mat_b.node_tree.nodes["Material Output"]
hair = mat_b.node_tree.nodes.new("ShaderNodeBsdfHair")
hair.name = "RetainedHair"
mix = mat_b.node_tree.nodes.new("ShaderNodeMixShader")
mix.name = "RetainedMix"
mix.inputs["Fac"].default_value = 0.35
mat_b.node_tree.links.new(bsdf.outputs[0], mix.inputs[1])
# Keep a genuinely unsupported tint in the second hair branch so --strict
# continues to diagnose lost shading as hair models gain support.
huang = mat_b.node_tree.nodes.new("ShaderNodeBsdfHairPrincipled")
huang.model, huang.parametrization = "HUANG", "COLOR"
tint = mat_b.node_tree.nodes.new("ShaderNodeMath")
tint.operation = "SINH"
path = mat_b.node_tree.nodes.new("ShaderNodeLightPath")
mat_b.node_tree.links.new(path.outputs["Is Singular Ray"], tint.inputs[0])
mat_b.node_tree.links.new(tint.outputs[0], huang.inputs["Color"])
huang.name = "RetainedHuang"
pair = mat_b.node_tree.nodes.new("ShaderNodeAddShader")
pair.name = "RetainedPair"
mat_b.node_tree.links.new(hair.outputs[0], pair.inputs[0])
mat_b.node_tree.links.new(huang.outputs[0], pair.inputs[1])
mat_b.node_tree.links.new(pair.outputs[0], mix.inputs[2])
mat_b.node_tree.links.new(mix.outputs[0], out.inputs["Surface"])
payload = f"open({str(SENTINEL)!r}, 'a').write('ran\\n')"
text = bpy.data.texts.new("autorun.py")
text.write(payload + "\n")
text.use_module = True
fc = ball.driver_add("hide_render")
fc.driver.type = "SCRIPTED"
fc.driver.expression = f"__import__('builtins').exec({payload!r}) or 0"
save(ROOT / "scenes/main.blend", copy=True)

# libescape: plain plus an object linked from outside ROOT.
for t in list(bpy.data.texts):
    bpy.data.texts.remove(t)
ball.driver_remove("hide_render")
mat_b.node_tree.links.new(bsdf.outputs[0], out.inputs["Surface"])
with bpy.data.libraries.load(str(OUTSIDE / "far.blend"), link=True, relative=False) as (src, dst):
    dst.objects = ["FarProp"]
col.objects.link(dst.objects[0])
save(ROOT / "scenes/libescape.blend", copy=True)
# The same absent paths with and without actual scene users.
bpy.ops.wm.open_mainfile(filepath=str(ROOT / "scenes/plain.blend"), load_ui=False, use_scripts=False)
scene = bpy.context.scene
scene.sequence_editor_create().strips.new_image("Missing", "//strip-missing.png", 1, 1)
scene.render.use_sequencer = False
save(ROOT / "scenes/disabled.blend", copy=True)
scene.render.use_sequencer = True
save(ROOT / "scenes/enabled.blend", copy=True)
scene.sequence_editor_clear()
scene.render.use_freestyle = True
lines = scene.view_layers[0].freestyle_settings.linesets
if not lines:
    lines.new("Test outlines")
save(ROOT / "scenes/freestyle.blend", copy=True)
scene.render.use_freestyle = False
# Blender exposes a terminal curve offset even when the evaluated buffer is empty.
empty = bpy.data.objects.new("EmptyStrands", bpy.data.hair_curves.new("EmptyStrands"))
scene.collection.objects.link(empty)
save(ROOT / "scenes/empty_curves.blend", copy=True)
bpy.data.objects.remove(empty, do_unlink=True)
image = bpy.data.images.new("Unused", 1, 1)
image.source, image.filepath = "FILE", "//unused.png"
# A UI user preserves the image ID on save without making it a scene input.
area = bpy.context.screen.areas[-1]
area.type = "IMAGE_EDITOR"
area.spaces.active.image = image
save(ROOT / "scenes/orphan.blend", copy=True)
bpy.data.images["checker"].filepath = image.filepath
save(ROOT / "scenes/shared.blend", copy=True)
bpy.data.images["checker"].filepath = "//../textures/checker.png"
tree = bpy.data.materials["PillarMat"].node_tree
target = tree.nodes.new("ShaderNodeTexImage")
target.image = image
save(ROOT / "scenes/target.blend", copy=True)
consumer = tree.nodes.new("ShaderNodeTexImage")
consumer.image = image
bsdf = next(node for node in tree.nodes if node.type == "BSDF_PRINCIPLED")
tree.links.new(consumer.outputs["Alpha"], bsdf.inputs["Roughness"])
save(ROOT / "scenes/consumed.blend", copy=True)
tree.nodes.remove(consumer)
tree.nodes.remove(target)
bpy.data.images.remove(image)
particle = next(o for o in scene.objects if o.type == "MESH" and not o.modifiers and not o.library)
particle.modifiers.new("Particles", "PARTICLE_SYSTEM")
cache = particle.particle_systems[0].point_cache
cache.use_disk_cache = False
save(ROOT / "scenes/memory.blend", copy=True)
# A writable automatic disk cache can create itself as Blender opens the file.
cache.use_external = True
cache.filepath = "//external-cache/"
save(ROOT / "scenes/disk.blend", copy=True)
# Explode consumes the emitter's particles and has no cache of its own.
bpy.ops.wm.read_factory_settings(use_empty=False)
emitter = bpy.data.objects["Cube"]
emitter.modifiers.new("Particles", "PARTICLE_SYSTEM")
emitter.modifiers.new("Shards", "EXPLODE")
cache = emitter.particle_systems[0].point_cache
cache.use_disk_cache = False
save(ROOT / "scenes/shards.blend", copy=True)
cache.use_external = True
cache.filepath = "//shards-external/"
save(ROOT / "scenes/shards_disk.blend", copy=True)
# Two topologically identical edge enumerations and two actual changes.
edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4)]
shift = rng.randrange(1, len(edges))
for variant in ("base", "renumbered", "attribute", "topology"):
    reset()
    scene = bpy.context.scene
    scene.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(scene.camera)
    mesh = bpy.data.meshes.new("Patch")
    rows = edges if variant == "base" else edges[shift:] + edges[:shift]
    if variant == "topology":
        rows = [(1, 4) if edge == (0, 4) else edge for edge in rows]
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, -1, 0)], rows, [(0, 1, 2, 3)])
    scene.collection.objects.link(bpy.data.objects.new("Patch", mesh))
    mesh.attributes.new("direction", "FLOAT_VECTOR", "EDGE")
    mesh.attributes.new("label", "STRING", "EDGE")
    for edge in mesh.edges:
        a, b = edge.vertices
        # Preserve the same attribute values when only the loose edge moves.
        if variant == "topology" and b == 4:
            a = 0
        mesh.attributes["direction"].data[edge.index].vector = (a, b, SEED % 101)
        tag = "changed" if variant == "attribute" and a == 0 and b == 1 else f"{a}-{b}"
        mesh.attributes["label"].data[edge.index].value = tag.encode()
    save(ROOT / f"scenes/edges_{variant}.blend")
    if variant == "base":
        uv = mesh.uv_layers.new(name="ProbeUV")
        for name, u in (("original", 0.5), ("step", 0.5 + 2 ** -24)):
            uv.uv[0].vector = (u, 0.5)
            save(ROOT / f"scenes/uv_{name}.blend", copy=True)
print("ingestion_fixtures: wrote", ROOT)
