"""Held-out Blender scenes and independent Cycles references for exporter fidelity checks.

Build .blend files (deterministic, no render):
  blender -b --python-exit-code 1 -P tests/fidelity_scenes.py -- build OUTDIR [scene ...]

Render a saved .blend with Cycles CPU. Writes PREFIX.pfm (beauty, linear RGB) and PREFIX.id.pfm
(Object Index in the red channel, 0 = background, fractional values are anti-aliased edges):
  blender -b scene.blend --python-exit-code 1 -P tests/fidelity_scenes.py -- render PREFIX \
      [--spp N] [--seed S] [--threads T] [--no-id]

Scenes: plaza (dense Geometry Nodes instancing), atrium (modifiers, mirrored and parented transforms,
collection instances, multi-slot materials, colored lights), gallery (sealed: verts instancing,
stairs, mixed shader graphs, non-trivial world). Reference hygiene: no denoising, no adaptive
sampling, no clamping, light threshold 0, box filter, 3 diffuse bounces (br depth 4).
"""
import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

RES = (128, 96)
PI = math.pi


# ---------------------------------------------------------------------------------------------
# helpers


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y = RES
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"
    c = s.cycles
    c.device = "CPU"
    c.samples = 1024
    c.use_denoising = False
    c.use_adaptive_sampling = False
    c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 3
    c.transparent_max_bounces = 3
    c.volume_bounces = 0
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_direct = c.sample_clamp_indirect = 0.0
    c.light_sampling_threshold = 0.0
    c.pixel_filter_type = "BOX"
    c.filter_width = 1.0
    c.use_animated_seed = False
    s.view_settings.view_transform = "Standard"
    s.view_settings.look = "None"
    return s


def mesh_object(name, bm, mats=(), loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), collection=None, index=0):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    ob.location, ob.rotation_euler, ob.scale = loc, rot, scale
    ob.pass_index = index
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def cube(size=1.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    return bm


def cylinder(r=0.5, h=1.0, seg=24):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r, radius2=r, depth=h)
    return bm


def cone(r=0.5, h=1.0, seg=16):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r, radius2=0.0, depth=h)
    return bm


def icosphere(r=0.5, sub=1):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    return bm


def uvsphere(r=0.5, u=24, v=12):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r)
    return bm


def plane(sx, sy):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
    return bm


def lift(bm, z):
    """Shift the mesh so its lowest point sits at z."""
    low = min(v.co.z for v in bm.verts)
    for v in bm.verts:
        v.co.z += z - low
    return bm


def principled(name, rgb, **kw):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes["Principled BSDF"]
    n.inputs["Base Color"].default_value = (*rgb, 1)
    for k, v in kw.items():
        n.inputs[k.replace("_", " ").title()].default_value = v
    m.diffuse_color = (*rgb, 1)
    return m


def diffuse(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (*rgb, 1)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(d.outputs[0], out.inputs[0])
    m.diffuse_color = (*rgb, 1)
    return m


def point(name, loc, watts, rgb=(1, 1, 1), radius=0.0):
    ld = bpy.data.lights.new(name, "POINT")
    ld.energy, ld.color, ld.shadow_soft_size = watts, rgb, radius
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    bpy.context.scene.collection.objects.link(ob)
    return ob


def world(rgb, strength=1.0):
    s = bpy.context.scene
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*rgb, 1)
    bg.inputs["Strength"].default_value = strength
    s.world = w


def camera(loc, target, lens=35.0):
    cd = bpy.data.cameras.new("camera")
    cd.lens = lens
    ob = bpy.data.objects.new("camera", cd)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def sock(sockets, name, typ=None):
    for s in sockets:
        if s.name == name and (typ is None or s.type == typ):
            return s
    raise KeyError((name, typ))


def excluded_collection(name):
    """A collection that is linked to the scene but excluded from the view layer (a common source stash)."""
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    bpy.context.view_layer.layer_collection.children[name].exclude = True
    return col


def scatter_nodes(name, source, density, seed, scale_min, scale_max, tilt):
    """Geometry Nodes: keep the input mesh and add randomly picked, rotated, scaled instances of `source`."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    dist = n.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method = "RANDOM"
    dist.inputs["Density"].default_value = density
    dist.inputs["Seed"].default_value = seed
    info = n.new("GeometryNodeCollectionInfo")
    info.inputs["Collection"].default_value = source
    info.inputs["Separate Children"].default_value = True
    info.inputs["Reset Children"].default_value = True
    inst = n.new("GeometryNodeInstanceOnPoints")
    inst.inputs["Pick Instance"].default_value = True
    rindex = n.new("FunctionNodeRandomValue")
    rindex.data_type = "INT"
    sock(rindex.inputs, "Min", "INT").default_value = 0
    sock(rindex.inputs, "Max", "INT").default_value = len(source.objects) - 1
    sock(rindex.inputs, "Seed").default_value = seed + 1
    rrot = n.new("FunctionNodeRandomValue")
    rrot.data_type = "FLOAT_VECTOR"
    sock(rrot.inputs, "Min", "VECTOR").default_value = (-tilt, -tilt, 0.0)
    sock(rrot.inputs, "Max", "VECTOR").default_value = (tilt, tilt, 2 * PI)
    sock(rrot.inputs, "Seed").default_value = seed + 2
    rscale = n.new("FunctionNodeRandomValue")
    rscale.data_type = "FLOAT_VECTOR"
    sock(rscale.inputs, "Min", "VECTOR").default_value = scale_min
    sock(rscale.inputs, "Max", "VECTOR").default_value = scale_max
    sock(rscale.inputs, "Seed").default_value = seed + 3
    join = n.new("GeometryNodeJoinGeometry")
    L = ng.links.new
    L(gin.outputs[0], dist.inputs["Mesh"])
    L(dist.outputs["Points"], inst.inputs["Points"])
    L(info.outputs["Instances"], inst.inputs["Instance"])
    L(sock(rindex.outputs, "Value", "INT"), inst.inputs["Instance Index"])
    L(sock(rrot.outputs, "Value", "VECTOR"), inst.inputs["Rotation"])
    L(sock(rscale.outputs, "Value", "VECTOR"), inst.inputs["Scale"])
    L(gin.outputs[0], join.inputs[0])
    L(inst.outputs["Instances"], join.inputs[0])
    L(join.outputs[0], gout.inputs[0])
    return ng


# ---------------------------------------------------------------------------------------------
# scenes. Each returns {pass_index: class name} for diagnostics.


def build_plaza():
    """Dense Geometry Nodes instancing of four mesh kinds over a floor in a two-wall corner."""
    s = reset()
    rng = random.Random(11)
    cls = {1: "floor", 2: "wall", 3: "cube", 4: "cylinder", 5: "icosphere", 6: "cone", 7: "block"}
    floor = principled("floor", (0.62, 0.55, 0.45))
    wall = principled("wall", (0.78, 0.76, 0.72))
    mats = {
        3: principled("red", (0.80, 0.08, 0.05)),
        4: principled("teal", (0.05, 0.45, 0.50)),
        5: principled("yellow", (0.85, 0.65, 0.08)),
        6: principled("grey", (0.45, 0.45, 0.48)),
    }
    src = excluded_collection("pieces")
    mesh_object("piece_cube", lift(cube(0.5), 0), [mats[3]], collection=src, index=3)
    mesh_object("piece_cylinder", lift(cylinder(0.22, 0.8), 0), [mats[4]], collection=src, index=4)
    mesh_object("piece_icosphere", lift(icosphere(0.3, 1), 0), [mats[5]], collection=src, index=5)
    mesh_object("piece_cone", lift(cone(0.3, 0.7), 0), [mats[6]], collection=src, index=6)
    ground = mesh_object("floor", plane(6, 6), [floor], index=1)
    ng = scatter_nodes("scatter", src, density=8.0, seed=5, scale_min=(0.6, 0.6, 0.6), scale_max=(1.4, 1.4, 1.9), tilt=0.15)
    ground.modifiers.new("scatter", "NODES").node_group = ng
    mesh_object("wall_back", lift(cube(1.0), 0), [wall], loc=(0, 6.2, 0), scale=(6.4, 0.2, 3.0), index=2)
    mesh_object("wall_left", lift(cube(1.0), 0), [wall], loc=(-6.2, 0, 0), scale=(0.2, 6.0, 3.0), index=2)
    # a few large hand placed blocks so the scene is not only scatter
    for i in range(3):
        mesh_object("block%d" % i, lift(cube(1.0), 0), [mats[3 + i]], loc=(rng.uniform(-3, 3), rng.uniform(-3, 3), 0.001),
                    rot=(0, 0, rng.uniform(0, PI)), scale=(rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2), rng.uniform(0.6, 2.0)), index=7)
    point("warm", (-2.5, -1.5, 4.2), 1100, (1.0, 0.82, 0.62))
    point("cool", (3.5, 2.0, 3.4), 700, (0.65, 0.78, 1.0))
    world((0.12, 0.15, 0.20), 1.0)
    camera((8.0, -8.0, 6.4), (0, 0.3, 0.5), 32)
    return cls


def build_atrium():
    """Enclosed hall: Array and Subsurf modifiers, mirrored and parented transforms, collection instances."""
    s = reset()
    cls = {1: "floor", 2: "wall", 3: "column", 4: "pillow", 5: "parented", 6: "multi", 7: "lantern"}
    floor = principled("floor", (0.55, 0.50, 0.42))
    wall = principled("wall", (0.82, 0.80, 0.76))
    ceil = principled("ceiling", (0.88, 0.88, 0.86))
    stone = principled("stone", (0.60, 0.58, 0.55))
    rose = principled("rose", (0.80, 0.22, 0.28))
    blue = principled("blue", (0.15, 0.30, 0.75))
    green = principled("green", (0.18, 0.55, 0.22))
    amber = principled("amber", (0.90, 0.60, 0.12))
    # room 10 x 10 x 4, camera inside
    mesh_object("floor", lift(cube(1.0), 0), [floor], loc=(0, 0, -0.1), scale=(10, 10, 0.1), index=1)
    mesh_object("ceiling", lift(cube(1.0), 0), [ceil], loc=(0, 0, 4.0), scale=(10, 10, 0.1), index=2)
    mesh_object("wall_n", lift(cube(1.0), 0), [wall], loc=(0, 5.05, 0), scale=(10.2, 0.1, 4), index=2)
    mesh_object("wall_s", lift(cube(1.0), 0), [wall], loc=(0, -5.05, 0), scale=(10.2, 0.1, 4), index=2)
    mesh_object("wall_e", lift(cube(1.0), 0), [wall], loc=(5.05, 0, 0), scale=(0.1, 10, 4), index=2)
    mesh_object("wall_w", lift(cube(1.0), 0), [wall], loc=(-5.05, 0, 0), scale=(0.1, 10, 4), index=2)
    # columns: Array modifier, plus a mirrored (negative scale) copy
    col = mesh_object("columns", lift(cylinder(0.3, 3.9, 20), 0), [stone], loc=(-3.6, 3.0, 0), index=3)
    arr = col.modifiers.new("array", "ARRAY")
    arr.count = 4
    arr.use_relative_offset = False
    arr.use_constant_offset = True
    arr.constant_offset_displace = (2.4, 0, 0)
    col2 = mesh_object("columns_mirrored", lift(cylinder(0.3, 3.9, 20), 0), [stone], loc=(3.6, -3.0, 0), scale=(-1, 1, 1), index=3)
    arr2 = col2.modifiers.new("array", "ARRAY")
    arr2.count = 4
    arr2.use_relative_offset = False
    arr2.use_constant_offset = True
    arr2.constant_offset_displace = (2.4, 0, 0)
    # rounded cubes: Subsurf with the Blender defaults (viewport 1, render 2)
    for i, (m, loc, rot, sc) in enumerate([(rose, (-1.5, 0.5, 0.0), (0, 0, 0.5), (0.9, 0.9, 0.9)), (blue, (1.8, 1.4, 0.0), (0, 0, -0.3), (0.7, 1.1, 0.8))]):
        ob = mesh_object("pillow%d" % i, lift(cube(1.0), 0), [m], loc=loc, rot=rot, scale=sc, index=4)
        ob.modifiers.new("subsurf", "SUBSURF")
    # parent with non-uniform scale and rotated children (sheared world matrices)
    par = bpy.data.objects.new("rig", None)
    par.location, par.rotation_euler, par.scale = (0.5, -2.0, 0.0), (0, 0, 0.7), (1.0, 1.8, 0.6)
    bpy.context.scene.collection.objects.link(par)
    for i in range(3):
        ch = mesh_object("child%d" % i, lift(cube(0.7), 0), [green], loc=(i * 0.9 - 0.9, 0, 0.0), rot=(0.4 * i, 0.2, 0.3 * i), index=5)
        ch.parent = par
    # multi-slot object: two materials split by face index
    bm = lift(cube(1.0), 0)
    for f in bm.faces:
        f.material_index = 0 if f.calc_center_median().z > 0.5 else 1
    mesh_object("twotone", bm, [amber, stone], loc=(-3.2, -1.8, 0), rot=(0, 0, 0.9), scale=(1.1, 0.7, 1.6), index=6)
    # lantern collection instanced by empties
    lc = excluded_collection("lantern")
    mesh_object("lantern_body", lift(icosphere(0.22, 1), 0), [amber], collection=lc, index=7)
    mesh_object("lantern_cap", lift(cone(0.18, 0.2, 12), 0.38), [stone], collection=lc, index=7)
    for i, (x, y, z, r, sc) in enumerate([(-4.0, 1.0, 0.1, 0.3, 1.0), (4.2, 3.5, 0.1, 1.1, 1.6), (0.0, 3.8, 0.1, 2.0, 1.2), (3.0, -4.2, 0.1, 0.6, 0.8)]):
        e = bpy.data.objects.new("lantern%d" % i, None)
        e.instance_type, e.instance_collection = "COLLECTION", lc
        e.location, e.rotation_euler, e.scale = (x, y, z), (0, 0, r), (sc, sc, sc)
        bpy.context.scene.collection.objects.link(e)
    point("warm", (-2.0, 1.0, 3.5), 150, (1.0, 0.80, 0.55))
    point("cool", (3.2, -1.5, 3.2), 110, (0.60, 0.75, 1.0))
    point("low", (0.0, 3.0, 1.0), 25, (1.0, 0.55, 0.30))
    world((0.03, 0.03, 0.04), 1.0)
    camera((4.4, -1.4, 1.6), (-2.5, 2.2, 1.2), 24)
    return cls


def build_gallery():
    """Sealed scene. Vertex instancing, stairs via Array, mixed shader graphs, strong colored sky."""
    s = reset()
    cls = {1: "ground", 2: "stairs", 3: "post", 4: "ball", 5: "slab", 6: "tower"}
    ground = principled("ground", (0.40, 0.46, 0.34))
    step = diffuse("step", (0.70, 0.66, 0.60))
    post = principled("post", (0.55, 0.30, 0.15))
    ball = principled("ball", (0.20, 0.35, 0.80))
    slab = principled("slab", (0.75, 0.75, 0.80))
    # two materials, one is wired in, one is an unused extra Principled left in the tree (artist leftovers)
    tower = principled("tower", (0.85, 0.80, 0.25))
    ex = tower.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    ex.inputs["Base Color"].default_value = (0.1, 0.1, 0.1, 1)
    mesh_object("ground", plane(9, 9), [ground], index=1)
    st = mesh_object("stairs", lift(cube(1.0), 0), [step], loc=(-5.0, -2.0, 0), scale=(1.6, 3.2, 0.25), index=2)
    a = st.modifiers.new("array", "ARRAY")
    a.count = 6
    a.use_relative_offset = False
    a.use_constant_offset = True
    a.constant_offset_displace = (0.9, 0.0, 0.25)
    # duplivert instancing: a flat ring of vertices parents post meshes
    ring = bmesh.new()
    for i in range(14):
        t = 2 * PI * i / 14
        ring.verts.new((3.2 * math.cos(t), 3.2 * math.sin(t) + 0.5, 0.0))
    rob = mesh_object("ring", ring, [], index=1)
    rob.instance_type = "VERTS"
    pm = mesh_object("post", lift(cylinder(0.18, 1.6, 12), 0), [post], index=3)
    pm.parent = rob
    # Vertex instancing: Cycles renders the child only at the parent's vertices, never at its own origin.
    # (The viewport depsgraph also lists the child at the origin: a phantom post the baseline exporter emitted.)
    for i in range(5):
        mesh_object("slab%d" % i, lift(cube(1.0), 0), [slab], loc=(-1.5 + 1.5 * i, -4.5 + 0.9 * (i % 2), 0), rot=(0, 0, 0.4 * i), scale=(0.9, 0.12, 1.1 + 0.3 * i), index=5)
    mesh_object("ball", lift(uvsphere(0.9, 24, 12), 0), [ball], loc=(0.8, 0.4, 0), index=4)
    mesh_object("tower", lift(cube(1.0), 0), [tower], loc=(5.0, 3.5, 0), rot=(0, 0, 0.5), scale=(0.9, 0.9, 4.0), index=6)
    point("sun_ish", (-3.0, -6.0, 7.0), 2600, (1.0, 0.92, 0.80))
    world((0.45, 0.60, 0.85), 0.6)
    camera((7.5, -9.5, 4.5), (0.0, 0.0, 0.8), 40)
    return cls


SCENES = {"plaza": build_plaza, "atrium": build_atrium, "gallery": build_gallery}


# ---------------------------------------------------------------------------------------------
# single-feature probes: one shared diffuse scaffold plus one Blender feature, class 9 = the feature.
# Diffuse materials everywhere (except where the material graph is the feature), so a mismatch is
# a geometry, light, camera or material-reduction mismatch and not unmodellable specular shading.


def probe_scaffold():
    s = reset()
    s.render.resolution_x, s.render.resolution_y = 96, 72
    gray, blue = diffuse("gray", (0.65, 0.65, 0.65)), diffuse("blue", (0.2, 0.3, 0.8))
    mesh_object("floor", lift(cube(1.0), 0), [gray], loc=(0, 0, -0.1), scale=(8, 8, 0.1), index=1)
    mesh_object("wall", lift(cube(1.0), 0), [gray], loc=(0, 4, 0), scale=(8, 0.1, 4), index=2)
    mesh_object("ref_box", lift(cube(1.0), 0), [blue], loc=(-2.2, 0.5, 0), rot=(0, 0, 0.4), scale=(0.8, 0.8, 1.2), index=3)
    point("key", (-1.5, -1.5, 3.2), 260, (1.0, 0.9, 0.8))
    world((0.05, 0.06, 0.08), 1.0)
    camera((0, -6.5, 2.6), (0, 0, 0.8), 38)
    return diffuse("feature", (0.85, 0.2, 0.15))


def feature_cube(mat, loc=(0.6, 0, 0), scale=(1.3, 1.3, 1.3), name="feature", rot=(0, 0, 0.3), collection=None):
    return mesh_object(name, lift(cube(1.0), 0), [mat], loc=loc, rot=rot, scale=scale, collection=collection, index=9)


def pr_base():
    feature_cube(probe_scaffold())


def pr_subsurf_default():
    feature_cube(probe_scaffold()).modifiers.new("subsurf", "SUBSURF")


def pr_subsurf_r3():
    m = feature_cube(probe_scaffold()).modifiers.new("subsurf", "SUBSURF")
    m.levels, m.render_levels = 1, 3


def pr_hide_viewport():
    feature_cube(probe_scaffold()).hide_viewport = True


def pr_hide_eye():
    feature_cube(probe_scaffold()).hide_set(True)


def pr_hide_render():
    feature_cube(probe_scaffold()).hide_render = True


def pr_mod_render_only():
    m = feature_cube(probe_scaffold(), scale=(0.8, 0.8, 0.8)).modifiers.new("array", "ARRAY")
    m.count, m.use_relative_offset = 3, True
    m.relative_offset_displace = (1.4, 0, 0)
    m.show_viewport = False


def pr_mod_viewport_only():
    m = feature_cube(probe_scaffold(), scale=(0.8, 0.8, 0.8)).modifiers.new("array", "ARRAY")
    m.count, m.use_relative_offset = 3, True
    m.relative_offset_displace = (1.4, 0, 0)
    m.show_render = False


def instanced_cube(hide_obj=False, hide_col=False, exclude=True):
    mat = probe_scaffold()
    col = excluded_collection("src") if exclude else bpy.data.collections.new("src")
    if not exclude:
        bpy.context.scene.collection.children.link(col)
    src = feature_cube(mat, loc=(0, 0, 0), name="src_cube", collection=col)
    src.hide_render = hide_obj
    col.hide_render = hide_col
    e = bpy.data.objects.new("inst", None)
    e.instance_type, e.instance_collection = "COLLECTION", col
    e.location, e.rotation_euler = (0.6, 0, 0), (0, 0, 0.3)
    bpy.context.scene.collection.objects.link(e)


def pr_inst_excluded():
    instanced_cube()


def pr_inst_src_hide_render():
    instanced_cube(hide_obj=True)


def pr_inst_col_hide_render():
    instanced_cube(hide_col=True, exclude=False)


def pr_gn_src_hide_render():
    mat = probe_scaffold()
    col = excluded_collection("src")
    src = feature_cube(mat, loc=(0, 0, 0), scale=(0.5, 0.5, 0.5), name="src_cube", collection=col)
    src.hide_render = True
    g = mesh_object("pts", plane(2.5, 1.5), [bpy.data.materials["gray"]], loc=(0.8, 0, 0.01), index=1)
    g.modifiers.new("scatter", "NODES").node_group = scatter_nodes("scatter", col, 2.0, 7, (1, 1, 1), (1.6, 1.6, 1.6), 0.0)


def pr_mat_mix():
    mat = probe_scaffold()
    nt = mat.node_tree
    nt.nodes.clear()
    a, b = nt.nodes.new("ShaderNodeBsdfDiffuse"), nt.nodes.new("ShaderNodeBsdfDiffuse")
    a.inputs["Color"].default_value, b.inputs["Color"].default_value = (0.9, 0.1, 0.1, 1), (0.1, 0.1, 0.9, 1)
    mix, out = nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeOutputMaterial")
    mix.inputs["Fac"].default_value = 0.5
    nt.links.new(a.outputs[0], mix.inputs[1])
    nt.links.new(b.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    feature_cube(mat)


def pr_mat_unwired_first():
    mat = probe_scaffold()
    nt = mat.node_tree
    nt.nodes.clear()
    stray = nt.nodes.new("ShaderNodeBsdfDiffuse")  # created first, not connected to the output
    stray.inputs["Color"].default_value = (0.1, 0.8, 0.1, 1)
    d, out = nt.nodes.new("ShaderNodeBsdfDiffuse"), nt.nodes.new("ShaderNodeOutputMaterial")
    d.inputs["Color"].default_value = (0.85, 0.2, 0.15, 1)
    nt.links.new(d.outputs[0], out.inputs[0])
    feature_cube(mat)


def pr_mat_metallic():
    probe_scaffold()
    feature_cube(principled("metal", (0.85, 0.2, 0.15), metallic=1.0, roughness=1.0))


def pr_mat_principled_plain():
    probe_scaffold()
    feature_cube(principled("plain", (0.85, 0.2, 0.15)))


def pr_cam_shift():
    probe_scaffold()
    bpy.context.scene.camera.data.shift_x = 0.2
    feature_cube(bpy.data.materials["feature"])


def pr_cam_sensor_vertical():
    probe_scaffold()
    bpy.context.scene.camera.data.sensor_fit = "VERTICAL"
    feature_cube(bpy.data.materials["feature"])


def pr_cam_parented_scaled():
    probe_scaffold()
    cam = bpy.context.scene.camera
    par = bpy.data.objects.new("camrig", None)
    par.location, par.rotation_euler, par.scale = (0.0, 0.0, 0.0), (0.0, 0.0, 0.2), (1.5, 1.5, 1.5)
    bpy.context.scene.collection.objects.link(par)
    cam.parent = par
    cam.matrix_parent_inverse = par.matrix_world.inverted()
    par.rotation_euler = (0.0, 0.0, 0.0)
    par.scale = (1.0, 1.0, 1.0)
    feature_cube(bpy.data.materials["feature"])


def pr_light_radius():
    probe_scaffold()
    bpy.data.lights["key"].shadow_soft_size = 0.6
    feature_cube(bpy.data.materials["feature"])


def pr_light_spot_extra():
    probe_scaffold()
    ld = bpy.data.lights.new("spot", "SPOT")
    ld.energy, ld.spot_size = 400, math.radians(50)
    ob = bpy.data.objects.new("spot", ld)
    ob.location = (2.5, -2.5, 3.0)
    ob.rotation_euler = (Vector((0.5, 0.5, 0.5)) - Vector(ob.location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(ob)
    feature_cube(bpy.data.materials["feature"])


def pr_light_area_extra():
    probe_scaffold()
    ld = bpy.data.lights.new("area", "AREA")
    ld.energy, ld.size = 150, 1.5
    ob = bpy.data.objects.new("area", ld)
    ob.location = (2.0, -1.0, 3.5)
    ob.rotation_euler = (math.radians(180), 0, 0)
    bpy.context.scene.collection.objects.link(ob)
    feature_cube(bpy.data.materials["feature"])


def pr_world_strength():
    probe_scaffold()
    world((0.3, 0.35, 0.45), 2.0)
    feature_cube(bpy.data.materials["feature"])


def pr_curve_bevel():
    mat = probe_scaffold()
    cd = bpy.data.curves.new("curve", "CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth, cd.resolution_u, cd.render_resolution_u, cd.bevel_resolution = 0.28, 2, 12, 1
    sp = cd.splines.new("BEZIER")
    sp.bezier_points.add(2)
    for p, co in zip(sp.bezier_points, [(-0.6, 0, 0.3), (0.5, 0, 1.6), (1.8, 0, 0.3)]):
        p.co = co
        p.handle_left_type = p.handle_right_type = "AUTO"
    cd.materials.append(mat)
    ob = bpy.data.objects.new("feature", cd)
    ob.pass_index = 9
    bpy.context.scene.collection.objects.link(ob)


PROBES = {k[3:]: v for k, v in dict(globals()).items() if k.startswith("pr_")}


# ---------------------------------------------------------------------------------------------
# rendering


def write_pfm(path, rgb, w, h):
    import numpy as np

    with open(path, "wb") as f:
        f.write(b"PF\n%d %d\n-1.0\n" % (w, h))
        np.ascontiguousarray(rgb, dtype="<f4").tofile(f)


def render_pixels(path):
    import numpy as np

    s = bpy.context.scene
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(path))
    w, h = img.size
    rgb = np.array(img.pixels[:], dtype="<f4").reshape(h, w, 4)[:, :, :3].copy()
    bpy.data.images.remove(img)
    return rgb, w, h


def render(prefix, spp, seed, threads, with_id):
    s = bpy.context.scene
    s.cycles.samples, s.cycles.seed = spp, seed
    if threads:
        s.render.threads_mode = "FIXED"
        s.render.threads = threads
    prefix = Path(prefix)
    rgb, w, h = render_pixels(str(prefix) + ".exr")
    write_pfm(str(prefix) + ".pfm", rgb, w, h)
    print("fidelity: beauty mean %.6f max %.4f" % (rgb.mean(), rgb.max()))
    if with_id:
        import numpy as np

        m = bpy.data.materials.new("idpass")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        info, comb, em, out = (nt.nodes.new(t) for t in ("ShaderNodeObjectInfo", "ShaderNodeCombineXYZ", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
        nt.links.new(info.outputs["Object Index"], comb.inputs["X"])
        nt.links.new(comb.outputs[0], em.inputs["Color"])
        nt.links.new(em.outputs[0], out.inputs[0])
        s.view_layers[0].material_override = m
        s.cycles.samples = 64
        s.cycles.max_bounces = 0
        s.world = None
        idv, w, h = render_pixels(str(prefix) + ".id.exr")
        write_pfm(str(prefix) + ".id.pfm", idv, w, h)
        print("fidelity: id values", sorted(set(np.round(idv[:, :, 0].ravel(), 3).tolist()))[:12])


def main():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "build":
        out = Path(a[1])
        out.mkdir(parents=True, exist_ok=True)
        for name in a[2:] or list(SCENES):
            cls = SCENES[name]()
            path = out / (name + ".blend")
            bpy.ops.wm.save_as_mainfile(filepath=str(path))
            (out / (name + ".classes.json")).write_text(json.dumps(cls))
            print("fidelity: built", path)
    elif a[0] == "build-probes":
        out = Path(a[1])
        out.mkdir(parents=True, exist_ok=True)
        for name in a[2:] or list(PROBES):
            PROBES[name]()
            bpy.ops.wm.save_as_mainfile(filepath=str(out / (name + ".blend")))
            (out / (name + ".classes.json")).write_text(json.dumps({1: "floor", 2: "wall", 3: "ref_box", 9: "feature"}))
            print("fidelity: built probe", name)
    elif a[0] == "render":
        opts = {"--spp": 1024, "--seed": 0, "--threads": 0}
        i = 2
        while i < len(a):
            if a[i] in opts:
                opts[a[i]] = int(a[i + 1])
                i += 2
            else:
                i += 1
        render(a[1], opts["--spp"], opts["--seed"], opts["--threads"], "--no-id" not in a)
    else:
        raise SystemExit(__doc__)


main()
