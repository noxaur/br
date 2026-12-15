"""Held-out exporter fidelity fixture "foundry": dense varied instancing, sheared/mirrored/nested transforms,
eight point lights (some instanced, one viewport-disabled), diffuse-only materials, and a deliberate set of
render-vs-viewport differences. Complements tests/fidelity_scenes.py (plaza, atrium, gallery and probes).

One file, two roles:
  * inside Blender (bpy importable):  bl-build OUTDIR | bl-render PREFIX [...] | bl-geom OUT.json --mode render|viewport
  * plain python3 driver (numpy):     build | freeze | geom | refs | export | verify | masks | render | compare | all

Every material belongs to exactly one diagnostic class (pass_index == class id), so geometry can be checked per
class in three independent ways: the RENDER depsgraph (what Cycles renders, read through a tiny RenderEngine),
the VIEWPORT depsgraph (what bpy.context.evaluated_depsgraph_get() and the baseline exporter see), and the
exported .br file. References are linear Cycles CPU renders with two independent seeds (no denoise, no adaptive
sampling, no clamping, box filter, 3 bounces = br depth 4), plus an Object Index pass for masks.

Reproduce everything (heavy steps take flock on --lock and time only the child process):
  python3 tests/fidelity_heldout.py all --work build/fidelity/heldout \
      --blender blender --exporter tools/export_blender.py \
      --br build/br --threads 4
Each step can also be run on its own, in that order; steps after `freeze` refuse to run if the frozen fixture
(.blend, classes.json, this file) changed.

Render-vs-viewport differences built in (class: what differs):
   5 subsurf_render     Subsurf levels 0, render_levels 1 and 2
   6 simplify_subsurf   Subsurf 1/1, but Scene Simplify viewport max subdivision 0 (render 6)
   7 render_only_mod    Array modifier with show_viewport off
   8 viewport_only_mod  Displace modifier with show_render off
   9 hide_viewport      object disabled in viewports + collection disabled in viewports
  10 hide_eye           object hidden in the view layer (eye icon)
   3 gn_dense           Geometry Nodes switch on Is Viewport: density 1.0 viewport, 3.5 render
   4 particles          hair particles instancing a collection: display 25 %, 1 vs 2 children, simplify 0.5
  12 face_vert_inst     the instanced children themselves are drawn in the viewport at their own place, not rendered
  14 curve_pipe         curve resolution_u 2 vs render_resolution_u 6; also listed twice in object_instances
                        (curve object + its geometry-set mesh), which the baseline exporter exports twice
  -- light              a point light disabled in viewports (rendered by Cycles)
Controls that should match in both: 13 instancer_self (FACES instancer grid, visible in both), 11 nested_inst (nested collection instances under a mirrored, sheared
rig), 12 face_vert_inst (instances on faces/verts incl. instance scale and vertex rotation), 15 sheared
(non-uniform parent scale, delta transforms, Track To constraint), 16 lamp_post (collection instance that
carries a point light), 17 hide_render (absent from both).
"""
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

try:
    import bpy  # noqa: F401

    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False

NAME = "foundry"
RES = (160, 120)
PI = math.pi
CLASSES = {
    1: "floor", 2: "wall", 3: "gn_dense", 4: "particles", 5: "subsurf_render", 6: "simplify_subsurf",
    7: "render_only_mod", 8: "viewport_only_mod", 9: "hide_viewport", 10: "hide_eye", 11: "nested_inst",
    12: "face_vert_inst", 13: "instancer_self", 14: "curve_pipe", 15: "sheared", 16: "lamp_post", 17: "hide_render",
}
REF_SEEDS = {"refA": 101, "refB": 202}
GN_DENSITY = (1.0, 3.5)  # (viewport, render) points per unit area
TRI_BUDGET = (500, 3000)  # both the exported (viewport) .br and the render census must land in this range


# =============================================================================================
# Blender side
# =============================================================================================

if IN_BLENDER:
    import bmesh
    from mathutils import Vector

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

    MATS = {}

    def mat(cls, tag=""):
        """Diffuse BSDF material owned by one class. Several per class are allowed (tag), never shared."""
        key = (cls, tag)
        if key in MATS:
            return MATS[key]
        rng = random.Random(1000 + cls * 31 + len(tag))
        base = {
            1: (0.50, 0.47, 0.42), 2: (0.74, 0.72, 0.68), 3: (0.10, 0.48, 0.52), 4: (0.48, 0.44, 0.38),
            5: (0.82, 0.22, 0.20), 6: (0.86, 0.62, 0.12), 7: (0.30, 0.55, 0.22), 8: (0.62, 0.30, 0.70),
            9: (0.20, 0.34, 0.80), 10: (0.80, 0.45, 0.30), 11: (0.70, 0.70, 0.30), 12: (0.25, 0.70, 0.62),
            13: (0.90, 0.90, 0.90), 14: (0.45, 0.45, 0.50), 15: (0.75, 0.25, 0.50), 16: (0.30, 0.28, 0.26),
            17: (0.95, 0.05, 0.95),
        }[cls]
        rgb = tuple(min(0.95, max(0.03, c + (rng.uniform(-0.12, 0.12) if tag else 0.0))) for c in base)
        m = bpy.data.materials.new("c%02d_%s%s" % (cls, CLASSES[cls], ("_" + tag) if tag else ""))
        nt = m.node_tree if m.node_tree else None
        if nt is None:
            m.use_nodes = True
            nt = m.node_tree
        nt.nodes.clear()
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (*rgb, 1)
        d.inputs["Roughness"].default_value = 0.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(d.outputs[0], out.inputs[0])
        m.diffuse_color = (*rgb, 1)
        MATS[key] = m
        return m

    def obj(name, bm, cls, mats=None, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), collection=None):
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for m in mats or [mat(cls)]:
            me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        ob.location, ob.rotation_euler, ob.scale = loc, rot, scale
        ob.pass_index = cls
        (collection or bpy.context.scene.collection).objects.link(ob)
        return ob

    def empty(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None):
        e = bpy.data.objects.new(name, None)
        e.location, e.rotation_euler, e.scale = loc, rot, scale
        e.parent = parent
        bpy.context.scene.collection.objects.link(e)
        return e

    def lift(bm, z=0.0):
        low = min(v.co.z for v in bm.verts)
        for v in bm.verts:
            v.co.z += z - low
        return bm

    def cube(size=1.0):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=size)
        return bm

    def box(sx, sy, sz):
        bm = cube(1.0)
        for v in bm.verts:
            v.co.x, v.co.y, v.co.z = v.co.x * sx, v.co.y * sy, v.co.z * sz
        return lift(bm)

    def cylinder(r, h, seg=8):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r, radius2=r, depth=h)
        return lift(bm)

    def cone(r, h, seg=8):
        """Apex + ring + one bottom n-gon; no collapsed cap (zero-area faces are forbidden in the .br)."""
        bm = bmesh.new()
        ring = [bm.verts.new((r * math.cos(2 * PI * i / seg), r * math.sin(2 * PI * i / seg), 0.0)) for i in range(seg)]
        apex = bm.verts.new((0.0, 0.0, h))
        for i in range(seg):
            bm.faces.new((ring[i], ring[(i + 1) % seg], apex))
        bm.faces.new(list(reversed(ring)))
        return bm

    def ico(r, sub=0):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
        return bm

    def grid(sx, sy, nx=1, ny=1):
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=nx, y_segments=ny, size=1.0)
        for v in bm.verts:
            v.co.x *= sx
            v.co.y *= sy
        return bm

    def point(name, loc, watts, rgb, collection=None, parent=None):
        ld = bpy.data.lights.new(name, "POINT")
        ld.energy, ld.color, ld.shadow_soft_size = watts, rgb, 0.0
        ob = bpy.data.objects.new(name, ld)
        ob.location = loc
        ob.parent = parent
        (collection or bpy.context.scene.collection).objects.link(ob)
        return ob

    def stash(name):
        """Collection linked to the scene but excluded from the view layer (instancing source)."""
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
        bpy.context.view_layer.layer_collection.children[name].exclude = True
        return col

    def sock(sockets, name, typ=None):
        for s in sockets:
            if s.name == name and (typ is None or s.type == typ):
                return s
        raise KeyError((name, typ))

    def gn_viewport_switch_scatter(source, dens_view, dens_render, seed):
        """Points on faces, density switched by Is Viewport; pick/rotate/scale instances of `source`."""
        ng = bpy.data.node_groups.new("scatter_isviewport", "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n, L = ng.nodes, ng.links.new
        gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
        isv = n.new("GeometryNodeIsViewport")
        sw = n.new("GeometryNodeSwitch")
        sw.input_type = "FLOAT"
        sw.inputs["False"].default_value = dens_render
        sw.inputs["True"].default_value = dens_view
        dist = n.new("GeometryNodeDistributePointsOnFaces")
        dist.distribute_method = "RANDOM"
        dist.inputs["Seed"].default_value = seed
        info = n.new("GeometryNodeCollectionInfo")
        info.inputs["Collection"].default_value = source
        info.inputs["Separate Children"].default_value = True
        info.inputs["Reset Children"].default_value = True
        inst = n.new("GeometryNodeInstanceOnPoints")
        inst.inputs["Pick Instance"].default_value = True
        ri = n.new("FunctionNodeRandomValue")
        ri.data_type = "INT"
        sock(ri.inputs, "Min", "INT").default_value = 0
        sock(ri.inputs, "Max", "INT").default_value = len(source.objects) - 1
        sock(ri.inputs, "Seed").default_value = seed + 1
        rr = n.new("FunctionNodeRandomValue")
        rr.data_type = "FLOAT_VECTOR"
        sock(rr.inputs, "Min", "VECTOR").default_value = (-0.6, -0.6, 0.0)
        sock(rr.inputs, "Max", "VECTOR").default_value = (0.6, 0.6, 2 * PI)
        sock(rr.inputs, "Seed").default_value = seed + 2
        rs = n.new("FunctionNodeRandomValue")
        rs.data_type = "FLOAT_VECTOR"
        sock(rs.inputs, "Min", "VECTOR").default_value = (0.5, 0.5, 0.5)
        sock(rs.inputs, "Max", "VECTOR").default_value = (1.3, 1.1, 2.0)
        sock(rs.inputs, "Seed").default_value = seed + 3
        L(isv.outputs[0], sw.inputs["Switch"])
        L(sw.outputs[0], dist.inputs["Density"])
        L(gin.outputs[0], dist.inputs["Mesh"])
        L(dist.outputs["Points"], inst.inputs["Points"])
        L(info.outputs["Instances"], inst.inputs["Instance"])
        L(sock(ri.outputs, "Value", "INT"), inst.inputs["Instance Index"])
        L(sock(rr.outputs, "Value", "VECTOR"), inst.inputs["Rotation"])
        L(sock(rs.outputs, "Value", "VECTOR"), inst.inputs["Scale"])
        L(inst.outputs["Instances"], gout.inputs[0])  # the patch itself is not output: only instances
        return ng

    def build():
        s = reset()
        rng = random.Random(20261215)
        MATS.clear()
        # simplify: viewport max subdivision 0 and half child particles, render untouched
        s.render.use_simplify = True
        s.render.simplify_subdivision = 0
        s.render.simplify_subdivision_render = 6
        s.render.simplify_child_particles = 0.5
        s.render.simplify_child_particles_render = 1.0

        # --- yard: floor 16 x 12, back wall (y=+6), left wall (x=-8), low right parapet
        obj("floor", box(16, 12, 0.1), 1, loc=(0, 0, -0.1))
        obj("wall_back", box(16.4, 0.3, 4.5), 2, loc=(0, 6.15, -0.1))
        obj("wall_left", box(0.3, 12, 4.5), 2, loc=(-8.15, 0, -0.1))
        obj("parapet", box(0.3, 7, 0.9), 2, loc=(7.6, 1.5, -0.1))

        # --- 3 gn_dense: Is Viewport switched scatter on a rotated patch (patch itself not output)
        src3 = stash("gn_pieces")
        obj("gp_cube", box(0.35, 0.35, 0.35), 3, mats=[mat(3, "a")], collection=src3)
        obj("gp_cyl", cylinder(0.14, 0.6, 6), 3, mats=[mat(3, "b")], collection=src3)
        obj("gp_cone", cone(0.2, 0.45, 6), 3, mats=[mat(3, "c")], collection=src3)
        obj("gp_ico", lift(ico(0.2)), 3, mats=[mat(3, "d")], collection=src3)
        patch = obj("gn_patch", grid(1.8, 1.2), 3, loc=(-1.6, -1.2, 0.0), rot=(0, 0, 0.35))
        patch.modifiers.new("scatter", "NODES").node_group = gn_viewport_switch_scatter(src3, GN_DENSITY[0], GN_DENSITY[1], 17)

        # --- 4 particles: hair particles instancing rocks from a collection on a low mound (the emitter, class 1)
        src4 = stash("rocks")
        for i in range(3):
            bm = cube(1.0)
            r2 = random.Random(70 + i)
            for v in bm.verts:
                v.co.x, v.co.y, v.co.z = (v.co.x * r2.uniform(0.6, 1.3), v.co.y * r2.uniform(0.6, 1.3), v.co.z * r2.uniform(0.5, 1.0))
            obj("rock%d" % i, bm, 4, mats=[mat(4, "r%d" % i)], collection=src4)
        mound = obj("mound", grid(1.6, 1.2, 8, 6), 1, loc=(-1.4, 2.6, 0.0))
        for v in mound.data.vertices:
            v.co.z = 0.35 * math.exp(-(v.co.x ** 2 / 1.3 + v.co.y ** 2 / 0.8))
        psm = mound.modifiers.new("rocks", "PARTICLE_SYSTEM")
        ps = psm.particle_system
        ps.seed = 3
        p = ps.settings
        p.type = "HAIR"
        p.count = 20
        p.hair_length = 0.4
        p.use_advanced_hair = True
        p.render_type = "COLLECTION"
        p.instance_collection = src4
        p.use_collection_pick_random = True
        p.particle_size = 1.5
        p.size_random = 0.6
        p.use_rotations = True
        p.rotation_mode = "OB_Z"
        p.phase_factor_random = 2.0
        p.rotation_factor_random = 0.5
        p.display_percentage = 25
        p.child_type = "SIMPLE"
        p.child_percent = 1
        p.rendered_child_count = 2
        p.child_radius = 0.35
        mound.show_instancer_for_render = True  # emitter rendered (default), viewport too

        # --- 5 subsurf_render: faceted icospheres and blocks, levels 0 / render 3
        for i, (loc, sc, lv) in enumerate([((1.6, 2.6, 0.0), (0.9, 0.9, 0.9), 1), ((3.0, 3.4, 0.0), (0.6, 1.1, 1.4), 2)]):
            o = obj("sub_r%d" % i, lift(ico(0.8)) if i == 0 else box(1.0, 1.0, 1.0), 5, loc=loc, rot=(0, 0, 0.4 * i), scale=sc)
            m = o.modifiers.new("subsurf", "SUBSURF")
            m.levels, m.render_levels = 0, lv

        # --- 6 simplify_subsurf: subsurf 2/2, viewport capped to 0 by Scene Simplify
        for i, loc in enumerate([(4.6, 0.6, 0.0), (5.6, 2.4, 0.0)]):
            o = obj("sub_s%d" % i, box(1.1, 0.9, 1.2 + 0.6 * i), 6, loc=loc, rot=(0, 0, -0.5 + 0.7 * i))
            m = o.modifiers.new("subsurf", "SUBSURF")
            m.levels, m.render_levels = 1, 1

        # --- 7 render_only_mod: a row of crates from an Array that is off in the viewport
        o = obj("crate_row", box(0.55, 0.55, 0.55), 7, loc=(-6.6, -3.8, 0.0), rot=(0, 0, 0.15))
        a = o.modifiers.new("array", "ARRAY")
        a.count, a.use_relative_offset, a.use_constant_offset = 6, False, True
        a.constant_offset_displace = (0.62, 0.18, 0.0)
        a.show_viewport = False
        o2 = obj("crate_stack", box(0.5, 0.5, 0.5), 7, loc=(-7.3, -1.6, 0.0), rot=(0, 0, -0.3))
        a2 = o2.modifiers.new("array", "ARRAY")
        a2.count, a2.use_relative_offset, a2.use_constant_offset = 4, False, True
        a2.constant_offset_displace = (0.05, 0.0, 0.52)
        a2.show_viewport = False

        # --- 8 viewport_only_mod: Displace (inflate) that is off in the render
        bm = cube(1.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
        o = obj("puffy", lift(bm), 8, loc=(2.8, -2.4, 0.0), rot=(0, 0, 0.6), scale=(1.0, 0.8, 0.9))
        d = o.modifiers.new("inflate", "DISPLACE")
        d.strength = 0.6
        d.show_render = False

        # --- 9 hide_viewport: object disabled in viewports, plus a viewport-disabled collection
        o = obj("beam_a", box(3.0, 0.25, 0.35), 9, loc=(-2.4, 4.6, 1.6), rot=(0, 0.25, 0.1))
        o.hide_viewport = True
        hv = bpy.data.collections.new("viewport_disabled")
        s.collection.children.link(hv)
        hv.hide_viewport = True
        obj("barrel", cylinder(0.45, 1.1, 12), 9, loc=(-3.4, 0.9, 0.0), collection=hv)

        # --- 10 hide_eye: hidden in the view layer (eye icon) but rendered
        o = obj("sign_post", box(0.2, 0.2, 2.2), 10, loc=(6.4, -1.8, 0.0), rot=(0, 0, 0.2))
        o2 = obj("sign_board", box(1.3, 0.12, 0.7), 10, loc=(6.4, -1.8, 1.7), rot=(0, 0, 0.9))
        o.hide_set(True)
        o2.hide_set(True)

        # --- 11 nested_inst: jar -> shelf collection (with a jar collection instance) -> instanced under a mirrored, sheared rig
        jars = stash("jars")
        for i in range(2):
            obj("jar%d" % i, cylinder(0.10 + 0.03 * i, 0.25 + 0.08 * i, 6), 11, mats=[mat(11, "j%d" % i)], loc=(0.3 * i - 0.15, 0, 0), collection=jars)
        shelf = stash("shelf")
        obj("shelf_board", box(1.0, 0.35, 0.06), 11, mats=[mat(11, "board")], collection=shelf)
        for k in range(2):
            e = bpy.data.objects.new("shelf_jars%d" % k, None)
            e.instance_type, e.instance_collection = "COLLECTION", jars
            e.location, e.rotation_euler, e.scale = (0.0, 0.0, 0.06), (0, 0, PI * k + 0.2), (1.0, 1.0, 1.0 + 0.4 * k)
            shelf.objects.link(e)
        rig = empty("shelf_rig", loc=(-4.4, 5.3, 0.4), rot=(0, 0, 0.12), scale=(-2.2, 1.3, 1.6))  # mirrored
        for k in range(3):
            e = empty("shelf%d" % k, loc=(0.0, 0.0, 0.9 * k), rot=(0.0, 0.0, 0.25 * k), scale=(1.0, 1.0 + 0.2 * k, 0.9), parent=rig)
            e.instance_type, e.instance_collection = "COLLECTION", shelf

        # --- 12/13 face_vert_inst: cones instanced on the faces of a tilted grid (13 = instancer mesh itself)
        # instanced children must be in the view layer (FACES/VERTS instancing iterates evaluated children)
        stud = obj("stud", cone(0.12, 0.35, 8), 12)
        fg = obj("stud_grid", grid(1.4, 1.0, 4, 3), 13, loc=(0.8, -4.2, 0.6), rot=(0.55, 0.0, -0.25), scale=(1.0, 1.3, 1.0))
        stud.parent = fg  # instance_type FACES instances children
        fg.instance_type = "FACES"
        fg.use_instance_faces_scale = True
        fg.instance_faces_scale = 1.6
        # verts instancing with vertex rotation on a wavy ring; rendered child is the bolt
        ring = bmesh.new()
        for i in range(12):
            t = 2 * PI * i / 12
            ring.verts.new((1.1 * math.cos(t), 1.1 * math.sin(t), 0.25 * math.sin(3 * t)))
        ring.verts.ensure_lookup_table()
        for i in range(12):
            ring.edges.new((ring.verts[i], ring.verts[(i + 1) % 12]))
        rob = obj("bolt_ring", ring, 13, loc=(-3.2, -3.4, 0.9), rot=(0.3, -0.2, 0.0))
        rob.instance_type = "VERTS"
        rob.use_instance_vertices_rotation = True
        bolt = obj("bolt", box(0.22, 0.08, 0.3), 12, mats=[mat(12, "bolt")], loc=(0, 0, 0))
        bolt.parent = rob

        # --- 14 curve_pipe: bevelled curves, resolution 2 viewport / 16 render
        for i, pts in enumerate([[(-7.8, 5.6, 3.2), (-3.0, 5.7, 2.2), (2.0, 5.5, 3.6), (7.0, 5.6, 2.6)]]):
            cd = bpy.data.curves.new("pipe%d" % i, "CURVE")
            cd.dimensions = "3D"
            cd.bevel_depth, cd.bevel_resolution = 0.16, 1
            cd.resolution_u, cd.render_resolution_u = 2, 6
            sp = cd.splines.new("BEZIER")
            sp.bezier_points.add(len(pts) - 1)
            for bp, co in zip(sp.bezier_points, pts):
                bp.co = co
                bp.handle_left_type = bp.handle_right_type = "AUTO"
            cd.materials.append(mat(14))
            o = bpy.data.objects.new("pipe%d" % i, cd)
            o.pass_index = 14
            s.collection.objects.link(o)

        # --- 15 sheared: rotated children of a non-uniformly scaled parent, delta transforms, Track To
        par = empty("shear_rig", loc=(3.6, 1.6, 0.0), rot=(0, 0, 0.8), scale=(1.6, 0.6, 1.1))
        for i in range(4):
            ch = obj("sheared%d" % i, box(0.5, 0.5, 0.5), 15, mats=[mat(15, "k%d" % (i % 2))], loc=(0.7 * i - 1.0, 0.0, 0.2 * i), rot=(0.5 * i, 0.3, 0.7 * i))
            ch.parent = par
            ch.delta_location = (0.0, 0.1 * i, 0.0)
            ch.delta_rotation_euler = (0.0, 0.0, 0.2 * i)
            ch.delta_scale = (1.0, 1.0 + 0.15 * i, 1.0)
        tgt = empty("track_target", loc=(-1.0, -6.0, 3.0))
        vane = obj("vane", box(0.9, 0.05, 0.6), 15, mats=[mat(15, "vane")], loc=(5.6, 4.2, 2.6))
        c = vane.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Y", "UP_Z"

        # --- 16 lamp_post: collection instance carrying a mesh and a point light
        lamp = stash("lamp")
        obj("lamp_pole", cylinder(0.06, 2.0, 6), 16, collection=lamp)
        obj("lamp_head", lift(ico(0.14), 2.0), 16, mats=[mat(16, "head")], collection=lamp)
        point("lamp_light", (0.0, 0.0, 2.6), 70.0, (1.0, 0.62, 0.30), collection=lamp)
        for i, (x, y, r, sc) in enumerate([(-4.5, -1.0, 0.0, 1.0), (1.0, 0.8, 0.7, 1.15), (5.0, -3.8, 1.4, 0.9), (-1.0, 5.2, 2.1, 1.0)]):
            e = empty("lamp%d" % i, loc=(x, y, 0.0), rot=(0, 0, r), scale=(sc, sc, sc))
            e.instance_type, e.instance_collection = "COLLECTION", lamp

        # --- 17 hide_render control (absent in both)
        o = obj("hidden_render", box(1.2, 1.2, 1.2), 17, loc=(0.0, -1.0, 0.0))
        o.hide_render = True

        # --- lights: key, fill, rim, parented, viewport-disabled (plus 4 instanced lamp lights)
        point("key", (-3.5, -5.0, 6.5), 2200.0, (1.0, 0.90, 0.78))
        point("fill", (7.0, -1.0, 4.0), 500.0, (0.62, 0.74, 1.0))
        point("rim", (2.5, 5.2, 3.8), 260.0, (0.95, 1.0, 0.85))
        lr = empty("light_rig", loc=(-5.5, -0.5, 1.0), rot=(0, 0, 0.6), scale=(2.0, 0.5, 1.5))
        point("parented", (0.4, 1.0, 1.0), 120.0, (1.0, 0.75, 0.9), parent=lr)
        hl = point("viewport_disabled_light", (3.5, -4.8, 2.2), 300.0, (0.55, 1.0, 0.6))
        hl.hide_viewport = True

        # --- world, camera
        w = bpy.data.worlds.new("world")
        w.use_nodes = True
        bg = w.node_tree.nodes["Background"]
        bg.inputs["Color"].default_value = (0.10, 0.12, 0.16, 1)
        bg.inputs["Strength"].default_value = 1.0
        s.world = w
        cd = bpy.data.cameras.new("camera")
        cd.lens = 22.0
        cam = bpy.data.objects.new("camera", cd)
        cam.location = (6.4, -7.9, 4.7)
        cam.rotation_euler = (Vector((-1.9, 1.5, 0.9)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        s.collection.objects.link(cam)
        s.camera = cam
        return {k: v for k, v in CLASSES.items()}

    # ------------------------------------------------------------------ geometry census

    def census(dg, cycles_rule):
        """Per material: triangle count, total area, area-weighted centroid, instance count; lights.
        cycles_rule=False uses the baseline exporter's object filter (MESH/CURVE/SURF/META/FONT + to_mesh), so the
        viewport census must equal the exported .br. cycles_rule=True mirrors Cycles' sync, which only takes
        instances whose object data is a Mesh: a legacy curve object is skipped there, because its evaluated mesh
        also arrives as a separate geometry-set instance (the exporter rule counts such curves twice)."""
        per_mat, inst_count, lights, skipped = {}, {}, [], []
        for inst in dg.object_instances:
            ob = inst.object
            if ob.hide_render or not inst.show_self:
                continue
            mw = inst.matrix_world
            if ob.type == "LIGHT":
                c, e = ob.data.color, ob.data.energy
                lights.append({"name": ob.name, "type": ob.data.type, "pos": list(mw.translation), "rgb_w": [c[0] * e, c[1] * e, c[2] * e]})
                continue
            if ob.type not in {"MESH", "CURVE", "SURF", "META", "FONT"}:
                continue
            if cycles_rule and not isinstance(ob.data, bpy.types.Mesh):
                skipped.append(ob.name)
                continue
            me = ob.to_mesh()
            if me is None:
                continue
            me.calc_loop_triangles()
            names = [sl.material.name if sl.material else "default" for sl in ob.material_slots] or ["default"]
            co = [mw @ v.co for v in me.vertices]
            seen = set()
            for t in me.loop_triangles:
                n = names[min(t.material_index, len(names) - 1)]
                a, b, cc = (co[i] for i in t.vertices)
                cr = (b - a).cross(cc - a)
                ar = cr.length / 2
                r = per_mat.setdefault(n, {"tris": 0, "area": 0.0, "cx": 0.0, "cy": 0.0, "cz": 0.0, "degenerate": 0, "min_sin": 1.0})
                r["tris"] += 1
                den = (b - a).length * (cc - a).length
                r["degenerate"] += int(cr.length_squared == 0.0)
                r["min_sin"] = min(r["min_sin"], cr.length / den if den > 0 else 0.0)
                r["area"] += ar
                m3 = (a + b + cc) / 3
                r["cx"] += ar * m3.x
                r["cy"] += ar * m3.y
                r["cz"] += ar * m3.z
                seen.add(n)
            for n in seen:
                inst_count[n] = inst_count.get(n, 0) + 1
            ob.to_mesh_clear()
        for n, r in per_mat.items():
            for k in ("cx", "cy", "cz"):
                r[k] = r[k] / r["area"] if r["area"] > 0 else 0.0
            r["instances"] = inst_count.get(n, 0)
        return {"mode": dg.mode, "rule": "cycles" if cycles_rule else "exporter", "skipped_non_mesh": sorted(skipped),
                "materials": per_mat, "lights": sorted(lights, key=lambda l: l["pos"])}

    def geom(out, mode):
        if mode == "viewport":
            res = census(bpy.context.evaluated_depsgraph_get(), cycles_rule=False)
            Path(out).write_text(json.dumps(res, indent=1, sort_keys=True))
            return
        holder = {}

        class CensusEngine(bpy.types.RenderEngine):
            bl_idname = "HELDOUT_CENSUS"
            bl_label = "held-out census"

            def render(self, depsgraph):
                holder["res"] = census(depsgraph, cycles_rule=True)
                r = self.begin_result(0, 0, 4, 4)
                self.end_result(r)

        bpy.utils.register_class(CensusEngine)
        s = bpy.context.scene
        s.render.engine = "HELDOUT_CENSUS"
        bpy.ops.render.render()
        bpy.utils.unregister_class(CensusEngine)
        res = holder["res"]
        assert res["mode"] == "RENDER", res["mode"]
        Path(out).write_text(json.dumps(res, indent=1, sort_keys=True))

    # ------------------------------------------------------------------ Cycles references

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
        import numpy as np

        s = bpy.context.scene
        assert s.render.engine == "CYCLES" and not s.cycles.use_denoising and not s.cycles.use_adaptive_sampling
        s.cycles.samples, s.cycles.seed = spp, seed
        if threads:
            s.render.threads_mode = "FIXED"
            s.render.threads = threads
        rgb, w, h = render_pixels(str(prefix) + ".exr")
        write_pfm(str(prefix) + ".pfm", rgb, w, h)
        print("heldout: beauty %dx%d mean %.6f max %.4f" % (w, h, rgb.mean(), rgb.max()))
        if with_id:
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
            print("heldout: id values", sorted(set(np.round(idv[:, :, 0].ravel()).astype(int).tolist())))

    def blender_main(a):
        if a[0] == "bl-build":
            out = Path(a[1])
            out.mkdir(parents=True, exist_ok=True)
            cls = build()
            bpy.ops.wm.save_as_mainfile(filepath=str(out / (NAME + ".blend")), compress=False)
            (out / (NAME + ".classes.json")).write_text(json.dumps(cls))
            print("heldout: built", out / (NAME + ".blend"))
        elif a[0] == "bl-geom":
            geom(a[1], a[a.index("--mode") + 1])
        elif a[0] == "bl-render":
            opts = {"--spp": 1024, "--seed": 0, "--threads": 0}
            for k in opts:
                if k in a:
                    opts[k] = int(a[a.index(k) + 1])
            render(a[1], opts["--spp"], opts["--seed"], opts["--threads"], "--no-id" not in a)
        else:
            raise SystemExit(__doc__)


# =============================================================================================
# driver side (plain python3 + numpy)
# =============================================================================================

HERE = Path(__file__).resolve()


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Ctx:
    def __init__(self, a):
        self.a = a
        self.work = Path(a.work)
        for d in ("scenes", "refs", "logs", "geom", "masks", "out/before"):
            (self.work / d).mkdir(parents=True, exist_ok=True)
        self.blend = self.work / "scenes" / (NAME + ".blend")
        self.cmds = self.work / "COMMANDS.txt"

    def run(self, cmd, log, step, heavy=True, extra=None):
        """Run one child process, optionally under flock(--lock). Timing/RSS cover the child only."""
        import csv
        import fcntl

        cmd = [str(c) for c in cmd]
        with open(self.cmds, "a") as f:
            f.write(("flock %s " % self.a.lock if heavy else "") + " ".join(cmd) + "\n")
        lockf, waited = None, 0.0
        if heavy:
            lockf = open(self.a.lock, "a")
            t = time.perf_counter()
            fcntl.flock(lockf, fcntl.LOCK_EX)
            waited = time.perf_counter() - t
        try:
            with open(self.work / "logs" / log, "wb") as fh:
                fh.write(("# " + " ".join(cmd) + "\n").encode())
                fh.flush()
                t0 = time.perf_counter()
                p = __import__("subprocess").Popen(cmd, stdout=fh, stderr=__import__("subprocess").STDOUT)
                _, status, ru = os.wait4(p.pid, 0)
                wall = time.perf_counter() - t0
        finally:
            if lockf:
                fcntl.flock(lockf, fcntl.LOCK_UN)
                lockf.close()
        rc = os.waitstatus_to_exitcode(status)
        rec = dict({"step": step}, **(extra or {}), wall_s=round(wall, 3), cpu_s=round(ru.ru_utime + ru.ru_stime, 3),
                   peak_rss_mib=round(ru.ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024), 1), lock_wait_s=round(waited, 3), rc=rc, log=log)
        path = self.work / "costs.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["step", "detail", "wall_s", "cpu_s", "peak_rss_mib", "lock_wait_s", "rc", "log"])
            if new:
                w.writeheader()
            rec.setdefault("detail", "")
            w.writerow(rec)
        print("  %-14s %-28s wall %7.2fs cpu %8.2fs rss %7.1f MiB (lock wait %.1fs)" % (step, rec["detail"], wall, rec["cpu_s"], rec["peak_rss_mib"], waited))
        if rc:
            raise SystemExit("failed (%d), see %s" % (rc, self.work / "logs" / log))
        return rec

    def blender(self, *args, blend=None):
        b = [self.a.blender, "-b", "--factory-startup"] + ([blend] if blend else [])
        return b + ["--python-exit-code", "1", "-P", HERE, "--"] + list(args)

    def check_frozen(self):
        fz = self.work / "FROZEN.json"
        if not fz.exists():
            raise SystemExit("fixture not frozen: run `freeze` first")
        want = json.loads(fz.read_text())["sha256"]
        for p, h in want.items():
            if sha256(p) != h:
                raise SystemExit("frozen fixture changed: %s" % p)


def step_build(c):
    c.run(c.blender("bl-build", c.work / "scenes"), "build.log", "build")
    # determinism: an independent second build into rebuild/ (compared by geometry census in `geom`)
    c.run(c.blender("bl-build", c.work / "rebuild"), "rebuild.log", "build", extra={"detail": "rebuild"})


def step_freeze(c):
    files = [c.blend, c.work / "scenes" / (NAME + ".classes.json"), HERE]
    fz = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sha256": {str(p): sha256(p) for p in files}}
    (c.work / "FROZEN.json").write_text(json.dumps(fz, indent=1))
    print("frozen:", json.dumps(fz["sha256"], indent=1))


def step_geom(c):
    c.check_frozen()
    for blend, tag in ((c.blend, ""), (c.work / "rebuild" / (NAME + ".blend"), "rebuild.")):
        for mode in ("render", "viewport"):
            out = c.work / "geom" / ("%s%s.json" % (tag, mode))
            c.run(c.blender("bl-geom", out, "--mode", mode, blend=blend), "geom.%s%s.log" % (tag, mode), "geom", extra={"detail": tag + mode})
    for mode in ("render", "viewport"):
        x = json.loads((c.work / "geom" / ("%s.json" % mode)).read_text())
        y = json.loads((c.work / "geom" / ("rebuild.%s.json" % mode)).read_text())
        print("  rebuild identical census (%s): %s" % (mode, x == y))
        if x != y:
            raise SystemExit("non-deterministic build: %s census differs" % mode)


def step_refs(c):
    c.check_frozen()
    for tag, seed in REF_SEEDS.items():
        prefix = c.work / "refs" / ("%s.%s" % (NAME, tag))
        c.run(c.blender("bl-render", prefix, "--spp", c.a.spp, "--seed", seed, "--threads", c.a.threads, *([] if tag == "refA" else ["--no-id"]), blend=c.blend),
              "%s.%s.log" % (NAME, tag), "ref", extra={"detail": "%s spp=%d seed=%d t=%d" % (tag, c.a.spp, seed, c.a.threads)})


def step_export(c):
    c.check_frozen()
    out = c.work / "out" / "before" / (NAME + ".br")
    for rep in range(c.a.reps):
        c.run([c.a.blender, "-b", c.blend, "--python-exit-code", "1", "-P", c.a.exporter, "--", out], "%s.export.before.%d.log" % (NAME, rep), "export", extra={"detail": "rep%d" % rep})
    (c.work / "out" / "before" / "SHA256").write_text("%s  %s\nexporter %s  %s\n" % (sha256(out), out, sha256(c.a.exporter), c.a.exporter))


def parse_br(path):
    per_mat, lights, n = {}, [], 0
    for line in Path(path).read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if t[0] == "tri":
            n += 1
            v = [float(x) for x in t[2:11]]
            a, b, cc = v[0:3], v[3:6], v[6:9]
            u = [b[i] - a[i] for i in range(3)]
            w = [cc[i] - a[i] for i in range(3)]
            cr = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
            ar = math.sqrt(sum(x * x for x in cr)) / 2
            name = t[1].split("_", 1)[1] if t[1].startswith("m") and "_" in t[1] else t[1]
            r = per_mat.setdefault(name, {"tris": 0, "area": 0.0, "cx": 0.0, "cy": 0.0, "cz": 0.0})
            r["tris"] += 1
            r["area"] += ar
            for k, i in (("cx", 0), ("cy", 1), ("cz", 2)):
                r[k] += ar * (a[i] + b[i] + cc[i]) / 3
        elif t[0] == "point":
            lights.append([float(x) for x in t[1:7]])
    for r in per_mat.values():
        for k in ("cx", "cy", "cz"):
            r[k] = r[k] / r["area"] if r["area"] > 0 else 0.0
    return per_mat, lights


def br_triangle_check(path):
    """Exact check of the serialized triangles: parse the text with the CPU renderer’s f64 precision, recompute
    cross(b-a, c-a) in float64 (CPU reader drops |cross|^2 == 0) and float32 (GPU readers), count records."""
    import numpy as np

    rows = [ln.split()[2:11] for ln in Path(path).read_text().splitlines() if ln.startswith("tri ")]
    v64 = np.array(rows, dtype=np.float64).reshape(-1, 3, 3)
    out = {"records": len(rows)}
    for tag, v in (("f64", v64), ("f32", v64.astype(np.float32))):
        e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
        cr = np.cross(e1, e2)
        n2 = (cr * cr).sum(axis=1)
        den = np.sqrt((e1 * e1).sum(axis=1) * (e2 * e2).sum(axis=1))
        sin = np.sqrt(n2) / np.where(den > 0, den, 1)
        out["kept_" + tag] = int((n2 > 0).sum())
        out["zero_area_" + tag] = int((n2 <= 0).sum())
        out["min_sin_angle_" + tag] = float(sin.min()) if len(sin) else None
        out["min_area_" + tag] = float(np.sqrt(n2).min() / 2) if len(n2) else None
    out["sliver_lt_1e-4"] = int((sin < 1e-4).sum())
    return out


def cls_of(matname):
    return int(matname[1:3]) if matname.startswith("c") and matname[1:3].isdigit() else 0


def step_verify(c):
    """Geometry verification: .br == viewport census (exporter sanity), and per-class render-vs-.br gap."""
    c.check_frozen()
    R = json.loads((c.work / "geom" / "render.json").read_text())
    V = json.loads((c.work / "geom" / "viewport.json").read_text())
    B, BL = parse_br(c.work / "out" / "before" / (NAME + ".br"))
    rows, ok = [], True
    for k in sorted(CLASSES):
        agg = {}
        for src, d in (("render", R["materials"]), ("viewport", V["materials"]), ("br", B)):
            ms = [v for n, v in d.items() if cls_of(n) == k]
            area = sum(m["area"] for m in ms)
            agg[src] = {"tris": sum(m["tris"] for m in ms), "area": area, "instances": sum(m.get("instances", 0) for m in ms),
                        "centroid": [sum(m[x] * m["area"] for m in ms) / area if area else 0.0 for x in ("cx", "cy", "cz")]}
        same_vb = agg["viewport"]["tris"] == agg["br"]["tris"] and abs(agg["viewport"]["area"] - agg["br"]["area"]) <= 1e-4 * max(1.0, agg["br"]["area"])
        ok &= same_vb
        r, b = agg["render"], agg["br"]
        rows.append({"class": k, "name": CLASSES[k], "render_tris": r["tris"], "viewport_tris": agg["viewport"]["tris"], "br_tris": b["tris"],
                     "render_area": round(r["area"], 4), "br_area": round(b["area"], 4),
                     "area_ratio_br_over_render": round(b["area"] / r["area"], 4) if r["area"] else None,
                     "render_instances": r["instances"], "viewport_instances": agg["viewport"]["instances"],
                     "centroid_shift": round(math.dist(r["centroid"], b["centroid"]), 4) if r["area"] and b["area"] else None,
                     "br_matches_viewport": same_vb, "br_matches_render": r["tris"] == b["tris"] and abs(r["area"] - b["area"]) <= 1e-4 * max(1.0, r["area"])})
    rl = sorted([l["pos"] + [x / (4 * math.pi) for x in l["rgb_w"]] for l in R["lights"] if l["type"] == "POINT"])
    vl = sorted([l["pos"] + [x / (4 * math.pi) for x in l["rgb_w"]] for l in V["lights"] if l["type"] == "POINT"])
    bl = sorted(BL)

    def light_set_eq(x, y):
        return len(x) == len(y) and all(max(abs(p - q) for p, q in zip(u, v)) < 1e-4 * max(1.0, max(map(abs, u))) for u, v in zip(x, y))

    lights = {"render": len(rl), "viewport": len(vl), "br": len(bl), "br_matches_viewport": light_set_eq(vl, bl), "br_matches_render": light_set_eq(rl, bl),
              "render_power_W": round(sum(sum(l["rgb_w"]) / 3 for l in R["lights"]), 2), "br_power_W": round(sum(sum(l[3:6]) / 3 * 4 * math.pi for l in BL), 2)}
    ok &= lights["br_matches_viewport"]
    tc = br_triangle_check(c.work / "out" / "before" / (NAME + ".br"))
    tot = {"render": sum(r["render_tris"] for r in rows), "viewport": sum(r["viewport_tris"] for r in rows), "br": sum(r["br_tris"] for r in rows),
           "render_degenerate": sum(m.get("degenerate", 0) for m in R["materials"].values()),
           "render_min_sin_angle": min(m.get("min_sin", 1.0) for m in R["materials"].values())}
    tri_ok = (tc["records"] == tc["kept_f64"] == tc["kept_f32"] == tot["br"] and tot["render_degenerate"] == 0 and tc["sliver_lt_1e-4"] == 0
              and all(TRI_BUDGET[0] <= tot[k] <= TRI_BUDGET[1] for k in ("render", "br")))
    res = {"exporter_consistent_with_viewport_census": ok, "triangle_checks_ok": tri_ok, "totals": tot, "br_serialized": tc,
           "budget": TRI_BUDGET, "classes": rows, "lights": lights}
    (c.work / "geometry_verification.json").write_text(json.dumps(res, indent=1))
    hdr = "%-3s %-18s %8s %8s %8s %9s %7s %7s %6s %6s" % ("id", "class", "rend.tri", "view.tri", "br.tri", "area br/r", "inst.r", "inst.v", "br=vp", "br=rd")
    print(hdr)
    for r in rows:
        print("%-3d %-18s %8d %8d %8d %9s %7d %7d %6s %6s" % (r["class"], r["name"], r["render_tris"], r["viewport_tris"], r["br_tris"], r["area_ratio_br_over_render"],
                                                            r["render_instances"], r["viewport_instances"], r["br_matches_viewport"], r["br_matches_render"]))
    print("lights:", lights)
    print("totals:", tot)
    print("serialized .br triangles:", tc)
    print("exporter output == viewport census:", ok, " triangle checks (no degenerate, counts equal, budget %s):" % (TRI_BUDGET,), tri_ok)
    if not tri_ok:
        raise SystemExit("triangle check failed (degenerate, count mismatch or outside budget)")
    if not ok:
        raise SystemExit("geometry verification failed: exporter output does not match the viewport census")


def read_pfm(path):
    import numpy as np

    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF"
        w, h = map(int, f.readline().split())
        assert float(f.readline()) == -1
        a = np.frombuffer(f.read(), dtype="<f4").reshape(h, w, 3)
    assert np.isfinite(a).all()
    return a.astype(np.float64)


def rel_l2(x, ref, m=None):
    if m is not None:
        x, ref = x[m], ref[m]
    d = float((ref * ref).sum())
    return math.sqrt(float(((x - ref) ** 2).sum()) / d) if d > 0 else float("nan")


def step_masks(c):
    """Diagnostic masks from the Object Index pass (PFM row order: bottom-up, as written by the renderers)."""
    import numpy as np

    c.check_frozen()
    ids = read_pfm(c.work / "refs" / (NAME + ".refA.id.pfm"))[:, :, 0]
    A, B = read_pfm(c.work / "refs" / (NAME + ".refA.pfm")), read_pfm(c.work / "refs" / (NAME + ".refB.pfm"))
    ref = (A + B) / 2
    near = np.abs(ids - np.round(ids)) < 0.02
    lab = np.where(near, np.round(ids), -1).astype(int)  # -1 = anti-aliased edge between classes
    g = json.loads((c.work / "geometry_verification.json").read_text())
    differs = sorted(r["class"] for r in g["classes"] if not r["br_matches_render"])
    masks = {"edge": lab == -1, "bg": lab == 0}
    for k, n in CLASSES.items():
        masks["obj:%s" % n] = lab == k
    masks["rv_diff"] = np.isin(lab, differs)  # pixels of classes whose exported geometry != rendered geometry (from geometry census)
    masks["rv_same"] = (lab > 0) & ~masks["rv_diff"]
    lum = ref @ np.array([0.2126, 0.7152, 0.0722])
    q = np.quantile(lum, [1 / 3, 2 / 3])
    masks["lum:low"], masks["lum:mid"], masks["lum:high"] = lum <= q[0], (lum > q[0]) & (lum <= q[1]), lum > q[1]
    np.savez_compressed(c.work / "masks" / (NAME + ".masks.npz"), labels=lab, **{k.replace(":", "_"): v for k, v in masks.items()})
    h, w = lab.shape
    for k, m in masks.items():  # PGM, top-down rows (PFM is bottom-up)
        (c.work / "masks" / ("%s.%s.pgm" % (NAME, k.replace(":", "_")))).write_bytes(b"P5\n%d %d\n255\n" % (w, h) + (np.flipud(m).astype(np.uint8) * 255).tobytes())
    pal = np.array([[0, 0, 0]] + [[int(255 * x) for x in __import__("colorsys").hsv_to_rgb(i / 17.0, 0.75, 0.95)] for i in range(17)] + [[255, 255, 255]], np.uint8)
    (c.work / "masks" / (NAME + ".labels.ppm")).write_bytes(b"P6\n%d %d\n255\n" % (w, h) + pal[np.flipud(np.where(lab < 0, 18, lab))].tobytes())
    info = {"render_vs_export_differing_classes": [CLASSES[k] for k in differs], "pixels": {k: int(m.sum()) for k, m in masks.items()},
            "reference_floor_rel_l2_A_vs_B": rel_l2(A, B), "reference_floor_by_region": {k: rel_l2(A, B, m) for k, m in masks.items() if m.sum() >= 20}}
    (c.work / "masks" / (NAME + ".masks.json")).write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    # harness compatibility with tests/fidelity.py (scenes/<name>.classes.json + refs/<name>.refA[.id].pfm)


def step_render(c):
    c.check_frozen()
    w, h = RES
    for seed in [int(s) for s in c.a.seeds.split(",")]:
        out = c.work / "out" / "before" / ("%s.br.s%d.pfm" % (NAME, seed))
        c.run([c.a.br, c.work / "out" / "before" / (NAME + ".br"), out, w, h, c.a.br_spp, c.a.depth, seed, c.a.threads],
              "%s.br.before.s%d.log" % (NAME, seed), "br-render", extra={"detail": "seed=%d spp=%d depth=%d t=%d" % (seed, c.a.br_spp, c.a.depth, c.a.threads)})


def step_compare(c):
    """Baseline-only numbers on the frozen fixture (no tuning): global and per-region rel L2 and bias."""
    import numpy as np

    c.check_frozen()
    A, B = read_pfm(c.work / "refs" / (NAME + ".refA.pfm")), read_pfm(c.work / "refs" / (NAME + ".refB.pfm"))
    ref = (A + B) / 2
    z = np.load(c.work / "masks" / (NAME + ".masks.npz"))
    seeds = [int(s) for s in c.a.seeds.split(",")]
    imgs = [read_pfm(c.work / "out" / "before" / ("%s.br.s%d.pfm" % (NAME, s))) for s in seeds]
    mean = np.mean(imgs, axis=0)
    rows = []
    for k in ["all"] + [k for k in z.files if k != "labels"]:
        m = None if k == "all" else z[k]
        if m is not None and m.sum() < 20:
            continue
        sref = ref if m is None else ref[m]
        rows.append({"region": k, "pixels": int(ref.shape[0] * ref.shape[1] if m is None else m.sum()),
                     "ref_floor_A_vs_B": round(rel_l2(A, B, m), 4),
                     "br_floor_s1_vs_s2": round(rel_l2(imgs[0], imgs[1], m) / math.sqrt(2), 4) if len(imgs) > 1 else None,
                     "l2_per_seed": [round(rel_l2(i, ref, m), 4) for i in imgs], "l2_meanimg": round(rel_l2(mean, ref, m), 4),
                     "bias": round(float((mean if m is None else mean[m]).sum() / sref.sum() - 1), 4)})
    (c.work / "compare_before.json").write_text(json.dumps(rows, indent=1))
    print("%-24s %7s %8s %8s %9s %8s  %s" % ("region", "pixels", "ref.fl", "br.fl", "L2 mean", "bias", "L2 per seed"))
    for r in rows:
        print("%-24s %7d %8.4f %8s %9.4f %+8.4f  %s" % (r["region"], r["pixels"], r["ref_floor_A_vs_B"], r["br_floor_s1_vs_s2"], r["l2_meanimg"], r["bias"], r["l2_per_seed"]))


STEPS = {"build": step_build, "freeze": step_freeze, "geom": step_geom, "refs": step_refs, "export": step_export,
         "verify": step_verify, "masks": step_masks, "render": step_render, "compare": step_compare}


def driver_main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=list(STEPS) + ["all"])
    p.add_argument("--work", default="build/fidelity/heldout")
    p.add_argument("--blender", default="blender")
    p.add_argument("--exporter", default="tools/export_blender.py")
    p.add_argument("--br", default="build/br")
    p.add_argument("--lock", help="shared lock file (default: render.lock in the work directory)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--spp", type=int, default=2048, help="Cycles reference samples per pixel")
    p.add_argument("--br-spp", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    if a.lock is None:
        a.lock = str(Path(a.work) / "render.lock")
    c = Ctx(a)
    with open(c.cmds, "a") as f:
        f.write("# %s python3 %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), " ".join(sys.argv)))
    for name in (list(STEPS) if a.step == "all" else [a.step]):
        print("== %s" % name)
        STEPS[name](c)


if __name__ == "__main__":
    if IN_BLENDER:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
        if not argv:
            raise SystemExit(__doc__)
        blender_main(argv)
    else:
        driver_main()
