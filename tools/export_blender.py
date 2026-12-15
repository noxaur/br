"""Blender headless exporter -> .br scene (evaluated meshes, diffuse, point and rectangular area lights).

Usage: blender -b file.blend -P tools/export_blender.py -- out.br

Format (whitespace separated, one record per line, '#' comments):
  camera ex ey ez tx ty tz ux uy uz vfov_deg
  world r g b
  mat name r g b                 (before use)
  tri mat ax ay az bx by bz cx cy cz [n nax nay naz nbx nby nbz ncx ncy ncz]
  point x y z Ir Ig Ib           (radiant intensity, W/sr)
  area x y z ux uy uz vx vy vz R G B  (full edges, emits along -U cross V, RGB power)
All surfaces are two-sided Lambertian. Units: Blender units, linear RGB.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

# Isotropic radiant power is distributed over 4*pi steradians.
POINT_W_TO_SR = 1.0 / (4.0 * math.pi)


def f(*v):
    return " ".join("%.9g" % x for x in v)


def safe(name):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "_"


def node_color(mat):
    if mat and mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED" or n.type == "BSDF_DIFFUSE":
                s = n.inputs["Base Color" if n.type == "BSDF_PRINCIPLED" else "Color"]
                if s.is_linked:
                    warn("material %s: linked base color, using default value" % mat.name)
                return tuple(s.default_value[:3])
    return tuple(mat.diffuse_color[:3]) if mat else (0.8, 0.8, 0.8)


def warn(m):
    print("export_blender: warning: " + m, file=sys.stderr)


def world_rgb(scene):
    w = scene.world
    if not w:
        return (0.0, 0.0, 0.0)
    if w.use_nodes and w.node_tree:
        for n in w.node_tree.nodes:
            if n.type == "BACKGROUND":
                if n.inputs["Color"].is_linked:
                    warn("world color is linked, using default value")
                s = n.inputs["Strength"].default_value
                return tuple(c * s for c in n.inputs["Color"].default_value[:3])
    return tuple(w.color[:3])


def camera_line(scene):
    ob = scene.camera
    if ob is None:
        raise SystemExit("export_blender: scene has no active camera")
    cam = ob.data
    if cam.type != "PERSP":
        raise SystemExit("export_blender: only perspective cameras are supported")
    if cam.shift_x or cam.shift_y:
        warn("camera shift ignored")
    frame = cam.view_frame(scene=scene)
    tv = abs((frame[0].y - frame[1].y) / (2 * frame[0].z))
    m = ob.matrix_world
    eye = m.translation
    fwd = (m.to_3x3() @ Vector((0, 0, -1))).normalized()
    up = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
    return "camera " + f(*eye, *(eye + fwd), *up, math.degrees(2 * math.atan(tv)))


def collect(dg):
    """Collect materials, triangles and point and rectangular area lights from an evaluated depsgraph."""
    mats, tris, lights = {}, [], []
    material_ids = {}
    # A render depsgraph already applies render visibility, including instances of sources that are
    # hidden in renders. Only the viewport fallback needs the explicit flag test.
    trust_depsgraph = dg.mode == "RENDER"
    # Blender 5 lists a curve-family object twice: the object itself and a Mesh instance of its evaluated
    # geometry (same name). Both convert to the same triangles, so skip the companion Mesh entries. Older
    # versions list only the object, so nothing is skipped there. Instances are only valid while iterating,
    # hence a separate counting pass over names (object names are unique, so a same-named Mesh entry
    # can only be that object's own evaluated geometry).
    curve_like = {"CURVE", "SURF", "META", "FONT"}
    curve_names = {i.object.name for i in dg.object_instances if i.object.type in curve_like}
    for inst in dg.object_instances:
        ob = inst.object
        if not inst.show_self or (ob.hide_render and not trust_depsgraph):
            continue
        if ob.type == "MESH" and inst.is_instance and ob.name in curve_names:
            continue
        mw = inst.matrix_world
        if ob.type == "LIGHT":
            if ob.data.type == "POINT":
                c = ob.data.color
                e = ob.data.energy * 2 ** getattr(ob.data, "exposure", 0) * POINT_W_TO_SR
                lights.append("point " + f(*mw.translation, c[0] * e, c[1] * e, c[2] * e))
            elif ob.data.type == "AREA" and ob.data.shape in {"SQUARE", "RECTANGLE"}:
                light = ob.data
                axes = mw.to_3x3()
                u = axes.col[0] * light.size
                v = axes.col[1] * (light.size_y if light.shape == "RECTANGLE" else light.size)
                if not u.cross(v).length or not axes.col[2].length:
                    warn("degenerate area light %s ignored" % ob.name)
                    continue
                # Preserve local -Z even for reflected instances.
                if axes.determinant() < 0:
                    u = -u
                power = light.energy * 2 ** getattr(light, "exposure", 0)
                if not getattr(light, "normalize", True):
                    power *= u.length * v.length
                if light.spread < math.pi - 1e-6:
                    warn("area light %s approximated with 180 degree spread" % ob.name)
                lights.append("area " + f(*mw.translation, *u, *v, *(c * power for c in light.color)))
            else:
                warn("light %s (%s) ignored" % (ob.name, ob.data.type))
            continue
        if ob.type not in {"MESH", "CURVE", "SURF", "META", "FONT"}:
            continue
        me = ob.to_mesh()
        if me is None:
            continue
        me.calc_loop_triangles()
        names = []
        for slot in ob.material_slots or []:
            mt = slot.material
            if mt:
                if mt not in material_ids:
                    material_ids[mt] = "m%d_%s" % (len(material_ids), safe(mt.name))
                n = material_ids[mt]
            else:
                n = "default"
            mats.setdefault(n, node_color(mt))
            names.append(n)
        if not names:
            mats.setdefault("default", (0.8, 0.8, 0.8))
            names = ["default"]
        co = [mw @ v.co for v in me.vertices]
        if hasattr(me, "calc_normals_split"):
            me.calc_normals_split()
        corners = getattr(me, "corner_normals", None)
        try:
            normal_matrix = mw.to_3x3().inverted().transposed()
        except ValueError:
            normal_matrix = None  # singular instance, retain geometric shading
        for t in me.loop_triangles:
            n = names[min(t.material_index, len(names) - 1)]
            line = "tri %s %s" % (n, f(*[c for i in t.vertices for c in co[i]]))
            if t.use_smooth and normal_matrix is not None:
                # Loop indices preserve sharp edges and custom normals at shared vertices.
                local = [corners[i].vector if corners else me.loops[i].normal for i in t.loops]
                ns = [(normal_matrix @ v).normalized() for v in local]
                if all(v.length_squared > 0 for v in ns):
                    line += " n " + f(*(c for v in ns for c in v))
            tris.append(line)
        ob.to_mesh_clear()
    return mats, tris, lights


class _CollectEngine(bpy.types.RenderEngine):
    """Receives the depsgraph that a render would use (render visibility, render modifier levels)."""

    bl_idname = "BR_EXPORT_COLLECT"
    bl_label = "br export"
    result = None
    error = None

    def update(self, data, depsgraph):
        try:
            type(self).result = collect(depsgraph)
        except BaseException as e:  # reported by the caller; an engine callback cannot raise
            type(self).error = e

    def render(self, depsgraph):
        pass


_RENDER_STATE = ("engine", "use_compositing", "use_sequencer", "use_border", "use_crop_to_border", "border_min_x", "border_min_y", "border_max_x", "border_max_y")


def collect_for_render(scene):
    """Evaluate like Cycles does: render visibility and render modifier levels.

    A throwaway render engine receives the render-mode depsgraph in update(); nothing is rendered.
    The real resolution is kept (resolution-dependent evaluation stays correct); a tiny crop border keeps the
    unused render result small. Compositor and sequencer are off for the call. All scene settings are restored
    on every path. Falls back to the viewport depsgraph, with a warning, if the render evaluation cannot run.
    """
    _CollectEngine.result = _CollectEngine.error = None
    saved = {k: getattr(scene.render, k) for k in _RENDER_STATE}
    registered = False
    note = None
    try:
        bpy.utils.register_class(_CollectEngine)
        registered = True
        r = scene.render
        r.engine = _CollectEngine.bl_idname
        r.use_compositing = r.use_sequencer = False
        r.use_border, r.use_crop_to_border = True, True
        r.border_min_x = r.border_min_y = 0.0
        # border is a fraction of the frame; size it from the final pixel counts so any percentage keeps >= 2 px
        px = max(r.resolution_x * r.resolution_percentage / 100.0, 1.0)
        py = max(r.resolution_y * r.resolution_percentage / 100.0, 1.0)
        r.border_max_x, r.border_max_y = min(1.0, 2.0 / px), min(1.0, 2.0 / py)
        bpy.ops.render.render(scene=scene.name, layer=bpy.context.view_layer.name)
    except Exception as e:
        note = str(e)
    finally:
        for k, v in saved.items():
            setattr(scene.render, k, v)
        if registered:
            try:
                bpy.utils.unregister_class(_CollectEngine)
            except Exception:
                pass
    if _CollectEngine.error:
        raise _CollectEngine.error
    if _CollectEngine.result is None:
        warn("render evaluation unavailable (%s), using viewport evaluation" % (note or "no data"))
        return collect(bpy.context.evaluated_depsgraph_get())
    return _CollectEngine.result


def main(out):
    scene = bpy.context.scene
    cam_line = camera_line(scene)
    mats, tris, lights = collect_for_render(scene)
    lines = ["# exported by export_blender.py", cam_line, "world " + f(*world_rgb(scene))]
    lines += ["mat %s %s" % (n, f(*c)) for n, c in mats.items()]
    lines += tris + lights
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, out)
    print("export_blender: %d tris, %d mats, %d lights -> %s" % (len(tris), len(mats), len(lights), out))


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(a) != 1:
        raise SystemExit("usage: blender -b file.blend -P tools/export_blender.py -- out.br")
    main(a[0])
