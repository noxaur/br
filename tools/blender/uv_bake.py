# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera-free UV jobs. The renderer interpolates mesh fields at UV samples."""
import bpy
import numpy as np


def target(scene):
    selected = [ob for ob in scene.objects if ob.select_get() and ob.type == "MESH"]
    if len(selected) != 1 or scene.render.bake.use_selected_to_active:
        raise ValueError("no camera or unambiguous single-mesh bake")
    ob, = selected
    if any(m.type not in {"MULTIRES", "SUBSURF"} or m.show_render != m.show_viewport
           or m.levels != m.render_levels for m in ob.modifiers):
        raise ValueError("unsupported bake modifier configuration")
    if not ob.data.uv_layers.active or len(ob.material_slots) != 1:
        raise ValueError("bake requires a UV map and one material")
    mat = ob.material_slots[0].material
    if not mat or not mat.node_tree or scene.render.bake.target != "IMAGE_TEXTURES":
        raise ValueError("no bake material or image target")
    textures = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
    if len(textures) != 1 or any(s.is_linked for s in textures[0].outputs):
        raise ValueError("no unique write-only bake image")
    return ob, mat, textures[0]


def describe(scene):
    ob, _, node = target(scene)
    mode, bake = scene.cycles.bake_type, scene.render.bake
    if mode not in {"ROUGHNESS", "NORMAL"}:
        raise ValueError(f"unsupported camera-free {mode} bake")
    if mode == "NORMAL" and (bake.normal_r, bake.normal_g, bake.normal_b) != ("POS_X", "POS_Y", "POS_Z"):
        raise ValueError("unsupported bake normal swizzle")
    if not bake.use_clear or node.image.source not in {"GENERATED", "FILE"}:
        raise ValueError("bake requires a cleared single image")
    return dict(kind=mode, object=ob.name, image=node.image.name, source=node.image.source, margin=bake.margin,
                margin_type=bake.margin_type, normal_space=bake.normal_space,
                size=[node.image.generated_width, node.image.generated_height])


def export(scene, path):
    from export_blender import ShaderGraph, GENERATED_POSITION, OBJECT_NORMAL, active_link, f
    ob, mat, _ = target(scene)
    ob = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ob.data
    uv = mesh.uv_layers.active
    mesh.calc_loop_triangles()
    mode = scene.cycles.bake_type

    class BakeGraph(ShaderGraph):
        def local_position(self, generated):
            if not generated:
                raise ValueError("object coordinates in UV bake")
            origin, size = mesh.texspace_location, mesh.texspace_size
            self.generated = [tuple(.5 + .5*(x-o)/d if d else .5 for x, o, d in zip(v.co, origin, size))
                              + (1.,) for v in mesh.vertices]
            return self.emit("attribute", self.attribute_slot(GENERATED_POSITION))

        def roughness(self, socket, depth=0):
            if depth > 16 or not socket.is_linked:
                raise ValueError("unsupported bake closure topology")
            n = active_link(socket).from_node
            if n.type == "MIX_SHADER":
                a, b = (self.roughness(s, depth+1) for s in n.inputs[1:3])
                return self.emit("mix", self.saturate(self.input(n.inputs[0], ())), a, b)
            if n.type not in {"BSDF_GLOSSY", "BSDF_PRINCIPLED", "BSDF_GLASS", "BSDF_REFRACTION"}:
                raise ValueError("unsupported roughness bake closure " + n.type)
            return self.saturate(self.input(n.inputs["Roughness"], ()))

    graph = BakeGraph({}, ob, ob.matrix_world, mat)
    graph.remaining = 4096
    surface = mat.node_tree.get_output_node("CYCLES").inputs["Surface"]
    if mode == "ROUGHNESS":
        r = graph.roughness(surface)
        color = graph.emit("combine", r, r, r)
    else:
        shader = active_link(surface).from_node
        if "Normal" not in shader.inputs or shader.inputs["Normal"].is_linked:
            raise ValueError("procedural normal bake requires a surface query")
        normal = graph.unit_vector(graph.emit("attribute", graph.attribute_slot(OBJECT_NORMAL)))
        if scene.render.bake.normal_space == "TANGENT":
            mesh.calc_tangents(uvmap=uv.name)
            # Transform the interpolated object normal to the UV tangent frame.
            basis = [graph.unit_vector(graph.emit("attribute", graph.attribute_slot((uv.name, i))))
                     for i in range(3)]
            components = [graph.sum_components(graph.emit("mul", normal, axis)) for axis in basis]
            normal = graph.unit_vector(graph.emit("combine", *components))
        color = graph.emit("add", graph.constant(.5), graph.emit("mul", normal, graph.constant(.5)))
    if graph.images:
        raise ValueError("texture-backed bake program")
    graph.bindings["emission_color"] = color
    # Orthographic rasterization here parameterizes the UV domain. No
    # scene camera, world lighting, or reference pixels enter the program.
    aspect = scene.render.resolution_x / scene.render.resolution_y
    lines = ["camera 0 0 1 0 0 0 0 1 0 90 pixel_jitter offset -.5 -.5", "orthographic 1",
             "world 0 0 0", "mat bake 0 0 0 emission 1 1 1", *graph.records("bake")]
    frames = {}
    if mode == "NORMAL" and scene.render.bake.normal_space == "TANGENT":
        frames[uv.name] = (True, [(loop.tangent, loop.bitangent_sign) for loop in mesh.loops])
    from mathutils import Matrix, Vector, geometry
    from types import SimpleNamespace
    for tri in mesh.loop_triangles:
        coords = [uv.data[j].uv for j in tri.loops]
        a, b, c = coords
        if abs((b-a).cross(c-a)) < 1e-14:
            continue
        def emit(points, indices, z):
            line = "tri bake " + f(*(v for x, y in points for v in ((x-.5)*aspect, y-.5, z)))
            face = SimpleNamespace(vertices=[tri.vertices[i] for i in indices],
                                   loops=[tri.loops[i] for i in indices], normal=tri.normal,
                                   use_smooth=tri.use_smooth, polygon_index=tri.polygon_index, index=tri.index)
            line += "".join(graph.attribute_records(mesh, face, frames, mesh.corner_normals, Matrix.Identity(3)))
            if graph.uv_layer is not None:
                line += " graph_uv " + f(*(v for i in indices for v in coords[i]))
            lines.append(line)

        emit(coords, range(3), 0)
        # Cycles also covers texels intersecting the UV boundary. Dilate
        # each triangle by the pixel footprint, leaving the original at
        # the front so its barycentrics win for all interior samples.
        # On exact pixel boundaries the lower texel owns the edge.
        offsets = [Vector((x/scene.render.resolution_x, y/scene.render.resolution_y))
                   for x in (-.5001, .4999) for y in (-.5001, .4999)]
        expanded = [point + delta for point in coords for delta in offsets]
        hull = geometry.convex_hull_2d(expanded)
        for i in range(2, len(hull)):
            ids = (hull[0], hull[i-1], hull[i])
            emit([expanded[j] for j in ids], [j//4 for j in ids], -.01)
    path.write_text("\n".join(lines) + "\n")


def reference(scene, width, height):
    ob, mat, node = target(scene)
    bpy.context.view_layer.objects.active = ob
    node.select = True
    mat.node_tree.nodes.active = node
    image = bpy.data.images.new("br UV reference", width=width, height=height, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    node.image = image
    if "FINISHED" not in bpy.ops.object.bake(type=scene.cycles.bake_type):
        raise ValueError("Cycles bake cancelled")
    return np.array(image.pixels[:], dtype=np.float32).reshape(height, width, 4)[::-1, :, :3]
