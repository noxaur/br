"""Build one Ray Portal fixture case in a factory-startup Blender and save it.

blender -b --factory-startup --python-exit-code 1 -P tests/scene_parity/scene.py -- CASE KIND out.blend
portal:  a 2x2 quad at ORIGIN, normal +Z, with a tinted Ray Portal BSDF whose Position is Geometry Position + SHIFT
         and whose Direction is unlinked (the incoming direction); an emitter of colour TARGET sits off camera at
         ORIGIN + SHIFT + AIM + (0, 0, -2), where AIM follows the camera's oblique rays down to that plane.
control: no portal; the same emitter, pre-multiplied by TINT, sits at ORIGIN + AIM + (0, 0, -2), which is where a
         portal that only translates rays would make the camera see it.
direction: the portal scene with Direction linked (to the negated Incoming vector), which the exporter must warn
         about; it is never rendered.
"""
import math
import sys

import bpy
from mathutils import Vector

# name: origin, camera eye relative to origin, shift, tint, target colour (strength 2)
CASES = {
    "base": ((0, 0, 0), (0, 0, 5), (10, 0, 0), (0.8, 0.5, 0.3), (1, 1, 1)),
    "offset_yz": ((0, 0, 0), (0, 0, 5), (-6, 9, 1.5), (0.3, 0.9, 0.6), (1, 0.4, 0.2)),
    "offset_far": ((0, 0, 0), (0, 0, 5), (40, -25, -7), (1, 1, 1), (0.2, 0.6, 1)),
    "moved_origin": ((3, -4, 2), (0, 0, 5), (0, 12, 0), (0.6, 0.6, 0.9), (0.9, 0.7, 0.1)),
    "oblique": ((0, 0, 0), (2, 1, 5), (-10, 0, 0), (0.9, 0.4, 0.7), (0.5, 1, 0.5)),
}
RADIANCE = 2.0


def quad(name, center, half):
    cx, cy, cz = center
    v = [(cx - half, cy - half, cz), (cx + half, cy - half, cz), (cx + half, cy + half, cz), (cx - half, cy + half, cz)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v, [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def material(obj, build):
    mat = bpy.data.materials.new(obj.name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    links.new(build(nodes, links).outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    obj.data.materials.append(mat)


def emission(color):
    def build(nodes, links):
        e = nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*color, 1.0)
        e.inputs["Strength"].default_value = RADIANCE
        return e
    return build


def portal(shift, tint, linked_direction=False):
    def build(nodes, links):
        geo = nodes.new("ShaderNodeNewGeometry")
        add = nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.inputs[1].default_value = shift
        links.new(geo.outputs["Position"], add.inputs[0])
        p = nodes.new("ShaderNodeBsdfRayPortal")
        p.inputs["Color"].default_value = (*tint, 1.0)
        links.new(add.outputs["Vector"], p.inputs["Position"])
        if linked_direction:
            neg = nodes.new("ShaderNodeVectorMath")
            neg.operation = "SCALE"
            neg.inputs["Scale"].default_value = -1.0
            links.new(geo.outputs["Incoming"], neg.inputs[0])
            links.new(neg.outputs["Vector"], p.inputs["Direction"])
        return p
    return build


def main(case, kind, out):
    origin, eye, shift, tint, target = (Vector(v) for v in CASES[case])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = scene.render.resolution_y = 64
    scene.render.resolution_percentage = 100
    world = bpy.data.worlds.new("black")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    scene.world = world
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle = math.radians(30.0)
    cam.location = origin + eye
    cam.rotation_euler = (-eye).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam
    aim = Vector((-eye.x, -eye.y, 0)) * (2 / eye.z)  # where the central ray meets the plane 2 below the portal
    plane = origin + aim + Vector((0, 0, -2))
    if kind in ("portal", "direction"):
        material(quad("portal", origin, 1.0), portal(shift, tint, kind == "direction"))
        material(quad("target", plane + shift, 2.5), emission(target))
    elif kind == "control":
        material(quad("target", plane, 2.5), emission([t * c for t, c in zip(tint, target)]))
    else:
        raise SystemExit(f"unknown fixture {kind!r}")
    bpy.ops.wm.save_as_mainfile(filepath=out)


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:][:3])
