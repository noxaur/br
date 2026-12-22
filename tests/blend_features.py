"""Public native Blender renders versus separately evaluated scenes. Requires Blender."""
from pathlib import Path
import os
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BR = ROOT / "br"
EXE = ROOT / "build/br"

SETUP = '''
import bpy
from pathlib import Path
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.cycles.use_adaptive_sampling = False
s.cycles.use_denoising = False
s.render.resolution_x = s.render.resolution_y = 48
s.render.resolution_percentage = 100
s.camera.location = (0, 0, 6)
s.camera.rotation_euler = (0, 0, 0)
s.camera.data.type = 'ORTHO'
s.camera.data.ortho_scale = 6
bpy.data.objects.remove(bpy.data.objects["Cube"], do_unlink=True)
bpy.data.objects.remove(bpy.data.objects["Light"], do_unlink=True)
s.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0

def save(name):
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + '.blend')), compress=True)

mesh = bpy.data.meshes.new("Notch")
mesh.from_pydata([(-2,-2,0),(2,-2,0),(2,2,0),(1,2,0),(1,-1,0),(-1,-1,0),(-1,2,0),(-2,2,0)], [], [list(range(8))])
obj = bpy.data.objects.new("Notch", mesh)
s.collection.objects.link(obj)
mat = bpy.data.materials.new("Pattern")
mat.use_nodes = True
mesh.materials.append(mat)
nodes, links = mat.node_tree.nodes, mat.node_tree.links
bsdf = nodes.get('Principled BSDF')
bsdf.inputs['Base Color'].default_value = (0,0,0,1)
bsdf.inputs['Emission Strength'].default_value = 1
coord = nodes.new('ShaderNodeTexCoord')
noise = nodes.new('ShaderNodeTexNoise')
ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].color = (0.02,0.4,0.2,1)
ramp.color_ramp.elements[1].color = (1,0.1,0,1)
links.new(coord.outputs['Object'], noise.inputs['Vector'])
links.new(noise.outputs[0], ramp.inputs[0])
links.new(ramp.outputs[0], bsdf.inputs['Emission Color'])
mat.cycles.emission_sampling = 'NONE'
duplicate = obj.copy()
s.collection.objects.link(duplicate)
duplicate.location = (0,1,1)
duplicate.visible_camera = False
duplicate.visible_shadow = False
save("concave")
duplicate.visible_camera = True
duplicate.material_slots[0].link = 'OBJECT'
blue = mat.copy()
blue_bsdf = blue.node_tree.nodes.get("Principled BSDF")
blue.node_tree.links.remove(blue_bsdf.inputs["Emission Color"].links[0])
blue_bsdf.inputs["Emission Color"].default_value = (0,0,1,1)
duplicate.material_slots[0].material = blue
save("overrides")
bpy.data.objects.remove(duplicate, do_unlink=True)
obj.scale = (0.45,0.45,1)
parent = bpy.data.objects.new("Parent", None)
s.collection.objects.link(parent)
obj.parent = parent
for frame, x in [(1,-1.4),(3,1.4)]:
    parent.location.x = x
    parent.keyframe_insert(data_path="location", frame=frame)
s.frame_set(2)
s.render.use_motion_blur = True
s.render.motion_blur_shutter = 1.5
save("moving")
s.cycles.rolling_shutter_type = 'TOP'
s.cycles.rolling_shutter_duration = 0.3
save("rolling")
s.cycles.rolling_shutter_type = 'NONE'
s.render.use_motion_blur = False
bpy.data.objects.remove(obj, do_unlink=True)
bpy.data.objects.remove(parent, do_unlink=True)
bpy.ops.mesh.primitive_cube_add(size=3)
cube = bpy.context.object
cube.data.materials.append(mat)
sub = cube.modifiers.new("Surface", "SUBSURF")
sub.render_levels = 2
save("subdivision")
cube.shape_key_add(name="Basis")
key = cube.shape_key_add(name="Stretch")
for v in key.data:
    v.co.x += 1.5
for frame, value in [(1,0.), (3,1.)]:
    key.value = value
    key.keyframe_insert(data_path="value", frame=frame)
s.frame_set(2)
s.render.use_motion_blur = True
save("deform")
s.render.use_motion_blur = False
bpy.data.objects.remove(cube, do_unlink=True)
bpy.ops.mesh.primitive_cube_add(size=3)
cube = bpy.context.object
cube.rotation_euler = (0.25,-0.58,0.14)
cube.data.materials.append(mat)
bev = cube.modifiers.new("Rounded", "BEVEL")
bev.width, bev.segments = 0.36, 2
cube.modifiers.new("Normals", "WEIGHTED_NORMAL")
save("bevel")
bev.segments = 3
save("bevel3")
bpy.data.objects.remove(cube, do_unlink=True)
bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=1.6, depth=2.8)
cylinder = bpy.context.object
cylinder.data.materials.append(mat)
cylinder.rotation_euler = (0.4,-0.55,0.31)
bev = cylinder.modifiers.new("Rounded", "BEVEL")
bev.width, bev.segments = 0.18, 2
save("cylinder")
bpy.data.objects.remove(cylinder, do_unlink=True)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=8,y_subdivisions=8,size=4)
plane = bpy.context.object
plane.data.materials.append(mat)
displace = nodes.new("ShaderNodeDisplacement")
displace.inputs["Scale"].default_value = 0.8
displace.inputs["Height"].default_value = 0.875
mat.displacement_method = "DISPLACEMENT"
links.new(displace.outputs[0], nodes.get("Material Output").inputs["Displacement"])
save("displacement")
sub = plane.modifiers.new("Adaptive", "SUBSURF")
sub.subdivision_type = "SIMPLE"
sub.use_adaptive_subdivision = True
sub.adaptive_pixel_size = 1.5
links.new(noise.outputs[0],displace.inputs["Height"])
save("adaptive")
bpy.data.objects.remove(plane, do_unlink=True)
bpy.ops.mesh.primitive_plane_add(size=3)
panel = bpy.context.object
panel.data.materials.append(mat)
lamp = nodes.new("ShaderNodeEmission")
lamp.inputs["Color"].default_value = (1.0,0.25,0.0625,1)
lamp.inputs["Strength"].default_value = 4.0
output = nodes.get("Material Output")
links.new(lamp.outputs[0], output.inputs["Surface"])
links.remove(output.inputs["Displacement"].links[0])
s.cycles.pixel_filter_type = "BOX"
s.cycles.samples = 2
tree = bpy.data.node_groups.new("Compositor","CompositorNodeTree")
s.compositing_node_group = tree
tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
layers = tree.nodes.new("CompositorNodeRLayers")
glow = tree.nodes.new("CompositorNodeGlare")
glow.inputs["Type"].default_value = "Fog Glow"
glow.inputs["Quality"].default_value = "High"
glow.inputs["Threshold"].default_value = 2.25
glow.inputs["Strength"].default_value = 0.27
glow.inputs["Size"].default_value = 1.0
target = tree.nodes.new("NodeGroupOutput")
tree.links.new(layers.outputs["Image"],glow.inputs["Image"])
tree.links.new(glow.outputs["Image"],target.inputs["Image"])
s.render.use_compositing = False
save("no_glow")
s.render.use_compositing = True
save("glow")
s.render.image_settings.file_format="OPEN_EXR"
s.render.image_settings.color_depth="32"
s.render.filepath=str(folder / "cycles.exr")
bpy.ops.render.render(write_still=True)
import array
pixels=bpy.data.images.load(s.render.filepath).pixels[:]
(folder / "cycles.rgb").write_bytes(array.array("f",(v for i,v in enumerate(pixels) if i%4 != 3)).tobytes())
s.render.use_compositing = False
s.cycles.film_exposure = 0.25
save("exposure")
s.cycles.film_exposure = 1
active = nodes.new("ShaderNodeOutputMaterial")
green = nodes.new("ShaderNodeEmission")
green.inputs["Color"].default_value = (0,1,0,1)
links.new(green.outputs[0], active.inputs["Surface"])
active.is_active_output = True
save("active")
active.target = "CYCLES"
output.target = "ALL"
output.is_active_output = True
save("cycles_target")
nodes.remove(output)
diffuse = nodes.new("ShaderNodeBsdfDiffuse")
links.new(diffuse.outputs[0], active.inputs["Surface"])
bpy.ops.object.light_add(type="POINT", location=(0,0,2))
light = bpy.context.object
light.data.energy = 100
light.visible_diffuse = False
save("hidden_light")
light.visible_diffuse = True
save("lit")
'''


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        subprocess.run(["blender", "-b", "-t", "2", "--factory-startup", "--python-exit-code", "1",
                        "--python-expr", f"folder = __import__('pathlib').Path({tmp!r})\n" + SETUP], check=True)

        def render(path, view):
            dest = path.with_suffix(".pfm")
            flags = ["--pass", view] if view else []
            # Give the native binary no path to any external tools.
            result = subprocess.run([EXE, *flags, path, dest, "48", "48", "16", "2", "471"],
                                    env=dict(os.environ, PATH=""), capture_output=True, timeout=60)
            assert result.returncode == 0, result.stderr
            assert b"approximation" not in result.stderr, result.stderr
            return struct.unpack("<6912f", dest.read_bytes().split(b"\n", 3)[3])

        actual = render(folder / "glow.blend", None)
        expected = struct.unpack("<6912f", (folder / "cycles.rgb").read_bytes())
        error = max(abs(a-b) for a,b in zip(actual,expected))
        print("Fog Glow maximum linear error against Cycles", error)
        assert max(expected) > 4.4 and error < 1e-4
        plain = render(folder / "no_glow.blend", None)
        assert abs(max(plain) - 4.0) < 1e-5

        for name in ("active", "cycles_target", "exposure", "hidden_light", "lit", "concave", "overrides", "moving", "rolling", "subdivision", "deform", "bevel", "bevel3", "cylinder", "displacement", "adaptive"):
            source = folder / (name + ".blend")
            scene = source.with_suffix(".br")
            exported = subprocess.run([BR, "export", source, scene], capture_output=True)
            assert exported.returncode == 0, exported.stderr
            assert b"displacement omitted" not in exported.stdout + exported.stderr, name
            if name in ("concave", "displacement", "bevel", "bevel3", "cylinder", "adaptive"):
                x, y = render(source, "depth"), render(scene, "depth")
                depth_error = max(abs(a-b) for a, b in zip(x, y))
                assert depth_error < 1e-4, (name, depth_error)
                if name == "adaptive":
                    assert min(v for v in x if v > 0) < 5.9 and max(x) > 6.1
                if name == "concave":
                    assert x[3*(24*48+24)] == 0 and max(x) > 5
                if name == "displacement":
                    assert abs(x[3*(24*48+24)]-5.7)<1e-5
            actual, expected = render(source, None), render(scene, None)
            rmse = (sum((a-b)**2 for a, b in zip(actual, expected)) / len(actual))**0.5
            print(name, "linear RGB RMSE", rmse)
            if name == "overrides":
                assert max(actual[2::3]) > 0.99 and max(actual[::3]) > 0.2
            if name in ("active", "cycles_target"):
                assert max(actual[1::3]) == 1 and max(actual[::3]) == 0
            if name == "exposure":
                assert abs(max(actual) - 1) < 1e-5
            if name == "hidden_light":
                assert max(expected) == max(actual) == 0
            else:
                assert max(expected) > 0.1
            assert rmse < 0.0001, name


if __name__ == "__main__":
    main()
