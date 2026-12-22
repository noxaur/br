"""Compare Cycles surface inputs in linear light. --blender none runs seeded public CLI controls."""
import argparse
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SIZE = 24
SAMPLES = 1024
CASES = ("Incoming", "TrueNormal", "Smooth", "Backface", "Tangent",
         "Attr", "Vertex", "Object", "Path", "RayLength",
         "Camera", "View", "Window", "Reflection", "TexNormal",
         "Fresnel", "Facing", "Layer", "UV", "Attributes",
         "ObjectColor", "ObjectLocation", "Depth", "Reversed", "Mapped", "GeometryTangent", "Radial", "Material", "Wire", "PixelWire")


def create(folder, seed):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = sc.render.resolution_y = SIZE
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
    sc.cycles.samples, sc.cycles.seed = SAMPLES, seed
    sc.cycles.pixel_filter_type = "BOX"
    bpy.ops.object.camera_add(location=(0, 0, 2))
    sc.camera = bpy.context.object
    sc.camera.data.lens = sc.camera.data.sensor_width
    rng = random.Random(seed)

    def node(kind):
        return tree.nodes.new("ShaderNode" + kind)

    def combine(*sockets):
        value = node("CombineXYZ")
        for source, dest in zip(sockets, value.inputs):
            link(source, dest)
        return value.outputs[0]

    for i, name in enumerate(CASES):
        bpy.ops.mesh.primitive_plane_add(size=1/3, location=((i % 6-2.5)/3, (i//6-2.5)/3, 0))
        ob = bpy.context.object
        ob.pass_index = 3
        ob.color = (.125, .25, .375, .625)
        mesh = ob.data
        mat = bpy.data.materials.new(name)
        mesh.materials.append(mat)
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        link = tree.links.new
        lamp = node("Emission")
        link(lamp.outputs[0], node("OutputMaterial").inputs["Surface"])
        geom = node("NewGeometry").outputs
        path = node("LightPath").outputs
        cam = node("CameraData").outputs
        obj = node("ObjectInfo").outputs
        tex = node("TexCoord").outputs
        if name in {"Incoming", "TrueNormal", "Smooth", "Backface", "Reversed"}:
            if name in {"Backface", "Reversed"}:
                mesh.flip_normals()
            if name == "Smooth":
                mesh.polygons[0].use_smooth = True
                mesh.normals_split_custom_set_from_vertices([(.6, 0, .8)] * 4)
            value = geom[dict(Incoming="Incoming", TrueNormal="True Normal", Smooth="Normal",
                              Backface="Backfacing", Reversed="Normal")[name]]
        elif name == "GeometryTangent":
            value = geom["Tangent"]
        elif name == "Radial":
            tan = node("Tangent")
            tan.direction_type, tan.axis = "RADIAL", "Z"
            value = tan.outputs[0]
        elif name in {"Wire", "PixelWire"}:
            wire = node("Wireframe")
            wire.use_pixel_size = name == "PixelWire"
            wire.inputs[0].default_value = .72 if wire.use_pixel_size else .06
            value = wire.outputs[0]
        elif name == "Material":
            mat.pass_index = 5
            value = obj["Material Index"]
        elif name == "Tangent":
            tan = node("Tangent")
            tan.direction_type = "UV_MAP"
            value = tan.outputs[0]
        elif name in {"Attr", "Vertex", "Attributes"}:
            colors = mesh.color_attributes.new(name="Paint", type="FLOAT_COLOR", domain="CORNER")
            for corner in colors.data:
                corner.color = tuple(rng.uniform(.1, .9) for _ in range(4))
            weight = mesh.attributes.new(name="Weight", type="FLOAT", domain="POINT")
            for vertex in weight.data:
                vertex.value = rng.uniform(.1, .9)
            attr = node("Attribute")
            attr.attribute_name = "Weight"
            vertex = node("VertexColor")
            vertex.layer_name = "Paint"
            if name == "Attributes":
                paint = node("Attribute")
                paint.attribute_name = "Paint"
                value = combine(attr.outputs["Fac"], paint.outputs["Alpha"], vertex.outputs["Alpha"])
            else:
                value = attr.outputs["Fac"] if name == "Attr" else vertex.outputs["Color"]
        elif name.startswith("Object"):
            value = obj[{"Object": "Object Index", "ObjectLocation": "Location", "ObjectColor": "Color"}[name]]
        elif name == "Path":
            value = combine(path["Is Camera Ray"], path["Is Shadow Ray"], path["Is Diffuse Ray"])
        elif name == "RayLength":
            value = combine(path["Ray Length"], cam["View Distance"], cam["View Z Depth"])
        elif name == "View":
            value = cam["View Vector"]
        elif name == "Depth":
            value = combine(path["Ray Depth"], path["Glossy Depth"], path["Transparent Depth"])
        elif name in {"Camera", "Window", "Reflection", "TexNormal", "UV"}:
            value = tex["Normal" if name == "TexNormal" else name]
        elif name == "Fresnel":
            value = node("Fresnel").outputs[0]
        elif name in {"Facing", "Layer"}:
            layer = node("LayerWeight")
            layer.inputs["Blend"].default_value = .64
            value = layer.outputs["Facing" if name == "Facing" else "Fresnel"]
        else:
            mapping = node("Mapping")
            mapping.inputs["Scale"].default_value = (.5, .5, .5)
            mapping.inputs["Location"].default_value = (.5, .5, .5)
            link(geom["Incoming"], mapping.inputs["Vector"])
            value = mapping.outputs[0]
        if name in {"GeometryTangent", "Radial"}:
            # Keep signed directions inside the public nonnegative light range.
            m = node("Mapping")
            m.inputs["Scale"].default_value = (.5,) * 3
            m.inputs["Location"].default_value = (.5,) * 3
            link(value, m.inputs["Vector"])
            value = m.outputs[0]
        link(value, lamp.inputs["Color"])
    # A second instance of the same shader has no Weight layer. Its fallback
    # must leave the successful painting on the first instance intact.
    bpy.ops.mesh.primitive_plane_add(size=.25, location=(4, 0, 0))
    bpy.context.object.data.materials.append(bpy.data.materials["Attr"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "context.blend"))
    sc.render.filepath = str(folder / "cycles.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(sc.render.filepath, check_existing=False)
    rgb = [v for i, v in enumerate(image.pixels[:]) if i % 4 != 3]
    (folder / "cycles.rgb").write_bytes(struct.pack(f"<{len(rgb)}f", *rgb))


def check(args, folder):
    from cycles_parity import read_pfm

    def run(label, cmd, ok=True):
        result = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, timeout=150)
        (folder / (label + ".log")).write_text(shlex.join(map(str, cmd)) + "\n" + result.stdout + result.stderr)
        assert (result.returncode == 0) == ok, result.stdout[-1500:] + result.stderr[-1500:]
        return result.stderr

    def render(label, size, samples, ok=True):
        scene = folder / (label + ".br")
        out = scene.with_suffix(".pfm")
        err = run(label, [args.exe, scene, out, size, size, samples, 2, args.seed], ok)
        return list(read_pfm(out, size, size)) if ok else err

    # One panel covers the camera. Interpolating identical per-corner values
    # must preserve them for arbitrary barycentrics on either side.
    rng = random.Random(args.seed)
    header = "camera 0 0 2 0 0 0 0 1 0 40\nworld 0 0 0\nmat m 0 0 0 emission 1 1 1\n"
    for i in range(4):
        a, b, c = [rng.uniform(.1, .9) for _ in range(3)]
        attr = f"{a} {b} {c} .625 "
        back = i % 2
        tri = "-6 -6 0 0 6 0 6 -6 0" if back else "-6 -6 0 6 -6 0 0 6 0"
        body = """node m v attribute 0
node m x x v
node m a attribute_alpha 0
node m f backfacing
node m k camera_ray
node m l shadow_ray
node m s sub k l
node m t add f a
node m u combine x t s
bind m emission_color u
"""
        scene = header + body + f"tri m {tri} graph_attr {attr*3}\n"
        label = "control" + str(i)
        (folder / (label + ".br")).write_text(scene)
        for pixel in render(label, 4, 4):
            assert max(abs(x-y) for x, y in zip(pixel, (a, .625 + back, 1))) < 2e-5, pixel
    # The reflection and incoming vectors have identical z on a flat XY
    # face. Adding Facing at blend .5 must give one per sample.
    body = """node m g geometric
node m n normal
node m t tangent
node m r reflection
node m i incoming
node m iz z i
node m rz z r
node m tx x t
node m nz z n
node m gz z g
node m h value .5
node m eta value 1.5
node m f fresnel nz eta
node m a facing iz h
node m x add rz a
node m y mul gz tx
node m result combine x y f
bind m emission_color result
tri m -6 -6 0 6 -6 0 0 6 0 graph_uv 0 0 1 0 .5 1
"""
    (folder / "directions.br").write_text(header + body)
    for pixel in render("directions", 4, 4):
        assert max(abs(x-y) for x, y in zip(pixel, (1., 1., .04))) < 2e-5, pixel
    for i, bad in enumerate(("attribute 8", "attribute -1", "incoming bad")):
        label = "bad" + str(i)
        (folder / (label + ".br")).write_text(header + "node m v " + bad + "\n")
        err = render(label, 1, 1, False)
        assert "attribute" in err or "operation" in err, err
    # Cross the same filter as a camera, specular or shadow ray. A wrong ray
    # category or bounce count changes at least one channel of the result.
    base = "camera 0 0 2 0 0 0 0 1 0 40\n"
    floor = "tri floor -6 -6 0 6 -6 0 0 6 0\n"
    sky = "world 1 1 1\n"
    canopy = "tri m -10000 -10000 3 10000 -10000 3 0 10000 3\n"
    mirror = "mat floor 1 1 1 principled 1 0 multiscatter\n" + floor
    sun = f"sun 0 0 1 0 {math.pi} {math.pi} {math.pi}\n"
    (folder / "bare.br").write_text(base + mirror + sky)
    bare = render("bare", 3, 4)
    assert min(min(rgb) for rgb in bare) > .5
    for label, probes, rest, expected in [
            ("mirror", ("reflection_ray", "glossy_depth", "depth"), mirror + sky, bare),
            ("shadow", ("shadow_ray", "camera_ray", "diffuse_ray"),
             "mat floor 1 1 1\n" + floor + sun, [(1, 0, 0)]*9)]:
        body = "mat m 0 0 0\n" + "".join(f"node m {key} {op}\n" for key, op in zip("xyz", probes))
        body += "node m tint combine x y z\nbind m transparent_weight tint\n"
        (folder / (label + ".br")).write_text(base + body + canopy + rest)
        for got, want in zip(render(label, 3, 4), expected, strict=True):
            assert max(abs(x-y) for x, y in zip(got, want)) < 3e-5, (label, got, want)
    print("shader context CLI controls passed, seed", args.seed)
    if args.blender == "none":
        return
    blender = [args.blender, "-b", "-Y", "--factory-startup", "--python-exit-code", "1"]
    run("cycles", [*blender, "-P", __file__, "--", folder, args.seed])
    err = run("export", [*blender, folder / "context.blend", "-P", ROOT / "tools/export_blender.py",
                         "--", folder / "context.br"])
    assert "warning: material" not in err, err
    assert err.count("missing shader attribute 'Weight', using zero") == 1, err
    pixels = render("context", SIZE, SAMPLES)
    target = struct.unpack(f"<{SIZE*SIZE*3}f", (folder / "cycles.rgb").read_bytes())
    errors = {}
    for i, name in enumerate(CASES):
        indices = [SIZE*(4*(i//6) + y) + 4*(i % 6) + x for x in (1, 2) for y in (1, 2)]
        errors[name] = max((abs(pixels[j][k]-max(0, target[3*j+k])), pixels[j][k], target[3*j+k])
                           for j in indices for k in range(3))
    # A diagonal edge crosses two pixels. Check its antialiased coverage
    # analytically as well as against the independently sampled Cycles image.
    radius_pixels = .03 * SIZE / 2
    width = math.sqrt(2) * radius_pixels
    for y in (1, 2):
        for x in (1, 2):
            wire = CASES.index("Wire")
            j = SIZE*(4*(wire//6)+y) + 4*(wire % 6)+x
            expected = 1-(1-width)**2 if x == y else width**2/2
            assert abs(pixels[j][0] - expected) < .012, (j, pixels[j], expected)
    print("Cycles maximum error", max((v[0], name) for name, v in errors.items()),
          "smooth signals", max((v[0], name) for name, v in errors.items() if name not in {"Wire", "PixelWire"}))
    assert all(v[0] < .012 for v in errors.values()), {k: v for k, v in errors.items() if v[0] >= .012}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--seed", default=54281, type=int)
    parser.add_argument("--artifacts", type=Path, default=Path("build/blackbox-failures"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            check(args, Path(tmp))
        except Exception:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            out = failure_dir(args.artifacts, f"shader-context-{args.seed}-")
            shutil.copytree(tmp, out, dirs_exist_ok=True)
            print(f"artifacts {out}\nreplay {shlex.join([sys.executable, *sys.argv])}", file=sys.stderr)
            raise


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
