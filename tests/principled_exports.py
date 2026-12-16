"""Blender Principled Metallic/Roughness export regressions (nothing is rendered).

  python3 tests/principled_exports.py [path/to/Liberty Prime.blend]

The synthetic scene always runs. It checks the opt-in policy (a Diffuse BSDF stays legacy `mat name r g b`;
Metallic above zero or a packed Metallic/Roughness texture adds `principled M R`, followed by `multiscatter`
only for an authored Multiscatter GGX distribution and nothing for GGX), clamping, the `mr` record (green
metallic, red roughness of one Non-Color Image Texture over its own UV layer, after uv and before normal) and
warnings for unsupported links and for dielectric inputs the renderer does not model. The written file is
checked through main(). A Metallic 0 Principled BSDF keeps its dielectric specular layer; its record is not
checked here, since tests/shading_parity.py scores those materials as rendered radiance against Cycles.
When build/br exists, a rendered check exports one lit plane per material and renders it with build/br: a
Principled BSDF whose dielectric layer is off (Specular IOR Level 0 or IOR 1), which Cycles renders as plain
Lambertian, and one with an unsupported layer (Transmission or Coat) must render as the same color's Diffuse
BSDF, while the default Principled BSDF must not.
The Liberty Prime file is checked only when given as the argument or in BR_LIBERTY_PRIME: only the Weathered
steel graph and its authored distribution are extracted (no pixels are read, nothing is exported or saved). Set BLENDER to choose Blender.
"""
import array
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def exporter():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import export_blender

    return export_blender


def image(name, colorspace="Non-Color"):
    import bpy

    im = bpy.data.images.new(name, 2, 2)
    im.colorspace_settings.name = colorspace
    # rows bottom first: R (roughness) and G (metallic) vary per pixel
    im.pixels.foreach_set([.1, .9, .3, 1, .2, .8, .3, 1, .4, .6, .3, 1, .5, .5, .3, 1])
    return im


def material(name, kind="principled", metallic=0.0, roughness=0.5, packed=None, base=False, normal=False,
             mix=False, layer="UVMap", distribution="GGX", inputs=None):
    """packed: None, "yx" (Metallic <- Y, Roughness <- X), "color", "swapped", "srgb", "metal_only", "math".
    inputs: other Principled socket default values by name."""
    import bpy

    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    if kind == "diffuse":
        shader = tree.nodes.new("ShaderNodeBsdfDiffuse")
        shader.inputs["Color"].default_value = (.2, .5, .7, 1)
        tree.links.new(shader.outputs[0], out.inputs["Surface"])
        return mat
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    shader.inputs["Base Color"].default_value = (.2, .5, .7, 1)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    shader.distribution = distribution
    for key, value in (inputs or {}).items():
        shader.inputs[key].default_value = value
    if mix:
        m = tree.nodes.new("ShaderNodeMixShader")
        tree.links.new(shader.outputs[0], m.inputs[1])
        tree.links.new(tree.nodes.new("ShaderNodeBsdfDiffuse").outputs[0], m.inputs[2])
        tree.links.new(m.outputs[0], out.inputs["Surface"])
    else:
        tree.links.new(shader.outputs[0], out.inputs["Surface"])
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = layer
    if packed:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image(name + "_mr", "sRGB" if packed == "srgb" else "Non-Color")
        tex.interpolation, tex.extension = "Linear", "EXTEND"
        tree.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        if packed == "color":
            sep = tree.nodes.new("ShaderNodeSeparateColor")
            metal, rough = sep.outputs["Green"], sep.outputs["Red"]
        else:
            sep = tree.nodes.new("ShaderNodeSeparateXYZ")
            metal, rough = sep.outputs["Y"], sep.outputs["X"]
            if packed == "swapped":
                metal, rough = rough, metal
        tree.links.new(tex.outputs["Color"], sep.inputs[0])
        if packed == "math":
            math_node = tree.nodes.new("ShaderNodeMath")
            tree.links.new(metal, math_node.inputs[0])
            tree.links.new(math_node.outputs[0], shader.inputs["Metallic"])
        else:
            tree.links.new(metal, shader.inputs["Metallic"])
        if packed != "metal_only":
            tree.links.new(rough, shader.inputs["Roughness"])
    if base:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image(name + "_base", "sRGB")
        tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    if normal:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image(name + "_normal")
        nm = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(tex.outputs["Color"], nm.inputs["Color"])
        tree.links.new(nm.outputs["Normal"], shader.inputs["Normal"])
    return mat


# Expected principled for a Metallic 0 Principled BSDF whose record is not checked: the default dielectric layer is
# scored by tests/shading_parity.py and layers that are off or unsupported by rendered() below.
UNCHECKED = "unchecked"

# name: (material kwargs, expected principled (M, R), None for legacy or UNCHECKED, mr expected, warning or None)
CASES = {
    "diffuse": (dict(kind="diffuse"), None, False, None),
    "legacy": (dict(), UNCHECKED, False, None),
    "rough_only": (dict(roughness=.2), UNCHECKED, False, None),
    "metal": (dict(metallic=.7, roughness=.3), (.7, .3), False, None),
    "clamped": (dict(metallic=2.0, roughness=-1.0), (1.0, 0.0), False, None),
    "packed": (dict(packed="yx", base=True, normal=True), (0.0, .5), True, None),
    "packed_color": (dict(packed="color", metallic=.25), (.25, .5), True, None),
    "swapped": (dict(packed="swapped"), UNCHECKED, False, "must read green and red of one texture"),
    "srgb": (dict(packed="srgb"), UNCHECKED, False, "Metallic: unsupported link (not a Non-Color Image Texture)"),
    "metal_only": (dict(packed="metal_only", metallic=.4), (.4, .5), False, "must both be linked"),
    "math": (dict(packed="math"), UNCHECKED, False, "Metallic: unsupported link, using default value"),
    "mixed": (dict(metallic=.5, mix=True), None, False, "not the Surface shader"),
    "no_uv": (dict(packed="yx", layer="Missing"), (0.0, .5), False, "missing Metallic/Roughness UV layer"),
    # Multiscatter GGX appends the flag only to materials that already opt into principled.
    "metal_ms": (dict(metallic=.7, roughness=.3, distribution="MULTI_GGX"), (.7, .3), False, None),
    "packed_ms": (dict(packed="yx", distribution="MULTI_GGX"), (0.0, .5), True, None),
    "legacy_ms": (dict(distribution="MULTI_GGX"), UNCHECKED, False, None),
    "diffuse_ms": (dict(roughness=.2, distribution="MULTI_GGX"), UNCHECKED, False, None),
    # The dielectric layer is modelled at IOR 1.5, Specular IOR Level .5 and white Specular Tint only.
    "ior": (dict(inputs={"IOR": 1.45}), UNCHECKED, False, "IOR 1.45 not modelled"),
    "level": (dict(metallic=.5, inputs={"Specular IOR Level": .8}), (.5, .5), False,
              "Specular IOR Level 0.8 not modelled"),
    "tint": (dict(inputs={"Specular Tint": (1, .5, .5, 1)}), UNCHECKED, False, "Specular Tint color not modelled"),
    "pure_metal": (dict(metallic=1.0, inputs={"IOR": 1.45}), (1.0, .5), False, None),
    # A disabled layer is silent. Rough glass warns before falling back to diffuse.
    "level_off": (dict(inputs={"Specular IOR Level": 0.0}), UNCHECKED, False, None),
    "glass": (dict(inputs={"Transmission Weight": 1.0}), UNCHECKED, False, "only smooth glass is supported"),
}


def synthetic():
    import bpy

    ex = exporter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    bpy.ops.object.camera_add(location=(0, -12, 4), rotation=(1.25, 0, 0))
    scene.camera = bpy.context.object
    for i, (name, (kwargs, *_)) in enumerate(CASES.items()):
        bpy.ops.mesh.primitive_plane_add(location=(3 * i, 0, 0))
        bpy.context.object.name = name
        bpy.context.object.data.materials.append(material(name, **kwargs))

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "scene.br")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ex.main(out)
        lines = open(out).read().splitlines()
    err = err.getvalue()
    mats = {l.split()[1]: l.split()[2:] for l in lines if l.startswith("mat ")}
    tris = [l.split() for l in lines if l.startswith("tri ")]
    textures = {l.split()[1]: l.split()[2:] for l in lines if l.startswith("tex ")}
    failed = 0
    for name, (kwargs, want, want_mr, warning) in CASES.items():
        want_ms = want is not None and kwargs.get("distribution") == "MULTI_GGX"
        mid = next(m for m in mats if m.split("_", 1)[-1] == name)
        rec = mats[mid]
        ok = True
        if want != UNCHECKED:
            got = (float(rec[4]), float(rec[5])) if len(rec) > 3 else None
            ok = len(rec) == (3 if want is None else 7 if want_ms else 6)
            ok = ok and (len(rec) == 3 or rec[3] == "principled")
            ok = ok and (got is None) == (want is None) and (not want_ms or rec[6] == "multiscatter")
            ok = ok and (want is None or all(abs(a - b) < 1e-6 for a, b in zip(got, want)))
        ok = ok and all(abs(float(a) - b) < 1e-6 for a, b in zip(rec[:3], (.2, .5, .7)))
        mine = [t for t in tris if t[1] == mid]
        ok = ok and len(mine) == 2
        mr = ["mr" in t for t in mine]
        ok = ok and all(m == want_mr for m in mr)
        if want_mr:
            for t in mine:
                k = t.index("mr")
                tex, mode, uv = t[k + 1], t[k + 2], [float(x) for x in t[k + 3:k + 9]]
                ok = ok and mode == "linear_extend" and textures[tex][2] == "linear" and len(uv) == 6
                # mr follows uv (and screen) and precedes normal and bump
                ok = ok and ("uv" not in t or t.index("uv") < k) and ("normal" not in t or k < t.index("normal"))
                ok = ok and k + 9 == (t.index("normal") if "normal" in t else len(t))
            if name == "packed":
                ok = ok and all("uv" in t and "normal" in t for t in mine)
        warned = [l for l in err.splitlines() if ("material %s:" % name) in l or ("for %s" % mid) in l]
        if warning:
            ok = ok and any(warning in l for l in warned)
        else:
            ok = ok and not warned
        failed += not ok
        print("%-13s mat %-40s mr %-5s warnings %d %s" % (name, " ".join(rec), any(mr), len(warned),
                                                             "ok" if ok else "FAIL"))
        if not ok:
            print("   ", warned, mine[:1])
    # The compatible material() API still returns four values.
    assert len(ex.material(bpy.data.materials["packed"], {})) == 4
    if failed:
        print("exporter stderr:\n" + err)
        sys.exit("%d principled export check(s) failed" % failed)
    print("synthetic principled export checks passed", flush=True)


# Rendered fallbacks: name -> (material kwargs, renders as the Diffuse BSDF of the same color).
RENDERED = {
    "level_off": (dict(inputs={"Specular IOR Level": 0.0}), True),
    "ior_one": (dict(inputs={"IOR": 1.0}), True),
    "glass": (dict(inputs={"Transmission Weight": 1.0}), True),
    "coat": (dict(inputs={"Coat Weight": .5}), True),
    "default": (dict(), False),  # control: the dielectric layer adds a highlight
}


def rendered():
    """Export one lit plane per material and render it with build/br. The camera looks at the plane past a point
    light above it with a narrow view, so every pixel sees nearly the same point and there is no indirect light."""
    import bpy
    from mathutils import Vector

    ex = exporter()
    br = Path(__file__).resolve().parents[1] / "build" / "br"
    if not br.exists():
        print("skipping rendered fallback checks: build/br missing", flush=True)
        return
    means = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (kwargs, _) in {"diffuse": (dict(kind="diffuse"), None), **RENDERED}.items():
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene
            scene.render.engine = "CYCLES"
            bpy.ops.mesh.primitive_plane_add(size=20)
            bpy.context.object.data.materials.append(material(name, **kwargs))
            bpy.ops.object.light_add(type="POINT", location=(0, 0, 2))
            bpy.context.object.data.energy = 100
            bpy.context.object.data.shadow_soft_size = 0
            bpy.ops.object.camera_add(location=(0, -1.5, 3))
            cam = bpy.context.object
            cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
            cam.data.lens = 1000
            scene.camera = cam
            out, frame = os.path.join(tmp, name + ".br"), os.path.join(tmp, name + ".pfm")
            with contextlib.redirect_stderr(io.StringIO()):
                ex.main(out)
            subprocess.run([str(br), out, frame, "4", "4", "64", "2", "1"], check=True, capture_output=True)
            with open(frame, "rb") as f:
                for _ in range(3):
                    f.readline()
                values = array.array("f", f.read())
            means[name] = [sum(values[c::3]) / 16 for c in range(3)]
    failed = 0
    for name, (_, lambertian) in RENDERED.items():
        ratio = [m / d for m, d in zip(means[name], means["diffuse"])]
        same = all(abs(r - 1) < 1e-3 for r in ratio)
        ok = same == lambertian
        failed += not ok
        print("%-10s rendered / Diffuse BSDF %s, expected %s %s" % (
            name, " ".join("%.4f" % r for r in ratio), "equal" if lambertian else "different",
            "ok" if ok else "FAIL"))
    if failed:
        sys.exit("%d rendered principled fallback check(s) failed" % failed)
    print("rendered principled fallback checks passed", flush=True)


def liberty():
    import bpy

    ex = exporter()
    # Graph extraction only: skip reading the packed pixels.
    ex.image_pixels = lambda image: ("linear", None)
    mat = next(m for m in bpy.data.materials if m.name.endswith("Weathered steel"))
    images = {}
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        color, mapping, normal, bump, principled, _ = ex.material_params(mat, images)
    assert principled, err.getvalue()
    (metallic, roughness), mr, multiscatter = principled
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert multiscatter == (shader.distribution == "MULTI_GGX"), (shader.distribution, multiscatter)
    texture, mode, layer = mr
    surface = next(im for im, (name, _) in images.items() if name == texture)
    assert mode == "linear_extend" and layer == "Atlas", mr
    assert surface.colorspace_settings.is_data and surface.name.endswith("Surface"), surface.name
    assert 0 <= metallic <= 1 and 0 <= roughness <= 1
    assert "Metallic" not in err.getvalue() and "Roughness" not in err.getvalue(), err.getvalue()
    users = [o for o in bpy.data.objects if o.type == "MESH" and any(s.material == mat for s in o.material_slots)]
    assert users and all("Atlas" in o.data.uv_layers for o in users)
    print("Liberty Prime Weathered steel: principled %g %g%s (%s), mr %s %s over %s (%s), %d objects"
          % (metallic, roughness, " multiscatter" if multiscatter else "", shader.distribution, texture, mode,
             layer, surface.name, len(users)))
    print("liberty prime principled export checks passed", flush=True)


def run(*args):
    blender = os.environ.get("BLENDER", "blender")
    subprocess.run([blender, "-b", *args[:-1], "--factory-startup", "--python-exit-code", "1", "-P", __file__,
                    "--", args[-1]], check=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        {"synthetic": synthetic, "rendered": rendered}.get(sys.argv[-1], liberty)()
    else:
        run("synthetic")
        run("rendered")
        given = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BR_LIBERTY_PRIME")
        if not given:
            print("skipping Liberty Prime: pass its .blend path or set BR_LIBERTY_PRIME")
        elif not Path(given).is_file():
            sys.exit("Liberty Prime file not found: %s" % given)
        else:
            run(given, "liberty")
