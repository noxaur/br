"""Blender Principled Metallic/Roughness export regressions (nothing is rendered).

  python3 tests/principled_exports.py [path/to/Liberty Prime.blend]

The synthetic scene always runs. It checks the opt-in policy (diffuse and default Principled stay legacy
`mat name r g b`; Metallic above zero or a packed Metallic/Roughness texture adds `principled M R`, followed by
`multiscatter` only for an authored Multiscatter GGX distribution and nothing for GGX), clamping,
the `mr` record (green metallic, red roughness of one Non-Color Image Texture over its own UV layer, after uv
and before normal) and warnings for unsupported links. The written file is checked through main().
The Liberty Prime file is checked only when given as the argument or in BR_LIBERTY_PRIME: only the Weathered
steel graph and its authored distribution are extracted (no pixels are read, nothing is exported or saved). Set BLENDER to choose Blender.
"""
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
             mix=False, layer="UVMap", distribution="GGX"):
    """packed: None, "yx" (Metallic <- Y, Roughness <- X), "color", "swapped", "srgb", "metal_only", "math"."""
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


# name: (material kwargs, expected principled (M, R) or None, mr expected, warning substring or None)
CASES = {
    "diffuse": (dict(kind="diffuse"), None, False, None),
    "legacy": (dict(), None, False, None),
    "rough_only": (dict(roughness=.2), None, False, None),
    "metal": (dict(metallic=.7, roughness=.3), (.7, .3), False, None),
    "clamped": (dict(metallic=2.0, roughness=-1.0), (1.0, 0.0), False, None),
    "packed": (dict(packed="yx", base=True, normal=True), (0.0, .5), True, None),
    "packed_color": (dict(packed="color", metallic=.25), (.25, .5), True, None),
    "swapped": (dict(packed="swapped"), None, False, "must read green and red of one texture"),
    "srgb": (dict(packed="srgb"), None, False, "Metallic: unsupported link (not a Non-Color Image Texture)"),
    "metal_only": (dict(packed="metal_only", metallic=.4), (.4, .5), False, "must both be linked"),
    "math": (dict(packed="math"), None, False, "Metallic: unsupported link, using default value"),
    "mixed": (dict(metallic=.5, mix=True), None, False, "not the Surface shader"),
    "no_uv": (dict(packed="yx", layer="Missing"), (0.0, .5), False, "missing Metallic/Roughness UV layer"),
    # Multiscatter GGX appends the flag only to materials that already opt into principled.
    "metal_ms": (dict(metallic=.7, roughness=.3, distribution="MULTI_GGX"), (.7, .3), False, None),
    "packed_ms": (dict(packed="yx", distribution="MULTI_GGX"), (0.0, .5), True, None),
    "legacy_ms": (dict(distribution="MULTI_GGX"), None, False, None),
    "diffuse_ms": (dict(roughness=.2, distribution="MULTI_GGX"), None, False, None),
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
        got = (float(rec[4]), float(rec[5])) if len(rec) > 3 else None
        ok = len(rec) == (3 if want is None else 7 if want_ms else 6) and (len(rec) == 3 or rec[3] == "principled")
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
        synthetic() if sys.argv[-1] == "synthetic" else liberty()
    else:
        run("synthetic")
        given = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BR_LIBERTY_PRIME")
        if not given:
            print("skipping Liberty Prime: pass its .blend path or set BR_LIBERTY_PRIME")
        elif not Path(given).is_file():
            sys.exit("Liberty Prime file not found: %s" % given)
        else:
            run(given, "liberty")
