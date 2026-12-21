"""Blender surface emission export regressions (nothing is rendered).

  python3 tests/emission_exports.py ["path/to/Syzygy - Liberty Prime.blend"]

The synthetic scene always runs. It checks the `emission` material suffix: a constant Emission Surface exports
base 0 0 0 and Color x Strength; a Principled Surface keeps its reflection and adds Emission Color x Emission
Strength; a Principled Emission Strength from Map Range of the blue channel of its Metallic/Roughness texture
adds `blue fromMin fromMax toMin toMax clamp`. Direct image color exports through a graph. Unsupported links, negative values and emitters inside unsupported Mix shaders
warn and drop the emission, never falling back to socket defaults. The written file is loaded by build/br when
it exists. The Liberty Prime file is checked only when given as the argument or in BR_LIBERTY_PRIME: only the
emissive material graphs are extracted (no pixels are read). Set BLENDER to choose Blender.
"""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def exporter():
    sys.path.insert(0, str(ROOT / "tools"))
    import export_blender

    return export_blender


def emission(tree, out, color=(.3, .8, 1), strength=7.0):
    shader = tree.nodes.new("ShaderNodeEmission")
    shader.inputs["Color"].default_value = (*color, 1)
    shader.inputs["Strength"].default_value = strength
    if out is not None:
        tree.links.new(shader.outputs[0], out.inputs["Surface"])
    return shader


def material(name, kind, **kw):
    import bpy

    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    if kind == "emission":
        shader = emission(tree, out, **{k: v for k, v in kw.items() if k != "link"})
    elif kind == "dangling":
        # An unconnected Emission node renders nothing and must not warn.
        p = tree.nodes.new("ShaderNodeBsdfPrincipled")
        tree.links.new(p.outputs[0], out.inputs["Surface"])
        emission(tree, None)
        return mat
    elif kind == "group":
        # Surface <- Group <- nested Group <- Emission. An unconnected Emission in the outer group must not count.
        def group(name, body):
            g = bpy.data.node_groups.new(name, "ShaderNodeTree")
            g.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
            g.links.new(body(g).outputs[0], g.nodes.new("NodeGroupOutput").inputs[0])
            return g
        inner = group(name + "_inner", lambda g: emission(g, None, strength=5))

        def outer(g):
            node = g.nodes.new("ShaderNodeGroup")
            node.node_tree = inner
            emission(g, None)
            return node
        node = tree.nodes.new("ShaderNodeGroup")
        node.node_tree = group(name + "_outer", outer)
        tree.links.new(node.outputs[0], out.inputs["Surface"])
        return mat
    elif kind in {"mix", "rough_mix"}:
        m = tree.nodes.new("ShaderNodeMixShader")
        tree.links.new(emission(tree, None).outputs[0], m.inputs[1])
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Roughness"].default_value = .5 if kind == "rough_mix" else 0
        tree.links.new(diffuse.outputs[0], m.inputs[2])
        tree.links.new(m.outputs[0], out.inputs["Surface"])
        return mat
    else:
        shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
        shader.inputs["Base Color"].default_value = (.98, .412, .079, 1)
        shader.inputs["Roughness"].default_value = .32
        shader.inputs["Emission Color"].default_value = (*kw.get("color", (1, .304, .037)), 1)
        shader.inputs["Emission Strength"].default_value = kw.get("strength", 6.2)
        tree.links.new(shader.outputs[0], out.inputs["Surface"])
    link = kw.get("link")
    socket = shader.inputs["Strength" if kind == "emission" else "Emission Strength"]
    if link == "light_path":
        lp = tree.nodes.new("ShaderNodeLightPath")
        tree.links.new(lp.outputs["Is Singular Ray"], socket)
    elif link == "sinh":
        node = tree.nodes.new("ShaderNodeMath")
        node.operation = "SINH"
        tree.links.new(node.outputs[0], socket)
    elif link in ("color", "alpha"):
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.new(name + "_c", 2, 2)
        tree.links.new(tex.outputs["Alpha" if link == "alpha" else "Color"], shader.inputs["Color" if kind == "emission" else "Emission Color"])
    elif link == "zero_color":
        # Strength 0 emits nothing, so a linked Color needs no warning.
        socket.default_value = 0
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.new(name + "_c", 2, 2)
        tree.links.new(tex.outputs["Color"], shader.inputs["Emission Color"])
    elif link in ("blue", "green", "other", "unclamped"):
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.new(name + "_mr", 2, 2)
        tex.image.colorspace_settings.name = "Non-Color"
        tex.image.pixels.foreach_set([.1, .9, .3, 1, .2, .8, .5, 1, .4, .6, .7, 1, .5, .5, .9, 1])
        tex.interpolation, tex.extension = "Linear", "EXTEND"
        sep = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(tex.outputs["Color"], sep.inputs[0])
        tree.links.new(sep.outputs["Y"], shader.inputs["Metallic"])
        tree.links.new(sep.outputs["X"], shader.inputs["Roughness"])
        mr = tree.nodes.new("ShaderNodeMapRange")
        uv = tree.nodes.new("ShaderNodeUVMap")
        uv.uv_map = kw.get("layer", "UVMap")
        uv.from_instancer = kw.get("instancer", False)
        tree.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        mr.clamp = link != "unclamped"
        for k, v in zip(("From Min", "From Max", "To Min", "To Max"), (.195, .957, 0, 7.2)):
            mr.inputs[k].default_value = v
        if link == "unclamped":
            mr.inputs["To Min"].default_value = 0.5  # becomes negative below From Min: 0.5 - .195/.762 * 6.7 < 0
        source = sep
        if link == "other":
            other = tree.nodes.new("ShaderNodeTexImage")
            other.image = bpy.data.images.new(name + "_other", 2, 2)
            other.image.colorspace_settings.name = "Non-Color"
            if kw.get("instancer"):
                tree.links.new(uv.outputs["UV"], other.inputs["Vector"])
            source = tree.nodes.new("ShaderNodeSeparateXYZ")
            tree.links.new(other.outputs["Color"], source.inputs[0])
        tree.links.new(source.outputs["Y" if link == "green" else "Z"], mr.inputs["Value"])
        tree.links.new(mr.outputs["Result"], socket)
        shader.inputs["Emission Color"].default_value = (.09, .8, 1, 1)
    return mat


C = (.3 * 7, .8 * 7, 7.0)
M = (6.2, .304 * 6.2, .037 * 6.2)
B = (.09, .8, 1)
# name: (material args, expected base, expected principled, expected emission, blue map, warning substring)
# Expected principled None leaves the reflection unchecked here: a Metallic 0 Principled BSDF reflects through its
# dielectric layer, which tests/shading_parity.py scores as rendered radiance against Cycles.
CASES = {
    "glow": (("emission",), (0, 0, 0), False, C, None, None),
    "dark": (("emission", dict(strength=0)), (0, 0, 0), False, None, None, None),
    "negative": (("emission", dict(strength=-1)), (0, 0, 0), False, None, None, "negative or non-finite"),
    "light_path": (("emission", dict(link="light_path")), (0, 0, 0), False, (1, 1, 1), None, None),
    "hyperbolic": (("emission", dict(link="sinh")), (0, 0, 0), False, None, None,
                   "Emission Strength: unsupported link (MATH), ignoring emission"),
    "textured": (("emission", dict(link="color")), (0, 0, 0), False, (1, 1, 1), None, None),
    "alpha": (("emission", dict(link="alpha")), (0, 0, 0), False, (1, 1, 1), None, None),
    "marrow": (("principled",), (.98, .412, .079), None, M, None, None),
    "plain": (("principled", dict(strength=0)), (.98, .412, .079), None, None, None, None),
    "steel": (("principled", dict(link="blue")), (.98, .412, .079), True, B, (.195, .957, 0, 7.2, 1), None),
    # The ordinary value graph handles these three non-packed strengths. Instancer UVs
    # keep the corresponding rejection cases outside the graph subset.
    "unclamped": (("principled", dict(link="unclamped")), (.98, .412, .079), True, (1, 1, 1), None, None),
    "unclamped_inst": (("principled", dict(link="unclamped", instancer=True)), (.98, .412, .079), True, None, None,
                       "negative or huge strength"),
    "green": (("principled", dict(link="green")), (.98, .412, .079), True, (1, 1, 1), None, None),
    "green_inst": (("principled", dict(link="green", instancer=True)), (.98, .412, .079), True, None, None,
                   "blue channel of the Metallic/Roughness texture"),
    "other": (("principled", dict(link="other")), (.98, .412, .079), True, (1, 1, 1), None, None),
    "other_inst": (("principled", dict(link="other", instancer=True)), (.98, .412, .079), True, None, None,
                   "blue channel of the Metallic/Roughness texture"),
    "zero_color": (("principled", dict(link="zero_color")), (.98, .412, .079), None, None, None, None),
    # The material keeps its blue emission; this mesh has no such UV layer, so it gets no mr and does not emit.
    "no_uv": (("principled", dict(link="blue", layer="Missing")), (.98, .412, .079), True, B,
              (.195, .957, 0, 7.2, 1), "blue-channel Emission Strength is lost"),
    "mix": (("mix",), (0, 0, 0), False, (1, 1, 1), None, None),
    "rough_mix": (("rough_mix",), (0, 0, 0), False, (1, 1, 1), None, None),
    "group": (("group",), (0, 0, 0), False, (1, 1, 1), None, None),
    "dangling": (("dangling",), None, None, None, None, None),
}


def synthetic():
    import bpy

    ex = exporter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    bpy.ops.object.camera_add(location=(0, -12, 4), rotation=(1.25, 0, 0))
    scene.camera = bpy.context.object
    for i, (name, (args, *_)) in enumerate(CASES.items()):
        bpy.ops.mesh.primitive_plane_add(location=(3 * i, 0, 0))
        bpy.context.object.name = name
        bpy.context.object.data.materials.append(material(name, args[0], **(args[1:] or [{}])[0]))

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "scene.br")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ex.main(out)
        text = open(out).read()
        br = ROOT / "build" / "br"
        loaded = None
        if br.exists():
            # The renderer must accept every record the exporter writes.
            loaded = subprocess.run([br, out, os.path.join(tmp, "f.pfm"), "4", "3", "1", "2", "1"],
                                    capture_output=True, text=True)
    lines = text.splitlines()
    err = err.getvalue()
    mats = {l.split()[1]: l.split()[2:] for l in lines if l.startswith("mat ")}
    tris = [l.split() for l in lines if l.startswith("tri ")]
    failed = 0
    close = lambda got, want: len(got) == len(want) and all(abs(float(a) - b) < 1e-5 for a, b in zip(got, want))
    for name, (_, base, principled, want, blue, warning) in CASES.items():
        mid = next(m for m in mats if m.split("_", 1)[-1] == name)
        rec = mats[mid]
        ok = base is None or close(rec[:3], base)
        ok = ok and (principled is None or ("principled" in rec) == principled)
        k = rec.index("emission") if "emission" in rec else None
        ok = ok and (k is None) == (want is None)
        if k is not None:
            ok = ok and close(rec[k + 1:k + 4], want)
            tail = rec[k + 4:]
            ok = ok and (tail == [] if blue is None else tail[0] == "blue" and close(tail[1:], blue))
        if name == "light_path":
            ok = ok and any(l.startswith(f"node {mid} ") and l.endswith(" singular_ray") for l in lines)
        if name in {"mix", "rough_mix", "group"}:
            ops = [l.split()[3] for l in lines if l.startswith(f"node {mid} ")]
            ok = ok and any(l.startswith(f"bind {mid} surface ") for l in lines)
            ok = ok and ops.count("closure_emission") == 1
            if name in {"mix", "rough_mix"}:
                expected = "closure_oren_nayar" if name == "rough_mix" else "closure_diffuse"
                ok = ok and expected in ops and "closure_mix" in ops
            else:
                ok = ok and any(l.startswith(f"node {mid} ") and l.split()[3:] == ["value", "5"] for l in lines)
        if name in {"textured", "alpha", "green", "unclamped", "other"}:
            ok = ok and any(l.startswith(f"bind {mid} emission_color ") for l in lines)
            ok = ok and any(l.startswith(f"bind {mid} emission_strength ") for l in lines)
        if blue:
            ok = ok and all(("mr" in t) == (name != "no_uv") for t in tris if t[1] == mid)
        warned = [l for l in err.splitlines() if ("material %s:" % name) in l or l.endswith(" for %s" % mid) or
                  (" for %s," % mid) in l or (" for %s;" % mid) in l]
        ok = ok and (any(warning in l for l in warned) if warning else not warned)
        failed += not ok
        print("%-10s mat %-60s warnings %d %s" % (name, " ".join(rec), len(warned), "ok" if ok else "FAIL"))
        if not ok:
            print("   ", warned)
    if loaded is not None and loaded.returncode != 0:
        print("build/br rejected the export: " + loaded.stderr)
        failed += 1
    assert len(ex.material(bpy.data.materials["steel"], {})) == 4
    if failed:
        print("exporter stderr:\n" + err)
        sys.exit("%d emission export check(s) failed" % failed)
    print("synthetic emission export checks passed" + ("" if loaded else " (build/br missing, not loaded)"),
          flush=True)


def liberty():
    import bpy

    ex = exporter()
    ex.image_pixels = lambda image: ("linear", None)  # graph extraction only
    got = {}
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            color, *_, emission = ex.material_params(mat, {})
        if emission or "emission" in err.getvalue():
            got[mat.name.split("/")[-1].strip()] = (color, emission.split(), err.getvalue())
    for name, (color, emission, err) in sorted(got.items()):
        print("%-14s base %-28s %s %s" % (name, " ".join("%.3g" % c for c in color), " ".join(emission),
                                          err.strip().replace("export_blender: warning: ", "| ")))
    want = {"far shore": 3, "middle shore": 3, "near shore": 3, "honey": 3, "ice blue": 3, "arc light": 3,
            "heliotrope": 3, "Weathered steel": 9}
    for name, n in want.items():
        color, emission, err = got[name]
        assert emission[0] == "emission" and len(emission) == 1 + n, (name, emission)
        # The coat warning names emission as the incompatible layer. Its own
        # emission record and all nine parameters are still checked below.
        if name == "Weathered steel":
            err = err.replace("unsupported Coat combination with emission, other layers or indirect shader, ignoring coat", "")
        assert "emission" not in err.lower(), (name, err)
    steel = got["Weathered steel"][1]
    assert steel[4] == "blue" and all(abs(float(a) - b) < 1e-6 for a, b in zip(steel[5:], (.195, .957, 0, 7.2, 1)))
    assert all(abs(float(a) - b) < 1e-6 for a, b in zip(steel[1:4], (.09, .8, 1))), steel
    assert got["ice blue"][0] == (0, 0, 0) and got["heliotrope"][0] != (0, 0, 0)
    assert got["radiance"][1] == [] and "ignoring emission" in got["radiance"][2]
    print("liberty prime emission export checks passed", flush=True)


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
