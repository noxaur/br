# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Per William Krogstad-Østensen
# See licenses/GPL-3.0-or-later.txt for the Blender integration license.
"""Inventory Blender 5.3 shader types and probe the public exporter. No rendering."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Suffixes of public bpy.types.ShaderNode subclasses. Keep legacy types visible.
FAMILIES = {
    "input": """AmbientOcclusion Attribute CameraData Fresnel HairInfo LayerWeight LightFalloff
        LightPath NewGeometry ObjectInfo ParticleInfo PointInfo RGB Raycast
        Tangent TexCoord UVAlongStroke UVMap Value VertexColor VolumeInfo Wireframe""",
    "texture": """TexBrick TexChecker TexEnvironment TexGabor TexGradient TexIES TexImage TexMagic
        TexNoise TexSky TexVoronoi TexWave TexWhiteNoise""",
    "value": """Bevel Blackbody BrightContrast Bump Clamp CombineColor CombineXYZ Displacement
        FloatCurve Gamma Group HueSaturation Invert MapRange Mapping Math Mix MixRGB Normal NormalMap
        RGBCurve RGBToBW RadialTiling Script SeparateColor SeparateXYZ Squeeze ValToRGB VectorCurve
        VectorDisplacement VectorMath VectorRotate VectorTransform Wavelength""",
    "closure": """AddShader Background BsdfAnisotropic BsdfDiffuse BsdfGlass BsdfHair BsdfHairPrincipled
        BsdfMetallic BsdfPrincipled BsdfRayPortal BsdfRefraction BsdfSheen BsdfToon BsdfTranslucent
        BsdfTransparent Emission Holdout MixShader SubsurfaceScattering VolumeAbsorption
        VolumeCoefficients VolumePrincipled VolumeScatter""",
    "output": "OutputAOV OutputLight OutputLineStyle OutputMaterial OutputWorld",
}
EXCLUDED = set("""CustomGroup EeveeSpecular ShaderToRGB LightAccumulation LightEvaluation
    LightIterInternalInput LightIterInternalOutput LightInfo ShadowRaycast""".split())
# Curated image evidence only. See docs/shader-coverage.md for exact scopes and links.
PARTIAL = set("""TexIES TexSky Bevel RadialTiling VectorCurve BsdfMetallic BsdfRefraction BsdfToon
    AmbientOcclusion LightPath NewGeometry Raycast TexCoord UVMap Value
    Attribute CameraData Fresnel LayerWeight ObjectInfo RGB Tangent VertexColor Wireframe
    TexBrick TexChecker TexGabor TexGradient TexMagic TexVoronoi TexWave TexWhiteNoise
    Blackbody BrightContrast Clamp Gamma Invert Mix Normal RGBToBW SeparateColor VectorRotate VectorTransform
    TexEnvironment TexImage TexNoise Bump CombineColor CombineXYZ Group MapRange Mapping Math
    MixRGB NormalMap SeparateXYZ ValToRGB VectorMath AddShader Background BsdfDiffuse BsdfGlass
    BsdfAnisotropic BsdfSheen SubsurfaceScattering BsdfPrincipled BsdfRayPortal BsdfTransparent Emission MixShader VolumeAbsorption
    VolumeCoefficients VolumeScatter OutputMaterial OutputWorld""".split())
SKIP = set("UVAlongStroke Group Script Background".split())


def generate(folder):
    import bpy

    if bpy.app.version[:2] != (5, 3):
        raise RuntimeError(f"Expected Blender 5.3, found {bpy.app.version_string}")
    catalog = {name.removeprefix("ShaderNode") for name in dir(bpy.types)
               if name.startswith("ShaderNode") and name != "ShaderNode"
               and issubclass(getattr(bpy.types, name), bpy.types.ShaderNode)}
    names = [name for group in FAMILIES.values() for name in group.split()]
    delta = catalog.symmetric_difference(names + list(EXCLUDED))
    if delta or len(set(names)) != len(names) or not PARTIAL.issubset(names):
        raise RuntimeError(f"Review shader catalog or duplicate classifications: {sorted(delta)}")

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    bpy.data.objects.remove(bpy.data.objects["Cube"], do_unlink=True)
    probes = {}
    for family, members in FAMILIES.items():
        for name in members.split():
            if family == "output" or name in SKIP:
                continue
            bpy.ops.mesh.primitive_cube_add(location=(3 * len(probes), 0, 0))
            mat = bpy.data.materials.new("Probe" + name)
            mat.use_nodes = True
            bpy.context.object.data.materials.append(mat)
            tree = mat.node_tree
            tree.nodes.clear()
            new, link = tree.nodes.new, tree.links.new
            dest = new("ShaderNodeOutputMaterial")
            node = new("ShaderNode" + name)
            if family == "closure":
                target = "Volume" if name.startswith("Volume") else "Surface"
                link(node.outputs[0], dest.inputs[target])
                probes[name] = target
            else:
                diffuse = new("ShaderNodeBsdfDiffuse")
                link(diffuse.outputs[0], dest.inputs["Surface"])
                output = next(s for s in node.outputs if s.enabled and s.type in {"RGBA", "VECTOR", "VALUE"})
                link(output, diffuse.inputs["Color"])
                probes[name] = output.name + " -> Color"
    (folder / "probes.json").write_text(json.dumps(probes))
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "catalog.blend"))


def inventory(folder, blender):
    def run(*args):
        command = [blender, "-b", "--factory-startup", "--python-exit-code", "1", *args]
        result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            sys.exit(result.stdout)
        return result.stdout

    run("-P", str(Path(__file__).resolve()), "--", str(folder))
    log = run(str(folder / "catalog.blend"), "-P", "tools/export_blender.py", "--", str(folder / "catalog.br"))
    records = (folder / "catalog.br").read_text().splitlines()
    probes = json.loads((folder / "probes.json").read_text())
    materials = {}
    bindings = {}
    for line in records:
        fields = line.split()
        if fields[:1] == ["mat"]:
            materials[fields[1].split("_")[-1]] = fields[2:]
        if fields[:1] == ["bind"]:
            bindings.setdefault(fields[1].split("_")[-1], []).append(fields[2])
    diffuse = materials["ProbeBsdfDiffuse"]
    for family, members in FAMILIES.items():
        for name in members.split():
            mat = "Probe" + name
            warnings = [line for line in log.splitlines() if "warning:" in line
                        and re.search(rf"material {mat}\b", line)]
            outputs = sorted(bindings.get(mat, []))
            fallback = None
            if any("using default value" in line or "not exported" in line for line in warnings):
                fallback = "diagnostic"
            # Distinct surface closures can silently collapse to the plain diffuse control.
            if probes.get(name) == "Surface" and name != "BsdfDiffuse" and not outputs:
                if materials.get(mat) == diffuse:
                    fallback = "same record as diffuse"
            status = "partial" if name in PARTIAL else "unsupported" if fallback else "unverified"
            yield dict(family=family, name=name, status=status, probe=probes.get(name),
                       material=materials.get(mat), base_color_binding="base_color" in outputs,
                       bindings=outputs, fallback=fallback, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--json", action="store_true", help="Include probe sockets and exporter diagnostics")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        rows = list(inventory(Path(folder), args.blender))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("Family | Partial | Unsupported probe | Unverified | Total")
    print("--- | ---: | ---: | ---: | ---:")
    for family in [*FAMILIES, "Total"]:
        counts = Counter(r["status"] for r in rows if family == "Total" or r["family"] == family)
        print(f"{family} | {counts['partial']} | {counts['unsupported']} | {counts['unverified']} | {sum(counts.values())}")
    for status in ("partial", "unsupported", "unverified"):
        print(status, ", ".join(r["name"] for r in rows if r["status"] == status))


if __name__ == "__main__":
    if "bpy" in sys.modules:
        generate(Path(sys.argv[-1]))
    else:
        main()
