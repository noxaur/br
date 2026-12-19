"""Blender export checks for camera clipping, sphere lights, ray visibility and dense particle hair.

  python3 tests/parity_exports.py [--exporter tools/export_blender.py] [build/br build/br-metal ...]

One synthetic scene, exported through the public exporter entry point. Checked records:
  clip       an orthographic camera writes `clip_start` with its Clip Start
  ball       point light, Radius 0.5, Soft Falloff off: `radius 0.5 sphere`
  soft       the same light with Soft Falloff on: `radius 0.5` without `sphere`
  cone       spot light, Radius 0.25, Soft Falloff off: `radius 0.25 sphere`
  shell      a mesh hidden from diffuse and transmission rays: `object N nodiffuse notransmission`
  curves     Curves Info on a mesh material reads zero, as Cycles does, without a warning
  hair       72,000 render segments keep every path step as four-sided strands, without the dense warning
Each renderer given (default build/br when it exists) must load the exported scene.
Set BLENDER to choose the Blender executable.
"""
import argparse
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def synthetic(exporter_path, out, dense):
    import importlib.util

    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    bpy.ops.object.camera_add(location=(0, -12, 4), rotation=(1.25, 0, 0))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 6
    scene.camera.data.clip_start = 0.375

    def light(name, kind, radius, soft, location):
        data = bpy.data.lights.new(name, kind)
        data.shadow_soft_size, data.use_soft_falloff, data.energy = radius, soft, 100
        ob = bpy.data.objects.new(name, data)
        ob.location = location
        scene.collection.objects.link(ob)

    light("ball", "POINT", 0.5, False, (1, 0, 3))
    light("soft", "POINT", 0.5, True, (-1, 0, 3))
    light("cone", "SPOT", 0.25, False, (0, 2, 3))

    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1))
    shell = bpy.context.object
    shell.name = "shell"
    shell.visible_diffuse = shell.visible_transmission = False

    # Transparent Color from a ramp of Curves Info Intercept, on ordinary mesh geometry.
    material = bpy.data.materials.new("curves")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    ramp = nodes.new("ShaderNodeValToRGB")
    info = nodes.new("ShaderNodeHairInfo")
    links.new(info.outputs["Intercept"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], transparent.inputs["Color"])
    links.new(transparent.outputs["BSDF"], output.inputs["Surface"])
    bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, 0))
    plane = bpy.context.object
    plane.name = "emitter"
    plane.data.materials.append(material)

    # 9000 paths of 2^3 render steps: above the eight-sided budget, below the straight-taper limit.
    hair = plane.modifiers.new("hair", "PARTICLE_SYSTEM").particle_system.settings
    hair.type, hair.count, hair.render_step, hair.hair_length = "HAIR", 9000, 3, 0.5

    if dense:
        # 288,000 segments exceed the old straight-taper threshold.
        hair.render_step = 5
        hair.kink, hair.kink_amplitude, hair.kink_frequency = "CURL", .02, 2
        hair.child_type, hair.rendered_child_count = "SIMPLE", 1
        hair.use_parent_particles = False
        scene.cycles_curves.shape = "THICK"

    spec = importlib.util.spec_from_file_location("export_blender", exporter_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    err = io.StringIO()
    path = str(Path(out, "scene.br"))
    with contextlib.redirect_stderr(err):
        mod.main(path)
    lines = Path(path).read_text().splitlines()
    warnings = [line for line in err.getvalue().splitlines() if "warning" in line and "Deprecation" not in line]
    failed = 0

    def check(what, ok):
        nonlocal failed
        failed += not ok
        print("%-52s %s" % (what, "ok" if ok else "FAIL"))

    def record(prefix, x):
        return [line for line in lines if line.startswith(prefix) and abs(float(line.split()[1]) - x) < 1e-6]

    check("clip: orthographic camera writes clip_start", "clip_start 0.375" in lines)
    ball, soft, cone = record("point ", 1), record("point ", -1), record("spot ", 0)
    check("ball: sphere point light", len(ball) == 1 and " radius 0.5 sphere" in ball[0])
    check("soft: facing disk keeps no sphere flag", len(soft) == 1 and " radius 0.5" in soft[0]
          and "sphere" not in soft[0])
    check("cone: sphere spot light", len(cone) == 1 and " radius 0.25 sphere" in cone[0])
    hidden = [line for line in lines if line.startswith("object ") and "nodiffuse" in line]
    check("shell: hidden from diffuse and transmission", len(hidden) == 1
          and hidden[0].split()[2:] == ["nodiffuse", "notransmission"])
    check("curves: no Curves Info warning", not any("Curves Info" in w for w in warnings))
    strands = [line.split() for line in lines if line.startswith("strand ")]
    check("hair: every path exported", len(strands) == 9000)
    if dense:
        check("hair: all 33 points survive on every round path",
              bool(strands) and all(s[3] == "33" and s[-1] == "round" for s in strands))
        def curved(s):
            points = [tuple(map(float, s[i:i+3])) for i in range(4, 4+4*int(s[3]), 4)]
            return any(abs(2*m-a-b) > 1e-4 for a,m,b in zip(points[0],points[8],points[16]))
        check("hair: dense curls retained", any(map(curved, strands)))
    else:
        check("hair: four sides and nine points per path", bool(strands)
              and all(s[2] == "4" and s[3] == "9" for s in strands))
    check("hair: no dense approximation warning", not any("dense paths" in w for w in warnings))
    if warnings:
        print("exporter warnings:\n" + "\n".join(warnings))
    if failed:
        sys.exit("%d parity export check(s) failed" % failed)
    print("parity export checks passed", flush=True)


def renderer_checks(exes, out):
    failed = 0
    for exe in exes:
        r = subprocess.run([exe, Path(out, "scene.br"), Path(out, "scene.pfm"), "4", "4", "1", "2", "1"],
                           capture_output=True, text=True)
        failed += r.returncode != 0
        print("%-52s %s" % ("%s: loads the exported scene" % exe, "ok" if r.returncode == 0 else
                            "FAIL (exit %d: %s)" % (r.returncode, r.stderr.strip()[-200:])))
    if failed:
        sys.exit("%d parity renderer check(s) failed" % failed)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        synthetic(*sys.argv[sys.argv.index("--") + 1:][:3])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--dense", action="store_true")
        p.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
        p.add_argument("renderers", nargs="*")
        a = p.parse_args()
        exes = a.renderers or [str(p) for p in [ROOT / "build" / "br"] if p.exists()]
        if not exes:
            print("build/br not found, skipping renderer checks")
        blender = os.environ.get("BLENDER", "blender")
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--",
                            str(Path(a.exporter).resolve()), out, "dense" if a.dense else ""], check=True)
            renderer_checks(exes, out)
