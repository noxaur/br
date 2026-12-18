"""Blender spot light export checks (synthetic scenes).

  python3 tests/spot_exports.py [--exporter tools/export_blender.py] [build/br build/br-cuda ...]

Each spot light exports as `spot x y z ux uy uz vx vy vz dx dy dz angle blend Ir Ig Ib`. U and V are the
world object X and Y axes and D is -Z, all including scale. Angle is the full Spot Size in degrees, clamped
to 180. Intensity is energy times 2^exposure times color over 4 pi, independent of the cone. Checked cases:
  plain     unit transform, 60 degrees, blend 0.25
  posed     rotated, nonuniform and mirrored scale with exposure and color
  hard      blend 0
  full      Spot Size pi, whose float32 value converts to just over 180 degrees
  flat      zero scale on one axis: skipped with a warning
  thin      Z scale 1e-7, invertible but rejected by src/scene/mod.rs: skipped with the same warning
  slim      Z scale 1e-5, near the renderer's limit but accepted: exported
  soft      Radius 0.5: preserved as a finite spotlight
Every other case sets Radius to 0, so it exports without warnings. Each renderer given (default build/br
when it exists) must load a scene with every exported record and reject one with the thin record as written.
Set BLENDER to choose the Blender executable.
"""
import argparse
import contextlib
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def synthetic(exporter_path, out):
    import importlib.util

    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    bpy.ops.object.camera_add(location=(0, -12, 4), rotation=(1.25, 0, 0))
    scene.camera = bpy.context.object
    cases = {
        # name: (location, rotation, scale, size, blend, energy, exposure, color[, radius])
        "plain": ((0, 0, 3), (0, 0, 0), (1, 1, 1), math.radians(60), .25, 100, 0, (1, 1, 1)),
        "posed": ((1, -2, 4), (.4, -.3, 1.1), (-1.5, .7, 1.2), math.radians(80), .6, 250, .75, (.9, .6, .3)),
        "hard": ((-1, 1, 2), (.2, 0, 0), (1, 1, 1), math.radians(35), 0, 40, 0, (1, 1, 1)),
        "full": ((2, 2, 2), (0, 0, 0), (1, 1, 1), math.pi, 1, 10, 0, (1, 1, 1)),
        "flat": ((0, 3, 2), (0, 0, 0), (1, 0, 1), math.radians(45), .5, 10, 0, (1, 1, 1)),
        "thin": ((3, 0, 2), (.3, .2, 0), (1, 1, 1e-7), math.radians(45), .5, 10, 0, (1, 1, 1)),
        "slim": ((0, -3, 2), (.3, .2, 0), (1, 1, 1e-5), math.radians(45), .5, 10, 0, (1, 1, 1)),
        "soft": ((-2, -1, 3), (0, 0, 0), (1, 1, 1), math.radians(50), .3, 60, 0, (1, 1, 1), .5),
    }
    for name, (loc, rot, scale, size, blend, energy, exposure, color, *radius) in cases.items():
        light = bpy.data.lights.new(name, "SPOT")
        light.spot_size, light.spot_blend = size, blend
        # New lights default to a nonzero Radius, which the exporter warns about.
        light.shadow_soft_size = radius[0] if radius else 0
        light.energy, light.exposure, light.color = energy, exposure, color
        ob = bpy.data.objects.new(name, light)
        ob.location, ob.rotation_euler, ob.scale = loc, rot, scale
        scene.collection.objects.link(ob)

    spec = importlib.util.spec_from_file_location("export_blender", exporter_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        _, _, lights, _ = mod.collect_for_render(scene)
    records = [[float(x) for x in line.split()[1:18]] for line in lights if line.startswith("spot ")]
    failed = 0

    def check(what, ok):
        nonlocal failed
        failed += not ok
        print("%-40s %s" % (what, "ok" if ok else "FAIL"))

    check("six spot records, no other lights", len(records) == 6 and len(lights) == 6)
    check("soft: preserved radius", sum(line.endswith(" radius 0.5") for line in lights) == 1
          and "spot light soft" not in err.getvalue())
    for name, (loc, rot, scale, size, blend, energy, exposure, color, *_) in cases.items():
        ob = bpy.data.objects[name]
        if name in ("flat", "thin"):
            check(name + ": warned and skipped", "degenerate spot light %s ignored" % name in err.getvalue())
            continue
        m = ob.matrix_world
        axes = m.to_3x3()
        want = [*m.translation, *axes.col[0], *axes.col[1], *-axes.col[2],
                min(math.degrees(ob.data.spot_size), 180), ob.data.spot_blend]
        want += [c * energy * 2 ** exposure / (4 * math.pi) for c in color]
        got = next((r for r in records if all(abs(a - b) < 1e-6 for a, b in zip(r[:3], m.translation))), None)
        check(name + ": record fields", got is not None and len(got) == 17
              and all(abs(a - b) <= 1e-6 * max(1, abs(b)) for a, b in zip(got, want)))
        if got is not None:
            # D follows the light's aim, local -Z.
            aim = (m.to_3x3() @ Vector((0, 0, -1))).normalized()
            d = Vector(got[9:12]).normalized()
            check(name + ": aims along local -Z", (d - aim).length < 1e-6)
    full = next(r for r in records if abs(r[0] - 2) < 1e-6)
    check("full: angle clamped to 180", full[12] == 180)
    stray = [l for l in err.getvalue().splitlines() if "warning" in l
             and not any("spot light %s " % n in l for n in ("flat", "thin", "soft"))]
    check("no other warnings", not stray)
    if err.getvalue().strip():
        print("exporter stderr:\n" + err.getvalue().rstrip())
    # Scenes for the renderer check: every exported record, and the thin record as it would be written.
    m = bpy.data.objects["thin"].matrix_world
    axes = m.to_3x3()
    thin = "spot " + mod.f(*m.translation, *axes.col[0], *axes.col[1], *-axes.col[2], 45, .5, 1, 1, 1)
    head = "camera 0 -12 4 0 0 0 0 0 1 40\nmat m .8 .8 .8\ntri m -9 -9 0 9 -9 0 9 9 0\n"
    Path(out, "accepted.br").write_text(head + "\n".join(lights) + "\n")
    Path(out, "thin.br").write_text(head + thin + "\n")
    if failed:
        sys.exit("%d spot export check(s) failed" % failed)
    print("spot export checks passed", flush=True)


def renderer_checks(exes, out):
    failed = 0
    for exe in exes:
        for name, ok in (("accepted", True), ("thin", False)):
            r = subprocess.run([exe, Path(out, name + ".br"), Path(out, name + ".pfm"), "1", "1", "1", "1", "1"],
                               capture_output=True, text=True)
            good = r.returncode == 0 if ok else r.returncode != 0 and "invalid spot light" in r.stderr
            failed += not good
            print("%-40s %s" % ("%s: %s %s" % (exe, "loads" if ok else "rejects", name), "ok" if good else
                                "FAIL (exit %d: %s)" % (r.returncode, r.stderr.strip()[-200:])))
    if failed:
        sys.exit("%d spot renderer check(s) failed" % failed)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        synthetic(*sys.argv[sys.argv.index("--") + 1:][:2])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
        p.add_argument("renderers", nargs="*")
        a = p.parse_args()
        exes = a.renderers or [str(p) for p in [ROOT / "build" / "br"] if p.exists()]
        if not exes:
            print("build/br not found, skipping renderer checks")
        blender = os.environ.get("BLENDER", "blender")
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--",
                            str(Path(a.exporter).resolve()), out], check=True)
            renderer_checks(exes, out)
