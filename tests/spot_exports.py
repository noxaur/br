"""Blender spot light export checks (synthetic, nothing is rendered).

  python3 tests/spot_exports.py [--exporter tools/export_blender.py]

Each spot light exports as `spot x y z ux uy uz vx vy vz dx dy dz angle blend Ir Ig Ib`. U and V are the
world object X and Y axes and D is -Z, all including scale. Angle is the full Spot Size in degrees, clamped
to 180. Intensity is energy times 2^exposure times color over 4 pi, independent of the cone. Checked cases:
  plain     unit transform, 60 degrees, blend 0.25
  posed     rotated, nonuniform and mirrored scale with exposure and color
  hard      blend 0
  full      Spot Size pi, whose float32 value converts to just over 180 degrees
  flat      zero scale on one axis: skipped with a warning
  soft      Radius 0.5: exported as a point (radius 0) with a warning
Every other case sets Radius to 0, so it exports without warnings.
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

ROOT = Path(__file__).resolve().parents[1]


def synthetic(exporter_path):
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
    records = [[float(x) for x in line.split()[1:]] for line in lights if line.startswith("spot ")]
    failed = 0

    def check(what, ok):
        nonlocal failed
        failed += not ok
        print("%-40s %s" % (what, "ok" if ok else "FAIL"))

    check("five spot records, no other lights", len(records) == 5 and len(lights) == 5)
    check("soft: warned about radius", "spot light soft approximated with zero radius" in err.getvalue())
    for name, (loc, rot, scale, size, blend, energy, exposure, color, *_) in cases.items():
        ob = bpy.data.objects[name]
        if name == "flat":
            check("flat: warned and skipped", "degenerate spot light flat ignored" in err.getvalue())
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
    stray = [l for l in err.getvalue().splitlines()
             if "warning" in l and "spot light flat" not in l and "spot light soft" not in l]
    check("no other warnings", not stray)
    if err.getvalue().strip():
        print("exporter stderr:\n" + err.getvalue().rstrip())
    if failed:
        sys.exit("%d spot export check(s) failed" % failed)
    print("spot export checks passed", flush=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        synthetic(sys.argv[sys.argv.index("--") + 1])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
        a = p.parse_args()
        blender = os.environ.get("BLENDER", "blender")
        subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--",
                        str(Path(a.exporter).resolve())], check=True)
