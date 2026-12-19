"""Focused exporter regression: the exported scene must match what Cycles renders, not the viewport.

  python3 tests/exporter_regression.py [--exporter tools/export_blender.py] [--blender blender] [--baseline-exporter OLD.py]

Builds single-feature probe scenes (tests/fidelity_scenes.py), exports each, and checks exact triangle
counts of the probe object. Expected counts come from Blender's subdivision arithmetic and from the
visibility rules Cycles uses, and were each confirmed against a Cycles reference render (see
tests/fidelity.py). With --baseline-exporter it also checks that scenes with no viewport/render
differences export to the same triangle multiset, materials, camera, world and lights.
"""
import argparse
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# probe name -> triangles of the 'feature' material expected in the export
CUBE = 12
EXPECT = {
    "base": CUBE,
    "subsurf_default": 6 * 4 ** 2 * 2,  # Subsurf defaults: viewport level 1, render level 2
    "subsurf_r3": 6 * 4 ** 3 * 2,  # viewport level 1, render level 3
    "hide_viewport": CUBE,  # disabled in viewports only, rendered
    "hide_eye": CUBE,  # hidden with the eye icon only, rendered
    "hide_render": 0,  # disabled in renders
    "mod_render_only": 3 * CUBE,  # Array enabled for render only
    "mod_viewport_only": CUBE,  # Array enabled for viewport only
    # Curve at render resolution. Blender 5 lists a curve twice (object + Mesh instance); it must export once.
    # The count is not derived here: None only checks the no-duplicate invariant below, CURVE_TRIS pins it.
    "curve_bevel": None,
}
CURVE_TRIS = 288  # unique render-resolution triangles; Cycles reference L2 0.115 (viewport) -> 0.042 (this); rest is smooth shading


def export(blender, exporter, blend, out):
    result = subprocess.run([blender, "-b", str(blend), "--python-exit-code", "1", "-P", str(exporter), "--", str(out)], check=True, capture_output=True)
    # Every host writes LF line endings, so the same scene hashes the same on Windows, macOS and Linux.
    assert b"\r" not in Path(out).read_bytes(), "%s: CR in the exported scene" % out
    if b"render evaluation unavailable" in result.stderr:
        raise RuntimeError(result.stderr.decode(errors="replace"))


def parse(path):
    tris, mats, other = Counter(), {}, []
    for line in Path(path).read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if t[0] == "tri":
            tris[t[1]] += 1
        elif t[0] == "mat":
            mats[t[1]] = t[2:5]
        else:
            other.append(line)
    return tris, mats, other


def feature_tris(tris):
    return sum(n for m, n in tris.items() if m.endswith("_feature"))


SKIPPED = r"""
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.object.camera_add(location=(0, 0, 5))
scene.camera = bpy.context.object
bpy.ops.mesh.primitive_plane_add()
bpy.ops.object.grease_pencil_add(type="MONKEY")
bpy.context.object.name = "Strokes"
for kind in ("SPHERE", "PLANE", "VOLUME"):
    bpy.ops.object.lightprobe_add(type=kind)
    bpy.context.object.name = "Probe" + kind.title()
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


def check_skipped(blender, exporter, tmp):
    """Objects Cycles renders but br does not export, and EEVEE light probes, are named in warnings."""
    blend, out = tmp / "skipped.blend", tmp / "skipped.br"
    subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", SKIPPED,
                    "--", str(blend)], check=True, capture_output=True)
    log = subprocess.run([blender, "-b", str(blend), "--python-exit-code", "1", "-P", str(exporter), "--",
                          str(out)], check=True, capture_output=True, text=True).stderr
    warnings = [line for line in log.splitlines() if "export_blender: warning:" in line]
    missing = [name for name in ("Strokes", "ProbeSphere", "ProbePlane", "ProbeVolume")
               if sum(("object %s:" % name) in w and "skipped" in w for w in warnings) != 1]
    print("%-18s Grease Pencil and light probe warnings %s" % ("skipped", "FAIL " + ", ".join(missing) if missing else "ok"))
    return len(missing)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exporter", default=str(ROOT / "tools" / "export_blender.py"))
    p.add_argument("--blender", default="blender")
    p.add_argument("--baseline-exporter")
    a = p.parse_args()
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run([a.blender, "-b", "--python-exit-code", "1", "-P", str(HERE / "fidelity_scenes.py"), "--", "build-probes", str(tmp), *EXPECT], check=True, capture_output=True)
        for name, want in EXPECT.items():
            out = tmp / (name + ".br")
            export(a.blender, a.exporter, tmp / (name + ".blend"), out)
            tris, mats, other = parse(out)
            got = feature_tris(tris)
            if name == "curve_bevel":
                want = CURVE_TRIS
            lines = [l for l in out.read_text().splitlines() if l.startswith("tri ")]
            dups = len(lines) - len(set(lines))
            ok = (want is None or got == want) and dups == 0
            failed += not ok
            print("%-18s feature triangles %5d expected %s, duplicate triangle records %d %s" % (name, got, "-" if want is None else want, dups, "ok" if ok else "FAIL"))
            if name == "base" and a.baseline_exporter:
                old = tmp / "base.old.br"
                export(a.blender, a.baseline_exporter, tmp / "base.blend", old)
                # a scene with no viewport/render differences must export the same records, in any order
                same = sorted(old.read_text().splitlines()) == sorted(out.read_text().splitlines())
                failed += not same
                print("%-18s same triangles/materials/camera/lights as baseline exporter: %s" % ("base", "ok" if same else "FAIL"))
        failed += check_skipped(a.blender, a.exporter, tmp)
    if failed:
        raise SystemExit("%d exporter regression check(s) failed" % failed)
    print("exporter regression: all checks passed")


if __name__ == "__main__":
    main()
