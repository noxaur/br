"""Live check of the exporter's sample clamp record and warnings. Needs Blender 5.3; no renderer, no Cycles renders.

  python3 tests/clamp_selection/export_check.py

Each case builds a small synthetic scene in background Blender: a white Diffuse BSDF floor, zero, two or three
zero-radius point lights, a camera and a black world. Some cases set Cycles Light Tree, Light Threshold and
Clamp Direct / Indirect. The script then exports the scene with tools/export_blender.py, with or without
--sample-clamp. It checks the hit_clamp record and the clamp warning against the expected exporter behaviour:

  default export          no hit_clamp record and no clamp warning, even with limits set
  both limits 0           no record and no warning, with or without --sample-clamp
  --sample-clamp          `hit_clamp D I uniform` (Light Tree off) or `hit_clamp D I tree` (on, at most two
                          lights) and the selection warning, unless a reason below applies; then the plain
                          `hit_clamp D I` record and one "Partial Cycles clamp" warning naming exactly the reasons:
    Light Tree off, Light Threshold t > 0 and a limit c with 0 < c < t (c = t and c > t stay uniform)
    Light Tree on with more than two lights (Light Threshold does not matter with the tree on)
    no lights

One line per case. Exit status 0 when every case passes, 1 otherwise.
Environment: BLENDER (default blender), EXPORTER (default tools/export_blender.py), BLENDER_THREADS for
Blender -t. A Windows blender.exe launched from WSL gets Windows paths through wslpath; CRLF output reads as LF.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve()
SEPARATE = 1e-6  # relative tolerance for limits written with %.9g from Blender's 32-bit floats

# name: (lights, Light Tree, Light Threshold, Clamp Direct, Clamp Indirect, --sample-clamp)
CASES = {
    "default-direct": (2, 0, 0.01, 1.0, 0.0, False),
    "default-both": (2, 1, 0.01, 1.0, 2.0, False),
    "optin-zero-tree0": (2, 0, 0.01, 0.0, 0.0, True),
    "optin-zero-tree1": (2, 1, 0.03, 0.0, 0.0, True),
    "optin-zero-nolights": (0, 0, 0.01, 0.0, 0.0, True),
    "default-zero": (2, 0, 0.01, 0.0, 0.0, False),
}
for _t in (0.0, 0.01, 0.03):
    for _c in (0.005, 0.01, 0.02, 0.03, 0.05):
        CASES[f"tree0-t{_t:g}-direct{_c:g}"] = (2, 0, _t, _c, 0.0, True)
        CASES[f"tree0-t{_t:g}-indirect{_c:g}"] = (2, 0, _t, 0.0, _c, True)
CASES.update({
    "tree0-t0.01-direct0.05-indirect0.005": (2, 0, 0.01, 0.05, 0.005, True),
    "tree0-t0.01-direct0.005-indirect0.05": (2, 0, 0.01, 0.005, 0.05, True),
    "tree0-t0.03-three-lights": (3, 0, 0.03, 1.0, 0.0, True),
    "tree1-t0-direct0.005": (2, 1, 0.0, 0.005, 0.0, True),
    "tree1-t0.03-direct0.005": (2, 1, 0.03, 0.005, 0.0, True),
    "tree1-t0.03-indirect0.005": (2, 1, 0.03, 0.0, 0.005, True),
    "tree1-t0.01-one-light": (1, 1, 0.01, 1.0, 0.0, True),
    "tree1-t0.01-three-lights": (3, 1, 0.01, 1.0, 0.0, True),
    "tree1-t0.03-three-lights-below": (3, 1, 0.03, 0.005, 0.0, True),
    "tree0-nolights": (0, 0, 0.01, 1.0, 0.0, True),
    "tree1-nolights": (0, 1, 0.01, 0.0, 1.0, True),
    "tree0-t0.03-nolights-below": (0, 0, 0.03, 0.005, 0.0, True),
})


def expected(case):
    """(record words or None, warning or None) the exporter should produce."""
    lights, tree, threshold, direct, indirect, opt_in = CASES[case]
    if not opt_in or not (direct or indirect):
        return None, None
    reasons = []
    if not lights:
        reasons.append("the scene has no lights to select")
    if tree and lights > 2:
        reasons.append("Light Tree is on with %d lights (at most two)" % lights)
    if not tree and any(0 < c < threshold for c in (direct, indirect)):
        reasons.append("Light Threshold %g exceeds an enabled clamp limit" % threshold)
    if reasons:
        return ["hit_clamp", direct, indirect], (
            "Partial Cycles clamp (direct %g, indirect %g) applies only to ray hits and world escape. Sampled "
            "lights and volume scattering remain unclamped (%s). MIS and roulette can differ."
            % (direct, indirect, "; ".join(reasons)))
    mode = "tree" if tree else "uniform"
    return ["hit_clamp", direct, indirect, mode], (
        "Cycles clamp (direct %g, indirect %g) applies to ray hits, world escape and each sampled point light at "
        "its %s selection probability times the limit. Roulette can differ." % (direct, indirect, mode))


def build(case, out):
    """Inside Blender: build the case's scene and save it to out."""
    import bpy
    lights, tree, threshold, direct, indirect, _ = CASES[case]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("Black")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    m = bpy.data.materials.new("White")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (1, 1, 1, 1)
    bsdf.inputs["Roughness"].default_value = 0.0
    nt.links.new(bsdf.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    me = bpy.data.meshes.new("Floor")
    me.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(m)
    s.collection.objects.link(bpy.data.objects.new("Floor", me))
    for i, position in enumerate([(-1, 0, 2), (1, 0, 2), (0, 1, 2)][:lights]):
        ld = bpy.data.lights.new(f"Point{i}", "POINT")
        ld.shadow_soft_size, ld.energy = 0.0, 100.0 * (i + 1)
        ob = bpy.data.objects.new(f"Point{i}", ld)
        ob.location = position
        s.collection.objects.link(ob)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    cam.location = (0, 0, 5)
    s.collection.objects.link(cam)
    s.camera = cam
    s.render.engine = "CYCLES"
    cy = s.cycles
    cy.use_light_tree, cy.light_sampling_threshold = bool(tree), threshold
    cy.sample_clamp_direct, cy.sample_clamp_indirect = direct, indirect
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=False)


BLENDER = os.environ.get("BLENDER", "blender")
EXPORTER = Path(os.environ.get("EXPORTER", HERE.parents[2] / "tools" / "export_blender.py")).resolve()


def path(p):
    if BLENDER.lower().endswith(".exe"):
        return subprocess.run(["wslpath", "-w", str(p)], check=True, capture_output=True, text=True).stdout.strip()
    return str(p)


def blender(*args):
    threads = ["-t", os.environ["BLENDER_THREADS"]] if os.environ.get("BLENDER_THREADS") else []
    proc = subprocess.run([BLENDER, "-b", "--factory-startup", "-noaudio", *threads, "--python-exit-code", "1",
                           *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    return proc.returncode, (proc.stdout + proc.stderr).replace("\r\n", "\n")


def same(got, want):
    """Compare record words; numbers to SEPARATE relative tolerance."""
    if len(got) != len(want) or got[0] != want[0] or got[3:] != want[3:]:
        return False
    try:
        return all(abs(float(g) - w) <= SEPARATE * max(abs(w), 1e-12) for g, w in zip(got[1:3], want[1:3]))
    except ValueError:
        return False


def check(case, tmp):
    blend, out = Path(tmp) / f"{case}.blend", Path(tmp) / f"{case}.br"
    code, log = blender("--python", path(HERE), "--", "build", case, path(blend))
    if code:
        return False, f"scene build exited {code}: {log.strip()[-300:]}"
    code, log = blender(path(blend), "--python", path(EXPORTER), "--", path(out),
                        *(["--sample-clamp"] if CASES[case][5] else []))
    if code:
        return False, f"export exited {code}: {log.strip()[-300:]}"
    records = [line.split() for line in out.read_bytes().decode().replace("\r\n", "\n").splitlines()
               if line.startswith("hit_clamp")]
    warnings = [line.split("export_blender: warning: ", 1)[1] for line in log.splitlines()
                if "export_blender: warning: " in line and "clamp" in line.lower()]
    want_record, want_warning = expected(case)
    got = " ".join(records[0]) if records else "no record"
    problems = []
    if want_record is None and records or want_record is not None and not (len(records) == 1
                                                                          and same(records[0], want_record)):
        problems.append(f"record {got!r}, expected "
                        + (repr(" ".join(map(str, want_record))) if want_record else "none"))
    if warnings != ([want_warning] if want_warning else []):
        problems.append(f"clamp warnings {warnings!r}, expected {[want_warning] if want_warning else []!r}")
    if problems:
        return False, "; ".join(problems)
    return True, got + (" + fallback warning" if want_warning and want_warning.startswith("Partial")
                        else " + selection warning" if want_warning else "")


def main():
    failed = 0
    with tempfile.TemporaryDirectory(prefix="clamp-export-check-") as tmp:
        for case in CASES:
            ok, detail = check(case, tmp)
            failed += not ok
            print(f"{case} {'ok' if ok else 'FAIL'} {detail}", flush=True)
    print(f"{failed}/{len(CASES)} failed")
    return int(failed != 0)


if __name__ == "__main__":
    if "--" in sys.argv:
        a = sys.argv[sys.argv.index("--") + 1:]
        if len(a) == 3 and a[0] == "build" and a[1] in CASES:
            build(a[1], a[2])
        else:
            sys.exit("usage inside Blender: -- build CASE OUT.blend")
    elif len(sys.argv) == 1:
        sys.exit(main())
    else:
        sys.exit(__doc__)
