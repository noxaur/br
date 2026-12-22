#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Closed-form Cycles 5.3 contracts for the public CLI. See docs/cycles-correctness.md.

  python3 tests/cycles_correctness.py build/br                    controls must hold, open findings are listed
  python3 tests/cycles_correctness.py build/br --strict           also fail while any finding is open
  python3 tests/cycles_correctness.py build/br --only ggx-peak    cases whose name contains the text
  python3 tests/cycles_correctness.py build/br --save DIR         keep every scene, command and measurement
  python3 tests/cycles_correctness.py - --emit DIR                write every scene and command, render nothing

Every case renders a small generated scene through the CLI and compares pixels with the value the pinned Cycles
kernel (02f0899d78e374b63e7181d9061e1f7ab03419cc) computes in closed form. No case reads renderer internals.

A CONTROL is a contract br meets today; it fails the run when it breaks. An OPEN case is a measured difference
from Cycles that is not yet corrected: it is reported with the measured and expected values and does not fail the
run unless --strict is given. An OPEN case that starts matching Cycles prints FIXED: move it to the controls.
Render and measurement errors always fail, including in OPEN cases.
A failing run keeps its scenes and commands under build/blackbox-failures/ with a replay line.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PIN = "02f0899d78e374b63e7181d9061e1f7ab03419cc"


def quad(mat, z, half, up=True, x=0.):
    """Two triangles of the square |x - x0|,|y| <= half at height z. Geometric normal +z when up."""
    a, b, c, d = (x - half, -half, z), (x + half, -half, z), (x + half, half, z), (x - half, half, z)
    order = ((a, b, c), (a, c, d)) if up else ((a, c, b), (a, d, c))
    return "".join("tri %s %s\n" % (mat, " ".join("%.9g" % v for p in t for v in p)) for t in order)


class Cli:
    def __init__(self, exe, root):
        self.exe, self.root, self.calls, self.log = exe and Path(exe).resolve(strict=True), Path(root), 0, []
        self.case = None

    def __call__(self, name, scene, width, height, spp, depth, seed, *flags):
        """Linear RGB rows, top row first. Raises AssertionError on a failed render."""
        self.calls += 1
        name = self.case or name
        used = sum(entry["case"] == name for entry in self.log)
        path = self.root / (name + ("-%d" % (used + 1) if used else "") + ".br")
        frame = path.with_suffix(".pfm")
        path.write_text(scene)
        self.log.append(dict(case=name, scene=path.name, command=shlex.join(
            ["build/br", *flags, path.name, frame.name, *map(str, (width, height, spp, depth, seed))])))
        if not self.exe:  # --emit: the scene and its command are the product
            return [[(0., 0., 0.)] * width for _ in range(height)]
        cmd = [str(self.exe), *flags, str(path), str(frame), *map(str, (width, height, spp, depth, seed))]
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                              timeout=300)
        if proc.returncode or not frame.is_file():
            raise AssertionError("%s: exit %d: %s" % (name, proc.returncode, proc.stderr.strip()[-200:]))
        head, shape, scale, body = frame.read_bytes().split(b"\n", 3)
        if (head, shape.split(), scale) != (b"PF", [b"%d" % width, b"%d" % height], b"-1.0"):
            raise AssertionError("%s: unexpected PFM header" % name)
        flat = struct.unpack("<%df" % (3 * width * height), body)
        if not all(map(math.isfinite, flat)):
            raise AssertionError("%s: non-finite pixel" % name)
        rows = [[flat[3 * (y * width + x):3 * (y * width + x) + 3] for x in range(width)] for y in range(height)]
        return rows[::-1]  # PFM stores the bottom row first


def centre(rows):
    """Mean of the four central pixels' first channel."""
    h, w = len(rows), len(rows[0])
    return sum(rows[y][x][0] for y in (h // 2 - 1, h // 2) for x in (w // 2 - 1, w // 2)) / 4


# ---------------------------------------------------------------- cases
# Each returns (measured, expected, tolerance, text). A case passes when |measured - expected| <= tolerance.

AXIS = "camera 0 0 6 0 0 0 0 1 0 .004\n"


def point_lambert(cli, seed):
    """kernel/light/point.h point_light_sample, scene/light.cpp PointLight: a delta point light of intensity I
    lights a Lambertian floor with L = rho I cos / (pi d^2)."""
    scene = AXIS + "world 0 0 0\nmat m .5 .5 .5\n" + quad("m", 0, 4) + "point 0 0 2 4 4 4\n"
    return centre(cli("point-lambert", scene, 4, 4, 4, 2, seed)), .5 * 4 / (math.pi * 4), 2e-3, "rho I/(pi d^2)"


def world_lambert(cli, seed):
    """kernel/integrator/shade_background.h: a convex Lambertian plane under a constant world returns rho W."""
    scene = AXIS + "world 1 1 1\nmat m .5 .5 .5\n" + quad("m", 0, 4)
    return centre(cli("world-lambert", scene, 8, 8, 256, 3, seed)), .5, .02, "rho W"


def ggx_peak(roughness):
    def case(cli, seed):
        """kernel/closure/bsdf_microfacet.h bsdf_microfacet_ggx_setup keeps alpha = roughness^2 down to the
        singular limit alpha_x alpha_y <= 2e-10 (svm/closure.h squares Principled roughness). At normal incidence
        a white metal under a point light on the view axis returns I D(n) / (4 d^2), D(n) = 1 / (pi alpha^2)."""
        scene = (AXIS + "world 0 0 0\nmat m 1 1 1 principled 1 %g\n" % roughness + quad("m", 0, 4)
                 + "point 0 0 3 1 1 1\n")
        alpha = roughness ** 2
        return (centre(cli("ggx-peak", scene, 4, 4, 4, 2, seed)), 1 / (4 * math.pi * alpha ** 2 * 9), None,
                "I/(4 pi alpha^2 d^2), alpha = %g" % alpha)
    return case


def depth_pass(fov):
    def case(cli, seed):
        """kernel/film/data_passes.h film_write_data_passes stores camera_z_depth (kernel/camera/camera.h): the
        camera-space z of the hit for perspective and orthographic cameras, not the distance along the ray.
        A plane 5 units in front of the camera reads 5 in every pixel. Report the pixel furthest from 5."""
        scene = "camera 0 0 0 0 0 -1 0 1 0 %g\nworld 0 0 0\nmat m .5 .5 .5\n" % fov + quad("m", -5, 40)
        rows = cli("depth", scene, 8, 8, 1, 1, seed, "--pass", "depth")
        return max((p[0] for row in rows for p in row), key=lambda z: abs(z - 5)), 5., 5e-3, "z = 5 in every pixel"
    return case


def normal_pass(up):
    def case(cli, seed):
        """kernel/film/data_passes.h writes surface_shader_average_normal: closure normals, which
        kernel/geom/shader_data.h has already flipped to face the viewer on a back face. A plane seen from +z
        reads normal z = +1 whichever way its triangles wind."""
        scene = "camera 0 0 5 0 0 0 0 1 0 40\nworld 0 0 0\nmat m .5 .5 .5\n" + quad("m", 0, 40, up)
        return centre([[p[2:] for p in row] for row in cli("normal", scene, 4, 4, 1, 1, seed, "--pass", "normal")]), \
            1., 1e-4, "normal z = +1 toward the viewer"
    return case


def alpha_glass(cli, seed):
    """kernel/integrator/path_state.h path_state_next clears PATH_RAY_TRANSPARENT_BACKGROUND on every reflection
    and on refraction, so with Transparent Glass off a pixel covered by glass has alpha 1."""
    box = "".join("tri g " + line + "\n" for line in (
        "-9 -9 -4 9 -9 -4 9 9 -4", "-9 -9 -4 9 9 -4 -9 9 -4", "-9 -9 -5 9 9 -5 9 -9 -5", "-9 -9 -5 -9 9 -5 9 9 -5"))
    scene = "camera 0 0 0 0 0 -1 0 1 0 20\nworld 1 1 1\nfilm_transparent\nmat g 1 1 1 glass 1.5\n" + box
    rows = cli("alpha-glass", scene, 4, 4, 64, 8, seed, "--transparent", "--pass", "alpha")
    return centre(rows), 1., .02, "alpha = 1 behind glass"


def caustics(flags):
    def case(cli, seed):
        """kernel/svm/closure.h svm_node_closure_bsdf skips the Principled metallic, specular and coat lobes and the
        Glossy and Metallic BSDFs when Reflective Caustics is off and the ray left a diffuse scatter
        (`!kernel_data.integrator.caustics_reflective && (path_flag & PATH_RAY_DIFFUSE)`). A floor that only a
        metal ceiling lights is then black. The lamp is hidden from diffuse closures, so it lights the ceiling
        and never the floor."""
        scene = ("camera 0 0 1.9 0 0 0 0 1 0 40\nworld 0 0 0\nmat floor 1 1 1\nmat metal 1 1 1 principled 1 .5\n"
                 + quad("floor", 0, 6) + quad("metal", 2, 6, False) + "point 0 0 1 10 10 10 nodiffuse\n" + flags)
        rows = cli("caustics", scene, 8, 8, 256, 4, seed)
        return sum(p[0] for row in rows for p in row) / 64, None, None, "floor mean"
    return case


def caustics_off(cli, seed):
    value = caustics("glass_caustics 0 0\n")(cli, seed)[0]
    return value, 0., 1e-4, "0 with Reflective Caustics off"


def caustics_on(cli, seed):
    """The same scene with caustics allowed: the floor is lit through the ceiling, and an absent record means
    both kinds are on, as in Cycles."""
    a, b = caustics("glass_caustics 1 1\n")(cli, seed)[0], caustics("")(cli, seed + 1)[0]
    return a / b if b > 1e-3 else 0., 1., .1, "lit floor, record 1 1 equals no record (mean %.4g)" % b


def diffuse_only_light(cli, seed):
    """kernel/integrator/shade_surface.h integrate_surface_direct_light with light/common.h
    is_light_shader_visible_to_path: a lamp without diffuse visibility adds nothing to a Lambertian closure."""
    scene = ("camera 0 0 1.9 0 0 0 0 1 0 40\nworld 0 0 0\nmat floor 1 1 1\n" + quad("floor", 0, 6)
             + "point 0 0 1 10 10 10 nodiffuse\n")
    rows = cli("nodiffuse", scene, 8, 8, 16, 4, seed)
    return max(p[0] for row in rows for p in row), 0., 1e-6, "0"


def bokeh(cli, seed):
    """kernel/sample/mapping.h regular_polygon_sample builds each sector from corners at rotation +- pi/n, so an
    n-gon aperture at rotation 0 has an edge midpoint on +x and a corner on -x for odd n. A point beyond the
    focus distance images the aperture upright (kernel/camera/camera.h camera_sample_perspective), so the blur
    of a three-blade aperture is skewed toward -x. The value is the third standardized moment along x."""
    scene = ("camera 0 0 0 0 0 -1 0 1 0 40\nlens .5 2 aperture 3 0 1\nworld 0 0 0\nmat e 0 0 0 emission 9 9 9\n"
             + quad("e", -8, .15))
    rows = cli("bokeh", scene, 48, 48, 1024, 1, seed)
    cells = [(x, row[x][0]) for row in rows for x in range(48)]
    total = sum(w for _, w in cells)
    if total <= 0:
        raise AssertionError("bokeh: the emitter is not visible")
    mean = sum(x * w for x, w in cells) / total
    var = sum((x - mean) ** 2 * w for x, w in cells) / total
    skew = sum((x - mean) ** 3 * w for x, w in cells) / total / var ** 1.5
    # A uniform triangle with a corner on the axis has |skewness| 2 sqrt(2) / 5 along that axis. The square
    # emitter adds variance and no skew: circumradius 12.36 px gives 19.1 px^2 against the emitter's 0.51.
    return skew, -2 * math.sqrt(2) / 5 * (19.1 / 19.61) ** 1.5, .15, "x skewness of the blur, corner toward -x"


def bokeh_side(cli, seed):
    """Orientation control for the bokeh case: with a pinhole, an emitter at +x lands right of the centre."""
    scene = ("camera 0 0 0 0 0 -1 0 1 0 40\nworld 0 0 0\nmat e 0 0 0 emission 900 900 900\n"
             + quad("e", -8, .15, x=1.))
    rows = cli("bokeh-side", scene, 48, 48, 64, 1, seed)
    cells = [(x, row[x][0]) for row in rows for x in range(48)]
    total = sum(w for _, w in cells)
    return (sum(x * w for x, w in cells) / total if total else -1.), 23.5 + 24 / (8 * math.tan(math.radians(20))), \
        .6, "column of an emitter at x = +1"


def area_lambert(clamp, lamp):
    def case(cli, seed):
        """scene/light.cpp AreaLight and kernel/light/area.h: a small rectangle of power P facing a Lambertian
        floor at distance d lights it with L = rho P / (pi^2 d^2). kernel/film/light_passes.h film_clamp_light
        scales every direct-light contribution so that its RGB sum is at most three times Clamp Direct
        (scene/integrator.cpp multiplies the setting by 3), whatever the light type, so a grey pixel whose
        unclamped value is 1 reads the clamp."""
        scene = (AXIS + "world 0 0 0\nmat m 1 1 1\n" + quad("m", 0, 4) + lamp + clamp)
        return centre(cli("area-lambert", scene, 4, 4, 64, 2, seed)), None, None, ""
    return case


AREA = "area 0 0 2 .05 0 0 0 .05 0 %.9g %.9g %.9g\n" % ((4 * math.pi ** 2,) * 3)
POINT = "point 0 0 2 %.9g %.9g %.9g\n" % ((4 * math.pi,) * 3)


def area_unclamped(cli, seed):
    return area_lambert("", AREA)(cli, seed)[0], 1., .02, "rho P/(pi^2 d^2)"


def area_clamped(cli, seed):
    return area_lambert("hit_clamp .2 0\n", AREA)(cli, seed)[0], .2, .01, "Clamp Direct 0.2 on an area light"


def point_clamped(cli, seed):
    return area_lambert("hit_clamp .2 0 uniform\n", POINT)(cli, seed)[0], .2, .01, "Clamp Direct 0.2 on a point light"


def portals(depth):
    def case(cli, seed):
        """kernel/integrator/path_state.h path_state_next counts a ray portal with the transparent bounces
        (`label & (LABEL_TRANSPARENT | LABEL_RAY_PORTAL)`) and returns before `bounce` increases. An emitter behind
        two portals is visible at Max Bounces 0, which is br depth 1."""
        scene = ("camera 0 0 3 0 0 0 0 1 0 2\nworld 0 0 0\nmat gate 1 1 1 portal 0 0 -3\n"
                 "mat e 0 0 0 emission .75 .75 .75\n" + quad("gate", 0, 50) + quad("gate", -4, 50)
                 + quad("e", -9, 90))
        return centre(cli("portals", scene, 4, 4, 4, depth, seed)), .75, 1e-3, "emitter behind two portals"
    return case


def inside_sphere(lamp):
    def case(cli, seed):
        """kernel/light/spot.h spot_light_sample applies the cone only outside the sphere (`if (d_sq > r_sq)
        ls->eval_fac *= spot_light_attenuation`). A floor point inside a sphere light of intensity I and radius r
        sees radiance I / (pi r^2) over its whole upper hemisphere and reads rho I / (pi r^2), for a point light
        and for a spot light whose cone excludes the point."""
        scene = ("camera .5 0 .4 .5 0 0 0 1 0 2\nworld 0 0 0\nmat m .5 .5 .5\n" + quad("m", 0, 9) + lamp)
        # Pinned Cycles at seed 21 measures 0.14711 at 256 spp, 0.01204 below the exact mean.
        return centre(cli("inside-sphere", scene, 8, 8, 256, 1, seed)), .5 / math.pi, .02, "rho I/(pi r^2)"
    return case


def tilted_normal(degrees, expected, tol, text):
    def case(cli, seed):
        """kernel/closure/bsdf_util.h maybe_ensure_valid_specular_reflection: when the shading normal would
        reflect the view below the geometric surface, glossy closures raise it toward the geometric normal until
        the reflection clears the surface by a cosine of min(0.9 cos_view, 0.01). A white metal of roughness 0.1
        seen along its geometric normal under a unit world then keeps the half of its lobe above the horizon.
        With a smaller tilt the reflection is already above the surface and the furnace returns about 1."""
        n = "%.9g 0 %.9g" % (math.sin(math.radians(degrees)), math.cos(math.radians(degrees)))
        plane = "".join(line.rstrip("\n") + " n %s %s %s\n" % (n, n, n) for line in quad("m", 0, 4).splitlines())
        scene = AXIS + "world 1 1 1\nmat m 1 1 1 principled 1 .1\n" + plane
        return centre(cli("tilted-normal", scene, 8, 8, 256, 3, seed)), expected, tol, text
    return case


def sheen(roughness, albedo):
    def case(cli, seed):
        """kernel/closure/bsdf_sheen.h bsdf_sheen_setup scales the Sheen BSDF by the directional albedo of its LTC
        fit (third plane of table_sheen_ltc in scene/shader.tables, read at cos = 1 and the node roughness).
        A white Sheen BSDF seen along its normal under a unit world reads that albedo."""
        scene = ("camera 0 0 2 0 0 0 0 1 0 2\nworld 1 1 1\nmat m 0 0 0\nnode m white color 1 1 1\n"
                 "node m one value 1\nnode m r value %g\nnode m empty closure_empty\n"
                 "node m root closure_sheen empty white one r\nbind m surface root\n" % roughness + quad("m", 0, 5))
        return centre(cli("sheen", scene, 8, 8, 512, 5, seed)), albedo, max(.01, .08 * albedo), \
            "table_sheen_ltc albedo at roughness %g" % roughness
    return case


CONTROLS = {
    "sheen-albedo-1": sheen(1., .3419),
    "sheen-albedo-0.5": sheen(.5, .0186),
    "depth-perspective": depth_pass(90),
    "normal-back": normal_pass(False),
    "point-lambert": point_lambert,
    "world-lambert": world_lambert,
    "ggx-peak-0.2": ggx_peak(.2),
    "ggx-peak-0.1": ggx_peak(.1),
    "depth-on-axis": depth_pass(.004),
    "normal-front": normal_pass(True),
    "alpha-glass": alpha_glass,
    "caustics-on": caustics_on,
    "light-nodiffuse": diffuse_only_light,
    "bokeh-side": bokeh_side,
    "area-lambert": area_unclamped,
    "clamp-area-direct": area_clamped,
    "clamp-point-direct": point_clamped,
    "portals-depth-3": portals(3),
    "glossy-normal-20deg": tilted_normal(20, 1., .06, "about 1: the reflection clears the surface"),
    "point-inside-sphere": inside_sphere("point 0 0 .5 1 1 1 radius 1 sphere\n"),
    "ggx-peak-0.05": ggx_peak(.05),
    "ggx-peak-0.03": ggx_peak(.03),
    "caustics-off-metal": caustics_off,
    "bokeh-polygon": bokeh,
    "portals-depth-1": portals(1),
    # Pinned Cycles renders 0.7261 at 4096 spp (tests/cycles_correctness_blender.py).
    "glossy-normal-55deg": tilted_normal(55, .726, .03, "Cycles 0.726: the raised normal keeps part of the lobe"),
    "spot-inside-sphere": inside_sphere("spot 0 0 .5 1 0 0 0 1 0 0 0 -1 60 0 1 1 1 radius 1 sphere\n"),
}
# name: (case, backlog id in docs/cycles-correctness.md)
OPEN = {
}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=4409)
    p.add_argument("--only", default="")
    p.add_argument("--strict", action="store_true", help="fail while any open finding still differs from Cycles")
    p.add_argument("--save", type=Path, help="keep scenes, commands and measurements in this new folder")
    p.add_argument("--emit", type=Path, help="write scenes and commands to this new folder without rendering")
    p.add_argument("--artifacts", type=Path, default=Path("build/blackbox-failures"))
    args = p.parse_args()
    cases = [(n, f, None) for n, f in CONTROLS.items()] + [(n, f, b) for n, (f, b) in OPEN.items()]
    cases = [c for c in cases if args.only in c[0]]
    if not cases:
        p.error("no case matches --only")
    if args.emit:
        args.emit.mkdir(parents=True)
        cli = Cli(None, args.emit)
        for name, case, backlog in cases:
            first, cli.case = len(cli.log), name
            try:
                case(cli, args.seed)
            except (AssertionError, ZeroDivisionError):
                pass  # measurements of the placeholder frames mean nothing
            for entry in cli.log[first:]:
                entry.update(backlog=backlog)
        (args.emit / "commands.json").write_text(json.dumps(dict(pin=PIN, seed=args.seed, commands=cli.log),
                                                            indent=1) + "\n")
        print("wrote %d scenes to %s" % (cli.calls, args.emit))
        return 0
    results, failed, still_open = [], [], []
    with tempfile.TemporaryDirectory(prefix="br-cycles-") as tmp:
        cli = Cli(args.exe, tmp)
        for name, case, backlog in cases:
            cli.case = name
            try:
                measured, expected, tol, text = case(cli, args.seed)
                if tol is None:
                    tol = .03 * abs(expected)
                ok, detail = abs(measured - expected) <= tol, ""
            except (AssertionError, subprocess.TimeoutExpired, OSError, ValueError, struct.error, ArithmeticError) as exc:
                measured = expected = tol = None
                text, detail = "", str(exc)[:160] or type(exc).__name__
                status = "FAIL"
            else:
                status = ("FIXED" if ok else "OPEN") if backlog else ("ok" if ok else "FAIL")
            if status == "FAIL":
                failed.append(name)
            elif status == "OPEN":
                still_open.append(name)
            results.append(dict(case=name, status=status, backlog=backlog, measured=measured, cycles=expected,
                                tolerance=tol, contract=text, error=detail))
            print("%-5s %-19s br %-11s cycles %-11s %s%s%s" % (
                status, name, "-" if detail else "%.6g" % measured,
                "-" if detail else "%.6g" % expected, "[%s] " % backlog if backlog else "", text,
                " | " + detail if detail else ""), flush=True)
        record = dict(pin=PIN, seed=args.seed, exe=str(args.exe), results=results, commands=cli.log)
        bad = failed or (args.strict and still_open)
        keep = args.save
        if bad and not keep:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            keep = failure_dir(args.artifacts, "cycles-correctness-%d-" % args.seed)
        if keep:
            shutil.copytree(tmp, keep, dirs_exist_ok=args.save is None)
            replay = shlex.join(["python3", "tests/cycles_correctness.py", str(args.exe), "--seed", str(args.seed)]
                                + (["--strict"] if args.strict else []) + (["--only", args.only] if args.only else []))
            (keep / "failure.json").write_text(json.dumps(dict(record, replay=replay), indent=1, allow_nan=False) + "\n")
            print("saved %s, replay: %s" % (keep, replay), file=sys.stderr)
    fixed = [r["case"] for r in results if r["status"] == "FIXED"]
    print("cycles_correctness %s: %d controls ok, %d failed, %d open, %d fixed, %d CLI calls, seed %d" % (
        args.exe, sum(r["status"] == "ok" for r in results), len(failed), len(still_open), len(fixed), cli.calls,
        args.seed))
    if fixed:
        print("FIXED cases now match Cycles; move them to CONTROLS: " + ", ".join(fixed))
    if bad:
        # A worker relays one line of a failed check: the last that names a failure. Keep it near 300 characters.
        errors = [r["case"] + "=" + r["error"] if r["error"] else
                  "%s=%.3g/%.3g" % (r["case"], r["measured"], r["cycles"])
                  for r in results if r["status"] == "FAIL" or (args.strict and r["status"] == "OPEN")]
        print("failed br/cycles: " + " ".join(errors)[:300])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
