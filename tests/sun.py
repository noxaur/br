"""Public black-box Sun feature gate.

Usage: python3 tests/sun.py RENDERER [EXPORTER] [--frozen] [--seed S] [--cases N]
                            [--legacy-baseline OLD_RENDERER]

RENDERER is build/br, build/br-cuda or build/br-metal; EXPORTER defaults to tools/export_blender.py.
Every check uses only .br input, the CLI, its exit status and linear PFM output, or the exporter's
output and warnings.

1. Frozen Cycles controls (tests/sun/metrics.json, rebuilt by tests/sun/regenerate.py): block means of
   independent Blender Cycles renders of synthetic scenes, compared per block and channel with a fixed
   allowance plus the spread between two Cycles seeds. Cases cover irradiance, doubling, a blocker, narrow
   and wide disks, a resolved penumbra, a disk dipping below the horizon, the camera-visible disk and its
   Camera visibility off, rough and mirror metal reflections, a narrow disk reflected through glass
   (with opaque, no-Sun and transmission-disabled controls) and one diffuse bounce.
2. Angular shadows: the penumbra of a half-plane plate is predicted by quadrature of a uniform disk of
   radiance E / (pi sin^2(angle/2)), the radiance Cycles gives the disk. The prediction is first checked
   against the frozen Cycles penumbra and horizon controls, then against seeded generated plates.
   A failure prints its seed; replay it with --seed S --cases 1.
3. Legacy compatibility: scenes without a Sun repeat bit for bit, a Sun with zero irradiance changes no
   bit of a scene, and the documented record suffixes parse. --legacy-baseline OLD compares scenes without
   a Sun bit for bit with a renderer built before Sun support (same backend).
4. Live exporter (needs `blender` on PATH; --frozen skips it): a Sun record's values, visibility suffixes,
   exposure, parenting, hidden and multiple Suns, and settings that change Cycles but cannot be written
   must change the record or name the Sun in a warning.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render

HERE = Path(__file__).resolve().parent / "sun"
# Defaults of the original six controls (tests/sun/scene.py); newer cases record their own.
W, H, BLOCK_W, BLOCK_H = 32, 24, 4, 4
SPP, DEPTH, SEED = 1024, 2, 29


def block_means(pixels, w=W, h=H, bw=BLOCK_W, bh=BLOCK_H):
    out = []
    for by in range(h // bh):
        for bx in range(w // bw):
            sums = [0.0, 0.0, 0.0]
            for y in range(by*bh, (by+1)*bh):
                for x in range(bx*bw, (bx+1)*bw):
                    # PFM stores the bottom row first.
                    p = pixels[(h-1-y)*w+x]
                    for c in range(3): sums[c] += p[c]
            out.append([v/(bw*bh) for v in sums])
    return out


def compare_blocks(case, actual, spec):
    failures = []
    for i, (a, b, spread) in enumerate(zip(actual, spec["blocks"], spec["spread"])):
        for c in range(3):
            # Small fixed allowance plus independent Cycles seed spread.
            limit = .01 + .02*abs(b[c]) + 3*spread
            if not math.isfinite(a[c]) or abs(a[c]-b[c]) > limit:
                failures.append(f"{case} block {i} channel {c}: {a[c]:.6g} vs Cycles "
                                f"{b[c]:.6g} (limit {limit:.3g})")
                break
    return failures


class Gate:
    def __init__(self):
        self.failures = []

    def fail(self, message):
        self.failures.append(message)


def frozen_controls(render, gate):
    metrics = json.loads((HERE / "metrics.json").read_text())
    got = {}
    for case, spec in metrics["cases"].items():
        path = HERE / f"{case}.br"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metrics["candidate_sha256"][case]:
            raise AssertionError(f"{path.name} changed; regenerate Cycles controls")
        w, h = spec.get("resolution", (W, H))
        bw, bh = spec.get("block", (BLOCK_W, BLOCK_H))
        try:
            actual = block_means(render.file(path, w, h, SPP, spec.get("depth", DEPTH), SEED), w, h, bw, bh)
        except AssertionError as e:
            gate.fail(f"{case}: {e}")
            continue
        got[case] = actual
        gate.failures.extend(compare_blocks(case, actual, spec))
    if "irradiance" in got and "double" in got:
        selected = [i for i, p in enumerate(metrics["cases"]["irradiance"]["blocks"]) if sum(p) > .1]
        a = sum(sum(got["irradiance"][i]) for i in selected)
        b = sum(sum(got["double"][i]) for i in selected)
        if a <= 0 or abs(b/a-2) > .04:
            gate.fail(f"directional energy: doubling Sun irradiance gave ratio {b/a if a else 0:.4g}")
    if "angle_narrow" in got and "angle_wide" in got:
        delta = max(abs(a[c]-b[c]) for a,b in zip(got["angle_narrow"], got["angle_wide"]) for c in range(3))
        if delta < .002:
            gate.fail(f"finite angular shadow: narrow/wide Sun differ by only {delta:.4g}")
    if "blocked" in got and "irradiance" in got:
        delta = max(abs(a[c]-b[c]) for a,b in zip(got["blocked"], got["irradiance"]) for c in range(3))
        if delta < .002:
            gate.fail(f"occlusion: blocker changes image by only {delta:.4g}")
    return metrics, got


# ---- Angular shadows: quadrature of a uniform disk over a half-plane plate --------------------------

def records(text):
    out = {}
    for line in text.splitlines():
        words = line.split()
        if words and not words[0].startswith("#"):
            out.setdefault(words[0], []).append(words[1:])
    return out


def cap_directions(axis, angle, nu=24, nv=48):
    """Midpoint quadrature of the cone of half-angle angle/2 around axis, uniform in solid angle."""
    n = math.sqrt(sum(v*v for v in axis))
    z = [v/n for v in axis]
    a = (0., 1., 0.) if abs(z[0]) > .8 else (1., 0., 0.)
    t = [z[1]*a[2]-z[2]*a[1], z[2]*a[0]-z[0]*a[2], z[0]*a[1]-z[1]*a[0]]
    tn = math.sqrt(sum(v*v for v in t))
    t = [v/tn for v in t]
    b = [z[1]*t[2]-z[2]*t[1], z[2]*t[0]-z[0]*t[2], z[0]*t[1]-z[1]*t[0]]
    c = math.cos(angle/2)
    dirs = []
    for i in range(nu):
        cz = 1 - (i+.5)/nu*(1-c)
        sz = math.sqrt(max(0., 1-cz*cz))
        for j in range(nv):
            p = 2*math.pi*(j+.5)/nv
            dirs.append([cz*z[k] + sz*(math.cos(p)*t[k] + math.sin(p)*b[k]) for k in range(3)])
    return dirs, 2*math.pi*(1-c)/len(dirs)


def plate_profile(sun, albedo, eye, half_width, plate_z, width, sub=8):
    """Linear radiance of each column of a floor z=0 seen straight down from eye, under a black plate
    covering x < 0 at height plate_z (None for no plate), lit only by the Sun. Directions below the
    floor's horizon do not light it."""
    axis, angle, irr = sun[:3], sun[3], sun[4:7]
    dirs, dw = cap_directions(axis, angle)
    radiance = 1/(math.pi*math.sin(angle/2)**2)  # per unit perpendicular irradiance
    out = []
    for px in range(width):
        total = 0.
        for k in range(sub):
            x = eye[0] + half_width*(2*(px+(k+.5)/sub)/width - 1)
            for d in dirs:
                if d[2] <= 0:
                    continue
                if plate_z is not None and -50 < x + (plate_z-0)*d[0]/d[2] < 0:
                    continue
                total += d[2]
        e = total*dw*radiance/sub
        out.append([albedo[c]/math.pi*irr[c]*e for c in range(3)])
    return out


def scene_values(text):
    r = records(text)
    cam = [float(v) for v in r["camera"][0][:10]]
    floor = next(m for m in r["mat"] if "floor" in m[0])
    sun = [float(v) for v in r["sun"][0][:7]]
    plates = [float(t[3]) for t in r.get("tri", []) if "plate" in t[0]]
    return cam, [float(v) for v in floor[1:4]], sun, (plates[0] if plates else None)


def column_means(pixels, w, h):
    return [[sum(pixels[y*w+x][c] for y in range(h))/h for c in range(3)] for x in range(w)]


def check_profile(label, actual, expected, samples):
    """Per-column agreement within MC noise of a binary visibility, plus a mean bias bound."""
    lit = max(max(p) for p in expected) or 1.
    problems, bias = [], 0.
    for x, (a, e) in enumerate(zip(actual, expected)):
        for c in range(3):
            scale = max(p[c] for p in expected) or 1.
            limit = .002*lit + .03*scale + 3*.5*scale/math.sqrt(samples)
            if not math.isfinite(a[c]) or abs(a[c]-e[c]) > limit:
                problems.append(f"{label} column {x} channel {c}: {a[c]:.5g} vs predicted {e[c]:.5g} "
                                f"(limit {limit:.3g})")
                break
        bias += sum(a) - sum(e)
    if abs(bias) > .01*lit*len(actual)*3:
        problems.append(f"{label}: mean bias {bias/len(actual)/3:.4g} over columns (lit level {lit:.4g})")
    return problems


def penumbra_oracle(metrics, gate):
    """The quadrature oracle reproduces the frozen Cycles penumbra and horizon controls."""
    spec = metrics["cases"].get("penumbra")
    if spec:
        cam, albedo, sun, plate = scene_values((HERE/"penumbra.br").read_text())
        w, h = spec["resolution"]
        half = cam[2]*math.tan(math.radians(cam[9])/2)*w/h
        predicted = plate_profile(sun, albedo, cam[:3], half, plate, w)
        problems = check_profile("penumbra oracle vs Cycles", spec["blocks"], predicted, 4*2048*8)
        if problems:
            gate.fail("penumbra quadrature disagrees with Cycles: " + problems[0])
    spec = metrics["cases"].get("horizon")
    if spec:
        _, albedo, sun, _ = scene_values((HERE/"horizon.br").read_text())
        level = plate_profile(sun, albedo, (0, 0, 1), 1, None, 1, sub=1)[0]
        for i, b in enumerate(spec["blocks"]):
            if any(abs(b[c]-level[c]) > .002 + .01*level[c] for c in range(3)):
                gate.fail(f"horizon quadrature {level} disagrees with Cycles block {i} {b}")
                break


def generated_plate(rng):
    angle = rng.uniform(.04, .9)
    sx, sy = rng.uniform(-.5, .5), rng.uniform(-.3, .3)
    plate = rng.uniform(.5, 2.)
    irr = [rng.uniform(.5, 4.) for _ in range(3)]
    albedo = [rng.uniform(.2, .9) for _ in range(3)]
    zc = 1/math.sqrt(1 + sx*sx + sy*sy)
    # Centre the view on the shadow of the disk centre and cover the penumbra with margin.
    x0 = -plate*sx
    half = .75*plate*math.tan(angle/2)/zc**2*2 + .05
    eye_z = .4*plate
    w, h = 48, 4
    vfov = 2*math.degrees(math.atan(half/eye_z*h/w))
    sun = [sx, sy, 1., angle, *irr]
    text = (f"camera {x0!r} 0 {eye_z!r} {x0!r} 0 0 0 1 0 {vfov!r}\nworld 0 0 0\n"
            f"mat floor {albedo[0]!r} {albedo[1]!r} {albedo[2]!r}\nmat plate 0 0 0\n"
            "tri floor -50 -50 0 50 -50 0 50 50 0\ntri floor -50 -50 0 50 50 0 -50 50 0\n"
            f"tri plate -50 -50 {plate!r} 0 -50 {plate!r} 0 50 {plate!r}\n"
            f"tri plate -50 -50 {plate!r} 0 50 {plate!r} -50 50 {plate!r}\n"
            "sun " + " ".join(repr(v) for v in sun) + " nocamera\n")
    return text, w, h, plate_profile(sun, albedo, (x0, 0, eye_z), half, plate, w)


def angular_shadows(render, renderer, gate, seed, cases):
    spp = 256
    for k in range(cases):
        case_seed = seed + k
        text, w, h, predicted = generated_plate(random.Random(case_seed))
        try:
            actual = column_means(render(text, w, h, spp, 1, 7), w, h)
        except AssertionError as e:
            gate.fail(f"generated plate seed {case_seed}: {e}")
            continue
        problems = check_profile(f"generated plate seed {case_seed}", actual, predicted, spp*h)
        if problems:
            gate.fail(problems[0] + f"; replay: python3 tests/sun.py {renderer} --frozen "
                      f"--seed {case_seed} --cases 1")


# ---- Legacy compatibility --------------------------------------------------------------------------

POINT_SCENE = (HERE / "no_sun.br").read_text() + "point 0.5 -0.5 3 6 5 4\n"
# Scenes without a Sun for --legacy-baseline. no_sun alone has no light and renders black, so the lit
# scenes carry the comparison: a point-lit floor, the Principled blocker with shadows and bounces, and
# the repository's example room.
LEGACY_SCENES = {
    "no_sun": (HERE / "no_sun.br").read_text(),
    "mirror": (HERE / "mirror_no_sun.br").read_text().replace("world 0 0 0", "world 1 .8 .6"),
    "point": POINT_SCENE,
    "blocker": "".join(line for line in (HERE / "blocked.br").read_text().splitlines(True)
                       if not line.startswith("sun ")) + "point -1.5 -1 2.5 8 7 6\n",
}
if (HERE.parents[1] / "scenes" / "room.br").is_file():
    LEGACY_SCENES["room"] = (HERE.parents[1] / "scenes" / "room.br").read_text()


def frame_bytes(render, text, *args):
    scene = render.root / "legacy.br"
    scene.write_text(text)
    frame, proc = render._run(scene, *args)
    if proc.returncode or not frame.is_file():
        raise AssertionError(f"exit {proc.returncode}: {proc.stderr.strip()[-240:]}")
    return frame.read_bytes()


def legacy(render, renderer, gate, got, baseline):
    # A repeat render of the no-Sun scene gives identical block means.
    if "no_sun" in got:
        with Render(renderer) as repeat:
            again = block_means(repeat.file(HERE / "no_sun.br", W, H, SPP, DEPTH, SEED))
        if got["no_sun"] != again:
            gate.fail("no-Sun compatibility changed across identical renders")
    args = (W, H, 64, 3, SEED)
    try:
        plain = frame_bytes(render, POINT_SCENE, *args)
        for suffix in ("", " nocamera", " novolume", " nocamera novolume"):
            dark = frame_bytes(render, POINT_SCENE + "sun 0.3 0.2 0.9 0.2 0 0 0" + suffix + "\n", *args)
            if dark != plain:
                gate.fail(f"a zero-irradiance Sun{suffix} changed a point-lit frame")
        mirror = LEGACY_SCENES["mirror"]
        if frame_bytes(render, mirror, *args) != frame_bytes(render, mirror + "sun -1 0 1 .02 0 0 0\n", *args):
            gate.fail("a zero-irradiance Sun changed a world-lit mirror through glass")
    except AssertionError as e:
        gate.fail(f"legacy record forms: {e}")
    if baseline:
        with Render(baseline) as old:
            for name, text in LEGACY_SCENES.items():
                try:
                    new, ref = frame_bytes(render, text, *args), frame_bytes(old, text, *args)
                except AssertionError as e:
                    gate.fail(f"legacy {name} scene: {e}")
                    continue
                if new != ref:
                    gate.fail(f"legacy {name} scene is no longer bit-identical to {baseline}")


# ---- Live exporter ---------------------------------------------------------------------------------

def run_exporter(base, blend, exporter, out):
    proc = subprocess.run([*base, str(blend), "--python", str(exporter), "--", str(out)],
                          capture_output=True, text=True, timeout=180)
    log = proc.stderr + proc.stdout
    return proc, log, [line for line in log.splitlines() if "export_blender: warning" in line]


def sun_lines(path):
    return [line for line in path.read_text().splitlines() if line.startswith("sun ")]


def live_exporter_check(exporter):
    failures = []
    with tempfile.TemporaryDirectory(prefix="br-sun-export-") as tmp:
        blend, exported = Path(tmp)/"sun.blend", Path(tmp)/"sun.br"
        base = ["blender", "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1"]
        proc = subprocess.run([*base, "--python", str(HERE / "export_scene.py"), "--", str(blend)],
                              capture_output=True, text=True, timeout=180)
        if proc.returncode:
            return ["live exporter setup: " + (proc.stderr+proc.stdout)[-800:]]
        proc, log, warnings = run_exporter(base, blend, exporter, exported)
        if proc.returncode or not exported.exists():
            return ["live exporter: " + log[-1000:]]
        if warnings:
            failures.append("live exporter warning: " + "; ".join(warnings))
        suns = sun_lines(exported)
        if len(suns) != 1:
            failures.append(f"live exporter wrote {len(suns)} Sun records, expected one")
        else:
            words = suns[0].split()
            expected_dir = [-.38, -.24, .894]
            norm = math.sqrt(sum(v*v for v in expected_dir))
            expected = [*(v/norm for v in expected_dir), .08, 3.0, 1.86, .93]
            try:
                actual = list(map(float, words[1:8]))
            except ValueError:
                actual = []
            if len(actual) != 7 or any(abs(a-b) > 1e-4 for a,b in zip(actual, expected)):
                failures.append(f"live exporter Sun values are wrong: {suns[0]}")
            if words[8:] != ["nocamera"]:
                failures.append(f"live exporter visibility suffix is wrong: {words[8:]}")
    return failures


def exporter_variants(exporter, gate):
    base = ["blender", "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1"]
    with tempfile.TemporaryDirectory(prefix="br-sun-variants-") as tmp:
        tmp = Path(tmp)
        proc = subprocess.run([*base, "--python", str(HERE / "export_variants.py"), "--", str(tmp)],
                              capture_output=True, text=True, timeout=300)
        if proc.returncode:
            gate.fail("exporter variant setup: " + (proc.stderr+proc.stdout)[-800:])
            return
        expected = json.loads((tmp / "expected.json").read_text())
        base_record = None
        for variant, spec in expected.items():
            out = tmp / f"{variant}.br"
            proc, log, warnings = run_exporter(base, tmp / f"{variant}.blend", exporter, out)
            if proc.returncode or not out.exists():
                gate.fail(f"exporter variant {variant}: " + log[-600:])
                continue
            suns = sun_lines(out)
            if variant == "base":
                base_record = suns[0] if suns else None
            if spec["silent"]:
                # Cycles renders this differently from base. The exporter must write one changed Sun
                # record or name the Sun in a warning; a missing record or a silent copy fails.
                name = spec["suns"][0]["name"]
                named = [w for w in warnings if name in w]
                if len(suns) != 1:
                    gate.fail(f"exporter variant {variant}: {len(suns)} Sun records, expected one")
                elif suns[0] == base_record and not named:
                    gate.fail(f"exporter variant {variant}: record unchanged from base and no warning "
                              f"names {name}; Cycles renders this setting differently")
                continue
            problems = [f"warning: {w}" for w in warnings]
            if len(suns) != len(spec["suns"]):
                problems.append(f"{len(suns)} Sun records, expected {len(spec['suns'])}")
            for want in spec["suns"] if len(suns) == len(spec["suns"]) else []:
                ref = [*want["direction"], want["angle"], *want["irradiance"]]

                def distance(line):
                    try:
                        return sum((float(a)-b)**2 for a, b in zip(line.split()[1:4], ref))
                    except ValueError:
                        return math.inf
                line = min(suns, key=distance)
                words = line.split()
                try:
                    values = list(map(float, words[1:8]))
                except ValueError:
                    values = []
                if len(values) != 7 or any(abs(a-b) > 1e-4*max(1, abs(b)) for a, b in zip(values, ref)):
                    problems.append(f"values {line!r}, expected {['%.6g' % v for v in ref]}")
                flags = set(words[8:])
                if ("nocamera" in flags) == want["camera"] or ("novolume" in flags) == want["volume"]:
                    problems.append(f"flags {sorted(flags)} for camera={want['camera']} volume={want['volume']}")
            for p in problems:
                gate.fail(f"exporter variant {variant}: {p}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("renderer")
    ap.add_argument("exporter", nargs="?", default=str(HERE.parents[1] / "tools" / "export_blender.py"))
    ap.add_argument("--frozen", action="store_true",
                    help="skip the live Blender exporter checks (for hosts without Blender)")
    # Every check is strict; --strict is accepted for older invocations and changes nothing.
    ap.add_argument("--strict", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=61217, help="first generated plate seed")
    ap.add_argument("--cases", type=int, default=4, help="number of generated plates")
    ap.add_argument("--legacy-baseline", metavar="OLD_RENDERER",
                    help="renderer built before Sun support, same backend, for bit-identity checks")
    args = ap.parse_args(argv)
    gate = Gate()
    with Render(args.renderer) as render:
        metrics, got = frozen_controls(render, gate)
        penumbra_oracle(metrics, gate)
        angular_shadows(render, args.renderer, gate, args.seed, args.cases)
        legacy(render, args.renderer, gate, got, args.legacy_baseline)
    if not args.frozen:
        if not shutil.which("blender"):
            gate.fail("blender is not on PATH; pass --frozen to skip the live exporter checks")
        else:
            gate.failures.extend(live_exporter_check(Path(args.exporter)))
            exporter_variants(Path(args.exporter), gate)
    for failure in gate.failures:
        print(failure)
    return 1 if gate.failures else 0


if __name__ == "__main__":
    sys.exit(main())
