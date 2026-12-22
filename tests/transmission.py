"""Seeded glass and Principled transmission checks on the public renderer CLI."""
import argparse
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import sys
import tempfile

from environment import means, read, run
from water_paths import box, plane


def main(check, description, live=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--keep", type=Path)
    parser.add_argument("--seed", type=int, default=361)
    if live:
        parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = (args.keep or Path(tmp)).resolve()
        root.mkdir(exist_ok=True, parents=True)
        try:
            check(args, root)
        except Exception as error:
            saved = root
            if not args.keep:
                failures = Path("build/blackbox-failures")
                failures.mkdir(parents=True, exist_ok=True)
                from saved_artifacts import failure_dir
                saved = failure_dir(failures, f"transmission-{args.seed}-")
                shutil.copytree(root, saved, dirs_exist_ok=True)
            replay = shlex.join([sys.executable, *sys.argv, "--keep", str(saved / "replay")])
            (saved / "failure.txt").write_text(f"{error}\n{replay}\n")
            raise SystemExit(f"{error}\nSaved scenes in {saved}\nReplay: {replay}") from error


def check(args, root):
    rng = random.Random(args.seed)
    slab = "\n".join(box("m", (-20, -20, -1), (20, 20, 0))) + "\n"
    count = 0

    def render(name, text, depth=2, reject=False, samples=4096, seed=args.seed):
        nonlocal count
        scene = root / f"{name}.br"
        output = scene.with_suffix(".pfm")
        output.unlink(missing_ok=True)
        scene.write_text(text)
        count += 1
        run(args.exe, scene, output, 8, 8, samples, depth, seed, reject=reject)
        if reject:
            if output.exists():
                raise AssertionError(f"{scene}: malformed input left a frame")
            return
        frame = read(output, 8)
        if min(frame) < 0:
            raise AssertionError(f"{scene}: negative radiance")
        return means(frame)

    def compare(name, text, target, tolerance=.006, depth=2, samples=4096):
        actual = render(name, text, depth, samples=samples)
        if max(abs(a-b) for a, b in zip(actual, target)) > tolerance:
            raise AssertionError(f"{name}: got {actual}, expected {target} within {tolerance}")

    for i, angle in enumerate((0, rng.uniform(33, 49), rng.uniform(60, 72))):
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        camera = f"camera {3*s} 0 {3*c} 0 0 0 0 1 0 .05\n"
        ior = rng.uniform(1.3, 1.9)
        tint = (.125, rng.uniform(.35, .65), .875)
        mat = f"mat m {' '.join(map(str, tint))} glass {ior} principled"
        ct = math.sqrt(1-(s/ior)**2)
        rs = (c-ior*ct)/(c+ior*ct)
        rp = (ior*c-ct)/(ior*c+ct)
        f = (rs*rs + rp*rp)/2
        weight = rng.uniform(.4, .8)
        partial = camera + f"{mat} transmission {weight}\n" + slab
        # Only first-surface reflection and diffuse escape at depth one.
        compare(f"glossy-{i}", partial + "world 1 1 1 nodiffuse notransmission\n", [f]*3, depth=1)
        diffuse = [(1-f)*(1-weight)*v for v in tint]
        compare(f"diffuse-{i}", partial + "world 1 1 1 noglossy notransmission\n", diffuse, depth=1)
        compare(f"direct-{i}", partial + "point 0 0 2 4 4 4\n",
                [x/math.pi for x in diffuse], depth=1)
        # Exactly two crossings. Each multiplies by sqrt(base) and W(1-F).
        through = [((1-f)*weight)**2*v for v in tint]
        compare(f"through-{i}", partial + "world 1 1 1 nodiffuse noglossy\n", through)
        # Zero permits a terminal ray to see the world, but that ray
        # cannot scatter at another surface. Only the front face escapes.
        compare(f"terminal-{i}", partial + "surface_bounces 0 0 0\nworld 1 1 1\n",
                [f+x for x in diffuse], depth=6)
        compare(f"cross-{i}", partial + "surface_bounces 0 0 1\nworld 1 1 1 nodiffuse noglossy\n",
                through, depth=6)
        # Look at the same interface from inside. A point source half a
        # unit below the face supplies unit irradiance. Even above the
        # critical angle only the glass fraction is totally reflected.
        # The opaque fraction retains its air-to-dielectric Fresnel term.
        inside = (f"camera {.5*s/c} 0 -.5 0 0 0 0 1 0 .05\n"
                  f"{mat} transmission {weight}\n" + slab)
        compare(f"inside-direct-{i}", inside + "point 0 0 -.5 .25 .25 .25\n",
                [x/math.pi for x in diffuse], depth=1)
        # At one bounce, only refraction escapes a closed box. Check
        # Snell's critical angle independently of the opaque component.
        # Keep the middle view safely below critical for the full IOR
        # range, so the camera footprint never straddles the transition.
        exit_angle = math.radians(25 if i == 1 else angle)
        ci, si = math.cos(exit_angle), math.sin(exit_angle)
        exit_view = (f"camera {.5*si/ci} 0 -.5 0 0 0 0 1 0 .05\n"
                     f"{mat} transmission {weight}\n" + slab)
        escape = 0.
        if ior*si < 1:
            out = math.sqrt(1-(ior*si)**2)
            rs = (ior*ci-out)/(ior*ci+out)
            rp = (ci-ior*out)/(ci+ior*out)
            escape = weight * (1-(rs*rs+rp*rp)/2)
        # Six worst-case Bernoulli standard errors for 64 x 4096 rays.
        compare(f"inside-escape-{i}", exit_view + "world 1 1 1\n",
                [escape*math.sqrt(v) for v in tint], depth=1)
        if i:
            # Snell's law predicts the position on a narrow emitting stripe
            # 0.5 units below the slab. An unrefracted ray misses it.
            x = -s/(ior*ct) - .5*s/c
            for label, center, expected in (("hit", x, through), ("miss", -1.5*s/c, [0]*3)):
                lamp = "mat lamp 0 0 0 emission 1 1 1\n" + "\n".join(
                    plane("lamp", -1.5, center-.06, center+.06)) + "\n"
                compare(f"stripe-{label}-{i}", partial + lamp, expected)

    world = "world 1 1 1\n"
    clear = camera + mat + "\n" + slab + world
    compare("one", camera + mat + " transmission 1\n" + slab + world, render("legacy", clear))
    compare("zero", camera + mat + " transmission 0\n" + slab + world,
            [f+(1-f)*v for v in tint])
    for i, suffix in enumerate(("", "-.1", "1.1", "nan", "inf", "bad", ".2 transmission .7", ".3 extra")):
        render(f"invalid-{i}", camera + f"{mat} transmission {suffix}\n" + slab, reject=True)
    for i, bare in enumerate(("glass 1.5", "principled 0 0", "")):
        render(f"misplaced-{i}", camera + f"mat m 1 1 1 {bare} transmission .5\n" + slab, reject=True)

    # Inside a pair of parallel planes, a point light illuminates both
    # surfaces. With a mirror floor the second hit is the first diffuse
    # surface, so D=0 must still allow the ceiling to receive direct light.
    # The mirror has roughness 0.1: a singular mirror (roughness 0, as in Cycles) never reflects a
    # point light, so the third bounce would add nothing.
    for kind, material in (("diffuse", ""), ("mirror", " principled 1 .1 multiscatter")):
        cavity = ("camera 0 0 .5 0 0 0 0 1 0 .05\npoint .35 0 .5 1 1 1\n"
                  f"mat floor .8 .8 .8{material}\nmat ceiling .8 .8 .8\n"
                  + "\n".join(plane("floor", 0) + plane("ceiling", 1)) + "\n")
        first, second, third = (render(f"{kind}-depth-{d}", cavity, d) for d in (1, 2, 3))
        if min(second[0]-first[0], third[0]-second[0]) < .03:
            raise AssertionError(f"{kind}: missing indirect light {first}, {second}, {third}")
        for label, caps, target in (
                ("first", "0 8 8" if kind == "diffuse" else "8 0 8", first),
                ("second", "1 8 8" if kind == "diffuse" else "0 1 8", second)):
            compare(f"{kind}-{label}", cavity + f"surface_bounces {caps}\n", target, depth=6)
        compare(f"{kind}-cli-depth", cavity + "surface_bounces 1024 1024 1024\n", first, depth=1)
    for i, caps in enumerate(("", "0 1", "0 1 2 3", "-1 2 3", "1 1025 3", "1 2 1.5",
                              "nan 2 3", "1 2 3\nsurface_bounces 1 2 3")):
        render(f"bad-limit-{i}", clear + f"surface_bounces {caps}\n", reject=True)

    solid = "\n".join(box("m", (-10, -10, -1), (10, 10, 0))) + "\n"
    # GGX Glass BSDF. The point lies on the surface normal, where the
    # single-scatter microfacet BRDF is F(0)/(4 pi roughness^4).
    # Use unit irradiance and a narrow camera to test the peak and tint
    # independently of the Cycles fixtures, for seeded indices and widths.
    normal = "camera 0 0 3 0 0 0 0 1 0 .01\n"
    for i in range(3):
        roughness = rng.uniform(.32, .72)
        ior = rng.uniform(1.3, 1.8)
        tint = [rng.uniform(.1, .95) for _ in range(3)]
        glass = f"mat m {' '.join(map(str, tint))} glass {ior}"
        material = glass + f" roughness {roughness}\n"
        point = normal + material + solid + "point 0 0 2 4 4 4\n"
        peak = ((ior-1)/(ior+1))**2 / (4*math.pi*roughness**4)
        compare(f"ggx-peak-{i}", point, [peak*v for v in tint], .0001, depth=1)
        # Exactly one reflection vs two transmissions. Changing only the
        # glass tint multiplies radiance per interface, including at grazing.
        theta = math.radians((0, 45, 75)[i])
        view = f"camera {3*math.sin(theta)} 0 {3*math.cos(theta)} 0 0 0 0 1 0 .05\n"
        white = view + f"mat m 1 1 1 glass {ior} roughness {roughness}\n" + solid
        for depth, flags in ((1, "notransmission"), (2, "noglossy")):
            sky = f"world 1 1 1 {flags}\n"
            label = f"ggx-tint-{i}-{depth}"
            energy = render(label + "-white", white + sky, depth)
            if not 0 < min(energy) <= max(energy) <= 1:
                raise AssertionError(f"{label}: expected nonzero, bounded energy, got {energy}")
            compare(label, view + material + solid + sky, [x*v**depth for x, v in zip(energy, tint)],
                    .002, depth)
        # Escape via either lobe in a uniform white world at greater depth.
        # Single-scatter GGX loses energy to unresolved microfacet bounces.
        total = render(f"ggx-furnace-{i}", white + world, depth=9)
        if not 0 < min(total) <= max(total) <= 1:
            raise AssertionError(f"ggx-furnace-{i}: expected nonzero, bounded energy, got {total}")
        base = view + glass
        reference = render(f"ggx-legacy-{i}", base + "\n" + solid + world)
        compare(f"ggx-zero-{i}", base + " roughness 0\n" + solid + world, reference, 0)
        compare(f"multi-zero-{i}", base + " roughness 0 multiscatter\n" + solid + world, reference, 0)
        compare(f"ggx-smooth-{i}", base + " roughness .0001\n" + solid + world, reference, .004)

    # Frozen Blender 5.3 means from the paired finite lamps and the
    # high-angle slab in transmission_blender.py, seed 361.
    panel = "camera 0 0 3 0 0 0 0 1 0 10.2855295\nmat m .125 .5 .875 glass 1.5 roughness .375\n" + solid
    compare("ggx-reflect-blur", panel + "area 0 0 4 .5 0 0 0 .5 0 7.853982 7.853982 7.853982\n",
            (.002161, .008643, .015126), .001, depth=2, samples=16384)
    compare("ggx-refract-blur", panel + "area 0 0 -2 .5 0 0 0 -.5 0 .785398 .785398 .785398\n",
            (.004344, .069504, .212857), .002, depth=3, samples=16384)
    oblique = "camera 2.91088724 0 .725765705 0 0 0 0 1 0 1.03129616\n"
    grazing = oblique + "mat m .125 .5 .875 glass 1.33 roughness .625\n" + solid + world
    compare("ggx-grazing", grazing, (.011905, .111223, .365127), .002, depth=9, samples=16384)
    # Cycles 5.3 treats almost index-matched glass as a singular interface.
    # Same grazing slab with white glass and roughness 1, 12x12, 2048 spp,
    # seed 361. Probe both sides of the transition above and below unity.
    for ior, expected in ((1.000099, .999781), (1.0001, .385533), (.99995, .999895), (.99988, .385466)):
        matched = oblique + f"mat m 1 1 1 glass {ior} roughness 1\n" + solid + world
        compare(f"ggx-matched-{ior}", matched, [expected]*3, .002, depth=9, samples=16384)
    compare("ggx-maximum", normal + "mat m 1 1 1 glass 1.5 roughness 1\n" + solid + "point 0 0 2 4 4 4\n",
            [.04/(4*math.pi)]*3, .0001, depth=1)
    for i, value in enumerate(("", "-.1", "1.1", "inf", "nan", "bad", ".4 roughness .5",
                               ".4 principled", ".4 transmission .5")):
        render(f"ggx-bad-{i}", normal + f"mat m 1 1 1 glass 1.5 roughness {value}\n" + solid, reject=True)

    # Cycles 5.3, transmission_blender.py, seed 361. A white furnace
    # measures total energy. In the tinted slab, independently mask the
    # world seen by reflection and by rays crossing both interfaces.
    def multi_view(angle, ior, roughness, inside=False, white=False, mesh=solid):
        theta = math.radians(angle)
        radius = -.75 if inside else 3
        color = "1 1 1" if white else ".125 .5 .875"
        return (f"camera {radius*math.sin(theta)} 0 {radius*math.cos(theta)} 0 0 0 0 1 0 1.03129616\n"
                f"mat m {color} glass {ior} roughness {roughness} multiscatter\n" + mesh)

    furnace = multi_view(68, 1.47, 1, white=True) + world
    compare("single-white", furnace.replace(" multiscatter", ""), [.300826]*3, .002, 7, 65536)
    compare("multi-white", furnace, [.998957]*3, .002, 7, 65536)
    # The near-unity singular limit retains Cycles' energy correction.
    for ior, expected in ((1.000099, 1.152220), (1.0001, .544722)):
        compare(f"multi-matched-{ior}", multi_view(68, ior, 1, white=True) + world,
                [expected]*3, .002, 7, 65536)
    slab_view = multi_view(57, 1.62, .83)
    for label, flag, expected in (
            ("glossy", " notransmission", (.005330, .022730, .042515)),
            ("transmit", " noglossy", (.004338, .098623, .463251)),
            ("slab", "", (.009668, .121353, .505766))):
        compare(f"multi-{label}", slab_view + f"world 1 1 1{flag}\n", expected, .002, 3, 65536)
    compare("multi-tint", multi_view(0, 1.32, .71) + world, (.013982, .220657, .737170), .002, 9, 65536)
    compare("multi-inside", multi_view(52, 1.5, .59, inside=True) + world,
            (.034401, .185970, .440592), .002, 2, 65536)
    compare("multi-low-index", multi_view(28, .8, .47) + world,
            (.017577, .247449, .761321), .002, 7, 65536)
    # The same point above the slab is reflected to the outside camera
    # and refracted to the inside camera. Isolate direct evaluation.
    lamp = "point 0 0 2 4 4 4\n"
    offset = "\n".join(box("m", (-8, -10, -1), (12, 10, 0))) + "\n"
    compare("multi-point", multi_view(0, 1.75, .74, mesh=offset) + lamp, (.002482, .010127, .018101), .0001, 2)
    compare("multi-exit-point", multi_view(0, 1.75, .93, inside=True, mesh=offset) + lamp,
            (.095100, .503733, 1.246329), .0001, 2)
    # Isolate primary visibility on a tilted, off-center edge. Every
    # sample must hit the unit emitter, including those on its diagonal.
    panel = ("camera 0 0 .75 0 0 0 0 1 0 1.03129616\n"
             "mat m 0 0 0 emission 1 1 1\n"
             "tri m -108.074767 -27.83368245 -.139 108.077233 -27.83368245 .141 108.077233 27.83431755 .139\n"
             "tri m 108.077233 27.83431755 .139 -108.074767 27.83431755 -.141 -108.074767 -27.83368245 -.139\n")
    render("edge-panel", panel, depth=1, samples=16384, seed=42709)
    if any(v != 1 for v in read(root / "edge-panel.pfm", 8)):
        raise AssertionError("edge-panel: expected a uniform white frame (seed 42709)")

    # Same front plane under the entire camera footprint. A lost sample
    # on the diagonal can be invisible in a frame mean. Compare every pixel.
    for label, roughness, inside in (("multi-point", .74, False), ("multi-exit-point", .93, True)):
        control = read(root / f"{label}.pfm", 8)
        for split, top in (
                ("center", ["tri m 10 10 0 -10 10 0 -10 -10 0", "tri m 10 10 0 -10 -10 0 10 -10 0"]),
                ("flip", ["tri m -10 10 0 -10 -10 0 10 -10 0", "tri m -10 10 0 10 -10 0 10 10 0"])):
            mesh = box("m", (-10, -10, -1), (10, 10, 0))
            mesh[2:4] = top
            name = f"{label}-{split}"
            render(name, multi_view(0, 1.75, roughness, inside, mesh="\n".join(mesh) + "\n") + lamp)
            peak = max(abs(v-u) for v, u in zip(read(root / f"{name}.pfm", 8), control))
            if peak > 1e-6:
                raise AssertionError(f"{name}: peak pixel change vs offset slab {peak}")
    for i, suffix in enumerate(("multiscatter", "multiscatter roughness .5", "roughness multiscatter",
                                "roughness .5 multiscatter multiscatter", "roughness .5 multiscatter extra",
                                "roughness .5 multiscatter principled", "roughness .5 multiscatter transmission .5")):
        render(f"multi-bad-{i}", normal + f"mat m 1 1 1 glass 1.5 {suffix}\n" + solid, reject=True)

    # Frozen Blender 5.3 linear means from transmission_blender.py, seed 361.
    # At the same fractional setting one slab gains a bright indirect point
    # contribution while the other stays close to its direct-only control.
    # Use the live camera footprint and box extents here, including on CUDA.
    for angle, ior, weight, weak, strong in (
            (55, 1.5, .625, (.014018, .057837, .104298), (.014013, .057759, .104064)),
            (25, 1.4, .4375, (.021744, .087023, .152368), (.021879, .089170, .158943))):
        theta = math.radians(angle)
        point = (f"camera {3*math.sin(theta)} 0 {3*math.cos(theta)} 0 0 0 0 1 0 1.03129616\n"
                 f"mat m .125 .5 .875 glass {ior} principled transmission {weight}\n"
                 + solid + "point 0 0 2 4 4 4\n")
        sharp = render(f"filter-{angle}-legacy", point, 3)
        compare(f"filter-{angle}-off", point + "filter_glossy 0\n", sharp, 0, 3)
        compare(f"filter-{angle}-short", point + "filter_glossy 1\n", sharp, .001, 2)
        compare(f"filter-{angle}-weak", point + "filter_glossy .125\n", weak,
                .0001 if angle == 25 else .001, 3)
        compare(f"filter-{angle}-default", point + "filter_glossy 1\n", strong, .001, 3)

    # Frozen Cycles means from the lamp scenes in transmission_blender.py.
    # The diffuse floor sits inside the glass. A finite lamp can be sampled
    # directly or hit on escape, but must contribute only once in total.
    def enclosure(material):
        return ("camera 0 0 .25 0 0 0 0 1 0 1.03129616\nmat floor 1 1 1\n"
                f"mat m .125 .5 .875 glass 1.5{material}\n"
                "tri floor -10 -10 0 10 -10 0 10 10 0\n"
                "tri floor -10 -10 0 10 10 0 -10 10 0\n"
                + "\n".join(box("m", (-10, -10, -1), (10, 10, 1))) + "\n")

    full = enclosure(" principled")
    lit = full + "filter_glossy 1\n"
    area = "area .45 0 2 1.5 0 0 0 1.5 0 3.14159265 3.14159265 3.14159265"
    point = "point .45 0 2 1 1 1"
    spot = "spot .45 0 2 1 0 0 0 1 0 0 0 -1 114.591559 .15 1 1 1"
    reflection = "area .45 0 .35 1.5 0 0 0 -1.5 0 12.566371 12.566371 12.566371"
    for label, source, target in (
            ("square", area, (.012207, .024415, .032298)),
            ("disk", area.replace("area", "ellipse"), (.012672, .025344, .033526)),
            ("sphere", point + " radius .5", (.012747, .025494, .033726)),
            ("delta", point, (.015332, .030665, .040566)),
            ("spot", spot, (.014987, .029975, .039653)),
            ("sun", "sun 0 0 1 .75 .25 .25 .25 nocamera", (.012336, .024672, .032637)),
            ("reflect", reflection, (.011559,)*3),
            ("no-glossy", reflection + " noglossy", (.011527,)*3),
            ("no-transmission", area + " notransmission", (.004312, .008623, .011408))):
        compare(f"lamp-{label}", lit + source + "\n", target, .001, samples=16384)
    for label, source in (("area", reflection), ("spot", spot)):
        compare(f"lamp-{label}-hidden", lit + source + " noglossy notransmission\n", (0,)*3, 0)
    # The finite Sun above is bright without a blocker. Both blockers
    # cover every path to it. Seed 42709 exposed a Metal shared-edge leak.
    for label, blocker in (
            ("single", "tri floor -100 -100 1.5 100 -100 1.5 0 100 1.5\n"),
            ("split", "tri floor -100 -100 1.5 100 -100 1.5 100 100 1.5\n"
                      "tri floor -100 -100 1.5 100 100 1.5 -100 100 1.5\n")):
        blocked = lit + "sun 0 0 1 .75 .25 .25 .25 nocamera\n" + blocker
        if any(render(f"lamp-sun-{label}", blocked, samples=16384, seed=42709)):
            raise AssertionError(f"lamp-sun-{label}: light leaked through blocker (seed 42709)")
    partial = enclosure(" principled transmission .625") + "filter_glossy 1\n"
    compare("lamp-partial", partial + area + "\n", (.007630, .015260, .020187), .001, samples=16384)
    # Hiding both glass lobes still permits diffuse reflection.
    compare("lamp-partial-hidden", partial + reflection + " noglossy notransmission\n",
            (.018949, .074851, .130754), .001, samples=32768)
    compare("lamp-glass", enclosure("") + "filter_glossy 1\n" + area + "\n",
            (.004317, .017269, .030220), .001, samples=16384)
    legacy = render("lamp-legacy", full + area + "\n")
    compare("lamp-off", full + "filter_glossy 0\n" + area + "\n", legacy, 0)
    compare("lamp-sharp", full + area + "\n", (.013136, .026272, .034755), .001)

    # Cycles suppresses the selected glass lobes after diffuse scattering.
    # Partial transmission retains diffuse reflection with both lobes off.
    for label, source, flags, target in (
            ("no-refract", point, "1 0", (0,)*3),
            ("no-reflect", reflection, "0 1", (0,)*3),
            ("only-refract", point, "0 1", (.015332, .030665, .040566)),
            ("only-reflect", reflection, "1 0", (.011559,)*3)):
        compare(f"lamp-{label}", lit + f"glass_caustics {flags}\n{source}\n",
                target, 0 if not any(target) else .001, samples=16384)
    compare("lamp-partial-off", partial + "glass_caustics 0 0\n" + reflection + "\n",
            (.019609, .078435, .137261), .001, samples=32768)
    compare("lamp-sharp-off", full + "glass_caustics 0 0\n" + reflection + "\n", (0,)*3, 0)
    # Cycles 5.3, seed 41129. Only reflection at the far face can see
    # this lamp inside the slab. The near face already refracted the
    # diffuse ray, so the reflective caustics switch no longer applies.
    far_face = ("camera 0 0 .25 0 0 0 0 1 0 1.1458774\nfilter_glossy 0\n"
                "glass_caustics 0 1\nmat floor 1 1 1\nmat slab .4 .65 .9 glass 1.37 principled\n"
                "point -.7 .1 2.2 .716197244 .716197244 .716197244 radius .55 notransmission\n"
                + "\n".join(plane("floor", 0) + box("slab", (-20, -20, 1), (20, 20, 3))) + "\n")
    compare("lamp-far-face", far_face, (.000259, .000330, .000388), .0001, depth=3, samples=65536)
    # A rough glossy first hit can also trigger filtering, but its paths
    # remain visible when both caustics switches are off.
    metal = lit.replace("mat floor 1 1 1", "mat floor 1 1 1 principled 1 .75 multiscatter")
    enabled = render("lamp-metal", metal + point + "\n")
    if min(enabled) <= 0:
        raise AssertionError(f"lamp-metal: expected a visible lamp, got {enabled}")
    compare("lamp-metal-off", metal + "glass_caustics 0 0\n" + point + "\n", enabled, 0)
    for i, flags in enumerate(("", "1", "0 2", "-1 1", "1 .5", "off on", "1 1 1", "1 0\nglass_caustics 0 1")):
        render(f"bad-caustics-{i}", lit + "glass_caustics " + flags + "\n", reject=True)

    theta = math.radians(15)
    deep = (f"camera {3*math.sin(theta)} 0 {3*math.cos(theta)} 0 0 0 0 1 0 1.03129616\n"
            "mat m .125 .5 .875 glass 1.25 principled transmission .3125\n"
            + solid + world + "surface_bounces 4 4 12\n")
    compare("filter-slab", deep + "filter_glossy 10\n", (.109953, .415427, .760854), .002, 9,
            samples=16384)

    # Isolate the glossy reflection after one diffuse bounce. Blender 5.3,
    # 16384 samples, seed 372, 5 m square planes facing one another.
    room = ("camera 0 0 .25 0 0 0 0 1 0 1.03129616\npoint 1.5 0 .25 1 1 1\n"
            "mat floor 1 1 1\nmat ceiling 1 1 1 principled 1 .2 multiscatter\n"
            "tri floor -2.5 -2.5 0 2.5 -2.5 0 2.5 2.5 0\n"
            "tri floor -2.5 -2.5 0 2.5 2.5 0 -2.5 2.5 0\n"
            "tri ceiling -2.5 2.5 1 2.5 2.5 1 2.5 -2.5 1\n"
            "tri ceiling -2.5 2.5 1 2.5 -2.5 1 -2.5 -2.5 1\n")
    for amount, expected in ((.25, .068597), (.375, .065495), (1, .062306), (10, .060380)):
        compare(f"filter-room-{amount}", room + f"filter_glossy {amount}\n", [expected]*3, .001)
    for i, value in enumerate(("", "-.1", "10.1", "inf", "nan", "bad", "1 2", "0\nfilter_glossy 1")):
        render(f"bad-filter-{i}", clear + f"filter_glossy {value}\n", reject=True)
    print(f"transmission seed {args.seed}: {count} CLI checks passed")


if __name__ == "__main__":
    main(check, __doc__)
