"""Seeded Principled coat controls for public CPU, Metal and CUDA CLIs."""
import argparse
import math
from pathlib import Path
import random
import shlex
import shutil
import tempfile

from principled import Backend, CAMERA, Failure, NORMAL, OFF, PLANE, expect, mean, mr_texture, texel


def check_maps(b, seed):
    """Replace a scalar by a known texel, keeping camera and random stream fixed."""
    rng = random.Random(seed)
    mat = "mat m .125 .5 .75 principled .4 .5 multiscatter"
    pixels = [(0., .625, .875), (.875, .375, .25),
              (.25, .5, .75), (.625, .75, .125)]
    texture = ("tex t 2 2 linear\n" +
               "".join("row " + texel(*a) + texel(*c) + "\n"
                       for a, c in (pixels[:2], pixels[2:])))

    def scene(w, r, maps="", tex=texture, lighting=NORMAL):
        faces = "".join(line + maps + "\n" for line in PLANE.splitlines())
        return CAMERA + tex + mat + f" coat {w} {r} 1.65 .25 .5 .875\n" + faces + lighting

    def compare(name, mapped, constant):
        actual, target = (b.frame(s, depth=2, seed=seed) for s in (mapped, constant))
        error = max(abs(a-c) for a, c in zip(actual, target))
        expect(error < 2e-5, f"{name}: max pixel error {error}, {mean(actual)} vs {mean(target)}")

    def mapping(socket, channel, mode, u, v):
        return f" coat_{socket} {channel} t {mode}" + f" {u} {v}" * 3

    # Signed UVs select opposite corners for repeat and extend. Both
    # parameters can read the same texture with independent coordinates.
    weight = mapping("weight", "red", "closest", -.25, 1.25)
    rough = mapping("roughness", "green", "closest_extend", -.25, 1.25)
    compare("repeat", scene(0, .5, weight), scene(.875, .5))
    compare("extend", scene(.75, .9, rough), scene(.75, .5))
    compare("independent maps", scene(0, .9, weight + rough), scene(.875, .5))
    zero = mapping("weight", "red", "closest", .25, .25)
    compare("zero", scene(.8, .5, zero + rough), CAMERA + mat + "\n" + PLANE + NORMAL)
    # Constant maps should also preserve the indirect bounce distribution.
    for w, r in ((1., 0.), (.5, .75)):
        image = mr_texture("t", 1, 1, (w, r, .875))
        compare("indirect", scene(.2, .2, weight + rough, image, "world 1 1 1\n"),
                scene(w, r, lighting="world 1 1 1\n"))

    compare("off-grid roughness", scene(.875, .5, rough, mr_texture("t", 1, 1, (0, .4371, 1))),
            scene(.875, .4371))

    # Pick a reproducible point inside the four-texel bilinear footprint.
    # In byte sRGB, Cycles filters the encoded values before conversion.
    x, y = (rng.randrange(1, 16) / 16 for _ in range(2))
    u, v = .25 + x / 2, .25 + y / 2
    rgb = [((1-x)*a + x*c)*(1-y) + ((1-x)*d + x*e)*y for a, c, d, e in zip(*pixels)]
    blue = mapping("weight", "blue", "linear", u + 1, v - 1)
    compare("bilinear repeat", scene(.125, .4, blue), scene(rgb[2], .4))
    edge = mapping("roughness", "green", "linear_extend", -1, v)
    compare("bilinear extend", scene(.875, .3, edge), scene(.875, .625*(1-y) + .5*y))
    luminance = mapping("weight", "luma", "linear", u, v)
    linear = [c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in rgb]
    value = sum(c*k for c, k in zip(linear, (.2126, .7152, .0722)))
    compare("sRGB luminance", scene(0, .5, luminance, texture.replace("linear", "srgb")),
            scene(value, .5))

    # Blender 5.3 map-both in coat_blender.py. Each quadrant samples one
    # weight texel. Roughness uses a second, horizontally flipped UV map
    # spanning two tiles across the 54 mm camera footprint.
    camera = "camera 0 0 3 0 0 2 0 1 0 1.03129616\n"
    material = "mat m .125 .5 .75 principled 0 .5 multiscatter coat .125 .85 1.65 .25 .5 .875 nospecular\n"
    image = ("tex t 2 2 linear\nrow " + texel(0, .9, .25) + texel(191/255, .5, 1) +
             "\nrow " + texel(1, .25, .125) + texel(96/255, 0, .75) + "\n")
    image += ("tex r 2 2 linear\nrow " + texel(0, 0, 166/255) + texel(0, 0, 115/255) +
              "\nrow " + texel(0, 0, 128/255) + texel(0, 0, 191/255) + "\n")
    faces = ("tri m -1 -1 0 1 -1 0 1 1 0 coat_weight red t closest -1 -1 2 -1 2 2"
             " coat_roughness blue r linear_extend 37.537 -18.0185 -36.537 -18.0185 -36.537 19.0185\n"
             "tri m -1 -1 0 1 1 0 -1 1 0 coat_weight red t closest -1 -1 2 2 -1 2"
             " coat_roughness blue r linear_extend 37.537 -18.0185 -36.537 19.0185 37.537 19.0185\n")
    frame = b.frame(camera + image + material + faces + NORMAL, depth=2, seed=seed, spp=512)
    quadrants = ((.0397815, .159126, .2386891), (.0417879, .1206921, .2315706),
                 (.031179, .0965162, .2178576), (.0517495, .1507755, .2460956))
    for i, want in enumerate(quadrants):
        x, y = (i % 2)*4, (i // 2)*4
        got = [sum(frame[3*(8*j+k)+c] for j in range(y, y+4) for k in range(x, x+4))/16
               for c in range(3)]
        expect(max(abs(a-b) for a, b in zip(got, want)) < .001,
               f"mapped coat quadrant {i}, Cycles {want} vs {got}")

    for bad in (weight + weight, rough + rough, weight.replace("red", "alpha"),
                rough.replace(" t ", " missing "), weight.replace("closest", "cubic"),
                rough.rsplit(" ", 1)[0], weight.replace("-0.25", "nan")):
        result, frame = b.run(scene(1, .3, bad))
        expect(result.returncode > 0 and result.stderr.strip() and not frame.exists(),
               f"expected clean rejection of {bad}")


def check(b, seed):
    rng = random.Random(seed)
    world = "world 1 1 1\n"

    def render(scene, spp=64):
        return b.frame(scene, spp=spp, seed=seed, depth=2)

    for m in (0, 1):
        mat = f"mat m .125 .5 .75 principled {m} .5 multiscatter"
        bare = CAMERA + world + mat + "\n" + PLANE + NORMAL
        zero = bare.replace(mat, mat + " coat 0 .3 2 .1 .2 .3")
        expect(render(bare) == render(zero), f"zero coat changed metallic {m}")

    # At full weight, a lossless smooth coat reflects Fresnel and passes
    # the remainder through the tint at the refracted optical path length.
    for angle in (0, rng.uniform(35, 55), rng.uniform(70, 78)):
        cosine = math.cos(math.radians(angle))
        sine = math.sin(math.radians(angle))
        ior = rng.uniform(1.25, 2.1)
        ct = math.sqrt(1 - (sine / ior)**2)
        rs = (cosine - ior * ct) / (cosine + ior * ct)
        rp = (ior * cosine - ct) / (ior * cosine + ct)
        f = (rs**2 + rp**2) / 2
        tint = tuple(rng.uniform(.2, .95) for _ in range(3))
        base = (.125, .5, .75)
        want = [f + (1 - f) * c * t**(1 / ct) for c, t in zip(base, tint)]
        camera = f"camera {sine} 0 {cosine} 0 0 0 0 1 0 .1\n"
        coat = f"coat 1 0 {ior} {' '.join(map(str, tint))} nospecular"
        mat = f"mat m .125 .5 .75 principled 0 .5 {coat}\n"
        got = mean(render(camera + world + mat + PLANE, 2048))
        expect(max(abs(a - b) for a, b in zip(want, got)) < .009,
               f"{angle:g} deg: expected {want}, got {got}")

    # Blender 5.3 Cycles linear means from tests/coat_blender.py, seed 361.
    # Keep both direct and indirect comparisons on Blender-free workers.
    grazing = ("tri m -1.2940954 -5 4.82962894 1.2940954 -5 -4.82962894 1.2940954 5 -4.82962894\n"
               "tri m -1.2940954 -5 4.82962894 1.2940954 5 -4.82962894 -1.2940954 5 4.82962894\n")
    camera = "camera 0 0 3 0 0 2 0 1 0 1.03129616\n"
    for m, coat, light, want in (
        (0, "1 .85 1.5 1 1 1 nospecular", world, (.1669621, .5134608, .7444599)),
        (1, ".4 .25 1.8 .25 .5 .875", world, (.2231361, .4715125, .7343956)),
        (1, ".75 .35 1.65 .25 .5 .875", NORMAL, (.3057161, .6370319, 1.1189521)),
        (1, ".75 .65 1.65 .25 .5 .875", "point 1.1471529 0 1.63830411 4 4 4\n",
         (.0224168, .0818095, .1681824)),
    ):
        mat = f"mat m .125 .5 .75 principled {m} .5 multiscatter coat {coat}\n"
        plane = grazing if light == world else PLANE
        got = mean(render(camera + mat + plane + light, 8192 if light == world else 128))
        tolerance = .004 if light == world else .001
        expect(max(abs(x - y) for x, y in zip(got, want)) < tolerance,
               f"coat {coat}, Cycles {want}, got {got}")

    # Packed metal/roughness must leave the additional lobe intact.
    tex = mr_texture("t", 1, 1, (.5, 1, 0))
    mapped = "".join(line + " mr t closest 0 0 1 0 1 1\n" for line in PLANE.splitlines())
    metal = "mat m .125 .5 .75 principled 1 .5"
    for light in (NORMAL, OFF):
        bare = mean(render(CAMERA + metal + "\n" + PLANE + light))
        for r in (.25, .65):
            coat = f" coat .8 {r} 1.65 .25 .5 .875\n"
            coated = mean(render(CAMERA + metal + coat + PLANE + light))
            other = "mat m .125 .5 .75 principled 0 1"
            got = mean(render(CAMERA + tex + other + coat + mapped + light))
            expect(max(abs(x - y) for x, y in zip(got, coated)) < .001,
                   f"mapped steel {got} vs constant {coated}")
            expect(max(abs(x - y) for x, y in zip(bare, coated)) > .005,
                   f"missing coat on metal {got} vs {bare}")
            if r == .25:
                smooth = coated
            else:
                expect((smooth[0] > coated[0]) == (light == NORMAL),
                       f"roughness response {smooth} vs {coated}")

    # The narrow but non-delta GGX peak is F0 / (4 pi roughness^4).
    # A sub-millidegree camera keeps the point source nearly on-axis.
    mat = "mat m 0 0 0 principled 0 .5 coat 1 .01 1.5 1 1 1 nospecular\n"
    got = mean(render("camera 0 0 3 0 0 0 0 1 0 .0001\n" + mat + PLANE + NORMAL))
    peak = .04 / (4 * math.pi * .01**4)
    expect(all(abs(x / peak - 1) < .002 for x in got), f"sharp coat peak {got} vs {peak}")

    fields = ["1", ".3", "1.5", ".4", ".6", ".8"]
    malformed = [fields[:-1], fields + ["extra"]]
    for i, value in enumerate(("-1", "1.1", ".9", "nan", "-.1", "2")):
        malformed.append(fields[:i] + [value] + fields[i+1:])
    for bad in malformed:
        scene = CAMERA + metal + " coat " + " ".join(bad) + "\n" + PLANE
        result, frame = b.run(scene)
        expect(result.returncode > 0 and result.stderr.strip() and not frame.exists(),
               f"expected clean rejection: {scene}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--seed", type=int, default=361)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        backend = Backend(args.exe, Path(tmp))
        try:
            check(backend, args.seed)
            check_maps(backend, args.seed)
        except Failure as error:
            root = Path("build/blackbox-failures")
            root.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            saved = failure_dir(root, f"coat-{args.seed}-")
            for scene in Path(tmp).glob("*.br"):
                shutil.copyfile(scene, saved / scene.name)
            replay = f"python3 tests/coat.py {shlex.quote(args.exe)} --seed {args.seed}"
            (saved / "failure.txt").write_text(f"{error}\n{replay}\n")
            raise SystemExit(f"{error}\nSaved scenes in {saved}\nReplay: {replay}")
        print(f"coat seed {args.seed}: {backend.count} CLI checks passed")
