"""Analytic public CLI controls for per-ray strand geometry; run by geometry_assets.py."""
import math
import os
import random


def checks(args, folder, render):
    n = 32
    rng = random.Random(args.seed)
    # An orthographic camera maps the central square [-1,1]^2 to the film.
    # A ribbon stays exactly eight columns wide when the camera turns 90 degrees.
    camera = "camera {} 0 0 0 0 1 0 53.13010235\northographic 2\n"
    mat = "mat m 0 0 0 emission 1 1 1\n"
    front = camera.format("0 0 2") + mat
    side = camera.format("2 0 0") + mat
    strand = "strand m 8 2 0 -1 0 .25 0 1 0 .25 ribbon"
    start = render.calls

    def image(label, text, spp=16):
        scene = folder / f"ribbon-{label}.br"
        scene.write_text(text + "\n")
        return render.file(scene, n, n, spp, 2, args.seed)

    def compare(label, pixels, expected, tol):
        error, i = max((max(abs(a-b) for a, b in zip(rgb, expected(i % n, i // n), strict=True)), i)
                       for i, rgb in enumerate(pixels))
        assert error <= tol, (label, error, i % n, i // n, pixels[i], expected(i % n, i // n))

    def white(x, y):
        return (float(12 <= x < 20),)*3

    for name, head in (("front", front), ("side", side)):
        compare(name, image(name, head + strand), white, 1e-6)
    # A shader above the target traces a fixed downward ray. Its first
    # channel records the hit, its second self membership and its third
    # distance. Motion must use the pose of each shutter interval.
    query = front + """mat receiver 0 0 0
node receiver p position
node receiver d color 0 0 -1
node receiver r value 3
node receiver hit raycast p d r 7 2 0
node receiver output closure_radiance hit
bind receiver surface output
object 7
patch receiver 0 -2 -2 1 2 -2 1 2 2 1 -2 2 1
"""
    compare("query-ribbon", image("query-ribbon", query + "object 8\n" + strand),
            lambda x,y: (1,0,1) if white(x,y)[0] else (0,0,3), 1e-5)
    compare("query-hidden", image("query-hidden", query + "object 8 noraycast\n" + strand),
            lambda x,y: (0,0,3), 1e-5)
    local = query.replace("r 7 2 0", "r 7 3 0")
    compare("query-local", image("query-local", local + "object 7 noraycast\n" + strand),
            lambda x,y: (1,1,1) if white(x,y)[0] else (0,0,3), 1e-5)
    moving = ("object 8\nasset hair\n" + strand + "\nendasset\n"
              "instance hair 1 0 0 0 0 1 0 0 0 0 1 0 motion 1 0 0 0 0 1 0 0 0 0 1 -1")
    compare("query-moving", image("query-moving", query + moving, 4),
            lambda x,y: (1,0,1.5) if white(x,y)[0] else (0,0,3), 1e-5)
    for name, geom in (("tube", strand.replace("ribbon", "round")), ("ball", "sphere m 0 0 0 .25")):
        pixels = image("query-"+name, query + "object 8\n" + geom, 16)
        center = pixels[16*n+16]
        assert center[:2] == (1,0) and .75 <= center[2] < .78, (name,center)
        assert pixels[0] == (0,0,3)
    # Parametric distances scale with the input direction. The ribbon
    # cutoff and the returned normals use physical lengths.
    fixed = query.replace("p position", "p color 0 0 .75").replace("d color 0 0 -1", "d color 0 0 -2")
    compare("query-scaled", image("query-scaled", fixed + "object 8\n" + strand),
            lambda x,y: (1,0,.375), 1e-5)
    # A fully opaque center is hit at closest approach, independent of
    # the extent used to bound the ellipsoid during traversal.
    z = random.Random(args.seed ^ 0x5350).uniform(-.3, .3)
    splat = f"object 8\nsplat m 0 0 {z} .17 .08 .04 1 0 0 0 1 0 1"
    compare("query-splat", image("query-splat", fixed + splat, 1),
            lambda x,y: (1,0,(.75-z)/2), 1e-5)
    fixed = fixed.replace("r 7 2 0", "r 7 2 2")
    compare("query-splat-normal", image("query-splat-normal", fixed + splat, 1),
            lambda x,y: (0,0,1), 1e-5)
    compare("query-sphere-normal", image("query-sphere-normal", fixed + "object 8\nsphere m 0 0 0 .25"),
            lambda x,y: (0,0,1), 1e-5)
    join = fixed.replace("p color 0 0 .75", "p color .125 -.125 1")
    join += "object 8\nstrand m 8 3 -1 0 0 .25 0 0 0 .25 0 1 0 .25 round"
    compare("query-join", image("query-join", join), lambda x,y: (.5,-.5,math.sqrt(.5)), 1e-5)
    # Bevel sees a neighboring round primitive on the same object.
    # At two samples the moving target visits exactly the two poses
    # below. Compare against their mean with tolerance for disk sampling.
    bevel = query.replace("r value 3", "r value .6").replace("raycast p d r 7 2 0", "bevel r 7 32")
    tube = strand.replace("ribbon", "round").replace("-1 0 .25 0 1 0 .25", "-1 .8 .15 0 1 .8 .15")
    def pose(x):
        return f"1 0 0 {x} 0 1 0 0 0 0 1 0"
    scene = bevel + "asset hair\n" + tube + "\nendasset\ninstance hair "
    left = image("bevel-left", scene + pose(-.25), 64)
    right = image("bevel-right", scene + pose(.25), 64)
    blur = image("bevel-moving", scene + pose(-.5) + " motion " + pose(.5), 2)
    assert max(abs(p[2]-q[2]) for p,q in zip(left,right)) > .005
    assert sum(abs(.5*(a[2]+b[2])-c[2]) for a,b,c in zip(left,right,blur))/(n*n) < .02
    # An off-camera strand casts an eight-column shadow under a 45-degree
    # Sun. Its radius projects by sqrt(2) on the receiver. Allow one sample
    # at the two boundaries because of the secondary ray origin offset.
    shadow = camera.format("0 0 2") + """sun 1 0 1 0 4.44288294 4.44288294 4.44288294
mat b 1 1 1
mat h 0 0 0
patch b 0 -2 -2 0 2 -2 0 2 2 0 -2 2 0
strand h 4 2 1.5 -2 1.5 .176776695 1.5 2 1.5 .176776695 ribbon"""
    for i, rgb in enumerate(image("shadow", shadow, 64)):
        x = i % n
        tolerance = 1/64 + 1e-5 if x in (11, 12, 19, 20) else 1e-5
        assert max(abs(c-float(not 12 <= x < 20)) for c in rgb) <= tolerance, (i, rgb)
    # A 45 degree mirror turns camera rays through 90 degrees. Its reflection
    # sees the same width as the side camera even though the strand is off film.
    mirror = front + """mat mirror 1 1 1 principled 1 0 multiscatter
patch mirror 0 -1.5 -2 1.5 1.5 -2 -1.5 1.5 2 -1.5 -1.5 2 1.5
strand m 8 2 3 -1 0 .25 3 1 0 .25 ribbon"""
    bounce = image("mirror", mirror, 64)
    # Allow the renderer's glossy sampling tails outside the reflected stripe.
    columns = [sum(p[0] for p in bounce[x::n])/n for x in range(n)]
    assert min(columns[13:19]) > .8 and max(columns[:10]+columns[22:]) < .1, columns
    assert abs(sum(columns)-8) < .6, columns
    # A card .1 above the center hides the ribbon and leaves the tube visible.
    card = "mat b 0 0 0\npatch b 0 -2 -2 .1 2 -2 .1 2 2 .1 -2 2 .1\n"
    assert all(not any(p) for p in image("hidden", front + card + strand))
    assert image("tube", front + card + strand.removesuffix(" ribbon"))[16*n+16][0] > .95
    tube = strand.replace("ribbon", "round")
    compare("round", image("round", front + tube), white, 1e-6)
    assert image("round-depth", front + card + tube)[16*n+16][0] > .95
    # The outer quadrant of a right-angle join used to be completely open.
    for shape in ("ribbon", "round"):
        turn = f"strand m 8 3 -.8 0 0 .25 0 0 0 .25 0 .8 0 .25 {shape}"
        pixels = image(shape+"-turn", front + turn)
        assert pixels[14*n+17][0] == 1 and pixels[12*n+19][0] == 0, shape
    sphere = "sphere m 0 0 0 .375"
    pixels = image("sphere", front + sphere, 64)
    assert abs(sum(p[0] for p in pixels)-math.pi*36) < .5
    assert image("sphere-depth", front + card + sphere)[16*n+16][0] == 1
    for bad in ("sphere m 0 0 0 0", "sphere m 0 0 0 -1", sphere+" point_attr 0 0"):
        render.reject(front + bad + "\n", 1, 1, 1, 1, args.seed)
    # Intercept and attributes follow the path, including reflected instances.
    value = rng.uniform(.25, .75)
    graph = ("node m uv0 uv\nnode m u x uv0\nnode m v y uv0\nnode m a attribute 0\n"
             "node m x0 x a\nnode m rgb combine u v x0\nbind m emission_color rgb\n")
    asset = (f"asset r\n{strand} strand_u {value} strand_attr 1 0 0 1 0 1 0 1\nendasset\n"
             "instance r -1 0 0 0 0 1 0 0 0 0 1 0")

    def channels(x, y):
        t = (y+.5)/n
        return (value, t, 1-t) if 12 <= x < 20 else (0,)*3

    compare("attributes", image("attributes", front + graph + asset, 64), channels, .001)
    # Average the analytic semicircle normal over each pixel footprint.
    encode = ("node m ng normal\nnode m half value .5\nnode m shift color .5 .5 .5\n"
              "node m scaled mul ng half\nnode m result add shift scaled\nbind m emission_color result\n")

    def integral(x):
        return .5*(math.asin(x) + x*math.sqrt(1-x*x))

    def normal(x, y):
        if not 12 <= x < 20:
            return (0,)*3
        a, b = (x-16)/4, (x-15)/4
        return .5 + .25*(a+b), .5, .5+2*(integral(b)-integral(a))

    compare("normal", image("normal", front + encode + strand, 256), normal, .003)
    # Exercise both public GPU traversals with enough off-axis primitives to
    # split the tree. Bounds must include the radii on either side of the axis.
    dense = front + strand + "".join(f"\nstrand m 3 2 {x} -1 0 .01 {x} 1 0 .01 ribbon"
                                    for x in range(2, 150))
    saved = {k: os.environ.get(k) for k in ("BR_ACCEL", "BR_CUDA_ACCEL")}
    try:
        for mode in ("linear", "bvh"):
            for key in saved:
                os.environ[key] = mode
            compare(mode, image(mode, dense, 2), white, 1e-6)
    finally:
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
    for bad in (" ribbon", " strand_u 2", " strand_attr 0 1 2 3 nan 0 0 0"):
        render.reject(front + strand + bad + "\n", 1, 1, 1, 1, args.seed)
    print(f"ribbon seed {args.seed}: {render.calls-start} public CLI checks passed")
