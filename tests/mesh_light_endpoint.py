"""Check the end of emitter shadow rays: a blocker just in front of an emitter, and no self-shadowing.

  python3 tests/mesh_light_endpoint.py [-v] build/br [build/br-metal build/br-cuda]

Needs only Python 3 and the given executables, so ./br run --fixture mesh_light_endpoint runs it on any
backend. Each case renders 32x32 at 64 spp, seed 37 and depth 1, with BR_ACCEL and BR_CUDA_ACCEL set to linear
and then bvh, which must give identical frames. A 0.5 x 0.5 quad of radiance (8, 8, 8), split into two
triangles along its diagonal, faces a diffuse floor from height 2.

  blocked  a black 0.6 x 0.6 quad 4e-5 below the emitter, 2e-5 of the shadow ray length. It hides the
           emitter from the whole floor, so every pixel that does not see the emitter must be exactly black.
           A light sample that stops short of its endpoint by a fixed fraction of the distance leaks here.
  open     no blocker. The floor must match the closed form, albedo / pi times radiance times the
           cosine-weighted solid angle of the quad (Lambert's polygon formula), within 1% over the lit
           pixels. A shadow ray that counts the sampled triangle or its neighbor across the diagonal as an
           occluder darkens it.

Success prints nothing. A failure prints the executable, case, measurement and limit, then exits with status 1.
-v prints the measurements.
"""
from pathlib import Path
import math
import os
import struct
import subprocess
import sys
import tempfile

W = H = 32
SPP = 64
SEED = 37
FOV = 39.5977541
EYE = 8.0
Z = 2.0
HALF = 0.25
RADIANCE = 8.0
ALBEDO = 0.8
GAP = 4e-5

QUAD = [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF)]


def scene(blocked):
    lines = [
        "camera 0 0 %g 0 0 0 0 1 0 %s" % (EYE, FOV),
        "world 0 0 0",
        "mat floor %g %g %g" % (ALBEDO, ALBEDO, ALBEDO),
        "mat lamp 0 0 0 emission %g %g %g" % (RADIANCE, RADIANCE, RADIANCE),
        "mat black 0 0 0",
        "tri floor -30 -30 0 30 -30 0 30 30 0",
        "tri floor -30 -30 0 30 30 0 -30 30 0",
    ]
    a, b, c, d = ("%g %g %g" % (x, y, Z) for x, y in QUAD)
    lines += ["tri lamp %s %s %s" % (a, b, c), "tri lamp %s %s %s" % (a, c, d)]
    if blocked:
        z = Z - GAP
        p = ["%g %g %.9g" % (s * 0.3, t * 0.3, z) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        lines += ["tri black %s %s %s" % (p[0], p[1], p[2]), "tri black %s %s %s" % (p[0], p[2], p[3])]
    return "\n".join(lines) + "\n"


def load(path):
    data = Path(path).read_bytes()
    parts = data.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    values = struct.unpack("<%df" % (3 * w * h), parts[3][:12 * w * h])
    return [values[i:i + 3] for i in range(0, len(values), 3)]


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def solid(point):
    """Cosine-weighted solid angle of the quad seen from a floor point (normal +z)."""
    total = 0.0
    for i in range(4):
        a = unit([QUAD[i][0] - point[0], QUAD[i][1] - point[1], Z])
        b = unit([QUAD[(i + 1) % 4][0] - point[0], QUAD[(i + 1) % 4][1] - point[1], Z])
        c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        s = math.sqrt(sum(x * x for x in c))
        total += math.atan2(s, sum(x * y for x, y in zip(a, b))) * c[2] / s
    return abs(total) / 2


def pixel(x, y, sx, sy, z):
    """Floor-or-plane point at height z seen through subpixel (sx, sy) of pixel (x, y), bottom row first."""
    t = math.tan(FOV * math.pi / 360) * (EYE - z)
    return ((2 * (x + sx) / W - 1) * t, (2 * (y + sy) / H - 1) * t)


def sees_lamp(x, y):
    """Whether any part of the pixel sees the emitter (or the blocker just under it)."""
    for sx in (0, 1):
        for sy in (0, 1):
            px, py = pixel(x, y, sx, sy, Z)
            if abs(px) <= 0.31 and abs(py) <= 0.31:
                return True
    return False


def check(exe, case, frame, verbose):
    found = []
    if case == "blocked":
        worst = 0.0
        for y in range(H):
            for x in range(W):
                if not sees_lamp(x, y):
                    worst = max(worst, max(frame[y * W + x]))
        if verbose:
            print("%s %s max floor %g" % (exe, case, worst))
        if worst != 0:
            found.append("blocked floor is lit: max %g, want 0" % worst)
        return found
    got = want = 0.0
    for y in range(H):
        for x in range(W):
            if sees_lamp(x, y):
                continue
            n = 4
            expected = sum(solid(pixel(x, y, (i + .5) / n, (j + .5) / n, 0)) for i in range(n) for j in range(n))
            want += ALBEDO / math.pi * RADIANCE * expected / (n * n)
            got += sum(frame[y * W + x]) / 3
    rel = got / want - 1
    if verbose:
        print("%s %s floor total %.6g want %.6g rel %+.5f" % (exe, case, got, want, rel))
    if abs(rel) > 0.01:
        found.append("open floor total off by %+.4f, limit 0.01" % rel)
    return found


def main():
    args = sys.argv[1:]
    verbose = "-v" in args
    exes = [a for a in args if a != "-v"]
    if not exes:
        sys.exit(__doc__)
    failures = []
    with tempfile.TemporaryDirectory(prefix="br-endpoint-") as tmp:
        for case in ("blocked", "open"):
            path = Path(tmp) / (case + ".br")
            path.write_text(scene(case == "blocked"))
            for exe in exes:
                frames = []
                for accel in ("linear", "bvh"):
                    out = Path(tmp) / ("%s-%s.pfm" % (case, accel))
                    env = dict(os.environ, BR_ACCEL=accel, BR_CUDA_ACCEL=accel)
                    result = subprocess.run([exe, str(path), str(out), str(W), str(H), str(SPP), "1", str(SEED)],
                                            env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
                    if result.returncode:
                        failures.append("%s %s: exited with %d: %s" % (exe, case, result.returncode,
                                                                       result.stderr.strip()[-400:]))
                        break
                    frames.append(out.read_bytes())
                if len(frames) < 2:
                    continue
                if frames[0] != frames[1]:
                    failures.append("%s %s: linear and bvh frames differ" % (exe, case))
                out = Path(tmp) / ("%s-%s.pfm" % (case, "bvh"))
                failures += ["%s %s: %s" % (exe, case, f) for f in check(exe, case, load(out), verbose)]
    if failures:
        print("\n".join("mesh_light_endpoint: FAIL " + f for f in failures), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
