"""Check that spot lights drive the principled GGX lobe like a point light, masked by the cone.

  python3 tests/principled_spot.py [-v] build/br [build/br-cuda build/br-metal]

A camera looks straight down at a metallic, roughness 0.3 plane with a tiny field of view, so every
pixel sees the mirror reflection of a light 2 units above the origin. Each executable renders, at 8x8,
16 spp and depth 1:
  point   a point light
  inside  a spot at the same place aiming down (60 degrees, blend 0): must match point to 1e-6
  outside the same spot aiming along +X, so the origin is 90 degrees off axis: must be black
  diffuse the point light over a Lambertian plane: point must be over 5 times brighter, so the
          GGX highlight, not the diffuse path, lit the spot frames
Success prints nothing unless -v. Failures go to stderr with exit status 1.
"""
import array
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

W = H = 8
HEAD = "camera 0 0 3 0 0 0 0 1 0 0.5\n"
PLANE = "tri m -6 -6 0 6 -6 0 6 6 0\ntri m -6 -6 0 6 6 0 -6 6 0\n"
METAL = "mat m .9 .5 .15 principled 1 .3\n"
SCENES = {
    "point": METAL + "point 0 0 2 4 4 4\n",
    "inside": METAL + "spot 0 0 2 1 0 0 0 1 0 0 0 -1 60 0 4 4 4\n",
    "outside": METAL + "spot 0 0 2 0 0 1 0 1 0 1 0 0 60 0 4 4 4\n",
    "diffuse": "mat m .9 .5 .15\npoint 0 0 2 4 4 4\n",
}


def render(exe, work, name):
    scene, frame = work / (name + ".br"), work / (name + ".pfm")
    scene.write_text(HEAD + SCENES[name] + PLANE)
    r = subprocess.run([exe, scene, frame, str(W), str(H), "16", "1", "37"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("%s exited %d: %s" % (name, r.returncode, r.stderr.strip()[-300:]))
    with open(frame, "rb") as f:
        f.readline(), f.readline(), f.readline()
        rgb = array.array("f", f.read())
    if len(rgb) != W * H * 3:
        raise RuntimeError("%s: truncated frame" % name)
    return [sum(rgb[c::3]) / (W * H) for c in range(3)]


def check(exe, verbose):
    with TemporaryDirectory() as tmp:
        m = {name: render(exe, Path(tmp), name) for name in SCENES}
    if verbose:
        for name, v in m.items():
            print("%s %-8s %s" % (exe, name, " ".join("%.6g" % x for x in v)))
    found = []
    if not all(p > 0 for p in m["point"]):
        found.append("point light left the metallic plane black: %s" % m["point"])
    if any(abs(a - b) > 1e-6 * max(abs(b), 1e-30) for a, b in zip(m["inside"], m["point"])):
        found.append("on-axis spot %s differs from point %s" % (m["inside"], m["point"]))
    if any(m["outside"]):
        found.append("spot aimed away lit the plane: %s" % m["outside"])
    if not sum(m["point"]) > 5 * sum(m["diffuse"]):
        found.append("metallic %s not over 5x diffuse %s" % (m["point"], m["diffuse"]))
    return found


def main(argv):
    verbose = "-v" in argv
    exes = [a for a in argv if not a.startswith("-")]
    if not exes:
        sys.exit(__doc__)
    failures = []
    for exe in exes:
        if not os.access(exe, os.X_OK):
            sys.exit("principled_spot: %s is not an executable; build it first" % exe)
        try:
            failures += ["%s: %s" % (exe, p) for p in check(exe, verbose)]
        except RuntimeError as e:
            failures.append("%s: %s" % (exe, e))
    if failures:
        print("\n".join("principled_spot: FAIL " + f for f in failures), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
