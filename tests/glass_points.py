"""Point light through smooth glass against frozen Cycles ROI metrics, using only the public renderer CLI.

  python3 tests/glass_points.py path/to/renderer [CASE ...]

Renders the frozen tests/glass_points/CASE.br exports of Blender Point lights with a finite Radius seen only
through or in closed, outward-wound IOR 1.5 glass under a cool world (see tests/glass_points/scene.py): through a
normal-incidence slab (two crossings) at Radius 0.5, 0.35 and 0, at 2.5 times the power, with Transmission,
Glossy or every ray visibility off, behind a black occluder, and as two overlapping lights; inside a glass box
(one crossing); through a thick slab turned 50 degrees, whose sideways image shift is scored both where the light
appears and where it would appear without glass (ghost); in a 75 degree slab's reflection with and without Glossy
visibility; with its centre just in front of the slab, so transmitted rays start inside its Radius; and a
no-glass control. All lamps are hidden from direct camera rays. Cycles gives a ray that may see a Point light power x color /
(4 pi^2 Radius^2) from a disc of that Radius facing the ray, added to whatever lies behind it.

Each case fails if the exporter warned when it was frozen, if any pixel is negative or above the frozen per-case
bound times BOUND (every light seen once plus one internal Fresnel return, over the world), or if a channel of
an ROI mean lies outside REL x |Cycles| + ABS + 3 x the Cycles seed-to-seed spread. No Blender is needed;
tests/glass_points/regenerate.py rebuilds the files. Silent on parity; one line per failure otherwise, exit
status 1.
"""
from pathlib import Path
import sys

from glass_paths import check_regions

HERE = Path(__file__).resolve().parent / "glass_points"
SPP = 8192
LIMITS = {"glass": (0.01, 1e-3), "ghost": (0.01, 1e-3), "frame": (0.02, 1e-3)}


def check_inputs(render):
    scene = "camera 0 0 3 0 0 0 0 1 0 5\nworld 1 1 1\npoint 0 0 1 1 1 1 "
    for suffix in ("radius", "radius nan", "radius -1", "radius 1e10", "radius 1 radius 2",
                   "notransmission noglossy", "novolume radius 1"):
        render.reject(scene + suffix + "\n", 3, 3, 1, 2, 7)


def main(renderer, only=()):
    return check_regions(renderer, only, root=HERE, camera="PointCam", spp=SPP, tolerances=LIMITS,
                         inputs=check_inputs)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
