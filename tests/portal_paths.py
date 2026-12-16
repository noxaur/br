"""Public CLI checks for translated rays, texture filtering, segment extinction and shadow visibility."""
import math
import os
import sys

from cycles_parity import Render

CAMERA = "camera 0 0 3 0 0 0 0 1 0 .1\nworld 0 0 0\n"
GATE = "mat gate .5 1 .25 portal 10 0 0\ntri gate -2 -2 0 2 -2 0 0 2 0\n"
# At the midpoint between black and white, filtering before squaring gives 0.25.
SKY = """mat sky 0 0 0 image_emission -2 2 .1
tex img 2 1 linear
row 0000000000000000000000003f8000003f8000003f800000
tri sky 8 -2 -2 12 -2 -2 10 2 -2 uv img linear_extend .5 .5 .5 .5 .5 .5
"""
# Unit absorption over one unit on each physical leg. The opaque box between
# endpoints of the translation must never be traversed.
FOG = """medium -1 -1 1 1 1 2 0 0 0 1 1 1 0 0
medium 9 -1 -1.5 11 1 -.5 0 0 0 1 1 1 0 0
medium 4 -1 -1 6 1 1 0 0 0 100 100 100 0 0
"""
FLOOR = "mat floor 1 1 1\ntri floor -4 -4 0 4 -4 0 0 4 0\npoint 4 0 4 100 100 100\n"
BLOCK = "mat p 1 1 1 portal 10 0 0{}\ntri p 2 -2 0 2 2 0 2 0 4\n"


def main(exe):
    with Render(exe) as render:
        def frame(scene):
            return render(CAMERA + scene, 3, 3, 4, 1, 7)

        for accel in ("linear", "bvh"):
            os.environ["BR_ACCEL"] = os.environ["BR_CUDA_ACCEL"] = accel
            for fog, factor in [("", 1), (FOG, math.exp(-2))]:
                for pixel in frame(GATE + SKY + fog):
                    for got, want in zip(pixel, (.25, .5, .125)):
                        assert abs(got - want * factor) < 1e-5, (accel, pixel, factor)
            # Limit after tint and both physical segments. The portal stays in the direct class.
            base = GATE + SKY + FOG
            assert frame(base + "hit_clamp 0 0\n") == frame(base)
            assert frame(base + "hit_clamp .05 .001\n") == frame(base)
            for pixel in frame(base + "hit_clamp .01 .001\n"):
                for got, want in zip(pixel, (3 / 350, 6 / 350, 1.5 / 350)):
                    assert abs(got - want) < 1e-5, (accel, pixel)
            clear = frame(FLOOR)
            assert min(min(p) for p in clear) > 0
            assert frame(FLOOR + BLOCK.format(" noshadow")) == clear
            assert all(max(p) == 0 for p in frame(FLOOR + BLOCK.format("")))

        for invalid in [GATE.replace("10", "1e15"), GATE.replace("10", "nan"),
                        SKY.split(" uv ")[0], SKY.replace("-2 2 .1", "1 1 -1")]:
            render.reject(CAMERA + invalid, 3, 3, 1, 1, 7)


if __name__ == "__main__":
    main(sys.argv[1])
