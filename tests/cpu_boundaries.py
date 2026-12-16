"""Check CPU parser boundaries, scheduling, visibility and sparse coverage.

Run with python3 tests/cpu_boundaries.py build/br [build/br-trace-black].
The optional second executable is the same source built with --features trace-black.
"""
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from cycles_parity import Render
from verify import read


def check(root, exe, generic=None):
    scene, frame = root / 'scene.br', root / 'frame.pfm'
    header = 'camera 0 0 3 0 0 0 0 1 0 45\nmat m .75 .75 .75\npoint 0 0 2 8 8 8\n'
    face = 'tri m -4 -4 0 4 -4 0 0 4 0'

    def render(binary=exe, threads=1, depth=4):
        subprocess.run([binary, scene, frame, '13', '9', '7', str(depth), '2147483647',
                        str(threads)], check=True, stderr=subprocess.PIPE)
        rgb = read(frame, 13, 9)
        assert max(rgb) > 0
        return rgb

    scene.write_text(header + face)
    expected = render()
    for length in [65535, 65536, 65537, 3 * 65536 + 7]:
        scene.write_text('#' + 'x' * (length - len(header) - 3) + '\r\n' + header + face)
        assert render() == expected
    # A subnormal centroid range used to overflow the bin scale before conversion.
    tiny = ''.join(f'tri m {x} 0 -1 {x} 1 -1 {x} 0 -2\n'
                   for x in ['1e-307', '1.001e-307', '1.002e-307', '1.003e-307'])
    scene.write_text(header + tiny + face)
    assert render() == expected
    # Force parallel reductions, repeated centroids and several independent subtrees.
    grid = ''.join(f'tri m {x} {y} -1 {x+1} {y} -1 {x} {y+1} -1\n'
                   for x in range(257) for y in range(256))
    scene.write_text(header + grid + (face + '\n') * 20)
    for depth in [1, 4, 128]:
        first = render(depth=depth)
        for threads in [3, 8]:
            assert render(threads=threads, depth=depth) == first
        if generic:
            assert render(generic, depth=depth) == first

    # A suffix in a large triangle run must fall back to the ordered parser
    # and report the original line, even when the run spans reader buffers.
    scene.write_text(header + grid + face + ' invalid\n')
    bad = subprocess.run([exe, scene, frame, '1', '1', '1', '1', '0', '3'],
                         capture_output=True, text=True)
    line = (header + grid).count('\n') + 1
    assert bad.returncode == 1 and f'line {line}: trailing data' in bad.stderr, bad.stderr


def post_hit_images(exe):
    """Check visibility through the public CLI using generated scenes and linear RGB."""
    with Render(exe) as render:
        def image(scene, depth=1, spp=8):
            return render(scene, 48, 32, spp, depth, 73187)

        # Rotate the camera, receiver, sheets, portal translation and light together.
        # Each sheet covers the light but casts no shadow. An ordinary blocker must
        # still shadow the whole receiver, even among strongly overlapping sheets.
        for layers, rx, rz, jitter in [(24, 31, 0, 0), (48, 0, 23, 0), (39, -17, 29, .0004)]:
            a, b = map(math.radians, (rx, rz))

            def vec(x, y, z):
                v = y * math.cos(a) - z * math.sin(a)
                u = x * math.cos(b) - v * math.sin(b)
                w = x * math.sin(b) + v * math.cos(b)
                return f'{u} {w} {y * math.sin(a) + z * math.cos(a)}'

            def sheet(material, z, length=6):
                return f'tri {material} {vec(-4, -4, z)} {vec(length, -4, z)} {vec(-4, 8, z)}\n'

            scene = (f'camera {vec(0, 0, .5)} 0 0 0 {vec(0, 1, 0)} 14\n'
                     f'world 0 0 0\nmat p 1 1 1 portal {vec(0, 0, 10)} noshadow\n'
                     f'mat a .5 .5 .5\npoint {vec(.04, .01, 2)} 8 8 8\n' + sheet('a', 0))
            clear = image(scene)
            assert min(map(min, clear)) > 0
            scene += ''.join(sheet('p', 1 + jitter * math.sin(i), 10. ** i)
                             for i in range(1, layers + 1))
            assert image(scene) == clear, (rx, rz)
            assert max(map(max, image(scene + sheet('a', 1.2)))) == 0, (rx, rz)

        # A portal translates the view by one unit. Coincident emitters must
        # resolve to the same visible color as in the translated camera view.
        header = ('world 0 0 0\nmat p 1 1 1 portal 0 0 -1\n'
                  'mat r 0 0 0 emission 1 0 0\nmat g 0 0 0 emission 0 1 0\n'
                  'tri p -60 -60 8 60 -60 8 0 60 8\n')
        for order in ('rg', 'gr'):
            scene = header + 'mat blue 0 0 0 emission 0 0 1\n'
            scene += ''.join(f'tri {m} -6 -6 0 6 -6 0 0 6 0\n' for m in order)
            scene += ''.join(f'tri blue -6 -6 -{i} 6 -6 -{i} 0 6 -{i}\n' for i in range(1, 24))
            direct = image('camera 0 0 7.5 0 0 0 0 1 0 10\n' + scene)
            assert all(rgb in ((1, 0, 0), (0, 1, 0)) for rgb in direct)
            assert image('camera 0 0 8.5 0 0 0 0 1 0 10\n' + scene, depth=2) == direct

        # At the emitter plane the translated view spans half a unit per pixel.
        # Ribbons occupy 5% of each selected column, with black gaps in between.
        scene = 'camera 0 0 17 0 0 0 0 1 0 53.130102354156\n' + header
        columns = range(2, 48, 4)
        for col in columns:
            x = (col - 24 + .4) * .5
            right = x + .025
            scene += (f'tri r {x} -10 0 {right} -10 0 {right} 10 0\n'
                      f'tri r {x} -10 0 {right} 10 0 {x} 10 0\n')
        for spp in (64, 128):
            pixels = image(scene, depth=2, spp=spp)
            assert all((red > 0) == (i % 48 in columns) for i, (red, _, _) in enumerate(pixels))
            coverage = sum(red for red, _, _ in pixels) / (32 * len(columns))
            assert abs(coverage - .05) < .004, (spp, coverage)


if __name__ == '__main__':
    post_hit_images(sys.argv[1])
    with TemporaryDirectory() as directory:
        check(Path(directory), *sys.argv[1:])
