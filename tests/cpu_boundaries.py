"""Check CPU parser block boundaries, BVH split limits and scheduling.

Run with python3 tests/cpu_boundaries.py build/br [build/br-trace-black].
The optional second executable is the same source built with --features trace-black.
"""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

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


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        check(Path(directory), *sys.argv[1:])
