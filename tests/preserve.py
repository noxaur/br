"""Check that scenes without normal maps render byte-identically to older binaries.

Usage: preserve.py NEW=OLD [NEW=OLD ...] [scene.br ...]
Metal and CUDA binaries are compared in both linear and BVH modes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Smooth corners, base color textures, Overlay noise and every light shape, without maps.
SCENE = '''camera 0 -3 2 0 0 0 0 0 1 40
mat red .8 .2 .1
mat gray .5 .5 .5
tex t 2 1 srgb
row 3e8000003f0000003f4000003f8000003e0000003e800000
tri red -1 -1 0 1 -1 0 0 1 .3 n 0 0 1 0 .2 .98 .2 0 .98 uv t linear 0 0 1 0 .5 1
tri gray -2 -2 -.1 2 -2 -.1 2 2 -.1 uv t overlay_closest_extend 0 0 1 0 1 1 .42 2 .65 -3 -3 .9 0 -3 0 0 3 0
tri gray -2 -2 -.1 2 2 -.1 -2 2 -.1
point 1 -1 2 30 30 30
area -1 0 2 .5 0 0 0 .5 0 20 20 20
ellipse 0 1 2 .4 0 0 0 .4 0 10 12 14
world .02 .03 .04
'''


def render(exe, scene, out, mode):
    env = dict(os.environ, BR_ACCEL=mode, BR_CUDA_ACCEL=mode)
    subprocess.run([exe, scene, out, '48', '36', '16', '3', '37'], env=env, check=True, capture_output=True)
    return Path(out).read_bytes()


def main(args):
    pairs = [a.split('=', 1) for a in args if '=' in a]
    scenes = [a for a in args if '=' not in a]
    assert pairs, __doc__
    with tempfile.TemporaryDirectory() as temp:
        default = Path(temp) / 'plain.br'
        default.write_text(SCENE)
        scenes = scenes or [default] + [p for p in ('build/room.br', 'build/offset.br') if Path(p).exists()]
        for scene in scenes:
            text = Path(scene).read_text()
            assert ' normal ' not in text and ' object_normal ' not in text, scene
            for new, old in pairs:
                for mode in ('auto',) if Path(new).name == 'br' else ('linear', 'bvh'):
                    a = render(new, scene, Path(temp) / 'a.pfm', mode)
                    b = render(old, scene, Path(temp) / 'b.pfm', mode)
                    print(new, old, mode, scene, 'identical' if a == b else 'DIFFERENT', flush=True)
                    assert a == b


if __name__ == '__main__':
    main(sys.argv[1:])
