"""Check the optional `principled metallic roughness` material suffix.

Run from the repository root, for example python3 tests/principled.py build/br-metal
Arguments are executables such as build/br, build/br-cuda or build/br-metal, or the
names cpu, cuda and metal for those paths. The default is build/br. Success is
silent unless --verbose; failures go to stderr with exit status 1.
--legacy-only runs only the Lambertian control and legacy parser checks, for
renderers without the suffix.

A camera looks straight down at a large plane with a tiny field of view, so
every pixel sees nearly the same point. Point lights give unit irradiance from
the normal and from 60 degrees off axis. Checks compare orderings and loose
bounds rather than an exact BRDF. The `mr` triangle suffix uses the `uv` syntax
on a linear texture whose red is roughness and green metallic; it must match
the equivalent constants and override the material's own.
"""
import argparse
import array
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
NAMES = {'cpu': 'br', 'cuda': 'br-cuda', 'metal': 'br-metal'}
W = H = 8
BASE = (.9, .5, .15)  # colored, so a tinted highlight is distinguishable from white
CAMERA = 'camera 0 0 3 0 0 0 0 1 0 0.5\n'
PLANE = 'tri m -6 -6 0 6 -6 0 6 6 0\ntri m -6 -6 0 6 6 0 -6 6 0\n'
# Unit irradiance at the origin: along the normal, and 60 degrees off it.
NORMAL = 'point 0 0 2 4 4 4\n'
OFF = f'point {2 * math.sin(math.pi / 3)} 0 1 8 8 8\n'


class Failure(Exception):
    pass


def read_rgb(path):
    with open(path, 'rb') as f:
        if f.readline().strip() != b'PF' or list(map(int, f.readline().split())) != [W, H]:
            raise Failure(f'{path.name}: not a {W}x{H} RGB PFM')
        float(f.readline())
        rgb = array.array('f', f.read())
    if len(rgb) != W * H * 3:
        raise Failure(f'{path.name}: truncated frame')
    if not all(math.isfinite(v) and v >= 0 for v in rgb):
        raise Failure(f'{path.name}: non-finite or negative pixels')
    return rgb


def mean(rgb, columns=range(W)):
    pixels = [y * W + x for y in range(H) for x in columns]
    return [sum(rgb[3 * i + c] for i in pixels) / len(pixels) for c in range(3)]


def mean_rgb(path):
    return mean(read_rgb(path))


class Backend:
    def __init__(self, exe, work):
        self.exe, self.work, self.count = exe, work, 0

    def run(self, text, spp=64, depth=1, seed=37):
        self.count += 1
        scene = self.work / f'{self.count}.br'
        frame = self.work / f'{self.count}.pfm'
        scene.write_text(text)
        result = subprocess.run([self.exe, scene, frame, str(W), str(H), str(spp), str(depth),
                                 str(seed)], capture_output=True, text=True)
        return result, frame

    def frame(self, text, **kw):
        result, frame = self.run(text, **kw)
        if result.returncode:
            raise Failure(f'render exited {result.returncode}: {result.stderr.strip()[-300:]}\n'
                          f'scene:\n{text}')
        return read_rgb(frame)

    def render(self, text, **kw):
        return mean(self.frame(text, **kw))

    def rejects(self, text):
        return self.run(text)[0].returncode != 0


def material(suffix=''):
    return 'mat m {} {} {}{}\n'.format(*BASE, suffix and ' ' + suffix)


def principled(metallic, roughness):
    return material(f'principled {metallic} {roughness}')


def expect(cond, message):
    if not cond:
        raise Failure(message)


def fmt(rgb):
    return '(' + ', '.join(f'{v:.4g}' for v in rgb) + ')'


def legacy(b):
    """Lambertian control: albedo * (world + E / pi) under both lights."""
    world = (.2, .4, .8)
    for name, light in (('normal', NORMAL), ('off-axis', OFF)):
        rgb = b.render(CAMERA + f'world {world[0]} {world[1]} {world[2]}\n'
                       + 'mat m .5 .5 .5\n' + PLANE + light, spp=256)
        want = [.5 * (w + 1 / math.pi) for w in world]
        expect(all(abs(x - y) < .004 for x, y in zip(rgb, want)),
               f'legacy {name}: {fmt(rgb)}, expected {fmt(want)}')
    for record in ('mat m 1.5 0 0', 'mat m .5 .5', 'mat m .5 .5 .5 extra'):
        expect(b.rejects(CAMERA + record + '\n' + PLANE), f'legacy parser accepted {record!r}')


def parser(b):
    probe = CAMERA + principled(1, .5) + PLANE + NORMAL
    result, _ = b.run(probe)
    expect(result.returncode == 0,
           f'suffix not supported: {result.stderr.strip()[-200:]}')
    # Assumes both parameters lie in [0, 1], like Blender's sliders.
    for suffix in ('principled 1.5 .5', 'principled -.1 .5', 'principled .5 1.5',
                   'principled .5 -.1', 'principled .5', 'principled', 'principled x .5',
                   'principled .5 .5 extra', 'principled .5 .5 principled .5 .5',
                   'metallic .5 .5'):
        expect(b.rejects(CAMERA + material(suffix) + PLANE + NORMAL),
               f'parser accepted {suffix!r}')
    # Endpoints, including roughness 0, must render finite frames.
    for m, r in ((0, 0), (1, 0), (0, 1), (1, 1)):
        for light in (NORMAL, OFF):
            b.render(CAMERA + principled(m, r) + PLANE + light, spp=16)
    # A legacy material can share a scene with a principled one.
    b.render(CAMERA + principled(1, .5) + 'mat d .5 .5 .5\n' + PLANE
             + 'tri d -1 -1 .5 1 -1 .5 0 1 .5\n' + NORMAL, spp=16)
    expect(b.frame(probe) == b.frame(probe), 'same seed rendered different frames')


def lobes(b):
    def lit(m, r, light):
        return b.render(CAMERA + principled(m, r) + PLANE + light)

    smooth_n, rough_n = lit(1, .2, NORMAL), lit(1, .9, NORMAL)
    smooth_o, rough_o = lit(1, .2, OFF), lit(1, .9, OFF)
    diffuse_o = b.render(CAMERA + material() + PLANE + OFF)
    report = (f'metal normal smooth {fmt(smooth_n)} rough {fmt(rough_n)}; '
              f'off-axis smooth {fmt(smooth_o)} rough {fmt(rough_o)}')
    expect(all(min(v) > 0 for v in (smooth_n, rough_n, rough_o)), 'black metal: ' + report)
    # A narrow lobe is brighter at the mirror direction and darker away from it.
    expect(smooth_n[0] > 4 * rough_n[0], 'roughness does not widen the lobe at normal: ' + report)
    expect(rough_o[0] > 1.3 * smooth_o[0], 'roughness does not widen the lobe off axis: ' + report)
    expect(smooth_n[0] > 10 * smooth_o[0], 'smooth metal highlight not concentrated: ' + report)
    # Metal has no diffuse lobe away from its highlight.
    expect(smooth_o[0] < .5 * diffuse_o[0],
           f'smooth metal off axis {fmt(smooth_o)} not below Lambertian {fmt(diffuse_o)}')
    # Base color tints metal reflection in both geometries.
    for v in (smooth_n, rough_n, rough_o):
        expect(v[0] > 1.2 * v[1] > 1.44 * v[2], 'metal highlight not tinted by base color: ' + report)

    # Dielectric specular is uncolored, so its highlight is less saturated than
    # metal's, and metallic .5 lies between them.
    blue = [lit(m, .2, NORMAL) for m in (0, .5, 1)]
    ratio = [v[2] / v[0] for v in blue]
    detail = 'blue/red at metallic 0, .5, 1: ' + ', '.join(f'{r:.3g}' for r in ratio)
    expect(ratio[0] > 2 * ratio[2] and ratio[0] > ratio[1] > ratio[2], detail)
    expect(ratio[2] < 2 * BASE[2] / BASE[0], 'metal highlight washed out: ' + detail)
    # A rough dielectric away from its highlight stays near Lambertian.
    dielectric_o = lit(0, .9, OFF)
    expect(all(.4 * d < x < 2 * d for x, d in zip(dielectric_o, diffuse_o)),
           f'rough dielectric off axis {fmt(dielectric_o)} far from Lambertian {fmt(diffuse_o)}')


def texel(r, g, b):
    return ''.join(struct.pack('>f', v).hex() for v in (r, g, b))


def mr_texture(name, width, height, rgb):
    """A linear (Non-Color) texture; red is roughness, green metallic, blue unused."""
    return (f'tex {name} {width} {height} linear\n'
            + ''.join('row ' + texel(*rgb) * width + '\n' for _ in range(height)))


def close(x, y, tolerance=.03):
    return all(abs(a - b) <= tolerance * max(abs(b), 1e-3) for a, b in zip(x, y))


def maps(b):
    """The `mr` suffix overrides both principled constants with linear texels."""
    # Each texel pair is rendered over the opposite constants.
    for (m, r), (om, orr) in (((1, .2), (0, .9)), ((0, .9), (1, .2))):
        tex = mr_texture('t', 2, 2, (r, m, .7))
        for light in (NORMAL, OFF):
            want = b.render(CAMERA + principled(m, r) + PLANE + light)
            other = b.render(CAMERA + principled(om, orr) + PLANE + light)
            expect(not close(other, want, .2),
                   f'constants {m},{r} and {om},{orr} are indistinguishable: {fmt(want)}')
            for filter in ('linear', 'closest_extend'):
                plane = (f'tri m -6 -6 0 6 -6 0 6 6 0 mr t {filter} 0 0 1 0 1 1\n'
                         f'tri m -6 -6 0 6 6 0 -6 6 0 mr t {filter} 0 0 1 1 0 1\n')
                got = b.render(CAMERA + tex + principled(om, orr) + plane + light)
                expect(close(got, want), f'mr {filter} texel metallic {m} roughness {r}: '
                       f'{fmt(got)}, constants give {fmt(want)}, overridden {fmt(other)}')


def mixed(b):
    """Legacy and textured principled materials side by side in one scene."""
    left, right = range(0, W // 2 - 1), range(W // 2 + 1, W)
    half = ('tri {} -6 -6 0 0 -6 0 0 6 0{}\ntri {} -6 -6 0 0 6 0 -6 6 0{}\n'
            'tri {} 0 -6 0 6 -6 0 6 6 0{}\ntri {} 0 -6 0 6 6 0 0 6 0{}\n')
    tex = mr_texture('t', 1, 1, (.2, 1, 0))
    mats = 'mat d .5 .5 .5\n' + principled(0, .9)
    for light in (NORMAL, OFF):
        legacy_ref = b.render(CAMERA + 'mat m .5 .5 .5\n' + PLANE + light)
        metal_ref = b.render(CAMERA + principled(1, .2) + PLANE + light)
        uv = ' mr t closest 0 0 1 0 1 1'
        for order in (('d', '', 'm', uv), ('m', uv, 'd', '')):
            a, sa, c, sc = order
            rgb = b.frame(CAMERA + tex + mats + half.format(a, sa, a, sa, c, sc, c, sc) + light)
            halves = mean(rgb, left), mean(rgb, right)
            refs = (legacy_ref, metal_ref) if a == 'd' else (metal_ref, legacy_ref)
            # Image orientation is not assumed: accept either half for either side.
            expect(close(halves[0], refs[0]) and close(halves[1], refs[1])
                   or close(halves[0], refs[1]) and close(halves[1], refs[0]),
                   f'mixed scene halves {fmt(halves[0])} {fmt(halves[1])}, '
                   f'expected legacy {fmt(legacy_ref)} and textured metal {fmt(metal_ref)}')
            expect(not close(halves[0], halves[1], .2), 'mixed scene halves match')


def world(b):
    """Under a uniform world, reflection is visible and bounded by the world."""
    level = .5
    for m in (0, 1):
        for r in (.2, .9):
            rgb = b.render(CAMERA + f'world {level} {level} {level}\n' + principled(m, r) + PLANE,
                           spp=512)
            label = f'world metallic {m} roughness {r}: {fmt(rgb)}'
            expect(all(.3 * level * c < x < 1.05 * level for x, c in zip(rgb, BASE)), label)
            if m:
                expect(rgb[0] > rgb[1] > rgb[2], 'untinted ' + label)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('backends', nargs='*', default=['cpu'], metavar='cpu|cuda|metal|PATH')
    p.add_argument('--legacy-only', action='store_true',
                   help='skip checks that need the principled suffix')
    p.add_argument('-v', '--verbose', action='store_true', help='report passing groups')
    a = p.parse_args()
    exes = [ROOT / 'build' / NAMES[x] if x in NAMES else Path(x).resolve() for x in a.backends]
    for exe in exes:
        if not exe.is_file():
            p.error(f'{exe} not found; build it with make {exe.relative_to(ROOT) if exe.is_relative_to(ROOT) else ""}')
    groups = [legacy] + ([] if a.legacy_only else [parser, lobes, world, maps, mixed])
    failed = 0
    for exe in exes:
        with TemporaryDirectory() as directory:
            b = Backend(exe, Path(directory))
            for group in groups:
                try:
                    group(b)
                    if a.verbose:
                        print(f'ok   {exe} {group.__name__}', flush=True)
                except Failure as e:
                    failed += 1
                    print(f'FAIL {exe} {group.__name__}: {e}', file=sys.stderr, flush=True)
                    if group is parser and 'not supported' in str(e):
                        break
    if failed:
        print(f'{failed} check group(s) failed', file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
