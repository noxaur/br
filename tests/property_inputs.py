"""Black-box properties of renderer input validation.

PROPERTIES maps a name to (generate, check). generate(rng, index) returns small
nonnegative ints; indices 0 and 1 are edges, and every value can shrink to 0
independently. check(case, render) uses render(scene, width, height, spp, depth,
seed) for valid input, which returns the frame's linear RGB values, and
render.reject(...) for invalid input, which returns stderr after the runner has
checked the exit status, the diagnostic and that no frame was written.
Only CLI behaviour is asserted, so the same properties hold for every backend.
"""
import random

CAMERA = 'camera 0 0 1 0 0 0 0 1 0 45\n'
MAX_SIZE, MAX_SPP, MAX_DEPTH, MAX_SEED = 16384, 1000000, 128, 2147483647
LETTERS = 'abcdefghijklmnopqrstuvwxyz'


def frame(render, scene, width=2, height=2, spp=1, depth=1, seed=0):
    """Render checks PFM shape and finiteness. These scenes also have nonnegative radiance."""
    pixels = render(scene, width, height, spp, depth, seed)
    rgb = [v for pixel in pixels for v in pixel]
    if min(rgb) < 0:
        raise AssertionError(f'negative radiance {min(rgb)}')
    return rgb


def reject(render, scene, *args, want=(), size=(1, 1, 1, 1, 0)):
    """Reject invalid input and require each want fragment in its diagnostic."""
    stderr = render.reject(scene, *(args or size))
    for fragment in want:
        assert fragment in stderr, f'stderr {stderr.strip()!r} lacks {fragment!r}'
    return stderr


def name(n):
    """A distinct lowercase identifier for every nonnegative int."""
    text = LETTERS[n % 26]
    while n >= 26:
        n = n//26 - 1
        text = LETTERS[n % 26] + text
    return text


def eighths(n):
    return f'{n/8:g}'


def padding(n):
    """n comment and blank lines, so later records start on line n + 2."""
    return ''.join('# note\n' if i % 2 == 0 else '\n' for i in range(n))


# Command-line ranges: width and height 1..16384, spp 1..1000000, depth 1..128, seed 0..2^31-1.

def gen_cli(rng, index):
    if index == 0:
        return dict(width=0, height=0, spp=0, depth=0, seed=0, over=0)
    if index == 1:
        return dict(width=MAX_SIZE - 1, height=0, spp=2, depth=MAX_DEPTH - 1, seed=MAX_SEED, over=0)
    return dict(width=rng.randrange(6), height=rng.randrange(6), spp=rng.randrange(4),
                depth=rng.randrange(MAX_DEPTH), seed=rng.randrange(MAX_SEED + 1),
                over=rng.choice([0, 1, rng.randrange(10**6)]))


def check_cli(case, render):
    w, h = 1 + min(case['width'], MAX_SIZE - 1), 1 + min(case['height'], MAX_SIZE - 1)
    spp, depth = 1 + case['spp'], 1 + min(case['depth'], MAX_DEPTH - 1)
    seed, over = min(case['seed'], MAX_SEED), case['over']
    scene = CAMERA + 'world .5 .25 1\n'
    rgb = frame(render, scene, w, h, spp, depth, seed)
    assert rgb == [.5, .25, 1]*(w*h), f'{w}x{h} empty scene differs from its world color'
    args = [w, h, spp, depth, seed]
    for slot, bad in [(0, 0), (0, MAX_SIZE + 1 + over), (1, 0), (1, MAX_SIZE + 1 + over),
                      (2, 0), (2, MAX_SPP + 1 + over), (3, 0), (3, MAX_DEPTH + 1 + over),
                      (4, -1 - over), (4, MAX_SEED + 1 + over)]:
        wrong = args[:slot] + [bad] + args[slot + 1:]
        if slot != 0:
            wrong[0] = 1  # keep any accidental render small
        reject(render, scene, *wrong, want=[str(bad)])


# A camera ray that hits nothing returns the world color exactly, for any sampling settings.
# Any negative world component is rejected.

def gen_background(rng, index):
    if index == 0:
        return dict(red=0, green=0, blue=0, channel=0, below=0, spp=0, depth=0, seed=0)
    if index == 1:
        return dict(red=800, green=1, blue=8, channel=2, below=799, spp=7, depth=127, seed=MAX_SEED)
    return dict(red=rng.randrange(40), green=rng.randrange(40), blue=rng.randrange(40),
                channel=rng.randrange(3), below=rng.randrange(40), spp=rng.randrange(8),
                depth=rng.randrange(MAX_DEPTH), seed=rng.randrange(MAX_SEED + 1))


def check_background(case, render):
    color = [case['red']/8, case['green']/8, case['blue']/8]
    scene = CAMERA + 'world ' + ' '.join(map(eighths, (case['red'], case['green'], case['blue']))) + '\n'
    rgb = frame(render, scene, 3, 2, 1 + case['spp'], 1 + min(case['depth'], MAX_DEPTH - 1),
                min(case['seed'], MAX_SEED))
    wrong = [i//3 for i in range(len(rgb)) if rgb[i] != color[i % 3]]
    assert not wrong, f'pixel {wrong[0]} is {rgb[wrong[0]*3:wrong[0]*3+3]}, want world {color}'
    parts = [eighths(case[c]) for c in ('red', 'green', 'blue')]
    parts[case['channel'] % 3] = f'-{(case["below"] + 1)/8:g}'
    reject(render, CAMERA + 'world ' + ' '.join(parts) + '\n', want=['background'])


# Every record has a fixed field count: an extra token is trailing data and a missing
# one is malformed, both reported at the record's line after comments and blank lines.

RECORDS = [
    ('world', '', 'world {a} {b} {a}'),
    ('mat', '', 'mat m {a} {b} {a}'),
    ('tri', 'mat m 1 1 1\n', 'tri m -1 -1 -{a} 1 -1 -{a} 0 1 -{b}'),
    ('point', '', 'point 0 {a} 2 {b} {a} 1'),
    ('area', '', 'area 0 0 1 .5 0 0 0 .5 {a} {b} {a} 1'),
    ('ellipse', '', 'ellipse 0 0 1 .5 0 0 0 .5 {a} {b} {a} 1'),
]


def gen_arity(rng, index):
    if index == 0:
        return dict(kind=4, lines=0, a=0, b=0, extra=0, missing=0)
    if index == 1:
        return dict(kind=len(RECORDS) - 1, lines=9, a=8, b=8, extra=10**6, missing=99)
    return dict(kind=index - 2 if index < 6 else rng.randrange(len(RECORDS)), lines=rng.randrange(6), a=rng.randrange(9),
                b=rng.randrange(9), extra=rng.randrange(100), missing=rng.randrange(12))


def check_arity(case, render):
    kind, prefix, template = RECORDS[case['kind'] % len(RECORDS)]
    record = template.format(a=eighths(case['a']), b=eighths(case['b']))
    head = CAMERA + padding(case['lines']) + prefix
    line = head.count('\n') + 1
    frame(render, head + record + '\n')
    frame(render, head + record + ' # comment\n')
    reject(render, head + record + f' {case["extra"]}\n', want=[f'line {line}:'])
    tokens = record.split(' ')
    numbers = len(tokens) - (2 if kind in ('mat', 'tri') else 1)
    reject(render, head + ' '.join(tokens[:-1]) + '\n', want=[f'line {line}:', kind])
    # Deeper truncation only has to fail: lights check their edges before the field count.
    missing = 1 + case['missing'] % (numbers - 1)  # keep at least one number
    reject(render, head + ' '.join(tokens[:-missing]) + '\n')


# Names must resolve: unknown record kinds and undefined materials are reported with
# their line and name, while the same triangle using a defined material renders.

def gen_names(rng, index):
    if index == 0:
        return dict(record=0, material=0, lines=0)
    if index == 1:
        return dict(record=26**3, material=26**3 + 7, lines=9)
    return dict(record=rng.randrange(26**3), material=rng.randrange(26**3), lines=rng.randrange(6))


def check_names(case, render):
    head = CAMERA + padding(case['lines'])
    line = head.count('\n') + 1
    kind = 'zz' + name(case['record'])
    reject(render, head + f'{kind} 1 2 3\n', want=[f'line {line}:', kind])
    defined, missing = 'm' + name(case['material']), 'q' + name(case['material'])
    tri = ' -1 -1 -1 1 -1 -1 0 1 -1\n'
    frame(render, head + f'mat {defined} 1 0 0\ntri {defined}' + tri)
    reject(render, head + f'mat {defined} 1 0 0\ntri {missing}' + tri,
           want=[f'line {line + 1}:', missing])


# Material albedo components lie in [0, 1], and a name may be defined only once.

def gen_material(rng, index):
    if index == 0:
        return dict(red=0, green=0, blue=0, channel=0, over=0, material=0)
    if index == 1:
        return dict(red=8, green=8, blue=8, channel=2, over=10**4, material=26**2)
    return dict(red=rng.randrange(9), green=rng.randrange(9), blue=rng.randrange(9),
                channel=rng.randrange(3), over=rng.randrange(20), material=rng.randrange(26**2))


def check_material(case, render):
    mat = name(case['material'])
    parts = [eighths(min(case[c], 8)) for c in ('red', 'green', 'blue')]
    tri = f'tri {mat} -1 -1 -1 1 -1 -1 0 1 -1\nworld 1 1 1\n'
    define = lambda p: f'mat {mat} ' + ' '.join(p) + '\n'
    frame(render, CAMERA + define(parts) + tri)
    channel = case['channel'] % 3
    for bad in (f'{1 + (case["over"] + 1)/8:g}', f'-{(case["over"] + 1)/8:g}'):
        wrong = parts[:channel] + [bad] + parts[channel + 1:]
        reject(render, CAMERA + define(wrong) + tri, want=['material', mat])
    other = ['1' if p == '0' else '0' for p in parts]
    for second in (parts, other):
        reject(render, CAMERA + define(parts) + define(second) + tri, want=['material', mat])


# Light power is nonnegative per channel; area and ellipse lights need two
# nonzero, non-parallel edge vectors.

def gen_emitter(rng, index):
    if index == 0:
        return dict(kind=1, red=0, green=0, blue=0, channel=0, below=0, u=0, v=0, scale=0)
    if index == 1:
        return dict(kind=2, red=80, green=0, blue=8, channel=2, below=10**4, u=80, v=1, scale=7)
    return dict(kind=0 if index == 2 else rng.randrange(3), red=rng.randrange(40), green=rng.randrange(40),
                blue=rng.randrange(40), channel=rng.randrange(3), below=rng.randrange(40),
                u=rng.randrange(16), v=rng.randrange(16), scale=rng.randrange(8))


def check_emitter(case, render):
    kind = ('point', 'area', 'ellipse')[case['kind'] % 3]
    power = [eighths(case[c]) for c in ('red', 'green', 'blue')]
    u, v = eighths(case['u'] + 1), eighths(case['v'] + 1)

    def light(p, edges=None):
        if kind == 'point':
            return 'point 0 0 .5 ' + ' '.join(p) + '\n'
        return f'{kind} 0 0 .5 ' + (edges or f'{u} 0 0 0 {v} 0') + ' ' + ' '.join(p) + '\n'

    floor = 'mat m .5 .5 .5\ntri m -9 -9 -1 9 -9 -1 0 9 -1\n'
    frame(render, CAMERA + floor + light(power), 3, 3, 2, 2)
    channel = case['channel'] % 3
    negative = power[:channel] + [f'-{(case["below"] + 1)/8:g}'] + power[channel + 1:]
    reject(render, CAMERA + floor + light(negative), want=['intensity'])
    if kind != 'point':
        parallel = f'{u} 0 0 {eighths((case["scale"] + 1)*(case["u"] + 1))} 0 0'
        for edges in (parallel, f'0 0 0 0 {v} 0', f'{u} 0 0 0 0 0'):
            reject(render, CAMERA + floor + light(power, edges), want=['light'])


SINGLE = (('camera', 'camera 0 0 2 0 0 0 0 1 0 30'), ('hit_clamp', 'hit_clamp 1 2'),
          ('pixel_aspect', 'pixel_aspect 1'), ('film_exposure', 'film_exposure 1'),
          ('film_transparent', 'film_transparent'), ('mirror_x', 'mirror_x'),
          ('pass_alpha_threshold', 'pass_alpha_threshold .5'))


def gen_duplicate(rng, index):
    return [index % len(SINGLE), rng.randrange(3), rng.randrange(3)]


def check_duplicate(case, render):
    """A single-use record given twice is named as a duplicate on its second line, not as unknown."""
    kind, record = SINGLE[case[0] % len(SINGLE)]
    before = ['world .2 .2 .2', 'mat m 1 1 1', 'tri m 0 0 0 1 0 0 0 1 0'][:case[1] % 3]
    between = ['point 0 0 1 1 1 1', 'point 0 0 2 1 1 1'][:case[2] % 3]
    lines = ([] if kind == 'camera' else [CAMERA.strip()]) + before + [record] + between + [record]
    line = len(lines)
    err = render.reject('\n'.join(lines) + '\n', 2, 2, 1, 1, 0)
    expected = f'line {line}: duplicate {kind} record'
    if expected not in err:
        raise AssertionError(f'expected {expected!r}, got {err.strip()[-200:]!r}')


PROPERTIES = {
    'cli-ranges': (gen_cli, check_cli),
    'duplicate-records': (gen_duplicate, check_duplicate),
    'background-color': (gen_background, check_background),
    'record-arity': (gen_arity, check_arity),
    'name-resolution': (gen_names, check_names),
    'material-range': (gen_material, check_material),
    'emitter-validity': (gen_emitter, check_emitter),
}


def check_edges(render):
    """Keep the migrated rejection cases in standalone inputs checks on every backend."""
    for generate, check in PROPERTIES.values():
        for index in (0, 1):
            check(generate(random.Random(37), index), render)
