"""Bounded malformed scene generators for black-box fuzzing of the renderer CLI.

Only the public text format documented in README.md is used. Nothing here reads
renderer source, references files outside the scene, or passes extra flags.

    FUZZERS[name](rng, index) -> (scene_bytes, expect_reject)

expect_reject=True means the scene violates a documented rule and the renderer
must exit non-zero without crashing. expect_reject=False means any clean
outcome is acceptable: a clean rejection, or a PFM whose values are all finite.

Each family walks a fixed list of cases by index (systematic coverage, so a
small index range touches every family's first cases), and draws base scenes,
positions and values from rng (seed variation). Scenes stay small: textures
are at most 4x4, at most 64 triangles and 40 lights, and at most 64 KiB.

Run via the public suite, for example:

    python3 tests/blackbox.py build/br --only grammar --extended
"""

import struct

MAX_BYTES = 65536
TEX_MAX = 4

# Values: ordinary, boundary and hostile. Hostile values are only used in
# freeform families or where a documented range makes them a guaranteed reject.
EDGE_NUMBERS = ('0', '-0', '0x10', '+1', '.5', '1.', '1E3', '1', '-1', '0.5', '1e-45', '1e-38', '1e-7', '0.999',
                '1.0000001', '1e6', '1e12', '1e30', '3.4e38', '-1e30')
HOSTILE_NUMBERS = ('nan', 'NaN', 'inf', '-inf', 'infinity', '1e39', '-1e39')
NON_NUMBERS = ('abc', '1,5', '--1', '1e', '.', '+-1', '1_0', '١',
               '１', '1.2.3', 'e5', '#')
UNKNOWN_KEYWORDS = ('frob', 'Camera', 'TRI', 'tris', 'mat_', 'pointlight', 'lamp',
                    'light', 'include', 'mesh', 'texture', 'r0w', 'w0rld',
                    'caméra', 'tri​', 'tri;', '-', '0', 'emission')


def _f(x):
    return '%.6g' % x


def _j(rng, x, spread=0.1):
    """Jitter a safe value slightly."""
    return _f(x + rng.uniform(-spread, spread))


def _hex(*values):
    return ''.join(struct.pack('>f', v).hex() for v in values)


def _rgb(rng, lo=0.1, hi=0.9):
    return ' '.join(_f(rng.uniform(lo, hi)) for _ in range(3))


def _camera(rng):
    return 'camera %s %s %s 0 0 0.5 0 0 1 %s' % (
        _j(rng, 0, .5), _j(rng, -4, .5), _j(rng, 1.5, .3), _j(rng, 40, 5))


def _floor(name, extra=''):
    return ['tri %s -2 -2 0 2 -2 0 2 2 0%s' % (name, extra),
            'tri %s -2 -2 0 2 2 0 -2 2 0%s' % (name, extra)]


def _wall(name):
    return ['tri %s -2 2 0 2 2 0 2 2 2' % name, 'tri %s -2 2 0 2 2 2 -2 2 2' % name]


def _point(rng, flags=''):
    return 'point %s %s %s %s%s' % (_j(rng, 0, .5), _j(rng, -.5, .5), _j(rng, 2.5, .2),
                                     _rgb(rng, 5, 15), flags)


def _area(rng, kind='area'):
    return '%s %s %s 2.5 %s 0 0 0 %s 0 %s' % (
        kind, _j(rng, 0, .3), _j(rng, 0, .3), _j(rng, 1, .3), _j(rng, 1, .3), _rgb(rng, 20, 60))


def _spot(rng):
    return 'spot %s 0 2.5 1 0 0 0 1 0 0 0 -1 %s %s %s' % (
        _j(rng, 0, .3), _j(rng, 60, 20), _f(rng.uniform(0, 1)), _rgb(rng, 10, 30))


def _medium(rng):
    return 'medium -1 -1 0 1 1 2 %s %s %s %s' % (
        _rgb(rng, 0, .2), _rgb(rng, 0, .1), _f(rng.uniform(-.9, .9)), _f(rng.uniform(0, 2)))


UV6 = ' 0 0 1 0 0 1'
IDENTITY = ' 1 0 0 0 1 0 0 0 1'


def _tex(rng, name, w, h, enc='linear'):
    lines = ['tex %s %d %d %s' % (name, w, h, enc)]
    for _ in range(h):
        lines.append('row ' + _hex(*(rng.random() for _ in range(3 * w))))
    return lines


def _normal_suffix(tex='nm', filt='linear', strength='1'):
    return (' normal %s %s%s %s' % (tex, filt, UV6, strength) + ' 1 0 0 1' * 3
            + ' 0 0 1' * 3 + IDENTITY)


def _object_normal_suffix(tex='nm', filt='closest'):
    return ' object_normal %s %s%s 1 0.5 1' % (tex, filt, UV6) + ' 0 0 1' * 3 + IDENTITY


def _bump_suffix(strength='1', detail='2'):
    return (' bump %s 0.1 1 %s 0.5' % (strength, detail) + ' 0 0 0 1 0 0 0 1 0' + IDENTITY)


# Base scenes. Each is a list of lines that renders without error. Scenes
# marked 'tex' contain textures; byte-level families avoid them so a mutated
# digit cannot turn a 2x2 texture into a huge declared allocation.

def _scene_lambert(rng):
    return ([_camera(rng), 'world %s' % _rgb(rng, 0, .2), 'mat a %s' % _rgb(rng),
             'mat b %s' % _rgb(rng)] + _floor('a') + _wall('b') + [_point(rng)])


def _scene_principled(rng):
    ms = ' multiscatter' if rng.random() < .5 else ''
    return ([_camera(rng), 'mat p %s principled %s %s%s' % (
        _rgb(rng), _f(rng.random()), _f(rng.random()), ms), 'mat d %s' % _rgb(rng)]
        + _floor('p') + _wall('d') + [_point(rng), _area(rng)])


def _scene_glass(rng):
    pr = ' principled' if rng.random() < .5 else ''
    return ([_camera(rng), 'world 0.05 0.05 0.05', 'mat g 0.9 0.9 0.9 glass %s%s' % (
        _j(rng, 1.5, .3), pr), 'mat d %s' % _rgb(rng)] + _floor('d')
        + ['tri g -1 0 0.2 1 0 0.2 0 0 1.5 n 0 -1 0 0 -1 0 0 -1 0',
           'tri g 1 0 0.2 -1 0 0.2 0 0 1.5'] + [_point(rng, ' radius 0.1'), _area(rng, 'ellipse')])


def _scene_lights(rng):
    return ([_camera(rng), 'mat a %s' % _rgb(rng)] + _floor('a') + _wall('a')
            + [_spot(rng), _area(rng), _area(rng, 'ellipse'),
               _point(rng, ' noglossy notransmission novolume')])


def _scene_medium(rng):
    return ([_camera(rng), 'mat a %s' % _rgb(rng)] + _floor('a')
            + [_medium(rng), _point(rng), _spot(rng)])


def _scene_emission(rng):
    return ([_camera(rng), 'mat a %s' % _rgb(rng), 'mat e 0 0 0 emission %s' % _rgb(rng, 1, 8),
             'mat po 1 1 1 portal 0 0 0.01 noshadow']
            + _floor('a') + ['tri e -1 1.5 0.5 1 1.5 0.5 0 1.5 1.5',
                             'tri po -0.5 -1 0.1 0.5 -1 0.1 0 -1 0.8'])


def _scene_clamp(rng):
    mode = rng.choice(('', ' uniform', ' tree'))
    return ([_camera(rng), 'hit_clamp %s %s%s' % (_j(rng, 5, 1), _j(rng, 2, 1), mode),
             'mat a %s' % _rgb(rng)] + _floor('a') + _wall('a') + [_point(rng), _point(rng)])


def _scene_texture(rng):
    w, h = rng.randint(1, 2), rng.randint(1, 2)
    return ([_camera(rng)] + _tex(rng, 't', w, h, rng.choice(('srgb', 'linear')))
            + _tex(rng, 'nm', 2, 2) + [
                'mat p %s principled 0.3 0.4' % _rgb(rng),
                'mat pb %s principled 0 0.5 emission 1 1 1 blue 0 1 0 4 1' % _rgb(rng),
                'mat ie 0 0 0 image_emission 2 0.5 0',
                'mat a %s' % _rgb(rng)]
            + _floor('p', ' uv t linear' + UV6 + ' mr nm closest' + UV6 + _normal_suffix())
            + ['tri a -2 2 0 2 2 0 2 2 2 uv t linear_extend' + UV6 + _bump_suffix(),
               'tri a -2 2 0 2 2 2 -2 2 2' + _object_normal_suffix(),
               'tri pb -1 1.5 0.5 1 1.5 0.5 0 1.5 1.5 mr nm linear' + UV6,
               'tri ie -1 1.4 0.5 1 1.4 0.5 0 1.4 1.5 uv t closest' + UV6,
               _point(rng)])


SCENES = (_scene_lambert, _scene_principled, _scene_glass, _scene_lights,
          _scene_medium, _scene_emission, _scene_clamp, _scene_texture)
SAFE_BYTE_SCENES = SCENES[:-1]  # no tex records


def _base(rng, pool=SCENES):
    return rng.choice(pool)(rng)


def _encode(lines, rng=None):
    text = '\n'.join(lines) + '\n'
    data = text.encode('utf-8', 'surrogatepass')
    return data[:MAX_BYTES]


def _insert(rng, lines, record, after_camera=True):
    """Insert record at a random position (after line 0 so the camera stays first
    unless requested otherwise)."""
    lo = 1 if after_camera else 0
    pos = rng.randint(lo, len(lines))
    return lines[:pos] + [record] + lines[pos:]


def _append(lines, record):
    """Triangles go last so their material and texture are already declared."""
    return lines + [record]


def _replace_first(lines, prefix, record):
    for i, line in enumerate(lines):
        if line.split(' ', 1)[0] == prefix:
            return lines[:i] + [record] + lines[i + 1:]
    raise ValueError(prefix)


def _pick_line(rng, lines, keywords):
    choices = [i for i, line in enumerate(lines) if line.split(' ', 1)[0] in keywords]
    return rng.choice(choices)


# ---------------------------------------------------------------------------
# Guaranteed rejection families.

def _keyword_cases():
    def unknown(rng):
        lines = _base(rng)
        word = rng.choice(UNKNOWN_KEYWORDS)
        return _insert(rng, lines, '%s %s' % (word, ' '.join(rng.choice(EDGE_NUMBERS)
                                                             for _ in range(rng.randint(0, 6)))))

    def rename(rng):
        lines = _base(rng)
        i = rng.randrange(len(lines))
        head, _, rest = lines[i].partition(' ')
        word = rng.choice(UNKNOWN_KEYWORDS)
        while word == head:
            word = 'frob'
        return lines[:i] + [word + ' ' + rest] + lines[i + 1:]

    def case_swap(rng):
        lines = _base(rng)
        i = rng.randrange(len(lines))
        head, _, rest = lines[i].partition(' ')
        return lines[:i] + [head.upper() + ' ' + rest] + lines[i + 1:]

    def glued(rng):
        # Keyword fused to its first argument.
        lines = _base(rng)
        i = rng.randrange(len(lines))
        head, _, rest = lines[i].partition(' ')
        return lines[:i] + [head + rest] + lines[i + 1:]

    def bad_light_flag(rng):
        lines = _base(rng, (_scene_lambert, _scene_lights))
        i = _pick_line(rng, lines, ('point', 'area', 'ellipse'))
        return lines[:i] + [lines[i] + ' ' + rng.choice(('noshadow', 'glossy', 'novol', 'radius'))] + lines[i + 1:]

    def bad_mat_word(rng):
        lines = _base(rng, (_scene_lambert,))
        word = rng.choice(('metal', 'principal', 'glas', 'emissive', 'portal', 'image_emission'))
        return _replace_first(lines, 'mat', 'mat a 0.5 0.5 0.5 ' + word)

    def bad_clamp_mode(rng):
        lines = _base(rng, (_scene_lambert,))
        return _insert(rng, lines, 'hit_clamp 1 1 ' + rng.choice(('Uniform', 'trees', 'both', '1', 'tree tree')))

    def stray_row(rng):
        lines = _base(rng, (_scene_lambert, _scene_medium))
        return _insert(rng, lines, 'row ' + _hex(.5, .5, .5))

    return [unknown, rename, case_swap, glued, bad_light_flag, bad_mat_word,
            bad_clamp_mode, stray_row]


CORE_ARITY = {'camera': 11, 'world': 4, 'point': 7, 'spot': 18, 'area': 13,
              'ellipse': 13, 'medium': 15, 'hit_clamp': 3, 'tex': 5, 'tri': 11}


def _arity_cases():
    def truncate(rng):
        lines = _base(rng)
        i = _pick_line(rng, lines, tuple(CORE_ARITY))
        toks = lines[i].split()
        n = CORE_ARITY[toks[0]]
        keep = rng.randint(1, n - 1)
        return lines[:i] + [' '.join(toks[:keep])] + lines[i + 1:]

    def truncate_mat(rng):
        lines = _base(rng, (_scene_lambert, _scene_principled))
        i = _pick_line(rng, lines, ('mat',))
        toks = lines[i].split()
        return lines[:i] + [' '.join(toks[:rng.randint(1, 4)])] + lines[i + 1:]

    def extra_number(rng):
        lines = _base(rng)
        i = _pick_line(rng, lines, ('camera', 'world', 'medium', 'spot', 'hit_clamp', 'tex'))
        if lines[i].startswith('hit_clamp') and len(lines[i].split()) > 3:
            lines[i] = ' '.join(lines[i].split()[:3])
        return lines[:i] + [lines[i] + ' ' + rng.choice(('0', '1', '7', '0.5'))] + lines[i + 1:]

    def non_number(rng):
        lines = _base(rng)
        i = _pick_line(rng, lines, tuple(CORE_ARITY))
        toks = lines[i].split()
        n = CORE_ARITY[toks[0]]
        first = 2 if toks[0] in ('tri', 'tex') else 1
        if toks[0] == 'tex':
            n = 4
        j = rng.randint(first, n - 1)
        toks[j] = rng.choice(NON_NUMBERS)
        return lines[:i] + [' '.join(toks)] + lines[i + 1:]

    def mat_non_number(rng):
        lines = _base(rng, (_scene_lambert,))
        i = _pick_line(rng, lines, ('mat',))
        toks = lines[i].split()
        toks[rng.randint(2, 4)] = rng.choice(NON_NUMBERS)
        return lines[:i] + [' '.join(toks)] + lines[i + 1:]

    def truncate_suffix(rng):
        lines = _base(rng, (_scene_texture,))
        suffix = rng.choice(('n', 'uv', 'mr', 'normal', 'object_normal', 'bump'))
        full = {'n': 9, 'uv': 8, 'mr': 8, 'normal': 8 + 1 + 12 + 9 + 9,
                'object_normal': 8 + 3 + 9 + 9, 'bump': 5 + 18}[suffix]
        groups = {'n': ' n 0 0 1 0 0 1 0 0 1', 'uv': ' uv t linear' + UV6,
                  'mr': ' mr nm linear' + UV6, 'normal': _normal_suffix(),
                  'object_normal': _object_normal_suffix(), 'bump': _bump_suffix()}
        toks = groups[suffix].split()
        assert len(toks) == full + 1, suffix
        keep = rng.randint(1, full)  # keep the keyword plus some, never all
        mat = 'p' if suffix == 'mr' else 'a'
        tri = 'tri %s -1 -1 0.01 1 -1 0.01 0 1 0.01 ' % mat + ' '.join(toks[:keep])
        return _append(lines, tri)

    def point_numeric_tail(rng):
        lines = _base(rng, (_scene_lambert,))
        i = _pick_line(rng, lines, ('point',))
        return lines[:i] + [lines[i] + ' ' + rng.choice(('1', 'radius', 'radius x', '0 0'))] + lines[i + 1:]

    def empty_names(rng):
        lines = _base(rng, (_scene_lambert,))
        return _insert(rng, lines, rng.choice(('mat', 'tri', 'tex', 'camera', 'point')))

    return [truncate, truncate_mat, extra_number, non_number, mat_non_number,
            truncate_suffix, point_numeric_tail, empty_names]


def _range_cases():
    """Each entry violates a range stated in README.md."""
    def val(rng, choices):
        return rng.choice(choices)

    def reflectance(rng):
        lines = _base(rng, (_scene_lambert,))
        rgb = ['0.5', '0.5', '0.5']
        rgb[rng.randrange(3)] = val(rng, ('1.0001', '2', '-0.001', '-1', 'nan', 'inf', '1e30'))
        return _replace_first(lines, 'mat', 'mat a ' + ' '.join(rgb))

    def principled_params(rng):
        lines = _base(rng, (_scene_principled,))
        mr = ['0.5', '0.5']
        mr[rng.randrange(2)] = val(rng, ('1.5', '-0.1', 'nan', 'inf'))
        return _replace_first(lines, 'mat', 'mat p 0.5 0.5 0.5 principled ' + ' '.join(mr))

    def glass_ior(rng):
        lines = _base(rng, (_scene_glass,))
        return _replace_first(lines, 'mat', 'mat g 0.9 0.9 0.9 glass ' + val(
            rng, ('0.09', '0', '-1.5', '10.01', '100', 'nan', 'inf')))

    def spot_cone(rng):
        lines = _base(rng, (_scene_lights,))
        angle, blend = '60', '0.2'
        if rng.random() < .5:
            angle = val(rng, ('0', '-10', '180.01', '360', 'nan'))
        else:
            blend = val(rng, ('-0.01', '1.01', '5', 'nan'))
        return _replace_first(lines, 'spot', 'spot 0 0 2.5 1 0 0 0 1 0 0 0 -1 %s %s 10 10 10' % (angle, blend))

    def spot_singular(rng):
        lines = _base(rng, (_scene_lights,))
        axes = rng.choice(('1 0 0 1 0 0 0 0 -1', '0 0 0 0 1 0 0 0 -1', '1 0 0 0 1 0 1 1 0',
                           '1 0 0 0 1e-7 0 0 0 -1'))
        return _replace_first(lines, 'spot', 'spot 0 0 2.5 %s 60 0.2 10 10 10' % axes)

    def clamp_limits(rng):
        lines = _base(rng, (_scene_lambert,))
        a = ['1', '1']
        a[rng.randrange(2)] = val(rng, ('-1', '1e13', 'nan', 'inf', '-0.001'))
        return _insert(rng, lines, 'hit_clamp ' + ' '.join(a))

    def medium_box(rng):
        lines = _base(rng, (_scene_medium,))
        f = '-1 -1 0 1 1 2 0.1 0.1 0.1 0.05 0.05 0.05 0.3 0'.split()
        kind = rng.randrange(5)
        if kind == 0:   # min >= max on an axis
            ax = rng.randrange(3)
            f[ax], f[ax + 3] = f[ax + 3], f[ax] if rng.random() < .5 else f[ax + 3]
        elif kind == 1:
            f[rng.randrange(6)] = val(rng, ('1e31', '-1e31', 'nan', 'inf'))
        elif kind == 2:
            f[6 + rng.randrange(6)] = val(rng, ('-0.1', '1e13', 'nan', 'inf'))
        elif kind == 3:
            f[12] = val(rng, ('0.9991', '-1', '1', 'nan'))
        else:
            f[13] = val(rng, ('-0.1', '1e7', 'nan'))
        return _replace_first(lines, 'medium', 'medium ' + ' '.join(f))

    def too_many_media(rng):
        lines = _base(rng, (_scene_medium,))
        for _ in range(17 + rng.randrange(3)):
            lines = _insert(rng, lines, _medium(rng))
        return lines

    def emission_range(rng):
        lines = _base(rng, (_scene_emission,))
        e = ['1', '1', '1']
        e[rng.randrange(3)] = val(rng, ('-1', '1.1e12', 'nan', 'inf'))
        return _replace_first(lines, 'mat', 'mat a 0.5 0.5 0.5 emission ' + ' '.join(e))

    def blue_map(rng):
        lines = _base(rng, (_scene_texture,))
        bad = val(rng, ('0 1e-7 0 4 1', '0 1 0 4 2', '0 1 -1 4 1', '0 1 0 2e12 1', '0 0 0 4 0'))
        return [l if not l.startswith('mat pb ') else
                'mat pb 0.5 0.5 0.5 principled 0 0.5 emission 1 1 1 blue ' + bad for l in lines]

    def bump_strength(rng):
        lines = _base(rng, (_scene_texture,))
        tri = 'tri a -1 -1 0.01 1 -1 0.01 0 1 0.01' + _bump_suffix(
            strength=val(rng, ('0', '-1', '1.1e12', 'nan', 'inf')))
        return _append(lines, tri)

    def bump_positions(rng):
        lines = _base(rng, (_scene_texture,))
        toks = _bump_suffix().split()
        toks[6 + rng.randrange(18)] = val(rng, ('1e31', '-1e31', 'nan', 'inf'))
        return _append(lines, 'tri a -1 -1 0.01 1 -1 0.01 0 1 0.01 ' + ' '.join(toks))

    def negative_light(rng):
        lines = _base(rng, (_scene_lights,))
        i = _pick_line(rng, lines, ('point', 'area', 'ellipse', 'spot'))
        toks = lines[i].split()
        n = CORE_ARITY[toks[0]]
        toks[n - 1 - rng.randrange(3)] = val(rng, ('-1', '-0.001', 'nan', '-inf'))
        return lines[:i] + [' '.join(toks)] + lines[i + 1:]

    def zero_normals(rng):
        lines = _base(rng, (_scene_lambert,))
        n = ['0 0 1', '0 0 1', '0 0 1']
        n[rng.randrange(3)] = val(rng, ('0 0 0', 'nan 0 1', '0 inf 0'))
        return _append(lines, 'tri a -1 -1 0.01 1 -1 0.01 0 1 0.01 n ' + ' '.join(n))

    return [reflectance, principled_params, glass_ior, spot_cone, spot_singular,
            clamp_limits, medium_box, too_many_media, emission_range, blue_map,
            bump_strength, bump_positions, negative_light, zero_normals]


def _reference_cases():
    def undeclared_mat(rng):
        lines = _base(rng)
        return _append(lines, 'tri %s -1 -1 0.01 1 -1 0.01 0 1 0.01' % rng.choice(
            ('zz', 'A', 'aa', 'mat', '0', 'a.001')))

    def mat_after_tri(rng):
        lines = _base(rng, (_scene_lambert,))
        mats = [l for l in lines if l.startswith('mat ')]
        rest = [l for l in lines if not l.startswith('mat ')]
        return rest + mats

    def undeclared_tex(rng):
        lines = _base(rng, (_scene_lambert, _scene_principled))
        mat = 'p' if any(l.startswith('mat p ') for l in lines) else 'a'
        suffix = rng.choice((' uv q linear' + UV6, ' mr q linear' + UV6 if mat == 'p' else ' uv q closest' + UV6,
                             _normal_suffix(tex='q'), _object_normal_suffix(tex='q')))
        return _append(lines, 'tri %s -1 -1 0.01 1 -1 0.01 0 1 0.01%s' % (mat, suffix))

    def tex_after_use(rng):
        lines = _base(rng, (_scene_texture,))
        texblock = [l for l in lines if l.startswith(('tex ', 'row '))]
        rest = [l for l in lines if not l.startswith(('tex ', 'row '))]
        return rest + texblock

    def bad_filter(rng):
        lines = _base(rng, (_scene_texture,))
        filt = rng.choice(('nearest', 'bilinear', 'linear_repeat', 'extend', 'Linear',
                           'overlay_overlay_linear', 'closest_extend_extend'))
        return _append(lines, 'tri a -1 -1 0.01 1 -1 0.01 0 1 0.01 uv t %s%s' % (filt, UV6))

    def normal_map_overlay(rng):
        lines = _base(rng, (_scene_texture,))
        return _append(lines, 'tri a -1 -1 0.01 1 -1 0.01 0 1 0.01'
                       + _normal_suffix(filt='overlay_linear'))

    def duplicate_clamp(rng):
        lines = _base(rng, (_scene_lambert,))
        lines = _insert(rng, lines, 'hit_clamp 1 1')
        return _insert(rng, lines, 'hit_clamp 2 2')

    def tree_three_lights(rng):
        lines = _base(rng, (_scene_lambert,))
        lines = _insert(rng, lines, 'hit_clamp 1 1 tree')
        for _ in range(2 + rng.randrange(3)):
            lines.append(_point(rng))
        return lines

    def clamp_suffix_ineligible(rng):
        lines = _base(rng, (_scene_lambert,))
        mode = rng.choice(('uniform', 'tree'))
        lines = _insert(rng, lines, 'hit_clamp 1 1 ' + mode)
        bad = rng.randrange(6)
        if bad == 0:
            lines.append(_area(rng))
        elif bad == 1:
            lines.append(_spot(rng))
        elif bad == 2:
            lines = _replace_first(lines, 'world', 'world 0.1 0 0')
        elif bad == 3:
            lines = _replace_first(lines, 'mat', 'mat a 0.5 0.5 0.5 emission 1 1 1')
        elif bad == 4:
            lines.append(_medium(rng))
        else:
            lines = _replace_first(lines, 'point', 'point 0 0 2.5 10 10 10 radius 0.1')
        return lines

    def mr_on_lambert(rng):
        lines = _base(rng, (_scene_texture,))
        return _append(lines, 'tri a -1 -1 0.01 1 -1 0.01 0 1 0.01 mr nm linear' + UV6)

    def blue_on_lambert(rng):
        lines = _base(rng, (_scene_lambert,))
        return _replace_first(lines, 'mat', 'mat a 0.5 0.5 0.5 emission 1 1 1 blue 0 1 0 4 1')

    def image_emission_no_uv(rng):
        lines = _base(rng, (_scene_texture,))
        return _append(lines, 'tri ie -1 -1 0.01 1 -1 0.01 0 1 0.01')

    def suffix_order(rng):
        lines = _base(rng, (_scene_texture,))
        order = rng.choice((
            ' uv t linear' + UV6 + ' n 0 0 1 0 0 1 0 0 1',
            _bump_suffix() + ' uv t linear' + UV6,
            _bump_suffix() + _normal_suffix(),
            ' mr nm linear' + UV6 + ' uv t linear' + UV6,
            _normal_suffix() + _object_normal_suffix(),
            _normal_suffix() + ' mr nm linear' + UV6,
            ' uv t linear' + UV6 + ' uv t linear' + UV6,
            _bump_suffix() + _bump_suffix()))
        return _append(lines, 'tri p -1 -1 0.01 1 -1 0.01 0 1 0.01' + order)

    def no_camera(rng):
        lines = _base(rng)
        return [l for l in lines if not l.startswith('camera ')]

    return [undeclared_mat, mat_after_tri, undeclared_tex, tex_after_use, bad_filter,
            normal_map_overlay, duplicate_clamp, tree_three_lights, clamp_suffix_ineligible,
            mr_on_lambert, blue_on_lambert, image_emission_no_uv, suffix_order, no_camera]


def _texture_scene(rng, texlines):
    lines = _scene_lambert(rng)
    lines = lines[:1] + texlines + lines[1:]
    lines.append('tri a -1 -1 0.01 1 -1 0.01 0 1 0.01 uv t linear' + UV6)
    return lines


def _interleaved_rows(rng):
    # Freeform: README does not say whether rows must be contiguous.
    w, h = rng.randint(1, TEX_MAX), rng.randint(2, TEX_MAX)
    t = _tex(rng, 't', w, h)
    pos = rng.randint(2, len(t) - 1)
    t = t[:pos] + [rng.choice(('mat zz 0.5 0.5 0.5', 'world 0 0 0', '# c', ''))] + t[pos:]
    return _texture_scene(rng, t)


def _texture_cases():
    scene = _texture_scene

    def dims(rng):
        return rng.randint(1, TEX_MAX), rng.randint(1, TEX_MAX)

    def rows_short(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, max(h, 2))
        return scene(rng, t[:-rng.randint(1, len(t) - 1)])

    def rows_long(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        return scene(rng, t + ['row ' + _hex(*([.5] * 3 * w))] * rng.randint(1, 3))

    def hex_length(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        r = 1 + rng.randrange(h)
        body = t[r][4:]
        cut = rng.choice((-1, -7, -8, -24, 1, 8))
        body = body[:cut] if cut < 0 else body + 'a' * cut
        t[r] = 'row ' + body
        return scene(rng, t)

    def hex_chars(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        r = 1 + rng.randrange(h)
        body = list(t[r][4:])
        body[rng.randrange(len(body))] = rng.choice('gxGZ- .+_é')
        t[r] = 'row ' + ''.join(body)
        return scene(rng, t)

    def texel_range(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        r = 1 + rng.randrange(h)
        vals = [.5] * (3 * w)
        bits = rng.choice(('3f800001', '40000000', 'bf800000', '80000001', '7f800000',
                           'ff800000', '7fc00000', 'ffffffff', '7f7fffff'))
        k = rng.randrange(3 * w)
        hexes = [_hex(v) for v in vals]
        hexes[k] = bits
        t[r] = 'row ' + ''.join(hexes)
        return scene(rng, t)

    def encoding(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        t[0] = 'tex t %d %d %s' % (w, h, rng.choice(('sRGB', 'raw', 'noncolor', 'srgb_linear', '')))
        return scene(rng, t)

    def bad_dims(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        bad_w, bad_h = rng.choice((('0', h), (w, '0'), ('-1', h), ('2.5', h), (w, 'nan'),
                                   ('1e1', h)))
        t[0] = 'tex t %s %s linear' % (bad_w, bad_h)
        return scene(rng, t)

    def mismatched_dims(rng):
        # Rows encode one more or one fewer pixel than declared width.
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        r = 1 + rng.randrange(h)
        t[r] = 'row ' + _hex(*([.5] * 3 * (w + rng.choice((-1, 1)) if w > 1 else 3 * (w + 1))))
        return scene(rng, t)


    def bad_run(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        count = rng.choice(('0000', 'zzzz', f'{w+1:04x}', f'{w-1:04x}'))
        t[rng.randint(1, h)] = 'row_rle ' + count + _hex(.5, .5, .5)
        return scene(rng, t)

    def duplicate_id(rng):
        w, h = dims(rng)
        return scene(rng, _tex(rng, 't', w, h) + _tex(rng, 't', w, h))

    def row_split(rng):
        w, h = dims(rng)
        t = _tex(rng, 't', w, h)
        r = 1 + rng.randrange(h)
        body = t[r][4:]
        k = 8 * rng.randint(1, max(1, len(body) // 8 - 1))
        t[r] = 'row ' + body[:k] + ' ' + body[k:]
        return scene(rng, t)

    return [rows_short, rows_long, hex_length, hex_chars, texel_range, encoding,
            bad_dims, mismatched_dims, duplicate_id, row_split, bad_run]


# ---------------------------------------------------------------------------
# Freeform families: clean rejection or a finite PFM are both acceptable.

def _suffix_cases():
    groups = {
        'n': lambda rng: ' n ' + ' '.join(rng.choice(('0 0 1', '0 0.6 0.8', '1 0 0', '0 0 -1'))
                                          for _ in range(3)),
        'uv': lambda rng: ' uv t %s%s' % (rng.choice(('linear', 'closest', 'linear_extend',
                                                       'closest_extend')), _uvs(rng)),
        'overlay': lambda rng: ' uv t overlay_%s%s %s %d %s' % (
            rng.choice(('linear', 'closest_extend')), _uvs(rng), _f(rng.random()),
            rng.randint(0, 8), _f(rng.random())) + ' ' + ' '.join(_f(rng.uniform(-3, 3)) for _ in range(9)),
        'mr': lambda rng: ' mr nm %s%s' % (rng.choice(('linear', 'closest')), _uvs(rng)),
        'normal': lambda rng: _normal_suffix(strength=_f(rng.uniform(0, 3))),
        'object_normal': lambda rng: _object_normal_suffix(),
        'bump': lambda rng: _bump_suffix(strength=_f(rng.uniform(.01, 5)), detail=str(rng.randint(0, 8))),
    }
    order = ('n', 'uv', 'overlay', 'mr', 'normal', 'object_normal', 'bump')

    def _tri(rng, mat, names):
        return 'tri %s %s%s' % (mat, ' '.join(_f(rng.uniform(-2, 2)) for _ in range(9)),
                                ''.join(groups[n](rng) for n in names))

    def ordered(rng):
        names = [n for n in order if rng.random() < .5]
        if 'uv' in names and 'overlay' in names:
            names.remove('overlay')
        if 'normal' in names and 'object_normal' in names:
            names.remove('object_normal')
        return _append(_scene_texture(rng), _tri(rng, rng.choice(('p', 'a', 'pb', 'ie')), names))

    def shuffled(rng):
        names = rng.sample(order, rng.randint(1, len(order)))
        return _append(_scene_texture(rng), _tri(rng, rng.choice(('p', 'a')), names))

    def token_dropped(rng):
        names = [n for n in order if rng.random() < .4] or ['uv']
        toks = _tri(rng, 'p', names).split()
        if len(toks) > 11:
            del toks[rng.randrange(11, len(toks))]
        return _append(_scene_texture(rng), ' '.join(toks))

    def token_duplicated(rng):
        names = [n for n in order if rng.random() < .4] or ['bump']
        toks = _tri(rng, 'p', names).split()
        k = rng.randrange(1, len(toks))
        toks.insert(k, toks[k])
        return _append(_scene_texture(rng), ' '.join(toks))

    def edge_values(rng):
        names = [n for n in order if rng.random() < .5] or ['n']
        toks = _tri(rng, 'p', names).split()
        for _ in range(rng.randint(1, 4)):
            k = rng.randrange(2, len(toks))
            if _is_number(toks[k]):
                toks[k] = rng.choice(EDGE_NUMBERS + HOSTILE_NUMBERS)
        return _append(_scene_texture(rng), ' '.join(toks))

    def light_flags(rng):
        lines = _scene_lights(rng)
        flags = ('noglossy', 'notransmission', 'novolume', 'radius 0.1', 'radius 0', 'radius -1',
                 'noshadow', 'radius')
        i = _pick_line(rng, lines, ('point', 'area', 'ellipse', 'spot'))
        extra = ' '.join(rng.choice(flags) for _ in range(rng.randint(1, 4)))
        return lines[:i] + [lines[i] + ' ' + extra] + lines[i + 1:]

    def mat_words(rng):
        lines = _scene_texture(rng)
        words = ('principled 0.5 0.5', 'multiscatter', 'glass 1.5', 'portal 0 0 0', 'noshadow',
                 'emission 1 1 1', 'blue 0 1 0 1 0', 'image_emission 1 0 0', 'principled')
        rec = 'mat a %s %s' % (_rgb(rng), ' '.join(rng.choice(words) for _ in range(rng.randint(1, 4))))
        return [rec if l.startswith('mat a ') else l for l in lines]

    def degenerate_geometry(rng):
        lines = _scene_lambert(rng)
        p = ['0 0 0.5', '0 0 0.5', '0 0 0.5']
        kind = rng.randrange(4)
        if kind == 1:
            p = ['0 0 0.5', '1 0 0.5', '2 0 0.5']   # collinear
        elif kind == 2:
            p = ['0 0 0.5', '1e-30 0 0.5', '0 1e-30 0.5']
        elif kind == 3:
            p = ['-1e4 0 0.5', '1e4 0 0.5', '0 1e4 0.5']
        n = ' n 0 0 1 0 0 1 0 0 1' if rng.random() < .5 else ''
        return _append(lines, 'tri a %s%s' % (' '.join(p), n))

    return [ordered, shuffled, token_dropped, token_duplicated, edge_values, light_flags,
            mat_words, degenerate_geometry] + [_interleaved_rows]


def _uvs(rng):
    return ''.join(' ' + _f(rng.uniform(-3, 3)) for _ in range(6))


def _is_number(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _mutate_bytes(rng, data, kind):
    b = bytearray(data)
    n = len(b)
    if kind == 'bitflip':
        for _ in range(rng.randint(1, 8)):
            i = rng.randrange(n)
            b[i] ^= 1 << rng.randrange(8)
    elif kind == 'delete':
        i = rng.randrange(n)
        del b[i:i + rng.randint(1, 16)]
    elif kind == 'insert':
        i = rng.randrange(n + 1)
        b[i:i] = bytes(rng.choice(b' \t\n\r#.-+e0123456789') for _ in range(rng.randint(1, 8)))
    elif kind == 'duplicate_span':
        i = rng.randrange(n)
        span = b[i:i + rng.randint(1, 64)]
        j = rng.randrange(n + 1)
        b[j:j] = span
    elif kind == 'truncate':
        del b[rng.randrange(n):]
    elif kind == 'nul':
        b[rng.randrange(n)] = 0
    elif kind == 'invalid_utf8':
        i = rng.randrange(n + 1)
        b[i:i] = rng.choice((b'\xff', b'\xc3', b'\xe2\x80', b'\xed\xa0\x80', b'\xf4\x90\x80\x80', b'\x80'))
    elif kind == 'line_endings':
        b = bytearray(bytes(b).replace(b'\n', rng.choice((b'\r\n', b'\r', b'\n\n', b'\x0b', b'\x0c'))))
    elif kind == 'whitespace':
        ws = rng.choice((b'\t', b'  ', b'\xc2\xa0', b'\xe3\x80\x80', b'\x0b'))
        b = bytearray(bytes(b).replace(b' ', ws, rng.randint(1, 20)))
    elif kind == 'bom':
        b[0:0] = rng.choice((b'\xef\xbb\xbf', b'\xff\xfe', b'\xfe\xff'))
    elif kind == 'comment':
        i = rng.randrange(n + 1)
        b[i:i] = rng.choice((b'#', b' # x', b'#\n', b'\n#'))
    elif kind == 'long_line':
        b += b'# ' + b'x' * rng.randint(1000, 30000) + b'\n'
    elif kind == 'long_record':
        b += b'tri a ' + b' '.join(b'0' for _ in range(rng.randint(12, 4000))) + b'\n'
    elif kind == 'digit_swap':
        digits = [i for i, c in enumerate(b) if 48 <= c <= 57]
        for _ in range(rng.randint(1, 6)):
            b[rng.choice(digits)] = rng.randint(48, 57)
    elif kind == 'line_shuffle':
        lines = bytes(b).split(b'\n')
        rng.shuffle(lines)
        b = bytearray(b'\n'.join(lines))
    elif kind == 'empty':
        b = bytearray(rng.choice((b'', b'\n', b' ', b'#', b'\x00', b'\n' * 100)))
    return bytes(b[:MAX_BYTES])


BYTE_KINDS = ('bitflip', 'delete', 'insert', 'duplicate_span', 'truncate', 'nul',
              'invalid_utf8', 'line_endings', 'whitespace', 'bom', 'comment', 'long_line',
              'long_record', 'digit_swap', 'line_shuffle', 'empty')


def _byte_cases():
    def make(kind):
        def case(rng):
            data = _encode(_base(rng, SAFE_BYTE_SCENES))
            data = _mutate_bytes(rng, data, kind)
            if rng.random() < .25:  # occasionally stack a second mutation
                data = _mutate_bytes(rng, data, rng.choice(BYTE_KINDS[:7])) if data else data
            return data
        case.__name__ = kind
        return case
    return [make(k) for k in BYTE_KINDS]


def _grammar_cases():
    """Random scenes built from the documented record grammar with edge values."""
    # These mutations may render. Keep finite radiance in the PFM domain.
    # A finite CPU world of 1e39 legitimately converts to float32 +inf.
    # Exercise extreme exponents on fields with guaranteed rejection instead.
    bounded = tuple(v for v in EDGE_NUMBERS if v not in ('1e30', '3.4e38', '-1e30'))
    nonfinite = ('nan', 'NaN', 'inf', '-inf', 'infinity')

    def num(rng, lo, hi, hostile=0.08):
        r = rng.random()
        if r < hostile:
            return rng.choice(nonfinite)
        if r < hostile + .15:
            return rng.choice(bounded)
        return _f(rng.uniform(lo, hi))

    def unit(rng):
        return num(rng, 0, 1)

    def record(rng, mats, texes):
        kind = rng.choice(('tri', 'tri', 'tri', 'tri', 'point', 'spot', 'area', 'ellipse',
                           'medium', 'world', 'mat', 'hit_clamp', 'comment'))
        if kind == 'tri':
            s = 'tri %s %s' % (rng.choice(mats), ' '.join(num(rng, -3, 3) for _ in range(9)))
            if rng.random() < .3:
                s += ' n ' + ' '.join(num(rng, -1, 1) for _ in range(9))
            if texes and rng.random() < .3:
                s += ' uv %s %s %s' % (rng.choice(texes), rng.choice(('linear', 'closest_extend')),
                                       ' '.join(num(rng, -2, 2) for _ in range(6)))
            return s
        if kind == 'point':
            s = 'point %s %s' % (' '.join(num(rng, -3, 3) for _ in range(3)),
                                 ' '.join(num(rng, 0, 30) for _ in range(3)))
            return s + (' radius ' + num(rng, 0, 0.5) if rng.random() < .2 else '')
        if kind == 'spot':
            return 'spot %s %s %s %s %s' % (' '.join(num(rng, -3, 3) for _ in range(3)),
                                            ' '.join(num(rng, -1, 1) for _ in range(9)),
                                            num(rng, 1, 180), unit(rng),
                                            ' '.join(num(rng, 0, 30) for _ in range(3)))
        if kind in ('area', 'ellipse'):
            return '%s %s %s' % (kind, ' '.join(num(rng, -2, 2) for _ in range(9)),
                                 ' '.join(num(rng, 0, 80) for _ in range(3)))
        if kind == 'medium':
            lo = [rng.uniform(-2, 1) for _ in range(3)]
            return 'medium %s %s %s %s %s %s' % (
                ' '.join(_f(x) for x in lo), ' '.join(_f(x + rng.uniform(1e-6, 3)) for x in lo),
                ' '.join(num(rng, 0, .5) for _ in range(3)), ' '.join(num(rng, 0, .5) for _ in range(3)),
                num(rng, -.99, .99), num(rng, 0, 3))
        if kind == 'world':
            return 'world ' + ' '.join(num(rng, 0, 1) for _ in range(3))
        if kind == 'mat':
            name = 'm%d' % len(mats)
            mats.append(name)
            rgb = ' '.join(unit(rng) for _ in range(3))
            form = rng.randrange(6)
            if form == 1:
                return 'mat %s %s principled %s %s%s' % (name, rgb, unit(rng), unit(rng),
                                                         ' multiscatter' if rng.random() < .5 else '')
            if form == 2:
                return 'mat %s %s glass %s' % (name, rgb, num(rng, .1, 10))
            if form == 3:
                return 'mat %s %s emission %s' % (name, rgb, ' '.join(num(rng, 0, 20) for _ in range(3)))
            if form == 4:
                return 'mat %s %s portal %s' % (name, rgb, ' '.join(num(rng, -1, 1) for _ in range(3)))
            return 'mat %s %s' % (name, rgb)
        if kind == 'hit_clamp':
            return 'hit_clamp %s %s%s' % (num(rng, 0, 20), num(rng, 0, 20),
                                          rng.choice(('', ' uniform', ' tree')))
        return '# ' + rng.choice(('note', 'tri a 0 0 0', 'éè', ''))

    def build(rng, n_records, with_tex, cam_first=True):
        lines = []
        cam = 'camera %s %s 40' % (' '.join(num(rng, -5, 5, .03) for _ in range(6)),
                                   rng.choice(('0 0 1', '0 1 0', '0 0 0', '1 1 1', '0 0 -1')))
        if cam_first:
            lines.append(cam)
        mats = ['a']
        lines.append('mat a %s' % _rgb(rng))
        texes = []
        if with_tex:
            w, h = rng.randint(1, TEX_MAX), rng.randint(1, TEX_MAX)
            lines += _tex(rng, 'g', w, h, rng.choice(('srgb', 'linear')))
            texes.append('g')
        lines += _floor('a')
        for _ in range(n_records):
            lines.append(record(rng, mats, texes))
        if not cam_first:
            lines.insert(rng.randrange(len(lines) + 1), cam)
        return lines

    def small(rng):
        return build(rng, rng.randint(1, 6), False)

    def medium_size(rng):
        return build(rng, rng.randint(6, 40), rng.random() < .5)

    def textured(rng):
        return build(rng, rng.randint(2, 20), True)

    def camera_anywhere(rng):
        return build(rng, rng.randint(2, 20), False, cam_first=False)

    def many_lights(rng):
        lines = build(rng, 4, False)
        for _ in range(rng.randint(8, 32)):
            lines.append(record(rng, ['a'], []) if rng.random() < .2 else _point(rng))
        return lines

    def degenerate_camera(rng):
        lines = _scene_lambert(rng)
        cam = rng.choice(('camera 0 0 0 0 0 0 0 0 1 40', 'camera 0 -4 1 0 0 1 0 1 0 40',
                          'camera 0 -4 1 0 0 1 0 0 1 0', 'camera 0 -4 1 0 0 1 0 0 1 180',
                          'camera 0 -4 1 0 0 1 0 0 1 179.99', 'camera 0 -4 1 0 0 1 0 0 1 -40',
                          'camera 0 -4 1 0 0 1 0 0 0 40', 'camera 0 -4 1 0 0 1 0 0 1 1e-6',
                          'camera 0 -4 1 0 0 1 0 0 1 nan', 'camera 1e30 0 0 0 0 0 0 0 1 40'))
        return [cam] + lines[1:]

    def two_cameras(rng):
        lines = _base(rng, SAFE_BYTE_SCENES)
        return _insert(rng, lines, _camera(rng))

    def duplicate_mat(rng):
        lines = _base(rng, SAFE_BYTE_SCENES)
        return _insert(rng, lines, 'mat a %s' % _rgb(rng))

    return [small, medium_size, textured, camera_anywhere, many_lights, degenerate_camera,
            two_cameras, duplicate_mat]


def _family(cases, expect_reject):
    def generate(rng, index):
        case = cases[index % len(cases)]
        out = case(rng)
        data = out if isinstance(out, bytes) else _encode(out)
        return data[:MAX_BYTES], expect_reject
    generate.cases = tuple(c.__name__ for c in cases)
    return generate


def _invalid_volume_emission(rng, index):
    lines = _scene_medium(rng)
    suffix = ('-0.01 1 1', '0 1e13 0', '1 2', 'nan 0 0', '1 1 inf',
              '0 0 0 emission 1 1 1', '1 1 1 extra', '1 1 1 interior')
    flag = ' interior' if rng.randrange(2) else ''
    record = _medium(rng) + flag + ' emission ' + suffix[index % len(suffix)]
    return _encode(_replace_first(lines, 'medium', record)), True


def _invalid_volume_bounces(rng, index):
    lines = _scene_medium(rng)
    invalid = ('-1', '1025', '0\nvolume_bounces 1', '', '0.5', 'NaN', '2 3', '9' * 64)
    return _encode(lines + ['volume_bounces ' + invalid[index % len(invalid)]]), True


def _invalid_world_visibility(rng, index):
    invalid = ('novolume novolume', 'nocamera nocamera', 'novolume nocamera',
               'nocamera novolume extra', 'no_volume')
    return _encode(_scene_medium(rng) + ['world 1 1 1 ' + invalid[index % len(invalid)]]), True


def _invalid_camera_geometry(rng, index):
    matrix = "1 0 0 0 0 1 0 0 0 0 1 0"
    invalid = ("orthographic -1", "panorama -180 180 -91 90", "lens nan 2",
               "camera_motion 0 1", "film_transparent extra", "instance unknown " + matrix,
               "asset a\nasset b", "strand a 2 2 0 0 0 1 1 1 1 1",
               "asset a\nendasset", "boundary missing 1", "roulette 1025")
    return _encode([_camera(rng), "mat a 1 1 1", invalid[index % len(invalid)]]), True


def _invalid_shader_query(rng, index):
    bad = rng.choice(["-1", "999999999999", "0.1", "nan", "missing"])
    args = [f"raycast p d r 1 {bad} 0", f"raycast p d r 1 0 {bad}", "raycast r d r 1 0 0",
            "raycast p d d 1 0 0", "raycast p d r 1 4 0", "raycast p d r 1 0 19",
            "bevel r 1 0", "bevel r 1 129", "bevel d 1 2", f"bevel r 1 {bad}"]
    return (f"""camera 0 0 4 0 0 0 0 1 0 45
mat m 0 0 0
node m p position
node m d color 0 0 -1
node m r value 2
node m q {args[index % len(args)]}
bind m base_color q
tri m -1 -1 0 1 -1 0 0 1 0
""".encode(), True)


FUZZERS = {
    "shader-query": _invalid_shader_query,
    'invalid-camera-geometry': _invalid_camera_geometry,
    'invalid-world-visibility': _invalid_world_visibility,
    'invalid-volume-bounces': _invalid_volume_bounces,
    'invalid-volume-emission': _invalid_volume_emission,
    'keyword': _family(_keyword_cases(), True),
    'arity': _family(_arity_cases(), True),
    'range': _family(_range_cases(), True),
    'reference': _family(_reference_cases(), True),
    'texture': _family(_texture_cases(), True),
    'suffix': _family(_suffix_cases(), False),
    'bytes': _family(_byte_cases(), False),
    'grammar': _family(_grammar_cases(), False),
}
