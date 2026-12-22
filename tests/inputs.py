"""Exercise OBJ conversion, CLI validation and scheduling independence.

Record arity, name, material, light and argument range rejections live in
tests/property_inputs.py as randomized command-line properties."""
from pathlib import Path
import subprocess
import sys
import tempfile
from verify import read
from cycles_parity import Render
from property_inputs import check_edges


def check(exe):
    with Render(exe) as render:
        check_edges(render)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        obj, scene, frame = [root/name for name in ('a.obj','a.br','a.pfm')]
        (root/'a.mtl').write_text('newmtl red\nKd 1 0 0\n')
        obj.write_text('mtllib a.mtl\nv -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\n'
                       'usemtl red\nf -4 -3 -2 -1\n')
        convert = [sys.executable,'tools/obj.py',obj,scene]
        subprocess.run(convert,check=True)
        assert scene.read_text().count('tri red ') == 2
        command = [exe,scene,frame,'33','33','8','1','9']
        subprocess.run(command,check=True)
        rgb = read(frame,33,33)
        assert list(rgb[544*3:545*3]) == [.5,0,0]
        if Path(exe).name=='br':
            subprocess.run([*command,'1'],check=True)
            assert rgb==read(frame,33,33)
        # tests/property_inputs.py covers numeric argument ranges; only non-numeric text stays here.
        assert subprocess.run(command[:-1]+['1x'],capture_output=True).returncode>0
        # --grouped-lights is for the CUDA and Metal renderers, and only as the first argument.
        grouped = '--grouped-lights'
        if Path(exe).name not in ('br-cuda', 'br-metal'):
            assert subprocess.run([exe,grouped,*command[1:]],capture_output=True).returncode == 2
        assert subprocess.run([exe,scene,grouped,*command[2:]],capture_output=True).returncode == 2
        if Path(exe).name in ('br-cuda', 'br-metal'):
            scene.write_text('camera 0 0 1 0 0 0 0 1 0 45\nworld 1e40 0 0\n')
            assert subprocess.run(command, capture_output=True).returncode > 0
        if Path(exe).name=='br' and sys.platform == 'darwin':
            # Preserve libc++ number extraction on the Apple CPU path.
            camera = 'camera 0 0 1 0 0 0 0 1 0 45\n'
            scene.write_text(camera+'world 0 0xff 1\n')
            subprocess.run(command,check=True)
            assert list(read(frame,33,33)[:3]) == [0,255,1]
            for record in ('world 0 1e-999 1','mat a 1e-999 0 0','point 0 1 0 1e-999 0 1'):
                scene.write_text(camera+record+'\n')
                assert subprocess.run(command,capture_output=True).returncode != 0
        # A tiny field of view samples the center with barycentrics (1/4,1/4,1/2).
        # The normalized interpolation of (0,0,1), (0,0,1), (.96,0,.28)
        # has z=.8. Check both sides, and reject lights below the geometric plane.
        tri = 'mat red 1 0 0\ntri red -1 -1 0 1 -1 0 0 1 0'
        normals = ' n 0 0 1 0 0 1 96 0 28'
        for side in (1, -1):
            camera = f'camera 0 0 {side} 0 0 0 0 1 0 0.01\n'
            lights = f'\npoint 0 0 {side} 3.14159265 0 0\npoint {2*side} 0 {-side} 100 0 0\n'
            scene.write_text(camera + tri + normals + ' # smooth' + lights)
            subprocess.run(command,check=True)
            assert abs(read(frame,33,33)[544*3] - .8) < .001
        # Near-point limit of an area light at unit distance is power / pi².
        # Include smooth corners after mixed records and a bright reversed emitter.
        area = 'area 0 0 1 .001 0 0 0 .001 0 9.8696044 0 0'
        base = 'camera 0 0 1 0 0 0 0 1 0 0.01\n' + tri + normals + '\n'
        scene.write_text(base + area + '\npoint 0 0 1 3.14159265 0 0\n'
                         'area 0 0 1 1 0 0 0 -1 0 1000 0 0\n'
                         'ellipse 0 0 1 1 0 0 0 -1 0 1000 0 0\n'
                         + area.replace('area', 'ellipse') + '\n')
        subprocess.run(command,check=True)
        assert abs(read(frame,33,33)[544*3] - 2.4) < .002
        # A cosine lobe tilted by acos(.8) has 90% of its weight above the plane.
        scene.write_text(camera + tri + normals + '\nworld 1 1 1\n')
        subprocess.run([exe,scene,frame,'1','1','4096','1','9'],check=True)
        assert abs(read(frame,1,1)[0] - .9) < .01
        for suffix in (' n', ' n 0 0 0 0 0 1 0 0 1', normals + ' 1', ' n 0 0 1 0 0 1 0 1 nan'):
            scene.write_text(camera + tri + suffix)
            assert subprocess.run(command,capture_output=True).returncode > 0
        # Repeat straddles the horizontal boundary at u=-1. Filter the
        # encoded black/white pair first, then decode for world throughput.
        header = 'tex t 2 1 srgb\n'
        row = 'row ' + '00000000'*3 + '3f800000'*3 + '\n'
        uv = ' uv t linear -1 .5 -1 .5 -1 .5'
        scene.write_text(camera + header + row + tri + uv + '\nworld 1 1 1\n')
        subprocess.run(command,check=True)
        assert all(abs(c-.21404114) < 1e-5 for c in read(frame,33,33))
        overlay = header + row + tri + uv.replace('linear', 'overlay_linear_extend')
        for bad in (overlay, overlay + ' .42 2 .65' + ' 0'*8,
                    overlay + ' .42 2.5 .65' + ' 0'*9, overlay + ' 1 9 0' + ' 0'*9,
                    overlay + ' 1 2 0' + ' 0'*8 + ' nan', header, row, header + row + header, header + row[:-2],
                    header + row.replace('3f800000', '7fc00000'),
                    header + row + tri + uv[:-3], tri + uv,
                    header + row + tri + uv.replace('linear', 'bad')):
            scene.write_text(camera + bad)
            assert subprocess.run(command,capture_output=True).returncode > 0
        check_normal_maps(exe, root, command, tri)
        obj.write_text('v 0 0 0\nf 1 2 3\n')
        assert subprocess.run(convert,capture_output=True).returncode>0


def check_normal_maps(exe, root, command, tri):
    """Shade the center hit (origin, barycentrics 1/4 1/4 1/2) of a mapped
    triangle in z=0. A 1x1 map of (.5, .8, 1) encodes (0, .6, 1), and a point
    light of power 2*sqrt(2)*pi at (0, 1, side) returns dot(n, (0, 1, side))."""
    scene, frame = root/'n.br', root/'n.pfm'
    tex = 'tex m 1 1 linear\nrow 3f0000003f4ccccd3f800000\n'
    uv = ' m linear 0 0 1 0 0 1'
    identity = ' 1 0 0 0 1 0 0 0 1'
    up = ' 0 0 1' * 3
    tangent = lambda sign: ' 1 0 0 %s' % sign
    normal = lambda strength=1, sign=1, columns=identity, first=None, bases=up, filter='linear': (
        ' normal m ' + filter + uv[9:] + ' %s' % strength + (first or tangent(sign)) + tangent(sign) * 2
        + bases + columns)
    obj = lambda strengths=' 1 1 1', columns=identity, bases=up, filter='linear': (
        ' object_normal m ' + filter + uv[9:] + strengths + bases + columns)

    def shade(suffix, side=1, texture=tex):
        camera = f'camera 0 0 {side} 0 0 0 0 1 0 0.01\n'
        scene.write_text(camera + texture + tri + suffix + f'\npoint 0 1 {side} 8.8857659 0 0\n')
        subprocess.run([exe, scene, frame, '33', '33', '8', '1', '9'], check=True, capture_output=True)
        return read(frame, 33, 33)[544*3]

    def shadowing(n):
        # Cycles 5.3 bump_shadowing_term for diffuse with bump map correction:
        # GGX G1 = 1/(1 + (sqrt(1 + alpha^2 tan^2) - 1)/2) at the light, which
        # sits 45 degrees off the unmapped normal (tan^2 = 1), with
        # alpha^2 = min(tan^2(mapped vs unmapped normal)/8, 1).
        cos_d = abs(n[2])/sum(x*x for x in n)**.5
        alpha2 = min(.125*(1/cos_d**2 - 1), 1)
        return 1/(1 + .5*((1 + alpha2)**.5 - 1))

    m = 1/(1.36**.5)
    g = shadowing((0, .6, 1))
    blend = (0, .5*m*.6, .5 + .5*m)
    cases = [
        ('', 1, 1),
        (normal(), 1, m*1.6*g),
        # Mirrored UVs flip the bitangent, and back faces flip the whole frame.
        (normal(sign=-1), 1, m*.4*g),
        (normal(), -1, m*.4*g),
        # Below unit strength only the tangent offsets scale; z keeps (1+(2b-2)s).
        (normal(strength=.5), 1, (.3 + 1)/(1.09**.5)*shadowing((0, .3, 1))),
        (normal(strength=0), 1, 1),
        # Object space applies the inverse transpose before normalizing.
        (obj(), 1, m*1.6*g),
        (obj(columns=' 1 0 0 0 -1 0 0 0 3'), 1, 2.4/(9.36**.5)*shadowing((0, -.6, 3))),
        (obj(), -1, m*.4*g),
        # Corner strengths 0 0 1 interpolate to 1/2 and blend in world space.
        (obj(' 0 0 1'), 1, (blend[1] + blend[2])/(blend[1]**2 + blend[2]**2)**.5*shadowing(blend)),
        (obj(' 0 0 0'), 1, 1),
        # Cycles clamps negative strengths to zero.
        (obj(' -1 -2 -1'), 1, 1),
    ]
    for suffix, side, want in cases:
        got = shade(suffix, side)
        assert abs(got - want) < .002, (exe, suffix, side, got, want)
    # Cycles svm_node_normal_map interpolates the frame before normalizing.
    # At the center the opposed X components cancel, leaving .6 Z.
    # With tangent Y and texel (.8,.5,1), the result is (.6 Y + .6 Z).
    tilted = tex.replace("3f0000003f4ccccd", "3f4ccccd3f000000")
    frame_map = normal(bases=" .8 0 .6 .8 0 .6 -.8 0 .6").replace(" 1 0 0 1" * 3, " 0 1 0 1" * 3)
    got = shade(frame_map, texture=tilted)
    expected = 2**.5 * shadowing((0, .6, .6))
    assert abs(got-expected) < .002, (exe, got, expected)
    # The draft tangent contract is unchanged when combined with a base color map.
    base = ' uv' + uv
    assert abs(shade(base + normal()) - m*1.6*.5*g) < .002
    assert abs(shade(base + obj()) - m*1.6*.5*g) < .002

    bad = [
        normal()[:-2], normal() + ' 0', normal(strength='nan'),
        normal(strength='1e13'), normal(sign=0), normal(sign=.5),
        normal(first=' 2 0 0 1'), normal(bases=' 0 0 0' + up[6:]), normal(bases=' 0 0 2' + up[6:]),
        normal(columns=' 0 0 0 0 1 0 0 0 1'), normal(columns=identity[:-2] + ' inf'),
        normal(filter='overlay_linear'), normal().replace(' m ', ' missing '), normal(filter='bad'), normal() + normal(), normal() + obj(), normal() + base,
        obj()[:-2], obj() + ' 0', obj(' 1 nan 1'), obj(' 1 1e13 1'),
        obj(bases=' 0 0 0' + up[6:]), obj(bases=' 0 0 2' + up[6:]),
        obj(columns=' 1 0 0 0 1 0 0 0 0'), obj(columns=identity[:-2] + ' nan'),
        obj(filter='overlay_linear'), obj(filter='bad'), obj().replace(' m ', ' missing '),
        obj() + obj(), obj() + normal(), ' object_normal',
    ]
    for suffix in bad:
        scene.write_text('camera 0 0 1 0 0 0 0 1 0 0.01\n' + tex + tri + suffix + '\n')
        result = subprocess.run(command[:1] + [scene] + command[2:], capture_output=True)
        assert result.returncode > 0, (exe, suffix)
    check_bumps(command, scene, tex, tri, base, normal, obj)


def check_bumps(command, scene, tex, tri, base, normal, obj):
    """Bump ends the triangle: strength, distance, filter width, detail, roughness, then six rows."""
    bump = lambda head='.8 .25 .1 2 .5', rows=' 1 0 0 0 1 0 0 0 1' * 2: ' bump ' + head + rows
    smooth = ' n' + ' 0 0 1' * 3
    good = [bump(), bump('.8 .25 .1 1.5 .5'), smooth + bump(), base + bump(), normal() + bump(),
            obj() + bump(), base + obj() + bump()]
    bad = [
        ' bump', bump()[:-2], bump(rows=' 1 0 0 0 1 0 0 0 1' * 2 + ' 0'), bump() + ' x', bump() + bump(),
        bump() + normal(), bump() + obj(), bump() + base, bump() + smooth,
        *[bump(head) for head in ('0 .25 .1 2 .5', '1e13 .25 .1 2 .5', '.8 -2e12 .1 2 .5', '.8 .25 0 2 .5',
                                  '.8 .25 inf 2 .5', '.8 .25 .1 8.1 .5', '.8 .25 .1 9 .5', '.8 .25 .1 -1 .5',
                                  '.8 .25 .1 2 1.5', 'nan .25 .1 2 .5', '.8 nan .1 2 .5')],
        bump(rows=' 1 0 0 0 1 0 0 0 1 1 0 0 0 1 0 0 0 nan'), bump(rows=' 1 0 0 0 1 0 0 0 1 1 0 0 0 1 0 0 0 2e30'),
    ]
    for suffix, ok in [(s, True) for s in good] + [(s, False) for s in bad]:
        scene.write_text('camera 0 0 1 0 0 0 0 1 0 0.01\n' + tex + tri + suffix + '\n')
        result = subprocess.run(command[:1] + [scene] + command[2:], capture_output=True)
        assert (result.returncode == 0) == ok, (command[0], suffix, result.stderr)


for exe in sys.argv[1:] or ['build/br']:
    check(exe)
