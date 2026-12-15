"""Exercise OBJ conversion, CLI validation and scheduling independence."""
from pathlib import Path
import subprocess
import sys
import tempfile
from verify import read


def check(exe):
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
        for arg in ['-1','1x','2147483648']:
            assert subprocess.run(command[:-1]+[arg],capture_output=True).returncode>0
        if Path(exe).name=='br' and sys.platform == 'darwin':
            # Preserve libc++ number extraction on the Apple CPU path.
            camera = 'camera 0 0 1 0 0 0 0 1 0 45\n'
            scene.write_text(camera+'world 0 0xff 1\n')
            subprocess.run(command,check=True)
            assert list(read(frame,33,33)[:3]) == [0,255,1]
            for record in ('world 0 1e-999 1','mat a 1e-999 0 0','point 0 1 0 1e-999 0 1'):
                scene.write_text(camera+record+'\n')
                assert subprocess.run(command,capture_output=True).returncode != 0
        for record in ['tri unknown 1 2 3 4 5 6 7 8 9','mat red 1 1 1','bad','world -1 0 0']:
            scene.write_text('camera 0 0 1 0 0 0 0 1 0 45\nmat red 1 0 0\n'+record+'\n')
            assert subprocess.run(command,capture_output=True).returncode>0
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
        for bad in (area + ' 0', area[:-2], area.replace('9.8696044', '-1'),
                    area.replace('0 .001 0 9', '.001 0 0 9')):
            for record in (bad, bad.replace('area', 'ellipse')):
                scene.write_text(base + record + '\n')
                assert subprocess.run(command,capture_output=True).returncode > 0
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
        obj.write_text('v 0 0 0\nf 1 2 3\n')
        assert subprocess.run(convert,capture_output=True).returncode>0


for exe in sys.argv[1:] or ['build/br']:
    check(exe)
