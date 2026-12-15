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
        obj.write_text('v 0 0 0\nf 1 2 3\n')
        assert subprocess.run(convert,capture_output=True).returncode>0


for exe in sys.argv[1:] or ['build/br']:
    check(exe)
