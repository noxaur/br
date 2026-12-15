"""build.rs turns CUDA build failures into one actionable Cargo error.

    python3 tests/test_cuda_build_errors.py

Needs Cargo and a host C++ compiler, but no CUDA toolkit or GPU: each case
points NVCC at a fake nvcc that fails the way a broken toolchain does. The
first run builds the dependencies into a temporary target directory.
"""
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent

FAKE_NVCC = r'''#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
if '--version' in args:
    print('Cuda compilation tools, release 13.0, V13.0.48')
    sys.exit(0)
mode = os.environ['FAKE_NVCC_MODE']
if mode == 'host':
    sys.exit(print('error -- unsupported GNU version! gcc versions later than 14 are not supported!',
                   file=sys.stderr) or 1)
if mode == 'header':
    sys.exit(print('probe.cu:1:10: fatal error: cuda_runtime.h: No such file or directory',
                   file=sys.stderr) or 1)
if mode == 'nested':
    sys.exit(print('In file included from /opt/cuda/include/cuda_runtime.h:82,\n'
                   '                 from probe.cu:1:\n'
                   '/opt/cuda/include/crt/host_config.h:12:10: fatal error: features.h: No such file or directory',
                   file=sys.stderr) or 1)
if mode == 'flags' and '--bogus' in args:
    sys.exit(print("nvcc fatal   : Unknown option '--bogus'", file=sys.stderr) or 1)
if '-E' in args:
    sys.exit(0)
sys.exit(print('src/cuda.cu(1): error: identifier "x" is undefined', file=sys.stderr) or 1)
'''


class CudaBuildErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='br-cuda-build-errors-')
        cls.target = Path(cls.tmp.name) / 'target'
        cls.nvcc = Path(cls.tmp.name) / 'bin' / 'nvcc'
        cls.nvcc.parent.mkdir()
        cls.nvcc.write_text(FAKE_NVCC)
        cls.nvcc.chmod(cls.nvcc.stat().st_mode | stat.S_IXUSR)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def build(self, features=('cuda',), **env):
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(('NVCC', 'HOST_NVCC', 'TARGET_NVCC', 'FAKE_NVCC'))}
        clean.update(env)
        cmd = ['cargo', 'build', '--locked', '--bin', 'br-gpu' if features else 'br',
               '--target-dir', str(self.target)]
        if features:
            cmd += ['--features', ','.join(features)]
        return subprocess.run(cmd, cwd=ROOT, env=clean, capture_output=True, text=True, timeout=900)

    def headline(self, r):
        self.assertNotEqual(r.returncode, 0)
        line = next((l for l in r.stderr.splitlines() if 'CUDA build failed:' in l), None)
        self.assertIsNotNone(line, r.stderr[-3000:])
        self.assertTrue(line.startswith('error:'), line)
        self.assertIn('make cuda-preflight', line)
        return line

    def test_nvcc_variable_names_missing_command(self):
        # A bare name cc looks up on PATH, without stripping PATH of cargo and cc.
        line = self.headline(self.build(NVCC='br-missing-nvcc'))
        self.assertIn('br-missing-nvcc, the nvcc named by the NVCC variables, is not on PATH', line)
        self.assertNotIn('Install the CUDA toolkit', line)

    def test_nvcc_variable_points_nowhere(self):
        line = self.headline(self.build(NVCC='/nonexistent/bin/nvcc'))
        self.assertIn('/nonexistent/bin/nvcc does not exist', line)

    def test_unsupported_host_compiler_names_cxx(self):
        line = self.headline(self.build(NVCC=str(self.nvcc), FAKE_NVCC_MODE='host'))
        self.assertIn('rejected host compiler', line)
        self.assertIn('set CXX', line)

    def test_missing_runtime_headers(self):
        line = self.headline(self.build(NVCC=str(self.nvcc), FAKE_NVCC_MODE='header'))
        self.assertIn('cannot find cuda_runtime.h', line)

    def test_missing_header_inside_cuda_runtime_is_not_cuda_runtime(self):
        line = self.headline(self.build(NVCC=str(self.nvcc), FAKE_NVCC_MODE='nested'))
        self.assertNotIn('cannot find cuda_runtime.h', line)
        self.assertIn('nvcc cannot preprocess cuda_runtime.h', line)
        self.assertIn('features.h: No such file', line)

    def test_bad_nvccflags(self):
        line = self.headline(self.build(NVCC=str(self.nvcc), FAKE_NVCC_MODE='flags', NVCCFLAGS='-O3 --bogus'))
        self.assertIn('NVCCFLAGS="-O3 --bogus"', line)
        self.assertIn("Unknown option '--bogus'", line)

    def test_source_error_points_at_nvcc_output(self):
        r = self.build(NVCC=str(self.nvcc), FAKE_NVCC_MODE='source')
        line = self.headline(r)
        self.assertIn('nvcc failed on src/cuda.cu', line)
        self.assertIn('identifier "x" is undefined', r.stderr)

    def test_cpu_build_never_looks_for_nvcc(self):
        r = self.build(features=(), NVCC='/nonexistent/bin/nvcc')
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])


if __name__ == '__main__':
    unittest.main()
