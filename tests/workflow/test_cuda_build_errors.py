"""build.rs turns CUDA build failures into one actionable Cargo error.

    python3 tests/workflow/test_cuda_build_errors.py

Needs Cargo and a host C++ compiler, but no CUDA toolkit or GPU: each case
points NVCC at a fake nvcc that fails the way a broken toolchain does. The
first run builds dependencies into target/workflow-cuda-errors. Each suite
builds br itself from scratch. Concurrent suites use private targets.
"""
import fcntl
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import cuda_preflight  # noqa: E402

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
if mode == 'ok':
    # Link from a directory with a space, quoted the way nvcc quotes it, like a pip toolkit.
    if '--dryrun' in args:
        print(f'#$ LIBRARIES=  "-L{os.environ["FAKE_NVCC_LIB"]}" "-L/nonexistent/stubs"', file=sys.stderr)
        sys.exit(0)
    if '-o' in args:
        import subprocess
        subprocess.run(['cc', '-c', '-x', 'c', '/dev/null', '-o', args[args.index('-o') + 1]], check=True)
    sys.exit(0)
if mode == 'flags' and '--bogus' in args:
    sys.exit(print("nvcc fatal   : Unknown option '--bogus'", file=sys.stderr) or 1)
if '-E' in args:
    sys.exit(0)
sys.exit(print('src/gpu/cuda/cuda.cu(1): error: identifier "x" is undefined', file=sys.stderr) or 1)
'''


class CudaBuildErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='br-cuda-build-errors-')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.target = Path(cls.tmp.name) / 'target'
        # The suite also reads Cargo's diagnostics after the build lock has
        # been released. Reserve the whole suite, or keep the private target.
        cache = ROOT / 'target' / 'workflow-cuda-errors'
        if cache.resolve() == cache:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                lock = cache.with_suffix('.lock').open('a')
                cls.addClassCleanup(lock.close)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Cargo creates and marks its own target on first use. On
                # repeats, force even a previously successful CPU build to run.
                if cache.exists():
                    env = dict(os.environ, CARGO_BUILD_BUILD_DIR=str(cache),
                               RUSTC_WRAPPER='', CARGO_BUILD_RUSTC_WRAPPER='')
                    subprocess.run(['cargo', 'clean', '--locked', '--package', 'br', '--target-dir', str(cache)],
                                   cwd=ROOT, env=env, check=True, capture_output=True, timeout=120)
                cls.target = cache
            except (OSError, subprocess.SubprocessError):
                pass  # Contended, unmarked or unavailable cache. Use the private target.
        cls.nvcc = Path(cls.tmp.name) / 'bin' / 'nvcc'
        cls.nvcc.parent.mkdir()
        cls.nvcc.write_text(FAKE_NVCC)
        cls.nvcc.chmod(cls.nvcc.stat().st_mode | stat.S_IXUSR)

    def build(self, features=('cuda',), **env):
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(('NVCC', 'HOST_NVCC', 'TARGET_NVCC', 'FAKE_NVCC'))}
        # A compiler cache from the user's Cargo config (build.rustc-wrapper = "sccache") also wraps
        # cc-rs's nvcc calls and rejects the fake nvcc, and build.build-dir would move the build
        # script output the tests read out of the target directory. Empty values turn both off.
        clean.update(RUSTC_WRAPPER='', CARGO_BUILD_RUSTC_WRAPPER='', CARGO_BUILD_BUILD_DIR=str(self.target))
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
        self.assertIn('NVCC=br-missing-nvcc is not on PATH', line)
        self.assertNotIn('Install the CUDA toolkit', line)

    def test_target_specific_override_is_named(self):
        key = f'NVCC_{cuda_preflight.host_triple()}'
        line = self.headline(self.build(NVCC=str(self.nvcc), **{key: '/nonexistent/bin/nvcc'}))
        self.assertIn(f'/nonexistent/bin/nvcc does not exist. Point {key} at', line)

    def test_empty_override_is_named(self):
        # cc-rs takes the first NVCC variable that is set, even when it is empty.
        for key in (f'NVCC_{cuda_preflight.host_triple().replace("-", "_")}', 'NVCC'):
            with self.subTest(key=key):
                line = self.headline(self.build(**{'NVCC': str(self.nvcc), key: ''}))
                self.assertIn(f'{key} is set but empty', line)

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
        self.assertIn('nvcc failed on src/gpu/cuda/cuda.cu', line)
        self.assertIn('identifier "x" is undefined', r.stderr)

    def test_cudart_from_nonstandard_dryrun_library(self):
        """build.rs adds the -L directory nvcc --dryrun reports, and the preflight agrees."""
        lib = Path(self.tmp.name) / 'pip toolkit' / 'lib'
        lib.mkdir(parents=True, exist_ok=True)
        (lib / 'libcudart_static.a').write_bytes(b'!<arch>\n')
        r = self.build(NVCC=str(self.nvcc), FAKE_NVCC_MODE='ok', FAKE_NVCC_LIB=str(lib))
        self.assertNotIn('CUDA build failed', r.stderr)  # the fake objects then fail to link
        # Build script stdout, wherever this Cargo's build directory layout keeps it.
        # Build script stdout: build/br-<hash>/output, or build/br/<hash>/run/stdout in newer Cargo.
        build = self.target / 'debug' / 'build'
        outputs = [o.read_text(errors='replace')
                   for o in [*build.glob('br-*/output'), *build.glob('br/*/run/stdout')]]
        searched = {d for o in outputs for d in re.findall(r'^cargo::rustc-link-search=native=(.*)$', o, re.M)}
        self.assertIn(str(lib), searched, r.stderr[-3000:])
        self.assertNotIn('/nonexistent/stubs', searched)
        env = {'FAKE_NVCC_MODE': 'ok', 'FAKE_NVCC_LIB': str(lib), 'PATH': os.environ['PATH']}
        with unittest.mock.patch.dict(os.environ, env):
            _, libs = cuda_preflight.dryrun_dirs(str(self.nvcc), '-ccbin=c++', '/dev/null')
        with unittest.mock.patch.object(cuda_preflight, 'linker_dirs', lambda env: []):
            self.assertEqual(cuda_preflight.check_cudart(str(self.nvcc), libs, {}),
                             (True, f'libcudart_static.a in {lib}'))

    def test_cpu_build_never_looks_for_nvcc(self):
        r = self.build(features=(), NVCC='/nonexistent/bin/nvcc')
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])


if __name__ == '__main__':
    unittest.main()
