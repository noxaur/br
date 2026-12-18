"""Tests for tools/cuda_preflight.py that need no CUDA toolkit or GPU.

    python3 tests/workflow/test_cuda_preflight.py
    BR_CUDA_LIVE=1 python3 tests/workflow/test_cuda_preflight.py  # + preflight vs real Cargo build
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import cuda_preflight as p  # noqa: E402

p.host_triple()  # cache rustc's answer before tests mock subprocess.run


VERSION = 'Cuda compilation tools, release 13.5, V13.5.79\n'
PROBE_OK = 'versions 13050 13050\ndevice 1 8.9 Test GPU\n'


def fake_run(probe_out=PROBE_OK, **fail):
    """A subprocess.run stand-in for a working toolkit and GPU.

    fail maps a step (version, headers, build, probe) to an exception to raise
    or a CompletedProcess to return instead."""
    def run(argv, **kw):
        step = ('version' if '--version' in argv else 'headers' if '-E' in argv else
                'dryrun' if '--dryrun' in argv else 'build' if argv[0].endswith('nvcc') else 'probe')
        result = fail.get(step)
        if isinstance(result, BaseException):
            raise result
        if result is not None:
            return result
        out = VERSION if step == 'version' else probe_out if step == 'probe' else ''
        return subprocess.CompletedProcess(argv, 0, out, '')
    return run


def preflight(run, env=None, argv=(), nvcc=('/x/nvcc', None)):
    """Run main() with run as subprocess.run; return (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(p.subprocess, 'run', run), \
            mock.patch.dict(p.os.environ, {'PATH': '/usr/bin', **(env or {})}, clear=True), \
            mock.patch.object(p, 'find_nvcc', lambda: nvcc), \
            mock.patch.object(p, 'check_cudart', lambda *a: (True, 'stub')), \
            redirect_stdout(out), redirect_stderr(err):
        code = p.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Output(unittest.TestCase):
    def test_success_is_silent(self):
        self.assertEqual(preflight(fake_run()), (0, '', ''))

    def test_verbose_prints_every_check(self):
        code, out, err = preflight(fake_run(), argv=['--verbose'])
        self.assertEqual((code, err), (0, ''))
        for name in ('nvcc', 'headers', 'cudart', 'gpu'):
            if name == 'cudart' and not sys.platform.startswith('linux'):
                self.assertRegex(out, r'(?m)^skip cudart +only checked on Linux')  # still listed
                continue
            self.assertRegex(out, rf'(?m)^ok   {name} ')
        self.assertIn('Test GPU', out)
        self.assertIn('CUDA preflight passed', out)

    def test_failure_prints_only_the_failure_and_fix(self):
        code, out, err = preflight(fake_run(), nvcc=(None, 'nvcc is not on PATH. Install it'))
        self.assertEqual((code, out), (1, ''))
        self.assertIn('FAIL nvcc', err)
        self.assertIn('Install it', err)
        self.assertNotIn('skip', err)
        self.assertIn('--verbose', err)

    def test_verbose_failure_shows_skips(self):
        code, out, err = preflight(fake_run(), argv=['-v'], nvcc=(None, 'missing'))
        self.assertEqual(code, 1)
        self.assertIn('skip headers', out)
        self.assertIn('FAIL nvcc', err)

    def test_gpu_failure_names_the_fix(self):
        probe = 'versions 13050 13050\nerror count 100 cudaErrorNoDevice: no CUDA-capable device\n'
        run = fake_run(probe_out=probe)
        with mock.patch.object(p, 'gpu_hint', lambda *a: 'the driver sees no CUDA GPU. Check nvidia-smi'):
            code, out, err = preflight(lambda argv, **kw: (
                subprocess.CompletedProcess(argv, 1, probe, '') if not argv[0].endswith('nvcc') else run(argv, **kw)))
        self.assertEqual((code, out), (1, ''))
        self.assertIn('FAIL gpu', err)
        self.assertIn('nvidia-smi', err)


class CommandErrors(unittest.TestCase):
    def assert_clean_failure(self, result, check, *needles):
        code, out, err = result
        self.assertEqual((code, out), (1, ''))
        self.assertNotIn('Traceback', err)
        self.assertIn(f'FAIL {check}', err)
        for needle in needles:
            self.assertIn(needle, err)

    def test_nvcc_version_times_out(self):
        timeout = subprocess.TimeoutExpired(['/x/nvcc', '--version'], 60)
        self.assert_clean_failure(preflight(fake_run(version=timeout)), 'nvcc', 'did not finish in 60 s')

    def test_nvcc_cannot_execute(self):
        denied = PermissionError(13, 'Permission denied')
        self.assert_clean_failure(preflight(fake_run(version=denied)), 'nvcc', 'Permission denied', 'NVCC')

    def test_nvcc_version_garbage(self):
        bad = subprocess.CompletedProcess([], 0, 'not nvcc\n', '')
        self.assert_clean_failure(preflight(fake_run(version=bad)), 'nvcc', 'not nvcc', 'Reinstall')

    def test_headers_time_out(self):
        timeout = subprocess.TimeoutExpired(['/x/nvcc', '-E'], 120)
        self.assert_clean_failure(preflight(fake_run(headers=timeout)), 'headers', '120 s')

    def test_dryrun_errors_do_not_stop_the_checks(self):
        self.assertEqual(preflight(fake_run(dryrun=OSError('gone'))), (0, '', ''))

    def test_probe_build_times_out(self):
        timeout = subprocess.TimeoutExpired(['/x/nvcc'], 300)
        self.assert_clean_failure(preflight(fake_run(build=timeout)), 'gpu', '300 s')

    def test_probe_cannot_execute(self):
        noexec = PermissionError(13, 'Permission denied')
        self.assert_clean_failure(preflight(fake_run(probe=noexec)), 'gpu', 'TMPDIR')

    def test_probe_hangs(self):
        timeout = subprocess.TimeoutExpired(['probe'], 120)
        self.assert_clean_failure(preflight(fake_run(probe=timeout)), 'gpu', 'nvidia-smi')

    def test_unwritable_tmpdir(self):
        with mock.patch.object(p.tempfile, 'TemporaryDirectory', side_effect=PermissionError(13, 'denied')):
            self.assert_clean_failure(preflight(fake_run()), 'headers', 'TMPDIR')

    def test_unexpected_error_has_no_traceback(self):
        self.assert_clean_failure(preflight(fake_run(version=RuntimeError('boom'))), 'preflight',
                                  'RuntimeError: boom', '--verbose')


class InvalidEnv(unittest.TestCase):
    def test_unbalanced_nvccflags(self):
        code, out, err = preflight(fake_run(), {'NVCCFLAGS': '-arch "sm_89'})
        self.assertEqual((code, out), (1, ''))
        self.assertIn('NVCCFLAGS is not valid shell syntax', err)
        self.assertNotIn('Traceback', err)

    def test_unbalanced_cxx(self):
        code, out, err = preflight(fake_run(), {'CXX': "g++ 'oops"})
        self.assertEqual((code, out), (1, ''))
        self.assertIn('CXX is not valid shell syntax', err)

    def test_script_without_nvcc(self):
        """The real script, end to end, with no CUDA anywhere."""
        script = Path(p.__file__)
        with tempfile.TemporaryDirectory() as empty:
            r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60,
                               env={'PATH': empty, 'NVCC': f'{empty}/nvcc'})
        self.assertEqual((r.returncode, r.stdout), (1, ''))
        self.assertIn('FAIL nvcc', r.stderr)
        self.assertNotIn('Traceback', r.stderr)

    def test_script_with_empty_target_override(self):
        """An empty NVCC_<target> fails in one line even when NVCC and PATH would work."""
        key = f'NVCC_{p.host_triple()}'
        r = subprocess.run([sys.executable, str(Path(p.__file__))], capture_output=True, text=True, timeout=60,
                           env={'PATH': os.environ['PATH'], 'NVCC': '/bin/true', key: ''})
        self.assertEqual((r.returncode, r.stdout), (1, ''))
        self.assertEqual(r.stderr.splitlines(), [
            f'FAIL nvcc     {key} is set but empty, so Cargo cannot find nvcc. Unset it or set it to the nvcc path',
            'cuda preflight failed. Rerun with --verbose to see every check'])


class FindNvcc(unittest.TestCase):
    def test_missing_names_install_and_override(self):
        path, reason = p.find_nvcc({}, lambda _: None)
        self.assertIsNone(path)
        self.assertIn('not on PATH', reason)
        self.assertIn('NVCC', reason)

    def test_nvcc_variable_wins(self):
        seen = []
        path, _ = p.find_nvcc({'NVCC': '/opt/x/nvcc'}, lambda n: seen.append(n) or n)
        self.assertEqual((path, seen), ('/opt/x/nvcc', ['/opt/x/nvcc']))

    def test_bad_nvcc_variable(self):
        _, reason = p.find_nvcc({'NVCC': '/nope'}, lambda _: None)
        self.assertIn('NVCC=/nope', reason)

    def test_target_specific_order_matches_cc_rs(self):
        t = 'x86_64-unknown-linux-gnu'
        env = {'NVCC': '/d', 'HOST_NVCC': '/c', 'NVCC_x86_64_unknown_linux_gnu': '/b', f'NVCC_{t}': '/a'}
        for key in (f'NVCC_{t}', 'NVCC_x86_64_unknown_linux_gnu', 'HOST_NVCC', 'NVCC'):
            self.assertEqual(p.target_env(env, 'NVCC', t), (key, env[key]))
            del env[key]
        self.assertEqual(p.target_env({}, 'NVCC', t), (None, None))
        self.assertEqual(p.target_env({'NVCC_thumbv7em_none_eabihf': '/e'}, 'NVCC', 'thumbv7em-none-eabihf'),
                         ('NVCC_thumbv7em_none_eabihf', '/e'))
        self.assertEqual(p.target_env({'NVCC_a_b_c': '/f'}, 'NVCC', 'a.b-c'), ('NVCC_a_b_c', '/f'))

    def test_empty_override_is_an_error_like_cargo(self):
        # cc-rs takes the first variable that is set, even when empty, and fails to run "".
        for key in (f'NVCC_{p.host_triple()}', 'NVCC'):
            path, reason = p.find_nvcc({key: '', 'NVCC': '/opt/x/nvcc'} if key != 'NVCC' else {key: ''},
                                       lambda n: n or None)
            self.assertIsNone(path, key)
            self.assertIn(f'{key} is set but empty', reason)

    def test_find_nvcc_uses_target_specific_variable(self):
        key = f'NVCC_{p.host_triple()}'
        path, _ = p.find_nvcc({key: '/opt/x/nvcc', 'NVCC': '/nope'}, lambda n: n if n == '/opt/x/nvcc' else None)
        self.assertEqual(path, '/opt/x/nvcc')


class Cudart(unittest.TestCase):
    def test_rustflags_forms(self):
        env = {'RUSTFLAGS': '-L /a -L/b -L native=/c -C opt-level=3'}
        self.assertEqual(p.rustflag_dirs(env), ['/a', '/b', '/c'])
        env = {'CARGO_ENCODED_RUSTFLAGS': '-L\x1f/d\x1f-Lnative=/e', 'RUSTFLAGS': '-L /ignored'}
        self.assertEqual(p.rustflag_dirs(env), ['/d', '/e'])

    def test_cc_dir_follows_cc_rs(self):
        self.assertEqual(p.cc_dir('/opt/cuda/bin/nvcc', 'x86_64'),
                         Path('/opt/cuda/bin/../targets/x86_64-linux/lib'))

    def test_nvcc_library_dirs_count_like_build_rs(self):
        # build.rs adds nvcc's own -L directories, so a pip-wheel layout links without RUSTFLAGS.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(p, 'linker_dirs', lambda env: []):
            lib = Path(tmp) / 'lib'
            lib.mkdir()
            (lib / p.LIB).touch()
            self.assertEqual(p.check_cudart(f'{tmp}/bin/nvcc', [str(lib)], {}), (True, f'{p.LIB} in {lib}'))
            self.assertFalse(p.check_cudart(f'{tmp}/bin/nvcc', [], {})[0])
            self.assertTrue(p.check_cudart(f'{tmp}/bin/nvcc', [], {'RUSTFLAGS': f'-L {lib}'})[0])


class HostCompiler(unittest.TestCase):
    def test_default_is_cplusplus_and_ignores_nvcc_ccbin(self):
        self.assertEqual(p.host_cxx({'NVCC_CCBIN': '/opt/gcc-13/bin/g++'}), ('c++', 'default'))

    def test_cxx_and_wrappers(self):
        self.assertEqual(p.host_cxx({'CXX': 'ccache g++-14'}), ('g++-14', 'CXX'))
        self.assertEqual(p.host_cxx({'CXX': 'clang++ -stdlib=libc++'}), ('clang++', 'CXX'))

    def test_target_specific_cxx_wins(self):
        key = f'CXX_{p.host_triple().replace("-", "_")}'
        self.assertEqual(p.host_cxx({'CXX': 'g++', key: 'g++-13'}), ('g++-13', key))

    def test_hint_names_cxx_only_for_host_errors(self):
        hint = p.host_hint('nvcc fatal   : Failed to preprocess host compiler properties.', 'c++', 'default')
        self.assertIn('CXX=', hint)
        self.assertIn('default c++', hint)
        self.assertIn('(CXX)', p.host_hint('error -- unsupported GNU version!', 'g++-17', 'CXX'))
        self.assertIsNone(p.host_hint('fatal error: cuda_runtime.h: No such file or directory', 'c++', 'default'))

    def test_every_nvcc_compile_gets_cargo_ccbin(self):
        calls = []

        def run(argv, **kw):
            calls.append(argv)
            if '--version' in argv:
                return subprocess.CompletedProcess(argv, 0, 'Cuda compilation tools, release 13.5, V13.5.79\n', '')
            if '-o' in argv and argv[argv.index('-o') + 1].endswith('probe'):
                return subprocess.CompletedProcess(argv, 1, '', 'nvcc fatal   : Host compiler targets unsupported OS.')
            return subprocess.CompletedProcess(argv, 0, '', '')
        code, _, err = preflight(run, {'NVCC_CCBIN': '/nope/g++'})
        self.assertEqual(code, 1)
        nvcc = [c for c in calls if c[0] == '/x/nvcc' and '--version' not in c]
        self.assertEqual(len(nvcc), 3)  # dryrun, headers, probe
        self.assertTrue(all('-ccbin=c++' in c for c in nvcc), nvcc)
        self.assertIn('Set CXX', err)


class GpuHint(unittest.TestCase):
    def dev(self, tmp, driver=True):
        if driver:
            (Path(tmp) / 'nvidiactl').touch()
        return Path(tmp)

    def test_missing_driver_is_not_blamed_on_visible_devices(self):
        with tempfile.TemporaryDirectory() as tmp:
            for code, driver in ((100, 0), (35, 0), (100, None)):
                hint = p.gpu_hint(code, driver, {'CUDA_VISIBLE_DEVICES': '0'}, self.dev(tmp, False))
                self.assertIn('no NVIDIA driver', hint)
                self.assertNotIn('CUDA_VISIBLE_DEVICES', hint)

    def test_driver_without_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn('no NVIDIA driver', p.gpu_hint(35, 0, {}, self.dev(tmp)))

    def test_visible_devices_with_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            hint = p.gpu_hint(100, 13050, {'CUDA_VISIBLE_DEVICES': ''}, self.dev(tmp))
            self.assertIn("CUDA_VISIBLE_DEVICES=''", hint)
            self.assertIn('the driver sees no CUDA GPU', p.gpu_hint(100, 13050, {}, self.dev(tmp)))

    def test_old_driver_and_arch(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn('older', p.gpu_hint(35, 12080, {}, self.dev(tmp)))
            self.assertIn('NVCCFLAGS', p.gpu_hint(209, 13050, {}, self.dev(tmp)))


@unittest.skipUnless(os.environ.get('BR_CUDA_LIVE'), 'set BR_CUDA_LIVE=1 with a CUDA toolkit')
class LiveAgreement(unittest.TestCase):
    """The preflight cudart verdict matches a real Cargo CUDA build without RUSTFLAGS."""
    ROOT = Path(__file__).resolve().parents[2]

    def agree(self, env):
        """Return Cargo's exit code after checking the preflight's build checks predicted it."""
        env = {k: v for k, v in env.items() if k not in ('RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS')}
        # The preflight is silent on success; --verbose prints a line per check.
        r = subprocess.run([sys.executable, 'tools/cuda_preflight.py', '--verbose'], cwd=self.ROOT, env=env,
                           capture_output=True, text=True, timeout=600)
        pre = r.stdout + r.stderr
        lines = [l for l in pre.splitlines() if l.split()[1:2] in (['nvcc'], ['headers'], ['cudart'])]
        ready = len(lines) == 3 and all(l.startswith('ok') for l in lines)
        with tempfile.TemporaryDirectory() as target:
            build = subprocess.run(['cargo', 'build', '--release', '--locked', '--features', 'cuda',
                                    '--bin', 'br-gpu', '--target-dir', target],
                                   cwd=self.ROOT, env=env, capture_output=True, text=True, timeout=900)
        self.assertEqual(ready, build.returncode == 0, pre + build.stderr[-2000:])
        return build.returncode

    @staticmethod
    def without_nvcc(path, tmp):
        """PATH where each directory holding nvcc is replaced by links to everything else in it."""
        dirs = []
        for d in path.split(os.pathsep):
            if d and (Path(d) / 'nvcc').exists():
                shadow = Path(tmp) / str(len(dirs))
                shadow.mkdir()
                for entry in Path(d).iterdir():
                    if entry.name != 'nvcc':
                        (shadow / entry.name).symlink_to(entry)
                d = str(shadow)
            dirs.append(d)
        return os.pathsep.join(dirs)

    def test_nvcc_on_path(self):
        self.assertIsNotNone(p.find_nvcc()[0])
        self.assertEqual(self.agree(dict(os.environ)), 0)

    def test_target_specific_nvcc_off_path(self):
        nvcc = p.find_nvcc()[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = self.without_nvcc(os.environ['PATH'], tmp)
            env = dict(os.environ, PATH=path, **{f'NVCC_{p.host_triple()}': nvcc})
            env.pop('NVCC', None)
            self.assertIsNone(shutil.which('nvcc', path=path))
            self.assertEqual(self.agree(env), 0)

    def test_empty_target_override_fails_like_cargo(self):
        env = dict(os.environ, NVCC=p.find_nvcc()[0], **{f'NVCC_{p.host_triple()}': ''})
        self.assertNotEqual(self.agree(env), 0)


class ShadowPath(unittest.TestCase):
    def test_keeps_tools_that_share_a_directory_with_nvcc(self):
        with tempfile.TemporaryDirectory() as tmp:
            usr = Path(tmp) / 'usr-bin'
            usr.mkdir()
            for name in ('nvcc', 'cc', 'cargo'):
                (usr / name).touch(mode=0o755)
            shadows = Path(tmp) / 'shadows'
            shadows.mkdir()
            path = LiveAgreement.without_nvcc(f'{usr}{os.pathsep}/nonexistent', str(shadows))
            self.assertIsNone(shutil.which('nvcc', path=path))
            self.assertIsNotNone(shutil.which('cc', path=path))
            self.assertIsNotNone(shutil.which('cargo', path=path))
            self.assertTrue(path.endswith(f'{os.pathsep}/nonexistent'))


if __name__ == '__main__':
    unittest.main()
