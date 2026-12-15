"""Tests for tools/cuda_preflight.py that need no CUDA toolkit or GPU.

    python3 tests/test_cuda_preflight.py
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import cuda_preflight as p  # noqa: E402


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


class Cudart(unittest.TestCase):
    def test_rustflags_forms(self):
        env = {'RUSTFLAGS': '-L /a -L/b -L native=/c -C opt-level=3'}
        self.assertEqual(p.rustflag_dirs(env), ['/a', '/b', '/c'])
        env = {'CARGO_ENCODED_RUSTFLAGS': '-L\x1f/d\x1f-Lnative=/e', 'RUSTFLAGS': '-L /ignored'}
        self.assertEqual(p.rustflag_dirs(env), ['/d', '/e'])

    def test_cc_dir_follows_cc_rs(self):
        self.assertEqual(p.cc_dir('/opt/cuda/bin/nvcc', 'x86_64'),
                         Path('/opt/cuda/bin/../targets/x86_64-linux/lib'))

    def test_suggests_rustflags_for_toolkit_lib(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(p, 'linker_dirs', lambda env: []):
            lib = Path(tmp) / 'lib'
            lib.mkdir()
            (lib / p.LIB).touch()
            ok, text = p.check_cudart(f'{tmp}/bin/nvcc', [str(lib)], {})
            self.assertFalse(ok)
            self.assertIn(f'RUSTFLAGS="-L {lib}"', text)
            ok, text = p.check_cudart(f'{tmp}/bin/nvcc', [str(lib)], {'RUSTFLAGS': f'-L {lib}'})
            self.assertTrue(ok)

    def test_missing_everywhere(self):
        with mock.patch.object(p, 'linker_dirs', lambda env: []):
            ok, text = p.check_cudart('/nope/bin/nvcc', [], {})
        self.assertFalse(ok)
        self.assertIn('missing', text)


class GpuHint(unittest.TestCase):
    def test_hidden_devices(self):
        self.assertIn('CUDA_VISIBLE_DEVICES', p.gpu_hint(100, {'CUDA_VISIBLE_DEVICES': ''}))

    def test_driver_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn('not loaded', p.gpu_hint(100, {}, Path(tmp)))

    def test_old_driver_and_arch(self):
        self.assertIn('older', p.gpu_hint(35, {}))
        self.assertIn('NVCCFLAGS', p.gpu_hint(209, {}))


if __name__ == '__main__':
    unittest.main()
