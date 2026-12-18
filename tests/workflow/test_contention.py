"""Tests for tools/contention.py.

    python3 tests/workflow/test_contention.py
    BR_CONTENTION_LIVE=1 python3 tests/workflow/test_contention.py  # + live CPU load
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import contention as c  # noqa: E402


def fake_run(outputs):
    """_run replacement answering by argv[0] (None means tool absent)."""
    def run(argv):
        out = outputs.get(argv[0])
        return out(argv) if callable(out) else out
    return run


class Parsers(unittest.TestCase):
    def test_proc_stat(self):
        busy, total = c.parse_proc_stat(
            'cpu  100 5 50 800 20 3 2 1 0 0\ncpu0 1 1 1 1 1 1 1 1 0 0\n')
        self.assertEqual((busy, total), (161, 981))

    def test_pid_stat_with_spaces_and_parens(self):
        text = '42 (Web (Content)) R 1 42 42 0 -1 0 0 0 0 0 70 30 0 0 20 0'
        self.assertEqual(c.parse_pid_stat(text), ('Web (Content)', 100))

    def test_ps(self):
        rows = c.parse_ps('  1  0.0 /sbin/launchd\n 99 85,5 /usr/bin/yes\n'
                          ' 7 50.0 me\ngarbage\n', ignore={7})
        self.assertEqual(rows[0], (85.5, 'yes', 99))
        self.assertEqual(len(rows), 2)

    def test_nvidia(self):
        self.assertEqual(
            c.parse_nvidia_util('0, NVIDIA GeForce RTX 5060, 97\n'
                                '1, Tesla, [N/A]\n'),
            [('0', 'NVIDIA GeForce RTX 5060', 97.0)])
        pmon = (
            '# gpu   pid  type  sm  mem  enc  dec  jpg  ofa  command\n'
            '# Idx     #   C/G   %    %    %    %    %    %  name\n'
            '    0  1637     G   0    2    -    -    -    -  Hyprland\n'
            '    0  4242     C  93   40    -    -    -    -  blender --bg x\n'
            '    0  1789   C+G   -    -    -    -    -    -  hex\n'
            '    0     5     C  20    1    -    -    -    -  python3\n')
        self.assertEqual(c.parse_pmon(pmon, ignore={5}),
                         [(93, 'blender', 4242)])

    def test_ioreg(self):
        text = ('| "PerformanceStatistics" = {"Device Utilization %"=37,'
                '"Renderer Utilization %"=30}\n'
                '| "PerformanceStatistics" = {"Device Utilization %"=4}')
        self.assertEqual(c.parse_ioreg(text), 37)
        self.assertIsNone(c.parse_ioreg('nothing'))


class Probes(unittest.TestCase):
    def test_bad_resource(self):
        with self.assertRaises(ValueError):
            c.contention('tpu')

    def test_all_tools_absent_is_quiet(self):
        with mock.patch.object(c, '_run', fake_run({})), \
             mock.patch.object(c, '_amd_sysfs', lambda limit: None):
            self.assertIsNone(c._gpu(set()))
            self.assertIsNone(c._cpu_ps(0.5, set()))
            self.assertIsNone(c._metal(15))
            self.assertIsNone(c._cpu_linux(0, 0.5, set(), proc='/nonexistent'))

    def test_real_run_of_missing_binary(self):
        self.assertIsNone(c._run(['br-definitely-not-a-tool-xyz']))

    def nv(self, utils, pmon=''):
        samples = iter(utils)
        return fake_run({'nvidia-smi': lambda a:
                         pmon if a[1] == 'pmon' else next(samples)})

    def test_nvidia_busy_names_culprit(self):
        pmon = '    0  4242  C  93  40  -  -  -  -  blender\n'
        with mock.patch.object(c, '_run', self.nv(['0, RTX, 90\n'] * 2, pmon)), \
             mock.patch.object(c.time, 'sleep'):
            self.assertEqual(c._nvidia(15, set()),
                             'gpu busy: RTX 90% (blender[4242] sm 93%)')

    def test_nvidia_quiet_with_idle_contexts(self):
        pmon = '    0  1789  C+G  -  -  -  -  -  -  hex\n'
        with mock.patch.object(c, '_run', self.nv(['0, RTX, 2\n'], pmon)):
            self.assertIsNone(c._nvidia(15, set()))

    def test_nvidia_spike_ignored(self):
        with mock.patch.object(c, '_run', self.nv(['0, RTX, 80\n', '0, RTX, 2\n'])), \
             mock.patch.object(c.time, 'sleep'):
            self.assertIsNone(c._nvidia(15, set()))

    def test_nvidia_without_pmon(self):
        with mock.patch.object(c, '_run', self.nv(['0, RTX, 50\n'] * 2, None)), \
             mock.patch.object(c.time, 'sleep'):
            self.assertEqual(c._nvidia(15, set()), 'gpu busy: RTX 50%')

    def test_metal(self):
        busy = '"PerformanceStatistics" = {"Device Utilization %"=60}'
        with mock.patch.object(c, '_run', fake_run({'ioreg': busy})), \
             mock.patch.object(c.time, 'sleep'):
            self.assertEqual(c._metal(15), 'gpu busy: Metal device 60% busy')
        idle = busy.replace('60', '2')
        with mock.patch.object(c, '_run', fake_run({'ioreg': idle})):
            self.assertIsNone(c._metal(15))

    def test_darwin_gpu_uses_metal(self):
        with mock.patch.object(c.sys, 'platform', 'darwin'), \
             mock.patch.object(c, '_metal', lambda limit: 'm'):
            self.assertEqual(c._gpu(set()), 'm')

    def test_amd_sysfs(self):
        with tempfile.TemporaryDirectory() as drm:
            os.makedirs(f'{drm}/card0/device')
            os.makedirs(f'{drm}/card0-DP-1')
            Path(f'{drm}/card0/device/gpu_busy_percent').write_text('88\n')
            self.assertEqual(c._amd_sysfs(15, drm), 'gpu busy: card0 88% busy')
            self.assertIsNone(c._amd_sysfs(95, drm))
        self.assertIsNone(c._amd_sysfs(15, '/nonexistent'))

    def test_cpu_ps(self):
        text = '1 0.0 init\n2 180.0 /usr/bin/stress\n3 0.1 sh\n'
        with mock.patch.object(c, '_run', fake_run({'ps': text})):
            reason = c._cpu_ps(0.5, set())
        self.assertIn('1.8 of', reason)
        self.assertIn('stress[2] 1.8', reason)

    def test_env_threshold(self):
        with mock.patch.dict(os.environ, {'BR_CONTENTION_GPU': 'junk'}):
            self.assertEqual(c._env_float('BR_CONTENTION_GPU', 15), 15)


@unittest.skipUnless(os.path.exists('/proc/stat'), 'needs Linux /proc')
class LiveLinux(unittest.TestCase):
    """Real host: a busy loop child must flip the CPU probe to busy."""

    @unittest.skipUnless(os.environ.get('BR_CONTENTION_LIVE'),
                         'set BR_CONTENTION_LIVE=1; briefly loads 2 cores')
    def test_detects_spinning_child(self):
        n = 2
        kids = [subprocess.Popen([sys.executable, '-c', 'while 1: pass'])
                for _ in range(n)]
        try:
            time.sleep(0.3)
            with mock.patch.dict(os.environ, {'BR_CONTENTION_CPU': '1.5',
                                              'BR_CONTENTION_WINDOW': '0.5'}):
                reason = c.contention('cpu')
        finally:
            for k in kids:
                k.kill()
                k.wait()
        self.assertIsNotNone(reason)
        self.assertIn('python', reason)

    def test_returns_str_or_none(self):
        for r in ('cpu', 'gpu'):
            out = c.contention(r)
            self.assertTrue(out is None or out.startswith(r + ' busy'), out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
