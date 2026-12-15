"""Exercise the CLI and queue in independent processes without renderer hardware."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = """
import sys
from pathlib import Path
from unittest.mock import patch
from tools.compute_queue import run_job
resource, kind, mark, gate = sys.argv[1:]
cmd = [sys.executable, '-c', '''
import pathlib, time, sys
pathlib.Path(sys.argv[1]).touch()
while pathlib.Path(sys.argv[2]).exists():
    time.sleep(.01)
''', mark, gate]
def probe(resource):
    busy = Path(mark).with_name('busy')
    if busy.exists():
        busy.with_name('checked').touch()
        return 'external load'
with patch('tools.compute_queue.contention', probe):
    result, elapsed = run_job(resource, cmd, interactive=kind=='interactive')
print(elapsed)
sys.exit(result.returncode)
"""


class QueueTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.env = dict(os.environ, BR_QUEUE_DIR=folder.name)
        self.gate = self.root / 'hold'
        self.gate.touch()
        self.children = []
        self.addCleanup(self.finish)

    def finish(self):
        self.gate.unlink(missing_ok=True)
        for child in self.children:
            child.communicate(timeout=5)

    def launch(self, name, kind='benchmark', resource='cpu', hold=False):
        child = subprocess.Popen(
            [sys.executable, '-c', DRIVER, resource, kind, self.root / name,
             self.gate if hold else self.root / 'absent'], env=self.env,
            cwd=ROOT, text=True, stdout=subprocess.PIPE)
        self.children.append(child)
        return child

    def queue(self, *args):
        return subprocess.check_output([ROOT / 'br', 'queue', *args],
                                       env=self.env, text=True).splitlines()[1:]

    def until(self, predicate):
        deadline = time.monotonic() + 6
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail(str(self.queue()))
            time.sleep(.02)

    def test_priority_parallelism_and_clock(self):
        self.launch('first', hold=True)
        self.until((self.root / 'first').exists)
        bench = self.launch('bench')
        self.until(lambda: len(self.queue()) == 2)
        self.launch('interactive', 'interactive', hold=True)
        self.until(lambda: len(self.queue()) == 3)
        gpu = self.launch('gpu', resource='gpu')
        self.assertEqual(gpu.wait(timeout=5), 0)
        self.assertFalse((self.root / 'bench').exists())
        self.assertFalse((self.root / 'interactive').exists())
        time.sleep(.4)
        self.queue('cancel', self.queue()[0].split()[0])
        self.until((self.root / 'interactive').exists)
        self.assertFalse((self.root / 'bench').exists())
        self.gate.unlink()
        self.assertLess(float(bench.communicate(timeout=5)[0]), .4)
        self.assertTrue((self.root / 'bench').exists())

    def test_busy_probe_allows_interactive_and_preserves_fifo(self):
        busy = self.root / 'busy'
        busy.touch()
        first = self.launch('first', hold=True)
        self.until((self.root / 'checked').exists)
        second = self.launch('second')
        self.until(lambda: len(self.queue()) == 2)
        self.assertEqual(self.launch('frame', 'interactive').wait(timeout=5), 0)
        self.assertFalse((self.root / 'first').exists())
        busy.unlink()
        self.until((self.root / 'first').exists)
        self.assertFalse((self.root / 'second').exists())
        self.gate.unlink()
        self.assertEqual(first.wait(timeout=5), 0)
        self.assertEqual(second.wait(timeout=5), 0)

    def test_cancel_waiting_and_running(self):
        active = self.launch('active', hold=True)
        self.until((self.root / 'active').exists)
        queued = self.launch('queued')
        self.until(lambda: len(self.queue()) == 2)
        for child in (queued, active):
            self.queue('cancel', self.queue()[-1].split()[0])
            self.assertEqual(child.wait(timeout=5), 130)
        self.assertFalse((self.root / 'queued').exists())
        self.assertEqual(self.queue(), [])

    def test_crash_preserves_live_renderer_lock(self):
        owner = self.launch('orphan', hold=True)
        self.until((self.root / 'orphan').exists)
        owner.kill()
        owner.wait(timeout=5)
        self.assertIn('running', self.queue()[0])
        waiting = self.launch('next')
        self.until(lambda: len(self.queue()) == 2)
        waiting.kill()
        waiting.wait(timeout=5)
        self.assertEqual(len(self.queue()), 1)
        self.gate.unlink()
        self.until(lambda: not self.queue())
        self.assertEqual(self.launch('again').wait(timeout=5), 0)


if __name__ == '__main__':
    unittest.main()
