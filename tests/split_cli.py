"""Manual integration checks for br run --split-sequence N on the local CPU.

usage: python3 tests/split_cli.py [-v]

Runs the real ./br run --device local --backend cpu on scenes/room.br at a tiny size, so it archives
and builds the committed HEAD through the job cache and uses the shared compute queue. BR_WORKERS is
empty so nothing leaves this machine. Not part of make test (the quiet renderer fixture covers that);
the local CPU device needs Linux.

--split-sequence N splits the one sample sequence of the request into N parts, so the merged frame
matches the unsplit render to float32 rounding (bit-identical for N = 1), unlike ordinary --split N,
which reseeds each part and only estimates the same image.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cycles_parity import read_pfm

ROOT = Path(__file__).resolve().parents[1]
W, H, SPP, DEPTH, SEED = 24, 16, 11, 4, 7
RTOL, ATOL = 2.0 ** -21, 1e-30  # a few float32 steps: each part's mean and the merge round once
ENV = dict(os.environ, BR_WORKERS="", NO_COLOR="1")


def worst(a, b):
    """Largest |a - b| in tolerances over all channels; at most 1 is a match."""
    return max(abs(x - y) / (RTOL * max(abs(x), abs(y)) + ATOL)
               for p, q in zip(a, b) for x, y in zip(p, q))


@unittest.skipUnless(sys.platform.startswith("linux"), "br run --device local --backend cpu needs Linux")
class SplitSequenceCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="br-split-cli-")
        cls.dir, cls.n, cls.frames = Path(cls.tmp.name), 0, {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def br_run(self, *args):
        """The process of one br run --device local --backend cpu with args."""
        argv = [sys.executable, str(ROOT / "br"), "run", "--device", "local", "--backend", "cpu",
                *map(str, args)]
        return subprocess.run(argv, cwd=ROOT, env=ENV, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=600)

    def run_br(self, *options, scene="scenes/room.br", seed=SEED, out=None):
        """(process, output path) of one br run into a fresh empty directory unless out is given."""
        if out is None:
            type(self).n += 1
            folder = self.dir / f"out{self.n}"
            folder.mkdir()
            out = folder / "frame.pfm"
        proc = self.br_run(*options, scene, out, W, H, SPP, DEPTH, seed)
        return proc, out

    def render_bytes(self, *options, seed=SEED, fresh=False):
        """Raw .pfm bytes of one render; fresh=True renders again instead of reusing a frame."""
        key = (options, seed)
        if fresh or key not in self.frames:
            proc, out = self.run_br(*options, seed=seed)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(list(out.parent.iterdir()), [out], "only the frame may be left behind")
            read_pfm(out, W, H)  # the frame must also be a valid PFM
            if fresh:
                return out.read_bytes()
            self.frames[key] = out
        return self.frames[key].read_bytes()

    def render(self, *options, seed=SEED):
        self.render_bytes(*options, seed=seed)
        return read_pfm(self.frames[(options, seed)], W, H)

    def assertRejected(self, proc, out):
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--split-sequence", proc.stderr)
        self.assertFalse(out.exists())

    def test_one_part_is_bit_identical(self):
        self.assertEqual(self.render_bytes("--split-sequence", 1), self.render_bytes())

    def test_rerun_of_parts_is_bit_identical(self):
        self.assertEqual(self.render_bytes("--split-sequence", 5, fresh=True),
                         self.render_bytes("--split-sequence", 5, fresh=True))

    def test_parts_match_unsplit_and_ordinary_split_does_not(self):
        for parts, seed in ((3, SEED), (5, SEED), (SPP, SEED), (3, 0), (3, 2147483647)):
            with self.subTest(parts=parts, seed=seed):
                self.assertLessEqual(worst(self.render("--split-sequence", parts, seed=seed),
                                           self.render(seed=seed)), 1.0)
        self.assertGreater(worst(self.render("--split", 3), self.render()), 1000.0,
                           "ordinary --split must miss, or this test cannot tell the modes apart")

    def test_rejects_bad_usage(self):
        for options in (("--split", 3, "--split-sequence", 3), ("--split-sequence", 0),
                        ("--split-sequence", SPP + 1), ("--split-sequence", "three"),
                        ("--split-sequence", 1025), ("--split-sequence", 2.5)):
            with self.subTest(options=options):
                self.assertRejected(*self.run_br(*options))

    def test_rejects_split_sequence_without_a_render(self):
        for job in (("--check",), ("--fixture", "split_sequence")):
            for parts in (3, 1025, "three"):
                with self.subTest(job=job, parts=parts):
                    proc = self.br_run("--split-sequence", parts, *job)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn("--split-sequence", proc.stderr)

    def test_keeps_an_existing_frame(self):
        out = self.dir / "existing.pfm"
        out.write_bytes(b"keep me")
        proc, _ = self.run_br("--split-sequence", 3, out=out)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertEqual(out.read_bytes(), b"keep me")

    def test_failed_parts_leave_nothing(self):
        bad = self.dir / "bad.br"
        bad.write_text("this is not a scene\n")
        proc, out = self.run_br("--split-sequence", 3, scene=bad)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(list(out.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
