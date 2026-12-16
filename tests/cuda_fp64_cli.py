"""Manual integration checks for br run --fp64-accum on one trusted CUDA worker.

usage: python3 tests/cuda_fp64_cli.py WORKER SHA [unittest options]

WORKER is a worker NAME from the workers file (BR_WORKERS, else ~/.config/br/workers), reached over
SSH; SHA is the full commit to build there, which must contain tests/cuda_fp64_cli.br. Both are
required and nothing falls back to this machine: auto, local, omarchy and mac are refused, and the
environment, workers file and queue are used as they are. Not part of make test.

The scene is a 3e37 world behind a black triangle, so every camera sample is exactly 3e37 or 0 and
a pixel is m/64 * 3e37 for some whole m. 64 samples of 3e37 overflow a float32 sum, so a finite
frame of those values shows --fp64-accum took effect over the real transport, in an ordinary,
--split, --split-sequence and --grouped-lights render.
"""
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCENE = "tests/cuda_fp64_cli.br"
W, H, SPP, DEPTH, SEED = 24, 16, 64, 2, 7
WORLD = struct.unpack("<f", struct.pack("<f", 3e37))[0]
RTOL = 2.0 ** -20  # a few float32 steps of the mean
OLD = "d9a49f1408e9430518f61687364309635191e9aa"  # predates --fp64-accum
WORKER = SHA = None


def frame(path):
    """Pixels of a little-endian RGB PFM, non-finite values kept."""
    data = Path(path).read_bytes()
    header = data.split(b"\n", 3)
    assert header[:3] == [b"PF", f"{W} {H}".encode(), b"-1"], header[:3]
    return list(struct.iter_unpack("<fff", header[3]))


class Fp64AccumCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="br-fp64-cli-")
        cls.dir, cls.n = Path(cls.tmp.name), 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def br_run(self, *args, commit=None):
        argv = [sys.executable, str(ROOT / "br"), "run", "--device", WORKER,
                "--commit", commit or SHA, "--timeout", "900", *map(str, args)]
        return subprocess.run(argv, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, errors="replace", timeout=1200)

    def render(self, *options, scene=SCENE, commit=None):
        """(process, output path) of one render into a fresh empty directory."""
        type(self).n += 1
        folder = self.dir / f"out{self.n}"
        folder.mkdir()
        out = folder / "frame.pfm"
        return self.br_run(*options, scene, out, W, H, SPP, DEPTH, SEED, commit=commit), out

    def assertAnalytical(self, pixels):
        """Every pixel is m/SPP * WORLD in all channels, with both world and mask in view."""
        whole = set()
        for i, pixel in enumerate(pixels):
            m = pixel[0] / WORLD * SPP
            self.assertTrue(all(map(math.isfinite, pixel)), f"pixel {i}: {pixel}")
            self.assertAlmostEqual(m, round(m), delta=1e-3, msg=f"pixel {i}: {pixel}")
            for v in pixel:
                self.assertLessEqual(abs(v - round(m) / SPP * WORLD), RTOL * WORLD, f"pixel {i}")
            whole.add(round(m))
        self.assertIn(0, whole, "the mask must be in view")
        self.assertIn(SPP, whole, "the open world must be in view")

    def test_renders_stay_finite_and_exact(self):
        for options in ((), ("--split", 2), ("--split-sequence", 2), ("--grouped-lights",)):
            with self.subTest(options=options):
                proc, out = self.render("--backend", "cuda", "--fp64-accum", *options)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(list(out.parent.iterdir()), [out], "only the frame may be left")
                self.assertAnalytical(frame(out))

    def test_scene_overflows_without_it(self):
        proc, out = self.render("--backend", "cuda")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(all(math.isfinite(v) for p in frame(out) for v in p),
                         "a float32 sum must overflow, or this scene cannot show --fp64-accum")

    def test_rejects_other_backends_and_jobs(self):
        for options in (("--backend", "cpu"), ("--backend", "auto"), ("--backend", "metal")):
            with self.subTest(options=options):
                proc, out = self.render("--fp64-accum", *options)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("--fp64-accum", proc.stderr)
                self.assertEqual(list(out.parent.iterdir()), [])
        for job in (("--check",), ("--fixture", "cuda_dense")):
            with self.subTest(job=job):
                proc = self.br_run("--backend", "cuda", "--fp64-accum", *job)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("--fp64-accum", proc.stderr)

    def test_old_commit_fails_without_a_frame(self):
        scene = self.dir / "world.br"  # outside the checkout, so it ships as a file
        shutil.copyfile(ROOT / SCENE, scene)
        proc, out = self.render("--backend", "cuda", "--fp64-accum", scene=scene, commit=OLD)
        self.assertNotEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(list(out.parent.iterdir()), [])


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__.strip().splitlines()[2])
    WORKER, SHA = sys.argv[1:3]
    if WORKER in ("auto", "local", "omarchy", "mac"):
        sys.exit(f"cuda_fp64_cli: give a trusted worker NAME, not {WORKER}")
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        sys.exit("cuda_fp64_cli: give the full 40-character commit SHA")
    unittest.main(argv=[sys.argv[0], *sys.argv[3:]])
