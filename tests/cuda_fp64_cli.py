"""Manual integration checks for br run --fp64-accum on one trusted CUDA worker.

usage: python3 tests/cuda_fp64_cli.py WORKER SHA [unittest options]

WORKER is a worker NAME from the workers file, reached over SSH; SHA is the full commit to build
there, which must contain tests/cuda_fp64_cli.br. Nothing falls back to this machine (auto, local,
omarchy and mac are refused) and the environment, workers file and queue are used as they are.
Not part of make test.

The scene is a 3e37 world behind a black triangle, so every camera sample is exactly 3e37 or 0 and
the exact mean of a pixel is m/64 * 3e37 for a whole m. --fp64-accum must return that mean, finite,
for ordinary, split, split-sequence and grouped-lights renders.
"""
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

from cycles_parity import read_pfm

ROOT = Path(__file__).resolve().parents[1]
W, H, SPP, DEPTH, SEED = 24, 16, 64, 2, 7
WORLD = struct.unpack("<f", struct.pack("<f", 3e37))[0]
OLD = "d9a49f1408e9430518f61687364309635191e9aa"  # predates --fp64-accum
WORKER = SHA = None


class Fp64AccumCli(unittest.TestCase):
    def br_run(self, *args, commit=None):
        argv = [sys.executable, ROOT / "br", "run", "--device", WORKER, "--commit", commit or SHA,
                "--timeout", 900, *args]
        return subprocess.run(list(map(str, argv)), cwd=ROOT, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=1200)

    def render(self, *options, scene="tests/cuda_fp64_cli.br", commit=None):
        """(process, output path) of one render into a fresh empty directory."""
        tmp = tempfile.TemporaryDirectory(prefix="br-fp64-cli-")
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name) / "frame.pfm"
        return self.br_run(*options, scene, out, W, H, SPP, DEPTH, SEED, commit=commit), out

    def test_mean_is_exact(self):
        for options in ((), ("--split", 2), ("--split-sequence", 2), ("--grouped-lights",),
                        ("--grouped-lights", "--split-sequence", 2)):
            with self.subTest(options=options):
                proc, out = self.render("--backend", "cuda", "--fp64-accum", *options)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(list(out.parent.iterdir()), [out])
                counts = set()
                for i, pixel in enumerate(read_pfm(out, W, H)):  # also rejects non-finite values
                    m = round(pixel[0] / WORLD * SPP)
                    counts.add(m)
                    for v in pixel:
                        self.assertLessEqual(abs(v - m / SPP * WORLD), 2.0 ** -20 * WORLD,
                                             f"pixel {i}: {pixel}")
                self.assertTrue({0, SPP} <= counts, "both the mask and the open world in view")

    def test_rejects_other_backends(self):
        for backend in ("cpu", "auto", "metal"):
            with self.subTest(backend=backend):
                proc, out = self.render("--backend", backend, "--fp64-accum")
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("--fp64-accum", proc.stderr)
                self.assertEqual(list(out.parent.iterdir()), [])

    def test_rejects_check_and_fixture(self):
        for job in (("--check",), ("--fixture", "cuda_dense")):
            with self.subTest(job=job):
                proc = self.br_run("--backend", "cuda", "--fp64-accum", *job)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("--fp64-accum", proc.stderr)

    def test_old_commit_fails_without_a_frame(self):
        proc, out = self.render("--backend", "cuda", "--fp64-accum", scene="scenes/room.br",
                                commit=OLD)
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
