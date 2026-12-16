"""Black-box regression tests for br run --split-sequence N on the local CPU. No GPU, SSH or network.

Every case runs the real ./br run --device local --backend cpu on the public scene scenes/room.br at a
tiny size and sample count, pinned to the commit HEAD named when the tests start, and compares frames:

  --split-sequence N splits the one sample sequence of the request into N parts, so its merged frame
  matches the unsplit render to float32 rounding (bit-identical for N = 1), unlike ordinary --split N,
  which gives each part its own seed and so only estimates the same image.

The job builds that commit through the private executable cache, so a warm run takes about a second
and a cold build a few. Scratch lives in a private directory under ~/.cache (TMPDIR for the jobs too),
the compute queue is private, and the workers file is ~/.cache/br-demo/workers when present, else off.
"""
import array
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCENE = "scenes/room.br"
WIDTH, HEIGHT, SPP, DEPTH, SEED = 24, 16, 11, 4, 7
EDGE_SEED = 2147483647
# Each part's float32 average rounds once and the merge rounds once more, so a merged pixel may sit a
# couple of float32 steps from the unsplit one. Relative 2^-21 allows four steps; ordinary --split
# misses by percent.
RTOL = 2.0 ** -21
ATOL = 1e-30
RUN_TIMEOUT = 300


def git_head():
    if not shutil.which("git"):
        return None
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD^{commit}"],
                          capture_output=True, text=True, env=env)
    return proc.stdout.strip() if proc.returncode == 0 else None


HEAD = git_head()


def read_pfm(path):
    """(width, height, array('f') of RGB values in file order) of an RGB PFM file."""
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", f"{path} is not an RGB PFM"
        width, height = map(int, f.readline().split())
        scale = float(f.readline())
        data = array.array("f")
        data.frombytes(f.read())
    if (scale < 0) != (sys.byteorder == "little"):
        data.byteswap()
    assert len(data) == 3 * width * height, f"{path} has {len(data)} values for {width}x{height}"
    return width, height, data


def worst(a, b):
    """The largest |a - b| / (RTOL * max(|a|, |b|) + ATOL) over all values; at most 1 is a match."""
    return max(abs(x - y) / (RTOL * max(abs(x), abs(y)) + ATOL) for x, y in zip(a, b))


@unittest.skipUnless(HEAD, "needs git and a br checkout with a HEAD commit")
@unittest.skipUnless(os.name == "posix", "br run --device local needs a POSIX machine")
class SplitSequenceCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache = Path.home() / ".cache"
        cache.mkdir(parents=True, exist_ok=True)
        cls.scratch = Path(tempfile.mkdtemp(prefix="br-split-sequence-tests.", dir=cache))
        os.chmod(cls.scratch, 0o700)
        (cls.scratch / "tmp").mkdir(mode=0o700)
        (cls.scratch / "queue").mkdir(mode=0o700)
        workers = Path.home() / ".cache" / "br-demo" / "workers"
        cls.env = {k: v for k, v in os.environ.items()
                   if not k.startswith("GIT_") and k not in ("BR_OMARCHY_HOST", "BR_MAC_HOST")}
        cls.env.update(TMPDIR=str(cls.scratch / "tmp"), BR_QUEUE_DIR=str(cls.scratch / "queue"),
                       BR_WORKERS=str(workers) if workers.is_file() else "", NO_COLOR="1")
        cls.serial = 0
        cls.frames = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.scratch, ignore_errors=True)

    def folder(self):
        """A new empty directory for one output frame."""
        type(self).serial += 1
        path = self.scratch / f"out{self.serial}"
        path.mkdir()
        return path

    def br_run(self, *options, scene=SCENE, frame, width=WIDTH, height=HEIGHT, spp=SPP, seed=SEED):
        argv = [sys.executable, str(ROOT / "br"), "run", "--device", "local", "--backend", "cpu",
                "--commit", HEAD, "--timeout", str(RUN_TIMEOUT - 30), *map(str, options),
                str(scene), str(frame), str(width), str(height), str(spp), str(DEPTH), str(seed)]
        return subprocess.run(argv, cwd=ROOT, env=self.env, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, errors="replace", timeout=RUN_TIMEOUT)

    def render(self, *options, seed=SEED, spp=SPP):
        """The frame values of a successful run; the output directory must hold only the frame."""
        key = (options, seed, spp)
        if key not in self.frames:
            folder = self.folder()
            frame = folder / "frame.pfm"
            proc = self.br_run(*options, frame=frame, seed=seed, spp=spp)
            self.assertEqual(proc.returncode, 0, f"br run {' '.join(map(str, options))} failed:\n{proc.stderr}")
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["frame.pfm"],
                             "a successful run must leave only its frame in the output directory")
            width, height, data = read_pfm(frame)
            self.assertEqual((width, height), (WIDTH, HEIGHT))
            self.frames[key] = data
        return self.frames[key]

    def assertMatches(self, split, unsplit, what):
        score = worst(split, unsplit)
        self.assertLessEqual(score, 1.0, f"{what} is {score:.3g} tolerances from the unsplit frame")

    def assertUsage(self, proc, *needles):
        """Exit status 2 from br run's own validation, naming --split-sequence, not argparse's guess."""
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertNotIn("unrecognized arguments", proc.stderr)
        for needle in needles:
            self.assertIn(needle, proc.stderr)

    # Frames

    def test_unsplit_frame_is_not_flat(self):
        data = self.render()
        self.assertTrue(all(value == value and abs(value) != float("inf") for value in data))
        lum = [data[i] + data[i + 1] + data[i + 2] for i in range(0, len(data), 3)]
        self.assertGreater(max(lum), 0.0)
        self.assertGreater(len({round(v, 6) for v in lum}), WIDTH * HEIGHT // 4,
                           "the comparison needs a varied image, not a flat one")

    def test_one_part_is_bit_identical_to_unsplit(self):
        self.assertEqual(self.render("--split-sequence", 1).tobytes(), self.render().tobytes())

    def test_uneven_parts_match_unsplit(self):
        unsplit = self.render()
        for parts in (3, 5):
            with self.subTest(parts=parts):
                self.assertMatches(self.render("--split-sequence", parts), unsplit,
                                   f"--split-sequence {parts} of {SPP} spp")

    def test_one_sample_per_part_matches_unsplit(self):
        self.assertMatches(self.render("--split-sequence", SPP), self.render(),
                           f"--split-sequence {SPP} of {SPP} spp")

    def test_edge_seeds_match_unsplit(self):
        for seed in (0, EDGE_SEED):
            with self.subTest(seed=seed):
                self.assertMatches(self.render("--split-sequence", 3, seed=seed), self.render(seed=seed),
                                   f"--split-sequence 3 with seed {seed}")

    def test_differs_from_ordinary_split(self):
        """Ordinary --split reseeds each part, so it must miss the unsplit frame where the sequence split does not."""
        unsplit = self.render()
        for parts in (3, 5):
            with self.subTest(parts=parts):
                self.assertGreater(worst(self.render("--split", parts), unsplit), 1000.0,
                                   "ordinary --split no longer differs from unsplit; this test cannot "
                                   "tell the two modes apart")
                self.assertMatches(self.render("--split-sequence", parts), unsplit,
                                   f"--split-sequence {parts}")

    def test_repeats_are_bit_identical(self):
        first = self.render("--split-sequence", 5)
        folder = self.folder()
        proc = self.br_run("--split-sequence", 5, frame=folder / "again.pfm")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(read_pfm(folder / "again.pfm")[2].tobytes(), first.tobytes())

    # Usage errors

    def test_rejects_both_split_options(self):
        folder = self.folder()
        proc = self.br_run("--split", 3, "--split-sequence", 3, frame=folder / "frame.pfm")
        self.assertUsage(proc, "--split-sequence", "--split ")
        self.assertEqual(list(folder.iterdir()), [])

    def test_rejects_check_and_fixture(self):
        for job in (["--check"], ["--fixture", "inputs"]):
            with self.subTest(job=job[0]):
                argv = [sys.executable, str(ROOT / "br"), "run", "--device", "local", "--backend", "cpu",
                        "--commit", HEAD, "--split-sequence", "2", *job]
                proc = subprocess.run(argv, cwd=ROOT, env=self.env, stdin=subprocess.DEVNULL,
                                      capture_output=True, text=True, timeout=RUN_TIMEOUT)
                self.assertUsage(proc, "--split-sequence")

    def test_rejects_bad_counts(self):
        for count in ("0", "-1", str(SPP + 1), "1025", "2.5", "three"):
            with self.subTest(count=count):
                folder = self.folder()
                proc = self.br_run("--split-sequence", count, frame=folder / "frame.pfm")
                self.assertUsage(proc, "--split-sequence")
                self.assertEqual(list(folder.iterdir()), [], "a rejected run must not write anything")

    # Output atomicity

    def test_never_replaces_an_existing_frame(self):
        folder = self.folder()
        frame = folder / "frame.pfm"
        frame.write_bytes(b"keep me")
        proc = self.br_run("--split-sequence", 3, frame=frame)
        self.assertUsage(proc, "already exists")
        self.assertEqual(frame.read_bytes(), b"keep me")
        self.assertEqual(list(folder.iterdir()), [frame])

    def test_failed_parts_leave_no_frame_or_scratch(self):
        """A scene every part rejects fails the run with nothing left beside the output."""
        bad = self.scratch / f"bad{self.serial}.br"
        bad.write_text("this is not a scene\n")
        folder = self.folder()
        proc = self.br_run("--split-sequence", 3, scene=bad, frame=folder / "frame.pfm")
        self.assertNotIn("unrecognized arguments", proc.stderr)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertTrue(proc.stderr.startswith("br run: "), proc.stderr)
        self.assertEqual(list(folder.iterdir()), [], "a failed run must leave no frame or part files")


if __name__ == "__main__":
    unittest.main()
