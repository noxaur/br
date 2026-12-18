"""Tests for tools/job_cache.py: caching, privacy, corruption, eviction and cross-process locking."""
import fcntl
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import job_cache  # noqa: E402

KEY = "ab" * 32
OTHER = "cd" * 32
DRIVER = """
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import job_cache
key, exe, counter, started, delay = sys.argv[2:]
def build():
    with open(counter, 'a') as f:
        f.write('x')
    Path(started).touch()
    time.sleep(float(delay))
    Path(exe).write_bytes(b'built ' + key.encode())
print(job_cache.materialize(key, Path(exe), build))
"""


def mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


class JobCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.cache = self.base / "cache"
        self.scratch = self.base / "job"
        self.scratch.mkdir()
        env = {"BR_JOB_CACHE_DIR": str(self.cache)}
        self.env = mock.patch.dict(os.environ, env)
        self.env.start()
        os.environ.pop("BR_JOB_CACHE", None)
        self.builds = []

    def tearDown(self):
        self.env.stop()
        for path in self.base.rglob("*"):
            if not path.is_symlink():
                path.chmod(0o700)
        self.tmp.cleanup()

    def builder(self, data=b"\x7fELF payload", exe=None):
        exe = exe or self.scratch / "renderer"

        def build():
            self.builds.append(exe)
            exe.write_bytes(data)
        return build

    def run_once(self, key=KEY, data=b"\x7fELF payload", name="renderer"):
        exe = self.scratch / name
        return job_cache.materialize(key, exe, self.builder(data, exe)), exe

    def entries(self):
        return sorted(p.name for p in (self.cache / "objects").iterdir())

    def test_miss_then_hit_copies_private_executable(self):
        self.assertEqual(self.run_once()[0], "miss")
        result, exe = self.run_once(name="again")
        self.assertEqual(result, "hit")
        self.assertEqual(len(self.builds), 1)
        self.assertEqual(exe.read_bytes(), b"\x7fELF payload")
        self.assertEqual(mode(exe), 0o700)
        self.assertEqual(mode(self.cache), 0o700)
        [entry] = (self.cache / "objects").iterdir()
        self.assertEqual(mode(entry), 0o400)
        self.assertEqual(entry.stat().st_nlink, 1)
        self.assertNotEqual(entry.stat().st_ino, exe.stat().st_ino)
        self.assertEqual(list(self.scratch.glob(".*")), [])

    def test_opt_out_and_bad_keys(self):
        with mock.patch.dict(os.environ, {"BR_JOB_CACHE": "0"}):
            self.assertEqual(self.run_once()[0], "bypass")
        self.assertFalse(self.cache.exists())
        with self.assertRaises(ValueError):
            job_cache.materialize("AB" * 32, self.scratch / "x", self.builder())
        self.assertEqual(len(self.builds), 1)

    def test_unsafe_root_bypasses_without_touching_it(self):
        self.cache.mkdir(mode=0o755)
        self.cache.chmod(0o755)
        self.assertEqual(self.run_once()[0], "bypass")
        self.assertEqual(list(self.cache.iterdir()), [])
        self.cache.rmdir()
        target = self.base / "elsewhere"
        target.mkdir(mode=0o700)
        self.cache.symlink_to(target)
        self.assertEqual(self.run_once()[0], "bypass")
        self.assertEqual(list(target.iterdir()), [])
        self.cache.unlink()
        self.assertEqual(self.run_once()[0], "miss")
        with mock.patch("os.geteuid", return_value=os.geteuid() + 1):
            self.assertEqual(self.run_once()[0], "bypass")
        self.assertEqual(len(self.builds), 4)

    def test_build_errors_propagate_once(self):
        def broken():
            self.builds.append(None)
            raise RuntimeError("compiler failed")
        with self.assertRaisesRegex(RuntimeError, "compiler failed"):
            job_cache.materialize(KEY, self.scratch / "renderer", broken)
        with mock.patch.dict(os.environ, {"BR_JOB_CACHE_DIR": str(self.base / "file")}):
            (self.base / "file").write_text("")
            with self.assertRaises(RuntimeError):
                job_cache.materialize(KEY, self.scratch / "renderer", broken)
        self.assertEqual(len(self.builds), 2)
        self.assertEqual(self.entries(), [])
        self.assertEqual(self.run_once()[0], "miss")

    def test_corrupt_and_symlinked_entries_are_rebuilt(self):
        self.run_once()
        [entry] = (self.cache / "objects").iterdir()
        entry.chmod(0o600)
        entry.write_bytes(b"\x7fELF payloaX")
        entry.chmod(0o400)
        result, exe = self.run_once(name="second")
        self.assertEqual((result, exe.read_bytes()), ("miss", b"\x7fELF payload"))

        [entry] = (self.cache / "objects").iterdir()
        entry.chmod(0o500)  # executable cache bytes are not trusted
        self.assertEqual(self.run_once()[0], "miss")

        [entry] = (self.cache / "objects").iterdir()
        decoy = self.base / "decoy"
        decoy.write_bytes(b"\x7fELF payload")
        decoy.chmod(0o400)
        entry.unlink()
        entry.symlink_to(decoy)
        self.assertEqual(self.run_once()[0], "miss")
        self.assertTrue(decoy.exists())
        self.assertEqual(len(self.builds), 4)
        self.assertEqual(self.run_once()[0], "hit")

    def test_eviction_by_count_and_bytes(self):
        keys = ["%064x" % i for i in range(4)]
        with mock.patch.object(job_cache, "MAX_ENTRIES", 2):
            for index, key in enumerate(keys):
                self.run_once(key)
                os.utime(next((self.cache / "objects").glob(key + ".*")), (index, index), follow_symlinks=False)
            self.assertEqual(len(self.entries()), 2)
            self.assertEqual(self.run_once(keys[3])[0], "hit")
            self.assertEqual(self.run_once(keys[0])[0], "miss")
        with mock.patch.object(job_cache, "MAX_BYTES", 30):
            self.assertEqual(self.run_once(OTHER, b"y" * 20)[0], "miss")
            self.assertEqual([e.split(".")[0] for e in self.entries()], [OTHER])
            self.assertEqual(self.run_once(KEY, b"z" * 31)[0], "bypass")
            self.assertEqual(self.run_once(OTHER)[0], "hit")

    def test_lock_files_are_bounded_and_waits_time_out(self):
        for i in range(200):
            self.run_once("%064x" % (i * 7919))
        self.assertLessEqual(len(list((self.cache / "locks").iterdir())), job_cache.LOCK_SLOTS)
        slot = self.cache / "locks" / ("%02x.lock" % (int(OTHER[:8], 16) % job_cache.LOCK_SLOTS))
        with open(slot, "a") as held, mock.patch.object(job_cache, "LOCK_TIMEOUT", 0.2):
            fcntl.flock(held, fcntl.LOCK_EX)
            started = time.monotonic()
            self.assertEqual(self.run_once(OTHER)[0], "bypass")
            self.assertLess(time.monotonic() - started, 5)

    def test_stale_temporaries_are_cleaned(self):
        self.run_once()
        stale = self.cache / "tmp" / "1.dead"
        stale.write_bytes(b"partial")
        os.utime(stale, (0, 0))
        self.run_once(OTHER)
        self.assertFalse(stale.exists())

    def test_hit_creates_job_dir_and_rejects_symlinked_one(self):
        self.run_once()
        exe = self.scratch / "fresh" / "build" / "renderer"
        self.assertEqual(job_cache.materialize(KEY, exe, self.builder()), "hit")
        self.assertEqual(exe.read_bytes(), b"\x7fELF payload")
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        (self.scratch / "linked").symlink_to(elsewhere)
        with self.assertRaises(OSError):
            job_cache.materialize(KEY, self.scratch / "linked" / "renderer", self.builder())
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertEqual(len(self.builds), 1)

    def test_empty_or_missing_builds_are_not_published(self):
        self.assertEqual(self.run_once(data=b"")[0], "bypass")
        self.assertEqual(job_cache.materialize(KEY, self.scratch / "never", lambda: None), "bypass")
        self.assertEqual(self.entries(), [])

    def test_portability_failures_do_not_break_caching(self):
        real_fsync, refused = os.fsync, []

        def fsync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                refused.append(fd)
                raise OSError(22, "Invalid argument")
            return real_fsync(fd)
        with mock.patch("os.fsync", fsync), mock.patch("os.utime", side_effect=NotImplementedError):
            self.assertEqual(self.run_once()[0], "miss")
            self.assertEqual(self.run_once()[0], "hit")
        self.assertTrue(refused)
        with mock.patch("fcntl.flock", side_effect=OSError(95, "Operation not supported")):
            self.assertEqual(self.run_once(OTHER)[0], "bypass")
        self.assertEqual(len(self.builds), 2)

    def test_partial_init_failure_closes_descriptors(self):
        (self.cache / "tmp").mkdir(parents=True, mode=0o700)
        self.cache.chmod(0o700)
        (self.cache / "tmp").chmod(0o755)
        opened, real_open, real_close = set(), os.open, os.close

        def track_open(*args, **kw):
            fd = real_open(*args, **kw)
            opened.add(fd)
            return fd

        def track_close(fd):
            opened.discard(fd)
            real_close(fd)
        with mock.patch("os.open", track_open), mock.patch("os.close", track_close):
            self.assertEqual(self.run_once()[0], "bypass")
        self.assertEqual(opened, set())

    def spawn(self, key, name, delay):
        exe, started = self.scratch / name, self.scratch / (name + ".started")
        proc = subprocess.Popen([sys.executable, "-c", DRIVER, str(ROOT / "tools"), key, str(exe),
                                 str(self.base / "count"), str(started), str(delay)],
                                stdout=subprocess.PIPE, text=True)
        return proc, exe, started

    def test_waiter_sees_publication_after_empty_scan(self):
        exe = self.scratch / "waiter"
        with job_cache._Cache() as waiter:
            self.assertFalse(waiter.restore(KEY, exe))
            self.assertEqual(self.run_once()[0], "miss")
            # Model Btrfs retaining the empty listing on the original open directory.
            listdir = os.listdir

            def stale_listing(fd):
                return [] if fd == waiter.objects else listdir(fd)

            with mock.patch("os.listdir", side_effect=stale_listing):
                self.assertTrue(waiter.restore(KEY, exe))
            self.assertEqual(exe.read_bytes(), b"\x7fELF payload")

    def test_concurrent_processes_build_once(self):
        procs = [self.spawn(KEY, "exe%d" % i, 0.5) for i in range(6)]
        results = [proc.communicate(timeout=60)[0].strip() for proc, _, _ in procs]
        self.assertEqual(sorted(results), ["hit"] * 5 + ["miss"])
        self.assertEqual((self.base / "count").read_text(), "x")
        for result, (_, exe, _) in zip(results, procs):
            self.assertEqual(exe.read_bytes(), b"built " + KEY.encode())
            if result == "hit":
                self.assertEqual(mode(exe), 0o700)

    def test_killed_builder_releases_lock(self):
        first, _, started = self.spawn(KEY, "first", 60)
        try:
            deadline = time.monotonic() + 30
            while not started.exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.02)
            second, exe, _ = self.spawn(KEY, "second", 0)
            time.sleep(0.3)
            self.assertIsNone(second.poll())
            first.send_signal(signal.SIGKILL)
            self.assertEqual(second.communicate(timeout=30)[0].strip(), "miss")
            self.assertEqual(exe.read_bytes(), b"built " + KEY.encode())
            self.assertEqual((self.base / "count").read_text(), "xx")
            self.assertEqual(self.run_once()[0], "hit")
        finally:
            first.kill()
            first.communicate()


if __name__ == "__main__":
    unittest.main()
