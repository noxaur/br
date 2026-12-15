"""Exercise the Mac reverse path without a Mac, SSH or renderer.

A fake `ssh` on PATH runs the remote script locally under a temporary HOME
and stands in for `-R` with a relay that, like sshd, leaves its socket behind.
"""
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import job_reverse  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"

FAKE_SSH = r'''#!/usr/bin/env python3
import os, signal, socket, subprocess, sys, threading
args = sys.argv[1:]
with open(os.environ["FAKE_SSH_LOG"], "a") as log:
    log.write(" ".join(args) + "\n")
home = os.environ["FAKE_REMOTE_HOME"]
if "-R" in args:
    remote, local = args[args.index("-R") + 1].split(":")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(remote)
    except OSError as exc:
        print(f"Error: remote port forwarding failed for listen path {remote}", file=sys.stderr)
        sys.exit(255)
    srv.listen(16)
    signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
    def pump(a, b):
        try:
            while data := a.recv(65536):
                b.sendall(data)
            b.shutdown(socket.SHUT_WR)
        except OSError:
            pass
    while True:
        conn, _ = srv.accept()
        out = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        out.connect(local)
        threading.Thread(target=pump, args=(conn, out), daemon=True).start()
        threading.Thread(target=pump, args=(out, conn), daemon=True).start()
i = args.index("sh")
env = dict(os.environ, HOME=home)
sys.exit(subprocess.run(args[i:], env=env).returncode)
'''

# Runs connect in its own process with the Mac-side transport faked.
DRIVER = """
import sys, time, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools import job_reverse
def local_probe(timeout):
    return {"backends": ["cpu", "metal"], "queue": {"gpu": 0}, "load": {"gpu": 0.0}}
def local_run(archive, sha, backend, args, timeout):
    if args and args[0] != "--fixture":
        Path(args[1]).write_bytes(b"PF\\n" + Path(args[0]).read_bytes())
fake = types.SimpleNamespace(local_probe=local_probe, local_run=local_run)
job_reverse.transport = lambda: fake
sys.exit(job_reverse.main(sys.argv[2:]))
"""


class FakeApi:
    """Mac-side local_probe/local_run plus Omarchy-side archive_commit."""

    def __init__(self):
        self.calls = []
        self.gate = None
        self.started = threading.Event()
        self.error = None
        self.during = None
        self.frame = b"PF\n2 1\n-1\n" + bytes(24)

    def archive_commit(self, sha):
        return b"archive-of-" + sha.encode()

    def local_probe(self, timeout):
        return {"backends": ["cpu", "metal"], "queue": {"gpu": len(self.calls)},
                "load": {"gpu": 0.25}}

    def local_run(self, archive, sha, backend, args, timeout):
        scene = None
        if len(args) == 7:
            scene = Path(args[0]).read_bytes() if os.path.isabs(args[0]) else args[0]
        self.calls.append((archive, sha, backend, list(args), timeout, scene))
        self.started.set()
        if self.gate is not None and not self.gate.wait(timeout):
            raise TimeoutError("render took too long")
        if self.during is not None:
            self.during()
        if self.error:
            raise RuntimeError(self.error)
        if len(args) == 7:
            Path(args[1]).write_bytes(self.frame)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="brrev-", dir="/tmp")
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.api = FakeApi()
        worker_dir = self.dir / "mac"
        worker_dir.mkdir(mode=0o700)
        self.sock = worker_dir / "w.sock"
        self.worker, _ = job_reverse.serve(self.sock, api=lambda: self.api)
        self.addCleanup(self.worker.server_close)
        self.addCleanup(self.worker.shutdown)
        patcher = mock.patch.object(job_reverse, "transport", lambda: self.api)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.host = f"unix:{self.sock}"
        self.scene = self.dir / "scene.br"
        self.scene.write_bytes(b"camera 0 0 3 0 0 0 0 1 0 40\n")

    def render_args(self, output):
        return [str(self.scene), str(output), "2", "1", "4", "3", "7"]

    def test_socket_is_private(self):
        self.assertEqual(stat.S_IMODE(self.sock.stat().st_mode) & 0o077, 0)

    def test_probe_reports_metal_only(self):
        info = job_reverse.probe(self.host, 5)
        self.assertEqual(info["backends"], ["metal"])
        self.assertEqual(info["load"], {"gpu": 0.25})

    def test_render_ships_archive_and_scene_and_returns_frame(self):
        out = self.dir / "out.pfm"
        self.assertIsNone(job_reverse.run(self.host, SHA, "metal", self.render_args(out), 30))
        self.assertEqual(out.read_bytes(), self.api.frame)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        archive, sha, backend, args, timeout, scene = self.api.calls[0]
        self.assertEqual((archive, sha, backend), (b"archive-of-" + SHA.encode(), SHA, "metal"))
        self.assertEqual(scene, self.scene.read_bytes())
        self.assertEqual(args[2:], ["2", "1", "4", "3", "7"])
        self.assertTrue(args[0].startswith(str(self.sock.parent)))
        self.assertLess(timeout, 30)
        self.assertEqual([p.name for p in self.dir.iterdir() if p.name.endswith(".part")], [])
        self.assertEqual(list((self.sock.parent / "scratch").iterdir()), [])

    def test_check_and_fixture_send_no_files(self):
        job_reverse.run(self.host, SHA, "metal", [], 30)
        job_reverse.run(self.host, SHA, "metal", ["--fixture", "cornell_box"], 30)
        self.assertEqual([c[3] for c in self.api.calls], [[], ["--fixture", "cornell_box"]])

    def test_bad_fixture_names_are_refused_before_sending(self):
        for name in ("../x", "a b", "", "-x", "a/b"):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                job_reverse.run(self.host, SHA, "metal", ["--fixture", name], 30)
        self.assertEqual(self.api.calls, [])

    def test_only_metal_and_full_sha(self):
        with self.assertRaisesRegex(RuntimeError, "only the metal"):
            job_reverse.run(self.host, SHA, "cuda", [], 30)
        with self.assertRaisesRegex(RuntimeError, "40-hex"):
            job_reverse.run(self.host, "HEAD", "metal", [], 30)
        self.assertEqual(self.api.calls, [])

    def parts(self):
        return [p.name for p in self.dir.iterdir() if p.name.endswith(".part")]

    def test_existing_output_is_refused_before_sending(self):
        out = self.dir / "out.pfm"
        out.write_bytes(b"previous")
        dangling = self.dir / "link.pfm"
        dangling.symlink_to(self.dir / "nowhere.pfm")
        for target in (out, dangling):
            with self.subTest(target=target.name), \
                    self.assertRaisesRegex(RuntimeError, "already exists"):
                job_reverse.run(self.host, SHA, "metal", self.render_args(target), 30)
        self.assertEqual(out.read_bytes(), b"previous")
        self.assertFalse(os.path.exists(self.dir / "nowhere.pfm"))
        self.assertEqual(self.api.calls, [])

    def test_failed_job_leaves_no_output(self):
        out = self.dir / "out.pfm"
        self.api.error = "render failed"
        with self.assertRaisesRegex(RuntimeError, "render failed"):
            job_reverse.run(self.host, SHA, "metal", self.render_args(out), 30)
        self.assertFalse(os.path.lexists(out))
        self.assertEqual(self.parts(), [])

    def test_output_that_appears_mid_job_is_kept(self):
        out = self.dir / "out.pfm"
        self.api.during = lambda: out.write_bytes(b"someone else")
        with self.assertRaisesRegex(RuntimeError, "appeared while the Mac job ran"):
            job_reverse.run(self.host, SHA, "metal", self.render_args(out), 30)
        self.assertEqual(out.read_bytes(), b"someone else")
        self.assertEqual(self.parts(), [])

    def test_scene_in_checkout_comes_from_the_commit(self):
        for i, value in enumerate((str(ROOT / "tests" / "plane.br"), "tests/plane.br")):
            with self.subTest(value=value):
                out = self.dir / f"c{i}.pfm"
                job_reverse.run(self.host, SHA, "metal",
                                [value, str(out), "2", "1", "1", "1", "0"], 30)
                self.assertEqual(self.api.calls[-1][5], "tests/plane.br")
        with self.assertRaisesRegex(RuntimeError, "inside the repository"):
            job_reverse.run(self.host, SHA, "metal",
                            ["../x.br", str(self.dir / "c.pfm"), "2", "1", "1", "1", "0"], 30)

    def _capture(self, sink, out):
        try:
            job_reverse.run(self.host, SHA, "metal", self.render_args(out), 30)
        except Exception as exc:  # noqa: BLE001
            sink.append(exc)

    def test_probes_answer_while_a_job_runs(self):
        self.api.gate = threading.Event()
        failure = []
        job = threading.Thread(target=lambda: self._capture(failure, self.dir / "o.pfm"))
        job.start()
        try:
            self.assertTrue(self.api.started.wait(10))
            begin = time.monotonic()
            results = []
            probes = [threading.Thread(target=lambda: results.append(
                job_reverse.probe(self.host, 5))) for _ in range(4)]
            for t in probes:
                t.start()
            for t in probes:
                t.join(10)
            self.assertEqual(len(results), 4)
            self.assertEqual(results[0]["queue"], {"gpu": 1})
            self.assertLess(time.monotonic() - begin, 3)
        finally:
            self.api.gate.set()
            job.join(10)
        self.assertEqual(failure, [])

    def test_remote_failure_is_runtime_error(self):
        self.api.error = "metal build failed: xyz"
        with self.assertRaisesRegex(RuntimeError, "metal build failed: xyz"):
            job_reverse.run(self.host, SHA, "metal", [], 30)

    def test_deadline_is_bounded(self):
        self.api.gate = threading.Event()
        self.addCleanup(self.api.gate.set)
        begin = time.monotonic()
        with self.assertRaises(TimeoutError):
            job_reverse.run(self.host, SHA, "metal", [], 3)
        self.assertLess(time.monotonic() - begin, 5)

    def test_missing_and_stale_sockets_fail_fast(self):
        with self.assertRaisesRegex(RuntimeError, "no Mac worker"):
            job_reverse.probe(f"unix:{self.dir}/nope.sock", 5)
        stale = self.dir / "stale.sock"
        s = socket.socket(socket.AF_UNIX)
        s.bind(str(stale))
        s.close()
        begin = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            job_reverse.probe(f"unix:{stale}", 5)
        self.assertLess(time.monotonic() - begin, 1)
        with self.assertRaises(RuntimeError):
            job_reverse.probe("me@omarchy", 5)

    def test_silent_peer_times_out(self):
        silent = self.dir / "silent.sock"
        s = socket.socket(socket.AF_UNIX)
        s.bind(str(silent))
        s.listen(1)
        self.addCleanup(s.close)
        begin = time.monotonic()
        with self.assertRaises(TimeoutError):
            job_reverse.probe(f"unix:{silent}", 1)
        self.assertLess(time.monotonic() - begin, 3)

    def test_worker_rejects_bad_requests(self):
        for header in (b'{"op":"run","v":1,"sha":"x","backend":"metal"}\n',
                       b'{"op":"shell","v":1}\n', b'{"op":"probe","v":99}\n', b"[]\n"):
            with self.subTest(header=header):
                c = socket.socket(socket.AF_UNIX)
                c.settimeout(5)
                c.connect(str(self.sock))
                c.sendall(header)
                reply = c.makefile("rb").readline()
                c.close()
                self.assertIn(b'"ok":false', reply)
        self.assertEqual(self.api.calls, [])


class ConnectTests(unittest.TestCase):
    """connect end to end through a fake ssh, as the Mac would run it."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="brcon-", dir="/tmp")
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.remote_home = self.dir / "home"
        self.remote_home.mkdir()
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        ssh = bin_dir / "ssh"
        ssh.write_text(FAKE_SSH)
        ssh.chmod(0o755)
        self.log = self.dir / "ssh.log"
        self.env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                        FAKE_SSH_LOG=str(self.log), FAKE_REMOTE_HOME=str(self.remote_home),
                        TMPDIR=str(self.dir))
        self.remote_sock = self.remote_home / ".cache" / "br" / "mac.sock"

    def start(self, *extra):
        proc = subprocess.Popen([sys.executable, "-c", DRIVER, str(ROOT), "connect", *extra,
                                 "me@omarchy"], env=self.env, cwd=self.dir,
                                stderr=subprocess.PIPE, text=True)
        self.addCleanup(proc.stderr.close)
        self.addCleanup(lambda: proc.poll() is None and (proc.kill(), proc.wait()))
        return proc

    def wait_live(self, timeout=15):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                return job_reverse.probe(f"unix:{self.remote_sock}", 2)
            except (RuntimeError, TimeoutError):
                time.sleep(0.05)
        self.fail("reverse socket never came up")

    def test_connect_serves_jobs_and_cleans_up(self):
        # A stale socket from an earlier session is replaced.
        self.remote_sock.parent.mkdir(parents=True)
        old = socket.socket(socket.AF_UNIX)
        old.bind(str(self.remote_sock))
        old.close()
        proc = self.start()
        info = self.wait_live()
        self.assertEqual(info["backends"], ["metal"])
        self.assertEqual(stat.S_IMODE(self.remote_sock.parent.stat().st_mode), 0o700)
        args = self.log.read_text()
        for option in ("BatchMode=yes", "StrictHostKeyChecking=yes", "UpdateHostKeys=no",
                       "ExitOnForwardFailure=yes", f"-R {self.remote_sock}:"):
            self.assertIn(option, args)

        scene = self.dir / "s.br"
        scene.write_bytes(b"scene")
        out = self.dir / "f.pfm"
        api = types.SimpleNamespace(archive_commit=lambda sha: b"tar")
        with mock.patch.object(job_reverse, "transport", lambda: api):
            job_reverse.run(f"unix:{self.remote_sock}", SHA, "metal",
                            [str(scene), str(out), "1", "1", "1", "1", "0"], 30)
            job_reverse.run(f"unix:{self.remote_sock}", SHA, "metal", ["--fixture", "f1"], 30)
        self.assertEqual(out.read_bytes(), b"PF\nscene")

        # A second worker sees a live socket and does not steal it.
        second = self.start("--once")
        self.assertEqual(second.wait(30), 1)
        self.assertIn("already connected", second.stderr.read())
        self.wait_live()

        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(30), 0)
        self.assertFalse(os.path.lexists(self.remote_sock))
        self.assertEqual([p for p in self.dir.iterdir() if p.name.startswith("br-mac-")], [])

    def test_symlinked_cache_dir_is_refused(self):
        (self.remote_home / ".cache").mkdir()
        target = self.dir / "elsewhere"
        target.mkdir()
        (self.remote_home / ".cache" / "br").symlink_to(target)
        proc = self.start("--once")
        self.assertEqual(proc.wait(30), 1)
        self.assertIn("symlink", proc.stderr.read())
        self.assertEqual(list(target.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
