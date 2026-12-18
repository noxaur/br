"""Exercise the Mac reverse path without a Mac, SSH or renderer.

A fake `ssh` on PATH runs the remote script locally under a temporary HOME
and stands in for `-R` with a relay that, like sshd, leaves its socket behind.
"""
import importlib.util
import json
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import job_reverse  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
# The last commit whose reverse path spoke only protocol v1: a real older peer.
OLD_COMMIT = "9950afc"
GROUPED = "--grouped-lights"


def old_job_reverse(tmp):
    """Import job_reverse.py as of OLD_COMMIT under another name, or None without git history."""
    try:
        source = subprocess.run(["git", "-C", str(ROOT), "show", f"{OLD_COMMIT}:tools/job_reverse.py"],
                                capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    path = Path(tmp) / "old_job_reverse.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("old_job_reverse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.VERSION == 1 and not hasattr(module, "GROUPED_VERSION")
    return module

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
def local_run(archive, sha, backend, args, timeout, cancel=None):
    grouped = args[:1] == ["--grouped-lights"]
    args = args[grouped:]
    if args and args[0] != "--fixture":
        Path(args[1]).write_bytes(b"PF\\n" + b"grouped:" * grouped + Path(args[0]).read_bytes())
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
        self.cancelled = threading.Event()
        self.cancel = None
        self.error = None
        self.during = None
        self.frame = b"PF\n2 1\n-1\n" + bytes(24)
        self.status = None  # the cache result local_run returns; None like an older transport

    def archive_commit(self, sha):
        return b"archive-of-" + sha.encode()

    def local_probe(self, timeout):
        return {"backends": ["cpu", "metal"], "queue": {"gpu": len(self.calls)},
                "load": {"gpu": 0.25}}

    def local_run(self, archive, sha, backend, args, timeout, cancel=None):
        self.cancel = cancel
        self.calls.append(None)  # counted by local_probe while the job runs
        scene = None
        render = args[1:] if args[:1] == [GROUPED] else args
        if len(render) == 7:
            scene = Path(render[0]).read_bytes() if os.path.isabs(render[0]) else render[0]
        self.calls[-1] = (archive, sha, backend, list(args), timeout, scene)
        self.started.set()
        if self.gate is not None:
            end = time.monotonic() + timeout
            while not self.gate.wait(0.05):
                if cancel is not None and cancel.is_set():
                    self.cancelled.set()
                    raise RuntimeError("job cancelled")
                if time.monotonic() >= end:
                    raise TimeoutError("render took too long")
        if self.during is not None:
            self.during()
        if self.error:
            raise RuntimeError(self.error)
        if len(render) == 7:
            Path(render[1]).write_bytes(self.frame)
        return self.status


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
        # The handler removes its scratch after the last frame byte is sent, so allow it a moment.
        scratch = self.sock.parent / "scratch"
        end = time.monotonic() + 10
        while list(scratch.iterdir()) and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(list(scratch.iterdir()), [])

    def test_check_and_fixture_send_no_files(self):
        job_reverse.run(self.host, SHA, "metal", [], 30)
        job_reverse.run(self.host, SHA, "metal", ["--fixture", "cornell_box"], 30)
        self.assertEqual([c[3] for c in self.api.calls], [[], ["--fixture", "cornell_box"]])

    def test_cache_result_comes_back_validated(self):
        for status in ("hit", "miss", "bypass"):
            self.api.status = status
            out = self.dir / f"{status}.pfm"
            self.assertEqual(job_reverse.run(self.host, SHA, "metal", self.render_args(out), 30), status)
            self.assertEqual(out.read_bytes(), self.api.frame)
            self.assertEqual(job_reverse.run(self.host, SHA, "metal", [], 30), status)
        # A Mac transport that predates the report, or one returning anything else, gives None.
        for odd in (None, "HIT", "hit\nsecret", ["hit"], 1):
            self.api.status = odd
            self.assertIsNone(job_reverse.run(self.host, SHA, "metal", ["--fixture", "inputs"], 30))

    def test_reply_without_or_with_a_bad_cache_field_is_tolerated(self):
        # An older Mac sends no "cache"; a confused one sends junk. Either way the job succeeds.
        real = job_reverse._Handler._reply

        def reply(handler, value, deadline=None):
            if value.get("ok") and "output" in value:
                value = dict(value, cache=self.planted) if self.planted is not None else {
                    k: v for k, v in value.items() if k != "cache"}
            return real(handler, value, deadline)

        self.api.status = "hit"
        with mock.patch.object(job_reverse._Handler, "_reply", reply):
            for self.planted in (None, "PATH=/secret", {"x": 1}, "miss"):
                want = "miss" if self.planted == "miss" else None
                self.assertEqual(job_reverse.run(self.host, SHA, "metal", [], 30), want)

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

    def test_hangup_cancels_the_running_job(self):
        self.api.gate = threading.Event()
        self.addCleanup(self.api.gate.set)
        logs = []
        self.worker.log = logs.append
        # Omarchy sends a job, then hangs up once it runs, as an interrupted br run would.
        c = socket.socket(socket.AF_UNIX)
        c.settimeout(5)
        c.connect(str(self.sock))
        archive = self.api.archive_commit(SHA)
        c.sendall(json.dumps({"op": "run", "v": 1, "sha": SHA, "backend": "metal",
                              "numbers": None, "fixture": None, "in_commit": None,
                              "timeout": 60, "archive": len(archive),
                              "input": 0}).encode() + b"\n" + archive)
        self.assertTrue(self.api.started.wait(10))
        begin = time.monotonic()
        c.close()
        self.assertTrue(self.api.cancelled.wait(5))
        self.assertLess(time.monotonic() - begin, 2)
        deadline = time.monotonic() + 5
        while not any("hung up" in m for m in logs) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(any("cancelled: Omarchy hung up" in m for m in logs), logs)

    def test_finished_job_is_not_cancelled(self):
        job_reverse.run(self.host, SHA, "metal", [], 30)
        self.assertIsNotNone(self.api.cancel)
        self.assertFalse(self.api.cancel.is_set())
        deadline = time.monotonic() + 5
        while any(t.name == "br-hangup" for t in threading.enumerate()):
            self.assertLess(time.monotonic(), deadline, "watcher thread leaked")
            time.sleep(0.02)

    def test_remote_failure_is_runtime_error(self):
        self.api.error = "metal build failed: xyz"
        with self.assertRaisesRegex(RuntimeError, "metal build failed: xyz"):
            job_reverse.run(self.host, SHA, "metal", [], 30)

    def test_timeout_preserves_phase(self):
        def expire():
            raise TimeoutError("render took too long")
        self.api.during = expire
        with self.assertRaisesRegex(TimeoutError, "render took too long"):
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

    # ---- --grouped-lights

    def headers(self):
        """Record every header either side sends, in order."""
        sent = []
        real = job_reverse._send_header

        def record(sock, value, deadline):
            sent.append(dict(value))
            return real(sock, value, deadline)
        patcher = mock.patch.object(job_reverse, "_send_header", record)
        patcher.start()
        self.addCleanup(patcher.stop)
        return sent

    def raw(self, header, payload=b""):
        c = socket.socket(socket.AF_UNIX)
        c.settimeout(5)
        c.connect(str(self.sock))
        try:
            c.sendall(json.dumps(header).encode() + b"\n" + payload)
            return json.loads(c.makefile("rb").readline())
        finally:
            c.close()

    def test_grouped_render_roundtrip(self):
        self.api.status = "miss"
        out = self.dir / "grouped.pfm"
        self.assertEqual(job_reverse.run(self.host, SHA, "metal", [GROUPED, *self.render_args(out)], 30),
                         "miss")
        self.assertEqual(out.read_bytes(), self.api.frame)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        _, sha, backend, args, _, scene = self.api.calls[0]
        self.assertEqual((sha, backend, args[0]), (SHA, "metal", GROUPED))
        self.assertEqual(args[3:], ["2", "1", "4", "3", "7"])
        self.assertTrue(args[1].startswith(str(self.sock.parent)))
        self.assertEqual(scene, self.scene.read_bytes())
        self.assertEqual(self.parts(), [])
        # A committed scene travels by path only, grouped or not.
        out2 = self.dir / "grouped2.pfm"
        job_reverse.run(self.host, SHA, "metal",
                        [GROUPED, "tests/plane.br", str(out2), "2", "1", "1", "1", "0"], 30)
        self.assertEqual(self.api.calls[-1][3][:2], [GROUPED, "tests/plane.br"])
        self.assertEqual(self.api.calls[-1][5], "tests/plane.br")

    def test_only_grouped_renders_leave_v1(self):
        sent = self.headers()
        out = self.dir / "plain.pfm"
        job_reverse.probe(self.host, 5)
        job_reverse.run(self.host, SHA, "metal", [], 30)
        job_reverse.run(self.host, SHA, "metal", ["--fixture", "inputs"], 30)
        job_reverse.run(self.host, SHA, "metal", self.render_args(out), 30)
        job_reverse.run(self.host, SHA, "metal", [GROUPED, *self.render_args(self.dir / "g.pfm")], 30)
        requests = [h for h in sent if "op" in h]
        self.assertEqual([(h["op"], h["v"]) for h in requests],
                         [("probe", 1), ("run", 1), ("run", 1), ("run", 1), ("run", 2)])
        v1_keys = {"op", "v", "sha", "backend", "numbers", "fixture", "in_commit", "timeout",
                   "archive", "input"}
        for h in requests[1:4]:
            self.assertEqual(set(h), v1_keys)
        self.assertEqual(set(requests[4]), v1_keys | {"grouped"})
        self.assertIs(requests[4]["grouped"], True)
        self.assertEqual(requests[4]["numbers"], requests[3]["numbers"])
        # Only the grouped exchange gets an acknowledgement before its payload.
        replies = [h for h in sent if "op" not in h]
        self.assertEqual(sum(h.get("ready") is True for h in replies), 1)
        self.assertEqual(replies[-2], {"ok": True, "ready": True})
        self.assertNotIn(GROUPED, self.api.calls[2][3])
        self.assertEqual(self.api.calls[3][3][0], GROUPED)

    def test_grouped_misuse_is_refused_before_sending(self):
        out = self.dir / "out.pfm"
        render = self.render_args(out)
        cases = [([GROUPED], "applies to a render"),
                 ([GROUPED, "--fixture", "inputs"], "applies to a render"),
                 ([GROUPED, *render[:6]], "applies to a render"),
                 ([GROUPED, *render, "extra"], "applies to a render"),
                 ([*render[:6], GROUPED], "must come first"),
                 (["--fixture", GROUPED], "must come first"),
                 ([GROUPED, GROUPED, *render[1:]], "must come first"),
                 ([GROUPED, render[0], render[1], "0", "1", "1", "1", "0"], "out of range"),
                 ([GROUPED, render[0], render[1], "x", "1", "1", "1", "0"], "integers"),
                 ([GROUPED, "../x.br", *render[1:]], "inside the repository")]
        for args, message in cases:
            with self.subTest(args=args), self.assertRaisesRegex(RuntimeError, message):
                job_reverse.run(self.host, SHA, "metal", args, 30)
        with self.assertRaisesRegex(RuntimeError, "only the metal"):
            job_reverse.run(self.host, SHA, "cuda", [GROUPED, *render], 30)
        self.assertEqual(self.api.calls, [])
        self.assertFalse(os.path.lexists(out))

    def test_grouped_output_safety(self):
        out = self.dir / "out.pfm"
        out.write_bytes(b"previous")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            job_reverse.run(self.host, SHA, "metal", [GROUPED, *self.render_args(out)], 30)
        self.assertEqual(out.read_bytes(), b"previous")
        with self.assertRaisesRegex(RuntimeError, "does not exist"):
            job_reverse.run(self.host, SHA, "metal",
                            [GROUPED, *self.render_args(self.dir / "no" / "o.pfm")], 30)
        self.assertEqual(self.api.calls, [])
        fresh = self.dir / "fresh.pfm"
        self.api.during = lambda: fresh.write_bytes(b"someone else")
        with self.assertRaisesRegex(RuntimeError, "appeared while the Mac job ran"):
            job_reverse.run(self.host, SHA, "metal", [GROUPED, *self.render_args(fresh)], 30)
        self.assertEqual(fresh.read_bytes(), b"someone else")
        self.api.during = None
        self.api.frame = b"PF\n" + bytes(2 * 1 * 12 + 4096)
        huge = self.dir / "huge.pfm"
        with self.assertRaisesRegex(RuntimeError, "implausible frame size"):
            job_reverse.run(self.host, SHA, "metal", [GROUPED, *self.render_args(huge)], 30)
        self.assertFalse(os.path.lexists(huge))
        self.assertEqual(self.parts(), [])

    def test_worker_rejects_malformed_grouped_headers(self):
        archive = self.api.archive_commit(SHA)
        base = {"op": "run", "sha": SHA, "backend": "metal", "numbers": [2, 1, 1, 1, 0],
                "fixture": None, "in_commit": "tests/plane.br", "timeout": 30,
                "archive": len(archive), "input": 0}
        cases = [(dict(base, v=1, grouped=True), "needs protocol v2"),
                 (dict(base, v=1, grouped=False), "needs protocol v2"),
                 (dict(base, v=2), "only for grouped renders"),
                 (dict(base, v=2, grouped=1), "only for grouped renders"),
                 (dict(base, v=2, grouped="true"), "only for grouped renders"),
                 ({"op": "probe", "v": 2, "grouped": True}, "only for grouped renders"),
                 (dict(base, v=True), "version mismatch"),
                 (dict(base, v=2.0, grouped=True), "version mismatch"),
                 (dict(base, v=4, grouped=True), "version mismatch"),
                 (dict(base, v=1, sample_range=[0, 1]), "needs protocol v3"),
                 (dict(base, v=2, grouped=True, sample_range=[0, 1]), "needs protocol v3"),
                 (dict(base, v=3, grouped=True), "only for sample-range renders"),
                 (dict(base, v=3, grouped=False), "only for sample-range renders"),
                 (dict(base, v=3, sample_range=[0, 1]), "only for sample-range renders"),
                 (dict(base, v=3, grouped=1, sample_range=[0, 1]), "only for sample-range renders"),
                 ({"op": "probe", "v": 3, "grouped": False, "sample_range": [0, 1]},
                  "only for sample-range renders"),
                 (dict(base, v=3, grouped=False, sample_range=[1, 1]), "bad sample range"),
                 (dict(base, v=3, grouped=True, sample_range=[-1, 4]), "bad sample range"),
                 (dict(base, v=3, grouped=False, sample_range=[0, 1_000_001]), "bad sample range"),
                 (dict(base, v=3, grouped=False, sample_range=[0, 0]), "bad sample range"),
                 (dict(base, v=3, grouped=False, sample_range=[False, 4]), "bad sample range"),
                 (dict(base, v=3, grouped=False, sample_range=[0, True]), "bad sample range"),
                 (dict(base, v=3, grouped=False, sample_range=[0]), "bad sample range"),
                 (dict(base, v=3, grouped=False, sample_range="0 4"), "bad sample range"),
                 (dict(base, v=3, grouped=False, sample_range=[0, 4], numbers=None, in_commit=None),
                  "applies to a render"),
                 (dict(base, v=3, grouped=False, sample_range=[0, 4], numbers=None, in_commit=None,
                       fixture="inputs"), "applies to a render"),
                 (dict(base, v=2, grouped=True, numbers=None, in_commit=None), "applies to a render"),
                 (dict(base, v=2, grouped=True, numbers=None, in_commit=None, fixture="inputs"),
                  "applies to a render"),
                 (dict(base, v=2, grouped=True, fixture="inputs"), "not a fixture"),
                 (dict(base, v=2, grouped=True, numbers=[2, 1, 1, 1]), "bad render numbers"),
                 (dict(base, v=2, grouped=True, in_commit=None), "needs one scene"),
                 (dict(base, v=2, grouped=True, in_commit="../x"), "needs one scene"),
                 (dict(base, v=2, grouped=True, backend="cuda"), "only metal"),
                 (dict(base, v=2, grouped=True, archive=job_reverse.ARCHIVE_MAX + 1),
                  "bad payload sizes")]
        for header, message in cases:
            with self.subTest(header=header):
                reply = self.raw(header, archive)
                self.assertIs(reply["ok"], False)
                self.assertIn(message, reply["error"])
        self.assertEqual(self.api.calls, [])
        # The same header, well formed, is acknowledged before any payload, then runs.
        c = socket.socket(socket.AF_UNIX)
        c.settimeout(5)
        c.connect(str(self.sock))
        with c, c.makefile("rb") as replies:
            c.sendall(json.dumps(dict(base, v=2, grouped=True)).encode() + b"\n")
            self.assertEqual(json.loads(replies.readline()), {"ok": True, "ready": True})
            self.assertEqual(self.api.calls, [])
            c.sendall(archive)
            self.assertIs(json.loads(replies.readline())["ok"], True)
        self.assertEqual(self.api.calls[0][3][0], GROUPED)
        # A valid sample-range header, grouped or not, is acknowledged before any payload too,
        # and the job then answers with its run reply rather than a protocol refusal.
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                c = socket.socket(socket.AF_UNIX)
                c.settimeout(5)
                c.connect(str(self.sock))
                with c, c.makefile("rb") as replies:
                    header = dict(base, v=3, grouped=grouped, sample_range=[3, 4])
                    c.sendall(json.dumps(header).encode() + b"\n")
                    self.assertEqual(json.loads(replies.readline()), {"ok": True, "ready": True})
                    c.sendall(archive)
                    reply = json.loads(replies.readline())
                self.assertIn("ok", reply)
                self.assertNotRegex(reply.get("error", ""), "bad request|version mismatch|sample range")

    def test_grouped_without_acknowledgement_sends_no_payload(self):
        # A peer that accepts the header but never acknowledges it gets nothing more.
        silent = self.dir / "noack.sock"
        srv = socket.socket(socket.AF_UNIX)
        srv.bind(str(silent))
        srv.listen(1)
        self.addCleanup(srv.close)
        got = []

        def peer(reply):
            conn, _ = srv.accept()
            with conn, conn.makefile("rb") as f:
                got.append(json.loads(f.readline()))
                if reply is not None:
                    conn.sendall(json.dumps(reply).encode() + b"\n")
                conn.settimeout(10)  # outlasts the client, which gives up or hangs up first
                try:
                    got.append(conn.recv(1 << 16))
                except OSError:
                    got.append(b"")
        for reply, error in (({"ok": True}, "did not acknowledge"), (None, None)):
            got.clear()
            t = threading.Thread(target=peer, args=(reply,))
            t.start()
            out = self.dir / "noack.pfm"
            if error:
                with self.assertRaisesRegex(RuntimeError, error):
                    job_reverse.run(f"unix:{silent}", SHA, "metal", [GROUPED, *self.render_args(out)], 30)
            else:
                with self.assertRaises(TimeoutError):
                    job_reverse.run(f"unix:{silent}", SHA, "metal", [GROUPED, *self.render_args(out)], 2)
            t.join(10)
            self.assertEqual((got[0]["v"], got[0]["grouped"], got[1]), (2, True, b""))
            self.assertFalse(os.path.lexists(out))



class PeerTests(unittest.TestCase):
    """This module against the reverse path as of OLD_COMMIT, in both directions."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="brpeer-")  # TMPDIR: large payloads
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.old = old_job_reverse(self.dir)
        if self.old is None:
            self.skipTest(f"git history with {OLD_COMMIT} is not available")
        self.api = FakeApi()
        for module in (job_reverse, self.old):
            patcher = mock.patch.object(module, "transport", lambda: self.api)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.scene = self.dir / "scene.br"
        self.scene.write_bytes(b"camera 0 0 3 0 0 0 0 1 0 40\n")

    def serve(self, module, name):
        folder = self.dir / name
        folder.mkdir(mode=0o700)
        worker, _ = module.serve(folder / "w.sock", api=lambda: self.api)
        self.addCleanup(worker.server_close)
        self.addCleanup(worker.shutdown)
        return f"unix:{folder / 'w.sock'}"

    def render(self, name):
        return [str(self.scene), str(self.dir / name), "2", "1", "4", "3", "7"]

    def test_old_worker_refuses_grouped_jobs_loudly(self):
        host = self.serve(self.old, "old")
        for args in ([GROUPED, *self.render("g.pfm")],
                     [GROUPED, "tests/plane.br", str(self.dir / "g2.pfm"), "2", "1", "1", "1", "0"]):
            with self.subTest(args=args), \
                    self.assertRaisesRegex(RuntimeError, "predates --grouped-lights.*version mismatch"):
                job_reverse.run(host, SHA, "metal", args, 30)
        self.assertEqual(self.api.calls, [])
        self.assertEqual([p.name for p in self.dir.iterdir() if p.suffix in (".pfm", ".part")], [])

    def test_old_worker_refuses_a_large_grouped_job_without_reading_it(self):
        # Far more than any socket buffer: the old worker answers after the header and
        # closes without reading on, so sending first would end in EPIPE, not its answer.
        self.api.archive_commit = lambda sha: os.urandom(1024) * (16 * 1024)  # 16 MiB
        big = self.dir / "big.br"
        big.write_bytes(b"camera 0 0 3 0 0 0 0 1 0 40\n" * (200 * 1024))  # ~5.6 MiB, shipped
        host = self.serve(self.old, "old")
        out = self.dir / "g.pfm"
        for _ in range(3):
            with self.assertRaisesRegex(RuntimeError, "predates --grouped-lights.*version mismatch"):
                job_reverse.run(host, SHA, "metal",
                                [GROUPED, str(big), str(out), "2", "1", "4", "3", "7"], 30)
        self.assertEqual(self.api.calls, [])
        self.assertFalse(os.path.lexists(out))
        self.assertEqual([p.name for p in self.dir.iterdir() if p.name.endswith(".part")], [])
        # The same large job ungrouped still runs on the old worker, as before.
        self.assertIsNone(job_reverse.run(host, SHA, "metal",
                                          [str(big), str(out), "2", "1", "4", "3", "7"], 30))
        self.assertEqual(len(self.api.calls[0][0]), 16 << 20)
        self.assertEqual(self.api.calls[0][5], big.read_bytes())

    def test_new_worker_runs_a_large_grouped_job(self):
        self.api.archive_commit = lambda sha: os.urandom(1024) * (16 * 1024)
        big = self.dir / "big.br"
        big.write_bytes(os.urandom(6 << 20))
        host = self.serve(job_reverse, "new")
        out = self.dir / "g.pfm"
        job_reverse.run(host, SHA, "metal", [GROUPED, str(big), str(out), "2", "1", "4", "3", "7"], 30)
        archive, _, _, args, _, scene = self.api.calls[0]
        self.assertEqual((len(archive), args[0], scene), (16 << 20, GROUPED, big.read_bytes()))
        self.assertEqual(out.read_bytes(), self.api.frame)

    def test_old_worker_still_serves_ungrouped_jobs(self):
        host = self.serve(self.old, "old")
        self.api.status = "hit"
        self.assertEqual(job_reverse.probe(host, 5)["backends"], ["metal"])
        self.assertEqual(job_reverse.run(host, SHA, "metal", self.render("p.pfm"), 30), "hit")
        self.assertEqual((self.dir / "p.pfm").read_bytes(), self.api.frame)
        self.assertEqual(job_reverse.run(host, SHA, "metal", ["--fixture", "inputs"], 30), "hit")
        self.assertEqual(job_reverse.run(host, SHA, "metal", [], 30), "hit")
        self.assertEqual([c[3][:1] for c in self.api.calls],
                         [[self.api.calls[0][3][0]], ["--fixture"], []])
        self.assertNotIn(GROUPED, self.api.calls[0][3])

    def test_old_client_works_with_the_new_worker(self):
        host = self.serve(job_reverse, "new")
        self.assertEqual(self.old.probe(host, 5)["backends"], ["metal"])
        self.old.run(host, SHA, "metal", self.render("o.pfm"), 30)
        self.old.run(host, SHA, "metal", ["--fixture", "inputs"], 30)
        self.assertEqual((self.dir / "o.pfm").read_bytes(), self.api.frame)
        self.assertEqual(len(self.api.calls), 2)
        self.assertNotIn(GROUPED, self.api.calls[0][3])
        # An old client cannot express grouped at all; it refuses before sending.
        with self.assertRaises(RuntimeError):
            self.old.run(host, SHA, "metal", [GROUPED, *self.render("x.pfm")], 30)
        self.assertEqual(len(self.api.calls), 2)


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
            grouped = self.dir / "g.pfm"
            job_reverse.run(f"unix:{self.remote_sock}", SHA, "metal",
                            [GROUPED, str(scene), str(grouped), "1", "1", "1", "1", "0"], 30)
        self.assertEqual(out.read_bytes(), b"PF\nscene")
        self.assertEqual(grouped.read_bytes(), b"PF\ngrouped:scene")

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
