"""Tests for tools/job_transport.py against a throwaway repo, a fake worker and a fake ssh.

    python3 -m unittest -v tests.workflow.test_job_transport
"""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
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
from tools import compute_queue  # noqa: E402
from tools import job_transport as jt  # noqa: E402

WORKER = '''
import json, os, pathlib, sys, time
VERSION = %r
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import compute_queue
scratch = os.environ.pop("BR_JOB_SCRATCH", None)
digest = os.environ.pop("BR_JOB_SOURCE_DIGEST", None)
report = os.environ.pop("BR_JOB_CACHE_REPORT", None)
if scratch == "1":
    ROOT = pathlib.Path.cwd().resolve()
pinned = ROOT / "tools" / "job_worker.py"
tmpdir = os.environ.get("TMPDIR")
tmpinfo = os.lstat(tmpdir) if tmpdir and os.path.isdir(tmpdir) else None
queue_dir = str(compute_queue.directory()) if os.environ.get("FAKE_QUEUE") else None
with open(os.environ["FAKE_WORKER_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "pid": os.getpid(),
                          "path": os.environ["PATH"], "version": VERSION, "root": str(ROOT),
                          "queue": compute_queue.__file__, "queue_dir": queue_dir, "tmpdir": tmpdir,
                          "tmpmode": tmpinfo and tmpinfo.st_mode & 0o7777, "tmpuid": tmpinfo and tmpinfo.st_uid,
                          "scratch": scratch, "digest": digest, "report": report,
                          "shipped": sorted(p.name for p in pathlib.Path(__file__).parent.iterdir()),
                          "pinned": pinned.read_text() if pinned.exists() else None}) + "\\n")
behave = os.environ.get("FAKE_WORKER", "ok")
if sys.argv[1:2] == ["run"] and sys.argv[4:5] == ["--fixture"]:
    name = sys.argv[5]
    if VERSION == "commit" and name not in ("inputs", "dense"):
        print("unknown fixture %%r" %% name, file=sys.stderr)  # a fixed allowlist, as in c20543f
        sys.exit(2)
    if not (ROOT / "tests" / (name + ".py")).is_file():
        print("fixture %%s needs tests/%%s.py" %% (name, name), file=sys.stderr)
        sys.exit(1)
if sys.argv[1] == "probe":
    if pathlib.Path("scenes").exists():
        sys.exit(9)  # probes must not need the archive
    print(json.dumps({"backends": ["cpu", "cuda"], "queue": {"cpu": 1, "gpu": 0},
                      "load": {"cpu": 0.25, "gpu": 0.0}, "extra": True}))
    sys.exit(0)
if behave == "hang":
    time.sleep(600)
if behave == "timeout":
    print("worker: timed out after " + sys.argv[3] + " s while rendering", file=sys.stderr)
    sys.exit(124)
if behave == "fail":
    print("worker: boom", file=sys.stderr)
    sys.exit(7)
args = sys.argv[4:]
grouped = args[:1] == ["--grouped-lights"]
args = args[grouped:]
if len(args) == 7 and behave != "nooutput":
    data = pathlib.Path(args[0]).read_bytes() + b"|" + " ".join(args[2:]).encode() + b"|grouped" * grouped
    pathlib.Path(args[1]).write_bytes(data)
cache = os.environ.get("FAKE_CACHE")
if report and cache == "symlink":
    os.symlink(os.environ["FAKE_WORKER_LOG"], report)
elif report and cache is not None:
    with open(report, "w") as f:
        f.write(cache)
'''

FAKE_SSH = '''#!/usr/bin/env python3
import json, os, sys
with open(os.environ["FAKE_SSH_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
if os.environ.get("FAKE_SSH_FAIL"):
    sys.exit(255)
at = sys.argv.index("--")
os.execvp("sh", ["sh", "-c", sys.argv[at + 2]])
'''


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(predicate, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


class Transport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="job-transport-test-"))
        repo = cls.repo = cls.tmp / "repo"
        (repo / "tools").mkdir(parents=True)
        (repo / "scenes").mkdir()
        git(repo, "init", "-q")
        for name in ("compute_queue.py", "contention.py", "hrid.py"):
            shutil.copy(ROOT / "tools" / name, repo / "tools" / name)
        (repo / "scenes" / "a.br").write_text("one")
        (repo / "tests").mkdir()
        (repo / "tests" / "inputs.py").write_text("")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "before the worker")
        cls.old = git(repo, "rev-parse", "HEAD")
        (repo / "tools" / "job_worker.py").write_text(WORKER % "commit")
        (repo / "scenes" / "a.br").write_text("two")
        (repo / "tests" / "brand_new.py").write_text("")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "worker")
        cls.sha = git(repo, "rev-parse", "HEAD")
        # Uncommitted edits jobs must neither see nor touch, except the controller's worker.
        (repo / "tools" / "job_worker.py").write_text(WORKER % "tree")
        for name in ("job_cache.py", "job_fingerprint.py"):  # the controller's, never committed
            (repo / "tools" / name).write_text("# %s\n" % name)
        (repo / "scenes" / "a.br").write_text("dirty")
        cls.status = git(repo, "status", "--porcelain")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.case = Path(tempfile.mkdtemp(dir=self.tmp))
        bin_dir, home = self.case / "bin", self.case / "home"
        (home / ".cargo" / "bin").mkdir(parents=True)
        bin_dir.mkdir()
        (bin_dir / "ssh").write_text(FAKE_SSH)
        (bin_dir / "ssh").chmod(0o755)
        self.temp = self.case / "tmp"
        self.temp.mkdir()
        self.worker_log, self.ssh_log = self.case / "worker.log", self.case / "ssh.log"
        self.out = self.case / "out"
        self.out.mkdir()
        self.cargo = str(home / ".cargo" / "bin")
        env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(self.temp),
               "HOME": str(home), "FAKE_WORKER_LOG": str(self.worker_log),
               "FAKE_SSH_LOG": str(self.ssh_log)}
        for patch in (mock.patch.dict(os.environ, env), mock.patch.object(jt, "ROOT", self.repo)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("FAKE_WORKER", None)
        os.environ.pop("FAKE_SSH_FAIL", None)
        os.environ.pop("FAKE_CACHE", None)

    def tearDown(self):
        self.assertEqual(git(self.repo, "status", "--porcelain"), self.status)
        self.assertEqual((self.repo / "scenes" / "a.br").read_text(), "dirty")

    def workers(self):
        if not self.worker_log.exists():
            return []
        return [json.loads(line) for line in self.worker_log.read_text().splitlines()]

    def scratch(self):
        base = self.temp / f"br-jobs-{os.getuid()}"
        return sorted(p.name for p in base.iterdir() if p.name != "mutex") if base.exists() else []

    def ssh_calls(self):
        return [json.loads(line) for line in self.ssh_log.read_text().splitlines()]

    def render_args(self, name="img.png"):
        return ["scenes/a.br", str(self.out / name), "8", "6", "4", "3", "1"]

    # probe

    def test_local_probe_ships_only_the_worker(self):
        expected = {"backends": ["cpu", "cuda"], "queue": {"cpu": 1, "gpu": 0},
                    "load": {"cpu": 0.25, "gpu": 0.0}}
        self.assertEqual(jt.probe(None, 20), expected)
        self.assertEqual(jt.local_probe(20), expected)
        log = self.workers()
        self.assertEqual([w["argv"] for w in log], [["probe"], ["probe"]])
        self.assertEqual({w["version"] for w in log}, {"tree"})
        self.assertTrue(log[0]["path"].startswith(self.cargo + os.pathsep))
        self.assertEqual(self.scratch(), [])

    def test_ssh_probe_is_batch_strict_and_forwards_nothing(self):
        self.assertEqual(jt.probe("me@mac.local", 20)["backends"], ["cpu", "cuda"])
        argv = self.ssh_calls()[0]
        options = [argv[i + 1] for i, a in enumerate(argv) if a == "-o"]
        for option in ("BatchMode=yes", "StrictHostKeyChecking=yes", "UpdateHostKeys=no",
                       "ForwardAgent=no", "ClearAllForwardings=yes", "ForwardX11=no"):
            self.assertIn(option, options)
        self.assertEqual(argv[argv.index("--") + 1], "me@mac.local")
        self.assertEqual(len(argv), argv.index("--") + 3)
        self.assertEqual(self.scratch(), [])

    def test_ssh_failure_and_bad_hosts(self):
        os.environ["FAKE_SSH_FAIL"] = "1"
        with self.assertRaisesRegex(RuntimeError, "could not connect"):
            jt.probe("mac", 10)
        for host in ("-oProxyCommand=x", "a b", "", 3):
            with self.assertRaisesRegex(RuntimeError, "SSH destination"):
                jt.probe(host, 10)

    def test_malformed_probe_is_rejected(self):
        with mock.patch.object(jt, "_exchange", return_value={"ok": True, "probe": {"backends": ["x"]}}):
            with self.assertRaisesRegex(RuntimeError, "malformed probe"):
                jt.local_probe(5)
        bad = {"backends": ["cpu"], "queue": {"cpu": 0, "gpu": 0}, "load": {"cpu": 1.5, "gpu": 0}}
        with mock.patch.object(jt, "_exchange", return_value={"ok": True, "probe": bad}):
            with self.assertRaisesRegex(RuntimeError, "malformed probe"):
                jt.local_probe(5)

    # run

    def check_render(self, host, backend):
        target = self.out / "img.png"
        jt.run(host, self.sha, backend, self.render_args(), 30)
        self.assertEqual(target.read_bytes(), b"two|8 6 4 3 1")
        (worker,) = self.workers()
        argv = worker["argv"]
        self.assertEqual(argv[:2], ["run", backend])
        self.assertTrue(25 <= float(argv[2]) < 30)
        self.assertEqual(argv[3], "scenes/a.br")
        self.assertEqual(Path(argv[4]).name, "output.png")
        self.assertEqual(argv[5:], ["8", "6", "4", "3", "1"])
        self.assertEqual(worker["version"], "tree")
        self.assertEqual(worker["pinned"], WORKER % "commit")
        self.assertEqual(worker["digest"], hashlib.sha256(jt.archive_commit(self.sha)).hexdigest())
        self.assertFalse(Path(worker["cwd"]).exists())
        self.assertEqual(self.scratch(), [])
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["img.png"])

    def test_local_render_uses_the_commit_not_the_working_tree(self):
        self.check_render(None, "cpu")

    def test_ssh_render(self):
        self.check_render("mac", "metal")

    def test_ssh_cuda_render(self):
        # The remote worker, not the transport, decides whether a backend works there.
        self.check_render("omarchy", "cuda")

    def test_grouped_lights_gpu_render(self):
        for backend, host in (("cuda", None), ("cuda", "omarchy"), ("metal", None), ("metal", "mac")):
            with self.subTest(backend=backend, host=host):
                name = "grouped-%s-%s.png" % (backend, host or "local")
                jt.run(host, self.sha, backend, ["--grouped-lights", *self.render_args(name)], 30)
                self.assertEqual((self.out / name).read_bytes(), b"two|8 6 4 3 1|grouped")
                argv = self.workers()[-1]["argv"]
                self.assertEqual(argv[:2] + argv[3:5], ["run", backend, "--grouped-lights", "scenes/a.br"])
                self.assertEqual(Path(argv[5]).name, "output.png")
                self.assertEqual(argv[6:], ["8", "6", "4", "3", "1"])
        self.assertEqual(self.scratch(), [])

    def test_grouped_lights_is_refused_before_any_job(self):
        cases = [("cpu", ["--grouped-lights", *self.render_args()], "cuda or metal backend"),
                 ("cuda", ["--grouped-lights"], "takes input"),
                 ("metal", ["--grouped-lights", "--fixture", "inputs"], "takes input"),
                 ("metal", [*self.render_args()[:6], "--grouped-lights"], "must come first"),
                 ("cuda", ["--grouped-lights", "--fixture", "inputs"], "takes input"),
                 ("cuda", [*self.render_args()[:6], "--grouped-lights"], "must come first"),
                 ("cuda", ["--grouped-lights", "--grouped-lights", *self.render_args()[1:]], "must come first")]
        for backend, args, message in cases:
            for host in (None, "omarchy"):
                with self.subTest(backend=backend, args=args, host=host):
                    with self.assertRaisesRegex(RuntimeError, message):
                        jt.run(host, self.sha, backend, args, 30)
        self.assertEqual(self.workers(), [])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_absolute_input_inside_the_checkout_still_comes_from_the_commit(self):
        args = self.render_args()
        args[0] = str(self.repo / "scenes" / "a.br")
        jt.run(None, self.sha, "cpu", args, 30)
        self.assertEqual((self.out / "img.png").read_bytes(), b"two|8 6 4 3 1")

    def test_local_input_outside_the_checkout(self):
        scene = self.case / "outside.br"
        scene.write_text("local")
        args = self.render_args()
        args[0] = str(scene)
        jt.run(None, self.sha, "cpu", args, 30)
        self.assertEqual((self.out / "img.png").read_bytes(), b"local|8 6 4 3 1")
        args[1] = str(self.out / "remote.png")
        with self.assertRaisesRegex(RuntimeError, "not inside"):
            jt.run("mac", self.sha, "metal", args, 30)

    def test_check_and_fixture_args_reach_the_worker(self):
        jt.run(None, self.sha, "cpu", [], 30)
        jt.run("mac", self.sha, "metal", ["--fixture", "brand_new"], 30)
        jt.local_run(jt.archive_commit(self.sha), self.sha, "cuda", ["--fixture", "inputs"], 30)
        log = self.workers()
        self.assertEqual([w["argv"][:2] + w["argv"][3:] for w in log],
                         [["run", "cpu"], ["run", "metal", "--fixture", "brand_new"],
                          ["run", "cuda", "--fixture", "inputs"]])
        self.assertEqual([w["version"] for w in log], ["tree", "tree", "tree"])
        for name in ("a-b", "1x", "", "x y", "../x", "x\n", "\u00e9", "a" * 65, "-x"):
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                jt.run(None, self.sha, "cpu", ["--fixture", name], 30)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_fixture_runs_the_controllers_worker_beside_the_pinned_commit(self):
        # The commit's worker allows only a fixed list; brand_new is a test it has but never named.
        for host, backend in ((None, "cpu"), ("mac", "metal")):
            jt.run(host, self.sha, backend, ["--fixture", "brand_new"], 30)
        # A commit with no worker at all still runs its own tests/inputs.py.
        jt.run(None, self.old, "cpu", ["--fixture", "inputs"], 30)
        with self.assertRaisesRegex(RuntimeError, "needs tests/brand_new.py"):
            jt.run(None, self.old, "cpu", ["--fixture", "brand_new"], 30)
        log = self.workers()
        self.assertEqual([w["version"] for w in log], ["tree"] * 4)
        for worker, pinned in zip(log, [WORKER % "commit"] * 2 + [None] * 2):
            root = Path(worker["root"])
            self.assertEqual(Path(worker["cwd"]).resolve(), root)
            self.assertEqual(root.name, "root")
            self.assertEqual(worker["pinned"], pinned)  # the commit's tools are never overwritten
            queue = Path(worker["queue"])
            self.assertEqual(queue.parent, root.parent / "worker" / "tools")
        self.assertEqual(self.scratch(), [])
        # Renders and checks run the same way, beside the commit's untouched worker.
        jt.run(None, self.sha, "cpu", [], 30)
        jt.run("mac", self.sha, "metal", self.render_args(), 30)
        for worker in self.workers()[-2:]:
            self.assertEqual(worker["version"], "tree")
            self.assertEqual(worker["pinned"], WORKER % "commit")
            self.assertEqual(Path(worker["queue"]).parent, Path(worker["root"]).parent / "worker" / "tools")

    def test_commit_older_than_the_worker_gets_the_controllers_worker(self):
        args = self.render_args()
        jt.run(None, self.old, "cpu", args, 30)
        self.assertEqual((self.out / "img.png").read_bytes(), b"one|8 6 4 3 1")
        self.assertEqual(self.workers()[0]["version"], "tree")

    def test_worker_ships_the_cache_modules(self):
        jt.local_probe(20)
        jt.run(None, self.sha, "cpu", [], 30)
        expected = ["compute_queue.py", "contention.py", "hrid.py", "job_cache.py", "job_fingerprint.py", "job_worker.py"]
        for worker in self.workers():
            self.assertEqual([n for n in worker["shipped"] if n.endswith(".py")], expected)

    def test_source_digest_is_the_received_archive_not_the_callers(self):
        os.environ.update(BR_JOB_SOURCE_DIGEST="f" * 64, BR_JOB_SCRATCH="1")
        jt.local_probe(20)
        jt.run(None, self.sha, "cpu", [], 30)
        jt.run("mac", self.sha, "metal", [], 30)
        archive = jt.archive_commit(self.sha)
        jt.local_run(archive, self.sha, "cpu", [], 30)
        # Bytes after the tar's end are drained and hashed too.
        jt.local_run(archive + bytes(1024), self.sha, "cpu", [], 30)
        jt.run(None, self.old, "cpu", [], 30)
        probe, *runs = self.workers()
        self.assertEqual((probe["scratch"], probe["digest"]), (None, None))
        want = hashlib.sha256(archive).hexdigest()
        self.assertEqual([w["digest"] for w in runs],
                         [want] * 3 + [hashlib.sha256(archive + bytes(1024)).hexdigest(),
                                       hashlib.sha256(jt.archive_commit(self.old)).hexdigest()])
        self.assertEqual({w["scratch"] for w in runs}, {"1"})
        self.assertNotEqual(want, runs[-1]["digest"])

    def test_run_returns_only_the_validated_cache_result(self):
        cases = [("hit\n", "hit"), ("miss\n", "miss"), ("bypass\n", "bypass"), ("hit", None),
                 ("HIT\n", None), ("hit\nPATH=/secret\n", None), ("x" * 100, None), ("", None),
                 ("symlink", None)]
        for host, backend in ((None, "cpu"), ("mac", "metal")):
            for index, (written, want) in enumerate(cases):
                with self.subTest(host=host, written=written):
                    os.environ["FAKE_CACHE"] = written
                    args = self.render_args("%s-%d.png" % (backend, index))
                    self.assertEqual(jt.run(host, self.sha, backend, args, 30), want)
                    self.assertEqual(jt.run(host, self.sha, backend, ["--fixture", "inputs"], 30), want)
        os.environ["FAKE_CACHE"] = "miss\n"
        self.assertEqual(jt.local_run(jt.archive_commit(self.sha), self.sha, "cpu", [], 30), "miss")
        # A worker that predates the report writes nothing: no result, and the job still succeeds.
        del os.environ["FAKE_CACHE"]
        self.assertIsNone(jt.run(None, self.sha, "cpu", [], 30))
        self.assertIsNone(jt.run("mac", self.sha, "metal", [], 30))
        # A failed job reports its failure, never a cache result.
        os.environ.update(FAKE_CACHE="hit\n", FAKE_WORKER="fail")
        with self.assertRaisesRegex(RuntimeError, "status 7"):
            jt.run(None, self.sha, "cpu", [], 30)
        self.assertEqual(self.scratch(), [])

    def test_cache_report_path_is_private_and_never_the_callers(self):
        planted = self.case / "planted"
        os.environ.update(BR_JOB_CACHE_REPORT=str(planted), FAKE_CACHE="hit\n")
        jt.local_probe(20)
        self.assertEqual(jt.run(None, self.sha, "cpu", [], 30), "hit")
        self.assertEqual(jt.run("mac", self.sha, "metal", [], 30), "hit")
        probe, *runs = self.workers()
        self.assertIsNone(probe["report"])
        for worker in runs:
            report = Path(worker["report"])
            self.assertEqual(report.resolve().parent, Path(worker["root"]).resolve().parent)  # the job's private directory
            self.assertEqual(report.name, "cache")
        self.assertFalse(planted.exists())

    def test_extraction_without_the_tarfile_data_filter(self):
        # macOS /usr/bin/python3 is 3.9 without tarfile.data_filter.
        command = [sys.executable, "-c", "import tarfile\ndel tarfile.data_filter\n"
                   "tarfile.TarFile.extraction_filter = staticmethod(tarfile.fully_trusted_filter)\n" + jt.BOOTSTRAP]
        with mock.patch.object(jt, "_local_command", return_value=(command, "local job")):
            jt.run(None, self.sha, "cpu", self.render_args(), 30)
        self.assertEqual((self.out / "img.png").read_bytes(), b"two|8 6 4 3 1")

    def test_failure_writes_nothing_and_reports_worker_stderr(self):
        for behave, message in (("fail", "status 7:\nworker: boom"), ("nooutput", "wrote no output")):
            os.environ["FAKE_WORKER"] = behave
            for host, backend in ((None, "cpu"), ("mac", "metal")):
                with self.assertRaisesRegex(RuntimeError, message):
                    jt.run(host, self.sha, backend, self.render_args(), 30)
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(self.scratch(), [])

    def test_never_clobbers_the_output(self):
        target = self.out / "img.png"
        target.write_bytes(b"previous")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            jt.run(None, self.sha, "cpu", self.render_args(), 30)
        target.unlink()
        receive = jt._receive

        def racing(*args):  # someone else writes the output while the job runs
            target.write_bytes(b"theirs")
            return receive(*args)

        with mock.patch.object(jt, "_receive", racing):
            with self.assertRaisesRegex(RuntimeError, "appeared while the job ran"):
                jt.run("mac", self.sha, "metal", self.render_args(), 30)
        self.assertEqual(target.read_bytes(), b"theirs")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["img.png"])
        self.assertEqual(self.scratch(), [])

    def test_cancel_stops_a_local_run(self):
        os.environ["FAKE_WORKER"] = "hang"
        cancel = threading.Event()
        threading.Timer(1.0, cancel.set).start()
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            jt.local_run(jt.archive_commit(self.sha), self.sha, "cpu", self.render_args(), 60,
                         cancel=cancel)
        self.assertLess(time.monotonic() - start, 15)
        (worker,) = self.workers()
        self.assertTrue(wait_until(lambda: not alive(worker["pid"])))
        self.assertTrue(wait_until(lambda: self.scratch() == []))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_validation(self):
        cases = [
            (self.sha[:12], "cpu", [], "full commit"),
            ("0" * 40, "cpu", [], "not in"),
            (self.sha, "gpu", [], "backend"),
            (self.sha, "cpu", ["a"], "args must be"),
            (self.sha, "cpu", ["scenes/a.br", "o.png", "8", "x", "4", "3", "1"], "height"),
            (self.sha, "cpu", ["scenes/nope.br", str(self.out / "o.png"), "8", "6", "4", "3", "1"],
             "not in commit"),
            (self.sha, "cpu", ["../a.br", str(self.out / "o.png"), "8", "6", "4", "3", "1"], "not a path"),
            (self.sha, "cpu", ["scenes/a.br", str(self.case / "missing" / "o.png"), "8", "6", "4", "3", "1"],
             "does not exist"),
        ]
        for sha, backend, args, message in cases:
            with self.subTest(args=args, sha=sha):
                with self.assertRaisesRegex(RuntimeError, message):
                    jt.run(None, sha, backend, args, 30)
        with self.assertRaisesRegex(RuntimeError, "timeout"):
            jt.run(None, self.sha, "cpu", [], 0)
        self.assertEqual(self.workers(), [])

    def test_local_run_verifies_the_archive_is_the_commit(self):
        with self.assertRaisesRegex(RuntimeError, "the archive is commit"):
            jt.local_run(jt.archive_commit(self.old), self.sha, "cpu", [], 30)
        with self.assertRaisesRegex(RuntimeError, "not a tar"):
            jt.local_run(b"junk" * 300, self.sha, "cpu", self.render_args(), 30)
        self.assertEqual(self.workers(), [])
        self.assertEqual(self.scratch(), [])

    def test_unix_hosts_use_the_reverse_bridge(self):
        calls = []
        fake = types.SimpleNamespace(
            probe=lambda host, timeout: calls.append(("probe", host, timeout)) or
            {"backends": ["metal"], "queue": {"cpu": 0, "gpu": 2}, "load": {"cpu": 0.0, "gpu": 1.0}},
            run=lambda *a: calls.append(("run",) + a) or "hit")
        with mock.patch.object(jt, "_reverse", return_value=fake):
            self.assertEqual(jt.probe("unix:/run/br.sock", 9)["queue"]["gpu"], 2)
            self.assertEqual(jt.run("unix:/run/br.sock", self.sha, "metal", ["--fixture", "f"], 9), "hit")
            # tools/job_reverse.py gets grouped Metal renders with the same prefixed args.
            grouped = ["--grouped-lights", *self.render_args()]
            self.assertEqual(jt.run("unix:/run/br.sock", self.sha, "metal", grouped, 9), "hit")
            for odd in (None, "secret", ["hit"]):
                fake.run = lambda *a, odd=odd: odd
                self.assertIsNone(jt.run("unix:/run/br.sock", self.sha, "metal", [], 9))
        self.assertEqual(calls, [("probe", "unix:/run/br.sock", 9),
                                 ("run", "unix:/run/br.sock", self.sha, "metal", ["--fixture", "f"], 9),
                                 ("run", "unix:/run/br.sock", self.sha, "metal", grouped, 9)])
        self.assertFalse(self.ssh_log.exists())

    # deadlines and cleanup

    def test_deadline_kills_the_worker_group(self):
        os.environ["FAKE_WORKER"] = "hang"
        start = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "timed out after 3s"):
            jt.run(None, self.sha, "cpu", self.render_args(), 3)
        self.assertLess(time.monotonic() - start, 10)
        (worker,) = self.workers()
        self.assertTrue(wait_until(lambda: not alive(worker["pid"])))
        self.assertEqual(self.scratch(), [])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_worker_timeout_is_a_timeout_error_with_its_message(self):
        os.environ["FAKE_WORKER"] = "timeout"
        for host, backend in ((None, "cpu"), ("mac", "metal")):
            with self.assertRaisesRegex(TimeoutError, r"timed out after 6s:\nworker: timed out after [0-9.]+ s while rendering"):
                jt.run(host, self.sha, backend, self.render_args(), 6)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_worker_output_is_not_passed_through(self):
        os.environ["FAKE_WORKER"] = "fail"
        err = self.case / "stderr"
        code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1])\n"
                "from tools import job_transport as jt\n"
                "jt.ROOT = Path(sys.argv[2])\n"
                "try:\n    jt.run(None, sys.argv[3], 'cpu', [], 30)\n"
                "except RuntimeError as e:\n    print(e)\n")
        with err.open("w") as f:
            out = subprocess.run([sys.executable, "-c", code, str(ROOT), str(self.repo), self.sha],
                                 stdout=subprocess.PIPE, stderr=f, text=True).stdout
        self.assertEqual(out, "local job: the worker exited with status 7:\nworker: boom\n")
        self.assertEqual(err.read_text(), "")

    def test_disconnect_stops_the_job_and_removes_scratch(self):
        os.environ["FAKE_WORKER"] = "hang"
        client = subprocess.Popen([sys.executable, "-c", (
            "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1])\n"
            "from tools import job_transport as jt\n"
            "jt.ROOT = Path(sys.argv[2])\n"
            "jt.run('mac', sys.argv[3], 'metal', sys.argv[4:], 120)\n"),
            str(ROOT), str(self.repo), self.sha, *self.render_args()],
            stderr=subprocess.DEVNULL)
        try:
            self.assertTrue(wait_until(self.workers))
        finally:
            client.kill()
            client.wait()
        (worker,) = self.workers()
        self.assertTrue(wait_until(lambda: not alive(worker["pid"])))
        self.assertTrue(wait_until(lambda: self.scratch() == []))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_stale_scratch_is_swept(self):
        base = self.temp / f"br-jobs-{os.getuid()}"
        base.mkdir(mode=0o700)
        (base / "job-stale" / "root").mkdir(parents=True)
        (base / "job-stale" / "lock").touch()
        jt.local_probe(20)
        self.assertEqual(self.scratch(), [])

    def test_shared_scratch_base_is_refused(self):
        base = self.temp / f"br-jobs-{os.getuid()}"
        base.mkdir(mode=0o755)
        base.chmod(0o755)
        with self.assertRaisesRegex(RuntimeError, "private directory"):
            jt.local_probe(20)


    # where scratch lives

    def use_default_scratch(self):
        """Unset TMPDIR; the system temporary directory is a private stand-in, never /tmp."""
        os.environ.pop("TMPDIR", None)
        os.environ.pop("TEMP", None)
        self.system = self.case / "system-tmp"
        self.system.mkdir(mode=0o700)
        os.environ["TMP"] = str(self.system)
        self.home = Path(os.environ["HOME"])
        self.home.chmod(0o755)
        self.jobs = self.home / ".cache" / "br" / "jobs"

    def with_bootstrap_prelude(self, prelude):
        command = [sys.executable, "-c", prelude + "\n" + jt.BOOTSTRAP]
        return mock.patch.object(jt, "_local_command", return_value=(command, "local job"))

    def entries(self, path):
        return sorted(p.name for p in path.iterdir()) if path.exists() else []

    @unittest.skipUnless(sys.platform.startswith("linux"), "the home default is Linux only")
    def test_default_scratch_is_private_under_home_cache(self):
        self.use_default_scratch()
        neighbours = self.home / ".cache" / "br" / "executables"
        neighbours.mkdir(parents=True, mode=0o700)
        (self.home / ".cache" / "br").chmod(0o700)
        (neighbours / "keep").write_text("cache entry")
        jt.run(None, self.sha, "cpu", self.render_args(), 30)
        jt.run("omarchy", self.sha, "cuda", [], 30)
        jt.local_probe(20)
        self.assertEqual((self.out / "img.png").read_bytes(), b"two|8 6 4 3 1")
        for worker in self.workers():
            job = Path(worker["cwd"]).parent
            self.assertEqual(job.parent, self.jobs)
            self.assertTrue(job.name.startswith("job-"))
            # The worker and its compilers get a temporary directory private to the job.
            self.assertEqual(worker["tmpdir"], str(job / "tmp"))
            self.assertEqual((worker["tmpmode"], worker["tmpuid"]), (0o700, os.getuid()))
            self.assertFalse(job.exists())
        self.assertEqual(self.jobs.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.entries(self.jobs), ["mutex"])
        self.assertEqual(self.entries(self.system), [])
        self.assertEqual(self.entries(self.temp), [])  # the TMPDIR setUp made, now unset
        self.assertEqual((neighbours / "keep").read_text(), "cache entry")
        self.assertEqual(self.entries(self.home / ".cache" / "br"), ["executables", "jobs"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "the home default is Linux only")
    def test_stale_scratch_is_swept_only_in_the_jobs_directory(self):
        self.use_default_scratch()
        (self.jobs / "job-stale" / "root").mkdir(parents=True)
        (self.jobs / "job-stale" / "lock").touch()
        for path in (self.home / ".cache", self.jobs.parent, self.jobs):
            path.chmod(0o700)
        (self.jobs / "notes").write_text("not scratch")
        beside = self.home / ".cache" / "br" / "job-beside"
        (beside / "root").mkdir(parents=True)
        (self.system / f"br-jobs-{os.getuid()}" / "job-stale").mkdir(parents=True, mode=0o700)
        (self.system / f"br-jobs-{os.getuid()}").chmod(0o700)
        jt.local_probe(20)
        self.assertEqual(self.entries(self.jobs), ["mutex", "notes"])
        self.assertTrue(beside.is_dir())
        self.assertEqual(self.entries(self.system / f"br-jobs-{os.getuid()}"), ["job-stale"])

    def test_explicit_tmpdir_is_kept_for_the_worker_and_its_compilers(self):
        jt.run(None, self.sha, "cpu", self.render_args(), 30)
        jt.run("mac", self.sha, "metal", [], 30)
        for worker in self.workers():
            self.assertEqual(worker["tmpdir"], str(self.temp))
            self.assertEqual(Path(worker["cwd"]).resolve().parent.parent,
                             (self.temp / f"br-jobs-{os.getuid()}").resolve())
        self.assertFalse((Path(os.environ["HOME"]) / ".cache" / "br" / "jobs").exists())

    def test_unusable_explicit_tmpdir_fails_without_falling_back(self):
        self.use_default_scratch()
        a_file = self.case / "a-file"
        a_file.write_text("")
        shared = self.case / "shared"
        (shared / f"br-jobs-{os.getuid()}").mkdir(parents=True)
        (shared / f"br-jobs-{os.getuid()}").chmod(0o777)
        for value, why in ((str(self.case / "missing"), "not an existing directory"),
                           ("relative/tmp", "not an absolute path"), (str(a_file), "not an existing directory"),
                           (str(shared), "private directory")):
            with self.subTest(tmpdir=value):
                os.environ["TMPDIR"] = value
                with self.assertRaisesRegex(RuntimeError, "TMPDIR cannot hold br job scratch: .*%s.*"
                                                          "fix or unset TMPDIR" % why) as caught:
                    jt.run(None, self.sha, "cpu", self.render_args(), 30)
                self.assertNotIn(value, str(caught.exception))
        self.assertEqual(self.workers(), [])
        self.assertFalse(self.jobs.exists())
        self.assertEqual(self.entries(self.system), [])
        self.assertEqual(list(self.out.iterdir()), [])

    @unittest.skipUnless(sys.platform.startswith("linux"), "the home default is Linux only")
    def test_unsafe_home_falls_back_to_private_system_temp(self):
        self.use_default_scratch()
        cache = self.home / ".cache"
        elsewhere = self.case / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        shared = self.case / "shared"
        shared.mkdir()
        shared.chmod(0o777)  # writable by anyone and not sticky

        def reset():
            shutil.rmtree(cache, ignore_errors=True)
            if cache.is_symlink():
                cache.unlink()
            self.home.chmod(0o755)
            os.environ["HOME"] = str(self.home)

        def jobs_link():
            (cache / "br").mkdir(parents=True, mode=0o700)
            (cache / "br" / "jobs").symlink_to(elsewhere)

        def br_into_shared():
            cache.mkdir(mode=0o700)
            (cache / "br").symlink_to(shared)

        def shared_cache():
            cache.mkdir()
            cache.chmod(0o777)

        cases = {
            "missing home": lambda: os.environ.update(HOME=str(self.case / "no-such-home")),
            "relative home": lambda: os.environ.update(HOME="home"),
            "dotdot home": lambda: os.environ.update(HOME=str(self.home / ".." / "home")),
            "shared home": lambda: self.home.chmod(0o777),
            "shared cache": shared_cache,
            "jobs is a link": jobs_link,
            "br leads into a shared directory": br_into_shared,
        }
        base = self.system / f"br-jobs-{os.getuid()}"
        for name, setup in cases.items():
            with self.subTest(name):
                reset()
                setup()
                self.worker_log.unlink(missing_ok=True)
                jt.run(None, self.sha, "cpu", ["--fixture", "inputs"], 30)
                (worker,) = self.workers()
                job = Path(worker["cwd"]).parent
                self.assertEqual(job.parent, base)
                self.assertEqual(worker["tmpdir"], str(job / "tmp"))
                self.assertEqual(worker["tmpmode"], 0o700)
                self.assertEqual(self.entries(elsewhere), [])
                self.assertEqual(self.entries(shared), [])
        reset()
        self.assertEqual(base.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.entries(base), ["mutex"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "the home default is Linux only")
    def test_full_disk_or_quota_is_reported_not_retried_elsewhere(self):
        self.use_default_scratch()
        quota = ("import errno, os\n"
                 "_mkdir = os.mkdir\n"
                 "def mkdir(path, *a, **k):\n"
                 "    if str(path).endswith('/jobs'):\n"
                 "        raise OSError(errno.EDQUOT, os.strerror(errno.EDQUOT), path)\n"
                 "    return _mkdir(path, *a, **k)\n"
                 "os.mkdir = mkdir\n")
        with self.with_bootstrap_prelude(quota):
            with self.assertRaisesRegex(RuntimeError, r"local job: the disk quota is exceeded while creating job "
                                                      r"scratch in ~/.cache/br/jobs \(EDQUOT\); free space there, "
                                                      r"or set TMPDIR to a private directory"):
                jt.run(None, self.sha, "cpu", self.render_args(), 30)
        self.assertEqual(self.entries(self.system), [])  # no silent fallback to the system temp
        full = ("import errno, os, tarfile\n"
                "def extractall(self, *a, **k):\n"
                "    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), 'scenes/a.br')\n"
                "tarfile.TarFile.extractall = extractall\n"
                "tarfile.TarFile.extract = extractall\n")
        for tmpdir, where in ((None, str(self.jobs)), (str(self.temp), str(self.temp / f"br-jobs-{os.getuid()}"))):
            with self.subTest(tmpdir=tmpdir):
                if tmpdir:
                    os.environ["TMPDIR"] = tmpdir
                with self.with_bootstrap_prelude(full):
                    with self.assertRaises(RuntimeError) as caught:
                        jt.run(None, self.sha, "cpu", self.render_args(), 30)
                message = str(caught.exception)
                self.assertEqual(message, "local job: no space is left on the device while extracting the commit "
                                          "in %s (ENOSPC); free space there, or set TMPDIR to a private directory "
                                          "on a filesystem with room" % ("$TMPDIR" if tmpdir else "job scratch"))
                self.assertNotIn(where, message)
                self.assertEqual(self.entries(Path(where)), ["mutex"])  # the partial job is removed
        self.assertEqual(self.workers(), [])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_the_compute_queue_is_shared_whatever_tmpdir_a_job_gets(self):
        # Jobs get different TMPDIRs; the default queue directory must not follow them.
        seen = []

        class Stop(Exception):
            pass

        def mkdir(path, *a, **k):
            seen.append(path)
            raise Stop

        os.environ.pop("BR_QUEUE_DIR", None)
        with mock.patch.object(compute_queue.Path, "mkdir", mkdir):
            for tmpdir in (str(self.temp), str(self.case / "job-a" / "tmp"), str(self.case / "job-b" / "tmp")):
                os.environ["TMPDIR"] = tmpdir
                with self.assertRaises(Stop):
                    compute_queue.directory()
        os.environ["TMPDIR"] = str(self.temp)
        self.assertEqual(len(set(seen)), 1)
        self.assertNotIn(str(self.case), str(seen[0]))
        # An explicit BR_QUEUE_DIR reaches every worker, with job-local and explicit TMPDIRs alike.
        queue = self.case / "queue"
        os.environ.update(BR_QUEUE_DIR=str(queue), FAKE_QUEUE="1")
        jt.run(None, self.sha, "cpu", [], 30)
        if sys.platform.startswith("linux"):
            self.use_default_scratch()
            jt.run(None, self.sha, "cpu", [], 30)
            jt.run("omarchy", self.sha, "cuda", [], 30)
        workers = self.workers()
        self.assertEqual({w["queue_dir"] for w in workers}, {str(queue)})
        self.assertEqual(len({w["tmpdir"] for w in workers}), len(workers))


if __name__ == "__main__":
    unittest.main()
