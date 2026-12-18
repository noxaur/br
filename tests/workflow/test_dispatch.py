"""Tests for br run routing (tools/dispatch.py) with a fake transport. No renders, SSH or GPU."""
import contextlib
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import dispatch  # noqa: E402

LINUX = "unix:/nonexistent"


class FakeTransport:
    """probe() answers from a table keyed by host; run() records calls."""

    def __init__(self, machines, fail=None, delay=0.0):
        self.machines, self.fail, self.delay = machines, fail, delay
        self.runs = []
        self.status = None  # the cache result run() returns

    def probe(self, host, timeout):
        info = self.machines.get(host)
        if info is None or isinstance(info, Exception):
            raise info or RuntimeError(f"ssh: connect to {host}: refused")
        return info

    def run(self, host, sha, backend, args, timeout):
        self.runs.append((host, sha, backend, list(args), timeout))
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError(self.fail)
        return self.status


def info(backends, cpu=(0, 0.0), gpu=(0, 0.0)):
    return {"backends": list(backends), "queue": {"cpu": cpu[0], "gpu": gpu[0]},
            "load": {"cpu": cpu[1], "gpu": gpu[1]}}


class DispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        git = ["git", "-C", str(self.repo)]
        subprocess.run(git + ["init", "-q"], check=True)
        (self.repo / "scene.br").write_text("scene\n")
        subprocess.run(git + ["add", "scene.br"], check=True)
        subprocess.run(git + ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                       check=True)
        self.sha = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        self.home = self.tmp / "home"
        self.home.mkdir()
        # Pretend to be the Omarchy box (Linux) with no Mac socket unless a test makes one.
        for name, value in (("is_mac", False), ("is_omarchy", True)):
            patcher = mock.patch.object(dispatch, name, lambda v=value: v)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(dispatch.Path, "home", lambda: self.home)
        patcher.start()
        self.addCleanup(patcher.stop)

    def mac_socket(self):
        path = dispatch.mac_socket()
        path.parent.mkdir(parents=True, exist_ok=True)
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(path))
        self.addCleanup(server.close)
        return f"unix:{path}"

    def go(self, argv, fake, env=None):
        """Run dispatch with fake transport; return (status, stderr, fake)."""
        env = {} if env is None else env
        err = io.StringIO()
        status = 0
        cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            with mock.patch.object(dispatch, "transport", lambda: fake), \
                 mock.patch.object(dispatch, "ROOT", self.repo), \
                 contextlib.redirect_stderr(err):
                opt = dispatch.parse(argv)
                dispatch.dispatch(opt, log=lambda m: print(m, file=sys.stderr) if opt.verbose
                                  else None, root=self.repo, env=env)
        except dispatch.DispatchError as exc:
            status, msg = exc.status, str(exc)
            err.write(msg)
        except SystemExit as exc:
            status = exc.code
        finally:
            os.chdir(cwd)
        return status, err.getvalue(), fake

    def render(self, *extra):
        return [*extra, str(self.repo / "scene.br"), str(self.tmp / "out.pfm"),
                "64", "48", "4", "5", "0"]

    # ---- routing

    def test_auto_prefers_free_gpu_and_is_quiet(self):
        fake = FakeTransport({None: info(["cpu", "cuda"])})
        status, err, _ = self.go(self.render(), fake)
        self.assertEqual((status, err), (0, ""))
        host, sha, backend, args, timeout = fake.runs[0]
        self.assertEqual((host, sha, backend), (None, self.sha, "cuda"))
        self.assertEqual(args[2:], ["64", "48", "4", "5", "0"])
        self.assertTrue(Path(args[0]).is_absolute() and Path(args[1]).is_absolute())

    def test_verbose_reports_the_cache_result_and_default_stays_quiet(self):
        sock = self.mac_socket()
        for host, device, backend in ((None, "local", "cpu"), (sock, "mac", "metal")):
            for status, shown in (("hit", "hit"), ("miss", "miss"), ("bypass", "bypass"),
                                  (None, "unknown"), ("PATH=/x", "unknown")):
                with self.subTest(device=device, status=status):
                    fake = FakeTransport({None: info(["cpu"]), sock: info(["metal"])})
                    fake.status = status
                    argv = ["--device", device, "--backend", backend, "--check"]
                    code, err, _ = self.go(["--verbose", *argv], fake)
                    self.assertEqual(code, 0, err)
                    self.assertEqual(err.splitlines()[-1], f"cache {shown} on {device} {backend}")
                    self.assertEqual(self.go(argv, fake)[:2], (0, ""))

    def test_auto_avoids_busy_slot(self):
        sock = self.mac_socket()
        fake = FakeTransport({None: info(["cpu", "cuda"], gpu=(2, 0.9)),
                              sock: info(["metal"])})
        status, _, _ = self.go(self.render(), fake)
        self.assertEqual(status, 0)
        self.assertEqual(fake.runs[0][:3], (sock, self.sha, "metal"))

    def test_auto_busy_load_without_queue_falls_to_free_cpu(self):
        fake = FakeTransport({None: info(["cpu", "cuda"], gpu=(0, 0.95))})
        self.go(self.render(), fake)
        self.assertEqual(fake.runs[0][2], "cpu")

    def test_auto_uses_least_busy_when_all_busy(self):
        sock = self.mac_socket()
        fake = FakeTransport({None: info(["cpu", "cuda"], cpu=(3, 1.0), gpu=(4, 1.0)),
                              sock: info(["metal"], gpu=(1, 0.6))})
        self.go(self.render(), fake)
        self.assertEqual(fake.runs[0][2], "metal")

    def test_auto_skips_unreachable_device(self):
        sock = self.mac_socket()
        fake = FakeTransport({None: info(["cpu"]), sock: RuntimeError("connection refused")})
        status, _, _ = self.go(self.render(), fake)
        self.assertEqual((status, fake.runs[0][2]), (0, "cpu"))

    def test_auto_without_mac_socket_never_probes_mac(self):
        fake = FakeTransport({None: info(["cpu"])})
        probed = []
        original = fake.probe
        fake.probe = lambda host, t: (probed.append(host), original(host, t))[1]
        self.go(self.render(), fake)
        self.assertEqual(probed, [None])

    def test_mac_never_runs_cuda_or_cpu_and_metal_never_off_mac(self):
        sock = self.mac_socket()
        fake = FakeTransport({None: info(["cpu", "cuda", "metal"], gpu=(5, 1.0), cpu=(5, 1.0)),
                              sock: info(["cpu", "metal"])})
        self.go(self.render("--backend", "cpu"), fake)
        self.assertEqual(fake.runs[0][0], None)  # mac's free cpu is not eligible
        fake.runs.clear()
        self.go(self.render("--backend", "metal"), fake)
        self.assertEqual(fake.runs[0][:3:2], (sock, "metal"))

    def test_check_sends_no_args(self):
        fake = FakeTransport({None: info(["cpu"])})
        status, _, _ = self.go(["--check", "--device", "local"], fake)
        self.assertEqual((status, fake.runs[0][3]), (0, []))

    def fixture_files(self, *names):
        (self.repo / "tests").mkdir(exist_ok=True)
        for name in names:
            (self.repo / "tests" / name).write_text("print('ok')\n")
        return self.commit("tests")

    def test_fixture_sends_two_args_and_no_files(self):
        self.fixture_files("metal_dense.py")
        fake = FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go(["--fixture", "dense", "--device", "local"], fake)
        self.assertEqual((status, fake.runs[0][3]), (0, ["--fixture", "dense"]), err)
        self.assertFalse((self.tmp / "out.pfm").exists())

    def test_new_fixtures_need_only_their_committed_script(self):
        sha = self.fixture_files("principled_spot.py", "emission.py", "Mixed_9.py")
        fake = FakeTransport({None: info(["cpu"])})
        for name in ("principled_spot", "emission", "Mixed_9"):
            status, err, _ = self.go(["--fixture", name, "--device", "local"], fake)
            self.assertEqual((status, err), (0, ""), name)
            self.assertEqual(fake.runs[-1][1:4:2], (sha, ["--fixture", name]))

    def test_dense_alias_accepts_either_dense_script(self):
        fake = FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go(["--fixture", "dense"], fake)
        self.assertEqual(status, 2)
        self.assertIn("tests/metal_dense.py or tests/cuda_dense.py is not in commit", err)
        self.fixture_files("cuda_dense.py")
        status, err, _ = self.go(["--fixture", "dense"], fake)
        self.assertEqual((status, err), (0, ""))

    def test_fixture_name_and_exclusivity_are_usage_errors(self):
        fake = FakeTransport({None: info(["cpu"])})
        for argv in (["--fixture", "-x"], ["--fixture", "../etc"], ["--fixture", ""],
                     ["--fixture", "a b"], ["--fixture", "tests/inputs"], ["--fixture", "9lives"],
                     ["--fixture", "inputs.py"], ["--fixture", "inputs\n"], ["--fixture", "é"],
                     ["--fixture", "a" * 65], ["--fixture", "dense", "--check"],
                     self.render("--fixture", "dense")):
            status, _, _ = self.go(argv, fake)
            self.assertEqual(status, 2, argv)
        self.assertEqual(fake.runs, [])

    def test_unsafe_fixture_name_says_what_a_name_is(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            dispatch.parse(["--fixture", "../etc/passwd"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("NAME of tests/NAME.py", err.getvalue())
        self.assertEqual(dispatch.parse(["--fixture", "a" * 64]).fixture, "a" * 64)

    def test_missing_fixture_fails_before_probing(self):
        probed = []
        fake = FakeTransport({None: info(["cpu"])})
        fake.probe = lambda host, t: probed.append(host)
        status, err, _ = self.go(["--fixture", "cornell"], fake)
        self.assertEqual((status, probed, fake.runs), (2, [], []))
        self.assertIn(f"tests/cornell.py is not in commit {self.sha[:12]}", err)
        self.assertNotIn("\n", err.strip())

    def test_fixture_must_be_a_regular_file_in_the_commit(self):
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "real.py").write_text("x\n")
        (self.repo / "tests" / "alias.py").symlink_to("real.py")
        (self.repo / "tests" / "outside.py").symlink_to(str(self.tmp / "secret.py"))
        (self.repo / "tests" / "dir.py").mkdir()
        (self.repo / "tests" / "dir.py" / "x").write_text("x\n")
        self.commit("tests")
        fake = FakeTransport({None: info(["cpu"])})
        for name in ("alias", "outside", "dir"):
            status, err, _ = self.go(["--fixture", name], fake)
            self.assertEqual(status, 2, name)
            self.assertIn("not a regular file", err)
        self.assertEqual(fake.runs, [])
        self.assertEqual(self.go(["--fixture", "real"], fake)[0], 0)

    def test_fixture_comes_from_the_selected_commit_not_the_tree(self):
        old = self.sha
        new = self.fixture_files("emission.py")
        fake = FakeTransport({None: info(["cpu"])})
        # Present at HEAD, absent at the older commit.
        status, err, _ = self.go(["--fixture", "emission", "--commit", old], fake)
        self.assertEqual(status, 2)
        self.assertIn(f"not in commit {old[:12]}", err)
        status, _, _ = self.go(["--fixture", "emission", "--commit", new], fake)
        self.assertEqual((status, fake.runs[-1][1]), (0, new))
        # Deleted or uncommitted in the working tree: the commit decides.
        (self.repo / "tests" / "emission.py").unlink()
        (self.repo / "tests" / "draft.py").write_text("x\n")
        self.assertEqual(self.go(["--fixture", "emission"], fake)[0], 0)
        status, err, _ = self.go(["--fixture", "draft"], fake)
        self.assertEqual(status, 2)
        self.assertIn("not in commit", err)

    def test_fixture_on_dirty_tree_runs_committed_script(self):
        sha = self.fixture_files("emission.py")
        (self.repo / "tests" / "emission.py").write_text("edited\n")
        fake = FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go(["--fixture", "emission", "--verbose"], fake)
        self.assertEqual(status, 0)
        self.assertIn("uncommitted edits are not included", err)
        self.assertEqual(fake.runs[-1][1], sha)
        self.assertEqual((self.repo / "tests" / "emission.py").read_text(), "edited\n")

    def test_real_fixtures_are_committed_scripts(self):
        # The shipped scripts, committed to the throwaway repo, so this also runs from an archive.
        scripts = ("inputs.py", "metal_dense.py", "cuda_dense.py", "spotlights.py",
                   "principled.py", "principled_spot.py")
        (self.repo / "tests").mkdir()
        for script in scripts:
            (self.repo / "tests" / script).write_bytes((ROOT / "tests" / script).read_bytes())
        sha = self.commit("tests")
        for name in ("inputs", "dense", "spotlights", "principled", "principled_spot"):
            self.assertEqual(dispatch.fixture_args(name, sha, self.repo), ["--fixture", name])

    # ---- scene input comes from the commit

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True)

    def commit(self, *paths):
        self.git("add", "-A", "--", *paths)
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "y")
        return subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()

    def scene_sent(self, scene, fake=None):
        fake = fake or FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go([scene, str(self.tmp / "out.pfm"), "8", "8", "1", "1", "0"],
                                 fake)
        return status, err, fake.runs[0][3][0] if fake.runs else None

    def test_deleted_scene_still_comes_from_commit(self):
        (self.repo / "scene.br").unlink()
        status, err, sent = self.scene_sent(str(self.repo / "scene.br"))
        self.assertEqual((status, err, sent), (0, "", str(self.repo.resolve() / "scene.br")))

    def test_relative_repo_path_from_outside_checkout(self):
        # go() runs from the temp dir, where scene.br is not a file.
        status, _, sent = self.scene_sent("scene.br")
        self.assertEqual((status, sent), (0, str(self.repo.resolve() / "scene.br")))

    def test_uncommitted_scene_is_usage_error(self):
        (self.repo / "new.br").write_text("new\n")
        status, err, sent = self.scene_sent(str(self.repo / "new.br"))
        self.assertEqual((status, sent), (2, None))
        self.assertIn("not in commit", err)
        status, err, _ = self.scene_sent(str(self.repo / "scene.br") + "x")
        self.assertEqual(status, 2)

    def test_scene_at_other_commit_uses_that_commit(self):
        old = self.sha
        (self.repo / "scene.br").unlink()
        self.commit("scene.br")
        fake = FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go(["--commit", old, str(self.repo / "scene.br"),
                                  str(self.tmp / "o.pfm"), "8", "8", "1", "1", "0"], fake)
        self.assertEqual(status, 0, err)
        status, err, _ = self.go([str(self.repo / "scene.br"), str(self.tmp / "o.pfm"),
                                  "8", "8", "1", "1", "0"], fake)
        self.assertEqual(status, 2)
        self.assertIn("not in commit", err)

    def test_working_tree_symlink_never_ships_outside_contents(self):
        secret = self.tmp / "secret.br"
        secret.write_text("secret\n")
        (self.repo / "scene.br").unlink()
        (self.repo / "scene.br").symlink_to(secret)
        status, _, sent = self.scene_sent(str(self.repo / "scene.br"))
        # The committed regular file is used, not the local link target.
        self.assertEqual((status, sent), (0, str(self.repo.resolve() / "scene.br")))
        (self.repo / "dir").symlink_to(self.tmp)
        status, err, sent = self.scene_sent(str(self.repo / "dir" / "secret.br"))
        self.assertEqual((status, sent), (2, None))
        self.assertIn("not in commit", err)

    def test_committed_symlink_resolves_inside_commit_only(self):
        (self.repo / "scenes").mkdir()
        (self.repo / "scenes" / "real.br").write_text("real\n")
        (self.repo / "scenes" / "alias.br").symlink_to("real.br")
        (self.repo / "up.br").symlink_to("scenes/../scene.br")
        (self.repo / "escape.br").symlink_to("../secret.br")
        (self.repo / "absolute.br").symlink_to(str(self.tmp / "secret.br"))
        (self.tmp / "secret.br").write_text("secret\n")
        self.commit(".")
        root = self.repo.resolve()
        for name, want in (("scenes/alias.br", "scenes/real.br"), ("up.br", "scene.br")):
            status, err, sent = self.scene_sent(str(self.repo / name))
            self.assertEqual((status, sent), (0, str(root / want)), err)
        for name in ("escape.br", "absolute.br"):
            status, err, sent = self.scene_sent(str(self.repo / name))
            self.assertEqual((status, sent), (2, None), name)
            self.assertIn("leaves the repository", err)

    def test_external_scene_file_is_sent_as_is(self):
        outside = self.tmp / "ext.br"
        outside.write_text("x\n")
        status, _, sent = self.scene_sent(str(outside))
        self.assertEqual((status, sent), (0, str(outside.resolve())))
        status, err, sent = self.scene_sent(str(self.tmp / "missing.br"))
        self.assertEqual((status, sent), (2, None))
        self.assertIn("does not exist", err)

    def test_external_link_into_checkout_uses_commit(self):
        link = self.tmp / "via.br"
        link.symlink_to(self.repo / "scene.br")
        (self.repo / "scene.br").write_text("edited\n")
        status, _, sent = self.scene_sent(str(link))
        self.assertEqual((status, sent), (0, str(self.repo.resolve() / "scene.br")))

    # ---- pinned never falls back

    def test_pinned_unreachable_fails_without_fallback(self):
        fake = FakeTransport({None: info(["cpu", "cuda"])})
        status, err, _ = self.go(self.render("--device", "omarchy"), fake,
                                 env={"BR_OMARCHY_HOST": "me@gone"})
        self.assertEqual(status, 1)
        self.assertIn("unreachable", err)
        self.assertEqual(fake.runs, [])

    def test_pinned_scratch_failure_does_not_suggest_network_fix(self):
        for cause in ("Disk quota exceeded", "No space left on device", "TMPDIR cannot hold br job scratch"):
            fake = FakeTransport({None: RuntimeError(cause)})
            status, err, _ = self.go(self.render("--device", "local"), fake)
            self.assertEqual(status, 1)
            self.assertIn(cause, err)
            self.assertNotIn("unreachable", err)
            self.assertEqual(fake.runs, [])

    def test_pinned_backend_missing_fails(self):
        fake = FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go(self.render("--device", "local", "--backend", "cuda"), fake)
        self.assertEqual(status, 1)
        self.assertIn("cannot run backend cuda", err)
        self.assertEqual(fake.runs, [])

    def test_pinned_backend_on_auto_device_does_not_switch_backend(self):
        fake = FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go(self.render("--backend", "cuda"), fake)
        self.assertEqual(status, 1)
        self.assertIn("offers backend cuda", err)
        self.assertEqual(fake.runs, [])

    def test_pinned_busy_device_still_used(self):
        fake = FakeTransport({None: info(["cpu", "cuda"], gpu=(9, 1.0))})
        status, _, _ = self.go(self.render("--device", "local", "--backend", "cuda"), fake)
        self.assertEqual((status, fake.runs[0][2]), (0, "cuda"))

    def test_pinned_mac_without_socket_says_start_worker(self):
        fake = FakeTransport({})
        status, err, _ = self.go(self.render("--device", "mac"), fake)
        self.assertEqual(status, 1)
        self.assertIn("start the Mac worker", err)

    def test_pinned_mac_uses_socket_and_env_override(self):
        sock = self.mac_socket()
        fake = FakeTransport({sock: info(["metal"]), "me@mac": info(["metal"])})
        self.go(self.render("--device", "mac"), fake)
        self.go(self.render("--device", "mac"), fake, env={"BR_MAC_HOST": "me@mac"})
        self.assertEqual([r[0] for r in fake.runs], [sock, "me@mac"])

    def test_mac_with_non_metal_backend_is_usage_error(self):
        status, _, _ = self.go(self.render("--device", "mac", "--backend", "cuda"),
                               FakeTransport({}))
        self.assertEqual(status, 2)
        status, _, _ = self.go(self.render("--device", "omarchy", "--backend", "metal"),
                               FakeTransport({}))
        self.assertEqual(status, 2)

    # ---- errors, deadline, commit, output protection

    def test_job_failure_is_reported(self):
        fake = FakeTransport({None: info(["cpu"])}, fail="renderer exited 3")
        status, err, _ = self.go(self.render(), fake)
        self.assertEqual(status, 1)
        self.assertIn("failed: renderer exited 3", err)

    def test_multiline_failure_is_one_concise_line(self):
        fake = FakeTransport({None: info(["cpu"])},
                             fail="cargo build\n   Compiling br\nerror: linker failed\n\n")
        status, err, _ = self.go(self.render(), fake)
        self.assertEqual((status, err), (1, "omarchy cpu failed: error: linker failed"))

    def test_worker_step_failure_keeps_reason_and_fix(self):
        fail = ("local: the job failed:\n"
                "FAIL build br-cpu (exit status 2, 3.1 s)\n"
                "  $ make -s --no-print-directory br-cpu\n"
                "  ... 40 earlier lines\n"
                "  In file included from src/a.c:1:\n"
                "  src/a.c:3:5: error: 'x' undeclared\n"
                "  make: *** [Makefile:9: br-cpu] Error 1\n"
                "  fix: fix the compile error above in this commit, then rerun\n")
        status, err, _ = self.go(self.render(), FakeTransport({None: info(["cpu"])}, fail=fail))
        self.assertEqual(status, 1)
        self.assertEqual(err, "omarchy cpu failed: build br-cpu (exit status 2, 3.1 s): "
                              "src/a.c:3:5: error: 'x' undeclared; "
                              "fix: fix the compile error above in this commit, then rerun")

    def test_worker_assertion_failure_keeps_last_reason(self):
        self.fixture_files("inputs.py")
        fail = ("FAIL tests/inputs.py (exit status 1, 0.4 s)\n"
                "  $ python3 tests/inputs.py\n"
                "  Traceback (most recent call last):\n"
                "    File \"tests/inputs.py\", line 9, in <module>\n"
                "  AssertionError: bad seed accepted\n"
                "  fix: see the assertion\n")
        status, err, _ = self.go(["--fixture", "inputs"],
                                 FakeTransport({None: info(["cpu"])}, fail=fail))
        self.assertEqual(err, "omarchy cpu failed: tests/inputs.py (exit status 1, 0.4 s): "
                              "AssertionError: bad seed accepted; fix: see the assertion")

    def test_worker_plain_failure_drops_prefix(self):
        fail = "local: the job failed:\njob_worker: unknown fixture 'x'; use one of inputs, dense"
        status, err, _ = self.go(["--check"], FakeTransport({None: info(["cpu"])}, fail=fail))
        self.assertEqual(err, "omarchy cpu failed: unknown fixture 'x'; use one of inputs, dense")

    def test_deadline_is_passed_down_and_enforced(self):
        fake = FakeTransport({None: info(["cpu"])})
        self.go(self.render("--timeout", "30"), fake)
        self.assertLessEqual(fake.runs[0][4], 30)
        self.assertGreater(fake.runs[0][4], 20)
        slow = FakeTransport({None: info(["cpu"])}, fail="killed", delay=0.2)
        status, err, _ = self.go(self.render("--timeout", "0.1"), slow)
        self.assertEqual(status, 124)
        self.assertIn("deadline", err)

    def test_deadline_spent_probing_is_124_and_never_runs(self):
        fake = FakeTransport({None: info(["cpu"])})
        original = fake.probe

        def slow(host, timeout):
            time.sleep(timeout + 0.05)
            raise TimeoutError("probe timed out")
        fake.probe = slow
        status, err, _ = self.go(["--check", "--timeout", "0.2"], fake)
        self.assertEqual(status, 124, err)
        self.assertIn("deadline passed while probing", err)
        self.assertEqual(fake.runs, [])
        # A probe that answers just as time runs out still must not start the job.
        fake.probe = lambda host, timeout: (time.sleep(timeout + 0.05), original(host, timeout))[1]
        status, _, _ = self.go(["--check", "--device", "local", "--timeout", "0.2"], fake)
        self.assertEqual((status, fake.runs), (124, []))

    def test_commit_resolves_to_sha_and_bad_rev_fails(self):
        fake = FakeTransport({None: info(["cpu"])})
        self.go(self.render("--commit", "HEAD"), fake)
        self.assertEqual(fake.runs[0][1], self.sha)
        for rev in ("nope", "--all", "-h"):
            status, err, _ = self.go(self.render("--commit=" + rev), fake)
            self.assertEqual(status, 2, rev)
            self.assertIn("not a commit", err)
            self.assertNotIn("\n", err.strip())

    def test_dirty_tree_is_silent_unless_verbose_and_left_alone(self):
        (self.repo / "scene.br").write_text("edited\n")
        fake = FakeTransport({None: info(["cpu"])})
        self.assertEqual(self.go(self.render(), fake)[:2], (0, ""))
        status, err, _ = self.go(self.render("--verbose"), fake)
        self.assertEqual(status, 0)
        self.assertIn("uncommitted edits are not included", err)
        self.assertEqual((self.repo / "scene.br").read_text(), "edited\n")
        self.assertEqual({r[1] for r in fake.runs}, {self.sha})

    def test_output_protection(self):
        fake = FakeTransport({None: info(["cpu"])})
        scene = str(self.repo / "scene.br")
        old = self.tmp / "old.pfm"
        old.write_text("keep")
        link = self.tmp / "link.pfm"
        link.symlink_to(self.tmp / "dangling")
        for out in (scene, str(self.tmp), str(self.tmp / "missing" / "x.pfm"), str(old),
                    str(link)):
            argv = [scene, out, "64", "48", "4", "5", "0"]
            status, _, _ = self.go(argv, fake)
            self.assertEqual(status, 2, out)
        status, err, _ = self.go([scene, "o.pfm", "64", "0", "4", "5", "0"], fake)
        self.assertEqual(status, 2)
        self.assertIn("height", err)
        self.assertEqual(fake.runs, [])
        self.assertEqual(old.read_text(), "keep")
        self.assertFalse(link.exists())

    # ---- --grouped-lights

    def test_grouped_lights_prefixes_the_cuda_render(self):
        fake = FakeTransport({None: info(["cpu", "cuda"])})
        status, err, _ = self.go(self.render("--backend", "cuda", "--grouped-lights"), fake)
        self.assertEqual(status, 0, err)
        host, sha, backend, args, _ = fake.runs[0]
        self.assertEqual((host, sha, backend), (None, self.sha, "cuda"))
        self.assertEqual(args, ["--grouped-lights", str(self.repo.resolve() / "scene.br"),
                                str(self.tmp / "out.pfm"), "64", "48", "4", "5", "0"])
        fake.runs.clear()
        self.go(self.render("--backend", "cuda"), fake)
        self.assertNotIn("--grouped-lights", fake.runs[0][3])

    def test_grouped_lights_prefixes_the_metal_render(self):
        sock = self.mac_socket()
        fake = FakeTransport({None: info(["cpu", "cuda"]), sock: info(["metal"])})
        for extra in ((), ("--device", "mac")):
            with self.subTest(extra=extra):
                fake.runs.clear()
                out = self.tmp / "out.pfm"
                status, err, _ = self.go(self.render("--backend", "metal", "--grouped-lights", *extra), fake)
                self.assertEqual(status, 0, err)
                host, sha, backend, args, _ = fake.runs[0]
                self.assertEqual((host, sha, backend), (sock, self.sha, "metal"))
                self.assertEqual(args, ["--grouped-lights", str(self.repo.resolve() / "scene.br"),
                                        str(out), "64", "48", "4", "5", "0"])

    def test_grouped_lights_never_falls_back_to_another_backend(self):
        fake = FakeTransport({None: info(["cpu"])})
        status, err, _ = self.go(self.render("--backend", "cuda", "--grouped-lights",
                                             "--device", "local"), fake)
        self.assertEqual((status, fake.runs), (1, []))
        self.assertIn("cannot run backend cuda", err)
        status, err, _ = self.go(self.render("--backend", "metal", "--grouped-lights"), fake)
        self.assertEqual((status, fake.runs), (1, []))

    def test_grouped_lights_needs_explicit_gpu_backend_and_a_render(self):
        self.fixture_files("inputs.py")
        sock = self.mac_socket()
        fake = FakeTransport({None: info(["cpu", "cuda"]), sock: info(["metal"])})
        for argv in (self.render("--grouped-lights"),
                     self.render("--grouped-lights", "--backend", "auto"),
                     self.render("--grouped-lights", "--backend", "cpu"),
                     self.render("--grouped-lights", "--backend", "cuda", "--device", "mac"),
                     self.render("--grouped-lights", "--backend", "metal", "--device", "omarchy"),
                     ["--grouped-lights", "--backend", "cuda", "--check"],
                     ["--grouped-lights", "--backend", "metal", "--check"],
                     ["--grouped-lights", "--backend", "cuda", "--fixture", "inputs"],
                     ["--grouped-lights", "--backend", "metal", "--device", "mac", "--fixture", "inputs"]):
            status, err, _ = self.go(argv, fake)
            self.assertEqual(status, 2, argv)
            self.assertIn("--", err)
        self.assertEqual(fake.runs, [])
        _, err, _ = self.go(self.render("--grouped-lights", "--backend", "cpu"), fake)
        self.assertIn("--backend cuda or --backend metal", err)
        _, err, _ = self.go(self.render("--grouped-lights"), fake)
        self.assertIn("not auto", err)
        _, err, _ = self.go(["--grouped-lights", "--backend", "cuda", "--check"], fake)
        self.assertIn("not --check or --fixture", err)

    def test_grouped_lights_wrapper_requires_br_cuda_or_metal(self):
        for argv, why in ((["--grouped-lights", "s.br", "o.pfm", "1", "1", "1", "1", "0"], "cpu"),
                          (["cpu", "--grouped-lights", "s.br"], "br metal --grouped-lights"),
                          (["cuda", "s.br", "--grouped-lights"], "usage: br cuda --grouped-lights"),
                          (["metal", "s.br", "--grouped-lights"], "usage: br metal --grouped-lights"),
                          (["metal", "--grouped-lights", "s.br", "--grouped-lights"],
                           "usage: br metal --grouped-lights")):
            proc = subprocess.run([sys.executable, str(ROOT / "br"), *argv],
                                  capture_output=True, text=True)
            self.assertEqual((proc.returncode, proc.stdout), (2, ""), argv)
            self.assertIn(why, proc.stderr)

    def test_cli_usage_errors_exit_2(self):
        for argv in (["run"], ["run", "--check", "a"], ["run", "a", "b"],
                     ["run", "--check", "--timeout", "0"], ["run", "--check", "--timeout", "nan"],
                     ["run", "--check", "--timeout", "inf"], ["run", "--check", "--timeout", "-1"]):
            proc = subprocess.run([sys.executable, str(ROOT / "br"), *argv],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, argv)
            self.assertEqual(proc.stdout, "")


if __name__ == "__main__":
    unittest.main()
