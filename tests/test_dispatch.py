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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import dispatch  # noqa: E402

LINUX = "unix:/nonexistent"


class FakeTransport:
    """probe() answers from a table keyed by host; run() records calls."""

    def __init__(self, machines, fail=None, delay=0.0):
        self.machines, self.fail, self.delay = machines, fail, delay
        self.runs = []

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

    def test_fixture_sends_two_args_and_no_files(self):
        fake = FakeTransport({None: info(["cpu"])})
        status, _, _ = self.go(["--fixture", "cornell_small-2", "--device", "local"], fake)
        self.assertEqual((status, fake.runs[0][3]), (0, ["--fixture", "cornell_small-2"]))
        self.assertFalse((self.tmp / "out.pfm").exists())

    def test_fixture_name_and_exclusivity_are_usage_errors(self):
        fake = FakeTransport({None: info(["cpu"])})
        for argv in (["--fixture", "-x"], ["--fixture", "../etc"], ["--fixture", ""],
                     ["--fixture", "a b"], ["--fixture", "a", "--check"],
                     self.render("--fixture", "a")):
            status, _, _ = self.go(argv, fake)
            self.assertEqual(status, 2, argv)
        self.assertEqual(fake.runs, [])

    # ---- pinned never falls back

    def test_pinned_unreachable_fails_without_fallback(self):
        fake = FakeTransport({None: info(["cpu", "cuda"])})
        status, err, _ = self.go(self.render("--device", "omarchy"), fake,
                                 env={"BR_OMARCHY_HOST": "me@gone"})
        self.assertEqual(status, 1)
        self.assertIn("unreachable", err)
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

    def test_deadline_is_passed_down_and_enforced(self):
        fake = FakeTransport({None: info(["cpu"])})
        self.go(self.render("--timeout", "30"), fake)
        self.assertLessEqual(fake.runs[0][4], 30)
        self.assertGreater(fake.runs[0][4], 20)
        slow = FakeTransport({None: info(["cpu"])}, fail="killed", delay=0.2)
        status, err, _ = self.go(self.render("--timeout", "0.1"), slow)
        self.assertEqual(status, 124)
        self.assertIn("deadline", err)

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
