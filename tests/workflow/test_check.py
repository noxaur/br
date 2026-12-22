"""Tests for tools/check.py and tools/install-hooks.sh. Nothing here builds, renders or needs a GPU."""
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check  # noqa: E402

PRESENT = {name: (lambda: True, fix) for name, (_, fix) in check.NEEDS.items()}


class Recorder:
    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def __call__(self, step, env):
        self.calls.append(step.name)
        assert env["BR_QUEUE_DIR"]
        return "FAIL %s\n  fix: %s" % (step.name, step.fix) if step.name in self.fail else None


def execute(mode, runner, needs=PRESENT, env=None, **kw):
    out = io.StringIO()
    with mock.patch.dict(check.NEEDS, needs, clear=True):
        status = check.execute(mode, runner=runner, out=out, env={} if env is None else env, **kw)
    return status, out.getvalue()


class CheckOutput(unittest.TestCase):
    def test_shader_failure_without_artifact_flag_prints_replay_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, TMPDIR=tmp, BR_TEST_RUN="run-quiet-falcon")
            env.pop("ARTIFACTS", None)
            cmd = [sys.executable, str(ROOT / "tests/shader_domains.py"), "/bin/false",
                   "--blender", "/bin/false", "--seed", "42"]
            result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
            self.assertNotEqual(result.returncode, 0)
            replay = Path(tmp) / "domains-42-quiet-falcon"
            self.assertIn(str(replay), result.stdout + result.stderr)
            self.assertTrue(replay.is_dir())

    def test_repeated_failure_keeps_both_seeded_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, BR_TEST_RUN="run-quiet-falcon")
            cmd = [sys.executable, str(ROOT / "tests/blackbox.py"), "/bin/false",
                   "--only", "bevel", "--seed", "42", "--artifacts", tmp]
            for suffix in ("quiet-falcon", "quiet-falcon-2"):
                result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 1, result.stderr)
                replay = Path(tmp) / ("property-bevel-42-0-" + suffix) / "failure.json"
                self.assertIn(str(replay), result.stdout + result.stderr)
                self.assertTrue(replay.is_file())
            self.assertEqual(len(list(Path(tmp).glob("*/failure.json"))), 2)

    def test_cli_summarizes_noisy_failure_and_retains_full_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            (root / "tests").mkdir()
            shutil.copy(ROOT / "tools/check.py", root / "tools")
            shutil.copy(ROOT / "tools/hrid.py", root / "tools")
            make = root / "make"
            make.write_text("#!/bin/sh\nexit 0\n")
            make.chmod(0o755)
            # No Blender: blender_path() would put the folder of a real one, such as /usr/bin, ahead of the
            # stub make and run the host's real toolchain instead.
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], BR_TEST_GPU="none",
                       BLENDER="no-test-blender")
            command = [sys.executable, "tools/check.py", "inputs"]
            script = root / "tests/inputs.py"
            script.write_text("print('passed case\\n' * 844)\n")
            success = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual((success.returncode, success.stdout, success.stderr), (0, "", ""))
            script.write_text("""
print("FAIL input seed=42 invalid header " + "x" * 10000)
print("  replay python3 tests/inputs.py build/br --seed 42")
print("repeated detail" * 200)
for i in range(844):
    print("case", i)
raise SystemExit(9)
""")
            failure = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(failure.returncode, 1)
            self.assertIn("exit status 9", failure.stderr)
            self.assertIn("seed=42 invalid header", failure.stderr)
            self.assertIn("replay python3 tests/inputs.py build/br --seed 42", failure.stderr)
            self.assertLess(len(failure.stderr), 1000)
            log = Path(failure.stderr.split("  log: ")[1].strip()).read_text()
            self.assertIn("x" * 10000, log)
            self.assertIn("case 843", log)
            verbose = subprocess.run(command + ["--verbose"], cwd=root, env=env, capture_output=True,
                                     text=True, timeout=20)
            self.assertEqual(verbose.returncode, 1)
            self.assertIn("case 843", verbose.stderr)


class Modes(unittest.TestCase):
    def test_cpu_mode_never_touches_cuda_or_references(self):
        r = Recorder()
        status, out = execute("test", r)
        self.assertEqual((status, out), (0, ""))
        self.assertEqual(r.calls[0], "build")
        self.assertEqual(r.calls.count("build"), 1)
        self.assertFalse({"cuda-preflight", "build-cuda", "references", "verify"} & set(r.calls))

    def test_cuda_success_is_silent_and_ordered(self):
        r = Recorder()
        status, out = execute("cuda", r)
        self.assertEqual((status, out), (0, ""))
        self.assertEqual(r.calls[:4], ["cuda-preflight", "build", "build-cuda", "references"])
        self.assertEqual(r.calls.count("build"), 1)
        self.assertTrue({"verify", "inputs-cuda", "verify-cuda", "cuda-dense", "silhouette"} <= set(r.calls))

    def test_missing_cuda_fails_before_any_build(self):
        r = Recorder(fail={"cuda-preflight"})
        status, out = execute("cuda", r)
        self.assertEqual(status, 1)
        self.assertEqual(r.calls, ["cuda-preflight"])
        self.assertIn("make test and make check need no CUDA", out)

    def test_cuda_build_failure_stops_before_references(self):
        r = Recorder(fail={"build-cuda"})
        status, out = execute("cuda", r)
        self.assertEqual(status, 1)
        self.assertEqual(r.calls, ["cuda-preflight", "build", "build-cuda"])
        self.assertIn("cuda_preflight.py --verbose", out)

    def test_full_without_blender_fails_before_building(self):
        needs = dict(PRESENT, blender=(lambda: False, "Blender is not on PATH"))
        r = Recorder()
        status, out = execute("full", r, needs)
        self.assertEqual((status, r.calls), (1, []))
        self.assertIn("FAIL references, clamp-export, bump-exports, volume-exports: Blender is not on PATH", out)
        self.assertIn("fix:", out)
        self.assertEqual(out.count("Blender is not on PATH"), 1, out)

    def test_skips_are_quiet_on_success_and_shown_with_failures(self):
        needs = dict(PRESENT, blender=(lambda: False, "Blender is not on PATH"))
        self.assertEqual(execute("test", Recorder(), needs), (0, ""))
        status, out = execute("test", Recorder(fail={"clippy"}), needs)
        self.assertEqual(status, 1)
        self.assertIn("skip clamp-export, bump-exports, volume-exports", out)
        self.assertIn("FAIL clippy", out)
        _, out = execute("test", Recorder(), needs, verbose=True)
        self.assertIn("skip clamp-export, bump-exports, volume-exports: Blender is not on PATH", out)
        self.assertIn("ok   build", out)

    def test_names_limit_checks_but_not_builds(self):
        r = Recorder()
        self.assertEqual(execute("cuda", r, names=["cuda-dense"])[0], 0)
        self.assertEqual(r.calls, ["cuda-preflight", "build", "build-cuda", "references", "cuda-dense"])


class Forward(unittest.TestCase):
    """run() passes a preflight's own FAIL lines through and keeps full diagnostics when it crashes."""

    def step(self, code):
        return check.PREFLIGHT._replace(cmd=[sys.executable, "-c", code], timeout=60)

    def test_ordinary_failure_prints_only_fail_lines(self):
        code = ("import sys; print('FAIL nvcc     NVCC is set but empty', file=sys.stderr); "
                "print('cuda preflight failed. Rerun with --verbose', file=sys.stderr); sys.exit(1)")
        self.assertEqual(check.run(self.step(code), dict(os.environ)), "FAIL nvcc     NVCC is set but empty")

    def test_crash_keeps_command_output_and_fix(self):
        out = check.run(self.step("raise RuntimeError('boom')"), dict(os.environ))
        self.assertTrue(out.startswith("FAIL cuda-preflight (exit status 1"), out)
        self.assertIn("RuntimeError: boom", out)
        self.assertIn("  fix: ", out)

    def test_unexpected_status_keeps_diagnostics(self):
        out = check.run(self.step("import sys; print('FAIL x'); sys.exit(3)"), dict(os.environ))
        self.assertIn("FAIL cuda-preflight (exit status 3", out)
        self.assertIn("  $ ", out)

    def test_other_steps_are_not_forwarded(self):
        step = check.BUILD._replace(cmd=[sys.executable, "-c", "print('FAIL x'); raise SystemExit(1)"], timeout=60)
        self.assertIn("FAIL build (exit status 1", check.run(step, dict(os.environ)))

    @unittest.skipUnless(os.name == "posix", "needs a POSIX shell environment")
    def test_cli_empty_nvcc_prints_only_fail_lines(self):
        # cc-rs, and so the preflight, prefers NVCC_<target>, NVCC_<target_underscored> and HOST_NVCC over NVCC.
        # Drop every NVCC override the caller has, or one of them could pass the preflight and start a CUDA build.
        env = {k: v for k, v in os.environ.items()
               if k not in ("NVCC", "HOST_NVCC", "TARGET_NVCC") and not k.startswith("NVCC_")}
        with tempfile.TemporaryDirectory() as tmp:
            # If the preflight passed anyway, these stand-ins record and refuse any build.
            marker = Path(tmp) / "built"
            for tool in ("make", "cargo", "nvcc"):
                fake = Path(tmp) / tool
                fake.write_text("#!/bin/sh\necho %s >> '%s'\nexit 97\n" % (tool, marker))
                fake.chmod(0o755)
            env.update(NVCC="", PATH=tmp + os.pathsep + env.get("PATH", ""))
            p = subprocess.run([sys.executable, str(ROOT / "tools/check.py"), "--cuda"], env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertFalse(marker.exists(), "a build ran: " + (marker.read_text() if marker.exists() else ""))
        self.assertEqual((p.returncode, p.stdout), (1, ""), p.stderr)
        self.assertEqual(p.stderr.splitlines(), [
            "FAIL nvcc     NVCC is set but empty, so Cargo cannot find nvcc. Unset it or set it to the nvcc path"])


class Jobs(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(check.jobs_from_env({}), 0)
        self.assertEqual(check.jobs_from_env({"BR_CHECK_JOBS": " 3 "}), 3)
        for bad in ("0", "-2", "four", "1.5"):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                check.jobs_from_env({"BR_CHECK_JOBS": bad})

    def test_invalid_jobs_fails_without_running_anything(self):
        r = Recorder()
        status, out = execute("test", r, env={"BR_CHECK_JOBS": "lots"})
        self.assertEqual((status, r.calls), (2, []))
        self.assertIn("BR_CHECK_JOBS must be a positive integer, not 'lots'", out)

    def test_cli_reports_invalid_jobs_without_traceback(self):
        env = dict(os.environ, BR_CHECK_JOBS="lots")
        p = subprocess.run([sys.executable, str(ROOT / "tools/check.py"), "--cuda"], env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("Traceback", p.stderr)
        self.assertIn("BR_CHECK_JOBS", p.stderr)

    def test_list_puts_preflight_first(self):
        p = subprocess.run([sys.executable, str(ROOT / "tools/check.py"), "--cuda", "--list"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(p.stdout.startswith("cuda-preflight"))


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class Hooks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        # Ignore the caller's config and any GIT_DIR a surrounding hook exported.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        self.git("init", "-q")

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, env=self.env, capture_output=True, text=True)

    def install(self):
        return subprocess.run(["sh", str(ROOT / "tools/install-hooks.sh")], cwd=self.repo, env=self.env,
                              capture_output=True, text=True, timeout=60)

    def hooks_path(self):
        return self.git("config", "--get", "core.hooksPath").stdout.strip()

    def test_installs_when_clean_and_is_idempotent(self):
        p = self.install()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.hooks_path(), "tools/hooks")
        p = self.install()
        self.assertEqual((p.returncode, p.stdout, p.stderr), (0, "", ""))

    def test_refuses_to_override_other_hooks_path(self):
        self.git("config", "core.hooksPath", ".husky")
        p = self.install()
        self.assertEqual(p.returncode, 1)
        self.assertIn("already .husky", p.stderr)
        self.assertEqual(self.hooks_path(), ".husky")

    def test_refuses_when_git_hooks_are_active(self):
        hook = self.repo / ".git/hooks/pre-commit"
        hook.write_text("#!/bin/sh\n")
        hook.chmod(0o755)
        p = self.install()
        self.assertEqual(p.returncode, 1)
        self.assertIn("pre-commit", p.stderr)
        self.assertEqual(self.hooks_path(), "")


if __name__ == "__main__":
    unittest.main()
