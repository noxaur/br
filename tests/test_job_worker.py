"""Exercise tools/job_worker.py in a throwaway checkout with a fake Makefile, renderer and tests."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
LINUX = sys.platform.startswith("linux")
HOLD = """
import pathlib, sys, time
sys.path.insert(0, sys.argv[1])
from tools.compute_queue import admitted
with admitted(sys.argv[2], True):
    pathlib.Path(sys.argv[3]).touch()
    while pathlib.Path(sys.argv[4]).exists():
        time.sleep(.02)
"""
# The renderer records its arguments, writes the frame, then follows $BEHAVIOR.
RENDERER = """#!/bin/sh
echo "$@" > "$LOG"
case "$BEHAVIOR" in
  fail) echo "scene error on line 3" >&2; exit 3 ;;
  hang) sleep 60 & echo $! > "$PIDFILE"; wait ;;
esac
printf 'PF\\n1 1\\n-1.0\\n' > "$2"
"""


def gone(pid, wait=3.0):
    end = time.monotonic() + wait
    while time.monotonic() < end:
        try:
            with open("/proc/%d/stat" % pid) as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except FileNotFoundError:
            return True
        except OSError:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
        time.sleep(.05)
    return False


class Checkout(unittest.TestCase):
    """A throwaway checkout holding only the three worker files, a fake Makefile and renderer."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp / "checkout"
        (self.root / "tools").mkdir(parents=True)
        # The transport overlays only these three files onto older commits.
        for name in ("job_worker.py", "compute_queue.py", "contention.py"):
            shutil.copy(ROOT / "tools" / name, self.root / "tools" / name)
        queue = self.tmp / "queue"
        queue.mkdir(mode=0o700)
        self.env = dict(os.environ, BR_QUEUE_DIR=str(queue), LOG=str(self.tmp / "log"),
                        PIDFILE=str(self.tmp / "pid"), BR_CONTENTION_WINDOW="0.01", PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("BR_JOB_VERBOSE", None)
        self.makefile()

    def makefile(self, build="cp renderer.sh $@ && chmod +x $@"):
        (self.root / "renderer.sh").write_text(RENDERER)
        (self.root / "Makefile").write_text("build/br build/br-cuda build/br-metal:\n\tmkdir -p build\n\t%s\n" % build)

    def worker(self, *args, cwd=None, **env):
        return subprocess.run([sys.executable, str(self.root / "tools/job_worker.py"), *args], cwd=cwd or self.tmp,
                              env=dict(self.env, **env), capture_output=True, text=True, timeout=60)

    def script(self, name, body="import sys, os\nopen(os.environ['LOG'], 'a').write(' '.join(sys.argv) + '\\n')\n"):
        path = self.root / "tests" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(body)

    def hold(self, resource):
        """Occupy a queue slot until the returned cleanup runs."""
        ready, gate = self.tmp / "held", self.tmp / "gate"
        gate.touch()
        proc = subprocess.Popen([sys.executable, "-c", HOLD, str(self.root), resource, ready, gate], env=self.env)
        end = time.monotonic() + 10
        while not ready.exists():
            self.assertLess(time.monotonic(), end, "holder never got the slot")
            time.sleep(.02)

        def release():
            gate.unlink(missing_ok=True)
            proc.wait(10)
        self.addCleanup(release)
        return release


class WorkerTests(Checkout):
    def test_probe_reports_backends_queue_and_load(self):
        release = self.hold("gpu")
        result = self.worker("probe")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(set(report), {"backends", "queue", "load"})
        self.assertEqual(report["queue"], {"cpu": 0, "gpu": 1})
        for key in ("cpu", "gpu"):
            self.assertIsInstance(report["load"][key], float)
            self.assertTrue(0 <= report["load"][key] <= 1)
        if sys.platform == "darwin":
            self.assertEqual(report["backends"], ["metal"])
        elif LINUX:
            self.assertEqual(report["backends"][0], "cpu")
            self.assertTrue(set(report["backends"]) <= {"cpu", "cuda"})
        release()
        self.assertEqual(json.loads(self.worker("probe").stdout)["queue"], {"cpu": 0, "gpu": 0})

    def test_usage_errors_are_actionable(self):
        cases = [((), "usage"), (("run",), "usage"), (("run", "vulkan", "5"), "unknown backend"),
                 (("run", "cpu", "-1"), "TIMEOUT"), (("run", "cpu", "soon"), "TIMEOUT"),
                 (("run", "cpu", "5", "a.br"), "expected 7 render arguments"),
                 (("run", "cpu", "5", "--fixture"), "--fixture takes one name"),
                 (("run", "cpu", "5", "--fixture", "../x"), "bad fixture name '../x': use ASCII letters"),
                 (("run", "cpu", "5", "--fixture", "-v"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "tests/inputs"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "inputs.py"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "9lives"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", ""), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "inputs\n"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "caf\u00e9"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "\u0661"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "a" * 65), "at most 64 characters"),
                 (("run", "vulkan", "5", "--fixture", "x;rm"), "bad fixture name"),
                 (("run", "cpu", "5", "--fixture", "inputs", "x"), "--fixture takes one name")]
        if LINUX:
            cases += [(("run", "metal", "5"), "use --device mac"),
                      (("run", "cpu", "5", "missing.br", "f.pfm", "1", "1", "1", "1", "1"), "scene not found"),
                      (("run", "cpu", "5", "missing.br", "f.pfm", "0", "1", "1", "1", "1"), "width must be")]
        if sys.platform == "darwin":
            cases.append((("run", "cpu", "5"), "Metal only"))
        for args, text in cases:
            with self.subTest(args=args):
                result = self.worker(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(text, result.stderr)
                self.assertEqual(result.stdout, "")
        self.assertFalse((self.root / "build").exists(), "a usage error must not build")


@unittest.skipUnless(LINUX, "the fake checkout renders on the Linux CPU backend")
class RunTests(Checkout):
    def render(self, timeout="30", **env):
        (self.tmp / "scene.br").write_text("camera 0 0 1 0 0 0 0 1 0 45\n")
        return self.worker("run", "cpu", timeout, "scene.br", "out/frame.pfm", "4", "3", "2", "1", "7", **env)

    def test_render_is_quiet_and_resolves_paths_from_the_caller(self):
        (self.tmp / "out").mkdir()
        result = self.render()
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        self.assertTrue((self.tmp / "out/frame.pfm").read_bytes().startswith(b"PF"))
        self.assertEqual((self.tmp / "log").read_text().split(),
                         [str(self.tmp / "scene.br"), str(self.tmp / "out/frame.pfm"), "4", "3", "2", "1", "7"])

    def test_missing_output_directory_fails_before_building(self):
        result = self.render()
        self.assertEqual(result.returncode, 2)
        self.assertIn("output directory does not exist", result.stderr)

    def test_renderer_failure_shows_its_output_and_a_fix(self):
        (self.tmp / "out").mkdir()
        result = self.render(BEHAVIOR="fail")
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL render (exit status 3", result.stderr)
        self.assertIn("scene error on line 3", result.stderr)
        self.assertIn("fix:", result.stderr)

    def test_build_failure_names_the_target(self):
        self.makefile("echo 'error[E0308]: mismatched types' && false")
        (self.tmp / "out").mkdir()
        result = self.render()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL build build/br", result.stderr)
        self.assertIn("E0308", result.stderr)

    def test_timeout_counts_queue_wait(self):
        self.hold("cpu")
        start = time.monotonic()
        result = self.worker("run", "cpu", "0.5")
        self.assertLess(time.monotonic() - start, 10)
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("timed out after 0.5 s while waiting in the cpu queue for build build/br", result.stderr)
        self.assertEqual(json.loads(self.worker("probe").stdout)["queue"]["cpu"], 1, "worker left a ticket")

    def test_timeout_kills_the_renderer_and_its_children(self):
        (self.tmp / "out").mkdir()
        result = self.render("1.5", BEHAVIOR="hang")
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("while render", result.stderr)
        self.assertTrue(gone(int((self.tmp / "pid").read_text())), "renderer child survived the timeout")
        self.assertEqual(json.loads(self.worker("probe").stdout)["queue"], {"cpu": 0, "gpu": 0})

    def test_sigterm_kills_the_job(self):
        (self.tmp / "out").mkdir()
        (self.tmp / "scene.br").write_text("")
        proc = subprocess.Popen([sys.executable, str(self.root / "tools/job_worker.py"), "run", "cpu", "60",
                                 "scene.br", "out/f.pfm", "1", "1", "1", "1", "1"], cwd=self.tmp,
                                env=dict(self.env, BEHAVIOR="hang"), stderr=subprocess.PIPE, text=True)
        pidfile = self.tmp / "pid"
        end = time.monotonic() + 20
        while not (pidfile.exists() and pidfile.read_text().strip()):
            self.assertLess(time.monotonic(), end)
            time.sleep(.05)
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=20)
        self.assertEqual(proc.returncode, 128 + signal.SIGTERM, err)
        self.assertIn("stopped by SIGTERM", err)
        self.assertTrue(gone(int(pidfile.read_text())))

    def test_check_runs_the_commits_scripts_and_skips_missing_ones(self):
        self.script("inputs.py")
        self.script("metal_dense.py")
        result = self.worker("run", "cpu", "30")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(self.tmp.joinpath("log").read_text().splitlines(),
                         ["tests/inputs.py %s" % (self.root / "build/br"),
                          "tests/metal_dense.py %s --cpu" % (self.root / "build/br")])
        verbose = self.worker("run", "cpu", "30", BR_JOB_VERBOSE="1")
        self.assertIn("skip tests/cpu_boundaries.py: not in this commit", verbose.stderr)

    def test_check_failure_and_empty_commit(self):
        self.assertIn("nothing to run", self.worker("run", "cpu", "30").stderr)
        self.script("inputs.py", "raise AssertionError('red channel 0.4')\n")
        result = self.worker("run", "cpu", "30")
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL tests/inputs.py", result.stderr)
        self.assertIn("red channel 0.4", result.stderr)

    def test_fixtures_run_one_script(self):
        self.script("metal_dense.py")
        self.script("inputs.py")
        result = self.worker("run", "cpu", "30", "--fixture", "dense")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(self.tmp.joinpath("log").read_text(), "tests/metal_dense.py %s --cpu\n" % (self.root / "build/br"))
        missing = self.worker("run", "cpu", "30", "--fixture", "spotlights")
        self.assertEqual(missing.returncode, 1)
        self.assertIn("needs tests/spotlights.py", missing.stderr)
        self.assertIn("one of this commit's fixtures: dense, inputs, metal_dense", missing.stderr)

    def test_any_committed_test_script_is_a_fixture(self):
        for name in ("principled_spot", "emission", "_Private9", "a" * 64):
            self.script(name + ".py")
            with self.subTest(name=name):
                self.tmp.joinpath("log").unlink(missing_ok=True)
                result = self.worker("run", "cpu", "30", "--fixture", name)
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(self.tmp.joinpath("log").read_text(),
                                 "tests/%s.py %s\n" % (name, self.root / "build/br"))

    def test_dense_name_wins_over_a_dense_script(self):
        self.script("dense.py", "raise SystemExit('ran tests/dense.py')\n")
        self.script("metal_dense.py")
        result = self.worker("run", "cpu", "30", "--fixture", "dense")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertIn("tests/metal_dense.py %s --cpu" % (self.root / "build/br"), self.tmp.joinpath("log").read_text())

    def test_symlinks_and_non_files_are_refused_before_building(self):
        outside = self.tmp / "outside.py"
        outside.write_text("raise SystemExit('ran a script outside the commit')\n")
        self.script("inputs.py")
        (self.root / "tests/linked.py").symlink_to(outside)
        (self.root / "tests/inside.py").symlink_to(self.root / "tests/inputs.py")
        (self.root / "tests/folder.py").mkdir()
        (self.root / "tests/metal_dense.py").symlink_to(outside)
        for name, text in (("linked", "tests/linked.py is a symlink"), ("inside", "tests/inside.py is a symlink"),
                           ("folder", "tests/folder.py is not a regular file"), ("dense", "tests/metal_dense.py is a symlink")):
            with self.subTest(name=name):
                result = self.worker("run", "cpu", "30", "--fixture", name)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("fixture %s refused: %s" % (name, text), result.stderr)
                self.assertNotIn("outside the commit", result.stderr)
        self.assertFalse((self.root / "build").exists(), "a refused fixture must not build")
        self.assertNotIn("linked", self.worker("run", "cpu", "30", "--fixture", "nope").stderr)

    def test_symlinked_tests_directory_is_refused(self):
        real = self.tmp / "elsewhere"
        real.mkdir()
        (real / "inputs.py").write_text("raise SystemExit('ran a script outside the commit')\n")
        (self.root / "tests").symlink_to(real)
        result = self.worker("run", "cpu", "30", "--fixture", "inputs")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("fixture inputs refused: tests is a symlink in this commit", result.stderr)
        self.assertFalse((self.root / "build").exists())


class NvccTests(unittest.TestCase):
    """CUDA capability resolves NVCC like tools/cuda_preflight.py, cc-rs and build.rs (#14)."""

    def setUp(self):
        sys.path.insert(0, str(ROOT))
        from tools import job_worker
        self.find = job_worker.find_nvcc
        self.triple = "x86_64-unknown-linux-gnu"
        self.which = lambda name, path=None: {"nvcc": "/p/nvcc", "/t/nvcc": "/t/nvcc",
                                              "nvcc-12": "/p/nvcc-12"}.get(name) if path == "/p" else None

    def resolve(self, **env):
        return self.find(dict(PATH="/p", **env), self.which, self.triple)

    def test_precedence_target_then_underscored_then_host_then_plain(self):
        target, under = "NVCC_x86_64-unknown-linux-gnu", "NVCC_x86_64_unknown_linux_gnu"
        layers = [(target, "/t/nvcc"), (under, "nvcc-12"), ("HOST_NVCC", "nvcc"), ("NVCC", "missing")]
        for i, (key, value) in enumerate(layers):
            with self.subTest(key=key):
                env = dict(layers[i:])
                want = self.which(value, "/p")
                self.assertEqual(self.resolve(**env), (want, None) if want else (None, "%s=%s is not an executable" % (key, value)))

    def test_empty_override_is_an_error_not_a_path_lookup(self):
        for key in ("NVCC", "HOST_NVCC", "NVCC_x86_64-unknown-linux-gnu"):
            with self.subTest(key=key):
                path, why = self.resolve(**{key: ""})
                self.assertIsNone(path)
                self.assertIn("%s is set but empty" % key, why)

    def test_bare_names_use_path_and_overrides_skip_fallback_dirs(self):
        self.assertEqual(self.resolve(NVCC="nvcc-12"), ("/p/nvcc-12", None))
        self.assertEqual(self.resolve(), ("/p/nvcc", None))
        none = lambda name, path=None: None
        path, why = self.find({"PATH": "/p", "NVCC": "nvcc"}, none, self.triple)
        self.assertEqual((path, why), (None, "NVCC=nvcc is not an executable"))
        env = {"PATH": "/p"}
        found = self.find(env, lambda name, path=None: "/opt/cuda/bin/nvcc" if path == "/opt/cuda/bin" else None,
                          self.triple)
        self.assertEqual(found, ("/opt/cuda/bin/nvcc", None))
        self.assertTrue(env["PATH"].startswith("/opt/cuda/bin" + os.pathsep), "cc-rs must find the same nvcc")


class ScriptArgumentTests(unittest.TestCase):
    """The worker's argument order must parse in the real test scripts."""

    def parsed(self, script, args):
        probe = ("import argparse, json, runpy, sys\n"
                 "def stop(self, args=None, namespace=None):\n"
                 "    print(json.dumps(vars(ORIG(self, args, namespace)))); sys.exit(0)\n"
                 "ORIG = argparse.ArgumentParser.parse_args\n"
                 "argparse.ArgumentParser.parse_args = stop\n"
                 "sys.argv = sys.argv[1:]\n"
                 "sys.path.insert(0, 'tests')\n"
                 "runpy.run_path(sys.argv[0], run_name='__main__')\n")
        result = subprocess.run([sys.executable, "-c", probe, script, *args], cwd=ROOT, capture_output=True,
                                text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_dense_fixture_arguments(self):
        sys.path.insert(0, str(ROOT))
        from tools.job_worker import DENSE
        for backend, exe in (("cpu", "build/br"), ("metal", "build/br-metal"), ("cuda", "build/br-cuda")):
            script, extra = DENSE[backend]
            with self.subTest(backend=backend):
                args = self.parsed(script, [exe, *extra])
                self.assertEqual(args["exe"], exe)
                if script.endswith("metal_dense.py"):
                    self.assertEqual(args["cpu"], backend == "cpu")
                    self.assertFalse(args["ref_only"])


if __name__ == "__main__":
    unittest.main()
