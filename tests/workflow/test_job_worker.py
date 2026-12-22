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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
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
[ "$1" = --grouped-lights ] && shift
case "$BEHAVIOR" in
  fail) echo "scene error on line 3" >&2; exit 3 ;;
  hang) sleep 60 & echo $! > "$PIDFILE"; wait ;;
  stage) [ -n "$BR_CUDA_DIAGNOSTICS" ] && printf 'cuda stage=upload\ncuda stage=render-kernel\n' >&2
         sleep 60 & echo $! > "$PIDFILE"; wait ;;
esac
printf 'PF\\n1 1\\n-1.0\\n' > "$2"
"""
# Stand-ins for tools/job_fingerprint.py and tools/job_cache.py with their interfaces. They log each
# call to $CACHE_LOG and keep executables in $BR_JOB_CACHE_DIR by key.
FINGERPRINT = """
import hashlib, json, os
def cache_key(root, backend, source_digest):
    with open(os.environ["CACHE_LOG"], "a") as log:
        log.write(json.dumps(["key", str(root), backend, source_digest]) + "\\n")
    if os.environ.get("FAKE_NO_KEY"):
        return None
    return hashlib.sha256(("%s %s" % (backend, source_digest)).encode()).hexdigest()
"""
CACHE = """
import json, os, shutil
from pathlib import Path
def materialize(key, executable, build):
    with open(os.environ["CACHE_LOG"], "a") as log:
        log.write(json.dumps(["materialize", key, str(executable)]) + "\\n")
    if key is None:
        build()
        return "bypass"
    stored = Path(os.environ["BR_JOB_CACHE_DIR"]) / key
    if stored.is_file():
        executable.parent.mkdir(exist_ok=True)
        shutil.copy2(stored, executable)
        return "hit"
    build()
    shutil.copy2(executable, stored)
    return "miss"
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
        for name in ("job_worker.py", "compute_queue.py", "contention.py", "hrid.py"):
            shutil.copy(ROOT / "tools" / name, self.root / "tools" / name)
        (self.root / "tools/job_fingerprint.py").write_text(FINGERPRINT)
        (self.root / "tools/job_cache.py").write_text(CACHE)
        cache = self.tmp / "cache"
        cache.mkdir(mode=0o700)
        queue = self.tmp / "queue"
        queue.mkdir(mode=0o700)
        self.env = dict(os.environ, BR_QUEUE_DIR=str(queue), LOG=str(self.tmp / "log"),
                        PIDFILE=str(self.tmp / "pid"), BR_CONTENTION_WINDOW="0.01", PYTHONDONTWRITEBYTECODE="1",
                        CACHE_LOG=str(self.tmp / "cache.log"), BR_JOB_CACHE_DIR=str(cache),
                        BUILD_LOG=str(self.tmp / "build.log"))
        for name in ("BR_JOB_VERBOSE", "BR_JOB_SCRATCH", "BR_JOB_SOURCE_DIGEST", "BR_JOB_CACHE"):
            self.env.pop(name, None)
        self.makefile()

    def makefile(self, build="echo $@ >> $$BUILD_LOG && cp renderer.sh $@ && chmod +x $@"):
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
        # The render-argument count is checked after the backend, so use one this machine runs:
        # a Mac worker refuses cpu first ("Metal only", below).
        native = "metal" if sys.platform == "darwin" else "cpu"
        cases = [((), "usage"), (("run",), "usage"), (("run", "vulkan", "5"), "unknown backend"),
                 (("run", "cpu", "-1"), "TIMEOUT"), (("run", "cpu", "soon"), "TIMEOUT"),
                 (("run", native, "5", "a.br"), "expected 7 render arguments"),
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
                 (("run", "cpu", "5", "--fixture", "inputs", "x"), "--fixture takes one name"),
                 (("run", "cuda", "5", "--grouped-lights"), "--grouped-lights applies to a render"),
                 (("run", "cuda", "5", "--grouped-lights", "--fixture", "inputs"), "applies to a render"),
                 (("run", "metal", "5", "--grouped-lights"), "--grouped-lights applies to a render"),
                 (("run", "cpu", "5", "--grouped-lights", "a.br", "f.pfm", "1", "1", "1", "1", "1"),
                  "only on the cuda and metal backends"),
                 # This checkout has no src/gpu.rs, like a commit from before the flag.
                 (("run", "cuda", "5", "--grouped-lights", "a.br", "f.pfm", "1", "1", "1", "1", "1"),
                  "CUDA renderer predates --grouped-lights"),
                 (("run", "metal", "5", "--grouped-lights", "a.br", "f.pfm", "1", "1", "1", "1", "1"),
                  "Metal renderer predates --grouped-lights")]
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

    def test_grouped_lights_renders_with_the_cuda_renderer(self):
        fake = self.tmp / "fakebin"
        fake.mkdir()
        for name, body in (("nvidia-smi", "echo 'GPU 0: Fake'"), ("nvcc", "exit 0")):
            (fake / name).write_text("#!/bin/sh\n%s\n" % body)
            (fake / name).chmod(0o755)
        self.grouped_sources("cuda")
        (self.tmp / "scene.br").write_text("camera 0 0 1 0 0 0 0 1 0 45\n")
        (self.tmp / "out").mkdir()
        path = "%s%s%s" % (fake, os.pathsep, self.env["PATH"])
        result = self.worker("run", "cuda", "30", "--grouped-lights", "scene.br", "out/frame.pfm",
                             "4", "3", "2", "1", "7", PATH=path)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        self.assertEqual((self.tmp / "log").read_text().split(),
                         ["--grouped-lights", str(self.tmp / "scene.br"), str(self.tmp / "out/frame.pfm"),
                          "4", "3", "2", "1", "7"])
        self.assertEqual((self.tmp / "build.log").read_text().split(), ["build/br-cuda"])
        self.assertTrue((self.tmp / "out/frame.pfm").read_bytes().startswith(b"PF"))
        self.assertEqual((self.tmp / "scene.br").read_text(), "camera 0 0 1 0 0 0 0 1 0 45\n")

    def grouped_sources(self, *backends):
        """A commit whose host calls br_render_grouped and whose given backends define it."""
        (self.root / "src").mkdir(exist_ok=True)
        (self.root / "src/gpu.rs").write_text("fn br_render_grouped(job: Job, buffers: Buffers) -> i32;\n")
        names = {"cuda": "cuda.cu", "metal": "metal.mm"}
        for backend in names:
            body = "extern \"C\" int br_render_grouped(Job, Buffers)\n" if backend in backends else "br_render\n"
            (self.root / "src" / names[backend]).write_text(body)

    def test_grouped_lights_metal_refuses_a_cuda_only_commit(self):
        # Like #26: src/gpu.rs and src/cuda.cu have br_render_grouped, src/metal.mm does not.
        self.grouped_sources("cuda")
        (self.tmp / "scene.br").write_text("camera 0 0 1 0 0 0 0 1 0 45\n")
        (self.tmp / "out").mkdir()
        result = self.worker("run", "metal", "30", "--grouped-lights", "scene.br", "out/frame.pfm",
                             "4", "3", "2", "1", "7")
        self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
        self.assertIn("Metal renderer predates --grouped-lights", result.stderr)
        self.assertFalse((self.root / "build").exists())
        self.assertFalse((self.tmp / "out/frame.pfm").exists())

    def test_grouped_lights_passes_the_backend_check_on_a_metal_commit(self):
        sys.path.insert(0, str(self.root))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("isolated_worker", self.root / "tools/job_worker.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(str(self.root))
        self.grouped_sources("metal")
        module.check_grouped("metal", self.root)
        with self.assertRaisesRegex(module.Failure, "CUDA renderer predates"):
            module.check_grouped("cuda", self.root)
        self.grouped_sources("cuda", "metal")
        module.check_grouped("cuda", self.root)
        module.check_grouped("metal", self.root)
        (self.root / "src/gpu.rs").write_text("fn br_render(job: Job, buffers: Buffers) -> i32;\n")
        with self.assertRaisesRegex(module.Failure, "Metal renderer predates"):
            module.check_grouped("metal", self.root)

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

    def test_build_diagnostic_survives_long_cargo_output(self):
        from tools.dispatch import summary
        self.makefile("cat compiler.log >&2; exit 101")
        (self.root / "compiler.log").write_text(
            "\x1b[31merror[E0308]\x1b[0m: mismatched types\n  --> src/lib.rs:42:9\n"
            + "   | source excerpt with hidden-value\n" * 400
            + "error: could not compile `rayon-core` (lib) due to 1 previous error\n"
            "Caused by:\n  process didn't exit successfully: `TOKEN=hidden-value rustc --crate-name rayon` "
            "(exit status: 1)\n")
        result = self.worker("run", "cpu", "30")
        self.assertEqual((result.returncode, result.stdout), (1, ""))
        self.assertNotIn("hidden-value", result.stderr)
        self.assertNotIn("could not compile", result.stderr)
        message = summary(RuntimeError("local job:\n" + result.stderr))
        self.assertIn("exit status 2", message)
        self.assertIn("error[E0308]: mismatched types at src/lib.rs:42:9", message)
        self.assertIn("exit status: 1", message)
        self.assertIn("recipe exit status 101", message)
        self.assertIn("make build/br", message)
        self.assertNotIn("\n", message)

    def test_nested_storage_errors_override_cargo_summary(self):
        for error in ("Disk quota exceeded (os error 122)", "No space left on device (os error 28)"):
            with self.subTest(error=error):
                self.makefile("cat compiler.log >&2; exit 101")
                (self.root / "compiler.log").write_text(
                    "error: failed to write to temporary file\nCaused by:\n  " + error +
                    " at /private/hidden-value\n" + "warning: waiting for other jobs\n" * 60 +
                    "error: could not compile `rayon-core` (lib) due to 1 previous error\n")
                result = self.worker("run", "cpu", "30")
                self.assertEqual(result.returncode, 1)
                self.assertIn(error.split(" (")[0], result.stderr)
                self.assertIn("recipe exit status 101", result.stderr)
                self.assertIn("TMPDIR", result.stderr)
                self.assertNotIn("hidden-value", result.stderr)

    def test_cuda_build_diagnostic_without_a_gpu(self):
        from tools.job_worker import build_diagnostic
        for error, hint in (('nvcc rejects NVCCFLAGS="hidden-value"', "unset NVCCFLAGS"),
                            ("nvcc rejected host compiler hidden-value", "set CXX")):
            message = build_diagnostic("cargo::error=CUDA build failed: " + error +
                                       "\nerror: failed to run custom build command for `br`")
            self.assertIn(hint, message)
            self.assertNotIn("hidden-value", message)
        error = "src/cuda.cu(17): error: identifier is undefined"
        self.assertEqual(build_diagnostic(error + "\nerror: could not compile `br`"), error)

    def test_build_diagnostic_signal_and_secret_filtering(self):
        from tools.job_worker import build_diagnostic
        message = build_diagnostic("error: could not compile `rayon` (lib)\nCaused by:\n"
                                   "  process didn't exit successfully: `rustc --cfg hidden-value` "
                                   "(signal: 9, SIGKILL: kill)\n")
        cause = "Permission denied (os error 13)"
        self.assertEqual(build_diagnostic("error: could not compile `rayon`\nCaused by:\n  " + cause), cause)
        self.assertIn("rayon", message)
        self.assertIn("SIGKILL", message)
        self.assertNotIn("hidden-value", message)
        for line in ("error: TOKEN=hidden-value", "error: https://user:hidden-value@example.org",
                     "error: Authorization: Bearer hidden-value", "hidden-value"):
            self.assertNotIn("hidden-value", build_diagnostic(line))
        self.makefile('echo "error: $$TEST_SECRET"; exit 1')
        result = self.worker("run", "cpu", "30", TEST_SECRET="hidden-value")
        self.assertIn("sensitive build diagnostic omitted", result.stderr)
        self.assertNotIn("hidden-value", result.stderr)

    def test_agent_probe_separates_waiting_from_running(self):
        release = self.hold("cpu")
        with subprocess.Popen([sys.executable, str(self.root / "tools/job_worker.py"), "run", "cpu", "30"],
                              cwd=self.tmp, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as job:
            try:
                deadline = time.monotonic() + 10
                while True:
                    report = json.loads(self.worker("probe").stdout)
                    if report["queue"]["cpu"] == 2:
                        self.assertEqual(report["waiting"]["cpu"], 1)
                        break
                    self.assertLess(time.monotonic(), deadline, report)
                    time.sleep(.05)
            finally:
                release()
                job.communicate(timeout=15)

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

    def cuda_path(self):
        fake = self.tmp / "fakebin"
        fake.mkdir(exist_ok=True)
        for name, body in (("nvidia-smi", "echo 'GPU 0: Fake'"), ("nvcc", "exit 0")):
            (fake / name).write_text("#!/bin/sh\n%s\n" % body)
            (fake / name).chmod(0o755)
        return "%s%s%s" % (fake, os.pathsep, self.env["PATH"])

    def test_a_stopped_cuda_render_names_its_last_device_stage(self):
        """A CUDA render runs with BR_CUDA_DIAGNOSTICS, and a deadline, a signal or a queue cancellation that stops
        it keeps the last cuda stage= it printed in the message (#66)."""
        (self.tmp / "out").mkdir()
        (self.tmp / "scene.br").write_text("camera 0 0 1 0 0 0 0 1 0 45\n")
        args = ["scene.br", "out/frame.pfm", "4", "3", "2", "1", "7"]
        path = self.cuda_path()
        result = self.worker("run", "cuda", "3", *args, PATH=path, BEHAVIOR="stage")
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("timed out after 3 s while render", result.stderr)
        self.assertIn("(last device stage render-kernel)", result.stderr)
        self.assertTrue(gone(int((self.tmp / "pid").read_text())), "renderer child survived the timeout")
        self.assertFalse((self.tmp / "out/frame.pfm").exists())
        pidfile = self.tmp / "pid"
        for how in ("signal", "cancel"):
            with self.subTest(how=how):
                pidfile.unlink()
                proc = subprocess.Popen([sys.executable, str(self.root / "tools/job_worker.py"), "run", "cuda", "60",
                                         *args], cwd=self.tmp, env=dict(self.env, PATH=path, BEHAVIOR="stage"),
                                        stderr=subprocess.PIPE, text=True)
                end = time.monotonic() + 20
                while not (pidfile.exists() and pidfile.read_text().strip()):
                    self.assertLess(time.monotonic(), end)
                    time.sleep(.05)
                if how == "signal":
                    proc.send_signal(signal.SIGTERM)
                else:
                    # What ./br queue and ./br queue cancel ID run.
                    queue = [sys.executable, "-c", "import sys; from tools.compute_queue import queue_command; "
                             "queue_command(sys.argv[1:])"]
                    listing = subprocess.run(queue, cwd=self.root, env=self.env, capture_output=True, text=True,
                                             timeout=20).stdout
                    ticket = next(l.split()[0] for l in listing.splitlines()[1:]
                                  if l.split()[1:2] == ["gpu"] and l.split()[-1] == "running")
                    subprocess.run([*queue, "cancel", ticket], cwd=self.root, env=self.env, capture_output=True,
                                   text=True, timeout=20, check=True)
                _, err = proc.communicate(timeout=20)
                self.assertEqual(proc.returncode, 128 + signal.SIGTERM if how == "signal" else 130, err)
                self.assertIn("stopped by SIGTERM" if how == "signal" else "cancelled with br queue cancel", err)
                self.assertIn("(last device stage render-kernel)", err)
                self.assertTrue(gone(int(pidfile.read_text())))
        # A CPU render runs without device diagnostics, so it names no stage.
        pidfile.unlink()
        result = self.worker("run", "cpu", "3", *args, BEHAVIOR="stage")
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertNotIn("device stage", result.stderr)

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


@unittest.skipUnless(LINUX, "the fake checkout builds on the Linux CPU backend")
class CacheTests(Checkout):
    """A verified scratch job reuses a cached executable; nothing else touches the cache."""

    DIGEST = "ab" * 32

    def job(self, *args, digest=DIGEST, scratch="1", **env):
        if scratch:
            env["BR_JOB_SCRATCH"] = scratch
        if digest:
            env["BR_JOB_SOURCE_DIGEST"] = digest
        self.script("inputs.py", "import os, sys\nopen(os.environ['LOG'], 'a').write("
                    "'%s %s\\n' % (os.environ.get('BR_JOB_SOURCE_DIGEST'), os.environ.get('BR_JOB_SCRATCH')))\n")
        return self.worker("run", "cpu", "30", *args, cwd=self.root, **env)

    def builds(self):
        path = self.tmp / "build.log"
        return path.read_text().split() if path.exists() else []

    def calls(self):
        path = self.tmp / "cache.log"
        return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []

    def fresh(self):
        shutil.rmtree(self.root / "build", ignore_errors=True)

    def test_hit_skips_the_build_and_still_runs_the_job(self):
        first = self.job(BR_JOB_VERBOSE="1")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertRegex(first.stderr, r"cache miss build/br \([0-9a-f]{12}\)")
        self.assertEqual(self.builds(), ["build/br"])
        self.fresh()
        second = self.job(BR_JOB_VERBOSE="1")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("cache hit build/br", second.stderr)
        self.assertNotIn("ok   build", second.stderr)
        self.assertEqual(self.builds(), ["build/br"], "a cache hit must not build")
        self.assertTrue(os.access(self.root / "build/br", os.X_OK))
        # The checks ran both times, and neither they nor the build saw the job's variables.
        self.assertEqual((self.tmp / "log").read_text(), "None None\n" * 2)
        quiet = self.job()
        self.assertEqual((quiet.returncode, quiet.stderr), (0, ""))

    def test_key_follows_the_source_digest_and_backend(self):
        self.assertEqual(self.job().returncode, 0)
        self.fresh()
        other = "cd" * 32
        self.assertEqual(self.job(digest=other).returncode, 0)
        self.assertEqual(self.builds(), ["build/br", "build/br"], "a new source digest must rebuild")
        keys = [c for c in self.calls() if c[0] == "key"]
        self.assertEqual([(Path(c[1]), c[2], c[3]) for c in keys],
                         [(self.root.resolve(), "cpu", self.DIGEST), (self.root.resolve(), "cpu", other)])
        materialized = [c for c in self.calls() if c[0] == "materialize"]
        self.assertNotEqual(materialized[0][1], materialized[1][1])
        self.assertEqual(materialized[0][2], str(self.root.resolve() / "build/br"))

    def test_unverified_or_opted_out_jobs_never_touch_the_cache(self):
        cases = [dict(scratch=None), dict(scratch="0"), dict(digest=None), dict(digest="AB" * 32),
                 dict(digest="ab" * 31), dict(BR_JOB_CACHE="0")]
        for case in cases:
            with self.subTest(**case):
                self.fresh()
                result = self.job(**case)
                self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.builds()), len(cases))
        self.assertEqual(self.calls(), [])
        self.assertEqual(list((self.tmp / "cache").iterdir()), [])

    def test_no_key_builds_without_the_cache(self):
        for _ in range(2):
            self.fresh()
            result = self.job(FAKE_NO_KEY="1", BR_JOB_VERBOSE="1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("cache bypass build/br\n", result.stderr)
        self.assertEqual(self.builds(), ["build/br", "build/br"])
        self.assertEqual([c[0] for c in self.calls()], ["key", "key"])

    def test_missing_modules_build_as_before(self):
        for name in ("job_cache.py", "job_fingerprint.py"):
            (self.root / "tools" / name).unlink()
        result = self.job()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.builds(), ["build/br"])

    def test_build_directory_must_be_real(self):
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        (self.root / "build").symlink_to(elsewhere)
        result = self.job()
        self.assertEqual(result.returncode, 1)
        self.assertIn("build in this commit is not a real directory", result.stderr)
        self.assertEqual((self.builds(), list(elsewhere.iterdir())), ([], []))
        (self.root / "build").unlink()
        (self.root / "build").write_text("")
        self.assertIn("not a real directory", self.job().stderr)
        (self.root / "build").unlink()
        self.assertEqual(self.job().returncode, 0)

    def test_reports_the_cache_result_only_to_the_transports_file(self):
        report = self.tmp / "report"

        def result(**env):
            report.unlink(missing_ok=True)
            self.fresh()
            done = self.job(BR_JOB_CACHE_REPORT=str(report), **env)
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            return report.read_text() if report.exists() else None

        self.assertEqual(result(), "miss\n")
        self.assertEqual(result(), "hit\n")
        self.assertEqual(result(FAKE_NO_KEY="1"), "bypass\n")
        self.assertEqual(result(BR_JOB_CACHE="0"), "bypass\n")
        self.assertEqual(result(digest=None), "bypass\n")
        self.assertIsNone(result(scratch=None), "only verified scratch jobs report")
        # Never through a symlink, over an existing file or to a relative path; the job still passes.
        target = self.tmp / "target"
        target.write_text("keep")
        report.symlink_to(target)
        self.fresh()
        self.assertEqual(self.job(BR_JOB_CACHE_REPORT=str(report)).returncode, 0)
        self.assertEqual(target.read_text(), "keep")
        report.unlink()
        self.fresh()
        self.assertEqual(self.job(BR_JOB_CACHE_REPORT="report").returncode, 0)
        self.assertFalse((self.root / "report").exists())
        # The checks never see the report path.
        self.script("inputs.py", "import os\nassert 'BR_JOB_CACHE_REPORT' not in os.environ\n")
        self.fresh()
        self.assertEqual(self.worker("run", "cpu", "30", cwd=self.root, BR_JOB_SCRATCH="1",
                                     BR_JOB_SOURCE_DIGEST=self.DIGEST,
                                     BR_JOB_CACHE_REPORT=str(self.tmp / "r2")).returncode, 0)

    def test_finished_build_survives_a_dropped_controller(self):
        """A controller that drops mid-job (the transport sends SIGTERM to the job's group) keeps every
        build that finished: the next job of the commit is a hit and builds nothing."""
        shutil.copy(ROOT / "tools/job_cache.py", self.root / "tools/job_cache.py")
        (self.tmp / "out").mkdir()
        (self.tmp / "scene.br").write_text("")
        env = dict(self.env, BEHAVIOR="hang", BR_JOB_SCRATCH="1", BR_JOB_SOURCE_DIGEST=self.DIGEST,
                   BR_JOB_VERBOSE="1")
        proc = subprocess.Popen([sys.executable, str(self.root / "tools/job_worker.py"), "run", "cpu", "60",
                                 str(self.tmp / "scene.br"), str(self.tmp / "out/f.pfm"), "1", "1", "1", "1", "1"],
                                cwd=self.root, env=env, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        pidfile = self.tmp / "pid"
        end = time.monotonic() + 20
        while not (pidfile.exists() and pidfile.read_text().strip()):
            self.assertLess(time.monotonic(), end, "the render never started")
            time.sleep(.05)
        os.killpg(proc.pid, signal.SIGTERM)
        _, err = proc.communicate(timeout=20)
        self.assertNotEqual(proc.returncode, 0, err)
        self.assertIn("cache miss build/br", err)
        self.assertEqual(self.builds(), ["build/br"])
        self.fresh()
        again = self.job(BR_JOB_VERBOSE="1")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("cache hit build/br", again.stderr)
        self.assertEqual(self.builds(), ["build/br"], "the dropped job's build must be reused")

    def test_failed_build_is_not_cached(self):
        self.makefile("echo $@ >> $$BUILD_LOG && echo 'error[E0308]' && false")
        result = self.job()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FAIL build build/br", result.stderr)
        self.assertEqual(list((self.tmp / "cache").iterdir()), [])
        self.makefile()
        self.assertEqual(self.job().returncode, 0)
        self.assertEqual(self.builds(), ["build/br", "build/br"])


class NvccTests(unittest.TestCase):
    """CUDA capability resolves NVCC like tools/cuda_preflight.py, cc-rs and build.rs (#14)."""

    def setUp(self):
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
