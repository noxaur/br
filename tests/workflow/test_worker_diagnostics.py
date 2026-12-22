"""Build failures reported by the public worker CLI (tools/job_worker.py run) name the compiler's own error.

Each case runs the worker in a throwaway checkout whose make prints recorded-shape Cargo output and fails,
then reads only the worker's exit status and stderr.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
# The worker runs Metal only on a Mac; elsewhere it runs CPU. Build diagnostics do not depend on the backend.
BACKEND = "metal" if sys.platform == "darwin" else "cpu"
NVCC_ERROR = 'src/cuda_trace.cuh(1050): error: no suitable constructor exists to convert from "int" to "P3"'


def cargo_cuda_failure(job, nvcc_lines):
    """Cargo output for a build.rs nvcc failure, in the order cargo prints it."""
    return "\n".join([
        "   Compiling br v0.1.0 (%s)" % job,
        "error: br@0.1.0: CUDA build failed: nvcc failed on src/cuda.cu although the toolkit and host "
        "compiler work; its errors are above. `make cuda-preflight` checks the whole toolchain; `make build/br` "
        "builds the CPU renderer without CUDA",
        "error: failed to run custom build command for `br v0.1.0 (%s)`" % job,
        "",
        "Caused by:",
        "  process didn't exit successfully: `TOKEN=hidden-value %s/target/cuda/release/build/br-1/build-script-build`"
        " (exit status: 1)" % job,
        "  --- stdout",
        "  cargo:rerun-if-changed=src/cuda.cu",
        "  --- stderr",
        "  nvcc warning : Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be "
        "removed in a future release (Use -Wno-deprecated-gpu-targets to suppress warning).",
        *("  " + line for line in nvcc_lines),
        "              if (mapped) direct = direct * bumpShadowingOnce(ns, n, wl);",
        "                                                              ^",
        "",
        '  1 error detected in the compilation of "%s/src/cuda.cu".' % job,
        "make: *** [Makefile:9: build/br-cuda] Error 101",
        "",
    ])


class WorkerBuildDiagnostics(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.root = self.tmp / "checkout"
        (self.root / "tools").mkdir(parents=True)
        for name in ("job_worker.py", "compute_queue.py", "contention.py", "hrid.py"):
            shutil.copy(ROOT / "tools" / name, self.root / "tools" / name)
        queue = self.tmp / "queue"
        queue.mkdir(mode=0o700)
        self.env = dict(os.environ, BR_QUEUE_DIR=str(queue), BR_CONTENTION_WINDOW="0.01",
                        PYTHONDONTWRITEBYTECODE="1")
        for name in ("BR_JOB_VERBOSE", "BR_JOB_SCRATCH", "BR_JOB_SOURCE_DIGEST", "BR_JOB_CACHE"):
            self.env.pop(name, None)

    def build_fails_with(self, log, **env):
        (self.root / "compiler.log").write_text(log)
        (self.root / "Makefile").write_text("build/br build/br-cuda build/br-metal:\n\tcat compiler.log >&2; exit 101\n")
        result = subprocess.run([sys.executable, str(self.root / "tools/job_worker.py"), "run", BACKEND, "30"],
                                cwd=self.tmp, env=dict(self.env, **env), capture_output=True, text=True, timeout=60)
        self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr)
        self.assertIn("FAIL build build/br", result.stderr)
        self.assertIn("recipe exit status 101", result.stderr)
        return result.stderr

    def test_nvcc_error_beats_the_build_script_wrapper(self):
        for job in (str(self.root), "/home/hidden-user/br-job"):
            with self.subTest(job=job):
                err = self.build_fails_with(cargo_cuda_failure(job, ["%s/%s" % (job, NVCC_ERROR)]))
                self.assertIn(NVCC_ERROR, err)
                self.assertNotIn("its errors are above", err)
                self.assertNotIn("if (mapped)", err)  # never the source excerpt
                self.assertNotIn("hidden-", err)  # neither the job path nor the command's environment

    def test_relative_and_forwarded_nvcc_errors(self):
        for line in (NVCC_ERROR, "cargo:warning=" + NVCC_ERROR, "warning: br@0.1.0: " + NVCC_ERROR):
            with self.subTest(line=line):
                self.assertIn(NVCC_ERROR, self.build_fails_with(cargo_cuda_failure("/tmp/job", [line])))

    def test_nvcc_fatal_and_host_compiler_errors(self):
        for line, shown in (("nvcc fatal   : Unsupported gpu architecture 'compute_10'",
                             "nvcc fatal   : Unsupported gpu architecture 'compute_10'"),
                            ("/opt/hidden-user/job/src/cuda_host.cpp:12:3: error: 'x' was not declared in this scope",
                             "src/cuda_host.cpp:12:3: error: 'x' was not declared in this scope")):
            with self.subTest(line=line):
                err = self.build_fails_with(cargo_cuda_failure("/tmp/job", [line]))
                self.assertIn(shown, err)
                self.assertNotIn("hidden-", err)

    def test_secrets_in_the_nvcc_error_are_still_omitted(self):
        err = self.build_fails_with(cargo_cuda_failure("/tmp/job", ["src/cuda.cu(3): error: hidden-value is undefined"]),
                                    TEST_SECRET="hidden-value")
        self.assertIn("sensitive build diagnostic omitted", err)
        self.assertNotIn("hidden-value", err)


if __name__ == "__main__":
    unittest.main()
