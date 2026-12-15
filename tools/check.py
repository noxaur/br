"""Run the fast CPU-only regression checks. Prints nothing when everything passes.

  python3 tools/check.py [--strict] [--list] [NAME ...]

Builds build/br, then runs formatting, lint, CLI and parser, unit and exporter checks in parallel. No GPU,
CUDA toolkit or Metal SDK is needed. Checks whose prerequisites are missing (NumPy, Blender) are skipped
with one line each saying how to enable them; --strict turns those skips into failures. A failing check
prints its command, the end of its output and a suggested fix, and the exit status is 1.
Set BLENDER to choose the Blender executable and BR_CHECK_JOBS to limit parallelism.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TAIL = 40
TIMEOUT = 900


def blender():
    return shutil.which(os.environ.get("BLENDER", "blender"))


def numpy():
    return importlib.util.find_spec("numpy") is not None


NEEDS = {
    "numpy": (numpy, "NumPy is not installed; run python3 -m pip install numpy"),
    "blender": (blender, "Blender is not on PATH; install Blender 5.3 or set BLENDER"),
}

# name, command, prerequisites, fix
CHECKS = [
    ("format", ["make", "-s", "--no-print-directory", "fmt", "RUSTFMT_FLAGS=--check"], [], "run make fmt"),
    ("clippy", ["cargo", "clippy", "--release", "--locked", "--quiet", "--target-dir", "target", "--", "-D", "warnings"],
     [], "fix the lints above; cargo clippy --fix --release --target-dir target applies the mechanical ones"),
    ("inputs", [PY, "tests/inputs.py", "build/br"], [],
     "the CPU renderer or tools/obj.py changed scene parsing, CLI validation or shading; see the assertion"),
    ("cpu-boundaries", [PY, "tests/cpu_boundaries.py", "build/br"], [],
     "the CPU renderer's thread count, size limits or seed range changed behavior; see the assertion"),
    ("unit", [PY, "-m", "unittest", "discover", "-q", "-s", "tests", "-p", "test_*.py"], [],
     "rerun with python3 -m unittest discover -v -s tests -p 'test_*.py' and BR_QUEUE_DIR set to a private directory"),
    ("regression-tools", [PY, "-m", "unittest", "discover", "-q", "-s", "tests/regression/tests"], ["numpy"],
     "rerun with python3 -m unittest discover -v -s tests/regression/tests"),
    ("silhouette", [PY, "-m", "unittest", "discover", "-q", "-s", "tests/silhouette/tests"], ["numpy"],
     "rerun with python3 -m unittest discover -v -s tests/silhouette/tests"),
    ("bump-exports", [PY, "tests/bump_exports.py"], ["blender"],
     "tools/export_blender.py changed Bump export; rerun python3 tests/bump_exports.py"),
    ("volume-exports", [PY, "tests/volume_exports.py"], ["blender"],
     "tools/export_blender.py changed volume-only material export; rerun python3 tests/volume_exports.py"),
]
BUILD = ("build", ["make", "-s", "--no-print-directory", "build/br"], [],
         "fix the compile error above, then rerun make test")


def run(check, env):
    name, cmd, _, fix = check
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace", timeout=TIMEOUT)
        ok, out = proc.returncode == 0, proc.stdout
        status = "exit status %d" % proc.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else e.stdout or ""
        ok = False
        status = "timed out after %d s" % TIMEOUT
    except OSError as e:
        ok, out, status = False, "", str(e)
    if ok:
        return None
    lines = out.rstrip().splitlines()
    shown = (["  ... %d earlier lines" % (len(lines) - TAIL)] if len(lines) > TAIL else []) + lines[-TAIL:]
    return "\n".join(["FAIL %s (%s, %.1f s)" % (name, status, time.monotonic() - start),
                      "  $ " + " ".join(map(str, cmd)), *("  " + line for line in shown), "  fix: " + fix])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strict", action="store_true", help="fail instead of skipping checks with missing prerequisites")
    ap.add_argument("--list", action="store_true", help="list checks and exit")
    ap.add_argument("names", nargs="*", help="run only these checks (the build always runs)")
    a = ap.parse_args()
    if a.list:
        for name, cmd, needs, _ in CHECKS:
            print("%-17s %s%s" % (name, " ".join(map(str, cmd)), "  [needs %s]" % ", ".join(needs) if needs else ""))
        return 0
    unknown = set(a.names) - {c[0] for c in CHECKS}
    if unknown:
        ap.error("unknown check %s; see --list" % ", ".join(sorted(unknown)))

    with tempfile.TemporaryDirectory(prefix="br-check-") as queue:
        os.chmod(queue, 0o700)
        # Tests use a private queue so they never wait on, or block, renders in other checkouts.
        env = dict(os.environ, BR_QUEUE_DIR=queue, PYTHONDONTWRITEBYTECODE="1")
        failure = run(BUILD, env)
        if failure:
            print(failure, file=sys.stderr)
            return 1
        todo, problems = [], []
        for check in CHECKS:
            if a.names and check[0] not in a.names:
                continue
            missing = [NEEDS[n][1] for n in check[2] if not NEEDS[n][0]()]
            if missing:
                line = "%s %s: %s" % ("FAIL" if a.strict else "skip", check[0], "; ".join(missing))
                if a.strict:
                    problems.append(line)
                else:
                    print(line, file=sys.stderr)
            else:
                todo.append(check)
        jobs = int(os.environ.get("BR_CHECK_JOBS", 0)) or min(len(todo), os.cpu_count() or 1) or 1
        with ThreadPoolExecutor(jobs) as pool:
            problems += [r for r in pool.map(lambda c: run(c, env), todo) if r]
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
