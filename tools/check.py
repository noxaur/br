"""Run the regression checks behind make test, make check and make check-cuda. Silent on success.

  python3 tools/check.py [--full | --cuda] [--strict] [--verbose] [--list] [NAME ...]

Default (make test): build build/br, then run formatting, lint, CLI and parser, unit and exporter checks in
parallel. No GPU, CUDA toolkit or Metal SDK is needed. Checks whose prerequisites are missing (NumPy, Blender)
are skipped; the skips are listed only with --verbose or when another check fails. --strict fails instead.
--full (make check): strict, and also regenerates the Cycles references and runs tests/verify.py.
--cuda (make check-cuda): runs tools/cuda_preflight.py first and stops there if it fails, then does
everything in --full plus building build/br-cuda and running inputs, verify, cuda_dense and cuda_fp64
on it.
Stages run in order and stop at the first failure: preflight, prerequisites, builds, references, checks.
A failing step prints its command, the end of its output and a fix, and the exit status is 1. A failing
preflight prints only its own FAIL lines, unless it crashed or timed out.
Set BLENDER to choose the Blender executable and BR_CHECK_JOBS to a positive integer to limit parallelism.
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
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TAIL = 40
MAKE = ["make", "-s", "--no-print-directory"]


class Check(NamedTuple):
    name: str
    cmd: list
    needs: list
    fix: str
    timeout: int = 900
    forward: bool = False  # on an ordinary failure, print only the step's own FAIL lines


def blender():
    return shutil.which(os.environ.get("BLENDER", "blender"))


def numpy():
    return importlib.util.find_spec("numpy") is not None


NEEDS = {
    "numpy": (numpy, "NumPy is not installed; run python3 -m pip install numpy"),
    "blender": (blender, "Blender is not on PATH; install Blender 5.3 or set BLENDER to its path"),
}

PREFLIGHT = Check("cuda-preflight", [PY, "tools/cuda_preflight.py"], [],
                  "fix each FAIL line above (python3 tools/cuda_preflight.py --verbose shows every check), "
                  "then rerun make check-cuda. make test and make check need no CUDA", 300, forward=True)
BUILD = Check("build", MAKE + ["build/br"], [], "fix the compile error above, then rerun", 1800)
BUILD_CUDA = Check("build-cuda", MAKE + ["build/br-cuda"], [],
                   "fix the CUDA build error above; python3 tools/cuda_preflight.py --verbose shows the toolchain "
                   "Cargo uses", 1800)
REFERENCES = Check("references", MAKE + ["references"], ["blender"],
                   "make references failed inside Blender; see the error above. It needs Blender 5.3 with Cycles",
                   3600)

CHECKS = [
    Check("format", MAKE + ["fmt", "RUSTFMT_FLAGS=--check"], [], "run make fmt"),
    Check("clippy", ["cargo", "clippy", "--release", "--locked", "--quiet", "--target-dir", "target", "--",
                     "-D", "warnings"], [],
          "fix the lints above; cargo clippy --fix --release --target-dir target applies the mechanical ones"),
    Check("inputs", [PY, "tests/inputs.py", "build/br"], [],
          "the CPU renderer or tools/obj.py changed scene parsing, CLI validation or shading; see the assertion"),
    Check("properties", [PY, "tests/properties.py", "build/br"], [],
          "use the printed replay command to reproduce the failing public renderer property"),
    Check("scene-parity", [PY, "tests/scene_parity.py", "build/br"], [],
          "check translated rays and portal tint against the frozen Cycles controls"),
    Check("sky-parity", [PY, "tests/sky_parity.py", "build/br"], [],
          "check filtered image emission and diffuse depth against Cycles"),
    Check("portal-paths", [PY, "tests/portal_paths.py", "build/br"], [],
          "check portal visibility, segment extinction and input handling"),
    Check("glass-parity", [PY, "tests/glass_parity.py", "build/br"], [],
          "compare transmitted patterns and reflected highlights with the Cycles slabs and spheres"),
    Check("glass-paths", [PY, "tests/glass_paths.py", "build/br"], [],
          "check dielectric reflection, refraction and tint at the critical and grazing angles"),
    Check("glass-points", [PY, "tests/glass_points.py", "build/br"], [],
          "compare finite point lights after reflection and transmission with Cycles"),
    Check("hit-clamp", [PY, "tests/hit_clamp.py", "build/br"], [],
          "compare individual ray hits, tint and depth boundaries with the frozen Cycles controls"),
    Check("clamp-paths", [PY, "tests/clamp_paths.py", "build/br"], [],
          "check held-out Fresnel, world and transmission controls against Cycles"),
    Check("clamp-selection", [PY, "tests/clamp_selection.py", "build/br"], [],
          "compare sampled point-light clamping and its record grammar with the frozen Cycles cases; "
          "--all adds the three-light tree diagnostics and --case GLOB selects a subset"),
    Check("diffuse-panel", [PY, "tests/diffuse_panel.py", "build/br"], [],
          "compare diffuse floors under a rectangle light with the frozen Cycles references; replay with "
          "python3 tests/diffuse_panel.py build/br --seed 1520157727 --report OUT.json"),
    Check("clamp-export", [PY, "tests/glass_paths/clamp.py", "build/br"], ["blender"],
          "compare default and opt-in sample clamping with Cycles"),
    Check("cpu-boundaries", [PY, "tests/cpu_boundaries.py", "build/br"], [],
          "the CPU renderer's thread count, size limits or seed range changed behavior; see the assertion"),
    Check("split-sequence", [PY, "tests/split_sequence.py", "build/br"], [],
          "merged --sample-range chunks no longer reproduce the unsplit CPU frame; run the printed replay "
          "commands"),
    Check("unit", [PY, "-m", "unittest", "discover", "-q", "-s", "tests", "-p", "test_*.py"], [],
          "rerun with python3 -m unittest discover -v -s tests -p 'test_*.py' and BR_QUEUE_DIR set to a "
          "private directory"),
    Check("regression-tools", [PY, "-m", "unittest", "discover", "-q", "-s", "tests/regression/tests"], ["numpy"],
          "rerun with python3 -m unittest discover -v -s tests/regression/tests"),
    Check("silhouette", [PY, "-m", "unittest", "discover", "-q", "-s", "tests/silhouette/tests"], ["numpy"],
          "rerun with python3 -m unittest discover -v -s tests/silhouette/tests"),
    Check("bump-exports", [PY, "tests/bump_exports.py"], ["blender"],
          "tools/export_blender.py changed Bump export; rerun python3 tests/bump_exports.py"),
    Check("volume-exports", [PY, "tests/volume_exports.py"], ["blender"],
          "tools/export_blender.py changed volume-only material export; rerun python3 tests/volume_exports.py"),
]
FULL_CHECKS = [
    Check("verify", [PY, "tests/verify.py", "build/br"], [],
          "the CPU renderer no longer matches the analytic or Cycles expectations; see the assertion", 1800),
]
CUDA_CHECKS = [
    Check("inputs-cuda", [PY, "tests/inputs.py", "build/br-cuda"], [],
          "the CUDA backend changed scene parsing, CLI validation or shading; see the assertion"),
    Check("verify-cuda", [PY, "tests/verify.py", "build/br-cuda"], [],
          "the CUDA backend no longer matches the analytic or Cycles expectations; see the assertion", 1800),
    Check("cuda-dense", [PY, "tests/cuda_dense.py", "build/br-cuda"], [],
          "CUDA BVH and linear traversal disagree; rerun python3 tests/cuda_dense.py build/br-cuda", 1800),
    Check("cuda-fp64", [PY, "tests/cuda_fp64.py", "build/br-cuda"], [],
          "CUDA --fp64-accum frames are wrong; run the printed replay commands", 1800),
]


def plan(mode):
    """Return (preflight, serial builds, parallel checks) for "test", "full" or "cuda"."""
    if mode == "test":
        return [], [BUILD], CHECKS
    builds = [BUILD] + ([BUILD_CUDA] if mode == "cuda" else []) + [REFERENCES]
    return ([PREFLIGHT] if mode == "cuda" else []), builds, CHECKS + FULL_CHECKS + (CUDA_CHECKS if mode == "cuda" else [])


def run(check, env):
    """Run one check quietly. Return None on success, else a report with the output tail and fix."""
    start = time.monotonic()
    try:
        proc = subprocess.run(check.cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace", timeout=check.timeout)
        ok, out = proc.returncode == 0, proc.stdout
        status = "exit status %d" % proc.returncode
        if check.forward and proc.returncode == 1 and "Traceback" not in out:
            # The step already printed one actionable line per problem; wrapping them adds only noise.
            fails = [line for line in out.splitlines() if line.startswith("FAIL ")]
            if fails:
                return "\n".join(fails)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else e.stdout or ""
        ok = False
        status = "timed out after %d s" % check.timeout
    except OSError as e:
        ok, out, status = False, "", str(e)
    if ok:
        return None
    lines = out.rstrip().splitlines()
    shown = (["  ... %d earlier lines" % (len(lines) - TAIL)] if len(lines) > TAIL else []) + lines[-TAIL:]
    return "\n".join(["FAIL %s (%s, %.1f s)" % (check.name, status, time.monotonic() - start),
                      "  $ " + " ".join(map(str, check.cmd)), *("  " + line for line in shown), "  fix: " + check.fix])


def jobs_from_env(env):
    """Return the BR_CHECK_JOBS limit (0 = automatic) or raise ValueError with a readable reason."""
    raw = env.get("BR_CHECK_JOBS", "").strip()
    if not raw:
        return 0
    try:
        jobs = int(raw)
    except ValueError:
        jobs = 0
    if jobs < 1:
        raise ValueError("BR_CHECK_JOBS must be a positive integer, not %r; unset it or use, for example, "
                         "BR_CHECK_JOBS=4" % raw)
    return jobs


def execute(mode, names=(), strict=False, verbose=False, env=None, runner=run, out=sys.stderr):
    """Run the plan for mode. Return the exit status. runner(check, env) is injectable for tests."""
    env = dict(os.environ if env is None else env)
    say = lambda line: print(line, file=out, flush=True)
    try:
        jobs = jobs_from_env(env)
    except ValueError as e:
        say("FAIL setup: %s" % e)
        return 2
    strict = strict or mode != "test"
    preflight, builds, checks = plan(mode)
    if names:
        checks = [c for c in checks if c.name in names]

    with tempfile.TemporaryDirectory(prefix="br-check-") as queue:
        os.chmod(queue, 0o700)
        # Tests use a private queue so they never wait on, or block, renders in other checkouts.
        env.update(BR_QUEUE_DIR=queue, PYTHONDONTWRITEBYTECODE="1")

        # Cheap gates first, so a missing CUDA toolkit or Blender fails before minutes of building.
        for check in preflight:
            failure = runner(check, env)
            if failure:
                say(failure)
                return 1
            if verbose:
                say("ok   %s" % check.name)
        todo, missing = [], {}
        for check in builds + checks:
            lacks = [NEEDS[n][1] for n in check.needs if not NEEDS[n][0]()]
            if lacks:
                # One line per distinct reason, naming every check it affects.
                missing.setdefault("; ".join(lacks), []).append(check.name)
            else:
                todo.append(check)
        lines = ["%s %s: %s" % ("FAIL" if strict else "skip", ", ".join(names), reason)
                 for reason, names in missing.items()]
        problems, skips = (lines, []) if strict else ([], lines)
        if problems:
            for line in problems:
                say(line)
            say("  fix: install the prerequisites above, or run make test, which skips these checks")
            return 1

        for check in [c for c in todo if c in builds]:
            failure = runner(check, env)
            if failure:
                say(failure)
                return 1
            if verbose:
                say("ok   %s" % check.name)
        todo = [c for c in todo if c not in builds]
        if todo:
            with ThreadPoolExecutor(jobs or min(len(todo), os.cpu_count() or 1)) as pool:
                results = list(pool.map(lambda c: runner(c, env), todo))
            problems = [r for r in results if r]
            if verbose:
                for check, result in zip(todo, results):
                    if not result:
                        say("ok   %s" % check.name)
    if problems or verbose:
        for line in skips:
            say(line)
    for problem in problems:
        say(problem)
    return 1 if problems else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_const", const="full", dest="mode",
                       help="make check: also regenerate references and run tests/verify.py; implies --strict")
    group.add_argument("--cuda", action="store_const", const="cuda", dest="mode",
                       help="make check-cuda: CUDA preflight first, then --full plus the CUDA backend")
    ap.add_argument("--strict", action="store_true", help="fail instead of skipping checks with missing prerequisites")
    ap.add_argument("-v", "--verbose", action="store_true", help="also print passing and skipped steps")
    ap.add_argument("--list", action="store_true", help="list the steps for the chosen mode and exit")
    ap.add_argument("names", nargs="*", help="run only these checks (preflight, builds and references always run)")
    a = ap.parse_args(argv)
    mode = a.mode or "test"
    preflight, builds, checks = plan(mode)
    if a.list:
        for c in preflight + builds + checks:
            print("%-17s %s%s" % (c.name, " ".join(map(str, c.cmd)), "  [needs %s]" % ", ".join(c.needs) if c.needs else ""))
        return 0
    unknown = set(a.names) - {c.name for c in checks}
    if unknown:
        ap.error("unknown check %s for this mode; see --list" % ", ".join(sorted(unknown)))
    try:
        return execute(mode, a.names, a.strict, a.verbose)
    except KeyboardInterrupt:
        print("check interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
