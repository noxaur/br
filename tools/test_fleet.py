"""Run every local and distributed br test, then the public scene suite."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import check, test_workers  # noqa: E402


def say(line):
    print(line, flush=True)


def local_backends(args, failures):
    if check.role() == "controller":
        if args.verbose or args.plan:
            say("Omarchy controller: dispatching only, no local builds or renders")
        return []
    if args.plan:
        return [args.backend] if args.backend else list(test_workers.BACKENDS)
    if args.backend:
        if args.backend != "cpu":
            problem = check.gpu_problem(args.backend, os.environ)
            if problem:
                say(f"SKIP local {args.backend}: {problem}")
                return []
        return [args.backend]
    gpus, skips, errors = check.detect_gpus(os.environ)
    for message in skips + errors:
        say(message)
    if errors:
        failures.append("local GPU setup")
    return ["cpu", *gpus]


def run_local(backend, args, built, results, folder):
    if args.plan or args.verbose:
        say(f"Local {backend}")
    if args.plan:
        _, builds, checks = check.backend_plan(backend)
        for step in builds + checks:
            say(f"  {step.name}: {' '.join(step.cmd)}")
        built.append(backend)
        return 0

    _, builds, checks = check.backend_plan(backend)
    results[backend] = {step.name: "not run" for step in builds + checks}

    logs = folder / backend
    logs.mkdir()

    def run(step, env):
        error = check.run(step, env, log_dir=logs, verbose=args.verbose)
        results[backend][step.name] = "fail" if error else "pass"
        if not error and (step is check.BUILD or step is check.GPU_BUILDS.get(backend)):
            built.append(backend)
        return error

    # Each live gate starts its own multithreaded Blender processes. Avoid
    # starving their deadlines when the machine reports many logical cores.
    env = os.environ.copy()
    env.setdefault("BR_CHECK_JOBS", "2")

    def counts():
        return Counter(results[backend].values())

    with check.progress(lambda: f"Local {backend}: {counts()['pass']} passed, {counts()['fail']} failed"):
        status = check.execute("test", backend=backend, strict=args.strict, verbose=args.verbose, runner=run, env=env)
    totals = counts()
    summary = f"{totals['pass']} passed, {totals['fail']} failed"
    if status and not totals["fail"]:
        summary = "setup failed"
    if totals["not run"]:
        pending = "not run" if status else "skipped"
        summary += f", {totals['not run']} {pending}"
    say(check.label(f"Local {backend}", 11) + "  " + summary)
    return status


def run(args):
    flags = ["--backend", args.backend] if args.backend else []
    for device in args.device:
        flags.extend(["--device", device])
    if args.plan:
        flags.append("--plan")
    failures, built = [], []
    workers = [sys.executable, "tools/test_workers.py", "--all", *flags]
    if args.verbose:
        workers.append("--verbose")
    # Start workers and local checks together. A unique report directory
    # prevents overlapping runs from reading each other's hardware results.
    folder = None
    remote, local_results, evidence = set(), {}, {}
    if not args.plan:
        runs = ROOT / "build/test-runs"
        if runs.resolve() != runs:
            raise ValueError("unsafe test report directory")
        runs.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
        report = folder / "workers.json"
        if args.verbose:
            say(f"Test reports: {folder}")
        workers.extend(["--report", str(report)])
    # The JSON report supplies the totals. Keep the worker transcript on disk
    # and let errors and long-running progress through immediately on stderr.
    transcript = nullcontext() if args.plan or args.verbose else (folder / "workers.log").open("w")
    with transcript as log, subprocess.Popen(workers, cwd=ROOT, stdout=log) as proc:
        try:
            for backend in local_backends(args, failures):
                if run_local(backend, args, built, local_results, folder):
                    failures.append(f"local {backend}")
            if proc.wait():
                failures.append("worker fixtures")
        except BaseException:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            raise
    if args.plan:
        remote.update([args.backend] if args.backend else test_workers.BACKENDS)
    elif report.is_file():
        evidence = json.loads(report.read_text())
        remote.update(r["backend"] for r in evidence["results"] if r["status"] == "pass")

    available = remote.union(built)
    if not available:
        say(f"FAIL no usable {args.backend or 'renderer'} backend locally or on workers")
        failures.append("backend availability")
    env = dict(os.environ, BR_TEST_BACKENDS=",".join(sorted(available)),
               BR_TEST_LOCAL_BACKENDS=",".join(built), BR_TEST_REMOTE_BACKENDS=",".join(sorted(remote)))
    if not args.plan:
        env["BR_TEST_REPORT_DIR"] = str(folder)
    if args.strict:
        env["BR_TEST_STRICT"] = "1"

    def save(scene_status):
        if args.plan:
            return
        summary = dict(schema=1, requested=args.backend or "all", snapshot=evidence.get("snapshot"),
                       local=local_results, local_counts={b: dict(Counter(rows.values())) for b, rows in local_results.items()},
                       worker_counts=evidence.get("counts", {}), workers=evidence.get("workers", {}),
                       unreachable=evidence.get("unreachable", []), scenes=scene_status, failures=failures)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    save("pending")
    if args.verbose:
        flags.append("--verbose")
    if subprocess.call([sys.executable, "tools/scene_tests.py", *flags], cwd=ROOT, env=env):
        failures.append("public scenes")
    save("fail" if "public scenes" in failures else "pass")
    if args.plan and not failures:
        return 0
    if failures:
        status = check.label("FAIL") + " br test: " + ", ".join(failures)
    else:
        status = check.label("PASS " + ", ".join(sorted(available)), 0 if args.verbose else 11)
    if not args.verbose and not args.plan:
        counts = Counter(row["status"] for row in evidence.get("results", []))
        details = []
        if counts:
            workers = ", ".join(f"{counts[key]} {label}" for key, label in
                                (("pass", "passed"), ("fail", "failed"), ("not run", "skipped")) if counts[key])
            details.append(f"Workers: {workers}")
        details.append(os.path.relpath(folder))
        status += ("  ·  " if failures else "  ") + "  ·  ".join(details)
    say(status)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(prog="br test", description=__doc__)
    parser.add_argument("--device", "--worker", action="append", default=[], help="limit remote workers (repeatable)")
    parser.add_argument("--backend", choices=test_workers.BACKENDS, help="restrict all stages to one backend")
    parser.add_argument("--plan", "--list", action="store_true", help="list potential checks without probing or rendering")
    parser.add_argument("-v", "--verbose", action="store_true", help="show individual checks, worker diagnostics and scene batches")
    parser.add_argument("--strict", action="store_true", help="fail on missing local test prerequisites")
    args = parser.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        say("br test interrupted")
        return 130
    except (OSError, ValueError) as exc:
        say(f"FAIL br test: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
