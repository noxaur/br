"""Run every local and distributed br test, then the public scene suite."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import check, hrid, test_status, test_workers  # noqa: E402

# These frozen renders dominate the CPU suite. Everything else, including new
# checks and the scene catalog, belongs to the main CI job automatically.
CI_GROUPS = {
    "glass": {"glass-parity", "glass-paths", "glass-points"},
    "clamp": {"clamp-paths", "clamp-selection"},
}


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


def run_local(backend, args, built, results, folder, save):
    if args.plan or args.verbose:
        say(f"Local {backend}")
    _, builds, checks = check.backend_plan(backend)
    if args.ci_group:
        groups = {name: group for group, names in CI_GROUPS.items() for name in names}
        checks = [step for step in checks if groups.get(step.name, "main") == args.ci_group]
        if not checks:
            raise ValueError(f"empty CI group: {args.ci_group}")
    if args.plan:
        for step in builds + checks:
            say(f"  {step.name}: {' '.join(step.cmd)}")
        built.append(backend)
        return 0

    results[backend] = {step.name: "not run" for step in builds + checks}

    logs = folder / backend
    logs.mkdir()

    lock = threading.Lock()

    def mark(step, state):
        with lock:
            results[backend][step.name] = state
            save("pending")

    def run(step, env):
        mark(step, "waiting" if step.queue else "running")
        error = check.run(step, env, log_dir=logs, verbose=args.verbose,
                          admitted=lambda: mark(step, "running"))
        mark(step, "fail" if error else "pass")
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
        names = [step.name for step in checks] if args.ci_group else ()
        status = check.execute("test", names, backend=backend, strict=args.strict, verbose=args.verbose,
                               runner=run, env=env)
    totals = counts()
    summary = f"{totals['pass']} passed, {totals['fail']} failed"
    if status and not totals["fail"]:
        summary = "setup failed"
    if totals["not run"]:
        pending = "not run" if status else "skipped"
        summary += f", {totals['not run']} {pending}"
    say(check.label(f"Local {backend}", 11) + "  " + summary)
    return status


def run(args, folder):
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
    remote, local_results, evidence = set(), {}, {}
    for name in args.fixture:
        workers.extend(["--fixture", name])
    started = time.time()

    def save(scene_status, state="running"):
        if args.plan:
            return
        summary = dict(schema=1, run=folder.name, state=state, started=started, updated=time.time(),
                       fixtures=args.fixture, scene_ids=args.scene, devices=args.device,
                       requested=args.backend or "all", snapshot=evidence.get("snapshot"),
                       local=local_results, local_counts={b: dict(Counter(rows.values())) for b, rows in local_results.items()},
                       worker_counts=evidence.get("counts", {}), workers=evidence.get("workers", {}),
                       unreachable=evidence.get("unreachable", []), scenes=scene_status, failures=failures)
        test_workers.write_json(folder / "summary.json", summary)

    if not args.plan:
        save("pending")
        if args.detach:
            with (folder / "runner.log").open("x") as log:
                say(folder.name)
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
        report = folder / "workers.json"
        if args.verbose:
            say(f"Test reports: {folder}")
        workers.extend(["--report", str(report)])
    if args.ci_group in CI_GROUPS:
        status = run_local("cpu", args, built, local_results, folder, save)
        if status:
            failures.append("local cpu")
        save("excluded", "fail" if status else "pass")
        return status

    # The JSON report supplies the totals. Keep the worker transcript on disk
    # and let errors and long-running progress through immediately on stderr.
    transcript = nullcontext() if args.plan or args.verbose else (folder / "workers.log").open("w")
    with transcript as log, subprocess.Popen(workers, cwd=ROOT, stdout=log) as proc:
        try:
            for backend in ([] if args.fixture else local_backends(args, failures)):
                if run_local(backend, args, built, local_results, folder, save):
                    failures.append(f"local {backend}")
            worker_status = proc.wait()
            if worker_status:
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
    if not available and not args.fixture:
        say(f"FAIL no usable {args.backend or 'renderer'} backend locally or on workers")
        failures.append("backend availability")
    env = dict(os.environ, BR_TEST_BACKENDS=",".join(sorted(available)),
               BR_TEST_LOCAL_BACKENDS=",".join(built), BR_TEST_REMOTE_BACKENDS=",".join(sorted(remote)))
    if not args.plan:
        env["BR_TEST_REPORT_DIR"] = str(folder)
    if args.strict:
        env["BR_TEST_STRICT"] = "1"

    if args.verbose:
        flags.append("--verbose")
    scenes = "excluded"
    if not args.fixture:
        save("pending")
        if subprocess.call([sys.executable, "tools/scene_tests.py", *flags, *args.scene], cwd=ROOT, env=env):
            failures.append("public scenes")
        scenes = "fail" if "public scenes" in failures else "pass"
    save(scenes, "fail" if failures else "pass")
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
    return worker_status if args.fixture else int(bool(failures))


def main():
    if sys.argv[1:2] == ["workflow"]:
        parser = argparse.ArgumentParser(prog="br test workflow", description="Run isolated CLI and worker workflow tests.")
        parser.add_argument("-k", action="append", default=[], help="unittest name pattern (repeatable)")
        parser.add_argument("-v", "--verbose", action="store_true")
        args = parser.parse_args(sys.argv[2:])
        cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests/workflow"]
        for pattern in args.k:
            cmd.extend(["-k", pattern])
        if args.verbose:
            cmd.append("-v")
        with tempfile.TemporaryDirectory(prefix="br-workflow-") as queue:
            return subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, BR_QUEUE_DIR=queue))
    commands = ("status", "watch", "runs", "failures", "workers")
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        return test_status.main(sys.argv[1:])
    start = sys.argv[1:2] == ["start"]
    parser = argparse.ArgumentParser(
        prog="br test start" if start else "br test",
        description="Start a detached run and print its ID. Follow it with br test watch RUN." if start else __doc__,
        epilog="Commands: start, runs, status, watch, failures, workers, workflow. See br test COMMAND --help.")
    parser.add_argument("--detach", action="store_true", help=argparse.SUPPRESS)
    test_status.add_selectors(parser)
    parser.add_argument("--plan", "--list", action="store_true", help="list potential checks without probing or rendering")
    parser.add_argument("-v", "--verbose", action="store_true", help="show individual checks, worker diagnostics and scene batches")
    parser.add_argument("--strict", action="store_true", help="fail on missing local test prerequisites")
    parser.add_argument("--ci-group", choices=["main", *CI_GROUPS],
                        help="run one CPU CI group (only main includes workers and public scenes)")
    args = parser.parse_args(sys.argv[2:] if start else sys.argv[1:])
    if args.ci_group and (args.backend != "cpu" or args.fixture or args.scene or args.device
                          or check.role() == "controller"):
        parser.error("--ci-group requires a local --backend cpu run without other selectors")
    if args.scene:
        try:
            ids = (ROOT / "corpus/broad.txt").read_text().splitlines()
        except OSError as exc:
            parser.error(str(exc))
        for i, name in enumerate(args.scene):
            matches = [key for key in ids if key == name or key.rsplit("/", 1)[-1] == name]
            if len(matches) != 1:
                parser.error(f"unknown or ambiguous public scene {name!r}, use a full ID")
            args.scene[i] = matches[0]
        args.scene = list(dict.fromkeys(args.scene))
    try:
        if args.plan:
            return run(args, None)
        if start:
            # Read only the startup handshake. The child switches both output
            # streams to its own log before launching any checks.
            child = subprocess.Popen([sys.executable, __file__, "--detach", *sys.argv[2:]],
                                     start_new_session=True, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            with child.stdout:
                message = child.stdout.read().strip()
            if not message.startswith("run-"):
                sys.exit(message or "failed to start test run")
            say(message)
            return 0
        runs = ROOT / "build/test-runs"
        if runs.resolve() != runs:
            raise ValueError("unsafe test report directory")
        runs.mkdir(parents=True, exist_ok=True)
        folder = hrid.directory(runs, independent=True)
        os.environ["BR_TEST_RUN"] = folder.name
        # A kernel lock distinguishes an abandoned run even after SIGKILL
        # or PID reuse. Children never inherit it across exec.
        fd = os.open(folder, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return run(args, folder)
        finally:
            os.close(fd)
    except KeyboardInterrupt:
        say("br test interrupted")
        return 130
    except (OSError, ValueError) as exc:
        say(f"FAIL br test: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
