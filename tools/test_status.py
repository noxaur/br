"""Read fleet reports without contacting workers, except for the explicit workers command."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import threading
import time

from tools import dispatch, test_workers

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "build/test-runs"
BAD = {"interrupted", "error", "timeout", "fail", "omission", "unsupported"}


class Names(argparse.Action):
    """Collect repeated options and space- or comma-separated names in order."""

    def __call__(self, parser, namespace, values, option_string=None):
        # A positional run after a selector used to end that selector. With
        # nargs="+", preserve that boundary even when more flags follow.
        if hasattr(namespace, "run") and len(values) > 1:
            tail = Path(values[-1])
            if ((self.dest != "device" and tail.name.startswith("run-")) or (tail / "summary.json").is_file()
                    or (tail / "report.json").is_file()):
                if getattr(namespace, "trailing_run", None):
                    raise argparse.ArgumentError(self, "specify only one run")
                namespace.trailing_run = values[-1]
                values = values[:-1]
        names = [name.strip() for value in values for name in value.split(",")]
        if not all(names):
            raise argparse.ArgumentError(self, "expected a nonempty name between commas")
        previous = getattr(namespace, self.dest) or []
        setattr(namespace, self.dest, list(dict.fromkeys(previous + names)))


def add_devices(parser):
    parser.add_argument("-d", "--device", "--worker", action=Names, nargs="+", default=[],
                        metavar="NAME", help="remote worker names")


def add_selectors(parser, *, query=False):
    parser.add_argument("-b", "--backend", choices=test_workers.BACKENDS,
                        help="filter rows by backend" if query else "restrict all stages to one backend")
    add_devices(parser)
    names = parser.add_mutually_exclusive_group()
    names.add_argument("-s", "--scene", action=Names, nargs="+", default=[], metavar="ID",
                       help="scene IDs or basenames" if query else "limit the scene stage to these IDs or basenames")
    names.add_argument("-f", "--fixture", action=Names, nargs="+", default=[], metavar="NAME",
                       help="fixture or local step names" if query else "run only these remote fixtures")


def read(path):
    try:
        text = path.read_text()
    except FileNotFoundError:
        return {}
    # The matrix reserves an empty report just before its first publication.
    data = json.loads(text) if text else {}
    if not isinstance(data, dict):
        raise ValueError(f"invalid report: {path}")
    return data


def state(folder, summary):
    if "state" not in summary:
        if summary.get("scenes") in ("pass", "fail"):
            return "fail" if summary.get("failures") or summary["scenes"] == "fail" else "pass"
        return "unknown"
    if summary["state"] != "running":
        return summary["state"]
    fd = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return "running"
        # The writer may have finished between the first read and the lock.
        last = read(folder / "summary.json")
        summary.update(last)
        return "interrupted" if last.get("state") == "running" else last.get("state", "unknown")
    finally:
        os.close(fd)


def notify_on_exit(folder, finished):
    """The runner holds its directory lock until exit, even if it is killed."""
    try:
        fd = os.open(folder, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
        finally:
            os.close(fd)
    except OSError:
        # Leave error handling to the next normal report read.
        return
    finished.set()


def runs():
    items = []
    for folder in RUNS.glob("run-*"):
        if folder.is_symlink() or not folder.is_dir():
            continue
        summary = read(folder / "summary.json")
        if summary:
            items.append(dict(run=folder.name, state=state(folder, summary),
                              started=summary.get("started", folder.stat().st_mtime),
                              backend=summary.get("requested", "all")))
    return sorted(items, key=lambda r: r["started"], reverse=True)


def stamp(t):
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def workers(args):
    fleet, targets = test_workers.inventory(args.device)
    probes = dispatch.probe_all(targets, time.monotonic() + dispatch.PROBE_TIMEOUT, lambda _: None, fleet)
    rows = []
    for (device, host), info in probes.items():
        if isinstance(info, Exception):
            rows.append(dict(device=device, error=test_workers.failure_reason(info)))
        else:
            eligible = dispatch.device_backends(device, host, info["backends"])
            rows.append(dict(device=device, backends=eligible, queue=info["queue"],
                             waiting=info.get("waiting", {"cpu": 0, "gpu": 0}), missing=info.get("missing")))
    if args.json:
        print(json.dumps(rows))
    elif not rows:
        print("No remote workers configured")
    else:
        for row in rows:
            if "error" in row:
                print(row["device"], "unreachable", row["error"])
                continue
            print(row["device"], ",".join(row["backends"]) or row["missing"] or "no backend",
                  *(f"{k} {n} jobs ({row['waiting'][k]} waiting)" for k, n in row["queue"].items()))
    return int(not rows or any("error" in r or not r["backends"] for r in rows))


def snapshot(folder, args):
    summary = read(folder / "summary.json")
    status = state(folder, summary)
    worker = read(folder / "workers.json")
    report = read(folder / "report.json")
    if not (summary or worker or report):
        raise ValueError(f"no test reports in {folder}")
    files = [folder / name for name in ("summary.json", "workers.json", "report.json")]
    rows = []
    for b, steps in summary.get("local", {}).items():
        for name, result in steps.items():
            rows.append(dict(kind="local", backend=b, name=name, status=result,
                             log=str(folder / b / (name + ".log"))))
    for row in worker.get("results", []):
        rows.append(dict(row, kind="worker", name=row["fixture"]))
    if status == "interrupted":
        for row in rows:
            if row["status"] in ("running", "waiting", "pending"):
                row["status"] = "interrupted"
    active = report.get("active", {}) if status == "running" else {}
    scenes = list(report.get("results", []))
    if active:
        batches = folder.parent.parent / "corpus/runs"
        batch = batches / active["batch"]
        if batch.parent != batches or batch.resolve() != batch or not batch.name.startswith("run-"):
            raise ValueError("invalid batch directory")
        path = batch / "report.json"
        files.append(path)
        # The matrix validates and adopts the batch only after it exits.
        current = read(path)
        assigned = {(key, b): job["device"] for job in current.get("farm", {}).get("jobs", [])
                    if job["outcome"] == "running" for key in job["ids"] for b in job.get("backends", [])}
        partial = current.get("results", [])
        scenes.extend(dict(r, provisional=True) for r in partial)
        seen = {(r["id"], r["backend"]) for r in partial}
        for key in active["ids"]:
            for b in active["backends"]:
                if (key, b) not in seen:
                    device = assigned.get((key, b))
                    scenes.append(dict(id=key, backend=b, status="assigned" if device else "in batch",
                                       provenance=dict(device=device)))
    for r in scenes:
        row = dict(kind="scene", name=r["id"], backend=r["backend"], status=r["status"],
                   device=r.get("provenance", {}).get("device"), required=r["id"] in report.get("required", []))
        for key in ("detail", "replay", "farm_replay", "omissions", "provisional", "metrics", "folder"):
            if key in r:
                row[key] = r[key]
        rows.append(row)

    def selected(r):
        if args.backend and r["backend"] != args.backend:
            return False
        if args.fixture and (r["kind"] == "scene" or r["name"] not in args.fixture):
            return False
        if args.scene:
            if r["kind"] != "scene" or not {r["name"], r["name"].rsplit("/", 1)[-1]}.intersection(args.scene):
                return False
        if args.outcome and r["status"] not in args.outcome:
            return False
        if args.device and r.get("device") not in args.device:
            return False
        if args.required and not r.get("required"):
            return False
        if args.command == "failures":
            return (r["status"] in BAD or (r["status"] == "not run" and "detail" in r)
                    or (r["status"] == "skipped" and r.get("required")))
        return True

    rows = [r for r in rows if selected(r)]
    counts = defaultdict(Counter)
    for r in rows:
        kind = "provisional scene" if r.get("provisional") else r["kind"]
        counts[kind + " " + r["backend"]][r["status"]] += 1
    updated = []
    for path in files:
        try:
            updated.append(path.stat().st_mtime)
        except FileNotFoundError:
            pass
    return dict(run=folder.name, state=status, updated=stamp(max(updated)), folder=str(folder),
                requested=summary.get("requested"), snapshot=worker.get("snapshot"),
                failures=summary.get("failures", []), unreachable=worker.get("unreachable", []),
                diagnostic=worker.get("diagnostic"),
                runner_log=str(folder / "runner.log") if (folder / "runner.log").is_file() else None,
                problems=report.get("problems", []), skipped=report.get("skipped"),
                planned=report.get("planned"), completed=len(report.get("results", [])),
                counts=counts, results=rows)


def show(data, args):
    if args.json:
        print(json.dumps(data), flush=True)
        return
    print(data["run"], data["state"], "· last update", data["updated"])
    if data["planned"] is not None:
        print(f"Scenes {data['completed']}/{data['planned']} accepted")
    for key, counts in sorted(data["counts"].items()):
        print(key, "·", ", ".join(f"{n} {k}" for k, n in counts.items()))
    for key in ("unreachable", "failures"):
        if data[key]:
            print(key, ", ".join(data[key]))
    if data["diagnostic"]:
        print(data["diagnostic"])
    if data["skipped"]:
        print(data["skipped"])
    detail = args.fixture or args.scene or args.outcome or args.command == "failures"
    if not data["results"] and detail and not data["diagnostic"]:
        print("No matching rows")
    for r in data["results"]:
        if not detail and r["status"] not in ("running", "waiting", "assigned"):
            continue
        labels = [r["backend"], r["name"], r["status"], r.get("device"),
                  "(provisional)" if r.get("provisional") else None, r.get("detail")]
        print(" ".join(filter(None, labels)))
        if r.get("log"):
            print("  log", r["log"])
        replay = r.get("farm_replay") or r.get("replay")
        if replay:
            print("  replay", replay)
    if data["problems"]:
        print(len(data["problems"]), "blocking scene problems")
        if args.command == "failures":
            for problem in data["problems"]:
                print(" ", problem)
    if data["runner_log"] and data["state"] in ("fail", "interrupted"):
        print("log", data["runner_log"])
    print(data["folder"], flush=True)


def main(argv):
    parser = argparse.ArgumentParser(prog="br test")
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "runs": "List runs in this checkout, newest first.",
        "workers": "Probe configured workers for available backends, job totals and queue waits.",
        "status": "Show active work, accepted scene totals and partial results.",
        "watch": "Follow one run until it ends. Exit 0 on a pass or 1 otherwise.",
        "failures": "List failure diagnostics, log paths and available replays.",
    }
    for name, description in descriptions.items():
        sub = commands.add_parser(name, description=description)
        sub.add_argument("-j", "--json", action="store_true")
        if name == "workers":
            add_devices(sub)
        if name in ("runs", "workers"):
            continue
        sub.add_argument("run", nargs="?", help="run ID or directory before filters (default newest run)")
        add_selectors(sub, query=True)
        sub.add_argument("-o", "--outcome", action=Names, nargs="+", metavar="STATUS",
                         help="row statuses, e.g. omission timeout")
        sub.add_argument("--required", action="store_true", help="required scene rows only")
        if name == "watch":
            sub.add_argument("--interval", type=float, default=5, help="seconds between progress updates")
    args = parser.parse_args(argv)
    if getattr(args, "trailing_run", None):
        if args.run:
            parser.error("specify only one run")
        args.run = args.trailing_run
    try:
        if args.command == "workers":
            return workers(args)
        if args.command == "runs":
            items = runs()
            if args.json:
                print(json.dumps(items))
            else:
                for r in items:
                    print(r["run"], r["state"], r["backend"], stamp(r["started"]))
            return 0
        if args.command == "watch" and not 0 < args.interval < math.inf:
            parser.error("--interval must be finite and positive")
        if not args.run:
            items = runs()
            if not items:
                parser.error("no test runs in this checkout")
            args.run = items[0]["run"]
        by_id = Path(args.run).name == args.run and args.run.startswith("run-")
        folder = RUNS / args.run if by_id else Path(args.run).resolve()
        previous = None
        finished = None
        while True:
            data = snapshot(folder, args)
            if data != previous:
                show(data, args)
                previous = data
            if args.command != "watch":
                return 0
            if data["state"] != "running":
                return int(data["state"] != "pass")
            if finished is None:
                finished = threading.Event()
                threading.Thread(target=notify_on_exit, args=(folder, finished), daemon=True).start()
            finished.wait(args.interval)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, KeyError, OverflowError, dispatch.DispatchError) as exc:
        parser.error(str(exc))
