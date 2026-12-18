#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run the pinned scene matrix for br test. Positional IDs replay a subset."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile

import check
import corpus_catalog as catalog
import corpus_images

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "build/corpus/runs"
BACKENDS = ("cpu", "metal", "cuda")
# Bound staged input memory and save progress even when a later worker fails.
BATCH = 40


def available(name, fallback):
    value = os.environ.get("BR_TEST_" + name + "BACKENDS")
    return set(fallback) if value is None else set(filter(None, value.split(",")))


def routes(backends):
    local = available("LOCAL_", backends)
    remote = available("REMOTE_", ())
    # CPU and CUDA share one Cycles reference with the Mac's Metal render.
    # A remote Mac must get its own job because it only offers Metal.
    farm = [b for b in backends if b in remote and b != "metal"]
    if farm:
        if "metal" in backends and "metal" in local:
            farm.append("metal")
        yield farm, ["--farm"]
    if "metal" in backends and "metal" not in local and "metal" in remote:
        yield ["metal"], ["--farm", "--farm-metal"]
    here = [b for b in backends if b not in farm and b in local]
    if here:
        yield here, []


def index(key):
    """Account for source bytes even when the scene has no usable camera or references."""
    try:
        path = catalog.fetch(key, offline=True)
        proc = subprocess.run([sys.executable, ROOT / "tools/ingest.py", "index", path],
                              capture_output=True, text=True, timeout=180)
        if proc.returncode:
            return dict(error=proc.stderr[-500:] or f"index exited {proc.returncode}")
        file, = json.loads(proc.stdout)["files"]
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if (file["sha256"] != digest.hexdigest() or file["size"] != path.stat().st_size
                or file["covered_bytes"] != file["decoded_bytes"] or file["decoded_bytes"] <= 0):
            return dict(error="incomplete source byte coverage")
        return file
    except (OSError, ValueError, TypeError, KeyError, catalog.CatalogError, subprocess.TimeoutExpired) as exc:
        return dict(error=str(exc))


def batch(keys, devices, flags, ingest, log, verbose):
    cmd = [sys.executable, "tools/corpus.py", "run", *keys, "--compact", "--timeout", "900", *flags]
    if ingest:
        cmd.append("--ingest")
    for backend in devices:
        cmd.extend(["--backend", backend])
    # Always retain individual results on disk, even in a quiet matrix run.
    cmd.append("--verbose")
    print("$", shlex.join(cmd), file=log, flush=True)
    offset = log.tell()
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=None if verbose else log,
                          text=True, errors="replace") as proc:
        first = proc.stdout.readline().strip()
        print(first, file=log, flush=True)
        if verbose:
            print(first, flush=True)
        for line in proc.stdout:
            print(line, file=log, end="", flush=True)
            if verbose:
                print(line, end="", flush=True)
    folder = Path(first)
    if (proc.returncode not in (0, 1) or folder.parent != RUNS or not folder.name.startswith("run-")
            or folder.resolve() != folder):
        with open(log.name, "rb") as stream:
            stream.seek(max(offset, log.tell() - 8192))
            cause = check.excerpt(stream.read().decode(errors="replace"))
        raise ValueError(f"corpus runner failed ({proc.returncode}): {' '.join(cause)}")
    part = json.loads((folder / "report.json").read_text())
    rows = part["results"]
    expected = {(key, b) for key in keys for b in devices}
    if len(rows) != len(expected) or {(r["id"], r["backend"]) for r in rows} != expected:
        raise ValueError("missing, extra or duplicate scene results")
    for row in rows:
        status = row["status"]
        if status not in ("pass", "fail", "omission", "unsupported", "skipped", "error", "timeout"):
            raise ValueError(f"invalid scene status for {row['id']}")
        if status in ("pass", "fail", "omission"):
            score = row["metrics"]["combined"]
            error, limit = score["rmse"], score["limit"]
            if (not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (error, limit))
                    or score["within_limit"] is not (error <= limit)
                    or (status == "pass" and (error > limit or row.get("omissions")))
                    or (status == "fail" and error <= limit)):
                raise ValueError(f"inconsistent comparison for {row['id']}")
        if "ingestion" in row and not isinstance(row["ingestion"], dict):
            raise ValueError(f"invalid ingestion evidence for {row['id']}")
        row["folder"] = f"../{folder.name}/{row['folder']}"
    return folder.name, rows


def run(args):
    ids = catalog.broad_ids()
    core = set((ROOT / "corpus/expanded.txt").read_text().splitlines())
    required = set((ROOT / "corpus/required.txt").read_text().splitlines())
    if not required <= core:
        raise ValueError("required scenes must belong to the original set")
    if args.ids:
        if set(args.ids) - set(ids):
            raise ValueError("only IDs in corpus/broad.txt can run")
        ids = list(dict.fromkeys(args.ids))
    backends = [args.backend] if args.backend else [b for b in BACKENDS if b in available("", ["cpu"])]
    groups = list(routes(backends))
    for _, flags in groups:
        if "--farm" in flags:
            for device in args.device:
                flags.extend(["--device", device])
    if not backends or {b for devices, _ in groups for b in devices} != set(backends):
        raise ValueError("no route to one or more requested backends")
    if args.plan or args.verbose:
        print(f"Public scenes: {len(ids)} inputs × {', '.join(backends)} "
              f"({len(core.intersection(ids))} original, {len(set(ids)-core)} additional)", flush=True)
    if args.plan:
        print("Verify pinned public files, index every Blender file, run the original score and replay additional packages")
        return 0
    if RUNS.resolve() != RUNS:
        raise ValueError("unsafe scene report directory")
    RUNS.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="matrix-", dir=RUNS))
    if args.verbose:
        print("Scene dashboard:", out / "index.html", flush=True)
    if os.environ.get("BR_TEST_REPORT_DIR"):
        parent = Path(os.environ["BR_TEST_REPORT_DIR"])
        if parent.resolve() != parent or parent.parent != ROOT / "build/test-runs":
            raise ValueError("unsafe test report directory")
        with (parent / "scenes.json").open("x") as stream:
            json.dump(dict(report=str(out / "report.json"), dashboard=str(out / "index.html")), stream)
    report = dict(schema=1, planned=len(ids)*len(backends), results=[], runs=[], sources={},
                  reference="fresh Cycles / linear RGB", criterion="RMSE <= 0.02 + 0.20 * reference RMS",
                  settings=dict(spp=32, seed=237, depth=9, size=64, reference_spp=32, reference_seed=237,
                                backend=backends), problems=[])
    strict = os.getenv("BR_TEST_STRICT") == "1"
    report["required"] = sorted(required.intersection(ids))
    report["strict"] = strict
    blends = [k for k in ids if catalog.catalog()[k]["kind"] == "blend"]

    def describe():
        return (f"Scenes: {len(report['sources'])}/{len(blends)} indexed, "
                f"{len(report['results'])}/{report['planned']} results, {len(report['problems'])} problems")

    with (out / "batches.log").open("a") as log, check.progress(describe):
        return matrix(args, ids, groups, core, out, report, blends, log)


def matrix(args, ids, groups, core, out, report, blends, log):
    required, strict = set(report["required"]), report["strict"]
    backends = report["settings"]["backend"]
    problems = report["problems"]
    unavailable = catalog.prepare(ids, offline=args.offline)
    report["unavailable"] = unavailable
    for key, why in unavailable.items():
        problems.append(f"{key}: {why}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, info in zip(blends, pool.map(index, blends)):
            report["sources"][key] = info
            if "error" in info:
                problems.append(f"{key}: {info['error']}")
    valid = [v for v in report["sources"].values() if "error" not in v]
    if args.verbose:
        print(f"Indexed {len(valid)}/{len(blends)} Blender sources, "
              f"{sum(v['covered_bytes'] for v in valid)} decoded bytes", flush=True)
    report["coverage"] = {name: sum(v[name] for v in valid)
                          for name in ("size", "decoded_bytes", "covered_bytes", "typed_blocks",
                                       "opaque_blocks", "unknown_blocks")}
    report["coverage"].update(indexed=len(valid), planned=len(blends))
    corpus_images.publish(out, report)
    if not check.blender_cli() and not any(flags for _, flags in groups) and not args.ids:
        report["skipped"] = "No local Blender or eligible remote renderer for live scene comparisons"
        if args.verbose:
            print("SKIP", report["skipped"])
        corpus_images.publish(out, report)
        summarize(out, report, args.verbose)
        return int(strict or bool(problems))
    for ingest in (False, True):
        selection = [key for key in ids if (key not in core) == ingest]
        for offset in range(0, len(selection), BATCH):
            keys = selection[offset:offset+BATCH]
            for devices, flags in groups:
                try:
                    name, rows = batch(keys, devices, flags, ingest, log, args.verbose)
                except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                    problems.append(f"{keys[0]} batch on {devices}: {exc}")
                    print("FAIL", problems[-1], file=log, flush=True)
                    continue
                report["runs"].append(name)
                for row in rows:
                    key, status = row["id"], row["status"]
                    source = report["sources"].get(key)
                    if source and "error" not in source and row.get("input_sha256") != source["sha256"]:
                        problems.append(f"{key} {row['backend']}: source digest mismatch")
                    if ingest and (status in ("pass", "fail", "omission") or "ingestion" in row):
                        proof = row.get("ingestion", {})
                        serialized = proof.get("serialized")
                        files = serialized.get("files") if isinstance(serialized, dict) else None
                        if ((status != "error" and proof.get("replay") != "exact")
                                or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(proof.get("package_id")))
                                or proof.get("source_sha256") != row.get("input_sha256")
                                or not source or "error" in source or not isinstance(files, list)
                                or not any(isinstance(f, dict) and {**f, "path": source["path"]} == source
                                           for f in files)):
                            problems.append(f"{key} {row['backend']}: missing exact replay")
                    missing_runner = status == "skipped" and (row.get("stage") == "render"
                                                               or row.get("detail") == "Blender unavailable")
                    if missing_runner or status in ("timeout", "error") or ((strict or key in required) and status != "pass"):
                        problems.append(f"{key} {row['backend']}: {status} {row.get('detail', '')}")
                report["results"].extend(rows)
                report["original"] = corpus_images.summary([r for r in report["results"] if r["id"] in core])
                corpus_images.publish(out, report)
    if len(report["results"]) != report["planned"]:
        problems.append("incomplete backend matrix")
    if args.verbose:
        for label, subset in (("Original", core), ("Additional", set(ids)-core)):
            for backend in backends:
                counts = Counter(r["status"] for r in report["results"] if r["backend"] == backend and r["id"] in subset)
                if counts:
                    print(f"{label} {backend}: {dict(counts)}")
    for backend in backends:
        if not any(r.get("metrics") for r in report["results"] if r["backend"] == backend):
            problems.append(f"no image comparisons completed on {backend}")
    corpus_images.publish(out, report)
    summarize(out, report, args.verbose)
    return int(bool(problems))


def summarize(out, report, verbose):
    problems = report["problems"]
    if verbose:
        print(f"Scene report: {out / 'report.json'} ({len(problems)} blocking problems)")
        if problems:
            print("Batch log:", out / "batches.log")
        for problem in problems:
            print("FAIL", problem)
        return

    counts = Counter(row["status"] for row in report["results"])
    labels = {"pass": "passed", "fail": "failed", "skipped": "skipped", "unsupported": "unsupported"}
    parts = []
    for key in ("pass", "fail", "error", "timeout", "omission", "unsupported", "skipped"):
        n = counts[key]
        if n:
            parts.append(f"{n} {labels.get(key, key if n == 1 else key + 's')}")
    summary = ", ".join(parts) or "no results"
    if report.get("skipped"):
        summary = "SKIP (no Blender or remote renderer)"
    if not problems:
        location = "" if os.environ.get("BR_TEST_REPORT_DIR") else "  ·  " + os.path.relpath(out / "report.json")
        print(check.label("Scenes", 11) + "  " + summary + location)
        return
    # Group identical reasons across IDs, retaining one concrete example.
    groups = {}
    for problem in problems:
        reason = problem.partition(" ")[2] or problem
        if "offline cache miss:" in reason:
            reason = "offline cache miss"
        groups.setdefault(reason, []).append(problem)
    rows = {f"{row['id']} {row['backend']}": row for row in report["results"]}
    rows.update({row["id"]: row for row in report["results"]})
    examples = max(groups.values(), key=len)
    problem = examples[0]
    row = rows.get(problem.partition(":")[0], {})
    replay = row.get("replay")
    if "offline cache miss:" in problem:
        problem = "offline cache miss"
        if row:
            replay = shlex.join(["python3", "tools/scene_tests.py", "--offline",
                                 "--backend", row["backend"], row["id"]])
    elif row.get("status") == "fail":
        score = row["metrics"]["combined"]
        problem += f" RMSE {score['rmse']:.5g} exceeds {score['limit']:.5g}"
    if not replay:
        replay = (shlex.join(["python3", "tools/scene_tests.py", *sys.argv[1:]])
                  if len(sys.argv) < 10 else "see batch commands in batches.log")
    print(check.label("FAIL", 6), f"Scenes: {summary}  ·  {check.compact(problem, 150)}")
    print(check.label("log", 6), os.path.relpath(out / "batches.log"))
    print(check.label("replay"), replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="append", default=[])
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("-v", "--verbose", action="store_true", help="stream batch and scene details")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--offline", action="store_true", help="verify only cached inputs")
    parser.add_argument("ids", nargs="*")
    try:
        sys.exit(run(parser.parse_args()))
    except (OSError, ValueError, catalog.CatalogError) as error:
        parser.error(str(error))
