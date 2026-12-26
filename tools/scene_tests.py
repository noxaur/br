#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run the pinned scene matrix for br test. Positional IDs replay a subset.

One folder holds a matrix: report.json, index.html, batches.log and one folder per scene and backend group,
such as blender+bsdf+diffuse.cpu-cuda, with that scene's logs, images and metadata. Under br test it is that
run's folder in build/test-runs. On its own it is a new build/corpus/runs/matrix-* folder. A batch that is
interrupted or not accepted stays in the build/corpus/runs/run-* folder tools/corpus.py made for it.
"""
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

import check
import hrid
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


def indexer_digest():
    digest = hashlib.sha256(sys.version.encode())
    for script in ("ingest.py", "ingest_blend.py", "scene_tests.py"):
        digest.update((ROOT / "tools" / script).read_bytes())
    return digest.hexdigest()


def index_signature(indexer, sources):
    """Bind the saved summaries to the indexer that produced them."""
    return hashlib.sha256(indexer.encode() + json.dumps(sources, sort_keys=True).encode()).hexdigest()


def previous_sources(folder, indexer):
    if not folder:
        return {}
    report = json.loads((folder / "report.json").read_bytes())
    if not isinstance(report, dict) or not isinstance(report.get("sources"), dict):
        raise ValueError("expected a matrix report for --reuse-index")
    sources = report["sources"]
    if report.get("index_sha256") != index_signature(indexer, sources):
        print("Previous index unavailable or changed, indexing all sources", file=sys.stderr)
        return {}
    return sources


def index(key, previous):
    """Account for source bytes even when the scene has no usable camera or references."""
    try:
        path = catalog.fetch(key, offline=True)
        # Always recheck the catalog pin and actual bytes. Never reuse a failed scan.
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        saved = previous.get(key)
        if (isinstance(saved, dict) and "error" not in saved and saved.get("path") == path.name
                and saved.get("sha256") == digest.hexdigest() and saved.get("size") == path.stat().st_size):
            return saved
        proc = subprocess.run([sys.executable, ROOT / "tools/ingest.py", "index", path],
                              capture_output=True, text=True, timeout=180)
        if proc.returncode:
            return dict(error=proc.stderr[-500:] or f"index exited {proc.returncode}")
        file, = json.loads(proc.stdout)["files"]
        if (file["sha256"] != digest.hexdigest() or file["size"] != path.stat().st_size
                or file["covered_bytes"] != file["decoded_bytes"] or file["decoded_bytes"] <= 0):
            return dict(error="incomplete source byte coverage")
        return file
    except (OSError, ValueError, TypeError, KeyError, catalog.CatalogError, subprocess.TimeoutExpired) as exc:
        return dict(error=str(exc))


def batch(out, number, keys, devices, flags, ingest, log, verbose, report):
    """Run one batch of scenes through tools/corpus.py and file its scenes under the matrix folder out."""
    cmd = [sys.executable, "tools/corpus.py", "run", *keys, "--compact", "--timeout", "900", *flags]
    if ingest:
        cmd.append("--ingest")
    for backend in devices:
        cmd.extend(["--backend", backend])
    # Always retain individual results on disk, even in a quiet matrix run.
    cmd.append("--verbose")
    print("$", shlex.join(cmd), file=log, flush=True)
    offset = log.tell()
    first = ""
    try:
        # Adoption removes the directory. Never reuse a path that a live
        # status reader may still be following from an earlier report.
        env = dict(os.environ, BR_TEST_BATCH=str(number))
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=None if verbose else log,
                              text=True, errors="replace") as proc:
            first = proc.stdout.readline().strip()
            print(first, file=log, flush=True)
            if Path(first).parent == RUNS and Path(first).name.startswith("run-"):
                report["active"] = dict(batch=Path(first).name, ids=keys, backends=devices)
                corpus_images.publish(out, report)
            if verbose:
                print(first, flush=True)
            for line in proc.stdout:
                print(line, file=log, end="", flush=True)
                if verbose:
                    print(line, end="", flush=True)
        folder = Path(first)
        if folder.parent != RUNS or not folder.name.startswith("run-") or folder.resolve() != folder:
            raise ValueError(f"corpus runner failed ({proc.returncode}): {' '.join(tail(log, offset))}")
        try:
            if proc.returncode not in (0, 1):
                raise ValueError(f"corpus runner failed ({proc.returncode}): {' '.join(tail(log, offset))}")
            return adopt(out, folder, keys, devices, log, proc.returncode)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            # A batch that is not accepted keeps its folder as the runner left it.
            raise ValueError(f"{exc}; its files are in {folder}") from exc
    except KeyboardInterrupt:
        # Moves already made are undone before this, so the batch folder is whole.
        if first:
            print("Interrupted batch files kept:", first, file=log, flush=True)
            print("Interrupted batch files kept:", first, file=sys.stderr, flush=True)
        raise


def tail(log, offset):
    """The batch's diagnostic from its part of the log. Its stderr can land before the stdout copied after it."""
    with open(log.name, "rb") as stream:
        stream.seek(max(offset, os.fstat(stream.fileno()).st_size - (1 << 20)))
        return check.excerpt(stream.read().decode(errors="replace"))


def adopt(out, folder, keys, devices, log, status):
    """Check one finished batch, move its scene folders into the matrix folder out and return its rows.

    The runner numbers scene folders within a batch, so every batch has a 0000-none. In out each scene's
    folder is named for the scene and the backends that share its Cycles reference, which no other batch or
    backend group of the matrix produces. Nothing moves unless the whole batch is accepted."""
    part = json.loads((folder / "report.json").read_text())
    rows = part["results"]
    expected = {(key, b) for key in keys for b in devices}
    if len(rows) != len(expected) or {(r["id"], r["backend"]) for r in rows} != expected:
        raise ValueError("missing, extra or duplicate scene results")
    # tools/corpus.py exits 1 only when a row did not pass. With every row passing, 1 is a crash after them.
    if status and all(row.get("status") == "pass" for row in rows):
        raise ValueError("corpus runner failed (1) after recording every scene")
    sources = {key: folder / f"{i:04}-none" for i, key in enumerate(keys)}
    names = {key: key.replace("/", "+") + "." + "-".join(devices) for key in keys}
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
        if row.get("folder") != sources[row["id"]].name:
            raise ValueError(f"unexpected scene folder for {row['id']}")
        if status in ("pass", "fail", "omission") and not sources[row["id"]].is_dir():
            raise ValueError(f"no scene folder for the comparison of {row['id']}")
    # A "+" in an ID could make two names equal, a link could lead out of the batch and a folder already in
    # out belongs to someone else.
    if (not all(re.fullmatch(r"[A-Za-z0-9_-]+(/[A-Za-z0-9_.-]+)*", key) and ".." not in key for key in keys)
            or any(source.is_symlink() or (source.exists() and not source.is_dir()) for source in sources.values())
            or any(os.path.lexists(out / name) for name in names.values())):
        raise ValueError("unsafe or repeated scene folder")
    moved, claimed = [], []
    try:
        for key, source in sources.items():
            if source.is_dir() and any(source.iterdir()):
                # Claim the name first: mkdir fails on anything already there, and the rename then replaces
                # only the empty folder made here. A rename never copies.
                os.mkdir(out / names[key])
                claimed.append(out / names[key])
                os.rename(source, out / names[key])
                moved.append(key)
    except BaseException:  # including Ctrl-C between two renames
        for key in reversed(moved):
            os.rename(out / names[key], sources[key])
        for path in claimed:
            try:
                path.rmdir()
            except OSError:
                pass  # moved back already, or someone else's files went in
        raise
    for row in rows:
        row["folder"] = names[row["id"]]
    for source in sources.values():
        if source.is_dir():
            source.rmdir()  # a scene that stopped before Blender has rows and no files
    # The batch's own report and dashboard now describe folders that moved. Anything else stays, and is named.
    for name in ("report.json", "index.html"):
        if (folder / name).is_file() and not (folder / name).is_symlink():
            (folder / name).unlink()
    try:
        folder.rmdir()
    except OSError:
        print("Batch files kept:", folder, file=log, flush=True)
        return rows, str(folder)
    return rows, None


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
        if args.farm_only:
            if "--farm" not in flags:
                raise ValueError("--farm-only requires a remote route for every backend")
            flags.append("--farm-only")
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
    if os.environ.get("BR_TEST_REPORT_DIR"):
        # br test's own run folder: directly in build/test-runs, reached through no link, and already there.
        out = Path(os.environ["BR_TEST_REPORT_DIR"])
        if (not out.is_absolute() or out.resolve() != out or out.parent != ROOT / "build/test-runs"
                or not out.is_dir()):
            raise ValueError("unsafe test report directory")
        # An earlier run's scene report, or its scenes.json pointer to one elsewhere.
        if any(os.path.lexists(out / name) for name in ("report.json", "scenes.json")):
            raise ValueError(f"{out} already has a scene report")
        # Nothing this writes may already be there, not even a link that would lead elsewhere.
        if any(os.path.lexists(out / name) for name in ("report.tmp", "index.html", "batches.log")):
            raise ValueError(f"{out} already has scene output")
        # Scene folders move by rename, which cannot cross filesystems. Say so before any batch runs.
        RUNS.mkdir(parents=True, exist_ok=True)
        if os.stat(RUNS).st_dev != os.stat(out).st_dev:
            raise ValueError(f"{out} and {RUNS} are on different filesystems")
    else:
        RUNS.mkdir(parents=True, exist_ok=True)
        out = hrid.directory(RUNS, "matrix-")
    try:
        with (out / "report.json").open("x"):  # one scene report per folder, and never another's
            pass
    except FileExistsError:
        raise ValueError(f"{out} already has a scene report") from None
    if args.verbose:
        print("Scene dashboard:", out / "index.html", flush=True)
    os.environ["BR_TEST_RUN"] = "run-" + out.name.split("-", 1)[-1]
    report = dict(schema=1, run=out.name, planned=len(ids)*len(backends), results=[], sources={},
                  reference="fresh Cycles / linear RGB", criterion="RMSE <= 0.02 + 0.20 * reference RMS",
                  settings=dict(spp=32, seed=237, depth=9, size=64, reference_spp=32, reference_seed=237,
                                backend=backends), problems=[])
    strict = os.getenv("BR_TEST_STRICT") == "1"
    report["required"] = sorted(required.intersection(ids))
    report["strict"] = strict
    blends = [k for k in ids if catalog.catalog()[k]["kind"] == "blend"]
    corpus_images.publish(out, report)

    def describe():
        return (f"Scenes: {len(report['sources'])}/{len(blends)} indexed, "
                f"{len(report['results'])}/{report['planned']} results, {len(report['problems'])} problems")

    try:
        with (out / "batches.log").open("x") as log, check.progress(describe):
            return matrix(args, ids, groups, core, out, report, blends, log)
    except KeyboardInterrupt:
        # The report holds every batch filed so far. A batch that was running said where its files are.
        print("Interrupted. Scene report so far:", out / "report.json", file=sys.stderr, flush=True)
        return 130


def matrix(args, ids, groups, core, out, report, blends, log):
    required, strict = set(report["required"]), report["strict"]
    backends = report["settings"]["backend"]
    problems = report["problems"]
    indexer = indexer_digest()
    previous = previous_sources(args.reuse_index, indexer)
    unavailable = catalog.prepare(ids, offline=args.offline)
    # A cold CI cache can hit a temporary HTTP limit. Retry only unavailable
    # inputs with fewer connections, before scoring any scene.
    if unavailable and not args.offline and os.getenv("BR_TEST_RETRY_DOWNLOADS") == "1":
        print(f"Retrying downloads for {len(unavailable)} unavailable scenes", flush=True)
        unavailable = catalog.prepare(list(unavailable), jobs=2)
    report["unavailable"] = unavailable
    for key, why in unavailable.items():
        problems.append(f"{key}: {why}")
    reused = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, info in zip(blends, pool.map(lambda key: index(key, previous), blends)):
            if info is previous.get(key):
                reused += 1
            report["sources"][key] = info
            if "error" in info:
                problems.append(f"{key}: {info['error']}")
    if indexer_digest() != indexer:
        raise ValueError("indexer changed during source scan, rerun the matrix")
    report["index_sha256"] = index_signature(indexer, report["sources"])
    report["reused_indexes"] = reused
    if args.verbose and args.reuse_index:
        print(f"Reused {reused}/{len(blends)} verified source indexes", flush=True)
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
    number = 0
    for ingest in (False, True):
        selection = [key for key in ids if (key not in core) == ingest]
        for offset in range(0, len(selection), BATCH):
            keys = selection[offset:offset+BATCH]
            for devices, flags in groups:
                try:
                    number += 1
                    rows, kept = batch(out, number, keys, devices, flags, ingest, log, args.verbose, report)
                except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                    problems.append(f"{keys[0]} batch on {devices}: {exc}")
                    print("FAIL", problems[-1], file=log, flush=True)
                    continue
                finally:
                    report.pop("active", None)
                if kept:
                    report.setdefault("kept", []).append(kept)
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
                                                               or (args.farm_only and row.get("stage") == "route")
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
    replay = row.get("farm_replay") or row.get("replay")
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
    parser.add_argument("--farm-only", action="store_true", help="forbid local rendering fallback")
    parser.add_argument("--reuse-index", type=Path, metavar="RUN",
                        help="reuse verified source indexes from a trusted matrix directory")
    parser.add_argument("--offline", action="store_true", help="verify only cached inputs")
    parser.add_argument("ids", nargs="*")
    try:
        sys.exit(run(parser.parse_args()))
    except (OSError, ValueError, catalog.CatalogError) as error:
        parser.error(str(error))
