#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Join public scene reports to the 595e210 baseline and the two #64 ledgers.

Supply each matrix report once. Use --fragments to resume interrupted
shards with their disjoint run reports and complete the full matrix. Replays
are separate evidence and never replace the original result in the sweep.
Use --partial while collecting.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = (("Linux", "cpu"), ("Linux", "cuda"), ("Mac", "cpu"), ("Mac", "metal"))
SETTINGS = dict(size=64, seed=237, spp=32, depth=9, reference_seed=237, reference_spp=32)
BLENDER = "02f0899d78e3"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def baseline(path, keys):
    before = {}
    for source in (path, ROOT / "results/quality/materials-595e210.csv",
                   ROOT / "results/quality/material-controls-595e210.csv"):
        seen = set()
        with source.open(newline="") as file:
            for row in csv.DictReader(file):
                key = row["scene"], row["host"], row["backend"]
                require(key not in seen and key in keys, f"{source} unexpected or repeated {key}")
                seen.add(key)
                if source != path:
                    require(before[key]["status"] == row["baseline"], f"wrong baseline for {key}")
                before[key] = row
        if source == path:
            require(seen == keys, f"incomplete baseline in {path}")
    return before


def reports(groups, keys, before, hashes, binaries, partial=False):
    found = {}
    core = set((ROOT / "corpus/expanded.txt").read_text().splitlines())
    for host, paths in groups:
        for path in paths:
            report = json.loads(path.read_text())
            cfg = report["settings"]
            require(all(cfg.get(k) == v for k, v in SETTINGS.items()), f"settings mismatch in {path}")
            require(partial or report["planned"] == len(report["results"]), f"unfinished {path}")
            for row in report["results"]:
                scene, backend = row["id"], row["backend"]
                key = scene, host, backend
                require(key in keys and key not in found and backend in cfg["backend"],
                        f"unknown or repeated {key} in {path}")
                require(row["mutation"] == "none", f"mutated {key}")
                digest = row.get("input_sha256")
                if digest:
                    source = report.get("sources", {}).get(scene, {})
                    if "sha256" in source:
                        require(source["sha256"] == digest, f"indexed source mismatch for {key}")
                    require(hashes.setdefault(scene, digest) == digest, f"source changed for {key}")
                    require(before[key].get("input_sha256") in (None, "", digest), f"baseline changed for {key}")
                status = row["status"]
                score = row.get("metrics", {}).get("combined", {})
                outputs = row.get("outputs", [])
                if status in {"pass", "fail", "omission"}:
                    require(digest and score and row.get("renderer_sha256"), f"missing evidence for {key}")
                    binary = row["renderer_sha256"]
                    require(binaries.setdefault((host, backend), binary) == binary, f"mixed binaries for {key}")
                    meta = row.get("metadata", {})
                    if scene.startswith("blender/"):
                        if scene not in core:
                            proof = row.get("ingestion", {})
                            require(proof.get("replay") == "exact" and proof.get("source_sha256") == digest,
                                    f"ingestion mismatch for {key}")
                        require(meta["build"] == BLENDER and meta["spp"] == 32 and meta["seed"] == 237
                                and meta["cycles_max_bounces"] == 8, f"reference mismatch for {key}")
                        require(len(outputs) == len(meta["outputs"]) > 0, f"output count mismatch for {key}")
                        for output, authored in zip(outputs, meta["outputs"], strict=True):
                            require(all(output.get(k) == v for k, v in authored.items()),
                                    f"output identity mismatch for {key}")
                    scores = [item["metrics"]["combined"] for item in outputs] or [score]
                    for measured in scores:
                        rmse, limit = measured["rmse"], measured["limit"]
                        require(math.isfinite(rmse) and rmse >= 0 and math.isfinite(limit)
                                and math.isclose(limit, .02 + .2 * measured["reference_rms"])
                                and measured["within_limit"] == (rmse <= limit), f"invalid metric for {key}")
                    require(score == max(scores, key=lambda m: m["rmse"]/m["limit"]),
                            f"wrong output selected for {key}")
                    require((status == "pass") == (not row.get("omissions") and score["within_limit"]),
                            f"status mismatch for {key}")
                found[key] = row
    return found


def evidence(row):
    score = row.get("metrics", {}).get("combined", {})
    warnings = list(dict.fromkeys(issue["detail"] for issue in row.get("issues", [])
                                  if issue.get("status") == "warning"))
    return dict(status=row.get("status", ""), stage=row.get("stage", ""), detail=row.get("detail", ""),
                rmse=score.get("rmse", ""), limit=score.get("limit", ""),
                exact_replay=row.get("ingestion", {}).get("replay", ""),
                warnings=json.dumps(warnings, separators=(",", ":")) if warnings else "",
                renderer_sha256=row.get("renderer_sha256", ""), scene_sha256=row.get("scene_sha256", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--revision", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--fragments", action="store_true",
                      help="allow interrupted original reports, still require all 3376 unique results")
    for flag in ("linux", "mac", "linux-replay", "mac-replay"):
        parser.add_argument("--" + flag, nargs="+", type=Path, default=[])
    args = parser.parse_args()
    ids = (ROOT / "corpus/broad.txt").read_text().splitlines()
    required = set((ROOT / "corpus/required.txt").read_text().splitlines())
    require(len(ids) == len(set(ids)) == 844 and len(required) == 86 and required <= set(ids), "pin mismatch")
    keys = {(s, h, b) for s in ids for h, b in PAIRS}
    before = baseline(args.baseline, keys)
    hashes, binaries = {}, {}
    current = reports([("Linux", args.linux), ("Mac", args.mac)], keys, before, hashes, binaries,
                      args.partial or args.fragments)
    replay = reports([("Linux", args.linux_replay), ("Mac", args.mac_replay)], keys, before, hashes, binaries)
    require(args.partial or current.keys() == keys, f"missing {len(keys-current.keys())} rows")
    require(replay.keys() <= current.keys(), "replay without an original")
    rows = []
    shared = set(ids)
    previous = set(ids)
    for h, b in PAIRS:
        old = {s for s in ids if before[s, h, b]["status"] == "pass"}
        observed = {s: current[s, h, b]["status"] for s in ids if (s, h, b) in current}
        passed = {s for s in observed if observed[s] == "pass"}
        shared &= passed
        previous &= old
        print(h, b, len(observed), dict(Counter(observed.values())), "required", len(passed & required),
              "gained", len(passed-old), "lost", sorted(old.intersection(observed)-passed))
        for scene, status in observed.items():
            key = scene, h, b
            row, prior = current[key], before[key]
            outputs = [{k: v for k, v in output.items() if k != "metrics"}
                       | {k: v for k, v in output.get("metrics", {}).get("combined", {}).items()
                          if k in {"rmse", "limit"}} for output in row.get("outputs", [])]
            rows.append(dict(scene=scene, host=h, backend=b, required=scene in required,
                             baseline=prior["status"], baseline_detail=prior["detail"],
                             before=prior.get("after", prior.get("rmse", "")),
                             baseline_limit=prior["limit"], **evidence(row),
                             **{"retry_"+k: v for k, v in evidence(replay.get(key, {})).items()},
                             outputs=json.dumps(outputs, separators=(",", ":")) if len(outputs) > 1 else "",
                             input_sha256=row.get("input_sha256", ""), revision=args.revision))
    require(len(previous) == 666, "unexpected overlaid intersection")
    print("completed shared passes", len(shared), "gains", len(shared-previous), "replays", len(replay))
    if current.keys() == keys:
        print("shared losses", sorted(previous-shared))
    print("binary digests", binaries)
    require(rows, "no completed rows")
    with args.ledger.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
