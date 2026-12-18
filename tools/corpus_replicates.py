# SPDX-License-Identifier: MIT
"""Estimate sampling scatter and signed squared bias from independent, matched corpus runs."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from corpus_images import read


def load(folder):
    report = json.loads((folder / "report.json").read_text())
    rows = {(r["id"], r["backend"]): r for r in report["results"]}
    if report["schema"] != 1 or not rows or len(rows) != report["planned"] or len(rows) != len(report["results"]):
        raise ValueError(f"{folder}: incomplete or duplicate rows")
    settings = report["settings"]
    seeds = settings["seed"], settings.get("reference_seed", settings["seed"])
    policy = {k: settings.get(k) for k in ("size", "spp", "depth", "aux", "mutation", "ingest")}
    policy["reference_spp"] = settings.get("reference_spp", settings["spp"])
    return folder, rows, seeds, policy


def measure(runs, key):
    scene, backend = key
    rows = [rows[key] for _, rows, _, _ in runs]
    result = dict(id=scene, backend=backend, outcomes=[r["status"] for r in rows])
    if any(not r.get("metrics", {}).get("combined") for r in rows):
        return dict(result, unavailable="missing comparison")
    if backend not in ("cpu", "cuda", "metal"):
        raise ValueError("unknown backend")
    identity = None
    totals = [0., 0., 0.]
    frames = []
    for (folder, _, seeds, policy), row in zip(runs, rows):
        if not re.fullmatch(r"[0-9]+-(none|shift|exposure|both)", row["folder"]):
            raise ValueError("invalid case folder")
        case = folder / row["folder"]
        meta = row["metadata"]
        if (meta["seed"], meta["spp"]) != (seeds[1], policy["reference_spp"]):
            raise ValueError(f"{scene}: reference settings mismatch")
        if hashlib.sha256((case / "scene.br").read_bytes()).hexdigest() != row["scene_sha256"]:
            raise ValueError(f"{scene}: changed export")
        contract = (row["input_sha256"], row.get("sidecar_sha256"), row["scene_sha256"], row["renderer_sha256"],
                    meta["build"], meta.get("view_layer"), meta.get("camera"), meta.get("mutations"),
                    row.get("ingestion", {}).get("package_id"))
        if identity is None:
            identity = contract
        if identity != contract:
            return dict(result, unavailable="input, export, package, renderer or Blender context changed")
        shape, b = read(case / (backend + ".pfm"))
        reference_shape, c = read(case / "cycles.pfm")
        if shape != reference_shape or shape != (meta["width"], meta["height"]) or (frames and shape != frames[0]["shape"]):
            raise ValueError(f"{scene}: image dimensions changed")
        mse = math.fsum((x-y)**2 for x, y in zip(b, c)) / len(b)
        metric = row["metrics"]["combined"]
        if not math.isclose(math.sqrt(mse), metric["rmse"], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"{scene}: image disagrees with recorded error")
        frames.append(dict(shape=shape, rmse=math.sqrt(mse), margin=metric["limit"] - math.sqrt(mse)))
        # Per-pixel Welford updates keep memory independent of the number of seed pairs.
        if len(frames) == 1:
            means = [array("d", b), array("d", c), array("d", (x-y for x, y in zip(b, c)))]
        else:
            for k, values in enumerate((b, c, (x-y for x, y in zip(b, c)))):
                mean = means[k]
                for i, x in enumerate(values):
                    delta = x - mean[i]
                    mean[i] += delta / len(frames)
                    totals[k] += delta * (x - mean[i])
    vb, vc, vd = (v / ((len(frames)-1) * len(means[0])) for v in totals)
    # Mean cross-product of distinct residuals. Retain negative estimates near zero.
    bias2 = math.fsum(f["rmse"]**2 for f in frames) / len(frames) - vd
    return dict(result, frames=frames, candidate_variance=vb, reference_variance=vc,
                residual_variance=vd, signed_bias_squared=bias2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        runs = [load(folder) for folder in args.runs]
        if len(runs) < 2:
            raise ValueError("need at least two independent runs")
        seeds = [seed for _, _, pair, _ in runs for seed in pair]
        if len(set(seeds)) != len(seeds):
            raise ValueError("use distinct candidate and reference seeds across all runs")
        _, rows, _, policy = runs[0]
        if any(p != policy or other.keys() != rows.keys() for _, other, _, p in runs):
            raise ValueError("run policies or scene/backend sets differ")
        data = [measure(runs, key) for key in rows]
        print(json.dumps(dict(diagnostic=True, settings=policy, seeds=[r[2] for r in runs], results=data),
                         allow_nan=False, indent=2))
        return int(any("unavailable" in r for r in data))
    except (ValueError, KeyError, TypeError, OSError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
