# SPDX-License-Identifier: MIT
"""Summarize the two-seed CPU screen or remeasure a fixed-reference CPU replay."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from corpus_images import read


def screen(report):
    rows = [r for r in report["results"] if r["backend"] == "cpu" and "absent" not in r["status"]]
    rows.sort(key=lambda r: (r["label"] != "bias-above-limit", "fail" not in r["status"], r["id"]))
    print("id\tscreen\trms\trelative_rmse_a\trelative_rmse_b\trelative_estimate\tbrightness\tstatus_a\tstatus_b")
    for row in rows:
        # Recover each sweep's RMS separately from its recorded limit.
        relative = [error * .2 / (limit - .02) if limit > .02 else None
                    for error, limit in zip(row["rmse"], row["limits"])]
        values = [row["reference_rms"], *relative, row["relative"], row["brightness"]]
        print(row["id"], row["label"], *("NA" if x is None else f"{x:.8g}" for x in values), *row["status"], sep="\t")


def series(case, shape, ref, seeds):
    frames = []
    for seed in seeds:
        path = case / ("cpu.pfm" if seed == 237 else f"{seed}.pfm")
        dims, values = read(path)
        if dims != shape:
            raise ValueError("different image shapes")
        frames.append(values)
    errors = [math.sqrt(fmean((x-y)**2 for x, y in zip(frame, ref))) for frame in frames]
    mean = list(map(fmean, zip(*frames)))
    squares = [(x-y)**2 for x, y in zip(mean, ref)]
    pixels = [sum(squares[i:i+3]) for i in range(0, len(squares), 3)]
    means = list(map(fmean, frames))
    # For a fixed reference, variance of the candidate mean image accounts
    # for only the candidate's contribution to sampling error.
    scatter = None
    if len(frames) > 1:
        scatter = math.sqrt(max(0, fmean(x*x for x in errors) - fmean(squares)) / (len(frames)-1))
    return dict(seeds=list(seeds), rmse=errors, candidate_means=means,
                brightness_se=stdev(means)/math.sqrt(len(means)) if len(means) > 1 else None,
                mean_image_noise_rms=scatter,
                mean_image_rmse=math.sqrt(fmean(squares)),
                worst_pixel_share=max(pixels)/sum(pixels) if sum(pixels) else None)


def paired_suns(case, shape, ref, draws):
    seeds = [9631, *range(19631, 26000, 1000)]
    references = [ref]
    for seed in seeds[1:]:
        dims, values = read(case / f"cycles-{seed}.pfm")
        if dims != shape:
            raise ValueError("different reference shapes")
        references.append(values)
    means = list(map(fmean, references))
    changes = [x-y for x, y in zip(draws["candidate_means"], means)]
    average = list(map(fmean, zip(*references)))
    stats = series(case, shape, average, draws["seeds"])
    return dict(reference_seeds=seeds, reference_means=means,
                brightness=fmean(changes)/fmean(means),
                difference_se=stdev(changes)/math.sqrt(len(changes)),
                mean_image_rmse=stats["mean_image_rmse"],
                worst_pixel_share=stats["worst_pixel_share"])


def replay(run):
    report = json.loads((run / "report.json").read_text())
    s = report["settings"]
    if (s["size"], s["depth"], s["seed"], s["spp"], s["reference_seed"], s["reference_spp"]) != (
            64, 9, 237, 32, 9631, 2048):
        raise ValueError("unexpected replay settings")
    for row in report["results"]:
        if row["backend"] != "cpu":
            continue
        if not row["folder"].removesuffix("-none").isdigit() or not row["folder"].endswith("-none"):
            raise ValueError("expected an unmutated case directory")
        case = run / row["folder"]
        if not row.get("metrics", {}).get("combined"):
            raise ValueError(f"{row['id']}: {row['status']} {row['detail']}")
        meta = row["metadata"]
        if (meta["seed"], meta["spp"], meta["build"]) != (9631, 2048, "02f0899d78e3"):
            raise ValueError("unexpected reference")
        shape, ref = read(case / "cycles.pfm")
        if shape != (meta["width"], meta["height"]) or meta["mutations"]:
            raise ValueError("unexpected image dimensions or mutation")
        low = range(237, 8000, 1000)
        seeds = low if any((case / f"{i}.pfm").exists() for i in low[1:]) else [237]
        draws = series(case, shape, ref, seeds)
        metric = row["metrics"]["combined"]
        if not math.isclose(draws["rmse"][0], metric["rmse"], abs_tol=1e-12):
            raise ValueError("image disagrees with report")
        high = range(10237, 18000, 1000)
        extra = {}
        if any((case / f"{i}.pfm").exists() for i in high):
            extra["spp2048"] = series(case, shape, ref, high)
            if (case / "cycles-19631.pfm").exists():
                extra["paired"] = paired_suns(case, shape, ref, extra["spp2048"])
        yield dict(id=row["id"], status=row["status"], ingest=s["ingest"],
                   renderer=row["renderer_sha256"], export=row["scene_sha256"],
                   reference=hashlib.sha256((case / "cycles.pfm").read_bytes()).hexdigest(),
                   rms=metric["reference_rms"], limit=metric["limit"], reference_mean=fmean(ref),
                   spp32=draws, **extra)


def rescore(archives, runs):
    from corpus_bias import seeds, sweep
    from corpus_images import compare

    a, b = map(sweep, archives)
    if (a[1], b[1]) != ((237, 237, 32, 32, 64, 9, False), (1237, 9631, 32, 32, 64, 9, False)):
        raise ValueError("unexpected historical settings")
    records = {}
    renderers = set()
    for run in runs:
        doc = json.loads((run / "report.json").read_text())
        current = {r["id"]: r for r in doc["results"] if r["backend"] == "cpu"}
        for result in replay(run):
            renderers.add(result["renderer"])
            scene = result["id"]
            if scene in records:
                raise ValueError(f"duplicate input: {scene}")
            row = current[scene]
            reference = run / row["folder"] / "cycles.pfm"
            errors = []
            for backend in ("cpu", "cuda"):
                for rows, settings in (a, b):
                    old, case = rows[scene, backend]
                    seeds(old, settings[:2])
                    if (old["input_sha256"] != row["input_sha256"] or
                            old.get("sidecar_sha256", {}) != row.get("sidecar_sha256", {})):
                        raise ValueError(f"source or sidecars differ: {scene}")
                    for field in ("build", "camera", "frame", "view_layer", "pixel_filter", "cycles_max_bounces",
                                  "transparent", "working_space", "mutations"):
                        if old["metadata"][field] != row["metadata"][field]:
                            raise ValueError(f"{field} differs: {scene}")
                    errors.append(compare(reference, case / (backend + ".pfm"))["rmse"])
            records[scene] = [result["status"], int(result["ingest"]), *errors, result["spp32"]["rmse"][0],
                              result["limit"], result["spp32"]["candidate_means"][0], result["reference_mean"],
                              result["export"], result["reference"]]
    if len(renderers) != 1:
        raise ValueError("expected a single follow-up CPU binary")
    print("id\tstatus\tingest\told_a_rmse\told_b_rmse\tcuda_a_rmse\tcuda_b_rmse\trmse\tlimit\tmean_br\tmean_cycles"
          "\texport_sha256\treference_sha256")
    for scene, values in sorted(records.items()):
        print(scene, *(f"{x:.9g}" if isinstance(x, float) else x for x in values), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="one corpus_bias JSON or CPU run directories")
    parser.add_argument("--rescore", nargs=2, type=Path, metavar=("A", "B"), help="rescore archived sweeps")
    args = parser.parse_args()
    if args.rescore:
        rescore(args.rescore, args.inputs)
    elif len(args.inputs) == 1 and args.inputs[0].is_file():
        screen(json.loads(args.inputs[0].read_text()))
    else:
        for folder in args.inputs:
            for result in replay(folder):
                print(json.dumps(result, allow_nan=False))
