#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Explore whether a corpus difference survives a change of seeds, from two sweeps with independent seeds.

  python3 tools/corpus_bias.py SWEEP_A SWEEP_B [--backend cpu] [--json out.json]

A sweep is a scene matrix folder (a br test run in build/test-runs, a build/corpus/runs/matrix-* folder, or an
older matrix whose report lists its runs), a single run folder, or a text file naming run folders one per line. The two sweeps must use disjoint sets of candidate and
reference seeds and otherwise equal render settings. Each scene/backend must appear once per sweep at most.
Mutations depend on the seed and cannot be paired. Kept images are enough, so --compact runs work.

For a scene and backend with images in both sweeps, d1 = candidate1 - reference1 and d2 = candidate2 - reference2
share no sampling noise, so the mean of d1 d2 over the image estimates the squared error that more samples would
not remove. It can be negative near zero. The band is that mean plus and minus --z standard errors taken across
pixels. Pixels are neither independent nor identically distributed, and one pair of seed pairs says nothing about
seed-to-seed scatter, so the band is a screening device and not a confidence interval. Every label is exploratory:
it ranks rows for a higher-sample or many-seed study and proves neither convergence nor that no fix is needed.

  bias-above-limit   a failing row whose whole band exceeds the larger of its two limits
  bias-below-limit   a failing row whose whole band is under the smaller of its two limits
  bias-detected      a passing row whose band excludes zero and whose estimate is at least --relative of the
                     reference RMS
  no-bias-detected   a passing row whose whole band is under --relative of the reference RMS
  ambiguous          anything else, with a reason: the band straddles the threshold, the image has one pixel, or
                     a non-flat image is identical in both sweeps so shared noise cannot be excluded

A row is `unavailable` when an image is missing or unreadable, the four images differ in size, the two rows name
different inputs, or a row's recorded seed is not its sweep's seed. Rows whose renderer binaries differ are kept
and flagged. This is a diagnostic. It changes no score, limit or status. Exit status 2 means unusable sweeps.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus_images import read  # noqa: E402

COMPARED = ("pass", "fail", "omission")
LABELS = ("bias-above-limit", "bias-below-limit", "bias-detected", "no-bias-detected", "ambiguous")


def sweep(path):
    """{(id, backend): (row, case folder)} and the settings of every run in the sweep."""
    path = Path(path)
    if path.is_file():
        runs = [Path(line.strip()) for line in path.read_text().splitlines() if line.strip()]
        runs = [r if r.is_absolute() or r.exists() else path.parent / r for r in runs]
    else:
        report = json.loads((path / "report.json").read_text())
        runs = [path.parent / name for name in report["runs"]] if "runs" in report else [path]
    if not runs:
        raise ValueError(f"{path}: no runs")
    rows, settings = {}, set()
    for run in runs:
        report = json.loads((run / "report.json").read_text())
        s = report["settings"]
        settings.add((s["seed"], s.get("reference_seed", s["seed"]), s["spp"], s.get("reference_spp", s["spp"]),
                      s["size"], s["depth"], s.get("aux", False)))
        for row in report["results"]:
            if row.get("mutation", s.get("mutation", "none")) != "none":
                raise ValueError(f"{run}: seed-dependent mutations cannot be paired")
            key = row["id"], row["backend"]
            if key in rows:
                raise ValueError(f"{run}: duplicate scene/backend {key}")
            rows[key] = (row, run / row["folder"].split("/")[-1])
    if len(settings) != 1:
        raise ValueError(f"{path}: runs with different settings: {sorted(settings)}")
    return rows, settings.pop()


def seeds(row, expected):
    """Refuse a row whose own record contradicts its sweep's candidate or reference seed."""
    candidate = re.search(r"--seed (\d+)", row.get("replay", ""))
    if candidate and int(candidate.group(1)) != expected[0]:
        raise ValueError(f"row replays candidate seed {candidate.group(1)}, its sweep says {expected[0]}")
    recorded = (row.get("metadata") or {}).get("seed")
    if recorded is not None and recorded != expected[1]:
        raise ValueError(f"reference was rendered with seed {recorded}, its sweep says {expected[1]}")


def measure(a, b, backend, seeds_a, seeds_b):
    (row1, folder1), (row2, folder2) = a, b
    seeds(row1, seeds_a)
    seeds(row2, seeds_b)
    inputs = [row.get("input_sha256") for row in (row1, row2)]
    if all(inputs) and inputs[0] != inputs[1]:
        raise ValueError("the two rows name different inputs")
    images = [read(folder / name) for folder in (folder1, folder2) for name in (backend + ".pfm", "cycles.pfm")]
    shapes = [shape for shape, _ in images]
    if len(set(shapes)) != 1:
        raise ValueError("image sizes differ: " + " ".join("%dx%d" % shape for shape in shapes))
    c1, r1, c2, r2 = (data for _, data in images)
    pixels = len(c1) // 3
    products = [sum((c1[i] - r1[i]) * (c2[i] - r2[i]) for i in range(3 * p, 3 * p + 3)) / 3 for p in range(pixels)]
    bias2 = math.fsum(products) / pixels
    spread = math.sqrt(math.fsum((x - bias2) ** 2 for x in products) / (pixels - 1) / pixels) if pixels > 1 else None
    power = math.fsum(x * y for x, y in zip(r1, r2)) / len(r1)
    mean_c, mean_r = math.fsum(c1) + math.fsum(c2), math.fsum(r1) + math.fsum(r2)
    # A flat image, such as a black reference, carries no sampling noise to share.
    same = [name for name, x, y in (("candidate", c1, c2), ("reference", r1, r2)) if x == y and min(x) != max(x)]
    renderers = [row.get("renderer_sha256") for row in (row1, row2)]
    return dict(estimate_rmse=math.sqrt(max(bias2, 0.)), signed_bias_squared=bias2, pixel_spread=spread,
                pixel_z=bias2 / spread if spread else None, pixels=pixels,
                reference_rms=math.sqrt(power) if power > 0 else None,
                relative=math.sqrt(max(bias2, 0.) / power) if power > 0 else None,
                brightness=mean_c / mean_r - 1 if mean_r > 0 else None,
                limits=[row1["metrics"]["combined"]["limit"], row2["metrics"]["combined"]["limit"]],
                rmse=[row1["metrics"]["combined"]["rmse"], row2["metrics"]["combined"]["rmse"]],
                identical=same, renderer_differs=bool(all(renderers) and renderers[0] != renderers[1]))


def label(entry, z, relative):
    """(label, reason). Every label is a screening result from one pair of seed pairs."""
    if entry["identical"]:
        return "ambiguous", "identical %s images in both sweeps: shared noise cannot be excluded" % " and ".join(
            entry["identical"])
    if entry["pixel_spread"] is None:
        return "ambiguous", "one pixel: no spread to judge the estimate against"
    bias2, band = entry["signed_bias_squared"], z * entry["pixel_spread"]
    # An omission takes precedence over the RGB verdict in a corpus report.
    if "fail" in entry["status"] or any(r > limit for r, limit in zip(entry["rmse"], entry["limits"])):
        if bias2 - band > max(entry["limits"]) ** 2:
            return "bias-above-limit", ""
        if bias2 + band < min(entry["limits"]) ** 2:
            return "bias-below-limit", ""
        return "ambiguous", "the band straddles the limit"
    if entry["reference_rms"] is None:
        return "ambiguous", "the reference has no measurable signal"
    floor = (relative * entry["reference_rms"]) ** 2
    if bias2 - band > 0 and bias2 >= floor:
        return "bias-detected", ""
    if bias2 + band < floor:
        return "no-bias-detected", ""
    return "ambiguous", "the band straddles --relative of the reference RMS"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--backend", action="append", choices=("cpu", "cuda", "metal"))
    parser.add_argument("--z", type=float, default=5., help="half-width of the band in pixel standard errors")
    parser.add_argument("--relative", type=float, default=.05, help="smallest estimate over reference RMS to report")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not (args.z > 0 and math.isfinite(args.z) and 0 < args.relative < math.inf):
        parser.error("--z and --relative must be positive and finite")
    try:
        (rows_a, set_a), (rows_b, set_b) = sweep(args.a), sweep(args.b)
        if set_a[2:] != set_b[2:]:
            raise ValueError(f"settings differ: {set_a[2:]} and {set_b[2:]}")
        if set(set_a[:2]) & set(set_b[:2]):
            raise ValueError("the candidate seed and the reference seed must not overlap across sweeps")
        results = []
        for key in sorted(rows_a):
            scene, backend = key
            if args.backend and backend not in args.backend:
                continue
            row = rows_a[key][0]
            status = [row["status"], rows_b[key][0]["status"] if key in rows_b else "absent"]
            entry = dict(id=scene, backend=backend, status=status)
            if all(s in COMPARED for s in status):
                try:
                    entry.update(measure(rows_a[key], rows_b[key], backend, set_a[:2], set_b[:2]))
                except (OSError, ValueError, KeyError, EOFError, TypeError) as exc:
                    entry["unavailable"] = str(exc)
                else:
                    entry["label"], entry["reason"] = label(entry, args.z, args.relative)
            results.append(entry)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    counts = {}
    for entry in results:
        name = entry["backend"] + "/" + entry.get("label", "unavailable" if "unavailable" in entry else "not compared")
        counts[name] = counts.get(name, 0) + 1
    note = ("exploratory: one pair of seed pairs. The band is --z pixel standard errors, not a seed-to-seed "
            "interval. No label proves convergence or that no fix is needed.")
    report = dict(diagnostic=True, exploratory=True, note=note, seeds=[set_a[:2], set_b[:2]], spp=set_a[2],
                  reference_spp=set_a[3], thresholds=dict(z=args.z, relative=args.relative), counts=counts,
                  renderer_differs=sum(1 for e in results if e.get("renderer_differs")), results=results)
    if args.json:
        args.json.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")
    print(note)

    def number(value, form, scale=1.):
        return form % (scale * value) if value is not None else "n/a"
    order = {name: i for i, name in enumerate(LABELS)}
    for entry in sorted((e for e in results if "label" in e),
                        key=lambda e: (order[e["label"]], -(e["relative"] or 0.), e["id"])):
        if entry["label"] == "no-bias-detected":
            continue
        print("%-16s %-5s %-58s estimate %.4f limits %.4f %.4f relative %6s pixel-z %6s brightness %7s%s%s" % (
            entry["label"], entry["backend"], entry["id"][-58:], entry["estimate_rmse"], *entry["limits"],
            number(entry["relative"], "%.1f%%", 100), number(entry["pixel_z"], "%.1f"),
            number(entry["brightness"], "%+.1f%%", 100), " renderer-differs" if entry["renderer_differs"] else "",
            " (" + entry["reason"] + ")" if entry["reason"] else ""))
    for entry in results:
        if "unavailable" in entry:
            print("%-16s %-5s %-58s %s" % ("unavailable", entry["backend"], entry["id"][-58:], entry["unavailable"]))
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
