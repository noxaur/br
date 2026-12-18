# SPDX-License-Identifier: MIT
"""Compare public float images. Local previews are never inputs to the metrics."""
from array import array
from collections import Counter
from html import escape
import json
import math
import struct
import sys
import zlib


def read(path):
    with path.open("rb") as stream:
        if stream.readline(32).strip() != b"PF":
            raise ValueError(f"{path.name}: expected RGB PFM")
        width, height = map(int, stream.readline(64).split())
        if not (0 < width <= 1024 and 0 < height <= 1024):
            raise ValueError("invalid or oversized image")
        if stream.readline(32).strip() != b"-1.0":
            raise ValueError("expected little-endian unit scale")
        data = array("f")
        data.frombytes(stream.read(width * height * 12))
        if len(data) != width * height * 3 or stream.read(1):
            raise ValueError("incorrect PFM length")
        if sys.byteorder != "little":
            data.byteswap()
        if not all(map(math.isfinite, data)):
            raise ValueError(f"{path.name}: nonfinite sample")
        return (width, height), data


def png(path, shape, pixels):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    def srgb(x):
        x = max(0, min(1, x))
        return round(255 * (12.92*x if x <= 0.0031308 else 1.055*x**(1/2.4) - 0.055))

    w, h = shape
    rgb = bytes(map(srgb, pixels))
    rows = b"".join(b"\0" + rgb[i*3*w:(i+1)*3*w] for i in reversed(range(h)))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def compare(reference, candidate, preview=False):
    shape, a = read(reference)
    actual, b = read(candidate)
    if shape != actual:
        raise ValueError(f"dimensions differ {shape} and {actual}")
    n = len(a)
    delta = [abs(x-y) for x, y in zip(a, b)]
    rms = math.sqrt(sum(x*x for x in a) / n)
    rmse = math.sqrt(sum(d*d for d in delta) / n)
    limit = .02 + .20*rms
    if preview:
        png(reference.with_suffix(".png"), shape, a)
        png(candidate.with_suffix(".png"), shape, b)
        png(candidate.with_suffix(".error.png"), shape, (4*d for d in delta))
    return dict(width=shape[0], height=shape[1], rmse=rmse, reference_rms=rms,
                mae=sum(delta)/n, maximum=max(delta), bias=(sum(b)-sum(a))/n,
                p95=sorted(delta)[math.ceil(.95*n)-1], limit=limit, within_limit=rmse <= limit)


def summary(rows):
    counts = Counter()
    problems = Counter()
    features = {}
    for row in rows:
        backend, status = row["backend"], row["status"]
        counts[backend + "/" + status] += 1
        group = features.setdefault(row["area"], Counter())
        group[status] += 1
        if status not in ("pass", "ok"):
            problems.update(set(row.get("omissions", [])) or [row["category"] + "/" + status])
    return dict(counts=counts, areas=features, priorities=problems.most_common())


def publish(folder, report):
    rows = report["results"]
    report["summary"] = summary(rows)
    temp = folder / "report.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(folder / "report.json")
    parts = ['''<!doctype html><meta charset=utf-8><title>br · corpus</title>
<style>body{background:#101722;color:#edf4ff;font:15px system-ui;margin:4vw}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #354152}
a{color:#9cdcff}img{width:96px;vertical-align:middle}small{display:block;color:#a6bdd2}
.pass{color:#6ce1ac}.fail,.error,.timeout{color:#ff9c85}.unsupported,.omission{color:#fac576}
input{background:#1d2d40;color:white;padding:10px;border:1px solid #506580;width:320px}
pre{white-space:pre-wrap;max-width:48em;overflow-wrap:anywhere}</style>
<h1>br / Scene conformance</h1><a href="report.json">Versioned evidence</a>''']
    settings = report["settings"]
    parts.append(f'<p>{escape(report["reference"])} · Cycles {settings["reference_spp"]} spp '
                 f'seed {settings["reference_seed"]} · br {settings["spp"]} spp seed {settings["seed"]}</p>')
    if "coverage" in report:
        c = report["coverage"]
        parts.append(f'<p>Blender sources indexed {c["indexed"]:,} / {c["planned"]:,} · '
                     f'{c["covered_bytes"]:,} / {c["decoded_bytes"]:,} decoded bytes accounted for</p>')
        if "original" in report:
            parts.append("<p>Original set · " + escape(" · ".join(
                f"{k} {v}" for k, v in report["original"]["counts"].items())) + "</p>")
        if report.get("skipped"):
            parts.append('<p class="unsupported">' + escape(report["skipped"]) + '</p>')
        if report.get("problems"):
            parts.append(f'<details class="error"><summary>{len(report["problems"])} blocking problems</summary>'
                         + '<pre>' + escape("\n".join(report["problems"])) + '</pre></details>')
    parts.append(f'<p>{len(rows)} of {report["planned"]} primary backend cases recorded · '
                 + escape(" · ".join(f"{k} {v}" for k, v in report["summary"]["counts"].items())) + "</p>")
    parts.append("<p>Most frequent blockers · " + escape(" · ".join(
        f"{k} ({v})" for k, v in report["summary"]["priorities"][:8])) + "</p>")
    parts.append('''<input placeholder="Filter scene, status, node or backend" oninput="
for (let r of document.querySelectorAll('tbody tr')) r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase())">
<table><thead><tr><th>Scene / area</th><th>Backend</th><th>Outcome</th><th>Linear RMSE / limit</th>
<th>Cycles · br · 4× absolute error</th></tr></thead><tbody>''')
    for r in rows:
        metric = r.get("metrics", {}).get("combined")
        score = f'{metric["rmse"]:.4g} / {metric["limit"]:.4g}' if metric else "—"
        pics = ""
        if metric:
            for name in ("cycles", r["backend"], r["backend"] + ".error"):
                src = escape(f'{r["folder"]}/{name}.png')
                pics += f'<a href="{src}"><img loading="lazy" src="{src}" alt="{escape(name)}"></a>'
        status = escape(r["status"])
        parts.append(f'<tr><td>{escape(r["id"])}<small>{escape(r["area"])}</small>'
                     f'<details><summary>Evidence and replay</summary><pre>{escape(json.dumps(r, indent=2))}'
                     f'</pre></details></td><td>{escape(r["backend"])}</td><td class="{status}">{status}'
                     f'<small>{escape(r.get("detail","")[:140])}</small></td><td>{score}</td><td>{pics}</td></tr>')
    (folder / "index.html").write_text("\n".join(parts) + "</tbody></table>")
