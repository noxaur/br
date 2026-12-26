# SPDX-License-Identifier: MIT
"""Offline conformance runs. Use corpus_catalog.py list and fetch to populate the cache.

  python3 tools/corpus.py run --expanded --backend cpu --backend metal     everything on this machine
  python3 tools/corpus.py run --expanded --farm --backend cuda --backend cpu --backend metal
  python3 tools/corpus.py run --pilot --farm --plan                        what would be sent, to whom
  python3 tools/corpus.py agree RUN_A RUN_B --pair cpu:cuda                compare two finished runs

With --farm, trusted workers export each scene in Blender, render its Cycles reference and render cpu and
cuda (tools/corpus_farm.py says exactly what may leave this machine). Metal uses the returned scene and
reference locally unless --farm-metal sends the entire job to a Mac. Without --farm nothing is sent anywhere.
Every row keeps a replay command that reproduces it on one machine, and its provenance names the host of each stage.
--memory-mib and --disk-reserve-mib set the per-step safety limits (tools/corpus_host.py); the defaults
follow the host that runs the step.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import time

import check
import hrid
import corpus_host as host
from corpus_catalog import CatalogError, catalog, families, fetch, verified_dependency
from corpus_images import compare, publish

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "build/corpus"
BRIDGE = ROOT / "tools/blender/corpus.py"
AREAS = {
    "camera-film": "camera denoise denoise_animation motion_blur render_layer",
    "geometry": "mesh attributes displacement hair gsplat pointcloud instancing",
    "transport": "integrator guiding transparency shadow shadow_catcher",
    "lighting": "light light_group light_linking lighting_nodes",
    "media": "openvdb volume",
    "materials": "bsdf shader principled_bsdf sss",
    "textures": "texture image_colorspace image_data_types image_mapping image_mipmap image_texture_limit",
}
BACKENDS = ("cpu", "metal", "cuda")
ERRORS = (OSError, ValueError, EOFError, CatalogError, subprocess.SubprocessError)
MUTATIONS = ("none", "shift", "exposure", "both")
# Per-step safety limits, set from the command line in main().
GUARD = dict(memory=4 << 20, how="4 GiB default", disk=2 << 30)
# Peak resident memory and wall time of the latest execute(), for the row's resources.
LAST = {}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def limits():
    # Keep crash dumps, large exports and runaway processes off the host.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
    # The cap covers every file, also the user's Metal shader cache, which outgrows it. Ignored, SIGXFSZ turns a
    # write past the cap into an EFBIG error: Metal skips that cache entry and renders, while an output over the
    # cap still fails the step ("write failed") and stays within the cap.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)


def check_cancelled(ticket):
    if ticket and ticket[1].exists():
        raise SystemExit(130)


def execute(cmd, folder, log, timeout, ticket=None):
    check_cancelled(ticket)
    env = {k: os.environ[k] for k in ("PATH", "LANG", "SYSTEMROOT", "CUDA_VISIBLE_DEVICES", "WSL_INTEROP",
                                      "WSL_DISTRO_NAME") if k in os.environ}
    env.update(HOME=str(folder), TMPDIR=str(folder), PYTHONNOUSERSITE="1", BLENDER_USER_CONFIG=str(folder / "config"))
    start = time.monotonic()
    deadline = start + timeout
    peak = foreign = polled = 0
    (folder / host.PIDFILE).unlink(missing_ok=True)
    with (folder / log).open("w") as out:
        cmd = list(map(str, cmd))
        print(shlex.join(cmd), file=out, flush=True)
        with subprocess.Popen(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=out,
                              stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=limits) as p:
            try:
                while True:
                    try:
                        check_cancelled(ticket)
                        code = p.wait(timeout=.5)
                        check_cancelled(ticket)
                        return ("error", f"exit {code}, see {log}") if code else ("ok", "")
                    except subprocess.TimeoutExpired:
                        now = time.monotonic()
                        if now >= deadline:
                            return "timeout", f"{log} exceeded {timeout}s"
                        if now - polled >= 2:  # a Windows Blender is outside this process table
                            foreign, polled = host.windows_rss(folder), now
                        usage = (host.tree_rss(p.pid) or 0) + foreign
                        peak = max(peak, usage)
                        problem = host.over_limit(usage, GUARD["memory"], GUARD["how"], log)
                        if problem:
                            return "error", problem
                        free = shutil.disk_usage(folder).free
                        if free < GUARD["disk"]:
                            return "error", (f"disk reserve: {free >> 20} MiB free for {folder.parent}, below the "
                                             f"{GUARD['disk'] >> 20} MiB reserve; free space or lower "
                                             f"--disk-reserve-mib")
            finally:
                LAST.clear()
                LAST.update(peak_rss_mib=peak >> 10, seconds=round(time.monotonic() - start, 2))
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)  # a Windows Blender dies with its launcher


def measured(row, name):
    row.setdefault("resources", {})[name] = dict(LAST)


def here():
    return platform.node() or "localhost"


def base_row(item, folder, mutation):
    return dict(id=item["id"], category=item["category"], revision=item["revision"],
                area=next((k for k, cats in AREAS.items() if item["category"] in cats.split()), "mixed"),
                folder=folder, mutation=mutation, stage="cache")


def score(row):
    """The outcome of a compared row: the RGB threshold first, then any feature the export left out."""
    row["status"] = "pass" if row["metrics"]["combined"]["within_limit"] else "fail"
    if row.get("omissions"):
        row.update(status="omission", detail=", ".join(row["omissions"]))
    return row


def native(path, item, budget):
    # A config is data only. In particular do not honor output paths or batch settings.
    keys = ("scene.file", "film.width", "film.height", "renderengine.type", "sampler.type")
    config = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and (key.strip() in keys or re.fullmatch(r"film\.imagepipelines?[.\d]+type", key.strip())):
            config[key.strip()] = value.strip().strip('"')
    # Inspect verified SDL inputs without interpreting arbitrary include/output directives.
    scene = Path(item["path"]).parent / config.get("scene.file", "scene.scn")
    try:
        source = verified_dependency(item, scene, min(budget, 8 << 20))
        config["scene_sha256"] = digest(source)
        features, meshes = set(), set()
        for line in source.read_text().splitlines():
            key, sep, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"')
            if not sep or not key.startswith("scene."):
                continue
            if key.endswith(".type"):
                features.add(key.split(".")[1] + "/" + value)
            elif key.endswith(".ply"):
                meshes.add(scene.parent / value)
            elif key.startswith("scene.camera."):
                config[key] = value
        config["features"] = sorted(features)
        config["meshes"] = {}
        budget -= source.stat().st_size
        for mesh in sorted(meshes):
            file = verified_dependency(item, mesh, budget)
            budget -= file.stat().st_size
            config["meshes"][str(mesh)] = digest(file)
    except CatalogError as exc:
        if "offline cache miss" not in str(exc):
            raise
        config["missing"] = str(exc)
    return dict(status="unsupported", stage="semantic-equivalence", native=config,
                detail="Native LuxCore SDL needs matched camera, materials, lighting and linear film")


def omission_groups(issues):
    groups = set()
    for issue in issues:
        if issue["status"] == "unsupported":
            groups.add(issue["feature"])
        elif issue["status"] == "warning":
            detail = issue["detail"]
            node = re.search(r"unsupported shader node (\w+)", detail)
            if "Generated coordinates require matching mesh topology" in detail:
                groups.add("generated-coordinates/topology")
            elif "Color Ramp" in detail:
                groups.add("color-ramp")
            elif "to Shader conversion" in detail:
                groups.add("implicit-shader-conversion")
            elif "volume-only" in detail:
                groups.add("volume-only")
            elif node:
                groups.add("node/" + node[1])
            else:
                groups.add(next((tag for tag in ("material", "camera", "volume", "world", "light", "mesh", "texture")
                                 if detail.lower().startswith(tag)), "export-warning"))
    return sorted(groups)


def prepare(args, item, folder, mutation, ticket=None):
    row = base_row(item, folder.name, mutation)
    row["provenance"] = dict(route="local", stages={"cache": here()})
    try:
        path = fetch(item["id"], offline=True, max_bytes=args.max_mib << 20)
        row["input_sha256"] = digest(path)
        if item["kind"] == "cfg":
            row.update(native(path, item, (args.max_mib << 20) - path.stat().st_size))
            return row
        blender = check.blender_cli()
        if not blender:
            return dict(row, status="skipped", detail="Blender unavailable")
        # Git scenes see only verified candidates, never arbitrary files from another run.
        root = path.parent
        if item["kind"] != "archive":
            root = folder / "inputs"
            source = path
            path = root / item["path"]
            path.parent.mkdir(parents=True)
            shutil.copyfile(source, path)
            left = (args.max_mib << 20) - source.stat().st_size
            for relative in item["dependencies"]:
                if (LOCAL / "cache" / item["family"] / relative).exists():
                    sidecar = verified_dependency(item, relative, left)
                    left -= sidecar.stat().st_size
                    target = root / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(sidecar, target)
                    row.setdefault("sidecar_sha256", {})[relative] = digest(target)
        if args.ingest:
            row["stage"] = "ingestion"
            package = folder / "package"
            # A worker may use a native Blender for exact replay and keep its
            # existing Cycles installation for the reference and export.
            evaluator = os.environ.get("BR_INGEST_BLENDER") or blender
            status, detail = execute([sys.executable, ROOT / "tools/ingest.py", "capture", path, package,
                                      "--root", root, "--blender", evaluator, "--timeout", args.timeout],
                                     folder, "ingestion.log", args.timeout, ticket)
            measured(row, "ingestion")
            if status != "ok":
                return dict(row, status=status, detail=detail)
            manifest = json.loads((package / "manifest.json").read_text())
            relative = path.relative_to(root)
            root = package / "source"
            path = root / relative
            if not manifest["complete"] or manifest["source"]["sha256"] != row["input_sha256"] or (
                    digest(path) != row["input_sha256"]):
                return dict(row, status="error", detail="ingestion did not reproduce the pinned input exactly")
            replay = manifest["snapshot"]["replay_match"]
            row["ingestion"] = dict(package_id=manifest["package_id"], replay=replay,
                                    source_sha256=row["input_sha256"], rendering="not claimed")
            row["ingestion"]["blender"] = manifest["blender"]
            if evaluator != blender:
                build = manifest["blender"]["build_hash"]
                if not re.fullmatch(r"[0-9a-f]{12,40}", build) or not families()["blender"]["revision"].startswith(build):
                    return dict(row, status="error", detail="ingestion Blender differs from the pinned build")
            if manifest.get("serialized"):
                row["ingestion"]["serialized"] = manifest["serialized"]
            row["provenance"]["stages"]["ingestion"] = here()
            if replay != "exact":
                detail = next((d["detail"] for d in manifest["diagnostics"] if d["code"] == "replay_tolerance"),
                              f"evaluated replay was {replay}")
                return dict(row, status="error", detail=f"Source bytes verified. {detail}")
        cmd = [blender, "-b", "--factory-startup", "--disable-autoexec", "--offline-mode", "-t", "4",
               "--python-exit-code", "1", "--python", BRIDGE, "--", path, folder, "--root", root,
               "--size", args.size, "--spp", args.reference_spp, "--depth", args.depth, "--seed", args.reference_seed,
               "--mutation-seed", args.seed,
               "--mutation", mutation]
        if args.aux:
            cmd.append("--aux")
        if args.action != "run":
            cmd.append("--preflight" if args.action == "preflight" else "--export-only")
        if args.baseline and item["family"] == "blender" and item["reference"]:
            try:
                baseline = fetch(item["id"], reference=True, offline=True, max_bytes=args.max_mib << 20)
                cmd.extend(["--baseline", baseline])
                row["baseline_sha256"] = digest(baseline)
            except CatalogError as exc:
                row["baseline"] = dict(status="skipped", detail=str(exc))
        row["stage"] = "blender"
        row["provenance"]["stages"]["blender"] = here()
        status, detail = execute(cmd, folder, "blender.log", args.timeout, ticket)
        measured(row, "blender")
        row.update(status=status, detail=detail)
        meta = folder / "metadata.json"
        if status == "timeout" or (status != "ok" and not meta.exists()):
            return row
        info = json.loads(meta.read_text())
        row["metadata"] = info
        if status == "ok" or info["status"] != "ok":
            row.update(status=info["status"], stage=info["stage"], detail=info.get("detail", ""))
        if row["status"] == "missing_dependency":
            row.update(status="skipped", omissions=["missing-dependency"])
        if (folder / "scene.br").is_file():
            row["scene_sha256"] = digest(folder / "scene.br")
        if (folder / "compatibility.json").exists():
            report = json.loads((folder / "compatibility.json").read_text())
            row["issues"] = report["issues"]
            for i in range(1, len(info.get("outputs", []))):
                extra = folder / f"output-{i}" / "compatibility.json"
                if extra.exists():
                    row["issues"].extend(json.loads(extra.read_text())["issues"])
            row["omissions"] = omission_groups(row["issues"])
        if "NodeUndefined" in info["features"]:
            row.setdefault("omissions", []).append("undefined-node")
        if item["family"] == "luxcore":
            row["interpretation"] = "Blender fallback evaluated by Cycles only, no native LuxCore score"
        if "baseline" in info:
            row["baseline"] = info["baseline"]
            if info["baseline"]["status"] == "ok":
                row["baseline"]["display_metrics"] = compare(folder / "baseline.pfm", folder / "cycles-display.pfm")
    except ERRORS as exc:
        row.update(status="skipped" if isinstance(exc, CatalogError) and "offline cache miss" in str(exc) else "error",
                   detail=str(exc))
    finally:
        if (folder / "inputs").is_dir():
            shutil.rmtree(folder / "inputs")
    return row


def bake_margin(output, coverage, bake):
    """Extend rendered UV texels, preserving the normal-map clear value.

    Coverage is rendered separately because black is a valid baked value.
    The eight-neighbour frontier approximates adjacent-face margins at seams.
    """
    from corpus_images import read
    from array import array
    shape, rgb = read(output)
    size, mask = read(coverage)
    if shape != size:
        raise ValueError("UV coverage dimensions differ")
    w, h = shape
    covered = {i for i, a in enumerate(mask[::3]) if a > 0}
    frontier = covered.copy()
    for _ in range(bake["margin"]):
        pending = {}
        for i in sorted(frontier):
            x, y = i % w, i // w
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    j = i + dy*w + dx
                    if 0 <= x+dx < w and 0 <= y+dy < h and j not in covered:
                        pending.setdefault(j, []).append(i)
        if not pending:
            break
        for j, sources in pending.items():
            for c in range(3):
                rgb[3*j+c] = sum(rgb[3*i+c] for i in sources)/len(sources)
        frontier = set(pending)
        covered.update(frontier)
    if bake["kind"] == "NORMAL" and bake["normal_space"] == "TANGENT":
        for i in range(w*h):
            if i not in covered:
                rgb[3*i:3*i+3] = array("f", [.5, .5, 1.])
    if sys.byteorder != "little":
        rgb.byteswap()
    output.write_bytes(f"PF\n{w} {h}\n-1.0\n".encode() + rgb.tobytes())


def render(args, folder, base, backend):
    row = dict(base, backend=backend)
    for key in ("provenance", "resources"):  # per backend, never shared between rows
        if key in row:
            row[key] = json.loads(json.dumps(row[key]))
    replay = ["python3", "tools/corpus.py", args.action, row["id"], *(["--backend", backend] if args.action == "run" else []),
              "--size", args.size, "--spp", args.spp, "--seed", args.seed, "--depth", args.depth,
              "--timeout", args.timeout, "--mutation", row["mutation"], "--max-mib", args.max_mib,
              *(["--memory-mib", args.memory_mib] if args.memory_mib else [])]
    if args.ingest:
        replay.append("--ingest")
    if args.reference_seed != args.seed or args.reference_spp != args.spp:
        replay.extend(["--reference-seed", args.reference_seed, "--reference-spp", args.reference_spp])
    row["replay"] = shlex.join(list(map(str, replay)) + (["--baseline"] if args.baseline else [])
                               + (["--aux"] if args.aux else []))
    if row["status"] != "ok" or args.action != "run":
        return row
    exe = ROOT / ("build/br" + ("" if backend == "cpu" else "-" + backend))
    row.update(stage="render", metrics={})
    row.setdefault("provenance", dict(route="local", stages={}))["stages"]["render"] = here()
    if not exe.is_file():
        return dict(row, status="skipped", detail=f"missing {exe.name}")
    try:
        row["renderer_sha256"] = digest(exe)
        meta = row["metadata"]
        channels = ["combined"] + (["alpha", "depth", "normal"] if args.aux else [])
        outputs = meta.get("outputs", [{}])
        row["outputs"] = []
        with (check.queued("gpu") if backend != "cpu" else nullcontext()) as ticket:
            for i, target in enumerate(outputs):
                directory = folder / f"output-{i}" if i else folder
                metrics = {}
                row["outputs"].append(dict(target, metrics=metrics, scene_sha256=digest(directory / "scene.br")))
                for channel in channels:
                    suffix = "" if channel == "combined" else "-" + channel
                    output = directory / (backend + suffix + ".pfm")
                    cmd = [exe, "--pass", channel]
                    if meta.get("transparent"):
                        cmd.append("--transparent")
                    cmd.extend(["scene.br", output.name, meta["width"], meta["height"], args.spp, args.depth, args.seed])
                    row["stage"] = "render/" + channel
                    status, detail = execute(cmd, directory, backend + suffix + ".log", args.timeout, ticket)
                    measured(row, backend + suffix)
                    if status != "ok":
                        return dict(row, status=status, detail=detail)
                    if "bake" in meta:
                        coverage = directory / (backend + "-coverage.pfm")
                        mask_cmd = [exe, "--pass", "alpha", "--transparent", "scene.br", coverage.name,
                                    meta["width"], meta["height"], args.spp, args.depth, args.seed]
                        status, detail = execute(mask_cmd, directory, backend + "-coverage.log", args.timeout, ticket)
                        if status != "ok":
                            return dict(row, status=status, detail=detail)
                        shutil.copyfile(output, directory / (backend + "-unextended.pfm"))
                        bake_margin(output, coverage, meta["bake"])
                    row["stage"] = "compare/" + channel
                    metrics[channel] = compare(directory / ("cycles" + suffix + ".pfm"), output, not suffix)
                    check_cancelled(ticket)
        # Keep the original single-output interface. The least successful
        # Combined comparison represents the job, with every result retained.
        row["metrics"] = max((o["metrics"] for o in row["outputs"]),
                             key=lambda m: m["combined"]["rmse"] / m["combined"]["limit"])
        row["stage"] = "compare"
        score(row)
    except ERRORS as exc:
        row.update(status="error", detail=str(exc))
    return row


def agree(args):
    """Compare two finished runs row by row.

    Exit status 1 when the settings differ, nothing could be compared, or an outcome differs on a scene whose
    two Cycles references agree within the RGB criterion. Where the references themselves disagree, for example
    32 spp noise from two machines, a different outcome is listed with reference_noise and does not fail.
    """
    runs = []
    for folder in (args.run_a, args.run_b):
        report = json.loads((folder / "report.json").read_text())
        if report.get("schema") != 1:
            raise ValueError(f"{folder}: unknown report schema")
        runs.append((folder, report, {(r["id"], r["mutation"], r["backend"]): r for r in report["results"]}))
    (fa, ra, a), (fb, rb, b) = runs
    for report in (ra, rb):
        report["settings"].setdefault("ingest", False)
        for key in ("seed", "spp"):
            report["settings"].setdefault("reference_" + key, report["settings"].get(key))
    keys = ("seed", "size", "spp", "depth", "mutation", "aux", "reference_seed", "reference_spp", "ingest")
    settings = {k: (ra["settings"].get(k), rb["settings"].get(k)) for k in keys
                if ra["settings"].get(k) != rb["settings"].get(k)}
    pairs = [tuple(p.split(":")) for p in args.pair] or [
        (x, x) for x in dict.fromkeys(k[2] for k in a) if any(k[2] == x for k in b)]
    sources = sorted(k for k in set(ra.get("source_sha256", {})) | set(rb.get("source_sha256", {}))
                     if ra.get("source_sha256", {}).get(k) != rb.get("source_sha256", {}).get(k))
    # The two runs' Cycles references for the same scene, against the ordinary RGB criterion.
    compared, identical, worst, noisy = 0, 0, 0.0, {}
    for key, mutation in dict.fromkeys(k[:2] for k in a):
        cases = [next((f / r["folder"] / "cycles.pfm" for k, r in rows.items() if k[:2] == (key, mutation)), None)
                 for f, rows in ((fa, a), (fb, b))]
        if not all(c and c.is_file() for c in cases):
            continue
        metrics = compare(*cases)
        compared += 1
        identical += digest(cases[0]) == digest(cases[1])
        worst = max(worst, metrics["rmse"])
        if not metrics["within_limit"]:
            noisy[key, mutation] = dict(id=key, mutation=mutation, rmse=metrics["rmse"], limit=metrics["limit"])
    out = dict(schema=1, runs=[str(fa), str(fb)], settings_differ=settings, sources_differ=sources, pairs=[],
               references=dict(compared=compared, identical=identical, worst_rmse=worst,
                               outside_limit=list(noisy.values())))
    failed = bool(settings)
    for left, right in pairs:
        same, differ, absent = 0, [], 0
        for (key, mutation, backend), row in a.items():
            other = b.get((key, mutation, right))
            if backend != left:
                continue
            if other is None:
                absent += 1
            elif row["status"] == other["status"] and row.get("omissions") == other.get("omissions"):
                same += 1
            else:
                rmse = [r.get("metrics", {}).get("combined", {}).get("rmse") for r in (row, other)]
                differ.append(dict(id=key, mutation=mutation, status=[row["status"], other["status"]], rmse=rmse,
                                   reference_noise=(key, mutation) in noisy,
                                   detail=[row.get("detail", "")[:120], other.get("detail", "")[:120]]))
        failed = failed or not (same or differ) or any(not d["reference_noise"] for d in differ)
        out["pairs"].append(dict(a=left, b=right, same=same, differ=differ, absent=absent))
    print(json.dumps(out, indent=2))
    return int(failed or not pairs)


def main():
    summary, _, rest = __doc__.partition("\n\n")
    parser = argparse.ArgumentParser(description=summary, epilog=rest,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    pair = sub.add_parser("compare", help="measure two matching scene-linear RGB PFM files")
    pair.add_argument("reference", type=Path)
    pair.add_argument("candidate", type=Path)
    both = sub.add_parser("agree", help="compare the outcomes and Cycles references of two finished runs")
    both.add_argument("run_a", type=Path)
    both.add_argument("run_b", type=Path)
    both.add_argument("--pair", action="append", default=[], metavar="A:B",
                      help="compare backend A of the first run with backend B of the second")
    for action in ("preflight", "export", "run"):
        p = sub.add_parser(action)
        p.add_argument("ids", nargs="*")
        selection = p.add_mutually_exclusive_group()
        selection.add_argument("--pilot", action="store_true")
        selection.add_argument("--expanded", action="store_true", help="run the 104-input compatibility set")
        selection.add_argument("--broad", action="store_true", help="all public compatibility scenes including the original 104")
        p.add_argument("-v", "--verbose", action="store_true", help="show every scene result")
        p.add_argument("--compact", action="store_true", help="keep images, logs, hashes and replays, discard temporary scene copies")
        p.add_argument("--queue-prepare", "--queue-prepare-cuda", action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--farm-metal", action="store_true", help="dispatch a Metal-only scene run to trusted Mac workers")
        p.add_argument("--backend", choices=BACKENDS, action="append")
        p.add_argument("--seed", type=int, default=237)
        p.add_argument("--reference-seed", type=int, help="Cycles only, defaults to --seed")
        p.add_argument("--reference-spp", type=int, help="Cycles only, defaults to --spp")
        p.add_argument("--size", type=int, default=64)
        p.add_argument("--spp", type=int, default=32)
        p.add_argument("--depth", type=int, default=9)
        p.add_argument("--timeout", type=int, default=90)
        p.add_argument("--max-mib", type=int, default=64)
        p.add_argument("--mutation", choices=MUTATIONS, default="none")
        p.add_argument("--reduce", action="store_true")
        p.add_argument("--aux", action="store_true")
        p.add_argument("--ingest", action="store_true", help="capture and replay each blend before rendering its packaged source")
        p.add_argument("--baseline", action="store_true")
        p.add_argument("--memory-mib", type=int, default=0,
                       help="stop a step whose process tree holds more (default: by host, see corpus_host.py)")
        p.add_argument("--disk-reserve-mib", type=int, default=2048, help="stop when less disk is free")
        p.add_argument("--farm", action="store_true", help="send pinned public scenes to trusted workers")
        p.add_argument("--device", action="append", default=[], metavar="NAME",
                       help="with --farm, use only these workers (repeatable)")
        p.add_argument("--farm-only", action="store_true", help="never fall back to this machine")
        p.add_argument("--plan", action="store_true", help="with --farm, print what would be sent and stop")
        p.add_argument("--farm-batch", type=int, default=4, metavar="N", help="scenes per farm job (default 4)")
        p.add_argument("--farm-wait", type=int, default=60, metavar="SECONDS",
                       help="with --farm, how long to keep asking when no worker answers (default 60)")
    args = parser.parse_args()
    if args.action in ("compare", "agree"):
        try:
            if args.action == "agree":
                if any(not re.fullmatch(r"[a-z]+:[a-z]+", p) for p in args.pair):
                    parser.error("--pair takes A:B, two backend names")
                return agree(args)
            metrics = compare(args.reference, args.candidate)
        except (*ERRORS, KeyError) as exc:
            parser.error(str(exc))
        print(json.dumps(metrics, indent=2))
        return int(not metrics["within_limit"])
    verbose = vars(args).pop("verbose")
    if args.farm_metal and (not args.farm or args.backend != ["metal"]):
        parser.error("--farm-metal requires --farm --backend metal alone")
    if args.reference_seed is None:
        args.reference_seed = args.seed
    if args.reference_spp is None:
        args.reference_spp = args.spp
    if not 0 <= args.reference_seed <= 2147483647 or not 1 <= args.reference_spp <= 65536:
        parser.error("reference seed must be 0..2147483647 and reference spp must be 1..65536")
    if args.reduce and args.mutation == "none":
        parser.error("--reduce needs a mutation")
    if args.action != "run" and (args.reduce or args.aux or args.baseline or args.backend or args.farm):
        parser.error("backend, reduction, auxiliary and PNG comparisons and --farm require run")
    if not (4 <= args.size <= 1024 and 1 <= args.spp <= 65536 and 1 <= args.depth <= 1024
            and 1 <= args.timeout <= 3600 and 0 <= args.seed <= 2147483647 and 1 <= args.max_mib <= 1024):
        parser.error("outside corpus limits, see docs/corpus.md")
    if args.memory_mib and not host.MIB_RANGE[0] <= args.memory_mib <= host.MIB_RANGE[1]:
        parser.error("--memory-mib takes whole MiB from %d to %d, or 0 for the host default" % host.MIB_RANGE)
    if not 64 <= args.disk_reserve_mib <= (1 << 20):
        parser.error("--disk-reserve-mib takes whole MiB from 64 to 1048576")
    if not args.farm and (args.device or args.farm_only or args.plan):
        parser.error("--device, --farm-only and --plan apply to --farm; without it nothing leaves this machine")
    try:
        GUARD["memory"], GUARD["how"] = host.memory_limit(args.memory_mib)
    except ValueError as exc:
        parser.error(str(exc))
    GUARD["disk"] = args.disk_reserve_mib << 20
    controller = check.role() == "controller"
    if controller and not args.farm:
        parser.error("this controller renders nothing itself; add --farm to send pinned public scenes to "
                     "trusted workers, or run on a renderer host")
    if args.broad:
        from corpus_catalog import broad_ids
        args.ids.extend(broad_ids())
    if args.pilot or args.expanded:
        selection = "expanded.txt" if args.expanded else "pilot.txt"
        args.ids.extend((ROOT / "corpus" / selection).read_text().splitlines())
    ids = list(dict.fromkeys(args.ids))
    items = catalog()
    if not ids or set(ids) - items.keys():
        parser.error("select --pilot or known scene IDs from tools/corpus_catalog.py list")
    backends = list(dict.fromkeys(args.backend or (["cpu", "cuda"] if args.farm else ["cpu"] if args.action == "run"
                                                   else ["blender"])))
    exporter = BRIDGE.with_name("export_blender.py")
    if not exporter.exists():
        exporter = ROOT / "tools/export_blender.py"
    farm = None
    if args.farm:
        import corpus_farm
        try:
            farm = corpus_farm.Farm(args, ids, items, backends, controller, sys.modules[__name__])
        except corpus_farm.FarmError as exc:
            parser.error(str(exc))
        if args.plan:
            print(json.dumps(farm.plan(), indent=2))
            return 0
    runs = LOCAL / "runs"
    if runs.resolve() != runs:
        parser.error("unsafe run directory")
    runs.mkdir(parents=True, exist_ok=True)
    batch = os.environ.get("BR_TEST_BATCH", "")
    prefix = f"run-batch{batch}-" if batch.isdecimal() else "run-"
    folder = hrid.directory(runs, prefix)
    print(folder, flush=True)
    report = dict(schema=1, planned=len(ids)*len(backends), results=[], settings=vars(args),
                  source_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                 [ROOT / "corpus/sources.json", BRIDGE, exporter, ROOT / "tools/volume_export.py", ROOT / "tools/osl_subset.py", ROOT / "tools/blender/uv_bake.py", Path(__file__).resolve(),
                                  ROOT / "tools/corpus_images.py", ROOT / "tools/corpus_catalog.py"]},
                  reference="fresh Cycles / linear RGB", criterion="RMSE <= 0.02 + 0.20 * reference RMS",
                  limits=dict(memory_mib=GUARD["memory"] >> 10, memory=GUARD["how"],
                              disk_reserve_mib=args.disk_reserve_mib, host=here()))

    if args.reference_seed != args.seed or args.reference_spp != args.spp:
        report["reference"] += " (independent settings diagnostic)"
        print(f"Diagnostic: Cycles {args.reference_spp} spp seed {args.reference_seed}, "
              f"br {args.spp} spp seed {args.seed}", flush=True)

    def trial(i, key, mutation, devices):
        case = folder / f"{i:04}-{mutation}"
        case.mkdir()
        if shutil.disk_usage(case).free < GUARD["disk"]:
            raise SystemExit("stopped before exhausting the disk reserve (--disk-reserve-mib)")
        with (check.queued("cpu") if args.queue_prepare else nullcontext()) as ticket:
            base = prepare(args, items[key], case, mutation, ticket)
            check_cancelled(ticket)
        return [render(args, case, base, device) for device in devices]

    def local(i, key, devices=None):
        rows = trial(i, key, args.mutation, devices or backends)
        if args.reduce and args.mutation != "none":
            targets = {r["backend"]: r for r in rows if r["status"] in ("fail", "omission")}
            for mutation in (["none", "shift", "exposure"] if args.mutation == "both" else ["none"]):
                if not targets:
                    break
                for candidate in trial(i, key, mutation, targets):
                    original = targets[candidate["backend"]]
                    original.setdefault("trials", []).append(candidate)
                    if (candidate["status"] == original["status"]
                            and candidate.get("omissions") == original.get("omissions")):
                        original["reduced_replay"] = candidate["replay"]
                        del targets[candidate["backend"]]
        return rows

    order = {key: i for i, key in enumerate(ids)}

    def record(rows):
        report["results"].extend(rows)
        report["results"].sort(key=lambda r: (order[r["id"]], backends.index(r["backend"])))
        if verbose:
            for row in rows:
                where = row.get("provenance", {}).get("device")
                print(row["id"], row["backend"], row["status"], row.get("detail", "")[:100],
                      *(["@" + where] if where else []), flush=True)
        if args.compact:
            # Only generated artifacts in this new run. Never touch the input cache.
            for index in {order[row["id"]] for row in rows}:
                case = folder / f"{index:04}-{args.mutation}"
                (case / "scene.br").unlink(missing_ok=True)
                for extra in case.glob("output-*/scene.br"):
                    extra.unlink()
                if (case / "package").is_dir():
                    shutil.rmtree(case / "package")
        publish(folder, report)

    with check.progress(lambda: f"Corpus: {len(report['results'])}/{report['planned']} results"):
        if farm:
            status = farm.run(folder, report, record, local)
            publish(folder, report)  # with the final job ledger
        else:
            status = 0
            for i, key in enumerate(ids):
                record(local(i, key))
    if not verbose:
        errors = [r for r in report["results"] if r["status"] not in ("ok", "pass")]
        if errors:
            row = next((r for r in errors if r["status"] in ("error", "timeout", "fail")), errors[0])
            detail = row.get("detail", "")
            if row["status"] == "fail":
                score = row["metrics"]["combined"]
                detail = f"RMSE {score['rmse']:.5g} exceeds {score['limit']:.5g}"
            print(row["id"], row["backend"], row["status"], check.compact(detail))
            if row.get("replay"):
                print("replay", row["replay"])
            print("Report:", folder / "report.json")
    print(json.dumps(report["summary"]["counts"]))
    return status or int(any(r["status"] not in ("ok", "pass") for r in report["results"]))


if __name__ == "__main__":
    sys.exit(main())
