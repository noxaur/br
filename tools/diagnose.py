# SPDX-License-Identifier: MIT
"""Reduce an observed Cycles/br discrepancy with local, queued black-box renders."""
import argparse
import fcntl
import json
import signal
from pathlib import Path
import shlex
import shutil
from statistics import mean
import sys
import tempfile

import corpus
import corpus_catalog as catalog
from diagnose_images import evaluate, historical
from corpus_images import read as read_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import hrid
from tools.compute_queue import admitted

PHASES = ("collections", "objects", "lights", "nodes", "links", "sampling", "images",
          "settings", "energy", "values")
PROBES = ("geometry", "normals", "emission", "material-inputs", "lighting")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def settings(args):
    source = args.input
    saved, row, replay = {}, {}, None
    path = Path(source)
    if path.is_dir():
        path /= "report.json"
    if path.suffix == ".json":
        data = read(path)
        if isinstance(data, dict) and data.get("format") == "br-diagnose-v1":
            replay = data
            source = str(path.parent / "case.blend")
            saved = data["settings"]
            row = dict(input_sha256=data["sha256"])
        else:
            if isinstance(data, list):
                rows = data
            else:
                rows = data.get("results", data.get("rows", [data]))
                saved = data.get("settings", {})
            matches = [r for r in rows if (not args.id or r.get("id") == args.id)
                       and (not args.backend or r.get("backend", args.backend) == args.backend)]
            if len(matches) != 1:
                raise ValueError(f"{len(matches)} report rows selected, specify --id and --backend")
            row = matches[0]
            if row.get("mutation", saved.get("mutation", "none")) != "none":
                raise ValueError("mutated corpus row requires an unmutated input")
            # Earlier flat reports may carry settings only in a replay string.
            # Extract numeric flags as data, never execute the command.
            flags = shlex.split(row.get("replay") or "")
            for i, flag in enumerate(flags):
                if (flag == "--mutation" and flags[i+1:i+2] != ["none"]) or (
                        flag.startswith("--mutation=") and flag != "--mutation=none"):
                    raise ValueError("mutated corpus row requires an unmutated input")
            legacy = {k[2:].replace("-", "_"): int(v) for k, v in zip(flags, flags[1:])
                      if k in {"--size", "--spp", "--depth", "--seed", "--reference-spp", "--reference-seed"}}
            saved = {**legacy, **saved, **row, **row.get("settings", {})}
            if isinstance(saved.get("backend"), list):
                saved.pop("backend")
            source = row.get("id") or row.get("blend") or row.get("input")
            if not source:
                raise ValueError("report row needs id or blend")
            if source.endswith(".blend"):
                source = str(path.parent / source)
    cfg = {}
    for key, default in dict(size=64, spp=32, depth=9, seed=237, backend="cpu").items():
        cfg[key] = getattr(args, key) if getattr(args, key) is not None else saved.get(key, default)
    cfg["reference_spp"] = (args.reference_spp if args.reference_spp is not None else
                            cfg["spp"] if args.spp else saved.get("reference_spp", cfg["spp"]))
    cfg["reference_seed"] = args.reference_seed if args.reference_seed is not None else saved.get("reference_seed", cfg["seed"]+1)
    if cfg["reference_seed"] == cfg["seed"]:
        cfg["reference_seed"] += 1
    cfg["region"] = list(map(int, args.region.split(","))) if args.region else saved.get("region")
    if cfg["region"] is not None and (not isinstance(cfg["region"], list) or len(cfg["region"]) != 4
                                      or any(type(n) is not int for n in cfg["region"])):
        raise ValueError("expected --region X,Y,W,H")
    if replay and cfg != saved:
        raise ValueError("replay settings are fixed")
    if cfg["backend"] not in corpus.BACKENDS:
        raise ValueError("invalid backend")
    for key, lo, hi in (("size", 4, 256), ("spp", 1, 4096), ("reference_spp", 1, 4096),
                        ("depth", 1, 128), ("seed", 0, 2**31-100000), ("reference_seed", 0, 2**31-100000)):
        if type(cfg[key]) is not int or not lo <= cfg[key] <= hi:
            raise ValueError(f"{key} must be in [{lo}, {hi}]")
    return source, cfg, row, replay


def archived(input_path, row, cfg, target):
    """Support old ../run-*/scene and flat scene folders without following arbitrary paths."""
    if not row.get("folder") or not target:
        return dict(status="no-saved-pair")
    path = Path(input_path).resolve()
    root = path if path.is_dir() else path.parent
    parts = Path(row["folder"]).parts
    if len(parts) == 3 and parts[0] == ".." and parts[1].startswith("run-"):
        root = root.parent / parts[1]
    elif len(parts) != 1:
        raise ValueError("invalid scene folder")
    if parts[-1] in ("..", "/") or root.is_symlink():
        raise ValueError("unsafe report path")
    folder = root / parts[-1]
    files = [folder / name for name in ("cycles.pfm", cfg["backend"] + ".pfm")]
    if folder.is_symlink() or any(f.is_symlink() for f in files):
        raise ValueError("symlink in scene folder")
    if not all(f.is_file() for f in files):
        return dict(status="no-saved-pair")
    return historical(*files, target)


def stage(source, args, folder):
    # Never open the user's file in Blender. Even loading can write particle caches.
    if source.endswith(".blend"):
        path = Path(source).resolve(strict=True)
        root = args.asset_root.resolve(strict=True) if args.asset_root else path.parent
        files = root.rglob("*") if args.asset_root else [path]
    else:
        if args.cache:
            catalog.CACHE = args.cache.resolve()
        item = catalog.catalog().get(source)
        if not item or item["kind"] in {"cfg", "archive"}:
            raise ValueError("expected a cached Blender ID or .blend file")
        path = catalog.fetch(source, offline=True)
        root = catalog.CACHE / "cache" / item["family"]
        files = [path] + [catalog.verified_dependency(item, rel) for rel in item["dependencies"]]
    total = 0
    for i, f in enumerate(files):
        if i > 4096 or f.is_symlink() or folder.is_relative_to(f) or f.is_relative_to(folder):
            raise ValueError("use a small, separate asset root without symlinks")
        if f.is_dir():
            continue
        total += f.stat().st_size
        if total > 256 << 20 or not f.is_file():
            raise ValueError("expected at most 256 MiB of regular files")
        dst = folder / f.relative_to(root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dst)
    return folder / path.relative_to(root)


def streams(cfg, validate=False):
    a, b = cfg["seed"], cfg["reference_seed"]
    pool = (i for i in range(max(a, b)+1, max(a, b)+90000, 7919))
    pairs = [[a, b], [next(pool), next(pool)], [next(pool), next(pool)]]
    if validate:
        pairs.append([next(pool), next(pool)])
    return pairs + [[a, b]]


def run(folder, cmd, log, timeout):
    if shutil.disk_usage(folder).free < corpus.GUARD["disk"]:
        raise OSError("below disk reserve")
    with admitted("cpu", True):
        status, detail = corpus.execute(cmd, folder, log, timeout)
    if status != "ok":
        raise RuntimeError(detail + "\n" + (folder / log).read_text(errors="replace")[-1200:])


def trial(folder, source, root, cfg, exe, timeout, target=None, edits=None, probe=None, validate=False):
    pairs = streams(cfg, validate)
    request = dict(source=str(source), root=str(root), edits=edits or [], save=edits is not None,
                   probe=probe, size=cfg["size"], depth=cfg["depth"], spp=cfg["reference_spp"],
                   seeds=[b for _, b in pairs], seed=pairs[0][1])
    write(folder / "request.json", request)
    result = dict(status="blender-failure", probe=probe)
    try:
        run(folder, [corpus.check.blender_cli(), "-b", "--factory-startup", "--disable-autoexec",
                     "--offline-mode", "--python-exit-code", "1", "-P", ROOT / "tools/blender/diagnose.py"],
            "blender.log", timeout)
        meta = read(folder / "meta.json")
        issues = read(folder / "compatibility.json")["issues"]
        omissions = corpus.omission_groups(issues)
        if "NodeUndefined" in meta["features"]:
            omissions.append("undefined-node")
        result.update(issues=issues, omissions=omissions, complexity=meta["complexity"],
                      scene_sha256=corpus.digest(folder / "scene.br"),
                      interventions=meta.get("interventions"), blender=meta["blender"])
        result["status"] = "renderer-failure"
        channel = {"geometry": "depth", "normals": "normal"}.get(probe, "combined")
        suffix = "-" + channel if channel != "combined" else ""
        with admitted("gpu" if cfg["backend"] != "cpu" else "cpu", True):
            for i, (seed, _) in enumerate(pairs):
                cmd = [exe, "--pass", channel] + (["--transparent"] if meta["transparent"] else [])
                cmd += ["scene.br", f"{i}-br{suffix}.pfm", meta["width"], meta["height"],
                        cfg["spp"], cfg["depth"], seed]
                log = f"{i}-br.log"
                status, detail = corpus.execute(cmd, folder, log, timeout)
                if status != "ok":
                    raise RuntimeError(detail + "\n" + (folder / log).read_text(errors="replace")[-1200:])
        for name in ("cycles", "br"):
            first = folder / f"0-{name}{suffix}.pfm"
            repeat = folder / f"{len(pairs)-1}-{name}{suffix}.pfm"
            if read_image(repeat)[0] != (meta["width"], meta["height"]):
                raise ValueError("wrong repeat dimensions")
            if corpus.digest(first) != corpus.digest(repeat):
                result.setdefault("nondeterministic", []).append(name)
        evidence, witness = evaluate(folder, len(pairs)-1, cfg["region"], target, suffix)
        if witness["shape"] != [meta["width"], meta["height"]]:
            raise ValueError("wrong output dimensions")
        result.update(evidence)
        if probe:
            # Keep probe frames and the export digest. Large repeated meshes
            # can dwarf both the case and all the evidence combined.
            (folder / "scene.br").unlink()
        if result.get("nondeterministic"):
            result["status"] = "nondeterminism"
        elif omissions:
            result["status"] = "export-omission"
        elif suffix:
            result["status"] = "pass-comparison"
        else:
            result["status"] = "persistent-pixel-error" if result["persistent"] else "inconclusive"
        return result, witness
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        if (folder / "meta.json").exists():
            stage = read(folder / "meta.json")["stage"]
            if stage != "done":
                result["status"] = stage + "-failure"
        result["detail"] = str(exc)
        return result, None


def matches(result, baseline):
    return (result.get("persistent") and result["status"] == baseline["status"]
            and result["omissions"] == baseline["omissions"]
            and [x for x in result["issues"] if x["status"] in ("warning", "unsupported")] ==
                [x for x in baseline["issues"] if x["status"] in ("warning", "unsupported")])


def proposals(actions):
    # Try whole levels, then partitions and their complements down to singletons.
    seen = set()
    n = 1
    while actions:
        for i in range(n):
            start, stop = i*len(actions)//n, (i+1)*len(actions)//n
            for group in (actions[start:stop], actions[:start]+actions[stop:]):
                key = json.dumps(group)
                if group and key not in seen:
                    seen.add(key)
                    yield group
        if n == len(actions):
            return
        n = min(2*n, len(actions))


def complexity(result):
    counts = result["complexity"]
    # A disconnected socket can expose a new editable default value.
    return tuple(counts[k] for k in ("objects", "nodes", "links", "edits"))


def shrink(out, state, args, render):
    baseline = state["baseline"]
    target = state["signature"]
    while len(state["attempts"]) < args.budget and state["phase"] < len(PHASES):
        current = out / state["best"]
        phase = PHASES[state["phase"]]
        actions = [a for a in read(current / "meta.json")["actions"] if a[0] == phase]
        tried = {json.dumps(a["edits"]) for a in state["attempts"] if a["parent"] == state["best"]}
        edits = next((p for p in proposals(actions) if json.dumps(p) not in tried), None)
        if not edits:
            state["phase"] += 1
            continue
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            folder = Path(tmp)
            result, _ = render(folder, current / "case.blend", current, target, edits)
            accepted = bool(matches(result, baseline) and
                            complexity(result) < complexity(state["best_result"]))
            entry = dict(parent=state["best"], edits=edits, accepted=accepted, result=result)
            state["attempts"].append(entry)
            if accepted:
                name = "accepted-" + str(len(state["attempts"]))
                dest = out / name
                dest.mkdir(exist_ok=True)
                for file in ("case.blend", "meta.json"):
                    shutil.copyfile(folder / file, dest / file)
                state.update(best=name, best_result=result, best_sha256=corpus.digest(dest / "case.blend"))
                print("accepted", name, phase, result["complexity"], flush=True)
            write(out / "report.json", state)
            if accepted and current.name.startswith("accepted-"):
                for file in ("case.blend", "meta.json"):
                    (current / file).unlink(missing_ok=True)
                current.rmdir()


def rank(state, before, after, label):
    if ("effects" not in after or after.get("nondeterministic") or after["omissions"] != before["omissions"]
            or "black-frame" in after["rejected"] or "lost-signal" in after["rejected"]):
        return
    shifts = [abs(x)-abs(y) for x, y in zip(before["effects"], after["effects"])]
    if min(shifts) >= .1*state["signature"]["floor"]:
        state["suspects"].append(dict(**label, reductions=shifts, mean=mean(shifts)))
        state["suspects"].sort(key=lambda s: -s["mean"])


def diagnose(args, out):
    source, cfg, row, replay = settings(args)
    exe = args.renderer.resolve() if args.renderer else ROOT / "build" / ("br" if cfg["backend"] == "cpu" else "br-" + cfg["backend"])
    if not exe.is_file() or not corpus.check.blender_cli():
        raise ValueError(f"requires Blender 5.3 and {exe}")
    report = out / "report.json"
    identity = dict(settings=cfg, source=source, renderer_sha256=corpus.digest(exe), seeds=streams(cfg), holdout=streams(cfg, True)[-2])

    def render(folder, path, root, *rest, **kw):
        folder.mkdir(exist_ok=True)
        # A successful process that fails to write a frame cannot reuse a previous run.
        for output in folder.glob("*.pfm"):
            output.unlink()
        return trial(folder, path, root, cfg, exe, args.timeout, *rest, **kw)

    if args.resume:
        if any(p.is_symlink() or (not p.is_dir() and (not p.is_file() or p.stat().st_nlink != 1))
               for p in out.rglob("*")):
            raise ValueError("unsafe link or special file in checkpoint")
        if not report.exists():
            raise ValueError("no checkpoint in --out")
        state = read(report)
        if any(state[k] != v for k, v in identity.items()) or "best" not in state:
            raise ValueError("resume requires the same input, settings, renderer and a packed checkpoint")
        if state["best"] != "packed" and state["best"] not in {f"accepted-{i}" for i in range(1, 1001)}:
            raise ValueError("invalid checkpoint name")
        if source.endswith(".blend") and corpus.digest(Path(source)) != state["input_sha256"]:
            raise ValueError("input changed since checkpoint")
        if corpus.digest(out / state["best"] / "case.blend") != state["best_sha256"]:
            raise ValueError("checkpoint changed")
    else:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            path = stage(source, args, Path(tmp))
            digest = corpus.digest(path)
            if row.get("input_sha256") and row["input_sha256"] != digest:
                raise ValueError("input hash differs from report")
            baseline, target = render(out / "original", path, Path(tmp), replay["signature"] if replay else None, validate=bool(replay))
            state = dict(**identity, input_sha256=digest, baseline=baseline, signature=target,
                         attempts=[], phase=0, prior_status=row.get("status"))
            print(baseline["status"], baseline.get("effects", baseline.get("detail")), flush=True)
            for issue in baseline.get("issues", []):
                if issue["status"] in ("warning", "unsupported"):
                    print(issue["status"], issue["feature"], issue["detail"], file=sys.stderr)
            if not replay and row:
                state["archive"] = archived(args.input, row, cfg, target)
                if state["archive"]["status"] == "different-signature":
                    write(report, state)
                    print("saved pair does not support this witness")
                    return 1
            if replay:
                state["reproduced"] = bool(matches(baseline, replay["baseline"]))
                write(report, state)
                return 0 if state["reproduced"] else 1
            write(report, state)
            if baseline["status"].endswith("-failure"):
                return 1
            if not baseline.get("persistent") or baseline["status"] == "nondeterminism":
                return 0
            packed, _ = render(out / "packed", path, Path(tmp), target, [])
            state["packed"] = packed
            if not matches(packed, baseline):
                write(report, state)
                print("packing changed the evidence", packed.get("detail", packed["status"]))
                return 1
            state.update(best="packed", best_result=packed, best_sha256=corpus.digest(out / "packed/case.blend"))
            write(report, state)
    # A stopped second run must never advertise the previous final scene.
    for field in ("reproduced", "final", "suspects", "probes", "replay", "failed_validation", "selected"):
        state.pop(field, None)
    (out / "replay.json").unlink(missing_ok=True)
    write(report, state)
    shrink(out, state, args, render)
    destination = out / "case.blend"
    target = state["signature"]
    state["selected"] = state["best"]
    for candidate in dict.fromkeys((state["best"], "packed")):
        with tempfile.NamedTemporaryFile(dir=out, delete=False) as tmp:
            with (out / candidate / "case.blend").open("rb") as src:
                shutil.copyfileobj(src, tmp)
        Path(tmp.name).replace(destination)
        final, _ = render(out / "final", destination, out, target, validate=True)
        state["selected"] = candidate
        if matches(final, state["baseline"]) or candidate == "packed":
            break
        state["failed_validation"] = dict(candidate=candidate, result=final)
        print("reduced case failed validation, checking packed input", file=sys.stderr)
    state.update(final=final, reproduced=bool(matches(final, state["baseline"])),
                 exhausted=state["phase"] < len(PHASES), probes={}, suspects=[])
    write(report, state)
    if not state["reproduced"]:
        return 1
    manifest = out / "replay.json"
    write(manifest, dict(format="br-diagnose-v1", settings=cfg, signature=target,
                         baseline=state["baseline"], sha256=corpus.digest(destination)))
    # Rank single-edit counterfactuals against their own parent, not a later scene.
    parent = state["packed"]
    for index, attempt in enumerate(state["attempts"]):
        after = attempt["result"]
        if attempt["accepted"]:
            parent = after
        elif len(attempt["edits"]) == 1 and attempt["edits"][0][0] not in {"collections", "objects"}:
            rank(state, parent, after, dict(attempt=index+1, edit=attempt["edits"][0]))
    state["replay"] = shlex.join(["./br", "diagnose", str(manifest)] + (["--renderer", str(exe)] if args.renderer else []))
    for probe in PROBES:
        result, _ = render(out / probe, destination, out, target, probe=probe)
        state["probes"][probe] = result
        if result.get("interventions"):
            rank(state, final, result, dict(probe=probe))
        write(report, state)
    print("region", target["region"], target["channel"], "br minus Cycles", final["effects"])
    print("complexity", state["baseline"]["complexity"], "->", final["complexity"])
    for suspect in state["suspects"][:5]:
        print("mean absolute effect reduction", round(suspect["mean"], 6),
              suspect.get("probe", suspect.get("edit")))
    print(state["replay"])
    return 0


def main():
    p = argparse.ArgumentParser(prog="br diagnose", description=__doc__)
    p.add_argument("input", help=".blend, cached corpus ID, report directory/JSON or replay.json")
    p.add_argument("--id", help="select one corpus report row")
    p.add_argument("--asset-root", type=Path, help="stage this small private asset tree")
    p.add_argument("--cache", type=Path, help="offline corpus directory (default build/corpus)")
    p.add_argument("-o", "--out", type=Path)
    p.add_argument("--resume", action="store_true", help="continue a packed checkpoint in --out")
    p.add_argument("--backend", choices=corpus.BACKENDS)
    p.add_argument("--renderer", type=Path, help="explicit local br-compatible executable for fault isolation")
    for key in ("size", "spp", "depth", "seed", "reference-seed", "reference-spp"):
        p.add_argument("--" + key, type=int)
    p.add_argument("--region", help="X,Y,W,H from bottom left, default automatic")
    p.add_argument("--budget", type=int, default=40, help="maximum cumulative reduction trials")
    p.add_argument("--timeout", type=int, default=90, help="seconds per process")
    args = p.parse_args()
    if not 0 <= args.budget <= 1000 or not 1 <= args.timeout <= 1800:
        p.error("expected budget 0..1000 and timeout 1..1800")
    if args.resume and not args.out:
        p.error("--resume requires --out")
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=args.resume)
    else:
        (ROOT / "build").mkdir(exist_ok=True)
        out = hrid.directory(ROOT / "build", "diagnose-")
    print(out / "report.json", flush=True)
    if (out / ".lock").is_symlink():
        p.error("invalid output lock")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return diagnose(args, out)


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, catalog.CatalogError) as exc:
        sys.exit(f"br diagnose: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
