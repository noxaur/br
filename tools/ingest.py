#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Per William Krogstad-Østensen
"""Capture a Blender scene into a portable package, verify it and lower it to .br.

  ingest.py capture INPUT.blend PACKAGE [--root ROOT] [--frame N] [--sample T ...] [--ocio CONFIG]
                    [--sandbox] [--allow-incomplete]
  ingest.py verify PACKAGE [--replay] [--sandbox]
  ingest.py export PACKAGE OUTPUT.br [--report REPORT.json] [--sample-clamp] [--strict] [--allow-drift]
                   [--sandbox] [--snapshot-only [--frame T | --shutter]]
  ingest.py inspect PACKAGE [--json]
  ingest.py index INPUT.blend [--output INDEX.json]
  ingest.py query PACKAGE_OR_BLEND [--file source/library.blend] [--type Object --field id.name]
  ingest.py restore PACKAGE DIRECTORY

The package keeps the exact source bytes and a snapshot of the scene. Lowering to .br is lossy and the
report says where. See docs/ingestion.md.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

import ingest_blend as blend

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "tools" / "blender" / "ingest.py"
FORMAT, VERSION = "br-ingest", 2
OK, INTERNAL, USAGE, INVALID, INCOMPLETE, DRIFT, LOWERING, BLENDER = range(8)
UNREADABLE = BLENDER
BLEND_MAGIC = (b"BLENDER", b"\x1f\x8b", b"\x28\xb5\x2f\xfd")
ROLES = {"main", "dependency", "snapshot", "geometry"}
STATUSES = {"present", "packed", "embedded_library", "provenance", "blender_builtin", "optional_missing",
            "missing", "outside_root"}
UNRESOLVED = {"missing", "outside_root"}
SEVERITIES = {"retained", "approximated", "unsupported", "blocked", "incomplete", "info"}
DTYPES = {"<f4": 4, "<i4": 4, "?": 1}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
CLAIMS = dict(source_bytes="exact copy of the input files",
              snapshot="one frame of authored and evaluated scene state",
              rendering="not claimed. Lowering to .br is lossy, see the export report")


def claims(snapshot):
    if snapshot.get("sample_times"):
        return dict(CLAIMS, snapshot="authored state and multiple evaluated frame samples")
    return CLAIMS


class Failure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def warn(message):
    print("ingest: warning: " + message, file=sys.stderr)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_json(data, what):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate key %r" % key)
            out[key] = value
        return out

    def constant(name):
        raise ValueError("non-finite number " + name)

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise Failure(INVALID, "%s is not valid JSON: %s" % (what, exc)) from None


def safe_path(path):
    """A package path is relative POSIX with plain components."""
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path or path.startswith("/"):
        return False
    parts = path.split("/")
    return all(p not in ("", ".", "..") and p == p.strip() and not re.match(r"^[A-Za-z]:", p) for p in parts)


def host_path(raw):
    """True for an absolute path. Blender writes paths relative to the .blend with a leading //."""
    return (raw.startswith("/") and not raw.startswith("//")) or bool(re.match(r"^[A-Za-z]:[\\/]", raw)) \
        or raw.startswith("\\")


def manifest_text(manifest):
    """The one accepted spelling of a manifest: sorted keys, two-space indent, ASCII, one trailing newline."""
    return json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"


def package_id(manifest):
    body = {k: v for k, v in manifest.items() if k != "package_id"}
    return "sha256:" + hashlib.sha256(manifest_text(body).encode("ascii")).hexdigest()


def need(condition, message):
    if not condition:
        raise Failure(INVALID, message)


def read_listed(package, entry):
    """Read one listed file and check its size and digest."""
    path = package / entry["path"]
    try:
        info = os.lstat(path)
    except OSError:
        raise Failure(INVALID, "listed file is absent: " + entry["path"]) from None
    need(stat.S_ISREG(info.st_mode), "not a regular file: " + entry["path"])
    need(info.st_size == entry["size"], "size mismatch: %s" % entry["path"])
    need(file_digest(path) == entry["sha256"], "digest mismatch: %s" % entry["path"])
    return path


def serialized(package, files, dependencies):
    # Blender libraries need not have a .blend extension. Never open a name
    # from a pointer or an authored field, only already checked package paths.
    libraries = {path for d in dependencies if d.get("kind") == "library" for path in d["files"]}
    try:
        return blend.document([
            blend.index_file(package / path, path, entry["sha256"], entry["size"])
            for path, entry in sorted(files.items()) if entry["role"] == "main" or
            (entry["role"] == "dependency" and (path in libraries or path.lower().endswith(".blend")))
        ])
    except ValueError as exc:
        raise Failure(INVALID, str(exc)) from None


def load_package(package, content=True, index=None):
    """Validate a package. Returns (manifest, evaluated, authored). Raises Failure(INVALID) on any defect."""
    package = Path(package)
    need(package.is_dir() and not package.is_symlink(), "not a package directory: %s" % package)
    manifest_path = package / "manifest.json"
    need(manifest_path.is_file() and not manifest_path.is_symlink(), "manifest.json is absent")
    raw = manifest_path.read_bytes()
    manifest = strict_json(raw, "manifest.json")
    need(isinstance(manifest, dict), "manifest.json is not an object")
    need(raw == manifest_text(manifest).encode("ascii"), "manifest.json is not in canonical form")
    need(manifest.get("format") == FORMAT, "not a %s manifest" % FORMAT)
    version = manifest.get("version")
    need(type(version) is int and version in (1, VERSION),
         "unsupported package version %r. This tool reads versions 1 and %d" % (version, VERSION))
    for key, kind in (("package_id", str), ("complete", bool), ("blender", dict), ("source", dict), ("files", list),
                      ("dependencies", list), ("snapshot", dict), ("diagnostics", list), ("claims", dict)):
        need(type(manifest.get(key)) is kind, "manifest field %s is missing or has the wrong type" % key)
    need(manifest["package_id"] == package_id(manifest), "package_id does not match the manifest content")
    need(manifest["claims"] == claims(manifest["snapshot"]), "manifest claims differ from what this format asserts")
    files, folded = {}, set()
    for entry in manifest["files"]:
        need(isinstance(entry, dict) and set(entry) == {"path", "size", "sha256", "role"}, "malformed file entry")
        path = entry["path"]
        need(safe_path(path) and path != "manifest.json", "unsafe file path %r" % (path,))
        need(path not in files and path.casefold() not in folded, "duplicate file path %r" % path)
        need(entry["role"] in ROLES and type(entry["size"]) is int and entry["size"] >= 0
             and isinstance(entry["sha256"], str) and HEX64.match(entry["sha256"]), "malformed file entry %r" % path)
        prefix = {"main": "source/", "dependency": "source/", "snapshot": "scene/", "geometry": "geometry/"}[entry["role"]]
        need(path.startswith(prefix), "%s file outside %s: %r" % (entry["role"], prefix, path))
        files[path] = entry
        folded.add(path.casefold())
    need(manifest["files"] == sorted(manifest["files"], key=lambda e: e["path"]), "file entries are not sorted")
    seen = set()
    for folder, names, leaves in os.walk(package, followlinks=False):
        for name in names + leaves:
            path = Path(folder) / name
            rel = path.relative_to(package).as_posix()
            info = os.lstat(path)
            need(not stat.S_ISLNK(info.st_mode), "symbolic link in package: " + rel)
            if stat.S_ISDIR(info.st_mode):
                need(any(f.startswith(rel + "/") for f in files), "unlisted directory in package: " + rel)
            else:
                need(stat.S_ISREG(info.st_mode), "special file in package: " + rel)
                need(rel == "manifest.json" or rel in files, "unlisted file in package: " + rel)
                seen.add(rel)
    for path, entry in files.items():
        need(path in seen, "listed file is absent: " + path)
        if content:
            read_listed(package, entry)
    source = manifest["source"]
    main = files.get(source.get("path"))
    need(main is not None and main["role"] == "main" and source.get("sha256") == main["sha256"]
         and source.get("size") == main["size"] and source["path"].lower().endswith(".blend"),
         "source does not name the packaged .blend")
    need(sum(e["role"] == "main" for e in files.values()) == 1, "expected exactly one main file")
    referenced = set()
    unresolved = False
    for dep in manifest["dependencies"]:
        need(isinstance(dep, dict) and dep.get("status") in STATUSES and isinstance(dep.get("files"), list)
             and isinstance(dep.get("raw"), str) and isinstance(dep.get("users"), list)
             and isinstance(dep.get("raw_sha256"), str) and HEX64.match(dep["raw_sha256"]), "malformed dependency entry")
        need(not host_path(dep["raw"]), "dependency records a host path")
        unresolved |= dep["status"] in UNRESOLVED
        need((dep["status"] == "present") == bool(dep["files"]), "dependency %r: files do not match status" % dep["raw"])
        for path in dep["files"]:
            need(path in files and files[path]["role"] in ("dependency", "main"),
                 "dependency %r names an unpackaged file" % dep["raw"])
            referenced.add(path)
        if dep.get("kind") == "ocio":
            need(dep["raw"].startswith("<ROOT>/") and "source/" + dep["raw"][7:] in dep["files"],
                 "unlisted color configuration")
    for path, entry in files.items():
        need(entry["role"] != "dependency" or path in referenced, "file is not a recorded dependency: " + path)
    need(sum(dep.get("kind") == "ocio" for dep in manifest["dependencies"]) <= 1, "multiple OCIO configurations")
    for item in manifest["diagnostics"]:
        need(isinstance(item, dict) and set(item) == {"code", "severity", "subject", "detail"}
             and item["severity"] in SEVERITIES and all(isinstance(v, str) for v in item.values()),
             "malformed diagnostic entry")
    unverified = any(d["code"] == "closure_unverified" for d in manifest["diagnostics"])
    need(manifest["complete"] == (not unresolved and not unverified),
         "manifest says complete=%s but its dependencies say otherwise" % manifest["complete"])
    snapshot = manifest["snapshot"]
    evaluated = authored = None
    for name, key in (("scene/evaluated.json", "state_digest"), ("scene/datablocks.json", "authored_digest")):
        need(name in files and files[name]["role"] == "snapshot", "snapshot file is absent: " + name)
        need(isinstance(snapshot.get(key), str) and HEX64.match(snapshot[key]), "snapshot %s is malformed" % key)
    if version == 2:
        need(files.get(blend.INDEX, {}).get("role") == "snapshot", "serialized index is missing")
    else:
        need("serialized" not in manifest, "unexpected serialized index on legacy package")
    need(sum(e["role"] == "snapshot" for e in files.values()) == (3 if version == 2 else 2),
         "unexpected snapshot file")
    if content:
        evaluated = strict_json((package / "scene/evaluated.json").read_bytes(), "scene/evaluated.json")
        authored = strict_json((package / "scene/datablocks.json").read_bytes(), "scene/datablocks.json")
        need(isinstance(evaluated, dict) and isinstance(authored, dict), "snapshot is not an object")
        need(digest(evaluated) == snapshot["state_digest"], "evaluated snapshot does not match state_digest")
        need(digest(authored) == snapshot["authored_digest"], "authored snapshot does not match authored_digest")
        need(evaluated.get("version") == 1 and authored.get("version") == 1, "unsupported snapshot version")
        samples = evaluated.get("samples", [])
        times = snapshot.get("sample_times", [])
        need(isinstance(samples, list) and isinstance(times, list) and len(times) == len(samples),
             "invalid frame set")
        blobs = set()
        check_evaluated(evaluated, files, blobs)
        for time, sample in zip(times, samples):
            need(type(time) in (int, float) and -1048574 <= time <= 1048574 and isinstance(sample, dict)
                 and sample.get("version") == 1 and "samples" not in sample
                 and sample.get("frame") == math.floor(time)
                 and isinstance(sample.get("subframe"), (float, int))
                 and abs(sample["subframe"] - (time - math.floor(time))) < 1e-6, "invalid frame sample")
            check_evaluated(sample, files, blobs)
        for path, entry in files.items():
            need(entry["role"] != "geometry" or path in blobs, "geometry file is not referenced: " + path)
        if version == 2 or index is not None:
            rebuilt = serialized(package, files, manifest["dependencies"])
            if version == 2:
                # Treat all external offsets, pointers and schemas as untrusted.
                # Compare regenerated bytes even if the manifest was re-hashed.
                need(digest(rebuilt) == files[blend.INDEX]["sha256"], "serialized index differs from source")
                need(canonical(blend.summary(rebuilt)) == canonical(manifest.get("serialized")),
                     "serialized coverage differs from source")
            if index is not None:
                index.update(rebuilt)
    return manifest, evaluated, authored


def check_evaluated(evaluated, files, blobs):
    geometry = evaluated.get("geometry")
    instances = evaluated.get("instances")
    need(isinstance(geometry, dict) and isinstance(instances, list) and isinstance(evaluated.get("datablocks"), dict),
         "evaluated snapshot lacks instances, geometry or datablocks")
    for key, record in geometry.items():
        need(isinstance(record, dict) and digest(record) == key, "geometry record does not match its key")
        arrays, blob = record.get("arrays"), record.get("blob")
        need(isinstance(arrays, list) and (blob is None) == (not arrays), "geometry record has no array layout")
        if blob is None:
            continue
        path = "geometry/%s.bin" % blob
        need(isinstance(blob, str) and path in files and files[path]["sha256"] == blob,
             "geometry data is absent or misnamed: %s" % blob)
        blobs.add(path)
        offset = 0
        for entry in arrays:
            need(isinstance(entry, dict) and entry.get("dtype") in DTYPES and type(entry.get("count")) is int
                 and type(entry.get("components")) is int and entry.get("offset") == offset
                 and entry.get("nbytes") == entry["count"] * entry["components"] * DTYPES[entry["dtype"]],
                 "geometry array layout is inconsistent in %s" % blob)
            offset += entry["nbytes"]
        need(offset == files[path]["size"], "geometry array layout does not cover %s" % blob)
    for inst in instances:
        need(isinstance(inst, dict) and isinstance(inst.get("object"), list) and isinstance(inst.get("hair"), list),
             "malformed instance record")
        for key in [inst.get("geometry")] + inst["hair"]:
            need(key is None or key in geometry, "instance names unknown geometry")
        for key in (inst.get("evaluated_object"), inst.get("evaluated_data")):
            need(key is None or key in evaluated["datablocks"], "instance names an unknown data-block")


def incomplete_reasons(manifest):
    reasons = ["%s: %s" % (d["raw"], d["status"].replace("_", " ")) for d in manifest["dependencies"]
               if d["status"] in UNRESOLVED]
    reasons += [d["detail"] for d in manifest["diagnostics"] if d["code"] == "closure_unverified"]
    return reasons


# Blender

def find_blender(explicit):
    name = explicit or os.environ.get("BLENDER") or "blender"
    found = shutil.which(name)
    if not found:
        raise Failure(BLENDER, "Blender is not available (%s). Install Blender 5.3, set BLENDER or pass --blender" % name)
    return found


def run_bridge(blender, mode, source, out, root, extra, timeout, keep=None, *, sandbox=False, ocio=None):
    """Run the bridge with scripts and network access disabled. Returns its result record."""
    out = Path(out)
    home = out / ".home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HOME=str(home), TMPDIR=str(home), PYTHONNOUSERSITE="1",
               BLENDER_USER_CONFIG=str(home / "config"), BLENDER_USER_SCRIPTS=str(home / "scripts"))
    env.pop("PYTHONPATH", None)
    env.pop("OCIO", None)
    env.pop("BLENDER_OCIO", None)
    env.pop("BR_INGEST_OCIO", None)
    if sandbox:
        env = {k: v for k, v in env.items() if k in ("HOME", "TMPDIR", "PYTHONNOUSERSITE", "BLENDER_USER_CONFIG",
                                                      "BLENDER_USER_SCRIPTS", "LANG", "LC_ALL")}
        env["PATH"] = "/usr/bin:/bin"
    if ocio:
        env["BLENDER_OCIO"] = env["OCIO"] = env["BR_INGEST_OCIO"] = str((Path(root) / ocio).resolve())
    cmd = [blender, "-b", "--factory-startup", "--disable-autoexec", "--offline-mode", "--python-exit-code", "1",
           "--python", str(BRIDGE), "--", mode, str(source), str(out), "--root", str(root), *map(str, extra)]
    log = out / "blender.log"
    try:
        if sandbox:
            from ingest_sandbox import isolate
            reads = [root, BRIDGE.parent.parent]
            for flag in ("--expect", "--remap"):
                if flag in extra:
                    reads.append(extra[extra.index(flag) + 1])
            cmd = isolate(cmd, reads, out)
        with open(log, "wb") as stream:
            code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env=env, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        raise Failure(BLENDER, "Blender exceeded %d seconds" % timeout) from None
    except OSError as exc:
        raise Failure(BLENDER, "cannot run Blender: %s" % exc) from None
    finally:
        shutil.rmtree(home, ignore_errors=True)
    if sandbox:
        # Never follow an output link left by the child from the host side.
        for path in out.rglob("*"):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise Failure(BLENDER, "sandbox returned an unsafe output")
    text = log.read_text(errors="replace")
    if keep:
        try:
            shutil.copyfile(log, keep)
        except OSError as exc:
            warn("cannot write the Blender log: %s" % exc)
    result_path = out / "result.json"
    if not result_path.is_file():
        raise Failure(BLENDER, "Blender failed with exit status %d%s" % (code, log_tail(text)))
    result = json.loads(result_path.read_text())
    if result["status"] == "refused":
        raise Failure(BLENDER, "the Blender bridge refused to run: " + result["detail"])
    if result["status"] == "unreadable":
        raise Failure(UNREADABLE, "Blender cannot read %s: %s" % (Path(source).name, result["detail"]))
    if result["status"] == "error" or (code != 0 and result["status"] == "ok"):
        raise Failure(BLENDER, "Blender failed: %s%s" % (result["detail"] or "exit status %d" % code,
                                                         "" if keep else ". Pass --log PATH to keep its output"))
    return result


def log_tail(text):
    """The last plain lines of a Blender log, without Python stack frames."""
    lines = []
    for line in text.strip().splitlines():
        if line.startswith("Traceback (most recent call last)") or line.startswith("  ") or not line.strip():
            continue
        lines.append(line)
    return "".join("\n  " + line for line in lines[-6:])


def remap_table(dependencies):
    """Authored absolute paths, by digest, to their place under the package source folder."""
    table = {}
    for dep in dependencies:
        if dep.get("authored") == "absolute" and dep["raw"].startswith("<ROOT>/"):
            target = dep["raw"][len("<ROOT>/"):].rstrip("/")
            need(safe_path(target), "unsafe replay path")
            table[dep["raw_sha256"]] = target
    return table


# capture

def copy_exact(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with open(source, "rb") as src, open(target, "wb") as dst:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
            dst.write(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def inside(root, path):
    """Root-relative POSIX path of a regular file whose real location is inside the real root."""
    real_root, real = os.path.realpath(root), os.path.realpath(path)
    if real != real_root and not real.startswith(real_root + os.sep):
        return None
    for base, candidate in ((os.path.abspath(root), os.path.abspath(path)), (real_root, real)):
        rel = os.path.relpath(candidate, base)
        if rel != ".." and not rel.startswith(".." + os.sep):
            return rel.replace(os.sep, "/")
    return None


def capture(args):
    source = Path(os.path.abspath(args.input))
    if not source.is_file() or source.suffix.lower() != ".blend":
        raise Failure(USAGE, "expected an existing .blend file: %s" % args.input)
    with open(source, "rb") as stream:
        if not stream.read(7).startswith(BLEND_MAGIC):
            raise Failure(USAGE, "not a Blender file: %s" % args.input)
    root = Path(os.path.abspath(args.root)) if args.root else source.parent
    if not root.is_dir():
        raise Failure(USAGE, "root is not a directory: %s" % root)
    main_rel = inside(root, source)
    if main_rel is None:
        raise Failure(USAGE, "%s is not inside the root %s" % (source, root))
    if not safe_path("source/" + main_rel):
        raise Failure(USAGE, "file name cannot be stored portably: %s" % main_rel)
    package = Path(os.path.abspath(args.package))
    if package.exists() or package.is_symlink():
        raise Failure(USAGE, "package path already exists: %s" % package)
    blender = find_blender(args.blender)
    package.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".%s.tmp-" % package.name, dir=package.parent))
    try:
        code = capture_into(args, blender, source, root, main_rel, work, package)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    shutil.rmtree(work, ignore_errors=True)
    return code


def capture_into(args, blender, source, root, main_rel, work, package):
    stage = work / "package"
    first_dir = work / "original"
    frame = ["--frame", args.frame] if args.frame is not None else []
    if len(args.sample) != len(set(args.sample)):
        raise Failure(USAGE, "duplicate sample time")
    for time in args.sample:
        if not math.isfinite(time) or not -1048574 <= time <= 1048574:
            raise Failure(USAGE, "invalid sample time")
        frame.extend(["--sample", time])
    before = file_digest(source)
    ocio = None
    if args.ocio:
        config = Path(args.ocio).resolve()
        ocio = inside(root, config)
        if (not ocio or not config.is_file() or config.parent == root.resolve() or not safe_path(ocio)
                or config.parent in work.resolve().parents or config.parent in source.resolve().parents):
            raise Failure(USAGE, "--ocio needs a configuration in a dedicated directory under --root")
    first = run_bridge(blender, "snapshot", source, first_dir, root, frame, args.timeout, args.log,
                       sandbox=args.sandbox, ocio=ocio)
    diagnostics = {(d["code"], d["subject"]): d for d in first["diagnostics"]}
    unresolved = [d for d in first["dependencies"] if d["status"] in UNRESOLVED]
    for dep in unresolved:
        warn("%s %s (%s) used by %s" % (dep["status"].replace("_", " "), dep.get("_local", dep["raw"]), dep["kind"],
                                        ", ".join(u[1] for u in dep["users"])))
    if unresolved and not args.allow_incomplete:
        raise Failure(INCOMPLETE, "%d required file(s) are missing or outside the root. Nothing was written. "
                      "Fix the paths, widen --root, or pass --allow-incomplete" % len(unresolved))
    files = {}
    sha, size = copy_exact(source, stage / "source" / main_rel)
    if sha != before or file_digest(source) != before:
        raise Failure(INTERNAL, "the input changed while it was being captured")
    files["source/" + main_rel] = dict(sha256=sha, size=size, role="main")
    dependencies = []
    for dep in first["dependencies"]:
        dep.pop("_local", None)
        packaged = []
        for rel in dep["files"]:
            name = "source/" + rel
            if not safe_path(name):
                raise Failure(USAGE, "file name cannot be stored portably: %s" % rel)
            # Windows Blender can see the same files as the WSL caller under UNC paths.
            path = root / rel
            if inside(root, path) is None or not path.is_file():
                raise Failure(INTERNAL, "dependency left the root during capture: %s" % rel)
            if name not in files:
                sha, size = copy_exact(path, stage / "source" / rel)
                files[name] = dict(sha256=sha, size=size, role="dependency")
            packaged.append(name)
        dep["files"] = packaged
        dependencies.append(dep)
    table = work / "remap.json"
    table.write_text(json.dumps(remap_table(dependencies)))
    # Evaluate again from the package alone. The stored snapshot comes from this run.
    replay_dir = work / "replay"
    second = run_bridge(blender, "replay", stage / "source" / main_rel, replay_dir, stage / "source",
                        ["--expect", first_dir, "--remap", table, "--allow-drift", *frame], args.timeout, args.log,
                        sandbox=args.sandbox, ocio=ocio)
    for name in ("scene", "geometry"):
        if (replay_dir / name).exists():
            (replay_dir / name).rename(stage / name)
    for item in second["diagnostics"]:
        diagnostics.setdefault((item["code"], item["subject"]), item)
    replay = second["replay"]
    if replay["match"] == "tolerance":
        detail = "replay within tolerance, not exact: " + "; ".join(replay["tolerance_details"])
        warn(detail)
        diagnostics[("replay_tolerance", "package")] = dict(
            code="replay_tolerance", severity="info", subject="package", detail=detail)

    def statuses(deps):
        return sorted({(d["raw"], d["relative_to"] or "", d["status"]) for d in deps})

    closure = None
    if statuses(second["dependencies"]) != statuses(first["dependencies"]):
        closure = "the packaged files resolve differently from the originals"
    elif replay["match"] == "drift":
        closure = "the package evaluates differently from the original: " + "; ".join(replay["differences"][:4])
    if closure:
        if not args.allow_incomplete:
            raise Failure(INCOMPLETE, "dependency closure is not verified: %s. Nothing was written" % closure)
        warn("dependency closure is not verified: " + closure)
        diagnostics[("closure_unverified", "package")] = dict(code="closure_unverified", severity="incomplete",
                                                              subject="package", detail=closure)
    for path in sorted(stage.rglob("*")):
        rel = path.relative_to(stage).as_posix()
        if path.is_file() and rel not in files:
            role = "geometry" if rel.startswith("geometry/") else "snapshot"
            files[rel] = dict(sha256=file_digest(path), size=path.stat().st_size, role=role)
    index = serialized(stage, files, dependencies)
    data = canonical(index)
    (stage / blend.INDEX).write_bytes(data)
    files[blend.INDEX] = dict(sha256=hashlib.sha256(data).hexdigest(), size=len(data), role="snapshot")
    coverage = blend.summary(index)
    del data, index
    complete = not unresolved and not closure
    snapshot = dict(second["snapshot"], frame_override=args.frame,
                    closure="verified by replay from the package" if complete else "not verified",
                    replay_match=replay["match"])
    manifest = dict(
        format=FORMAT, version=VERSION, complete=complete,
        blender=second["blender"],
        source=dict(path="source/" + main_rel, sha256=files["source/" + main_rel]["sha256"],
                    size=files["source/" + main_rel]["size"]),
        files=[dict(path=path, **files[path]) for path in sorted(files)],
        dependencies=dependencies, snapshot=snapshot, serialized=coverage,
        diagnostics=[diagnostics[key] for key in sorted(diagnostics)], claims=claims(snapshot))
    manifest["package_id"] = package_id(manifest)
    (stage / "manifest.json").write_text(manifest_text(manifest))
    try:
        load_package(stage)
    except Failure as exc:
        raise Failure(INTERNAL, "the new package failed its own verification: %s" % exc) from None
    os.rename(stage, package)
    counts = snapshot["counts"]
    print("%s %s %s" % ("ok" if complete else "incomplete", package, manifest["package_id"]))
    print("  %d files, %d dependencies, %d instances, %d triangles, %d diagnostics" % (
        len(files), len(dependencies), counts["instances"], counts["triangles"], len(manifest["diagnostics"])))
    if not complete:
        print("ingest: error: the package is incomplete: " + "; ".join(incomplete_reasons(manifest)), file=sys.stderr)
        return INCOMPLETE
    return OK


# verify, inspect

def replay_package(args, package, manifest, mode, out, extra=()):
    table = Path(out) / "remap.json"
    Path(out).mkdir(parents=True, exist_ok=True)
    table.write_text(json.dumps(remap_table(manifest["dependencies"])))
    frame = manifest["snapshot"].get("frame_override")
    options = ["--expect", package, "--remap", table, *extra]
    for time in manifest["snapshot"].get("sample_times", []):
        options += ["--sample", time]
    if frame is not None:
        options += ["--frame", frame]
    result = run_bridge(find_blender(args.blender), mode, package / manifest["source"]["path"], out,
                        package / "source", options, args.timeout, args.log,
                        sandbox=args.sandbox, ocio=next((d["raw"][7:] for d in manifest["dependencies"]
                                                        if d.get("kind") == "ocio"), None))
    try:
        load_package(package)  # Blender must not have touched the package
    except Failure as exc:
        raise Failure(INTERNAL, "the package changed during replay: %s" % exc) from None
    return result


def build_label(build):
    return " ".join(str(build.get(k, "?")) for k in ("version", "build_hash", "build_platform"))


def describe_drift(result, manifest):
    theirs, ours = manifest["blender"], result["blender"]
    note = ""
    if theirs != ours:
        note = " (captured with Blender %s, replayed with %s)" % (build_label(theirs), build_label(ours))
    return "the packaged source no longer evaluates to the captured snapshot%s: %s" % (
        note, "; ".join(result["replay"]["differences"][:6]) or result["detail"])


def verify(args):
    package = Path(args.package).absolute()
    manifest, _, _ = load_package(package)
    reasons = incomplete_reasons(manifest)
    if args.replay and not reasons:
        with tempfile.TemporaryDirectory(prefix="br-ingest-") as out:
            result = replay_package(args, package, manifest, "replay", out)
            if result["status"] == "drift":
                raise Failure(DRIFT, describe_drift(result, manifest))
            if result["replay"]["unresolved"]:
                raise Failure(INCOMPLETE, "replay could not resolve: " + ", ".join(result["replay"]["unresolved"]))
            print("replay %s" % result["replay"]["match"])
            if manifest["blender"] != result["blender"]:
                print("captured with Blender %s, replayed with %s" %
                      (build_label(manifest["blender"]), build_label(result["blender"])))
            for detail in result["replay"].get("tolerance_details", []):
                warn(detail)
    if reasons:
        raise Failure(INCOMPLETE, "the package is intact but incomplete: " + "; ".join(reasons))
    print("ok %s" % manifest["package_id"])
    return OK


def summary(manifest):
    snapshot = manifest["snapshot"]
    severities = {}
    for item in manifest["diagnostics"]:
        severities[item["severity"]] = severities.get(item["severity"], 0) + 1
    statuses = {}
    for dep in manifest["dependencies"]:
        statuses[dep["status"]] = statuses.get(dep["status"], 0) + 1
    return dict(package_id=manifest["package_id"], version=manifest["version"], complete=manifest["complete"],
                blender=manifest["blender"], source=manifest["source"], scene=snapshot.get("scene"),
                frame=snapshot.get("frame"), sample_times=snapshot.get("sample_times", []),
                counts=snapshot.get("counts"), render=snapshot.get("render"),
                files=len(manifest["files"]), bytes=sum(e["size"] for e in manifest["files"]),
                dependencies=dict(sorted(statuses.items())), diagnostics=dict(sorted(severities.items())),
                claims=manifest["claims"], serialized=manifest.get("serialized"))


def inspect(args):
    manifest, _, _ = load_package(Path(args.package))
    info = summary(manifest)
    if args.json:
        print(json.dumps(info, indent=2, sort_keys=True))
    else:
        counts = info["counts"] or {}
        print("package   %s" % info["package_id"])
        print("complete  %s" % ("yes" if info["complete"] else "no"))
        print("source    %s  sha256:%s  %d bytes" % (info["source"]["path"], info["source"]["sha256"], info["source"]["size"]))
        print("blender   %s %s" % (info["blender"].get("version"), info["blender"].get("build_hash")))
        print("scene     %s, frame %s" % (info["scene"], info["frame"]))
        print("content   %d files, %d bytes" % (info["files"], info["bytes"]))
        print("evaluated %d instances, %d triangles, %d strands, lights %s" % (
            counts.get("instances", 0), counts.get("triangles", 0), counts.get("strands", 0),
            counts.get("lights") or "none"))
        for f in (info["serialized"] or {}).get("files", []):
            print("indexed   {path}  {covered_bytes}/{decoded_bytes} bytes, {typed_blocks} typed, "
                  "{opaque_blocks} raw, {unknown_blocks} unknown blocks".format(**f))
        print("files     " + (", ".join("%d %s" % (n, s) for s, n in info["dependencies"].items()) or "no dependencies"))
        for item in manifest["diagnostics"]:
            print("  %-12s %s: %s (%s)" % (item["severity"], item["subject"], item["detail"], item["code"]))
        print("rendering " + info["claims"]["rendering"])
    return OK if manifest["complete"] else INCOMPLETE


# export

def scene_records(path):
    """Count the records of a .br scene. A sampled shutter repeats records, so count the first stratum."""
    counts = {}
    strata = 0
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("emit "):
                line = line[5:]
            head = line.split(None, 1)[0] if line.strip() else ""
            if head == "stratum":
                strata += 1
            if strata <= 1 and (match := re.fullmatch(r"# volume_boundary_triangles (\d+)\s*", line)):
                counts["_volume_faces"] = counts.get("_volume_faces", 0) + int(match[1])
            if not head or head.startswith("#") or strata > 1:
                continue
            counts[head] = counts.get(head, 0) + 1
            # The exporter names the material of point cloud spheres pointsN.
            if head == "tri" and re.match(r"\s*tri\s+points\d+\s", line):
                counts["_point_triangles"] = counts.get("_point_triangles", 0) + 1
    counts["_strata"] = strata
    return counts


def tree_of(block):
    tree = (block or {}).get("node_tree")
    return tree.get("embedded") if isinstance(tree, dict) else None


def reachable_nodes(tree, groups, out, seen):
    """Collect node types that feed the active outputs of a node tree, through groups."""
    if not tree or id(tree) in seen:
        return
    seen.add(id(tree))
    nodes = tree.get("nodes") or []
    index = lambda ref: int(re.match(r"nodes\[(\d+)\]", ref["ref"]).group(1)) if isinstance(ref, dict) and "ref" in ref else None
    feeds = {}
    for link in tree.get("links") or []:
        if not isinstance(link, dict) or link.get("is_muted") or not link.get("is_valid", True):
            continue
        a, b = index(link.get("from_node")), index(link.get("to_node"))
        if a is not None and b is not None:
            feeds.setdefault(b, set()).add(a)
    outputs = [i for i, n in enumerate(nodes) if n.get("is_active_output") or n.get("rna") == "NodeGroupOutput"]
    stack, visited = list(outputs), set()
    while stack:
        i = stack.pop()
        if i in visited:
            continue
        visited.add(i)
        stack.extend(feeds.get(i, ()))
    for i in sorted(visited):
        node = nodes[i]
        kind = node.get("bl_idname") or node.get("rna")
        out[kind] = out.get(kind, 0) + 1
        target = node.get("node_tree")
        if isinstance(target, dict) and "id" in target:
            reachable_nodes(groups.get((target["id"][1], target["id"][2])), groups, out, seen)


def shader_evidence():
    """Node types with image checks for a limited use, from the shader inventory."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import shader_coverage
        return set(shader_coverage.PARTIAL)
    except Exception:
        return None
    finally:
        sys.path.pop(0)


def audit(manifest, evaluated, authored, records, exporter):
    """Compare what the snapshot holds with what reached the .br file."""
    entries = []

    def entry(feature, status, detail, **numbers):
        entries.append(dict(feature=feature, status=status, detail=detail, retained=True, **numbers))

    geometry, blocks = evaluated["geometry"], evaluated["datablocks"]
    sampled = records["_strata"] > 0
    kinds, lights, materials = {}, {}, set()
    triangles = strands = points = 0
    for inst in evaluated["instances"]:
        record = geometry.get(inst["geometry"]) if inst["geometry"] else None
        for key in inst["hair"]:
            strands += geometry[key]["counts"]["strands"]
            kinds["PARTICLE_HAIR"] = kinds.get("PARTICLE_HAIR", 0) + 1
        if not inst["show_self"]:
            continue
        kind = "VOLUME" if record and "fluid" in record else inst["type"]
        kinds[kind] = kinds.get(kind, 0) + 1
        materials.update(s["material"] for s in inst["material_slots"] if s["material"])
        if record:
            materials.update(m for m in record.get("materials", ()) if m)
            if record["kind"] == "mesh" and kind == "MESH":
                triangles += record["counts"]["triangles"]
            if record["kind"] == "curves":
                strands += record["counts"]["curves"]
            if record["kind"] == "pointcloud":
                points += record["counts"]["points"]
        if inst["type"] == "LIGHT":
            data = blocks.get(inst.get("evaluated_data")) or {}
            kind = data.get("type", "UNKNOWN")
            if kind == "AREA":
                kind = "AREA_ELLIPSE" if data.get("shape") in ("DISK", "ELLIPSE") else "AREA_RECTANGLE"
            lights[kind] = lights.get(kind, 0) + 1
    spheres = records.get("_point_triangles", 0)
    surfaces = records.get("tri", 0) - spheres + records.get("patch", 0)
    meshes = kinds.get("MESH", 0)
    if meshes:
        boundary_faces = records.get("_volume_faces", 0)
        if triangles and triangles == boundary_faces and not surfaces and records.get("medium"):
            entry("geometry.volume_boundaries", "lowered", "Closed volume-only faces define medium domains",
                  snapshot_triangles=triangles, boundary_triangles=boundary_faces, records=records["medium"])
        elif triangles and not surfaces:
            entry("geometry.surfaces", "unsupported", "The snapshot has surfaces but no tri or patch record was written",
                  snapshot_instances=meshes, snapshot_triangles=triangles, records=0)
        else:
            entry("geometry.surfaces", "lowered",
                  "Evaluated meshes are written as triangles and patches. Culling, displacement, glass and "
                  "volume-only faces change the count", snapshot_instances=meshes, snapshot_triangles=triangles,
                  records=surfaces, instance_records=records.get("instance", 0))
    if strands:
        written = records.get("strand", 0)
        entry("geometry.strands", "approximated" if written else "unsupported",
              "Strands are tessellated into segments" if written else
              "The snapshot has hair or curves but no strand record was written", snapshot_strands=strands, records=written)
    if kinds.get("POINTCLOUD"):
        spheres += records.get("sphere", 0)
        entry("geometry.point_clouds", "approximated" if spheres else "unsupported",
              "Points are written as analytic or triangulated spheres" if spheres else
              "The snapshot has point clouds but no sphere was written",
              snapshot_instances=kinds["POINTCLOUD"], snapshot_points=points, records=spheres)
    for kind, name in (("GREASEPENCIL", "geometry.grease_pencil"),
                       ("GPENCIL", "geometry.grease_pencil"), ("LIGHT_PROBE", "light_probes")):
        if kinds.get(kind):
            entry(name, "unsupported", "The exporter writes nothing for %s objects and does not warn" % kind,
                  snapshot_instances=kinds[kind], records=0)
    if kinds.get("VOLUME"):
        media = records.get("medium", 0)
        entry("geometry.volumes", "approximated" if media else "unsupported",
              "Volume objects are written as density media" if media else
              "No medium record was written for the volume objects", snapshot_instances=kinds["VOLUME"], records=media)
    names = {"POINT": "point", "SPOT": "spot", "SUN": "sun", "AREA_RECTANGLE": "area", "AREA_ELLIPSE": "ellipse"}
    for kind in sorted(lights):
        written = records.get(names.get(kind, ""), 0)
        wanted = lights[kind]
        if kind not in names:
            entry("lights." + kind.lower(), "unsupported", "No br record exists for this light type",
                  snapshot_instances=wanted, records=0)
        elif written >= wanted or (sampled and written):
            entry("lights." + names[kind], "lowered", "Analytic light records", snapshot_instances=wanted, records=written)
        else:
            entry("lights." + names[kind], "unsupported", "%d of %d lights were not written" % (wanted - written, wanted),
                  snapshot_instances=wanted, records=written)
    camera = evaluated.get("camera")
    if camera is None:
        entry("camera", "unsupported", "The scene has no active camera")
    else:
        data = blocks.get(camera.get("evaluated_data")) or {}
        kind = data.get("type", "UNKNOWN")
        if kind == "PANO":
            kind += ":" + str((data.get("panorama_type") or data.get("cycles", {}).get("panorama_type")))
        entry("camera." + kind.lower(), "lowered" if records.get("camera") else "unsupported",
              "Camera record written" if records.get("camera") else "No camera record was written")
    if evaluated.get("world"):
        entry("world", "lowered" if records.get("world") else "unsupported",
              "World record written. Spatially varying world graphs can fold to a constant, see warnings")
    groups = {(g["name"], g["library"]): g["data"] for g in authored["datablocks"].get("node_groups", [])}
    evidence = shader_evidence()
    used = {}
    seen = set()
    for key, block in sorted(blocks.items()):
        if key.split("|", 1)[0] in ("MATERIAL", "WORLD", "LIGHT") and block:
            reachable_nodes(tree_of(block), groups, used, seen)
    if materials:
        entry("materials", "lowered" if records.get("mat", 0) else "unsupported",
              "Material records written. Graph coverage is listed per node type",
              snapshot_materials=len(materials), records=records.get("mat", 0))
    for kind in sorted(used):
        short = kind.removeprefix("ShaderNode")
        if kind in ("NodeGroupInput", "NodeGroupOutput", "NodeReroute", "NodeFrame"):
            continue
        if evidence is None:
            status, detail = "unverified", "The shader inventory is unavailable"
        elif short in evidence:
            status, detail = "limited", "Image checks exist for a limited use of this node. See docs/shader-coverage.md"
        else:
            status, detail = "unverified", "No image evidence that br matches Cycles for this node"
        entry("shader_node." + short, status, detail, uses=used[kind])
    warnings = list(exporter.get("warnings", []))
    for item in exporter.get("issues", []):
        if item.get("status") in ("approximated", "unsupported", "manual"):
            entry("exporter." + item["feature"], item["status"], item["detail"])
    for text in warnings:
        entry("exporter.warning", "warning", text)
    for item in manifest["diagnostics"]:
        if item["severity"] in ("retained", "blocked", "approximated", "unsupported"):
            entry("package." + item["code"], item["severity"], "%s: %s" % (item["subject"], item["detail"]))
    totals = {}
    for item in entries:
        totals[item["status"]] = totals.get(item["status"], 0) + 1
    return entries, dict(sorted(totals.items()))


def export(args):
    package = Path(args.package).absolute()
    output = Path(os.path.abspath(args.output))
    report = Path(os.path.abspath(args.report))
    real_package = os.path.realpath(package)
    if output == report or os.path.realpath(output) == os.path.realpath(report):
        raise Failure(USAGE, "the report and the scene need different paths")
    for path in (output, report):
        if os.path.realpath(path) == real_package or os.path.realpath(path).startswith(real_package + os.sep):
            raise Failure(USAGE, "write outputs outside the package: %s" % path)
        if not path.parent.is_dir():
            raise Failure(USAGE, "output folder does not exist: %s" % path.parent)
        if path.is_dir():
            raise Failure(USAGE, "output path is a directory: %s" % path)
    # A stale result must never look like the outcome of this run.
    for path in (output, report):
        path.unlink(missing_ok=True)
    manifest, evaluated, authored = load_package(package)
    reasons = incomplete_reasons(manifest)
    if reasons and not args.allow_incomplete:
        raise Failure(INCOMPLETE, "the package is incomplete, nothing was exported: " + "; ".join(reasons))
    if args.shutter and (not args.snapshot_only or args.frame is not None
                         or len(evaluated.get("samples", [])) not in (2, 4, 8, 16)):
        raise Failure(USAGE, "--shutter requires --snapshot-only, 2, 4, 8 or 16 additional samples and no --frame")
    if args.frame is not None:
        if not args.snapshot_only:
            raise Failure(USAGE, "frame selection requires --snapshot-only")
        times = manifest["snapshot"].get("sample_times", [])
        if args.frame in times:
            evaluated = evaluated["samples"][times.index(args.frame)]
        elif args.frame != evaluated["frame"] + evaluated["subframe"]:
            raise Failure(USAGE, "frame was not captured")
    if args.snapshot_only:
        return export_snapshot(args, package, manifest, evaluated, output, report, reasons)
    with tempfile.TemporaryDirectory(prefix="br-ingest-") as out:
        out = Path(out)
        scene, raw_report = out / "scene.br", out / "report.json"
        extra = ["--br", scene, "--report", raw_report]
        if args.sample_clamp:
            extra.append("--sample-clamp")
        if args.allow_drift or reasons:
            extra.append("--allow-drift")
        result = replay_package(args, package, manifest, "export", out, extra)
        if result["status"] == "drift":
            raise Failure(DRIFT, describe_drift(result, manifest) + ". Nothing was exported. Pass --allow-drift to continue")
        if result["status"] == "export_failed" or not scene.is_file() or not raw_report.is_file():
            raise Failure(LOWERING, "the exporter rejected the scene: %s" % (result["detail"] or "no output"))
        exporter = json.loads(raw_report.read_text())
        entries, totals = audit(manifest, evaluated, authored, scene_records(scene), exporter)
        replay = result["replay"]
        exporter["ingestion"] = dict(
            package_id=manifest["package_id"], format_version=manifest["version"],
            serialized=manifest.get("serialized"), source_sha256=manifest["source"]["sha256"],
            complete=manifest["complete"], incomplete=reasons,
            replay=dict(matches=replay["match"] != "drift", match=replay["match"], differences=replay["differences"],
                        tolerance_details=replay.get("tolerance_details", []),
                        captured_state_digest=replay["captured_state_digest"],
                        replayed_state_digest=replay["replayed_state_digest"],
                        captured_authored_digest=replay["captured_authored_digest"],
                        replayed_authored_digest=replay["replayed_authored_digest"],
                        captured_blender=manifest["blender"], replayed_blender=result["blender"]),
            diagnostics=manifest["diagnostics"], lowering=entries, lowering_totals=totals,
            mode="replay", instances=result["instances"], render=render_hint(manifest, output),
            fidelity=dict(source="exact", rendering="not claimed"))
        failing = [e for e in entries if e["status"] in ("unsupported", "warning")]
        if args.strict and failing:
            for item in failing:
                print("ingest: %s: %s: %s" % (item["status"], item["feature"], item["detail"]), file=sys.stderr)
            raise Failure(LOWERING, "--strict: %d feature(s) were not lowered faithfully. Nothing was exported" % len(failing))
        write_outputs(output, report, scene, exporter)
    if replay["match"] != "exact":
        warn("replay differs from the snapshot (%s)" % replay["match"])
        for detail in replay.get("tolerance_details", []):
            warn(detail)
    for item in failing:
        warn("%s: %s" % (item["feature"], item["detail"]))
    print("ok %s  replay %s  %s" % (output, replay["match"], ", ".join("%d %s" % (n, s) for s, n in totals.items())))
    print("  report %s  (rendering fidelity is not claimed)" % report)
    if reasons:
        print("ingest: error: exported from an incomplete package: " + "; ".join(reasons), file=sys.stderr)
        return INCOMPLETE
    return OK


def write_outputs(output, report, scene, document):
    """Publish the report and the scene together, or neither."""
    tmp_report, tmp_scene = report.with_name(report.name + ".tmp"), output.with_name(output.name + ".tmp")
    try:
        tmp_report.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
        shutil.copyfile(scene, tmp_scene)
        os.replace(tmp_report, report)
        os.replace(tmp_scene, output)
    except BaseException:
        report.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        raise
    finally:
        tmp_report.unlink(missing_ok=True)
        tmp_scene.unlink(missing_ok=True)


def render_hint(manifest, output):
    render = manifest["snapshot"].get("render") or {}
    hint = None
    if render.get("width") and render.get("samples") is not None:
        hint = "./br cpu %s frame.pfm %d %d %d %d %d" % (output.name, render["width"], render["height"],
                                                         render["samples"], (render.get("max_bounces") or 0) + 1,
                                                         render.get("seed") or 0)
    return dict(render, suggested_command=hint)


def export_snapshot(args, package, manifest, evaluated, output, report, reasons):
    """Lower the stored snapshot without Blender. A structural preview, reported as such."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import ingest_lower
    finally:
        sys.path.pop(0)
    with tempfile.TemporaryDirectory(prefix="br-ingest-") as out:
        scene = Path(out) / "scene.br"
        try:
            with open(scene, "w", encoding="utf-8", newline="\n") as stream:
                traces = []
                if args.shutter:
                    entries = ingest_lower.lower_shutter(package, evaluated, stream, traces)
                else:
                    traces.append([])
                    entries = ingest_lower.lower(package, evaluated, stream, traces[0])
        except ingest_lower.Unsupported as exc:
            raise Failure(LOWERING, "the snapshot cannot be lowered without Blender: %s" % exc) from None
        for item in manifest["diagnostics"]:
            if item["severity"] in ("retained", "blocked", "approximated", "unsupported"):
                entries.append(dict(feature="package." + item["code"], status=item["severity"], retained=True,
                                    detail="%s: %s" % (item["subject"], item["detail"])))
        totals = {}
        for item in entries:
            totals[item["status"]] = totals.get(item["status"], 0) + 1
        totals = dict(sorted(totals.items()))
        failing = [e for e in entries if e["status"] == "unsupported"]
        if args.strict and failing:
            for item in failing:
                print("ingest: %s: %s: %s" % (item["status"], item["feature"], item["detail"]), file=sys.stderr)
            raise Failure(LOWERING, "--strict: %d feature(s) were not lowered. Nothing was exported" % len(failing))
        document = dict(
            version=1, blender=manifest["blender"].get("version"), scene=manifest["snapshot"].get("scene"),
            frame=evaluated["frame"] + evaluated["subframe"],
            warnings=["%s: %s" % (e["feature"], e["detail"]) for e in failing], issues=[],
            ingestion=dict(
                mode="snapshot-only", instances=traces, package_id=manifest["package_id"], format_version=manifest["version"],
                serialized=manifest.get("serialized"),
                source_sha256=manifest["source"]["sha256"], complete=manifest["complete"], incomplete=reasons,
                replay=None, diagnostics=manifest["diagnostics"], lowering=entries, lowering_totals=totals,
                render=render_hint(manifest, output),
                scope="structural preview: meshes, camera, basic lamps and supported surface programs",
                fidelity=dict(source="exact", rendering="not claimed")))
        write_outputs(output, report, scene, document)
    print("ok %s  snapshot-only preview  %s" % (output, ", ".join("%d %s" % (n, s) for s, n in totals.items())))
    print("  report %s  (rendering fidelity is not claimed)" % report)
    if reasons:
        print("ingest: error: exported from an incomplete package: " + "; ".join(reasons), file=sys.stderr)
        return INCOMPLETE
    return OK


def raw_index(path):
    if not path.is_file() or path.is_symlink():
        raise Failure(USAGE, "expected a regular Blender file")
    try:
        return blend.index_file(path, path.name, file_digest(path), path.stat().st_size)
    except ValueError as exc:
        raise Failure(INVALID, str(exc)) from None


def index_scene(args):
    index = blend.document([raw_index(Path(args.input))])
    if args.output:
        try:
            with open(args.output, "xb") as stream:
                stream.write(canonical(index))
        except OSError as exc:
            raise Failure(USAGE, "cannot create index: %s" % exc) from None
    print(json.dumps(blend.summary(index), sort_keys=True))
    return OK


def query(args):
    path = Path(args.input)
    if not 1 <= args.limit <= 1000 or args.offset < 0 or args.element < 0:
        raise Failure(USAGE, "limit must be 1..1000 and offsets must be nonnegative")
    if args.raw and args.block is None:
        raise Failure(USAGE, "--raw needs --block")
    if path.is_dir():
        index = {}
        manifest, _, _ = load_package(path, index=index)
        name = args.file or manifest["source"]["path"]
        file = next((f for f in index["files"] if f["path"] == name), None)
        if file is None:
            raise Failure(USAGE, "not a packaged Blender file: " + name)
        path = path / name
    else:
        if args.file:
            raise Failure(USAGE, "--file requires a package")
        file = raw_index(path)
    try:
        answer = blend.query(path, file, args)
    except ValueError as exc:
        raise Failure(USAGE, str(exc)) from None
    print(json.dumps(answer, sort_keys=True, allow_nan=False))
    return OK


def restore(args):
    package = Path(args.package).resolve()
    target = Path(args.directory).absolute()
    if target.exists() or target.is_symlink() or package in target.resolve().parents:
        raise Failure(USAGE, "restore needs a new directory outside the package")
    manifest, _, _ = load_package(args.package)
    if not manifest["complete"]:
        raise Failure(INCOMPLETE, "cannot restore an incomplete package")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Copy only validated, listed source bytes. Never run a script, remap
    # references, resave with Blender or recompress a container on restore.
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=target.parent) as work:
        stage = Path(work) / "restored"
        for entry in manifest["files"]:
            if entry["role"] in ("main", "dependency"):
                rel = entry["path"]
                sha, size = copy_exact(package / rel, stage / rel[len("source/"):])
                need((sha, size) == (entry["sha256"], entry["size"]), "source changed during restore: " + rel)
        os.rename(stage, target)
    print("ok %s %s" % (target, manifest["package_id"]))
    return OK


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        raise Failure(USAGE, message)


def main(argv=None):
    parser = Parser(prog="ingest.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", parser_class=Parser)

    def blender_options(p):
        p.add_argument("--sandbox", action="store_true", help="require OS isolation for Blender")
        p.add_argument("--blender", help="Blender executable (default: $BLENDER or blender)")
        p.add_argument("--timeout", type=int, default=3600, help="seconds allowed for each Blender run")
        p.add_argument("--log", help="keep the output of the last Blender run in this file")

    p = sub.add_parser("capture")
    p.add_argument("input")
    p.add_argument("package")
    p.add_argument("--root")
    p.add_argument("--ocio", default=os.environ.get("BLENDER_OCIO") or os.environ.get("OCIO"),
                   help="custom configuration (default: $BLENDER_OCIO or $OCIO)")
    p.add_argument("--frame", type=int)
    p.add_argument("--sample", type=float, action="append", default=[], help="additional frame or subframe, repeatable")
    p.add_argument("--allow-incomplete", action="store_true")
    blender_options(p)
    p = sub.add_parser("verify")
    p.add_argument("package")
    p.add_argument("--replay", action="store_true")
    blender_options(p)
    p = sub.add_parser("export")
    p.add_argument("package")
    p.add_argument("output")
    p.add_argument("--report")
    p.add_argument("--sample-clamp", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--allow-drift", action="store_true")
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--snapshot-only", action="store_true")
    p.add_argument("--shutter", action="store_true", help="use additional samples as shutter strata")
    p.add_argument("--frame", type=float, help="select a captured snapshot time")
    blender_options(p)
    p = sub.add_parser("inspect")
    p.add_argument("package")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("index", help="index a serialized file without loading Blender")
    p.add_argument("input")
    p.add_argument("--output", help="write the block table and SDNA to a new file")
    p = sub.add_parser("query", help="read a package or standalone .blend without Blender")
    p.add_argument("input")
    p.add_argument("--file", help="packaged library path, e.g. source/lib/props.blend")
    p.add_argument("--code", help="block code, e.g. OB")
    p.add_argument("--type", help="structure name, e.g. Object")
    p.add_argument("--block", type=int, help="zero-based block number")
    p.add_argument("--element", type=int, default=0, help="array element within a block")
    p.add_argument("--offset", type=int, default=0, help="skip N matching blocks")
    p.add_argument("--limit", type=int, default=50, help="maximum rows (1..1000)")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--field", action="append", help="repeatable field path, e.g. id.name or loc[1]")
    modes.add_argument("--schema", help="describe a file-defined structure")
    modes.add_argument("--raw", nargs=2, type=int, metavar=("OFFSET", "SIZE"), help="payload bytes as hex (up to 1 MiB)")
    p = sub.add_parser("restore")
    p.add_argument("package")
    p.add_argument("directory")
    try:
        args = parser.parse_args(argv)
        if not args.command:
            parser.print_usage(sys.stderr)
            raise Failure(USAGE, "expected a command: capture, verify, export, inspect, index, query or restore")
        if args.command == "export" and not args.report:
            raise Failure(USAGE, "export needs --report REPORT.json. The report lists what the .br file lost")
        return dict(capture=capture, verify=verify, export=export, inspect=inspect,
                    index=index_scene, query=query, restore=restore)[args.command](args)
    except Failure as exc:
        print("ingest: error: %s" % exc, file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # never report success after an unexpected failure
        print("ingest: error: internal failure: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return INTERNAL


if __name__ == "__main__":
    sys.exit(main())
