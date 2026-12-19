# SPDX-License-Identifier: MIT
"""Discover pinned scenes and prepare verified public inputs under build/corpus."""
import argparse
import hashlib
import json
import re
import shutil
import stat
import tarfile
import tempfile
import time
import zipfile
import zlib
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from threading import Lock
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build" / "corpus"
DEFAULT_BYTES = 64 << 20
LFS = re.compile(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d{1,15})\n?")


class CatalogError(Exception):
    pass


@lru_cache(maxsize=1)
def families():
    data = json.loads((ROOT / "corpus" / "sources.json").read_bytes())
    if data["version"] != 1:
        raise CatalogError("unknown corpus manifest version")
    return data["families"]


def raw_url(source, path):
    return f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/{source['prefix']}{quote(path)}"


@lru_cache(maxsize=1)
def catalog():
    result = {}
    for family, source in families().items():
        # Candidate sidecars, not a claim of an exact dependency graph.
        scenes = source["scenes"]
        primary = {s[k] for s in scenes.values() for k in ("path", "reference")}
        attachments = set(source.get("attachments", {}))
        if attachments.intersection(primary | set(source.get("blobs", {}))):
            raise CatalogError("attachment shadows a repository asset")
        sidecars = sorted((set(source.get("blobs", {})) | attachments) - primary)
        for key, item in scenes.items():
            path = item["path"]
            assets = []
            if family == "blender":
                # Per-scene file references and cache directories from Blender's
                # blend_paths(packed=False). Expand only against the pinned tree.
                names = set(item.get("sidecars", ()))
                for directory in item.get("cache_dirs", ()):
                    files = {p for p in sidecars if p.startswith(directory + "/")}
                    if not files:
                        raise CatalogError(f"unlisted cache directory: {directory}")
                    names.update(files)
                if not names.issubset(sidecars):
                    raise CatalogError(f"unlisted sidecar: {key}")
                assets = sorted(names)
            elif family == "luxcore":
                folder = str(PurePosixPath(path).parent) + "/"
                assets = [p for p in sidecars if p.startswith(folder) and
                          (item["kind"] == "cfg" or ("/LuxCoreScene/" not in p and not p.endswith((".scn", ".ply"))))]
            result[key] = dict(item, id=key, family=family, dependencies=assets, terms=source["terms"],
                               blob=source.get("blobs", {}).get(path), metadata=source["metadata"],
                               revision=source.get("revision", item.get("revision")),
                               url=item.get("url") or raw_url(source, path))
    return result


def broad_ids():
    """Keep the historical score first. Interleave additional categories in lexical order."""
    try:
        base = (ROOT / "corpus/expanded.txt").read_text().splitlines()
        ids = (ROOT / "corpus/broad.txt").read_text().splitlines()
    except (OSError, UnicodeError) as exc:
        raise CatalogError(f"cannot read scene lists: {exc}") from exc
    if len(set(base)) != len(base) or set(base) - catalog().keys():
        raise CatalogError("invalid expanded scene list")
    queues = defaultdict(deque)
    for key, item in sorted(catalog().items()):
        if item["family"] == "blender" and key not in base:
            queues[item["category"]].append(key)
    expected = base.copy()
    while any(queues.values()):
        for queue in queues.values():
            if queue:
                expected.append(queue.popleft())
    if ids != expected:
        raise CatalogError("broad.txt must preserve expanded.txt then interleave every remaining Blender category")
    return ids


def prepare(scene_ids, *, offline=False, jobs=6, max_bytes=DEFAULT_BYTES):
    """Verify or fetch each distinct public input. Return per-scene failures in input order."""
    if not 1 <= jobs <= 16:
        raise CatalogError("jobs must be between 1 and 16")
    ids = list(dict.fromkeys(scene_ids))
    entries = catalog()
    for key in ids:
        if key not in entries:
            raise CatalogError(f"unknown scene: {key}")
    # Shared textures and simulation caches are verified only once per pass.
    # A miss in one scene cannot suppress any other scene's result.
    locks = {(entries[key]["family"], name): Lock() for key in ids
             for name in (entries[key]["path"], *entries[key]["dependencies"])}
    sizes = {}

    def one(key):
        entry = entries[key]
        try:
            if entry["kind"] == "archive":
                fetch(key, offline=offline, max_bytes=max_bytes)
                return
            remaining = max_bytes
            for name in (entry["path"], *entry["dependencies"]):
                asset = entry["family"], name
                with locks[asset]:
                    # The request and time budgets are per asset in batch mode.
                    # A simulation directory can itself exceed 32 files.
                    if asset not in sizes:
                        sizes[asset] = git_asset(*asset, Budget(remaining, offline)).stat().st_size
                    remaining -= sizes[asset]
                    if remaining < 0:
                        raise CatalogError(f"asset exceeds remaining byte budget: {name}")
        except (CatalogError, OSError, HTTPException, ValueError, RuntimeError, EOFError) as exc:
            return str(exc) or type(exc).__name__

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        return {key: error for key, error in zip(ids, executor.map(one, ids)) if error}


def check_path(name):
    if (not name or "\\" in name or ":" in name or "\0" in name or name.startswith("/")
            or ".." in name.split("/") or PurePosixPath(name) == PurePosixPath(".")):
        raise CatalogError(f"unsafe asset path: {name!r}")


def cache_path(*parts):
    p = CACHE.joinpath(*parts)
    if not p.is_relative_to(CACHE) or p.resolve() != p:
        raise CatalogError(f"symlink in cache path: {p}")
    return p


class Budget:
    def __init__(self, limit, offline):
        if not 0 < limit <= (1024 << 20):
            raise CatalogError("expected a positive byte limit up to 1 GiB")
        self.remaining = limit
        self.offline = offline
        self.deadline = time.monotonic() + 180
        self.requests = 0

    def check(self, size):
        if time.monotonic() > self.deadline:
            raise CatalogError("fetch deadline exceeded")
        if size > self.remaining:
            raise CatalogError(f"asset exceeds remaining byte budget ({self.remaining})")

    def download(self, url, path, limit, validate):
        if self.offline:
            raise CatalogError(f"offline cache miss: {path}")
        self.check(0)
        if self.requests >= 32:
            raise CatalogError("32-request limit reached, rerun to resume")
        self.requests += 1
        path.parent.mkdir(exist_ok=True, parents=True)
        if shutil.disk_usage(path.parent).free < limit + (256 << 20):
            raise CatalogError("insufficient free space for fetch budget")
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / "input"
            request = Request(url, headers={"User-Agent": "br-conformance/1 (local renderer conformance)"})
            with urlopen(request, timeout=20) as response, temp.open("wb") as output:
                if not response.url.startswith("https://"):
                    raise CatalogError("insecure redirect")
                while True:
                    self.check(0)
                    chunk = response.read(min(65536, limit + 1))
                    if not chunk:
                        break
                    limit -= len(chunk)
                    if limit < 0:
                        raise CatalogError(f"download exceeds allowed size: {path.name}")
                    output.write(chunk)
            validate(temp)
            temp.replace(path)


def verify(path, size, sha):
    if path.stat().st_size != size:
        raise CatalogError(f"size mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    if digest.hexdigest() != sha:
        raise CatalogError(f"SHA256 mismatch: {path}")


def payload(budget, url, path, sha, size):
    budget.check(size)
    if not path.exists():
        budget.download(url, path, size, lambda p: verify(p, size, sha))
    else:
        verify(path, size, sha)
    budget.remaining -= size
    return path


def git_asset(family, name, budget):
    check_path(name)
    source = families()[family]
    path = cache_path("cache", family, name)
    attachment = source.get("attachments", {}).get(name)
    if attachment:
        if not attachment["url"].startswith("https://archive.blender.org/developer/"):
            raise CatalogError("untrusted Blender attachment URL")
        return payload(budget, attachment["url"], path, attachment["sha256"], attachment["size"])
    blob = source["blobs"][name]
    pointer = cache_path("pointers", family, name)

    def validate(file):
        size = file.stat().st_size
        budget.check(size)
        digest = hashlib.sha1(f"blob {size}\0".encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(65536), b""):
                digest.update(block)
        if digest.hexdigest() != blob:
            raise CatalogError(f"Git blob mismatch: {name}")

    # Native configs can be ordinary Git files. Only materialize LFS when
    # the *authenticated* Git blob is a canonical pointer.
    if not pointer.exists() and path.exists():
        validate(path)
        if path.stat().st_size < 1024 and path.read_bytes().startswith(b"version https://git-lfs"):
            raise CatalogError(f"unresolved LFS pointer: {name}")
        budget.remaining -= path.stat().st_size
        return path
    if not pointer.exists():
        budget.download(raw_url(source, name), pointer, budget.remaining, validate)
    else:
        validate(pointer)
    match = LFS.fullmatch(pointer.read_bytes()) if pointer.stat().st_size < 1024 else None
    if not match:
        with pointer.open("rb") as file:
            header = file.read(42)
        if header.startswith(b"version https://git-lfs"):
            raise CatalogError("unsupported LFS pointer")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            validate(path)
        else:
            pointer.replace(path)
        budget.remaining -= path.stat().st_size
        return path
    # The public mirror carries pointers only. A moving branch may supply
    # bytes, but the immutable Git pointer determines their hash and size.
    if family == "blender":
        url = ("https://projects.blender.org/blender/blender/media/branch/"
               + source["media_branch"] + "/" + source["prefix"] + quote(name))
    else:
        url = raw_url(source, name).replace("raw.githubusercontent.com/", "media.githubusercontent.com/media/")
    return payload(budget, url, path, match[1].decode(), int(match[2]))


def verified_dependency(item, relative_path, max_bytes=DEFAULT_BYTES):
    """Resolve one repository-relative sidecar offline, verifying its pinned bytes."""
    name = str(relative_path)
    check_path(name)
    family = item["family"]
    source = families()[family]
    if name not in source.get("blobs", {}) and name not in source.get("attachments", {}):
        raise CatalogError(f"unlisted dependency: {name}")
    try:
        return git_asset(family, name, Budget(max_bytes, offline=True))
    except (OSError, ValueError) as exc:
        raise CatalogError(f"{name}: {exc}") from exc


def fetch(scene_id, *, reference=False, dependencies=False, offline=False, max_bytes=DEFAULT_BYTES):
    if scene_id not in catalog():
        raise CatalogError(f"unknown scene: {scene_id}")
    item = catalog()[scene_id]
    family = item["family"]
    name = item["reference" if reference else "path"]
    if not name:
        raise CatalogError(f"no reference: {scene_id}")
    budget = Budget(max_bytes, offline)
    try:
        if item["kind"] == "archive":
            check_path(name)
            check_path(item["entrypoint"])
            archive = payload(budget, item["url"], cache_path("cache", family, name), item["revision"], item["size"])
            return unpack(archive, budget, item["entrypoint"])
        path = git_asset(family, name, budget)
        if dependencies and not reference:
            for dep in item["dependencies"]:
                git_asset(family, dep, budget)
        return path
    except (OSError, HTTPException, ValueError, RuntimeError, tarfile.TarError, zipfile.BadZipFile,
            EOFError, zlib.error) as exc:
        raise CatalogError(f"{scene_id}: {exc}") from exc


def members(archive):
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if member.orig_filename != member.filename or member.flag_bits & 1:
                    raise CatalogError("unsafe or encrypted zip entry")
                mode = stat.S_IFMT(member.external_attr >> 16)
                if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise CatalogError("special file in zip")
                if member.is_dir():
                    yield member.filename, 0, None
                else:
                    with z.open(member) as stream:
                        yield member.filename, member.file_size, stream
    else:
        with tarfile.open(archive, "r|bz2") as tar:
            for member in tar:
                if member.isdir():
                    yield member.name, 0, None
                elif member.isfile() and not member.issparse():
                    with tar.extractfile(member) as stream:
                        yield member.name, member.size, stream
                else:
                    raise CatalogError("special file in tar")


def unpack(archive, budget, entrypoint):
    """Only materialize regular data. Never honor archive ownership or mode."""
    dest = cache_path("unpacked", archive.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        folder = Path(staging) / "data"
        seen = set()
        existing = dest.exists()
        for count, (name, size, stream) in enumerate(members(archive), 1):
            if count > 4096:
                raise CatalogError("archive member limit exceeded")
            if stream is None and name in (".", "./"):
                continue
            check_path(name)
            if stream is None:
                continue
            if size < 0:
                raise CatalogError("negative archive size")
            budget.check(size)
            budget.remaining -= size
            rel = PurePosixPath(name)
            if "__MACOSX" in rel.parts or rel.suffix.lower() in (".py", ".pyc", ".pyo", ".sh", ".exe", ".so", ".dll", ".dylib"):
                continue
            if rel in seen:
                raise CatalogError("duplicate archive entry")
            seen.add(rel)
            if existing:
                target = cache_path("unpacked", archive.name, name)
                if not target.is_file() or target.stat().st_size != size:
                    raise CatalogError(f"extracted file changed: {target}")
            else:
                if shutil.disk_usage(staging).free < size + (256 << 20):
                    raise CatalogError("insufficient free space for extraction")
                target = folder / rel
                target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("rb" if existing else "xb") as output:
                while size:
                    budget.check(0)
                    block = stream.read(min(size, 65536))
                    if not block:
                        raise CatalogError("short archive member")
                    if output.writable():
                        output.write(block)
                    elif output.read(len(block)) != block:
                        raise CatalogError(f"extracted file changed: {name}")
                    size -= len(block)
        if PurePosixPath(entrypoint) not in seen:
            raise CatalogError(f"missing archive entrypoint: {entrypoint}")
        if not existing:
            folder.rename(dest)
        elif any(p.is_symlink() or (not p.is_dir() and p.relative_to(dest) not in seen) for p in dest.rglob("*")):
            raise CatalogError("unexpected content in extracted archive")
        return dest / entrypoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--family", choices=sorted(families()))
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--broad", action="store_true", help="the complete ordered regression suite")
    batch = sub.add_parser("prepare", help="verify or fetch public test inputs and their sidecars")
    batch.add_argument("ids", nargs="*", help="scene IDs, default all of broad.txt")
    batch.add_argument("--jobs", type=int, default=6)
    batch.add_argument("--offline", action="store_true")
    batch.add_argument("--max-bytes", type=int, default=DEFAULT_BYTES, help="budget per scene including sidecars")
    acquire = sub.add_parser("fetch")
    acquire.add_argument("id")
    mode = acquire.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true")
    mode.add_argument("--dependencies", action="store_true")
    acquire.add_argument("--offline", action="store_true")
    acquire.add_argument("--max-bytes", type=int, default=DEFAULT_BYTES)
    args = parser.parse_args()
    if args.command == "prepare":
        ids = list(dict.fromkeys(args.ids)) or broad_ids()
        errors = prepare(ids, jobs=args.jobs, offline=args.offline, max_bytes=args.max_bytes)
        print(json.dumps(dict(planned=len(ids), ready=len(ids)-len(errors), unavailable=errors), indent=2))
        if errors:
            raise SystemExit(1)
    elif args.command == "list":
        ids = broad_ids() if args.broad else catalog()
        items = [catalog()[key] for key in ids if not args.family or catalog()[key]["family"] == args.family]
        print(json.dumps(items, indent=2) if args.json else "\n".join(s["id"] for s in items))
    else:
        print(fetch(args.id, reference=args.reference, dependencies=args.dependencies,
                    offline=args.offline, max_bytes=args.max_bytes))


if __name__ == "__main__":
    try:
        main()
    except CatalogError as exc:
        raise SystemExit(f"corpus_catalog: {exc}") from exc
