# SPDX-License-Identifier: MIT
"""Send pinned public corpus scenes to trusted workers for tools/corpus.py run --farm. Python 3.9+, stdlib only.

What leaves this machine, and nothing else:

- The public working-tree snapshot of tools/test_workers.py (its allowlists, never build/, results/, assets/
  or .blend files), as git archive of one commit object. It must hold the corpus tools and corpus/sources.json.
- Per scene, the cached files of its catalog entry: the scene, its listed sidecars and, with --baseline, its
  reference image. Each file is read once and those bytes are proven against the pin in corpus/sources.json
  (the Git blob ID, and for LFS the pointer's SHA-256 and size) before they are queued. A file that is
  missing, a symlink, unlisted, over the --max-mib budget or different from its pin keeps its scene here.
  The worker's tools/corpus_catalog.py proves the same bytes again against the snapshot's sources.json.
- One compact settings object (tools/corpus_host.py spec): scene IDs, backends and the numeric run settings.

No path, environment variable, credential, cache or derived scene is ever read for sending. Archive inputs
and scenes whose cache is incomplete run on this machine.

Routing. When no worker answers, --farm-wait SECONDS (default 60) asks again before giving up on the farm.
Workers come from BR_WORKERS, else this checkout's build/test-workers, else ~/.config/br/workers,
exactly as tools/test_workers.py reads them. A worker takes corpus jobs when it is reachable, offers every
requested cpu or cuda backend and reports Blender 5.3; the others are listed with the reason. Each worker
runs one job at a time through its own compute queue. With --farm-metal, a Mac worker runs Blender and
Metal together. Otherwise Metal runs locally against the returned scene and reference.

Failure. A scene is in exactly one place at a time: waiting, on one worker, done, or handed to this machine.
A worker that drops is retired and its scenes wait for another one. A failed job is retried one scene at a
time on a worker that has not tried it. Scenes no worker can finish run here, or with --farm-only (and
always on the controller) become skipped rows that say why. Returned files are unpacked by name and size
from an allowlist, and a row whose input hashes, settings or Blender version do not match what was sent is
replaced by an error row rather than scored.
"""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import stat
import sys
import tarfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import dispatch, test_workers  # noqa: E402

import corpus_catalog as catalog  # noqa: E402
import corpus_host as host  # noqa: E402

FARMED = host.FARM_BACKENDS
REQUIRED = ("tools/corpus.py", "tools/corpus_catalog.py", "tools/corpus_images.py", "tools/corpus_host.py",
            "tools/check.py", "tools/dispatch.py", "tools/workers.py", "tools/split_render.py",
            "tools/compute_queue.py", "tools/contention.py", "tools/hrid.py", "tools/blender/corpus.py", "tools/export_blender.py",
            "tools/volume_export.py", "tools/osl_subset.py", "tools/blender/uv_bake.py", "corpus/sources.json")
FORBIDDEN = ("build/*", "results/*", "assets/*", "target/*", "*.blend", "*.blend[0-9]*", "*.exr", ".env*",
             "*.pem", "*.key")
BUILD_ALLOWANCE = 1800
JOB_BYTES = 256 << 20
RETURN_FILE = 256 << 20
RETURN_TOTAL = 4 << 30
RETURN_MEMBERS = 4096
CASE = re.compile(r"([0-9]{4})-(none|shift|exposure|both)\Z")
MEMBER = re.compile(r"(?:metadata\.json|compatibility\.json|scene\.br|[a-z-]{1,40}\.(?:log|pfm|png)|"
                    r"[a-z]{1,8}\.error\.png)\Z")
ATTEMPTS = 2
# A worker that drops mid-job is asked again after these waits (seconds) and retired after LOSSES drops.
REST = (5, 15, 30, 60, 120)
LOSSES = 3
# A worker that was unreachable when the run began is asked again at these intervals while work remains.
REJOIN = (20,) * 15


class FarmError(Exception):
    pass


class Stay(Exception):
    """Why one scene is not sent."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_regular(path, limit):
    """The bytes of a regular file reached through no symlink, or Stay."""
    try:
        path = catalog.cache_path(*path.relative_to(catalog.CACHE).parts)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except (OSError, ValueError, catalog.CatalogError) as exc:
        raise Stay(f"cannot read {path.name}: {exc}") from None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise Stay(f"{path.name} is not a regular file")
        if info.st_size > limit:
            raise Stay(f"{path.name} exceeds the remaining --max-mib budget")
        return stream.read(limit + 1)


def proven(family, name, budget):
    """[(sent name, bytes)] for one catalog file whose cached bytes match its pin, or Stay."""
    try:
        catalog.check_path(name)
    except catalog.CatalogError as exc:
        raise Stay(str(exc)) from None
    source = catalog.families()[family]
    pin = source.get("blobs", {}).get(name)
    attachment = source.get("attachments", {}).get(name)
    if not pin and not attachment:
        raise Stay(f"unlisted dependency: {name}")
    if re.search(r"[\x00-\x1f\\:]", name) or len(name) > 400:
        raise Stay(f"{name!r} cannot be sent under its own name")
    body, pointer = catalog.CACHE / "cache" / family / name, catalog.CACHE / "pointers" / family / name
    if not os.path.lexists(body):
        raise Stay(f"offline cache miss: {name}")
    data = read_regular(body, budget)
    out = [(f"corpus-inputs/cache/{family}/{name}", data)]
    if attachment:
        if len(data) != attachment["size"] or sha256(data) != attachment["sha256"]:
            raise Stay(f"{name}: the cached bytes do not match the pinned attachment")
        return out
    text = read_regular(pointer, 1 << 20)[:1024] if os.path.lexists(pointer) else b""
    match = catalog.LFS.fullmatch(text)
    if match:  # an LFS object: the pinned Git blob is its pointer, which names the bytes
        if blob_id(text) != pin:
            raise Stay(f"{name}: the cached LFS pointer does not match its pinned Git blob")
        if len(data) != int(match[2]) or sha256(data) != match[1].decode():
            raise Stay(f"{name}: the cached bytes do not match the pinned LFS object")
        out.append((f"corpus-inputs/pointers/{family}/{name}", text))
    elif blob_id(data) != pin or data.startswith(b"version https://git-lfs"):
        raise Stay(f"{name}: the cached bytes do not match the pinned Git blob")
    return out


def scene_files(item, max_bytes, baseline):
    """([(sent name, bytes)], manifest) for one scene, or Stay with the reason it is not sent."""
    if item["kind"] != "blend":
        raise Stay("archive inputs and native configs are handled on this machine")
    left, files = max_bytes, []
    names = [item["path"]]
    names += [d for d in item["dependencies"] if os.path.lexists(catalog.CACHE / "cache" / item["family"] / d)]
    if baseline and item.get("reference") and os.path.lexists(
            catalog.CACHE / "cache" / item["family"] / item["reference"]):
        names.append(item["reference"])
    for name in dict.fromkeys(names):
        got = proven(item["family"], name, left)
        left -= sum(len(data) for _, data in got)
        if left < 0:
            raise Stay("the scene and its sidecars exceed --max-mib")
        files += got
    manifest = [dict(path=name.split("/", 1)[1], sha256=sha256(data), bytes=len(data)) for name, data in files]
    return files, manifest


def unpack(archive, dest):
    """Extract a worker's result by allowlisted name and bounded size. Raises ValueError on anything else."""
    dest.mkdir()
    total, seen = 0, set()
    with tarfile.open(archive, "r:gz") as tar:
        for count, member in enumerate(tar, 1):
            parts = member.name.split("/")
            ok = member.isfile() and not member.issparse() and member.name not in seen and (
                member.name in ("report.json", "host.json")
                or (len(parts) == 2 and CASE.match(parts[0]) and MEMBER.match(parts[1])))
            if not ok or count > RETURN_MEMBERS or not 0 <= member.size <= RETURN_FILE:
                raise ValueError(f"unexpected entry in the returned results: {member.name[:80]!r}")
            total += member.size
            if total > RETURN_TOTAL or shutil.disk_usage(dest).free < member.size + (1 << 30):
                raise ValueError("the returned results exceed the size limit or the free disk space")
            seen.add(member.name)
            target = dest.joinpath(*parts)
            target.parent.mkdir(exist_ok=True)
            source, left = tar.extractfile(member), member.size
            with target.open("xb") as output:
                while left:
                    block = source.read(min(left, 1 << 20))
                    if not block:
                        raise ValueError("short entry in the returned results")
                    output.write(block)
                    left -= len(block)
    if "report.json" not in seen:
        raise ValueError("the returned results have no report.json")


class Farm:
    def __init__(self, args, ids, items, backends, controller, corpus):
        if args.reduce:
            raise FarmError("--reduce replays mutations on one machine; run it without --farm")
        if not 1 <= args.farm_batch <= host.MAX_IDS:
            raise FarmError(f"--farm-batch takes 1 to {host.MAX_IDS} scenes per job")
        if not 0 <= args.farm_wait <= 3600:
            raise FarmError("--farm-wait takes 0 to 3600 seconds")
        self.args, self.ids, self.items, self.backends, self.corpus = args, ids, items, backends, corpus
        self.remote = ["metal"] if args.farm_metal else [b for b in backends if b in FARMED]
        if not self.remote:
            raise FarmError("the farm renders cpu and cuda; add --backend cpu or --backend cuda "
                            "(Metal renders on this Mac from the farm's export and reference)")
        self.controller = controller
        self.local_ok = not controller and not args.farm_only
        try:
            self.sha, kept, _ = test_workers.snapshot()
            tree = set(test_workers.split0(test_workers.git("ls-tree", "-r", "-z", "--name-only", self.sha)))
        except test_workers.Usage as exc:
            raise FarmError(f"cannot take the public snapshot: {exc}") from None
        self.kept = len(kept)
        missing = [p for p in REQUIRED if p not in tree]
        if missing:
            raise FarmError("the public snapshot lacks %s; add them to SNAPSHOT_UNTRACKED in "
                            "tools/test_workers.py or commit them" % ", ".join(missing))
        leaked = [p for p in tree if test_workers.matches(p, FORBIDDEN)]
        if leaked:
            raise FarmError("refusing to send a snapshot with local-only paths: " + ", ".join(sorted(leaked)[:5]))
        pinned = test_workers.git("rev-parse", self.sha + ":corpus/sources.json").decode().strip()
        if pinned != blob_id((ROOT / "corpus/sources.json").read_bytes()):
            raise FarmError("corpus/sources.json changed while the snapshot was taken; rerun")
        env = dict(os.environ)
        if "BR_WORKERS" not in env and os.path.lexists(test_workers.LOCAL_WORKERS):
            env["BR_WORKERS"] = str(test_workers.LOCAL_WORKERS)
        try:
            self.fleet = dispatch.Fleet.load(env)
            targets = dispatch.remote_workers(env, self.fleet, args.device)
        except dispatch.DispatchError as exc:
            raise FarmError(str(exc)) from None
        self.workers, self.excluded, self.absent_workers = {}, {}, {}
        results = self.probe(targets)
        # A sleeping WSL distribution can take longer than one probe to start; ask those once more.
        slow = [t for t, info in results.items() if isinstance(info, Exception) and "timed out" in str(info)]
        results.update(self.probe(slow))
        for (device, where), info in results.items():
            if isinstance(info, Exception):
                self.absent_workers[device] = where  # may answer later in a long run
            self.admit(device, where, info)
        # Nobody answers: a network blip looks the same as an idle farm, so ask again for a while.
        deadline = time.monotonic() + args.farm_wait
        while not self.workers and self.absent_workers and time.monotonic() < deadline:
            print("farm: no worker answers yet (%s); asking again for up to %d s (--farm-wait)" % (
                ", ".join(self.absent_workers), deadline - time.monotonic()), file=sys.stderr, flush=True)
            time.sleep(min(10, max(0.1, deadline - time.monotonic())))
            for (device, where), info in self.probe(list(self.absent_workers.items())).items():
                if self.admit(device, where, info):
                    del self.absent_workers[device]
        # What each scene would send, proven now, so a plan and a run agree.
        self.sendable, self.stay = {}, {}
        for i, key in enumerate(ids):
            try:
                self.sendable[i] = scene_files(items[key], args.max_mib << 20, args.baseline)
            except Stay as exc:
                self.stay[i] = str(exc)

    def probe(self, targets):
        return dispatch.probe_all(targets, time.monotonic() + dispatch.PROBE_TIMEOUT, lambda line: None,
                                  self.fleet) if targets else {}

    def admit(self, device, where, info):
        """Take a probed worker into the pool, or record why it is left out. True when it joined."""
        if isinstance(info, Exception):
            self.excluded[device] = "unreachable: " + dispatch.brief(info)
            return False
        facts = info.get("host") or {}
        lacks = [b for b in self.remote if b not in info.get("backends", [])]
        found = facts.get("blender")
        if lacks:
            self.excluded[device] = "offers no %s%s" % (" or ".join(lacks), " (%s)" % info["missing"]
                                                          if info.get("missing") else "")
        elif not found or found["series"] not in ("", host.SERIES):
            other = facts.get("blender_other") or (found or {}).get("series")
            self.excluded[device] = "no Blender %s%s" % (host.SERIES, f" (has {other})" if other else "")
        else:
            self.excluded.pop(device, None)
            self.workers[device] = dict(host=where, backends=info["backends"], facts=facts,
                                        speed=self.fleet.speed(device))
            return True
        return False

    def spec(self, indexes):
        a = self.args
        return json.dumps(dict(ids=[self.ids[i] for i in indexes], backends=self.remote, size=a.size, spp=a.spp,
                               reference_seed=a.reference_seed, reference_spp=a.reference_spp,
                               depth=a.depth, seed=a.seed, timeout=a.timeout, max_mib=a.max_mib,
                               memory_mib=a.memory_mib, disk_reserve_mib=a.disk_reserve_mib, mutation=a.mutation,
                               aux=a.aux, baseline=a.baseline, ingest=a.ingest), separators=(",", ":"), sort_keys=True)

    def plan(self):
        scenes = []
        for i, key in enumerate(self.ids):
            if i in self.sendable and self.workers:
                scenes.append(dict(id=key, route="farm", files=self.sendable[i][1]))
            else:
                reason = self.stay.get(i) or "no worker can take corpus jobs"
                scenes.append(dict(id=key, route="local" if self.local_ok else "none", reason=reason))
        return dict(snapshot=self.sha, kept_local=self.kept, backends=dict(farm=self.remote, local=[
            b for b in self.backends if b not in self.remote]), workers={d: dict(backends=w["backends"], **w["facts"])
                                                                   for d, w in self.workers.items()},
                    excluded=self.excluded, local_fallback=self.local_ok, scenes=scenes)

    # ------------------------------------------------------------ rows

    def absent(self, i, reason, route="none"):
        """Rows for a scene that ran nowhere."""
        item, rows = self.items[self.ids[i]], []
        for backend in self.backends:
            row = self.corpus.base_row(item, f"{i:04}-{self.args.mutation}", self.args.mutation)
            row.update(status="skipped", detail=reason, backend=backend, stage="route",
                       provenance=dict(route=route, stages={}))
            rows.append(row)
        return rows

    def accept(self, i, rows, device, job, case, manifest):
        """Check one scene's returned rows against what was sent; a mismatch becomes an error row."""
        key = self.ids[i]
        sent = {entry["path"].split("/", 2)[2]: entry["sha256"] for entry in manifest
                if entry["path"].startswith("cache/")}
        out = []
        for row in rows:
            problem = None
            main = sent.get(self.items[key]["path"])
            if row.get("input_sha256", main) != main:
                problem = "the worker's input hash differs from the bytes sent"
            elif any(sent.get(name) != value for name, value in row.get("sidecar_sha256", {}).items()):
                problem = "the worker used a sidecar that was not sent"
            if self.args.ingest and row.get("metrics"):
                proof = row.get("ingestion", {})
                if (proof.get("source_sha256") != main or proof.get("replay") != "exact"
                        or not proof.get("package_id")):
                    problem = "missing or mismatched ingestion replay"
            meta = row.get("metadata")
            if not problem and isinstance(meta, dict):
                if not str(meta.get("blender", "")).startswith(host.SERIES + "."):
                    problem = f"the reference came from Blender {meta.get('blender')!r}, not {host.SERIES}"
                elif (meta.get("seed"), meta.get("spp")) not in ((None, None), (self.args.reference_seed, self.args.reference_spp)):
                    problem = "the reference used other settings than requested"
            scene = case / "scene.br"
            if not problem and row.get("scene_sha256") and (
                    not scene.is_file() or self.corpus.digest(scene) != row["scene_sha256"]):
                problem = "the returned scene.br does not match the worker's hash"
            stages = dict(row.get("provenance", {}).get("stages", {}))
            row["provenance"] = dict(route="farm", device=device, job=job, snapshot=self.sha, stages=stages)
            if isinstance(meta, dict):
                pin = catalog.families().get("blender", {}).get("revision", "")
                row["provenance"]["blender"] = dict(version=meta.get("blender"), build=meta.get("build"),
                                                    matches_pin=bool(meta.get("build")) and pin.startswith(
                                                        str(meta.get("build"))))
            row["folder"] = case.name
            row["farm_replay"] = row.get("replay", "") + " --farm --device " + device
            if self.args.farm_only:
                row["farm_replay"] += " --farm-only"
            if self.args.farm_metal:
                row["farm_replay"] += " --farm-metal"
            if problem:
                row.update(status="error", stage="provenance", detail="uncertain provenance: " + problem)
                row.pop("metrics", None)
            out.append(row)
        return out

    def metal(self, i, rows, case):
        """Local rows for the backends workers never run, from one scene's accepted worker rows."""
        local = [b for b in self.backends if b not in self.remote]
        if not local or not rows:
            return []
        first = rows[0]
        base = {k: v for k, v in first.items() if k not in (
            "backend", "replay", "farm_replay", "metrics", "renderer_sha256", "resources")}
        if "blender" in first.get("resources", {}):
            base["resources"] = dict(blender=first["resources"]["blender"])
        if "metrics" in first or first["status"] in ("pass", "fail", "omission"):
            base.update(status="ok", stage="cycles", detail="")  # the export and reference finished
        out = []
        for backend in local:
            if self.controller:
                row = dict(json.loads(json.dumps(base)), backend=backend)
                if row["status"] == "ok":
                    row.update(status="skipped", stage="route",
                               detail="Metal renders only on the Mac; this controller renders nothing")
                out.append(row)
                continue
            row = self.corpus.render(self.args, case, json.loads(json.dumps(base)), backend)
            row["provenance"]["route"] = "farm+local"
            out.append(row)
        return out

    # ------------------------------------------------------------ distribution

    def run(self, folder, report, record, local):
        args = self.args
        lock = threading.Lock()
        waiting = deque(i for i in range(len(self.ids)) if i in self.sendable and self.workers)
        tried = {i: set() for i in waiting}
        failures = {i: 0 for i in waiting}
        alive = dict.fromkeys(self.workers, 0)  # consecutive failed jobs per live worker
        flying = {}
        events = queue.Queue()
        cancel = threading.Event()
        stage = folder / ".farm"
        stage.mkdir()
        jobs = []
        farm = report["farm"] = dict(
            snapshot=self.sha, kept_local=self.kept, workers={
                d: dict(backends=w["backends"], **w["facts"]) for d, w in self.workers.items()},
            excluded=dict(self.excluded), jobs=jobs, fallback=[], hosts={},
            sent={self.ids[i]: m for i, (_, m) in self.sendable.items()} if self.workers else {})
        counter = [0]
        losses = {}
        farm["losses"] = losses

        def idle():
            with lock:
                return not (waiting or any(flying.values()))

        def reachable(device, where, waits):
            """Probe a worker that is not answering until it does, the waits run out or the work is gone."""
            for wait in waits:
                if cancel.wait(wait) or idle():
                    return False
                info = self.probe([(device, where)])[(device, where)]
                if not isinstance(info, Exception):
                    with lock:
                        return self.admit(device, where, info)
            return False

        def gone():
            return ("no corpus worker is left (%s)" % "; ".join(
                f"{d}: {why}" for d, why in sorted(self.excluded.items())))[:400]

        def settle():
            """Under lock: hand scenes no live worker may still try to this machine."""
            for i in list(waiting):
                if not (set(alive) - tried[i]) or failures[i] >= ATTEMPTS:
                    waiting.remove(i)
                    events.put(("stay", i, "its farm job failed on %s" % ", ".join(sorted(tried[i]))
                                if tried[i] else gone()))

        def take(device):
            with lock:
                mine = [i for i in waiting if device not in tried[i]]
                if not mine:
                    return []
                size, picked = 0, []
                for i in mine:
                    weight = sum(len(data) for _, data in self.sendable[i][0])
                    if picked and (failures[i] or failures[picked[0]] or len(picked) >= args.farm_batch
                                   or size + weight > JOB_BYTES):
                        break
                    picked.append(i)
                    size += weight
                for i in picked:
                    waiting.remove(i)
                flying[device] = picked
                counter[0] += 1
                return [counter[0], picked]

        def worker(device, where, joined=True):
            if not joined:  # unreachable when the run began: it may still join a long run
                if not reachable(device, where, REJOIN):
                    return
                with lock:
                    alive[device] = 0
                    farm["workers"][device] = dict(backends=self.workers[device]["backends"],
                                                   **self.workers[device]["facts"])
                    farm["excluded"].pop(device, None)
                events.put(("note", f"{device} answered and joined the run"))
            while not cancel.is_set():
                got = take(device)
                if not got:
                    with lock:
                        if device not in alive or not (waiting or any(flying.values())):
                            return
                    time.sleep(0.2)
                    continue
                number, picked = got
                name = f"job-{number:03}"
                # Each scene has its own verified manifest, but a shared pinned
                # texture must occur only once in the transport archive.
                files = list(dict.fromkeys(f for i in picked for f in self.sendable[i][0]))
                channels = 1 + len(self.remote) * (4 if args.aux else 1)
                limit = BUILD_ALLOWANCE + 120 + args.timeout * channels * len(picked)
                entry = dict(job=name, device=device, backends=self.remote, ids=[self.ids[i] for i in picked],
                             sent_bytes=sum(len(d) for _, d in files), outcome="running")
                start = time.monotonic()
                with lock:
                    jobs.append(entry)
                events.put(("assigned",))
                outcome = problem = None
                try:
                    cache = dispatch.run_on(self.fleet, device, where, self.sha, self.remote[0],
                                            ["--corpus", str(stage / (name + ".tar.gz")), self.spec(picked)],
                                            limit, cancel, files)
                    entry["cache"] = cache
                    entry["returned_bytes"] = (stage / (name + ".tar.gz")).stat().st_size
                    unpack(stage / (name + ".tar.gz"), stage / name)
                    (stage / (name + ".tar.gz")).unlink()
                    returned = json.loads((stage / name / "report.json").read_text())
                    rows = self.check_report(returned, picked)
                    limits = returned.get("limits") if isinstance(returned.get("limits"), dict) else {}
                    outcome = "done"
                except TimeoutError as exc:
                    outcome, problem = "failed", "deadline: " + dispatch.brief(exc)
                except (RuntimeError, ValueError, OSError, KeyError, TypeError, tarfile.TarError, EOFError) as exc:
                    text = str(exc)
                    if cancel.is_set():
                        outcome, problem = "cancelled", "cancelled"
                    elif isinstance(exc, RuntimeError) and "corpus capability:" in text:
                        outcome, problem = "incapable", dispatch.brief(text.split("corpus capability:")[1])
                    elif isinstance(exc, RuntimeError) and dispatch.UNREACHED.search(text):
                        outcome, problem = "lost", dispatch.brief(text)
                    else:
                        outcome, problem = "failed", dispatch.summary(text) if isinstance(exc, RuntimeError) \
                            else "bad results: " + dispatch.brief(text)
                entry.update(outcome=outcome, seconds=round(time.monotonic() - start, 1))
                if problem:
                    entry["detail"] = problem[:400]
                (stage / (name + ".tar.gz")).unlink(missing_ok=True)
                with lock:
                    flying.pop(device, None)
                    if outcome == "done":
                        alive[device] = 0
                        events.put(("done", picked, rows, device, name, limits))
                        continue
                    shutil.rmtree(stage / name, ignore_errors=True)
                    if outcome == "cancelled":
                        waiting.extendleft(reversed(picked))
                        return
                    retire = outcome == "incapable"
                    if outcome == "lost":
                        losses[device] = losses.get(device, 0) + 1
                        retire = losses[device] >= LOSSES
                    if outcome == "failed":
                        alive[device] += 1
                        retire = alive[device] >= 2
                        for i in picked:
                            tried[i].add(device)
                            failures[i] += 1
                    waiting.extendleft(reversed(picked))
                    if retire:
                        del alive[device]
                        self.excluded[device] = farm["excluded"][device] = f"retired ({outcome}): {problem}"[:300]
                    events.put(("note", f"{device} {name} {outcome}: {problem}" + (
                        "; retired for this run" if retire else "")))
                    settle()
                    if retire:
                        return
                if outcome == "lost":  # its scenes are already waiting for anyone; see whether it comes back
                    back = reachable(device, where, REST)
                    with lock:
                        if not back:
                            alive.pop(device, None)
                            self.excluded[device] = farm["excluded"][device] = f"retired (lost): {problem}"[:300]
                            settle()
                    if not back:
                        if not idle():
                            events.put(("note", f"{device} did not answer again; retired for this run"))
                        return
                    events.put(("note", f"{device} answers again; resuming"))

        threads = [threading.Thread(target=worker, args=(d, w["host"]), daemon=True)
                   for d, w in self.workers.items()]
        late = [threading.Thread(target=worker, args=(d, where, False), daemon=True)
                for d, where in self.absent_workers.items()] if self.workers else []
        for i in sorted(self.stay):
            events.put(("stay", i, self.stay[i]))
        if not self.workers:
            reason = "no worker can take corpus jobs" + (
                " (%s)" % "; ".join(f"{d}: {why}" for d, why in self.excluded.items()) if self.excluded else "")
            print("farm: %s; %s" % (reason[:600], "running on this machine" if self.local_ok else
                                    "nothing renders"), file=sys.stderr, flush=True)
            for i in sorted(self.sendable):
                events.put(("stay", i, reason))
        for t in threads + late:
            t.start()
        done = set()
        try:
            while len(done) < len(self.ids):
                try:
                    event = events.get(timeout=0.5)
                except queue.Empty:
                    if not any(t.is_alive() for t in threads) and events.empty():
                        with lock:
                            left = [i for i in range(len(self.ids)) if i not in done]
                            for i in left:
                                if i in waiting:
                                    waiting.remove(i)
                                events.put(("stay", i, gone()))
                    continue
                if event[0] in ("assigned", "note"):
                    # Publish assignments and losses on the same thread as results.
                    record([])
                    if event[0] == "note":
                        print("farm:", event[1], file=sys.stderr, flush=True)
                elif event[0] == "stay":
                    _, i, reason = event
                    if i in done:
                        continue
                    done.add(i)
                    farm["fallback"].append(dict(id=self.ids[i], reason=reason,
                                                 route="local" if self.local_ok else "none"))
                    if self.local_ok:
                        rows = local(i, self.ids[i])
                        for row in rows:
                            row.setdefault("provenance", dict(stages={})).update(route="local-fallback",
                                                                               reason=reason)
                    else:
                        rows = self.absent(i, ("this controller renders nothing itself; " if self.controller else
                                               "--farm-only; ") + reason)
                    record(rows)
                else:
                    _, picked, rows, device, name, limits = event
                    facts = stage / name / "host.json"
                    if facts.is_file() and device not in farm["hosts"]:
                        try:
                            farm["hosts"][device] = dict(json.loads(facts.read_text()), limits=limits)
                        except ValueError:
                            pass
                    for position, i in enumerate(picked):
                        if i in done:
                            continue
                        done.add(i)
                        source = stage / name / f"{position:04}-{args.mutation}"
                        case = folder / f"{i:04}-{args.mutation}"
                        if source.is_dir():
                            source.rename(case)
                        else:
                            case.mkdir()
                        mine = self.accept(i, [r for r in rows if r["id"] == self.ids[i]], device, name, case,
                                           self.sendable[i][1])
                        mine += self.metal(i, mine, case)
                        record(mine)
                    shutil.rmtree(stage / name, ignore_errors=True)
        except KeyboardInterrupt:
            cancel.set()
            for t in threads:
                t.join(30)
            raise
        finally:
            cancel.set()
            shutil.rmtree(stage, ignore_errors=True)
        counts = {}
        for row in report["results"]:
            counts[(row["id"], row["backend"])] = counts.get((row["id"], row["backend"]), 0) + 1
        expected = {(key, backend) for key in self.ids for backend in self.backends}
        if set(counts) != expected or any(n != 1 for n in counts.values()):
            print("farm: the run does not hold exactly one row per scene and backend", file=sys.stderr)
            return 1
        return 0

    def check_report(self, returned, picked):
        """The rows of a worker's report, once it is the report this job asked for. Raises ValueError."""
        a = self.args
        ids = [self.ids[i] for i in picked]
        settings = returned.get("settings", {})
        wanted = dict(seed=a.seed, size=a.size, spp=a.spp, depth=a.depth, mutation=a.mutation, aux=a.aux,
                      reference_seed=a.reference_seed, reference_spp=a.reference_spp,
                      baseline=a.baseline, ingest=a.ingest, timeout=a.timeout, max_mib=a.max_mib)
        if returned.get("schema") != 1 or any(settings.get(k) != v for k, v in wanted.items()):
            raise ValueError("the returned report used other settings than this job")
        rows = returned.get("results")
        keys = [(r.get("id"), r.get("backend")) for r in rows] if isinstance(rows, list) else None
        if keys is None or sorted(keys) != sorted((k, b) for k in ids for b in self.remote):
            raise ValueError("the returned report does not hold one row per scene and backend")
        for row in rows:
            position = ids.index(row["id"])
            if row.get("folder") != f"{position:04}-{a.mutation}" or row.get("mutation") != a.mutation \
                    or not isinstance(row.get("status"), str) or "trials" in row:
                raise ValueError("a returned row does not match its scene")
        return rows
