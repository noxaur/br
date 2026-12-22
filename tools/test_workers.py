"""Run make test's public renderer checks on trusted workers, on the working tree as it is now.

  python3 tools/test_workers.py [--all] [--backend cpu|metal|cuda] [--plan] [--base REV] [--timeout SECONDS] [--verbose]

Snapshot. The working tree is shipped, not HEAD, and never all of HEAD: a temporary index holds
only HEAD's regular files on the SNAPSHOT_TRACKED allowlist (src/, tests/, tools/, the build files
and the public scenes/*.br) and then takes every uncommitted edit and deletion of such a file, plus
untracked files on the strict SNAPSHOT_UNTRACKED allowlist (the public black-box, camera shift, Sun,
Sun visibility, area light, coat, transmission, environment, portal and water tests and their data, new renderer sources under src/,
and the corpus runner with its pinned catalog, never a corpus input). LOCAL_ONLY
paths (results/, assets/, Liberty Prime, Blender files, keys) never ship, even when tracked. git
commit-tree turns the index into a commit object with HEAD as parent and a fixed author and date,
so the same tree always has the same SHA and the workers' executable cache is reused; workers
receive only git archive of that tree. No branch, ref, index or file in the checkout changes.
Anything else stays on this machine and is listed as kept local: ignored files, private assets,
untracked files outside the allowlist, symlinks or paths under a symlinked directory, names with a
tab, newline, carriage return, backslash or leading quote, and files over MAX_FILE bytes.

Selection. Each test is a fixture, python3 tests/NAME.py EXE on one backend (br run --fixture
NAME). The suites are SUITES: on cpu, every check of make test (tools/check.py) that needs only the
renderer, plus dense, blackbox and camera_shift; on cuda and metal, the renderer checks that
support the backend. Every backend also runs the Blender-free public gates when the snapshot has
them: coat, transmission, environment, sun_frozen (tests/sun.py EXE --frozen), sun_visibility_frozen (tests/sun_visibility.py EXE
--blender none), portal_mirror, portal_mix, portal_emission, ellipse_light_parity, rectangle_light_parity, noise_ramp, noise_density, shader_context, shader_bump, shader_procedural, shader_closures, transparent, pixel_jitter, cycles_sampling, emitter_geometry, point_instances, hair and sky
(all with --blender none), water_paths and cli_args.
Tests that need Blender or NumPy, or take other arguments, never
run on workers and are listed as skipped. On Omarchy (the controller, detected exactly as br run does)
nothing builds or tests locally. The unified br test command passes --all, optionally restricted
to one --backend. Standalone invocations without either flag select affected fixtures since the
base (merge base with upstream, origin/main or main, else HEAD), including working tree edits.
Renderer sources pick their backends, a test script
or its data directory picks that test, a helper module picks the tests that import it, and the
job tools pick every backend. --all selects every suite on every backend.

Distribution. Workers come from BR_WORKERS when it is set (empty turns the file off), else from
this checkout's private build/test-workers when it exists, else ~/.config/br/workers, with the same
checks as br run (tools/workers.py); br run itself never reads build/test-workers. Every configured
device except Omarchy and this machine is probed, as br run --device auto does. Each reachable (worker, backend) slot takes the next test for its backend, longest
first, one at a time, so the work spreads over all suitable workers. A worker that cannot be
reached or drops mid-job is retired and its test moves to another slot of the same backend.

Exit status: 0 when every selected test that a worker could take passed. 1 when a test failed,
when a selected test could not finish because its workers were lost, or on the controller when
no worker can run the cpu suite. 2 for usage or workers file errors. Backends no reachable worker
offers are skipped with a SKIP line, never silently. --plan prints the snapshot and selection
without probing or running anything.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import fnmatch
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import dispatch, hrid  # noqa: E402

BACKENDS = ("cpu", "cuda", "metal")
MAX_FILE = 4 << 20
MAX_TOTAL = 64 << 20
JOB_TIMEOUT = 1800.0
# This checkout's private workers file for make test, used when BR_WORKERS is unset (build/ is ignored).
LOCAL_WORKERS = ROOT / "build" / "test-workers"
# Tracked paths whose uncommitted edits workers may receive.
SNAPSHOT_TRACKED = ("src/*", "tests/*", "tools/*", "scenes/*.br", "Cargo.toml", "Cargo.lock", "build.rs",
                    "rust-toolchain.toml", "Makefile", "br",
                    # The pinned corpus catalog and its scene lists, for tools/corpus.py run --farm.
                    "corpus/sources.json", "corpus/pilot.txt", "corpus/expanded.txt", "corpus/broad.txt")
# Untracked paths workers may receive. Nothing else untracked ever leaves this machine.
SNAPSHOT_UNTRACKED = (
    "tools/hrid.py", "tests/saved_artifacts.py",
    "src/film/film_bridge.py", "tests/mixed_parity.py", "tests/mixed_parity/*.br", "tests/mixed_parity/*.json",
    "tests/medium_fields.py", "tests/surface_optics.py", "tests/shutter.py", "tests/production_film.py",
    "tests/camera_film.py", "tests/geometry_assets.py", "tests/ribbons.py", "tests/transport.py", "tests/shader_layers.py",
    "tests/blackbox*.py", "tests/camera_shift.py", "tests/camera_shift/*.py", "tests/camera_shift/*.br",
    "tests/camera_shift/*.ref.pfm", "tests/camera_shift/*.json", "tests/camera_shift/.gitignore",
    "tests/sun.py", "tests/sun_visibility.py", "tests/sun/*.py", "tests/sun/*.br", "tests/sun/*.json",
    "tests/ellipse_light_parity.py", "tests/rectangle_light_parity.py", "tests/noise_ramp.py", "tests/noise_density.py",
    "tests/shader_closures.py", "tests/transparent.py", "tests/pixel_jitter.py", "tests/cycles_sampling.py",
    "tests/emitter_geometry.py", "tests/point_instances.py", "tests/hair.py", "tests/sky.py",
    "tests/shader_exports.py", "tests/shader_groups.py", "tests/shader_transforms.py",
    "tests/shader_context.py", "tests/shader_bump.py", "tests/shader_procedural.py",
    "tests/environment.py", "tests/coat.py", "tests/transmission.py",
    "tests/portal_mirror.py", "tests/portal_mix.py", "tests/portal_emission.py",
    "tests/water.py", "tests/water_paths.py", "tests/water/*.py", "tests/water/*.br", "tests/water/*.json",
    "tests/cycles_correctness.py", "tests/cycles_correctness_open.py", "tests/cycles_correctness/*.br",
    "tests/cycles_correctness/*.json",
    "src/*.rs", "src/*.h", "src/*.cuh", "src/*.cu", "src/*.inc", "src/*.mm",
    # The corpus runner and its pinned catalog, for tools/corpus.py run --farm. Corpus inputs never ship
    # in a snapshot: tools/corpus_farm.py sends each one only after proving it against these pins.
    "tools/corpus.py", "tools/corpus_catalog.py", "tools/corpus_images.py", "tools/corpus_host.py",
    "tools/ingest.py", "tools/ingest_lower.py", "tools/ingest_blend.py", "tools/ingest_sandbox.py",
    "tools/blender/ingest.py", "tools/blender/ingest_snapshot.py",
    "tools/blender/corpus.py", "tools/blender/uv_bake.py", "tools/osl_subset.py",
    "corpus/sources.json", "corpus/pilot.txt", "corpus/expanded.txt", "corpus/broad.txt",
)
# Never shipped, even when tracked or matched above.
LOCAL_ONLY = ("results/*", "assets/*", "build/*", "target/*", "*liberty_prime*", "*Liberty*",
              "*.blend", "*.blend[0-9]*", "*.exr", ".env*", "*.pem", "*.key", "*/__pycache__/*")
ROOT_FILES = {"Cargo.toml", "Cargo.lock", "build.rs", "rust-toolchain.toml"}
SNAPSHOT_AUTHOR = {"GIT_AUTHOR_NAME": "br test snapshot", "GIT_AUTHOR_EMAIL": "br-snapshot@localhost",
                   "GIT_COMMITTER_NAME": "br test snapshot", "GIT_COMMITTER_EMAIL": "br-snapshot@localhost"}

# Renderer checks that run on GPU backends (tools/check.py's CUDA list, Makefile's black-box targets).
GPU_SUITE = {"cuda": ["inputs", "dense", "cuda_fp64", "split_sequence", "blackbox", "camera_shift"],
             "metal": ["inputs", "slices", "dense", "split_sequence", "blackbox", "camera_shift"]}
# Always on cpu, beside the renderer checks read from tools/check.py.
CPU_EXTRA = ["dense", "blackbox", "camera_shift"]
# Blender-free public gates for every backend: fixture name -> script the snapshot must have.
GATES = {"coat": "tests/coat.py", "transmission": "tests/transmission.py", "environment": "tests/environment.py",
         "sun_frozen": "tests/sun.py", "sun_visibility_frozen": "tests/sun_visibility.py",
         "medium_fields": "tests/medium_fields.py",
         "surface_optics": "tests/surface_optics.py",
         "shutter": "tests/shutter.py",
         "production_film": "tests/production_film.py",
         "mixed_parity": "tests/mixed_parity.py",
         "camera_film": "tests/camera_film.py",
         "geometry_assets": "tests/geometry_assets.py",
         "transport": "tests/transport.py",
         "shader_layers": "tests/shader_layers.py",
         "shader_context": "tests/shader_context.py",
         "shader_bump": "tests/shader_bump.py",
         "shader_procedural": "tests/shader_procedural.py",
         "shader_closures": "tests/shader_closures.py",
         "transparent": "tests/transparent.py",
         "noise_ramp": "tests/noise_ramp.py",
         "noise_density": "tests/noise_density.py",
         "pixel_jitter": "tests/pixel_jitter.py",
         "cycles_sampling": "tests/cycles_sampling.py",
         "emitter_geometry": "tests/emitter_geometry.py",
         "point_instances": "tests/point_instances.py",
         "hair": "tests/hair.py",
         "cli_args": "tests/cli_args.py",
         "sky": "tests/sky.py",
         "ellipse_light_parity": "tests/ellipse_light_parity.py",
         "rectangle_light_parity": "tests/rectangle_light_parity.py",
         "portal_mirror": "tests/portal_mirror.py", "portal_mix": "tests/portal_mix.py",
         "portal_emission": "tests/portal_emission.py", "water_paths": "tests/water_paths.py",
         "cycles_correctness": "tests/cycles_correctness.py"}
# Used only when tools/check.py cannot be read.
CPU_FALLBACK = ["inputs", "properties", "cpu_boundaries", "split_sequence"]
# Scripts each fixture runs, for change selection.
SCRIPTS = {"dense": ("tests/metal_dense.py", "tests/cuda_dense.py"), "sun_frozen": ("tests/sun.py",),
           "sun_visibility_frozen": ("tests/sun_visibility.py",)}
# Characters the index-info and stdin-paths line protocols, or C-quoting, could misread.
UNSAFE_NAME = re.compile(r'[\t\n\r\\]|^"')
# Rough relative durations, so long tests start first.
WEIGHT = {"blackbox": 6, "camera_shift": 5, "properties": 4, "dense": 4, "split_sequence": 3,
          "cuda_fp64": 3, "glass_parity": 3, "scene_parity": 3, "sky_parity": 3}
# Paths that change how every job is built or run.
INFRA = ("tools/job_worker.py", "tools/job_transport.py", "tools/job_reverse.py", "tools/job_cache.py",
         "tools/job_fingerprint.py", "tools/compute_queue.py", "tools/contention.py", "tools/hrid.py",
         "tools/cuda_preflight.py", "Makefile", "Cargo.toml", "Cargo.lock", "build.rs",
         "rust-toolchain.toml")
CONTROLLER_FIX = ("Omarchy is the controller: make test builds and tests nothing here and needs a worker. "
                  "Add a trusted Linux worker to the workers file (BR_WORKERS, else ~/.config/br/workers; "
                  "see tools/workers.py), set BR_MAC_HOST, or connect the Mac with "
                  "python3 tools/job_reverse.py connect")


class Usage(Exception):
    pass


def say(text, stream=sys.stdout):
    print(text, file=stream, flush=True)


def git(*args, env=None, input=None, check=True):
    proc = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, input=input,
                          env=None if env is None else dict(os.environ, **env))
    if check and proc.returncode:
        raise Usage("git %s failed: %s" % (" ".join(args[:2]), proc.stderr.decode(errors="replace").strip()))
    return proc.stdout


def matches(path, patterns):
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def split0(data):
    return [p for p in data.decode("utf-8", "surrogateescape").split("\0") if p]


# ---------------------------------------------------------------- snapshot

def unsafe(path):
    """Why path must not ship, or None. Checks the name and every directory on the way."""
    if UNSAFE_NAME.search(path) or any(p in ("", ".", "..") for p in path.split("/")):
        return "unsafe file name"
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return "unsafe file name"
    parent = ROOT
    for part in path.split("/")[:-1]:
        parent = parent / part
        try:
            if not stat.S_ISDIR(os.lstat(parent).st_mode):
                return "under a symlink or non-directory %s" % parent.relative_to(ROOT)
        except FileNotFoundError:
            return None
    return None


def snapshot():
    """(sha, kept, touched): a commit of allowlisted HEAD files plus every shippable working-tree change,
    the paths kept local with why, and the shipped paths that differ from HEAD."""
    head = git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    tracked = split0(git("diff", "--name-only", "--no-renames", "-z", "HEAD", "--"))
    untracked = split0(git("ls-files", "--others", "--exclude-standard", "-z"))
    kept, add, remove, total = [], [], [], 0

    def keep(path, why):
        kept.append((path, why))

    base = []  # (mode, blob, path) of HEAD files that may ship
    for entry in split0(git("ls-tree", "-r", "-z", "--full-tree", head)):
        meta, path = entry.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            continue  # symlinks and submodules never ship
        if matches(path, SNAPSHOT_TRACKED) and not matches(path, LOCAL_ONLY) and not UNSAFE_NAME.search(path):
            base.append((mode, blob, path))
    shipped = {path for _, _, path in base}

    for path, allowed in [(p, SNAPSHOT_TRACKED) for p in tracked] + [(p, SNAPSHOT_UNTRACKED) for p in untracked]:
        if matches(path, LOCAL_ONLY):
            keep(path, "private or local-only")
            continue
        if not matches(path, allowed):
            keep(path, "not on the snapshot allowlist")
            continue
        why = unsafe(path)
        if why:
            keep(path, why)
            if path in shipped:
                remove.append(path)  # never fall back to HEAD's copy of a path that is no longer safe
            continue
        try:
            info = os.lstat(ROOT / path)
        except FileNotFoundError:
            if path in shipped:
                remove.append(path)
            continue
        if not stat.S_ISREG(info.st_mode):
            keep(path, "not a regular file")
            continue
        if info.st_size > MAX_FILE or total + info.st_size > MAX_TOTAL:
            keep(path, "too large to ship (%d bytes)" % info.st_size)
            continue
        total += info.st_size
        add.append((path, "100755" if info.st_mode & 0o111 else "100644"))
    with tempfile.TemporaryDirectory(prefix="br-snapshot-") as tmp:
        env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
        git("read-tree", "--empty", env=env)
        info = "".join("%s %s\t%s\n" % entry for entry in base)
        if add:
            blobs = git("hash-object", "-w", "--stdin-paths",
                        input="".join(p + "\n" for p, _ in add).encode(), env=env).decode().split()
            if len(blobs) != len(add):
                raise Usage("git hash-object returned %d objects for %d files" % (len(blobs), len(add)))
            info += "".join("%s %s\t%s\n" % (mode, blob, path) for (path, mode), blob in zip(add, blobs))
        if info:
            git("update-index", "--add", "--index-info", input=info.encode(), env=env)
        if remove:
            git("update-index", "--force-remove", "-z", "--stdin", input="".join(p + "\0" for p in remove).encode(),
                env=env)
        tree = git("write-tree", env=env).decode().strip()
    when = "@%s +0000" % git("show", "-s", "--format=%ct", head).decode().strip()
    env = dict(SNAPSHOT_AUTHOR, GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    message = "br test snapshot of the working tree on %s\n" % head
    sha = git("commit-tree", "--no-gpg-sign", tree, "-p", head, env=env, input=message.encode()).decode().strip()
    return sha, kept, sorted({p for p, _ in add} | set(remove))


# ---------------------------------------------------------------- selection

def cpu_suite():
    """Fixture names of make test's renderer-only checks (tools/check.py), plus CPU_EXTRA."""
    names, skipped = [], []
    try:
        spec = importlib.util.spec_from_file_location("br_check_for_workers", ROOT / "tools/check.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        checks = module.CHECKS
    except Exception as exc:  # noqa: BLE001 - an unreadable check list falls back to the basics
        say("test_workers: cannot read tools/check.py (%s); using the basic cpu suite" % dispatch.brief(exc),
            sys.stderr)
        return CPU_FALLBACK + CPU_EXTRA, []
    for check in checks:
        cmd = [str(c) for c in check.cmd]
        script = cmd[1] if len(cmd) > 1 else ""
        name = PurePosixPath(script).stem
        shaped = (len(cmd) == 3 and cmd[2] == "build/br" and PurePosixPath(script).parent == PurePosixPath("tests")
                  and dispatch.FIXTURE_NAME.fullmatch(name))
        if shaped and not check.needs:
            names.append(name)
        elif script.startswith("tests/") and script.endswith(".py"):
            why = ("needs " + " and ".join(check.needs)) if check.needs else "takes more than the renderer"
            skipped.append((check.name, script, why))
    return list(dict.fromkeys(names + CPU_EXTRA)), skipped


def gates(sha):
    """GATES the snapshot has a script for and this checkout's job worker can run as a fixture."""
    try:
        spec = importlib.util.spec_from_file_location("br_worker_for_workers", ROOT / "tools/job_worker.py")
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        runs = lambda name, script: worker.fixture_script(name, "cpu")[0] == script  # noqa: E731
    except Exception:  # noqa: BLE001 - without the worker no alias is known
        runs = lambda name, script: script == "tests/%s.py" % name  # noqa: E731
    have = set(split0(git("ls-tree", "-r", "-z", "--name-only", sha, "--", *GATES.values())))
    return [name for name, script in GATES.items() if script in have and runs(name, script)]


def scripts_of(name):
    return SCRIPTS.get(name, ("tests/%s.py" % name,))


def imports(sha, name):
    """Module names a fixture's scripts import at top level, read from the snapshot."""
    found = set()
    for script in scripts_of(name):
        text = git("show", "%s:%s" % (sha, script), check=False).decode(errors="replace")
        for line in text.splitlines():
            m = re.match(r"\s*(?:from\s+([\w.]+)\s+import\s+([\w, ]+)|import\s+([\w., ]+))", line)
            if m:
                found.update(w.strip().split(".")[0] for w in re.split(r"[ ,]+", " ".join(filter(None, m.groups()))))
    return found


def base_commit(rev):
    if rev:
        return dispatch.resolve_commit(rev, ROOT)
    for ref in ("@{upstream}", "origin/main", "main"):
        out = git("merge-base", "HEAD", ref, check=False).decode().strip()
        if re.fullmatch(r"[0-9a-f]{40,64}", out):
            return out
    return git("rev-parse", "HEAD").decode().strip()


def backends_for(path):
    """Backends whose renderer a changed path can affect."""
    if not path.startswith("src/"):
        return set(BACKENDS) if path in INFRA or path in ROOT_FILES else set()
    name = PurePosixPath(path).name
    if name.startswith("cuda") or name.endswith((".cu", ".cuh")):
        return {"cuda"}
    if name.startswith("metal") or name.endswith((".mm", ".metal")) or ".metal." in name:
        return {"metal"}
    if path.startswith("src/gpu/") or name.endswith((".inc", ".h")) or name.startswith("gpu"):
        return {"cuda", "metal"}
    return set(BACKENDS)


def select(sha, suites, changed, everything):
    """{backend: [fixture]} for the changed paths, or every suite with everything."""
    if everything:
        return {b: list(s) for b, s in suites.items()}
    picked = {b: set() for b in suites}
    whole = set()
    for path in changed:
        whole |= backends_for(path)
    for backend in whole & set(suites):
        picked[backend] = set(suites[backend])
    tests = [PurePosixPath(p) for p in changed if p.startswith("tests/")]
    if tests:
        modules = {}
        for path in tests:
            parts = path.parts
            if len(parts) == 2 and path.suffix == ".py":
                modules[path.stem] = path
        for backend, suite in suites.items():
            for name in suite:
                own = {PurePosixPath(s).stem for s in scripts_of(name)} | {name}
                hit = any(len(p.parts) > 2 and p.parts[1] in own for p in tests)
                hit = hit or any(m in own for m in modules)
                if not hit and modules:
                    hit = bool(set(modules) & imports(sha, name))
                if hit:
                    picked[backend].add(name)
    return {b: [n for n in suites[b] if n in names] for b, names in picked.items() if names}


# ---------------------------------------------------------------- distribution

class Board:
    """Shared queues and results, one queue per backend."""

    def __init__(self, selected, update):
        self.update = update
        self.lock = threading.Condition()
        self.pending = {b: len(names) for b, names in selected.items()}
        self.queues = {b: deque(sorted(names, key=lambda n: -WEIGHT.get(n, 1))) for b, names in selected.items()}
        self.passed, self.failed, self.lost = [], [], []
        self.alive = {b: 0 for b in selected}

    def take(self, backend, cancel):
        # Do not retire idle workers until the final outstanding job is accounted
        # for. A host dropping its last job can still need a replacement.
        with self.lock:
            q = self.queues[backend]
            self.lock.wait_for(lambda: q or not self.pending[backend] or cancel.is_set())
            return q.popleft() if q and not cancel.is_set() else None

    def finish(self, backend, name, device, error=None):
        with self.lock:
            if error is None:
                self.passed.append((backend, name, device))
            else:
                self.failed.append((backend, name, device, error))
            self.update(backend, name, device, "fail" if error is not None else "pass", error)
            self.pending[backend] -= 1
            if not self.pending[backend]:
                self.lock.notify_all()
            return len(self.failed)


def worker_loop(board, fleet, slot, sha, timeout, cancel, verbose, first):
    device, host, backend = slot[:3]
    while not cancel.is_set():
        name, first = first or board.take(backend, cancel), None
        if name is None:
            return
        with board.lock:
            board.update(backend, name, device, "running")
        start = time.monotonic()
        try:
            dispatch.run_on(fleet, device, host, sha, backend, ["--fixture", name], timeout, cancel)
        except Exception as exc:  # noqa: BLE001 - every failure is reported, none is swallowed
            text = str(exc)
            if cancel.is_set():
                return
            if not isinstance(exc, TimeoutError) and (dispatch.UNREACHED.search(text)
                                                      or not isinstance(exc, RuntimeError)):
                with board.lock:
                    board.alive[backend] -= 1
                    board.update(backend, name, None, "pending")
                    board.queues[backend].appendleft(name)
                    left = board.alive[backend]
                    board.lock.notify_all()
                say("WORKER LOST %s (%s): %s; %s" % (device, backend, dispatch.brief(text),
                    "moving %s to another %s worker" % (name, backend) if left else
                    "no %s worker is left" % backend), sys.stderr)
                return
            if board.finish(backend, name, device, text) > 3 and not verbose:
                continue
            say("FAIL %s %s on %s (%.0f s): %s" % (backend, name, device, time.monotonic() - start,
                                                   dispatch.summary(text)), sys.stderr)
            if verbose:
                say("\n".join("    " + line for line in text.splitlines()), sys.stderr)
            continue
        board.finish(backend, name, device)
        if verbose:
            say("ok   %s %s on %s (%.0f s)" % (backend, name, device, time.monotonic() - start))


def failure_reason(error):
    """Keep SSH addresses and transport diagnostics out of the fleet log."""
    message = str(error).lower()
    if "permission denied" in message or "authentication" in message:
        return "SSH authentication failed"
    if "host key verification failed" in message or "identification has changed" in message:
        return "SSH host key rejected"
    if "connection refused" in message:
        return "SSH refused"
    if "resolve hostname" in message or "unreachable" in message or "no route" in message:
        return "check VPN, DNS or route"
    if "timed out" in message or isinstance(error, TimeoutError):
        return "timeout (power or network unknown)"
    return "worker probe failed"


def recover(target, relay, kinds, board, fleet, cancel, deadline):
    name, _ = target
    sent = 0
    next_send = 0
    while not cancel.is_set() and time.monotonic() < deadline:
        with board.lock:
            if not any(board.pending[b] for b in kinds):
                return None
        if sent < 3 and time.monotonic() >= next_send:
            try:
                result = subprocess.run(
                    ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
                     "-oClearAllForwardings=yes", "-oForwardAgent=no", "--", relay, "wake " + name],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    timeout=min(8, max(0.1, deadline - time.monotonic())))
                acknowledged = result.returncode == 0 and result.stdout.strip() == b"sent"
            except (OSError, subprocess.TimeoutExpired):
                acknowledged = False
            sent += 1
            if sent == 1 or not acknowledged:
                state = "packet sent, awaiting worker" if acknowledged else "relay unavailable or denied"
                say(f"wake {name}: {state}", sys.stderr)
            next_send = time.monotonic() + 30
            if not acknowledged and sent == 1:
                return None
        info = dispatch.probe_all([target], deadline, lambda _: None, fleet)[target]
        if not isinstance(info, Exception):
            return info
        if failure_reason(info) in ("SSH authentication failed", "SSH host key rejected"):
            say(f"wake {name}: {failure_reason(info)}", sys.stderr)
            return None
        with board.lock:
            board.lock.wait_for(lambda: cancel.is_set() or not any(board.pending[b] for b in kinds),
                                timeout=min(5, max(0, deadline - time.monotonic())))
    if not cancel.is_set():
        say(f"wake {name}: worker still unavailable", sys.stderr)
    return None


def distribute(selected, slots, fleet, sha, timeout, verbose, results, update):
    board = Board(selected, update)
    cancel = threading.Event()
    threads = []

    def start_slots(batch):
        new = []
        with board.lock:
            for slot in batch:
                board.alive[slot[2]] += 1
                q = board.queues[slot[2]]
                first = q.popleft() if q else None
                new.append(threading.Thread(target=worker_loop, daemon=True,
                    args=(board, fleet, slot, sha, timeout, cancel, verbose, first)))
        for thread in new:
            thread.start()
            threads.append(thread)

    start = time.monotonic()
    notice = 30
    # The private inventory is bounded. All wake attempts share one boot window.
    pool = ThreadPoolExecutor(max_workers=max(1, len(results)))
    try:
        start_slots(slots)
        waking = {}
        for target, info in results.items():
            entry = fleet.entries.get(target[0])
            if not entry or not entry.wake or not isinstance(info, Exception):
                continue
            relay, supported = entry.wake
            kinds = supported.intersection(selected)
            if kinds and failure_reason(info).startswith("timeout"):
                waking[pool.submit(recover, target, relay, kinds, board, fleet, cancel, start + 120)] = target
        for future in as_completed(waking):
            target = waking[future]
            info = future.result()
            if info is None:
                continue
            results[target] = info
            joined = [slot for b in selected for slot in dispatch.ranked({target: info}, b, fleet)]
            say("worker ready: %s (%s)" % (target[0], ", ".join(s[2] for s in joined) or "no eligible backend"), sys.stderr)
            slots.extend(joined)
            start_slots(joined)
        for t in threads:
            while t.is_alive():
                t.join(0.5)
                elapsed = time.monotonic() - start
                if elapsed >= notice:
                    with board.lock:
                        say(f"Workers: {len(board.passed)} passed, {len(board.failed)} failed, "
                            f"{sum(board.pending.values())} outstanding ({elapsed:.0f}s elapsed)", sys.stderr)
                    notice *= 2
    except KeyboardInterrupt:
        cancel.set()
        with board.lock:
            board.lock.notify_all()
        for t in threads:
            t.join(30)
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    for backend, q in board.queues.items():
        board.lost.extend((backend, name) for name in q)
    return board


# ---------------------------------------------------------------- main

def parse(argv):
    parser = argparse.ArgumentParser(prog="tools/test_workers.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", "--worker", action="append", default=[])
    parser.add_argument("--fixture", action="append", help="only these worker fixtures (repeatable)")
    parser.add_argument("--report", type=Path, help="write Blender-free per-fixture evidence as JSON")
    parser.add_argument("--backend", choices=BACKENDS, help="run the full suite on only this backend")
    parser.add_argument("--all", action="store_true", help="every suite on every backend, not only what changed")
    parser.add_argument("--plan", action="store_true", help="print the snapshot and selection, run nothing")
    parser.add_argument("--base", metavar="REV", help="select tests for changes since REV")
    parser.add_argument("--timeout", type=float, default=JOB_TIMEOUT, help="seconds per test job")
    parser.add_argument("--verbose", action="store_true", help="probes, kept-local files and full failure output")
    opt = parser.parse_args(argv)
    if not (opt.timeout > 0 and opt.timeout < float("inf")):
        parser.error("--timeout must be a positive number of seconds")
    return opt


def write_json(path, data):
    """Readers must see either the old complete report or the new one."""
    if path.exists() and not path.is_file():
        raise OSError(f"expected a regular report file: {path}")
    tmp = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(data, tmp, indent=2)
            tmp.write("\n")
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def inventory(devices):
    env = dict(os.environ)
    if "BR_WORKERS" not in env and os.path.lexists(LOCAL_WORKERS):
        env["BR_WORKERS"] = str(LOCAL_WORKERS)
    fleet = dispatch.Fleet.load(env)
    return fleet, dispatch.remote_workers(env, fleet, devices)


def main(argv=None):
    opt = parse(sys.argv[1:] if argv is None else argv)
    controller = dispatch.is_omarchy()
    evidence = dict(schema=1, snapshot=None, live_requested=False, results=[])

    if os.environ.get("BR_TEST_RUN"):
        evidence["run"] = os.environ["BR_TEST_RUN"]

    def setup_error(message, status=2):
        say(message, sys.stderr)
        if opt.report and not opt.plan:
            opt.report.parent.mkdir(parents=True, exist_ok=True)
            evidence["diagnostic"] = message
            write_json(opt.report, evidence)
        return status

    try:
        sha, kept, touched = snapshot()
        base = base_commit(opt.base)
    except (Usage, dispatch.DispatchError) as exc:
        return setup_error(f"test_workers: {exc}")
    evidence["snapshot"] = sha
    head = git("rev-parse", "HEAD").decode().strip()
    # What the base and HEAD differ by, plus the uncommitted changes that ship; never the files left out.
    changed = sorted(set(split0(git("diff", "--name-only", "--no-renames", "-z", base, head, "--"))) | set(touched))
    cpu, cpu_skipped = cpu_suite()
    public = gates(sha)
    suites = {b: list(dict.fromkeys(n + public)) for b, n in {"cpu": cpu, **GPU_SUITE}.items()}
    selected = select(sha, suites, changed, opt.all or opt.backend)
    if opt.backend:
        selected = {opt.backend: suites[opt.backend]}
    elif controller:
        selected["cpu"] = list(suites["cpu"])  # nothing ran locally
    elif not opt.all:
        selected.pop("cpu", None)  # make test already ran the cpu checks here
    if opt.fixture:
        selected = {b: [n for n in names if n in opt.fixture] for b, names in suites.items()
                    if not opt.backend or opt.backend == b}
        missing = set(opt.fixture).difference(*selected.values())
        if missing:
            return setup_error("unknown worker fixture for selected backend(s): " + ", ".join(sorted(missing)))
    selected = {b: n for b, n in selected.items() if n}

    evidence["results"] = [dict(backend=b, fixture=n, status="not run")
                           for b, names in selected.items() for n in names]

    def report():
        if opt.report and not opt.plan:
            opt.report.parent.mkdir(parents=True, exist_ok=True)
            evidence["counts"] = {
                backend: dict(Counter(row["status"] for row in evidence["results"] if row["backend"] == backend))
                for backend in suites if any(row["backend"] == backend for row in evidence["results"])
            }
            write_json(opt.report, evidence)
    report()
    detail = opt.verbose or opt.plan
    if detail:
        say("remote tests on %s (working tree snapshot of HEAD %s)" % (sha[:12], head[:12]))
    if kept and detail:
        say("kept local: %d path%s%s" % (len(kept), "" if len(kept) == 1 else "s",
                                         "" if opt.verbose else " (--verbose lists them)"))
        if opt.verbose:
            for path, why in kept:
                say("  %s: %s" % (path, why))
    if "cpu" in selected and not detail and len(cpu_skipped) > 2:
        reasons = Counter(why for _, _, why in cpu_skipped)
        say("skip cpu on workers: " + ", ".join(f"{n} {why}" for why, n in reasons.items()))
    elif "cpu" in selected:
        covered = {GATES[g]: g for g in public}
        for name, script, why in cpu_skipped:
            part = (" (its Blender-free part runs as %s)" % covered[script]) if script in covered else ""
            say("skip cpu %s on workers: %s; it runs only with make test on a machine that has it%s"
                % (name, why, part))
    if opt.verbose:
        say("changed since %s: %s" % (base[:12], " ".join(changed) or "nothing"))

    def selection(names):
        return " ".join(names) if detail else f"{len(names)} fixtures"

    for backend in BACKENDS:
        if detail and backend in selected:
            say("selected %s: %s" % (backend, selection(selected[backend])))
    if not selected:
        say("no remote tests selected: no change since %s affects a renderer backend%s"
            % (base[:12], "" if controller else "; the cpu checks ran locally"))
        return 0
    if opt.plan:
        return 0

    try:
        fleet, targets = inventory(opt.device)
    except dispatch.DispatchError as exc:
        return setup_error(f"test_workers: {exc}", exc.status)
    if not targets:
        evidence["workers"] = {backend: [] for backend in selected}
        evidence["diagnostic"] = "no remote worker is configured"
        report()
        if controller or opt.fixture:
            fix = CONTROLLER_FIX if controller else "Configure a worker for --fixture."
            say("FAIL no remote worker is configured. " + fix, sys.stderr)
            return 1
        say("SKIP remote tests (%s): no remote worker is configured; add one to the workers file "
            "(tools/workers.py) or set BR_MAC_HOST" % ", ".join(selected))
        return 0
    results = dispatch.probe_all(targets, time.monotonic() + dispatch.PROBE_TIMEOUT, lambda _: None, fleet)
    unreachable = [(d, info) for (d, _), info in results.items() if isinstance(info, Exception)]
    if not detail and len(unreachable) > 3:
        say(f"{len(unreachable)} workers unreachable (showing 3)", sys.stderr)
        unreachable = unreachable[:3]
    for device, info in unreachable:
        say(f"worker unreachable: {device}: {failure_reason(info)}", sys.stderr)
    for (device, _), info in results.items():
        if opt.verbose and not isinstance(info, Exception):
            say(f"worker: {device}: backends {','.join(info.get('backends', []))}")
    slots = []
    for backend in selected:
        found = dispatch.ranked(results, backend, fleet)
        slots.extend(found)
        if found and detail:
            say("%s workers: %s" % (backend, " ".join(s[0] for s in found)))

    def record_workers():
        evidence["unreachable"] = [d for (d, _), i in results.items() if isinstance(i, Exception)]
        evidence["workers"] = {b: [slot[0] for slot in slots if slot[2] == b] for b in selected}

    rows = {(r["backend"], r["fixture"]): r for r in evidence["results"]}
    for row in rows.values():
        row["status"] = "pending"

    def update(backend, name, device, status, error=None):
        # Called under the board lock. A transient write failure must never
        # strand a slot or prevent its peers from draining the queue.
        row = rows[backend, name]
        row.update(status=status, device=device, updated=time.time())
        if error is not None:
            row["detail"] = dispatch.summary(error)
            row["replay"] = shlex.join(["./br", "run", "--device", device, "--backend", backend,
                                        "--commit", sha, "--fixture", name])
        try:
            report()
        except OSError as exc:
            say(f"worker progress unavailable: {exc}", sys.stderr)

    record_workers()
    report()
    try:
        board = distribute(selected, slots, fleet, sha, opt.timeout, opt.verbose, results, update)
    except KeyboardInterrupt:
        say("test_workers: interrupted; remote jobs were cancelled", sys.stderr)
        return 130
    record_workers()
    skipped = [b for b in selected if not evidence["workers"][b]]
    board.lost = [(b, n) for b, n in board.lost if b not in skipped]
    status = 0
    if opt.fixture:
        unserved = set(opt.fixture) - {n for b in selected if b not in skipped for n in selected[b]}
        if unserved:
            evidence["diagnostic"] = "no worker for: " + ", ".join(sorted(unserved))
            say("FAIL " + evidence["diagnostic"], sys.stderr)
            status = 1
    for backend in skipped:
        names = selected.pop(backend)
        if controller and (backend == "cpu" or opt.backend):
            say("FAIL %s tests (%s): no reachable worker offers the %s backend. %s"
                % (backend, selection(names), backend, CONTROLLER_FIX), sys.stderr)
            status = 1
        else:
            say("SKIP %s tests (%s): no reachable worker offers %s" % (backend, selection(names), backend))
    outcomes = {(b,n): ("pass",d) for b,n,d in board.passed}
    outcomes.update({(b,n): ("fail",d) for b,n,d,_ in board.failed})
    for b, name in board.lost:
        rows[b, name]["detail"] = "all eligible workers lost"
    for row in evidence["results"]:
        row["status"], row["device"] = outcomes.get((row["backend"],row["fixture"]), ("not run",None))
    report()
    reported = set()
    for backend, name in board.lost:
        if not opt.verbose and backend in reported:
            continue
        reported.add(backend)
        say("FAIL %s %s: not run, every %s worker was lost; check the workers above and rerun"
            % (backend, name, backend), sys.stderr)
    total = sum(len(n) for n in selected.values())
    say("remote tests: %d passed, %d failed, %d not run, of %d%s" % (
        len(board.passed), len(board.failed), len(board.lost), total,
        "" if not skipped else "; skipped backends: " + ", ".join(skipped)))
    if board.failed or board.lost:
        logs = opt.report.parent if opt.report else ROOT / "build/test-runs"
        logs.mkdir(parents=True, exist_ok=True)
        with hrid.log_file(logs, "workers-") as log:
            for i, (backend, name, device, error) in enumerate(board.failed):
                replay = shlex.join(["./br", "run", "--device", device, "--backend", backend,
                                     "--commit", sha, "--fixture", name])
                print(f"FAIL {backend} {name} on {device}\n{error}\nreplay {replay}", file=log)
                if i == 0:
                    say("replay " + replay, sys.stderr)
            for backend, name in board.lost:
                print(f"Not run: {backend} {name}", file=log)
        say(f"Worker failures: {log.name}", sys.stderr)
    return 1 if board.failed or board.lost or status else 0


if __name__ == "__main__":
    sys.exit(main())
