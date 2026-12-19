"""br run: send one render (or self-check) to the best device for it.

  br run [--device auto|local|omarchy|mac|NAME] [--backend auto|cpu|cuda|metal]
         [--timeout SECONDS] [--commit REV] [--verbose] [--grouped-lights]
         [--fp64-accum] [--split N | --split-sequence N]
         (--check | --fixture NAME | scene.br frame.pfm width height spp depth seed)

Devices
  local    this machine
  omarchy  the Linux/CUDA box, BR_OMARCHY_HOST (an SSH destination), or this
           machine when it is that box
  mac      the Metal Mac: this machine on macOS, else BR_MAC_HOST, else the
           socket ~/.cache/br/mac.sock left by a connected Mac worker. The Mac
           only runs the metal backend, and metal only runs on the Mac.
  NAME     a trusted worker from the workers file (tools/workers.py describes
           it: BR_WORKERS, else ~/.config/br/workers), reached over SSH,
           directly or into WSL2 behind a Windows OpenSSH server.

With auto, every configured device is probed in parallel (bounded by
PROBE_TIMEOUT) and the free slot with the best backend wins: GPU before CPU,
then the higher configured speed, then the lighter load. A busy slot (queued
jobs or load) is used only when every slot is busy; an unreachable one never.
If the chosen device cannot be reached when the job starts, the next best
one is tried. A pinned device or backend is never silently replaced; if it
cannot run the job, br run fails and says why.

--split N renders the frame as N parts with disjoint sample budgets and seeds
on every free device at once and merges them, so one expensive render
finishes sooner; tools/split_render.py documents the exact sample plan and
merge. Without --split nothing changes. A pinned --device keeps every part
there; a pinned --backend keeps every part on that backend.
--split-sequence N (opt-in, exclusive with --split) splits the same sample
budgets as consecutive ranges of the unsplit render's sample sequence, all
with the original seed. Every part job is sent as
  [--grouped-lights] [--fp64-accum] --sample-range START TOTAL scene frame w h COUNT depth SEED
with TOTAL the full spp. A worker or renderer without --sample-range fails
that part; it is never sent, or retried as, an ordinary render.

The job builds the given commit (default HEAD) resolved to a SHA, so
uncommitted edits are never shipped and never touched. A scene inside this
checkout is read from that commit, even if it is edited, deleted or a symlink
in the working tree; a scene outside the checkout is shipped as a file.
--fixture NAME runs tests/NAME.py from that commit, so a fixture needs only its
script committed; NAME is a simple identifier (letters, digits, _; at most 64)
and the script must be a regular file there, not a symlink. dense instead runs
tests/metal_dense.py (Metal, and CPU) or tests/cuda_dense.py (CUDA). Success prints
nothing; failures print one actionable line and exit nonzero
(2 usage, 1 failure, 124 deadline). The output frame must not exist yet.
--grouped-lights renders with the grouped light path of the CUDA or Metal
renderer. It needs an explicit --backend cuda or --backend metal and a render
(not --check or --fixture), and fails on a commit whose renderer for that
backend predates it rather than rendering without it.
--fp64-accum keeps each pixel's sample sum in double on the CUDA device and
writes the same float32 frame. It needs an explicit --backend cuda and a render,
goes to every part and retry of a split, and goes to the renderer literally:
a renderer that predates it rejects the extra argument and the job fails.
--verbose also reports routing and whether the job's build was a cache hit,
miss or bypass on the device that ran it ("cache unknown" for a peer that
predates that report).
"""
import argparse
import math
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import split_render, workers as worker_config  # noqa: E402

DEVICES = ("local", "omarchy", "mac")
BACKENDS = ("cpu", "cuda", "metal")
GPU = {"cuda", "metal"}
DEFAULT_TIMEOUT = 3600.0
PROBE_TIMEOUT = 10.0
# Probes run in parallel, at most this many at once.
PROBE_THREADS = 16
# Devices tried in turn when the chosen one cannot be reached as the job starts.
FALLBACKS = 3
# Transport failures that mean the device was not reached, so another may run the job.
UNREACHED = re.compile(r"could not connect|ended without a reply|connection (?:closed|reset|refused)|"
                       r"broken pipe|no Mac worker is connected|did not answer|disconnected", re.I)
# A slot whose load fraction reaches this is busy even with an empty queue.
BUSY_LOAD = 0.5
# --fixture NAME runs tests/NAME.py of the job's commit; the name is never a path.
FIXTURE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
# Fixtures that do not map to tests/NAME.py: dense picks its script by backend
# (tools/job_worker.py DENSE), so it needs one of these; sun_frozen and sun_visibility_frozen run
# the Blender-free parts of those gates (tools/job_worker.py ALIASES).
ALIASES = {"dense": ("tests/metal_dense.py", "tests/cuda_dense.py"),
           "sun_frozen": ("tests/sun.py",), "sun_visibility_frozen": ("tests/sun_visibility.py",)}
# Build cache results transport.run may return; anything else is reported as unknown.
CACHE_STATUSES = ("hit", "miss", "bypass")
GROUPED = "--grouped-lights"
FP64 = "--fp64-accum"
SAMPLE_RANGE = "--sample-range"
# Render operand limits, as every renderer and tools/job_worker.py enforce them.
LIMITS = (("width", 1, 16384), ("height", 1, 16384), ("spp", 1, 1000000), ("depth", 1, 128),
          ("seed", 0, 2147483647))
# Rust trim_start uses Unicode White_Space. Python also treats U+001C..U+001F as spaces.
RENDER_INTEGER = re.compile(r"[^\S\x1c-\x1f]*\+?([0-9]+)")
# Committed symlinks followed inside the commit before giving up.
MAX_LINKS = 16


class DispatchError(Exception):
    """An actionable failure; status is the process exit code."""

    def __init__(self, message, status=1):
        super().__init__(message)
        self.status = status


def brief(exc, limit=200):
    """One line of an exception: its last non-empty line, clipped."""
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    text = lines[-1] if lines else type(exc).__name__
    return text if len(text) <= limit else text[:limit - 3] + "..."


def summary(exc, limit=400):
    """One line for a job failure: the worker's FAIL header, the real reason, and its fix.

    The worker reports a failed step as "FAIL step (why)", the command, the end of its
    output and "fix: ...". Everything else (progress, the command, elided-line counts)
    is noise once the reason and the fix are known.
    """
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    if not lines:
        return type(exc).__name__
    fix = next((line for line in reversed(lines) if line.startswith("fix:")), None)
    start = max((i for i, line in enumerate(lines) if line.startswith("FAIL ")), default=None)
    if start is None:
        # No step header: the last line is the reason (e.g. "job_worker: ...").
        parts = [lines[-1] if fix is None or len(lines) < 2 else
                 next(line for line in reversed(lines) if not line.startswith("fix:")), fix]
    else:
        body = [line for line in lines[start + 1:] if not (
            line.startswith(("$ ", "fix:")) or re.fullmatch(r"\.\.\. \d+ earlier lines", line)
            # make's own "recipe failed" line repeats the step header.
            or re.match(r"(g?make|ninja)(\[\d+\])?: \*\*\*", line))]
        errors = [line for line in body if re.search(
            r"error|fail|assert|exception|traceback|not found|cannot|no such|denied|refused|"
            r"timed out|killed|abort", line, re.I) and not line.lower().startswith("traceback")]
        reason = (errors or body or [None])[-1]
        parts = [lines[start].removeprefix("FAIL ") + (f": {reason}" if reason else ""), fix]
    text = "; ".join(p.removeprefix("job_worker: ") for p in parts if p)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def transport():
    # Imported lazily so usage errors work, and tests can substitute it.
    try:
        from tools import job_transport
    except ImportError as exc:
        raise DispatchError(f"job transport unavailable ({exc}); update this checkout")
    return job_transport


def resource(backend):
    return "cpu" if backend == "cpu" else "gpu"


def mac_socket():
    return Path.home() / ".cache" / "br" / "mac.sock"


def is_mac():
    return platform.system() == "Darwin"


def is_omarchy():
    return platform.system() == "Linux" and "omarchy" in (
        platform.release() + " " + platform.node()).lower()


class Fleet:
    """The trusted workers file: extra SSH devices and per-device speeds."""

    def __init__(self, entries=()):
        self.entries = {w.name: w for w in entries}

    @classmethod
    def load(cls, env):
        try:
            return cls(worker_config.load(env))
        except worker_config.ConfigError as exc:
            raise DispatchError(str(exc), 2)

    def speed(self, device):
        entry = self.entries.get(device)
        return entry.speed if entry else 1.0

    def shell(self, device):
        entry = self.entries.get(device)
        return entry.via if entry else None

    def extra(self):
        """Configured SSH workers, in file order."""
        return [w.name for w in self.entries.values() if w.destination != "builtin"]


def host_of(device, env=None, fleet=None):
    """None means this machine. Raises DispatchError if the device is unconfigured."""
    env = os.environ if env is None else env
    entry = fleet.entries.get(device) if fleet else None
    if entry is not None and entry.destination != "builtin":
        return entry.destination
    if device == "local":
        return None
    if device == "mac":
        if is_mac():
            return None
        host = env.get("BR_MAC_HOST", "").strip()
        if host:
            return host
        # Only the Mac can SSH here, so the Mac worker connects in and leaves a
        # socket; a missing socket is checked without any network wait.
        sock = mac_socket()
        if sock.is_socket():
            return f"unix:{sock}"
        raise DispatchError(f"device mac: no Mac worker is connected ({sock} is missing); "
                            "start the Mac worker on the Mac, or set BR_MAC_HOST")
    if device == "omarchy":
        host = env.get("BR_OMARCHY_HOST", "").strip()
        if host:
            return host
        if is_omarchy():
            return None
        raise DispatchError("device omarchy: set BR_OMARCHY_HOST to its SSH destination "
                            "(e.g. export BR_OMARCHY_HOST=me@omarchy)")
    known = ", ".join(DEVICES + tuple(fleet.extra() if fleet else ()))
    raise DispatchError(f"unknown device {device!r}; use auto or one of {known} (add workers "
                        f"to {worker_config.path_of(env)[0] or 'the workers file'})", 2)


def device_backends(device, host, reported):
    """Backends the device may run: Metal only on the Mac, nothing but Metal there."""
    on_mac = device == "mac" or (host is None and is_mac())
    allowed = {"metal"} if on_mac else {"cpu", "cuda"}
    return [b for b in BACKENDS if b in reported and b in allowed]


def candidates(device_opt, env=None, fleet=None):
    """[(device, host)] to probe, one entry per distinct machine."""
    fleet = fleet or Fleet()
    if device_opt != "auto":
        return [(device_opt, host_of(device_opt, env, fleet))]
    out, seen = [], set()
    # Named devices first so a machine reachable as both is labelled by name.
    for device in ("omarchy", "mac", *fleet.extra(), "local"):
        try:
            host = host_of(device, env, fleet)
        except DispatchError:
            continue
        if (host, fleet.shell(device)) not in seen:
            seen.add((host, fleet.shell(device)))
            out.append((device, host))
    return out


def remote_workers(env, fleet, names):
    """Select test workers by name before deduplicating their SSH destinations."""
    targets = []
    seen = set()
    known = []
    controller = None
    for device in ("omarchy", "mac", *fleet.extra()):
        try:
            host = host_of(device, env, fleet)
        except DispatchError:
            continue
        key = (host, fleet.shell(device))
        if device == "omarchy":
            controller = key
            continue
        if host is None or key == controller:
            continue
        known.append(device)
        if (not names or device in names) and key not in seen:
            seen.add(key)
            targets.append((device, host))
    unknown = set(names) - set(known)
    if unknown:
        raise DispatchError("--device %s is not a remote worker in the workers file (known: %s)"
                            % (", ".join(sorted(unknown)), ", ".join(known) or "none"), 2)
    return targets


def probe_all(targets, deadline, log, fleet=None):
    """Probe in parallel. Returns {(device, host): info or Exception}."""
    budget = max(0.1, min(PROBE_TIMEOUT, deadline - time.monotonic()))
    api = transport()
    fleet = fleet or Fleet()

    def one(target):
        shell = fleet.shell(target[0])
        try:
            if shell:
                return api.probe(target[1], budget, shell=shell)
            return api.probe(target[1], budget)
        except Exception as exc:  # noqa: BLE001 - any probe failure means unreachable
            return exc

    with ThreadPoolExecutor(max_workers=max(1, min(PROBE_THREADS, len(targets)))) as pool:
        results = dict(zip(targets, pool.map(one, targets)))
    for (device, host), info in results.items():
        if isinstance(info, Exception):
            log(f"{device}: unreachable: {brief(info)}")
        else:
            log(f"{device}: backends {','.join(info.get('backends', [])) or 'none'} "
                f"queue {info.get('queue', {})} load {info.get('load', {})}"
                + (f" ({info['missing']})" if info.get("missing") else ""))
    return results


def slots(results, backend_opt):
    """Every (device, host, backend, busy, queue, load) a job could use."""
    out = []
    for (device, host), info in results.items():
        if isinstance(info, Exception):
            continue
        for backend in device_backends(device, host, info.get("backends", [])):
            if backend_opt != "auto" and backend != backend_opt:
                continue
            res = resource(backend)
            queue = int(info.get("queue", {}).get(res, 0) or 0)
            load = float(info.get("load", {}).get(res, 0.0) or 0.0)
            out.append((device, host, backend, queue > 0 or load >= BUSY_LOAD, queue, load))
    return out


def rank(slot, fleet=None):
    device, host, backend, busy, queue, load = slot
    speed = (fleet or Fleet()).speed(device)
    # Free before busy; then shorter queue, GPU over CPU, the faster device, lighter load,
    # local over remote.
    return (busy, queue, backend not in GPU, -speed, round(load, 2), host is not None, device)


def ranked(results, backend_opt, fleet=None):
    return sorted(slots(results, backend_opt), key=lambda slot: rank(slot, fleet))


def choose(results, device_opt, backend_opt, fleet=None):
    """Pick the best slot or raise DispatchError explaining why none fits."""
    usable = ranked(results, backend_opt, fleet)
    if usable:
        return usable[0]
    if device_opt != "auto":
        (device, host), info = next(iter(results.items()))
        where = device if host is None else f"{device} ({host})"
        if isinstance(info, Exception):
            if re.search(r"disk quota exceeded|no space left on device|\b(?:EDQUOT|ENOSPC)\b|TMPDIR cannot hold",
                         str(info), re.I):
                raise DispatchError(f"{device} scratch setup failed: {brief(info)}")
            raise DispatchError(f"device {where} is unreachable: {brief(info)}; "
                                f"check it is on and reachable, or use --device auto")
        offered = device_backends(device, host, info.get("backends", []))
        if backend_opt == "metal" and device != "mac":
            hint = "metal runs only on the Mac; use --device mac"
        elif device == "mac" or host is None and is_mac():
            hint = "the Mac runs only --backend metal"
        else:
            hint = f"it offers {', '.join(offered) or 'no backend'}; build the backend there " \
                   f"or pick another --backend"
        raise DispatchError(f"device {where} cannot run backend {backend_opt}: {hint}")
    reached = [d for (d, _), info in results.items() if not isinstance(info, Exception)]
    if not results:
        raise DispatchError("no device configured; set BR_OMARCHY_HOST or BR_MAC_HOST, "
                            "or use --device local")
    if not reached:
        why = "; ".join(f"{d}: {brief(info)}" for (d, _), info in results.items())
        raise DispatchError(f"no device is reachable ({why})")
    raise DispatchError(f"no reachable device ({', '.join(reached)}) offers backend "
                        f"{backend_opt}; use --verbose to see what each offers")


def resolve_commit(rev, root=ROOT):
    try:
        proc = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "--quiet",
                               "--end-of-options", f"{rev}^{{commit}}"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise DispatchError(f"cannot run git to resolve --commit {rev}: {brief(exc)}")
    sha = proc.stdout.strip()
    if proc.returncode or len(sha) != 40:
        raise DispatchError(f"--commit {rev} is not a commit in {root}; "
                            f"commit or fetch it first", 2)
    return sha


def dirty(root=ROOT):
    """True when tracked files have uncommitted edits (they are not shipped)."""
    proc = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                           "--untracked-files=no"], capture_output=True, text=True)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _git(root, *args):
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise DispatchError(f"cannot run git: {brief(exc)}")


def _tree_entry(root, sha, rel):
    """(mode, object) of rel in commit sha, or None if it is not there."""
    proc = _git(root, "ls-tree", "-z", "--full-tree", sha, "--", rel)
    for entry in proc.stdout.split("\0"):
        meta, _, name = entry.partition("\t")
        if name == rel:
            mode, _, rest = meta.partition(" ")
            return mode, rest.partition(" ")[2]
    return None


def committed_scene(root, sha, rel, shown):
    """The repo-relative path of the regular file rel names in commit sha.

    Committed symlinks are followed inside the commit only; one leaving the repository is
    refused rather than resolved on this machine.
    """
    path = PurePosixPath(rel)
    for _ in range(MAX_LINKS):
        entry = _tree_entry(root, sha, str(path))
        if entry is None:
            raise DispatchError(f"scene {shown} is not in commit {sha[:12]} (as {path}); "
                                f"commit it first or pick --commit", 2)
        mode, obj = entry
        if mode in ("100644", "100755"):
            return str(path)
        if mode != "120000":
            raise DispatchError(f"scene {shown} is not a file in commit {sha[:12]} (as {path})", 2)
        target = _git(root, "cat-file", "blob", obj).stdout
        parts = []
        for part in (path.parent / target).parts if not target.startswith("/") else ["/"]:
            if part == "/" or part == ".." and not parts:
                raise DispatchError(f"scene {shown} is a symlink in commit {sha[:12]} that "
                                    f"leaves the repository ({path} -> {target})", 2)
            if part == "..":
                parts.pop()
            elif part != ".":
                parts.append(part)
        if not parts:
            raise DispatchError(f"scene {shown} is not a file in commit {sha[:12]}", 2)
        path = PurePosixPath(*parts)
    raise DispatchError(f"scene {shown}: too many symlinks in commit {sha[:12]}", 2)


def fixture_args(name, sha, root=ROOT):
    """['--fixture', name] once its script is a regular file in commit sha."""
    scripts = ALIASES.get(name, (f"tests/{name}.py",))
    found = [_tree_entry(root, sha, script) for script in scripts]
    if any(entry and entry[0] in ("100644", "100755") for entry in found):
        return ["--fixture", name]
    shown = " or ".join(scripts)
    if any(found):
        raise DispatchError(f"fixture {name}: {shown} is not a regular file in commit "
                            f"{sha[:12]} (symlinks and directories are refused); "
                            f"commit the script itself", 2)
    raise DispatchError(f"fixture {name}: {shown} is not in commit {sha[:12]}; commit it, "
                        f"pick a --commit that has it, or check the name", 2)


def scene_path(value, sha, root=ROOT):
    """Absolute path to send for the scene operand.

    Inside the checkout (by its spelling, never by following a working-tree symlink) the scene
    is the commit's blob: it need not exist here, and a symlink resolves only within the commit.
    Outside the checkout it is an existing local file, which the transport ships.
    """
    root = Path(root).resolve()
    lexical = Path(os.path.abspath(value))
    rel = None
    try:
        rel = lexical.relative_to(root)
    except ValueError:
        # The checkout spelled through a symlinked prefix (macOS /var is /private/var): the
        # ancestor that resolves to the checkout, so no link inside the checkout is followed.
        rel = next((lexical.relative_to(a) for a in lexical.parents if a.resolve() == root), None)
    if rel is None:
        real = lexical.resolve()
        try:
            # The checkout reached through a symlinked prefix (or a link into it).
            rel = real.relative_to(root)
        except ValueError:
            if real.is_file():
                return str(real)
            if not Path(value).is_absolute() and _tree_entry(root, sha, Path(value).as_posix()):
                rel = Path(value)  # repo-relative, given from outside the checkout
            else:
                raise DispatchError(f"scene {value} does not exist", 2)
    if not rel.parts or ".." in rel.parts:
        raise DispatchError(f"scene {value} is not a file in the repository", 2)
    return str(root / committed_scene(root, sha, rel.as_posix(), value))


def render_args(values, sha, root=ROOT):
    """Validate the 7 render operands; return them as strings with absolute paths."""
    scene, frame, *numbers = values
    parsed = []
    # The renderers' own limits, checked before anything is probed, planned or sent.
    for (name, low, high), text in zip(LIMITS, numbers):
        # The renderer's spelling: optional leading whitespace and +, then ASCII digits only.
        # Python's int() would also take 4_0, trailing spaces and non-ASCII digits.
        match = RENDER_INTEGER.fullmatch(text)
        if not match:
            raise DispatchError(f"{name} must be an integer, got {text!r}", 2)
        # Strip padding before converting so even long operands stay below Python's digit cap.
        digits = match[1].lstrip("0") or "0"
        if len(digits) > len(str(high)):
            raise DispatchError(f"{name} must be from {low} to {high}, got {digits!r}", 2)
        value = int(digits)
        if not low <= value <= high:
            raise DispatchError(f"{name} must be from {low} to {high}, got {value}", 2)
        parsed.append(str(value))
    # Never clobber: refuse anything already at the output path, symlinks included.
    frame = Path(os.path.abspath(frame))
    if os.path.lexists(frame):
        raise DispatchError(f"output {frame} already exists; remove it or pick a new path", 2)
    if not frame.parent.is_dir():
        raise DispatchError(f"output directory {frame.parent} does not exist", 2)
    return [scene_path(scene, sha, root), str(frame), *parsed]


def parse(argv):
    parser = argparse.ArgumentParser(
        prog="br run", description="Render on the best available device.",
        epilog="See the docstring of tools/dispatch.py for routing rules.")
    parser.add_argument("--device", default="auto", metavar="auto|local|omarchy|mac|NAME",
                        help="where to run; NAME is a worker from the workers file")
    parser.add_argument("--backend", choices=("auto",) + BACKENDS, default="auto")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                        help=f"overall deadline including probes (default {DEFAULT_TIMEOUT:g})")
    parser.add_argument("--commit", default="HEAD", metavar="REV")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--check", action="store_true", help="run the self-check instead")
    parser.add_argument("--fixture", metavar="NAME", help="run a named noninteractive fixture job")
    parser.add_argument(GROUPED, dest="grouped_lights", action="store_true",
                        help="render with the grouped light path (needs --backend cuda or metal)")
    parser.add_argument(FP64, dest="fp64_accum", action="store_true",
                        help="accumulate samples in double on the device (needs --backend cuda)")
    parser.add_argument("--split", type=int, metavar="N",
                        help="render N sample parts on every free device and merge them")
    parser.add_argument("--split-sequence", type=int, metavar="N",
                        help="like --split, but as N consecutive ranges of one sample sequence")
    parser.add_argument("job", nargs="*",
                        metavar="scene.br frame.pfm width height spp depth seed")
    # Options may come between the render operands, as with any other command line.
    opt = parser.parse_intermixed_args(argv)
    if (opt.check + (opt.fixture is not None) + bool(opt.job) != 1
            or opt.job and len(opt.job) != 7):
        parser.error("give one of --check, --fixture NAME, or exactly: "
                     "scene.br frame.pfm width height spp depth seed")
    if opt.fixture is not None and not FIXTURE_NAME.fullmatch(opt.fixture):
        parser.error(f"--fixture {opt.fixture!r} is not a fixture name; give the NAME of "
                     f"tests/NAME.py (letters, digits and _, not starting with a digit, "
                     f"at most 64)")
    if opt.grouped_lights and opt.backend not in GPU:
        parser.error(f"{GROUPED} runs only on the CUDA and Metal renderers; add --backend cuda "
                     f"or --backend metal (not {opt.backend})")
    if opt.grouped_lights and not opt.job:
        parser.error(f"{GROUPED} applies to a render, not --check or --fixture")
    if opt.fp64_accum and opt.backend != "cuda":
        parser.error(f"{FP64} runs only on the CUDA renderer; add --backend cuda "
                     f"(not {opt.backend})")
    if opt.fp64_accum and not opt.job:
        parser.error(f"{FP64} applies to a render, not --check or --fixture")
    if opt.device != "auto" and not worker_config.NAME.match(opt.device):
        parser.error(f"--device {opt.device!r} is not a device name; use auto, local, omarchy, "
                     f"mac or a worker NAME from the workers file")
    if opt.split is not None and not opt.job:
        parser.error("--split applies to a render, not --check or --fixture")
    if opt.split is not None and not 1 <= opt.split <= split_render.MAX_PARTS:
        parser.error(f"--split must be from 1 to {split_render.MAX_PARTS}")
    if opt.split_sequence is not None:
        if opt.split is not None:
            parser.error("give --split or --split-sequence, not both")
        if not opt.job:
            parser.error("--split-sequence applies to a render, not --check or --fixture")
        if not 1 <= opt.split_sequence <= split_render.MAX_PARTS:
            parser.error(f"--split-sequence must be from 1 to {split_render.MAX_PARTS}")
    if not (math.isfinite(opt.timeout) and opt.timeout > 0):
        parser.error("--timeout must be a positive finite number of seconds")
    mac = opt.device == "mac" or opt.device == "local" and is_mac()
    if mac and opt.backend not in ("auto", "metal"):
        parser.error("the Mac runs only --backend metal")
    if opt.backend == "metal" and not mac and opt.device != "auto":
        parser.error("--backend metal runs only on --device mac")
    return opt


def dispatch(opt, *, log, root=ROOT, env=None):
    deadline = time.monotonic() + opt.timeout

    def check_deadline(when):
        if time.monotonic() >= deadline:
            raise DispatchError(f"the {opt.timeout:g}s deadline passed {when}; "
                                f"raise --timeout", 124)

    sha = resolve_commit(opt.commit, root)
    if opt.check:
        args = []
    elif opt.fixture is not None:
        args = fixture_args(opt.fixture, sha, root)
    else:
        args = render_args(opt.job, sha, root)
        if getattr(opt, "fp64_accum", False):
            args = [FP64, *args]
        if opt.grouped_lights:
            args = [GROUPED, *args]
    sequence = getattr(opt, "split_sequence", None)
    if opt.split is not None or sequence is not None:
        try:  # usage errors before probing
            if sequence is not None:
                split_render.sequence_plan(int(args[-3]), int(args[-1]), sequence)
            else:
                split_render.plan(int(args[-3]), int(args[-1]), opt.split)
        except split_render.SplitError as exc:
            raise DispatchError(str(exc), exc.status)
    if opt.commit == "HEAD" and dirty(root):
        log(f"uncommitted edits are not included; running {sha[:12]}")
    log(f"commit {sha}")
    env = os.environ if env is None else env
    fleet = Fleet.load(env)
    targets = candidates(opt.device, env, fleet)
    check_deadline("before probing devices")
    results = probe_all(targets, deadline, log, fleet)
    # Probes cut short by the deadline say nothing about the devices.
    check_deadline("while probing devices")
    choice = choose(results, opt.device, opt.backend, fleet)
    if opt.split is not None or sequence is not None:
        return split(opt, sha, args, results, fleet, deadline, log)
    # A pinned device has one slot. With auto, an unreachable choice falls to the next machine.
    tried = set()
    order = [s for s in ranked(results, opt.backend, fleet)] if opt.device == "auto" else [choice]
    for attempt, slot in enumerate(s for s in order if s[1] not in tried):
        device, host, backend, busy, queue, load = slot
        tried.add(host)
        log(f"chose {device} {backend}" + (" (busy, every slot is)" if busy else ""))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            check_deadline("before the job started")
        try:
            status = run_on(fleet, device, host, sha, backend, args, remaining)
        except TimeoutError as exc:
            raise DispatchError(f"{device} {backend} exceeded the {opt.timeout:g}s deadline: "
                                f"{brief(exc)}", 124)
        except RuntimeError as exc:
            if time.monotonic() >= deadline:
                raise DispatchError(f"{device} {backend} exceeded the {opt.timeout:g}s deadline: "
                                    f"{brief(exc)}", 124)
            more = [s for s in order if s[1] not in tried]
            if opt.device == "auto" and UNREACHED.search(str(exc)) and more \
                    and attempt + 1 < FALLBACKS:
                log(f"{device} could not be reached ({brief(exc)}); trying the next device")
                continue
            raise DispatchError(f"{device} {backend} failed: {summary(exc)}")
        status = status if status in CACHE_STATUSES else "unknown"
        log(f"cache {status} on {device} {backend}")
        return device, backend
    raise DispatchError("no device could be reached")  # not reached: order is never empty


def run_on(fleet, device, host, sha, backend, args, timeout, cancel=None, files=None):
    """transport().run with the device's shell, an optional cancel event and a corpus job's files."""
    extra = {}
    if fleet.shell(device):
        extra["shell"] = fleet.shell(device)
    if cancel is not None:
        extra["cancel"] = cancel
    if files is not None:
        extra["files"] = files
    return transport().run(host, sha, backend, args, timeout, **extra)


def split_workers(results, opt, fleet):
    """One slot per reachable machine for a split: every free one, else the best busy one."""
    best = {}
    for slot in ranked(results, opt.backend, fleet):
        best.setdefault((slot[0], slot[1]), slot)
    pool = list(best.values())
    free = [s for s in pool if not s[3]] or pool[:1]
    if any(s[2] in GPU for s in free):
        free = [s for s in free if s[2] in GPU]  # a CPU part would only be a straggler
    return free


def split(opt, sha, args, results, fleet, deadline, log):
    """Render args as opt.split (or opt.split_sequence) parts across free devices and publish
    the merged frame."""
    flags = args[:-7]  # [--grouped-lights] [--fp64-accum], sent with every part and retry
    scene, frame, width, height, spp, depth, seed = args[-7:]
    width, height, spp, seed = int(width), int(height), int(spp), int(seed)
    sequence = getattr(opt, "split_sequence", None)
    parts = (split_render.sequence_plan(spp, seed, sequence) if sequence is not None
             else split_render.plan(spp, seed, opt.split))
    pool = split_workers(results, opt, fleet)
    labels = {f"{s[0]} {s[2]}": s for s in pool}
    log(f"split {spp} samples into {len(parts)} "
        + ("sequence ranges" if sequence is not None else "parts") + " over " + ", ".join(labels)
        + (" (busy, every slot is)" if pool[0][3] else ""))
    output = Path(frame)
    folder = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}.split-"))
    stop = threading.Event()
    statuses = {}

    def attempt(label, part, path, cancel):
        device, host, backend = labels[label][:3]
        count, part_seed = part[1], part[2]
        job = [scene, str(path), str(width), str(height), str(count), depth, str(part_seed)]
        if sequence is not None:  # never sent without its range, so never an ordinary render
            job = [SAMPLE_RANGE, str(part[3]), str(spp), *job]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("the deadline passed")
        try:
            status = run_on(fleet, device, host, sha, backend,
                            [*flags, *job], remaining, cancel)
        except RuntimeError as exc:
            if cancel.is_set() or stop.is_set():
                raise
            if UNREACHED.search(str(exc)):  # the worker was lost, not shown the part is broken
                raise split_render.WorkerLost(summary(exc)) from None
            raise RuntimeError(summary(exc)) from None
        statuses[label] = status if status in CACHE_STATUSES else "unknown"

    try:
        scheduler = split_render.Scheduler(parts, list(labels), attempt, folder, log=log, stop=stop)
        total = split_render.Accumulator(3 * width * height)

        def fold(part, path):
            # Parts fold into one double-precision sum in part order as they arrive, so only
            # the sum and one part frame are ever in memory, and folded parts leave the disk.
            if time.monotonic() >= deadline:
                raise TimeoutError("the deadline passed while merging parts")
            total.add(part[1], split_render.read_pfm(path, width, height))
            path.unlink()

        try:
            scheduler.run(fold)
        except TimeoutError as exc:
            raise DispatchError(f"the split render exceeded the {opt.timeout:g}s deadline: "
                                f"{brief(exc)}", 124)
        except split_render.Cancelled:
            raise DispatchError("split render cancelled", 130)
        except split_render.SplitError as exc:
            raise DispatchError(f"split render failed: {exc}", exc.status)
        except RuntimeError as exc:
            raise DispatchError(f"split render failed: {brief(exc)}")
        if time.monotonic() >= deadline:
            raise DispatchError(f"the split render exceeded the {opt.timeout:g}s deadline "
                                f"before its frame was written", 124)
        try:
            split_render.publish(output, split_render.frame_bytes(
                width, height, total.values(spp)))
        except split_render.SplitError as exc:
            raise DispatchError(str(exc))
        for label, status in statuses.items():
            log(f"cache {status} on {label}")
        log("parts per device: " + ", ".join(
            f"{label} {scheduler.counts[label]}" for label in labels))
        return "split", ",".join(labels)
    finally:
        stop.set()
        shutil.rmtree(folder, ignore_errors=True)


def run_command(argv, env=None):
    opt = parse(argv)

    def log(message):
        if opt.verbose:
            print(f"br run: {message}", file=sys.stderr, flush=True)

    try:
        dispatch(opt, log=log, env=env)
    except DispatchError as exc:
        print(f"br run: {exc}", file=sys.stderr, flush=True)
        sys.exit(exc.status)
