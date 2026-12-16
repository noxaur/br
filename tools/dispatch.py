"""br run: send one render (or self-check) to the best device for it.

  br run [--device auto|local|omarchy|mac] [--backend auto|cpu|cuda|metal]
         [--timeout SECONDS] [--commit REV] [--verbose] [--grouped-lights]
         (--check | --fixture NAME | scene.br frame.pfm width height spp depth seed)

Devices
  local    this machine
  omarchy  the Linux/CUDA box, BR_OMARCHY_HOST (an SSH destination), or this
           machine when it is that box
  mac      the Metal Mac: this machine on macOS, else BR_MAC_HOST, else the
           socket ~/.cache/br/mac.sock left by a connected Mac worker. The Mac
           only runs the metal backend, and metal only runs on the Mac.

With auto, every reachable device is probed and the free slot with the best
backend wins: a busy slot (queued jobs or load) is used only when every slot
is busy. A pinned device or backend is never silently replaced; if it cannot
run the job, br run fails and says why.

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
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ("local", "omarchy", "mac")
BACKENDS = ("cpu", "cuda", "metal")
GPU = {"cuda", "metal"}
DEFAULT_TIMEOUT = 3600.0
PROBE_TIMEOUT = 10.0
# A slot whose load fraction reaches this is busy even with an empty queue.
BUSY_LOAD = 0.5
# --fixture NAME runs tests/NAME.py of the job's commit; the name is never a path.
FIXTURE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
# Fixtures that do not map to tests/NAME.py: dense picks its script by backend
# (tools/job_worker.py DENSE), so it needs one of these.
ALIASES = {"dense": ("tests/metal_dense.py", "tests/cuda_dense.py")}
# Build cache results transport.run may return; anything else is reported as unknown.
CACHE_STATUSES = ("hit", "miss", "bypass")
GROUPED = "--grouped-lights"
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


def host_of(device, env=None):
    """None means this machine. Raises DispatchError if the device is unconfigured."""
    env = os.environ if env is None else env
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
    raise DispatchError(f"unknown device {device!r}", 2)


def device_backends(device, host, reported):
    """Backends the device may run: Metal only on the Mac, nothing but Metal there."""
    on_mac = device == "mac" or (host is None and is_mac())
    allowed = {"metal"} if on_mac else {"cpu", "cuda"}
    return [b for b in BACKENDS if b in reported and b in allowed]


def candidates(device_opt, env=None):
    """[(device, host)] to probe, one entry per distinct machine."""
    if device_opt != "auto":
        return [(device_opt, host_of(device_opt, env))]
    out, seen = [], set()
    # Named devices first so a machine reachable as both is labelled by name.
    for device in ("omarchy", "mac", "local"):
        try:
            host = host_of(device, env)
        except DispatchError:
            continue
        if host not in seen:
            seen.add(host)
            out.append((device, host))
    return out


def probe_all(targets, deadline, log):
    """Probe in parallel. Returns {(device, host): info or Exception}."""
    budget = max(0.1, min(PROBE_TIMEOUT, deadline - time.monotonic()))
    api = transport()

    def one(target):
        try:
            return api.probe(target[1], budget)
        except Exception as exc:  # noqa: BLE001 - any probe failure means unreachable
            return exc

    with ThreadPoolExecutor(max_workers=max(1, len(targets))) as pool:
        results = dict(zip(targets, pool.map(one, targets)))
    for (device, host), info in results.items():
        if isinstance(info, Exception):
            log(f"{device}: unreachable: {brief(info)}")
        else:
            log(f"{device}: backends {','.join(info.get('backends', [])) or 'none'} "
                f"queue {info.get('queue', {})} load {info.get('load', {})}")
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


def rank(slot):
    device, host, backend, busy, queue, load = slot
    # Free before busy; then shorter queue, lighter load, GPU over CPU, local over remote.
    return (busy, queue, round(load, 2), backend not in GPU, host is not None, device)


def choose(results, device_opt, backend_opt):
    """Pick the best slot or raise DispatchError explaining why none fits."""
    usable = slots(results, backend_opt)
    if usable:
        return min(usable, key=rank)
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
    names = ("width", "height", "spp", "depth", "seed")
    parsed = []
    for name, text in zip(names, numbers):
        try:
            value = int(text)
        except ValueError:
            raise DispatchError(f"{name} must be an integer, got {text!r}", 2)
        if name != "seed" and value <= 0 or name == "seed" and value < 0:
            raise DispatchError(f"{name} must be {'>= 0' if name == 'seed' else '> 0'}, "
                                f"got {value}", 2)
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
    parser.add_argument("--device", choices=("auto",) + DEVICES, default="auto")
    parser.add_argument("--backend", choices=("auto",) + BACKENDS, default="auto")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                        help=f"overall deadline including probes (default {DEFAULT_TIMEOUT:g})")
    parser.add_argument("--commit", default="HEAD", metavar="REV")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--check", action="store_true", help="run the self-check instead")
    parser.add_argument("--fixture", metavar="NAME", help="run a named noninteractive fixture job")
    parser.add_argument(GROUPED, dest="grouped_lights", action="store_true",
                        help="render with the grouped light path (needs --backend cuda or metal)")
    parser.add_argument("job", nargs="*",
                        metavar="scene.br frame.pfm width height spp depth seed")
    opt = parser.parse_args(argv)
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
        if opt.grouped_lights:
            args = [GROUPED, *args]
    if opt.commit == "HEAD" and dirty(root):
        log(f"uncommitted edits are not included; running {sha[:12]}")
    log(f"commit {sha}")
    targets = candidates(opt.device, env)
    check_deadline("before probing devices")
    results = probe_all(targets, deadline, log)
    # Probes cut short by the deadline say nothing about the devices.
    check_deadline("while probing devices")
    device, host, backend, busy, queue, load = choose(results, opt.device, opt.backend)
    log(f"chose {device} {backend}" + (" (busy, every slot is)" if busy else ""))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        check_deadline("before the job started")
    try:
        status = transport().run(host, sha, backend, args, remaining)
    except TimeoutError as exc:
        raise DispatchError(f"{device} {backend} exceeded the {opt.timeout:g}s deadline: {brief(exc)}",
                            124)
    except RuntimeError as exc:
        if time.monotonic() >= deadline:
            raise DispatchError(f"{device} {backend} exceeded the {opt.timeout:g}s deadline: "
                                f"{brief(exc)}", 124)
        raise DispatchError(f"{device} {backend} failed: {summary(exc)}")
    status = status if status in CACHE_STATUSES else "unknown"
    log(f"cache {status} on {device} {backend}")
    return device, backend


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
