"""br run: send one render (or self-check) to the best device for it.

  br run [--device auto|local|omarchy|mac] [--backend auto|cpu|cuda|metal]
         [--timeout SECONDS] [--commit REV] [--verbose]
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
uncommitted edits are never shipped and never touched. Success prints
nothing; failures print one actionable line and exit nonzero
(2 usage, 1 failure, 124 deadline). The output frame must not exist yet.
"""
import argparse
import math
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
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
# Fixture names reach the worker's argv: no leading dash, no paths.
FIXTURE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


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


def render_args(values, root=ROOT):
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
    scene = Path(scene).resolve()
    if not scene.is_file():
        raise DispatchError(f"scene {scene} does not exist", 2)
    # Never clobber: refuse anything already at the output path, symlinks included.
    frame = Path(os.path.abspath(frame))
    if os.path.lexists(frame):
        raise DispatchError(f"output {frame} already exists; remove it or pick a new path", 2)
    if not frame.parent.is_dir():
        raise DispatchError(f"output directory {frame.parent} does not exist", 2)
    return [str(scene), str(frame), *parsed]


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
    parser.add_argument("job", nargs="*",
                        metavar="scene.br frame.pfm width height spp depth seed")
    opt = parser.parse_args(argv)
    if (opt.check + (opt.fixture is not None) + bool(opt.job) != 1
            or opt.job and len(opt.job) != 7):
        parser.error("give one of --check, --fixture NAME, or exactly: "
                     "scene.br frame.pfm width height spp depth seed")
    if opt.fixture is not None and not FIXTURE.fullmatch(opt.fixture):
        parser.error(f"--fixture {opt.fixture!r} must be a simple name "
                     "(letters, digits, _ and -; not starting with -)")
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
    if opt.check:
        args = []
    elif opt.fixture is not None:
        args = ["--fixture", opt.fixture]
    else:
        args = render_args(opt.job, root)
    sha = resolve_commit(opt.commit, root)
    if opt.commit == "HEAD" and dirty(root):
        log(f"uncommitted edits are not included; running {sha[:12]}")
    log(f"commit {sha}")
    targets = candidates(opt.device, env)
    results = probe_all(targets, deadline, log)
    device, host, backend, busy, queue, load = choose(results, opt.device, opt.backend)
    log(f"chose {device} {backend}" + (" (busy, every slot is)" if busy else ""))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DispatchError(f"deadline of {opt.timeout:g}s passed before the job started", 124)
    try:
        transport().run(host, sha, backend, args, remaining)
    except TimeoutError as exc:
        raise DispatchError(f"{device} {backend} exceeded the {opt.timeout:g}s deadline: {brief(exc)}",
                            124)
    except RuntimeError as exc:
        if time.monotonic() >= deadline:
            raise DispatchError(f"{device} {backend} exceeded the {opt.timeout:g}s deadline: "
                                f"{brief(exc)}", 124)
        raise DispatchError(f"{device} {backend} failed: {brief(exc)}")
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
