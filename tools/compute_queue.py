"""Per-user compute queue shared by local br checkouts (macOS and Linux)."""
import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

from .contention import contention

def directory():
    root = Path(os.environ.get("BR_QUEUE_DIR", f"/tmp/br-queue-{os.getuid()}"))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"{root} must be a private directory owned by you (mode 700)")
    return root


@contextmanager
def locked(root):
    # Only hold this across bookkeeping. Probes and renders can take seconds.
    with (root / "mutex").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        yield


def jobs(root):
    """Called under mutex. A dead owner leaves an unlocked ticket behind."""
    for path in sorted(root.glob("*.job")):
        with path.open() as ticket:
            try:
                fcntl.flock(ticket, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield path
            else:
                path.unlink()
                path.with_suffix(".cancel").unlink(missing_ok=True)


def fields(path):
    # Stable ordering by submission time, unique ID, resource, class, state.
    return path.stem.split(".")


def queue_command(args):
    if args and (len(args) != 2 or args[0] != "cancel"):
        sys.exit("usage: br queue [cancel ID]")
    root = directory()
    with locked(root):
        if not args:
            print("ID          RESOURCE  CLASS        STATE")
        for path in jobs(root):
            _, key, resource, kind, state = fields(path)
            if not args:
                print(f"{key}  {resource:<8}  {kind:<11}  {state}")
            elif key == args[1]:
                path.with_suffix(".cancel").touch()
                return
        if args:
            sys.exit(f"br queue: no such job: {args[1]}")


def first(root, mine):
    resource = fields(mine)[2]
    peers = [p for p in jobs(root) if fields(p)[2] == resource]
    if any(fields(p)[4] == "running" for p in peers):
        return False
    return min(peers, key=lambda p: fields(p)[3] != "interactive") == mine


@contextmanager
def admitted(resource, interactive):
    if resource not in ("cpu", "gpu"):
        raise ValueError(resource)
    root = directory()
    kind = "interactive" if interactive else "benchmark"
    key = secrets.token_hex(5)
    with locked(root):
        # Python 3.9 on macOS has process-relative monotonic clocks.
        position = 1 + max((int(fields(p)[0]) for p in jobs(root)), default=0)
        path = root / f"{position:020}.{key}.{resource}.{kind}.waiting.job"
        ticket = path.open("x")
        fcntl.flock(ticket, fcntl.LOCK_EX)
    cancel = path.with_suffix(".cancel")
    try:
        last_notice = -float("inf")
        while True:
            with locked(root):
                if cancel.exists():
                    raise SystemExit(130)
                ready = first(root, path)
            reason = "waiting for another job"
            if ready:
                reason = None
                if not interactive:
                    reason = contention(resource)
                with locked(root):
                    if cancel.exists():
                        raise SystemExit(130)
                    if not reason and first(root, path):
                        running = path.with_name(path.name.replace(".waiting.", ".running."))
                        path.rename(running)
                        path = running
                        cancel = path.with_suffix(".cancel")
                        break
            if reason and time.monotonic() - last_notice >= 10:
                print(f"br queue: {key} {resource}: {reason}", file=sys.stderr, flush=True)
                last_notice = time.monotonic()
            time.sleep(0.5 if ready else 0.05)
        yield ticket, cancel
    finally:
        ticket.close()
        with locked(root):
            path.unlink(missing_ok=True)
            cancel.unlink(missing_ok=True)


def run_job(resource, cmd, *, interactive=False, check=False, on_start=None, **kwargs):
    """Return the process result and wall seconds excluding queue and probe time."""
    with admitted(resource, interactive) as (ticket, cancel):
        if on_start:
            on_start()
        start = time.perf_counter()
        # The renderer inherits the lock, so even SIGKILL of the launcher
        # cannot admit a second job while its orphan is still computing.
        with subprocess.Popen(cmd, start_new_session=True, pass_fds=(ticket.fileno(),),
                              **kwargs) as proc:
            try:
                while True:
                    if cancel.exists():
                        raise SystemExit(130)
                    try:
                        out, err = proc.communicate(timeout=0.15)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
            elapsed = time.perf_counter() - start
            result = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
            if check:
                result.check_returncode()
            return result, elapsed
