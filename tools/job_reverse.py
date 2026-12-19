"""Reverse path for Mac jobs: the Mac dials Omarchy, Omarchy sends jobs back.

Only the Mac can SSH to Omarchy (BatchMode, key already set up), so the Mac
runs one persistent worker:

  python3 tools/job_reverse.py connect [--verbose] USER@OMARCHY

It serves jobs on a private Unix socket on the Mac and keeps one
`ssh -N -R REMOTE:LOCAL` session open that forwards ~/.cache/br/mac.sock on
Omarchy to it. Nothing listens on a network port, no shell is offered, and
no credentials, keys or access settings change. The ~/.cache/br directory on
Omarchy is created mode 0700, so only that user can reach the socket. A
stale socket (nobody answers) is removed before binding; a live one means
another worker is already connected, and this one waits and retries. The
session reconnects with backoff when SSH drops, and on exit the remote
socket is removed if it went stale.

On Omarchy, tools/dispatch.py finds the socket and calls, through
tools/job_transport.py:

  probe("unix:/abs/path/mac.sock", timeout) -> dict
  run("unix:/abs/path/mac.sock", sha, "metal", args, timeout) -> "hit" | "miss" | "bypass" | None

args is [] for --check, ["--fixture", NAME] for a fixture job (NAME a simple
identifier; no files travel), otherwise [input, output, width, height, spp,
depth, seed] with Omarchy paths, optionally prefixed once by "--grouped-lights"
to render with the grouped light path, and optionally carrying "--sample-range",
START, TOTAL right before the input (after "--grouped-lights" when both are given)
to render samples START .. START+spp-1 of a TOTAL-sample sequence, with
START >= 0, TOTAL <= 1000000 and START + spp <= TOTAL. Either flag anywhere
else, out of order, twice, or on --check or a fixture, is refused before anything is sent. run ships the commit archive and the input scene,
the Mac builds that exact commit in isolated scratch and renders with Metal,
and the frame appears at the output atomically, only once it fully arrived,
and private to this user (mode 0600). Like the br CLI, run never overwrites:
it refuses an output that already exists, and if a file appears there while
the job runs, that file is kept and run raises RuntimeError. As
on every device, a scene inside this checkout is read from the commit (only
its path travels); a scene outside the checkout is shipped. Failures raise RuntimeError; a passed deadline
raises TimeoutError. run returns the Mac build's executable cache result, or
None when the Mac's worker predates that report; nothing else from the Mac's
worker travels back for fixtures and renders.

Probes are answered while jobs run; each connection is its own SSH channel.

Wire format, one exchange per connection: a JSON header line, then the raw
byte payloads it announces. Every request carries "v".
  probe  -> {"op": "probe", "v": 1}            <- {"ok": true, "info": {...}}
  run    -> {"op": "run", "v": 1, "sha", "backend", "numbers": [5 ints] | null,
             "fixture": NAME | null, "in_commit": REL | null, "timeout",
             "archive": N, "input": M}
             + N + M bytes
         <- {"ok": true, "output": K[, "cache": "hit" | "miss" | "bypass"]} + K bytes
  error  <- {"ok": false, "error": "...", "timeout": bool}
A grouped render is the same run request with "v": 2 and "grouped": true, and
one more step: Omarchy sends no payload until the Mac acknowledges the header.
  grouped -> {"op": "run", "v": 2, "grouped": true, ...same fields...}
          <- {"ok": true, "ready": true}  (or an error, and nothing more)
          -> N + M bytes  <- the run reply above
v2 means exactly that and nothing else, and every other request but a
sample-range render (v3) or corpus job (v4) stays v1 byte for byte. A Mac worker from before v2 answers any v but 1 with a version
mismatch right after the header and closes without reading on; because nothing
was sent yet, Omarchy always reads that answer, however large the job, and the
grouped job fails loudly instead of rendering exhaustively. This worker refuses
"grouped" on v1, v2 without "grouped": true, and v2 for a probe, --check or a
fixture, all before the acknowledgement.

A --sample-range render is a run request with "v": 3, "sample_range": [START,
TOTAL] and "grouped": true or false, with the same acknowledgement before any
payload:
  range  -> {"op": "run", "v": 3, "grouped": bool, "sample_range": [S, T], ...same fields...}
         <- {"ok": true, "ready": true}  (or an error, and nothing more)
         -> N + M bytes  <- the run reply above
Only sample-range renders use v3, so v1 and v2 requests are unchanged. A Mac
worker from before v3 (v1 or v2) answers a version mismatch right after the
header, so the job fails before its payload is sent and never runs as an
ordinary render. This worker refuses "sample_range" on v1 and v2, v3 without a
valid range or with a non-boolean "grouped", and v3 for a probe, --check or a
fixture, all before the acknowledgement. The Mac passes both flags to its
renderer literally, so a commit whose renderer predates --sample-range fails.

A v4 "corpus" request carries a Metal-only SPEC and [name, size] pairs.
After acknowledgement the archive is followed by those files in order.
The reply streams the gzip report instead of a frame. Older workers reject
v4 before the controller sends the snapshot or any scene data.
"""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import select
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERSION = 1
# Sent only for --grouped-lights renders; older workers reject it outright.
GROUPED_VERSION = 2
GROUPED = "--grouped-lights"
# Sent only for --sample-range renders, grouped or not; v1 and v2 workers reject it outright.
RANGE_VERSION = 3
CORPUS_VERSION = 4
REPORT_MAX = 4 << 30
SAMPLE_RANGE = "--sample-range"
MAX_SPP = 1_000_000
HEADER_MAX = 64 * 1024
ARCHIVE_MAX = 1 << 30
INPUT_MAX = 1 << 30
HEADER_TIMEOUT = 30.0
# Seconds kept back from a job's deadline so the Mac can report a timeout.
REPORT_MARGIN = 2.0
MAX_CONNECTIONS = 32
CHUNK = 1 << 20
# AF_UNIX path limit: 104 bytes on macOS, 108 on Linux.
SUN_PATH_MAX = 103
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "UpdateHostKeys=no", "-o", "ConnectTimeout=15",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
               "-o", "ControlMaster=no", "-o", "ControlPath=none",
               "-a", "-x")
REMOTE_TIMEOUT = 45.0
BACKOFF_MAX = 60.0
SHA = re.compile(r"[0-9a-f]{40}\Z")
_REL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,1023}\Z")
FIXTURE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
CACHE_STATUSES = ("hit", "miss", "bypass")
# Homebrew's prefix on Apple silicon; the pinned Rust toolchain lives there.
MAC_PATHS = ("/opt/homebrew/bin",)

# Run by `sh -s -- MODE` on Omarchy; MODE is prepare or cleanup. Exit 4 from
# prepare means a live worker already owns the socket.
REMOTE_SCRIPT = r"""
set -eu
umask 077
mode=$1
fail() { printf 'br: %s\n' "$1" >&2; exit 3; }
case $HOME in /*) ;; *) fail "remote HOME is not absolute" ;; esac
d=$HOME/.cache/br
s=$d/mac.sock
live() {
  python3 - "$s" <<'PY'
import socket, sys
c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
c.settimeout(5)
try:
    c.connect(sys.argv[1])
except (ConnectionRefusedError, FileNotFoundError):
    sys.exit(1)
except OSError:
    sys.exit(2)
sys.exit(0)
PY
}
if [ "$mode" = prepare ]; then
  for p in "$HOME/.cache" "$d"; do
    [ -L "$p" ] && fail "$p is a symlink; refusing to use it"
    [ -e "$p" ] || mkdir -m 700 "$p"
    [ -d "$p" ] || fail "$p is not a directory"
    [ -O "$p" ] || fail "$p is not owned by $(id -un)"
  done
  chmod 700 "$d"
fi
if [ -L "$s" ]; then fail "$s is a symlink; remove it by hand"; fi
if [ -e "$s" ]; then
  [ -S "$s" ] || fail "$s exists and is not a socket; remove it by hand"
  set +e; live; state=$?; set -e
  case $state in
    0) [ "$mode" = prepare ] && { echo "br: a Mac worker is already connected" >&2; exit 4; }
       exit 0 ;;
    1) rm -f "$s" ;;
    *) fail "cannot tell whether $s is in use" ;;
  esac
fi
[ "$mode" = prepare ] && printf '%s\n' "$d"
exit 0
"""


def transport():
    # Lazily: job_transport may import this module for unix: hosts.
    from tools import job_transport
    return job_transport


# ---------------------------------------------------------------- framing

def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("deadline passed")
    return left


def _send(sock, data, deadline):
    view = memoryview(data)
    while view:
        sock.settimeout(_remaining(deadline))
        try:
            sent = sock.send(view[:CHUNK])
        except socket.timeout:
            raise TimeoutError("deadline passed while sending") from None
        view = view[sent:]


def _recv_into(sock, n, deadline, sink):
    """Read exactly n bytes, handing each chunk to sink."""
    while n:
        sock.settimeout(_remaining(deadline))
        try:
            chunk = sock.recv(min(n, CHUNK))
        except socket.timeout:
            raise TimeoutError("deadline passed while receiving") from None
        if not chunk:
            raise ConnectionError("connection closed early")
        sink(chunk)
        n -= len(chunk)


def _recv_bytes(sock, n, deadline):
    parts = []
    _recv_into(sock, n, deadline, parts.append)
    return b"".join(parts)


def _recv_header(sock, deadline):
    buf = bytearray()
    while True:
        sock.settimeout(_remaining(deadline))
        try:
            byte = sock.recv(1)
        except socket.timeout:
            raise TimeoutError("deadline passed waiting for a reply") from None
        if not byte:
            raise ConnectionError("connection closed" + (" mid-header" if buf else ""))
        if byte == b"\n":
            break
        buf += byte
        if len(buf) > HEADER_MAX:
            raise ValueError("header too long")
    value = json.loads(buf.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("header is not an object")
    return value


def _send_header(sock, value, deadline):
    _send(sock, json.dumps(value, separators=(",", ":")).encode() + b"\n", deadline)


# ------------------------------------------------------------ Omarchy side

def socket_path(host):
    if not isinstance(host, str) or not host.startswith("unix:"):
        raise RuntimeError(f"not a reverse-path host: {host!r}")
    path = Path(host[len("unix:"):])
    if not path.is_absolute():
        raise RuntimeError(f"reverse-path socket must be absolute: {path}")
    return path


def _dial(host, deadline):
    path = socket_path(host)
    if not path.is_socket():
        raise RuntimeError(f"no Mac worker is connected ({path} is missing); "
                           "run `python3 tools/job_reverse.py connect USER@OMARCHY` on the Mac")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(_remaining(deadline))
        sock.connect(str(path))
    except ConnectionRefusedError:
        sock.close()
        raise RuntimeError(f"the Mac worker socket {path} is stale (worker disconnected); "
                           "restart the worker on the Mac") from None
    except socket.timeout:
        sock.close()
        raise TimeoutError(f"connecting to {path} timed out") from None
    except OSError as exc:
        sock.close()
        raise RuntimeError(f"cannot reach the Mac worker at {path}: {exc}") from None
    return sock


def _exchange_error(exc, what):
    if isinstance(exc, TimeoutError):
        return TimeoutError(f"{what}: Mac did not answer before the deadline")
    if isinstance(exc, (ConnectionError, ValueError, UnicodeDecodeError)):
        return RuntimeError(f"{what}: the Mac worker dropped the connection or answered "
                            f"garbage ({exc}); check the worker on the Mac")
    return RuntimeError(f"{what}: {exc}")


def _raise_reply(reply, what):
    message = str(reply.get("error") or "unknown error")
    if reply.get("timeout"):
        raise TimeoutError(f"{what}: {message}")
    raise RuntimeError(f"{what}: {message}")


def probe(host, timeout):
    """Ask the Mac worker what it offers. Raises RuntimeError or TimeoutError."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    sock = _dial(host, deadline)
    try:
        _send_header(sock, {"op": "probe", "v": VERSION}, deadline)
        reply = _recv_header(sock, deadline)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise _exchange_error(exc, "Mac probe") from None
    finally:
        sock.close()
    if not reply.get("ok"):
        _raise_reply(reply, "Mac probe")
    info = reply.get("info")
    if not isinstance(info, dict):
        raise RuntimeError("Mac probe: reply has no info")
    info = dict(info)
    # The Mac runs Metal and nothing else, whatever it reports.
    info["backends"] = [b for b in info.get("backends", []) if b == "metal"]
    return info


def _job(args):
    """Returns (numbers, fixture, grouped, sample_range, render args).

    numbers and fixture are both None for --check; sample_range is None or [START, TOTAL].
    """
    if not isinstance(args, (list, tuple)):
        raise RuntimeError("args must be a list")
    args = list(args)
    if not all(isinstance(a, str) for a in args):
        raise RuntimeError("args must be a list of strings")
    grouped = args[:1] == [GROUPED]
    if grouped:
        args = args[1:]
        if len(args) not in (7, 10):
            raise RuntimeError(f"{GROUPED} applies to a render: [{GROUPED}, [{SAMPLE_RANGE}, START, "
                               "TOTAL,] input, output, width, height, spp, depth, seed]")
    sample_range = None
    if args[:1] == [SAMPLE_RANGE]:
        if len(args) != 10:
            raise RuntimeError(f"{SAMPLE_RANGE} applies to a render: [{SAMPLE_RANGE}, START, TOTAL, "
                               "input, output, width, height, spp, depth, seed]")
        sample_range, args = args[1:3], args[3:]
    if GROUPED in args or SAMPLE_RANGE in args:
        raise RuntimeError(f"render flags must come first, once each, in the order {GROUPED}, "
                           f"{SAMPLE_RANGE} START TOTAL, before the input")
    numbers, fixture = _plain_job(args)
    if sample_range is not None:
        if not all(re.fullmatch(r"[0-9]+", v) for v in sample_range):
            raise RuntimeError(f"{SAMPLE_RANGE} START and TOTAL must be non-negative integers: "
                               f"{sample_range}")
        sample_range = [int(v) for v in sample_range]
        if not _range_ok(sample_range, numbers[2]):
            raise RuntimeError(f"{SAMPLE_RANGE} out of range: START {sample_range[0]}, TOTAL "
                               f"{sample_range[1]}, spp {numbers[2]}; need START + spp <= TOTAL "
                               f"<= {MAX_SPP}")
    return numbers, fixture, grouped, sample_range, args


def _range_ok(sample_range, spp):
    start, total = sample_range
    return 0 <= start and 1 <= total <= MAX_SPP and start + spp <= total


def _plain_job(args):
    if len(args) == 0:
        return None, None
    if len(args) == 2 and args[0] == "--fixture":
        if not isinstance(args[1], str) or not FIXTURE.match(args[1]):
            raise RuntimeError(f"fixture name must be a simple identifier, got {args[1]!r}")
        return None, args[1]
    return _numbers(args), None


def _numbers(args):
    if len(args) != 7:
        raise RuntimeError("args must be [], ['--fixture', NAME] or "
                           "[input, output, width, height, spp, depth, seed]")
    try:
        numbers = [int(x) for x in args[2:]]
    except (TypeError, ValueError):
        raise RuntimeError(f"render numbers must be integers: {list(args[2:])}") from None
    if any(n <= 0 for n in numbers[:4]) or numbers[4] < 0:
        raise RuntimeError(f"render numbers out of range: {numbers}")
    return numbers


def _scene(value):
    """(repo-relative path, b"") for a scene in this checkout, read from the commit like
    every other device; (None, bytes) for a file outside it, which is shipped."""
    absolute = Path(os.path.abspath(value))
    try:
        rel = PurePosixPath(absolute.relative_to(ROOT).as_posix())
    except ValueError:
        if not Path(value).is_absolute() and not absolute.is_file():
            rel = PurePosixPath(Path(value).as_posix())
        else:
            try:
                payload = absolute.read_bytes()
            except OSError as exc:
                raise RuntimeError(f"cannot read scene {absolute}: {exc}") from None
            if not payload or len(payload) > INPUT_MAX:
                raise RuntimeError(f"scene {absolute} is empty or too large to ship")
            return None, payload
    if not _REL.match(str(rel)) or ".." in rel.parts:
        raise RuntimeError(f"input {value} is not a path inside the repository")
    return str(rel), b""


def run(host, sha, backend, args, timeout, *, cancel=None, files=None):
    """Run one job on the Mac. Returns its cache result or None; raises RuntimeError or TimeoutError.

    Setting the optional cancel event hangs up, which stops the Mac's job, and raises RuntimeError.
    """
    deadline = time.monotonic() + max(0.0, float(timeout))
    if backend != "metal":
        raise RuntimeError(f"the Mac runs only the metal backend, not {backend!r}")
    if not isinstance(sha, str) or not SHA.match(sha):
        raise RuntimeError(f"commit must be a full 40-hex SHA, got {sha!r}")
    corpus = files is not None
    if corpus:
        if len(args) != 3 or args[0] != "--corpus" or transport().corpus_spec(args[2])["backends"] != ["metal"]:
            raise RuntimeError("the Mac accepts only Metal corpus jobs")
        numbers = fixture = sample_range = None
        grouped = False
    else:
        numbers, fixture, grouped, sample_range, render = _job(args)
    output = in_commit = None
    payload = b""
    if corpus or numbers is not None:
        output = Path(os.path.abspath(args[1] if corpus else render[1]))
        if output.is_dir():
            raise RuntimeError(f"output {output} is a directory; name a .pfm file")
        if os.path.lexists(output):
            raise RuntimeError(f"output {output} already exists; remove it or pick a new path")
        if not output.parent.is_dir():
            raise RuntimeError(f"output directory {output.parent} does not exist")
        if not corpus:
            in_commit, payload = _scene(render[0])
    archive = transport().archive_commit(sha)
    if not isinstance(archive, (bytes, bytearray)) or len(archive) > ARCHIVE_MAX:
        raise RuntimeError(f"archive of {sha[:12]} is missing or too large to ship")
    _remaining(deadline)
    sock = _dial(host, deadline)
    finished = threading.Event()

    def hang_up():
        while not finished.wait(0.1):
            if cancel.is_set():
                try:
                    sock.shutdown(socket.SHUT_RDWR)  # the Mac's hangup watcher stops the job
                except OSError:
                    pass
                return

    if cancel is not None:
        threading.Thread(target=hang_up, daemon=True).start()
    try:
        left = _remaining(deadline)
        server_timeout = left - min(REPORT_MARGIN, left * 0.03)
        header = {"op": "run", "v": VERSION, "sha": sha, "backend": backend,
                  "numbers": numbers, "fixture": fixture, "in_commit": in_commit,
                  "timeout": server_timeout,
                  "archive": len(archive), "input": len(payload)}
        flag = SAMPLE_RANGE if sample_range else GROUPED
        if corpus:
            flag = "--corpus"
            header = dict(header, op="corpus", v=CORPUS_VERSION, spec=args[2],
                          files=[[name, len(data)] for name, data in files])
            if len(json.dumps(header, separators=(",", ":"))) > HEADER_MAX:
                raise RuntimeError("Mac corpus manifest exceeds the header limit")
        elif sample_range:
            header = dict(header, v=RANGE_VERSION, grouped=grouped, sample_range=sample_range)
        elif grouped:
            header = dict(header, v=GROUPED_VERSION, grouped=True)
        _send_header(sock, header, deadline)
        if corpus or grouped or sample_range:
            ack = _recv_header(sock, deadline)
            if not ack.get("ok"):
                if str(ack.get("error", "")).startswith("protocol version mismatch"):
                    raise RuntimeError(f"Mac job: the Mac worker predates {flag} and refused "
                                       f"the job ({ack.get('error')}); update the Mac checkout "
                                       "and restart its worker")
                _raise_reply(ack, "Mac job")
            if ack.get("ready") is not True:
                raise RuntimeError(f"Mac job: the Mac worker did not acknowledge the {flag} "
                                   "job; update the Mac checkout and restart its worker")
        _send(sock, archive, deadline)
        _send(sock, payload, deadline)
        for _, data in files or ():
            _send(sock, data, deadline)
        reply = _recv_header(sock, deadline)
        if not reply.get("ok"):
            _raise_reply(reply, "Mac job")
        size = reply.get("output", 0)
        if not isinstance(size, int) or size < 0:
            raise RuntimeError("Mac job: bad output size in reply")
        status = _cache_status(reply.get("cache"))
        if corpus:
            if type(size) is not int or not 0 < size <= REPORT_MAX:
                raise RuntimeError("Mac job: bad corpus report size")
            _receive_frame(sock, size, output, deadline)
            return status
        if numbers is None:
            if size:
                raise RuntimeError("Mac job: unexpected output for a job without a frame")
            return status
        width, height = numbers[0], numbers[1]
        if size == 0 or size > width * height * 12 + 4096:
            raise RuntimeError(f"Mac job: implausible frame size {size} for {width}x{height}")
        _receive_frame(sock, size, output, deadline)
        return status
    except TimeoutError:
        # TimeoutError is an OSError too. Preserve the worker’s phase and fix.
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Mac job: cancelled") from None
        raise
    except (OSError, ValueError, UnicodeDecodeError, RuntimeError) as exc:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Mac job: cancelled") from None
        if isinstance(exc, RuntimeError):
            raise
        raise _exchange_error(exc, "Mac job") from None
    finally:
        finished.set()
        sock.close()


def _cache_status(value):
    """A cache result from a reply or local_run, or None when absent (older peers) or malformed."""
    return value if isinstance(value, str) and value in CACHE_STATUSES else None


def _receive_frame(sock, size, output, deadline):
    """Stream the frame to a private temp file beside output, then link it in.

    os.link fails if anything, a dangling symlink included, took the output
    path meanwhile, so a file that appeared mid-job is never overwritten. The
    temp file (mode 0600 from mkstemp) is always removed; output appears only
    once the whole frame arrived."""
    fd, tmp = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".part", dir=output.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            _recv_into(sock, size, deadline, handle.write)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, output)
        except FileExistsError:
            raise RuntimeError(f"output {output} appeared while the Mac job ran; kept it and "
                               "discarded the new frame; remove it or pick a new path") from None
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------- Mac side

class _HangupWatcher:
    """Set cancel once the peer closes sock, while a job runs.

    Omarchy sends nothing between its request and our reply, so the socket
    turning readable means EOF, a reset, or a protocol violation. One thread
    blocks in select on the socket and a wake-up pipe, so it costs nothing
    while waiting and stops promptly; stop() joins it with a bound."""

    JOIN_TIMEOUT = 5.0

    def __init__(self, sock, cancel):
        self._sock, self._cancel = sock, cancel
        self._wake_r, self._wake_w = os.pipe()
        self._thread = threading.Thread(target=self._watch, name="br-hangup", daemon=True)
        self._thread.start()

    def _watch(self):
        try:
            ready, _, _ = select.select([self._sock, self._wake_r], [], [])
        except (OSError, ValueError):
            return
        if self._sock not in ready:
            return
        try:
            data = self._sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            data = b""  # reset: the peer is gone
        if not data:
            self._cancel.set()
        # Unexpected bytes: leave the job alone; the reply decides.

    def stop(self):
        try:
            os.write(self._wake_w, b"x")
        except OSError:
            pass
        self._thread.join(self.JOIN_TIMEOUT)
        for fd in (self._wake_r, self._wake_w):
            try:
                os.close(fd)
            except OSError:
                pass


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        sock = self.request
        if not server.slots.acquire(blocking=False):
            self._reply({"ok": False, "error": "Mac worker is overloaded; retry"})
            return
        try:
            header = _recv_header(sock, time.monotonic() + HEADER_TIMEOUT)
        except (ConnectionError, TimeoutError):
            server.slots.release()
            return  # liveness checks connect and hang up
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            server.slots.release()
            self._reply({"ok": False, "error": f"bad request: {exc}"})
            return
        try:
            op, version = header.get("op"), header.get("v")
            # bool is an int subclass: True == 1 must not pass for v1.
            if op == "corpus" and type(version) is int and version == CORPUS_VERSION:
                self._run(header, corpus=True)
            elif type(version) is not int or version not in (VERSION, GROUPED_VERSION, RANGE_VERSION):
                self._reply({"ok": False, "error": f"protocol version mismatch: Omarchy "
                             f"{version!r}, Mac {VERSION}; update both checkouts"})
            elif version != RANGE_VERSION and "sample_range" in header:
                self._reply({"ok": False, "error": "bad request: sample_range needs protocol v3"})
            elif version == VERSION and "grouped" in header:
                self._reply({"ok": False, "error": "bad request: grouped needs protocol v2"})
            elif version == GROUPED_VERSION and (op != "run" or header.get("grouped") is not True):
                self._reply({"ok": False, "error": "bad request: protocol v2 is only for "
                             "grouped renders"})
            elif version == RANGE_VERSION and (op != "run" or type(header.get("grouped")) is not bool
                                               or header.get("sample_range") is None):
                self._reply({"ok": False, "error": "bad request: protocol v3 is only for "
                             "sample-range renders"})
            elif op == "probe":
                self._probe()
            elif op == "run":
                self._run(header, grouped=header.get("grouped") is True and version != VERSION,
                          sample_range=header.get("sample_range") if version == RANGE_VERSION else None)
            else:
                self._reply({"ok": False, "error": f"unknown op {op!r}"})
        except Exception as exc:  # noqa: BLE001 - report, never crash the worker
            server.log(f"job failed: {exc}")
            self._reply({"ok": False, "error": str(exc) or type(exc).__name__})
        finally:
            server.slots.release()

    def _reply(self, value, deadline=None):
        try:
            _send_header(self.request, value, deadline or time.monotonic() + HEADER_TIMEOUT)
        except (OSError, TimeoutError):
            pass

    def _probe(self):
        info = self.server.api().local_probe(10.0)
        info = dict(info)
        info["backends"] = [b for b in info.get("backends", []) if b == "metal"]
        self._reply({"ok": True, "info": info})

    def _run(self, header, grouped=False, sample_range=None, corpus=False):
        server = self.server
        sha, backend, numbers = header.get("sha"), header.get("backend"), header.get("numbers")
        fixture, in_commit = header.get("fixture"), header.get("in_commit")
        timeout, n_archive, n_input = header.get("timeout"), header.get("archive"), header.get("input")
        if backend != "metal":
            return self._reply({"ok": False, "error": f"the Mac runs only metal, not {backend!r}"})
        if not isinstance(sha, str) or not SHA.match(sha):
            return self._reply({"ok": False, "error": "bad commit SHA"})
        if not isinstance(timeout, (int, float)) or not 0 < timeout <= 7 * 86400:
            return self._reply({"ok": False, "error": "bad timeout"})
        if not (isinstance(n_archive, int) and 0 < n_archive <= ARCHIVE_MAX
                and isinstance(n_input, int) and 0 <= n_input <= INPUT_MAX):
            return self._reply({"ok": False, "error": "bad payload sizes"})
        if corpus:
            api = server.api()
            if (numbers is not None or fixture is not None or in_commit is not None or n_input
                    or "grouped" in header or "sample_range" in header
                    or api.corpus_spec(header.get("spec"))["backends"] != ["metal"]):
                raise RuntimeError("expected a Metal-only corpus job")
            manifest = header.get("files")
            if not isinstance(manifest, list) or not all(
                    isinstance(pair, list) and len(pair) == 2 and type(pair[1]) is int and pair[1] >= 0
                    for pair in manifest) or sum(size for _, size in manifest) > api.MAX_CORPUS_BYTES:
                raise RuntimeError("bad corpus file manifest")
            # Check all names and duplicates before accepting any bytes.
            api._corpus_files([(name, b"") for name, _ in manifest])
        elif numbers is not None:
            if not (isinstance(numbers, list) and len(numbers) == 5
                    and all(type(n) is int for n in numbers)
                    and all(n > 0 for n in numbers[:4]) and numbers[4] >= 0):
                return self._reply({"ok": False, "error": "bad render numbers"})
            if in_commit is None and n_input == 0 or in_commit is not None and (
                    n_input or not isinstance(in_commit, str) or not _REL.match(in_commit)
                    or ".." in in_commit.split("/")):
                return self._reply({"ok": False, "error": "render job needs one scene"})
            if fixture is not None:
                return self._reply({"ok": False, "error": "a render job is not a fixture"})
            if sample_range is not None and not (
                    isinstance(sample_range, list) and len(sample_range) == 2
                    and all(type(n) is int for n in sample_range)
                    and _range_ok(sample_range, numbers[2])):
                return self._reply({"ok": False, "error": "bad sample range"})
        elif grouped or sample_range is not None:
            return self._reply({"ok": False, "error": f"{GROUPED if grouped else SAMPLE_RANGE} "
                                "applies to a render, not --check or a fixture"})
        elif n_input or in_commit is not None:
            return self._reply({"ok": False, "error": "--check and fixtures take no scene"})
        elif fixture is not None and not (isinstance(fixture, str) and FIXTURE.match(fixture)):
            return self._reply({"ok": False, "error": "bad fixture name"})
        deadline = time.monotonic() + timeout
        receive_deadline = deadline + REPORT_MARGIN
        if corpus or grouped or sample_range is not None:
            # Omarchy holds the payload until this arrives; see the module docstring.
            self._reply({"ok": True, "ready": True}, receive_deadline)
        archive = _recv_bytes(self.request, n_archive, receive_deadline)
        scratch = Path(tempfile.mkdtemp(prefix="job-", dir=server.scratch))
        try:
            args = [] if fixture is None else ["--fixture", fixture]
            extra = {}
            if corpus:
                extra["files"] = [(name, _recv_bytes(self.request, size, receive_deadline))
                                  for name, size in manifest]
                frame = scratch / "report.tar.gz"
                args = ["--corpus", str(frame), header["spec"]]
            elif numbers is not None:
                scene, frame = in_commit, scratch / "frame.pfm"
                if scene is None:
                    scene = scratch / "scene.br"
                    with open(scene, "wb") as handle:
                        _recv_into(self.request, n_input, receive_deadline, handle.write)
                args = [str(scene), str(frame), *(str(n) for n in numbers)]
                if sample_range is not None:
                    args = [SAMPLE_RANGE, *(str(n) for n in sample_range), *args]
                if grouped:
                    args = [GROUPED, *args]
            kind = ("grouped " * grouped + "sample-range " * (sample_range is not None)
                    + "render") if numbers else \
                f"fixture {fixture}" if fixture else "corpus" if corpus else "check"
            server.log(f"job {sha[:12]} metal {kind}")
            started = time.monotonic()
            cancel = threading.Event()
            watcher = _HangupWatcher(self.request, cancel)
            try:
                status = _cache_status(server.api().local_run(
                    archive, sha, backend, args, _remaining(deadline), cancel=cancel, **extra))
            except TimeoutError as exc:
                return self._reply({"ok": False, "timeout": True,
                                    "error": f"Mac deadline passed: {exc}"})
            except Exception:
                if cancel.is_set():
                    server.log(f"job {sha[:12]} cancelled: Omarchy hung up")
                    return None
                raise
            finally:
                watcher.stop()
            if cancel.is_set():
                server.log(f"job {sha[:12]} finished after Omarchy hung up; dropped")
                return None
            server.log(f"job {sha[:12]} done in {time.monotonic() - started:.1f}s"
                       + (f", cache {status}" if status else ""))
            done = {"ok": True, "output": 0}
            if status:
                done["cache"] = status
            if numbers is None and not corpus:
                return self._reply(done)
            if not frame.is_file():
                return self._reply({"ok": False, "error": "the Mac job produced no frame"})
            done["output"] = frame.stat().st_size
            self._reply(done)
            with open(frame, "rb") as handle:
                while chunk := handle.read(CHUNK):
                    _send(self.request, chunk, receive_deadline + 60.0)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


class Worker(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, scratch, api, log):
        self.api, self.log, self.scratch = api, log, scratch
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__(str(path), _Handler)


def serve(path, *, api=None, log=lambda m: None):
    """Serve on a fresh private socket at path; returns (worker, thread)."""
    api = api or (lambda: transport())
    path = Path(path)
    if len(os.fsencode(str(path))) > SUN_PATH_MAX:
        raise RuntimeError(f"socket path too long for AF_UNIX: {path}")
    scratch = path.parent / "scratch"
    scratch.mkdir(mode=0o700, exist_ok=True)
    old = os.umask(0o177)
    try:
        worker = Worker(path, scratch, api, log)
    finally:
        os.umask(old)
    thread = threading.Thread(target=worker.serve_forever, name="br-worker", daemon=True)
    thread.start()
    return worker, thread


def _remote(ssh, dest, mode, timeout=REMOTE_TIMEOUT):
    """Run REMOTE_SCRIPT on Omarchy. Returns (code, stdout, stderr)."""
    try:
        proc = subprocess.run([ssh, *SSH_OPTIONS, "-T", dest, "sh", "-s", "--", mode],
                              input=REMOTE_SCRIPT, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "", f"ssh {mode} timed out after {timeout:g}s"
    except OSError as exc:
        return 127, "", f"cannot run {ssh}: {exc}"
    return proc.returncode, proc.stdout, proc.stderr


def _last_line(text):
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else "no output"


def _mac_path(env=os.environ):
    """Put Homebrew's bin on PATH so local_run finds the pinned Rust toolchain."""
    parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    extra = [p for p in MAC_PATHS if os.path.isdir(p) and p not in parts]
    if extra:
        env["PATH"] = os.pathsep.join(extra + parts)


def connect(dest, *, ssh="ssh", log=print, once=False, stop=None):
    """Serve Mac jobs to dest until stopped. Returns an exit status."""
    if not dest or dest.startswith("-") or any(c.isspace() for c in dest):
        log(f"job_reverse: bad SSH destination {dest!r}")
        return 2
    stop = stop or threading.Event()
    _mac_path()
    home = Path(tempfile.mkdtemp(prefix="br-mac-"))
    local = home / "w.sock"
    worker = None
    proc = None

    def on_signal(signum, frame):
        stop.set()
        if proc and proc.poll() is None:
            proc.terminate()

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[sig] = signal.signal(sig, on_signal)
    try:
        worker, _ = serve(local, log=lambda m: log(f"job_reverse: {m}"))
        backoff = 1.0
        status = 0
        while not stop.is_set():
            code, out, err = _remote(ssh, dest, "prepare")
            remote = out.strip()
            if code == 4:
                log(f"job_reverse: {_last_line(err)}; retrying in {backoff:g}s")
                status = 1
            elif code != 0:
                log(f"job_reverse: cannot prepare {dest} (ssh exit {code}): {_last_line(err)}")
                status = 1
            elif (not remote.startswith("/") or ":" in remote or "\n" in remote
                  or len(os.fsencode(remote)) + 9 > SUN_PATH_MAX):
                log(f"job_reverse: unusable remote socket directory {remote!r}")
                return 1
            else:
                started = time.monotonic()
                log(f"job_reverse: serving Metal jobs to {dest} at {remote}/mac.sock")
                proc = subprocess.Popen(
                    [ssh, *SSH_OPTIONS, "-N", "-T", "-o", "ExitOnForwardFailure=yes",
                     "-o", "StreamLocalBindMask=0177",
                     "-R", f"{remote}/mac.sock:{local}", dest],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE, text=True)
                _, err = proc.communicate()
                code = proc.returncode
                proc = None
                if stop.is_set():
                    break
                log(f"job_reverse: ssh to {dest} ended (exit {code}): {_last_line(err)}")
                status = 1
                if time.monotonic() - started > BACKOFF_MAX:
                    backoff = 1.0
            if once or stop.is_set():
                return status
            if stop.wait(backoff):
                break
            backoff = min(BACKOFF_MAX, backoff * 2)
        return 0
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if worker:
            worker.shutdown()
            worker.server_close()
        shutil.rmtree(home, ignore_errors=True)
        # Removes the remote socket only if nothing answers on it any more.
        _remote(ssh, dest, "cleanup", timeout=15.0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="job_reverse.py", description="Serve Metal jobs from this Mac to Omarchy over "
        "a reverse SSH Unix-socket forward.")
    sub = parser.add_subparsers(dest="command", required=True)
    conn = sub.add_parser("connect", help="connect to Omarchy and serve until stopped")
    conn.add_argument("destination", metavar="USER@OMARCHY")
    conn.add_argument("--once", action="store_true", help="do not reconnect")
    conn.add_argument("--verbose", "-v", action="store_true")
    opt = parser.parse_args(argv)

    def log(message):
        # Per-job lines only with --verbose; connection state always.
        if opt.verbose or not message.startswith("job_reverse: job "):
            print(message, file=sys.stderr, flush=True)

    return connect(opt.destination, log=log, once=opt.once)


if __name__ == "__main__":
    sys.exit(main())
