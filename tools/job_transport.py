"""Run br jobs on an exact commit in an isolated scratch tree, here or on a trusted host.

Public API. Failures raise RuntimeError; a passed deadline, ours or the worker's own
(exit status 124), raises TimeoutError instead:

    probe(host, timeout, *, shell=None) -> {'backends': [...], 'queue': {'cpu': int, 'gpu': int},
                                          'load': {'cpu': float, 'gpu': float}[, 'missing': str]
                                          [, 'host': {...}]}
    run(host, sha, backend, args, timeout, *, cancel=None, shell=None, files=None)
        -> 'hit' | 'miss' | 'bypass' | None
    local_probe(timeout) -> dict
    local_run(archive, sha, backend, args, timeout, *, cancel=None) -> 'hit' | 'miss' | 'bypass' | None
    archive_commit(sha) -> bytes

host is None for this machine, 'unix:...' for the reverse bridge in tools/job_reverse.py, or a trusted SSH destination such as
BR_OMARCHY_HOST, on any backend its worker supports. SSH runs in BatchMode with strict host
keys and no forwarding, so it never prompts, never learns a host key and never hands the remote
anything but the job. shell='wsl' or 'wsl:DISTRO' runs the job inside WSL2 behind a Windows OpenSSH
server (cmd.exe or PowerShell as its shell): the command is wsl.exe -e /usr/bin/python3 with a short
loader, and the bootstrap arrives as the first line of stdin. ssh's own stderr is kept out of the
terminal and its last line goes into the error. Setting run's cancel event stops the job on any
host and raises RuntimeError. A probe reports 'missing' and no backends when the worker lacks make
or cargo.

A corpus job is args ['--corpus', OUTPUT, SPEC] on an SSH or reverse-bridge host: the worker runs the commit's
tools/corpus.py on the scenes SPEC names (compact JSON, see corpus_spec) and returns its run folder
as one gzip tar at OUTPUT. Only such a job may carry files: (name, bytes) pairs whose names start
with corpus-inputs/, placed beside the supplied worker and never over the commit. The caller alone
decides which bytes those are; tools/corpus_farm.py sends only inputs proven against their pins.
A probe's optional 'host' carries tools/corpus_host.py facts (memory, disk, Blender), type-checked.

args is otherwise [] (--check), ['--fixture', NAME], or the seven strings
input output width height spp depth seed, which a cuda or metal job may prefix with '--grouped-lights'
(the worker refuses it on other backends and on commits whose renderer predates it). A render may
also carry '--sample-range', START, TOTAL right before the input (after '--grouped-lights' when both
are given): it renders samples START .. START+spp-1 of a TOTAL-sample sequence, with START >= 0,
TOTAL <= 1000000 and START + spp <= TOTAL. Both flags go to the renderer literally; a commit whose
renderer predates --sample-range rejects the extra arguments and the job fails. A cuda render may
also carry '--fp64-accum' (double-precision device accumulation) after '--grouped-lights' and before
'--sample-range'; it is refused on other backends and on unix: hosts, and goes to the renderer
literally, so a commit whose renderer predates it rejects the extra argument and the job fails. The input comes from the commit (a repo-relative path,
or a path inside this checkout) unless local_run is given a file outside the checkout. The output
is a path on the machine that calls run or local_run. It must not exist; it is linked in
atomically and only on success, and a file that appears there mid-job is kept, not clobbered.
The worker's output is not passed through, BR_JOB_VERBOSE included; a failure carries its last
8 KiB in the exception message, so the caller reports one actionable error. A successful run
returns only the build's executable cache result: 'hit', 'miss' or 'bypass', or None when the
worker or a reverse-bridge peer predates that report. The worker writes that one word to a private
file the scratch side names in BR_JOB_CACHE_REPORT, and the scratch side checks it is exactly one
of the three before adding it to its success reply as "cache"; nothing else the worker prints or
writes travels back.

Every job extracts `git archive SHA` into a fresh private scratch directory, so uncommitted edits
in this checkout can neither leak into a job nor be touched by one. tools/job_worker.py runs as
`python3 tools/job_worker.py probe` or `python3 tools/job_worker.py run BACKEND TIMEOUT [ARGS...]`.
Every job ships the controller's WORKER_FILES. These include the worker, its queue dependencies
(tools/compute_queue.py, tools/contention.py and tools/hrid.py) and the private executable cache
(tools/job_cache.py and tools/job_fingerprint.py). tools/corpus_host.py travels too when this checkout has it. A probe has no commit and runs them from an empty scratch root. A run always
uses them, never the commit's own copies, so render, --check and --fixture jobs work the same on
commits whose worker predates a fixture name, the cache or the worker itself (for example the Metal
revision 00fbeda). They go to a separate private directory next to the commit, never over its files,
and the worker runs from there with the commit as its working directory, BR_JOB_SCRATCH=1 and
BR_JOB_SOURCE_DIGEST set to the SHA-256 of the exact archive bytes the scratch side received and
checked against SHA. Neither variable is inherited from the caller's environment.

The scratch side is the BOOTSTRAP program below, fed over stdin by python3 -c locally or over SSH.
It holds a lock for the job's life, runs the worker in its own process group with a deadline, and
on timeout, signal or EOF on stdin (the controller exited or the connection dropped) it stops the
group and deletes the scratch directory. A later job sweeps scratch left by a SIGKILLed one.

Scratch lives in $TMPDIR/br-jobs-UID when the scratch side's TMPDIR is set, and the worker and its
compilers keep that TMPDIR; a TMPDIR that cannot hold scratch fails the job instead of falling back.
Without TMPDIR, Linux uses ~/.cache/br/jobs, since /tmp may be a small tmpfs or have a tight quota,
and gives the worker and its compilers TMPDIR=<job>/tmp, private to the job and removed with it. A
missing home, or one where another user could redirect any directory or link on the way, falls back
to br-jobs-UID in the system temporary directory; a full disk or exceeded quota fails with the
location and a fix instead. Only job-* entries in that dedicated directory are ever swept. The
compute queue does not follow TMPDIR (see tools/compute_queue.py), so jobs still share one queue.
"""
import base64
import json
import os
from pathlib import Path, PurePosixPath
import re
import io
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
WORKER = "tools/job_worker.py"
WORKER_FILES = (WORKER, "tools/compute_queue.py", "tools/contention.py", "tools/hrid.py", "tools/job_cache.py",
                "tools/job_fingerprint.py")
# Shipped when this checkout has it: host facts for probes and the corpus job's rules. Only a corpus job needs it.
OPTIONAL_WORKER_FILES = ("tools/corpus_host.py",)
BACKENDS = ("cpu", "cuda", "metal")
SSH_OPTIONS = (
    "-T", "-e", "none",
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=yes",
    "-o", "UpdateHostKeys=no",
    "-o", "ForwardAgent=no",
    "-o", "ForwardX11=no",
    "-o", "ClearAllForwardings=yes",
    "-o", "PermitLocalCommand=no",
    "-o", "RequestTTY=no",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
)
FIXTURE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z", re.ASCII)
KILL_GRACE = 3.0
CHUNK = 1 << 16
CACHE_STATUSES = ("hit", "miss", "bypass")
SAMPLE_RANGE = "--sample-range"
FP64 = "--fp64-accum"
MAX_SPP = 1_000_000
CORPUS = "--corpus"
CORPUS_FILES = "corpus-inputs/"
MAX_CORPUS_FILES = 512
MAX_CORPUS_BYTES = 1 << 30

BOOTSTRAP = r'''
import errno, fcntl, hashlib, json, os, pwd, shutil, signal, stat, subprocess, sys, tarfile, tempfile, threading, time

GRACE = 3.0
# Homebrew and rustup on macOS; /usr/lib/wsl/lib holds nvidia-smi inside WSL2.
EXTRA_PATH = ("~/.cargo/bin", "/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin", "/usr/lib/wsl/lib")
FULL = {errno.ENOSPC: "no space is left on the device"}
if hasattr(errno, "EDQUOT"):
    FULL[errno.EDQUOT] = "the disk quota is exceeded"


class Failure(Exception):
    timeout = False


class Timeout(Failure):
    timeout = True


class Unsafe(Exception):
    """A scratch location another user could redirect, or one that is not there."""


def full(error, where, doing):
    """An actionable Failure for ENOSPC or EDQUOT, else None."""
    if not isinstance(error, OSError) or error.errno not in FULL:
        return None
    return Failure("%s while %s in %s (%s); free space there, or set TMPDIR to a private "
                   "directory on a filesystem with room" % (
                       FULL[error.errno], doing, where, errno.errorcode[error.errno]))


def exact(stream, n):
    data = bytearray()
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise Failure("the controller disconnected during transfer")
        data += chunk
    return bytes(data)


class Frames:
    """The archive arrives as 4-byte big-endian length frames ended by an empty frame.

    digest hashes every payload byte read, including any drained after the tar's end.
    """

    def __init__(self, stream):
        self.stream, self.left, self.done = stream, 0, False
        self.digest = hashlib.sha256()

    def read(self, n=-1):
        out = bytearray()
        while not self.done and (n is None or n < 0 or len(out) < n):
            if not self.left:
                self.left = int.from_bytes(exact(self.stream, 4), "big")
                if not self.left:
                    self.done = True
                    break
            want = self.left if n is None or n < 0 else min(self.left, n - len(out))
            chunk = exact(self.stream, want)
            self.digest.update(chunk)
            out += chunk
            self.left -= want
        return bytes(out)

    def drain(self):
        while self.read(1 << 16):
            pass


def private(path):
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise Failure("br job scratch must be a private directory owned by you (mode 700)")
    return path


def prefixes(path):
    parts = [p for p in path.split("/") if p]
    return ["/"] + ["/" + "/".join(parts[:i]) for i in range(1, len(parts) + 1)]


def trusted(path):
    """Raise Unsafe unless only root and this user can change where path leads.

    Every directory on the way, as written and as resolved, belongs to root or this user and
    is not writable by others unless sticky; a symlink on the way belongs to root or this user.
    """
    if not os.path.isabs(path) or ".." in path.split("/"):
        raise Unsafe(path + " is not an absolute, normalized path")
    for p in prefixes(path) + prefixes(os.path.realpath(path)):
        info = os.lstat(p)
        if info.st_uid not in (0, os.getuid()):
            raise Unsafe(p + " belongs to another user")
        if stat.S_ISLNK(info.st_mode):
            continue
        if not stat.S_ISDIR(info.st_mode):
            raise Unsafe(p + " is not a directory")
        if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
            raise Unsafe(p + " is writable by other users")


def home_base():
    """~/.cache/br/jobs, a private directory used only for job scratch."""
    home = os.environ.get("HOME")
    if not home:
        try:
            home = pwd.getpwuid(os.getuid()).pw_dir
        except KeyError:
            raise Unsafe("this user has no home directory")
    trusted(home)
    path = home
    for name in (".cache", "br", "jobs"):
        path = os.path.join(path, name)
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        trusted(path)
    info = os.lstat(path)  # the swept namespace itself is never a link
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise Unsafe(path + " must be a private directory owned by you (mode 700)")
    return path


def scratch_base():
    """Return (the private directory that holds job scratch, whether TMPDIR chose it).

    An explicit TMPDIR is used or the job fails; it never falls back. Otherwise Linux uses
    ~/.cache/br/jobs, since /tmp can be a small tmpfs or have a tight quota, and the system
    temporary directory only when the home directory is missing or unsafe. A full disk or
    exceeded quota is reported, never retried elsewhere.
    """
    name = "br-jobs-%d" % os.getuid()
    explicit = os.environ.get("TMPDIR")
    if explicit:
        try:
            if not os.path.isabs(explicit):
                raise Unsafe("it is not an absolute path")
            if not os.path.isdir(explicit):
                raise Unsafe("it is not an existing directory")
            return private(os.path.join(explicit, name)), True
        except (Unsafe, OSError, Failure) as e:
            raise full(e, "$TMPDIR", "creating job scratch") or Failure(
                "TMPDIR cannot hold br job scratch: %s; fix or unset TMPDIR" %
                (e.strerror if isinstance(e, OSError) else e))
    if sys.platform.startswith("linux"):
        try:
            return home_base(), False
        except (Unsafe, OSError) as e:
            disk = full(e, "~/.cache/br/jobs", "creating job scratch")
            if disk:
                raise disk
    base = os.path.join(tempfile.gettempdir(), name)
    try:
        return private(base), False
    except OSError as e:
        raise full(e, "system temporary storage", "creating job scratch") or e


def remove(path):
    for top, dirs, _ in os.walk(path):
        for name in dirs:
            try:
                os.chmod(os.path.join(top, name), 0o700, follow_symlinks=False)
            except (OSError, NotImplementedError):
                pass
    shutil.rmtree(path, ignore_errors=True)


def sweep(base):
    """Called under base/mutex. Remove scratch whose bootstrap and worker are gone."""
    for name in os.listdir(base):
        job = os.path.join(base, name)
        if not name.startswith("job-") or os.path.islink(job):
            continue
        try:
            with open(os.path.join(job, "lock"), "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                remove(job)
        except BlockingIOError:
            pass
        except FileNotFoundError:
            remove(job)


def inside(root, name):
    # Both sides canonical: root itself may sit under a symlink (macOS /var is /private/var).
    root = os.path.realpath(root)
    target = os.path.realpath(os.path.join(root, name))
    return target == root or target.startswith(root + os.sep)


def extract(tar, root):
    if hasattr(tarfile, "data_filter"):
        tar.extractall(root, filter="data")
        return
    for member in tar:  # Python < 3.12 without the backported filter, e.g. macOS /usr/bin/python3
        if not (member.isfile() or member.isdir() or member.issym()):
            continue
        if os.path.isabs(member.name) or not inside(root, member.name):
            raise Failure("unsafe path in archive: " + member.name)
        if member.issym():
            link = os.path.join(os.path.dirname(member.name), member.linkname)
            if os.path.isabs(member.linkname) or not inside(root, link):
                raise Failure("unsafe link in archive: " + member.name)
        tar.extract(member, root, set_attrs=not member.issym())


def receive(stream, root, sha):
    """Extract the archive into root, check it is sha and return the SHA-256 of its bytes."""
    frames = Frames(stream)
    with tarfile.open(fileobj=frames, mode="r|") as tar:
        extract(tar, root)
        comment = tar.pax_headers.get("comment")
    frames.drain()
    if comment != sha:
        raise Failure("the archive is commit %s, expected %s" % (comment, sha))
    return frames.digest.hexdigest()


def place(files, dest, flags):
    for name, data in files:
        parts = name.split("/")
        if os.path.isabs(name) or any(p in ("", ".", "..") for p in parts):
            raise Failure("unsafe worker file: " + name)
        path = os.path.join(dest, *parts)
        os.makedirs(os.path.dirname(path), 0o700, exist_ok=True)
        with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
            f.write(data)


def mac_path(env):
    parts = env.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin").split(os.pathsep)
    extra = [os.path.expanduser(p) for p in EXTRA_PATH]
    extra = [p for p in extra if os.path.isdir(p) and p not in parts]
    return os.pathsep.join(extra + parts)


def stop(proc):
    if proc is None:
        return
    for sig, wait in ((signal.SIGTERM, GRACE), (signal.SIGKILL, 0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            pass


def collect(stream, keep, limit=None):
    """Drain a worker pipe into keep, holding only its last limit bytes when given."""
    while True:
        chunk = stream.read1(1 << 14)
        if not chunk:
            return
        keep += chunk
        if limit and len(keep) > limit:
            del keep[:-limit]


def cache_status(path):
    """The worker's one-word cache report, or None if it is missing or anything else."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            return None
        data = f.read(16)
    return {b"hit\n": "hit", b"miss\n": "miss", b"bypass\n": "bypass"}.get(data)


def interrupted(sig, frame):
    raise SystemExit(128 + sig)


def main():
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, interrupted)
    job = lock = worker = base = None
    doing = "starting"
    gone = threading.Event()
    reply = None
    try:
        header = json.loads(stdin.readline(1 << 20) or b"null")
        if not isinstance(header, dict):
            raise Failure("the controller disconnected before the job started")
        deadline = time.monotonic() + float(header["timeout"])
        files = [(name, exact(stdin, size)) for name, size in header["files"]]
        base, explicit = scratch_base()
        doing = "creating job scratch"
        with open(os.path.join(base, "mutex"), "a") as mutex:
            fcntl.flock(mutex, fcntl.LOCK_EX)
            sweep(base)
            job = tempfile.mkdtemp(prefix="job-", dir=base)
            lock = open(os.path.join(job, "lock"), "w")
            fcntl.flock(lock, fcntl.LOCK_EX)
        root, out = os.path.join(job, "root"), os.path.join(job, "out")
        os.mkdir(root, 0o700)
        os.mkdir(out, 0o700)
        command, env = [sys.executable, header["worker"]], dict(os.environ, PATH=mac_path(os.environ))
        if not explicit and sys.platform.startswith("linux"):
            # Compilers and the worker write temporaries inside the job, never to a shared /tmp.
            env["TMPDIR"] = os.path.join(job, "tmp")
            os.mkdir(env["TMPDIR"], 0o700)
        doing = "extracting the commit"
        digest = receive(stdin, root, header["sha"]) if header.get("sha") else None
        for name in ("BR_JOB_SCRATCH", "BR_JOB_SOURCE_DIGEST", "BR_JOB_CACHE_REPORT"):
            env.pop(name, None)  # only a verified job sets these
        report = None
        doing = "writing the worker files"
        if header["mode"] == "run" and digest:
            # The supplied worker runs beside the commit, never over its files.
            supplied = os.path.join(job, "worker")
            os.mkdir(supplied, 0o700)
            place(files, supplied, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW)
            command = [sys.executable, os.path.join(supplied, header["worker"])]
            env["BR_JOB_SCRATCH"], env["BR_JOB_SOURCE_DIGEST"] = "1", digest
            report = os.path.join(job, "cache")  # private, outside the commit and the output
            env["BR_JOB_CACHE_REPORT"] = report
        else:  # a probe: no commit, so the worker files are the whole root
            place(files, root, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        doing = "running the worker"

        def watch():
            # EOF means the controller exited or the connection dropped.
            while stdin.read1(1 << 16):
                pass
            gone.set()
            stop(worker)

        threading.Thread(target=watch, daemon=True).start()
        argv = command + [header["mode"]]
        if header["mode"] == "run":
            left = deadline - time.monotonic()
            seconds = left - min(0.5, left * 0.04)
            if seconds <= 0:
                raise Timeout("the deadline passed before the worker could start")
            args = list(header["args"])
            if header.get("artifact"):
                at = header.get("artifact_index", len(args) - 6)
                if type(at) is not int or not 0 <= at < len(args):
                    raise Failure("bad artifact position in the job header")
                args[at] = os.path.join(out, header["artifact"])
            argv += [header["backend"], str(seconds)] + args
        # The worker's own messages travel only in the error reply, never on a side channel.
        probing = header["mode"] == "probe"
        worker = subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE if probing else subprocess.STDOUT,
                                  start_new_session=True, pass_fds=(lock.fileno(),))
        tail, output = bytearray(), bytearray()
        messages = worker.stderr if probing else worker.stdout
        readers = [threading.Thread(target=collect, args=(messages, tail, 8192), daemon=True)]
        if probing:
            readers.append(threading.Thread(target=collect, args=(worker.stdout, output),
                                            daemon=True))
        for reader in readers:
            reader.start()

        def why(message):
            for reader in readers:
                reader.join(1.0)
            text = bytes(tail).decode("utf-8", "replace").strip()
            return message + (":\n" + text if text else "")

        try:
            left = deadline - time.monotonic()
            worker.wait(timeout=max(0.01, left - min(0.1, left * 0.01)))
        except subprocess.TimeoutExpired:
            stop(worker)
            raise Timeout(why("timed out after %gs" % float(header["timeout"])))
        for reader in readers:
            reader.join(1.0)
        output = bytes(output)
        if gone.is_set():
            return 1
        if worker.returncode == 124:  # the worker's own deadline, which we set from ours
            raise Timeout(why("timed out after %gs" % float(header["timeout"])))
        if worker.returncode:
            code = worker.returncode
            raise Failure(why("the worker was killed by signal %d" % -code if code < 0
                              else "the worker exited with status %d" % code))
        if header["mode"] == "probe":
            try:
                reply = ({"ok": True, "probe": json.loads(output)}, None)
            except ValueError:
                raise Failure(why("the worker probe printed no JSON: %r" % output[-200:]))
        elif header.get("artifact"):
            path = os.path.join(out, header["artifact"])
            if not os.path.isfile(path) or os.path.islink(path):
                raise Failure(why("the worker exited 0 but wrote no output"))
            reply = ({"ok": True, "size": os.path.getsize(path)}, path)
        else:
            reply = ({"ok": True}, None)
        status = cache_status(report) if report else None
        if status and header["mode"] == "run":
            reply[0]["cache"] = status
    except Failure as e:
        reply = ({"ok": False, "error": str(e), "timeout": e.timeout}, None)
    except Exception as e:
        disk = full(e, "$TMPDIR" if os.environ.get("TMPDIR") else "job scratch", doing)
        if disk:
            reply = ({"ok": False, "error": str(disk), "timeout": False}, None)
        else:
            reply = ({"ok": False, "error": "%s: %s" % (type(e).__name__, e)}, None)
    finally:
        try:
            if reply and not gone.is_set():
                stdout.write(json.dumps(reply[0]).encode() + b"\n")
                if reply[1]:
                    with open(reply[1], "rb") as f:
                        shutil.copyfileobj(f, stdout, 1 << 16)
                stdout.flush()
        except OSError:
            pass
        finally:
            stop(worker)
            if lock:
                lock.close()
            if job:
                remove(job)
    return 0


try:
    code = main()
except SystemExit as e:  # a signal arrived; main already cleaned up
    code = e.code if isinstance(e.code, int) else 1
try:
    sys.stdout.flush()
    sys.stderr.flush()
except OSError:
    pass
os._exit(code)  # the stdin watcher thread may still be blocked in read
'''


def _fail(message):
    raise RuntimeError(message)


def _git(*args, **kwargs):
    return subprocess.run(["git", "-C", str(ROOT), *args], stdin=subprocess.DEVNULL,
                          capture_output=True, **kwargs)


def _commit(sha):
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
        _fail(f"expected a full commit SHA, got {sha!r}")
    found = _git("rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}", text=True)
    if found.returncode or found.stdout.strip() != sha:
        _fail(f"commit {sha} is not in {ROOT}; commit and fetch it first")
    return sha


def archive_commit(sha):
    """The tar of exactly this commit, with the commit ID as its pax comment."""
    result = _git("archive", "--format=tar", _commit(sha))
    if result.returncode:
        _fail(f"git archive {sha} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def _worker_files():
    files = []
    for name in WORKER_FILES + OPTIONAL_WORKER_FILES:
        try:
            files.append((name, (ROOT / name).read_bytes()))
        except OSError as e:
            if name not in OPTIONAL_WORKER_FILES:
                _fail(f"cannot read {name} for the job: {e.strerror}")
    return files


def _timeout(timeout):
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        timeout = 0.0
    if not timeout > 0 or timeout != timeout or timeout == float("inf"):
        _fail(f"timeout must be a positive number of seconds, got {timeout!r}")
    return timeout


def _input(value, sha, local, in_commit):
    """Map an input to a path the worker opens from the scratch root.

    Inside this checkout (or relative and not a local file) it is read from the commit, never
    from the working tree. A local job may also read an existing file outside the checkout.
    """
    absolute = Path(os.path.abspath(value))
    try:
        rel = PurePosixPath(absolute.relative_to(ROOT).as_posix())
    except ValueError:
        if local and absolute.is_file():
            return str(absolute)
        if Path(value).is_absolute():
            _fail(f"input {value} does not exist here and is not inside {ROOT}")
        rel = PurePosixPath(Path(value).as_posix())
    if not rel.parts or ".." in rel.parts or rel.is_absolute():
        _fail(f"input {value} is not a path inside the repository")
    if not in_commit(str(rel)):
        _fail(f"input {rel} is not in commit {sha[:12]}; commit it first")
    return str(rel)


def _git_has(sha):
    return lambda rel: not _git("cat-file", "-e", f"{sha}:{rel}").returncode


def _archive_has(archive):
    names = []

    def has(rel):
        if not names:
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
                names.extend(m.name for m in tar if m.isfile() or m.issym())
        return rel in names
    return has


def corpus_spec(text):
    """The dict a corpus SPEC encodes (tools/corpus_host.py spec), or RuntimeError."""
    try:
        from . import corpus_host
    except ImportError:
        try:
            import corpus_host
        except ImportError:
            _fail("tools/corpus_host.py is missing; it defines corpus jobs")
    try:
        return corpus_host.spec(text)
    except ValueError as e:
        _fail(str(e))


def _corpus_files(files):
    """[(name, bytes)] checked for a corpus job: only corpus-inputs/ names that cannot leave their folder."""
    files = list(files or ())
    total, seen = 0, set()
    for entry in files:
        if not (isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[0], str)
                and isinstance(entry[1], (bytes, bytearray))):
            _fail("job files must be (name, bytes) pairs")
        name = entry[0]
        parts = name.split("/")
        if (not name.startswith(CORPUS_FILES) or len(parts) < 3 or name in seen or len(name) > 512
                or any(p in ("", ".", "..") for p in parts) or re.search(r"[\x00-\x1f\\:]", name)):
            _fail(f"unsafe job file name: {name!r}")
        seen.add(name)
        total += len(entry[1])
    if len(files) > MAX_CORPUS_FILES or total > MAX_CORPUS_BYTES:
        _fail(f"a corpus job carries at most {MAX_CORPUS_FILES} files and {MAX_CORPUS_BYTES >> 20} MiB")
    return [(name, bytes(data)) for name, data in files]


def _job(sha, backend, args, backends, local, in_commit):
    """Validate and return (header fields, output path or None)."""
    if backend not in backends:
        _fail(f"backend must be one of {', '.join(backends)}, got {backend!r}")
    if not isinstance(args, (list, tuple)) or not all(isinstance(a, str) for a in args):
        _fail("args must be a list of strings")
    args = list(args)
    if not args:
        return {"args": []}, None
    if args[0] == CORPUS:
        if local or backend not in ("cpu", "cuda", "metal") or len(args) != 3:
            _fail("a corpus job is ['--corpus', OUTPUT, SPEC] on a remote worker's cpu, metal or cuda backend")
        corpus_spec(args[2])
        for tool in ("tools/corpus.py", "tools/corpus_catalog.py", "corpus/sources.json"):
            if not in_commit(tool):
                _fail(f"commit {sha[:12]} has no {tool}, so it cannot run a corpus job")
        output = Path(os.path.abspath(args[1]))
        if os.path.lexists(output):
            _fail(f"output {output} already exists; jobs never overwrite")
        if not output.parent.is_dir():
            _fail(f"output directory {output.parent} does not exist")
        return {"args": [CORPUS, "output.tar.gz", args[2]], "artifact": "output.tar.gz", "artifact_index": 1}, output
    flags = []
    if args[:1] == ["--grouped-lights"]:
        if backend not in ("cuda", "metal"):
            _fail(f"--grouped-lights needs the cuda or metal backend, not {backend!r}")
        if len(args) not in (8, 9, 11, 12):
            _fail("--grouped-lights takes input output width height spp depth seed, optionally after "
                  "--fp64-accum and --sample-range START TOTAL")
        flags, args = args[:1], args[1:]
    if args[:1] == [FP64]:
        if backend != "cuda":
            _fail(f"{FP64} needs the cuda backend, not {backend!r}")
        if len(args) not in (8, 11):
            _fail(f"{FP64} takes input output width height spp depth seed, optionally after "
                  "--sample-range START TOTAL")
        flags, args = flags + args[:1], args[1:]
    if args[:1] == [SAMPLE_RANGE]:
        if len(args) != 10:
            _fail("--sample-range takes START TOTAL, then input output width height spp depth seed")
        flags, args = flags + args[:3], args[3:]
        start, total = flags[-2:]
        for name, value in (("START", start), ("TOTAL", total), ("spp", args[4])):
            if not re.fullmatch(r"[0-9]+", value):
                _fail(f"--sample-range {name} must be a non-negative integer, got {value!r}")
        if not 1 <= int(total) <= MAX_SPP:
            _fail(f"--sample-range TOTAL must be from 1 to {MAX_SPP}, got {total}")
        if int(start) + int(args[4]) > int(total):
            _fail(f"--sample-range {start} {total} with spp {args[4]} runs past sample {total}")
    if "--grouped-lights" in args or FP64 in args or SAMPLE_RANGE in args:
        _fail("render flags must come first, once each, in the order --grouped-lights, "
              "--fp64-accum, --sample-range START TOTAL, before the input")
    if len(args) == 2 and args[0] == "--fixture":
        if not FIXTURE.match(args[1]):
            _fail(f"fixture name must be a simple identifier, got {args[1]!r}")
        return {"args": args}, None
    if len(args) != 7:
        _fail("args must be [], ['--fixture', NAME] or input output width height spp depth seed")
    for name, value in zip(("width", "height", "spp", "depth"), args[2:6]):
        if not re.fullmatch(r"[0-9]+", value):
            _fail(f"{name} must be a non-negative integer, got {value!r}")
    if not re.fullmatch(r"-?[0-9]+", args[6]):
        _fail(f"seed must be an integer, got {args[6]!r}")
    output = Path(os.path.abspath(args[1]))
    if not args[1] or output.is_dir():
        _fail(f"output {args[1]!r} must be a file path")
    if os.path.lexists(output):
        _fail(f"output {output} already exists; jobs never overwrite")
    if not output.parent.is_dir():
        _fail(f"output directory {output.parent} does not exist")
    args[0] = _input(args[0], sha, local, in_commit)
    suffix = output.suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", output.suffix) else ""
    args[1] = "output" + suffix
    return {"args": flags + args, "artifact": args[1]}, output


# Through a Windows OpenSSH server the command line passes cmd.exe or PowerShell, which cap its
# length, so WSL jobs read the bootstrap as the first line of stdin; this has no space or quote
# either shell would reinterpret.
WSL_LOADER = "exec(__import__('base64').b64decode(__import__('sys').stdin.buffer.readline()))"
WSL_DISTRO = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _ssh_command(host, timeout, shell=None):
    """(argv, label, stdin preamble) for one SSH job. shell is None, 'wsl' or 'wsl:DISTRO'."""
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9_.@:/\[\]%+-]+", host) or host[0] == "-":
        _fail(f"not an SSH destination: {host!r}")
    code = base64.b64encode(BOOTSTRAP.encode()).decode()
    connect = str(max(1, min(30, int(timeout))))
    if shell is None:
        remote, preamble = f"/usr/bin/python3 -c 'import base64;exec(base64.b64decode(\"{code}\"))'", b""
    elif shell == "wsl" or (isinstance(shell, str) and shell.startswith("wsl:")
                            and WSL_DISTRO.fullmatch(shell[4:])):
        distro = f"-d {shell[4:]} " if shell != "wsl" else ""
        remote, preamble = f'wsl.exe {distro}-e /usr/bin/python3 -c "{WSL_LOADER}"', code.encode() + b"\n"
    else:
        _fail(f"shell must be None, 'wsl' or 'wsl:DISTRO', got {shell!r}")
    where = f"ssh {host}" + (f" ({shell})" if shell else "")
    return ["ssh", *SSH_OPTIONS, "-o", f"ConnectTimeout={connect}", "--", host, remote], where, preamble


def _stop(proc):
    for sig, wait in ((signal.SIGTERM, KILL_GRACE), (signal.SIGKILL, KILL_GRACE)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            pass


def _exchange(command, where, header, archive, timeout, output=None, cancel=None, preamble=b"", extra=()):
    """Feed one job to BOOTSTRAP via command; return the reply, writing any artifact to output.

    archive is None or an iterable of byte chunks; it is framed so stdin can stay open after it
    as the liveness signal the bootstrap watches. Setting cancel (a threading.Event) stops
    the job as if the deadline had passed, but raises "cancelled".
    """
    files = _worker_files() + list(extra)
    header = dict(header, timeout=timeout, worker=WORKER, files=[[n, len(d)] for n, d in files])
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True)
    expired = threading.Event()
    sent = {}
    # ssh's own complaints (an offline host, a refused key) go into the error, not the terminal.
    noise = bytearray()

    def drain():
        while chunk := proc.stderr.read1(1 << 12):
            noise.extend(chunk)
            del noise[:-2048]

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    def said():
        reader.join(1.0)
        data = bytes(noise)
        # wsl.exe and other Windows tools write UTF-16; never pass control bytes on.
        text = data.decode("utf-16-le", "replace") if data.count(0) > len(data) // 4 else \
            data.decode("utf-8", "replace")
        text = "".join(c if c.isprintable() or c == "\n" else " " for c in text)
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        return f": {lines[-1][:300]}" if lines else ""

    def feed():
        try:
            proc.stdin.write(preamble + json.dumps(header).encode() + b"\n")
            for _, data in files:
                proc.stdin.write(data)
            for chunk in archive or ():
                if chunk:
                    proc.stdin.write(len(chunk).to_bytes(4, "big") + chunk)
            if archive is not None:
                proc.stdin.write(bytes(4))
            proc.stdin.flush()
        except Exception as e:  # noqa: BLE001 - reported with the reply
            sent["error"] = e
            try:
                proc.stdin.close()  # the bootstrap fails fast on the truncated stream
            except (OSError, ValueError):  # ValueError: the reply side already closed it
                pass

    def expire():
        expired.set()
        _stop(proc)

    timer = threading.Timer(timeout, expire)
    timer.daemon = True
    writer = threading.Thread(target=feed, daemon=True)
    finished = threading.Event()
    cancelled = threading.Event()

    def watch_cancel():
        while not finished.wait(0.1):
            if cancel.is_set():
                cancelled.set()
                _stop(proc)
                return

    timer.start()
    writer.start()
    if cancel is not None:
        threading.Thread(target=watch_cancel, daemon=True).start()
    try:
        line = proc.stdout.readline(1 << 20)
        try:
            reply = json.loads(line)
        except ValueError:
            reply = None
        if not isinstance(reply, dict):
            if cancelled.is_set():
                _fail(f"{where}: cancelled")
            if expired.is_set():
                raise TimeoutError(f"{where}: timed out after {timeout:g}s")
            code = proc.wait()
            if code == 255 and where.startswith("ssh "):
                _fail(f"{where}: could not connect (BatchMode, strict host keys){said()}")
            detail = f": {sent['error']}" if "error" in sent else said()
            _fail(f"{where}: the job ended without a reply (exit status {code}){detail}")
        if not reply.get("ok"):
            detail = f" ({sent['error']})" if "error" in sent else ""
            message = f"{where}: {reply.get('error', 'the job failed')}{detail}"
            if reply.get("timeout") is True:
                raise TimeoutError(message)
            _fail(message)
        if output is not None:
            _receive(proc.stdout, reply.get("size"), output, where, expired, timeout, cancelled)
        return reply
    finally:
        finished.set()
        timer.cancel()
        try:
            proc.stdin.close()
        except (OSError, ValueError):  # ValueError: feed() closed it at the same moment
            pass
        try:
            proc.wait(KILL_GRACE)
        except subprocess.TimeoutExpired:
            _stop(proc)
        proc.stdout.close()
        writer.join(KILL_GRACE)
        reader.join(KILL_GRACE)
        proc.stderr.close()


def _receive(stream, size, output, where, expired, timeout, cancelled):
    if not isinstance(size, int) or size < 0:
        _fail(f"{where}: bad artifact size {size!r}")
    fd, temp = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            left = size
            while left:
                chunk = stream.read(min(left, CHUNK))
                if not chunk:
                    if cancelled.is_set():
                        _fail(f"{where}: cancelled")
                    if expired.is_set():
                        raise TimeoutError(f"{where}: timed out after {timeout:g}s")
                    _fail(f"{where}: the connection closed during the artifact transfer")
                f.write(chunk)
                left -= len(chunk)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(temp, 0o666 & ~_umask())
        try:
            os.link(temp, output)  # atomic and, unlike rename, never replaces a file
        except FileExistsError:
            _fail(f"{where}: {output} appeared while the job ran; kept it and dropped the result")
    finally:
        Path(temp).unlink(missing_ok=True)


def _umask():
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _local_command():
    return [sys.executable, "-c", BOOTSTRAP], "local job"


def cache_status(reply):
    """The validated cache result in a success reply, or None when absent or malformed."""
    status = reply.get("cache") if isinstance(reply, dict) else None
    return status if isinstance(status, str) and status in CACHE_STATUSES else None


def _probe_result(data, where):
    try:
        backends = data["backends"]
        queue, load = data["queue"], data["load"]
        result = {
            "backends": [b for b in backends],
            "queue": {k: queue[k] for k in ("cpu", "gpu")},
            "load": {k: float(load[k]) for k in ("cpu", "gpu")},
        }
    except (KeyError, TypeError, ValueError):
        _fail(f"{where}: malformed probe {data!r}")
    if isinstance(data.get("missing"), str):  # why a worker offers no backend
        result["missing"] = data["missing"][:200]
    if isinstance(data.get("host"), dict):  # tools/corpus_host.py facts; anything unexpected is dropped
        result["host"] = _host_facts(data["host"])
    if (not all(b in BACKENDS for b in result["backends"])
            or not all(type(v) is int and v >= 0 for v in result["queue"].values())
            or not all(0.0 <= v <= 1.0 for v in result["load"].values())):
        _fail(f"{where}: malformed probe {data!r}")
    waiting = data.get("waiting")
    if isinstance(waiting, dict) and all(type(waiting.get(k)) is int and 0 <= waiting[k] <= n
                                         for k, n in result["queue"].items()):
        result["waiting"] = {k: waiting[k] for k in result["queue"]}
    return result


def _host_facts(data):
    """Only the known scalar facts of a probe's host report, each bounded."""
    out = {}
    for key in ("cpus", "memory_mib", "available_mib", "disk_mib"):
        if type(data.get(key)) is int and 0 <= data[key] <= 1 << 40:
            out[key] = data[key]
    for key in ("platform", "machine", "python", "blender_other"):
        if isinstance(data.get(key), str) and re.fullmatch(r"[A-Za-z0-9._, +-]{1,64}", data[key]):
            out[key] = data[key]
    if type(data.get("wsl")) is bool:
        out["wsl"] = data["wsl"]
    found = data.get("blender")
    if (isinstance(found, dict) and found.get("kind") in ("native", "windows")
            and isinstance(found.get("series"), str) and re.fullmatch(r"[0-9.]{0,16}", found["series"])):
        out["blender"] = {"kind": found["kind"], "series": found["series"]}
    return out


def _probe(command, where, timeout, preamble=b""):
    reply = _exchange(command, where, {"mode": "probe"}, None, timeout, preamble=preamble)
    return _probe_result(reply.get("probe"), where)


def local_probe(timeout):
    """Probe this machine. Needs only the worker files, never an archive."""
    command, where = _local_command()
    return _probe(command, where, _timeout(timeout))


def local_run(archive, sha, backend, args, timeout, *, cancel=None, files=None):
    """Run a job on this machine from archive, the bytes of archive_commit(sha) on any clone.

    The commit need not be in this checkout. Paths in args are local to this machine. The
    scratch side checks that the archive really is sha before running anything. Setting the
    optional cancel event stops the job and its worker group and raises RuntimeError.
    Returns the build's cache result ('hit', 'miss' or 'bypass') or None.
    """
    timeout = _timeout(timeout)
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
        _fail(f"expected a full commit SHA, got {sha!r}")
    if not isinstance(archive, (bytes, bytearray)) or not archive:
        _fail("archive must be the non-empty bytes of archive_commit(sha)")
    archive = bytes(archive)
    corpus = files is not None
    if corpus:
        if not args or args[0] != CORPUS or backend != "metal":
            _fail("only a reverse Metal corpus job may carry files")
        files = _corpus_files(files)
    try:
        job, output = _job(sha, backend, args, BACKENDS, not corpus, _archive_has(archive))
    except tarfile.TarError as e:
        _fail(f"archive is not a tar: {e}")
    view = memoryview(archive)
    chunks = (view[i:i + CHUNK] for i in range(0, len(view), CHUNK))
    command, where = _local_command()
    return cache_status(_exchange(command, where, dict(job, mode="run", sha=sha, backend=backend),
                                  chunks, timeout, output, cancel, extra=files or ()))


def _reverse():
    try:
        from . import job_reverse
    except ImportError:
        try:
            import job_reverse
        except ImportError:
            _fail("tools/job_reverse.py is missing; it serves unix: hosts")
    return job_reverse


def probe(host, timeout, *, shell=None):
    """Probe a machine. shell='wsl' or 'wsl:DISTRO' reaches WSL2 behind a Windows SSH server."""
    if host is None:
        return local_probe(timeout)
    if isinstance(host, str) and host.startswith("unix:"):
        return _probe_result(_reverse().probe(host, timeout), host)
    timeout = _timeout(timeout)
    command, where, preamble = _ssh_command(host, timeout, shell)
    return _probe(command, where, timeout, preamble)


def run(host, sha, backend, args, timeout, *, cancel=None, shell=None, files=None):
    """Run one job; return its cache result ('hit', 'miss' or 'bypass') or None.

    Setting the optional cancel event stops the job wherever it runs and raises RuntimeError.
    shell is as for probe. files is only for a corpus job on an SSH or reverse-bridge host (see the module text).
    """
    corpus = list(args[:1]) == [CORPUS] if isinstance(args, (list, tuple)) else False
    if files and not corpus:
        _fail("only a corpus job may carry files")
    if corpus and host is None:
        _fail("a corpus job runs on an SSH worker; run tools/corpus.py without --farm on this machine")
    files = _corpus_files(files) if corpus else []
    if host is None:
        return local_run(archive_commit(sha), sha, backend, args, timeout, cancel=cancel)
    if isinstance(host, str) and host.startswith("unix:"):
        if FP64 in args:  # the reverse bridge serves the Mac, which has no CUDA renderer
            _fail(f"{FP64} needs a cuda worker; {host} is the reverse bridge")
        if corpus:
            _commit(sha)
            _job(sha, backend, args, BACKENDS, False, _git_has(sha))
            return _reverse().run(host, sha, backend, args, timeout, cancel=cancel, files=files)
        if cancel is None:
            status = _reverse().run(host, sha, backend, args, timeout)
        else:
            status = _reverse().run(host, sha, backend, args, timeout, cancel=cancel)
        return status if status in CACHE_STATUSES else None
    timeout = _timeout(timeout)
    command, where, preamble = _ssh_command(host, timeout, shell)
    _commit(sha)
    job, output = _job(sha, backend, args, BACKENDS, False, _git_has(sha))
    git = subprocess.Popen(["git", "-C", str(ROOT), "archive", "--format=tar", sha],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)

    def chunks():
        while chunk := git.stdout.read(CHUNK):
            yield chunk
        if git.wait():
            raise RuntimeError(f"git archive {sha} failed")

    try:
        return cache_status(_exchange(command, where, dict(job, mode="run", sha=sha, backend=backend),
                                      chunks(), timeout, output, cancel, preamble, files))
    finally:
        git.stdout.close()
        if git.poll() is None:
            git.kill()
        git.wait()
