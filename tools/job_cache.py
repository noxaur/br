"""Private per-user cache of built job executables, keyed by a SHA-256 hex build key.

materialize() copies a cached build into the job's scratch executable, or runs build() once and
publishes what it wrote. The cache lives in ~/.cache/br/executables (BR_JOB_CACHE_DIR overrides it,
BR_JOB_CACHE=0 turns it off) and must be a 0700 directory owned by this user; anything else, a
symlink included, makes the job build without the cache instead of trusting it.

Cached files are read-only and non-executable, are named <key>.<sha256 of contents>, and are
verified against that digest on every copy, so a corrupt or tampered entry is dropped and rebuilt.
Jobs only ever run their own 0700 copy. Builds of one key are serialized across processes with
flock on one of LOCK_SLOTS lock files; a crashed builder releases its lock with its process.
"""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import secrets
import stat
import time
from typing import Callable

MAX_ENTRIES = 16
MAX_BYTES = 2 << 30
LOCK_SLOTS = 64
LOCK_TIMEOUT = 1800.0  # past this a waiting job builds without the cache rather than wait on
STALE_TMP = 3600.0
CHUNK = 1 << 20
KEY = re.compile(r"[0-9a-f]{64}")
ENTRY = re.compile(r"([0-9a-f]{64})\.([0-9a-f]{64})")
NOFOLLOW = os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK


class Unavailable(Exception):
    """The cache directory is missing, foreign, shared or not a plain directory."""


def root() -> Path:
    return Path(os.environ.get("BR_JOB_CACHE_DIR") or Path.home() / ".cache" / "br" / "executables")


def _private_dir(name, dir_fd=None):
    try:
        os.mkdir(name, 0o700, dir_fd=dir_fd)
    except FileExistsError:
        pass
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
    st = os.fstat(fd)
    if st.st_uid != os.geteuid() or st.st_mode & 0o077:
        os.close(fd)
        raise Unavailable("%s is not private to this user" % name)
    return fd


def _listdir(dir_fd):
    # Btrfs can retain an old listing across scans of one open directory, even
    # after rewind. Reopen relative to the verified directory so a waiter sees
    # the previous builder's publication. dup() would share the same state.
    fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
    try:
        return os.listdir(fd)
    finally:
        os.close(fd)


def _unlink(dir_fd, name):
    try:
        os.unlink(name, dir_fd=dir_fd)
    except OSError:
        pass


class _Cache:
    def __init__(self):
        self.fds = []
        try:
            path = root()
            path.parent.mkdir(parents=True, exist_ok=True)
            top = self._keep(_private_dir(path))
            self.objects, self.locks, self.tmp = (self._keep(_private_dir(n, top)) for n in ("objects", "locks", "tmp"))
        except BaseException:
            self.__exit__()
            raise

    def _keep(self, fd):
        self.fds.append(fd)
        return fd

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for fd in self.fds:
            os.close(fd)

    def restore(self, key, executable):
        """Copy a verified entry for key to executable; drop entries that fail verification."""
        try:
            names = [n for n in _listdir(self.objects) if n.startswith(key + ".")]
        except OSError:
            return False
        for name in names:
            match = ENTRY.fullmatch(name)
            if match and _copy_verified(self.objects, name, match.group(2), executable):
                return True
            _unlink(self.objects, name)
        return False

    def lock(self, key):
        """Hold key's lock slot, or return None if the cache is unusable or the wait runs out."""
        name = "%02x.lock" % (int(key[:8], 16) % LOCK_SLOTS)
        try:
            try:
                fd = os.open(name, os.O_RDWR | os.O_CREAT | NOFOLLOW, 0o600, dir_fd=self.locks)
            except FileNotFoundError:
                # On macOS a racing O_CREAT can report ENOENT while another
                # process creates the slot. Open the winner's file if present.
                fd = os.open(name, os.O_RDWR | NOFOLLOW, dir_fd=self.locks)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
                os.close(fd)
                return None
            deadline = time.monotonic() + LOCK_TIMEOUT
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fd
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        os.close(fd)
                        return None
                    time.sleep(0.05)
                except OSError:  # no flock on this filesystem
                    os.close(fd)
                    return None
        except BaseException:
            os.close(fd)
            raise

    def publish(self, key, executable):
        """Store executable under key; False if it could not be stored. Never raises OSError."""
        tmp = "%d.%s" % (os.getpid(), secrets.token_hex(8))
        try:
            src = os.open(executable, os.O_RDONLY | NOFOLLOW)
            try:
                st = os.fstat(src)
                if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= MAX_BYTES:
                    return False
                dst = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | NOFOLLOW, 0o600, dir_fd=self.tmp)
                with os.fdopen(dst, "wb") as out:
                    digest = _stream(src, out)
                    os.fchmod(out.fileno(), 0o400)
                    out.flush()
                    os.fsync(out.fileno())
            finally:
                os.close(src)
            name = "%s.%s" % (key, digest)
            os.rename(tmp, name, src_dir_fd=self.tmp, dst_dir_fd=self.objects)
            _sync_dir(self.objects)
            for other in _listdir(self.objects):
                if other.startswith(key + ".") and other != name:
                    _unlink(self.objects, other)
            self.evict()
            return True
        except OSError:
            _unlink(self.tmp, tmp)
            return False

    def evict(self):
        """Drop stale temporaries and keep the newest entries within MAX_ENTRIES and MAX_BYTES."""
        now = time.time()
        for name in _listdir(self.tmp):
            try:
                if now - os.stat(name, dir_fd=self.tmp, follow_symlinks=False).st_mtime > STALE_TMP:
                    _unlink(self.tmp, name)
            except OSError:
                pass
        entries = []
        for name in _listdir(self.objects):
            try:
                st = os.stat(name, dir_fd=self.objects, follow_symlinks=False)
            except OSError:
                continue
            if ENTRY.fullmatch(name) and stat.S_ISREG(st.st_mode):
                entries.append((st.st_mtime, st.st_size, name))
            else:
                _unlink(self.objects, name)
        total = 0
        for index, (_, size, name) in enumerate(sorted(entries, reverse=True)):
            total += size
            if index >= MAX_ENTRIES or total > MAX_BYTES:
                _unlink(self.objects, name)


def _sync_dir(fd):
    try:
        os.fsync(fd)
    except OSError:  # some platforms and filesystems refuse to fsync a directory
        pass


def _touch(fd):
    """Mark an entry recently used so eviction keeps it; best effort."""
    try:
        os.utime(fd)
    except (OSError, NotImplementedError, TypeError):
        pass


def _job_dir(executable):
    """Create the job's executable directory, refusing a symlink or non-directory there."""
    parent = executable.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    os.close(fd)


def _stream(src, out):
    """Copy fd src to file out and return its SHA-256 hex."""
    digest = hashlib.sha256()
    while chunk := os.read(src, CHUNK):
        digest.update(chunk)
        out.write(chunk)
    return digest.hexdigest()


def _copy_verified(objects, name, digest, executable):
    """Copy a cache entry to a private 0700 executable if it is a sound entry matching digest.

    Problems reading the cache return False; problems writing the job's scratch directory raise."""
    try:
        src = os.open(name, os.O_RDONLY | NOFOLLOW, dir_fd=objects)
    except OSError:
        return False
    tmp = executable.with_name(".%s.%s.tmp" % (executable.name, secrets.token_hex(8)))
    done = False
    try:
        st = os.fstat(src)
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_nlink != 1
                or stat.S_IMODE(st.st_mode) != 0o400 or not 0 < st.st_size <= MAX_BYTES):
            return False
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o700), "wb") as out:
            actual = hashlib.sha256()
            while True:
                try:
                    chunk = os.read(src, CHUNK)
                except OSError:
                    return False
                if not chunk:
                    break
                actual.update(chunk)
                out.write(chunk)
            if actual.hexdigest() != digest:
                return False
            os.fchmod(out.fileno(), 0o700)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, executable)
        done = True
        _touch(src)
        return True
    finally:
        os.close(src)
        if not done:
            try:
                tmp.unlink()
            except OSError:
                pass


def materialize(key: str, executable: Path, build: Callable[[], None]) -> str:
    """Put the build for key at executable: 'hit' from the cache, 'miss' built and cached, or
    'bypass' built without the cache. build() runs at most once and its errors propagate."""
    if not KEY.fullmatch(key):
        raise ValueError("job cache key must be a lowercase SHA-256 hex digest")
    executable = Path(executable)
    if os.environ.get("BR_JOB_CACHE") == "0":
        build()
        return "bypass"
    try:
        cache = _Cache()
    except (OSError, Unavailable):
        build()
        return "bypass"
    with cache:
        _job_dir(executable)
        if cache.restore(key, executable):
            return "hit"
        lock = cache.lock(key)
        if lock is None:
            build()
            return "bypass"
        try:
            if cache.restore(key, executable):
                return "hit"
            build()
            return "miss" if cache.publish(key, executable) else "bypass"
        finally:
            os.close(lock)
