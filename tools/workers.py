"""Trusted render workers for br run, read from one explicit file. Python 3.9+, stdlib only.

The file is BR_WORKERS when set (an empty value turns it off), else ~/.config/br/workers. It must
be a regular file owned by you and not writable by group or others, since every worker it names
builds and runs whatever commit you send. Nothing is discovered: br run probes only the built-in
devices (local, omarchy, mac) and the workers listed here.

One worker per line; blank lines and text after # are ignored:

    NAME  DESTINATION  [speed=X] [via=wsl[:DISTRO]] [wake=RELAY/BACKENDS]

NAME is lower-case letters, digits, - and _ (at most 32, starting with a letter) and becomes a
--device choice. DESTINATION is an SSH destination (user@host or a ~/.ssh/config alias), reached
with BatchMode and strict host keys like BR_OMARCHY_HOST; its host key must already be known.
DESTINATION builtin names one of the built-in devices (local, omarchy, mac) to set only its speed.

speed (default 1, any positive number) is the worker's relative throughput: among free workers of
the same kind (GPU or CPU), br run prefers the fastest. via=wsl reaches Linux inside WSL2 through a
Windows OpenSSH server: the job runs as wsl.exe --exec /usr/bin/python3 in the default distribution,
or in DISTRO with via=wsl:DISTRO. Without via, DESTINATION must log in to a Linux or macOS shell.
"""
import os
from pathlib import Path
import re
import stat

BUILTIN = ("local", "omarchy", "mac")
RESERVED = BUILTIN + ("auto",)
NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}\Z")
# Same alphabet job_transport accepts for an SSH destination.
DESTINATION = re.compile(r"[A-Za-z0-9_.@:/\[\]%+-]+\Z")
DISTRO = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
MAX_WORKERS = 64


class ConfigError(Exception):
    pass


class Worker:
    __slots__ = ("name", "destination", "speed", "via", "line", "wake")

    def __init__(self, name, destination, speed=1.0, via=None, line=0, wake=None):
        self.wake = wake
        self.name, self.destination, self.speed, self.via, self.line = (
            name, destination, speed, via, line)

    def __repr__(self):
        return f"Worker({self.name!r}, {self.destination!r}, speed={self.speed}, via={self.via!r})"


def path_of(env):
    """(path, explicit) of the workers file, or (None, True) when BR_WORKERS is set but empty."""
    if "BR_WORKERS" in env:
        value = env["BR_WORKERS"].strip()
        return (Path(value).expanduser(), True) if value else (None, True)
    return Path.home() / ".config" / "br" / "workers", False


def _read(path, explicit):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        if explicit:
            raise ConfigError(f"workers file {path} (BR_WORKERS) does not exist")
        return None
    except OSError as exc:
        raise ConfigError(f"cannot read workers file {path}: {exc.strerror}; it must be a "
                          f"regular file, not a symlink")
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ConfigError(f"workers file {path} is not a regular file")
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ConfigError(f"workers file {path} must be owned by you and not writable by "
                              f"others (chmod 600 {path}); it decides where your commits run")
        data = f.read(1 << 20)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigError(f"workers file {path} is not UTF-8 text")


def parse(text, where="workers file"):
    """[Worker] from the file's text. Raises ConfigError naming the line on any mistake."""
    workers, names = [], set()
    for number, raw in enumerate(text.splitlines(), 1):
        fields = raw.split("#", 1)[0].split()
        if not fields:
            continue
        at = f"{where} line {number}"
        if len(fields) < 2:
            raise ConfigError(f"{at}: expected NAME DESTINATION [speed=X] [via=wsl[:DISTRO]] [wake=RELAY/BACKENDS]")
        name, destination, options = fields[0], fields[1], fields[2:]
        if not NAME.match(name):
            raise ConfigError(f"{at}: worker name {name!r} must be lower-case letters, digits, "
                              f"- and _, start with a letter and have at most 32 characters")
        if name == "auto" or (name in BUILTIN) != (destination == "builtin"):
            raise ConfigError(f"{at}: {name!r} " + (
                "is reserved" if name == "auto" else
                f"is a built-in device; write '{name} builtin speed=X' to set its speed"
                if name in BUILTIN else "uses builtin, which only the built-in devices "
                f"{', '.join(BUILTIN)} may use"))
        if name in names:
            raise ConfigError(f"{at}: worker {name!r} is listed twice")
        if destination != "builtin" and (not DESTINATION.match(destination)
                                          or destination.startswith(("-", "unix:"))):
            raise ConfigError(f"{at}: {destination!r} is not an SSH destination (user@host or "
                              f"an ~/.ssh/config alias)")
        speed, via, wake = 1.0, None, None
        for option in options:
            key, sep, value = option.partition("=")
            if key == "speed" and sep:
                try:
                    speed = float(value)
                except ValueError:
                    speed = float("nan")
                if not (0 < speed < 1e6):
                    raise ConfigError(f"{at}: speed must be a positive number, got {value!r}")
            elif key == "wake" and sep and destination != "builtin":
                relay, _, kinds = value.partition("/")
                if wake or not NAME.fullmatch(relay) or not set(kinds.split(",")) <= {"cpu", "cuda", "metal"}:
                    raise ConfigError(f"{at}: expected wake=SSH_ALIAS/cpu,cuda or another backend list")
                wake = (relay, frozenset(kinds.split(",")))
            elif key == "via" and sep and destination != "builtin" and (
                    value == "wsl" or value.startswith("wsl:") and DISTRO.match(value[4:])):
                via = value
            else:
                raise ConfigError(f"{at}: unknown option {option!r}; use speed=X, wake=RELAY/BACKENDS or "
                                  f"via=wsl[:DISTRO] (via only for SSH workers)")
        names.add(name)
        workers.append(Worker(name, destination, speed, via, number, wake))
        if len(workers) > MAX_WORKERS:
            raise ConfigError(f"{where}: more than {MAX_WORKERS} workers")
    return workers


def load(env=None):
    """[Worker] from the configured file; [] when the default file is absent."""
    env = os.environ if env is None else env
    path, explicit = path_of(env)
    if path is None:
        return []
    text = _read(path, explicit)
    return [] if text is None else parse(text, str(path))
