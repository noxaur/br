# SPDX-License-Identifier: MIT
"""Host resources and Blender discovery for corpus runs. Python 3.9+, stdlib only.

  python3 tools/corpus_host.py          print this host's facts as JSON

Memory. A corpus step is stopped when its whole process tree holds more resident memory than the
limit: --memory-mib, else BR_CORPUS_MEMORY_MIB, else half of physical memory but at least 4 GiB,
always leaving 2 GiB for the host. On Linux a step is also stopped when the host itself has under
LOW_AVAILABLE left, before the kernel picks a victim.

Blender. A native `blender` on PATH (or BLENDER) is used as it is. Inside WSL2 without one, the
Windows install under "Program Files/Blender Foundation/Blender 5.3" is used through a private
`blender` shim: it turns absolute paths into Windows paths, keeps TEMP and the user config inside
the job, and records the Windows process ID so its memory counts toward the limit. Nothing is
installed or configured on the host.
"""
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

SERIES = "5.3"
WINDOWS_BLENDER = Path("/mnt/c/Program Files/Blender Foundation")
TASKLIST = "/mnt/c/Windows/System32/tasklist.exe"
PIDFILE = ".blender.winpid"
GIB = 1 << 20  # in KiB
LOW_AVAILABLE = GIB // 2
MEMORY_ENV = "BR_CORPUS_MEMORY_MIB"
MIB_RANGE = (256, 1 << 20)


# A corpus job's SPEC: name -> (low, high) for integers, a tuple of choices for strings, bool for flags.
SPEC_FIELDS = {"size": (4, 1024), "spp": (1, 65536), "depth": (1, 1024), "seed": (0, 2147483647),
               "reference_spp": (1, 65536), "reference_seed": (0, 2147483647),
               "timeout": (1, 3600), "max_mib": (1, 1024), "memory_mib": (0, 1 << 20),
               "disk_reserve_mib": (64, 1 << 20), "mutation": ("none", "shift", "exposure", "both"),
               "aux": bool, "baseline": bool, "ingest": bool}
SCENE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*(?:/[A-Za-z0-9][A-Za-z0-9._+ -]*){1,6}\Z")
FARM_BACKENDS = ("cpu", "cuda")
MAX_IDS = 16


def spec(text):
    """The dict a corpus job SPEC encodes, or ValueError. The controller and the worker accept exactly this."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        data = None
    # A controller may retry an earlier snapshot while the local transport has been updated.
    if isinstance(data, dict):
        data.setdefault("ingest", False)
        data.setdefault("reference_seed", data.get("seed"))
        data.setdefault("reference_spp", data.get("spp"))
    if not isinstance(data, dict) or set(data) != set(SPEC_FIELDS) | {"ids", "backends"}:
        raise ValueError("corpus SPEC must be a JSON object with ids, backends, " + ", ".join(sorted(SPEC_FIELDS)))
    ids, wanted = data["ids"], data["backends"]
    if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_IDS or len(set(map(str, ids))) != len(ids)
            or not all(isinstance(i, str) and len(i) <= 200 and SCENE_ID.match(i) and ".." not in i for i in ids)):
        raise ValueError(f"corpus SPEC ids must be 1 to {MAX_IDS} distinct catalog scene IDs")
    if (not isinstance(wanted, list) or not wanted or len(set(map(str, wanted))) != len(wanted)
            or (wanted != ["metal"] and not all(b in FARM_BACKENDS for b in wanted))):
        raise ValueError("corpus SPEC backends must be cpu, cuda, both, or metal alone")
    for name, rule in SPEC_FIELDS.items():
        value = data[name]
        if rule is bool:
            ok = type(value) is bool
        elif isinstance(rule[0], str):
            ok = value in rule
        else:
            ok = type(value) is int and rule[0] <= value <= rule[1]
        if not ok:
            raise ValueError(f"corpus SPEC {name} is out of range: {value!r}")
    return data


def _out(cmd, timeout=5):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout,
                              stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def wsl():
    return sys.platform.startswith("linux") and "microsoft" in platform.release().lower()


def memory():
    """(total, available) physical memory in KiB. available is None where it cannot be trusted (macOS)."""
    try:
        text = Path("/proc/meminfo").read_text()
        return tuple(int(re.search(rf"^{name}:\s+(\d+) kB", text, re.M)[1]) for name in ("MemTotal", "MemAvailable"))
    except (OSError, TypeError, ValueError):
        total = _out(["sysctl", "-n", "hw.memsize"]).strip()
        return (int(total) >> 10 if total.isdigit() else 0), None


def tree_rss(pid):
    """KiB resident in pid and every descendant, or None once pid is gone."""
    rows = {}
    for line in _out(["ps", "-A", "-o", "pid=,ppid=,rss="]).splitlines():
        parts = line.split()
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            rows[int(parts[0])] = (int(parts[1]), int(parts[2]))
    if pid not in rows:
        return None
    children = {}
    for child, (parent, _) in rows.items():
        children.setdefault(parent, []).append(child)
    total, todo, seen = 0, [pid], set()
    while todo:
        current = todo.pop()
        if current not in seen:
            seen.add(current)
            total += rows[current][1]
            todo.extend(children.get(current, ()))
    return total


def windows_rss(folder):
    """KiB working set of the Windows Blender this folder's shim started, else 0."""
    try:
        pid = (Path(folder) / PIDFILE).read_text().strip()
    except OSError:
        return 0
    if not pid.isdigit():
        return 0
    row = _out([TASKLIST, "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"]).strip()
    match = re.match(r'"blender\.exe","%s",.*,"([^"]*)K"\Z' % pid, row, re.I)
    # The thousands separator follows the Windows locale.
    return int(re.sub(r"\D", "", match[1]) or 0) if match else 0


def memory_limit(requested_mib=0, env=None):
    """(limit in KiB, how it was chosen). Raises ValueError for a bad BR_CORPUS_MEMORY_MIB."""
    env = os.environ if env is None else env
    if requested_mib:
        return requested_mib << 10, f"--memory-mib {requested_mib}"
    raw = env.get(MEMORY_ENV, "").strip()
    if raw:
        if not raw.isdigit() or not MIB_RANGE[0] <= int(raw) <= MIB_RANGE[1]:
            raise ValueError(f"{MEMORY_ENV} must be whole MiB from {MIB_RANGE[0]} to {MIB_RANGE[1]}, not {raw!r}")
        return int(raw) << 10, f"{MEMORY_ENV}={raw}"
    total = memory()[0]
    if not total:
        return 4 * GIB, "4 GiB default, physical memory unknown"
    limit = max(min(max(4 * GIB, total // 2), total - 2 * GIB), GIB)
    return limit, f"automatic for {total / GIB:.1f} GiB of physical memory"


def gib(kib):
    return f"{kib / GIB:.2f} GiB"


def over_limit(usage, limit, how, log):
    """The diagnostic for a step that crossed its limit or left the host short, or None."""
    total, available = memory()
    host = f"this host has {gib(total)}" + ("" if available is None else f", {gib(available)} available")
    fix = f"raise --memory-mib or {MEMORY_ENV} if the host can spare it, or lower --size"
    if usage > limit:
        return f"memory limit: {log} held {gib(usage)}, above the {gib(limit)} limit ({how}); {host}; {fix}"
    if available is not None and available < LOW_AVAILABLE and usage > GIB:
        return (f"host memory pressure: {gib(available)} available while {log} held {gib(usage)} "
                f"(limit {gib(limit)}, {how}); {host}; close other work on this host or lower --size")
    return None


def blender(env=None):
    """{'path', 'kind': 'native' | 'windows', 'series'} for the Blender this host would use, or None."""
    env = os.environ if env is None else env
    found = shutil.which(env.get("BLENDER", "blender"), path=env.get("PATH"))
    if found and Path(found).name.lower() == "blender":
        return dict(path=found, kind="native", series=None)  # known only by running it
    exe = WINDOWS_BLENDER / f"Blender {SERIES}" / "blender.exe"
    if wsl() and exe.is_file():
        return dict(path=str(exe), kind="windows", series=SERIES)
    return None


def other_blenders():
    """Windows Blender series present beside the wanted one, for a diagnostic."""
    try:
        return sorted(p.name.removeprefix("Blender ") for p in WINDOWS_BLENDER.iterdir()
                      if (p / "blender.exe").is_file()) if wsl() else []
    except OSError:
        return []


def facts(deep=False, folder=None):
    """What a scheduler needs to pick this host. deep adds what a report needs to name it."""
    total, available = memory()
    try:
        disk = shutil.disk_usage(folder or Path.home()).free >> 20
    except OSError:
        disk = 0
    info = dict(platform=sys.platform, machine=platform.machine(), cpus=os.cpu_count() or 1,
                memory_mib=total >> 10, disk_mib=disk, python=platform.python_version(), wsl=wsl())
    if available is not None:
        info["available_mib"] = available >> 10
    found = blender()
    if found:
        info["blender"] = dict(kind=found["kind"], series=found["series"] or "")
    elif other_blenders():
        info["blender_other"] = ",".join(other_blenders())[:64]
    if deep:
        info.update(hostname=platform.node(), kernel=platform.release())
        gpu = _out(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"]).strip()
        if gpu:
            info["gpu"] = gpu.splitlines()[0]
        if found:
            version = _out([found["path"], "--version"], 60).replace("\r", "").strip().splitlines()
            info["blender"].update(path=found["path"], version=version[0] if version else "")
    return info


def shim(folder, found):
    """A private directory whose `blender` runs the Windows Blender; put it first on PATH."""
    target = Path(folder) / "bin"
    target.mkdir(mode=0o700)
    script = target / "blender"
    script.write_text("#!/bin/sh\nexec %s %s blender-shim %s \"$@\"\n" % (
        shlex.quote(sys.executable), shlex.quote(str(Path(__file__).resolve())), shlex.quote(found["path"])))
    script.chmod(0o700)
    return target


def run_shim(exe, args):
    def windows(path):
        return _out(["wslpath", "-w", path]).strip() or path

    out = [windows(a) if a.startswith("/") else a for a in args]
    at = next((i for i, a in enumerate(out) if a in ("--python", "-P")), None)
    if at is not None:  # runs before the bridge opens any scene
        out[at:at] = ["--python-expr", "import os;open(%r,'w').write(str(os.getpid()))"
                      % windows(str(Path.cwd() / PIDFILE))]
    # Windows programs ignore HOME and TMPDIR. Keep their temporaries and config in the job too.
    env = dict(os.environ, TEMP=os.getcwd(), TMP=os.getcwd(), WSLENV="TEMP/p:TMP/p:BLENDER_USER_CONFIG/p")
    os.execve(exe, [exe, *out], env)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["blender-shim"] and len(argv) >= 2:
        run_shim(argv[1], argv[2:])
    if argv:
        sys.exit("usage: corpus_host.py")
    limit, how = memory_limit()
    print(json.dumps(dict(facts(deep=True), memory_limit_mib=limit >> 10, memory_limit=how), indent=2))


if __name__ == "__main__":
    main()
