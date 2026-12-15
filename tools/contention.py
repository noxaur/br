#!/usr/bin/env python3
"""Detect external CPU/GPU load before a quiet benchmark run.

    contention('cpu') -> None when quiet, else a short reason string
    contention('gpu') -> same for the GPU

Stdlib only. Linux reads /proc and sysfs; NVIDIA uses nvidia-smi; macOS
uses ps and ioreg (Metal device utilisation). Any probe whose tool or file
is missing, slow or unparsable is skipped, so an unknown machine reads as
quiet rather than blocking admission.

Thresholds (environment overrides):
  BR_CONTENTION_CPU   busy CPU cores used by other processes (default 20% of cores, minimum 0.5)
  BR_CONTENTION_GPU   GPU utilisation percent (default 15)
  BR_CONTENTION_WINDOW sampling window in seconds (default 0.25)

    python3 tools/contention.py [cpu] [gpu]   # exit 1 if any is busy
"""
import os
import re
import subprocess
import sys
import time

TIMEOUT = 2.0


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _run(argv):
    """Return stdout of argv, or None if the tool is absent or fails."""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, errors='replace',
                              timeout=TIMEOUT, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _read(path):
    try:
        with open(path, errors='replace') as f:
            return f.read()
    except OSError:
        return None


# ---------------------------------------------------------------- CPU

def parse_proc_stat(text):
    """Aggregate (busy, total) jiffies from /proc/stat text."""
    for line in text.splitlines():
        if line.startswith('cpu '):
            v = [int(x) for x in line.split()[1:]]
            idle = v[3] + (v[4] if len(v) > 4 else 0)  # idle + iowait
            total = sum(v[:8])  # guest time is already in user/nice
            return total - idle, total
    raise ValueError('no cpu line')


def parse_pid_stat(text):
    """(name, utime+stime) from /proc/<pid>/stat text."""
    lp, rp = text.index('('), text.rindex(')')
    fields = text[rp + 2:].split()
    # fields[0] is state (field 3); utime, stime are fields 14, 15.
    return text[lp + 1:rp], int(fields[11]) + int(fields[12])


def _pid_times(proc='/proc'):
    out = {}
    try:
        names = os.listdir(proc)
    except OSError:
        return out
    for pid in names:
        if not pid.isdigit():
            continue
        text = _read(f'{proc}/{pid}/stat')
        if text:
            try:
                out[int(pid)] = parse_pid_stat(text)
            except (ValueError, IndexError):
                pass
    return out


def _cpu_linux(window, limit, ignore, proc='/proc'):
    first = _read(f'{proc}/stat')
    if first is None:
        return None
    before = _pid_times(proc)
    time.sleep(window)
    second = _read(f'{proc}/stat')
    after = _pid_times(proc)
    if second is None:
        return None
    b0, t0 = parse_proc_stat(first)
    b1, t1 = parse_proc_stat(second)
    ncpu = os.cpu_count() or 1
    if t1 <= t0:
        return None
    # Jiffies per core over the window, from the aggregate line.
    per_core = (t1 - t0) / ncpu
    mine = sum(after[p][1] - before[p][1] for p in ignore
               if p in after and p in before)
    cores = max(0.0, (b1 - b0 - mine) / per_core)
    if cores < limit:
        return None
    top = sorted(((after[p][1] - before[p][1], after[p][0], p)
                  for p in after if p in before and p not in ignore),
                 reverse=True)[:3]
    who = ', '.join(f'{n}[{p}] {d / per_core:.1f}' for d, n, p in top
                    if d > 0)
    return f'cpu busy: {cores:.1f} of {ncpu} cores in use' + (
        f' ({who})' if who else '')


def parse_ps(text, ignore=()):
    """[(percent, name, pid)] from `ps -A -o pid=,%cpu=,comm=`."""
    rows = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid, pct = int(parts[0]), float(parts[1].replace(',', '.'))
        except ValueError:
            continue
        if pid not in ignore:
            rows.append((pct, os.path.basename(parts[2].strip()), pid))
    return sorted(rows, reverse=True)


def _cpu_ps(limit, ignore):
    text = _run(['ps', '-A', '-o', 'pid=,%cpu=,comm='])
    if text is None:
        return None
    rows = parse_ps(text, ignore)
    cores = sum(r[0] for r in rows) / 100
    if cores < limit:
        return None
    who = ', '.join(f'{n}[{p}] {c / 100:.1f}' for c, n, p in rows[:3]
                    if c > 0)
    return f'cpu busy: {cores:.1f} of {os.cpu_count() or 1} cores in use' \
        + (f' ({who})' if who else '')


def _cpu(window, ignore):
    limit = _env_float('BR_CONTENTION_CPU', max(0.5, (os.cpu_count() or 1) * 0.2))
    if os.path.exists('/proc/stat'):
        try:
            return _cpu_linux(window, limit, ignore)
        except (ValueError, IndexError):
            pass
    return _cpu_ps(limit, ignore)


# ---------------------------------------------------------------- GPU

def parse_nvidia_util(text):
    """[(index, name, util%)] from nvidia-smi gpu query csv."""
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3:
            try:
                out.append((parts[0], parts[1], float(parts[2])))
            except ValueError:
                pass  # "[N/A]" or "[Not Supported]"
    return out


def parse_pmon(text, ignore=()):
    """[(sm%, name, pid)] with nonzero SM use from `nvidia-smi pmon -c 1`."""
    out = []
    for line in text.splitlines():
        parts = line.split(None, 9)
        if len(parts) < 4 or line.lstrip().startswith('#'):
            continue
        try:
            pid, sm = int(parts[1]), int(parts[3])
        except ValueError:
            continue  # "-" means no sample
        if sm > 0 and pid not in ignore:
            name = parts[9].split()[0] if len(parts) > 9 else '?'
            out.append((sm, os.path.basename(name), pid))
    return sorted(out, reverse=True)


_NV_UTIL = ['nvidia-smi', '--query-gpu=index,name,utilization.gpu',
            '--format=csv,noheader,nounits']


def _nvidia(limit, ignore):
    first = _run(_NV_UTIL)
    if first is None:
        return None
    busy = [g for g in parse_nvidia_util(first) if g[2] >= limit]
    if not busy:
        return None
    # Compositing and video decode spike briefly; require a second sample.
    # Idle CUDA contexts (desktop apps) do not count: only utilisation does.
    time.sleep(0.2)
    again = {i: u for i, _, u in parse_nvidia_util(_run(_NV_UTIL) or '')}
    busy = [(n, min(u, again.get(i, u))) for i, n, u in busy]
    busy = [(n, u) for n, u in busy if u >= limit]
    if not busy:
        return None
    reason = 'gpu busy: ' + ', '.join(f'{n} {u:.0f}%' for n, u in busy)
    who = parse_pmon(_run(['nvidia-smi', 'pmon', '-c', '1', '-s', 'u'])
                     or '', ignore)
    if who:
        reason += ' (' + ', '.join(f'{n}[{p}] sm {s}%'
                                   for s, n, p in who[:3]) + ')'
    return reason


def _amd_sysfs(limit, drm='/sys/class/drm'):
    """amdgpu (and some others) expose gpu_busy_percent in sysfs."""
    try:
        cards = sorted(c for c in os.listdir(drm) if re.fullmatch(r'card\d+', c))
    except OSError:
        return None
    for card in cards:
        text = _read(f'{drm}/{card}/device/gpu_busy_percent')
        if text and text.strip().isdigit() and int(text) >= limit:
            return f'gpu busy: {card} {int(text)}% busy'
    return None


def parse_ioreg(text):
    """Max 'Device Utilization %' across IOAccelerator entries."""
    vals = [int(v) for v in re.findall(
        r'"Device Utilization %"\s*=\s*(\d+)', text)]
    return max(vals) if vals else None


def _metal(limit):
    text = _run(['ioreg', '-r', '-d', '1', '-w', '0', '-c', 'IOAccelerator'])
    if text is None:
        return None
    first = parse_ioreg(text)
    if first is None or first < limit:
        return None
    time.sleep(0.2)
    again = parse_ioreg(_run(['ioreg', '-r', '-d', '1', '-w', '0', '-c',
                              'IOAccelerator']) or '')
    util = min(first, again if again is not None else first)
    return f'gpu busy: Metal device {util}% busy' if util >= limit else None


def _gpu(ignore):
    limit = _env_float('BR_CONTENTION_GPU', 15)
    if sys.platform == 'darwin':
        return _metal(limit)
    reasons = [r for r in (_nvidia(limit, ignore), _amd_sysfs(limit)) if r]
    return '; '.join(reasons) or None


# ---------------------------------------------------------------- API

def contention(resource: str) -> 'str | None':
    """Return why `resource` ('cpu' or 'gpu') is busy, or None if quiet."""
    ignore = {os.getpid()}
    if resource == 'cpu':
        return _cpu(_env_float('BR_CONTENTION_WINDOW', 0.25), ignore)
    if resource == 'gpu':
        return _gpu(ignore)
    raise ValueError(f"resource must be 'cpu' or 'gpu', not {resource!r}")


def main(argv):
    busy = False
    for resource in argv or ['cpu', 'gpu']:
        reason = contention(resource)
        busy |= reason is not None
        print(f'{resource}: {reason or "quiet"}')
    return int(busy)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
