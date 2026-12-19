# SPDX-License-Identifier: MIT
"""The black-box slow-first-call rule of tests/blackbox.py for the other renderer gates.

A GPU driver compiles a kernel the first time a renderer uses it, which can take longer than an ordinary
call (a Metal cache miss costs 20 to 80 s). The first call to each renderer may take up to the cold limit; a
call that succeeds but takes longer than the ordinary limit is run again and must then finish within it, so a
renderer that stays slow still fails. A call that never exits is a timeout either way. BR_COLD_TIMEOUT sets
the cold limit in seconds; 0 allows no exception.

    from cold_call import run
    proc = run([exe, scene, frame, ...], timeout=120, capture_output=True, text=True)
"""
import os
from pathlib import Path
import re
import subprocess
import time

COLD = float(os.environ.get("BR_COLD_TIMEOUT", "300"))
_warm = set()


def stage(stderr):
    """The last device stage a renderer printed (cuda stage= or metal stage=), for a timeout message."""
    if isinstance(stderr, str):
        stderr = stderr.encode("utf-8", "replace")
    stages = re.findall(rb"(?:cuda|metal) stage=([a-z-]+)", stderr or b"")
    return stages[-1].decode() if stages else "no device stage reported"


def run(cmd, timeout, cold=None, retry=None, **kwargs):
    """subprocess.run(cmd, timeout=...) under the slow-first-call rule. retry() runs before a repeat, for
    example to remove the frame the slow call wrote. Raises subprocess.TimeoutExpired as subprocess.run does,
    with the device stage in its output."""
    cold = COLD if cold is None else cold
    key = str(Path(str(cmd[0])).resolve()) if cmd else ""
    first = key not in _warm and cold > timeout
    limit = cold if first else timeout
    start = time.monotonic()
    proc = subprocess.run(cmd, timeout=limit, **kwargs)
    _warm.add(key)
    elapsed = time.monotonic() - start
    if first and elapsed > timeout and proc.returncode >= 0 and proc.returncode != 101:
        if retry:
            retry()
        proc = subprocess.run(cmd, timeout=timeout, **kwargs)
    return proc
