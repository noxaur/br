#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline CLI regression for Linux dispatch to a reverse-connected Metal worker."""

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from corpus_farm import PY, World, executable, rows

# Both endpoints live in one temporary directory. A symlink stands in for
# OpenSSH forwarding a Unix socket. All job bytes use the actual bridge.
SSH = r'''#!PYTHON
import os, signal, sys
if "-R" in sys.argv:
    remote, local = sys.argv[sys.argv.index("-R") + 1].split(":")
    os.symlink(local, remote)
    signal.pause()
elif sys.argv[-1] == "prepare":
    print(os.environ["CONTROLLER"])
elif sys.argv[-1] != "cleanup":
    sys.exit("unexpected SSH command")
'''


def main():
    with tempfile.TemporaryDirectory(prefix="br-reverse-", dir="/tmp") as tmp:
        w = World(Path(tmp))
        # The fake farm excludes PATH entries containing Blender, including
        # /usr/bin on some controllers. Keep Git available for the snapshot.
        if not shutil.which("git", path=w.env["PATH"]):
            (w.tmp / "bin/git").symlink_to(shutil.which("git"))
        # Resolve urllib's native proxy backend before pretending to be
        # Darwin. Linux Python does not ship Apple's _scproxy extension.
        site = w.tmp / "site/sitecustomize.py"
        site.write_text("import urllib.request\n" + site.read_text() + """
if os.environ.get("FAKE_PLATFORM") == "darwin":
    platform.system = lambda: "Darwin"
    platform.release = lambda: "25.0.0"
""")
        executable(w.tmp / "bin/ssh", SSH)
        controller = Path(w.env["HOME"]) / ".cache/br"
        controller.mkdir(parents=True)
        worker = dict(w.env, CONTROLLER=str(controller), FAKE_PLATFORM="darwin", FAKE_HOST="mac",
                      HOME=str(w.tmp / "worker"), BLENDER=str(w.local_blender / "blender"),
                      BR_JOB_CACHE="0", TMPDIR="/tmp")
        Path(worker["HOME"]).mkdir()
        bridge = subprocess.Popen([PY, "tools/job_reverse.py", "connect", "controller"],
                                  env=worker, cwd=w.repo)
        try:
            deadline = time.monotonic() + 15
            while not (controller / "mac.sock").is_socket():
                assert bridge.poll() is None and time.monotonic() < deadline, "bridge did not connect"
                time.sleep(0.05)
            ids = ["blender/shader/blackbody", "blender/bsdf/diffuse"]
            result = w.run("run", *ids, "--farm", "--farm-only", "--device", "mac", "--farm-metal",
                           "--backend", "metal", "--farm-wait", "0", blender=False,
                           env=dict(FAKE_NODE="omarchy", FAKE_PLATFORM="linux"))
            folder, report = w.report(result)
            for key in ids:
                row = rows(report)[key, "metal"]
                assert row["status"] == "pass" and row["input_sha256"] == w.hashes[key], row
                assert row["provenance"]["route"] == "farm" and row["provenance"]["device"] == "mac", row
                case = folder / row["folder"]
                assert (case / "cycles.pfm").is_file() and (case / "metal.pfm").is_file()
        finally:
            bridge.terminate()
            bridge.wait(timeout=15)
    print("reverse Metal corpus routing and returned images passed")


if __name__ == "__main__":
    main()
