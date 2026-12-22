"""Black-box property tests for br run across several workers, with --split and dropouts.

Every test drives the real ./br run CLI as a subprocess and judges it only by its exit status,
its stderr and the files it leaves. The workers are simulated SSH hosts on this machine: a fake
ssh on PATH runs the real job bootstrap and worker for each host under that host's own HOME and
compute queue, and can make a host offline, busy, slow, crash its renderer, or drop the
connection mid-job. A fake WSL host runs the command the way wsl.exe --exec would. The checkout
under test is copied into a private git repository whose Makefile installs a small
deterministic stand-in renderer, so no GPU, Rust build or network is needed.

The stand-in renders pixel (x, y), channel c, as the mean over samples i < spp of a hash of
(seed, x, y, i, c) in [0, 1), and writes a br PFM. A split render must therefore equal the merge
that tools/split_render.py documents, byte for byte, whichever workers run, fail or straggle.
"""
import array
import hashlib
import os
from pathlib import Path
import random
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ["br", "tools/__init__.py", "tools/compute_queue.py", "tools/contention.py", "tools/hrid.py",
           "tools/dispatch.py", "tools/job_cache.py", "tools/job_fingerprint.py",
           "tools/job_reverse.py", "tools/job_transport.py", "tools/job_worker.py",
           "tools/split_render.py", "tools/workers.py", "tools/preview.py"]

RENDERER = r'''#!/usr/bin/env python3
import array, hashlib, os, sys, time
scene, out, w, h, spp, depth, seed = sys.argv[1:8]
w, h, spp, seed = int(w), int(h), int(spp), int(seed)
open(scene).read()
os.makedirs(os.environ["FAKE_PIDS"], exist_ok=True)
mark = os.path.join(os.environ["FAKE_PIDS"], str(os.getpid()))
open(mark, "w").close()
with open(os.environ["FAKE_LEDGER"], "a") as f:
    f.write("%s %d %d\n" % (os.environ.get("FAKE_HOST", "local"), spp, seed))
time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
if os.environ.get("FAKE_CRASH"):
    sys.exit("renderer crashed")
rows = []
for y in range(h):
    for x in range(w):
        for c in range(3):
            total = 0.0
            for i in range(spp):
                d = hashlib.blake2b(b"%d %d %d %d %d" % (seed, x, y, i, c), digest_size=8).digest()
                total += int.from_bytes(d, "little") / 2.0 ** 64
            rows.append(total / spp)
data = array.array("f", rows)
if sys.byteorder != "little":
    data.byteswap()
with open(out, "wb") as f:
    f.write(b"PF\n%d %d\n-1.0\n" % (w, h) + data.tobytes())
os.unlink(mark)
'''

MAKEFILE = """build/br build/br-cuda:
\tmkdir -p build
\tcp fake_renderer.py $@
\tchmod 755 $@
"""

FAKE_SSH = r'''#!/usr/bin/env python3
"""ssh stand-in: run the remote command as a simulated host under T/hosts/HOST."""
import os, shlex, signal, subprocess, sys, time
argv = sys.argv[1:]
host, remote = argv[argv.index("--") + 1], argv[argv.index("--") + 2]
host = host.rpartition("@")[2]
state = os.path.join(os.environ["FAKE_ROOT"], "hosts", host)
def read(name, default=""):
    try:
        with open(os.path.join(state, name)) as f:
            return f.read().strip()
    except OSError:
        return default
if not os.path.isdir(state) or read("mode") == "offline":
    time.sleep(float(read("connect_delay", "0")))
    sys.stderr.write("ssh: connect to host %s port 22: Connection timed out\n" % host)
    sys.exit(255)
with open(os.path.join(state, "connections"), "a") as f:
    f.write("x\n")
calls = sum(1 for _ in open(os.path.join(state, "connections")))
if read("mode") == "flaky" and calls > 1:
    sys.stderr.write("ssh: connect to host %s port 22: Connection refused\n" % host)
    sys.exit(255)
if remote.startswith("wsl.exe"):
    if read("shell") != "windows":
        sys.stderr.write("'wsl.exe' is not a command here\n")
        sys.exit(127)
    words = shlex.split(remote)
    command = words[words.index("-e") + 1:]
else:
    if read("shell") == "windows":
        sys.stderr.write("'/usr/bin/python3' is not recognized as an internal or external command\n")
        sys.exit(1)
    command = ["sh", "-c", remote]
env = dict(os.environ)
for key in [k for k in env if k.startswith(("FAKE_DELAY", "FAKE_CRASH", "FAKE_GPU"))]:
    del env[key]
env.update(HOME=os.path.join(state, "home"), BR_QUEUE_DIR=os.path.join(state, "queue"),
           FAKE_HOST=host, FAKE_LEDGER=os.path.join(state, "ledger"),
           PATH=os.path.join(state, "bin") + os.pathsep + env["PATH"])
for name, key in (("delay", "FAKE_DELAY"), ("crash", "FAKE_CRASH"), ("gpu_util", "FAKE_GPU_UTIL")):
    if read(name):
        env[key] = read(name)
proc = subprocess.Popen(command, env=env, start_new_session=True)
def hang_up(signum, frame):  # like real ssh, a killed client ends the remote session
    raise SystemExit(255)
signal.signal(signal.SIGTERM, hang_up)
drop = read("drop_after")
try:
    if drop:
        try:
            sys.exit(proc.wait(float(drop)))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            sys.stderr.write("Connection to %s closed by remote host.\n" % host)
            sys.exit(255)
    sys.exit(proc.wait())
except BaseException:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    raise
'''

# The simulated controller and hosts are Linux machines (CPU and CUDA). On a macOS test machine
# every Python they start would otherwise report Darwin and offer Metal only, so a sitecustomize
# on PYTHONPATH makes each of them present as Linux. The code under test is unchanged.
AS_LINUX = r'''import platform, sys
sys.platform = "linux"
platform.system = lambda: "Linux"
'''

NVIDIA_SMI = r'''#!/bin/sh
case "$1" in
  -L) echo "GPU 0: Simulated GPU (UUID: GPU-0)";;
  --query-gpu*) echo "0, Simulated GPU, ${FAKE_GPU_UTIL:-0}";;
esac
'''


def expected(width, height, spp, seed, parts):
    """The documented merge of the documented parts, computed independently of br."""
    base, extra = divmod(spp, parts)
    plan = [(base + (k < extra), (seed + k * 2654435761) % 2 ** 31) for k in range(parts)]
    totals = []
    for y in range(height):
        for x in range(width):
            for c in range(3):
                acc = 0.0
                for count, part_seed in plan:
                    mean = 0.0
                    for i in range(count):
                        d = hashlib.blake2b(b"%d %d %d %d %d" % (part_seed, x, y, i, c),
                                            digest_size=8).digest()
                        mean += int.from_bytes(d, "little") / 2.0 ** 64
                    part = array.array("f", [mean / count])[0]  # the part frame is float32
                    acc += float(count) * part
                totals.append(acc / spp)
    data = array.array("f", totals)
    if sys.byteorder != "little":
        data.byteswap()
    return b"PF\n%d %d\n-1.0\n" % (width, height) + data.tobytes()


class Farm:
    """A private checkout of the code under test plus simulated hosts and a workers file."""

    def __init__(self, base):
        # Resolved, so the hosts' scratch paths are canonical (macOS reaches /var via /private/var).
        self.base = Path(base).resolve()
        self.repo = self.base / "repo"
        for rel in SHIPPED:
            if (ROOT / rel).exists():
                (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, self.repo / rel)
        (self.repo / "tools/__init__.py").touch()
        (self.repo / "fake_renderer.py").write_text(RENDERER)
        (self.repo / "Makefile").write_text(MAKEFILE)
        (self.repo / "scenes").mkdir()
        (self.repo / "scenes/room.br").write_text("camera 0 0 3 0 0 0 0 1 0 40\n")
        git = ["git", "-C", str(self.repo)]
        subprocess.run(git + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["-c", "user.name=t", "-c", "user.email=t@t", "-c",
                              "commit.gpgsign=false", "commit", "-qm", "farm"], check=True)
        self.bin = self.base / "bin"
        self.bin.mkdir()
        self.script(self.bin / "ssh", FAKE_SSH)
        self.script(self.bin / "cargo", "#!/bin/sh\nexit 0\n")
        # The controller itself has no GPU, so local work is CPU only and never preferred.
        self.script(self.bin / "nvidia-smi", "#!/bin/sh\nexit 1\n")
        self.shim = None
        if not sys.platform.startswith("linux"):
            self.shim = self.base / "as-linux"
            self.shim.mkdir()
            (self.shim / "sitecustomize.py").write_text(AS_LINUX)
        self.home = self.base / "home"
        self.home.mkdir(mode=0o700)
        (self.base / "queue").mkdir(mode=0o700)
        self.out = self.base / "out"
        self.out.mkdir()
        self.pids = self.base / "pids"
        self.workers = self.base / "workers"
        self.lines = []

    @staticmethod
    def script(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def host(self, name, *, gpu=True, speed=None, via=None, **state):
        folder = self.base / "hosts" / name
        (folder / "bin").mkdir(parents=True)
        (folder / "home").mkdir(mode=0o700)
        (folder / "queue").mkdir(mode=0o700)
        if gpu:
            self.script(folder / "bin/nvidia-smi", NVIDIA_SMI)
            self.script(folder / "bin/nvcc", "#!/bin/sh\nexit 0\n")
        if via:
            state.setdefault("shell", "windows")
        for key, value in state.items():
            (folder / key).write_text(str(value))
        line = f"{name} user@{name}"
        if speed is not None:
            line += f" speed={speed}"
        if via:
            line += f" via={via}"
        self.lines.append(line)
        self.workers.write_text("\n".join(self.lines) + "\n")
        self.workers.chmod(0o600)
        return name

    def set(self, name, key, value):
        (self.base / "hosts" / name / key).write_text(str(value))

    def ledger(self, name):
        try:
            return (self.base / "hosts" / name / "ledger").read_text().split("\n")[:-1]
        except FileNotFoundError:
            return []

    def env(self):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("BR_", "NVCC", "FAKE_")) and k != "TMPDIR"}
        env.update(PATH=f"{self.bin}{os.pathsep}{env.get('PATH', '')}", HOME=str(self.home),
                   BR_WORKERS=str(self.workers), BR_QUEUE_DIR=str(self.base / "queue"),
                   FAKE_ROOT=str(self.base), FAKE_PIDS=str(self.pids),
                   FAKE_LEDGER=str(self.base / "local-ledger"), BR_JOB_CACHE="0",
                   PYTHONDONTWRITEBYTECODE="1")
        if self.shim:
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(self.shim), env.get("PYTHONPATH")]))
        return env

    def command(self, *args):
        return [sys.executable, str(self.repo / "br"), "run", *map(str, args)]

    def run(self, *args, timeout=240):
        return subprocess.run(self.command(*args), cwd=self.repo, env=self.env(),
                              capture_output=True, text=True, timeout=timeout)

    def render(self, frame, width, height, spp, seed, *flags, depth=2):
        return self.run(*flags, "scenes/room.br", self.out / frame, width, height, spp, depth, seed)

    def leftovers(self):
        """Files in the output directory other than finished frames."""
        return sorted(p.name for p in self.out.iterdir() if p.name.startswith("."))

    def live_renderers(self):
        alive = []
        for mark in self.pids.glob("*") if self.pids.is_dir() else ():
            try:
                os.kill(int(mark.name), 0)
                alive.append(mark.name)
            except (ProcessLookupError, ValueError):
                pass
        return alive


class FarmTests(unittest.TestCase):
    maxDiff = None
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="br-farm-")
        self.addCleanup(tmp.cleanup)
        self.farm = Farm(tmp.name)

    def assertOk(self, proc):
        self.assertEqual(proc.returncode, 0, proc.stderr)

    # ---- the merged frame

    def test_split_frame_is_the_documented_merge_whoever_renders_it(self):
        rng = random.Random(20261216)
        f = self.farm
        hosts = [f.host(f"gpu{i}", delay=rng.choice([0, 0.2, 0.6])) for i in range(4)]
        f.host("down", mode="offline")
        f.host("crashy", crash=1)
        for case in range(5):
            width, height = rng.randint(1, 6), rng.randint(1, 5)
            spp = rng.randint(1, 24)
            parts = rng.randint(1, min(spp, 7))
            seed = rng.choice([0, 1, 2 ** 31 - 1, rng.randrange(2 ** 31)])
            for name in hosts:  # vary who is fast, so different hosts render different parts
                f.set(name, "delay", rng.choice([0, 0.1, 0.5]))
            with self.subTest(case=case, size=(width, height), spp=spp, parts=parts, seed=seed):
                proc = f.render(f"f{case}.pfm", width, height, spp, seed, "--split", parts)
                self.assertOk(proc)
                self.assertEqual(proc.stderr, "")
                self.assertEqual((f.out / f"f{case}.pfm").read_bytes(),
                                 expected(width, height, spp, seed, parts))
        self.assertEqual(f.leftovers(), [])

    def test_split_one_and_no_split_render_the_same_frame(self):
        f = self.farm
        f.host("gpu0")
        f.host("gpu1")
        rng = random.Random(7)
        for case in range(3):
            width, height, spp, seed = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 9), rng.randrange(2 ** 31)
            with self.subTest(case=case):
                self.assertOk(f.render(f"a{case}.pfm", width, height, spp, seed))
                self.assertOk(f.render(f"b{case}.pfm", width, height, spp, seed, "--split", 1))
                self.assertEqual((f.out / f"a{case}.pfm").read_bytes(),
                                 (f.out / f"b{case}.pfm").read_bytes())
                self.assertEqual((f.out / f"a{case}.pfm").read_bytes(),
                                 expected(width, height, spp, seed, 1))

    def test_workers_render_only_the_documented_parts(self):
        f = self.farm
        names = [f.host(f"gpu{i}") for i in range(3)]
        proc = f.render("s.pfm", 3, 2, 20, 11, "--split", 6)
        self.assertOk(proc)
        rendered = {(int(spp), int(seed)) for name in names
                    for _, spp, seed in (line.split() for line in f.ledger(name))}
        # Every documented part was rendered somewhere, and nothing else was.
        self.assertEqual(rendered, {(20 // 6 + (k < 20 % 6), (11 + k * 2654435761) % 2 ** 31)
                                    for k in range(6)})

    def test_more_workers_share_the_parts(self):
        f = self.farm
        names = [f.host(f"gpu{i}", delay=0.4) for i in range(4)]
        self.assertOk(f.render("p.pfm", 2, 2, 16, 3, "--split", 8))
        used = [name for name in names if f.ledger(name)]
        self.assertGreaterEqual(len(used), 3, {n: f.ledger(n) for n in names})

    # ---- failures, dropouts and stragglers

    def test_dropouts_and_crashes_still_give_the_documented_frame(self):
        rng = random.Random(99)
        for case in range(3):
            with self.subTest(case=case):
                tmp = tempfile.TemporaryDirectory(prefix="br-farm-")
                self.addCleanup(tmp.cleanup)
                f = Farm(tmp.name)
                f.host("steady", delay=0.3)
                f.host("dropper", delay=2, drop_after=rng.choice([0.8, 1.2]))
                f.host("flaky", mode="flaky")
                f.host("crashy", crash=1)
                f.host("gone", mode="offline")
                spp, parts, seed = rng.randint(6, 20), rng.randint(2, 6), rng.randrange(2 ** 31)
                proc = f.render("d.pfm", 3, 2, spp, seed, "--split", parts)
                self.assertOk(proc)
                self.assertEqual((f.out / "d.pfm").read_bytes(), expected(3, 2, spp, seed, parts))
                self.assertEqual(f.leftovers(), [])

    def test_a_straggler_does_not_hold_the_frame(self):
        f = self.farm
        f.host("fast")
        f.host("stuck", delay=60)
        start = time.monotonic()
        proc = f.render("g.pfm", 2, 2, 8, 5, "--split", 2, "--timeout", 50)
        self.assertOk(proc)
        self.assertLess(time.monotonic() - start, 40)
        self.assertEqual((f.out / "g.pfm").read_bytes(), expected(2, 2, 8, 5, 2))
        deadline = time.monotonic() + 15
        while f.live_renderers() and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertEqual(f.live_renderers(), [], "the cancelled straggler copy keeps running")

    def test_when_every_worker_fails_nothing_is_written(self):
        f = self.farm
        f.host("crash1", crash=1)
        f.host("crash2", crash=1)
        proc = f.render("x.pfm", 2, 2, 8, 1, "--split", 4, "--backend", "cuda")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("renderer crashed", proc.stderr)
        self.assertEqual(len(proc.stderr.strip().splitlines()), 1, proc.stderr)
        self.assertFalse((f.out / "x.pfm").exists())
        self.assertEqual(f.leftovers(), [])

    def test_an_existing_frame_is_never_replaced(self):
        f = self.farm
        f.host("gpu0")
        (f.out / "keep.pfm").write_bytes(b"mine")
        proc = f.render("keep.pfm", 2, 2, 4, 1, "--split", 2)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual((f.out / "keep.pfm").read_bytes(), b"mine")
        self.assertEqual(f.ledger("gpu0"), [])

    def test_ctrl_c_stops_every_worker_and_writes_nothing(self):
        f = self.farm
        for i in range(3):
            f.host(f"slow{i}", delay=60)
        proc = subprocess.Popen(f.command("--split", "3", "scenes/room.br", f.out / "c.pfm",
                                          2, 2, 6, 2, 9), cwd=f.repo, env=f.env(),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 60
        while len(f.live_renderers()) < 3 and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertEqual(len(f.live_renderers()), 3)
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 130, err)
        self.assertFalse((f.out / "c.pfm").exists())
        self.assertEqual(f.leftovers(), [])
        deadline = time.monotonic() + 15
        while f.live_renderers() and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertEqual(f.live_renderers(), [])

    # ---- choosing one worker

    def test_single_render_picks_the_fastest_free_reachable_gpu(self):
        rng = random.Random(5)
        for case in range(3):
            with self.subTest(case=case):
                tmp = tempfile.TemporaryDirectory(prefix="br-farm-")
                self.addCleanup(tmp.cleanup)
                f = Farm(tmp.name)
                speeds = rng.sample([0.5, 1, 1.5, 2, 3, 4, 6], 5)
                kinds = ["free", "free", "busy", "offline", rng.choice(["free", "busy"])]
                rng.shuffle(kinds)
                for i, (speed, kind) in enumerate(zip(speeds, kinds)):
                    f.host(f"pc{i}", speed=speed, **({"gpu_util": 95} if kind == "busy" else
                                                   {"mode": "offline"} if kind == "offline" else {}))
                proc = f.render("one.pfm", 2, 2, 3, 4, "--verbose")
                self.assertOk(proc)
                best = max((s, f"pc{i}") for i, (s, k) in enumerate(zip(speeds, kinds)) if k == "free")[1]
                self.assertIn(f"br run: chose {best} cuda\n", proc.stderr)
                self.assertEqual([n for n in (f"pc{i}" for i in range(5)) if f.ledger(n)], [best])

    def test_unreachable_choice_falls_back_to_the_next_worker(self):
        f = self.farm
        f.host("best", speed=5, mode="flaky")  # answers the probe, then drops off
        f.host("next", speed=1)
        proc = f.render("fb.pfm", 2, 2, 3, 4)
        self.assertOk(proc)
        self.assertEqual((f.out / "fb.pfm").read_bytes(), expected(2, 2, 3, 4, 1))
        self.assertEqual(len(f.ledger("next")), 1)

    def test_pinned_worker_is_never_replaced(self):
        f = self.farm
        f.host("gone", mode="offline")
        f.host("fine")
        proc = f.render("pin.pfm", 2, 2, 3, 4, "--device", "gone")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("gone", proc.stderr)
        self.assertIn("unreachable", proc.stderr)
        self.assertEqual(f.ledger("fine"), [])
        self.assertFalse((f.out / "pin.pfm").exists())
        proc = f.render("pin2.pfm", 2, 2, 6, 4, "--device", "fine", "--split", 3)
        self.assertOk(proc)
        self.assertEqual(len(f.ledger("fine")), 3)
        self.assertEqual(f.ledger("gone"), [])

    def test_all_busy_still_renders_on_one_worker(self):
        f = self.farm
        f.host("busy1", gpu_util=90)
        f.host("busy2", gpu_util=99)
        proc = f.render("b.pfm", 2, 2, 4, 8, "--split", 4, "--backend", "cuda")
        self.assertOk(proc)
        self.assertEqual((f.out / "b.pfm").read_bytes(), expected(2, 2, 4, 8, 4))
        self.assertEqual(sorted(bool(f.ledger(n)) for n in ("busy1", "busy2")), [False, True])

    def test_wsl_worker_behind_windows_ssh(self):
        f = self.farm
        f.host("winpc", via="wsl")
        f.host("winpc2", via="wsl:Ubuntu-24.04")
        proc = f.render("w.pfm", 3, 2, 8, 6, "--split", 4)
        self.assertOk(proc)
        self.assertEqual((f.out / "w.pfm").read_bytes(), expected(3, 2, 8, 6, 4))
        self.assertTrue(f.ledger("winpc") or f.ledger("winpc2"))

    # ---- configuration and usage

    def test_workers_file_must_be_private_and_well_formed(self):
        f = self.farm
        f.host("gpu0")
        f.workers.chmod(0o666)
        proc = f.render("c1.pfm", 2, 2, 3, 4)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("chmod 600", proc.stderr)
        for text in ("gpu0\n", "auto user@x\n", "Bad user@x\n", "a user@x speed=0\n",
                     "a -oProxyCommand=x\n", "a user@x via=cmd\n", "a user@x\na user@y\n",
                     "omarchy user@x\n", "a builtin\n"):
            with self.subTest(text=text):
                f.workers.write_text(text)
                f.workers.chmod(0o600)
                proc = f.render("c2.pfm", 2, 2, 3, 4)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("line", proc.stderr)
                self.assertFalse((f.out / "c2.pfm").exists())

    def test_out_of_range_operands_fail_before_any_work_with_or_without_split(self):
        f = self.farm
        f.host("gpu0")
        bad = [("width", 0), ("width", 16385), ("height", 0), ("height", 16385), ("spp", 0),
               ("spp", 1000001), ("depth", 0), ("depth", 129), ("seed", -1),
               ("seed", 2147483648), ("seed", 2147483650), ("seed", 2 ** 63), ("seed", "1.5"),
               ("width", "x")]
        good = {"width": 2, "height": 2, "spp": 4, "depth": 2, "seed": 1}
        for name, value in bad:
            for flags in ([], ["--split", "1"], ["--split", "2"]):
                with self.subTest(name=name, value=value, flags=flags):
                    ops = dict(good, **{name: value})
                    proc = f.run(*flags, "scenes/room.br", f.out / "bad.pfm", ops["width"],
                                 ops["height"], ops["spp"], ops["depth"], ops["seed"])
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn(name, proc.stderr)
                    self.assertEqual(len(proc.stderr.strip().splitlines()), 1, proc.stderr)
                    self.assertFalse((f.out / "bad.pfm").exists())
        self.assertEqual(f.ledger("gpu0"), [])
        self.assertEqual(f.leftovers(), [])

    def test_limits_themselves_are_accepted_and_split_keeps_the_seed_range(self):
        f = self.farm
        f.host("gpu0")
        f.host("gpu1")
        for case, (width, height, spp, depth, seed, parts) in enumerate((
                (1, 1, 1, 1, 0, 1), (1, 1, 1, 128, 2147483647, 1), (2, 1, 7, 128, 2147483647, 7),
                (1, 2, 5, 1, 2147483646, 5))):
            with self.subTest(case=case):
                proc = f.run("--split", parts, "scenes/room.br", f.out / f"l{case}.pfm", width,
                             height, spp, depth, seed)
                self.assertOk(proc)
                self.assertEqual((f.out / f"l{case}.pfm").read_bytes(),
                                 expected(width, height, spp, seed, parts))
        seeds = {int(line.split()[2]) for n in ("gpu0", "gpu1") for line in f.ledger(n)}
        self.assertTrue(all(0 <= seed <= 2147483647 for seed in seeds), seeds)

    def test_many_parts_finishing_out_of_order_merge_in_part_order(self):
        f = self.farm
        rng = random.Random(3)
        for i in range(4):
            f.host(f"gpu{i}", delay=rng.choice([0, 0.05, 0.3]))
        spp, parts, seed = 41, 37, 123456789
        proc = f.render("many.pfm", 3, 2, spp, seed, "--split", parts)
        self.assertOk(proc)
        self.assertEqual((f.out / "many.pfm").read_bytes(), expected(3, 2, spp, seed, parts))
        self.assertEqual(f.leftovers(), [])

    def test_a_deadline_that_passes_mid_split_writes_nothing(self):
        f = self.farm
        f.host("slow", delay=30)
        start = time.monotonic()
        proc = f.render("t.pfm", 2, 2, 4, 1, "--split", 2, "--timeout", 12)
        self.assertEqual(proc.returncode, 124, proc.stderr)
        self.assertLess(time.monotonic() - start, 25)
        self.assertFalse((f.out / "t.pfm").exists())
        self.assertEqual(f.leftovers(), [])

    def test_split_usage_errors(self):
        f = self.farm
        f.host("gpu0")
        for args in (["--split", "0"], ["--split", "5"], ["--split", "x"], ["--split", "2000"]):
            with self.subTest(args=args):
                proc = f.render("u.pfm", 2, 2, 4, 1, *args)
                self.assertEqual(proc.returncode, 2, proc.stderr)
        proc = f.run("--check", "--split", "2")
        self.assertEqual(proc.returncode, 2)
        proc = f.render("u.pfm", 2, 2, 4, 1, "--device", "nosuch")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unknown device", proc.stderr)
        self.assertEqual(f.ledger("gpu0"), [])


if __name__ == "__main__":
    unittest.main()
