"""Black-box workflow tests for python3 tools/test_workers.py, the remote half of make test.

  python3 tests/workflow/test_workflow_workers.py [-v] [-k PATTERN], or with the unit check of make test

Each case builds a throwaway repository with this checkout's tools, small public test scripts and
a fake tools/check.py, then runs the real tools/test_workers.py as a process. Remote machines are
simulated only at their public boundary: a fake ssh on PATH runs the requested remote command on
this machine as that host (its own HOME, queue and platform), and fake make, cargo, nvcc and
nvidia-smi stand in for the toolchain, so a "build" writes a stub renderer. Everything observed
is what a user sees: exit status, output, which host ran which test on which backend, what the
test scripts found in the shipped tree, and that the checkout is unchanged. Every simulated machine
declares its role through FAKE_NODE, the host name br run's own detection reads: the fake Omarchy
controller is the same interpreter reporting Linux on a host named omarchy, the developer's machine
is devbox and each worker behind the fake ssh is worker. No simulated machine inherits the real
host name or kernel release, so the suite simulates the same roles on the real Omarchy controller.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PY = sys.executable

FAKE_SSH = r'''#!PYTHON
import os, sys, subprocess
from pathlib import Path
argv = sys.argv[1:]
host, remote = argv[argv.index("--") + 1].rpartition("@")[2], argv[argv.index("--") + 2]
hosts = Path(os.environ["FAKE_HOSTS"])
box = hosts / host
with open(hosts / "ssh.log", "a") as log:
    log.write(host + "\n")
if host == "relay":
    action, name = remote.split()
    assert action == "wake"
    if (hosts / "group-wake").exists():
        import time
        (hosts / name / "requested").touch()
        for _ in range(120):
            if len(list(hosts.glob("*/requested"))) == 17:
                break
            time.sleep(.05)
        else:
            sys.exit(1)
    if (hosts / "deny").exists():
        sys.exit("private relay diagnostic")
    if (hosts / "wait-for-work").exists():
        import time
        for _ in range(200):
            if Path(os.environ["FAKE_LOG"]).exists():
                break
            time.sleep(.05)
        else:
            sys.exit(1)
    (hosts / name / "sleep").unlink()
    print("sent")
    sys.exit(0)
if (box / "sleep").exists():
    print("ssh: connect to host private.example port 22: Connection timed out", file=sys.stderr)
    sys.exit(255)
if (box / "booting").exists():
    (box / "booting").unlink()
    sys.stderr.write("ssh: Connection refused\n")
    sys.exit(255)
if not box.is_dir() or (box / "down").exists():
    sys.stderr.write("ssh: connect to host %s port 22: Connection refused\n" % host)
    sys.exit(255)
fd = os.open(box / "calls", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
n = os.fstat(fd).st_size  # one byte per earlier connection; appends never race
os.write(fd, b"x")
os.close(fd)
drop = box / "drop_after"
if drop.exists() and n >= int(drop.read_text()):
    sys.stdin.buffer.read(1)
    sys.stderr.write("Connection reset by peer\n")
    sys.exit(255)
env = {k: v for k, v in os.environ.items() if k not in ("FAKE_NODE", "BR_WORKERS", "BR_MAC_HOST", "TMPDIR")}
# A worker is never the controller, even when the controller dispatching to it is.
env.update(HOME=str(box / "home"), BR_QUEUE_DIR=str(box / "queue"), FAKE_HOST=host, FAKE_NODE=WORKER_NODE,
           FAKE_PLATFORM=(box / "platform").read_text().strip(), BR_JOB_CACHE="0")
for d in (box / "home", box / "queue"):
    d.mkdir(mode=0o700, exist_ok=True)
remote = remote.replace("/usr/bin/python3", sys.executable)
sys.exit(subprocess.call(["/bin/sh", "-c", remote], env=env))
'''

FAKE_MAKE = r'''#!PYTHON
import os, sys
if "fmt" in sys.argv:
    sys.exit(0)
target = sys.argv[-1]
os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
with open(target, "w") as f:
    f.write("#!/bin/sh\necho stub renderer\n")
os.chmod(target, 0o755)
'''

# The host names each simulated role declares. Only CONTROLLER_NODE is Omarchy to br run's detection.
CONTROLLER_NODE, DEVELOPER_NODE, WORKER_NODE = "omarchy", "devbox", "worker"
FAKE_SSH = FAKE_SSH.replace("WORKER_NODE", repr(WORKER_NODE))

# FAKE_NODE is required: a process without a declared role would read the real host, which may be Omarchy.
SITE = r'''
import os, sys
if os.environ.get("FAKE_PLATFORM"):
    sys.platform = os.environ["FAKE_PLATFORM"]
if os.environ.get("FAKE_NODE"):
    import platform
    if os.environ["FAKE_NODE"] == "CONTROLLER_NODE":
        platform.system = lambda: "Linux"
    platform.node = lambda: os.environ["FAKE_NODE"]
    platform.release = lambda: "6.0-generic"
elif os.environ.get("FAKE_HOSTS"):
    sys.exit("workflow fixture: this simulated process declares no FAKE_NODE role")
'''.replace("CONTROLLER_NODE", CONTROLLER_NODE)

# Every public test script in the throwaway repo: record who ran it and what it saw, fail on request.
FIXTURE = r'''import json, os, sys
from pathlib import Path
exe = Path(sys.argv[1])
assert os.access(exe, os.X_OK), "no renderer at %s" % exe
name = Path(__file__).stem + "".join("+" + a for a in sys.argv[2:])
root = Path.cwd()
seen = {p: (root / p).exists() for p in ("tests/marker.txt", "tests/camera_shift.py", "tests/camera_shift/case.br",
                                         "tests/liberty_prime.py", "notes.txt", "scenes/private.blend",
                                         "tests/symlinked.py", "docs/private.md", "results/private.csv",
                                         "assets/private.png", "scenes/room.br", "README.md", "tests/odd\tname.py",
                                         "build/corpus/cache/example.png", "build/corpus/runs/scene.br",
                                         "build/corpus/runs/report.json", "tests/sub/inner.py")}
marker = (root / "tests/marker.txt").read_text().strip() if seen["tests/marker.txt"] else None
backend = {"br": "cpu", "br-cuda": "cuda", "br-metal": "metal"}[exe.name]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"host": os.environ.get("FAKE_HOST", "LOCAL"), "backend": backend, "test": name,
                          "marker": marker, "seen": seen}) + "\n")
if marker and ("broken:" + name) in marker.split():
    print("AssertionError: %s found the renderer broken" % name)
    sys.exit(1)
'''

# tools/corpus.py at its public boundary, as the scene matrix runs one batch: print a new run folder, number
# the batch's scenes from 0000 and leave a report and a dashboard of its own.
RUNNER = r'''import json, os, subprocess, sys, tempfile
from pathlib import Path
key, backend = sys.argv[2], sys.argv[sys.argv.index("--backend") + 1]
proof = json.loads(subprocess.check_output([sys.executable, "tools/ingest.py", "index",
                                            "build/corpus/cache/" + key + ".blend"]))
digest = proof["files"][0]["sha256"]
os.makedirs("build/corpus/runs", exist_ok=True)
folder = Path(tempfile.mkdtemp(prefix="run-", dir="build/corpus/runs")).resolve()
print(folder)
(folder / "0000-none").mkdir()
for name in (backend + ".log", "cycles.png", backend + ".png", backend + ".error.png"):
    (folder / "0000-none" / name).write_text(name + " of " + key)
(folder / "index.html").write_text("the batch's own dashboard")
row = dict(id=key, backend=backend, category="bsdf", area="materials", folder="0000-none", input_sha256=digest,
           status="pass", replay="python3 tools/corpus.py run " + key,
           metrics=dict(combined=dict(rmse=0, limit=.02, within_limit=True)))
if "--ingest" in sys.argv:
    row["ingestion"] = dict(source_sha256=digest, package_id="sha256:" + digest, replay="exact", serialized=proof)
(folder / "report.json").write_text(json.dumps(dict(schema=1, planned=1, results=[row])))
'''

# tools/ingest.py index at its public boundary: every byte of the file accounted for.
INDEX = r'''import hashlib, json, sys
raw = open(sys.argv[2], "rb").read()
print(json.dumps(dict(files=[dict(path=sys.argv[2], sha256=hashlib.sha256(raw).hexdigest(), size=len(raw),
                                  decoded_bytes=len(raw), covered_bytes=len(raw), typed_blocks=1,
                                  opaque_blocks=0, unknown_blocks=0)])))
'''

CHECK = r'''from typing import NamedTuple
import sys
PY = sys.executable

class Check(NamedTuple):
    name: str
    cmd: list
    needs: list
    fix: str
    timeout: int = 900

CHECKS = [
    Check("inputs", [PY, "tests/inputs.py", "build/br"], [], "fix"),
    Check("properties", [PY, "tests/properties.py", "build/br"], [], "fix"),
    Check("exporter", [PY, "tests/exporter.py"], ["blender"], "fix"),
    Check("needs-blender", [PY, "tests/needs_blender.py", "build/br"], ["blender"], "fix"),
    Check("unit", [PY, "-m", "unittest", "discover", "-s", "tests"], [], "fix"),
]
'''

FIXTURES = ("inputs", "properties", "metal_dense", "cuda_dense", "slices", "split_sequence", "cuda_fp64",
            "blackbox", "needs_blender", "sun", "sun_visibility", "water_paths")
# What each fixture's script logs: dense runs metal_dense --cpu on cpu, the Sun gates their Blender-free parts.
GATES = {"sun+--frozen", "sun_visibility+--blender+none", "water_paths"}
CPU = {"inputs", "properties", "metal_dense+--cpu", "blackbox", "camera_shift"} | GATES
CUDA = {"inputs", "cuda_dense", "cuda_fp64", "split_sequence", "blackbox", "camera_shift"} | GATES
# The same suites as fixture names, as --plan prints them.
SEL_GATES = {"sun_frozen", "sun_visibility_frozen", "water_paths"}
SEL_CPU = {"inputs", "properties", "dense", "blackbox", "camera_shift"} | SEL_GATES
SEL_CUDA = {"inputs", "dense", "cuda_fp64", "split_sequence", "blackbox", "camera_shift"} | SEL_GATES
SEL_METAL = {"inputs", "slices", "dense", "split_sequence", "blackbox", "camera_shift"} | SEL_GATES


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def executable(path, text):
    path.write_text(text.replace("#!PYTHON", "#!" + PY))
    path.chmod(0o755)


class Workflow(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="br-workflow-workers-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        repo = self.repo = self.tmp / "repo"
        (repo / "tools").mkdir(parents=True)
        # No CUDA preflight, as in commits that predate it: the fake toolchain cannot pass a real one.
        for path in (ROOT / "tools").glob("*.py"):
            if path.name not in ("check.py", "cuda_preflight.py", "test_workers.py"):
                shutil.copy(path, repo / "tools" / path.name)
        (repo / "tools" / "check.py").write_text(CHECK)
        (repo / "tests").mkdir()
        for name in FIXTURES:
            (repo / "tests" / f"{name}.py").write_text(FIXTURE)
        (repo / "tests" / "blackbox.py").write_text("import blackbox_fuzz\n" + FIXTURE)
        (repo / "tests" / "blackbox_fuzz.py").write_text("CASES = 1\n")
        (repo / "tests" / "marker.txt").write_text("committed\n")
        (repo / "src").mkdir()
        for name in ("main.rs", "cuda.cu", "metal.mm", "gpu.rs"):
            (repo / "src" / name).write_text("// %s\n" % name)
        (repo / ".gitignore").write_text("/build/\n__pycache__/\n*.blend\n")
        # Tracked files outside the snapshot allowlist, as results/, assets/ and README.md are here.
        for rel in ("results/private.csv", "assets/private.png", "README.md", "scenes/room.br"):
            (repo / rel).parent.mkdir(exist_ok=True)
            (repo / rel).write_text("tracked %s\n" % rel)
        (repo / "Makefile").write_text("all:\n")
        git(repo, "init", "-q", "-b", "main")
        git(repo, "add", "-A")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
        # camera_shift.py is a public test that is not committed yet, with its data directory.
        (repo / "tests" / "camera_shift.py").write_text(FIXTURE)
        (repo / "tests" / "camera_shift").mkdir()
        (repo / "tests" / "camera_shift" / "case.br").write_text("camera 0 0 0\n")
        # test_workers.py itself is this checkout's, untracked in the throwaway repo like here.
        shutil.copy(ROOT / "tools" / "test_workers.py", repo / "tools" / "test_workers.py")

        fake = self.tmp / "bin"
        fake.mkdir()
        executable(fake / "ssh", FAKE_SSH)
        for tool in ("make",):
            executable(fake / tool, FAKE_MAKE)
        executable(fake / "cargo", "#!/bin/sh\nexit 0\n")
        executable(fake / "rustc", "#!/bin/sh\nexit 1\n")
        executable(fake / "nvcc", "#!/bin/sh\necho 'Cuda compilation tools, release 12.0'\n")
        executable(fake / "nvidia-smi", "#!/bin/sh\necho 'GPU 0: Fake (UUID: GPU-0)'\n")
        site = self.tmp / "site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(SITE)
        self.hosts = self.tmp / "hosts"
        self.hosts.mkdir()
        self.log = self.tmp / "tests.log"
        self.workers_file = self.tmp / "workers"
        self.workers_file.write_text("")
        self.workers_file.chmod(0o600)
        home = self.tmp / "home"
        home.mkdir()
        extra = [p for p in ("/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin") if os.path.isdir(p)]
        self.env = {"PATH": os.pathsep.join([str(fake), *extra, os.environ.get("PATH", "/usr/bin:/bin")]),
                    "HOME": str(home), "PYTHONPATH": str(site), "PYTHONDONTWRITEBYTECODE": "1",
                    "FAKE_HOSTS": str(self.hosts), "FAKE_LOG": str(self.log), "BR_WORKERS": str(self.workers_file),
                    "LANG": "C.UTF-8"}
        self.before = self.state()

    def tearDown(self):
        self.assertEqual(self.state(), self.before, "the run changed the checkout, its index or its refs")

    def state(self):
        repo = self.repo
        return (git(repo, "status", "--porcelain", "--untracked-files=all"), git(repo, "rev-parse", "HEAD"),
                git(repo, "for-each-ref"), git(repo, "ls-files", "-s"), git(repo, "stash", "list"))

    def host(self, name, platform="linux", **flags):
        box = self.hosts / name
        box.mkdir()
        (box / "platform").write_text(platform)
        for flag, value in flags.items():
            (box / flag).write_text(str(value))
        with self.workers_file.open("a") as f:
            f.write(f"{name} me@{name}\n")
        return box

    def run_tool(self, *args, controller=False, env=None):
        full = dict(self.env, FAKE_NODE=CONTROLLER_NODE if controller else DEVELOPER_NODE, **(env or {}))
        proc = subprocess.run([PY, str(self.repo / "tools" / "test_workers.py"), *args], cwd=self.repo,
                              env=full, capture_output=True, text=True, timeout=600)
        return proc.returncode, proc.stdout + proc.stderr

    def runs(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def ssh_hosts(self):
        log = self.hosts / "ssh.log"
        return set(log.read_text().split()) if log.exists() else set()

    def edit(self, rel, text):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self.before = self.state()

    # ------------------------------------------------------------ snapshot

    def test_uncommitted_edits_and_public_untracked_tests_reach_workers(self):
        self.host("w1")
        self.edit("tests/marker.txt", "uncommitted\n")
        self.edit("src/cuda.cu", "// edited\n")
        status, out = self.run_tool()
        self.assertEqual(status, 0, out)
        self.assertNotIn("dirty", out.lower())
        runs = self.runs()
        self.assertEqual({r["test"] for r in runs if r["backend"] == "cuda"}, CUDA, out)
        self.assertTrue(all(r["marker"] == "uncommitted" for r in runs), runs)
        self.assertTrue(all(r["seen"]["tests/camera_shift.py"] and r["seen"]["tests/camera_shift/case.br"]
                            for r in runs), runs)
        self.assertEqual({r["host"] for r in runs}, {"w1"})

    def test_private_and_unlisted_files_stay_local(self):
        self.host("w1")
        repo = self.repo
        # Tracked in HEAD but unsafe to ship later: a name with a tab, and a directory that becomes a symlink.
        (repo / "tests" / "odd\tname.py").write_text("tracked\n")
        (repo / "tests" / "sub").mkdir()
        (repo / "tests" / "sub" / "inner.py").write_text("tracked\n")
        git(repo, "add", "-A")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "odd paths")
        (repo / "tests" / "odd\tname.py").write_text("edited\n")
        outside = self.tmp / "outside"
        outside.mkdir()
        (outside / "inner.py").write_text("outside secret\n")
        shutil.rmtree(repo / "tests" / "sub")
        (repo / "tests" / "sub").symlink_to(outside)
        self.edit("src/main.rs", "// edited\n")
        self.edit("tests/liberty_prime.py", "SCENES = 'private'\n")
        for name in ("cache/example.png", "runs/scene.br", "runs/report.json"):
            self.edit("build/corpus/" + name, "synthetic local-only data")
        self.edit("notes.txt", "secret\n")
        self.edit("scenes/private.blend", "blend")
        self.edit("docs/private.md", "unlisted\n")
        self.edit("results/private.csv", "edited private\n")
        (repo / "tests" / "symlinked.py").symlink_to(outside / "inner.py")
        self.before = self.state()
        status, out = self.run_tool("--backend", "cpu", "--fixture", "inputs", "--verbose")
        self.assertEqual(status, 0, out)
        runs = self.runs()
        self.assertTrue(runs)
        for r in runs:
            for path in ("tests/liberty_prime.py", "notes.txt", "scenes/private.blend", "docs/private.md",
                         "tests/symlinked.py", "results/private.csv", "assets/private.png", "README.md",
                         "build/corpus/cache/example.png", "build/corpus/runs/scene.br",
                         "build/corpus/runs/report.json", "tests/odd\tname.py", "tests/sub/inner.py"):
                self.assertFalse(r["seen"][path], (path, r))
            self.assertTrue(r["seen"]["scenes/room.br"], r)  # public scenes the tests read still ship
        for path in ("tests/liberty_prime.py", "notes.txt", "docs/private.md", "tests/symlinked.py",
                     "results/private.csv", "tests/sub/inner.py"):
            self.assertIn(path, out)
        self.assertNotIn("scenes/private.blend", out)  # ignored files are never even considered

    def test_clean_tree_still_ships_only_the_allowlist(self):
        self.host("w1")
        git(self.repo, "add", "-A")
        git(self.repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "public tests")
        self.before = self.state()
        status, out = self.run_tool("--backend", "cpu", "--fixture", "inputs")
        self.assertEqual(status, 0, out)
        runs = self.runs()
        self.assertTrue(runs)
        for r in runs:
            self.assertFalse(r["seen"]["results/private.csv"] or r["seen"]["assets/private.png"]
                             or r["seen"]["README.md"], r)
            self.assertTrue(r["seen"]["tests/camera_shift.py"], r)

    # ------------------------------------------------------------ selection

    def test_selection_follows_changes(self):
        self.host("w1")
        git(self.repo, "add", "-A")
        git(self.repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "public tests")
        self.before = self.state()
        cpu, cuda, metal = SEL_CPU, SEL_CUDA, SEL_METAL
        cases = [
            ("src/gpu/cuda/cuda.cu", {"cuda": cuda}),
            ("src/gpu/metal/metal.mm", {"metal": metal}),
            ("src/gpu/shared/shader.inc", {"cuda": cuda, "metal": metal}),
            ("src/gpu/main.rs", {"cuda": cuda, "metal": metal}),
            ("src/film/film_bridge.py", {"cuda": cuda, "metal": metal}),
            ("src/cuda.cu", {"cuda": cuda}),
            ("src/metal.mm", {"metal": metal}),
            ("src/main.rs", {"cuda": cuda, "metal": metal}),  # cpu ran locally
            ("tools/job_worker.py", {"cuda": cuda, "metal": metal}),
            ("tests/blackbox_fuzz.py", {"cuda": {"blackbox"}, "metal": {"blackbox"}}),  # imported by blackbox.py
            ("tests/camera_shift/case.br", {"cuda": {"camera_shift"}, "metal": {"camera_shift"}}),
            ("tests/inputs.py", {"cuda": {"inputs"}, "metal": {"inputs"}}),
            ("tests/sun_visibility.py", {"cuda": {"sun_visibility_frozen"}, "metal": {"sun_visibility_frozen"}}),
            ("docs/readme.md", {}),
            ("README.md", {}),  # tracked, left out of the snapshot, and no reason to test
            ("results/private.csv", {}),
        ]
        for path, expected in cases:
            with self.subTest(path=path):
                target = self.repo / path
                old = target.read_text() if target.exists() else None
                self.edit(path, (old or "") + "# changed\n")
                status, out = self.run_tool("--plan")
                self.assertEqual(status, 0, out)
                got = {line.split()[1].rstrip(":"): set(line.split(":", 1)[1].split())
                       for line in out.splitlines() if line.startswith("selected ")}
                self.assertEqual(got, expected, out)
                if not expected:
                    self.assertIn("no remote tests selected", out)
                if old is None:
                    target.unlink()
                else:
                    target.write_text(old)
                self.before = self.state()
        # The controller always takes the whole cpu suite, since nothing ran on it.
        status, out = self.run_tool("--plan", controller=True)
        self.assertIn("selected cpu: ", out)
        self.assertEqual(set(next(l for l in out.splitlines() if l.startswith("selected cpu:")).split()[2:]), cpu)
        self.assertEqual(self.ssh_hosts(), set(), "--plan must not contact workers")

    # ------------------------------------------------------------ distribution and failures

    def test_load_spreads_over_every_suitable_worker(self):
        self.host("w1")
        self.host("w2")
        status, out = self.run_tool("--all")
        self.assertEqual(status, 0, out)
        runs = self.runs()
        cpu = [r for r in runs if r["backend"] == "cpu"]
        self.assertEqual(sorted(r["test"] for r in cpu), sorted(CPU), out)
        self.assertEqual({r["host"] for r in cpu}, {"w1", "w2"}, out)
        cuda = [r for r in runs if r["backend"] == "cuda"]
        self.assertEqual(sorted(r["test"] for r in cuda), sorted(CUDA), out)
        self.assertNotIn("LOCAL", {r["host"] for r in runs})
        self.assertIn("skip cpu needs-blender on workers: needs blender", out)

    def test_lost_worker_moves_its_test_elsewhere(self):
        self.host("w1")
        self.host("w2", drop_after=1)  # answers the probe, then drops every job
        status, out = self.run_tool("--backend", "cpu")
        self.assertEqual(status, 0, out)
        self.assertIn("WORKER LOST w2", out)
        runs = self.runs()
        self.assertEqual(sorted(r["test"] for r in runs if r["backend"] == "cpu"), sorted(CPU), out)
        self.assertEqual({r["host"] for r in runs}, {"w1"})

    def test_losing_every_worker_fails_with_tests_not_run(self):
        self.host("w1", drop_after=1)
        status, out = self.run_tool("--backend", "cpu")
        self.assertEqual(status, 1, out)
        self.assertIn("no cpu worker is left", out)
        self.assertRegex(out, r"FAIL cpu \w+: not run, every cpu worker was lost")

    def test_failing_test_is_reported_and_the_rest_still_run(self):
        self.host("w1")
        self.edit("tests/marker.txt", "broken:properties\n")  # a tracked file, edited and not committed
        status, out = self.run_tool("--backend", "cpu", "--verbose")
        self.assertEqual(status, 1, out)
        self.assertRegex(out, r"FAIL cpu properties on w1")
        self.assertIn("found the renderer broken", out)
        self.assertEqual(sorted(r["test"] for r in self.runs() if r["backend"] == "cpu"), sorted(CPU))

    def test_unreachable_backend_is_skipped_clearly_off_the_controller(self):
        self.host("w1", down=1)
        self.edit("src/cuda.cu", "// edited\n")
        status, out = self.run_tool()
        self.assertEqual(status, 0, out)
        self.assertIn("worker unreachable: w1", out)
        self.assertIn("SKIP cuda tests", out)

    def test_checkout_workers_file_is_the_default_and_explicit_settings_win(self):
        self.host("w1")
        self.host("w2")
        local = self.repo / "build" / "test-workers"
        local.parent.mkdir()
        local.write_text("w2 me@w2\n")
        local.chmod(0o600)
        self.before = self.state()
        unset = dict(self.env)
        unset.pop("BR_WORKERS")
        self.env = unset
        status, out = self.run_tool("--backend", "cpu", "--fixture", "inputs")
        self.assertEqual(status, 0, out)
        self.assertEqual({r["host"] for r in self.runs()}, {"w2"}, out)
        self.log.unlink()
        status, out = self.run_tool("--backend", "cpu", "--fixture", "inputs", "--fixture", "properties",
                                    env={"BR_WORKERS": str(self.workers_file)})
        self.assertEqual(status, 0, out)
        self.assertEqual({r["host"] for r in self.runs()}, {"w1", "w2"}, out)
        self.log.unlink()
        status, out = self.run_tool("--all", env={"BR_WORKERS": ""})  # empty turns every workers file off
        self.assertEqual(status, 0, out)
        self.assertIn("SKIP remote tests", out)
        self.assertFalse(self.log.exists())
        local.chmod(0o660)  # refused like any workers file others could change
        status, out = self.run_tool("--all")
        self.assertEqual(status, 2, out)
        self.assertIn("test-workers", out)

    # ------------------------------------------------------------ unified command

    def fleet_cli(self, *args, controller=True, fail_scenes=False, clean=False, make=False, scenes=False):
        # Use real launcher, local selectors and SSH dispatcher, with tiny public
        # fixture scripts and a scene stage which records its public contract.
        # With scenes, the real scene matrix runs instead (see scene_corpus).
        for path in ("br", "Makefile", "tools/check.py"):
            shutil.copy(ROOT / path, self.repo / path)
        if not scenes:
            self.edit("tools/scene_tests.py", """import json, os, sys
print("scenes " + json.dumps([sys.argv[1:], os.environ['BR_TEST_BACKENDS'],
      os.environ['BR_TEST_LOCAL_BACKENDS'], os.environ['BR_TEST_REMOTE_BACKENDS']]))
sys.exit(int(os.environ.get('FAIL_SCENES', '0')))
""")
        self.edit("tests/ingestion.py", "import sys\nassert sys.argv[1] == '--br'\nprint(sys.argv[2])\n")
        if clean:
            git(self.repo, "add", "-A")
            git(self.repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "public tests")
            self.before = self.state()
        # The stub Sun does not support the live-mode CLI. Emulate a
        # Blender-free host so only the declared degraded modes are exercised.
        env = dict(self.env, BLENDER="no-test-blender", FAIL_SCENES=str(int(fail_scenes)))
        env["FAKE_NODE"] = CONTROLLER_NODE if controller else DEVELOPER_NODE
        if not controller:
            # Make one local Metal host independently of the actual test platform.
            (self.tmp / "site/sitecustomize.py").write_text(SITE + """
if not os.environ.get("FAKE_HOST"):
    import platform
    platform.system = lambda: 'Darwin'
    platform.machine = lambda: 'arm64'
""")
        env["BR_QUEUE_DIR"] = str(self.tmp / "private-queue")
        if make:
            command = [shutil.which("make"), "-s", "-C", str(self.repo), "test", f"PYTHON={PY}", *args]
        else:
            command = [PY, str(self.repo / "br"), "test", *args]
        proc = subprocess.run(command, cwd=self.tmp, env=env, text=True, capture_output=True, timeout=240)
        return proc.returncode, proc.stdout + proc.stderr

    def cpu_stubs(self):
        # Include extra names in the real check.py CPU suite. Each is public
        # and the same stub records the backend chosen by the CLI.
        for name in ("scene_parity", "sky_parity", "portal_paths", "glass_parity", "glass_paths", "glass_points",
                     "hit_clamp", "clamp_paths", "clamp_selection", "diffuse_panel", "cpu_boundaries"):
            self.edit("tests/%s.py" % name, FIXTURE)

    def test_fleet_wakes_selected_worker_while_online_worker_runs(self):
        self.host("east")
        self.host("west", sleep=1)
        self.host("excluded", sleep=1)
        self.workers_file.write_text("east me@east wake=relay/cpu,cuda\n"
                                     "west me@west wake=relay/cpu,cuda\n"
                                     "excluded me@excluded wake=relay/cpu,cuda\n")
        (self.hosts / "wait-for-work").touch()
        self.cpu_stubs()
        status, out = self.fleet_cli("--backend", "cpu", "--device", "east", "--device", "west", clean=True)
        self.assertEqual(status, 0, out)
        self.assertEqual(self.ssh_hosts(), {"east", "west", "relay"})
        self.assertIn("worker ready: west", out)
        self.assertNotIn("private.example", out)
        runs = self.runs()
        self.assertEqual({r["host"] for r in runs}, {"east", "west"})
        self.assertEqual(len(runs), len({r["test"] for r in runs}))

    def test_wake_filters_and_denied_relay(self):
        self.host("west", sleep=1)
        self.host("refused", down=1)
        self.workers_file.write_text("west me@west wake=relay/cuda\nrefused me@refused wake=relay/cpu,cuda\n")
        status, out = self.run_tool("--plan", "--backend", "cuda", controller=True)
        self.assertEqual((status, self.ssh_hosts()), (0, set()), out)
        status, out = self.run_tool("--backend", "cpu", controller=True)
        self.assertEqual(status, 1, out)
        self.assertNotIn("relay", self.ssh_hosts())
        (self.hosts / "deny").touch()
        status, out = self.run_tool("--backend", "cuda", controller=True)
        self.assertEqual(status, 1, out)
        self.assertIn("wake west: relay unavailable", out)
        self.assertNotIn("private relay diagnostic", out)

    def test_wake_large_group_shares_one_boot_window(self):
        names = [f"node{i}" for i in range(17)]
        for name in names:
            self.host(name, sleep=1)
        (self.hosts / "group-wake").touch()
        self.workers_file.write_text("".join(f"{name} me@{name} wake=relay/cuda\n" for name in names))
        status, out = self.run_tool("--backend", "cuda", controller=True)
        self.assertEqual(status, 0, out)
        self.assertNotIn("relay unavailable", out)
        self.assertEqual(sorted(r["test"] for r in self.runs()), sorted(CUDA))

    def test_wake_selected_alias_and_retry_refusal_during_boot(self):
        self.host("east", sleep=1, booting=1)
        self.workers_file.write_text("other me@east\neast me@east wake=relay/cuda\n")
        status, out = self.run_tool("--device", "east", "--backend", "cuda", controller=True)
        self.assertEqual(status, 0, out)
        self.assertIn("worker ready: east", out)
        self.assertEqual(sorted(r["test"] for r in self.runs()), sorted(CUDA))

    def test_wake_in_flight_fixture_can_be_requeued(self):
        self.host("east", drop_after=1)
        self.host("west", sleep=1)
        self.workers_file.write_text("east me@east\nwest me@west wake=relay/cuda\n")
        status, out = self.run_tool()
        self.assertEqual(status, 0, out)
        self.assertIn("WORKER LOST east", out)
        self.assertEqual({r["host"] for r in self.runs()}, {"west"})

    def test_wake_only_worker_joins_without_initial_slot(self):
        self.host("west", sleep=1)
        self.workers_file.write_text("west me@west wake=relay/cuda\n")
        status, out = self.run_tool("--backend", "cuda", controller=True)
        self.assertEqual(status, 0, out)
        self.assertIn("worker ready: west", out)
        self.assertEqual({r["host"] for r in self.runs()}, {"west"})

    def test_agent_detached_run_progress_failure_replay_and_watch(self):
        self.host("lab")
        self.edit("tests/marker.txt", "broken:cuda_dense")
        self.edit("tests/cuda_dense.py", """import os, time
from pathlib import Path
gate = Path(os.environ["FAKE_HOSTS"]) / "release"
deadline = time.monotonic() + 30
while not gate.exists() and time.monotonic() < deadline:
    time.sleep(.05)
""" + FIXTURE)
        code, run = self.fleet_cli("start", "--fixture", "dense", "--backend", "cuda")
        self.assertEqual(code, 0, run)
        run = run.strip()
        self.assertRegex(run, r"^run-[a-z]+-[a-z]+(?:-[0-9]+)?$")
        try:
            deadline = time.monotonic() + 20
            while True:
                code, out = self.fleet_cli("status", run, "--fixture", "dense", "--json")
                self.assertEqual(code, 0, out)
                view = json.loads(out)
                self.assertEqual(view["state"], "running", view)
                if view["counts"].get("worker cuda", {}).get("running"):
                    break
                self.assertLess(time.monotonic(), deadline, out)
                time.sleep(.05)
            self.assertEqual(view["results"][0]["device"], "lab")
            code, out = self.fleet_cli("runs", "--json")
            self.assertEqual(json.loads(out)[0]["run"], run)
            # A long progress interval must not delay the terminal result.
            cmd = [PY, str(ROOT / "br"), "test", "watch", view["folder"], "--interval", "120", "--json"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as watch:
                try:
                    self.assertTrue(select.select([watch.stdout], [], [], 20)[0])
                    self.assertEqual(json.loads(watch.stdout.readline())["state"], "running")
                    (self.hosts / "release").touch()
                    tail, _ = watch.communicate(timeout=30)
                    self.assertEqual(watch.returncode, 1, tail)
                    self.assertEqual(json.loads(tail.splitlines()[-1])["state"], "fail")
                finally:
                    if watch.poll() is None:
                        watch.kill()
        finally:
            (self.hosts / "release").touch()
        code, out = self.fleet_cli("watch", run, "--interval", ".05", "--json")
        self.assertEqual(code, 1, out)
        self.assertEqual(json.loads(out.splitlines()[-1])["state"], "fail")
        code, out = self.fleet_cli("failures", "--backend", "cuda", "--json")
        self.assertEqual(code, 0, out)
        failure, = json.loads(out)["results"]
        self.assertIn("found the renderer broken", failure["detail"])
        self.assertIn("--fixture dense", failure["replay"])
        self.assertEqual([r["test"] for r in self.runs()], ["cuda_dense"])

    def test_agent_compact_selectors(self):
        self.host("lab")
        self.host("other")
        ids = self.scene_corpus()
        code, out = self.fleet_cli("--plan", "-b", "cuda", "--scene", "diffuse", "glass_furnace",
                                   "-s", ",".join(ids), scenes=True)
        self.assertEqual(code, 0, out)
        self.assertIn("Public scenes: 2 inputs", out)
        self.assertFalse(self.ssh_hosts())
        for flags in (("-s", "diffuse,,glass_furnace"), ("-s", "diffuse", "-f", "dense"), ("-f",)):
            code, out = self.fleet_cli("--plan", *flags, scenes=True)
            self.assertEqual(code, 2, out)
            self.assertNotIn("Traceback", out)
        code, out = self.fleet_cli("-b", "cuda", "-f", "dense", "camera_shift", "--fixture", "dense",
                                   "-d", "lab,other")
        self.assertEqual(code, 0, out)
        self.assertCountEqual([r["test"] for r in self.runs()], ["cuda_dense", "camera_shift"])
        self.assertEqual({r["host"] for r in self.runs()}, {"lab", "other"})
        code, out = self.fleet_cli("status", "-b", "cuda", "-f", "dense,camera_shift", "-o", "pass", "fail",
                                   "-d", "lab", "other", "-j")
        self.assertEqual(code, 0, out)
        view = json.loads(out)
        self.assertEqual(view["counts"], {"worker cuda": {"pass": 2}})
        for suffix in ([], ["-j"], ["-b", "cuda", "-j"]):
            code, out = self.fleet_cli("status", "--fixture", "dense", "run-missing", *suffix)
            self.assertEqual(code, 2, out)
            self.assertIn("run-missing", out)
        code, out = self.fleet_cli("watch", view["run"], "-f", "dense", "unknown", "-j")
        self.assertEqual(code, 0, out)
        self.assertEqual([r["name"] for r in json.loads(out)["results"]], ["dense"])

    def test_agent_detached_setup_diagnostic_and_eligible_workers(self):
        self.host("custom-mac", platform="darwin")
        code, out = self.fleet_cli("workers", "-d", "custom-mac", "-j")
        self.assertEqual(code, 1, out)
        self.assertEqual(json.loads(out)[0]["backends"], [])
        code, run = self.fleet_cli("start", "-b", "cuda", "-f", "unknown")
        self.assertEqual(code, 0, run)
        code, out = self.fleet_cli("watch", run.strip(), "--interval", ".05")
        self.assertEqual(code, 1, out)
        code, out = self.fleet_cli("failures", run.strip(), "-j")
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertIn("unknown worker fixture", report["diagnostic"])
        self.assertTrue(Path(report["runner_log"]).is_file())

    def test_legacy_run_selector(self):
        old = self.repo / "build/test-runs/run-q83p_zh1"
        old.mkdir(parents=True)
        (old / "summary.json").write_text(json.dumps({"state": "pass", "requested": "cpu"}))
        code, out = self.fleet_cli("status", "-s", "diffuse", old.name, "-j")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["run"], old.name)

    def test_agent_workers_and_selection(self):
        self.host("lab")
        self.host("off", down=1)
        code, out = self.fleet_cli("workers", "--device", "lab", "--json")
        self.assertEqual(code, 0, out)
        device, = json.loads(out)
        self.assertEqual(device["device"], "lab")
        self.assertEqual(device["queue"], {"cpu": 0, "gpu": 0})
        self.assertEqual(self.ssh_hosts(), {"lab"})
        code, out = self.fleet_cli("--fixture", "unknown", "--backend", "cuda")
        self.assertEqual(code, 2, out)
        self.assertFalse(self.runs())
        code, out = self.fleet_cli("--fixture", "dense", "--backend", "cuda", "--device", "lab")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.runs()), 1)
        code, out = self.fleet_cli("status", "-j", "-d", "lab", "run-lab")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["results"][0]["device"], "lab")
        code, out = self.fleet_cli("watch", "--backend", "metal", "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["results"], [])
        code, out = self.fleet_cli("status", "run-unknown")
        self.assertEqual(code, 2, out)
        self.assertNotIn("Traceback", out)

    def test_agent_farm_scenes_only(self):
        ids = self.scene_corpus()
        for missing in [("-b", "cuda"), ("-s", "diffuse"), ("-b", "cuda", "-f", "dense")]:
            code, out = self.fleet_cli("--farm-scenes-only", *missing, scenes=True)
            self.assertEqual(code, 2, out)
        for backend in ("cpu", "cuda", "metal"):
            code, out = self.fleet_cli("--farm-scenes-only", "-b", backend, "-s", "diffuse",
                                       "-d", "lab", scenes=True, controller=False)
            self.assertEqual(code, 0, out)
            folder = next(p for p in (self.repo / "build/test-runs").iterdir()
                          if json.loads((p / "summary.json").read_text())["requested"] == backend)
            log = (folder / "batches.log").read_text()
            self.assertIn("--farm ", log)
            self.assertIn("--farm-only", log)
            self.assertEqual("--farm-metal" in log, backend == "metal")
            self.assertIn("--device lab", log)
            self.assertIn(ids[0], log)
            self.assertNotIn(ids[1], log)
            self.assertFalse((folder / "workers.json").exists())
        self.assertFalse(self.ssh_hosts())
        self.assertFalse(self.runs())

    def test_agent_missing_farm_route_blocks_even_with_one_pass(self):
        self.scene_corpus()
        self.edit("tools/corpus.py", RUNNER + """
if key.endswith("glass_furnace"):
    row.pop("metrics")
    row.update(status="skipped", stage="route", detail="no eligible worker")
    (folder / "report.json").write_text(json.dumps(dict(schema=1, planned=1, results=[row])))
""")
        code, out = self.fleet_cli("--farm-scenes-only", "-b", "cpu", "-s", "diffuse", "glass_furnace", scenes=True)
        self.assertEqual(code, 1, out)
        self.assertIn("no eligible worker", out)

    def test_agent_scene_subset_and_report_queries(self):
        self.host("lab")
        ids = self.scene_corpus()
        runner = RUNNER.replace("print(folder)", "print(folder, flush=True)").replace(
            'row = dict(id=key,', 'row = dict(id=key, farm_replay="python3 tools/corpus.py run " + key + " --farm --device lab",')
        self.edit("tools/corpus.py", runner + """
import time
gate = Path(os.environ["FAKE_HOSTS"]) / "release"
deadline = time.monotonic() + 30
while not gate.exists() and time.monotonic() < deadline:
    time.sleep(.05)
""")
        code, run = self.fleet_cli("start", "--backend", "cuda", "--scene", "diffuse", scenes=True)
        self.assertEqual(code, 0, run)
        try:
            deadline = time.monotonic() + 60
            while True:
                code, out = self.fleet_cli("status", run.strip(), "--scene", "diffuse", "--json", scenes=True)
                self.assertEqual(code, 0, out)
                view = json.loads(out)
                if view["results"] and view["results"][0].get("provisional"):
                    self.assertEqual(view["completed"], 0)
                    # Query the live run from a different checkout.
                    other = subprocess.run([PY, str(ROOT / "br"), "test", "status", view["folder"],
                                            "-s", "diffuse", "-j"], capture_output=True, text=True, timeout=10)
                    self.assertEqual(other.returncode, 0, other.stderr)
                    self.assertTrue(json.loads(other.stdout)["results"][0]["provisional"])
                    break
                self.assertEqual(view["state"], "running", out)
                self.assertLess(time.monotonic(), deadline, out)
                time.sleep(.2)
        finally:
            (self.hosts / "release").touch()
        code, out = self.fleet_cli("watch", run.strip(), "--interval", ".05", scenes=True)
        self.assertEqual(code, 0, out)
        code, out = self.fleet_cli("status", "--scene", "diffuse", "--required", "--json", scenes=True)
        self.assertEqual(code, 0, out)
        view = json.loads(out)
        self.assertEqual(view["completed"], 1)
        self.assertEqual(view["planned"], 1)
        scene, = view["results"]
        self.assertEqual(scene["name"], ids[0])
        self.assertIn(ids[0], scene["replay"])
        self.assertIn("--farm --device lab", scene["farm_replay"])
        self.assertEqual(view["counts"], {"scene cuda": {"pass": 1}})
        code, out = self.fleet_cli("status", "-s", "diffuse", scenes=True)
        self.assertEqual(code, 0, out)
        self.assertIn("--farm --device lab", out)

    def test_fleet_default_includes_clean_checkout_and_each_worker(self):
        self.host("east")
        self.host("west")
        self.host("off", down=1)
        self.cpu_stubs()
        status, out = self.fleet_cli(clean=True)
        self.assertEqual(status, 0, out)
        self.assertIn("worker unreachable: off", out)
        self.assertIn('scenes [[], "cpu,cuda", "", "cpu,cuda"]', out)
        for backend in ("cpu", "cuda"):
            runs = [r for r in self.runs() if r["backend"] == backend]
            self.assertEqual({r["host"] for r in runs}, {"east", "west"}, out)
            self.assertEqual(len(runs), len({r["test"] for r in runs}), out)

    @unittest.skipUnless(shutil.which("make"), "make is not installed")
    def test_fleet_make_default_exercises_local_and_remote_backends(self):
        self.host("lab")
        self.cpu_stubs()
        for name in ("scene_tests", "corpus", "corpus_bias", "corpus_catalog", "corpus_farm", "corpus_reverse"):
            self.edit("tests/%s.py" % name, "pass\n")
        for folder in ("tests", "tests/regression/tests", "tests/silhouette/tests"):
            self.edit(folder + "/test_stub.py", "import unittest\nclass Stub(unittest.TestCase):\n    def test_ok(self): pass\n")
        status, out = self.fleet_cli(controller=False, make=True, clean=True)
        self.assertEqual(status, 0, out)
        self.assertIn('scenes [[], "cpu,cuda,metal", "cpu,metal", "cpu,cuda"]', out)
        folder, = (self.repo / "build/test-runs").glob("run-*")
        report = json.loads((folder / "workers.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        self.assertEqual(summary["scenes"], "pass")
        self.assertEqual(summary["worker_counts"], report["counts"])
        self.assertEqual(report["counts"]["cuda"], {"pass": len(CUDA)})
        self.assertEqual(report["workers"]["cpu"], ["lab"])
        self.assertEqual(summary["local"]["metal"]["blackbox-metal"], "pass")
        self.assertEqual({(r["host"], r["backend"]) for r in self.runs()},
                         {("LOCAL", "metal"), ("LOCAL", "cpu"), ("lab", "cpu"), ("lab", "cuda")}, out)
        self.assertFalse((self.repo / "build/br-cuda").exists())

    def scene_corpus(self):
        """Two pinned public scenes, already cached, and a corpus runner and indexer that answer at their
        public boundaries. The first scene is one of the original set, so the two run in separate batches."""
        ids = ["blender/bsdf/diffuse", "blender/bsdf/glass_furnace"]
        blobs = {}
        for key in ids:
            raw = ("public scene %s\n" % key).encode()
            path = self.repo / "build/corpus/cache" / (key + ".blend")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            blobs[key.split("/", 1)[1] + ".blend"] = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
        scenes = {key: dict(category="bsdf", path=key.split("/", 1)[1] + ".blend", kind="blend", reference=None)
                  for key in ids}
        self.edit("corpus/sources.json", json.dumps(dict(version=1, families=dict(blender=dict(
            repository="blender/blender", revision="0" * 40, prefix="tests/files/render/", terms="test",
            metadata="test", scenes=scenes, blobs=blobs)))))
        self.edit("corpus/expanded.txt", ids[0] + "\n")
        self.edit("corpus/required.txt", ids[0] + "\n")
        self.edit("corpus/broad.txt", "\n".join(ids) + "\n")
        self.edit("tools/corpus.py", RUNNER)
        self.edit("tools/ingest.py", INDEX)
        return ids

    def test_fleet_run_is_one_folder_with_its_summary_scene_report_dashboard_and_scene_files(self):
        self.host("lab")
        ids = self.scene_corpus()
        runs = self.repo / "build/test-runs"
        status, out = self.fleet_cli("--backend", "cuda", scenes=True)
        self.assertEqual(status, 0, out)
        folder, = runs.iterdir()
        self.assertIn("PASS cuda", out)
        self.assertIn(os.path.relpath(folder, self.tmp), out)
        names = [key.replace("/", "+") + ".cuda" for key in ids]
        self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(
            ["summary.json", "workers.json", "workers.log", "report.json", "index.html", "batches.log", *names]), out)
        for filename in ("summary.json", "workers.json", "report.json"):
            self.assertEqual(json.loads((folder / filename).read_text())["run"], folder.name)
        self.assertEqual(json.loads((folder / "summary.json").read_text())["scenes"], "pass")
        self.assertEqual(json.loads((folder / "workers.json").read_text())["counts"]["cuda"], {"pass": len(CUDA)})
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual([(r["id"], r["backend"], r["status"], r["folder"]) for r in report["results"]],
                         [(key, "cuda", "pass", name) for key, name in zip(ids, names)])
        self.assertEqual(report["problems"], [])
        # Each scene ran in a batch of its own that called its folder 0000-none. Here each has its own name.
        for key, name in zip(ids, names):
            self.assertEqual(sorted(p.name for p in (folder / name).iterdir()),
                             ["cuda.error.png", "cuda.log", "cuda.png", "cycles.png"])
            self.assertEqual((folder / name / "cuda.log").read_text(), "cuda.log of " + key)
        # The one dashboard links the report and every image, and each link leads to a file of this run.
        targets = set(re.findall(r'(?:href|src)="([^"]+)"', (folder / "index.html").read_text()))
        self.assertEqual(targets, {"report.json"} | {"%s/%s.png" % (name, image) for name in names
                                                     for image in ("cycles", "cuda", "cuda.error")})
        self.assertEqual([t for t in targets if not (folder / t).is_file()], [])
        # No batch left a folder, a report or a dashboard beside the run.
        self.assertEqual(list((self.repo / "build/corpus/runs").iterdir()), [])
        # A second run takes a folder of its own, names its files, and leaves the first as it was.
        first = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
        status, out = self.fleet_cli("--backend", "cuda", "--verbose", scenes=True)
        self.assertEqual(status, 0, out)
        second, = set(runs.iterdir()) - {folder}
        for line in ("Test reports: %s" % second, "Scene dashboard: %s" % (second / "index.html"),
                     "Scene report: %s" % (second / "report.json")):
            self.assertIn(line, out)
        self.assertEqual({str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()},
                         first)
        self.assertEqual(sorted(p.name for p in second.iterdir()), sorted(
            ["summary.json", "workers.json", "report.json", "index.html", "batches.log", *names]), out)
        self.assertEqual(list((self.repo / "build/corpus/runs").iterdir()), [])

    def test_fleet_filter_no_implicit_cpu_on_controller_and_failure_aggregation(self):
        self.host("lab")
        self.edit("tests/marker.txt", "broken:cuda_dense")
        status, out = self.fleet_cli("--backend", "cuda", fail_scenes=True)
        self.assertEqual(status, 1, out)
        self.assertIn("FAIL cuda dense", out)
        self.assertIn("found the renderer broken", out)
        self.assertIn("replay ./br run --device lab --backend cuda --commit", out)
        self.assertIn("--fixture dense", out)
        log = Path(out.split("Worker failures: ")[1].splitlines()[0])
        self.assertIn("AssertionError: cuda_dense", log.read_text())
        self.assertNotIn("ok   cuda ", out)
        self.assertIn("FAIL br test: worker fixtures, public scenes", out)
        path, = (self.repo / "build/test-runs").glob("run-*/summary.json")
        summary = json.loads(path.read_text())
        self.assertEqual(summary["worker_counts"]["cuda"]["fail"], 1)
        self.assertEqual(summary["scenes"], "fail")
        self.assertEqual(summary["requested"], "cuda")
        self.assertIn('scenes [["--backend", "cuda"], "cuda", "", "cuda"]', out)
        self.assertEqual({r["backend"] for r in self.runs()}, {"cuda"}, out)
        self.assertEqual({r["test"] for r in self.runs()}, CUDA, out)

    def test_fleet_local_gpu_only_and_no_other_build(self):
        self.host("lab")
        status, out = self.fleet_cli("--backend", "metal", controller=False)
        self.assertEqual(status, 0, out)
        self.assertIn('scenes [["--backend", "metal"], "metal", "metal", ""]', out)
        self.assertRegex(out, r"Local metal  \d+ passed, 0 failed, \d+ skipped")
        self.assertIn("Workers: 9 skipped", out)
        self.assertNotIn("\x1b", out)
        self.assertNotIn("ok   blackbox-metal", out)
        self.assertNotIn("br queue:", out)
        self.assertNotIn("working tree snapshot", out)
        self.assertIn("PASS metal", out)
        self.assertLessEqual(len(out.splitlines()), 3, out)
        local, = (self.repo / "build/test-runs").glob("run-*/metal/blackbox-metal.log")
        self.assertIn("tests/blackbox.py", local.read_text())
        self.assertNotIn("selected cpu:", out)
        self.assertFalse((self.repo / "build/br").exists())
        self.assertFalse((self.repo / "build/br-cuda").exists())
        self.assertEqual({(r["host"], r["backend"]) for r in self.runs()}, {("LOCAL", "metal")})

    def test_fleet_verbose_build_status(self):
        self.host("lab")
        status, out = self.fleet_cli("--backend", "metal", "--verbose", controller=False)
        self.assertEqual(status, 0, out)
        self.assertIn("ok   build-metal", out)
        self.assertIn("ok   blackbox-metal", out)

    def test_fleet_unavailable_backend_does_not_turn_into_cpu(self):
        self.host("lab")
        status, out = self.fleet_cli("--backend", "metal")
        self.assertEqual(status, 1, out)
        self.assertIn("no usable metal backend", out)
        self.assertFalse(self.runs())

    def test_fleet_plan_runs_no_jobs_and_restricts_every_stage(self):
        self.host("lab")
        status, out = self.fleet_cli("--plan", "--backend", "cpu", controller=False)
        self.assertEqual(status, 0, out)
        self.assertIn("selected cpu:", out)
        self.assertIn("tests/ingestion.py --br build/br", out)
        self.assertIn("tests/blackbox.py build/br", out)
        self.assertIn("tests/camera_shift.py build/br", out)
        self.assertNotIn("build/br-metal", out)
        self.assertNotIn("build/br-cuda", out)
        self.assertIn('scenes [["--backend", "cpu", "--plan"], "cpu", "cpu", "cpu"]', out)
        self.assertFalse(self.ssh_hosts())
        self.assertFalse(self.runs())

    # ------------------------------------------------------------ controller

    def test_declared_role_not_the_real_host_decides_controller_behavior(self):
        # Negative control: one fixture, one command line, opposite outcomes by declared role alone.
        self.edit("src/cuda.cu", "// edited\n")
        status, out = self.run_tool()
        self.assertEqual(status, 0, out)
        self.assertIn("SKIP remote tests", out)
        self.assertNotIn("Omarchy is the controller", out)
        status, out = self.run_tool(controller=True)
        self.assertEqual(status, 1, out)
        self.assertIn("Omarchy is the controller", out)
        self.assertIn("workers file", out)
        self.assertEqual(self.runs(), [])
        # The public role report of make test: only the declared controller is the dispatch-only controller.
        for name, node, expect in (("developer", DEVELOPER_NODE, "local"), ("controller", CONTROLLER_NODE, "controller"),
                                   ("worker", WORKER_NODE, "local")):
            probe = subprocess.run([PY, str(ROOT / "tools" / "check.py"), "--role"], cwd=self.tmp,
                                   env=dict(self.env, FAKE_NODE=node), capture_output=True, text=True, timeout=60)
            self.assertEqual((probe.returncode, probe.stdout.strip()), (0, expect), (name, probe.stderr))

    def test_controller_with_only_unreachable_workers_fails(self):
        self.host("w1", down=1)
        status, out = self.run_tool(controller=True)
        self.assertEqual(status, 1, out)
        self.assertIn("FAIL cpu tests", out)

    def test_controller_runs_the_cpu_suite_remotely_and_never_on_omarchy(self):
        self.host("w1")
        self.host("omarchybox")
        status, out = self.run_tool(controller=True, env={"BR_OMARCHY_HOST": "me@omarchybox"})
        self.assertEqual(status, 0, out)
        runs = self.runs()
        self.assertEqual(sorted(r["test"] for r in runs if r["backend"] == "cpu"), sorted(CPU), out)
        self.assertEqual({r["host"] for r in runs}, {"w1"})
        self.assertNotIn("omarchybox", self.ssh_hosts())

    @unittest.skipIf(sys.platform == "darwin", "this Mac is the metal device itself; BR_MAC_HOST is unused here")
    def test_metal_changes_go_to_the_mac(self):
        self.host("macbox", platform="darwin")
        self.edit("src/metal.mm", "// edited\n")
        status, out = self.run_tool(env={"BR_MAC_HOST": "me@macbox"})
        self.assertEqual(status, 0, out)
        self.assertEqual({(r["host"], r["backend"]) for r in self.runs()}, {("macbox", "metal")})


if __name__ == "__main__":
    unittest.main()
