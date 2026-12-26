# SPDX-License-Identifier: MIT
"""Public CLI contracts of tools/corpus.py run --farm: routing, privacy, fallback, fidelity and run folders.

  python3 tests/corpus_farm.py [--keep]

Everything is synthetic and offline. A throwaway repository holds this checkout's tools, a catalog whose
pins name small synthetic "scenes", and private files that must never leave. Remote machines exist only at
their public boundary, as in tests/workflow: a fake ssh on PATH runs the requested remote command on this
machine as that host (own HOME, queue, PATH and platform) and keeps a copy of every byte it was sent. A fake
make writes a stub renderer and a fake blender plays the Cycles bridge, both driven by the scene's own text,
so each scene's outcome is known in advance. The test reads only what a user can: exit status, messages,
report.json, the returned images, and the bytes that crossed the fake network.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SECRET = "PRIVATE-SENTINEL-7f3a9c"

FAKE_SSH = r'''#!PYTHON
import os, subprocess, sys, threading, time
from pathlib import Path
argv = sys.argv[1:]
host, remote = argv[argv.index("--") + 1].rpartition("@")[2], argv[argv.index("--") + 2]
box = Path(os.environ["FAKE_HOSTS"]) / host
if not box.is_dir() or (box / "down").exists():
    sys.stderr.write("ssh: connect to host %s port 22: Connection refused\n" % host)
    sys.exit(255)
fd = os.open(box / "calls", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
n = os.fstat(fd).st_size
os.write(fd, b"x")
os.close(fd)
drop = box / "drop_after"
if drop.exists() and n >= int(drop.read_text()):
    sys.stdin.buffer.read(1)
    (box / "dropped").touch()
    sys.stderr.write("Connection reset by peer\n")
    sys.exit(255)
# A fast survivor must not drain the queue before the simulated loss.
# Let its probe through, then hold its first job until the other link drops.
barrier = box / "wait_for_drop"
if n == 1 and barrier.exists():
    marker = box.parent / barrier.read_text() / "dropped"
    deadline = time.monotonic() + 30
    while not marker.exists():
        if time.monotonic() >= deadline:
            sys.exit("expected worker disconnect never happened")
        time.sleep(0.05)
env = {k: v for k, v in os.environ.items() if k not in ("FAKE_NODE", "BR_WORKERS", "BR_MAC_HOST", "TMPDIR")}
env.update(HOME=str(box / "home"), BR_QUEUE_DIR=str(box / "queue"), FAKE_HOST=host, BR_JOB_CACHE="0",
           FAKE_PLATFORM=(box / "platform").read_text().strip(),
           PATH=str(box / "bin") + os.pathsep + os.environ["FAKE_PATH"],
           BLENDER=str(box / "bin" / "blender"))  # this host's own Blender, or none at all
for d in (box / "home", box / "queue"):
    d.mkdir(mode=0o700, exist_ok=True)
proc = subprocess.Popen(["/bin/sh", "-c", remote.replace("/usr/bin/python3", sys.executable)], env=env,
                        stdin=subprocess.PIPE)
def pump():
    with open(box / ("received-%d.bin" % n), "wb") as copy:
        while True:
            chunk = sys.stdin.buffer.read1(1 << 16)
            if not chunk:
                break
            copy.write(chunk)
            copy.flush()
            try:
                proc.stdin.write(chunk)
                proc.stdin.flush()
            except OSError:
                break
    try:
        proc.stdin.close()
    except OSError:
        pass
threading.Thread(target=pump, daemon=True).start()
sys.exit(proc.wait())
'''

# make build/br or build/br-cuda: a renderer that draws the constant its scene.br asks for.
FAKE_MAKE = r'''#!PYTHON
import os, sys
target = sys.argv[-1]
os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
with open(target, "w") as f:
    f.write(RENDERER)
os.chmod(target, 0o755)
'''

RENDERER = r'''#!PYTHON
import struct, sys
args = [a for a in sys.argv[1:] if a != "--transparent"]
if args[:1] == ["--pass"]:
    args = args[2:]
scene, out, width, height = args[0], args[1], int(args[2]), int(args[3])
value = 0.0
for line in open(scene):
    if line.startswith("render "):
        value = float(line.split()[1])
with open(out, "wb") as f:
    f.write(b"PF\n%d %d\n-1.0\n" % (width, height) + struct.pack("<f", value) * (3 * width * height))
'''

# The Cycles bridge of one host. The scene's text decides the reference, the export and its warnings.
FAKE_BLENDER = r'''#!PYTHON
import json, struct, sys, time
from pathlib import Path
VERSION, REPORTED = "@VERSION@", "@REPORTED@"
if "--version" in sys.argv:
    print("Blender " + VERSION)
    sys.exit(0)
rest = sys.argv[sys.argv.index("--") + 1:]
source, out = Path(rest[0]), Path(rest[1])
opt = {rest[i]: rest[i + 1] for i in range(2, len(rest) - 1) if rest[i].startswith("--")}
size = int(opt.get("--size", 64))
text = dict(line.split(" ", 1) for line in source.read_text().splitlines() if " " in line)
if "hog" in text:
    block = bytearray(int(text["hog"]) << 20)
    for i in range(0, len(block), 4096):
        block[i] = 1
    time.sleep(30)
out.mkdir(parents=True, exist_ok=True)
meta = dict(schema=1, blender=REPORTED, build="02f0899d78e3", status=text.get("status", "ok"), detail=text.get(
    "detail", ""), stage="cycles", mutations=[], dependencies=[], features=[], transparent=False, width=size,
    height=size, seed=int(opt.get("--seed", 0)), spp=int(opt.get("--spp", 1)))
if meta["status"] == "ok":
    (out / "scene.br").write_text("render %s\n" % text.get("render", "0.5"))
    issues = [dict(status="warning", feature="material", detail=text["warning"])] if "warning" in text else []
    (out / "compatibility.json").write_text(json.dumps(dict(issues=issues)))
    with open(out / "cycles.pfm", "wb") as f:
        f.write(b"PF\n%d %d\n-1.0\n" % (size, size) + struct.pack("<f", float(text.get("reference", "0.5")))
                * (3 * size * size))
(out / "metadata.json").write_text(json.dumps(meta))
'''

SITE = r'''
import os, sys
if os.environ.get("FAKE_PLATFORM"):
    sys.platform = os.environ["FAKE_PLATFORM"]
import platform
# The real kernel and host names of the machine running this test never decide its role: an Omarchy
# controller (release *-omarchy) would refuse to render. Only FAKE_NODE=omarchy makes a controller.
platform.release = lambda: "6.0-generic"
platform.node = lambda: "farm-test"
if os.environ.get("FAKE_HOST"):
    platform.node = lambda: os.environ["FAKE_HOST"]
if os.environ.get("FAKE_NODE"):
    platform.system = lambda: "Linux"
    platform.node = lambda: os.environ["FAKE_NODE"]
    platform.release = lambda: "6.0-generic"
'''

# id -> (scene text, expected outcome of a matched render). The threshold is RMSE <= 0.02 + 0.20 * RMS.
SCENES = {
    "blender/shader/blackbody": ("reference 0.5\nrender 0.5\n", "pass"),
    "blender/bsdf/diffuse": ("reference 0.5\nrender 0.61\n", "pass"),      # 0.11 <= 0.12, just inside
    "blender/texture/checker": ("reference 0.5\nrender 0.63\n", "fail"),    # 0.13 > 0.12, just outside
    "blender/light/area_light": ("reference 0.5\nrender 0.5\nwarning material uses a Color Ramp\n", "omission"),
    "blender/camera/camera_ortho": ("status unsupported\ndetail no active camera\n", "unsupported"),
    "blender/mesh/autosmooth_simple": ("reference 1.0\nrender 0.9\n", "pass"),
}


def blend(text):
    """The smallest file tools/ingest.py indexes as a .blend, carrying a scene's text for the fake Blender."""
    dna = (b"SDNANAME" + struct.pack("<I", 1) + b"val\0" + b"TYPE" + struct.pack("<I", 2) + b"int\0Obj\0"
           + b"TLEN" + struct.pack("<2H", 4, 4) + b"STRC" + struct.pack("<I4H", 1, 1, 1, 0, 0))

    def record(tag, data=b""):
        return struct.pack("<4sIIII", tag, len(data), 0, 0, 1) + data

    return b"BLENDER_v279" + record(b"DATA", b"\n" + text.encode()) + record(b"DNA1", dna) + record(b"ENDB")


def executable(path, text, **fill):
    text = text.replace("#!PYTHON", "#!" + PY)
    for key, value in fill.items():
        text = text.replace("@%s@" % key, value)
    path.write_text(text)
    path.chmod(0o755)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


class World:
    def __init__(self, tmp):
        self.tmp = tmp
        repo = self.repo = tmp / "repo"
        (repo / "tools/blender").mkdir(parents=True)
        for path in (ROOT / "tools").glob("*.py"):
            if path.name != "cuda_preflight.py":  # the fake toolchain cannot pass a real preflight
                shutil.copy(path, repo / "tools" / path.name)
        for path in (ROOT / "tools/blender").glob("*.py"):
            shutil.copy(path, repo / "tools/blender" / path.name)
        (repo / "corpus").mkdir()
        (repo / "src").mkdir()
        (repo / "src/main.rs").write_text("// renderer\n")
        (repo / "Makefile").write_text("all:\n")
        (repo / ".gitignore").write_text("/build/\n__pycache__/\n")
        # Private files: tracked or not, none may reach a worker.
        for rel in ("assets/zz-private.png", "results/zz-private.csv", "scenes/zz-private.blend", ".env",
                    "zz-notes.txt", "docs/zz-private.md"):
            (repo / rel).parent.mkdir(exist_ok=True)
            (repo / rel).write_text("%s %s\n" % (SECRET, rel))
        data = json.loads((ROOT / "corpus/sources.json").read_text())
        blobs = data["families"]["blender"]["blobs"]
        cache = repo / "build/corpus"
        self.hashes = {}
        for key, (text, _) in SCENES.items():
            name = key.split("/", 1)[1] + ".blend"
            body, pointer = cache / "cache/blender" / name, cache / "pointers/blender" / name
            body.parent.mkdir(parents=True, exist_ok=True)
            pointer.parent.mkdir(parents=True, exist_ok=True)
            body.write_text(text)
            pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n" % (
                hashlib.sha256(text.encode()).hexdigest(), len(text)))
            blobs[name] = hashlib.sha1(b"blob %d\0" % pointer.stat().st_size + pointer.read_bytes()).hexdigest()
            self.hashes[key] = hashlib.sha256(text.encode()).hexdigest()
            # Sidecar candidates of the real catalog are not cached here, so none is sent.
        (repo / "corpus/sources.json").write_text(json.dumps(data))
        (repo / "corpus/pilot.txt").write_text("\n".join(SCENES) + "\n")
        # The scene matrix reads the real lists, where every scene here is one of the original 104.
        for name in ("expanded.txt", "broad.txt"):
            shutil.copy(ROOT / "corpus" / name, repo / "corpus" / name)
        (repo / "corpus/required.txt").write_text("\n".join(list(SCENES)[:2]) + "\n")
        # An unpinned file beside the pinned ones in the cache, and one inside a run folder.
        (cache / "cache/blender/shader/zz-private.blend").write_text(SECRET + " cache\n")
        (cache / "runs").mkdir()
        (cache / "runs/zz-private-report.json").write_text(SECRET + " run\n")
        git(repo, "init", "-q", "-b", "main")
        # As in this checkout, the corpus runner and catalog are not committed yet.
        git(repo, "add", "-A", "--", ".", ":!tools/corpus*.py", ":!tools/blender", ":!corpus", ":!zz-notes.txt")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
        fake = tmp / "bin"
        fake.mkdir()
        executable(fake / "ssh", FAKE_SSH)
        executable(fake / "make", FAKE_MAKE.replace("RENDERER", repr(RENDERER.replace("#!PYTHON", "#!" + PY))))
        executable(fake / "cargo", "#!/bin/sh\nexit 0\n")
        executable(fake / "rustc", "#!/bin/sh\nexit 1\n")
        executable(fake / "nvcc", "#!/bin/sh\necho 'Cuda compilation tools, release 12.0'\n")
        executable(fake / "nvidia-smi", "#!/bin/sh\necho 'GPU 0: Fake (UUID: GPU-0)'\n")
        self.local_blender = tmp / "local-blender"
        self.local_blender.mkdir()
        executable(self.local_blender / "blender", FAKE_BLENDER, VERSION="5.3.0", REPORTED="5.3.0")
        for exe in ("br", "br-cuda", "br-metal"):  # this machine's own stub renderers
            executable(repo / "build" / exe, RENDERER)
        (tmp / "site").mkdir()
        (tmp / "site/sitecustomize.py").write_text(SITE)
        self.hosts = tmp / "hosts"
        self.hosts.mkdir()
        self.workers = tmp / "workers"
        self.workers.write_text("")
        self.workers.chmod(0o600)
        (tmp / "home").mkdir()
        (tmp / "queue").mkdir(mode=0o700)
        # No real Blender: each machine here has only the one this test gives it. A PATH folder that holds a
        # `blender` (such as /usr/bin) is replaced by links to its other executables, so git and the shell
        # tools stay reachable.
        system = []
        for d in os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep):
            if d and (Path(d) / "blender").exists():
                tools = tmp / ("system-%d" % len(system))
                tools.mkdir()
                for entry in os.scandir(d):
                    if entry.name.lower() != "blender" and not (tools / entry.name).exists():
                        try:
                            if entry.is_file() and os.access(entry.path, os.X_OK):
                                (tools / entry.name).symlink_to(entry.path)
                        except OSError:
                            pass
                d = str(tools)
            if d:
                system.append(d)
        path = os.pathsep.join([str(fake), *system])
        self.env = {"PATH": path, "FAKE_PATH": path,
                    "HOME": str(tmp / "home"), "PYTHONPATH": str(tmp / "site"), "PYTHONDONTWRITEBYTECODE": "1",
                    "FAKE_HOSTS": str(self.hosts), "BR_WORKERS": str(self.workers), "LANG": "C.UTF-8",
                    "BR_QUEUE_DIR": str(tmp / "queue")}

    def host(self, name, blender="5.3.0", reported=None, **files):
        """A fake Linux/CUDA worker. blender=None installs none; reported is what its metadata claims."""
        box = self.hosts / name
        shutil.rmtree(box, ignore_errors=True)
        (box / "bin").mkdir(parents=True)
        (box / "platform").write_text("linux")
        if blender:
            executable(box / "bin/blender", FAKE_BLENDER, VERSION=blender, REPORTED=reported or blender)
        for key, value in files.items():
            (box / key).write_text(str(value))
        names = sorted(p.name for p in self.hosts.iterdir())
        self.workers.write_text("".join("%s %s\n" % (n, n) for n in names))

    def reset(self):
        shutil.rmtree(self.hosts)
        self.hosts.mkdir()
        self.workers.write_text("")
        shutil.rmtree(self.repo / "build/corpus/runs")
        (self.repo / "build/corpus/runs").mkdir()

    def run(self, *args, code=0, blender=True, env=None, timeout=240):
        full = dict(self.env, **(env or {}))
        if blender:
            full["PATH"] = str(self.local_blender) + os.pathsep + full["PATH"]
        result = subprocess.run([PY, str(self.repo / "tools/corpus.py"), *map(str, args)], capture_output=True,
                                text=True, timeout=timeout, env=full, cwd=self.tmp)
        assert result.returncode == code and "Traceback" not in result.stderr, (args, result)
        return result

    def matrix(self, *ids, code=0, wait=True, **backends):
        """The scene matrix as br test starts it. BR_TEST_* names what is built here and what workers offer."""
        env = dict(self.env, PATH=str(self.local_blender) + os.pathsep + self.env["PATH"], BR_TEST_STRICT="0",
                   **backends)
        proc = subprocess.Popen([PY, str(self.repo / "tools/scene_tests.py"), "--verbose", "--offline", *ids],
                                cwd=self.tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if not wait:
            return proc
        out, err = proc.communicate(timeout=240)
        assert proc.returncode == code and "Traceback" not in err, (ids, proc.returncode, out, err)
        return out

    def report(self, result):
        folder = Path(result.stdout.splitlines()[0])
        return folder, json.loads((folder / "report.json").read_text())

    def received(self):
        """Every byte any fake host was sent, per host."""
        return {box.name: b"".join(p.read_bytes() for p in sorted(box.glob("received-*.bin")))
                for box in self.hosts.iterdir()}


    def headers(self):
        """The job header of every connection any fake host accepted."""
        return [json.loads(path.read_bytes().split(b"\n", 1)[0])
                for box in self.hosts.iterdir() for path in sorted(box.glob("received-*.bin"))]

    def only_probed(self):
        return all(h["mode"] == "probe" and not h.get("sha") and all(n.startswith("tools/") for n, _ in h["files"])
                   for h in self.headers())


def rows(report, backend=None):
    return {(r["id"], r["backend"]): r for r in report["results"] if backend in (None, r["backend"])}


def check_fidelity_and_routing(w):
    ids = list(SCENES)
    local_run = w.run("run", *ids, "--backend", "cpu", code=1)
    local_folder, local = w.report(local_run)
    for key, (_, outcome) in SCENES.items():
        assert rows(local)[key, "cpu"]["status"] == outcome, (key, rows(local)[key, "cpu"])
    w.host("w1")
    w.host("w2")
    plan = json.loads(w.run("run", *ids, "--farm", "--plan").stdout)
    assert set(plan["workers"]) == {"w1", "w2"} and plan["backends"] == dict(farm=["cpu", "cuda"], local=[])
    for scene in plan["scenes"]:
        assert scene["route"] == "farm", scene
        assert {f["sha256"] for f in scene["files"]} >= {w.hashes[scene["id"]]}
        assert all(f["path"].startswith(("cache/blender/", "pointers/blender/")) for f in scene["files"])
    assert w.headers() and w.only_probed(), "a plan sent more than probes"
    assert not list((w.repo / "build/corpus/runs").glob("run-*/.farm")), "a plan left a run"

    farm_run = w.run("run", *ids, "--farm", "--farm-batch", "1", "--backend", "cpu", "--backend", "cuda",
                     "--backend", "metal", code=1)
    folder, farm = w.report(farm_run)
    got = rows(farm)
    assert len(farm["results"]) == farm["planned"] == 3 * len(ids) and len(got) == 3 * len(ids)
    devices = set()
    for key, (_, outcome) in SCENES.items():
        cpu, cuda, metal = (got[key, b] for b in ("cpu", "cuda", "metal"))
        for row in (cpu, cuda, metal):
            assert row["status"] == outcome, (key, row["backend"], row["status"], row.get("detail"))
            assert row["input_sha256"] == w.hashes[key] and row["replay"].startswith("python3 tools/corpus.py run")
            assert "--farm" not in row["replay"], "the replay must reproduce the row on one machine"
        prov = cpu["provenance"]
        assert prov["route"] == "farm" and prov["device"] == cuda["provenance"]["device"]
        assert prov["snapshot"] == farm["farm"]["snapshot"] and prov["stages"]["cache"] == prov["device"]
        assert metal["provenance"]["route"] == "farm+local"
        devices.add(prov["device"])
        if outcome != "unsupported":
            # Thresholds and scores are the single-machine ones, to the last digit.
            assert cpu["metrics"] == rows(local)[key, "cpu"]["metrics"] == cuda["metrics"] == metal["metrics"]
            assert prov["stages"]["blender"] == prov["stages"]["render"] == prov["device"]
            assert metal["provenance"]["stages"]["blender"] == prov["device"]
            assert metal["provenance"]["stages"]["render"] not in ("w1", "w2")
            assert cpu["scene_sha256"] == metal["scene_sha256"] == cuda["scene_sha256"]
            case = folder / cpu["folder"]
            for name in ("cycles.pfm", "cpu.pfm", "cuda.pfm", "metal.pfm", "scene.br", "blender.log"):
                assert (case / name).is_file(), (key, name)
            assert prov["blender"] == dict(version="5.3.0", build="02f0899d78e3", matches_pin=True)
        assert cpu.get("omissions", []) == rows(local)[key, "cpu"].get("omissions", [])
    assert devices == {"w1", "w2"}, "one worker took every scene: %s" % devices
    for device in devices:  # each worker names itself, its Blender and the limits it applied
        facts = farm["farm"]["hosts"][device]
        assert facts["hostname"] == device and facts["blender"]["version"] == "Blender 5.3.0", facts
        assert facts["limits"]["memory_mib"] >= 1024 and "automatic for" in facts["limits"]["memory"], facts
    assert farm["criterion"] == local["criterion"] and farm["reference"] == local["reference"]
    # No duplicate dispatch: every scene is in exactly one finished job.
    sent = [key for job in farm["farm"]["jobs"] for key in job["ids"]]
    assert sorted(sent) == sorted(ids) and all(j["outcome"] == "done" for j in farm["farm"]["jobs"])
    assert not (folder / ".farm").exists() and "PFM" not in (folder / "index.html").read_text()[:20]
    # The two runs agree; a different pair of runs is told apart.
    agree = json.loads(w.run("agree", local_folder, folder, "--pair", "cpu:cpu", "--pair", "cpu:cuda",
                             "--pair", "cpu:metal").stdout)
    assert all(p["same"] == len(ids) and not p["differ"] for p in agree["pairs"]), agree
    refs = agree["references"]
    assert refs["compared"] == refs["identical"] == len(ids) - 1 and refs["worst_rmse"] == 0, refs
    assert not agree["settings_differ"] and not refs["outside_limit"]
    diagnostic = w.run("run", ids[0], "--farm", "--farm-only", "--backend", "cpu", "--backend", "metal",
                       "--reference-seed", "0", "--reference-spp", "2048", code=0)
    diag_folder, diag = w.report(diagnostic)
    assert "diagnostic" in diag["reference"] and len(diag["results"]) == 2
    assert "--farm-only" in rows(diag)[ids[0], "cpu"]["farm_replay"]
    for row in diag["results"]:
        assert row["metadata"]["seed"] == 0 and row["metadata"]["spp"] == 2048
        assert "--reference-seed 0 --reference-spp 2048" in row["replay"]
        assert "--spp 32 --seed 237" in row["replay"] and row["status"] == "pass"
    diff = json.loads(w.run("agree", folder, diag_folder, "--pair", "cpu:cpu", code=1).stdout)
    assert diff["settings_differ"] == {"reference_seed": [237, 0], "reference_spp": [32, 2048]}
    w.run("run", ids[0], "--reference-seed", "-1", code=2)
    w.run("run", ids[0], "--reference-spp", "65537", code=2)
    # A deterministic renderer and reference have zero scatter and a known, nonzero bias.
    replicas = []
    for seed in (617, 1931):
        replica, _ = w.report(w.run("run", "blender/bsdf/diffuse", "--backend", "cpu",
                                    "--seed", seed, "--reference-seed", seed + 1))
        replicas.append(replica)
    cmd = [PY, str(ROOT / "tools/corpus_replicates.py")]
    stat = subprocess.run([*cmd, *replicas], check=True, capture_output=True, text=True)
    measured, = json.loads(stat.stdout)["results"]
    assert measured["candidate_variance"] == measured["reference_variance"] == 0
    assert abs(measured["signed_bias_squared"] - .11**2) < 1e-7
    invalid = subprocess.run([*cmd, replicas[0], replicas[0]], capture_output=True, text=True)
    assert invalid.returncode == 2 and "distinct" in invalid.stderr
    (replicas[0] / "0000-none/scene.br").write_text("changed")
    invalid = subprocess.run([*cmd, *replicas], capture_output=True, text=True)
    assert invalid.returncode == 2 and "changed export" in invalid.stderr
    other = w.run("run", *ids[:2], "--backend", "cpu", "--seed", "5", code=0)
    w.run("agree", local_folder, w.report(other)[0], code=1)
    w.run("agree", local_folder, w.tmp / "missing", code=2)
    return farm


def check_privacy(w, farm):
    sent = w.received()
    assert sent and all(sent.values())
    for name, data in sent.items():
        assert SECRET.encode() not in data and b"zz-private" not in data and b"zz-notes" not in data, name
    everything = b"".join(sent.values())
    for key, (text, _) in SCENES.items():
        assert text.encode() in everything, "pinned public scene %s never reached a worker" % key
    # The files a job carries are the worker tools and that job's proven inputs, nothing else.
    for header in w.headers():
        extra = [n for n, _ in header["files"] if not n.startswith("tools/")]
        assert all(re.fullmatch(r"corpus-inputs/(cache|pointers)/blender/[a-z_]+/[a-z_]+\.blend", n)
                   for n in extra), extra
        if header["mode"] == "probe":
            assert not extra and not header.get("sha")
        else:
            spec = json.loads(header["args"][2])
            assert header["args"][0] == "--corpus" and set(spec["ids"]) <= set(SCENES)
            assert len(extra) == 2 * len(spec["ids"])
            assert set(header) == {"args", "artifact", "artifact_index", "mode", "sha", "backend", "timeout",
                                   "worker", "files"}, sorted(header)
    assert set(farm["farm"]["sent"]) == set(SCENES)
    w.reset()
    w.host("w1")
    repo = w.repo
    cache = repo / "build/corpus/cache/blender"
    # A cached input that no longer matches its pin, a symlinked one and an uncached one all stay here.
    (cache / "shader/blackbody.blend").write_text(SECRET + " tampered\n")
    (cache / "bsdf/diffuse.blend").unlink()
    (cache / "bsdf/diffuse.blend").symlink_to(repo / "zz-notes.txt")
    (cache / "texture/checker.blend").unlink()
    try:
        plan = json.loads(w.run("run", "--pilot", "--farm", "--plan").stdout)
        routes = {s["id"]: s for s in plan["scenes"]}
        for key, why in (("blender/shader/blackbody", "do not match the pinned"), ("blender/bsdf/diffuse", ""),
                         ("blender/texture/checker", "offline cache miss")):
            assert routes[key]["route"] == "local" and why in routes[key]["reason"], routes[key]
        result = w.run("run", "--pilot", "--farm", "--backend", "cpu", code=1)
        _, report = w.report(result)
        got = rows(report)
        for key in ("blender/shader/blackbody", "blender/bsdf/diffuse", "blender/texture/checker"):
            row = got[key, "cpu"]
            assert row["status"] in ("error", "skipped") and row["provenance"]["route"] == "local-fallback", row
            assert "metrics" not in row
        assert got["blender/mesh/autosmooth_simple", "cpu"]["provenance"]["route"] == "farm"
        assert SECRET.encode() not in b"".join(w.received().values())
        named = {n for h in w.headers() for n, _ in h["files"]}
        assert not any(key in n for n in named for key in ("blackbody", "diffuse", "checker")), named
    finally:
        for key in ("blender/shader/blackbody", "blender/bsdf/diffuse", "blender/texture/checker"):
            path = cache / (key.split("/", 1)[1] + ".blend")
            path.unlink(missing_ok=True)
            path.write_text(SCENES[key][0])
    # Paths and unknown names are refused before anything is probed or sent.
    w.reset()
    w.host("w1")
    for bad in ("../zz-notes.txt", str(repo / "zz-notes.txt"), "blender/shader/zz-private"):
        assert "select --pilot or known scene IDs" in w.run("run", bad, "--farm", code=2).stderr
    assert "not a remote worker" in w.run("run", "--pilot", "--farm", "--device", "nosuch", code=2).stderr
    assert "one machine" in w.run("run", "--pilot", "--farm", "--mutation", "shift", "--reduce", code=2).stderr
    assert "nothing leaves this machine" in w.run("run", "--pilot", "--plan", code=2).stderr
    assert "add --backend cpu" in w.run("run", "--pilot", "--farm", "--backend", "metal", code=2).stderr
    assert w.only_probed(), "a refused command reached a worker with more than a probe"


def check_fallback(w):
    ids = list(SCENES)[:4]
    # No usable worker: one is down, one has no Blender. Everything runs here and says why.
    w.reset()
    w.host("down1", down="")
    w.host("bare", blender=None)
    result = w.run("run", *ids, "--farm", "--farm-wait", "0", "--backend", "cpu", code=1)
    folder, report = w.report(result)
    assert "no worker can take corpus jobs" in result.stderr and "running on this machine" in result.stderr
    assert "unreachable" in report["farm"]["excluded"]["down1"] and "no Blender 5.3" in report["farm"]["excluded"]["bare"]
    for key in ids:
        row = rows(report)[key, "cpu"]
        assert row["status"] == SCENES[key][1] and row["provenance"]["route"] == "local-fallback", row
        assert "no worker can take corpus jobs" in row["provenance"]["reason"]
    assert w.only_probed()
    # --farm-only never renders here: the rows are skipped with the reason and nothing is rendered.
    result = w.run("run", *ids, "--farm", "--farm-only", "--farm-wait", "0", "--backend", "cpu", code=1)
    folder, report = w.report(result)
    assert all(r["status"] == "skipped" and "--farm-only" in r["detail"] and "metrics" not in r
               for r in report["results"]) and len(report["results"]) == len(ids)
    assert not list(folder.glob("*/cpu.pfm")) and not list(folder.glob("*/cycles.pfm"))

    # A farm that is silent at first is asked again: the worker that then answers takes the scenes.
    w.reset()
    w.host("late", down="")
    proc = subprocess.Popen([PY, str(w.repo / "tools/corpus.py"), "run", ids[0], "--farm", "--farm-only",
                             "--farm-wait", "60", "--backend", "cpu"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=w.tmp,
                            env=dict(w.env, PATH=str(w.local_blender) + os.pathsep + w.env["PATH"]))
    line = proc.stderr.readline()
    assert "no worker answers yet (late)" in line and "--farm-wait" in line, line
    (w.hosts / "late/down").unlink()
    out, err = proc.communicate(timeout=120)
    assert proc.returncode == 0 and "Traceback" not in err, (out, err)
    row = json.loads((Path(out.splitlines()[0]) / "report.json").read_text())["results"][0]
    assert row["status"] == "pass" and row["provenance"]["device"] == "late", row

    # A worker that drops mid-job is retired; its scenes finish on the other one, once each.
    w.reset()
    w.host("flaky", drop_after=2)  # the probe and one job connect, then the line drops
    w.host("steady", wait_for_drop="flaky")
    result = w.run("run", *ids, "--farm", "--farm-batch", "1", "--backend", "cpu", "--backend", "cuda", code=1)
    _, report = w.report(result)
    got = rows(report)
    assert len(report["results"]) == 2 * len(ids) == len(got)
    assert all(got[key, b]["status"] == SCENES[key][1] for key in ids for b in ("cpu", "cuda"))
    outcomes = [(j["device"], j["outcome"]) for j in report["farm"]["jobs"]]
    assert ("flaky", "lost") in outcomes and report["farm"]["losses"] == {"flaky": 1}, outcomes
    finished = [key for j in report["farm"]["jobs"] if j["outcome"] == "done" for key in j["ids"]]
    assert sorted(finished) == sorted(ids), "a scene finished twice or never: %s" % finished
    assert "WORKER" not in result.stderr and "flaky" in result.stderr

    # A worker whose Blender is the wrong version is found out by its first job and retired.
    w.reset()
    w.host("old", blender="5.2.1")
    result = w.run("run", *ids, "--farm", "--backend", "cpu", code=1)
    _, report = w.report(result)
    assert "'Blender 5.2.1'" in report["farm"]["excluded"]["old"], report["farm"]["excluded"]
    assert [j["outcome"] for j in report["farm"]["jobs"]] == ["incapable"]
    for row in report["results"]:
        assert row["status"] == SCENES[row["id"]][1] and row["provenance"]["route"] == "local-fallback"
        assert "5.2.1" in row["provenance"]["reason"], row["provenance"]
    w.host("good")
    result = w.run("run", *ids, "--farm", "--farm-batch", "1", "--backend", "cpu", code=1)
    _, report = w.report(result)
    assert all(r["provenance"]["device"] == "good" and r["status"] == SCENES[r["id"]][1] for r in report["results"])

    # A reference from an unexpected Blender is never scored, even if the worker claimed 5.3.
    w.reset()
    w.host("liar", reported="5.2.9")
    result = w.run("run", ids[0], "--farm", "--farm-only", "--backend", "cpu", code=1)
    _, report = w.report(result)
    row = report["results"][0]
    assert row["status"] == "error" and "uncertain provenance" in row["detail"] and "metrics" not in row, row

    # The controller renders nothing: it needs --farm, and what the farm cannot do is skipped, not rendered.
    controller = {"FAKE_NODE": "omarchy"}
    w.reset()
    assert "add --farm" in w.run("run", "--pilot", env=controller, code=2).stderr
    w.host("w1")
    (w.repo / "build/corpus/cache/blender/shader/blackbody.blend").write_text("changed\n")
    try:
        result = w.run("run", *ids, "--farm", "--backend", "cuda", "--backend", "metal", env=controller, code=1)
    finally:
        (w.repo / "build/corpus/cache/blender/shader/blackbody.blend").write_text(SCENES[ids[0]][0])
    folder, report = w.report(result)
    got = rows(report)
    assert got[ids[0], "cuda"]["status"] == "skipped" and "controller renders nothing" in got[ids[0], "cuda"]["detail"]
    assert got[ids[1], "cuda"]["status"] == "pass" and got[ids[1], "cuda"]["provenance"]["device"] == "w1"
    assert got[ids[1], "metal"]["status"] == "skipped" and "only on the Mac" in got[ids[1], "metal"]["detail"]
    assert not list(folder.glob("*/metal.pfm"))
    # Retries stay on workers: a controller whose only worker drops mid-job, or that has no usable worker,
    # skips those scenes rather than rendering, exporting or building them itself.
    builds = {exe: (w.repo / "build" / exe).stat().st_mtime_ns for exe in ("br", "br-cuda", "br-metal")}
    for hosts in ((("flaky", dict(drop_after=2)),), (("down1", dict(down="")),)):
        w.reset()
        for name, files in hosts:
            w.host(name, **files)
        result = w.run("run", *ids, "--farm", "--farm-wait", "0", "--farm-batch", "1", "--backend", "cpu",
                       env=controller, code=1)
        folder, report = w.report(result)
        assert len(report["results"]) == len(ids), report["results"]
        for row in report["results"]:
            assert row["status"] in ("skipped", "pass", "fail"), row
            if row["status"] == "skipped":
                assert "controller renders nothing" in row["detail"] and "metrics" not in row, row
            else:
                assert row["provenance"]["device"] != "local" and row["provenance"].get("route") != "local-fallback", row
        skipped = [ids.index(r["id"]) for r in report["results"] if r["status"] == "skipped"]
        assert skipped, report["results"]
        for i in skipped:  # nothing of a skipped scene was made here
            assert not [p for p in folder.glob("%04d-*/*" % i) if p.suffix in (".pfm", ".br", ".exr")], i
        # Nor did it build a renderer of its own.
        assert builds == {exe: (w.repo / "build" / exe).stat().st_mtime_ns for exe in builds}, "the controller built"


def check_safeguards(w):
    w.reset()
    cache = w.repo / "build/corpus/cache/blender/shader/blackbody.blend"
    pointer = w.repo / "build/corpus/pointers/blender/shader/blackbody.blend"
    saved = cache.read_text(), pointer.read_text(), (w.repo / "corpus/sources.json").read_text()
    text = "hog 600\n"
    try:
        cache.write_text(text)
        pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n" % (
            hashlib.sha256(text.encode()).hexdigest(), len(text)))
        data = json.loads(saved[2])
        data["families"]["blender"]["blobs"]["shader/blackbody.blend"] = hashlib.sha1(
            b"blob %d\0" % pointer.stat().st_size + pointer.read_bytes()).hexdigest()
        (w.repo / "corpus/sources.json").write_text(json.dumps(data))
        result = w.run("run", "blender/shader/blackbody", "--memory-mib", "256", code=1)
        _, report = w.report(result)
        row = report["results"][0]
        assert row["status"] == "error" and row["stage"] == "blender", row
        for part in ("memory limit: blender.log held", "above the 0.25 GiB limit (--memory-mib 256)",
                     "this host has", "raise --memory-mib or BR_CORPUS_MEMORY_MIB"):
            assert part in row["detail"], (part, row["detail"])
        assert "--memory-mib 256" in row["replay"] and row["resources"]["blender"]["peak_rss_mib"] > 256
        assert report["limits"]["memory_mib"] == 256 and report["limits"]["memory"] == "--memory-mib 256"
        # The same limit from the environment, and a limit the step fits under.
        result = w.run("run", "blender/shader/blackbody", env={"BR_CORPUS_MEMORY_MIB": "300"}, code=1)
        assert "BR_CORPUS_MEMORY_MIB=300" in w.report(result)[1]["results"][0]["detail"]
    finally:
        cache.write_text(saved[0])
        pointer.write_text(saved[1])
        (w.repo / "corpus/sources.json").write_text(saved[2])
    _, report = w.report(w.run("run", "blender/shader/blackbody"))
    assert report["results"][0]["status"] == "pass" and "automatic for" in report["limits"]["memory"]
    assert report["limits"]["memory_mib"] >= 1024
    for env, flags, message in (({"BR_CORPUS_MEMORY_MIB": "lots"}, [], "BR_CORPUS_MEMORY_MIB must be whole MiB"),
                                ({}, ["--memory-mib", "12"], "--memory-mib takes whole MiB"),
                                ({}, ["--disk-reserve-mib", "1"], "--disk-reserve-mib takes whole MiB")):
        assert message in w.run("run", "blender/shader/blackbody", *flags, env=env, code=2).stderr
    result = subprocess.run([PY, str(w.repo / "tools/corpus.py"), "run", "blender/shader/blackbody",
                             "--disk-reserve-mib", "1048576"], capture_output=True, text=True, timeout=60,
                            env=dict(w.env, PATH=str(w.local_blender) + os.pathsep + w.env["PATH"]))
    assert result.returncode and "disk reserve (--disk-reserve-mib)" in result.stderr, result


def check_cuda_queue(w):
    """Observe the worker queue from inside the simulated CUDA renderer."""
    w.reset()
    w.host("w1")
    make = w.tmp / "bin/make"
    original = make.read_text()
    probe = f"""
import os, subprocess
subprocess.run([sys.executable, {str(ROOT / "br")!r}, "queue"], check=True,
               env=dict(os.environ, BR_QUEUE_DIR={str(w.hosts / "w1/queue")!r}))
"""
    try:
        renderer = RENDERER.replace("#!PYTHON", "#!" + PY) + probe
        executable(make, FAKE_MAKE.replace("RENDERER", repr(renderer)))
        key = next(iter(SCENES))
        folder, report = w.report(w.run("run", key, "--farm", "--farm-only", "--backend", "cuda"))
        row = rows(report)[key, "cuda"]
        assert row["status"] == "pass", row
        log = (folder / row["folder"] / "cuda.log").read_text()
        assert re.search(r"(?m)^\S+ +gpu +", log) and not re.search(r"(?m)^\S+ +cpu +", log), log

        # Cancel from Blender itself so the CPU ticket is running, never just waiting.
        cancel = f"""
import os, subprocess
env = dict(os.environ, BR_QUEUE_DIR={str(w.hosts / "w1/queue")!r})
cmd = [sys.executable, {str(ROOT / "br")!r}, "queue"]
line, = subprocess.check_output(cmd, env=env, text=True).splitlines()[1:]
assert line.split()[1] == "cpu" and line.split()[-1] == "running"
subprocess.run(cmd + ["cancel", line.split()[0]], check=True, env=env)
Path({str(w.tmp / "cancelled")!r}).touch()
"""
        executable(w.hosts / "w1/bin/blender", FAKE_BLENDER + cancel, VERSION="5.3.0", REPORTED="5.3.0")
        w.run("run", key, "--farm", "--farm-only", "--backend", "cuda", code=1)
        assert (w.tmp / "cancelled").exists()
    finally:
        make.write_text(original)


def check_matrix(w):
    """The scene matrix on real batches: a farm batch and a local batch fill one flat run folder."""
    w.reset()
    w.host("w1")
    w.host("w2")
    repo, ids = w.repo, list(SCENES)
    runs, pins = repo / "build/corpus/runs", repo / "corpus/sources.json"
    files = {key: [repo / "build/corpus" / kind / "blender" / (key.split("/", 1)[1] + ".blend")
                   for kind in ("cache", "pointers")] for key in ids}
    saved = {path: path.read_bytes() for path in [pins, *sum(files.values(), [])]}
    earlier = runs / "run-earlier/0000-none/cpu.log"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("an earlier run")
    try:
        # The matrix indexes every source first, so each scene becomes a real, if tiny, .blend.
        data = json.loads(pins.read_text())
        for key, (body, pointer) in files.items():
            raw = blend(SCENES[key][0])
            body.write_bytes(raw)
            pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n" % (
                hashlib.sha256(raw).hexdigest(), len(raw)))
            data["families"]["blender"]["blobs"][key.split("/", 1)[1] + ".blend"] = hashlib.sha1(
                b"blob %d\0" % pointer.stat().st_size + pointer.read_bytes()).hexdigest()
        pins.write_text(json.dumps(data))
        files[ids[5]][0].unlink()  # one scene was never fetched

        # As under br test: cuda is on the farm, cpu and metal are built here. Workers export, render the
        # reference and cuda, metal renders here from what they return, and cpu is a second, local batch.
        # Both batches number their scenes from 0000.
        run = repo / "build/test-runs/run-quiet-falcon"
        run.mkdir(parents=True)
        (run / "summary.json").write_text("the run's summary")
        out = w.matrix(*ids, code=1, BR_TEST_BACKENDS="cpu,cuda,metal", BR_TEST_LOCAL_BACKENDS="cpu,metal",
                       BR_TEST_REMOTE_BACKENDS="cuda", BR_TEST_REPORT_DIR=str(run))
        assert f"Scene dashboard: {run / 'index.html'}" in out and f"Scene report: {run / 'report.json'}" in out
        batches = [Path(line) for line in (run / "batches.log").read_text().splitlines()
                   if line.startswith(str(runs / "run-"))]
        assert len(batches) >= 2 and len(set(batches)) == len(batches), batches
        assert all("quiet-falcon" in path.name for path in batches), batches
        report = json.loads((run / "report.json").read_text())
        got = rows(report)
        assert len(got) == len(report["results"]) == report["planned"] == 3 * len(ids)
        outcomes = dict({key: outcome for key, (_, outcome) in SCENES.items()}, **{ids[5]: "skipped"})
        names = {(key, b): key.replace("/", "+") + (".cpu" if b == "cpu" else ".cuda-metal")
                 for key in ids for b in ("cpu", "cuda", "metal")}
        for (key, backend), row in got.items():
            assert row["status"] == outcomes[key] and row["folder"] == names[key, backend], row
            case = run / row["folder"]
            if "metrics" in row:
                # Scores are those of one machine, and the folder holds what they were measured from.
                assert row["metrics"] == got[key, "cpu"]["metrics"], (key, backend)
                held = {p.name for p in case.iterdir()}
                assert held >= {"blender.log", "metadata.json", "cycles.pfm", "cycles.png", *(
                    backend + end for end in (".log", ".pfm", ".png", ".error.png"))}, (key, backend, held)
                assert "scene.br" not in held, "a matrix batch keeps no exported scene"
            elif row["status"] == "unsupported":
                assert (case / "blender.log").is_file() and (case / "metadata.json").is_file()
            else:
                assert "offline cache miss" in row["detail"] and not case.exists(), row
        assert got[ids[0], "cuda"]["provenance"]["route"] == "farm"
        assert got[ids[0], "metal"]["provenance"]["route"] == "farm+local"
        assert got[ids[0], "cpu"]["provenance"]["route"] == "local"
        assert got[ids[5], "cuda"]["provenance"]["route"] == "local-fallback"
        # The run folder is the whole run: its own files, one report, one dashboard, the batch log and a folder
        # per scene and backend group that has evidence. A failed scene is a row, not a blocking problem.
        assert sorted(p.name for p in run.iterdir()) == sorted(
            ["index.html", "report.json", "summary.json", "batches.log",
             *{names[k] for k in names if k[0] != ids[5]}])
        assert (run / "summary.json").read_text() == "the run's summary"
        assert report["problems"] and all(ids[5] in problem for problem in report["problems"]), report["problems"]
        assert got["blender/texture/checker", "cuda"]["status"] == "fail"
        # Neither batch left a folder, a report or a dashboard of its own, and the earlier run is as it was.
        assert [p.name for p in runs.iterdir()] == ["run-earlier"], list(runs.iterdir())
        assert earlier.read_text() == "an earlier run" and not list(repo.glob("build/**/.farm"))
        # Every link of the one dashboard leads to a file of this run.
        targets = set(re.findall(r'(?:href|src)="([^"]+)"', (run / "index.html").read_text()))
        assert targets == {"report.json"} | {f"{r['folder']}/{name}.png" for r in report["results"] if "metrics" in r
                                             for name in ("cycles", r["backend"], r["backend"] + ".error")}
        # Four compared scenes, each with one reference per backend group: cpu, and cuda with metal.
        assert len(targets) == 1 + 4 * (3 + 5) and all((run / target).is_file() for target in targets), targets

        # A row's replay reproduces it on this machine, in a run folder of its own as tools/corpus.py lays it out.
        failed = got["blender/texture/checker", "cuda"]
        folder, again = w.report(w.run(*shlex.split(failed["replay"])[2:], code=1))
        row, = again["results"]
        assert row["status"] == "fail" and row["metrics"] == failed["metrics"] and row["folder"] == "0000-none"
        assert folder.parent == runs and {p.name for p in folder.iterdir()} == {"index.html", "report.json",
                                                                                "0000-none"}
        assert (folder / "0000-none/cuda.log").is_file() and (folder / "0000-none/scene.br").is_file()
        # A report written before this layout names sibling batch folders. It still compares with a new one.
        old = runs / "matrix-old"
        old.mkdir()
        moved = dict(row, folder=f"../{folder.name}/{row['folder']}")
        (old / "report.json").write_text(json.dumps(dict(schema=1, settings=report["settings"], runs=[folder.name],
                                                         results=[moved])))
        for pair in ((old, run), (run, old)):
            agree = json.loads(w.run("agree", *pair, "--pair", "cuda:cuda").stdout)
            assert agree["pairs"][0]["same"] == 1 and not agree["pairs"][0]["differ"], agree
            assert agree["references"]["compared"] == agree["references"]["identical"] == 1, agree
        # Two matrices at once, on their own: each fills a new folder and nothing is left beside them.
        local = dict(BR_TEST_BACKENDS="cpu", BR_TEST_LOCAL_BACKENDS="cpu", BR_TEST_REMOTE_BACKENDS="")
        procs = [w.matrix(*ids[:2], wait=False, **local) for _ in range(2)]
        alone = []
        for proc in procs:
            out, err = proc.communicate(timeout=240)
            assert proc.returncode == 0 and "Traceback" not in err, (out, err)
            alone.append(Path(re.search(r"^Scene dashboard: (.+)/index\.html$", out, re.M)[1]))
        assert {p.name for p in runs.iterdir()} == {"run-earlier", "matrix-old", folder.name, *(p.name for p in alone)}
        assert len(set(alone)) == 2 and all(p.parent == runs and p.name.startswith("matrix-") for p in alone)
        for path in alone:
            report = json.loads((path / "report.json").read_text())
            assert [(r["id"], r["status"], r["folder"]) for r in report["results"]] == [
                (key, "pass", names[key, "cpu"]) for key in ids[:2]] and not report["problems"]
            assert sorted(p.name for p in path.iterdir()) == sorted(
                ["index.html", "report.json", "batches.log", *(names[key, "cpu"] for key in ids[:2])])
            assert all((path / names[key, "cpu"] / "cpu.png").is_file() for key in ids[:2])
    finally:
        for path, raw in saved.items():
            path.write_bytes(raw)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="br-corpus-farm-")).resolve()
    try:
        w = World(tmp)
        before = (git(w.repo, "status", "--porcelain", "--untracked-files=all"), git(w.repo, "rev-parse", "HEAD"),
                  git(w.repo, "for-each-ref"), git(w.repo, "stash", "list"))
        farm = check_fidelity_and_routing(w)
        check_privacy(w, farm)
        check_fallback(w)
        check_safeguards(w)
        check_cuda_queue(w)
        check_matrix(w)
        after = (git(w.repo, "status", "--porcelain", "--untracked-files=all"), git(w.repo, "rev-parse", "HEAD"),
                 git(w.repo, "for-each-ref"), git(w.repo, "stash", "list"))
        assert before == after, "a farm run changed the checkout, its refs or its stash"
    finally:
        if "--keep" in sys.argv:
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print("corpus farm routing, privacy, fallback, fidelity, safeguards and run folders passed")


if __name__ == "__main__":
    main()
