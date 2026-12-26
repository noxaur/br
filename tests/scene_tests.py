"""Offline CLI checks of the scene matrix, pin refusals, backend selection and where a run puts its files."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
# The matrix under test runs as a renderer host whatever machine runs this test: on an Omarchy controller
# (kernel release *-omarchy) tools/corpus.py would otherwise refuse to render in the throwaway checkouts.
SITE = tempfile.mkdtemp(prefix="br-scene-tests-site-")
Path(SITE, "sitecustomize.py").write_text(
    "import platform\nplatform.release = lambda: '6.0-generic'\nplatform.node = lambda: 'scene-test'\n")


def start(root, *args, extra=None, **popen):
    path = os.pathsep.join(filter(None, [SITE, os.environ.get("PYTHONPATH")]))
    env = dict(os.environ, BR_TEST_BACKENDS="cpu,cuda,metal", BR_TEST_LOCAL_BACKENDS="cpu,metal",
               BR_TEST_REMOTE_BACKENDS="cpu,cuda", BR_WORKERS="", BR_TEST_REPORT_DIR="", BR_TEST_STRICT="0",
               PYTHONPATH=path)
    env.update(extra or {})
    return subprocess.Popen([sys.executable, "tools/scene_tests.py", *args], cwd=root, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **popen)


def run(root, *args, status=0, extra=None):
    proc = start(root, *args, extra=extra)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == status and "Traceback" not in err, (extra, proc.returncode, out, err)
    return out + err


def tree(folder):
    """Every file and link below folder, with its bytes or target."""
    return {str(p.relative_to(folder)): os.readlink(p) if p.is_symlink() else p.read_bytes()
            for p in sorted(folder.rglob("*")) if p.is_file() or p.is_symlink()}


def links(folder):
    return set(re.findall(r'(?:href|src)="([^"]+)"', (folder / "index.html").read_text()))


def check_matrix(root):
    """Exercise real file indexing, the public batch protocol and the run layout without a Blender install."""
    # A small, self-describing classic file. The schema alone is sufficient
    # for source indexing even though there is no camera to render.
    dna = (b"SDNANAME" + struct.pack("<I", 1) + b"val\0"
           + b"TYPE" + struct.pack("<I", 2) + b"int\0Obj\0"
           + b"TLEN" + struct.pack("<2H", 4, 4)
           + b"STRC" + struct.pack("<I4H", 1, 1, 1, 0, 0))

    def record(tag, data=b""):
        return struct.pack("<4sIIII", tag, len(data), 0, 0, 1) + data

    ids = ("blender/bsdf/diffuse", "blender/bsdf/glass_furnace")
    names = {key: key.replace("/", "+") + ".cpu" for key in ids}
    runs = root / "build/corpus/runs"
    local = {"BR_TEST_REMOTE_BACKENDS": ""}
    pins = root / "corpus/sources.json"
    data = json.loads(pins.read_bytes())
    source = data["families"]["blender"]
    size = 0
    for i, key in enumerate(ids):
        name = source["scenes"][key]["path"]
        path = root / "build/corpus/cache/blender" / name
        raw = b"BLENDER_v279" + record(b"DATA", struct.pack("<I", i)) + record(b"DNA1", dna) + record(b"ENDB")
        path.write_bytes(raw)
        size += len(raw)
        source["blobs"][name] = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    pins.write_text(json.dumps(data))
    # Supply controlled public report.json responses at the corpus executable
    # boundary. The real index CLI supplies the evidence for each scene.
    (root / "tools/corpus.py").write_text("""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
key = sys.argv[2]
path = Path("build/corpus/cache") / (key + ".blend")
assert "--backend" in sys.argv and sys.argv[sys.argv.index("--backend")+1] == "cpu"
assert ("--farm" in sys.argv) == bool(os.environ["BR_TEST_REMOTE_BACKENDS"])
devices = [sys.argv[i + 1] for i, flag in enumerate(sys.argv) if flag == "--device"]
assert devices == (["west", "east"] if "--farm" in sys.argv else [])
assert ("--ingest" in sys.argv) == key.endswith("furnace")
proof = json.loads(subprocess.check_output([sys.executable, "tools/ingest.py", "index", path]))
digest = proof["files"][0]["sha256"]
os.makedirs("build/corpus/runs", exist_ok=True)
folder = Path(tempfile.mkdtemp(prefix="run-", dir="build/corpus/runs")).resolve()
print(folder, flush=True)
# As the real runner: scenes numbered within this batch, each with its logs, images and nested files.
case = folder / "0000-none"
(case / "textures/wood").mkdir(parents=True)
(case / "textures/wood/grain.png").write_text("asset of " + key)
os.symlink("textures/wood/grain.png", case / "grain-link.png")
for name in ("cpu.log", "cpu.pfm", "cycles.pfm", "cycles.png", "cpu.png", "cpu.error.png"):
    (case / name).write_text(name + " of " + key)
(folder / "index.html").write_text("the batch's own dashboard")
mode = Path("mode").read_text()
if mode == "hang" and "--ingest" in sys.argv:
    Path("hanging").write_text(str(folder))
    time.sleep(60)
for i in range(844):
    print("scene progress", i)
print("batch warning", file=sys.stderr)
row = dict(id=key, backend="cpu", category="bsdf", area="materials", folder="0000-none",
           input_sha256=digest, status="pass", replay="python3 tools/corpus.py run " + key,
           metrics=dict(combined=dict(rmse=0, limit=.02, within_limit=True)))
if "--ingest" in sys.argv:
    row["ingestion"] = dict(source_sha256=digest, package_id="sha256:" + digest,
                            replay="exact", serialized=proof)
    if mode == "unsupported":
        row.update(status="unsupported", detail="no camera", metrics={})
    elif mode == "unmeasured":
        row["metrics"] = {}
    elif mode == "unknown":
        row["status"] = "pending"
    elif mode == "false-pass":
        row["metrics"]["combined"].update(rmse=1, within_limit=False)
    elif mode == "malformed":
        row["ingestion"]["package_id"] = "sha256:000"
    elif mode == "null":
        row["ingestion"] = None
    elif mode == "missing":
        del row["ingestion"]["package_id"]
    elif mode == "changed":
        proof["files"][0]["covered_bytes"] -= 1
    elif mode == "wrong":
        row["input_sha256"] = "0" * 64
    elif mode == "crash":  # died after its folder was printed and before any report
        sys.stdout.flush()
        print("fatal: renderer crashed", file=sys.stderr)
        sys.exit(3)
    elif mode == "stray":  # an unexpected file beside the scenes
        (folder / "stray.txt").write_text("stray")
    elif mode == "odd-dashboard":  # something unexpected where the batch's dashboard goes
        (folder / "index.html").unlink()
        (folder / "index.html").mkdir()
        (folder / "index.html/keep.txt").write_text("keep")
    elif mode == "no-folder":  # a compared row without the images it was measured from
        for path in sorted(case.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() and not path.is_symlink() else path.unlink()
        case.rmdir()
    elif mode == "skipped":  # stopped before Blender: a row, an empty folder and no evidence
        row = dict({k: v for k, v in row.items() if k not in ("metrics", "ingestion")}, status="skipped",
                   detail="offline cache miss")
        for path in sorted(case.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() and not path.is_symlink() else path.unlink()
if mode == "no-images":
    row.update(status="unsupported", detail="no camera", metrics={})
rows = [row]
if mode == "duplicate" and "--ingest" in sys.argv:
    rows.append(row)
(folder / "report.json").write_text(json.dumps(dict(schema=1, planned=1, results=rows)))
if mode == "late-crash" and "--ingest" in sys.argv:  # every row recorded, then a crash
    sys.exit(1)
""")
    for mode, strict, status in (("pass", False, 0), ("unsupported", False, 0), ("unsupported", True, 1),
                                 ("missing", False, 1), ("changed", False, 1), ("wrong", False, 1),
                                 ("duplicate", False, 1), ("unmeasured", False, 1), ("unknown", False, 1),
                                 ("false-pass", False, 1), ("malformed", False, 1), ("null", False, 1),
                                 ("no-images", False, 1), ("skipped", False, 0), ("crash", False, 1),
                                 ("stray", False, 0), ("odd-dashboard", False, 0), ("no-folder", False, 1),
                                 ("late-crash", False, 1)):
        parent = root / "build/test-runs" / f"{mode}-{strict}"
        parent.mkdir(parents=True)
        (parent / "summary.json").write_text("this run's summary")
        (root / "mode").write_text(mode)
        before = set(runs.iterdir())
        log = run(root, "--backend", "cpu", "--offline", *ids, status=status,
                  extra=dict(local, BR_TEST_REPORT_DIR=str(parent), BR_TEST_STRICT=str(int(strict))))
        report = json.loads((parent / "report.json").read_text())
        assert "scene progress" not in log and "batch warning" not in log and len(log.splitlines()) < 16, log
        batch_log = (parent / "batches.log").read_text()
        assert "scene progress 843" in batch_log and "batch warning" in batch_log
        # One br test run is one folder: its summary, the scene report, one dashboard, the batch log and a
        # folder per scene. The two scenes ran in two batches that both numbered their scene 0000-none.
        refused = mode in ("duplicate", "unmeasured", "unknown", "false-pass", "null", "crash", "no-folder",
                           "late-crash")
        filed = [key for key in ids if key == ids[0] or not (refused or mode == "skipped")]
        assert sorted(p.name for p in parent.iterdir()) == sorted(
            ["index.html", "report.json", "summary.json", "batches.log", *(names[key] for key in filed)]), (
            mode, sorted(parent.iterdir()))
        assert (parent / "summary.json").read_text() == "this run's summary"
        for key in filed:
            case = parent / names[key]
            assert (case / "cpu.log").read_text() == "cpu.log of " + key
            assert (case / "textures/wood/grain.png").read_text() == "asset of " + key
            assert os.readlink(case / "grain-link.png") == "textures/wood/grain.png"
        assert [r["folder"] for r in report["results"]] == [names[r["id"]] for r in report["results"]]
        assert len(report["results"]) == (1 if refused else 2), (mode, report["results"])
        assert "runs" not in report
        # Every link of the one dashboard leads to a file of this run.
        targets = links(parent)
        assert targets == {"report.json"} | {f"{r['folder']}/{name}.png" for r in report["results"]
                                             if r.get("metrics") for name in ("cycles", "cpu", "cpu.error")}
        assert all((parent / target).is_file() for target in targets), targets
        left = [p for p in runs.iterdir() if p not in before]
        if refused:
            # A batch that is refused keeps its own folder as the runner left it, and the failure says where.
            folder, = left
            assert f"its files are in {folder}" in report["problems"][0], report["problems"]
            assert f"its files are in {folder}" in batch_log
            assert sorted(p.name for p in folder.iterdir()) == ["0000-none"] * (mode != "no-folder") + [
                "index.html"] + ["report.json"] * (mode != "crash")
            if mode != "no-folder":
                assert (folder / "0000-none/cpu.log").read_text() == "cpu.log of " + ids[1]
            assert (mode == "crash") == ("corpus runner failed (3): fatal: renderer crashed" in report["problems"][0])
            assert (mode == "late-crash") == ("failed (1) after recording every scene" in report["problems"][0])
            assert (mode == "no-folder") == ("no scene folder for the comparison" in report["problems"][0])
        elif mode in ("stray", "odd-dashboard"):
            # Accepted scenes move. What the matrix did not expect stays where it was, and the report names it.
            folder, = left
            leftover = "index.html" if mode == "odd-dashboard" else "stray.txt"
            assert sorted(p.name for p in folder.iterdir()) == [leftover]
            assert report["kept"] == [str(folder)] and f"Batch files kept: {folder}" in batch_log
        else:
            assert not left, "a finished batch left files beside the run: %s" % left
        if mode == "pass":
            verbose = run(root, "--verbose", "--backend", "cpu", "--offline", *ids,
                          extra={"BR_TEST_REMOTE_BACKENDS": ""})
            assert "scene progress 843" in verbose
            alone = Path(re.search(r"^Scene dashboard: (.+)/index\.html$", verbose, re.M)[1])
            assert f"Scene report: {alone / 'report.json'}" in verbose
            assert alone.parent == runs and alone.name.startswith("matrix-")
            previous = tree(alone)
            replay_args = ("--verbose", "--backend", "cpu", "--offline", "--reuse-index", str(alone), *ids)
            reused = run(root, *replay_args, extra=local)
            assert "Reused 2/2 verified source indexes" in reused and "scene progress 843" in reused, reused
            assert tree(alone) == previous
            # An indexer edit requires a new scan even with unchanged input hashes.
            decoder = root / "tools/ingest_blend.py"
            code = decoder.read_bytes()
            decoder.write_bytes(code + b"\n# changed decoder\n")
            assert "Reused 0/2" in run(root, *replay_args, extra=local)
            decoder.write_bytes(code)
            # Change the decoder during the index CLI invocation.
            cli = root / "tools/ingest.py"
            original_cli = cli.read_bytes()
            cli.write_text("from pathlib import Path\n"
                           "with Path(__file__).with_name('ingest_blend.py').open('a') as f:\n"
                           "    f.write('\\n# edit')\n" + original_cli.decode())
            changed = run(root, "--backend", "cpu", "--offline", ids[0], extra=local, status=2)
            assert "indexer changed during source scan" in changed, changed
            cli.write_bytes(original_cli)
            decoder.write_bytes(code)
            # A changed cached input must still fail its catalog pin.
            scene = root / "build/corpus/cache/blender" / source["scenes"][ids[0]]["path"]
            original = scene.read_bytes()
            scene.write_bytes(original + b"extra")
            rejected = run(root, *replay_args, extra=local, status=1)
            assert "Git blob mismatch" in rejected and "Reused 1/2" in rejected, rejected
            scene.write_bytes(original)
            assert tree(alone) == previous
            run(root, "--backend", "cpu", "--offline", "--device", "west", "--device", "east", *ids,
                extra={"BR_TEST_LOCAL_BACKENDS": "", "BR_TEST_REMOTE_BACKENDS": "cpu"})
        if mode == "unsupported" and strict:
            assert "no camera" in log and "replay python3 tools/corpus.py run " + ids[1] in log
        assert bool(report["problems"]) == bool(status), (mode, log)
        assert report["coverage"]["decoded_bytes"] == report["coverage"]["covered_bytes"] == size
        assert report["planned"] == 2 and report["coverage"]["indexed"] == 2
        if mode == "no-images":
            assert any("no image comparisons" in problem for problem in report["problems"])
            continue
        assert report["original"]["counts"] == {"cpu/pass": 1}
        if mode == "unsupported":
            assert report["summary"]["counts"] == {"cpu/pass": 1, "cpu/unsupported": 1}
            assert report["results"][1]["detail"] == "no camera"
        if mode == "skipped":
            assert report["results"][1]["status"] == "skipped" and not (parent / names[ids[1]]).exists()

    (root / "mode").write_text("pass")
    done = root / "build/test-runs/pass-False"
    # A run folder takes one scene matrix. A second one is refused and changes nothing.
    saved = tree(done)
    log = run(root, "--backend", "cpu", "--offline", *ids, status=2, extra=dict(local, BR_TEST_REPORT_DIR=str(done)))
    assert "already has a scene report" in log and tree(done) == saved
    # Only an existing folder directly in build/test-runs, reached through no link, is a run folder.
    (root / "build/test-runs/link").symlink_to(done)
    before = set(runs.iterdir())
    for bad in (root / "elsewhere", done / names[ids[0]], root / "build/test-runs/link",
                root / "build/test-runs/none", Path("build/test-runs/pass-False"),
                root / "build/test-runs/../test-runs/pass-False"):
        log = run(root, "--backend", "cpu", "--offline", *ids, status=2,
                  extra=dict(local, BR_TEST_REPORT_DIR=str(bad)))
        assert "unsafe test report directory" in log, (bad, log)
    assert tree(done) == saved and not (root / "elsewhere").exists() and not (root / "build/test-runs/none").exists()
    assert set(runs.iterdir()) == before
    # A run folder from before this layout points at its scene report with scenes.json. It takes no other.
    log = run(root, "--backend", "cpu", "--offline", *ids, status=2,
              extra=dict(local, BR_TEST_REPORT_DIR=str(root / "build/test-runs/run-old")))
    assert "already has a scene report" in log and not (root / "build/test-runs/run-old/report.json").exists()
    # Output that is already there, even a link that would lead elsewhere, is not this run's to write.
    for name in ("report.tmp", "index.html", "batches.log"):
        linked = root / "build/test-runs" / ("linked-" + name)
        linked.mkdir()
        (linked / name).symlink_to(done / "report.json")
        log = run(root, "--backend", "cpu", "--offline", *ids, status=2,
                  extra=dict(local, BR_TEST_REPORT_DIR=str(linked)))
        assert "already has scene output" in log and tree(done) == saved, log
        assert sorted(p.name for p in linked.iterdir()) == [name]
    # A scene folder that is already there is not this run's: it is neither replaced nor added to, and its
    # batch stays whole where the runner left it.
    taken = root / "build/test-runs/taken"
    (taken / names[ids[0]]).mkdir(parents=True)
    (taken / names[ids[0]] / "mine.txt").write_text("mine")
    log = run(root, "--backend", "cpu", "--offline", *ids, status=1, extra=dict(local, BR_TEST_REPORT_DIR=str(taken)))
    folder, = set(runs.iterdir()) - before
    report = json.loads((taken / "report.json").read_text())
    assert f"unsafe or repeated scene folder; its files are in {folder}" in report["problems"][0]
    assert tree(taken / names[ids[0]]) == {"mine.txt": b"mine"} and (folder / "0000-none/cpu.log").is_file()
    assert (folder / "report.json").is_file() and (taken / names[ids[1]] / "cpu.log").is_file()

    # Interrupted between batches' output: the first batch is filed and reported, the batch that was running
    # keeps its folder and says where it is, and nothing else changes.
    (root / "mode").write_text("hang")
    stopped = root / "build/test-runs/stopped"
    stopped.mkdir()
    before = set(runs.iterdir())
    proc = start(root, "--backend", "cpu", "--offline", *ids, extra=dict(local, BR_TEST_REPORT_DIR=str(stopped)),
                 start_new_session=True)
    for _ in range(600):
        if (root / "hanging").exists() or proc.poll() is not None:
            break
        time.sleep(.05)
    os.killpg(proc.pid, signal.SIGINT)
    out, err = proc.communicate(timeout=60)
    hung = Path((root / "hanging").read_text())
    (root / "hanging").unlink()
    assert proc.returncode == 130 and "Traceback" not in err, (proc.returncode, out, err)
    assert f"Interrupted batch files kept: {hung}" in err, err
    assert f"Interrupted. Scene report so far: {stopped / 'report.json'}" in err, err
    assert set(runs.iterdir()) - before == {hung} and (hung / "0000-none/cpu.log").read_text() == "cpu.log of " + ids[1]
    report = json.loads((stopped / "report.json").read_text())
    assert [(r["id"], r["folder"]) for r in report["results"]] == [(ids[0], names[ids[0]])]
    assert sorted(p.name for p in stopped.iterdir()) == sorted(
        ["batches.log", "index.html", "report.json", names[ids[0]]]), sorted(stopped.iterdir())
    assert f"Interrupted batch files kept: {hung}" in (stopped / "batches.log").read_text()
    assert all((stopped / target).is_file() for target in links(stopped))

    # Runs that overlap, under br test and alone, each fill their own folder and leave nothing beside it.
    (root / "mode").write_text("pass")
    before = set(runs.iterdir())
    parents = [root / "build/test-runs" / f"together-{n}" for n in range(3)]
    procs = []
    for parent in parents:
        parent.mkdir()
        procs.append(start(root, "--backend", "cpu", "--offline", *ids,
                           extra=dict(local, BR_TEST_REPORT_DIR=str(parent))))
    procs += [start(root, "--verbose", "--backend", "cpu", "--offline", *ids, extra=local) for _ in range(3)]
    for proc in procs:
        out, err = proc.communicate(timeout=60)
        assert proc.returncode == 0 and "Traceback" not in err, (out, err)
    alone = sorted(set(runs.iterdir()) - before)
    assert len(alone) == 3 and all(p.name.startswith("matrix-") for p in alone), alone
    for folder in parents + alone:
        assert sorted(p.name for p in folder.iterdir()) == sorted(
            ["index.html", "report.json", "batches.log", *names.values()]), sorted(folder.iterdir())
        report = json.loads((folder / "report.json").read_text())
        assert [(r["id"], r["status"], r["folder"]) for r in report["results"]] == [
            (key, "pass", names[key]) for key in ids] and not report["problems"]
        for key in ids:
            assert (folder / names[key] / "cpu.log").read_text() == "cpu.log of " + key
        assert all((folder / target).is_file() for target in links(folder))


def main():
    ids = (ROOT / "corpus/broad.txt").read_text().splitlines()
    core = (ROOT / "corpus/expanded.txt").read_text().splitlines()
    assert ids[:104] == core and len(core) == 104 and len(ids) == len(set(ids)) >= 844
    assert f"{len(ids)} inputs × cpu, metal, cuda" in run(ROOT, "--plan")
    for backend in ("cpu", "metal", "cuda"):
        assert f"inputs × {backend} (" in run(ROOT, "--plan", "--backend", backend)
    run(ROOT, "--plan", "../local.blend", status=2)
    # A clean checkout with an invalid local cache must not silently report success,
    # use a stale render, fetch over the network or include unselected backends.
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        shutil.copytree(ROOT / "corpus", root / "corpus")
        shutil.copytree(ROOT / "tools", root / "tools", ignore=shutil.ignore_patterns("__pycache__"))
        path = root / "build/corpus/cache/blender/bsdf/diffuse.blend"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"bad input")
        env_ids = ["blender/bsdf/diffuse", ids[104]]
        log = run(root, "--backend", "metal", "--offline", *env_ids, status=1)
        # On its own a matrix is one new folder. Its batches left nothing beside it, and neither scene, one with
        # a changed input and one never fetched, has a folder: the rows say where the files would be.
        out, = (root / "build/corpus/runs").iterdir()
        assert out.name.startswith("matrix-")
        assert sorted(p.name for p in out.iterdir()) == ["batches.log", "index.html", "report.json"], log
        report = json.loads((out / "report.json").read_text())
        assert [r["folder"] for r in report["results"]] == [key.replace("/", "+") + ".metal" for key in env_ids]
        assert report["planned"] == 2 and report["problems"] and "FAIL" in log
        assert set(report["unavailable"]) == set(env_ids)
        assert [(r["backend"], r["id"]) for r in report["results"]] == [("metal", key) for key in env_ids]
        assert all(r["status"] != "pass" and "replay" in r for r in report["results"])
        assert (out / "index.html").is_file() and path.read_bytes() == b"bad input"
        # An empty cache across the broad selection must keep the full report
        # while grouping the repeated path-specific misses on the console.
        log = run(root, "--backend", "cpu", "--offline", status=1,
                  extra={"BLENDER": "no-test-blender", "BR_TEST_REMOTE_BACKENDS": ""})
        assert log.count("offline cache miss") == 1 and len(log.splitlines()) <= 12, log
        assert "replay " in log and "SKIP" in log
        assert len(log.splitlines()) <= 3 and "batches.log" in log, log
        assert "\x1b" not in log
        assert [line[:7] for line in log.splitlines()] == ["FAIL   ", "log    ", "replay "], log
        matrix, = set((root / "build/corpus/runs").glob("matrix-*")) - {out}
        report = json.loads((matrix / "report.json").read_text())
        assert report["planned"] == len(ids) and set(report["unavailable"]) == set(ids)
        # Earlier runs are the user's, in this layout or the one before: a matrix whose rows name sibling
        # batch folders, and a batch. Nothing below may change or remove them.
        mine = root / "build/corpus/runs/run-mine/0000-none"
        mine.mkdir(parents=True)
        (mine / "cpu.log").write_text("an earlier run")
        old = root / "build/corpus/runs/matrix-old"
        old.mkdir()
        (old / "report.json").write_text(json.dumps(dict(schema=1, runs=["run-mine"], results=[
            dict(id="blender/bsdf/diffuse", backend="cpu", status="pass", folder="../run-mine/0000-none")])))
        (old / "index.html").write_text('<img src="../run-mine/0000-none/cpu.png">')
        earlier = root / "build/test-runs/run-old"
        earlier.mkdir(parents=True)
        (earlier / "scenes.json").write_text(json.dumps(dict(report=str(old / "report.json"))))
        kept = tree(out), tree(mine.parent), tree(old), tree(earlier)
        check_matrix(root)
        assert kept == (tree(out), tree(mine.parent), tree(old), tree(earlier)), "a matrix changed an earlier run"
    print("Scene matrix CLI, backend filters, source coverage, pin and replay checks passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(SITE, ignore_errors=True)
