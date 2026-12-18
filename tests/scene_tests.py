"""Offline CLI checks of the scene matrix, pin refusals and backend selection."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(root, *args, status=0, extra=None):
    env = dict(os.environ, BR_TEST_BACKENDS="cpu,cuda,metal", BR_TEST_LOCAL_BACKENDS="cpu,metal",
               BR_TEST_REMOTE_BACKENDS="cpu,cuda", BR_WORKERS="", BR_TEST_REPORT_DIR="", BR_TEST_STRICT="0")
    env.update(extra or {})
    result = subprocess.run([sys.executable, "tools/scene_tests.py", *args], cwd=root,
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == status and "Traceback" not in result.stderr, (extra, result)
    return result.stdout + result.stderr


def check_matrix(root):
    """Exercise real file indexing and the public batch protocol without a Blender install."""
    # A small, self-describing classic file. The schema alone is sufficient
    # for source indexing even though there is no camera to render.
    dna = (b"SDNANAME" + struct.pack("<I", 1) + b"val\0"
           + b"TYPE" + struct.pack("<I", 2) + b"int\0Obj\0"
           + b"TLEN" + struct.pack("<2H", 4, 4)
           + b"STRC" + struct.pack("<I4H", 1, 1, 1, 0, 0))

    def record(tag, data=b""):
        return struct.pack("<4sIIII", tag, len(data), 0, 0, 1) + data

    ids = ("blender/bsdf/diffuse", "blender/bsdf/glass_furnace")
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
import json, os, subprocess, sys, tempfile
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
folder = Path(tempfile.mkdtemp(prefix="run-", dir="build/corpus/runs")).resolve()
print(folder)
for i in range(844):
    print("scene progress", i)
print("batch warning", file=sys.stderr)
row = dict(id=key, backend="cpu", category="bsdf", area="materials", folder="0000-none",
           input_sha256=digest, status="pass", replay="python3 tools/corpus.py run " + key,
           metrics=dict(combined=dict(rmse=0, limit=.02, within_limit=True)))
mode = Path("mode").read_text()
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
if mode == "no-images":
    row.update(status="unsupported", detail="no camera", metrics={})
rows = [row]
if mode == "duplicate" and "--ingest" in sys.argv:
    rows.append(row)
(folder / "report.json").write_text(json.dumps(dict(schema=1, planned=1, results=rows)))
""")
    for mode, strict, status in (("pass", False, 0), ("unsupported", False, 0), ("unsupported", True, 1),
                                 ("missing", False, 1), ("changed", False, 1), ("wrong", False, 1),
                                 ("duplicate", False, 1), ("unmeasured", False, 1), ("unknown", False, 1),
                                 ("false-pass", False, 1), ("malformed", False, 1), ("null", False, 1),
                                 ("no-images", False, 1)):
        parent = root / "build/test-runs" / f"{mode}-{strict}"
        parent.mkdir(parents=True)
        (root / "mode").write_text(mode)
        log = run(root, "--backend", "cpu", "--offline", *ids, status=status,
                  extra={"BR_TEST_REPORT_DIR": str(parent), "BR_TEST_STRICT": str(int(strict)),
                         "BR_TEST_REMOTE_BACKENDS": ""})
        links = json.loads((parent / "scenes.json").read_text())
        report = json.loads(Path(links["report"]).read_text())
        assert Path(links["dashboard"]).is_file()
        assert "scene progress" not in log and "batch warning" not in log and len(log.splitlines()) < 16, log
        batch_log = Path(links["report"]).with_name("batches.log").read_text()
        assert "scene progress 843" in batch_log and "batch warning" in batch_log
        if mode == "pass":
            verbose = run(root, "--verbose", "--backend", "cpu", "--offline", *ids,
                          extra={"BR_TEST_REMOTE_BACKENDS": ""})
            assert "scene progress 843" in verbose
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
        out, = (root / "build/corpus/runs").glob("matrix-*")
        report = json.loads((out / "report.json").read_text())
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
        check_matrix(root)
    print("Scene matrix CLI, backend filters, source coverage, pin and replay checks passed")


if __name__ == "__main__":
    main()
