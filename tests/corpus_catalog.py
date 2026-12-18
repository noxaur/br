# SPDX-License-Identifier: MIT
"""Offline public CLI tests. All payloads are synthetic, including the LFS objects."""
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools" / "corpus_catalog.py"


def run(script, *args, error=None, code=0):
    result = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, timeout=15)
    if error is None:
        assert result.returncode == code, result.stderr
    else:
        assert result.returncode != 0 and error in result.stderr, result
        assert "Traceback" not in result.stderr, result
    return result.stdout.strip()


def main():
    ids = json.loads(run(CLI, "list", "--json"))
    regression = [i for i in ids if i["family"] == "blender"]
    instance, = (i for i in regression if i["id"] == "blender/instancing/instance_types")
    assert "openvdb/smoke.vdb" in instance["dependencies"]
    broad = run(CLI, "list", "--broad").splitlines()
    base = (ROOT / "corpus/expanded.txt").read_text().splitlines()
    assert broad[:104] == base and len(broad) == len(set(broad)) == 844
    assert set(broad) == set(base).union(i["id"] for i in regression)
    assert len({key.split("/")[1] for key in broad[104:148]}) == 44
    deps = {i["id"]: i["dependencies"] for i in regression}
    assert deps["blender/image_mapping/image_mapping_udim"] == [
        f"image_mapping/images/udim_tile_{tile}.png" for tile in (1001, 1002, 1011)]
    assert deps["blender/image_mapping/image_mapping_udim_packed"] == []
    assert deps["blender/image_data_types/image_sequence"] == [
        f"image_data_types/textures/image_sequence_000{frame}.png" for frame in (1, 2)]
    smoke = deps["blender/openvdb/smoke"]
    assert len(smoke) > 32 and all(path.startswith("openvdb/blendcache_smoke/") for path in smoke)
    assert deps["blender/openvdb/openvdb_overlap"] == ["openvdb/smoke.vdb"]
    lux = [i for i in ids if i["family"] == "luxcore"]
    assert len(regression) == 840 and sum(bool(i["reference"]) for i in regression) == 803
    assert len({i["id"] for i in ids}) == len(ids)
    assert sum(i["kind"] == "blend" for i in lux) == 15 and sum(i["kind"] == "cfg" for i in lux) == 21
    assert len(run(CLI, "list", "--family", "opendata").splitlines()) == 3
    assert all(i["terms"] and i["url"].startswith("https://") and i["revision"] for i in ids)
    run(CLI, "fetch", "../unsafe", "--offline", error="unknown scene")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        cli = root / "tools" / CLI.name
        cli.parent.mkdir()
        shutil.copyfile(CLI, cli)
        lock = root / "corpus" / "sources.json"
        lock.parent.mkdir()
        data = json.loads((ROOT / "corpus" / lock.name).read_bytes())
        cache = root / "build" / "corpus"
        path = "blender/shader/blackbody.blend"
        body = cache / "cache" / path
        pointer = cache / "pointers" / path
        pointer.parent.mkdir(parents=True)
        body.parent.mkdir(parents=True)
        body.write_bytes(b"synthetic")
        pointer.write_text("version https://git-lfs.github.com/spec/v1\n"
                           f"oid sha256:{hashlib.sha256(body.read_bytes()).hexdigest()}\nsize 9\n")
        blob = hashlib.sha1(f"blob {pointer.stat().st_size}\0".encode() + pointer.read_bytes()).hexdigest()
        data["families"]["blender"]["blobs"]["shader/blackbody.blend"] = blob
        lock.write_text(json.dumps(data))
        (lock.parent / "expanded.txt").write_text("\n".join(base) + "\n")
        (lock.parent / "broad.txt").write_text("\n".join(broad[:-1]) + "\n")
        run(cli, "list", "--broad", error="broad.txt must preserve")
        args = ("fetch", "blender/shader/blackbody", "--offline")
        assert Path(run(cli, *args)) == body.resolve()
        run(cli, *args, "--reference", error="offline cache miss")
        # Batch verification is a strict gate. A missing scene must not hide a
        # successful one, and a shared dependency must be charged to each scene.
        key, other = args[1], "blender/bsdf/diffuse"
        batch = ("prepare", key, other, "--offline")
        report = json.loads(run(cli, *batch, code=1))
        assert report["ready"] == 1 and "offline cache miss" in report["unavailable"][other]
        run(cli, *batch, "--jobs", "0", error="jobs must be")
        run(cli, "prepare", "missing", "--offline", error="unknown scene")
        family = data["families"]["blender"]
        for name, content in (("bsdf/diffuse.blend", b"other"), ("textures/common.png", b"m"*512)):
            target = cache / "cache/blender" / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(content)
            family["blobs"][name] = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
        for name in (key, other):
            family["scenes"][name]["sidecars"] = ["textures/common.png"]
        lock.write_text(json.dumps(data))
        assert json.loads(run(cli, *batch)) == {"planned": 2, "ready": 2, "unavailable": {}}
        for jobs in ("1", "2"):
            report = json.loads(run(cli, *batch, "--max-bytes", "520", "--jobs", jobs, code=1))
            assert report["ready"] == 1 and list(report["unavailable"]) == [key]
        target.write_bytes(b"bad")
        report = json.loads(run(cli, *batch, code=1))
        assert report["ready"] == 0 and all("Git blob mismatch" in report["unavailable"][k] for k in (key, other))
        # An archived report attachment has an independent size and SHA-256.
        # It can never replace a pinned scene or a repository sidecar.
        name = "reports/Render result File 002.PNG"
        family["scenes"][key]["sidecars"] = [name]
        asset = family["attachments"][name]
        asset.update(size=4, sha256=hashlib.sha256(b"test").hexdigest())
        lock.write_text(json.dumps(data))
        attachment = cache / "cache/blender" / name
        attachment.parent.mkdir(exist_ok=True)
        run(cli, *args, "--dependencies", error="offline cache miss")
        attachment.write_bytes(b"test")
        assert Path(run(cli, *args, "--dependencies")) == body.resolve()
        attachment.write_bytes(b"lost")
        run(cli, *args, "--dependencies", error="SHA256 mismatch")
        family["attachments"]["shader/blackbody.blend"] = asset
        lock.write_text(json.dumps(data))
        run(cli, *args, error="shadows a repository asset")
        del family["attachments"]["shader/blackbody.blend"]
        lock.write_text(json.dumps(data))
        body.write_bytes(b"corrupted")
        run(cli, *args, error="SHA256 mismatch")
        pointer.write_bytes(pointer.read_bytes().replace(b"size 9", b"size 8"))
        run(cli, *args, error="Git blob mismatch")

        def check_archive(key, archive, error=None, extra=()):
            item = data["families"][key.split("/")[0]]["scenes"][key]
            item.update(size=archive.stat().st_size, revision=hashlib.sha256(archive.read_bytes()).hexdigest())
            lock.write_text(json.dumps(data))
            return run(cli, "fetch", key, "--offline", *extra, error=error)

        demo = cache / "cache" / "demo" / "AtvBuggy.zip"
        demo.parent.mkdir(parents=True)
        with zipfile.ZipFile(demo, "w") as z:
            z.writestr("../outside.blend", b"no")
        check_archive("demo/AtvBuggy", demo, "unsafe asset path")
        with zipfile.ZipFile(demo, "w") as z:
            z.writestr("buggy2.1.blend", b"scene")
            z.writestr("script.py", b"raise AssertionError")
        check_archive("demo/AtvBuggy", demo, "byte budget", ("--max-bytes", str(demo.stat().st_size)))
        scene = Path(check_archive("demo/AtvBuggy", demo))
        assert scene.read_bytes() == b"scene" and not (scene.parent / "script.py").exists()
        scene.write_bytes(b"other")
        check_archive("demo/AtvBuggy", demo, "extracted file changed")

        sample = cache / "cache" / "opendata" / "monster.tar.bz2"
        sample.parent.mkdir(parents=True)
        with tarfile.open(sample, "w:bz2") as tar:
            link = tarfile.TarInfo("file.blend")
            link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(link)
        check_archive("opendata/monster", sample, "special file")
        with tarfile.open(sample, "w:bz2") as tar:
            tar.addfile(tarfile.TarInfo("./monster/assets/file.blend"), io.BytesIO())
            file = tarfile.TarInfo("./monster/main.blend")
            file.size = 5
            tar.addfile(file, io.BytesIO(b"scene"))
        assert Path(check_archive("opendata/monster", sample)).read_bytes() == b"scene"
    print("corpus catalog CLI passed")


if __name__ == "__main__":
    main()
