# SPDX-License-Identifier: MIT
"""Public offline comparison, error handling and local report contracts."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
# The CLI under test runs as a renderer host whatever machine runs this test: on an Omarchy controller
# (kernel release *-omarchy) tools/corpus.py would otherwise refuse to render.
SITE = tempfile.mkdtemp(prefix="br-corpus-test-site-")
Path(SITE, "sitecustomize.py").write_text(
    "import platform\nplatform.release = lambda: '6.0-generic'\nplatform.node = lambda: 'corpus-test'\n")
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [SITE, os.environ.get("PYTHONPATH")])))


def run(cli, *args, code=0):
    result = subprocess.run([sys.executable, cli, *args], capture_output=True, text=True, env=ENV,
                            timeout=180 if "--ingest" in args else 20)
    assert result.returncode == code and "Traceback" not in result.stderr, result
    return result.stdout


def check_provenance(root):
    blender = shutil.which("blender")
    if not blender:
        print("skipping live dependency checks (Blender unavailable)")
        return
    base = [blender, "-b", "--factory-startup", "-Y", "--offline-mode", "--python-exit-code", "1"]
    assets = root / "assets"
    assets.mkdir()
    fixture = root / "paths.py"
    fixture.write_text("""
import bpy
from pathlib import Path
root = Path(__file__).parent
library = str(root / "copybuffer.blend")
mat = bpy.data.materials.new("Appended")
bpy.data.libraries.write(library, {mat})
bpy.data.materials.remove(mat)
def save(name):
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "assets" / (name + ".blend")), relative_remap=False)
save("plain")
image = bpy.data.images.new("External", 1, 1)
image.source, image.filepath, image.use_fake_user = "FILE", library, True
save("image")
with bpy.data.libraries.load(library, link=False) as (src, dst):
    dst.materials = ["Appended"]
bpy.data.objects["Cube"].data.materials.append(dst.materials[0])
save("both")
bpy.data.images.remove(image)
save("embedded")
scene = bpy.context.scene
strip = scene.sequence_editor_create().strips.new_image("Missing", str(root / "missing.png"), 1, 1)
scene.render.use_sequencer = False
save("disabled")
scene.render.use_sequencer = True
save("enabled")
scene.sequence_editor_clear()
cube = bpy.data.objects["Cube"]
cube.modifiers.new("Particles", "PARTICLE_SYSTEM")
cache = cube.particle_systems[0].point_cache
cache.use_disk_cache = False
save("memory")
cache.use_disk_cache = True
save("disk")
cache.use_disk_cache = False
other = cube.copy()
scene.collection.objects.link(other)
other.particle_systems[0].point_cache.use_disk_cache = False
save("shared_memory")
cache.use_disk_cache = True
save("mixed_cache")
cache.use_disk_cache = False
tree = bpy.data.materials.new("BakeTarget")
tree.use_nodes = True
cube.data.materials.append(tree)
nodes = tree.node_tree.nodes
target = nodes.new("ShaderNodeTexImage")
target.image = bpy.data.images.new("Target", 1, 1)
target.image.source, target.image.filepath = "FILE", "//missing-target.png"
save("unwired")
consumer = nodes.new("ShaderNodeTexImage")
consumer.image = target.image
tree.node_tree.links.new(consumer.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"])
save("wired")
bpy.ops.wm.read_factory_settings(use_empty=False)
domain = bpy.data.objects["Cube"].modifiers.new("Domain", "FLUID")
domain.fluid_type = "DOMAIN"
domain.domain_settings.cache_type = "MODULAR"
for name in ("cache_present", "cache_empty", "cache_escape"):
    domain.domain_settings.cache_directory = "//" + name
    save(name)

""")
    subprocess.run([*base, "-P", fixture], check=True, stdout=subprocess.DEVNULL, timeout=60)
    (root / "copybuffer.blend").unlink()
    for cache in ("cache_present", "cache_empty", "cache_escape"):
        (assets / cache).mkdir(exist_ok=True)
    (assets / "cache_present" / "data").mkdir(exist_ok=True)
    (assets / "cache_present" / "data/density_0001.uni").write_bytes(b"discovery only")
    (assets / "cache_escape" / "outside").symlink_to(fixture)
    for name in ("embedded", "both", "image", "disabled", "enabled", "memory", "disk",
                 "shared_memory", "mixed_cache", "unwired", "wired", "cache_present", "cache_empty", "cache_escape"):
        out = root / name
        subprocess.run([*base, "-P", ROOT / "tools/blender/corpus.py", "--",
                        assets / (name + ".blend"), out, "--root", assets, "--preflight"],
                       check=True, stdout=subprocess.DEVNULL, timeout=60)
        meta = json.loads((out / "metadata.json").read_text())
        if name in ("memory", "disabled", "shared_memory", "unwired", "cache_present"):
            assert meta["status"] == "ok", meta
        elif name in ("disk", "mixed_cache", "wired", "cache_empty"):
            assert meta["status"] == "missing_dependency", meta
        elif name == "embedded":
            assert meta["status"] == "ok" and "copybuffer.blend" in meta["provenance"], meta
        else:
            assert meta["status"] == "unsupported" and "escapes" in meta["detail"], meta


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        check_provenance(root)
        cli = ROOT / "tools/corpus.py"
        a, b = root / "a.pfm", root / "b.pfm"

        def write(path, value):
            path.write_bytes(b"PF\n2 1\n-1.0\n" + struct.pack("<6f", *([value] * 6)))

        write(a, 1)
        for value, code in ((1, 0), (1.21, 0), (1.23, 1), (0, 1), (-1, 1)):
            write(b, value)
            data = json.loads(run(cli, "compare", a, b, code=code))
            assert abs(data["rmse"] - abs(1-value)) < 1e-6 and data["within_limit"] == (code == 0)
            assert abs(data["bias"] - (value-1)) < 1e-6
        for invalid in (math.nan, math.inf, -math.inf):
            write(b, invalid)
            run(cli, "compare", a, b, code=2)
        for body in (a.read_bytes()[:-1], a.read_bytes() + b"x", b"PF\n999999 999999\n-1.0\n",
                     a.read_bytes().replace(b"2 1", b"1 2")):
            b.write_bytes(body)
            run(cli, "compare", a, b, code=2)
        run(cli, "run", "unknown", code=2)
        run(cli, "run", "--pilot", "--size", "1025", code=2)
        run(cli, "run", "--pilot", "--expanded", code=2)

        # An isolated checkout has no upstream assets. Seed one harmless config,
        # then request an uncached scene to exercise the no-network contract.
        cli = root / "tools/corpus.py"
        cli.parent.mkdir()
        for script in (ROOT / "tools").glob("*.py"):
            shutil.copyfile(script, cli.parent / script.name)
        (cli.parent / "blender").mkdir()
        for script in (ROOT / "tools/blender").glob("*.py"):
            shutil.copyfile(script, cli.parent / "blender" / script.name)
        lock = root / "corpus/sources.json"
        lock.parent.mkdir()
        data = json.loads((ROOT / "corpus/sources.json").read_text())
        name = "scenes/3-spheres/render.cfg"
        cfg = root / "build/corpus/cache/luxcore" / name
        cfg.parent.mkdir(parents=True)
        cfg.write_bytes(b"renderengine.type = <script>unsafe()</script>\nscene.file = scene.scn\n")
        blob = b"blob %d\0" % cfg.stat().st_size + cfg.read_bytes()
        data["families"]["luxcore"]["blobs"][name] = hashlib.sha1(blob).hexdigest()
        lock.write_text(json.dumps(data))
        shutil.copyfile(ROOT / "corpus/expanded.txt", lock.parent / "expanded.txt")
        out = run(cli, "preflight", "--expanded", code=1)
        expanded = json.loads((Path(out.splitlines()[0]) / "report.json").read_text())
        assert len({r["id"] for r in expanded["results"]}) == expanded["planned"] >= 100
        out = run(cli, "run", "luxcore/3-spheres/render.cfg", "blender/shader/blackbody",
                  "--backend", "cpu", "--backend", "cuda", code=1)
        folder = Path(out.splitlines()[0])
        assert folder.is_relative_to(root / "build/corpus/runs")
        report = json.loads((folder / "report.json").read_text())
        assert report["schema"] == 1 and report["planned"] == 4
        assert [r["status"] for r in report["results"]] == ["unsupported"]*2 + ["skipped"]*2
        assert all("metrics" not in r and r["replay"] for r in report["results"])
        html = (folder / "index.html").read_text()
        assert "&lt;script&gt;unsafe()" in html and "<script>unsafe()" not in html
        if (root / "assets/plain.blend").exists():
            scene = root / "build/corpus/cache/blender/bsdf/diffuse.blend"
            scene.parent.mkdir(parents=True, exist_ok=True)
            for fixture, code in (("plain", 0), ("image", 1)):
                shutil.copyfile(root / f"assets/{fixture}.blend", scene)
                blob = b"blob %d\0" % scene.stat().st_size + scene.read_bytes()
                data["families"]["blender"]["blobs"]["bsdf/diffuse.blend"] = hashlib.sha1(blob).hexdigest()
                lock.write_text(json.dumps(data))
                out = run(cli, "preflight", "blender/bsdf/diffuse", "--ingest", code=code)
                folder = Path(out.splitlines()[0])
                row, = json.loads((folder / "report.json").read_text())["results"]
                case = folder / row["folder"]
                assert "--ingest" in row["replay"]
                if code:
                    assert row["stage"] == "ingestion" and row["status"] == "error", row
                    assert not (case / "package").exists() and not (case / "cycles.pfm").exists()
                else:
                    proof = row["ingestion"]
                    assert proof["replay"] == "exact" and proof["rendering"] == "not claimed"
                    assert proof["blender"]["build_hash"] and proof["blender"]["build_platform"]
                    assert proof["source_sha256"] == hashlib.sha256(scene.read_bytes()).hexdigest()
                    assert (case / "package/source/bsdf/diffuse.blend").read_bytes() == scene.read_bytes()
                    assert "package/source/bsdf/diffuse.blend" in (case / "blender.log").read_text()
    print("corpus CLI, metrics and dashboard passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(SITE, ignore_errors=True)
