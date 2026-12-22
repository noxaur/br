"""Replay the pinned finite area emitter with and without Blender's texture cache.

python3 tests/area_texture.py build/br path/to/image_mipmap_area_light.blend build/area-replay
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "image_mipmap_area_light.blend": "56595385967bd398c186e4fb51341e65f4269a3632e3513267fc14576d4750b5",
    "textures/mip_debug.tx": "3c3d9bf5a4c257eeb884e84320fefd3bc3181ce47ed78a6b0e0ec4236ef12503",
}


def reference():
    import bpy
    sys.path.insert(0, str(ROOT / "tools/blender"))
    import corpus
    source, out, seed, size, cache = sys.argv[sys.argv.index("--")+1:]
    bpy.ops.wm.open_mainfile(filepath=source, load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    args = argparse.Namespace(out=Path(out), size=int(size), seed=int(seed), spp=32, depth=9,
                              mutation="none", mutation_seed=None, aux=False)
    meta = {}
    corpus.configure(scene, args, meta)
    scene.render.use_texture_cache = cache == "on"
    corpus.export(args)
    corpus.cycles(scene, args, meta)


def main():
    sys.path.insert(0, str(ROOT / "tools"))
    from corpus_images import compare
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--blender", default="blender")
    p.add_argument("--seed", type=int, default=237)
    a = p.parse_args()
    scene = a.scene.resolve(strict=True)
    for name, digest in INPUTS.items():
        path = scene if name.endswith(".blend") else scene.parent / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"expected pinned input {name}")
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError(f"choose an empty replay directory, got {a.out}")
    replay = [sys.executable, str(Path(__file__).resolve()), str(a.exe.resolve()), str(scene),
              str(a.out.with_name(a.out.name + "-repeat")), "--blender", a.blender, "--seed", str(a.seed)]
    (a.out / "replay.txt").write_text(shlex.join(replay) + "\n")
    for size, cache in ((64, "off"), (64, "on"), (32, "on"), (128, "on")):
        folder = (a.out / f"{size}-{cache}").resolve()
        folder.mkdir()
        with (folder / "blender.log").open("w") as log:
            subprocess.run([a.blender, "-b", "--factory-startup", "--disable-autoexec", "--offline-mode",
                            "-t", "4", "--python-exit-code", "1", "-P", __file__, "--", scene, folder,
                            str(a.seed), str(size), cache], stdout=log, stderr=subprocess.STDOUT, check=True)
        issues = json.loads((folder / "compatibility.json").read_text())["issues"]
        if any(i["status"] in {"warning", "unsupported"} for i in issues):
            raise AssertionError(issues)
        subprocess.run([a.exe, folder / "scene.br", folder / "br.pfm", str(size), str(size),
                        "32", "9", str(a.seed)], check=True)
        result = compare(folder / "cycles.pfm", folder / "br.pfm")
        (folder / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
        print(folder.name, result, flush=True)
        if not result["within_limit"] or result["reference_rms"] < .5 or abs(result["bias"]) > .015:
            raise AssertionError(folder)


if __name__ == "__main__":
    reference() if "bpy" in sys.modules else main()
