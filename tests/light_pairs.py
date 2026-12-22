"""Isolate spread, MIS, spotlights and Filter Glossy on pinned Cycles inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "ellipse_light_spread": "df62f531d53dde505c1112cf9ced32404f2658b4ef277fe0e7b5ae25fa4982f2",
    "light_path_ray_depth": "c254087a0f02b3bb35c4257d05f989eae6a75149be88c5c8627e87c92b51313c",
}


def generate(args):
    import bpy
    bridge = runpy.run_path(str(ROOT / "tools/blender/corpus.py"))
    source = args.source
    assert hashlib.sha256(source.read_bytes()).hexdigest() == INPUTS[source.stem]
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    lamps = sorted((o for o in scene.objects if o.type == "LIGHT"), key=lambda o: o.name)
    root = args.out
    args.size, args.depth, args.mutation, args.mutation_seed, args.aux = 64, 9, "none", None, False

    def record(name):
        args.out = root / name
        args.out.mkdir(parents=True)
        meta = dict(mutations=[], transparent=scene.render.film_transparent)
        bridge["configure"](scene, args, meta)
        bridge["export"](args)
        bridge["cycles"](scene, args, meta)
        (args.out / "settings.json").write_text(json.dumps(meta))

    record("original")
    if source.stem == "ellipse_light_spread":
        assert len(lamps) == 4
        for i, lamp in enumerate(lamps):
            for ob in lamps:
                ob.hide_render = ob != lamp
            for mis in (True, False):
                lamp.data.cycles.use_multiple_importance_sampling = mis
                record(f"lamp-{i}-mis-{int(mis)}")
    else:
        spots = [ob for ob in lamps if ob.data.type == "SPOT"]
        assert len(spots) == 2
        for glossy in (1, 0):
            scene.cycles.blur_glossy = glossy
            for mask in range(4):
                for i, ob in enumerate(spots):
                    ob.hide_render = not mask & (1 << i)
                record(f"filter-{glossy}-spots-{mask}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=237)
    parser.add_argument("--spp", type=int, default=256)
    if "bpy" in sys.modules:
        return generate(parser.parse_args(sys.argv[sys.argv.index("--")+1:]))
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "tools"))
    from corpus_images import compare
    args.out = args.out.resolve()
    subprocess.run(["blender", "-b", "--factory-startup", "--disable-autoexec", "--offline-mode",
                    "-t", "2", "--python-exit-code", "1", "-P", __file__, "--", args.exe,
                    args.source.resolve(), args.out, "--seed", str(args.seed), "--spp", str(args.spp)], check=True)
    for path in sorted(args.out.glob("*/settings.json")):
        info = json.loads(path.read_text())
        folder = path.parent
        flags = ["--transparent"] if info["transparent"] else []
        subprocess.run([args.exe, *flags, folder/"scene.br", folder/"br.pfm", "64", "64",
                        str(args.spp), "9", str(args.seed)], check=True)
        result = compare(folder/"cycles.pfm", folder/"br.pfm")
        (folder/"metrics.json").write_text(json.dumps(result))
        print(folder.name, *(f"{key}={result[key]:.6f}" for key in ("rmse", "limit", "bias")), flush=True)


if __name__ == "__main__":
    main()
