"""Optional Cycles control for the default export and the --sample-clamp opt-in (hit-only fallback for these area
lights). Run python3 tests/glass_paths/clamp.py build/br."""
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import scene
from cycles_parity import Render
from glass_regenerate import blender, EXPORTER


def generate(root):
    import bpy
    import numpy as np

    # The index-matched slab eliminates Fresnel noise. One light sits between the
    # two faces (direct), or one/two sit beyond the far face (indirect).
    scene.blender_main("area_rect", None, None)
    s = bpy.context.scene
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
    bpy.data.materials["Glass"].node_tree.nodes["Glass BSDF"].inputs["IOR"].default_value = 1
    lamp = s.objects["Area"]
    lamp.data.energy = 240
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"
    x0, y0, x1, y1 = scene.rois("area_rect")["glass"]
    for case, y in (("inside", 0), ("behind", 2), ("pair", 2)):
        lamp.location = (0, y, 1)
        if case == "pair":
            other = lamp.copy()
            other.location.y += 0.1
            s.collection.objects.link(other)
        for cap in (0, 12):
            s.cycles.sample_clamp_indirect = cap
            stem = root / f"{case}-{cap}"
            bpy.ops.wm.save_as_mainfile(filepath=str(stem.with_suffix(".blend")))
            samples = []
            for seed in (101, 202):
                s.cycles.samples, s.cycles.seed = 32, seed
                s.render.filepath = f"{stem}-{seed}.exr"
                bpy.ops.render.render(write_still=True)
                image = bpy.data.images.load(s.render.filepath)
                px = np.array(image.pixels[:]).reshape(scene.H, scene.W, 4)[::-1, :, :3]
                samples.append(px[y0:y1, x0:x1].mean(axis=(0, 1)))
            assert np.allclose(*samples, atol=1e-4)
            np.savetxt(stem.with_suffix(".txt"), np.mean(samples, axis=0))


def check(exe):
    with tempfile.TemporaryDirectory() as tmp, Render(exe) as render:
        blender("--python", __file__, "--", tmp)
        x0, y0, x1, y1 = scene.rois("area_rect")["glass"]
        for case in ("inside", "behind", "pair"):
            for cap in (0, 12):
                stem = Path(tmp) / f"{case}-{cap}"
                target = stem.with_suffix(".br")
                ref = list(map(float, stem.with_suffix(".txt").read_text().split()))
                off = list(map(float, (Path(tmp) / f"{case}-0.txt").read_text().split()))
                for flags, want in (([], off), (["--sample-clamp"], ref)):
                    log = blender(str(stem.with_suffix(".blend")), "--python", str(EXPORTER), "--", str(target), *flags)
                    assert ("sample clamping is unsupported" in log) == (bool(cap) and not flags)
                    assert ("Sampled lights and volume scattering remain unclamped" in log) == bool(cap and flags)
                    pixels = render.file(target, scene.W, scene.H, 32, scene.DEPTH, 7)
                    roi = [pixels[(scene.H - 1 - y) * scene.W + x] for y in range(y0, y1) for x in range(x0, x1)]
                    got = [sum(c) / len(roi) for c in zip(*roi)]
                    assert max(abs(a - b) for a, b in zip(got, want)) < .01, (case, cap, flags, got, want)
                if cap and case != "inside":
                    assert abs(sum(ref) / 3 - cap * (2 if case == "pair" else 1)) < .01


if __name__ == "__main__":
    if "--" in sys.argv:
        generate(Path(sys.argv[-1]))
    else:
        check(sys.argv[1])
