"""Regenerate the frozen Ray Portal parity cases (needs Blender; the ordinary test does not).

  python3 tests/scene_parity/regenerate.py

For every case in scene.py, builds the portal scene and its nonportal control, exports each with the public
tools/export_blender.py into tests/scene_parity/CASE-KIND.br, renders it with independent linear Cycles at two
seeds and freezes inner-ROI means in metrics.json with cycles_parity.provenance() of the generator and the
sha256 of each candidate .br,
after requiring the two seeds to agree within 0.01. It first requires the exporter to warn about a linked Ray Portal Direction and to
write a portal record for the portal scenes. Set BLENDER to choose Blender.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from cycles_parity import provenance  # noqa: E402

BLENDER = os.environ.get("BLENDER", "blender")
SIZE, DEPTH, SAMPLES, SEEDS = 64, 4, 256, (1, 2)
# [x0, y0, x1, y1) in top-down pixels, inside the portal in every case and clear of its edges.
ROIS = {"inner": [24, 24, 40, 40], "upper_left": [20, 20, 27, 27], "lower_right": [37, 37, 44, 44]}
KINDS = ("portal", "control")
RENDER = """
import bpy, json, sys
samples, seed, out = sys.argv[sys.argv.index("--") + 1:]
s = bpy.context.scene
s.cycles.device = "CPU"; s.cycles.samples = int(samples); s.cycles.seed = int(seed); s.cycles.sample_offset = 0
s.cycles.use_denoising = False; s.cycles.use_adaptive_sampling = False
s.cycles.max_bounces = %d; s.cycles.transparent_max_bounces = 8
s.view_settings.view_transform = "Standard"; s.view_settings.look = "None"
s.render.film_transparent = False
s.render.image_settings.file_format = "OPEN_EXR"; s.render.image_settings.color_depth = "32"
s.render.filepath = out + ".exr"
bpy.ops.render.render(write_still=True)
px = list(bpy.data.images.load(out + ".exr").pixels)
json.dump([px[i:i + 3] for i in range(0, len(px), 4)], open(out, "w"))
""" % DEPTH


def blender(*args):
    proc = subprocess.run([BLENDER, "-b", "--python-exit-code", "1", *map(str, args)], capture_output=True,
                          text=True)
    if proc.returncode:
        sys.exit(f"blender {' '.join(map(str, args))} exited {proc.returncode}:\n{proc.stderr[-600:]}")
    return proc.stderr


def build(case, kind, tmp):
    blend = tmp / f"{case}-{kind}.blend"
    blender("--factory-startup", "-P", HERE / "scene.py", "--", case, kind, blend)
    return blend


def export(blend, out):
    return blender(blend, "-P", ROOT / "tools/export_blender.py", "--", out)


def roi_means(pixels):
    """pixels: bottom row first, as read from the EXR; ROIs are top-down."""
    return {name: [sum(pixels[(SIZE - 1 - y) * SIZE + x][c] for y in range(y0, y1) for x in range(x0, x1))
                   / ((x1 - x0) * (y1 - y0)) for c in range(3)]
            for name, (x0, y0, x1, y1) in ROIS.items()}


def cases():
    import ast
    for node in ast.parse((HERE / "scene.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CASES":
            return [key.value for key in node.value.keys]


def main():
    names = cases()
    fixtures = {}
    with tempfile.TemporaryDirectory(prefix="br-scene-parity-") as tmp:
        tmp = Path(tmp)
        if "direction is linked" not in export(build(names[0], "direction", tmp), tmp / "direction.br").lower():
            sys.exit("exporter did not warn about a linked Ray Portal Direction")
        (tmp / "render.py").write_text(RENDER)
        for case in names:
            for kind in KINDS:
                blend, br = build(case, kind, tmp), HERE / f"{case}-{kind}.br"
                export(blend, br)
                portal = any(line.split()[5:6] == ["portal"] for line in br.read_text().splitlines()
                             if line.startswith("mat "))
                if portal != (kind == "portal"):
                    sys.exit(f"{br.name}: expected {'a' if kind == 'portal' else 'no'} portal material record")
                seeds = []
                for seed in SEEDS:
                    out = tmp / f"{case}-{kind}-{seed}.json"
                    blender(blend, "-P", tmp / "render.py", "--", SAMPLES, seed, out)
                    seeds.append(roi_means(json.loads(out.read_text())))
                spread = max(abs(a[name][c] - b[name][c]) for a, b in zip(seeds, seeds[1:]) for name in ROIS
                             for c in range(3))
                if spread > 0.01:
                    sys.exit(f"{case}/{kind}: Cycles seeds differ by {spread:.4f}; raise SAMPLES")
                fixtures[f"{case}/{kind}"] = {
                    "br_sha256": hashlib.sha256(br.read_bytes()).hexdigest(),
                    "rois": {name: [round(sum(s[name][c] for s in seeds) / len(seeds), 5) for c in range(3)]
                             for name in ROIS}}
    reference = provenance(HERE / "scene.py", frame=1, camera="cam", width=SIZE, height=SIZE, depth=DEPTH,
                           inputs=())
    metrics = {"reference": reference, "cycles_samples": SAMPLES, "seeds": list(SEEDS), "rois": ROIS,
               "fixtures": fixtures}
    (HERE / "metrics.json").write_text(json.dumps(metrics, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
