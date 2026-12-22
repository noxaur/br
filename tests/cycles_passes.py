# SPDX-License-Identifier: MIT
"""Depth and Normal passes against live Cycles 5.3, through the public exporter and CLI.

A tilted floor, a smooth sphere and two partly transparent quads, one on each side of the view layer's
Alpha Threshold, are rendered by Cycles with its Z and Normal passes and exported to br, which renders
`--pass depth` and `--pass normal`. Cycles writes depth from the first sample (kernel/film/data_passes.h
camera_z_depth with film_overwrite_pass_float) and averages normals over all samples; data passes skip a
surface whose transparency is at least the threshold. Pixels on an edge depend on where each renderer's
first sample lands, so depth is compared where Cycles' pixel and its neighbours agree to 1%, and the
count of other pixels is bounded.

  python3 tests/cycles_passes.py build/br [--blender blender] [--seed N] [--keep DIR]
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZE = 48
SPP = 64


def build(folder, threshold):
    import bpy
    import OpenImageIO as oiio
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.device, cy.samples, cy.seed = "CPU", SPP, 7
    cy.use_denoising = cy.use_adaptive_sampling = False
    cy.pixel_filter_type = "BOX"
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    layer = bpy.context.view_layer
    layer.use_pass_z = layer.use_pass_normal = True
    layer.pass_alpha_threshold = threshold
    scene.world = bpy.data.worlds.new("World")
    scene.world.color = (.2, .2, .2)
    bpy.ops.object.camera_add(location=(0, -5, 3), rotation=(math.radians(60), 0, 0))
    scene.camera = bpy.context.object

    def material(name, transparency):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        if transparency:
            mix = tree.nodes.new("ShaderNodeMixShader")
            mix.inputs[0].default_value = transparency
            tree.links.new(diffuse.outputs[0], mix.inputs[1])
            tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[2])
            tree.links.new(mix.outputs[0], out.inputs["Surface"])
        else:
            tree.links.new(diffuse.outputs[0], out.inputs["Surface"])
        return mat

    bpy.ops.mesh.primitive_plane_add(size=8, rotation=(.15, -.1, 0))
    bpy.context.object.data.materials.append(material("floor", 0))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.9, location=(-.9, .4, .9), segments=48, ring_count=24)
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(material("ball", 0))
    for x, transparency in ((.9, .3), (1.3, .7)):
        bpy.ops.mesh.primitive_plane_add(size=.9, location=(x, -1.2 + .2 * x, 1.1), rotation=(1.2, 0, .3))
        bpy.context.object.data.materials.append(material("veil%g" % transparency, transparency))
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "scene.blend"))
    # Blender 5.3 selects a multilayer OpenEXR by media type, which leaves it the only format.
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(folder / "cycles.exr")
    bpy.ops.render.render(write_still=True)
    # Blender 5.3 writes each pass as its own part of the file.
    parts = {}
    first = oiio.ImageBuf(str(folder / "cycles.exr"))
    for index in range(first.nsubimages):
        part = oiio.ImageBuf(str(folder / "cycles.exr"), index, 0)
        names = list(part.spec().channelnames)
        rows = part.get_pixels(oiio.FLOAT).reshape(SIZE, SIZE, len(names))[::-1]  # bottom row first, as PFM
        for k, name in enumerate(names):
            parts[name] = rows[:, :, k]

    def channel(suffix):
        name, = [name for name in parts if name.endswith(suffix)]
        return [float(v) for v in parts[name].ravel()]

    result = {"depth": channel("Depth.Z"),
              "normal": list(zip(channel("Normal.X"), channel("Normal.Y"), channel("Normal.Z")))}
    (folder / "cycles.json").write_text(json.dumps(result))


def read_pfm(path):
    sys.path.insert(0, str(HERE))
    from cycles_parity import read_pfm as read
    return read(path, SIZE, SIZE)


def check(exe, blender, exporter, folder, threshold, seed):
    failures = []
    made = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--",
                           "build", str(folder), str(threshold)], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=1800)
    if made.returncode:
        return ["threshold %g: the Cycles scene failed: %s" % (threshold, (made.stdout + made.stderr)[-800:])]
    scene = folder / "scene.br"
    log = subprocess.run([blender, "-b", str(folder / "scene.blend"), "--python-exit-code", "1", "-P", exporter,
                          "--", str(scene)], check=True, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         timeout=1800).stderr
    warnings = [line for line in log.splitlines() if "export_blender: warning:" in line]
    if warnings:
        failures.append("threshold %g: unexpected warnings %s" % (threshold, warnings))
    cycles = json.loads((folder / "cycles.json").read_text())
    if threshold == .5:
        # Cross-check the corpus reader against the independent OpenImageIO
        # extraction above, using the same Cycles sample pattern.
        aux = Path(tempfile.mkdtemp(dir=folder, prefix="aux-"))
        result = subprocess.run([
            blender, "-b", "--factory-startup", "--disable-autoexec", "--offline-mode",
            "--python-exit-code", "1", "-P", str(ROOT / "tools/blender/corpus.py"), "--",
            str(folder / "scene.blend"), str(aux), "--root", str(folder), "--aux",
            "--size", str(SIZE), "--spp", str(SPP), "--seed", "7"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800)
        if result.returncode or not (aux / "cycles-depth.pfm").is_file():
            failures.append("corpus --aux failed: " + (result.stdout + result.stderr)[-1200:])
        else:
            for name in ("depth", "normal"):
                pixels = read_pfm(aux / f"cycles-{name}.pfm")
                expected = cycles[name]
                if name == "depth":
                    expected = [(v if v < 1e10 else 0.,) * 3 for v in expected]
                error = max(abs(a-b) for p, q in zip(pixels, expected) for a, b in zip(p, q))
                if error > 1e-5:
                    failures.append(f"corpus --aux {name} differs from Cycles by {error}")
    got = {}
    for name in ("depth", "normal"):
        frame = folder / ("%s.pfm" % name)
        subprocess.run([exe, "--pass", name, str(scene), str(frame), str(SIZE), str(SIZE), str(SPP), "4", str(seed)],
                       check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
        got[name] = read_pfm(frame)
    depth = cycles["depth"]
    interior = edges = 0
    veiled = []
    for y in range(SIZE):
        for x in range(SIZE):
            i = y * SIZE + x
            near = [depth[j * SIZE + k] for j in (y - 1, y, y + 1) for k in (x - 1, x, x + 1)
                    if 0 <= j < SIZE and 0 <= k < SIZE]
            want = depth[i]
            if want > 1e9:  # the world: Cycles writes the far value, br zero
                want = 0.
                near = [0. if v > 1e9 else v for v in near]
            smooth = all(abs(v - want) <= .01 * max(abs(want), 1e-6) for v in near)
            have = got["depth"][i][0]
            # The first samples of the two renderers land at different points of the pixel, which reaches
            # halfway to each neighbour: br's depth must lie within the range Cycles shows around it.
            lo, hi = min(near), max(near)
            # Ray length instead of camera z would be off by percents across this view.
            slack = 6e-3 * max(abs(want), 1.)
            inside = lo - slack <= have <= hi + slack
            if smooth:
                interior += 1
                if not inside:
                    failures.append("threshold %g: depth at (%d, %d) is %.5g, Cycles %.5g to %.5g" % (
                        threshold, x, y, have, lo, hi))
            elif not inside:
                edges += 1
            n, m = got["normal"][i], cycles["normal"][i]
            length = math.sqrt(sum(v * v for v in m))
            if abs(length - 1) > .02:
                # Behind a surface below the threshold only samples that pass it write a normal, and on an
                # edge the samples split between surfaces, so both renderers average a random share of the
                # samples: compare the mean over these pixels, not each pixel.
                veiled.append((math.sqrt(sum(v * v for v in n)), length))
                continue
            # Averages over different samples agree within the edge coverage noise; inside a surface exactly.
            tol = 2e-3 if smooth else .5
            if max(abs(a - b) for a, b in zip(n, m)) > tol:
                failures.append("threshold %g: normal at (%d, %d) is %s, Cycles %s" % (
                    threshold, x, y, tuple(round(v, 4) for v in n), tuple(round(v, 4) for v in m)))
    if veiled:
        have, want = (sum(v[k] for v in veiled) / len(veiled) for k in (0, 1))
        print("threshold %g: %d veiled pixels, mean normal length br %.4f, Cycles %.4f" % (
            threshold, len(veiled), have, want))
        if abs(have - want) > .04:
            failures.append("threshold %g: veiled mean normal length br %.4f, Cycles %.4f" % (threshold, have, want))
    # Where a veil below the threshold decides the first sample at random, br can pick the farther surface
    # while all of Cycles' neighbours picked the nearer one.
    if edges > .03 * SIZE * SIZE:
        failures.append("threshold %g: %d pixels have a depth outside Cycles' neighbourhood, more than 3%%" % (
            threshold, edges))
    print("threshold %g: %d interior pixels compared, %d other pixels outside Cycles' neighbourhood depth" % (
        threshold, interior, edges))
    # The reference uses seed 7. Check the explicit Cycles sampler separately
    # from the independent-seed comparisons above, including veiled pixels.
    aligned = folder / "aligned.br"
    source = scene.read_text()
    if "sampler cycles_5_3_box" not in source:
        source += "\nsampler cycles_5_3_box\n"
    aligned.write_text(source)
    frame = folder / "aligned.pfm"
    subprocess.run([exe, "--pass", "normal", str(aligned), str(frame), str(SIZE), str(SIZE),
                    str(SPP), "4", "7"], check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    values = read_pfm(frame)
    error = math.sqrt(sum((a-b)**2 for p, q in zip(values, cycles["normal"])
                          for a, b in zip(p, q)) / (3*SIZE*SIZE))
    print(f"threshold {threshold:g}: matched-seed normal RMSE {error:.6g}")
    if error > .002:
        failures.append(f"threshold {threshold:g}: matched-seed normal RMSE {error:.6g}")
    return failures[:12]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("exe")
    p.add_argument("--blender", default="blender")
    p.add_argument("--exporter", default=str(ROOT / "tools/export_blender.py"))
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--keep", type=Path)
    args = p.parse_args()
    if not shutil.which(args.blender):
        print("cycles_passes: skipped (Blender unavailable)")
        return 0
    root = args.keep or Path(tempfile.mkdtemp(prefix="br-cycles-passes-"))
    failures = []
    try:
        # Below 0.3 both veils pass; between, only the 0.7 veil does; the default 0.5 is in between.
        for threshold in (.5, .2, .8):
            folder = root / ("threshold-%g" % threshold)
            folder.mkdir(parents=True, exist_ok=True)
            failures += check(args.exe, args.blender, args.exporter, folder, threshold, args.seed)
    finally:
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)
    for failure in failures:
        print("FAIL", failure)
    print("cycles_passes %s: %s" % (args.exe, "FAIL" if failures else "ok"))
    return 1 if failures else 0


if __name__ == "__main__":
    if "--" in sys.argv and sys.argv[sys.argv.index("--") + 1:][:1] == ["build"]:
        rest = sys.argv[sys.argv.index("--") + 2:]
        build(Path(rest[0]), float(rest[1]))
    else:
        sys.exit(main())
