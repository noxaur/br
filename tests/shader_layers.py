"""Layered closures, dynamic glass and diffusion through Blender and the public CLI."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CAM = "camera 0 0 2 0 0 0 0 1 0 2\n"
PLANE = "tri m -5 -5 0 5 -5 0 5 5 0\ntri m -5 -5 0 5 5 0 -5 5 0\n"
BASE = """mat m 0 0 0
node m base color .25 .5 .75
node m white color 1 1 1
node m tint color .5 .75 1
node m x color 1 0 0
node m one value 1
node m zero value 0
node m r value .45
node m a value .9
node m rot value .25
node m eta value 1.45
node m matte closure_diffuse base
node m empty closure_empty
"""
WORLD = "world 1 1 1\n"


def mean(pixels):
    return tuple(sum(c)/len(pixels) for c in zip(*pixels))


def compare(name, got, expected, limit):
    delta = max(abs(a-b) for a, b in zip(got, expected))
    if not math.isfinite(delta) or delta > limit:
        raise AssertionError(f"{name} got {got}, expected {expected} within {limit}")
    return delta


def public(render, folder, seed):
    from water_paths import box, interior

    def run(name, body, *, lights=WORLD, geometry=PLANE, samples=512):
        path = folder / f"{name}.br"
        path.write_text(CAM+lights+body+"\n"+geometry)
        return mean(render.file(path, 8, 8, samples, 5, seed))

    def surface(name, op, *, nodes="", **kwargs):
        return run(name, BASE+nodes+"node m root closure_"+op+"\nbind m surface root", **kwargs)

    # The standalone constant record and the graph using the same material
    # must agree even when the IOR and roughness vary across test runs.
    rng = random.Random(seed)
    for i in range(3):
        eta, rough = rng.uniform(1.15, 2.4), rng.uniform(.32, .96)
        expected = run(f"plain-{i}", f"mat m .25 .5 .75 glass {eta} roughness {rough} multiscatter")
        got = surface(f"multi-{i}", "glass_multi base ior rough",
                      nodes=f"node m ior value {eta}\nnode m rough value {rough}\n")
        compare(f"multi-{i}", got, expected, .0002)
    compare("transmission", surface("transmit", "transmission base eta zero"),
            run("smooth", "mat m .25 .5 .75 glass 1.45 principled"), .0002)
    compare("disabled", surface("disabled", "coat matte tint zero r eta"), (.25, .5, .75), .0002)
    # Independent coat tint and IOR attenuate emission even when the
    # underlying emitter is shared and also added uncoated.
    nodes = """node m light closure_emission white one
node m coated closure_coat light tint one zero eta
"""
    f = ((1.45-1)/(1.45+1))**2
    got = surface("shared", "add coated light", nodes=nodes, lights="world 0 0 0\n")
    compare("shared", got, [1+c*(1-f) for c in (.5, .75, 1)], .0003)
    light = "sun .6 0 .8 0 1 1 1\n"
    along, across = [surface("aniso-"+rot, f"anisotropic base one r a {rot} x", lights=light)
                     for rot in ("zero", "rot")]
    if min(along) < 5*max(across) or min(across) <= 0:
        raise AssertionError(f"missing rotated highlight {along}, {across}")
    isotropic = surface("iso", "anisotropic base one r zero rot x", lights=light)
    compare("isotropic", isotropic, run("metal", "mat m .25 .5 .75 principled 1 .45", lights=light), .0001)
    cloth = surface("cloth", "sheen empty tint one r", lights=light)
    if not 0 < cloth[0] < cloth[1] < cloth[2]:
        raise AssertionError(f"untinted sheen {cloth}")
    scale = "node m scale value .25\n"
    compare("uniform diffusion", surface("diffusion", "subsurface base scale white", nodes=scale),
            (.25, .5, .75), .006)
    # A small point source makes the sampled diffusion radius observable.
    point = "point 0 0 .15 .1 .1 .1\n"
    spread = surface("spread", "subsurface white scale x", nodes=scale, lights=point)
    if spread[0] >= .65*spread[1] or abs(spread[1]-spread[2]) > .02:
        raise AssertionError(f"expected red diffusion only, got {spread}")
    lo, hi = (-4, -4, -1), (4, 4, 0)
    geometry = "\n".join(box("m", lo, hi))+"\n"
    volume = interior(lo, hi, (.2, .5, .8))+"\nboundary m 1\n"
    got = surface("interior", "glass_medium white one zero", nodes=volume, geometry=geometry)
    compare("interior absorption", got, [math.exp(-v) for v in (.2, .5, .8)], .0004)
    for i, op in enumerate(("coat matte base r eta", "sheen matte one r r", "anisotropic base zero r a rot one",
                            "subsurface base white x", "glass_multi base eta zero missing")):
        scene = CAM+BASE+"node m bad closure_"+op+"\nbind m surface bad\n"+PLANE
        (folder / f"reject-{i}.br").write_text(scene)
        render.reject(scene, 1, 1, 1, 1, seed)
    print(f"layered shader public controls passed at seed {seed}")


STANDALONE = {"glossy": "BsdfAnisotropic", "cloth": "BsdfSheen", "sss": "SubsurfaceScattering"}
CASES = ("metal", "coat-sheen", "transmission", "mixed-glass", "diffusion", "alpha", "interior", *STANDALONE)


def create(folder, seed):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = sc.render.resolution_y = 12
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
    sc.cycles.samples, sc.cycles.seed = 1024, seed
    sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.blur_glossy = 0
    sc.world = bpy.data.worlds.new("White")
    sc.world.color = (1, 1, 1)
    bpy.ops.object.camera_add(location=(0, 0, 3))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 120
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    obj.scale = (10, 10, .5)
    mat = bpy.data.materials.new("Layers")
    mat.use_nodes = True
    obj.data.materials.append(mat)
    tree = mat.node_tree
    new, link = tree.nodes.new, tree.links.new
    for name in CASES:
        tree.nodes.clear()
        out = new("ShaderNodeOutputMaterial")
        node = new("ShaderNodeBsdfPrincipled")
        root = node.outputs[0]
        inputs = node.inputs
        inputs["Base Color"].default_value = (.25, .5, .75, 1)
        inputs["Roughness"].default_value = .32
        if name == "metal":
            inputs["Metallic"].default_value = 1
            inputs["Anisotropic"].default_value = .65
            inputs["Anisotropic Rotation"].default_value = .125
        if name == "coat-sheen":
            inputs["Sheen Weight"].default_value = .3
            inputs["Coat Weight"].default_value = .4
            inputs["Coat Tint"].default_value = (.6, .8, 1, 1)
            inputs["Emission Color"].default_value = (.15, .2, .3, 1)
            inputs["Emission Strength"].default_value = .5
        if name == "transmission":
            value = new("ShaderNodeValue")
            value.outputs[0].default_value = .55
            link(value.outputs[0], inputs["Transmission Weight"])
        if name in ("mixed-glass", "interior"):
            glass = new("ShaderNodeBsdfGlass")
            glass.distribution = "MULTI_GGX"
            glass.inputs["Roughness"].default_value = .55 if name == "mixed-glass" else 0
            glass.inputs["Color"].default_value = (.75, .85, .95, 1)
            if name == "mixed-glass":
                # Vary both table axes at each hit, including the far side.
                xyz = new("ShaderNodeSeparateXYZ")
                link(new("ShaderNodeNewGeometry").outputs["Position"], xyz.inputs[0])
                for lane, key, bias in ((0, "Roughness", .55), (1, "IOR", 1.6)):
                    add = new("ShaderNodeMath")
                    add.operation = "ADD"
                    link(xyz.outputs[lane], add.inputs[0])
                    add.inputs[1].default_value = bias
                    link(add.outputs[0], glass.inputs[key])
            mix = new("ShaderNodeMixShader")
            mix.inputs[0].default_value = .65
            link(node.outputs[0], mix.inputs[1])
            link(glass.outputs[0], mix.inputs[2])
            root = mix.outputs[0]
            if name == "interior":
                volume = new("ShaderNodeVolumeAbsorption")
                volume.inputs["Density"].default_value = .7
                volume.inputs["Color"].default_value = (.1, .45, .8, 1)
                link(volume.outputs[0], out.inputs["Volume"])
        if name == "diffusion":
            inputs["Subsurface Weight"].default_value = .5
        if name == "alpha":
            inputs["Alpha"].default_value = .35
        if name in STANDALONE:
            standalone = new("ShaderNode" + STANDALONE[name])
            standalone.inputs["Color"].default_value = (.25, .5, .75, 1)
            if name == "glossy":
                standalone.inputs["Anisotropy"].default_value = .4
                standalone.inputs["Roughness"].default_value = .25
            if name == "cloth":
                standalone.inputs["Roughness"].default_value = .5
            root = standalone.outputs[0]
        link(root, out.inputs["Surface"])
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{name}.blend"))
        sc.render.filepath = str(folder / f"{name}.exr")
        bpy.ops.render.render(write_still=True)
        px = list(bpy.data.images.load(sc.render.filepath, check_existing=False).pixels)
        (folder / f"{name}.json").write_text(json.dumps([px[i:i+3] for i in range(0, len(px), 4)]))


def live(render, folder, args):
    from portal_mirror import export
    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    (folder / "cycles.log").write_text(proc.stdout+proc.stderr)
    if proc.returncode:
        raise AssertionError(proc.stdout[-1000:]+proc.stderr[-1000:])
    failures = []
    for name in CASES:
        path = folder / f"{name}.br"
        code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py", folder / f"{name}.blend", path)
        (folder / f"{name}.log").write_text(log)
        if code or warnings or " surface " not in path.read_text():
            raise AssertionError(warnings or log[-1000:])
        ref = json.loads((folder / f"{name}.json").read_text())
        got = render.file(path, 12, 12, 1024, 12, args.seed)
        delta = max(abs(a-b) for a, b in zip(mean(got), mean(ref)))
        rmse = math.sqrt(sum((x-y)**2 for a, b in zip(got, ref, strict=True)
                             for x, y in zip(a, b, strict=True)) / (12*12*3))
        print(f"{name} Cycles max channel mean error {delta:.6f}, linear RGB RMSE {rmse:.6f}", flush=True)
        if min(mean(ref)) <= 0 or delta > .015 or rmse > .035:
            failures.append(f"{name} got {mean(got)} vs Cycles {mean(ref)}")
    if failures:
        raise AssertionError("\n".join(failures))


def main():
    from cycles_parity import Render
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--seed", type=int, default=1951)
    parser.add_argument("--blender", default=os.getenv("BLENDER", "blender"))
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = parser.parse_args()
    with Render(args.exe) as render, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            public(render, folder, args.seed)
            if args.blender != "none":
                live(render, folder, args)
        except Exception as error:
            args.artifacts.mkdir(parents=True, exist_ok=True)
            from saved_artifacts import failure_dir
            dst = failure_dir(args.artifacts, f"shader-layers-{args.seed}-")
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed), "--blender",
                                 args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"shader_layers: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
