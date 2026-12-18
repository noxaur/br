"""Adaptive subdivision against live Cycles: the exported triangle edges must match its dicing.

Every case draws the diced wireframe as emission, so a wrong split moves bright lines.
A control export with another dicing rate must fail the same comparison.
"""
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
N, SPP = 96, 64
SHAPES = {
    "plane": ([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)]),
    "grid": ([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)], [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]),
    # A pentagon with a triangle and a quad on two of its edges.
    "ngons": ([(.9, 0), (.28, .86), (-.73, .53), (-.73, -.53), (.28, -.86), (1.3, 1.1), (1.2, -1.2), (1.8, -.2)],
              [(0, 1, 2, 3, 4), (0, 5, 1), (4, 6, 7, 0)]),
}
FIXED = [
    dict(shape="plane", kind="CATMULL_CLARK", space="PIXEL", offscreen=1, dicer="PERSP"),
    dict(shape="plane", kind="CATMULL_CLARK", space="PIXEL", offscreen=4, dicer="PERSP"),
    dict(shape="grid", kind="CATMULL_CLARK", space="PIXEL", offscreen=1, dicer="PERSP"),
    dict(shape="ngons", kind="CATMULL_CLARK", space="PIXEL", offscreen=2, dicer="PERSP"),
    dict(shape="ngons", kind="SIMPLE", space="OBJECT", offscreen=1, dicer="PERSP"),
    dict(shape="plane", kind="CATMULL_CLARK", space="PIXEL", offscreen=3, dicer="ORTHO"),
    dict(shape="grid", kind="SIMPLE", space="PIXEL", offscreen=1, dicer="SCENE"),
]
CORPUS = [("dicing_camera", 32, 237), ("dicing_camera", 128, 5731),
          ("offscreen_dicing", 32, 237), ("offscreen_dicing", 128, 5731)]


def make_case(seed, index):
    rng = random.Random(f"dicing-{seed}-{index}")
    spec = dict(FIXED[index]) if index < len(FIXED) else dict(
        shape=rng.choice(sorted(SHAPES)), kind=rng.choice(["CATMULL_CLARK", "SIMPLE"]),
        space=rng.choice(["PIXEL", "PIXEL", "OBJECT"]), offscreen=rng.choice([1, 2, 4, 8]),
        dicer=rng.choice(["PERSP", "PERSP", "ORTHO", "SCENE"]))
    turn = rng.uniform(0, 2 * math.pi)
    spec.update(
        seed=seed, index=index, jitter=[rng.uniform(-.12, .12) for _ in range(27)],
        eye=[2.6 * math.cos(turn), 2.6 * math.sin(turn), rng.uniform(1.6, 2.6)], lens=rng.uniform(28, 45),
        dicer_eye=[rng.uniform(-2.5, 2.5), rng.uniform(-2.5, 2.5), rng.uniform(.5, 1.6)],
        dicer_target=[rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), 0], dicer_lens=rng.uniform(24, 60),
        ortho_scale=rng.uniform(1.2, 3), rate=rng.uniform(5, 10), pixel_size=rng.uniform(.8, 1.6),
        edge_length=rng.uniform(.03, .06), max_level=rng.choice([12, 12, 3]),
        height=rng.uniform(.05, .2), noise=rng.uniform(2, 6), wire=rng.uniform(.7, 1.2),
        # Cycles dices undisplaced meshes too, and modifiers before the subdivision shape its base mesh.
        displaced=index % 4 != 3, twist=rng.uniform(.3, .9) if index % 3 == 2 else 0)
    return spec


def create(spec_path):
    """Runs inside Blender: build the case, save it and a control, render the Cycles reference."""
    import bmesh
    import bpy
    from mathutils import Vector
    spec = json.loads(Path(spec_path).read_text())
    folder = Path(spec_path).parent
    scene = bpy.context.scene
    scene.world = None
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)

    def aim(camera, eye, target):
        camera.location = eye
        camera.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()

    aim(scene.camera, spec["eye"], (0, 0, 0))
    scene.camera.data.lens, scene.camera.data.sensor_width = spec["lens"], 36
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = N
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.seed, scene.cycles.samples = spec["seed"] % 100000, SPP
    scene.cycles.dicing_rate, scene.cycles.offscreen_dicing_scale = spec["rate"], spec["offscreen"]
    scene.cycles.max_subdivisions = spec["max_level"]
    if spec["dicer"] != "SCENE":
        data = bpy.data.cameras.new("dicer")
        data.type, data.lens, data.ortho_scale = spec["dicer"], spec["dicer_lens"], spec["ortho_scale"]
        dicer = bpy.data.objects.new("dicer", data)
        scene.collection.objects.link(dicer)
        aim(dicer, spec["dicer_eye"], spec["dicer_target"])
        scene.cycles.dicing_camera = dicer

    points, faces = SHAPES[spec["shape"]]
    jitter = iter(spec["jitter"])
    mesh = bpy.data.meshes.new("surface")
    bm = bmesh.new()
    verts = [bm.verts.new((x + next(jitter), y + next(jitter), next(jitter))) for x, y in points]
    for face in faces:
        bm.faces.new([verts[i] for i in face])
    bm.to_mesh(mesh)
    bm.free()
    mesh.uv_layers.new(name="UVMap")
    surface = bpy.data.objects.new("surface", mesh)
    scene.collection.objects.link(surface)
    if spec["twist"]:
        bend = surface.modifiers.new("Twist", "SIMPLE_DEFORM")
        bend.deform_method, bend.deform_axis, bend.angle = "TWIST", "X", spec["twist"]
    mod = surface.modifiers.new("Subdivision", "SUBSURF")
    mod.subdivision_type, mod.use_adaptive_subdivision = spec["kind"], True
    mod.adaptive_space, mod.adaptive_pixel_size = spec["space"], spec["pixel_size"]
    mod.adaptive_object_edge_length = spec["edge_length"]

    mat = bpy.data.materials.new("wire")
    mat.use_nodes = True
    mat.displacement_method = "DISPLACEMENT"
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    wire = tree.nodes.new("ShaderNodeWireframe")
    wire.use_pixel_size = True
    wire.inputs["Size"].default_value = spec["wire"]
    glow = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(wire.outputs[0], glow.inputs["Color"])
    tree.links.new(glow.outputs[0], out.inputs["Surface"])
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = spec["noise"]
    height = tree.nodes.new("ShaderNodeDisplacement")
    height.inputs["Midlevel"].default_value = 0
    height.inputs["Scale"].default_value = spec["height"]
    tree.links.new(noise.outputs["Fac"], height.inputs["Height"])
    if spec["displaced"]:
        tree.links.new(height.outputs[0], out.inputs["Displacement"])
    else:
        # Smooth faces keep the limit normals: colour the lines with them.
        for polygon in mesh.polygons:
            polygon.use_smooth = True
        shade = tree.nodes.new("ShaderNodeVectorMath")
        shade.operation = "MULTIPLY_ADD"
        shade.inputs[1].default_value = shade.inputs[2].default_value = (.5, .5, .5)
        tree.links.new(tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], shade.inputs[0])
        tint = tree.nodes.new("ShaderNodeVectorMath")
        tint.operation = "SCALE"
        tree.links.new(shade.outputs[0], tint.inputs[0])
        tree.links.new(wire.outputs[0], tint.inputs["Scale"])
        tree.links.new(tint.outputs[0], glow.inputs["Color"])
    mesh.materials.append(mat)

    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "case.blend"))
    r.filepath = str(folder / "cycles.exr")
    bpy.ops.render.render(write_still=True)
    data = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
    (folder / "cycles.json").write_text(json.dumps([data[i:i+3] for i in range(0, len(data), 4)]))
    # Control: the same scene diced at another rate draws different edges.
    scene.cycles.dicing_rate = spec["rate"] * 1.7
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "control.blend"))
    # Unsupported: a panoramic dicing camera must fall back with a warning.
    scene.cycles.dicing_rate = spec["rate"]
    if scene.cycles.dicing_camera:
        scene.cycles.dicing_camera.data.type = "PANO"
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "panorama.blend"))


def error(pixels, reference):
    count = 3 * len(reference)
    rms = math.sqrt(sum(c*c for p in reference for c in p) / count)
    rmse = math.sqrt(sum((a-b)**2 for p, q in zip(pixels, reference) for a, b in zip(p, q)) / count)
    return rmse, .02 + .05 * rms  # A quarter of the corpus allowance: matching edges leave only sampling noise.


def run_case(args, folder, render, spec):
    from portal_mirror import export
    folder.mkdir()
    (folder / "spec.json").write_text(json.dumps(spec))
    result = subprocess.run([args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
                             "-P", __file__, "--", str(folder / "spec.json")],
                            capture_output=True, text=True, timeout=300)
    (folder / "cycles.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise AssertionError("Cycles reference failed: " + (result.stdout + result.stderr)[-600:])
    reference = json.loads((folder / "cycles.json").read_text())
    exporter = ROOT / "tools/export_blender.py"
    scores = {}
    for stem in ("case", "control"):
        scene = folder / (stem + ".br")
        code, log, warnings = export(args.blender, exporter, folder / (stem + ".blend"), scene)
        scene.with_suffix(".log").write_text(log)
        if code or warnings:
            raise AssertionError(f"{stem} export: " + (" ".join(warnings) or log[-600:]))
        triangles = sum(line.startswith("tri ") for line in scene.read_text().splitlines())
        scores[stem] = (*error(render.file(scene, N, N, SPP, 2, spec["seed"] % 100000 + 1), reference), triangles)
    (rmse, limit, triangles), (control, _, other) = scores["case"], scores["control"]
    print(f"case {spec['index']} {spec['shape']} {spec['kind']} {spec['space']} dicer={spec['dicer']} "
          f"offscreen={spec['offscreen']}{'' if spec['displaced'] else ' flat'}{' twisted' if spec['twist'] else ''}: "
          f"{triangles} triangles, RMSE {rmse:.4f} (limit {limit:.4f}), "
          f"control {other} triangles RMSE {control:.4f}", flush=True)
    if not rmse <= limit:
        raise AssertionError(f"diced wireframe differs from Cycles: RMSE {rmse:.4f} > {limit:.4f}")
    if (folder / "control.br").read_bytes() == (folder / "case.br").read_bytes():
        print(f"case {spec['index']}: the subdivision limit hides the control's dicing rate")
    elif not control > limit:
        raise AssertionError(f"control with another dicing rate was not rejected: RMSE {control:.4f}")
    # The same input must export the same triangles.
    again = folder / "again.br"
    code, log, warnings = export(args.blender, exporter, folder / "case.blend", again)
    if code or warnings or again.read_bytes() != (folder / "case.br").read_bytes():
        raise AssertionError("a second export of the same file differs")
    if (folder / "panorama.blend").exists() and spec["space"] == "PIXEL":
        scene = folder / "panorama.br"
        code, log, warnings = export(args.blender, exporter, folder / "panorama.blend", scene)
        scene.with_suffix(".log").write_text(log)
        if code or len(warnings) != 1 or "adaptive subdivision uses one uniform level" not in warnings[0]:
            raise AssertionError("expected one fallback warning for a panoramic dicing camera, got "
                                 + (" ".join(warnings) or log[-400:]))
        render.file(scene, N, N, 1, 1, 1)


def run_corpus(args, folder, name, spp, seed):
    """Replay one public corpus scene exactly as tools/corpus.py stages and scores it."""
    sys.path.insert(0, str(ROOT / "tools"))
    from corpus_images import compare
    source = ROOT / "build/corpus/cache/blender/displacement" / (name + ".blend")
    if not source.is_file():
        print(f"corpus {name}: skipped, run python3 tools/corpus_catalog.py fetch blender/displacement/{name}")
        return
    folder.mkdir()
    inputs = folder / "inputs/displacement"
    inputs.mkdir(parents=True)
    shutil.copyfile(source, inputs / source.name)
    cmd = [args.blender, "-b", "--factory-startup", "--disable-autoexec", "--offline-mode", "-t", "4",
           "--python-exit-code", "1", "--python", str(ROOT / "tools/blender/corpus.py"), "--",
           str(inputs / source.name), str(folder), "--root", str(folder / "inputs"), "--size", "64",
           "--spp", str(spp), "--depth", "9", "--seed", str(seed), "--mutation-seed", str(seed), "--mutation", "none"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    (folder / "blender.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise AssertionError(f"corpus {name}: " + (result.stdout + result.stderr)[-600:])
    issues = json.loads((folder / "compatibility.json").read_text())["issues"]
    if any("subdivision" in json.dumps(issue) for issue in issues):
        raise AssertionError(f"corpus {name}: export reported {issues}")
    output = folder / "br.pfm"
    result = subprocess.run([args.exe, "--pass", "combined", "scene.br", output.name, "64", "64", str(spp), "9",
                             str(seed)], cwd=folder, capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise AssertionError(f"corpus {name}: render exited {result.returncode}: {result.stderr[-400:]}")
    metrics = compare(folder / "cycles.pfm", output)
    print(f"corpus {name} {spp} spp seed {seed}: RMSE {metrics['rmse']:.4f} (limit {metrics['limit']:.4f})", flush=True)
    if not metrics["within_limit"]:
        raise AssertionError(f"corpus {name} at {spp} spp seed {seed}: RMSE {metrics['rmse']:.4f} > {metrics['limit']:.4f}")


def main():
    from cycles_parity import Render
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe")
    p.add_argument("--seed", type=int, default=4177)
    p.add_argument("--cases", type=int, default=len(FIXED), help="generated cases; the first seven are fixed layouts")
    p.add_argument("--only", type=int, help="run one generated case by index")
    p.add_argument("--no-corpus", action="store_true", help="skip the cached public corpus scenes")
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--artifacts", type=Path, default=Path(os.getenv("ARTIFACTS") or "build/blackbox-failures"))
    args = p.parse_args()
    if args.blender == "none" or not shutil.which(args.blender):
        print("dicing: skipped, Blender is required for the exporter and the Cycles reference")
        return
    args.exe = str(Path(args.exe).resolve())
    with tempfile.TemporaryDirectory() as tmp, Render(args.exe) as render:
        root = Path(tmp)
        for index in ([args.only] if args.only is not None else range(args.cases)):
            folder = root / f"case-{index}"
            replay = [sys.executable, __file__, args.exe, "--seed", str(args.seed), "--only", str(index),
                      "--no-corpus", "--blender", args.blender]
            try:
                run_case(args, folder, render, make_case(args.seed, index))
            except Exception as failure:
                save(args, folder, replay, failure)
        for name, spp, seed in ([] if args.no_corpus or args.only is not None else CORPUS):
            folder = root / f"corpus-{name}-{seed}"
            try:
                run_corpus(args, folder, name, spp, seed)
            except Exception as failure:
                save(args, folder, [sys.executable, __file__, args.exe, "--cases", "0", "--blender", args.blender],
                     failure)
    print("dicing: passed")


def save(args, folder, replay, failure):
    args.artifacts.mkdir(parents=True, exist_ok=True)
    dst = tempfile.mkdtemp(prefix=f"dicing-{args.seed}-", dir=args.artifacts)
    replay = shlex.join(map(str, replay))
    if folder.is_dir():
        (folder / "replay.txt").write_text(f"{replay}\n{failure}\n")
        shutil.copytree(folder, dst, dirs_exist_ok=True)
    raise SystemExit(f"dicing: {failure}\nSaved {dst}\nReplay: {replay}") from failure


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(sys.argv[-1])
    else:
        main()
