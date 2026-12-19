#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Live Blender scenes for Cycles parity: build, render with Cycles, export, render with br, compare.

  python3 tests/cycles_live.py build/br [--blender blender] [--only TEXT] [--keep DIR] [--seed N] [--list]

Each case builds a small public scene in Blender 5.3 (factory settings), renders it with Cycles on the CPU,
exports it with tools/export_blender.py and renders the export through the br CLI. Only observable outputs are
compared: exporter warnings, records and linear images. Images are compared as means over 4 x 4 pixel blocks;
a block passes when |br - Cycles| <= abs + rel |Cycles|, with the tolerances of the case. A failure keeps the
.blend, the export, both images and a replay line under build/blackbox-failures/.

Run as `blender -b --factory-startup -P tests/cycles_live.py -- DIR CASE` to build one case.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZE = 32
CASES = {}


def case(samples=1024, spp=None, depth=6, size=SIZE, abs_tol=.02, rel_tol=.06, warn=None, records=(),
         absent=()):
    """Register a scene builder. warn: required warning text; records: required record prefixes; absent:
    record prefixes that must not be exported."""
    def register(build):
        CASES[build.__name__.replace("_", "-")] = dict(build=build, samples=samples, spp=spp or samples,
                                                       depth=depth, size=size, abs=abs_tol, rel=rel_tol,
                                                       warn=warn, records=records, absent=absent)
        return build
    return register


# ---------------------------------------------------------------- scene helpers (run inside Blender)

def setup(depth, size, samples, seed):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.device = "CPU"
    cy.seed, cy.samples = seed, samples
    cy.use_denoising = cy.use_adaptive_sampling = False
    cy.pixel_filter_type = "BOX"
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = depth - 1
    cy.blur_glossy = 0
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    world(0, 0, 0)
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 50
    return scene


def world(r, g, b, strength=1.):
    import bpy
    node = bpy.context.scene.world.node_tree.nodes["Background"]
    node.inputs["Color"].default_value = (r, g, b, 1)
    node.inputs["Strength"].default_value = strength


def material(ob, kind="Principled", **inputs):
    """A material whose Surface is one node of type ShaderNode<kind>, its inputs set by name."""
    import bpy
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    node = tree.nodes.new("ShaderNodeBsdfPrincipled" if kind == "Principled" else "ShaderNode" + kind)
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(node.outputs[0], out.inputs["Surface"])
    for name, value in inputs.items():
        socket = node.inputs[name.replace("_", " ")]
        socket.default_value = (*value, 1) if isinstance(value, tuple) and len(value) == 3 else value
    ob.data.materials.append(mat)
    return node


def plane(size=4., location=(0, 0, 0), rotation=(0, 0, 0)):
    import bpy
    bpy.ops.mesh.primitive_plane_add(size=size, location=location, rotation=rotation)
    return bpy.context.object


def lamp(kind, location=(0, 0, 3), energy=100., **props):
    import bpy
    bpy.ops.object.light_add(type=kind, location=location)
    ob = bpy.context.object
    ob.data.energy = energy
    for key, value in props.items():
        setattr(ob.data.cycles if key in ("is_portal", "max_bounces") else ob.data, key, value)
    return ob


# ---------------------------------------------------------------- cases

@case(records=("clip_end",))
def clip_end():
    """kernel/camera/camera.h: camera rays end at camera depth Clip End (#57). The far plane is beyond the
    clip, the near one in front of it, and the world shows behind the clipped plane."""
    import bpy
    world(.2, .3, .5)
    material(plane(3, (0, 0, 0)), "Emission", Color=(1, .6, .2), Strength=1.)
    material(plane(1.2, (.4, .2, 2)), "Emission", Color=(.2, .9, .4), Strength=1.)
    bpy.context.scene.camera.data.clip_end = 4.


@case(absent=("area ", "ellipse "))
def portal_light():
    """scene/light.cpp: a portal light adds nothing; it only guides world sampling (B15)."""
    world(.8, .8, .8)
    material(plane(4), "BsdfDiffuse", Color=(.7, .7, .7))
    lamp("AREA", (0, 0, 2), 50., size=1., is_portal=True)


@case(records=("point ",))
def cast_shadow_off():
    """scene/light.cpp: Cast Shadow off sends no shadow ray, so the floor under a blocker is lit (B15)."""
    world(0, 0, 0)
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    material(plane(1.5, (0, 0, 1)), "BsdfDiffuse", Color=(.8, .2, .2))
    lamp("POINT", (0, 0, 2.5), 300., shadow_soft_size=0., use_shadow=False)
    lamp("POINT", (1.5, 1., 2.5), 100., shadow_soft_size=0.)


@case(depth=4, samples=2048, abs_tol=.01, rel_tol=.08)
def light_max_bounces():
    """kernel/light/light.h: with Max Bounces 0 an area light is sampled only at the first hit, so the room
    beyond it keeps only BSDF-sampled hits of the lamp (B15)."""
    import bpy
    world(0, 0, 0)
    bpy.context.scene.camera.location = (0, 0, 2.2)
    bpy.context.scene.camera.data.lens = 18
    material(plane(6), "BsdfDiffuse", Color=(.8, .8, .8))
    material(plane(6, (0, 0, 3), (math.pi, 0, 0)), "BsdfDiffuse", Color=(.6, .7, .8))
    lamp("AREA", (.5, 0, 2.9), 200., size=.8, max_bounces=0)
    lamp("AREA", (-.8, .3, 2.9), 60., size=.5, max_bounces=1)


@case(records=("spot ",), samples=512, abs_tol=.03, rel_tol=.06)
def spot_camera():
    """kernel/light/spot.h: camera rays see a spot light of nonzero radius, its radiance masked by the cone,
    one spot facing the camera and one tilted into its blend (B15)."""
    world(.05, .05, .05)
    material(plane(6), "BsdfDiffuse", Color=(.5, .5, .5))
    lamp("SPOT", (-.5, 0, 1.5), 40., shadow_soft_size=.25, spot_size=math.radians(70), spot_blend=.3)
    import bpy
    bpy.context.object.rotation_euler = (math.pi, 0, 0)
    bpy.context.object.visible_camera = True
    lamp("SPOT", (.6, .2, 1.5), 40., shadow_soft_size=.2, spot_size=math.radians(70), spot_blend=.6)
    bpy.context.object.rotation_euler = (math.pi - math.radians(28), 0, 0)
    bpy.context.object.visible_camera = True


def build(root, name, seed):
    import bpy
    spec = CASES[name]
    scene = setup(spec["depth"], spec["size"], spec["samples"], seed)
    spec["build"]()
    bpy.ops.wm.save_as_mainfile(filepath=str(root / f"{name}.blend"))
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(root / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(scene.render.filepath).pixels[:]
    # Blender stores rows bottom first, as PFM does.
    (root / f"{name}.cycles.json").write_text(json.dumps([pixels[i:i + 3] for i in range(0, len(pixels), 4)]))


# ---------------------------------------------------------------- comparison (run outside Blender)

def blocks(rgb, size, step=4):
    out = []
    for by in range(0, size, step):
        for bx in range(0, size, step):
            cells = [rgb[y * size + x] for y in range(by, by + step) for x in range(bx, bx + step)]
            out.append(tuple(sum(c[k] for c in cells) / len(cells) for k in range(3)))
    return out


def read_pfm(path, size):
    head, shape, scale, body = path.read_bytes().split(b"\n", 3)
    flat = struct.unpack("<%df" % (3 * size * size), body)
    return [flat[i:i + 3] for i in range(0, len(flat), 3)]


def compare(spec, cycles, br):
    worst = (0., None)
    a, b = blocks(cycles, spec["size"]), blocks(br, spec["size"])
    for i, (c, r) in enumerate(zip(a, b)):
        for k in range(3):
            excess = abs(r[k] - c[k]) - (spec["abs"] + spec["rel"] * abs(c[k]))
            if excess > worst[0] or worst[1] is None:
                worst = (max(excess, worst[0]), (i, k, r[k], c[k]))
    mean = lambda img: sum(sum(p) for p in img) / (3 * len(img))  # noqa: E731
    return worst, mean(br), mean(cycles)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("exe", nargs="?")
    p.add_argument("--blender", default="blender")
    p.add_argument("--exporter", default=str(ROOT / "tools/export_blender.py"))
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--keep", type=Path)
    p.add_argument("--seed", type=int, default=361)
    p.add_argument("--list", action="store_true")
    p.add_argument("--artifacts", type=Path, default=ROOT / "build/blackbox-failures")
    args = p.parse_args()
    names = [n for n in CASES if not args.only or any(o in n for o in args.only)]
    if args.list:
        print("\n".join("%-28s %s" % (n, (CASES[n]["build"].__doc__ or "").split("\n")[0]) for n in names))
        return 0
    if not args.exe or not names:
        p.error("give a renderer and at least one matching case")
    root = args.keep or Path(tempfile.mkdtemp(prefix="br-cycles-live-"))
    root.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in names:
        spec = CASES[name]
        detail = ""
        try:
            subprocess.run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__,
                            "--", str(root), name, str(args.seed)], check=True, stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=1800)
            scene = root / f"{name}.br"
            log = subprocess.run([args.blender, "-b", str(root / f"{name}.blend"), "--python-exit-code", "1",
                                  "-P", args.exporter, "--", str(scene)], check=True, stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=1800).stderr
            warnings = [line for line in log.splitlines() if "export_blender: warning:" in line]
            records = scene.read_text().splitlines()
            if spec["warn"] and not any(spec["warn"] in w for w in warnings):
                raise AssertionError("expected a warning containing %r, got %s" % (spec["warn"], warnings))
            if not spec["warn"] and warnings:
                raise AssertionError("unexpected warnings: %s" % warnings)
            for prefix in spec["records"]:
                if not any(r.startswith(prefix) for r in records):
                    raise AssertionError("no %r record exported" % prefix)
            for prefix in spec["absent"]:
                if any(r.startswith(prefix) for r in records):
                    raise AssertionError("unexpected %r record exported" % prefix)
            frame = root / f"{name}.pfm"
            proc = subprocess.run([args.exe, str(scene), str(frame), str(spec["size"]), str(spec["size"]),
                                   str(spec["spp"]), str(spec["depth"]), str(args.seed)], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=1800)
            if proc.returncode:
                raise AssertionError("br exit %d: %s" % (proc.returncode, proc.stderr.strip()[-300:]))
            cycles = json.loads((root / f"{name}.cycles.json").read_text())
            (excess, where), br_mean, cy_mean = compare(spec, cycles, read_pfm(frame, spec["size"]))
            ok = excess <= 0
            if where:
                detail = "worst block %d channel %d br %.4g cycles %.4g, means br %.4g cycles %.4g" % (
                    *where, br_mean, cy_mean)
        except (AssertionError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            ok = False
            detail = str(exc)[-400:] if not isinstance(exc, subprocess.CalledProcessError) else \
                (exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(errors="replace"))[-400:]
        print("%-4s %-28s %s" % ("ok" if ok else "FAIL", name, detail), flush=True)
        if not ok:
            failed.append(name)
    replay = shlex.join(["python3", "tests/cycles_live.py", str(args.exe), "--seed", str(args.seed)]
                        + [x for n in failed for x in ("--only", n)])
    if failed and not args.keep:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        keep = Path(tempfile.mkdtemp(prefix="cycles-live-%d-" % args.seed, dir=args.artifacts))
        shutil.copytree(root, keep, dirs_exist_ok=True)
        (keep / "failure.json").write_text(json.dumps(dict(failed=failed, replay=replay), indent=1) + "\n")
        print("saved %s, replay: %s" % (keep, replay), file=sys.stderr)
    if not args.keep:
        shutil.rmtree(root, ignore_errors=True)
    print("cycles_live %s: %d cases, %d failed" % (args.exe, len(names), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    if "--" in sys.argv:
        out, name, seed = sys.argv[sys.argv.index("--") + 1:][:3]
        build(Path(out), name, int(seed))
    else:
        sys.exit(main())
