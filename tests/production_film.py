"""Public film and lamp checks. --external requires Blender's OCIO config and OIDN 2."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
N = 24
CAM = "camera 0 0 2 0 0 0 0 1 0 53.13010235\n"
GUIDE = CAM + """world 1 1 1
mat m .25 .5 .75
tri m -4 -4 0 4 -4 0 0 4 0 n 0 .6 .8 0 .6 .8 0 .6 .8
"""
EDGE = CAM + """mat a 0 0 0 emission .5 1 4
tri a -5 -5 0 .031 -5 0 .031 5 0
tri a -5 -5 0 .031 5 0 -5 5 0
"""

# Left half a rough metal mirroring a warm emitter, right half diffuse, lit by a dim world.
GLOSSY_EDGE = CAM + """world .3 .35 .4
mat metal .9 .8 .6 principled 1 .25
mat matte .5 .5 .5
mat lamp 0 0 0 emission 6 4 2
tri metal -4 -4 0 0 -4 0 0 4 0
tri metal -4 -4 0 0 4 0 -4 4 0
tri matte 0 -4 0 4 -4 0 4 4 0
tri matte 0 -4 0 4 4 0 0 4 0
tri lamp -3 .4 3 3 .4 3 3 1.4 3
"""
# A half transparent, half diffuse veil in front of the left half of a lit emissive checker.
VEIL_EDGE = CAM + """world 0 0 0
mat on 0 0 0 emission 2 2 2
mat off 0 0 0 emission .2 .3 .5
mat veil 0 0 0
node veil green color .2 .7 .3
node veil tint color 1 1 1
node veil half value .5
node veil d closure_diffuse green
node veil t closure_transparent tint
node veil mix closure_mix half d t
bind veil surface mix
tri on -4 -4 -1 0 -4 -1 0 0 -1
tri on -4 -4 -1 0 0 -1 -4 0 -1
tri off -4 0 -1 0 0 -1 0 4 -1
tri off -4 0 -1 0 4 -1 -4 4 -1
tri off 0 -4 -1 4 -4 -1 4 0 -1
tri off 0 -4 -1 4 0 -1 0 0 -1
tri on 0 0 -1 4 0 -1 4 4 -1
tri on 0 0 -1 4 4 -1 0 4 -1
tri veil -4 -4 .5 0 -4 .5 0 4 .5
tri veil -4 -4 .5 0 4 .5 -4 4 .5
"""

COLORS = ((.5, 1., 4.), (.2, .5, .9), (.03, .02, .01), (8., 2., .5))
# Blender view settings and the br film flags that should reproduce them: view, look, display, gamma, exposure.
VIEWS = {"punchy": ("AgX", "AgX - Punchy", "sRGB", 1., 0.), "p3": ("AgX", None, "Display P3", 1., 0.),
         "gamma": ("AgX", None, "sRGB", 1.8, .5), "standard-gamma": ("Standard", None, "sRGB", 1.6, 0.)}


def view_flags(view, look, display, gamma, exposure):
    flags = ["--view", "agx" if view == "AgX" else "srgb"]
    if look:
        flags += ["--look", look]
    if display != "sRGB":
        flags += ["--display", display]
    if gamma != 1:
        flags += ["--gamma", repr(gamma)]
    if exposure:
        flags += ["--exposure", repr(exposure)]
    return flags


def generate(folder, seed):
    import bpy
    s = bpy.context.scene
    for ob in list(s.objects):
        if ob != s.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    s.camera.location, s.camera.rotation_euler = (0, 0, 2), (0, 0, 0)
    s.camera.data.lens = 36
    r = s.render
    r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage = "CYCLES", N, N, 100
    cy = s.cycles
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type = "BOX"
    cy.samples, cy.seed, cy.max_bounces = 256, seed, 3
    cy.sample_clamp_indirect = 0
    s.world = None
    bpy.ops.mesh.primitive_plane_add(size=5)
    mat = bpy.data.materials.new("matte")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    tree.links.new(tree.nodes.new("ShaderNodeBsdfDiffuse").outputs[0],
                   tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    bpy.context.object.data.materials.append(mat)
    bpy.ops.object.light_add(type="POINT", location=(.25, .3, 1))
    lamp = bpy.context.object.data
    lamp.energy, lamp.shadow_soft_size = 28, 0
    lamp.use_temperature, lamp.temperature = True, 3500
    tree = lamp.node_tree
    emit = tree.nodes.get("Emission")
    color = tree.nodes.new("ShaderNodeRGB")
    color.outputs[0].default_value = (.3, .65, .9, 1)
    tree.links.new(color.outputs[0], emit.inputs["Color"])
    mult = tree.nodes.new("ShaderNodeMath")
    mult.operation = "MULTIPLY"
    mult.inputs[0].default_value, mult.inputs[1].default_value = .75, 2
    tree.links.new(mult.outputs[0], emit.inputs["Strength"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "lamp.blend"))
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    r.filepath = str(folder / "lamp.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
    (folder / "lamp.json").write_text(json.dumps([pixels[i:i+3] for i in range(0,len(pixels),4)]))
    noise = tree.nodes.new("ShaderNodeTexNoise")
    tree.links.new(noise.outputs["Color"], emit.inputs["Color"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "noise.blend"))
    r.filepath = str(folder / "noise.exr")
    bpy.ops.render.render(write_still=True)
    pixels = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
    (folder / "noise.json").write_text(json.dumps([pixels[i:i+3] for i in range(0,len(pixels),4)]))
    tree.links.new(tree.nodes.new("ShaderNodeAttribute").outputs["Vector"], noise.inputs["Vector"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "unsupported.blend"))
    # Blender applies its OCIO display transform on save. Reload as data
    # to compare actual display code values independently of PyOpenColorIO.
    image = bpy.data.images.new("exposure", width=4, height=1, float_buffer=True)
    image.pixels[:] = [.5, 1., 4., 1.] * 4
    s.view_settings.view_transform = "AgX"
    r.image_settings.file_format, r.image_settings.color_depth = "PNG", "16"
    r.dither_intensity = 0
    image.save_render(str(folder / "agx.png"), scene=s)
    data = bpy.data.images.load(str(folder / "agx.png"))
    data.colorspace_settings.name = "Non-Color"
    (folder / "agx.json").write_text(json.dumps(data.pixels[:3]))
    # Looks, displays, view Gamma and Exposure as Blender's own display processor applies them.
    views = {}
    for name, (view, look, display, gamma, exposure) in VIEWS.items():
        image = bpy.data.images.new(name, width=len(COLORS), height=1, float_buffer=True)
        image.pixels[:] = [v for rgb in COLORS for v in (*rgb, 1.)]
        s.display_settings.display_device = display
        s.view_settings.view_transform = view
        s.view_settings.look = look or "None"
        s.view_settings.gamma, s.view_settings.exposure = gamma, exposure
        path = folder / ("view-%s.png" % name)
        image.save_render(str(path), scene=s)
        data = bpy.data.images.load(str(path))
        data.colorspace_settings.name = "Non-Color"
        views[name] = [data.pixels[4 * i:4 * i + 3] for i in range(len(COLORS))]
    (folder / "views.json").write_text(json.dumps(views))


def check(args, folder):
    from cycles_parity import read_pfm
    from camera_film import read_exr

    def run(cmd, env=None, reject=False):
        cmd = list(map(str, cmd))
        with (folder / "commands.txt").open("a") as f:
            print(shlex.join(cmd), file=f)
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        assert (p.returncode > 0 and p.stderr if reject else p.returncode == 0), (cmd, p.stdout[-900:], p.stderr[-1200:])
        return p.stderr

    def render(body, *flags, spp=32, exr=False, env=None, reject=False):
        scene = folder / "input.br"
        scene.write_text(body)
        out = folder / ("frame.exr" if exr else "frame.pfm")
        out.unlink(missing_ok=True)
        log = run([args.exe, *flags, scene, out, N, N, spp, 3, args.seed], env, reject)
        if reject:
            assert not out.exists()
            return log
        return read_exr(out.read_bytes()) if exr else read_pfm(out, N, N)

    def rmse(a, b):
        return math.sqrt(sum((u-v)**2 for p,q in zip(a,b) for u,v in zip(p,q))/(N*N*3))

    for name, expected in (("albedo", (.25,.5,.75)), ("shading-normal", (0,.6,.8)), ("normal", (0,.6,.8))):
        assert rmse(render(GUIDE, "--pass", name), [expected]*(N*N)) < .0001
    channels = render(GUIDE, "--multilayer", exr=True)
    for channel, expected in (("Denoising Albedo.G", .5), ("Denoising Normal.Y", .6), ("Sample Count.X", 32)):
        assert max(abs(v-expected) for v in channels["ViewLayer."+channel]) < .0001
    counts = render(EDGE, "--pass", "samples", "--adaptive", ".001")
    for i, (c, _, _) in enumerate(counts):
        assert c == (32 if i % N == N//2 else 16), (i,c)
    assert rmse(render(EDGE, "--adaptive", ".001"), render(EDGE)) < 1e-5
    # Split a tabulated sequence into adaptive half-buffers on a tessellated
    # edge. Below the stopping threshold, every pixel must get every sample.
    patch = CAM + """sampler tabulated_film
mat e 0 0 0 emission 1 .75 .125
patch e 4 -2 -2 0 .037 -2 0 .037 2 0 -2 2 0
"""
    reference = render(patch, spp=13)
    assert any(0 < p[0] < 1 for p in reference)
    assert rmse(render(patch, "--adaptive", ".001", spp=13), reference) < 1e-6
    flat = """camera 0 0 1 0 0 0 0 1 0 45
world 1 1 1
"""
    assert all(16 <= p[0] < 4095 for p in render(flat, "--pass", "samples", "--adaptive", ".05", spp=4095))
    # A tiny bright emitter above the camera is only visible after a
    # diffuse bounce. Equal black batches used to stop nearly every pixel.
    rare = """camera 0 0 .3 0 0 0 0 1 0 53.13010235
orthographic 1.4
mat floor .8 .8 .8
tri floor -5 -5 0 5 -5 0 5 5 0
tri floor -5 -5 0 5 5 0 -5 5 0
mat lamp 0 0 0 emission 4000 4000 4000 nomis
tri lamp -.01 -.01 .7 .01 .01 .7 .01 -.01 .7
tri lamp -.01 -.01 .7 -.01 .01 .7 .01 .01 .7
"""
    path = folder / "rare.br"
    image = rare.replace("emission 4000 4000 4000 nomis",
                         "image_emission 0 4000 0\ntex img 1 1 linear\nrow 3f8000003f8000003f800000")
    image = "".join(line.rstrip() + " uv img linear_extend .5 .5 .5 .5 .5 .5\n"
                    if line.startswith("tri lamp") else line for line in image.splitlines(True))
    for body, seed in ((rare, args.seed), (image, 361)):
        path.write_text(body)
        def rare_frame(*flags):
            out = folder / ("rare-" + str(len(flags)) + ".pfm")
            run([args.exe, *flags, path, out, 16, 16, 4096, 3, seed])
            return read_pfm(out, 16, 16)
        fixed = rare_frame()
        adaptive = rare_frame("--adaptive", ".05")
        assert sum(p[0] for p in fixed) > 0
        assert max(abs(a-b) for p,q in zip(fixed,adaptive) for a,b in zip(p,q)) < .0001
    # One batch exceeds float32 before the final division by two.
    path.write_text("""camera 0 0 1 0 0 0 0 1 0 45
orthographic 2
mat floor .8 .8 .8
tri floor -5 -5 0 5 -5 0 5 5 0
tri floor -5 -5 0 5 5 0 -5 5 0
point 0 0 .2 3e38 0 0
""")
    values = []
    for flags in ([], ["--adaptive", ".05"]):
        out = folder / "overflow.pfm"
        run([args.exe, *flags, path, out, 1, 1, 2, 1, 895])
        values.append(read_pfm(out, 1, 1)[0][0])
    assert math.isclose(*values, rel_tol=1e-5), values
    # A near occluder must be clipped in every adaptive batch, including
    # batches where the flat pixels have already converged.
    clipped = EDGE + """clip_start .75
mat near 0 0 0 emission 6 4 2
tri near -4 -4 1.5 4 -4 1.5 0 4 1.5
"""
    assert render(clipped, "--pass", "samples", "--adaptive", ".001") == counts
    assert rmse(render(clipped, "--adaptive", ".001"), render(EDGE)) < 1e-5
    for flags in (("--adaptive", "nan"), ("--adaptive","0"), ("--denoise","--oidn"),
                  ("--sample-range","0","64","--adaptive",".01"), ("--view","agx","--pass","depth"),
                  ("--look", "AgX - Punchy"), ("--view", "srgb", "--display", "Display P3"), ("--gamma", "2"),
                  ("--view", "srgb", "--gamma", "0"), ("--view", "srgb", "--gamma", "6"),
                  ("--view", "agx", "--look", ""), ("--view", "agx", "--display", "P3\n"),
                  ("--view", "srgb", "--gamma", "2", "--pass", "depth")):
        render(GUIDE, *flags, reject=True)
    for flag, mode in ((("--oidn",),"oidn"), (("--view","agx"),"agx")):
        assert mode in render(GUIDE, *flag, env=dict(os.environ, BR_FILM_PYTHON=str(folder/"missing")), reject=True)
    if args.blender == "none":
        return
    blender = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1"]
    run([*blender, "-P", __file__, "--", folder, args.seed])
    for name in ("lamp", "noise", "unsupported"):
        report, scene = folder / "report.json", folder / "lamp.br"
        log = run([*blender, folder / (name+".blend"), "-P", ROOT/"tools/export_blender.py", "--", scene, "--report", report])
        info = json.loads(report.read_text())
        if name == "unsupported":
            assert any("unsupported light graph" in w and w in log for w in info["warnings"])
        else:
            assert not info["warnings"], info
            ref = json.loads((folder/(name+".json")).read_text())
            delta = rmse(render(scene.read_text(), spp=256), ref)
            print(f"temperature and linked lamp Cycles RMSE {delta:.7f}")
            assert delta < .004
    if args.external:
        display = json.loads((folder/"agx.json").read_text())
        rgba = render(EDGE, "--multilayer", "--transparent", "--view", "agx", exr=True)
        for i, alpha in enumerate(rgba["ViewLayer.Combined.A"]):
            for channel, expected in zip("RGB", display):
                assert abs(rgba["ViewLayer.Combined."+channel][i]-expected*alpha) < .001
        views = json.loads((folder / "views.json").read_text())
        for name, settings in VIEWS.items():
            for color, want in zip(COLORS, views[name]):
                flat = CAM + "world 0 0 0\nmat e 0 0 0 emission %g %g %g\n" % color + \
                    "tri e -9 -9 0 9 -9 0 9 9 0\ntri e -9 -9 0 9 9 0 -9 9 0\n"
                got = render(flat, *view_flags(*settings), spp=1)[0]
                # PNG stores display values clipped to [0, 1] in 16 bits.
                error = max(abs(min(max(g, 0.), 1.) - w) for g, w in zip(got, want))
                assert error < 2e-4, (name, color, got, want)
        print("Blender looks, displays, view gamma and exposure matched")
        noisy = (ROOT / "tests/mixed_parity/ring.br").read_text()
        ref = render(noisy, spp=256)
        raw, clean = rmse(render(noisy, spp=2),ref), rmse(render(noisy,"--oidn",spp=2),ref)
        print(f"guided OIDN linear RMSE {raw:.6f} -> {clean:.6f}")
        assert clean < raw
        # A glossy and a transparent edge: the albedo and normal guides change across each, so guided OIDN
        # must lower the error without moving the edge. The band is the two columns either side of it.
        for label, scene in (("glossy edge", GLOSSY_EDGE), ("transparent edge", VEIL_EDGE)):
            ref = render(scene, spp=1024)
            raw, clean = render(scene, spp=4), render(scene, "--oidn", spp=4)
            before, after = rmse(raw, ref), rmse(clean, ref)
            band = [i for i in range(N * N) if abs(i % N - N // 2) <= 1]
            mean = lambda img: sum(sum(img[i]) for i in band) / (3 * len(band))  # noqa: E731
            shift = abs(mean(clean) - mean(ref)) / max(mean(ref), 1e-6)
            print(f"guided OIDN {label} linear RMSE {before:.6f} -> {after:.6f}, edge band mean off {shift:.2%}")
            assert after < before, label
            assert shift < .1, (label, shift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--seed", type=int, default=4787)
    args = parser.parse_args()
    folder = Path(tempfile.mkdtemp(prefix="production-film-"))
    try:
        check(args, folder)
    except Exception:
        (folder/"replay.txt").write_text(shlex.join([sys.executable, *sys.argv])+"\n")
        print("Saved film replay",folder)
        raise
    shutil.rmtree(folder)
    print("Production film passed", args.seed)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        generate(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
