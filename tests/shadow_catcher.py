"""Black-box shadow, holdout, replacement-plate and multilayer EXR replays."""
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

ROOT = Path(__file__).resolve().parents[1]
N = 24


def generate(folder, seed):
    import bpy
    import OpenEXR

    scene = bpy.context.scene
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    scene.camera.location = (0, 0, 6)
    scene.camera.rotation_euler = (0, 0, 0)
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 6
    scene.world = None
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = N
    r.resolution_percentage = 100
    r.film_transparent = True
    r.threads_mode, r.threads = "FIXED", 2
    c = scene.cycles
    c.use_adaptive_sampling = c.use_denoising = False
    c.pixel_filter_type = "BOX"
    c.samples, c.seed, c.max_bounces = 128, seed, 3
    layer = bpy.context.view_layer
    layer.cycles.use_pass_shadow_catcher = True
    layer.use_pass_z = layer.use_pass_normal = True
    im = r.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"
    im.file_format, im.color_depth, im.color_mode = "OPEN_EXR_MULTILAYER", "32", "RGBA"

    def plane(name, x, y, z, size, kind, rgb=None):
        bpy.ops.mesh.primitive_plane_add(size=size, location=(x, y, z))
        ob = bpy.context.object
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        ob.data.materials.append(mat)
        tree = mat.node_tree
        shader = tree.nodes.new("ShaderNode"+kind)
        if rgb:
            shader.inputs["Color"].default_value = (*rgb, 1)
        tree.links.new(shader.outputs[0], tree.nodes["Material Output"].inputs[0])
        return ob

    plane("receiver", 0, 0, 0, 8, "BsdfDiffuse").is_shadow_catcher = True
    upper = plane("upper", 0, 0, .1, 4, "BsdfDiffuse")
    collection = bpy.data.collections.new("instanced receiver")
    collection.objects.link(upper)
    bpy.context.collection.objects.unlink(upper)
    instance = bpy.data.objects.new("catcher parent", None)
    scene.collection.objects.link(instance)
    instance.instance_type, instance.instance_collection = "COLLECTION", collection
    instance.is_shadow_catcher = True
    rng = random.Random(seed)
    tint = (.08, rng.uniform(.35, .65), .91)
    plane("filter", -1.5, 1.5, 1, 2, "BsdfTransparent", tint).visible_camera = False
    plane("block", 1.5, 1.5, 1, 2, "BsdfDiffuse", (0, 0, 0)).visible_camera = False
    plane("foreground", 0, -1.5, 1, 5, "Emission", (.4, .2, .1)).scale.y = .4
    plane("cutout", -1.5, -1.5, 2, 1, "Holdout")
    plane("object cutout", 1.5, -1.5, 2, 1, "BsdfDiffuse").is_holdout = True
    bpy.ops.object.light_add(type="SUN")
    bpy.context.object.data.energy = math.pi
    bpy.context.object.data.angle = 0
    def reference(name, means=False):
        bpy.ops.wm.save_as_mainfile(filepath=str(folder/(name+".blend")))
        bpy.ops.render.render()
        r.filepath = str(folder/(name+".exr"))
        bpy.data.images["Render Result"].save_render(r.filepath, scene=scene)
        with OpenEXR.File(r.filepath, separate_channels=True) as frame:
            ref = {k: float(v.pixels.mean()) if means else v.pixels.flatten().tolist()
                   for part in frame.parts for k, v in part.channels.items()}
            (folder/(name+".json")).write_text(json.dumps(ref))

    reference("cycles")

    # Independent controls for transparent depth misses and the last roulette
    # trial before the catcher split. The right half sees only clear film.
    for ob in list(scene.objects):
        if ob != scene.camera and ob.type != "LIGHT":
            bpy.data.objects.remove(ob, do_unlink=True)
    plane("left receiver", -1.5, 0, 0, 3, "BsdfDiffuse").is_shadow_catcher = True
    for z in (1, 2):
        plane("tint", -1.5, 0, z, 3, "BsdfTransparent", (.8, .8, .8))
    plane("clear", 1.5, 0, 2, 3, "BsdfTransparent", (1, 1, 1))
    reference("prefix")

    # White diffuse camera surface makes Cycles' color-divided light passes
    # directly comparable with aggregate direct and indirect radiance.
    for ob in list(scene.objects):
        if ob != scene.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    layer.cycles.use_pass_shadow_catcher = False
    layer.use_pass_diffuse_direct = layer.use_pass_diffuse_indirect = True
    c.max_bounces = c.diffuse_bounces = 2
    plane("white", 0, 0, 0, 10, "BsdfDiffuse", (1, 1, 1))
    plane("bounce", 0, 0, 2, 8, "BsdfDiffuse", (.7, .4, .2)).visible_camera = False
    bpy.ops.object.light_add(type="POINT", location=(0, 0, 1))
    lamp = bpy.context.object.data
    lamp.energy, lamp.shadow_soft_size = 40, 0
    reference("light", means=True)


def check(args, folder):
    from camera_film import read_exr

    def run(*cmd):
        cmd = list(map(str, cmd))
        with (folder/"commands.log").open("a") as log:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, check=True, stdout=log, stderr=log)

    def render(name, *opts, spp=32, depth=4):
        out = folder/(name+".exr")
        run(args.exe, *opts, folder/"scene.br", out, N, N, spp, depth, args.seed)
        return read_exr(out.read_bytes())

    (folder/"scene.br").write_text("""camera 0 0 5 0 0 0 0 1 0 50
orthographic 6
film_transparent
world 0 0 0
mat floor 1 1 1
mat filter 0 0 0
node filter c color .1 .4 .9
bind filter transparent_weight c
object 1 shadow_catcher
tri floor -10 -10 0 10 -10 0 0 10 0
object 2 nocamera
tri filter -10 -10 1 10 -10 1 0 10 1
object -1
sun 0 0 1 0 1 1 1
""")
    frame = render("layers", "--multilayer")
    for ch, value in zip("RGB", (.1, .4, .9)):
        assert max(abs(x-value) for x in frame["ViewLayer.Shadow Catcher."+ch]) < 1e-5
        assert not any(frame["ViewLayer.Combined."+ch])
    assert max(abs(x-(1-1.4/3)) for x in frame["ViewLayer.Combined.A"]) < 1e-5
    assert not any(frame["ViewLayer.Shadow Catcher Matte.A"])
    path = folder/"scene.br"
    scene = path.read_text()
    adaptive = render("adaptive", "--multilayer", "--adaptive", ".01", spp=33)
    assert max(adaptive["ViewLayer.Sample Count.X"]) < 33
    for ch in "RGB":
        key = "ViewLayer.Shadow Catcher."+ch
        assert max(abs(a-b) for a, b in zip(adaptive[key], frame[key])) < 1e-5
    # Zero energy in a channel is neutral. No epsilon may erase a deep shadow.
    path.write_text(scene.replace("0 1 1 1\n", "0 0 0 0\n"))
    assert all(x == 1 for x in render("black", "--pass", "shadow-catcher", spp=7)["R"])
    for seed in (args.seed, 46093):
        rng = random.Random(seed)
        tint = (1e-5, rng.random(), rng.random())
        case = scene.replace(".1 .4 .9", " ".join(map(str, tint)))
        path.write_text(case)
        shadow = render("tinted", "--sample-range", "3", "16", "--pass", "shadow-catcher", spp=9)
        for ch, value in zip("RGB", tint):
            assert max(abs(x-value) for x in shadow[ch]) < 2e-6
    # A camera-hidden world still illuminates the floor. A fully visible world
    # under an opaque film is composited through the scalar shadow.
    for visibility in ("", " nocamera"):
        path.write_text(scene.replace("film_transparent", "").replace("world 0 0 0", "world 1 1 1"+visibility)
                        .replace("sun 0 0 1 0 1 1 1", "").replace("object 2 nocamera", "object 2 nocamera nodiffuse"))
        result = render("world", spp=16)
        assert max(abs(v-(0 if visibility else 1)) for v in result["R"]) < 1e-5
        assert min(result["A"]) == 1
    # Both camera misses and catcher hits contribute to the visible background.
    head = scene.split("world")[0].replace("film_transparent", "")
    path.write_text(head+"""world 1 1 1
mat black 0 0 0
object 1 shadow_catcher
tri black -10 -10 0 .12 -10 0 .12 10 0
""")
    assert min(render("edge", spp=32)["R"]) > .99999
    # A camera-only world program must also run for the background pass
    # generated by a catcher hit. The uncovered half uses the same program.
    path.write_text(path.read_text()+"""mat sky 0 0 0
node sky camera camera_ray
node sky quarter value .25
node sky half value .5
node sky rgb combine quarter half camera
node sky root closure_radiance rgb
bind sky surface root
shade world sky
""")
    sky = render("programmed-edge", spp=16)
    for ch, expected in zip("RGB", (.25, .5, 1)):
        assert max(abs(v-expected) for v in sky[ch]) < 1e-5, ch
    # Absorption in front of both lighting paths cancels in their quotient.
    floor = scene.split("object 2")[0]
    path.write_text(floor+"""object -1
point 0 0 1 3 3 3
medium -10 -10 2 10 10 3 0 0 0 .69314718 .69314718 .69314718 0 1
""")
    assert min(render("slab", "--pass", "shadow-catcher", spp=4)["R"]) > .99999
    # A camera-hidden slab only attenuates the ordinary lighting path.
    # A shadow-hidden slab attenuates both camera prefixes equally.
    for mask, expected in [(1, .5), (32, 1.)]:
        path.write_text(floor+f"""object -1
sun 0 0 1 0 1 1 1
medium -10 -10 2 10 10 3 0 0 0 .69314718 .69314718 .69314718 0 1 hidden {mask}
""")
        shadow = render(f"masked-slab-{mask}", "--pass", "shadow-catcher", spp=4)
        assert max(abs(v-expected) for v in shadow["R"]) < 1e-5, mask
    # A sparse tent with half-unit index spacing integrates to half its
    # peak in world units. Only shadow-visible extinction survives the
    # catcher quotient. Keep blue clear to check channel independence.
    samples = " ".join(f"{i} 1.38629436 2.77258872 0" for i in range(4, 8))
    for mask, expected in [(1, (.5, .25, 1)), (32, (1, 1, 1))]:
        path.write_text(floor + f"""object -1
sun 0 0 1 0 1 1 1
volume_node zero color 0 0 0
volume_node absorption attribute 0
medium 0 0 0 1 1 2 0 0 0 1 1 0 0 0 transform 0 -20 0 10 20 0 0 -10 0 0 .5 2 hidden {mask} field 2 2 3 zero absorption zero 1 4 {samples}
""")
        shadow = render(f"sparse-catcher-{mask}", "--pass", "shadow-catcher", spp=4)
        for channel, value in zip("RGB", expected):
            assert max(abs(v-value) for v in shadow[channel]) < 1e-5, (mask, channel)
    # Transparent roulette is applied before the split. Increasing the
    # guaranteed bounce count removes that last uncompensated trial.
    tinted = floor.replace(".1 .4 .9", ".8 .8 .8")+"""object -1
tri filter -10 -10 1 10 -10 1 0 10 1
tri filter -10 -10 2 10 -10 2 0 10 2
"""
    for extra, expected in [("", .488), ("transparent_roulette 2", .36)]:
        path.write_text(tinted+extra)
        result = render("tinted-matte", "--pass", "matte-alpha", spp=4)
        assert max(abs(v-expected) for v in result["R"]) < 1e-5
    path.write_text(head+"""mat g 1 1 1 glass 1.5
tri g -10 -10 0 10 -10 0 0 10 0 n 0 .6 .8 0 .6 .8 0 .6 .8
""")
    assert min(render("glass", "--pass", "normal", spp=4)["G"]) > .59999
    # An emitter seen in a glossy catcher can brighten one channel above unity.
    # Only the reference continuation should see the unobstructed white world.
    path.write_text("""camera 0 0 5 0 0 0 0 1 0 50
orthographic 1
film_transparent
world 1 1 1
mat mirror 1 1 1 principled 1 0 multiscatter
mat emitter 0 0 0 emission 2 .4 .1
object 1 shadow_catcher
tri mirror -20 -20 0 20 -20 0 0 20 0
object 2 nocamera
tri emitter -20 -20 1 0 20 1 20 -20 1
object -1
""")
    glossy = render("glossy", "--pass", "shadow-catcher", spp=64)
    for ch, level in zip("RGB", (2, .4, .1)):
        assert abs(sum(glossy[ch])/(N*N)-level) < .015, ch
    # A partial Holdout must preserve associated RGB and expose the rest of a plate.
    path.write_text("""camera 0 0 5 0 0 0 0 1 0 50
orthographic 1
film_transparent
mat m 0 0 0 emission 1 1 1
node m t value .25
node m rgb color 2 1 .5
node m emit closure_radiance rgb
node m hole closure_holdout
node m surface closure_mix t emit hole
bind m surface surface
tri m -10 -10 0 10 -10 0 0 10 0
""")
    partial = render("mixed", spp=4)
    for ch, value in zip("RGBA", (1.5, .75, .375, .75)):
        assert max(abs(x-value) for x in partial[ch]) < 1e-5
    path.write_text(path.read_text().replace("closure_mix t", "closure_add"))
    hole = render("emitting-hole", spp=4)
    assert not any(any(hole[ch]) for ch in "RGBA")
    # Two diffuse surfaces, with a point source between them. One bounce
    # reaches the emitter directly. A second reaches the lit ceiling.
    path.write_text(scene.split("mat filter")[0]+"""tri floor -10 -10 0 10 -10 0 0 10 0
object 2 nocamera
tri floor -10 -10 2 0 10 2 10 -10 2
object -1
point 0 0 1 3 3 3
""")
    direct = render("direct", "--pass", "direct")["R"]
    indirect = render("indirect", "--pass", "indirect")["R"]
    full = render("full")["R"]
    first = render("first", depth=1)["R"]
    assert sum(indirect) > 1 and sum(direct) > 1
    assert max(abs(x-y) for x,y in zip(direct,first)) < 1e-5
    assert max(abs(d+i-f) for d,i,f in zip(direct,indirect,full)) < 1e-5
    # A depth edge must select one sample, even if the other samples disagree.
    path.write_text(scene.split("mat filter")[0]+"""tri floor -10 -10 0 10 -10 0 0 10 0
tri floor -10 -10 2 .121 -10 2 .121 10 2
""")
    depth = render("depth", "--pass", "depth", spp=31)["R"]
    assert all(min(abs(v-3),abs(v-5)) < 1e-5 for v in depth)
    assert min(depth) < 4 < max(depth)
    if args.blender == "none":
        return
    blender = [args.blender, "-b", "--factory-startup", "--disable-autoexec", "--offline-mode"]
    run(*blender, "--python-exit-code", 1, "-P", __file__, "--", folder, args.seed+131)
    run(*blender, folder/"cycles.blend", "--python-exit-code", 1, "-P", ROOT/"tools/export_blender.py",
        "--", folder/"scene.br", "--report", folder/"report.json")
    assert not [i for i in json.loads((folder/"report.json").read_text())["issues"]
                if i["status"] == "warning" and "cutout" in i["detail"].lower()]
    ref = json.loads((folder/"cycles.json").read_text())
    got = render("candidate", "--multilayer", spp=128)
    matte = render("matte", "--pass", "matte", spp=128)
    shadow = render("shadow", "--pass", "shadow-catcher", spp=128)
    for ch in "RGBA":
        assert matte[ch] == got["ViewLayer.Shadow Catcher Matte."+ch]
        assert matte[ch] == got["ViewLayer.Combined."+ch]
    for ch in "RGB":
        assert shadow[ch] == got["ViewLayer.Shadow Catcher."+ch]
    for key in ["Combined."+c for c in "RGBA"] + ["Shadow Catcher."+c for c in "RGB"]:
        name = "ViewLayer."+key
        delta = [abs(a-b) for a,b in zip(got[name], ref[name], strict=True)]
        assert max(delta) < .035, (key, max(delta), delta.index(max(delta)))
    for key in ("Depth.Z", "Normal.X", "Normal.Y", "Normal.Z"):
        name = "ViewLayer."+key
        expected = [0 if x>=1e10 else x for x in ref[name]]
        assert max(abs(a-b) for a,b in zip(got[name], expected)) < 1e-5, key
    # White, black and asymmetric HDR plates reveal wrong alpha and channel swaps.
    for plate in [(0,0,0), (1,1,1), (.05,.6,2)]:
        wrong = []
        for ch, level in zip("RGB", plate):
            for i, value in enumerate(matte[ch]):
                clear = 1-matte["A"][i]
                actual = value+clear*level*shadow[ch][i]
                expected = ref["ViewLayer.Combined."+ch][i]+level*(1-ref["ViewLayer.Combined.A"][i])*ref["ViewLayer.Shadow Catcher."+ch][i]
                assert abs(actual-expected) < .07, (plate,i,ch,actual,expected)
                wrong.append(abs(value+level*shadow[ch][i]-expected))
        if any(plate):
            assert max(wrong) > .5, "opaque-alpha negative control did not discriminate"

    run(*blender, folder/"prefix.blend", "--python-exit-code", 1, "-P", ROOT/"tools/export_blender.py",
        "--", folder/"scene.br")
    prefix = render("prefix-br", "--multilayer", spp=128)
    ref = json.loads((folder/"prefix.json").read_text())
    left = [y*N+x for y in range(7, 17) for x in range(1, 11)]
    right = [i+12 for i in left]
    alpha = "ViewLayer.Combined.A"
    assert abs(sum(prefix[alpha][i]-ref[alpha][i] for i in left)/len(left)) < .015
    for key in ("ViewLayer.Depth.Z", "ViewLayer.Normal.Z", alpha):
        assert all(prefix[key][i] == 0 and ref[key][i] in (0, 1e10) for i in right), key

    run(*blender, folder/"light.blend", "--python-exit-code", 1, "-P", ROOT/"tools/export_blender.py",
        "--", folder/"scene.br")
    means = json.loads((folder/"light.json").read_text())
    for kind, key in [("direct", "Diffuse Direct"), ("indirect", "Diffuse Indirect")]:
        values = render("light-"+kind, "--pass", kind, spp=128, depth=3)
        for ch in "RGB":
            expected = means["ViewLayer."+key+"."+ch]
            actual = sum(values[ch])/(N*N)
            assert expected > 0 and abs(actual-expected) < .004, (kind, ch, actual, expected)


if __name__ == "__main__":
    if "--" in sys.argv:
        generate(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("exe")
        parser.add_argument("--seed", type=int, default=8219)
        parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
        args = parser.parse_args()
        Path("build").mkdir(exist_ok=True)
        from saved_artifacts import failure_dir
        folder = failure_dir("build", f"catcher-{args.seed}-").resolve()
        try:
            check(args, folder)
        except Exception:
            print("Saved replay", folder, shlex.join([sys.executable, *sys.argv]))
            raise
        shutil.rmtree(folder)
        print("Shadow catcher passed", args.seed)
