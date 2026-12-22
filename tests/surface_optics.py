"""Black-box random-walk, thin-film, dispersion and linked material checks."""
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
N = 12
CASES = ("copper-film", "copper-grazing", "copper-tail", "skin-slots", "film-metal", "film-stack", "abbe-stack", "refract-sun", "refract-point", "sheen-grazing", "shell", "curved", "film", "film-glass", "uv-layers", "abbe", "glass-axis",
         "sheet", "sheet-back", "sheet-film", "sheet-coat", "sheet-spec", "sheet-rough", "sheet-light",
         "sheet-shadow", "sheet-edge")


def public(render, folder, seed):
    from shader_layers import BASE, CAM, PLANE, WORLD, compare, mean
    from water_paths import box, plane

    def run(name, op, *, geometry=PLANE, cam=CAM, lights=WORLD, nodes="", samples=512):
        path = folder / f"{name}.br"
        path.write_text(cam+lights+BASE+nodes+"node m root closure_"+op+"\nbind m surface root\n"+geometry)
        return mean(render.file(path, 8, 8, samples, 6, seed))

    rng = random.Random(seed)
    # The inner exit sees the enclosing glass. At sin(theta)=.8 it
    # transmits into eta=1.45, but undergoes TIR into eta=1.2.
    from water_paths import interior
    for outer in (1.2, 1.45, 1.6):
        scene = "camera 0 0 0 4 0 -3 0 1 0 .01\n"
        for index, (eta, height) in enumerate(((outer, 3), (1.6, 1)), 1):
            lo, hi = (-12,-12,-height), (12,12,height)
            name = f"shell{index}"
            scene += "\n".join([f"mat {name} 1 1 1 glass {eta} medium", f"boundary {name} {index} closed",
                                interior(lo,hi,(0,0,0)), *box(name,lo,hi)]) + "\n"
        scene += "mat e 0 0 0 emission 1 1 1\n" + "\n".join(plane("e",-2)) + "\n"
        path = folder / f"nested-{outer}.br"
        path.write_text(scene)
        got = mean(render.file(path, 4, 4, 2048, 1, seed))
        eta = outer/1.6
        ct = math.sqrt(max(0, 1-(.8/eta)**2))
        f = .5*(((.6-eta*ct)/(.6+eta*ct))**2+((eta*.6-ct)/(eta*.6+ct))**2)
        compare(f"nested exit {outer}", got, (1-f,)*3, .002)
    for angle in (35, 60, 83):
        cam = f"camera {-math.tan(math.radians(angle))} 0 -1 0 0 0 0 1 0 .01\n"
        result = run(f"tir-{angle}", "refraction_beckmann white eta zero", cam=cam)
        compare(f"glass-to-air refraction {angle}", result, (float(angle<40),)*3, .0001)
    # A Thin Wall sums internal reflections but never bends the transmitted
    # ray. Separate glossy and transmission worlds expose each side.
    for i, angle in enumerate((0, rng.uniform(38, 69))):
        mu = math.cos(math.radians(angle))
        eta = rng.uniform(1.3, 1.75)
        ct = math.sqrt(1-(1-mu*mu)/eta**2)
        f = .5*(((mu-eta*ct)/(mu+eta*ct))**2+((eta*mu-ct)/(eta*mu+ct))**2)
        tint = tuple(x**(1/ct) for x in (.25, .5, .75))
        through = tuple(x*(1-f)**2/(1-(f*x)**2) for x in tint)
        reflected = tuple(f+f*x*y for x,y in zip(tint,through))
        cam = f"camera {-math.tan(math.radians(angle))} 0 1 0 0 0 0 1 0 .01\n"
        for side, hidden, expected in (("r", "notransmission", reflected), ("t", "noglossy", through)):
            got = run(f"sheet-{i}-{side}", "sheet base i zero white zero one", cam=cam,
                      nodes=f"node m i value {eta}\n", lights=f"world 1 1 1 {hidden}\n", samples=1024)
            compare(f"sheet-{i}-{side}", got, expected, .0015)
    sheet = "sheet white eta r white zero one"
    compare("sheet rough furnace", run("sheet-furnace", sheet, samples=1024), (1,1,1), .004)
    for side, flag in ((1, "noglossy"), (-1, "notransmission")):
        lamp = f"sun 0 0 {side} 0 1 1 1"
        if min(run(f"sheet-lit-{side}", sheet, lights=lamp+"\n")) < .02:
            raise AssertionError(f"sheet direct light missing on side {side}")
        compare(f"sheet light visibility {side}",
                run(f"sheet-hidden-{side}", sheet, lights=f"{lamp} {flag}\n"), (0,0,0), 1e-7)
    # A smooth sheet keeps the glossy event on a secondary path and also
    # transmits a direct shadow. Use one bounce to exclude internal returns.
    clear = BASE+"node m i value 1.5\nnode m root closure_sheet white i zero white zero one\nbind m surface root\n"
    cover = "\n".join(plane("m", 3))+"\n"
    for name, material, lights in (
        ("shadow", "mat floor 1 1 1", "sun 0 0 1 0 3.14159265 3.14159265 3.14159265"),
        ("mirror", "mat floor 1 1 1 principled 1 0 multiscatter", "world 1 1 1 notransmission"),
    ):
        scene = CAM+clear+cover+material+"\n"+PLANE.replace("tri m ", "tri floor ")+lights+"\n"
        for budget in (0, 1):
            path = folder / f"sheet-{name}-{budget}.br"
            path.write_text(scene+f"transparent_bounces {budget}\n")
            compare(f"sheet {name} budget {budget}", mean(render.file(path, 8, 8, 256, 1, seed)),
                    (budget*12/13,)*3, .001)
    rng = random.Random(seed)  # Preserve the existing slab sweep.
    # A light on the other side of a closed slab cannot reach the entry
    # normal. The zero-collision contribution has a Beer lower bound.
    back = "sun 0 0 -1 0 3.14159265 3.14159265 3.14159265\n"
    walk = "subsurface base r white walk zero"
    previous = (1.,)*3
    for i, thickness in enumerate((rng.uniform(.005, .015), rng.uniform(.12, .24), 1.2)):
        geometry = "object 7\n"+"\n".join(box("m", (-5, -5, -thickness), (5, 5, 0)))+"\n"
        result = run(f"slab-{i}", walk, geometry=geometry, lights=back)
        if not all(0 < x < y for x, y in zip(result, previous)):
            raise AssertionError(f"backlit slab thickness {thickness}, got {result} after {previous}")
        if i == 0:
            if min(result) < .90:
                raise AssertionError(f"missing transmission through thin slab {result}")
            # An unrelated interior sheet must never become an exit point.
            other = "object 8\nmat block 0 0 0 noshadow\n"+"\n".join(plane("block", -thickness/2))+"\n"
            compare("object-local walk", run("embedded", walk, geometry=geometry+other, lights=back), result, .001)
            # Cycles traces same-object subsurface exits locally, even when
            # the object is hidden from subsequent scene rays.
            masked = geometry.replace("object 7", "object 7 nodiffuse noglossy novolume")
            compare("local exit visibility", run("masked", walk, geometry=masked, lights=back), result, .001)
        previous = result
    if not previous[0] < previous[1] < previous[2]:
        raise AssertionError(f"loss of wavelength-dependent absorption {previous}")
    forward = run("forward", "subsurface base r white walk a", geometry=geometry, lights=back)
    if forward[0] <= previous[0]+.1:
        raise AssertionError(f"missing forward scattering {forward} versus {previous}")
    # A quarter-wave antireflection layer of n=sqrt(substrate) minimizes
    # green around 545 nm. Compare reflection and complementary transmission.
    nodes = "node m dark color 0 0 0\nnode m nf value 1.20415946\nnode m nm value 113.149\n"
    op = "principled dark zero zero film nm nf eta"
    film = run("film", op, nodes=nodes)
    if not (film[1] < .001 and film[0] > film[1] and film[2] > film[0]):
        raise AssertionError(f"missing wavelength-selective interference {film}")
    backdrop = "mat light 0 0 0 emission 1 1 1\n"+"\n".join(plane("light", -1))+"\n"
    glass = "glass white eta zero optics nm nf zero zero zero x"
    through = run("through", glass, nodes=nodes, geometry=PLANE+backdrop, lights="")
    compare("film complement", through, tuple(1-f for f in film), .0015)
    # Refraction moves a step behind an oblique interface by Snell's law.
    # At the chosen edge red and blue land on opposite sides.
    edge = "mat light 0 0 0 emission 1 1 1\n"+"\n".join(plane("light", -1, .485, 4))+"\n"
    cam = "camera -2 0 2 0 0 0 0 1 0 .1\n"
    band = run("dispersion", "glass white eta zero optics zero eta r zero zero x",
               geometry=PLANE+edge, cam=cam, lights="")
    if not (band[0] > .7 and band[2] < .02):
        raise AssertionError(f"missing spectral separation {band}")
    # Principled transmission samples a continuous spectrum. Integrate the
    # CIE 1931 observer times D65 and (1 - Principled Fresnel) at 0.05 nm
    # spacing for wavelengths whose tan(refracted angle) exceeds each edge.
    # In linear Rec.709, some channel responses are negative.
    for offset, expected in ((.485, (.898, 1.032, .100)), (.53, (1.303, .521, -.089)),
                             (.57, (.610, -.041, -.007))):
        lamp = "mat light 0 0 0 emission 1 1 1\n"+"\n".join(plane("light", -1, offset, 4))+"\n"
        got = run(f"spectrum-{offset}", "transmission white eta zero optics zero eta r zero zero x",
                  geometry=PLANE+lamp, cam=cam, lights="", samples=2048)
        compare(f"D65 edge {offset}", got, expected, .018)
    # An index-matched pane in front of the dispersive one cannot select a band.
    pane = (BASE.replace(" m ", " pane ") + "node pane root closure_glass white one zero optics zero eta r zero zero x\n"
            + "bind pane surface root\n" + "\n".join(plane("pane", .5)) + "\n")
    through = run("index-matched", "transmission white eta zero optics zero eta r zero zero x",
                  geometry=pane+PLANE+lamp, cam=cam, lights="", samples=2048)
    compare("index-matched dispersion", through, expected, .018)
    # Daylight has signed Rec.709 components. Roulette must retain negative blue.
    blue = "transmission blue eta zero optics zero eta r zero zero x"
    for roulette in ("", "roulette 0\n"):
        got = run("blue-"+str(bool(roulette)), blue, nodes="node m blue color 0 0 1\n",
                  lights="world 1 1 1 noglossy\n"+roulette, samples=4096)
        compare("signed spectral roulette", got, (0, 0, 1-(.45/2.45)**2), .012)
    reflected = run("spectral-f0", "transmission white index zero optics zero eta inv zero zero x",
                    nodes="node m index value 1.5\nnode m inv value .125\n",
                    lights="world 1 1 1 notransmission\n", samples=8192)
    compare("Principled F0", reflected, (.04,)*3, .003)
    neutral = run("neutral", "glass white eta zero optics zero eta zero zero zero x",
                  geometry=PLANE+edge, cam=cam, lights="")
    compare("dispersion disabled", neutral, [neutral[0]]*3, .0001)
    # The signed standalone anisotropy and the opposite quarter-turn
    # must interchange the axes in both the NDF and the masking function.
    values = []
    for name, amount, rot in (("across", "r", "zero"), ("along", "r", "rot"), ("negative", "minus", "zero")):
        values.append(run(name, f"glass white eta r optics zero eta zero {amount} {rot} x",
                          lights="sun .6 0 .8 0 1 1 1\n", nodes="node m minus value -.45\n"))
    if not values[1][0] > values[0][0]*4 > 0:
        raise AssertionError(f"missing dielectric anisotropy {values}")
    compare("signed anisotropy", values[1], values[2], .0001)
    for i, op in enumerate(("sheet base eta zero one zero one", "sheet white eta r white zero",
                            "subsurface base r white walk white", "glass white eta r optics zero eta r zero zero",
                            "principled white zero r film eta white zero")):
        text = CAM+BASE+"node m fail closure_"+op+"\nbind m surface fail\n"+PLANE
        (folder / f"reject-{i}.br").write_text(text)
        render.reject(text, 1, 1, 1, 1, seed)
    print(f"surface optics seed {seed} passed {render.calls} public CLI checks", flush=True)


def create(folder, seed):
    import bpy
    for name in CASES:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        sc.render.resolution_x = sc.render.resolution_y = N
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
        sc.cycles.samples, sc.cycles.seed = 1024, seed ^ 111
        sc.cycles.sample_clamp_direct = sc.cycles.sample_clamp_indirect = 0
        sc.cycles.pixel_filter_type = "BOX"
        sc.cycles.blur_glossy = 0
        sc.world = bpy.data.worlds.new("World")
        sc.world.use_nodes = True
        sky = 1 if name in {"copper-film", "copper-grazing", "film", "film-glass", "uv-layers", "film-metal", "film-stack"} or (
            name.startswith("sheet") and name not in {"sheet-light", "sheet-shadow", "sheet-edge"}) else 0
        sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (sky, sky, sky, 1)
        bpy.ops.object.camera_add(location=(0, 0, 3))
        sc.camera = bpy.context.object
        sc.camera.data.lens = 100
        if name == "curved":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12)
            bpy.context.object.scale = (.72, .72, .055)
        elif name.startswith(("sheet","refract","sheen","copper")) or name in {"film", "film-glass", "glass-axis", "abbe", "film-metal", "film-stack", "abbe-stack"}:
            bpy.ops.mesh.primitive_plane_add(size=10)
        else:
            bpy.ops.mesh.primitive_cube_add()
            bpy.context.object.scale = (1.1, 1.1, .065)
        obj = bpy.context.object
        mat = bpy.data.materials.new("Optics")
        mat.use_nodes = True
        obj.data.materials.append(mat)
        tree = mat.node_tree
        new, link = tree.nodes.new, tree.links.new
        bsdf = tree.nodes.get("Principled BSDF")
        s = bsdf.inputs
        s["Base Color"].default_value = (.65, .48, .3, 1)
        s["Roughness"].default_value = .3
        if name.startswith("sheet"):
            angle = math.radians(0 if name in {"sheet-light", "sheet-shadow"} else 54)
            sc.camera.location = (3*math.sin(angle), 0, 3*math.cos(angle))
            sc.camera.rotation_euler = (0, angle, 0)
            sc.camera.data.type = "ORTHO"
            sc.camera.data.ortho_scale = .1
            s["Thin Wall"].default_value = True
            s["Transmission Weight"].default_value = 1
            s["Roughness"].default_value = 0
            sc.world.cycles_visibility.glossy = name in {"sheet-film", "sheet-spec"}
            sc.world.cycles_visibility.transmission = not sc.world.cycles_visibility.glossy
            if name == "sheet-back":
                obj.rotation_euler.x = math.pi
            if name == "sheet-film":
                s["Thin Film Thickness"].default_value = 500
                s["Thin Film IOR"].default_value = 1.33
            if name == "sheet-spec":
                s["Specular Tint"].default_value = (.26, .48, .91, 1)
            if name == "sheet-coat":
                s["Coat Weight"].default_value = .72
                s["Coat Roughness"].default_value = 0
                s["Coat Tint"].default_value = (.26, .65, .94, 1)
            if name == "sheet-rough":
                s["Roughness"].default_value = .62
            if name == "sheet-shadow":
                obj.location.z = 4
                bpy.ops.mesh.primitive_plane_add(size=10)
                floor = bpy.data.materials.new("White diffuse")
                floor.use_nodes = True
                diffuse = floor.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
                diffuse.inputs[0].default_value = (1, 1, 1, 1)
                floor.node_tree.links.new(diffuse.outputs[0], floor.node_tree.nodes["Material Output"].inputs[0])
                bpy.context.object.data.materials.append(floor)
                sc.cycles.max_bounces = 1
                bpy.ops.object.light_add(type="SUN", location=(0, 0, 6))
                bpy.context.object.data.angle = 0
                bpy.context.object.data.energy = math.pi
            if name == "sheet-edge":
                # The straight ray reaches x = -tan(54°) behind the sheet.
                # A ray bent by an ordinary glass boundary misses the panel.
                bpy.ops.mesh.primitive_plane_add(size=.55, location=(-math.tan(angle), 0, -1))
                lamp = bpy.data.materials.new("Narrow panel")
                lamp.use_nodes = True
                emission = lamp.node_tree.nodes.new("ShaderNodeEmission")
                lamp.node_tree.links.new(emission.outputs[0], lamp.node_tree.nodes["Material Output"].inputs[0])
                bpy.context.object.data.materials.append(lamp)
            if name == "sheet-light":
                s["Roughness"].default_value = .55
                bpy.ops.object.light_add(type="SUN", location=(0, 0, -3))
                sun = bpy.context.object
                sun.rotation_euler = (math.pi, .18, 0)
                sun.data.angle = 0
                sun.data.energy = .03
        if name.startswith("copper"):
            node = new("ShaderNodeBsdfMetallic")
            node.fresnel_type = "PHYSICAL_CONDUCTOR"
            node.inputs["IOR"].default_value = (.22, .92, 1.1)
            node.inputs["Extinction"].default_value = (3.6, 2.45, 2.15)
            node.distribution = "BECKMANN"
            node.inputs["Roughness"].default_value = .5 if name == "copper-tail" else 0
            link(node.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
            sc.camera.data.lens = 450
            if name == "copper-film":
                node.inputs["Thin Film Thickness"].default_value = 420
                node.inputs["Thin Film IOR"].default_value = 1.38
            if name in {"copper-grazing", "copper-film"}:
                sc.camera.location = (-6, 0, 2)
                sc.camera.rotation_euler = (0, -math.atan2(6,2), 0)
            else:
                bpy.ops.object.light_add(type="SUN")
                bpy.context.object.rotation_euler = (0, .88, 0)
                bpy.context.object.data.angle = 0
                bpy.context.object.data.energy = 3
        if name == "shell":
            # Probe the scale conversion through the public exporter for
            # methods available in this Blender build.
            s["Subsurface Weight"].default_value = 1
            s["Subsurface Scale"].default_value = 1
            saved = bsdf.subsurface_method
            for method in ("BURLEY", "RANDOM_WALK_LEGACY"):
                try:
                    bsdf.subsurface_method = method
                except TypeError:
                    continue
                bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{method}.blend"))
            bsdf.subsurface_method = saved
        if name == "skin-slots":
            bsdf.subsurface_method = "RANDOM_WALK_SKIN"
            s["Subsurface IOR"].default_value = 1.35
            xyz = new("ShaderNodeSeparateXYZ")
            link(new("ShaderNodeNewGeometry").outputs["Position"], xyz.inputs[0])
            gradient = new("ShaderNodeMath")
            gradient.operation = "MULTIPLY_ADD"
            gradient.inputs[1].default_value = .35
            gradient.inputs[2].default_value = .42
            link(xyz.outputs[0], gradient.inputs[0])
            link(gradient.outputs[0], s["Subsurface Radius"])
            # The exit triangle has another material. Intersection is
            # object-local, and the scattering law belongs to the entry.
            obj.data.materials.append(bpy.data.materials.new("Exit"))
            for face in obj.data.polygons:
                face.material_index = int(face.normal.z < 0)
        if name in {"shell", "curved", "skin-slots"}:
            s["Subsurface Weight"].default_value = 1
            s["Subsurface Radius"].default_value = (.3, .26, .19)
            s["Subsurface Scale"].default_value = 1
            s["Subsurface Anisotropy"].default_value = .25
            bpy.ops.object.light_add(type="SUN", location=(0, 0, -3))
            sun = bpy.context.object
            sun.rotation_euler = (math.pi, 0, 0)
            sun.data.angle = 0
            sun.data.energy = math.pi
        if name in {"film-stack","abbe-stack"}:
            other = obj.copy()
            sc.collection.objects.link(other)
            other.location.z = -.3
            other.rotation_euler.x = math.pi
        if name in {"film", "film-glass", "film-metal", "film-stack"}:
            if name in {"film-glass","film-stack"}:
                s = new("ShaderNodeBsdfGlass")
                link(s.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
                s = s.inputs
                s["Color"].default_value = (1, 1, 1, 1)
                # Absorb transmitted rays, so only reflection reaches the sky.
                bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1))
                dark = bpy.data.materials.new("Dark")
                dark.use_nodes = True
                dark.node_tree.links.new(dark.node_tree.nodes.new("ShaderNodeEmission").outputs[0],
                                         dark.node_tree.nodes["Material Output"].inputs["Surface"])
                dark.node_tree.nodes.get("Emission").inputs["Color"].default_value = (0, 0, 0, 1)
                bpy.context.object.data.materials.append(dark)
            else:
                if name == "film-metal":
                    s["Metallic"].default_value = 1
                else:
                    s["Base Color"].default_value = (0, 0, 0, 1)
            s["Roughness"].default_value = 0
            s["IOR"].default_value = 1.5
            s["Thin Film IOR"].default_value = 1.32
            value = new("ShaderNodeValue")
            value.outputs[0].default_value = 380
            link(value.outputs[0], s["Thin Film Thickness"])
        if name == "uv-layers":
            image = bpy.data.images.new("Color", width=2, height=2, float_buffer=True)
            image.pixels[:] = ([.2, .5, .75, 1, .85, .68, .3, 1]*2)
            image.pack()
            tex = new("ShaderNodeTexImage")
            tex.image = image
            link(tex.outputs["Color"], s["Transmission Weight"])
            link(tex.outputs["Color"], s["Coat Tint"])
            s["Coat Weight"].default_value = .35
            s["Coat Roughness"].default_value = .28
        if name in {"abbe","abbe-stack"}:
            sc.camera.location = (-3, 0, 3)
            sc.camera.rotation_euler = (0, -math.pi/4, 0)
            sc.camera.data.lens = 250
            s["Base Color"].default_value = (1, 1, 1, 1)
            s["Roughness"].default_value = 0
            s["Transmission Weight"].default_value = 1
            s["Transmission Dispersion Scale"].default_value = 1
            s["Transmission Dispersion Abbe Number"].default_value = 8
            bpy.ops.mesh.primitive_plane_add(size=10, location=(5.53 if name=="abbe" else 5.86, 0, -1))
            emit = bpy.data.materials.new("White")
            emit.use_nodes = True
            emit.node_tree.links.new(emit.node_tree.nodes.new("ShaderNodeEmission").outputs[0],
                                     emit.node_tree.nodes["Material Output"].inputs["Surface"])
            bpy.context.object.data.materials.append(emit)
        if name.startswith(("refract", "sheen")):
            reflection = name.startswith("sheen")
            node = new("ShaderNodeBsdfSheen" if reflection else "ShaderNodeBsdfRefraction")
            if reflection:
                sc.camera.location = (-5, 0, 3)
                sc.camera.rotation_euler = (0, -math.atan2(5,3), 0)
            else:
                node.distribution = "BECKMANN"
                node.inputs["IOR"].default_value = 1.5
            node.inputs["Color"].default_value = (.9, .55, .25, 1)
            node.inputs["Roughness"].default_value = .65
            link(node.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
            sc.camera.data.lens = 400
            if name == "refract-point":
                bpy.ops.object.light_add(type="POINT", location=(.12, 0, -2))
                lamp = bpy.context.object.data
                lamp.shadow_soft_size = 0
                lamp.energy = 2
            else:
                bpy.ops.object.light_add(type="SUN")
                lamp = bpy.context.object.data
                bpy.context.object.rotation_euler = (0, .45 if reflection else math.pi-.08, 0)
                lamp.angle = 0
                lamp.energy = 3 if reflection else .04
        if name == "glass-axis":
            glass = new("ShaderNodeBsdfGlass")
            glass.distribution = "GGX"
            glass.inputs["Roughness"].default_value = .5
            glass.inputs["Anisotropy"].default_value = -.5
            link(glass.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
            bpy.ops.object.light_add(type="SUN", location=(0, 0, 3))
            sun = bpy.context.object
            sun.rotation_euler = (0, .4, 0)
            sun.data.angle = 0
            sun.data.energy = 3
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{name}.blend"))
        sc.render.filepath = str(folder / f"{name}.exr")
        bpy.ops.render.render(write_still=True)
        px = list(bpy.data.images.load(sc.render.filepath, check_existing=False).pixels)
        (folder / f"{name}.json").write_text(json.dumps([px[i:i+3] for i in range(0, len(px), 4)]))


def live(render, folder, args):
    from portal_mirror import export
    from shader_layers import mean
    cmd = [args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
           "-P", __file__, "--", folder, str(args.seed)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    (folder / "cycles.log").write_text(proc.stdout+proc.stderr)
    if proc.returncode:
        raise AssertionError(proc.stdout[-1000:]+proc.stderr[-1000:])
    failures = []
    for method in ("BURLEY", "RANDOM_WALK_LEGACY"):
        scene = folder / f"{method}.blend"
        if not scene.exists():
            continue
        path = scene.with_suffix(".br")
        code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py", scene, path)
        if code or warnings:
            raise AssertionError((method, warnings, log[-500:]))
        nodes = {row[2]: row[3:] for row in map(str.split, path.read_text().splitlines()) if row[:1] == ["node"]}
        closure = next(row for row in nodes.values() if row[0] == "closure_subsurface")
        scale = nodes[closure[2]]
        if scale[0] != "mul" or abs(float(nodes[scale[2]][1]) - .25/math.pi) > 1e-8:
            raise AssertionError((method, closure, scale))
        print(f"{method} exported radius scale 0.25/pi")
    for name in CASES:
        path = folder / f"{name}.br"
        code, log, warnings = export(args.blender, ROOT / "tools/export_blender.py", folder / f"{name}.blend", path)
        (folder / f"{name}.log").write_text(log)
        if code or warnings or " surface " not in path.read_text():
            failures.append(f"{name} failed export {warnings or log[-500:]}")
            continue
        ref = json.loads((folder / f"{name}.json").read_text())
        got = render.file(path, N, N, 2048, 2 if name == "sheet-shadow" else 10, args.seed)
        delta = max(abs(a-b) for a, b in zip(mean(got), mean(ref)))
        rmse = math.sqrt(sum((x-y)**2 for a, b in zip(got, ref, strict=True)
                             for x, y in zip(a, b, strict=True)) / (N*N*3))
        print(f"{name} Cycles max channel mean error {delta:.6f}, linear RGB RMSE {rmse:.6f}", flush=True)
        if min(mean(ref)) <= 0 or delta > .015 or rmse > .035:
            failures.append(f"{name} got {mean(got)} vs Cycles {mean(ref)}")
    if failures:
        raise AssertionError("\n".join(failures))


def main():
    from cycles_parity import Render
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--seed", type=int, default=4703)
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
            dst = failure_dir(args.artifacts, f"surface-optics-{args.seed}-")
            replay = shlex.join([sys.executable, __file__, args.exe, "--seed", str(args.seed), "--blender",
                                 args.blender])
            (folder / "replay.txt").write_text(f"{replay}\n{error}\n")
            shutil.copytree(folder, dst, dirs_exist_ok=True)
            raise SystemExit(f"surface_optics: {error}\nSaved {dst}\nReplay: {replay}") from error


if __name__ == "__main__":
    if "bpy" in sys.modules:
        create(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
