# SPDX-License-Identifier: GPL-3.0-or-later
"""One disposable Blender process per proposed counterexample."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import configure, cycles, export, inspect_scene, pfm


def trees():
    for kind in ("materials", "worlds", "lights", "node_groups"):
        for owner in getattr(bpy.data, kind):
            tree = owner if kind == "node_groups" else owner.node_tree
            if tree and not owner.library and owner.users and tree.type == "SHADER":
                yield kind, owner.name, tree


def actions(scene):
    # Enumerate again after saving. Removing an object may also retire an
    # entire material, and socket indices can change with node operations.
    for c in scene.collection.children_recursive:
        if not c.library and scene.camera not in c.all_objects[:] and c.all_objects:
            yield ["collections", c.name]
    for obj in scene.objects:
        if obj != scene.camera and not obj.library:
            yield ["lights" if obj.type == "LIGHT" else "objects", obj.name]
    for kind, name, tree in trees():
        for node in tree.nodes:
            key = [kind, name, node.name]
            if node.type.startswith("OUTPUT_") or node.type == "GROUP_OUTPUT":
                continue
            yield ["nodes", *key]
            constant = node.type in {"VALUE", "RGB"}
            for index, socket in enumerate(node.outputs if constant else node.inputs):
                if socket.is_linked and not constant:
                    yield ["links", *key, index, socket.name]
                elif socket.enabled and socket.type in {"RGBA", "VECTOR", "VALUE", "INT"}:
                    value = socket.default_value
                    vector = socket.type in {"RGBA", "VECTOR"}
                    old = list(value) if vector else value
                    simple = [round(v) for v in old] if vector else round(old)
                    if simple != old:
                        yield ["values", *key, index, socket.name, simple]
            if node.type in {"TEX_IMAGE", "TEX_ENVIRONMENT"}:
                projection = "FLAT" if node.type == "TEX_IMAGE" else "EQUIRECTANGULAR"
                for prop, default in (("extension", "REPEAT"), ("interpolation", "Linear"),
                                      ("projection", projection)):
                    if hasattr(node, prop) and getattr(node, prop) != default:
                        yield ["sampling", *key, prop, default]
    for im in bpy.data.images:
        if im.users and not im.library and im.source == "FILE":
            if im.alpha_mode != "STRAIGHT":
                yield ["images", im.name, "alpha_mode", "STRAIGHT"]
            if im.colorspace_settings.name != "sRGB":
                yield ["images", im.name, "colorspace", "sRGB"]
    for owner, field, value in (("render", "use_motion_blur", False),
                                ("render", "film_transparent", False),
                                ("cycles", "film_exposure", 1.0),
                                ("cycles", "blur_glossy", 0.0),
                                ("cycles", "use_light_tree", False),
                                ("cycles", "volume_bounces", 0),
                                ("cycles", "glossy_bounces", 0),
                                ("cycles", "transmission_bounces", 0),
                                ("cycles", "diffuse_bounces", 0)):
        if getattr(getattr(scene, owner), field) != value:
            yield ["settings", owner, field, value]
    for light in bpy.data.lights:
        if not light.library and light.users and light.energy != 1:
            yield ["energy", light.name]


def change(scene, edit):
    phase, name, *args = edit
    if phase == "collections":
        bpy.data.collections.remove(bpy.data.collections[name])
    elif phase in {"lights", "objects"}:
        bpy.data.objects.remove(scene.objects[name], do_unlink=True)
    elif phase == "energy":
        bpy.data.lights[name].energy = 1
    elif phase == "settings":
        setattr(getattr(scene, name), *args)
    elif phase == "images":
        im = bpy.data.images[name]
        if args[0] == "colorspace":
            im.colorspace_settings.name = args[1]
        else:
            im.alpha_mode = args[1]
    else:
        owner = getattr(bpy.data, name)[args[0]]
        tree = owner if name == "node_groups" else owner.node_tree
        node = tree.nodes[args[1]]
        if phase == "nodes":
            tree.nodes.remove(node)
        elif phase == "sampling":
            setattr(node, *args[2:])
        elif phase == "links":
            for link in node.inputs[args[2]].links:
                tree.links.remove(link)
        elif phase == "values":
            sockets = node.outputs if node.type in {"VALUE", "RGB"} else node.inputs
            sockets[args[2]].default_value = args[-1]


def intervene(scene, probe):
    count = 0
    if probe == "lighting":
        for obj in scene.objects:
            if obj.type == "LIGHT" and not obj.hide_render:
                obj.hide_render = True
                count += 1
        if scene.world:
            scene.world = None
            count += 1
    for kind, _, tree in trees():
        if kind not in {"materials", "node_groups"}:
            continue
        for node in list(tree.nodes):
            if probe == "emission" and node.type == "OUTPUT_MATERIAL" and node.is_active_output:
                white = tree.nodes.new("ShaderNodeEmission")
                tree.links.new(white.outputs[0], node.inputs["Surface"])
                count += 1
            if probe == "material-inputs":
                for socket in node.inputs:
                    for link in list(socket.links):
                        if (node.type.startswith("BSDF_") or node.type == "EMISSION" or
                                (node.type == "OUTPUT_MATERIAL" and link.from_socket.type != "SHADER")):
                            tree.links.remove(link)
                            count += 1
    return count


def auxiliary(scene, args, meta):
    # New Blender files can put each pass in its own EXR part.
    import numpy as np
    import OpenEXR

    layer = bpy.context.view_layer
    layer.use_pass_z = layer.use_pass_normal = True
    settings = scene.render.image_settings
    settings.media_type = "MULTI_LAYER_IMAGE"
    settings.file_format, settings.color_depth = "OPEN_EXR_MULTILAYER", "32"
    exr = args.out / "passes.exr"
    if "FINISHED" not in bpy.ops.render.render(write_still=False):
        raise RuntimeError("Cycles render cancelled")
    bpy.data.images["Render Result"].save_render(str(exr), scene=scene)
    with OpenEXR.File(str(exr), separate_channels=True) as frame:
        channels = {name: channel.pixels for part in frame.parts for name, channel in part.channels.items()}
        if args.probe == "geometry":
            z = channels[layer.name + ".Depth.Z"]
            pfm(args.out / "cycles-depth.pfm", np.where(z >= 1e10, 0, z), meta)
        else:
            n = [channels[layer.name + ".Normal." + c] for c in "XYZ"]
            pfm(args.out / "cycles-normal.pfm", np.stack(n, -1), meta)
    exr.unlink()


def main():
    out = Path.cwd()
    args = SimpleNamespace(**json.loads((out / "request.json").read_text()), out=out,
                           mutation="none", mutation_seed=None, aux=True)
    meta = dict(stage="load", dependencies=[], blender=bpy.app.build_hash.decode())

    def stage(name):
        meta["stage"] = name
        (out / "meta.json").write_text(json.dumps(meta))

    def load(path, root):
        if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False):
            raise RuntimeError("load cancelled")
        scene = bpy.context.scene
        meta["dependencies"] = []
        inspect_scene(scene, root, meta, set())
        if any(lib.is_missing for lib in bpy.data.libraries):
            raise ValueError("missing linked library")
        return scene

    stage("load")
    if bpy.app.version[:2] != (5, 3) or bpy.app.online_access or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise ValueError("requires Blender 5.3 offline with autoexec disabled")
    scene = load(args.source, Path(args.root))
    stage("edit")
    if args.save:
        allowed = {json.dumps(a) for a in actions(scene)}
        for edit in args.edits:
            if json.dumps(edit) not in allowed:
                raise ValueError("stale reduction")
            change(scene, edit)
        bpy.data.orphans_purge(do_recursive=True)
        stage("pack")
        if any(d["status"] == "present" for d in meta["dependencies"]):
            bpy.ops.file.pack_all()
            if bpy.data.libraries:
                bpy.ops.file.pack_libraries()
        path = out / "case.blend"
        bpy.context.preferences.filepaths.save_version = 0
        if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, copy=True):
            raise RuntimeError("save cancelled")
        scene = load(path, out)
        if any(d["status"] == "present" for d in meta["dependencies"]):
            raise ValueError("unpacked dependency remains")
    args.aux = args.probe in {"geometry", "normals"}
    if args.probe:
        meta["interventions"] = intervene(scene, args.probe)
    meta["actions"] = list(actions(scene))
    meta["complexity"] = dict(objects=len(scene.objects), lights=sum(o.type == "LIGHT" for o in scene.objects),
                              nodes=sum(len(t.nodes) for _, _, t in trees()),
                              links=sum(len(t.links) for _, _, t in trees()),
                              images=meta["packed_images"], edits=len(meta["actions"]))
    configure(scene, args, meta)
    stage("export")
    export(args)
    scene.render.use_freestyle = False
    stage("cycles")
    for i, seed in enumerate(args.seeds):
        scene.cycles.seed = seed
        if args.aux:
            auxiliary(scene, args, meta)
        else:
            cycles(scene, args, meta)
        for path in out.glob("cycles*.pfm"):
            path.rename(out / f"{i}-{path.name}")
    stage("done")


if __name__ == "__main__":
    main()
