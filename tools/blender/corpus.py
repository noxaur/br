# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender subprocess for tools/corpus.py. Only open inputs with autoexec disabled."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import runpy
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest_snapshot import expand, inactive_paths  # noqa: E402


class Unsupported(Exception):
    pass


def inspect_scene(scene, root, meta, cached_particles):
    render = scene.render
    trees = list(bpy.data.node_groups)
    for collection in (bpy.data.materials, bpy.data.worlds, bpy.data.lights):
        trees.extend(item.node_tree for item in collection if item.node_tree)
    nodes = {node.bl_idname for tree in trees for node in tree.nodes}
    features = nodes | {f"object:{obj.type}" for obj in scene.objects}
    features.update(f"light:{obj.data.type}" for obj in scene.objects if obj.type == "LIGHT")
    if scene.camera and scene.camera.type == "CAMERA":
        features.add(f"camera:{scene.camera.data.type}")
    if render.use_motion_blur:
        features.add("motion_blur")
    if render.film_transparent:
        features.add("film_transparent")
    meta.update(scene=scene.name, frame=scene.frame_current_final, features=sorted(features),
                camera=scene.camera.name if scene.camera else None, transparent=render.film_transparent,
                source_engine=render.engine, source_size=[render.resolution_x, render.resolution_y,
                                                          render.resolution_percentage],
                packed_images=sum(bool(im.packed_file) for im in bpy.data.images))
    # Blender opens linked libraries while loading. This post-load audit is not a sandbox.
    # New factory scenes link bundled brush libraries even without using them.
    brushes = Path(bpy.utils.resource_path("LOCAL")) / "datafiles/assets/brushes"
    # Appending a data-block stores the source .blend as provenance.
    # blend_paths includes those weak references, even for a clipboard paste.
    # Match original spellings before Blender translates Windows/relative paths.
    # Keep any path also used as a real input, including the same filename.
    owners = bpy.data.file_path_map(include_libraries=True)
    strong = {name for names in owners.values() for name in names}
    weak = Counter(owner.library_weak_reference.filepath for owner in owners
                   if owner.library_weak_reference and not owner.library)
    names = bpy.utils.blend_paths(absolute=False, packed=False)
    absolute = bpy.utils.blend_paths(absolute=True, packed=False)
    counts = Counter(names)
    # Blender 5 retains the original library path for embedded archives.
    # Only accept fully packed users and the archive's empty parent record.
    archives = {lib.filepath for lib in bpy.data.libraries if getattr(lib, "is_archive", False)}
    for owner, paths in owners.items():
        if isinstance(owner, bpy.types.Library):
            embedded = (getattr(owner, "is_archive", False) or
                        (getattr(owner, "archive_libraries", ()) and not any(owner.version)))
        else:
            embedded = getattr(owner, "is_linked_packed", False) and not owner.is_missing
        if not embedded:
            archives.difference_update(paths)
    # One automatic cache directory can belong to many particle systems.
    # Every occurrence must be inactive, including duplicate uses by one owner.
    visited = []
    bpy.data.file_path_foreach(lambda owner, raw, meta: visited.append((owner, raw)) and None, flags=set())
    reasons = inactive_paths(visited)
    uses = Counter(name for _, name in visited)
    inactive = {name: reasons[owner, name] for owner, name in visited if (owner, name) in reasons
                and uses[name] == counts[name]}
    for owner, name in visited:
        if (owner, name) not in reasons:
            inactive.pop(name, None)
    # A fluid domain references a populated directory, not a single file.
    domains = Counter(name for owner, name in visited if owner.id_type == "OBJECT" and any(
        m.type == "FLUID" and m.domain_settings and m.domain_settings.cache_directory == name
        for m in owner.modifiers))
    particles = Counter(name for owner, name in visited if owner.id_type == "OBJECT"
                        and owner.particle_systems and name.startswith("//blendcache_"))
    tiled = {}
    for owner, name in visited:
        if owner.id_type == "IMAGE" and ("<UDIM>" in name or "<UVTILE>" in name):
            tiled.setdefault(name, []).append(owner)
    particle_dirs = set()
    required = {}
    for name, raw in zip(names, absolute, strict=True):
        if not raw:
            continue
        if name in inactive:
            meta.setdefault("inactive_paths", {})[Path(name).name] = inactive[name]
        elif name in archives and counts[name] == sum(lib.filepath == name for lib in bpy.data.libraries):
            meta.setdefault("embedded_libraries", []).append(Path(name).name)
        elif name not in strong and weak[name] == counts[name]:
            meta.setdefault("provenance", []).append(Path(raw).name)
        else:
            if name in tiled and len(tiled[name]) == uses[name] == counts[name] and Path(raw).resolve().is_relative_to(root):
                for image in tiled[name]:
                    present, missing = expand(image, raw)
                    for tile in present + missing or [raw]:
                        required[tile] = False
                continue
            directory = domains[name] + particles[name] == uses[name] == counts[name]
            if particles[name]:
                particle_dirs.add(raw)
            required[raw] = required.get(raw, True) and directory
    for raw in sorted(required):
        path = Path(raw).resolve()
        if path.parent == brushes and path.match("essentials_brushes-*.blend") and path.is_file():
            meta["dependencies"].append(dict(path=path.name, status="blender_builtin"))
        elif not path.is_relative_to(root):
            meta["dependencies"].append(dict(path=raw, status="outside_root"))
        elif required[raw]:
            files = 0
            if path.is_dir():
                for entry in path.rglob("*"):
                    if entry.is_symlink() or not entry.resolve().is_relative_to(root):
                        raise Unsupported("external path escapes the asset root")
                    if entry.is_file() and (raw not in particle_dirs or entry in cached_particles):
                        files += 1
            meta["dependencies"].append(dict(path=str(path.relative_to(root)), files=files,
                                             status="present" if files else "missing"))
        elif not path.is_file():
            meta["dependencies"].append(dict(path=str(path.relative_to(root)), status="missing"))
        else:
            meta["dependencies"].append(dict(path=str(path.relative_to(root)), status="present"))
    if any(dep["status"] == "outside_root" for dep in meta["dependencies"]):
        raise Unsupported("external path escapes the asset root")
    if any(dep["status"] == "missing" for dep in meta["dependencies"]):
        raise FileNotFoundError("unresolved external files (see dependencies)")
    if bpy.app.autoexec_fail or any(text.use_module for text in bpy.data.texts):
        raise Unsupported("blocked executable content required by scene")
    color = bpy.data.colorspace
    meta.update(working_space=color.working_space, ocio_source=color.ocio_config_source)
    if color.ocio_config_source != "BLENDER" or color.working_space_interop_id not in {
            "lin_rec709_scene", "lin_ap1_scene", "lin_rec2020_scene"}:
        raise Unsupported("unsupported scene-linear working space")
    meta["working_space_id"] = color.working_space_interop_id
    # Built-in nodes can use the OSL backend without user-supplied code.
    scripts = []
    custom = [camera for camera in bpy.data.cameras if camera.type == "CUSTOM"]
    if "ShaderNodeScript" in nodes or custom:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        try:
            import osl_subset
            scripts = [n for tree in trees for n in tree.nodes if n.bl_idname == "ShaderNodeScript"]
            if custom:
                if not scene.camera or custom != [scene.camera.data] or render.use_multiview or render.use_motion_blur:
                    raise Unsupported("unsupported custom camera rig")
                aspect = render.resolution_x * render.pixel_aspect_x / (render.resolution_y * render.pixel_aspect_y)
                meta["osl_camera"] = osl_subset.camera_model(custom[0], aspect)
            meta["osl_closures"] = [osl_subset.recognize(n) for n in scripts]
        except (ValueError, ImportError, ArithmeticError, LookupError, TypeError, SyntaxError, RecursionError) as exc:
            raise Unsupported(str(exc)) from exc
        finally:
            sys.path.pop(0)
    if not scene.camera or scene.camera.type != "CAMERA":
        import uv_bake
        try:
            meta["bake"] = uv_bake.describe(scene)
        except ValueError as exc:
            raise Unsupported(str(exc)) from exc
        meta["outputs"] = [dict(layer=bpy.context.view_layer.name, view=None, bake=meta["bake"]["kind"])]
        meta["transparent"] = False
        return scripts
    camera = scene.camera.data
    if camera.type == "PANO" and camera.panorama_type not in {
            "EQUIRECTANGULAR", "FISHEYE_EQUIDISTANT", "MIRRORBALL", "FISHEYE_EQUISOLID",
                "FISHEYE_LENS_POLYNOMIAL", "EQUIANGULAR_CUBEMAP_FACE", "CENTRAL_CYLINDRICAL"}:
        raise Unsupported(f"unsupported panorama projection {camera.panorama_type}")
    layers = [layer for layer in scene.view_layers if layer.use]
    if not layers:
        raise Unsupported("no enabled view layers")
    views = [None]
    if render.use_multiview:
        views = [view.name for view in render.views if view.use]
        if render.views_format != "STEREO_3D" or not views or set(views) - {"left", "right"}:
            raise Unsupported("unsupported multiview camera rig")
        if camera.stereo.convergence_mode == "TOE" or camera.type == "ORTHO":
            raise Unsupported("unsupported stereo convergence")
    meta["outputs"] = [dict(layer=layer.name, view=view, authored_combined=layer.use_pass_combined)
                       for layer in layers for view in views]
    return scripts


def configure(scene, args, meta):
    r, c = scene.render, scene.cycles
    dimensions = meta["bake"]["size"] if "bake" in meta else (r.resolution_x, r.resolution_y)
    scale = args.size / max(dimensions)
    width, height = (round(value * scale) for value in dimensions)
    if "bake" in meta and (args.aux or args.mutation != "none"):
        raise Unsupported("unsupported auxiliary pass or mutation on UV bake")
    if min(width, height) < 4:
        raise Unsupported("short edge below Blender's four pixel minimum")
    r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage = "CYCLES", width, height, 100
    r.use_compositing = r.use_sequencer = r.use_stamp = False
    r.use_render_cache = r.use_border = r.use_crop_to_border = False
    r.use_auto_generate_texture_cache = r.use_texture_cache = False
    r.threads_mode, r.threads = "FIXED", 2
    r.filepath = str(args.out / "cycles.exr")
    c.device, c.pixel_filter_type, c.use_layer_samples = "CPU", "BOX", "IGNORE"
    c.use_adaptive_sampling = c.use_denoising = c.use_animated_seed = c.use_sample_subset = False
    c.time_limit = c.sample_clamp_direct = c.sample_clamp_indirect = 0
    c.samples, c.seed, c.max_bounces = args.spp, args.seed, args.depth - 1
    if (c.samples, c.seed, c.max_bounces) != (args.spp, args.seed, args.depth - 1):
        raise Unsupported("requested settings outside Cycles limits")
    # Independent choices allow reduction to either component without changing its value.
    mutation_seed = args.seed if args.mutation_seed is None else args.mutation_seed
    bits = hashlib.sha256(f"br-mutation-v1/{mutation_seed}".encode()).digest()
    if args.mutation in ("exposure", "both"):
        before = c.film_exposure
        c.film_exposure *= (0.5, 1.5)[bits[0] % 2]
        meta["mutations"].append(dict(field="film_exposure", before=before, after=c.film_exposure))
    if args.mutation in ("shift", "both"):
        cam = scene.camera.data
        if cam.type not in ("PERSP", "ORTHO"):
            raise Unsupported("camera shift requires perspective or orthographic projection")
        before = cam.shift_x
        cam.shift_x += (-0.0625, 0.0625)[bits[1] % 2]
        meta["mutations"].append(dict(field="shift_x", before=before, after=cam.shift_x))
    meta.update(width=width, height=height, seed=c.seed, spp=c.samples, cycles_max_bounces=c.max_bounces,
                pixel_filter=c.pixel_filter_type, view_layer=bpy.context.view_layer.name)


def export_job(scene, args, meta):
    if "bake" in meta:
        import uv_bake
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        try:
            uv_bake.export(scene, args.out / "scene.br")
        except ValueError as exc:
            raise Unsupported(str(exc)) from exc
        finally:
            sys.path.pop(0)
        return
    window = bpy.context.window
    previous = window.view_layer
    enabled = [(layer, layer.use) for layer in scene.view_layers]
    multi = scene.render.use_multiview
    try:
        # The reference engine renders the complete job. The collection
        # engine evaluates each layer separately, without stereo duplication.
        scene.render.use_multiview = False
        for i, output in enumerate(meta["outputs"]):
            window.view_layer = scene.view_layers[output["layer"]]
            for layer, _ in enabled:
                layer.use = layer == window.view_layer
            folder = args.out / f"output-{i}" if i else args.out
            folder.mkdir(exist_ok=True)
            export(folder, output["view"])
    finally:
        for layer, use in enabled:
            layer.use = use
        window.view_layer = previous
        scene.render.use_multiview = multi


def export(folder, view):
    script = Path(__file__).resolve().with_name("export_blender.py")
    if not script.is_file():
        script = script.parent.parent / script.name
    original = sys.argv
    try:
        sys.argv = [str(script), "--", str(folder / "scene.br"), "--report",
                    str(folder / "compatibility.json"), "--grease-pencil"]
        if view:
            sys.argv.extend(["--eye", view])
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        # The public exporter rejects some camera and shutter inputs via SystemExit.
        if str(exc).startswith("export_blender:"):
            raise Unsupported(str(exc)) from exc
        raise RuntimeError(str(exc)) from exc
    finally:
        sys.argv = original


def pfm(path, pixels, meta):
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    if pixels.shape != (meta["height"], meta["width"], 3) or not np.isfinite(pixels).all():
        raise ValueError(f"invalid {path.name} image")
    with path.open("wb") as stream:
        stream.write(f"PF\n{meta['width']} {meta['height']}\n-1.0\n".encode())
        # EXR and PNG start at the top. br's little-endian PFM starts at the bottom.
        stream.write(pixels[::-1].astype("<f4", copy=False).tobytes())


def cycles(scene, args, meta):
    if "bake" in meta:
        import uv_bake
        pixels = uv_bake.reference(scene, meta["width"], meta["height"])
        pfm(args.out / "cycles.pfm", pixels, meta)
        return
    import OpenEXR

    for layer in scene.view_layers:
        if layer.use:
            layer.use_pass_combined = layer.use_pass_z = layer.use_pass_normal = True
    im = scene.render.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"
    im.file_format, im.color_depth, im.color_mode = "OPEN_EXR_MULTILAYER", "32", "RGBA"
    im.color_management = "FOLLOW_SCENE"
    if scene.render.use_multiview:
        im.views_format = "MULTIVIEW"
        # Multipart EXRs split views into separate files in Blender 5.3.
        im.use_exr_interleave = True
    exr = args.out / "cycles.exr"
    try:
        if "FINISHED" not in bpy.ops.render.render(write_still=scene.render.use_multiview):
            raise RuntimeError("Cycles render cancelled")
        if not scene.render.use_multiview:
            bpy.data.images["Render Result"].save_render(str(exr), scene=scene)
        with OpenEXR.File(str(exr), separate_channels=True) as frame:
            # Blender 5.3 can write each render pass in a separate EXR part.
            channels = {name: channel for part in frame.parts for name, channel in part.channels.items()}

            for i, output in enumerate(meta["outputs"]):
                folder = args.out / f"output-{i}" if i else args.out

                def read(name):
                    group, component = name.split(".")
                    key = [output["layer"], group, output["view"], component]
                    return channels[".".join(part for part in key if part)].pixels

                pfm(folder / "cycles.pfm", np.stack([read("Combined." + c) for c in "RGB"], -1), meta)
                if args.aux:
                    pfm(folder / "cycles-alpha.pfm", read("Combined.A"), meta)
                    z = read("Depth.Z")
                    pfm(folder / "cycles-depth.pfm", np.where(z >= 1e10, 0, z), meta)
                    pfm(folder / "cycles-normal.pfm", np.stack([read("Normal." + c) for c in "XYZ"], -1), meta)
    finally:
        exr.unlink(missing_ok=True)


def baseline(scene, args, meta):
    import OpenImageIO as oiio

    if args.mutation != "none" or scene.display_settings.display_device != "sRGB":
        return dict(status="skipped", detail="requires unmutated sRGB display")
    # Save through Blender's actual view, look, exposure and gamma. Both PNGs are
    # decoded into display-linear sRGB, which is distinct from scene-linear RGB.
    def decode(path):
        image = oiio.ImageInput.open(str(path))
        if image is None:
            raise ValueError("cannot read PNG")
        with closing(image):
            spec = image.spec()
            if image.format_name() != "png" or (spec.width, spec.height) != (meta["width"], meta["height"]):
                raise Unsupported(f"expected matching PNG, got {spec.width}x{spec.height}")
            space = spec.get_string_attribute("oiio:ColorSpace", "sRGB").lower()
            if spec.nchannels not in (3, 4) or space not in {"srgb", "srgb_rec709_scene", "srgb_rec709_display"}:
                raise Unsupported("expected sRGB color PNG")
            pixels = image.read_image(format=oiio.FLOAT)
            if spec.nchannels == 4 and not np.all(pixels[:, :, 3] == 1):
                raise Unsupported("non-opaque display comparison")
            rgb = pixels[:, :, :3]
            return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    display = args.out / "cycles-display.png"
    try:
        ref = decode(args.baseline)
        im = scene.render.image_settings
        im.media_type, im.file_format, im.color_mode, im.color_depth = "IMAGE", "PNG", "RGBA", "16"
        scene.render.dither_intensity = 0
        bpy.data.images["Render Result"].save_render(str(display), scene=scene)
        fresh = decode(display)
        pfm(args.out / "baseline.pfm", ref, meta)
        pfm(args.out / "cycles-display.pfm", fresh, meta)
        return dict(status="ok", detail="display-linear sRGB, Cycles scene view vs upstream PNG")
    except Unsupported as exc:
        return dict(status="skipped", detail=str(exc))
    finally:
        display.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--spp", type=int, default=8)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mutation-seed", type=int)
    parser.add_argument("--mutation", choices=("none", "exposure", "shift", "both"), default="none")
    parser.add_argument("--aux", action="store_true")
    parser.add_argument("--baseline", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--export-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve(strict=True)
    meta = dict(schema=1, blender=bpy.app.version_string, build=bpy.app.build_hash.decode(),
                status="error", detail="", stage="preflight", mutations=[], dependencies=[], features=[])

    def save():
        tmp = args.out / "metadata.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")
        tmp.replace(args.out / "metadata.json")

    try:
        flags = set(sys.argv[:sys.argv.index("--")])
        if ("--factory-startup" not in flags or not {"--disable-autoexec", "-Y"} & flags
                or "--offline-mode" not in flags or not bpy.app.background
                or bpy.context.preferences.filepaths.use_scripts_auto_execute or bpy.app.online_access):
            raise Unsupported("require -b --factory-startup --disable-autoexec --offline-mode")
        if not 4 <= args.size <= 1024 or not 1 <= args.spp <= 65536 or not 1 <= args.depth <= 1024:
            raise Unsupported("outside corpus render limits")
        source = args.input.resolve(strict=True)
        if not source.is_relative_to(root) or source.suffix.lower() != ".blend":
            raise Unsupported("expected .blend under asset root")
        # Opening the file can write a new .bphys frame. Only count inputs
        # already present in the staged source before Blender evaluated it.
        cache = source.with_name("blendcache_" + source.stem)
        cached_particles = set() if cache.is_symlink() else set(cache.glob("*.bphys"))
        if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False):
            raise RuntimeError("load cancelled")
        scene = bpy.context.scene
        scripts = inspect_scene(scene, root, meta, cached_particles)
        configure(scene, args, meta)
        if not args.preflight:
            meta["stage"] = "export"
            save()
            export_job(scene, args, meta)
            if not args.export_only:
                meta["stage"] = "cycles"
                save()
                # Keep the authored switch visible to the exporter and its omission report.
                scene.render.use_freestyle = False
                if scripts:
                    from osl_subset import prepare_reference
                    prepare_reference(scripts)
                if "osl_camera" in meta:
                    from osl_subset import reference_camera
                    reference_camera(scene.camera.data, meta["osl_camera"])
                cycles(scene, args, meta)
                if args.baseline:
                    try:
                        meta["baseline"] = baseline(scene, args, meta)
                    except Exception as exc:
                        meta["baseline"] = dict(status="error", detail=str(exc))
        meta["status"] = "ok"
    except Unsupported as exc:
        meta.update(status="unsupported", detail=str(exc))
    except FileNotFoundError as exc:
        if meta["stage"] != "preflight":
            meta["detail"] = str(exc)
            raise
        meta.update(status="missing_dependency", detail=str(exc))
    except Exception as exc:
        meta["detail"] = str(exc)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
