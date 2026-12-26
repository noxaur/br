# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Per William Krogstad-Østensen
# See licenses/GPL-3.0-or-later.txt for the Blender integration license.
"""Snapshot a loaded Blender scene for tools/ingest.py. Runs inside Blender. See docs/ingestion.md.

Nothing here runs embedded scripts, saves the .blend or writes outside the output folder.
"""
from collections import Counter
from contextlib import ExitStack
import glob
import hashlib
import json
import math
import os
import re

import bpy
import numpy as np

SNAPSHOT_VERSION = 1
# Interface data-blocks. They hold window layouts, not scene semantics.
UI_COLLECTIONS = {"window_managers", "screens", "workspaces"}
# Derived, per-session or host-dependent values. Everything else is recorded.
SKIP_PROPS = {"rna_type", "session_uid", "is_evaluated", "original", "users", "tag", "preview", "deep_hash",
              "is_runtime_data", "id_data", "is_dirty", "is_modified", "is_in_memory", "bindcode", "dimensions",
              "location_absolute", "internal_links", "is_editable", "evaluated_depsgraph", "depsgraph",
              "is_property_set", "statistics", "tool_settings", "is_loaded", "execution_time"}
SKIP_STRUCTS = {"Depsgraph", "Window", "Screen", "Area", "Region", "Context", "WindowManager", "WorkSpace",
                "ToolSettings", "ImagePreview", "TextLine"}
# Element storage of authored geometry. The source bytes keep it. The evaluated snapshot expands it.
BULK = {
    "Mesh": {"vertices", "edges", "loops", "polygons", "loop_triangles", "loop_triangle_polygons",
             "vertex_normals", "polygon_normals", "corner_normals", "attributes", "color_attributes",
             "uv_layers", "vertex_colors", "skin_vertices", "polygon_layers_float", "polygon_layers_int",
             "polygon_layers_string", "vertex_layers_float", "vertex_layers_int", "vertex_layers_string"},
    "Curves": {"points", "curves", "position_data", "curve_offset_data", "normals", "attributes",
               "color_attributes"},
    "PointCloud": {"points", "attributes", "color_attributes"},
    "ParticleSystem": {"particles", "child_particles"},
    "ShapeKey": {"data", "points"},
    "Image": {"pixels"},
    "Text": {"lines"},
    "GreasePencilDrawing": {"attributes", "color_attributes", "strokes"},
}
COLLECTION_LIMIT = 65536
DEPTH_LIMIT = 24
ATTRIBUTE_LAYOUT = {
    "FLOAT": ("value", "<f4", 1), "INT": ("value", "<i4", 1), "BOOLEAN": ("value", "?", 1),
    "INT8": ("value", "<i4", 1), "FLOAT_VECTOR": ("vector", "<f4", 3), "FLOAT2": ("vector", "<f4", 2),
    "FLOAT_COLOR": ("color", "<f4", 4), "BYTE_COLOR": ("color", "<f4", 4), "QUATERNION": ("value", "<f4", 4),
    "FLOAT4X4": ("value", "<f4", 16), "INT16_2D": ("value", "<i4", 2), "INT32_2D": ("value", "<i4", 2),
}
HAIR_STEP_LIMIT = 4_000_000


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def number(x):
    x = float(x)
    if math.isfinite(x):
        return x
    return {"float": "nan" if x != x else ("inf" if x > 0 else "-inf")}


def redact(text, what):
    """Identify embedded code by digest. It is data here and is never run or repeated."""
    return dict(omitted=what, sha256=hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest(),
                length=len(text))


class Diagnostics:
    def __init__(self):
        self.items = {}

    def add(self, code, severity, subject, detail):
        self.items[(code, subject)] = dict(code=code, severity=severity, subject=subject, detail=detail)

    def sorted(self):
        return [self.items[key] for key in sorted(self.items)]


class Paths:
    """Resolve the files a scene names and keep them inside one root."""

    def __init__(self, root, remap=None):
        self.root = os.path.abspath(root)
        self.real = os.path.realpath(root)
        self.remap = remap or {}
        # Exact path strings that the snapshot writes in root-relative form.
        self.normal = {}

    def inside(self, path):
        """Return the root-relative POSIX path, or None outside the root."""
        path = os.path.normpath(path)
        for base, candidate in ((self.root, path), (self.real, os.path.realpath(path))):
            try:
                rel = os.path.relpath(candidate, base)
            except ValueError:
                continue
            if rel != ".." and not rel.startswith(".." + os.sep) and not os.path.isabs(rel):
                if base == self.root and not self.real_inside(candidate):
                    continue
                return rel.replace(os.sep, "/")
        return None

    def real_inside(self, path):
        real = os.path.realpath(path)
        return real == self.real or real.startswith(self.real + os.sep)


def library_key(owner):
    library = getattr(owner, "library", None)
    return library.name if library else None


def id_ref(value):
    value = getattr(value, "original", value) or value
    return {"id": [value.id_type, value.name, library_key(value)]}


def is_absolute(raw):
    # A drive-less Windows root is still host-specific, including Unix paths
    # Blender translates to a single leading backslash on Windows.
    return not raw.startswith("//") and (raw.startswith(("/", "\\")) or bool(re.match(r"^[A-Za-z]:[\\/]", raw)))


def raw_digest(raw):
    return hashlib.sha256(raw.encode("utf-8", "surrogateescape")).hexdigest()


def path_kind(owner):
    kinds = {"IMAGE": "image", "LIBRARY": "library", "FONT": "font", "SOUND": "sound", "VOLUME": "volume",
             "CACHEFILE": "cache_file", "MOVIECLIP": "movie_clip", "TEXT": "text", "MATERIAL": "shader_file",
             "NODETREE": "shader_file", "OBJECT": "simulation_cache", "SCENE": "scene_file"}
    return kinds.get(owner.id_type, "other")


def expand(owner, absolute):
    """List the concrete files behind one path. Returns (files, missing)."""
    token = re.search(r"<UDIM>|<UVTILE>", absolute)
    if token and owner.id_type == "IMAGE":
        files = []
        for tile in owner.tiles:
            number_ = tile.number
            name = (absolute.replace("<UDIM>", str(number_)) if token.group() == "<UDIM>" else
                    absolute.replace("<UVTILE>", "u%d_v%d" % ((number_ - 1001) % 10 + 1, (number_ - 1001) // 10 + 1)))
            files.append(name)
        return [f for f in files if os.path.isfile(f)], [f for f in files if not os.path.isfile(f)]
    sequence = ((owner.id_type == "IMAGE" and owner.source == "SEQUENCE") or
                (owner.id_type == "VOLUME" and getattr(owner, "is_sequence", False)))
    if sequence:
        folder, name = os.path.split(absolute)
        match = re.match(r"^(.*?)(\d+)(\.[^.]*)?$", name)
        if match and os.path.isdir(folder):
            head, _, tail = match.groups()
            pattern = re.compile(re.escape(head) + r"\d+" + re.escape(tail or "") + "$")
            files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if pattern.match(f))
            if files:
                return files, []
    if os.path.isdir(absolute):
        files = sorted(f for f in glob.glob(os.path.join(glob.escape(absolute), "**"), recursive=True)
                       if os.path.isfile(f))
        return files, []
    if os.path.isfile(absolute):
        return [absolute], []
    return [], [absolute]


def inactive_image_reason(image):
    """Only file images with no consumers or exclusively unwired texture outputs."""
    if image.source != "FILE" or image.use_fake_user or image.library:
        return None
    users = bpy.data.user_map(subset=[image])[image]
    if not users:
        # The image editor can retain a UI user without a data-block reference.
        return "image without data-block users"
    for user in users:
        if user.id_type != "MATERIAL" or not user.node_tree:
            return None
        # Bake destinations are commonly stored as disconnected image nodes.
        # Check every use, even when a second node in the same material reads it.
        nodes = [node for node in user.node_tree.nodes if getattr(node, "image", None) == image]
        if not nodes or any(node.type != "TEX_IMAGE" or any(output.is_linked for output in node.outputs)
                            for node in nodes):
            return None
    return "image texture with no connected outputs"


def inactive_paths(visited):
    """Account for each use separately. A shared filename can still be required."""
    reasons = {}
    counts = Counter(visited)
    cache_dir = "//blendcache_" + os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    for owner in {owner for owner, _ in visited}:
        if owner.id_type == "SCENE" and owner.sequence_editor and not owner.render.use_sequencer:
            strips = Counter(strip.directory + element.filename
                             for strip in owner.sequence_editor.strips_all if strip.type == "IMAGE"
                             for element in strip.elements)
            for name, count in strips.items():
                if counts[owner, name] == count:
                    reasons[owner, name] = "disabled image strip"
        elif (owner.id_type == "OBJECT" and not owner.library and owner.particle_systems
              and all(m.type in ("PARTICLE_SYSTEM", "EXPLODE") for m in owner.modifiers)
              and all(not (p.point_cache.use_disk_cache or p.point_cache.use_external or
                           p.point_cache.is_baked or p.use_hair_dynamics) for p in owner.particle_systems)):
            for name in (cache_dir, cache_dir + "/", cache_dir + "\\"):
                reasons[owner, name] = "inactive particle cache"
        elif owner.id_type == "IMAGE":
            reason = inactive_image_reason(owner)
            if reason:
                reasons[owner, owner.filepath] = reason
        elif owner.id_type == "TEXT" and not owner.is_in_memory:
            reasons[owner, owner.filepath] = "text stored in the blend file"
    return reasons


def scan_dependencies(paths, diagnostics):
    """Describe every external path of the loaded file. Applies paths.remap to absolute paths first."""
    relinked = set()

    def relink(owner, raw, _meta):
        target = paths.remap.get(raw_digest(raw)) if is_absolute(raw) else None
        if target is None:
            return None
        relinked.add(owner)
        return os.path.join(paths.root, *target.split("/"))

    if paths.remap:
        # Reload libraries first. Reload can invalidate previously visited
        # data-blocks and can introduce new absolute references.
        bpy.data.file_path_foreach(relink, visit_types={"LIBRARY"}, flags=set())
        for library in sorted(relinked, key=lambda o: o.name):
            library.reload()
        relinked.clear()
        bpy.data.file_path_foreach(relink, flags=set())
        for owner in sorted(relinked, key=lambda o: (o.id_type, o.name)):
            if owner.id_type == "IMAGE":
                owner.reload()
            elif owner.id_type in {"FONT", "SOUND", "CACHEFILE"} and not getattr(owner, "packed_file", None):
                name, kind = owner.name, owner.id_type
                if kind == "FONT":
                    # A missing font has already cached Blender's fallback by
                    # open_mainfile. Assigning filepath leaves that face alive.
                    fresh = bpy.data.fonts.load(owner.filepath, check_existing=False)
                    fresh.use_fake_user = owner.use_fake_user
                    for key, value in owner.items():
                        fresh[key] = value
                    owner.user_remap(fresh)
                    bpy.data.fonts.remove(owner)
                    fresh.name = name
                    for curve in bpy.data.curves:
                        if isinstance(curve, bpy.types.TextCurve):
                            curve.update_tag()
                else:
                    # BPath edits bypass the sound RNA setter. Cache files
                    # also need an explicit refresh of the archive path list.
                    owner.filepath = owner.filepath
                    owner.update_tag()
                    if kind == "CACHEFILE":
                        with bpy.context.temp_override(edit_cachefile=owner):
                            if "FINISHED" not in bpy.ops.cachefile.reload():
                                raise ValueError("could not reload cache " + name)
                diagnostics.add("dependency_reloaded", "info", name, kind)
        bpy.context.view_layer.update()
    visited = []
    bpy.data.file_path_foreach(lambda owner, raw, meta: visited.append((owner, raw)) and None, flags=set())
    weak = set()
    strong = set()
    bpy.data.file_path_foreach(lambda owner, raw, meta: strong.add((owner, raw)) and None,
                               flags={"SKIP_WEAK_REFERENCES"})
    for owner, raw in visited:
        if (owner, raw) not in strong:
            weak.add((owner, raw))
    inactive = inactive_paths(visited)
    resources = os.path.realpath(bpy.utils.resource_path("LOCAL"))
    records = {}
    for owner, raw in visited:
        if not raw or raw == "<builtin>":
            continue
        absolute = os.path.normpath(bpy.path.abspath(raw, library=owner.library))
        rel = paths.inside(absolute)
        authored = raw
        if is_absolute(raw):
            # Never write a host path. The digest identifies the authored string.
            authored = "<ROOT>/" + rel if rel is not None else "<EXTERNAL>/" + re.split(r"[\\/]", raw.rstrip("\\/"))[-1]
            if rel is not None:
                paths.normal[raw] = authored
        key = (authored, library_key(owner) or "", raw_digest(raw))
        record = records.setdefault(key, dict(raw=authored, raw_sha256=raw_digest(raw), relative_to=library_key(owner),
                                              authored="absolute" if is_absolute(raw) else "relative",
                                              kind=path_kind(owner), users=[], status=None, files=[], _abs=[]))
        user = id_ref(owner)["id"]
        if user not in record["users"]:
            record["users"].append(user)
        packed = bool(getattr(owner, "packed_file", None)) or bool(getattr(owner, "packed_files", None))
        archive = owner.id_type == "LIBRARY" and (getattr(owner, "is_archive", False) or (
            getattr(owner, "archive_libraries", ()) and not any(owner.version)))
        linked_packed = getattr(owner, "is_linked_packed", False) and not owner.is_missing
        if packed or linked_packed:
            status = "packed"
        elif archive:
            status = "embedded_library"
        elif (owner, raw) in weak:
            status = "provenance"
        elif os.path.realpath(absolute).startswith(resources + os.sep):
            status = "blender_builtin"
        elif rel is None or not os.path.isabs(absolute):
            # Never expand a directory or sequence outside the capture root.
            status = "optional_missing" if (owner, raw) in inactive else "outside_root"
        else:
            files, missing = expand(owner, absolute)
            if missing or not files:
                status = "optional_missing" if (owner, raw) in inactive else "missing"
            elif any(paths.inside(f) is None for f in files):
                status = "outside_root"
            else:
                status = "present"
                for name in files:
                    inner = paths.inside(name)
                    if inner not in record["files"]:
                        record["files"].append(inner)
                        record["_abs"].append(os.path.abspath(name))
        if status == "optional_missing":
            record.setdefault("inactive", []).append(inactive[owner, raw])
        # One path can have several users. A user that needs the file outranks one that carries its own copy.
        order = ["packed", "embedded_library", "blender_builtin", "provenance", "present", "optional_missing",
                 "missing", "outside_root"]
        if record["status"] is None or order.index(status) > order.index(record["status"]):
            record["status"] = status
        record.setdefault("_local", absolute)
    result = []
    for key in sorted(records):
        record = records[key]
        if "inactive" in record:
            record["inactive"] = sorted(set(record["inactive"]))
        record["users"].sort(key=lambda u: (u[0], u[1], u[2] or ""))
        pairs = sorted(zip(record["files"], record.pop("_abs")))
        record["files"] = [p[0] for p in pairs]
        record["_abs"] = [p[1] for p in pairs]
        result.append(record)
        if record["status"] in ("missing", "outside_root"):
            diagnostics.add("dependency_" + record["status"], "incomplete", record["raw"],
                            "%s used by %s is %s" % (record["kind"], ", ".join(u[1] for u in record["users"]),
                                                     "missing" if record["status"] == "missing"
                                                     else "outside the root and is not packaged"))
        elif record["status"] == "optional_missing":
            diagnostics.add("dependency_optional_missing", "retained", record["raw"],
                            "not packaged: " + ", ".join(record["inactive"]))
    config = os.environ.get("BR_INGEST_OCIO")
    color = bpy.data.colorspace
    if not config and color.ocio_config_source == "PROJECT":
        config = bpy.path.abspath(color.ocio_config_path)
    if config:
        rel = paths.inside(config)
        if not rel or "/" not in rel or not os.path.isfile(config):
            raise ValueError("custom OCIO config needs a dedicated subdirectory inside the capture root")
        if color.is_missing_opencolorio_config or color.is_failed_opencolorio_config:
            raise ValueError("Blender could not load the custom OCIO configuration")
        folder = os.path.dirname(config)
        files = []

        def unreadable(exc):
            raise exc

        for base, dirs, leaves in os.walk(folder, onerror=unreadable):
            for leaf in dirs + leaves:
                path = os.path.join(base, leaf)
                if os.path.islink(path) or paths.inside(path) is None:
                    raise ValueError("unsafe path in OCIO directory")
                if leaf in leaves:
                    if not os.path.isfile(path):
                        raise ValueError("special file in OCIO directory")
                    files.append(path)
        files.sort()
        result.append(dict(raw="<ROOT>/" + rel, authored="configuration", raw_sha256=raw_digest(rel),
                           kind="ocio", relative_to=None, users=[], status="present",
                           files=[paths.inside(f) for f in files], _abs=files))
    return result


class Walker:
    """Record RNA properties generically, so unknown node and setting types are kept in full."""

    def __init__(self, paths, diagnostics, probes=()):
        self.probes = probes
        self.paths = paths
        self.diagnostics = diagnostics
        self.unreadable = 0
        self.truncated = 0

    def convert(self, value):
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            return number(value)
        if isinstance(value, bytes):
            return {"bytes": value.hex()}
        if isinstance(value, (set, frozenset)):
            return sorted(value)
        if isinstance(value, bpy.types.ID):
            return id_ref(value)
        if hasattr(value, "to_dict"):
            return self.convert(value.to_dict())
        if hasattr(value, "to_list"):
            return self.convert(value.to_list())
        if isinstance(value, dict):
            return {str(k): self.convert(v) for k, v in value.items()}
        try:
            return [self.convert(item) for item in value]
        except TypeError:
            return {"unconverted": type(value).__name__}

    def path(self, value):
        """Write dependencies relative to the root and never a host path."""
        if value in self.paths.normal:
            return self.paths.normal[value]
        if is_absolute(value):
            return "<ABSOLUTE>/" + re.split(r"[\\/]", value.rstrip("\\/"))[-1]
        return value

    def custom(self, struct):
        try:
            keys = list(struct.keys())
        except Exception:
            return None
        out = {}
        for key in sorted(keys):
            try:
                out[key] = self.convert(struct[key])
            except Exception as exc:
                out[key] = {"unreadable": type(exc).__name__}
                self.unreadable += 1
        return out or None

    def id_block(self, block):
        """Walk one data-block. References inside it are paths relative to this block."""
        self.owner = block
        self.memo = {}
        return self.struct(block, "", 0)

    def struct(self, struct, path, depth):
        rna = struct.bl_rna
        out = {"rna": rna.identifier}
        key = (struct.as_pointer(), rna.identifier)
        self.memo.setdefault(key, path)
        bulk = set()
        for base in type(struct).__mro__:
            bulk |= BULK.get(base.__name__, set())
        if rna.identifier == "Text":
            # Script source stays in the source bytes. The snapshot identifies it without repeating it.
            out["content"] = dict(redact(struct.as_string(), "script text"), lines=len(struct.lines))
        scalars, collections, pointers = [], [], []
        for prop in rna.properties:
            name = prop.identifier
            if name in SKIP_PROPS or name.startswith("bl_") and name not in ("bl_idname", "bl_socket_idname"):
                continue
            (pointers if prop.type == "POINTER" else collections if prop.type == "COLLECTION" else scalars).append(prop)
        for prop in scalars + collections + pointers:
            name = prop.identifier
            if name == "threads" and getattr(struct, "threads_mode", "FIXED") != "FIXED":
                continue  # the detected core count of this host
            child = path + "." + name if path else name
            try:
                if name in bulk:
                    value = getattr(struct, name)
                    out[name] = {"omitted": "element storage", "count": len(value)}
                    continue
                value = getattr(struct, name)
                if prop.type == "POINTER":
                    out[name] = self.pointer(value, child, depth)
                elif prop.type == "COLLECTION":
                    out[name] = self.collection(value, child, depth)
                elif prop.type == "STRING" and prop.subtype in ("FILE_PATH", "DIR_PATH") and isinstance(value, str):
                    out[name] = self.path(value)
                elif rna.identifier == "Driver" and name == "expression" and not struct.is_simple_expression:
                    out[name] = redact(value, "python expression")
                else:
                    out[name] = self.convert(value)
            except Exception as exc:
                out[name] = {"unreadable": type(exc).__name__}
                self.unreadable += 1
        custom = self.custom(struct)
        if custom:
            out["custom_properties"] = custom
        return out

    def pointer(self, value, path, depth):
        if value is None:
            return None
        if isinstance(value, bpy.types.ID):
            if value.is_embedded_data and depth < DEPTH_LIMIT:
                # Embedded node trees and master collections belong to their owner.
                saved = self.owner, self.memo
                try:
                    return {"embedded": self.id_block(value)}
                finally:
                    self.owner, self.memo = saved
            return id_ref(value)
        if value.bl_rna.identifier in SKIP_STRUCTS:
            return {"omitted": "script text" if value.bl_rna.identifier == "TextLine" else "interface state"}
        home = value.id_data
        if home is not None and home.as_pointer() != self.owner.as_pointer() and \
                getattr(home, "original", home).as_pointer() != getattr(self.owner, "original", self.owner).as_pointer():
            try:
                inner = value.path_from_id()
            except Exception:
                inner = None
            return dict(id_ref(home), path=inner)
        key = (value.as_pointer(), value.bl_rna.identifier)
        if key in self.memo:
            return {"ref": self.memo[key]}
        if depth >= DEPTH_LIMIT:
            self.truncated += 1
            return {"omitted": "depth limit"}
        return self.struct(value, path, depth + 1)

    def collection(self, value, path, depth):
        count = len(value)
        if count > COLLECTION_LIMIT:
            self.truncated += 1
            return {"omitted": "collection limit", "count": count}
        items = list(value)
        if self.probes:
            items = [item for item in items if not isinstance(item, bpy.types.Object) or item.original not in self.probes]
        fresh = []
        for i, item in enumerate(items):
            if item is None or isinstance(item, bpy.types.ID):
                fresh.append(False)
                continue
            key = (item.as_pointer(), item.bl_rna.identifier)
            fresh.append(key not in self.memo)
            self.memo.setdefault(key, "%s[%d]" % (path, i))
        out = []
        for i, item in enumerate(items):
            if item is None:
                out.append(None)
            elif isinstance(item, bpy.types.ID):
                out.append(id_ref(item))
            elif not fresh[i]:
                out.append({"ref": self.memo[(item.as_pointer(), item.bl_rna.identifier)]})
            elif depth >= DEPTH_LIMIT:
                self.truncated += 1
                out.append({"omitted": "depth limit"})
            else:
                out.append(self.struct(item, "%s[%d]" % (path, i), depth + 1))
        return out

    def finish(self, what):
        if self.unreadable:
            self.diagnostics.add("snapshot_unreadable", "retained", what,
                                 "%d properties could not be read. The source bytes keep them" % self.unreadable)
        if self.truncated:
            self.diagnostics.add("snapshot_truncated", "retained", what,
                                 "%d large or deep structures are summarized. The source bytes keep them" % self.truncated)


def block_key(block):
    return (library_key(block) or "", block.name)


def authored_snapshot(paths, diagnostics):
    """Every data-block as saved, before any frame change or evaluation."""
    walker = Walker(paths, diagnostics)
    blocks = {}
    for prop in bpy.data.bl_rna.properties:
        if prop.type != "COLLECTION" or prop.identifier == "all_ids":
            continue
        name = prop.identifier
        items = sorted(getattr(bpy.data, name), key=block_key)
        if name in UI_COLLECTIONS:
            blocks[name] = [dict(name=item.name, library=library_key(item), omitted="interface state") for item in items]
            continue
        blocks[name] = [dict(name=item.name, library=library_key(item), data=walker.id_block(item)) for item in items]
    walker.finish("authored data")
    return dict(version=SNAPSHOT_VERSION, datablocks=blocks)


def inspect_safety(scene, diagnostics, frame, times):
    """Report content that Blender did not run, and data that only Blender can evaluate again."""
    if scene.render.use_freestyle:
        diagnostics.add("freestyle", "retained", scene.name,
                        "Freestyle settings are stored. Stroke rendering is disabled during geometry evaluation")
    if bpy.app.autoexec_fail:
        diagnostics.add("scripts_blocked", "blocked", "file",
                        "Blender blocked a script or Python driver in this file")
    for text in bpy.data.texts:
        if text.use_module:
            diagnostics.add("script_not_run", "blocked", text.name, "registered startup script was not run")
    scripted = []
    animated = 0
    for block in bpy.data.all_ids:
        data = getattr(block, "animation_data", None)
        if not data:
            continue
        animated += bool(data.action) + len(data.nla_tracks)
        for curve in data.drivers:
            driver = curve.driver
            if driver and driver.type == "SCRIPTED" and not driver.is_simple_expression:
                scripted.append("%s.%s" % (block.name, curve.data_path))
    for item in sorted(scripted):
        diagnostics.add("driver_not_run", "blocked", item, "Python driver expression was not evaluated")
    if animated:
        diagnostics.add("animation_samples" if times else "animation_single_frame", "retained", scene.name,
                        "%d animated data-blocks. Captured frame %s and %d additional samples" %
                        (animated, scene.frame_current if frame is None else frame, len(times)))
    trees = [g for g in bpy.data.node_groups]
    for owners in (bpy.data.materials, bpy.data.worlds, bpy.data.lights):
        trees += [o.node_tree for o in owners if o.node_tree]
    for tree in trees:
        for node in tree.nodes:
            if node.bl_idname == "ShaderNodeScript":
                diagnostics.add("osl_not_compiled", "blocked", "%s/%s" % (tree.name, node.name),
                                "OSL script node is recorded but not compiled or run")
    if getattr(scene, "cycles", None) and scene.cycles.shading_system:
        diagnostics.add("osl_shading_system", "unsupported", scene.name, "Open Shading Language is enabled")
    for ob in bpy.data.objects:
        for mod in ob.modifiers:
            cache = getattr(mod, "point_cache", None) or getattr(getattr(mod, "domain_settings", None), "point_cache", None)
            if mod.type in ("FLUID", "CLOTH", "SOFT_BODY", "DYNAMIC_PAINT", "OCEAN") or cache:
                diagnostics.add("simulation_state", "retained", "%s/%s" % (ob.name, mod.name),
                                "%s simulation depends on cached or stepped state outside the snapshot frame" % mod.type)
            if mod.type == "NODES" and mod.node_group and any(
                    n.bl_idname == "GeometryNodeSimulationOutput" for n in mod.node_group.nodes):
                diagnostics.add("simulation_state", "retained", "%s/%s" % (ob.name, mod.name),
                                "Geometry Nodes simulation zone depends on earlier frames")
        for system in ob.particle_systems:
            diagnostics.add("particle_state", "retained", "%s/%s" % (ob.name, system.name),
                            "particle state depends on the cached simulation in the source file")
    color = bpy.data.colorspace
    if color.ocio_config_source == "FALLBACK":
        diagnostics.add("custom_color_config", "retained", "color management",
                        "Blender is using its fallback OpenColorIO configuration")


def fetch(collection, prop, dtype, components):
    count = len(collection) * components
    array = np.empty(count, dtype=np.dtype(dtype))
    if count:
        try:
            collection.foreach_get(prop, array)
        except Exception:
            values = [0] * count
            collection.foreach_get(prop, values)
            array = np.asarray(values, dtype=np.dtype(dtype))
    return array


def attribute_arrays(data, strings, diagnostics, subject):
    arrays = []
    for attribute in sorted(data.attributes, key=lambda a: a.name):
        name = attribute.name
        if name.startswith((".select", ".uv_select")):
            continue  # editor selection
        entry = dict(name=name, role="attribute", domain=attribute.domain, data_type=attribute.data_type)
        if attribute.data_type == "STRING":
            strings[name] = dict(domain=attribute.domain, values=[
                bytes(item.value).decode("utf-8", "replace") if isinstance(item.value, (bytes, bytearray))
                else str(item.value) for item in attribute.data])
            continue
        layout = ATTRIBUTE_LAYOUT.get(attribute.data_type)
        if layout is None:
            diagnostics.add("attribute_type_unknown", "retained", "%s/%s" % (subject, name),
                            "attribute type %s is not expanded. The source bytes keep it" % attribute.data_type)
            continue
        prop, dtype, components = layout
        array = fetch(attribute.data, prop, dtype, components)
        arrays.append((dict(entry, dtype=dtype, components=components, count=len(attribute.data)), array))
    return arrays


def mesh_geometry(mesh, diagnostics, subject):
    strings = {}
    offsets = fetch(mesh.polygons, "loop_start", "<i4", 1)
    offsets = np.append(offsets, np.int32(len(mesh.loops))).astype("<i4")
    arrays = [(dict(name="face_offsets", role="topology", domain="FACE", data_type="INT", dtype="<i4",
                    components=1, count=len(offsets)), offsets)]
    arrays += attribute_arrays(mesh, strings, diagnostics, subject)
    normals = fetch(mesh.corner_normals, "vector", "<f4", 3)
    arrays.append((dict(name="corner_normals", role="normal", domain="CORNER", data_type="FLOAT_VECTOR",
                        dtype="<f4", components=3, count=len(mesh.corner_normals)), normals))
    sizes = np.diff(offsets)
    counts = dict(points=len(mesh.vertices), edges=len(mesh.edges), faces=len(mesh.polygons),
                  corners=len(mesh.loops), triangles=int(np.maximum(sizes - 2, 0).sum()))
    return dict(kind="mesh", counts=counts, materials=material_names(mesh), strings=strings), arrays


def curves_geometry(curves, diagnostics, subject):
    strings = {}
    # Empty Curves expose one offset in RNA but have no allocated offset buffer.
    offsets = (np.zeros(1, dtype="<i4") if not len(curves.curves) and not len(curves.points)
               else fetch(curves.curve_offset_data, "value", "<i4", 1))
    arrays = [(dict(name="curve_offsets", role="topology", domain="CURVE", data_type="INT", dtype="<i4",
                    components=1, count=len(offsets)), offsets)]
    arrays += attribute_arrays(curves, strings, diagnostics, subject)
    counts = dict(points=len(curves.points), curves=len(curves.curves))
    return dict(kind="curves", counts=counts, materials=material_names(curves), strings=strings), arrays


def pointcloud_geometry(cloud, diagnostics, subject):
    strings = {}
    arrays = attribute_arrays(cloud, strings, diagnostics, subject)
    return dict(kind="pointcloud", counts=dict(points=len(cloud.points)), materials=material_names(cloud),
                strings=strings), arrays


def grid_arrays(record, result, names, active, space):
    shape, transform, samples = result
    indices = sorted(samples)
    record.update(field_shape=shape, index_matrix=[[number(x) for x in row] for row in transform],
                  grid_order=names, space=space)
    arrays = [(dict(name="index", domain="VOXEL", dtype="<i4", components=1, count=len(indices)),
               np.asarray(indices, dtype="<i4"))]
    arrays.append((dict(name="active", domain="VOXEL", dtype="<i4", components=1, count=len(indices)),
                   np.asarray([active[k] if active is not None else (1 << len(names)) - 1 for k in indices], dtype="<i4")))
    for j, name in enumerate(names):
        arrays.append((dict(name=name, domain="GRID", dtype="<f4", components=3, count=len(indices)),
                       np.asarray([samples[k][j] for k in indices], dtype="<f4")))
    return record, arrays


def fluid_geometry(ob, domain, diagnostics, subject):
    import volume_export
    record = dict(kind="volume", source="mantaflow", materials=material_names(ob.data), strings={})
    try:
        size = math.prod(domain.domain_resolution)
        names = [name for name in ("density", "temperature", "flame", "color", "heat")
                 if size and len(getattr(domain, name + "_grid", ())) in (size, 4 * size)]
        result = volume_export.fluid_grids(ob, domain, names)
        record["counts"] = dict(grids=len(names))
        return grid_arrays(record, result, names, None, "WORLD")
    except (RuntimeError, ValueError) as exc:
        diagnostics.add("volume_voxels_not_expanded", "retained", subject, str(exc))
        return None


def volume_geometry(ob, diagnostics, subject, voxels, probes, dg):
    volume = ob.data
    grids = []
    try:
        volume.grids.load()
    except Exception:
        pass
    for grid in volume.grids:
        try:
            matrix = [[number(x) for x in row] for row in grid.matrix_object]
        except Exception:
            matrix = None
        grids.append(dict(name=grid.name, data_type=grid.data_type, channels=grid.channels, matrix_object=matrix))
    record = dict(kind="volume", counts=dict(grids=len(grids)), grids=sorted(grids, key=lambda g: g["name"]),
                  materials=material_names(volume), strings={})
    detail = "%d volume grids are listed. Voxels stay in the source file or need Blender to evaluate" % len(grids)
    if voxels:
        import volume_export
        try:
            sources = (volume_export.evaluated_grids(ob, probes, dg) if ob.modifiers
                       else volume_export.vdb_grids(ob))
            names = sorted(sources)
            if len(names) > 8:
                raise ValueError("more than eight volume grids")
            active = {}
            result = volume_export.sparse_samples(sources, names, active)
            if result:
                return grid_arrays(record, result, names, active, volume.render.space)
        except (ValueError, RuntimeError) as exc:
            detail += " (%s)" % exc
    diagnostics.add("volume_voxels_not_expanded", "retained", subject, detail)
    return record, []


def hair_geometry(ob, depsgraph, diagnostics):
    """Evaluated particle hair paths in object space, as Cycles would trace them."""
    systems = []
    render = depsgraph.mode == "RENDER"
    for modifier in ob.modifiers:
        if modifier.type != "PARTICLE_SYSTEM" or not (modifier.show_render if render else modifier.show_viewport):
            continue
        system = modifier.particle_system
        settings = system.settings
        if settings.type != "HAIR" or settings.render_type != "PATH":
            continue
        steps = 1 << (settings.render_step if render else settings.display_step)
        parents, children = len(system.particles), len(system.child_particles)
        first = parents if children and not settings.use_parent_particles else 0
        total = parents + children - first
        subject = "%s/%s" % (ob.original.name, system.name)
        record = dict(name=system.name, settings=settings.name, material_slot=settings.material,
                      strands=total, steps=steps)
        if total * (steps + 1) > HAIR_STEP_LIMIT:
            diagnostics.add("hair_not_expanded", "retained", subject,
                            "%d strands of %d steps exceed the snapshot limit. The source bytes keep them" % (total, steps))
            systems.append((record, None))
            continue
        points = np.empty((total, steps + 1, 3), dtype="<f4")
        for i in range(total):
            for step in range(steps + 1):
                points[i, step] = system.co_hair(ob, particle_no=first + i, step=step)
        systems.append((record, points))
    return systems


def order_mesh_edges(record, arrays):
    """Stabilize generated edge IDs without changing endpoints, orientation or incidence."""
    count = record["counts"]["edges"]
    if not count:
        return
    # Exact Boolean can enumerate intersections differently on each file load.
    # Sort the evaluated edge table only. Authored indices stay in the original .blend.
    edges = next(values for entry, values in arrays
                 if entry["domain"] == "EDGE" and entry["name"] == ".edge_verts").reshape(count, 2)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    inverse = np.empty(count, dtype="<i4")
    inverse[order] = np.arange(count, dtype="<i4")
    for entry, values in arrays:
        if entry["domain"] == "EDGE":
            rows = values.reshape(count, entry["components"])
            rows[:] = rows[order]
        elif entry["domain"] == "CORNER" and entry["name"] == ".corner_edge":
            if np.any(values < 0) or np.any(values >= count):
                raise ValueError("corner refers to an invalid edge")
            values[:] = inverse[values]
    for attribute in record["strings"].values():
        if attribute["domain"] == "EDGE":
            attribute["values"] = [attribute["values"][i] for i in order]


class Geometry:
    """Content-addressed store for evaluated geometry."""

    def __init__(self, folder, diagnostics, order_edges, voxels, probes, dg):
        self.probes, self.dg = probes, dg
        self.voxels = voxels
        self.order_edges = order_edges
        self.folder = folder
        self.diagnostics = diagnostics
        self.records = {}
        self.by_pointer = {}

    def store(self, record, arrays):
        if self.order_edges and record["kind"] == "mesh":
            order_mesh_edges(record, arrays)
        # Hash and write the same C-order buffers without assembling a second mesh.
        layout, parts, offset = [], [], 0
        checksum = hashlib.sha256()
        for entry, array in arrays:
            part = memoryview(np.ascontiguousarray(array).reshape(-1)).cast("B")
            layout.append(dict(entry, offset=offset, nbytes=len(part)))
            offset += len(part)
            checksum.update(part)
            parts.append(part)
        record["arrays"] = layout
        record["blob"] = checksum.hexdigest() if arrays else None
        if arrays:
            os.makedirs(self.folder, exist_ok=True)
            path = os.path.join(self.folder, record["blob"] + ".bin")
            if not os.path.exists(path):
                with open(path, "wb") as stream:
                    stream.writelines(parts)
        key = digest(record)
        self.records[key] = record
        return key

    def object(self, ob):
        data = ob.data
        subject = ob.original.name
        if data is None:
            return None
        pointer = (data.as_pointer(), ob.type)
        if ob.type in ("MESH", "CURVES", "POINTCLOUD", "VOLUME") and pointer in self.by_pointer:
            return self.by_pointer[pointer]
        if ob.type == "MESH":
            fluid = None
            if self.voxels:
                for modifier in ob.modifiers:
                    if (modifier.type == "FLUID" and modifier.domain_settings
                            and modifier.domain_settings.domain_type == "GAS"):
                        fluid = fluid_geometry(ob, modifier.domain_settings, self.diagnostics, subject)
                        break
            # Subdivision can expose a wrapper with edge counts but no built-in
            # topology attributes. Materialize its evaluated mesh before indexing.
            materialize = self.order_edges and len(data.edges) and ".edge_verts" not in data.attributes
            if materialize:
                data = ob.to_mesh()
            try:
                record, arrays = mesh_geometry(data, self.diagnostics, subject)
                if fluid:
                    # Preserve the domain mesh and append separate voxel arrays.
                    record["fluid"], fields = fluid
                    arrays.extend(fields)
                key = self.store(record, arrays)
            finally:
                if materialize:
                    ob.to_mesh_clear()
        elif ob.type == "CURVES":
            key = self.store(*curves_geometry(data, self.diagnostics, subject))
        elif ob.type == "POINTCLOUD":
            key = self.store(*pointcloud_geometry(data, self.diagnostics, subject))
        elif ob.type == "VOLUME":
            key = self.store(*volume_geometry(ob, self.diagnostics, subject, self.voxels, self.probes, self.dg))
        elif ob.type in ("CURVE", "SURFACE", "FONT", "META"):
            try:
                mesh = ob.to_mesh()
            except Exception:
                mesh = None
            if mesh is None:
                return None
            try:
                record, arrays = mesh_geometry(mesh, self.diagnostics, subject)
                record["converted_from"] = ob.type
                return self.store(record, arrays)
            finally:
                ob.to_mesh_clear()
        else:
            if ob.type in ("GREASEPENCIL", "GPENCIL"):
                self.diagnostics.add("grease_pencil_not_expanded", "retained", subject,
                                     "Grease Pencil strokes are recorded as authored data only")
            return None
        self.by_pointer[pointer] = key
        return key


VISIBILITY = ("hide_render", "visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
              "visible_volume_scatter", "visible_shadow", "is_holdout", "is_shadow_catcher")


def matrix(value):
    return [[number(x) for x in row] for row in value]


def camera_frame(camera, scene):
    """Camera-space corners of the view frame at the render aspect: top right, bottom right, bottom left, top left."""
    if camera.type != "CAMERA":
        return None
    return [[number(x) for x in corner] for corner in camera.data.view_frame(scene=scene)]


def material_names(data):
    return [m.name if m else None for m in getattr(data, "materials", ())]


def evaluated_snapshot(depsgraph, paths, diagnostics, folder, authored_render, order_edges, voxels, probes):
    """Instances, geometry and evaluated data-blocks of one dependency graph."""
    scene = depsgraph.scene_eval
    walker = Walker(paths, diagnostics, probes)
    geometry = Geometry(os.path.join(folder, "geometry"), diagnostics, order_edges, voxels, probes, depsgraph)
    blocks = {}

    def block(value):
        if value is None:
            return None
        ref = id_ref(value)["id"]
        key = "%s|%s|%s" % (ref[0], ref[2] or "", ref[1])
        if key not in blocks:
            blocks[key] = None  # guards recursion through embedded data
            blocks[key] = walker.id_block(value)
        return key

    instances = []
    hair_seen = {}
    for inst in depsgraph.object_instances:
        ob = inst.object
        original = ob.original
        if original in probes:
            continue
        record = dict(object=id_ref(original)["id"], type=ob.type, is_instance=bool(inst.is_instance),
                      show_self=bool(inst.show_self), show_particles=bool(inst.show_particles),
                      parent=id_ref(inst.parent)["id"] if inst.is_instance and inst.parent else None,
                      persistent_id=[int(x) for x in inst.persistent_id], random_id=int(inst.random_id),
                      matrix_world=matrix(inst.matrix_world),
                      particle_system=inst.particle_system.name if inst.particle_system else None,
                      visibility={name: bool(getattr(ob, name)) for name in VISIBILITY if hasattr(ob, name)},
                      data=id_ref(ob.data)["id"] if ob.data is not None else None,
                      material_slots=[dict(link=slot.link, material=slot.material.name if slot.material else None,
                                           library=library_key(slot.material) if slot.material else None)
                                      for slot in ob.material_slots],
                      geometry=geometry.object(ob), evaluated_object=block(ob), hair=[])
        for slot in ob.material_slots:
            block(slot.material)
        if ob.type in ("LIGHT", "CAMERA"):
            record["evaluated_data"] = block(ob.data)
        if inst.show_particles and ob.type == "MESH" and ob.particle_systems:
            pointer = ob.as_pointer()
            if pointer not in hair_seen:
                keys = []
                for system, points in hair_geometry(ob, depsgraph, diagnostics):
                    arrays = [] if points is None else [(dict(
                        name="points", role="hair", domain="POINT", data_type="FLOAT_VECTOR", dtype="<f4",
                        components=3, count=int(points.shape[0] * points.shape[1])), points.reshape(-1))]
                    keys.append(geometry.store(dict(kind="hair", counts=dict(strands=system["strands"], steps=system["steps"]),
                                                    system=system, expanded=points is not None, materials=[], strings={}), arrays))
                hair_seen[pointer] = keys
            record["hair"] = hair_seen[pointer]
        instances.append(record)
    instances.sort(key=lambda r: (r["object"][2] or "", r["object"][1], r["type"], r["persistent_id"], canonical(r["matrix_world"])))
    camera = scene.camera
    render = scene.render
    scale = render.resolution_percentage / 100
    result = dict(
        version=SNAPSHOT_VERSION, mode=depsgraph.mode, scene=scene.name, view_layer=depsgraph.view_layer_eval.name,
        frame=scene.frame_current, subframe=number(scene.frame_subframe),
        camera=dict(object=id_ref(camera)["id"], matrix_world=matrix(camera.matrix_world),
                    view_frame=camera_frame(camera, scene),
                    evaluated_data=block(camera.data) if camera.data else None) if camera else None,
        world=block(scene.world), scene_settings=block(scene),
        render=dict(engine=render.engine, width=int(render.resolution_x * scale), height=int(render.resolution_y * scale),
                    samples=getattr(getattr(scene, "cycles", None), "samples", None),
                    max_bounces=getattr(getattr(scene, "cycles", None), "max_bounces", None),
                    seed=getattr(getattr(scene, "cycles", None), "seed", None)),
        instances=instances, geometry=geometry.records, datablocks=blocks)
    if voxels:
        result["volume_samples"] = "active_union"
    if order_edges:
        result["mesh_edge_order"] = "oriented_endpoints"
    # The temporary engine and crop border are ours. Record what the file asked for.
    settings = blocks.get(result["scene_settings"]) or {}
    for name, value in (authored_render or {}).items():
        if isinstance(settings.get("render"), dict):
            settings["render"][name] = walker.convert(value)
    result["render"]["engine"] = (authored_render or {}).get("engine", render.engine)
    walker.finish("evaluated data")
    return result


class _SnapshotEngine(bpy.types.RenderEngine):
    """Receives the dependency graph a render would use. Nothing is rendered."""

    bl_idname = "BR_INGEST_SNAPSHOT"
    bl_label = "br ingest"
    extract = None
    result = None
    error = None

    def update(self, data, depsgraph):
        try:
            type(self).result = type(self).extract(depsgraph)
        except BaseException as exc:  # an engine callback cannot raise
            type(self).error = exc

    def render(self, depsgraph):
        pass


_RENDER_STATE = ("engine", "use_compositing", "use_sequencer", "use_freestyle", "use_border", "use_crop_to_border",
                 "border_min_x", "border_min_y", "border_max_x", "border_max_y")


def evaluate(scene, extract, diagnostics):
    """Evaluate with render visibility and render modifier levels, like Cycles."""
    _SnapshotEngine.result = _SnapshotEngine.error = None
    _SnapshotEngine.extract = staticmethod(extract)
    render = scene.render
    saved = {name: getattr(render, name) for name in _RENDER_STATE}
    registered = False
    note = None
    try:
        if scene.camera is None:
            raise RuntimeError("the scene has no active camera")
        bpy.utils.register_class(_SnapshotEngine)
        registered = True
        render.engine = _SnapshotEngine.bl_idname
        # Freestyle expects a rendered result. This engine only extracts the dependency graph.
        render.use_compositing = render.use_sequencer = render.use_freestyle = False
        render.use_border = render.use_crop_to_border = True
        render.border_min_x = render.border_min_y = 0.0
        px = max(render.resolution_x * render.resolution_percentage / 100.0, 1.0)
        py = max(render.resolution_y * render.resolution_percentage / 100.0, 1.0)
        render.border_max_x, render.border_max_y = min(1.0, 2.0 / px), min(1.0, 2.0 / py)
        bpy.ops.render.render(scene=scene.name, layer=bpy.context.view_layer.name)
    except Exception as exc:
        note = str(exc).strip()
    finally:
        for name, value in saved.items():
            setattr(render, name, value)
        if registered:
            try:
                bpy.utils.unregister_class(_SnapshotEngine)
            except Exception:
                pass
    if _SnapshotEngine.error:
        raise _SnapshotEngine.error
    if _SnapshotEngine.result is None:
        diagnostics.add("viewport_evaluation", "approximated", scene.name,
                        "render evaluation was unavailable (%s). Viewport visibility and modifier levels were used"
                        % (note or "no data"))
        return extract(bpy.context.evaluated_depsgraph_get())
    return _SnapshotEngine.result


def summarize(evaluated):
    kinds, lights = {}, {}
    triangles = strands = 0
    for inst in evaluated["instances"]:
        visible = inst["show_self"]
        if visible:
            kinds[inst["type"]] = kinds.get(inst["type"], 0) + 1
        record = evaluated["geometry"].get(inst["geometry"]) if inst["geometry"] else None
        if visible and record and record["kind"] == "mesh" and inst["type"] == "MESH":
            triangles += record["counts"]["triangles"]
        if visible and record and record["kind"] == "curves":
            strands += record["counts"]["curves"]
        for key in inst["hair"]:
            strands += evaluated["geometry"][key]["counts"]["strands"]
        if visible and inst["type"] == "LIGHT":
            data = evaluated["datablocks"].get(inst.get("evaluated_data")) or {}
            kind = data.get("type", "UNKNOWN")
            lights[kind] = lights.get(kind, 0) + 1
    return dict(instances=len(evaluated["instances"]), objects=dict(sorted(kinds.items())),
                lights=dict(sorted(lights.items())), triangles=triangles, strands=strands,
                geometry=len(evaluated["geometry"]))


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as stream:
        stream.write(canonical(value) + b"\n")


def snapshot(scene, paths, diagnostics, folder, frame, dependencies, expected=None, times=()):
    """Write scene/datablocks.json, scene/evaluated.json and geometry blobs under folder."""
    inspect_safety(scene, diagnostics, frame, times)
    authored = authored_snapshot(paths, diagnostics)
    # RNA stores paths, so different texture pixels can leave every property unchanged.
    hashes = {}
    for dep in dependencies:
        for name, path in zip(dep["files"], dep["_abs"], strict=True):
            if name not in hashes:
                with open(path, "rb") as stream:
                    hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    authored["dependency_sha256"] = hashes
    if frame is not None and frame != scene.frame_current:
        scene.frame_set(frame)
    authored_render = {name: getattr(scene.render, name) for name in _RENDER_STATE}
    # Packages captured before canonicalization must replay in Blender's native order.
    voxels = order_edges = True
    if expected is not None:
        with open(os.path.join(expected, "scene", "evaluated.json"), "rb") as stream:
            features = json.load(stream)
            order_edges = "mesh_edge_order" in features
            voxels = "volume_samples" in features
    def sample():
        import volume_export
        with ExitStack() as cleanup:
            probes = volume_export.grid_probes(scene, cleanup) if voxels else {}
            return evaluate(scene, lambda dg: evaluated_snapshot(dg, paths, diagnostics, folder, authored_render,
                                                                 order_edges, voxels, probes), diagnostics)

    evaluated = sample()
    if times:
        original = scene.frame_current, scene.frame_subframe
        evaluated["samples"] = []
        try:
            for time in times:
                scene.frame_set(math.floor(time), subframe=time - math.floor(time))
                evaluated["samples"].append(sample())
        finally:
            scene.frame_set(original[0], subframe=original[1])
    write_json(os.path.join(folder, "scene", "datablocks.json"), authored)
    write_json(os.path.join(folder, "scene", "evaluated.json"), evaluated)
    return dict(**({"sample_times": times} if times else {}), scene=scene.name, frame=evaluated["frame"],
                subframe=evaluated["subframe"], mode=evaluated["mode"],
                counts=summarize(evaluated),
                render=evaluated["render"], state_digest=digest(evaluated), authored_digest=digest(authored),
                datablocks={name: len(items) for name, items in sorted(authored["datablocks"].items()) if items})


def close(a, b):
    return a == b or abs(a - b) <= 1e-6 + 1e-5 * max(abs(a), abs(b))


def compare_json(a, b, path, out, limit=24):
    """Structural comparison. Returns True when equal within float tolerance, recording paths that differ."""
    if len(out) >= limit:
        return False
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        same = a == b and type(a) is type(b)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        same = close(a, b)
    elif isinstance(a, dict) and isinstance(b, dict):
        same = True
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append("%s.%s: %s" % (path, key, "only captured" if key in a else "only replayed"))
                same = False
            elif not compare_json(a[key], b[key], "%s.%s" % (path, key), out, limit):
                same = False
        return same
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append("%s: %d items captured, %d replayed" % (path, len(a), len(b)))
            return False
        same = True
        for i, (x, y) in enumerate(zip(a, b)):
            if not compare_json(x, y, "%s[%d]" % (path, i), out, limit):
                same = False
        return same
    else:
        same = a == b
    if not same:
        out.append("%s: captured %s, replayed %s" % (path, json.dumps(a)[:80], json.dumps(b)[:80]))
    return same


def load_arrays(folder, record):
    if not record.get("blob"):
        return {}
    with open(os.path.join(folder, "geometry", record["blob"] + ".bin"), "rb") as stream:
        data = stream.read()
    return {entry["name"] + "|" + entry["domain"]: np.frombuffer(
        data, dtype=np.dtype(entry["dtype"]), count=entry["nbytes"] // np.dtype(entry["dtype"]).itemsize,
        offset=entry["offset"]) for entry in record["arrays"]}


def compare_snapshots(captured_folder, replayed_folder):
    """Compare a stored snapshot with a fresh one. Geometry is compared by value, not by digest."""
    def load(folder, name):
        with open(os.path.join(folder, "scene", name), "rb") as stream:
            return json.load(stream)

    differences = []
    result = dict(match="exact", differences=differences)
    tolerated = []
    old, new = load(captured_folder, "evaluated.json"), load(replayed_folder, "evaluated.json")
    result["captured_state_digest"], result["replayed_state_digest"] = digest(old), digest(new)
    authored_old, authored_new = load(captured_folder, "datablocks.json"), load(replayed_folder, "datablocks.json")
    # Early v1 packages have only the manifest hashes. Preserve their old comparison.
    if "dependency_sha256" not in authored_old:
        authored_new.pop("dependency_sha256", None)
    result["captured_authored_digest"], result["replayed_authored_digest"] = digest(authored_old), digest(authored_new)
    if result["captured_state_digest"] == result["replayed_state_digest"] and \
            result["captured_authored_digest"] == result["replayed_authored_digest"]:
        return result

    def strip(snapshot):
        # Geometry keys are content digests. Compare the referenced records by value instead.
        copy = dict(snapshot, geometry=None)
        copy["instances"] = [dict(inst, geometry=None, hair=None) for inst in snapshot["instances"]]
        return copy

    same = compare_json(authored_old, authored_new, "authored", differences)
    old_samples = old.pop("samples", [])
    new_samples = new.pop("samples", [])
    if len(old_samples) != len(new_samples):
        differences.append("frame sample count differs")
        same = False
    for index, (old, new) in enumerate(zip([old, *old_samples], [new, *new_samples])):
        label = "evaluated" if not index else "sample[%d]" % (index - 1)
        same = compare_json(strip(old), strip(new), label, differences) and same
        if len(old["instances"]) == len(new["instances"]):
            checked = set()
            for i, (x, y) in enumerate(zip(old["instances"], new["instances"])):
                pairs = [(x["geometry"], y["geometry"])] + list(zip(x["hair"], y["hair"]))
                if len(x["hair"]) != len(y["hair"]):
                    differences.append("evaluated.instances[%d].hair: count differs" % i)
                    same = False
                for a, b in pairs:
                    if a == b or (a, b) in checked:
                        continue
                    checked.add((a, b))
                    where = "%s geometry of %s" % (label, x["object"][1])
                    if a is None or b is None:
                        differences.append(where + ": present on one side only")
                        same = False
                        continue
                    ra, rb = old["geometry"][a], new["geometry"][b]
                    meta_a = {k: v for k, v in ra.items() if k not in ("blob", "arrays")}
                    meta_b = {k: v for k, v in rb.items() if k not in ("blob", "arrays")}
                    if not compare_json(meta_a, meta_b, where, differences):
                        same = False
                        continue
                    arrays_a, arrays_b = load_arrays(captured_folder, ra), load_arrays(replayed_folder, rb)
                    if set(arrays_a) != set(arrays_b):
                        differences.append(where + ": attribute sets differ: %s" % sorted(set(arrays_a) ^ set(arrays_b)))
                        same = False
                        continue
                    for name in sorted(arrays_a):
                        u, v = arrays_a[name], arrays_b[name]
                        if u.shape != v.shape or u.dtype != v.dtype:
                            differences.append("%s: %s has a different size or type" % (where, name))
                            same = False
                        elif u.dtype.kind == "f":
                            if not np.allclose(u, v, rtol=1e-5, atol=1e-6, equal_nan=True):
                                differences.append("%s: %s differs by up to %g" % (where, name, float(np.nanmax(np.abs(u - v)))))
                                same = False
                            elif len(tolerated) < 8 and not np.array_equal(u, v, equal_nan=True):
                                changed = u != v
                                changed &= ~(np.isnan(u) & np.isnan(v))
                                delta = np.max(np.abs(u[changed] - v[changed]))
                                tolerated.append("%s: %s differs in %d components, max absolute change %.9g" %
                                                 (where, name, np.count_nonzero(changed), delta))
                        elif not np.array_equal(u, v):
                            differences.append("%s: %s differs" % (where, name))
                            same = False
    result["match"] = "tolerance" if same and not differences else "drift"
    if result["match"] == "tolerance":
        if result["captured_authored_digest"] != result["replayed_authored_digest"]:
            tolerated.append("authored data-block digests differ")
        result["tolerance_details"] = tolerated or ["evaluated snapshot digests differ"]
    return result
