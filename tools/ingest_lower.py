# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Per William Krogstad-Østensen
"""Lower an ingestion snapshot to .br without Blender. Used by tools/ingest.py export --snapshot-only.

This structural preview writes evaluated meshes, the camera, basic lamps and supported surface programs.
Unsupported graph dependencies retain the legacy preview and a diagnostic.
"""
import array
import io
from collections import Counter
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from volume_export import complete_source_domain
from export_blender import BOX_VISIBILITY, FieldGraph, ShaderGraph, append_medium, write_stratum

POINT_W_TO_SR = 1.0 / (4.0 * math.pi)
CODES = {"<f4": "f", "<i4": "i", "?": "b"}


class Unsupported(Exception):
    pass


def f(*values):
    return " ".join("%.9g" % x for x in values)


def safe(name):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "_"


def value(x):
    """Snapshot numbers are plain, or a tagged non-finite float."""
    if isinstance(x, dict) and "float" in x:
        return float(x["float"])
    return x


def read_arrays(package, record, wanted=None):
    if not record.get("blob"):
        return {}
    data = memoryview((Path(package) / "geometry" / (record["blob"] + ".bin")).read_bytes())
    out = {}
    for entry in record["arrays"]:
        key = (entry["name"], entry["domain"])
        # Slice even unused attributes so malformed offsets still fail export.
        raw = data[entry["offset"]:entry["offset"] + entry["nbytes"]]
        if wanted is not None and key not in wanted:
            continue
        values = array.array(CODES[entry["dtype"]])
        values.frombytes(raw)
        if sys.byteorder == "big" and entry["dtype"] != "?":
            values.byteswap()
        out[key] = values
    return out


def rows(matrix):
    return [[float(value(x)) for x in row] for row in matrix]


def point(m, p):
    return tuple(m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] for i in range(3))


def column(m, k):
    return (m[0][k], m[1][k], m[2][k])


def unit(v):
    length = math.sqrt(sum(x * x for x in v))
    if not length or not math.isfinite(length):
        raise Unsupported("degenerate transform")
    return tuple(x / length for x in v)


def determinant(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def node_index(ref):
    match = re.match(r"nodes\[(\d+)\]", ref.get("ref", "")) if isinstance(ref, dict) else None
    return int(match.group(1)) if match else None


def socket(node, name):
    for item in node.get("inputs") or []:
        if item.get("name") == name or item.get("identifier") == name:
            return item
    return None


def surface_node(tree):
    """The node linked to the Surface input of the active output, or None."""
    nodes = tree.get("nodes") or []
    outputs = [i for i, n in enumerate(nodes) if n.get("is_active_output")]
    for link in tree.get("links") or []:
        target = link.get("to_socket", {}).get("ref", "")
        if node_index(link.get("to_node")) in outputs and target.endswith(".inputs[0]") and not link.get("is_muted"):
            return nodes[node_index(link["from_node"])]
    return None


def constant(node, name, size):
    item = socket(node, name)
    if item is None or item.get("is_linked"):
        return None
    default = item.get("default_value")
    if size == 1:
        return float(value(default)) if isinstance(default, (int, float, dict)) else None
    if isinstance(default, list) and len(default) >= size:
        return [float(value(x)) for x in default[:size]]
    return None


class Sockets(list):
    """Blender sockets have ordered positions and non-unique display names."""

    def __getitem__(self, key):
        if isinstance(key, str):
            for s in self:
                if s.name == key:
                    return s
            raise KeyError(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        return any(s.name == key for s in self) if isinstance(key, str) else super().__contains__(key)


class SnapshotSocket:
    def __init__(self, node, record):
        self.node = node
        self.name, self.identifier = record["name"], record["identifier"]
        self.type, self.enabled = record["type"], record["enabled"]
        self.is_linked, self.links = record["is_linked"], []
        self.default_value = record.get("default_value")


class SnapshotGraph(ShaderGraph):
    # Explicitly restrict operations to those with all dependencies in RNA
    # or in the renderer's hit context. Never dereference a live Blender ID.
    def output(self, socket, path):
        kind = socket.node.type
        if kind not in {"VALUE", "RGB", "MATH", "VECT_MATH", "CLAMP", "MIX", "MIX_RGB", "MAP_RANGE",
                        "COMBXYZ", "COMBRGB", "COMBINE_COLOR", "SEPXYZ", "SEPRGB", "SEPARATE_COLOR",
                        "RGBTOBW", "INVERT", "BRIGHTCONTRAST", "HUE_SAT", "REROUTE", "NEW_GEOMETRY",
                        "LIGHT_PATH", "ADD_SHADER", "MIX_SHADER", "EMISSION", "BSDF_DIFFUSE", "BSDF_GLOSSY",
                        "BSDF_PRINCIPLED", "BSDF_TRANSLUCENT", "BSDF_TRANSPARENT"}:
            raise ValueError("snapshot needs " + kind)
        if (kind, socket.identifier) in {("LIGHT_PATH", "Ray Length"), ("NEW_GEOMETRY", "Tangent")}:
            raise ValueError("snapshot lacks transform for " + socket.identifier)
        return super().output(socket, path)

    def radial_tangent(self, axis):
        raise ValueError("snapshot lacks generated coordinates")


def material_inputs(block):
    tree = (block.get("node_tree") or {}).get("embedded")
    if not tree:
        raise ValueError("no node tree")
    sockets, outputs = {}, []
    for i, record in enumerate(tree["nodes"]):
        node = SimpleNamespace(**{k: v for k, v in record.items() if not k.startswith("_")})
        for side in ("inputs", "outputs"):
            items = Sockets(SnapshotSocket(node, s) for s in record[side])
            setattr(node, side, items)
            for j, item in enumerate(items):
                sockets[f"nodes[{i}].{side}[{j}]"] = item
        if node.type == "OUTPUT_MATERIAL" and node.is_active_output and node.target in {"ALL", "CYCLES"}:
            outputs.append(node)
    if len(outputs) != 1 or outputs[0].mute:
        raise ValueError("ambiguous or inactive material output")
    for link in tree["links"]:
        source = sockets[link["from_socket"]["ref"]]
        target = sockets[link["to_socket"]["ref"]]
        target.links.append(SimpleNamespace(from_socket=source, from_node=source.node,
                                            is_muted=link["is_muted"], is_valid=link["is_valid"]))
    return outputs[0].inputs

def surface_program(block, label):
    inputs = material_inputs(block)
    if any(s.is_linked and s.name != "Surface" for s in inputs):
        raise ValueError("snapshot needs volume or displacement")
    # Volume links were rejected above. Preserve the material's transparent
    # shadow policy when compiling transparent leaves inside a Mix or Add.
    material = SimpleNamespace(use_nodes=False, use_transparent_shadow=block.get("use_transparent_shadow", True))
    graph = SnapshotGraph({}, None, None, material)
    root = graph.bind(inputs["Surface"], "surface")
    suffix = " emission 1 1 1" if root.emission else ""
    return [f"mat {label} 0 0 0{suffix}", *graph.records(label)]


class GridGraph(FieldGraph, SnapshotGraph):
    def output(self, socket, path):
        if socket.node.type in {"VOLUME_INFO", "ATTRIBUTE"}:
            return ShaderGraph.output(self, socket, path)
        return super().output(socket, path)


def grid_records(package, record, block, matrix, visibility):
    """Compile evaluated sockets and reconstruct the captured active grid union."""
    if "grid_order" not in record:
        raise ValueError("no active grid samples in snapshot")
    inputs = material_inputs(block)
    if inputs["Surface"].is_linked or not inputs["Volume"].is_linked:
        raise ValueError("expected a volume-only material")
    arrays = read_arrays(package, record)
    indices = arrays["index", "VOXEL"]
    nx, ny, _ = record["field_shape"]
    scale = 1.
    if record["space"] == "OBJECT":
        length = math.hypot(*(sum(row[:3]) for row in matrix[:3]))
        if not length:
            raise ValueError("singular volume transform")
        scale = math.sqrt(3)/length
    records, variants = [], [0]
    mask = sum(1 << i for i, key in enumerate(BOX_VISIBILITY) if not visibility.get(key, True))
    for ray in variants:
        graph = GridGraph({}, SimpleNamespace(type="VOLUME"), None)
        lobes = graph.volume(inputs["Volume"], scale, record["grid_order"], ray)
        if not ray:
            variants.extend(sorted(graph.ray_flags))
        hidden = mask | (63 ^ ray if ray else sum(graph.ray_flags))
        if hidden == 63:
            continue
        channels = [arrays[name, "GRID"] for name in graph.attributes]
        if not channels or any(len(channel) != 3*len(indices) for channel in channels):
            raise ValueError("invalid snapshot grid layout")
        selected = sum(1 << record["grid_order"].index(name) for name in graph.attributes)
        active = arrays["active", "VOXEL"]
        # A disjoint unused grid must not enlarge the source domain.
        used = {i: (j%nx, j//nx%ny, j//(nx*ny)) for i, j in enumerate(indices) if active[i] & selected}
        if not used:
            continue
        lo = [min(p[k] for p in used.values())-1 for k in range(3)]
        shape = [max(p[k] for p in used.values())-lo[k]+2 for k in range(3)]
        if record.get("source") == "mantaflow":
            # Gas domain bounds come from the cache, including empty margins.
            lo, shape = [0, 0, 0], record["field_shape"]
        transform = rows(record["index_matrix"])
        for row, value_at_origin in zip(transform, point(transform, lo)):
            row[3] = value_at_origin
        affine = [sum(row[k]*transform[k][j] for k in range(4)) for row in matrix[:3] for j in range(4)]
        samples = {}
        for i, p in used.items():
            x, y, z = (c-d for c, d in zip(p, lo))
            samples[x+shape[0]*(y+shape[1]*z)] = [c[3*i:3*i+3] for c in channels]
        complete_source_domain(inputs["Volume"], shape, samples, len(channels))
        data = " ".join("%d %s" % (index, f(*(x for c in sample for x in c)))
                        for index, sample in sorted(samples.items()))
        for g, alpha, scatter, absorb, source, params in lobes:
            records.extend(graph.program((scatter, absorb, source, *params[1:])))
            zero = graph.nodes[("color", "0 0 0")]
            flags = [(float(v != zero),)*3 for v in (scatter, absorb, source)]
            append_medium(records, [0]*3, [n-1 for n in shape], (*flags[:2], g, alpha, flags[2], None), False)
            records[-1] += " transform " + f(*affine) + (" hidden %d" % hidden if hidden else "")
            records[-1] += " field %d %d %d %s %s %s %d %d %s" % (
                *shape, scatter, absorb, " ".join((source, *params)), len(channels), len(samples), data)
    return records


def material_record(block):
    """Return (record text, status, detail) for one evaluated material."""
    fallback = [float(value(x)) for x in (block.get("diffuse_color") or [0.8, 0.8, 0.8])[:3]]
    tree = (block.get("node_tree") or {}).get("embedded")
    node = surface_node(tree) if tree else None
    kind = (node or {}).get("bl_idname")
    if kind == "ShaderNodeBsdfPrincipled":
        base = constant(node, "Base Color", 3)
        strength, glow = constant(node, "Emission Strength", 1), constant(node, "Emission Color", 3)
        text = f(*(base or fallback))
        if strength and glow and any(glow):
            text += " emission " + f(*(c * strength for c in glow))
        linked = sorted(i.get("name", "?") for i in node.get("inputs") or [] if i.get("is_linked"))
        if linked:
            return text, "unsupported", ("Principled BSDF inputs driven by nodes are not lowered here: %s. "
                                         "Constants or the viewport colour are used" % ", ".join(linked))
        return text, "approximated", ("Principled BSDF lowered to its constant base colour and emission. "
                                      "Every other input is ignored")
    if kind == "ShaderNodeBsdfDiffuse":
        return f(*(constant(node, "Color", 3) or fallback)), "approximated", "Diffuse BSDF lowered to its constant colour"
    if kind == "ShaderNodeEmission":
        colour, strength = constant(node, "Color", 3), constant(node, "Strength", 1)
        if colour is not None and strength is not None:
            return "0 0 0 emission " + f(*(c * strength for c in colour)), "approximated", "Emission lowered to a constant"
    return f(*fallback), "unsupported", "The surface graph (%s) is not lowered. The viewport colour is used" % (
        kind or "no surface shader")


def lamp(block, matrix):
    """Return (record or None, status, detail) for one evaluated light."""
    kind = block.get("type")
    energy = float(value(block.get("energy", 0))) * 2 ** float(value(block.get("exposure", 0)))
    colour = [float(value(c)) for c in block.get("color", [1, 1, 1])[:3]]
    note = "Constant colour and strength. Visibility flags, linking and lamp graphs are ignored"
    origin = column(matrix, 3)
    radius = float(value(block.get("shadow_soft_size", 0)))
    normalize = block.get("normalize", True)
    if kind in ("POINT", "SPOT"):
        e = energy * POINT_W_TO_SR
        if not normalize:
            e *= 4 * math.pi * radius * radius if radius > 0 else 4.0
        tail = ""
        if radius > 0:
            tail = " radius " + f(radius) + ("" if block.get("use_soft_falloff", True) else " sphere")
        if kind == "POINT":
            return "point " + f(*origin, *(c * e for c in colour)) + tail, "approximated", note
        z = column(matrix, 2)
        return ("spot " + f(*origin, *column(matrix, 0), *column(matrix, 1), *(-x for x in z),
                            min(math.degrees(float(value(block.get("spot_size", math.pi)))), 180),
                            float(value(block.get("spot_blend", 0))), *(c * e for c in colour)) + tail,
                "approximated", note)
    if kind == "SUN":
        angle = min(float(value(block.get("angle", 0))), math.pi)
        if not normalize and angle > 0:
            energy *= math.pi * math.sin(angle / 2) ** 2
        return "sun " + f(*unit(column(matrix, 2)), angle, *(c * energy for c in colour)), "approximated", note
    if kind == "AREA" and block.get("shape") in ("SQUARE", "RECTANGLE", "DISK", "ELLIPSE"):
        size = float(value(block.get("size", 1)))
        size_y = float(value(block.get("size_y", size))) if block["shape"] in ("RECTANGLE", "ELLIPSE") else size
        u = [x * size for x in column(matrix, 0)]
        v = [x * size_y for x in column(matrix, 1)]
        if determinant(matrix) < 0:
            u = [-x for x in u]
        ellipse = block["shape"] in ("DISK", "ELLIPSE")
        if not normalize:
            energy *= math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(x * x for x in v)) * (math.pi / 4 if ellipse else 1)
        return (("ellipse " if ellipse else "area ") + f(*origin, *u, *v, *(c * energy for c in colour)),
                "approximated", note + ". Spread is 180 degrees")
    return None, "unsupported", "No br record exists for %s lights" % kind


def camera_lines(evaluated):
    camera = evaluated.get("camera")
    if not camera or not camera.get("view_frame"):
        raise Unsupported("the snapshot has no active camera")
    block = evaluated["datablocks"].get(camera.get("evaluated_data")) or {}
    kind = block.get("type")
    if kind not in ("PERSP", "ORTHO"):
        raise Unsupported("camera type %s needs the Blender exporter" % kind)
    m = rows(camera["matrix_world"])
    frame = [[float(value(x)) for x in corner] for corner in camera["view_frame"]]
    eye = column(m, 3)
    forward = unit(tuple(-x for x in column(m, 2)))
    up = unit(column(m, 1))
    tangent = abs((frame[0][1] - frame[1][1]) / (2 * frame[0][2])) if frame[0][2] else 0.0
    line = "camera " + f(*eye, *(eye[i] + forward[i] for i in range(3)), *up, math.degrees(2 * math.atan(tangent)))
    if value(block.get("shift_x", 0)) or value(block.get("shift_y", 0)):
        width, height = frame[0][0] - frame[3][0], frame[0][1] - frame[1][1]
        shift = [float(x) + 0.0 for x in f((frame[0][0] + frame[3][0]) / (2 * width),
                                           (frame[0][1] + frame[1][1]) / (2 * height)).split()]
        if any(shift):
            line += " shift " + f(*shift)
    lines = [line]
    settings = evaluated["datablocks"].get(evaluated.get("scene_settings")) or {}
    render = settings.get("render") or {}
    if render.get("pixel_aspect_x") and render.get("pixel_aspect_y"):
        aspect = float(value(render["pixel_aspect_x"])) / float(value(render["pixel_aspect_y"]))
        if aspect != 1:
            lines.append("pixel_aspect " + f(aspect))
    if determinant(m) < 0:
        lines.append("mirror_x")
    if kind == "ORTHO":
        lines.append("orthographic " + f(abs(frame[0][1] - frame[1][1])))
    clip = float(value(block.get("clip_start", 0)))
    if 0 < clip <= 1e12:
        lines.append("clip_start " + f(clip))
    dof = block.get("dof") or {}
    if dof.get("use_dof"):
        focus = float(value(dof.get("focus_distance", 0)))
        target = dof.get("focus_object")
        if isinstance(target, dict) and "id" in target:
            other = evaluated["datablocks"].get("OBJECT|%s|%s" % (target["id"][2] or "", target["id"][1])) or {}
            if other.get("matrix_world"):
                there = column(rows(other["matrix_world"]), 3)
                focus = abs(sum((there[i] - eye[i]) * forward[i] for i in range(3)))
        radius = (0.5 if kind == "ORTHO" else 0.0005 * float(value(block.get("lens", 50)))) / float(value(dof.get("aperture_fstop", 1)))
        line = "lens " + f(radius, max(1e-6, focus))
        blades, ratio = dof.get("aperture_blades", 0), float(value(dof.get("aperture_ratio", 1)))
        if blades or ratio != 1:
            line += " aperture " + f(blades, float(value(dof.get("aperture_rotation", 0))), ratio)
        lines.append(line)
    return lines


def world_record(evaluated):
    block = evaluated["datablocks"].get(evaluated.get("world") or "")
    if not block:
        return "world 0 0 0", None
    tree = (block.get("node_tree") or {}).get("embedded")
    node = surface_node(tree) if tree else None
    if node and node.get("bl_idname") == "ShaderNodeBackground":
        colour, strength = constant(node, "Color", 3), constant(node, "Strength", 1)
        if colour is not None and strength is not None:
            return "world " + f(*(c * strength for c in colour)), ("approximated", "Constant background colour")
    colour = [float(value(x)) for x in (block.get("color") or [0, 0, 0])[:3]]
    return "world " + f(*colour), ("unsupported", "The world graph is not lowered. The viewport colour is used")


def traced_instances(instances, body, trace):
    for inst in instances:
        start = len(body)
        yield inst
        row = {key: inst[key] for key in ("object", "parent", "type", "persistent_id")}
        row["ranges"] = []
        if len(body) != start:
            row["ranges"].append(dict(start=start, count=len(body)-start,
                                      records=dict(Counter(line.split(" ", 1)[0] for line in body[start:]))))
        trace.append(row)
    for row in trace:
        for span in row["ranges"]:
            span["from_end"] = len(body) - span.pop("start")


def lower(package, evaluated, stream, trace):
    """Write a .br scene from the snapshot. Returns lowering entries. Raises Unsupported when no image is possible."""
    entries = []

    def entry(feature, status, detail, **numbers):
        entries.append(dict(feature=feature, status=status, detail=detail, retained=True, **numbers))

    blocks, geometry = evaluated["datablocks"], evaluated["geometry"]
    lines = ["# lowered from an ingestion snapshot without Blender: geometry, camera, lamps and surface programs"]
    lines += camera_lines(evaluated)
    text, note = world_record(evaluated)
    lines.append(text)
    if note:
        entry("world", *note)
    names = {}

    def material(name, library):
        key = (name, library)
        if key not in names:
            block = blocks.get("MATERIAL|%s|%s" % (library or "", name)) if name else None
            label = safe(name or "default")
            while label in {v for v in names.values()}:
                label += "_"
            names[key] = label
            if block is None:
                lines.append("mat %s 0.8 0.8 0.8" % label)
                entry("material." + (name or "default"), "approximated", "No material. Default grey is used")
            else:
                try:
                    program = surface_program(block, label)
                except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                    record, status, detail = material_record(block)
                    lines.append("mat %s %s" % (label, record))
                    if block.get("node_tree"):
                        status = "unsupported"
                        detail = f"Surface program unavailable ({exc}). {detail}"
                    entry("material." + name, status, detail)
                else:
                    lines.extend(program)
                    entry("material." + name, "approximated", "Surface graph compiled from evaluated sockets")
        return names[key]

    curve_like = {"CURVE", "SURFACE", "FONT", "META"}
    converted = {inst["object"][1] for inst in evaluated["instances"] if inst["type"] in curve_like}
    triangles = 0
    body = []
    cache = {}
    for inst in traced_instances(evaluated["instances"], body, trace):
        if not inst["show_self"]:
            continue
        kind = inst["type"]
        matrix = rows(inst["matrix_world"])
        if kind == "LIGHT":
            block = blocks.get(inst.get("evaluated_data")) or {}
            record, status, detail = lamp(block, matrix)
            if record:
                body.append(record)
            entry("light." + inst["object"][1], status, detail)
            continue
        if kind == "MESH" and inst["is_instance"] and inst["object"][1] in converted:
            continue  # companion of a curve-family object that is lowered below
        record = geometry.get(inst["geometry"]) if inst["geometry"] else None
        if record and "fluid" in record:
            record = dict(record["fluid"], arrays=record["arrays"], blob=record["blob"])
        if record and record["kind"] == "volume":
            feature = "volume." + inst["object"][1]
            try:
                slot = inst["material_slots"][0]
                block = blocks["MATERIAL|%s|%s" % (slot.get("library") or "", slot["material"])]
                media = grid_records(package, record, block, matrix, inst["visibility"])
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, ImportError) as exc:
                entry(feature, "unsupported", "Volume unavailable (%s)" % exc)
            else:
                body.extend(media)
                entry(feature, "approximated", "Active volume samples with trilinear reconstruction")
            continue
        if not inst["visibility"].get("visible_camera", True):
            entry("object." + inst["object"][1], "unsupported",
                  "Hidden from camera rays. This preview omits it, so its shadows and reflections are missing")
            continue
        if inst["hair"]:
            entry("hair." + inst["object"][1], "unsupported", "Particle hair is kept in the snapshot but not lowered here")
        if record is None or record["kind"] != "mesh":
            if record is not None or kind in ("GREASEPENCIL", "GPENCIL"):
                entry("%s.%s" % (kind.lower(), inst["object"][1]), "unsupported",
                      "%s geometry is kept in the snapshot but not lowered here" % kind)
            continue
        if inst["geometry"] not in cache:
            wanted = (("position", "POINT"), (".corner_vert", "CORNER"),
                      ("face_offsets", "FACE"), ("material_index", "FACE"))
            arrays = read_arrays(package, record, wanted)
            cache[inst["geometry"]] = tuple(arrays.get(key) for key in wanted)
        positions, corners, offsets, indices = cache[inst["geometry"]]
        if not positions or not corners or not offsets:
            continue
        slots = [(s["material"], s.get("library")) for s in inst["material_slots"]]
        world = [point(matrix, positions[i:i + 3]) for i in range(0, len(positions), 3)]
        for face in range(len(offsets) - 1):
            start, end = offsets[face], offsets[face + 1]
            slot = indices[face] if indices else 0
            label = material(*(slots[slot] if 0 <= slot < len(slots) else (None, None)))
            a = world[corners[start]]
            for k in range(start + 1, end - 1):
                body.append("tri %s %s" % (label, f(*a, *world[corners[k]], *world[corners[k + 1]])))
                triangles += 1
    if not triangles and not any(line.startswith("medium ") for line in body):
        detail = next((x["detail"] for x in entries if x["feature"].startswith("volume.")), "")
        raise Unsupported("the snapshot has no camera-visible mesh surfaces" + (". " + detail if detail else ""))
    entry("geometry.surfaces", "approximated",
          "Faces are fan-triangulated in world space. Normals, UVs, attributes, displacement and motion are not written",
          records=triangles)
    # Keep material definitions before geometry without joining the whole scene.
    for records in (lines, body):
        for start in range(0, len(records), 4096):
            stream.write("\n".join(records[start:start + 4096]))
            stream.write("\n")
    return entries


def lower_shutter(package, evaluated, stream, traces):
    """Use the additional sample times as equal-weight strata, in capture order."""
    samples = evaluated["samples"]
    base = io.StringIO()
    traces.append([])
    entries = lower(package, evaluated, base, traces[0])
    stream.write("shutter %d\n" % len(samples))
    stream.write(base.getvalue())
    indices = {}
    for i, record in enumerate(base.getvalue().splitlines()):
        indices.setdefault(record, []).append(i)
    for i, sample in enumerate(samples):
        output = io.StringIO()
        traces.append([])
        entries.extend(dict(entry, stratum=i) for entry in lower(package, sample, output, traces[-1]))
        stream.write("stratum %d\n" % i)
        write_stratum(stream, indices, output.getvalue().splitlines())
    return entries
