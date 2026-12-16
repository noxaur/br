"""Blender headless exporter -> .br scene (evaluated meshes, diffuse, point, spot and area lights).

Usage: blender -b file.blend -P tools/export_blender.py -- out.br [--sample-clamp]

Format (whitespace separated, one record per line, '#' comments):
  camera ex ey ez tx ty tz ux uy uz vfov_deg
  world r g b
  hit_clamp direct indirect [uniform|tree]  (only with --sample-clamp and a nonzero Cycles Clamp Direct or Indirect;
      without a suffix it limits ray hits and world escape only; uniform (Light Tree off) or tree (Light Tree on,
      at most two lights) also limits each sampled point light at its selection probability times the limit. The
      suffix is written only when sample_clamp_issues finds nothing; otherwise the plain record and a warning)
  mat name r g b [principled metallic roughness [multiscatter]] [emission Er Eg Eb [blue from_min from_max to_min
      to_max clamp]]  (before use; metallic, roughness finite in [0, 1]; multiscatter when the Principled BSDF
      distribution is Multiscatter GGX, absent for GGX; emission is two-sided radiance Color x Strength, or with
      blue the Emission Color times a Map Range of the blue channel of each triangle's mr texel)
  tex name width height encoding (follow with height rows of hex RGB32F)
  tri mat ax ay az bx by bz cx cy cz [n nax nay naz nbx nby nbz ncx ncy ncz] [uv texture filter au av bu bv cu cv]
      [mr texture filter au av bu bv cu cv]  (principled materials only: green = metallic, red = roughness,
       non-color, replacing both constants; follows uv and screen, precedes normal and bump)
      [normal texture filter au av bu bv cu cv strength (tx ty tz sign)*3 (nx ny nz)*3 (inverse transpose columns)*3
       | object_normal texture filter au av bu bv cu cv sa sb sc (nx ny nz)*3 (inverse transpose columns)*3]
      [bump strength distance filter_width detail rough (px py pz)*3 (r0x r0y r0z) (r1x r1y r1z) (r2x r2y r2z)]
      (screen follows the uv block: screen factor offset sign length from_min from_max to_min to_max clamp
       ao_distance ao_samples p0 r0 g0 b0 p1 r1 g1 b1 = legacy Screen of the uv color over a 2-stop linear
       ColorRamp of IsHit * MapRange(hit distance) * |dot(hit normal, Ng)| * AO, where the Raycast starts at
       P + offset*Ng along sign*Ng and the Raycast and AO see only triangles of the same object)
  object id                      (later triangles belong to object id >= 0 for local rays; -1 for none)
      (bump: world-space Blender Bump of 3D fBM Noise Fac; p = object corner * noise Scale, rows = Scale *
       inverse world 3x3 so dp = rows @ dP_world; distance is signed, negative when inverted)
  point x y z Ir Ig Ib [radius R]  (radiant intensity, W/sr; radius is the Cycles light Radius, written only in
       scenes with exported glass, where a light seen right after a glass event is hit as a disk of radius R)
  spot x y z ux uy uz vx vy vz dx dy dz angle_deg blend Ir Ig Ib  (point intensity masked by a cone
       around d; u, v, d are the world object X, Y and -Z axes with scale, angle is the full Spot Size)
  ellipse x y z ux uy uz vx vy vz R G B  (full diameters, same convention as area)
  area x y z ux uy uz vx vy vz R G B  (full edges, emits along -U cross V, RGB power)
      (point, ellipse and area then end with "noglossy" and "notransmission" when the light object is hidden
       from glossy or transmission rays, written only in scenes with exported glass; point, spot, ellipse and
       area end with "novolume" when the light is hidden from volume scattering)
  medium xmin ymin zmin xmax ymax zmax sr sg sb ar ag ab g alpha  (homogeneous medium filling a world-space
       axis-aligned box: scattering and absorption coefficients per Blender unit, Draine phase with anisotropy g
       and alpha, alpha 0 = Henyey-Greenstein; overlapping media add)
Surfaces are two-sided Lambertian unless their material is principled. A Principled BSDF Surface exports as
principled when its constant Metallic is above zero, when Metallic and Roughness read the green and red
channels of one Non-Color Image Texture (Separate XYZ Y and X or Separate Color Green and Red), or when its
Metallic is zero and its dielectric specular layer is on (Specular IOR Level above zero, IOR not 1) and
supported (no Transmission, Coat, Sheen, Subsurface, Thin Film, Anisotropic or Alpha below 1). The renderer
models that layer as IOR 1.5, Specular IOR Level .5 and a white Specular Tint; when the layer is on and
supported, other values or links warn. Other zero-Metallic Principled BSDFs keep the legacy diffuse export,
which is exact for a layer that is off. Unsupported Metallic/Roughness links warn and use the socket values. An
Emission Surface exports base 0 0 0 and Color x Strength. A Principled Surface adds Emission Color x Emission
Strength, or a Map Range of the blue channel of its Metallic/Roughness texture as the strength. Other emission
links warn and drop the emission. Units: Blender units, linear RGB.
Faces whose material is volume-only (Volume linked, Surface unlinked) are omitted. When the object is a closed
axis-aligned box and its Volume is a constant Volume Scatter (Henyey-Greenstein or Draine), Volume Absorption or
an Add Shader of those, it exports as a medium record; any other volume-only faces warn and render transparent.
Volumes behind a Surface and world volumes warn and are dropped.
A Glass BSDF Surface, or a Principled BSDF Surface with Transmission Weight 1, Metallic 0 and white default
specular, exports as "mat name r g b glass ior [principled] [noshadow]": a smooth dielectric boundary with
constant Color or Base Color in [0, 1] and IOR in [0.1, 10] (inside over outside). Roughness up to 0.03 is
approximated as smooth with a warning; thin film, dispersion and Volume absorption are ignored with a warning.
Glass needs the object's glass faces to form a closed, consistently wound mesh; mirrored instances keep their
outward winding. Unsupported glass warns and keeps the legacy export; glass tris carry only optional n normals.
"""
import math
import os
import sys
from collections import Counter

import bpy
from mathutils import Vector

# The loader rejects values beyond 1e12; strengths that large already saturate the map.
STRENGTH_MAX = 1e12

# Bump records share the loader's limits: |p| and |rows| <= 1e30, strength (0, 1e12], |distance| <= 1e12.
COORD_MAX = 1e30
BUMP_MAX = 1e12

# The loader accepts emission radiance and Map Range values up to 1e12.
EMISSION_MAX = 1e12

# Appended to Metallic/Roughness UV warnings when the material's Emission Strength reads that texture's blue channel.
BLUE_LOST = "; its blue-channel Emission Strength is lost, so those faces do not emit"

# Isotropic radiant power is distributed over 4*pi steradians.
POINT_W_TO_SR = 1.0 / (4.0 * math.pi)

# The loader accepts point light radii up to this value.
RADIUS_MAX = 1e9

# Cycles clamps Henyey-Greenstein and Draine anisotropy to this magnitude.
PHASE_G_MAX = 1.0 - 1e-3

# Medium boxes: vertices may sit this far (relative to the largest extent) off the box planes, and each face's
# triangles must cover its rectangle within this relative area.
BOX_TOL = 1e-5
BOX_AREA_TOL = 1e-4

# The loader accepts at most this many medium records and Draine alpha up to ALPHA_MAX.
MEDIA_MAX = 16
ALPHA_MAX = 1e6

# Glass: the loader's IOR range, and the largest roughness exported as a smooth approximation.
GLASS_IOR = (0.1, 10.0)
GLASS_ROUGHNESS_MAX = 0.03

# The loader accepts portal offsets and image emission scale, bias and floor up to this magnitude.
SPECIAL_MAX = 1e9

# Ray visibility a medium box must keep for br's volume model to match Cycles.
BOX_VISIBILITY = ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                  "visible_volume_scatter", "visible_shadow")


def f(*v):
    return " ".join("%.9g" % x for x in v)


def spot_axes_valid(axes):
    """Repeat src/scene.rs's spot check on the axes as written, so a nearly singular transform is skipped
    here rather than rejected by the renderer, which would refuse the whole scene."""
    axes = [[float(x) for x in f(*a).split()] for a in axes]
    inv = []
    for a in axes:
        d = a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
        if not 0 < d < math.inf:
            return False
        inv.append([x * (1 / d) for x in a])
    big = max(math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) for a in inv)
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = [[x * (1 / big) for x in a] for a in inv]
    det = (ay * bz - az * by) * cx + (az * bx - ax * bz) * cy + (ax * by - ay * bx) * cz
    return abs(det) >= 1e-12


def safe(name):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or "_"


def image_pixels(image):
    import numpy as np

    w, h = image.size
    if not w or not h or image.channels != 4:
        raise ValueError("missing or unreadable image")
    rgba = np.empty((h, w, 4), dtype=np.float32)
    image.pixels.foreach_get(rgba.ravel())
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    # Blender exposes float buffers in scene space, but byte buffers retain
    # their input encoding. Cycles filters byte sRGB before decoding the sample.
    space = image.colorspace_settings
    encoding = "linear"
    if not image.is_float and space.name == "sRGB":
        encoding = "srgb"
    elif not image.is_float and not space.is_data:
        try:
            import PyOpenColorIO as ocio
            processor = ocio.GetCurrentConfig().getProcessor(space.name, "scene_linear")
            processor.getDefaultCPUProcessor().applyRGB(rgb)
        except ImportError:
            if space.name not in ("Linear", "Linear Rec.709"):
                raise ValueError("unsupported color space " + space.name)
    if not np.isfinite(rgb).all():
        raise ValueError("non-finite image")
    return encoding, rgb.clip(0, 1).astype(">f4")


def active_link(socket):
    if not socket.is_linked:
        raise ValueError("missing shader link")
    link = socket.links[0]
    if not link.is_valid or link.is_muted or link.from_node.mute:
        raise ValueError("inactive shader link")
    return link


def default_mapping(node):
    m = node.texture_mapping
    return (m.vector_type == "POINT" and not any(m.translation) and not any(m.rotation) and
            tuple(m.scale) == (1, 1, 1) and not m.use_min and not m.use_max and
            (m.mapping_x, m.mapping_y, m.mapping_z) == ("X", "Y", "Z") and m.mapping == "FLAT")


def image_link(socket, images, role="base color"):
    link = active_link(socket)
    node = link.from_node
    if (node.type != "TEX_IMAGE" or link.from_socket.name != "Color" or not default_mapping(node) or
            not node.image or node.image.source not in {"FILE", "GENERATED"} or
            node.projection != "FLAT" or node.extension not in {"REPEAT", "EXTEND"} or
            node.interpolation not in {"Linear", "Closest"}):
        raise ValueError("unsupported %s link" % role)
    vector = node.inputs["Vector"]
    layer = ""
    if vector.is_linked:
        source = active_link(vector)
        if source.from_node.type == "UVMAP":
            layer = source.from_node.uv_map
        elif source.from_node.type != "TEX_COORD" or source.from_socket.name != "UV":
            raise ValueError("unsupported texture coordinates")
    image = node.image.original
    if image not in images:
        images[image] = ("t%d" % len(images), image_pixels(image))
    mode = node.interpolation.lower() + ("_extend" if node.extension == "EXTEND" else "")
    return images[image][0], mode, layer


def base_link(socket, images):
    """Return (texture, mode, layer, overlay, screen) of a supported base color link."""
    mix = active_link(socket).from_node
    if mix.type == "MIX_RGB" and mix.blend_type == "SCREEN":
        factor, first, second = mix.inputs
        if mix.use_clamp or mix.use_alpha or factor.is_linked or not 0 <= factor.default_value <= 1:
            raise ValueError("unsupported Screen parameters")
        texture, mode, layer, overlay, inner = base_link(first, images)
        if inner:
            raise ValueError("unsupported nested Screen")
        return texture, mode, layer, overlay, (factor.default_value, *screen_ramp(active_link(second)))
    return (*overlay_link(socket, images), None)


def overlay_link(socket, images):
    mix = active_link(socket).from_node
    if mix.type != "MIX_RGB":
        return (*image_link(socket, images), None)
    factor, first, second = mix.inputs
    if (mix.use_clamp or mix.blend_type != "OVERLAY" or mix.use_alpha or factor.is_linked or
            not first.is_linked or not second.is_linked):
        raise ValueError("unsupported legacy Mix")
    if not 0 <= factor.default_value <= 1:
        raise ValueError("unsupported Overlay parameters")
    scale, detail, rough = noise_link(active_link(second), "Overlay")
    texture, mode, layer = image_link(first, images)
    return texture, "overlay_" + mode, layer, (scale, factor.default_value, detail, rough)


def linear_vector(socket):
    """Return (a, b) with socket = a*Position + b*True Normal over Geometry and Vector Math Scale/Add/Subtract."""
    if not socket.is_linked:
        if any(getattr(socket, "default_value", (1,))):
            raise ValueError("unsupported Screen ray vector")
        return 0.0, 0.0
    link = active_link(socket)
    node, out = link.from_node, link.from_socket.identifier
    if node.type == "NEW_GEOMETRY" and out in {"Position", "True Normal"}:
        return (1.0, 0.0) if out == "Position" else (0.0, 1.0)
    if node.type == "VECT_MATH" and out == "Vector":
        if node.operation == "SCALE":
            k = node.inputs["Scale"]
            if k.is_linked:
                raise ValueError("unsupported Screen ray vector")
            a, b = linear_vector(node.inputs[0])
            return a * k.default_value, b * k.default_value
        if node.operation in {"ADD", "SUBTRACT"}:
            a0, b0 = linear_vector(node.inputs[0])
            a1, b1 = linear_vector(node.inputs[1])
            sign = 1 if node.operation == "ADD" else -1
            return a0 + sign * a1, b0 + sign * b1
    raise ValueError("unsupported Screen ray vector")


def scalar_factors(socket):
    """Flatten a chain of Math Multiply (and one Absolute) into factor links."""
    link = active_link(socket)
    node = link.from_node
    if node.type == "MATH" and node.operation == "MULTIPLY" and not node.use_clamp:
        return scalar_factors(node.inputs[0]) + scalar_factors(node.inputs[1])
    return [link]


def screen_ramp(link):
    """Return Screen parameters after the factor for ColorRamp(IsHit * MapRange(dist) * |dot(hitN, Ng)| * AO).

    Raycast and AO must be only_local, the Raycast position P + c*Ng and direction +-Ng, and AO on its default
    (smooth shading) normal."""
    ramp = link.from_node
    cr = ramp.color_ramp if ramp.type == "VALTORGB" else None
    if (not cr or link.from_socket.identifier != "Color" or cr.interpolation != "LINEAR" or cr.color_mode != "RGB" or
            len(cr.elements) != 2 or not cr.elements[0].position < cr.elements[1].position):
        raise ValueError("unsupported Screen ramp")
    stops = [c for e in cr.elements for c in (e.position, *e.color[:3])]
    raycast = ao = maprange = hit = normal = None
    for f in scalar_factors(ramp.inputs["Fac"]):
        node, out = f.from_node, f.from_socket.identifier
        if node.type == "MATERIAL_RAYCAST" and out == "Is Hit" and not hit:
            hit, raycast = True, raycast or node
            if raycast != node:
                raise ValueError("unsupported Screen raycast")
        elif node.type == "AMBIENT_OCCLUSION" and out == "AO" and not ao:
            ao = node
        elif node.type == "MAP_RANGE" and not maprange:
            maprange = node
        elif node.type == "MATH" and node.operation == "ABSOLUTE" and not node.use_clamp and not normal:
            dot = active_link(node.inputs[0])
            if dot.from_node.type != "VECT_MATH" or dot.from_node.operation != "DOT_PRODUCT":
                raise ValueError("unsupported Screen factor")
            ends = {(l.from_node.type, l.from_socket.identifier, l.from_node) for l in
                    (active_link(dot.from_node.inputs[0]), active_link(dot.from_node.inputs[1]))}
            kinds = {(t, o) for t, o, _ in ends}
            if kinds != {("MATERIAL_RAYCAST", "Hit Normal"), ("NEW_GEOMETRY", "True Normal")}:
                raise ValueError("unsupported Screen factor")
            normal = next(n for t, _, n in ends if t == "MATERIAL_RAYCAST")
        else:
            raise ValueError("unsupported Screen factor")
    if not (hit and ao and maprange and normal) or normal != raycast:
        raise ValueError("unsupported Screen factor")
    if (maprange.data_type != "FLOAT" or maprange.interpolation_type != "LINEAR" or
            any(maprange.inputs[k].is_linked for k in ("From Min", "From Max", "To Min", "To Max"))):
        raise ValueError("unsupported Screen Map Range")
    # The Map Range reads Hit Distance, optionally times Is Hit (zero on a miss either way).
    sources = scalar_factors(maprange.inputs["Value"])
    kinds = sorted((l.from_node == raycast, l.from_socket.identifier) for l in sources)
    if kinds not in ([(True, "Hit Distance")], [(True, "Hit Distance"), (True, "Is Hit")]):
        raise ValueError("unsupported Screen Map Range")
    lo, hi, to_lo, to_hi = (maprange.inputs[k].default_value for k in ("From Min", "From Max", "To Min", "To Max"))
    if lo == hi:
        raise ValueError("unsupported Screen Map Range")
    if not raycast.only_local or raycast.inputs["Length"].is_linked:
        raise ValueError("unsupported Screen raycast")
    position, direction = linear_vector(raycast.inputs["Position"]), linear_vector(raycast.inputs["Direction"])
    if position[0] != 1 or direction[0] != 0 or abs(direction[1]) != 1:
        raise ValueError("unsupported Screen raycast")
    length = raycast.inputs["Length"].default_value
    if (not ao.only_local or ao.inside or ao.inputs["Normal"].is_linked or ao.inputs["Distance"].is_linked or
            not 0 <= ao.samples <= 64):
        raise ValueError("unsupported Screen AO")
    values = (position[1], direction[1], length, lo, hi, to_lo, to_hi, float(maprange.clamp),
              ao.inputs["Distance"].default_value, ao.samples, *stops)
    if not all(math.isfinite(v) and abs(v) <= BUMP_MAX for v in values) or not length > 0:
        raise ValueError("unsupported Screen parameters")
    return values


def noise_link(link, role):
    """Return (scale, detail, roughness) of a normalized 3D fBM Noise Fac on default Object coordinates."""
    noise = link.from_node
    if (noise.type != "TEX_NOISE" or link.from_socket.identifier != "Fac" or
            not default_mapping(noise) or
            noise.noise_dimensions != "3D" or getattr(noise, "noise_type", None) != "FBM" or
            not noise.normalize or
            any(s.is_linked for s in noise.inputs if s.name != "Vector")):
        raise ValueError("unsupported %s noise" % role)
    # An unlinked Vector reads Generated coordinates, which are not exported.
    if not noise.inputs["Vector"].is_linked:
        raise ValueError("unsupported %s coordinates" % role)
    coords = active_link(noise.inputs["Vector"])
    if (coords.from_node.type != "TEX_COORD" or coords.from_node.object or
            coords.from_socket.name != "Object"):
        raise ValueError("unsupported %s coordinates" % role)
    scale, detail, rough, lacunarity, distortion = (
        noise.inputs[k].default_value for k in ("Scale", "Detail", "Roughness", "Lacunarity", "Distortion"))
    if (not math.isfinite(scale) or distortion or lacunarity != 2 or not 0 <= detail <= 8 or not detail.is_integer() or
            not 0 <= rough <= 1):
        raise ValueError("unsupported %s parameters" % role)
    return scale, int(detail), rough


def bump_link(node):
    """Return (strength, signed distance, filter width, scale, detail, roughness) or None when Bump is inert."""
    inputs = node.inputs
    names = ("Strength", "Distance", "Filter Width")
    if any(k in inputs and inputs[k].is_linked for k in names):
        raise ValueError("unsupported Bump parameter link")
    strength, distance = inputs["Strength"].default_value, inputs["Distance"].default_value
    # Blender versions without the socket use Cycles' fixed 0.1 filter width.
    width = inputs["Filter Width"].default_value if "Filter Width" in inputs else .1
    if not all(math.isfinite(x) for x in (strength, distance, width)):
        raise ValueError("invalid Bump parameters")
    height = inputs["Height"]
    # Cycles clamps strength at zero and blends normalize(s*bumped + (1-s)*input); zero strength, zero
    # distance or a constant (unlinked or muted) Height all return the Normal input unchanged.
    if strength <= 0 or not distance or not height.is_linked or height.links[0].is_muted:
        return None
    if not width > 0:
        raise ValueError("unsupported Bump filter width")
    scale, detail, rough = noise_link(active_link(height), "Bump height")
    distance = max(min(distance, BUMP_MAX), -BUMP_MAX)
    return min(strength, BUMP_MAX), -distance if node.invert else distance, width, scale, detail, rough


def normal_link(shader, surface, images):
    """Return (normal map, bump, notes) reached through the shader Normal chain.

    The outermost Bump (through any Bevels) is kept; Bevel and deeper Bump effects are dropped while their
    Normal inputs are followed. notes are warnings about omitted effects and unsupported sources."""
    if not surface or active_link(surface).from_node != shader:
        raise ValueError("unsupported normal surface")
    socket = shader.inputs["Normal"]
    node = active_link(socket).from_node
    bump, seen, notes = None, False, []
    while node.type in {"BUMP", "BEVEL"}:
        if node.type == "BUMP" and not seen:
            seen = True
            try:
                bump = bump_link(node)
            except ValueError as e:
                notes.append("%s: %s, effect omitted, following its Normal input" % (node.name, e))
        else:
            notes.append("%s effect omitted, following its Normal input" % node.name)
        socket = node.inputs["Normal"]
        if not socket.is_linked:
            return None, bump, notes
        try:
            node = active_link(socket).from_node
        except ValueError as e:
            notes.append("%s, ignoring normal map" % e)
            return None, bump, notes
    try:
        return normal_map(node, images), bump, notes
    except ValueError as e:
        if not seen:
            raise
        notes.append("%s, ignoring normal map" % e)
        return None, bump, notes


def normal_map(node, images):
    """Return a tangent or object-space Normal Map description, or None when it is inert."""
    if node.type != "NORMAL_MAP" or node.space not in {"TANGENT", "OBJECT"}:
        raise ValueError("unsupported normal map")
    flip = getattr(node, "convention", "OPENGL") == "DIRECTX"
    texture = image_link(node.inputs["Color"], images, "normal map color")
    strength = node.inputs["Strength"]
    if node.space == "OBJECT":
        if flip:
            raise ValueError("unsupported DirectX object-space normal map")
        if strength.is_linked:
            link = active_link(strength)
            attr = link.from_node
            if (attr.type != "ATTRIBUTE" or attr.attribute_type != "GEOMETRY" or
                    link.from_socket.identifier != "Fac" or not attr.attribute_name):
                raise ValueError("unsupported normal strength link")
            return ("object", *texture, attr.attribute_name)
        value = strength.default_value
        if not math.isfinite(value):
            raise ValueError("invalid normal strength")
        return ("object", *texture, min(value, STRENGTH_MAX)) if value > 0 else None
    if strength.is_linked:
        raise ValueError("unsupported tangent normal strength link")
    value = strength.default_value
    if not math.isfinite(value):
        raise ValueError("invalid normal strength")
    # Cycles clamps strength at zero, and zero strength leaves the shading normal unchanged.
    if value <= 0:
        return None
    return ("tangent", *texture, node.uv_map, min(value, STRENGTH_MAX), flip)


def normal_layer(me, name, active, normal):
    """Bind a material normal map to this mesh's UV layers and strength source, or warn and return None."""
    kind, texture, mode, layer, *rest = normal
    uv = me.uv_layers.get(layer) if layer else active
    if not uv:
        warn("mesh %s: missing normal map UV layer for %s, ignoring normal input" % (me.name, name))
        return None
    if kind == "tangent":
        basis, strength, flip = rest
        tangent_uv = me.uv_layers.get(basis) if basis else active
        if not tangent_uv:
            warn("mesh %s: missing tangent UV layer for %s, ignoring normal input" % (me.name, name))
            return None
        return kind, texture, mode, uv.name, tangent_uv.name, strength, flip
    (strength,) = rest
    if not isinstance(strength, str):
        return kind, texture, mode, uv.name, lambda t: (strength,) * 3
    # Raw values are exported: renderers interpolate first and clamp at zero, as Cycles reads the attribute.
    attr = me.attributes.get(strength)
    if not attr or attr.data_type != "FLOAT" or attr.domain not in {"POINT", "CORNER", "FACE"}:
        # Cycles reads a missing attribute as zero, which leaves the shading normal unchanged.
        warn("mesh %s: missing float attribute %s for %s, ignoring normal input" % (me.name, strength, name))
        return None
    values = [0.0] * len(attr.data)
    attr.data.foreach_get("value", values)
    if attr.domain == "CORNER":
        return kind, texture, mode, uv.name, lambda t: [values[i] for i in t.loops]
    if attr.domain == "POINT":
        return kind, texture, mode, uv.name, lambda t: [values[i] for i in t.vertices]
    return kind, texture, mode, uv.name, lambda t: (values[t.polygon_index],) * 3


def bump_rows(matrix):
    """Return the rows of the inverse world 3x3, mapping world offsets to object offsets, or None."""
    try:
        inverse = matrix.to_3x3().inverted()
    except ValueError:
        return None
    values = [c for row in inverse.row for c in row]
    return values if all(math.isfinite(c) for c in values) else None


def unit(v):
    """Return v normalized for the loader's unit-length check, or None when it has no finite direction."""
    if not all(math.isfinite(c) for c in v):
        return None
    largest = max(abs(c) for c in v)
    if not largest:
        return None
    v = Vector(v) / largest
    return v / v.length


def normal_columns(matrix):
    """Return inverse-transpose columns scaled into loader range, or None if they are not finite."""
    values = [c for col in matrix.col for c in col]
    if not all(math.isfinite(c) for c in values):
        return None
    # Renderers normalize mapped normals, so a positive scale leaves the result unchanged.
    largest = max(abs(c) for c in values)
    if not largest:
        return None
    values = [c / largest for c in values]
    # Each column must stay nonzero once the loader reads it as float32.
    if any(not max(abs(c) for c in values[i:i + 3]) > 1e-30 for i in (0, 3, 6)):
        return None
    return values


def triangle_tangents(me, basis, corners):
    """MikkTSpace frames per loop triangle corner, computed on a triangulated copy.

    Cycles computes tangents over loop triangles with split normals. Rebuilding the evaluated
    triangles over the original vertices keeps positions, per-corner UVs (and so seams) and split
    normals, which MikkTSpace welds by value, and avoids calc_tangents rejecting n-gons."""
    triangles = me.loop_triangles
    count = len(triangles)
    vertices, loops = [0] * (3 * count), [0] * (3 * count)
    triangles.foreach_get("vertices", vertices)
    triangles.foreach_get("loops", loops)
    co = [0.0] * (3 * len(me.vertices))
    me.vertices.foreach_get("co", co)
    uv = [0.0] * (2 * len(me.loops))
    me.uv_layers[basis].data.foreach_get("uv", uv)
    if corners is not None:
        normals = [0.0] * (3 * len(me.loops))
        corners.foreach_get("vector", normals)
        normals = [normals[3 * i:3 * i + 3] for i in loops]
    else:
        normals = [me.loops[i].normal[:] for i in loops]
    tmp = bpy.data.meshes.new("br_export_tangents")
    try:
        tmp.vertices.add(len(me.vertices))
        tmp.vertices.foreach_set("co", co)
        tmp.loops.add(3 * count)
        tmp.loops.foreach_set("vertex_index", vertices)
        tmp.polygons.add(count)
        tmp.polygons.foreach_set("loop_start", range(0, 3 * count, 3))
        tmp.polygons.foreach_set("use_smooth", [True] * count)
        tmp.update(calc_edges=True)
        layer = tmp.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", [c for i in loops for c in uv[2 * i:2 * i + 2]])
        tmp.normals_split_custom_set(normals)
        tmp.calc_tangents(uvmap=layer.name)
        tangents, signs = [0.0] * (9 * count), [0.0] * (3 * count)
        tmp.loops.foreach_get("tangent", tangents)
        tmp.loops.foreach_get("bitangent_sign", signs)
    finally:
        bpy.data.meshes.remove(tmp)
    return [(Vector(tangents[3 * i:3 * i + 3]), signs[i]) for i in range(3 * count)]


def mesh_tangents(me, basis, corners):
    """Return (per_loop, frames): MikkTSpace frames indexed by loop or by loop triangle corner."""
    try:
        me.calc_tangents(uvmap=basis)
        return True, [(loop.tangent.copy(), loop.bitangent_sign) for loop in me.loops]
    except RuntimeError:
        pass  # Blender only computes tangents on tris and quads; n-gons use the triangulated path.
    try:
        return False, triangle_tangents(me, basis, corners)
    except (RuntimeError, ValueError) as e:
        warn("mesh %s: cannot compute tangents for %s: %s" % (me.name, basis, e))
        return None


def normal_suffix(me, t, layer, frames, corners, columns):
    """Return this triangle's normal-map suffix, "" when it is inert, or None when its frame is invalid."""
    kind, texture, mode, uv_layer, extra, *rest = layer
    data = me.uv_layers[uv_layer].data
    uv = [c for i in t.loops for c in data[i].uv]
    if not all(abs(c) <= 1e30 for c in uv):
        return None
    # Cycles perturbs the object-space shading normal: split normals when smooth, else the face normal.
    base = [unit(corners[i].vector if corners else me.loops[i].normal) for i in t.loops] if t.use_smooth else [unit(t.normal)] * 3
    if None in base:
        return None
    if kind == "tangent":
        strength, flip = rest
        if frames.get(extra) is None:
            return ""  # already warned
        per_loop, data = frames[extra]
        frame = [data[i] for i in t.loops] if per_loop else data[3 * t.index:3 * t.index + 3]
        tangents = [unit(v) for v, _ in frame]
        signs = [-1.0 if sign < 0 else 1.0 for _, sign in frame]
        if None in tangents or not all(math.isfinite(sign) for _, sign in frame):
            return None
        return " normal %s %s " % (texture, mode) + f(
            *uv, strength,
            *(c for v, sign in zip(tangents, signs) for c in (*v, -sign if flip else sign)),
            *(c for v in base for c in v), *columns)
    strengths = extra(t)
    if not all(math.isfinite(x) for x in strengths):
        return None
    if not any(x > 0 for x in strengths):
        return ""  # Cycles clamps at zero, so the map has no effect here
    return " object_normal %s %s " % (texture, mode) + f(
        *uv, *(max(min(x, STRENGTH_MAX), -STRENGTH_MAX) for x in strengths), *(c for v in base for c in v), *columns)


def packed_channel(socket):
    """Return (Image Texture Color socket, channel) for socket <- Separate XYZ.X/Y/Z or Separate Color (RGB)."""
    link = active_link(socket)
    node, out = link.from_node, link.from_socket.identifier
    if node.type == "SEPXYZ" and out in {"X", "Y", "Z"}:
        channel = "XYZ".index(out)
    elif (node.type == "SEPARATE_COLOR" and getattr(node, "mode", "RGB") == "RGB" and
          out in {"Red", "Green", "Blue"}):
        channel = ("Red", "Green", "Blue").index(out)
    else:
        raise ValueError("unsupported link")
    source = node.inputs[0]
    image = active_link(source).from_node
    if image.type != "TEX_IMAGE" or not image.image or not image.image.colorspace_settings.is_data:
        raise ValueError("unsupported link (not a Non-Color Image Texture)")
    return source, channel


# Principled inputs outside the exported model: the zero-Metallic dielectric layer opts in only when each is at
# its off value (a constant 0, Alpha a constant 1). Sockets missing from older Blender versions are off.
UNMODELLED_LAYERS = (("Transmission Weight", 0.0), ("Coat Weight", 0.0), ("Sheen Weight", 0.0),
                     ("Subsurface Weight", 0.0), ("Thin Film Thickness", 0.0), ("Anisotropic", 0.0),
                     ("Alpha", 1.0))


def dielectric_layer(shader):
    """Return (state, notes) of a Principled BSDF's dielectric specular layer, state one of "on", "off"
    (Specular IOR Level or IOR constants that zero its reflectance) or "unsupported" (an unmodelled layer in
    UNMODELLED_LAYERS is linked or not off). Notes name IOR, Specular IOR Level and Specular Tint values or
    links that differ from the modelled IOR 1.5, level .5 and white tint."""
    inputs = shader.inputs
    level, ior, tint = inputs["Specular IOR Level"], inputs["IOR"], inputs["Specular Tint"]
    if (not level.is_linked and level.default_value <= 0) or (not ior.is_linked and ior.default_value == 1):
        return "off", []
    for name, off in UNMODELLED_LAYERS:
        socket = inputs.get(name)
        if socket is not None and (socket.is_linked or socket.default_value != off):
            return "unsupported", []
    notes = []
    for socket, want in ((ior, 1.5), (level, 0.5)):
        if socket.is_linked or not math.isclose(socket.default_value, want, abs_tol=1e-6):
            notes.append("%s %s" % (socket.name, "link" if socket.is_linked else "%.6g" % socket.default_value))
    if tint.is_linked or any(not math.isclose(c, 1.0, abs_tol=1e-6) for c in tint.default_value[:3]):
        notes.append("Specular Tint %s" % ("link" if tint.is_linked else "color"))
    if notes:
        notes = ["%s not modelled, using IOR 1.5, Specular IOR Level .5 and white Specular Tint" % ", ".join(notes)]
    return "on", notes


def principled_params(shader, surface, images):
    """Return ((metallic, roughness) or None, (texture, mode, layer) or None, notes) of a Principled BSDF.

    Policy: a Principled surface opts into the principled record when its Metallic and Roughness are both
    linked to the green and red channels (Separate XYZ Y and X, or Separate Color Green and Red) of the same
    Non-Color Image Texture Color, when its constant Metallic is above zero, or when its Metallic is zero and
    its dielectric specular layer is on and supported (see dielectric_layer). Every other Principled material
    keeps the legacy diffuse-like export of its base color. Unsupported Metallic or Roughness links are warned
    about and read as their default values. Cycles clamps both to [0, 1]; so does the export."""
    notes, values, channels = [], [], []
    for name in ("Metallic", "Roughness"):
        socket = shader.inputs[name]
        channel = None
        if socket.is_linked:
            try:
                channel = packed_channel(socket)
            except ValueError as e:
                notes.append("%s: %s, using default value" % (name, e))
        channels.append(channel)
        values.append(socket.default_value)
    if not all(math.isfinite(v) for v in values):
        notes.append("non-finite Metallic or Roughness, using diffuse")
        return None, None, notes
    values = tuple(min(max(v, 0.0), 1.0) + 0.0 for v in values)  # +0.0 turns -0.0 into 0.0
    mr = None
    if all(channels):
        (metal_source, metal), (rough_source, rough) = channels
        same = active_link(metal_source).from_node == active_link(rough_source).from_node
        if same and (metal, rough) == (1, 0):
            try:
                mr = image_link(metal_source, images, "packed Metallic/Roughness")
            except ValueError as e:
                notes.append("%s, using default values" % e)
        else:
            notes.append("Metallic and Roughness must read green and red of one texture, using default values")
    elif any(channels):
        notes.append("Metallic and Roughness must both be linked to one packed texture, using default values")
    try:
        direct = surface is not None and active_link(surface).from_node == shader
    except ValueError:
        direct = False
    layer, layer_notes = dielectric_layer(shader)
    if not mr and not values[0] > 0 and (layer != "on" or not direct):
        return None, None, notes
    if not direct:
        notes.append("Principled BSDF is not the Surface shader, ignoring Metallic and Roughness")
        return None, None, notes
    if mr or values[0] < 1:
        notes += layer_notes
    return values, mr, notes


def map_range_blue(socket, shader):
    """Return (from_min, from_max, to_min, to_max, clamp) when socket <- Map Range (Float, Linear) of the blue
    channel (Separate XYZ Z or Separate Color Blue) of the Image Texture that also feeds shader's Metallic."""
    link = active_link(socket)
    node = link.from_node
    if (node.type != "MAP_RANGE" or link.from_socket.identifier != "Result" or node.data_type != "FLOAT" or
            node.interpolation_type != "LINEAR"):
        raise ValueError("unsupported link (%s)" % node.type)
    inputs = [node.inputs[name] for name in ("From Min", "From Max", "To Min", "To Max")]
    if any(i.is_linked for i in inputs):
        raise ValueError("linked Map Range range")
    source, channel = packed_channel(node.inputs["Value"])
    metal, _ = packed_channel(shader.inputs["Metallic"])
    if channel != 2 or active_link(source).from_node != active_link(metal).from_node:
        raise ValueError("Map Range must read the blue channel of the Metallic/Roughness texture")
    a, b, c, d = (i.default_value for i in inputs)
    ends = [c + (x - a) / (b - a) * (d - c) if abs(b - a) >= 1e-6 else math.nan for x in (0.0, 1.0)]
    if node.clamp:
        ends = [min(max(e, min(c, d)), max(c, d)) for e in ends]
    # Repeat the loader's checks so an unrepresentable map drops the emission instead of the scene.
    if not all(math.isfinite(x) and abs(x) <= EMISSION_MAX for x in (a, b, c, d)) or abs(b - a) < 1e-6:
        raise ValueError("unsupported Map Range range")
    if not all(0 <= e <= EMISSION_MAX for e in ends):
        raise ValueError("Map Range can produce a negative or huge strength")
    return a, b, c, d, int(node.clamp)


def emission_params(shader, surface, mr):
    """Return (emission suffix or "", notes) of an Emission or Principled BSDF connected to the Surface.

    Constant Color and Strength export Color x Strength. A Principled Emission Strength may also be a Map Range of
    the blue channel of its exported Metallic/Roughness texture. Any other link, a negative or non-finite value,
    or a shader that is not the Surface drops the emission with a note; socket defaults are never used."""
    principled = shader.type == "BSDF_PRINCIPLED"
    color = shader.inputs["Emission Color"] if principled else shader.inputs["Color"]
    strength = shader.inputs["Emission Strength" if principled else "Strength"]
    if not emits(shader):
        return "", []  # a zero Strength or black Color emits nothing, whatever the other socket is linked to
    try:
        direct = surface is not None and active_link(surface).from_node == shader
    except ValueError:
        direct = False
    if not direct:
        return "", ["Principled BSDF is not the Surface shader, ignoring emission"]
    if color.is_linked:
        return "", ["Emission Color is linked (%s), ignoring emission" % color.links[0].from_node.type]
    rgb = tuple(color.default_value[:3])
    blue = None
    if strength.is_linked:
        try:
            if not (principled and mr):
                raise ValueError("unsupported link (%s)" % strength.links[0].from_node.type)
            blue = map_range_blue(strength, shader)
        except ValueError as e:
            return "", ["Emission Strength: %s, ignoring emission" % e]
        value = 1.0
    else:
        value = strength.default_value
    if not all(math.isfinite(x) and x >= 0 for x in (*rgb, value)):
        return "", ["negative or non-finite emission, ignoring emission"]
    rgb = tuple(x * value + 0.0 for x in rgb)
    if max(rgb) > EMISSION_MAX:
        return "", ["emission above %g, ignoring emission" % EMISSION_MAX]
    if not any(rgb):
        return "", []
    return " emission " + f(*rgb) + (" blue " + f(*blue) if blue else ""), []


def emits(node):
    """True when an Emission or Principled BSDF node can emit: a linked or nonzero Strength and Color."""
    if node.type not in {"EMISSION", "BSDF_PRINCIPLED"}:
        return False
    principled = node.type == "BSDF_PRINCIPLED"
    color = node.inputs["Emission Color" if principled else "Color"]
    strength = node.inputs["Emission Strength" if principled else "Strength"]
    return ((strength.is_linked or strength.default_value != 0) and
            (color.is_linked or any(color.default_value[:3])))


def unexported_emission(surface, material_name):
    """Names of emitting nodes upstream of the Surface that are not the Surface shader itself, for example inside
    Mix or Add shaders or node groups, which the export cannot represent. Nodes inside a group are reached through
    its active Group Output and named "node group/node"; unconnected nodes are never reported."""
    found, seen, stack = [], set(), [(surface, "")]
    while stack:
        socket, prefix = stack.pop()
        for link in socket.links:
            n = link.from_node
            if not link.is_valid or link.is_muted or n.mute or n.as_pointer() in seen:
                continue
            seen.add(n.as_pointer())
            stack.extend((i, prefix) for i in n.inputs if i.is_linked)
            if n.type == "GROUP" and n.node_tree:
                inner = prefix + n.node_tree.name + "/"
                stack.extend((i, inner) for o in n.node_tree.nodes
                             if o.type == "GROUP_OUTPUT" and o.is_active_output for i in o.inputs if i.is_linked)
            if link.to_socket != surface and n.type == "BSDF_RAY_PORTAL":
                warn("material %s: unsupported nested Ray Portal %s, ignoring portal" % (material_name, prefix + n.name))
            if link.to_socket != surface and emits(n):
                found.append(prefix + n.name)
    return sorted(found)


def volume_only(mat):
    """True when Cycles renders mat as a volume with no surface: an active Volume link and no Surface link.

    Such faces are only a volume boundary (Cycles treats the missing surface as transparent), so they must not
    export as opaque diffuse; materials without nodes or with a Surface keep the existing fallbacks."""
    if not (mat and mat.use_nodes and mat.node_tree):
        return False
    output = mat.node_tree.get_output_node("CYCLES")
    if not output or output.inputs["Surface"].is_linked:
        return False
    volume = output.inputs["Volume"]
    try:
        return volume.is_linked and bool(active_link(volume))
    except ValueError:
        return False


def cycles_volume(mat):
    """The active Cycles output's Volume link, or None when the Volume is unlinked or inactive."""
    if not (mat and mat.use_nodes and mat.node_tree):
        return None
    output = mat.node_tree.get_output_node("CYCLES")
    if not output or not output.inputs["Volume"].is_linked:
        return None
    try:
        return active_link(output.inputs["Volume"])
    except ValueError:
        return None


def constant_input(node, name):
    s = node.inputs[name]
    if s.is_linked:
        raise ValueError("%s %s is linked" % (node.name, name))
    v = s.default_value
    v = tuple(v[:3]) if hasattr(v, "__len__") else (float(v),)
    if not all(math.isfinite(x) for x in v):
        raise ValueError("%s %s is not finite" % (node.name, name))
    return v


def medium_params(mat):
    """Coefficients of a constant homogeneous volume: (sigma_s, sigma_a, g, alpha), or raise ValueError(reason).

    Follows Cycles svm_node_closure_volume: Volume Scatter adds Color x max(Density, 0) to scattering, Volume
    Absorption adds (1 - Color) x max(Density, 0) to absorption, and an Add Shader sums its inputs (an unlinked
    input adds nothing). Scattering closures must share one phase function: Henyey-Greenstein is Draine with
    alpha 0, and g is clamped as in Cycles."""
    sigma_s, sigma_a, phases = [0.0] * 3, [0.0] * 3, set()
    stack = [cycles_volume(mat)]
    while stack:
        link = stack.pop()
        n = link.from_node
        while n.type == "REROUTE":
            link = active_link(n.inputs[0])
            n = link.from_node
        if n.type == "ADD_SHADER":
            stack.extend(active_link(i) for i in n.inputs if i.is_linked)
        elif n.bl_idname in {"ShaderNodeVolumeScatter", "ShaderNodeVolumeAbsorption"}:
            color = constant_input(n, "Color")
            density = max(constant_input(n, "Density")[0], 0.0)
            if n.bl_idname == "ShaderNodeVolumeAbsorption":
                if not all(0 <= c <= 1 for c in color):
                    raise ValueError("%s Color is outside [0, 1]" % n.name)
                sigma_a = [a + (1 - c) * density for a, c in zip(sigma_a, color)]
                continue
            if n.phase not in {"HENYEY_GREENSTEIN", "DRAINE"}:
                raise ValueError("%s phase %s is not supported" % (n.name, n.phase.lower()))
            if any(c < 0 for c in color):
                raise ValueError("%s Color is negative" % n.name)
            g = constant_input(n, "Anisotropy")[0]
            g = math.copysign(min(abs(g), PHASE_G_MAX), g)
            alpha = constant_input(n, "Alpha")[0] if n.phase == "DRAINE" else 0.0
            if not 0 <= alpha <= ALPHA_MAX:
                raise ValueError("%s Alpha is outside [0, %g]" % (n.name, ALPHA_MAX))
            if density > 0 and any(color):
                phases.add((g, alpha))
                sigma_s = [s + c * density for s, c in zip(sigma_s, color)]
        else:
            raise ValueError("%s (%s) is not a Volume Scatter, Volume Absorption or Add Shader"
                             % (n.name, n.bl_idname))
    if len(phases) > 1:
        raise ValueError("scattering closures use different phase functions")
    g, alpha = phases.pop() if phases else (0.0, 0.0)
    if not all(math.isfinite(x) and x <= STRENGTH_MAX for x in sigma_s + sigma_a):
        raise ValueError("coefficients exceed %g" % STRENGTH_MAX)
    return sigma_s, sigma_a, g, alpha


def medium_box(corners):
    """World-space (lo, hi) when the triangles, each a tuple of three world points, exactly bound an axis-aligned
    box with outward winding, or raise ValueError(reason).

    Every triangle must lie in one box face plane, wind outward and pair each edge with one reversed edge of
    another triangle, and each face's triangles must cover that face once."""
    if not corners:
        raise ValueError("no triangles")
    lo = [min(p[k] for t in corners for p in t) for k in range(3)]
    hi = [max(p[k] for t in corners for p in t) for k in range(3)]
    ext = [b - a for a, b in zip(lo, hi)]
    if not all(math.isfinite(e) and e > 0 for e in ext) or max(map(abs, lo + hi)) > COORD_MAX:
        raise ValueError("bounds are degenerate")
    tol = BOX_TOL * max(ext)
    covered = Counter()
    edges = Counter()
    for t in corners:
        face = None
        for k in range(3):
            for side, plane in ((0, lo[k]), (1, hi[k])):
                if all(abs(p[k] - plane) <= tol for p in t):
                    face = (k, side)
        if face is None:
            raise ValueError("a triangle is not on a box face, so the mesh is not an axis-aligned box")
        k, side = face
        i, j = (k + 1) % 3, (k + 2) % 3
        (a, b, c) = t
        # Signed area of the projection onto the face plane, positive when the winding faces +axis k.
        area = 0.5 * ((b[i] - a[i]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[i] - a[i]))
        if (area > 0) != (side == 1):
            raise ValueError("a triangle faces into the box (flipped normals)")
        covered[face] += abs(area)
        keys = [tuple(round((p[m] - lo[m]) / tol) for m in range(3)) for p in t]
        for e in range(3):
            edges[(keys[e], keys[(e + 1) % 3])] += 1
    if any(a >= b for a, b in zip(*[[float(x) for x in f(*v).split()] for v in (lo, hi)])):
        raise ValueError("bounds are degenerate")
    for (k, side), area in covered.items():
        want = ext[(k + 1) % 3] * ext[(k + 2) % 3]
        if abs(area - want) > BOX_AREA_TOL * want:
            raise ValueError("box faces are not covered exactly once")
    if len(covered) != 6:
        raise ValueError("box faces are missing")
    if any(n != 1 or edges.get((b, a)) != 1 for (a, b), n in edges.items()):
        raise ValueError("the mesh is not closed")
    return lo, hi


def constant_operand(node, linked):
    """Return (link of the one linked operand, constant value of the other) of a two-operand Math or Vector Math
    node whose operands commute; raise ValueError unless exactly one operand matches linked(link)."""
    a, b = node.inputs[0], node.inputs[1]
    for x, y in ((a, b), (b, a)):
        if x.is_linked and not y.is_linked and linked(active_link(x)):
            v = y.default_value
            return active_link(x), (tuple(v[:3]) if hasattr(v, "__len__") else float(v))
    raise ValueError("unsupported %s operands" % node.name)


def math_node(link, operation):
    node = link.from_node
    return (node.type == "MATH" and node.operation == operation and not node.use_clamp and
            link.from_socket.identifier == "Value")


def portal_params(shader):
    """Return (tint, offset) of a Ray Portal BSDF that keeps the ray direction and moves the ray to the hit
    position plus a constant offset: Position <- Vector Math Add(Geometry Position, constant), in either operand
    order (an explicit zero constant keeps the hit position), and Direction unlinked.
    Raise ValueError(reason) for any other portal graph."""
    color = shader.inputs["Color"]
    if color.is_linked:
        raise ValueError("Color (tint) is linked")
    tint = tuple(color.default_value[:3])
    if not all(math.isfinite(c) and 0 <= c <= 1 for c in tint):
        raise ValueError("tint %s is outside [0, 1]" % f(*tint))
    if shader.inputs["Direction"].is_linked:
        raise ValueError("Direction is linked; only the unchanged ray direction is supported")
    position = shader.inputs["Position"]
    if not position.is_linked:
        raise ValueError("Position is unlinked, so the portal does not translate the ray")
    link = active_link(position)
    add = link.from_node
    if add.type != "VECT_MATH" or add.operation != "ADD" or link.from_socket.identifier != "Vector":
        raise ValueError("Position must be Vector Math Add of Geometry Position and a constant")
    _, offset = constant_operand(add, lambda l: l.from_node.type == "NEW_GEOMETRY" and
                                 l.from_socket.identifier == "Position")
    if not all(math.isfinite(c) and abs(c) <= SPECIAL_MAX for c in offset):
        raise ValueError("offset %s is not finite or exceeds %g" % (f(*offset), SPECIAL_MAX))
    return tint, tuple(c + 0.0 for c in offset)


def image_emission_params(shader, images):
    """Return ((scale, bias, floor), (texture, mode, layer)) of an Emission shader whose Color is Vector Math
    Multiply of one UV Image Texture Color with itself and whose Strength is a constant or
    Maximum(Add(Multiply(Light Path Diffuse Depth, scale), bias), floor), operands in either order.
    Raise ValueError(reason) for any other emission graph."""
    color = active_link(shader.inputs["Color"])
    square = color.from_node
    if square.type != "VECT_MATH" or square.operation != "MULTIPLY" or color.from_socket.identifier != "Vector":
        raise ValueError("Color must be Vector Math Multiply of an Image Texture Color with itself")
    a, b = square.inputs[0], square.inputs[1]
    if not (a.is_linked and b.is_linked) or active_link(a).from_node != active_link(b).from_node or \
            active_link(a).from_socket != active_link(b).from_socket:
        raise ValueError("Color must be Vector Math Multiply of an Image Texture Color with itself")
    texture, mode, layer = image_link(a, images, "emission image")
    strength = shader.inputs["Strength"]
    if not strength.is_linked:
        scale, bias, floor = 0.0, strength.default_value, 0.0
    else:
        maximum = active_link(strength)
        if not math_node(maximum, "MAXIMUM"):
            raise ValueError("Strength must be constant or Maximum(Add(Multiply(Diffuse Depth, scale), bias), floor)")
        add, floor = constant_operand(maximum.from_node, lambda l: math_node(l, "ADD"))
        mul, bias = constant_operand(add.from_node, lambda l: math_node(l, "MULTIPLY"))
        _, scale = constant_operand(mul.from_node, lambda l: l.from_node.type == "LIGHT_PATH" and
                                    l.from_socket.identifier == "Diffuse Depth")
    if not all(math.isfinite(x) for x in (scale, bias, floor)) or abs(scale) > SPECIAL_MAX or \
            not 0 <= bias <= SPECIAL_MAX or not 0 <= floor <= SPECIAL_MAX:
        raise ValueError("strength scale %g, bias %g, floor %g outside the supported range" % (scale, bias, floor))
    return (scale + 0.0, bias + 0.0, floor + 0.0), (texture, mode, layer)


def glass_constant(node, name):
    """The constant value of an input that affects glass shading, or raise ValueError when it is linked."""
    socket = node.inputs[name]
    if socket.is_linked:
        raise ValueError("%s is linked" % name)
    v = socket.default_value
    v = tuple(v[:3]) if hasattr(v, "__len__") else float(v)
    if not all(math.isfinite(x) for x in (v if isinstance(v, tuple) else (v,))):
        raise ValueError("%s is not finite" % name)
    return v


def glass_params(shader):
    """Return (color, ior, principled, notes) of a supported smooth glass Surface shader, None when a Principled
    BSDF does not transmit (Transmission Weight 0, which keeps the existing Principled export), or raise
    ValueError(reason).

    Glass BSDF: constant Color, IOR, Roughness, Anisotropy and Thin Film Thickness, unlinked Normal. Principled
    BSDF: constant Transmission Weight 1, Metallic 0, Specular IOR Level 0.5, white Specular Tint, Alpha 1, no Coat,
    Sheen, emission or Thin Wall, constant Base Color, IOR, Roughness and Anisotropic, unlinked Normal. Inputs that
    have no effect at these values (subsurface, coat and sheen details, Weight) are not checked. notes lists
    approximations: roughness up to GLASS_ROUGHNESS_MAX, thin film and dispersion."""
    principled = shader.type == "BSDF_PRINCIPLED"
    notes = []
    if principled:
        transmission = shader.inputs["Transmission Weight"]
        if not transmission.is_linked and transmission.default_value == 0:
            return None
        if glass_constant(shader, "Transmission Weight") != 1:
            raise ValueError("Transmission Weight is not 1")
        for name, want in (("Metallic", 0.0), ("Specular IOR Level", 0.5), ("Alpha", 1.0), ("Coat Weight", 0.0),
                           ("Sheen Weight", 0.0)):
            if glass_constant(shader, name) != want:
                raise ValueError("%s is not %g" % (name, want))
        if glass_constant(shader, "Specular Tint") != (1.0, 1.0, 1.0):
            raise ValueError("Specular Tint is not white")
        if getattr(shader.inputs.get("Thin Wall"), "default_value", False) or \
                getattr(shader.inputs.get("Thin Wall"), "is_linked", False):
            raise ValueError("Thin Wall is enabled")
        if emits(shader):
            raise ValueError("glass emits")
        if "Transmission Dispersion Scale" in shader.inputs and \
                glass_constant(shader, "Transmission Dispersion Scale") > 0:
            notes.append("dispersion is ignored")
        color = glass_constant(shader, "Base Color")
        anisotropy = "Anisotropic"
    else:
        color = glass_constant(shader, "Color")
        anisotropy = "Anisotropy"
    if shader.inputs["Normal"].is_linked:
        raise ValueError("Normal is linked (normal maps and bump are not supported on glass)")
    if not all(0 <= c <= 1 for c in color):
        raise ValueError("color %s is outside [0, 1]" % f(*color))
    ior = glass_constant(shader, "IOR")
    if not GLASS_IOR[0] <= ior <= GLASS_IOR[1]:
        raise ValueError("IOR %g is outside [%g, %g]" % (ior, *GLASS_IOR))
    # Cycles clamps negative roughness to zero.
    roughness = max(glass_constant(shader, "Roughness"), 0.0)
    if roughness > GLASS_ROUGHNESS_MAX:
        raise ValueError("Roughness %g is above %g; only smooth glass is supported" % (roughness, GLASS_ROUGHNESS_MAX))
    if anisotropy in shader.inputs:
        glass_constant(shader, anisotropy)
    if roughness > 0:
        notes.append("Roughness %g is approximated as smooth" % roughness)
    if "Thin Film Thickness" in shader.inputs and glass_constant(shader, "Thin Film Thickness") > 0:
        notes.append("thin film is ignored")
    return tuple(c + 0.0 for c in color), ior, principled, notes


def special_params(mat, images):
    """Return ("portal", tint, offset), ("image_emission", (scale, bias, floor), (texture, mode, layer)),
    ("glass", color, ior, principled), None or False.

    None and False mean the material keeps its legacy export; False means an unsupported Ray Portal graph or
    Emission Color link was warned about with the reason."""
    if not (mat and mat.use_nodes and mat.node_tree):
        return None
    output = mat.node_tree.get_output_node("CYCLES")
    surface = output.inputs["Surface"] if output else None
    if not surface or not surface.is_linked:
        return None
    try:
        shader = active_link(surface).from_node
    except ValueError:
        return None
    try:
        if shader.type == "BSDF_RAY_PORTAL":
            return ("portal", *portal_params(shader))
        if (shader.type == "EMISSION" and shader.inputs["Color"].is_linked and emits(shader)
                and shader.inputs["Color"].links[0].from_node.type == "VECT_MATH"):
            return ("image_emission", *image_emission_params(shader, images))
        if shader.type in {"BSDF_GLASS", "BSDF_PRINCIPLED"}:
            glass = glass_params(shader)
            if glass is None:
                return None
            color, ior, principled, notes = glass
            for note in notes:
                warn("material %s: glass %s" % (mat.name, note))
            return "glass", color, ior, principled
    except ValueError as e:
        kind = {"BSDF_RAY_PORTAL": "Ray Portal", "EMISSION": "emission"}.get(shader.type, "glass")
        warn("material %s: unsupported %s graph (%s), using the legacy export%s"
             % (mat.name, kind, e, " without emission" if kind == "emission" else ""))
        return False
    return None


def material(mat, images):
    """Return (color, base mapping, normal map, bump); see material_params for Metallic and Roughness."""
    return material_params(mat, images)[:4]


def material_params(mat, images, special_warned=False):
    """Return (color, base mapping, normal map, bump, principled, emission) where principled is None for the legacy
    diffuse export or ((metallic, roughness), (texture, mode, layer) or None, multiscatter); see
    principled_params. multiscatter is True only for an authored Multiscatter GGX distribution. Emission is the
    material record's emission suffix or ""; see emission_params. special_warned skips the linked Emission Color
    note that special_params already reported."""
    if mat and mat.use_nodes and mat.node_tree:
        nodes = mat.node_tree.nodes
        output = mat.node_tree.get_output_node("CYCLES")
        surface = output.inputs["Surface"] if output else None
        shader = None
        if surface and surface.is_linked:
            shader = surface.links[0].from_node
            if shader.type in {"BSDF_PRINCIPLED", "BSDF_DIFFUSE"}:
                nodes = [shader]
            elif shader.type == "EMISSION" and not shader.mute:
                # A pure Emission surface reflects nothing.
                emission, notes = emission_params(shader, surface, None)
                for note in notes:
                    if special_warned and note.startswith("Emission Color is linked"):
                        continue
                    warn("material %s: %s" % (mat.name, note))
                return (0.0, 0.0, 0.0), None, None, None, None, emission
        dropped = unexported_emission(surface, mat.name) if shader else []
        if dropped:
            warn("material %s: emission from %s is not exported (only an Emission or Principled BSDF connected to "
                 "the Surface emits)" % (mat.name, ", ".join(dropped)))
        for n in nodes:
            if n.type in {"BSDF_PRINCIPLED", "BSDF_DIFFUSE"}:
                s = n.inputs["Base Color" if n.type == "BSDF_PRINCIPLED" else "Color"]
                mapping = None
                if s.is_linked:
                    try:
                        if s.links[0].from_node.type == "MIX_RGB":
                            if not surface or active_link(surface).from_node != n:
                                raise ValueError("unsupported Mix surface")
                        mapping = base_link(s, images)
                    except ValueError as e:
                        warn("material %s: %s, using default value" % (mat.name, e))
                normal = bump = None
                if n.inputs["Normal"].is_linked:
                    try:
                        normal, bump, notes = normal_link(n, surface, images)
                        for note in notes:
                            warn("material %s: %s" % (mat.name, note))
                    except ValueError as e:
                        warn("material %s: %s, ignoring normal input" % (mat.name, e))
                principled = None
                emission = ""
                if n.type == "BSDF_PRINCIPLED":
                    values, mr, notes = principled_params(n, surface, images)
                    for note in notes:
                        warn("material %s: %s" % (mat.name, note))
                    principled = (values, mr, n.distribution == "MULTI_GGX") if values else None
                    if n == shader:
                        emission, notes = emission_params(n, surface, mr if values else None)
                        for note in notes:
                            warn("material %s: %s" % (mat.name, note))
                return tuple(s.default_value[:3]), mapping, normal, bump, principled, emission
    return (tuple(mat.diffuse_color[:3]) if mat else (0.8, 0.8, 0.8)), None, None, None, None, ""


def warn(m):
    print("export_blender: warning: " + m, file=sys.stderr)


def world_rgb(scene):
    w = scene.world
    if not w:
        return (0.0, 0.0, 0.0)
    if w.use_nodes and w.node_tree:
        output = w.node_tree.get_output_node("CYCLES")
        if output and output.inputs["Volume"].is_linked:
            warn("world volume is not exported")
        for n in w.node_tree.nodes:
            if n.type == "BACKGROUND":
                if n.inputs["Color"].is_linked:
                    warn("world color is linked, using default value")
                s = n.inputs["Strength"].default_value
                return tuple(c * s for c in n.inputs["Color"].default_value[:3])
    return tuple(w.color[:3])


def camera_line(scene):
    ob = scene.camera
    if ob is None:
        raise SystemExit("export_blender: scene has no active camera")
    cam = ob.data
    if cam.type != "PERSP":
        raise SystemExit("export_blender: only perspective cameras are supported")
    if cam.shift_x or cam.shift_y:
        warn("camera shift ignored")
    frame = cam.view_frame(scene=scene)
    tv = abs((frame[0].y - frame[1].y) / (2 * frame[0].z))
    m = ob.matrix_world
    eye = m.translation
    fwd = (m.to_3x3() @ Vector((0, 0, -1))).normalized()
    up = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
    return "camera " + f(*eye, *(eye + fwd), *up, math.degrees(2 * math.atan(tv)))


def collect(dg):
    """Collect materials, triangles and the trailing records (point, spot, ellipse and area lights, and media)
    from an evaluated depsgraph."""
    mats, tris, lights = {}, [], []
    # Alternate light records with finite radii and visibility for glass rays.
    glass_lights = {}
    objects = 0
    material_ids, images, mappings, normals, bumps, packed = {}, {}, {}, {}, {}, {}
    # Ray Portal and image emission materials by Blender material, and their legacy fallback record names.
    specials, fallbacks = {}, {}
    invalid_uv = set()
    # A render depsgraph already applies render visibility, including instances of sources that are
    # hidden in renders. Only the viewport fallback needs the explicit flag test.
    trust_depsgraph = dg.mode == "RENDER"
    # What --sample-clamp needs to know about the Blender data behind the records; see sample_clamp_issues.
    CLAMP_FACTS.clear()
    CLAMP_FACTS.update(lights=[], surfaces={}, omitted=False)
    # Blender 5 lists a curve-family object twice: the object itself and a Mesh instance of its evaluated
    # geometry (same name). Both convert to the same triangles, so skip the companion Mesh entries. Older
    # versions list only the object, so nothing is skipped there. Instances are only valid while iterating,
    # hence a separate counting pass over names (object names are unique, so a same-named Mesh entry
    # can only be that object's own evaluated geometry).
    curve_like = {"CURVE", "SURF", "META", "FONT"}
    curve_names = {i.object.name for i in dg.object_instances if i.object.type in curve_like}
    for inst in dg.object_instances:
        ob = inst.object
        if not inst.show_self or (ob.hide_render and not trust_depsgraph):
            continue
        if ob.type == "MESH" and inst.is_instance and ob.name in curve_names:
            continue
        mw = inst.matrix_world
        if ob.type == "LIGHT":
            CLAMP_FACTS["lights"].append(light_clamp_issue(ob))
            # Cycles leaves a light out of volume scattering when its object is hidden from volume scatter rays.
            novolume = "" if getattr(ob, "visible_volume_scatter", True) else " novolume"
            # Glass paths ignore a light for the reflection or transmission event before it when hidden there.
            visibility = ("" if getattr(ob, "visible_glossy", True) else " noglossy") + \
                ("" if getattr(ob, "visible_transmission", True) else " notransmission")
            if ob.data.type == "POINT":
                c = ob.data.color
                radius = ob.data.shadow_soft_size
                if not math.isfinite(radius) or radius < 0:
                    warn("point light %s has an invalid radius, exported with zero radius" % ob.name)
                    radius = 0.0
                elif radius > RADIUS_MAX:
                    warn("point light %s radius clamped to %g" % (ob.name, RADIUS_MAX))
                    radius = RADIUS_MAX
                e = ob.data.energy * 2 ** getattr(ob.data, "exposure", 0) * POINT_W_TO_SR
                lights.append("point " + f(*mw.translation, c[0] * e, c[1] * e, c[2] * e) + novolume)
                # Keep the legacy intensity for scenes without glass. With glass, a visible disk
                # and its direct lighting share the intensity implied by the Normalize setting.
                if not getattr(ob.data, "normalize", True):
                    e *= 4 * math.pi * radius * radius if radius > 0 else 4.0
                disk = " radius " + f(radius) if radius > 0 else ""
                glass_lights[len(lights) - 1] = ("point " + f(*mw.translation, *(v * e for v in c))
                                                + disk + visibility + novolume)
            elif ob.data.type == "SPOT":
                # Cycles masks a point light by a smoothstep cone in the light's unscaled local frame,
                # so pass the scaled object axes. Spot Size and Blend do not change the intensity.
                light = ob.data
                axes = mw.to_3x3()
                if not spot_axes_valid((axes.col[0], axes.col[1], -axes.col[2])):
                    warn("degenerate spot light %s ignored" % ob.name)
                    continue
                # A nonzero Radius softens shadows and changes Cycles' irradiance near the light.
                if light.shadow_soft_size > 0:
                    warn("spot light %s approximated with zero radius" % ob.name)
                e = light.energy * 2 ** getattr(light, "exposure", 0) * POINT_W_TO_SR
                lights.append("spot " + f(*mw.translation, *axes.col[0], *axes.col[1], *-axes.col[2],
                                          # The float32 maximum of pi converts to just over 180 degrees.
                                          min(math.degrees(light.spot_size), 180), light.spot_blend,
                                          *(c * e for c in light.color)) + novolume)
            elif ob.data.type == "AREA" and ob.data.shape in {"SQUARE", "RECTANGLE", "DISK", "ELLIPSE"}:
                light = ob.data
                axes = mw.to_3x3()
                u = axes.col[0] * light.size
                v = axes.col[1] * (light.size_y if light.shape in {"RECTANGLE", "ELLIPSE"} else light.size)
                if not u.cross(v).length or not axes.col[2].length:
                    warn("degenerate area light %s ignored" % ob.name)
                    continue
                # Preserve local -Z even for reflected instances.
                if axes.determinant() < 0:
                    u = -u
                ellipse = light.shape in {"DISK", "ELLIPSE"}
                power = light.energy * 2 ** getattr(light, "exposure", 0)
                if not getattr(light, "normalize", True):
                    power *= u.length * v.length
                    if ellipse:
                        power *= math.pi / 4
                if light.spread < math.pi - 1e-6:
                    warn("area light %s approximated with 180 degree spread" % ob.name)
                record = "ellipse " if ellipse else "area "
                record += f(*mw.translation, *u, *v, *(c * power for c in light.color))
                glass_lights[len(lights)] = record + visibility + novolume
                lights.append(record + novolume)
            else:
                warn("light %s (%s) ignored" % (ob.name, ob.data.type))
            continue
        if ob.type not in {"MESH", "CURVE", "SURF", "META", "FONT"}:
            continue
        me = ob.to_mesh()
        if me is None:
            continue
        me.calc_loop_triangles()
        names = []
        layers, normal_layers, frames, mr_layers = {}, {}, {}, {}
        # Record name -> None for a portal or (texture, mode, uv layer) for image emission on this mesh, and record
        # name -> fallback record name for faces that cannot use the special record.
        special_layers, special_fallback = {}, {}
        active = next((uv for uv in me.uv_layers if uv.active_render), me.uv_layers.active)
        for slot in ob.material_slots or []:
            mt = slot.material
            if volume_only(mt):
                names.append(None)  # faces with this slot are omitted below
                continue
            if mt:
                if mt not in material_ids:
                    material_ids[mt] = "m%d_%s" % (len(material_ids), safe(mt.name))
                n = material_ids[mt]
                if mt not in specials:
                    specials[mt] = special_params(mt, images)
                spec = specials[mt]
            else:
                n, spec = "default", None
            if spec:
                n = special_slot(ob, me, mt, n, spec, active, images, mats, special_layers, special_fallback,
                                 fallbacks)
                CLAMP_FACTS["surfaces"][n] = (
                    "material %s has image emission" % mt.name if spec[0] not in {"glass", "portal"}
                    else "material %s has a Volume" % mt.name if cycles_volume(mt) else None)
                names.append(n)
                continue
            if n not in CLAMP_FACTS["surfaces"]:
                CLAMP_FACTS["surfaces"][n] = surface_clamp_issue(mt)
            if n not in mats:
                if cycles_volume(mt):
                    warn("material %s: its Volume is not exported because the material has a Surface" % mt.name)
                color, mappings[n], normals[n], bumps[n], principled, emission = material_params(
                    mt, images, special_warned=mt is not None and specials.get(mt) is False)
                # Each entry is the rest of the mat record: color, then any principled and emission suffixes.
                mats[n] = f(*color)
                if principled:
                    mats[n] += " principled " + f(*principled[0]) + (" multiscatter" if principled[2] else "")
                    packed[n] = principled[1]
                mats[n] += emission
            if mappings.get(n):
                texture, mode, layer, overlay, screen = mappings[n]
                uv = me.uv_layers.get(layer) if layer else active
                if uv:
                    layers[n] = (texture, mode, uv.name, overlay, screen)
                else:
                    warn("mesh %s: missing UV layer for %s, using default value" % (me.name, n))
            if packed.get(n):
                texture, mode, layer = packed[n]
                uv = me.uv_layers.get(layer) if layer else active
                if uv:
                    mr_layers[n] = (texture, mode, uv.name)
                else:
                    warn("mesh %s: missing Metallic/Roughness UV layer for %s, using default values%s"
                         % (me.name, n, BLUE_LOST if " blue " in mats[n] else ""))
            if normals.get(n):
                normal_layers[n] = normal_layer(me, n, active, normals[n])
            names.append(n)
        if not names:
            mats.setdefault("default", f(0.8, 0.8, 0.8))
            names = ["default"]
        co = [mw @ v.co for v in me.vertices]
        if hasattr(me, "calc_normals_split"):
            me.calc_normals_split()
        normal_layers = {k: v for k, v in normal_layers.items() if v}
        corners = getattr(me, "corner_normals", None)
        # calc_tangents replaces loop data, so copy each requested MikkTSpace frame.
        for basis in {m[4] for m in normal_layers.values() if m[0] == "tangent"}:
            frames[basis] = mesh_tangents(me, basis, corners)
        try:
            normal_matrix = mw.to_3x3().inverted().transposed()
        except ValueError:
            normal_matrix = None  # singular instance, retain geometric shading
        columns = normal_columns(normal_matrix) if normal_layers and normal_matrix is not None else None
        if normal_layers and normal_matrix is not None and columns is None:
            warn("object %s: invalid normal transform, ignoring normal inputs" % ob.name)
        rows = bump_rows(mw) if any(bumps.get(n) for n in names) else None
        if any(bumps.get(n) for n in names) and rows is None:
            warn("object %s: invalid bump transform, ignoring bump" % ob.name)
        invalid_noise, invalid_frames, invalid_bumps, invalid_mr = set(), set(), set(), set()
        omitted = Counter()
        reasons = medium_records(ob, me, names, co, lights)
        glass_mesh(ob, me, mw, names, special_layers)
        mirrored = mw.to_3x3().determinant() < 0
        # Screen local rays see only this object (Cycles only_local), so tag its triangles.
        tagged = any(layers[n][4] for n in names if n in layers)
        if tagged:
            tris.append("object %d" % objects)
            objects += 1
        for t in me.loop_triangles:
            slot = min(t.material_index, len(names) - 1)
            n = names[slot]
            if n is None:
                omitted[ob.material_slots[slot].material.name] += 1
                CLAMP_FACTS["omitted"] = True
                continue
            if n in special_layers:
                tris.append(special_tri(me, t, n, special_layers[n], special_fallback, co, corners,
                                         normal_matrix, invalid_uv, mirrored))
                continue
            line = "tri %s %s" % (n, f(*[c for i in t.vertices for c in co[i]]))
            if t.use_smooth and normal_matrix is not None:
                # Loop indices preserve sharp edges and custom normals at shared vertices.
                local = [corners[i].vector if corners else me.loops[i].normal for i in t.loops]
                ns = [(normal_matrix @ v).normalized() for v in local]
                if all(v.length_squared > 0 for v in ns):
                    line += " n " + f(*(c for v in ns for c in v))
            if n in layers:
                texture, mode, layer, overlay, screen = layers[n]
                data = me.uv_layers[layer].data
                suffix = " uv %s %s " % (texture, mode) + f(*(c for i in t.loops for c in data[i].uv))
                if overlay:
                    scale, factor, detail, rough = overlay
                    # Preserve object coordinates across transforms and instances.
                    pos = [scale*c for i in t.vertices for c in me.vertices[i].co]
                    if all(abs(c) <= 1e30 for c in pos):
                        suffix += " " + f(factor, detail, rough, *pos)
                    else:
                        if n not in invalid_noise:
                            warn("mesh %s: invalid noise position for %s, using default value" % (me.name, n))
                            invalid_noise.add(n)
                        suffix = ""
                if suffix and screen:
                    suffix += " screen " + f(*screen)
                line += suffix
            if n in mr_layers:
                texture, mode, layer = mr_layers[n]
                data = me.uv_layers[layer].data
                uv = [c for i in t.loops for c in data[i].uv]
                if all(abs(c) <= COORD_MAX for c in uv):
                    line += " mr %s %s " % (texture, mode) + f(*uv)
                elif n not in invalid_mr:
                    warn("mesh %s: invalid Metallic/Roughness UVs for %s, using default values on affected faces%s"
                         % (me.name, n, BLUE_LOST if " blue " in mats[n] else ""))
                    invalid_mr.add(n)
            if n in normal_layers and columns is not None:
                suffix = normal_suffix(me, t, normal_layers[n], frames, corners, columns)
                if suffix is None and n not in invalid_frames:
                    # The loader would reject the whole scene, so this triangle keeps its unmapped shading normal.
                    warn("mesh %s: invalid normal frame for %s, ignoring normal input on affected faces" % (me.name, n))
                    invalid_frames.add(n)
                line += suffix or ""
            if bumps.get(n) and rows is not None:
                strength, distance, width, scale, detail, rough = bumps[n]
                pos = [scale * c for i in t.vertices for c in me.vertices[i].co] + [scale * c for c in rows]
                if all(abs(c) <= COORD_MAX for c in pos):
                    line += " bump " + f(strength, distance, width, detail, rough, *pos)
                elif n not in invalid_bumps:
                    warn("mesh %s: invalid bump coordinates for %s, ignoring bump on affected faces" % (me.name, n))
                    invalid_bumps.add(n)
            tris.append(line)
        for name, count in omitted.items():
            if reasons[name]:
                warn("object %s: material %s is volume-only (Volume linked, Surface unlinked), omitting %d triangles; "
                     "its volume is not exported (%s), so these faces render transparent"
                     % (ob.name, name, count, reasons[name]))
        if tagged:
            tris.append("object -1")
        ob.to_mesh_clear()
    if glass_lights and has_glass(mats, tris):
        for i, record in glass_lights.items():
            lights[i] = record
    return mats, tris, lights, list(images.values())


CLAMP_FACTS = {"lights": [], "surfaces": {}, "omitted": False}

# Ray visibility a light must keep so that every path sees it as Cycles' light selection does.
LIGHT_VISIBILITY = ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter",
                    "visible_shadow")


def default_light_nodes(tree):
    """True when a light's node tree cannot change its emission: no tree, no Light Output, or a Light Output fed
    by an Emission node with unlinked white Color and Strength 1."""
    output = tree.get_output_node("CYCLES") if tree else None
    if not output or not output.inputs["Surface"].is_linked:
        return output is None
    node = output.inputs["Surface"].links[0].from_node
    color, strength = node.inputs.get("Color"), node.inputs.get("Strength")
    return (node.type == "EMISSION" and not color.is_linked and not strength.is_linked
            and tuple(color.default_value[:3]) == (1, 1, 1) and strength.default_value == 1)


def light_clamp_issue(ob):
    """Why --sample-clamp cannot clamp this light as a selected sample, or None for a positive zero-radius point
    light that every ray sees, without nodes, temperature or light linking. Reads the Blender light itself, since
    the point record omits the radius in scenes without glass."""
    light = ob.data
    if light.type != "POINT":
        return "%s light %s" % (light.type.lower(), ob.name)
    radius = light.shadow_soft_size
    if not (math.isfinite(radius) and radius == 0):
        return "point light %s has radius %g" % (ob.name, radius)
    e = light.energy * 2 ** getattr(light, "exposure", 0)
    if not (math.isfinite(e) and e > 0 and max(light.color) > 0):
        return "point light %s has no positive power" % ob.name
    if getattr(light, "use_nodes", False) and not default_light_nodes(light.node_tree):
        return "point light %s uses nodes" % ob.name
    if getattr(light, "use_temperature", False):
        return "point light %s uses a color temperature" % ob.name
    if not getattr(light, "use_shadow", True) or not all(getattr(ob, a, True) for a in LIGHT_VISIBILITY):
        return "point light %s is hidden from some rays or casts no shadow" % ob.name
    linking = getattr(ob, "light_linking", None)
    if linking and (linking.receiver_collection or linking.blocker_collection):
        return "point light %s uses light or shadow linking" % ob.name
    return None


def surface_clamp_issue(mt):
    """Why --sample-clamp cannot clamp lighting on this material, or None for a Lambertian surface: no material,
    no nodes, or a Diffuse BSDF of roughness 0 connected directly to Surface with Normal and Displacement unlinked
    and no Volume. Glass and Ray Portal records are checked in special_slot."""
    if mt is None:
        return None
    if cycles_volume(mt):
        return "material %s has a Volume" % mt.name
    if not (mt.use_nodes and mt.node_tree):
        return None
    output = mt.node_tree.get_output_node("CYCLES")
    surface = output.inputs["Surface"] if output else None
    try:
        shader = active_link(surface).from_node if surface else None
    except ValueError:
        shader = None
    if shader is None or shader.type != "BSDF_DIFFUSE":
        return "material %s Surface is %s, not a Diffuse BSDF" % (
            mt.name, shader.bl_label if shader else "not connected")
    rough = shader.inputs["Roughness"]
    if rough.is_linked or rough.default_value != 0:
        return "material %s Diffuse BSDF has nonzero Roughness (Oren-Nayar)" % mt.name
    if shader.inputs["Normal"].is_linked or output.inputs["Displacement"].is_linked:
        return "material %s has a normal map, bump or displacement" % mt.name
    return None


def world_clamp_issue(scene, world):
    """Why the world can light the scene, or None for a black world without a volume."""
    if any(world):
        return "the world emits light"
    w = scene.world
    if w and w.use_nodes and w.node_tree:
        output = w.node_tree.get_output_node("CYCLES")
        if output and output.inputs["Volume"].is_linked:
            return "the world has a volume"
        surface = output.inputs["Surface"] if output else None
        if surface and surface.is_linked:
            node = surface.links[0].from_node
            if node.type != "BACKGROUND" or any(i.is_linked for i in node.inputs):
                return "the world shader is linked"
    return None


def sample_clamp_issues(scene, world, mats, tris, lights):
    """Return (suffix, issues): ' uniform' or ' tree' for the hit_clamp record and no issues when every sampled
    light is a point light Cycles would select analytically, else None and the reasons, all of them."""
    issues = []
    for line in tris:
        if line.startswith("tri ") and {"normal", "object_normal", "bump"} & set(line.split()[11:]):
            issues.append("a triangle has a normal map or bump")
            break
    # Every record, used or not: the loader rejects the suffix if any material record emits or is Principled.
    for name in sorted(mats):
        words = mats[name].split()
        special = {"glass", "portal"} & set(words)
        if {"emission", "image_emission"} & set(words):
            issues.append("material record %s emits" % name)
        elif "principled" in words and not special:
            issues.append("material record %s is Principled" % name)
        elif CLAMP_FACTS["surfaces"].get(name):
            issues.append(CLAMP_FACTS["surfaces"][name])
        elif name.endswith("_legacy") and not special:
            issues.append("material record %s is a legacy fallback" % name)
    if CLAMP_FACTS["omitted"] or any(line.startswith("medium ") for line in lights):
        issues.append("the scene has volumes")
    issues += [issue for issue in CLAMP_FACTS["lights"] if issue]
    issue = world_clamp_issue(scene, world)
    if issue:
        issues.append(issue)
    count = len(CLAMP_FACTS["lights"])
    tree = scene.cycles.use_light_tree
    if not count:
        issues.append("the scene has no lights to select")
    if tree and count > 2:
        issues.append("Light Tree is on with %d lights (at most two)" % count)
    threshold = scene.cycles.light_sampling_threshold
    limits = scene.cycles.sample_clamp_direct, scene.cycles.sample_clamp_indirect
    if not tree and any(0 < cap < threshold for cap in limits):
        issues.append("Light Threshold %g exceeds an enabled clamp limit" % threshold)
    if issues:
        return None, issues
    return (" tree" if tree else " uniform"), []


def special_slot(ob, me, mt, n, spec, active, images, mats, special_layers, special_fallback, fallbacks):
    """Add the special record (one per material and object shadow visibility) and return its name.

    A portal or image emission object hidden from shadow rays gets a separate noshadow record, so a material
    shared by objects with different shadow visibility exports both. Image emission binds this mesh's UV layer;
    when it is missing, the faces use the material's legacy record (no emission) with a warning."""
    noshadow = not getattr(ob, "visible_shadow", True)
    name = n + ("_noshadow" if noshadow else "")
    if name not in mats:
        if cycles_volume(mt):
            warn("material %s: its Volume is not exported because the material has a Surface%s"
                 % (mt.name, " (glass absorption is ignored)" if spec[0] == "glass" else ""))
        if spec[0] == "portal":
            mats[name] = f(*spec[1]) + " portal " + f(*spec[2])
        elif spec[0] == "glass":
            mats[name] = f(*spec[1]) + " glass " + f(spec[2]) + (" principled" if spec[3] else "")
        else:
            mats[name] = f(0, 0, 0) + " image_emission " + f(*spec[1])
        mats[name] += " noshadow" if noshadow else ""
    if spec[0] == "portal":
        special_layers[name] = None
        return name
    if spec[0] == "glass":
        # Checked per object instance in glass_mesh; faces of an unsupported mesh use the legacy record.
        special_layers[name] = "glass"
        special_fallback[name] = lambda: fallbacks.get(mt) or legacy_record(mt, n, images, mats, fallbacks)
        return name
    texture, mode, layer = spec[2]
    uv = me.uv_layers.get(layer) if layer else active
    special_layers[name] = (texture, mode, uv.name) if uv else None
    # The legacy record is added only once a face needs it.
    special_fallback[name] = lambda: fallbacks.get(mt) or legacy_record(mt, n, images, mats, fallbacks)
    if not uv:
        warn("mesh %s: missing UV layer for image emission material %s, exporting its faces without emission"
             % (me.name, mt.name))
    return name


def legacy_record(mt, n, images, mats, fallbacks):
    """Add the legacy record of a special material (the export used before portal and image emission records)."""
    name = fallbacks[mt] = n + "_legacy"
    color, _, _, _, _, emission = material_params(mt, images, special_warned=True)
    mats[name] = f(*color) + emission
    return name


def special_tri(me, t, n, layer, fallback, co, corners, normal_matrix, invalid_uv, mirrored=False):
    """Return the tri record of a portal, image emission or glass face: positions, optional smooth normals and, for
    image emission, the regular uv block. Image emission faces without usable UVs, and glass faces of an
    unsupported mesh (layer None), use the legacy record instead. Glass faces of a mirrored instance swap two
    corners so the world winding stays outward, as Cycles keeps the authored facing under negative scale."""
    order = (0, 2, 1) if layer == "glass" and mirrored else (0, 1, 2)
    vertices, loops = [t.vertices[k] for k in order], [t.loops[k] for k in order]
    suffix = ""
    if t.use_smooth and normal_matrix is not None:
        local = [corners[i].vector if corners else me.loops[i].normal for i in loops]
        ns = [(normal_matrix @ v).normalized() for v in local]
        if all(v.length_squared > 0 for v in ns):
            suffix += " n " + f(*(c for v in ns for c in v))
    if layer == "glass":
        pass
    elif n in fallback:
        uv = None
        if layer:
            texture, mode, uv_layer = layer
            data = me.uv_layers[uv_layer].data
            uv = [c for i in t.loops for c in data[i].uv]
            if not all(math.isfinite(c) and abs(c) <= COORD_MAX for c in uv):
                if (me.name, n) not in invalid_uv:
                    warn("mesh %s: invalid UVs for image emission material %s, exporting affected faces without "
                         "emission" % (me.name, n))
                    invalid_uv.add((me.name, n))
                uv = None
        if uv is None:
            n = fallback[n]()
        else:
            suffix += " uv %s %s " % (texture, mode) + f(*uv)
    return "tri %s %s" % (n, f(*[c for i in vertices for c in co[i]])) + suffix


def glass_mesh(ob, me, mw, names, special_layers):
    """Check the glass faces of this object instance and return True when they can export as glass.

    Faces of all glass slots together must form a closed mesh in which every edge (vertices welded by exact
    position) is shared by exactly one oppositely wound face, so each face's winding tells inside from outside.
    A closed mesh wound inward is exported as authored with a warning. Otherwise the glass slots of this
    instance fall back to their legacy records with a warning."""
    glass = {n for n in names if special_layers.get(n) == "glass"}
    if not glass:
        return True
    key = [tuple(v.co) for v in me.vertices]
    edges, volume, count = Counter(), 0.0, 0
    for t in me.loop_triangles:
        if names[min(t.material_index, len(names) - 1)] not in glass:
            continue
        a, b, c = (key[i] for i in t.vertices)
        if a == b or b == c or c == a:
            continue  # a degenerate face bounds nothing
        count += 1
        edges[(a, b)] += 1
        edges[(b, c)] += 1
        edges[(c, a)] += 1
        volume += Vector(a).dot(Vector(b).cross(Vector(c)))
    reason = None
    if not count:
        reason = "no faces"
    elif any(k != 1 or edges.get((b, a)) != 1 for (a, b), k in edges.items()):
        reason = "the glass faces are not a closed, consistently wound mesh"
    elif not math.isfinite(volume) or volume == 0 or not math.isfinite(mw.determinant()) or not mw.determinant():
        reason = "the glass mesh or its transform is degenerate"
    if reason:
        warn("object %s: %s, exporting its glass faces with the legacy material" % (ob.name, reason))
        for n in glass:
            special_layers[n] = None
        return False
    if volume < 0:
        warn("object %s: glass faces are wound inward, so rays entering it are treated as exiting" % ob.name)
    return True



def medium_records(ob, me, names, co, records):
    """Append a medium record for each supported volume-only material of this object instance and return
    {material name: reason it is not exported, or None when it is}. names holds None for volume-only slots."""
    if not names or None not in names:
        return {}
    slots = Counter(min(t.material_index, len(names) - 1) for t in me.loop_triangles)
    volumes = {ob.material_slots[i].material for i in slots if names[i] is None}
    reasons = {}
    for mt in volumes:
        try:
            sigma_s, sigma_a, g, alpha = medium_params(mt)
            if len(volumes) > 1 or any(names[i] is not None for i in slots):
                raise ValueError("the object also has other materials, so it does not bound one medium")
            hidden = [a for a in BOX_VISIBILITY if not getattr(ob, a, True)]
            hidden += [a for a in ("is_holdout", "is_shadow_catcher") if getattr(ob, a, False)]
            if hidden:
                raise ValueError("object ray visibility %s" % ", ".join(hidden))
            lo, hi = medium_box([[co[i] for i in t.vertices] for t in me.loop_triangles])
            if (any(sigma_s) or any(sigma_a)) and sum(r.startswith("medium ") for r in records) >= MEDIA_MAX:
                raise ValueError("br accepts at most %d media" % MEDIA_MAX)
        except ValueError as e:
            reasons[mt.name] = str(e)
            continue
        reasons[mt.name] = None
        if any(sigma_s) or any(sigma_a):
            records.append("medium " + f(*lo, *hi, *sigma_s, *sigma_a, g, alpha))
    return reasons


class _CollectEngine(bpy.types.RenderEngine):
    """Receives the depsgraph that a render would use (render visibility, render modifier levels)."""

    bl_idname = "BR_EXPORT_COLLECT"
    bl_label = "br export"
    result = None
    error = None

    def update(self, data, depsgraph):
        try:
            type(self).result = collect(depsgraph)
        except BaseException as e:  # reported by the caller; an engine callback cannot raise
            type(self).error = e

    def render(self, depsgraph):
        pass


_RENDER_STATE = ("engine", "use_compositing", "use_sequencer", "use_border", "use_crop_to_border", "border_min_x", "border_min_y", "border_max_x", "border_max_y")


def collect_for_render(scene):
    """Evaluate like Cycles does: render visibility and render modifier levels.

    A throwaway render engine receives the render-mode depsgraph in update(); nothing is rendered.
    The real resolution is kept (resolution-dependent evaluation stays correct); a tiny crop border keeps the
    unused render result small. Compositor and sequencer are off for the call. All scene settings are restored
    on every path. Falls back to the viewport depsgraph, with a warning, if the render evaluation cannot run.
    """
    _CollectEngine.result = _CollectEngine.error = None
    saved = {k: getattr(scene.render, k) for k in _RENDER_STATE}
    registered = False
    note = None
    try:
        bpy.utils.register_class(_CollectEngine)
        registered = True
        r = scene.render
        r.engine = _CollectEngine.bl_idname
        r.use_compositing = r.use_sequencer = False
        r.use_border, r.use_crop_to_border = True, True
        r.border_min_x = r.border_min_y = 0.0
        # border is a fraction of the frame; size it from the final pixel counts so any percentage keeps >= 2 px
        px = max(r.resolution_x * r.resolution_percentage / 100.0, 1.0)
        py = max(r.resolution_y * r.resolution_percentage / 100.0, 1.0)
        r.border_max_x, r.border_max_y = min(1.0, 2.0 / px), min(1.0, 2.0 / py)
        bpy.ops.render.render(scene=scene.name, layer=bpy.context.view_layer.name)
    except Exception as e:
        note = str(e)
    finally:
        for k, v in saved.items():
            setattr(scene.render, k, v)
        if registered:
            try:
                bpy.utils.unregister_class(_CollectEngine)
            except Exception:
                pass
    if _CollectEngine.error:
        raise _CollectEngine.error
    if _CollectEngine.result is None:
        warn("render evaluation unavailable (%s), using viewport evaluation" % (note or "no data"))
        return collect(bpy.context.evaluated_depsgraph_get())
    return _CollectEngine.result


def has_glass(mats, tris):
    # Unsupported open meshes can leave unused glass materials. Check the actual faces.
    glass = {n for n, record in mats.items() if " glass " in record}
    return bool(glass) and any(line.split(None, 2)[1] in glass for line in tris if line.startswith("tri "))


def main(out, sample_clamp=False):
    scene = bpy.context.scene
    cam_line = camera_line(scene)
    mats, tris, lights, images = collect_for_render(scene)
    world = world_rgb(scene)
    lines = ["# exported by export_blender.py", cam_line, "world " + f(*world)]
    limits = scene.cycles.sample_clamp_direct, scene.cycles.sample_clamp_indirect
    if any(limits):
        if sample_clamp:
            suffix, issues = sample_clamp_issues(scene, world, mats, tris, lights)
            lines.append("hit_clamp " + f(*limits) + (suffix or ""))
            if suffix:
                warn("Cycles clamp (direct %g, indirect %g) applies to ray hits, world escape and each sampled "
                     "point light at its %s selection probability times the limit. Roulette can differ."
                     % (*limits, suffix.strip()))
            else:
                # One line, so runners that accept only the clamp warning still accept the fallback.
                warn("Partial Cycles clamp (direct %g, indirect %g) applies only to ray hits and world escape. "
                     "Sampled lights and volume scattering remain unclamped (%s). MIS and roulette can differ."
                     % (*limits, "; ".join(issues)))
        elif has_glass(mats, tris):
            warn("Cycles sample clamping is unsupported (direct %g, indirect %g); "
                 "all contributions remain unclamped, including bright lights seen through glass" % limits)
    lines += ["mat %s %s" % (n, c) for n, c in mats.items()]
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(lines) + "\n")
        for name, (encoding, rgb) in images:
            h, w, _ = rgb.shape
            fh.write("tex %s %d %d %s\n" % (name, w, h, encoding))
            for row in rgb:
                fh.write("row " + row.tobytes().hex() + "\n")
        for line in tris + lights:
            fh.write(line + "\n")
    os.replace(tmp, out)
    count = sum(1 for line in tris if line.startswith("tri "))
    media = sum(1 for line in lights if line.startswith("medium "))
    print("export_blender: %d tris, %d mats, %d lights, %d media -> %s"
          % (count, len(mats), len(lights) - media, media, out))


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not a or a[0].startswith("--") or a[1:] not in ([], ["--sample-clamp"]):
        raise SystemExit("usage: blender -b file.blend -P tools/export_blender.py -- out.br [--sample-clamp]")
    main(a[0], sample_clamp=len(a) == 2)
