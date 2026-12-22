# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Per William Krogstad-Østensen
# See licenses/GPL-3.0-or-later.txt for the Blender integration license.
"""Blender headless exporter -> .br scene (evaluated meshes, diffuse and analytic lights).

Usage: blender -b file.blend -P tools/export_blender.py -- out.br [--sample-clamp]

Format (whitespace separated, one record per line, '#' comments):
  shutter count [rolling duration quantile_1 ... quantile_count]  (optional first line, see docs/geometry.md for stratum, copy and emit records)
  camera ex ey ez tx ty tz ux uy uz vfov_deg [shift x y] [pixel_jitter [guided] [offset x y]]  (shift: Blender lens shift as the image center offset in
      fractions of the full frame width and height, positive toward camera right and up; |x|, |y| <= 1e6.
      offset: Cycles' override_pixel_jitter_sample, one jitter in pixels for every sample; |x|, |y| <= 1000)
  orthographic vertical_height | panorama left_deg right_deg bottom_deg top_deg
  clip_start distance  (camera rays begin on the near plane, or that far along a panoramic ray)
  pixel_filter box|gaussian|blackman_harris width  (Cycles Film pixel filter in pixels, 0.01 to 10: each sample's
      raster offset is drawn from the filter, as Cycles' importance table does; absent is a box of width 1)
  clip_end distance  (camera rays end on the far plane, that far along an orthographic or panoramic ray,
      and see the world beyond it; a ray through a portal is no longer limited)
  fisheye fov_deg | equiangular | cylindrical left_deg right_deg bottom_height top_height
  mirror_x
  object id [exclude receiver_mask] [unblock shadow_mask] [blocker group] [nocamera] [nodiffuse] [noglossy] [notransmission] [novolume]
      (rays of a hidden type pass through: diffuse or glossy by the scatter that produced the ray, and a
       transmitted ray also sees objects visible to transmission)
  pixel_aspect width_over_height
  lens radius focus_distance [aperture blade_count rotation_radians aspect]
  camera_motion (eye_xyz forward_xyz up_xyz)*2  (shutter open, shutter close)
  film_transparent
  film_exposure gain
  world r g b [nocamera] [nodiffuse] [noglossy] [notransmission] [novolume]
      [environment texture [mapping (x y z offset)*3] [poles|projective]]
      (Camera and Volume Scatter visibility, optionally multiply RGB by a preceding equirectangular texture;
       poles stops latitude filtering at the first and last rows instead of wrapping, for a baked Sky Texture.
       projective samples a repeating tile at mapped ray coordinates (x/z, y/z) with nearest filtering.)
  hit_clamp direct indirect [uniform|tree]  (exported for nonzero Cycles limits)
      Limits hits, world escape, sampled lights and volume contributions. The optional suffix
      accounts for point selection probabilities. --sample-clamp reports selection differences.
  sun dx dy dz angle Er Eg Eb [disc (bottom rgb) (top rgb) horizon] [nocamera] [nodiffuse] [noglossy] [notransmission] [novolume] [link group] [blocker group]
      (one per Blender Sun; direction
      toward the source; angle in [0, pi] is the full angular diameter in radians; RGB is perpendicular irradiance,
      Strength x Color, times pi sin^2(angle/2) when Normalize is off; a finite disk has radiance
      E / (pi sin^2(angle/2)) for camera rays and rays leaving glass unless hidden from them.
      disc is the Sun of a Sky Texture world: toward a direction at angle a from the axis and elevation e above
      the world XY plane the disk radiance is multiplied by max(0, bottom + (top - bottom) y) x
      (1 - 0.6 (1 - sqrt(1 - (2a / angle)^2))), y = (e - axis elevation) / angle + 1/2, and is zero for
      e <= horizon radians. The sky around it is the world's environment texture)
  mat name r g b [principled metallic roughness [multiscatter] [coat weight roughness ior r g b [nospecular]]] [emission Er Eg Eb [blue from_min from_max to_min
      to_max clamp] [nomis] [novolume]] [noshadow]  (before use; metallic, roughness finite in [0, 1]; multiscatter when the Principled
      BSDF distribution is Multiscatter GGX, absent for GGX; emission is two-sided radiance Color x Strength, or with
      blue the Emission Color times a Map Range of the blue channel of each triangle's mr texel.
      nomis disables direct sampling but retains emission on ray hits.
      novolume disables emission into volume scattering. Use noshadow on a
      NAME_noshadow copy for objects with Ray Visibility > Shadow off, which then cast no shadows)
  node name id operation [arguments...]  (see docs/shader-graphs.md)
  bind name surface|normal|base_color|transparent_weight|diffuse_weight|principled_weight|metallic|roughness|emission_color|emission_vector|emission_strength id
  mat name 0 0 0 image_emission scale bias floor [portal_gain threshold low high]... [noshadow]
      Squared filtered linear RGB times max(floor, bias + scale * Diffuse Depth), then times up to two gains.
      Each gain is high when Portal Depth > threshold and low otherwise. Requires uv. Hit only, no light sampling.
  tex name width height encoding (follow with height rows of hex RGB32F, row or row_rle)
  asset name                     (start reusable local geometry, end with an endasset record)
  instance name (m00 m01 m02 tx m10 m11 m12 ty m20 m21 m22 tz) [motion (closing transform)] [instance_attr r g b a]...
  strand mat sides point_count (x y z radius)*point_count [ribbon|round]
  sphere mat x y z radius [point_attr r g b a]...
  patch mat level (x y z)*4 [displace h0 h1 h2 h3]
  tri mat ax ay az bx by bz cx cy cz [graph_attr (r g b a)*3]... [graph_uv au av bu bv cu cv] [n nax nay naz nbx nby nbz ncx ncy ncz]
      [uv texture filter au av bu bv cu cv | noise_ramp detail rough (position r g b)*2 (px py pz)*3]
      (noise_ramp: two-stop linear RGB Color Ramp on normalized Object-space Noise Fac.
       Both noise_ramp and bump accept fractional detail in [0,8], roughness in [0,1].)
      [mr texture filter au av bu bv cu cv]  (principled materials only: green = metallic, red = roughness,
       non-color, replacing both constants; follows uv and screen, precedes normal and bump)
      [coat_weight channel texture filter au av bu bv cu cv]
      [coat_roughness channel texture filter au av bu bv cu cv]
       (coated materials only; red, green, blue or luma of filtered linear RGB replaces the constant)
      [normal texture filter au av bu bv cu cv strength (tx ty tz sign)*3 (nx ny nz)*3 (inverse transpose columns)*3
       | object_normal texture filter au av bu bv cu cv sa sb sc (nx ny nz)*3 (inverse transpose columns)*3]
      [bump strength distance filter_width detail rough (px py pz)*3 (r0x r0y r0z) (r1x r1y r1z) (r2x r2y r2z)]
      (screen follows the uv block: screen factor offset sign length from_min from_max to_min to_max clamp
       ao_distance ao_samples p0 r0 g0 b0 p1 r1 g1 b1 = legacy Screen of the uv color over a 2-stop linear
       ColorRamp of IsHit * MapRange(hit distance) * |dot(hit normal, Ng)| * AO, where the Raycast starts at
       P + offset*Ng along sign*Ng and the Raycast and AO see only triangles of the same object)
  object id [exclude MASK]       (later triangles belong to object id >= 0 for local rays; -1 for none)
      (bump: world-space Blender Bump of 3D fBM Noise Fac; p = object corner * noise Scale, rows = Scale *
       inverse world 3x3 so dp = rows @ dP_world; distance is signed, negative when inverted)
  point x y z Ir Ig Ib [radius R [sphere]]  (radiant intensity, W/sr; positive radius samples a disk facing the vertex,
       or with sphere a uniformly emitting sphere, which also lights points inside it)
  spot x y z ux uy uz vx vy vz dx dy dz angle_deg blend Ir Ig Ib [radius R [sphere] [camera]]  (point intensity masked
       by a cone around d; u, v, d are the world object X, Y and -Z axes with scale, angle is the full Spot Size;
       camera shows the disk of radius R to camera rays with radiance I / (pi R^2) times the cone)
  ellipse x y z ux uy uz vx vy vz R G B  (full diameters, same convention as area)
  area x y z ux uy uz vx vy vz R G B  (full edges, emits along -U cross V, RGB power)
      (point, spot, ellipse and area then end with "nodiffuse", "noglossy" and "notransmission" when the light object is hidden
       from diffuse, glossy or transmission rays respectively; point, spot, ellipse and
       area end with "novolume" when the light is hidden from volume scattering)
      (analytic lights including Suns may end in link N, group 1..16, see docs/medium-fields.md)
      (point, spot, ellipse and area then end with "noshadow" when Cast Shadow is off, which sends no shadow
       ray, and "max_bounces N" when Max Bounces is below 1024: light sampling skips the light at vertices
       after more than N bounces, as Cycles does. The CUDA and Metal renderers refuse both.)
  glass_caustics R T (allow glossy reflection and refraction after diffuse scattering, each 0 or 1, default 1)
  filter_glossy amount (Cycles Filter Glossy in [0, 10], zero or absent disables)
  transparent_bounces N (Cycles transparent crossings including tinted shadows, 0..1024)
  roulette N [after_emission] (N guaranteed scatters, 0..1024; optionally retain incoming emission before the trial)
  boundary MATERIAL N [closed] [camera] (bind a glass material to the Nth interior, one-based)
  surface_bounces D G T (Cycles diffuse, glossy and transmission limits, each 0..1024)
  volume_bounces N (Cycles volume bounces, 0..1024, for illuminated scattering media)
  medium xmin ymin zmin xmax ymax zmax sr sg sb ar ag ab g alpha [interior] [emission Er Eg Eb]
       (homogeneous medium filling a world-space axis-aligned box: scattering and absorption coefficients
       and optional emitted radiance per Blender unit, Draine phase with
       anisotropy g and alpha, alpha 0 = Henyey-Greenstein; overlapping media add. interior: only path segments
       inside a "medium" glass boundary see it, and the box is that object's bounds. Limits: 16 global boxes
       plus 32 glass interiors.)
       Global homogeneous boxes may end with transform (3x4 row-major local-to-world matrix)
       or hull count (nx ny nz offset)*count to intersect the box with n dot p <= offset.
       See docs/medium-fields.md for shell and sparse_density suffixes.
       Global boxes without emission can instead end with
       noise_density sx sy sz detail roughness distortion n0 n1 v0 v1 cx cy cz r0 r1 w0 w1
       Multiply the coefficients by clamped linear remaps of normalized 3D fBM (n0..n1 to v0..v1)
       and distance from (cx,cy,cz) (r0..r1 to w0..w1) in Generated space. Scale only the noise
       coordinates by (sx,sy,sz). Output endpoints are in [0,1].
Surfaces are two-sided Lambertian unless their material is principled. A Principled BSDF Surface exports as
principled when its constant Metallic is above zero, when Metallic and Roughness read the green and red
channels of one Non-Color Image Texture (Separate XYZ Y and X or Separate Color Green and Red), or when its
Metallic is zero and its dielectric specular layer is on (Specular IOR Level above zero, IOR not 1) and
supported (no Transmission, Sheen, Subsurface, Thin Film, Anisotropic or Alpha below 1). A supported Coat
on a non-emitting surface also opts in, with nospecular when the base dielectric layer is off. Coat Weight
and Coat Roughness accept UV Image Texture Color (luminance) or Separate XYZ / Separate Color RGB channels.
Coat Normal, Tint and IOR links and custom dielectric inputs use surface graphs.
Specular IOR Level scales normal-incidence reflectance and Specular Tint colors the reflected lobe.
Unsupported Metallic/Roughness links warn and use the socket values. An
Emission Surface exports base 0 0 0 and Color x Strength. A Principled Surface adds Emission Color x Emission
Strength, or a Map Range of the blue channel of its Metallic/Roughness texture as the strength. Both emission
inputs accept value graphs. Mix and Add Shader can compose Diffuse, Translucent, diffuse and glossy Toon, Beckmann and GGX Refraction, Hair, Chiang Principled Hair, Emission, Transparent, Glossy,
Sheen, Subsurface Scattering, Glass, Metallic, Ray Portal and layered Principled nodes, including nested groups with linked factors. Add Shader preserves diffuse weights above one.
Unsupported emission links warn and drop the emission. Units: Blender units, linear RGB.
Closed volume-only meshes export medium boundaries without opaque triangles. A simultaneous Surface keeps
its triangles. Closed glass uses the interior mask below. World volumes support constant coefficients.
Volume graphs use volume_node values for scatter, absorption and emission. The field suffix contains the
lattice shape, three output IDs, attribute count, active count and sorted X-fastest index/RGB rows.
A hidden mask selects camera, diffuse, glossy, transmission, phase and shadow visibility. See docs/medium-fields.md.
Glass, including Beckmann, and shadow-ray mixes compile to surface closures. Ray Portal
takes color, position and direction expressions. Linked Principled transmission uses the same closure program.
A constant smooth Principled boundary uses the joint glass instruction. Principled dispersion samples one wavelength per path.
Thin film and anisotropic glass use RGB optical approximations. The medium suffix marks glass whose
material has a Volume: when the object holds only that closed glass and the Volume is supported, its Volume
exports as "medium ... interior [emission Er Eg Eb]" over the object's world bounds. Only path segments
inside its named boundary see that volume. The optional camera flag initializes a submerged camera.
Unsupported volumes warn and are dropped.
Open, consistently wound glass sheets support uniform absorption after a front-face crossing.
"""
import math
import io
from bisect import bisect_left
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import volume_export
    import osl_subset
finally:
    sys.path.pop(0)
from collections import Counter, namedtuple

# The snapshot reader also compiles the Blender-independent shader subset.
if "bpy" in sys.modules or __name__ == "__main__":
    import bpy
    from mathutils import Euler, Matrix, Vector
else:
    bpy = None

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

# Independent limits for global boxes and glass interiors, and the maximum Draine alpha.
MEDIA_MAX = 16
INTERIOR_MEDIA_MAX = 32
ALPHA_MAX = 1e6

# Ray visibility a medium box must keep for br's volume model to match Cycles.
BOX_VISIBILITY = ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                  "visible_volume_scatter", "visible_shadow")


# src/scene/mod.rs MAX_SUNS: the most sun records br accepts.
SUN_MAX = 64


# src/scene/mod.rs SHIFT_LIMIT: the largest |camera shift| br accepts, in frame widths or heights.
SHIFT_LIMIT = 1e6


def f(*v):
    return " ".join("%.9g" % x for x in v)


def spot_axes_valid(axes):
    """Repeat src/scene/mod.rs's spot check on the axes as written, so a nearly singular transform is skipped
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


def texture_scale(width, height):
    """Return the power-of-two factor Cycles' Simplify texture limit applies."""
    import math
    import bpy
    scene = bpy.context.scene
    if not scene.render.use_simplify:
        return 1.0
    cycles = getattr(scene, "cycles", None)
    if cycles is None:
        return 1.0
    resolution = min(float(getattr(cycles, "texture_resolution_render", 1.0)), 1.0)
    limit = getattr(cycles, "texture_limit_render", "OFF")
    limit = 0 if limit == "OFF" else int(limit)
    size = max(width, height)
    if limit > 0 and size > limit:
        resolution = min(resolution, limit / size)
    if resolution >= 1.0 or resolution <= 0.0:
        return 1.0
    return 2.0 ** math.floor(math.log2(resolution))


def texture_limited(image, rgba):
    """Box-downscale pixels in their storage encoding as Cycles' image loader does."""
    import numpy as np

    h, w = rgba.shape[:2]
    scale = texture_scale(w, h)
    if scale >= 1.0:
        return rgba
    if not image.is_float:
        # Cycles averages the stored bytes and rounds the mean back to a byte.
        rgba = np.round(np.clip(rgba, 0, 1) * 255) / 255
    k = int(1 / scale + 0.5)
    ow, oh = max(int(w * scale), 1), max(int(h * scale), 1)
    out = np.zeros((oh, ow, 4), dtype=np.float64)
    count = np.zeros((oh, ow, 1))
    for dy in range(k):
        for dx in range(k):
            ys = np.arange(oh) * k + dy
            xs = np.arange(ow) * k + dx
            yv, xv = ys < h, xs < w
            block = rgba[ys[yv]][:, xs[xv]]
            out[:yv.sum(), :xv.sum()] += block
            count[:yv.sum(), :xv.sum()] += 1
    out /= np.maximum(count, 1)
    if not image.is_float:
        out = np.where(out > 1 - 0.5 / 255, 255, np.floor(255 * np.clip(out, 0, 1) + 0.5)) / 255
    return out.astype(np.float32)


def sequence_path(node):
    """Resolve ImageUser time without changing the scene frame or the source image."""
    import re
    image, user = node.image, node.image_user
    if user.frame_duration < 1:
        raise ValueError("empty image sequence")
    index = bpy.context.scene.frame_current - user.frame_start
    index = index % user.frame_duration if user.use_cyclic else min(max(index, 0), user.frame_duration - 1)
    path = bpy.path.abspath(image.filepath, library=image.library)
    match = re.search(r"(\d+)(?=\.[^.]+$)", path)
    if not match:
        raise ValueError("image sequence has no frame number")
    frame = index + user.frame_offset + 1
    return path[:match.start()] + str(frame).zfill(len(match[0])) + path[match.end():]


def external_pixels(source, path, channel):
    try:
        frame = bpy.data.images.load(path, check_existing=False)
    except RuntimeError as exc:
        raise ValueError("unreadable image frame " + path) from exc
    try:
        frame.colorspace_settings.name = source.colorspace_settings.name
        frame.alpha_mode = source.alpha_mode
        return image_pixels(frame, channel=channel)
    finally:
        bpy.data.images.remove(frame)


def maketx_environment(image, rgba):
    """Recover Blender maketx's channel order when ImBuf expanded R to grayscale."""
    import numpy as np
    if (image.source != "FILE" or image.packed_file or image.is_dirty
            or image.file_format != "OPEN_EXR" or not image.filepath.lower().endswith(".tx")
            or image.colorspace_settings.name != "Linear Rec.709"
            or not np.array_equal(rgba[:, :, 0], rgba[:, :, 1])
            or not np.array_equal(rgba[:, :, 0], rgba[:, :, 2])):
        return rgba
    import OpenImageIO as oiio
    source = oiio.ImageInput.open(bpy.path.abspath(image.filepath, library=image.library))
    if source is None:
        raise ValueError("cannot read environment tile channels")
    try:
        spec = source.spec()
        if (spec.getattribute("Software") != "Blender maketx v0"
                or spec.getattribute("blender:SourceColorSpace") != "scene_linear"
                or tuple(spec.channelnames) != ("R", "channel1", "channel2", "channel3")
                or (spec.height, spec.width) != rgba.shape[:2]):
            return rgba
        pixels = source.read_image(format=oiio.FLOAT)
        if pixels is None or pixels.shape != rgba.shape:
            raise ValueError("invalid environment tile channels")
        # OpenImageIO starts at the top, while the exporter starts at the bottom.
        pixels = pixels[::-1]
        return pixels if np.array_equal(pixels[:, :, 0], rgba[:, :, 0]) else rgba
    finally:
        source.close()


def straight_tiff_tiles(image):
    return (image.source == "FILE" and image.filepath.lower().endswith(".tx")
            and image.file_format == "TIFF" and image.is_float and image.alpha_mode == "STRAIGHT"
            and image.colorspace_settings.name == "sRGB")


def image_pixels(image, *, environment=False, channel=None):
    import numpy as np

    w, h = image.size
    if not w or not h or image.channels != 4:
        raise ValueError("missing or unreadable image")
    rgba = np.empty((h, w, 4), dtype=np.float32)
    image.pixels.foreach_get(rgba.ravel())
    if environment:
        rgba = maketx_environment(image, rgba)
    rgba = texture_limited(image, rgba)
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
    if channel == "Color" and straight_tiff_tiles(image) and image.packed_file:
        # Packed float images go through the linear Blender image loader,
        # which applies the explicit Straight setting to the ImBuf values.
        rgb *= rgba[:, :, 3:]
    elif channel == "Encoded" and straight_tiff_tiles(image):
        # Undo ImBuf's linear association. Cycles filters external TIFF
        # tiles with premultiplied sRGB values before decoding the sample.
        alpha = rgba[:, :, 3:]
        straight = np.divide(rgb, alpha, out=np.zeros_like(rgb), where=alpha > 0)
        rgb = np.where(straight <= .0031308, 12.92*straight,
                       1.055*np.maximum(straight, 0)**(1/2.4)-.055) * alpha
    if channel == "Alpha":
        rgb = np.repeat(rgba[:, :, 3:], 3, axis=2)
        encoding = "linear"
    elif channel in {"Color", "Encoded"} and not image.is_float and image.alpha_mode == "STRAIGHT" and not space.is_data:
        rgb *= rgba[:, :, 3:]
    if image.is_float and image.use_half_precision and np.isinf(rgb).any():
        # OCIO can overflow when interpreting HDR pixels as logarithmic data.
        # Bound this texture to half range without rounding ordinary float images.
        print("export_blender: clamping overflowing texture %s to half range" % image.name, file=sys.stderr)
        rgb = np.clip(rgb, -65504., 65504.)
    if not np.isfinite(rgb).all():
        raise ValueError("non-finite image")
    if channel:
        if channel == "Encoded":
            # Filter premultiplied bytes and unassociate before sRGB decoding.
            encoding = "linear"
        # Preserve HDR range and signed values through normalized scene textures.
        lo = min(0., float(rgb.min()))
        scale = max(1., float(rgb.max()) - lo)
        return lo, scale, (encoding, ((rgb-lo)/scale).clip(0, 1).astype(">f4"))
    if environment:
        if image.alpha_mode not in {"NONE", "CHANNEL_PACKED"} and not (rgba[:, :, 3] == 1).all():
            raise ValueError("non-opaque environment image")
        if rgb.min() < 0:
            raise ValueError("negative environment radiance")
        # Texture records require [0,1]. Factor a common HDR scale into the world multiplier.
        scale = max(1.0, float(rgb.max()))
        return scale, (encoding, (rgb / scale).astype(">f4"))
    return encoding, rgb.clip(0, 1).astype(">f4")


def active_link(socket):
    if not socket.is_linked:
        raise ValueError("missing shader link")
    link = socket.links[0]
    if not link.is_valid or link.is_muted or link.from_node.mute:
        raise ValueError("inactive shader link")
    return link


# Closure expressions have a separate type from numeric socket values.
Surface = namedtuple("Surface", "id emission", defaults=(False,))


PARAMETRIC, POINTINESS = object(), object()
GENERATED_POSITION, OBJECT_NORMAL = object(), object()
# Point Info on a point cloud: the world center with the world radius as alpha, and the per-point random number.
POINT_CENTER, POINT_RANDOM, SPLAT_RADIANCE = object(), object(), object()


# CIE 1931 2-degree observer, 380–780 nm in 5 nm steps.
# https://doi.org/10.25039/CIE.DS.xvudnb9b (rounded as in Cycles kernel/tables.h).
CIE_1931 = (
  (0.0014, 0.0000, 0.0065), (0.0022, 0.0001, 0.0105), (0.0042, 0.0001, 0.0201),
  (0.0076, 0.0002, 0.0362), (0.0143, 0.0004, 0.0679), (0.0232, 0.0006, 0.1102),
  (0.0435, 0.0012, 0.2074), (0.0776, 0.0022, 0.3713), (0.1344, 0.0040, 0.6456),
  (0.2148, 0.0073, 1.0391), (0.2839, 0.0116, 1.3856), (0.3285, 0.0168, 1.6230),
  (0.3483, 0.0230, 1.7471), (0.3481, 0.0298, 1.7826), (0.3362, 0.0380, 1.7721),
  (0.3187, 0.0480, 1.7441), (0.2908, 0.0600, 1.6692), (0.2511, 0.0739, 1.5281),
  (0.1954, 0.0910, 1.2876), (0.1421, 0.1126, 1.0419), (0.0956, 0.1390, 0.8130),
  (0.0580, 0.1693, 0.6162), (0.0320, 0.2080, 0.4652), (0.0147, 0.2586, 0.3533),
  (0.0049, 0.3230, 0.2720), (0.0024, 0.4073, 0.2123), (0.0093, 0.5030, 0.1582),
  (0.0291, 0.6082, 0.1117), (0.0633, 0.7100, 0.0782), (0.1096, 0.7932, 0.0573),
  (0.1655, 0.8620, 0.0422), (0.2257, 0.9149, 0.0298), (0.2904, 0.9540, 0.0203),
  (0.3597, 0.9803, 0.0134), (0.4334, 0.9950, 0.0087), (0.5121, 1.0000, 0.0057),
  (0.5945, 0.9950, 0.0039), (0.6784, 0.9786, 0.0027), (0.7621, 0.9520, 0.0021),
  (0.8425, 0.9154, 0.0018), (0.9163, 0.8700, 0.0017), (0.9786, 0.8163, 0.0014),
  (1.0263, 0.7570, 0.0011), (1.0567, 0.6949, 0.0010), (1.0622, 0.6310, 0.0008),
  (1.0456, 0.5668, 0.0006), (1.0026, 0.5030, 0.0003), (0.9384, 0.4412, 0.0002),
  (0.8544, 0.3810, 0.0002), (0.7514, 0.3210, 0.0001), (0.6424, 0.2650, 0.0000),
  (0.5419, 0.2170, 0.0000), (0.4479, 0.1750, 0.0000), (0.3608, 0.1382, 0.0000),
  (0.2835, 0.1070, 0.0000), (0.2187, 0.0816, 0.0000), (0.1649, 0.0610, 0.0000),
  (0.1212, 0.0446, 0.0000), (0.0874, 0.0320, 0.0000), (0.0636, 0.0232, 0.0000),
  (0.0468, 0.0170, 0.0000), (0.0329, 0.0119, 0.0000), (0.0227, 0.0082, 0.0000),
  (0.0158, 0.0057, 0.0000), (0.0114, 0.0041, 0.0000), (0.0081, 0.0029, 0.0000),
  (0.0058, 0.0021, 0.0000), (0.0041, 0.0015, 0.0000), (0.0029, 0.0010, 0.0000),
  (0.0020, 0.0007, 0.0000), (0.0014, 0.0005, 0.0000), (0.0010, 0.0004, 0.0000),
  (0.0007, 0.0002, 0.0000), (0.0005, 0.0002, 0.0000), (0.0003, 0.0001, 0.0000),
  (0.0002, 0.0001, 0.0000), (0.0002, 0.0001, 0.0000), (0.0001, 0.0000, 0.0000),
  (0.0001, 0.0000, 0.0000), (0.0001, 0.0000, 0.0000), (0.0000, 0.0000, 0.0000)
)


class ShaderGraph:
    """Compile Blender values and surface closures into one ordered program per material."""

    # Cycles blender/shader.cpp::add_nodes_inlined leaves the receiving
    # socket at its authored default when no output was registered for an
    # Eevee-only node. A disconnected Surface has no scattering or emission.
    eevee_only = {"EEVEE_SPECULAR", "SHADERTORGB", "LIGHT_ACCUMULATION", "LIGHT_EVALUATION",
                  "LIGHT_INFO", "SHADOW_RAYCAST"}

    arithmetic = {"ADD": "add", "SUBTRACT": "sub", "MULTIPLY": "mul", "DIVIDE": "div",
                  "MINIMUM": "min", "MAXIMUM": "max", "MODULO": "mod",
                  "FLOORED_MODULO": "floor_mod", "POWER": "pow", "ARCTAN2": "atan2"}
    unary = {"FLOOR": "floor", "CEIL": "ceil", "FRACT": "fract", "FRACTION": "fract",
             "SQRT": "sqrt", "SINE": "sin", "COSINE": "cos"}

    def __init__(self, images, ob, world, material=None, camera_transform=None):
        self.camera_transform = camera_transform
        self.material = material
        self.images = images
        self.ob, self.world = ob, world
        self.per_instance = False
        self.random = None
        self.particle_path = False
        self.particle_index = 0
        self.instancer = None
        self.instance_path = ()
        self.instance_uv = None
        self.instance_generated = (0., 0., 0.)
        self.unbounded_coordinates = False
        self.particle_settings = None
        self.strand_random = False
        self.strand_channels = []
        # Modern Curves keep the Cycles per-key Intercept, which follows chord length rather than the key index.
        self.curve_keys = False
        self.render_mesh = None
        self.displaced_normal = None
        self.uv_layer = None
        self.attributes = []
        self.nodes = {}
        self.outputs = {}
        self.scope = (None, {})
        self.call_depth = 0
        self.visiting = set()
        self.bindings = {}
        self.whole_program = False

    def check_capacity(self):
        # Match Builder's byte addresses before committing an export. Texture
        # instructions store three components even for a scalar result.
        triples = {"occlusion", "bevel", "raycast", "color", "normal", "geometric", "incoming", "tangent", "bitangent", "reflection",
                   "window", "attribute", "splat_color", "image", "tangent_normal", "bump", "uv", "position", "combine",
                   "fractal_color", "fractal4_color", "gabor", "voronoi_color", "voronoi_position",
                   "voronoi1_color", "voronoi1_w", "voronoi4_color", "voronoi4_position",
                   "box_weights", "project_uv", "magic", "white_noise", "brick", "gamma", "rotate",
                   "blackbody", "rgb_to_hsv", "hsv_to_rgb", "srgb_to_linear"}
        scalar_textures = {"fractal", "fractal4", "wave", "voronoi", "voronoi1", "voronoi4",
                           "voronoi4_w", "checker", "gradient"}
        widths = {}
        lanes, closures = 7, 0
        for (op, *args), name in self.nodes.items():
            if op.startswith("closure_"):
                closures += 1
                if closures > 64:
                    raise ValueError("shader exceeds 64 closures")
                continue
            if lanes > 253:
                raise ValueError("shader register file exhausted (256 lanes)")
            if op in triples:
                width = 3
            elif op in scalar_textures or op in {"x", "y", "z", "noise"}:
                width = 1
            else:
                width = max((widths.get(a, 1) for a in args), default=1)
            widths[name] = width
            if op not in {"position", "uv", "combine", "x", "y", "z"}:
                paired = op in {"noise", "integer"} or op.startswith("int_")
                lanes += 3 if op in scalar_textures else 2 if paired else width

    def smooth_boundary(self, node):
        """Encode a single constant smooth dielectric as one scattering event.

        Drawing an independent closure for the opaque fraction loses the joint
        filter-glossy PDF and the shared Fresnel decision on the back face.
        The compact boundary instruction already implements that joint event.
        """
        if (node.type != "BSDF_PRINCIPLED" or self.displaced_normal or cycles_volume(self.material)
                or any(s.is_linked for s in node.inputs)):
            return None
        inputs = node.inputs
        def value(key):
            return inputs[key].default_value
        weight = value("Transmission Weight")
        if (not 0 < weight <= 1 or value("Roughness") != 0 or value("Metallic") != 0
                or value("Specular IOR Level") != .5 or tuple(value("Specular Tint")[:3]) != (1., 1., 1.)
                or value("Coat Weight") or emits(node) or not .1 <= value("IOR") <= 10
                or any(k != "Transmission Weight" and k in inputs and value(k) != off
                       for k, off in UNMODELLED_LAYERS)
                or any(k in inputs and value(k) for k in ("Transmission Dispersion Scale", "Thin Wall"))):
            return None
        color = tuple(value("Base Color")[:3])
        if not all(0 <= c <= 1 for c in color):
            return None
        suffix = " glass " + f(value("IOR")) + " principled"
        if weight < 1:
            suffix += " transmission " + f(weight)
        return color, suffix

    def records(self, name):
        for expression, index in self.nodes.items():
            yield "node %s %s %s" % (name, index, " ".join(expression))
        for target, index in self.bindings.items():
            yield "bind %s %s %s" % (name, target, index)

    def bind(self, socket, target):
        return self.bind_all(((socket, target),))

    def bind_all(self, pairs):
        # Commit related outputs together. A partial emission could turn a dark
        # surface into a light when its other input cannot be represented.
        nodes, outputs = self.nodes.copy(), self.outputs.copy()
        attribute_count = len(self.attributes)
        strand_count, strand_random = len(self.strand_channels), self.strand_random
        uv_layer, image_count = self.uv_layer, len(self.images)
        try:
            pending = {}
            surface = None
            for socket, target in pairs:
                self.remaining = 4096
                self.whole_program = target == "surface"
                value = self.input(socket, ())
                if target == "surface":
                    surface = value
                    pending["surface"] = value.id
                else:
                    pending[target] = value
            self.check_capacity()
            self.bindings.update(pending)
            return surface
        except ValueError:
            self.nodes, self.outputs = nodes, outputs
            del self.attributes[attribute_count:]
            del self.strand_channels[strand_count:]
            self.strand_random = strand_random
            # Keep the instance dependency. A missing attribute or a singular
            # transform on this object can be valid on the next one.
            self.uv_layer = uv_layer
            while len(self.images) > image_count:
                self.images.popitem()
            raise

    def emit(self, op, *args):
        key = (op, *args)
        if key not in self.nodes:
            # A complete program is bounded by physical register and closure
            # storage, not the old per-property fallback budget.
            aliases = {"position", "uv", "x", "y", "z", "combine"}
            if (not self.whole_program and op not in aliases and len(self.nodes) >= 64
                    and sum(e[0] not in aliases for e in self.nodes) >= 64):
                raise ValueError("shader graph exceeds 64 instructions")
            self.nodes[key] = "n%d" % len(self.nodes)
        return self.nodes[key]

    def uv(self, layer):
        if self.particle_path:
            if self.curve_keys:
                raise ValueError("particle emitter UVs unavailable on Curves")
            layers = self.ob.data.uv_layers
            uv = layers.get(layer) if layer else next((v for v in layers if v.active_render), layers.active)
            if not uv:
                # Cycles reads zero for an absent standard UV attribute.
                if not layer and not layers:
                    return self.constant((0., 0., 0.))
                raise ValueError("missing particle emitter UV layer " + layer)
            return self.emit("attribute", self.strand_slot(("uv", layers.find(uv.name))))
        if not layer and self.render_mesh is not None and not self.render_mesh.uv_layers:
            # An unassigned standard UV attribute reads as zero in Cycles.
            return self.constant((0., 0., 0.))
        if self.uv_layer is not None and self.uv_layer != layer:
            raise ValueError("multiple graph UV layers")
        self.uv_layer = layer
        return self.emit("uv")

    def constant(self, value):
        values = (value,) if isinstance(value, (int, float)) else value[:3]
        if not all(math.isfinite(x) for x in values):
            raise ValueError("non-finite shader constant")
        return self.emit("value" if len(values) == 1 else "color", f(*values))

    def saturate(self, value):
        return self.emit("clamp", value, self.constant(0), self.constant(1))

    def sum_components(self, value):
        x, y, z = (self.emit(axis, value) for axis in "xyz")
        return self.emit("add", self.emit("add", x, y), z)

    def principled_hair(self, node, path):
        """Lower absorption and the model-specific Chiang or Huang parameters."""
        inputs = node.inputs

        def scalar(name):
            return self.input(inputs[name], path)

        # Cycles reads the per-curve random number unless Random is linked.
        # It is zero on geometry without that attribute.
        def varied(name, amount):
            if not inputs[amount].is_linked and not inputs[amount].default_value:
                return scalar(name)
            if inputs["Random"].is_linked:
                random = scalar("Random")
            elif self.particle_path:
                self.strand_random = True
                random = self.emit("x", self.emit("uv"))
            else:
                random = self.constant(0)
            spread = self.emit("mul", self.emit("sub", random, self.constant(.5)), self.constant(2))
            factor = self.emit("add", self.constant(1), self.emit("mul", spread, scalar(amount)))
            return self.emit("mul", scalar(name), factor)

        roughness = varied("Roughness", "Random Roughness")
        radial = roughness if node.model == "HUANG" else varied("Radial Roughness", "Random Roughness")

        def reflectance(name):
            # Horner form of the Cycles reflectance to absorption mapping.
            scale = self.constant(.245)
            for c in (5.574, -10.73, 2.532, -.215, 5.969):
                scale = self.emit("add", self.emit("mul", radial, scale), self.constant(c))
            color = self.emit("max", scalar(name), self.constant(1e-37))
            x = self.emit("div", self.emit("ln", color), scale)
            return self.emit("mul", x, x)

        if node.parametrization == "ABSORPTION":
            sigma = scalar("Absorption Coefficient")
        elif node.parametrization == "COLOR":
            sigma = reflectance("Color")
        else:
            amount = varied("Melanin", "Random Color")
            remaining = self.emit("max", self.emit("sub", self.constant(1), amount), self.constant(.0001))
            pigment = self.emit("mix", scalar("Melanin Redness"), self.constant((.506, .841, 1.653)),
                                self.constant((.343, .733, 1.924)))
            sigma = self.emit("sub", reflectance("Tint"), self.emit("mul", self.emit("ln", remaining), pigment))
        if node.model == "HUANG":
            weights = self.emit("combine", *(scalar(key) for key in ("R lobe", "TT lobe", "TRT lobe")))
            return sigma, roughness, scalar("Aspect Ratio"), scalar("IOR"), scalar("Offset"), weights
        return (sigma, roughness, radial,
                scalar("Coat"), scalar("IOR"), scalar("Offset"))

    def compose(self, node, path):
        """Preserve closure identity until the hit point and path state are known."""
        inputs = node.inputs

        def read(socket):
            return self.input(socket, path)

        def leaf(kind, *args):
            return Surface(self.emit("closure_" + kind, *args), kind == "emission")

        def add(a, b):
            return Surface(self.emit("closure_add", a.id, b.id), a.emission or b.emission)

        if node.type == "REROUTE":
            return read(inputs[0])
        if node.type == "HOLDOUT":
            return leaf("holdout")
        if node.type == "BSDF_RAY_PORTAL":
            try:
                position = read(inputs["Position"]) if inputs["Position"].is_linked else self.emit("position")
                return leaf("portal", read(inputs["Color"]), position, read(inputs["Direction"]))
            except ValueError as reason:
                raise ValueError("unsupported Ray Portal graph (%s)" % reason) from reason
        if node.type == "BSDF_TRANSPARENT":
            color = read(inputs["Color"])
            if self.material and not self.material.use_transparent_shadow:
                color = self.emit("mix", self.emit("shadow_ray"), color, self.constant((0, 0, 0)))
            return leaf("transparent", color)
        normal = (self.displaced_normal,) if getattr(self, "displaced_normal", None) else ()
        if "Normal" in inputs and inputs["Normal"].is_linked:
            try:
                normal = (read(inputs["Normal"]),)
            except ValueError as reason:
                raise ValueError("unsupported Normal on %s (%s)" % (node.name, reason)) from reason
        if node.type == "SCRIPT":
            kind = osl_subset.recognize(node)
            white = self.constant((1, 1, 1))
            if kind == "transparent":
                return leaf("transparent", white)
            if kind in {"translucent", "diffuse"}:
                return leaf(kind, white, *normal)
            if kind == "burley":
                return leaf(kind, read(inputs["Color"]), read(inputs["Roughness"]), *normal)
            if kind == "oren_nayar":
                return leaf(kind, white, read(inputs["Roughness"]), *normal)
            if kind == "microfacet":
                # OSL exposes alpha directly. The graph squares perceptual roughness.
                rough = self.constant(math.sqrt(inputs["AlphaX"].default_value))
                dist = inputs["Distribution"].default_value
                mode = inputs["Refract"].default_value
                if mode == 0:
                    return leaf("principled", white, self.constant(1), rough, *normal, "glossy", dist)
                closure = "refraction_" + dist if mode == 1 else ("glass" if dist == "ggx" else "glass_beckmann")
                return leaf(closure, white, read(inputs["IOR"]), rough, *normal)
            if kind == "reflection":
                return leaf("principled", white, self.constant(1), self.constant(0), *normal, "glossy", "ggx")
            if kind == "refraction":
                return leaf("refraction_ggx", white, read(inputs["IOR"]), self.constant(0), *normal)
            raise ValueError("expected a surface OSL closure")
        if node.type == "BSDF_HAIR":
            # Cycles follows the curve, or dPdv of a triangle, without a Tangent link.
            tangent = (read(inputs["Tangent"]),) if inputs["Tangent"].is_linked else ()
            return leaf("hair_" + node.component.lower(), read(inputs["Color"]), read(inputs["Offset"]),
                        read(inputs["RoughnessU"]), read(inputs["RoughnessV"]), *tangent)
        if node.type == "BSDF_HAIR_PRINCIPLED":
            try:
                params = self.principled_hair(node, path)
            except ValueError as reason:
                raise ValueError("%s (%s): %s" % (node.name, node.model, reason)) from reason
            if (node.model == "HUANG" and self.curve_keys and
                    (inputs["Aspect Ratio"].is_linked or inputs["Aspect Ratio"].default_value != 1)):
                # The ellipse projects to less than the full circular ribbon.
                # Mix in a transparent closure outside that projection, including on shadow rays.
                def dot(a, b):
                    return self.sum_components(self.emit("mul", a, b))

                def square(a):
                    return self.emit("mul", a, a)

                axis = self.unit_vector(self.emit("attribute", self.strand_slot("axis")))

                def project(v):
                    return self.unit_vector(self.emit("sub", v, self.emit("mul", axis, dot(v, axis))))

                major = project(self.emit("attribute", self.strand_slot("major")))
                view = project(self.emit("incoming"))
                b = self.emit("clamp", params[2], self.constant(.001), self.constant(1000))
                b = self.emit("min", b, self.emit("div", self.constant(1), b))
                e2 = self.emit("sub", self.constant(1), square(b))
                margin = self.emit("sub", square(dot(view, self.emit("normal"))),
                                   self.emit("mul", e2, square(dot(view, major))))
                inside = self.emit("ceil", self.emit("max", margin, self.constant(0)))
                hair = leaf("hair_huang", *params, major)
                # With no active lobe Cycles skips Huang setup entirely.
                active = self.sum_components(self.emit("max", params[5], self.constant(0)))
                enabled = self.emit("ceil", self.emit("min", active, self.constant(1)))
                inside = self.emit("mix", enabled, self.constant(1), inside)
                clear = leaf("transparent", self.constant((1, 1, 1)))
                return Surface(self.emit("closure_mix", inside, clear.id, hair.id), False)
            return leaf("hair_" + node.model.lower(), *params)
        if node.type == "BSDF_TRANSLUCENT":
            return leaf("translucent", read(inputs["Color"]), *normal)
        if node.type == "BSDF_TOON":
            return leaf("toon_glossy" if node.component == "GLOSSY" else "toon", read(inputs["Color"]), read(inputs["Size"]), read(inputs["Smooth"]), *normal)
        if node.type == "BSDF_REFRACTION" and node.distribution in {"BECKMANN", "GGX"}:
            return leaf("refraction_" + node.distribution.lower(), read(inputs["Color"]), read(inputs["IOR"]), read(inputs["Roughness"]), *normal)
        if node.type == "BSDF_DIFFUSE":
            if inputs["Roughness"].is_linked or inputs["Roughness"].default_value != 0:
                # kernel/svm/closure.h: a nonzero Roughness selects the Oren-Nayar closure.
                try:
                    roughness = read(inputs["Roughness"])
                except ValueError as reason:
                    raise ValueError("unsupported Diffuse Roughness (%s)" % reason) from reason
                return leaf("oren_nayar", read(inputs["Color"]), roughness, *normal)
            return leaf("diffuse", read(inputs["Color"]), *normal)
        def active(name, default=0):
            return name in inputs and (inputs[name].is_linked or inputs[name].default_value != default)

        def mix(factor, a, b):
            return Surface(self.emit("closure_mix", factor, a.id, b.id), a.emission or b.emission)

        def tangent_axis():
            tangent = inputs["Tangent"]
            # Cycles uses the radial tangent from Generated coordinates by
            # default. A UV tangent is requested explicitly by a Tangent node.
            return read(tangent) if tangent.is_linked else self.radial_tangent("Z")

        def film():
            if active("Thin Film Thickness"):
                return ("film", read(inputs["Thin Film Thickness"]), read(inputs["Thin Film IOR"]), read(inputs["IOR"]))
            return ()

        def optics(amount, rotation):
            dispersive = active("Transmission Dispersion Scale")
            if not (dispersive or active("Thin Film Thickness") or active(amount)):
                return ()
            inv_abbe = (self.emit("div", self.saturate(read(inputs["Transmission Dispersion Scale"])),
                                  self.emit("max", read(inputs["Transmission Dispersion Abbe Number"]), self.constant(0))) if dispersive else self.constant(0))
            direction = tangent_axis() if active(amount) else self.constant((0, 0, 0))
            return ("optics", read(inputs["Thin Film Thickness"]), read(inputs["Thin Film IOR"]), inv_abbe,
                    read(inputs[amount]), read(inputs[rotation]), direction)

        multi = "_multi" if getattr(node, "distribution", None) == "MULTI_GGX" else ""
        medium = "_medium" if cycles_volume(self.material) else ""
        if medium:
            self.per_instance = True
        if node.type == "BSDF_GLASS":
            rough = inputs["Roughness"]
            if node.distribution not in {"GGX", "MULTI_GGX", "BECKMANN"}:
                raise ValueError("%s requires GGX for rough mixed glass" % node.name)
            distribution = "_beckmann" if node.distribution == "BECKMANN" else multi
            return leaf("glass" + distribution + medium, read(inputs["Color"]), read(inputs["IOR"]), read(rough), *normal,
                        *optics("Anisotropy", "Rotation"))
        if node.type == "BSDF_METALLIC":
            physical = node.fresnel_type != "F82"
            if physical:
                eta, k = read(inputs["IOR"]), read(inputs["Extinction"])
                kk = self.emit("mul", k, k)
                def power(op):
                    v = self.emit(op, eta, self.constant(1))
                    return self.emit("add", self.emit("mul", v, v), kk)
                base = self.emit("div", power("sub"), power("add"))
            else:
                edge = inputs["Edge Tint"]
                base = read(inputs["Base Color"])
            rough = read(inputs["Roughness"])
            optics = ("conductor", node.distribution.lower(), eta, k) if physical else (
                ("beckmann",) if node.distribution == "BECKMANN" else ())
            if not physical and (edge.is_linked or min(edge.default_value[:3]) < 1):
                optics = ("f82", node.distribution.lower(), read(edge))
            if active("Thin Film Thickness"):
                optics += ("film", read(inputs["Thin Film Thickness"]), read(inputs["Thin Film IOR"]), self.constant(1))
            if active("Anisotropy"):
                return leaf("anisotropic" + multi, base, self.constant(1), rough,
                            read(inputs["Anisotropy"]), read(inputs["Rotation"]), tangent_axis(), *normal, *optics)
            return leaf("principled" + multi, base, self.constant(1), rough, *normal, *optics)
        if node.type == "BSDF_GLOSSY":
            if node.distribution not in {"GGX", "MULTI_GGX", "BECKMANN", "ASHIKHMIN_SHIRLEY"}:
                raise ValueError("unsupported Glossy distribution " + node.distribution)
            # Glossy has constant reflectance, independent of the half angle.
            params = (read(inputs["Color"]), self.constant(1), read(inputs["Roughness"]))
            flags = ("glossy", node.distribution.lower())
            if active("Anisotropy"):
                return leaf("anisotropic" + multi, *params, read(inputs["Anisotropy"]),
                            read(inputs["Rotation"]), tangent_axis(), *normal, *flags)
            return leaf("principled" + multi, *params, *normal, *flags)
        if node.type == "BSDF_SHEEN":
            return leaf("sheen", leaf("empty").id, read(inputs["Color"]), self.constant(1),
                        read(inputs["Roughness"]), *normal)
        def subsurface(base, prefix, method):
            scale = read(inputs[prefix + "Scale"])
            walk = ()
            if method in {"BURLEY", "RANDOM_WALK_LEGACY"}:
                scale = self.emit("mul", scale, self.constant(.25 / math.pi))
            if method != "BURLEY":
                mode = {"RANDOM_WALK": "walk", "RANDOM_WALK_SKIN": "skin",
                        "RANDOM_WALK_LEGACY": "legacy"}.get(method)
                if not mode:
                    raise ValueError("unknown subsurface method " + method)
                ior = read(inputs[prefix + "IOR" if mode == "skin" else "IOR"])
                roughness = read(inputs["Roughness"])
                if not prefix:
                    # The standalone socket specifies microfacet alpha directly.
                    roughness = self.emit("sqrt", roughness)
                walk = (mode, read(inputs[prefix + "Anisotropy"]), ior, roughness)
            return leaf("subsurface", base, scale, read(inputs[prefix + "Radius"]), *walk, *normal)

        if node.type == "SUBSURFACE_SCATTERING":
            return subsurface(read(inputs["Color"]), "", node.falloff)
        if node.type == "BSDF_PRINCIPLED":
            thin = active("Thin Wall")
            if thin and (inputs["Thin Wall"].is_linked or medium or active("Anisotropic") or
                         active("Transmission Dispersion Scale") or active("Subsurface Weight")):
                raise ValueError("Thin Wall needs a constant switch, isotropic transmission and no volume or SSS")
            rough_diffuse = active("Diffuse Roughness")
            base, metallic, rough = (read(inputs[k]) for k in ("Base Color", "Metallic", "Roughness"))
            level = inputs["Specular IOR Level"]
            custom = custom_specular(node)
            diffuse = "diffuse_weight" if inputs["Base Color"].is_linked else "diffuse"
            def diffuse_lobe():
                if rough_diffuse:
                    return leaf("oren_nayar", base, read(inputs["Diffuse Roughness"]), *normal)
                return leaf(diffuse, base, *normal)

            def dielectric(child):
                eta = read(inputs["IOR"])
                one = self.constant(1)
                f = self.emit("div", self.emit("sub", eta, one), self.emit("add", eta, one))
                f = self.emit("mul", f, self.emit("sqrt", self.emit("mul", self.constant(2), read(level))))
                f = self.emit("min", self.constant(.999), self.emit("max", f, self.constant(0)))
                eta = self.emit("div", self.emit("add", one, f), self.emit("sub", one, f))
                return leaf("specular", child.id, read(inputs["Specular Tint"]), one, rough, eta, *normal)
            # Separate the conductor before transmission and diffusion.
            # They replace only the dielectric portion of the base layer.
            separate = (active("Transmission Weight") or active("Subsurface Weight") or
                        level.default_value == 0 or custom or rough_diffuse)
            def opaque(m):
                tint = inputs["Specular Tint"]
                edge = (("f82", node.distribution.lower(), read(tint))
                        if tint.is_linked or min(tint.default_value[:3]) < 1 else ())
                if active("Anisotropic"):
                    return leaf("anisotropic" + multi, base, m, rough, read(inputs["Anisotropic"]),
                                read(inputs["Anisotropic Rotation"]), tangent_axis(), *normal, *edge, *film())
                return leaf("principled" + multi, base, m, rough, *normal, *edge, *film())
            if separate:
                if active("Subsurface Weight"):
                    sss = subsurface(base, "Subsurface ", node.subsurface_method)
                    result = mix(read(inputs["Subsurface Weight"]), diffuse_lobe(), sss)
                    if custom:
                        result = dielectric(result)
                    elif level.default_value:
                        result = leaf("coat", result.id, self.constant((1, 1, 1)), self.constant(1), rough,
                                      read(inputs["IOR"]), *normal)
                elif custom or (rough_diffuse and level.default_value):
                    result = dielectric(diffuse_lobe())
                else:
                    result = diffuse_lobe() if not level.default_value else opaque(self.constant(0))
                if active("Transmission Weight"):
                    if thin:
                        glass = leaf("sheet", base, read(inputs["IOR"]), rough, read(inputs["Specular Tint"]),
                                     read(inputs["Thin Film Thickness"]), read(inputs["Thin Film IOR"]), *normal)
                    else:
                        glass = leaf("transmission" + medium, base, read(inputs["IOR"]), rough, *normal,
                                     *optics("Anisotropic", "Anisotropic Rotation"))
                    result = mix(read(inputs["Transmission Weight"]), result, glass)
                if active("Metallic"):
                    result = mix(metallic, result, opaque(self.constant(1)))
            else:
                result = opaque(metallic)
            if emits(node):
                result = add(result, leaf("emission", read(inputs["Emission Color"]), read(inputs["Emission Strength"])))
            if active("Coat Weight"):
                coat_normal = (read(inputs["Coat Normal"]),) if inputs["Coat Normal"].is_linked else ()
                result = Surface(self.emit("closure_coat", result.id, read(inputs["Coat Tint"]),
                    read(inputs["Coat Weight"]), read(inputs["Coat Roughness"]), read(inputs["Coat IOR"]),
                    *coat_normal), result.emission)
            if active("Sheen Weight"):
                result = Surface(self.emit("closure_sheen", result.id, read(inputs["Sheen Tint"]),
                    read(inputs["Sheen Weight"]), read(inputs["Sheen Roughness"]), *normal), result.emission)
            if active("Alpha", 1):
                result = mix(read(inputs["Alpha"]), leaf("transparent", self.constant((1, 1, 1))), result)
            return result
        if node.type == "EMISSION":
            # POINT/FLOAT_COLOR can contain signed data (e.g. local positions).
            # Cycles preserves these channels even on an explicit emission node.
            source = self.source(inputs["Color"])
            if emits(node) and ((self.ob and self.ob.type == "POINTCLOUD") or
                                (source and source.type == "VECTOR")):
                radiance = self.emit("mul", read(inputs["Color"]), read(inputs["Strength"]))
                return Surface(self.emit("closure_radiance", radiance), True)
            return leaf("emission", read(inputs["Color"]), read(inputs["Strength"])) if emits(node) else leaf("empty")
        if node.type == "MIX_SHADER":
            branch = selected_branch(node)
            if branch is not None:
                return read(branch)
            a, b = read(inputs[1]), read(inputs[2])
            if isinstance(a.id, str) and a == b:
                return a
            return Surface(self.emit("closure_mix", read(inputs[0]), a.id, b.id), a.emission or b.emission)
        if node.type == "ADD_SHADER":
            return add(read(inputs[0]), read(inputs[1]))
        raise ValueError("unsupported closure %s (%s)" % (node.name, node.bl_idname))

    def source(self, socket):
        # Blender disconnects muted links and dangling reroutes. Muted nodes
        # forward their internal link, when present, to the receiving socket.
        seen = set()
        while socket and socket.is_linked:
            if socket in seen:
                raise ValueError("cycle at %s" % socket.node.name)
            seen.add(socket)
            link = socket.links[0]
            if link.is_muted:
                return None
            if not link.is_valid and link.from_node.type not in self.eevee_only:
                raise ValueError("inactive shader link")
            source = link.from_socket
            node = source.node
            if node.type == "REROUTE":
                socket = node.inputs[0]
            elif node.mute:
                socket = next((l.from_socket for l in node.internal_links if l.to_socket == source), None)
            elif node.type in self.eevee_only:
                print("export_blender: Cycles leaves %s.%s disconnected (%s is Eevee-only)" %
                      (socket.node.name, socket.name, node.bl_idname), file=sys.stderr)
                return None
            else:
                return source
        return None

    def input(self, socket, path):
        # Blender rejects non-menu links into a menu selector at validation
        # time. Its authored selector still determines the active branch.
        if socket.type == "MENU" and socket.is_linked and not socket.links[0].is_valid:
            return socket.default_value
        source = self.source(socket)
        if socket.type == "CLOSURE":
            if source is None:
                return None
            if source.type != socket.type:
                raise ValueError("invalid closure definition")
            return self.output(source, path)
        if socket.type in {"BUNDLE", "MENU", "STRING"}:
            if source is None or source.type != socket.type:
                return {} if socket.type == "BUNDLE" else socket.default_value
            return self.output(source, path)
        if socket.type == "SHADER":
            if source is None:
                return Surface(self.emit("closure_empty"))
            value = self.output(source, path)
            if source.type == "SHADER":
                return value
            if source.type in {"VALUE", "INT", "BOOLEAN"}:
                value = self.emit("combine", value, value, value)
            elif source.type not in {"RGBA", "VECTOR"}:
                raise ValueError("unsupported %s to Shader conversion" % source.type)
            # Cycles inserts an emission closure at a numeric surface socket.
            return Surface(self.emit("closure_radiance", value), True)
        if source is None:
            if socket.type == "INT":
                return self.emit("integer", str(socket.default_value))
            return self.constant(socket.default_value)
        value = self.output(source, path)
        if source.type in {"VALUE", "INT", "BOOLEAN"} and socket.type in {"RGBA", "VECTOR"}:
            return self.emit("combine", value, value, value)
        if socket.type in {"VALUE", "INT", "BOOLEAN"}:
            if source.type == "RGBA":
                value = self.sum_components(self.emit("mul", value, self.constant((.2126, .7152, .0722))))
            elif source.type == "VECTOR":
                value = self.emit("div", self.sum_components(value), self.constant(3))
            if socket.type == "BOOLEAN" and source.type != "BOOLEAN":
                return self.emit("ceil", self.saturate(value))
            if socket.type == "INT" and source.type not in {"INT", "BOOLEAN"}:
                return self.emit("add", self.emit("floor", self.emit("max", value, self.constant(0))),
                                 self.emit("ceil", self.emit("min", value, self.constant(0))))
        return value

    def output(self, socket, path):
        # A socket in a shared tree can depend on every enclosing group's inputs.
        key = (self.scope[0], path, socket)
        if key in self.outputs:
            return self.outputs[key]
        if key in self.visiting:
            raise ValueError("cycle at %s" % socket.node.name)
        if len(self.visiting) - self.call_depth >= 128:
            raise ValueError("shader graph exceeds 128 nested links")
        # Nested groups can expand exponentially even when expressions coincide.
        if not self.remaining:
            raise ValueError("shader graph exceeds 4096 expanded outputs")
        self.remaining -= 1
        if not socket.enabled:
            raise ValueError("inactive output %s.%s" % (socket.node.name, socket.name))
        self.visiting.add(key)
        try:
            if socket.node.type in {"REPEAT_INPUT", "NodeClosureInput"}:
                try:
                    result = self.scope[1][path, socket]
                except KeyError:
                    raise ValueError("unbound zone input " + socket.name)
            elif socket.node.type == "REPEAT_OUTPUT":
                result = self.repeat(socket, path)
            elif socket.node.type == "NodeClosureOutput":
                result = (socket.node, path, self.scope)
            elif socket.node.type == "NodeEvaluateClosure":
                result = self.call_closure(socket, path)
            elif socket.node.type in {"INDEX_SWITCH", "MENU_SWITCH", "SWITCH", "NodeEnableOutput",
                                    "NodeCombineBundle", "NodeJoinBundle", "NodeSeparateBundle"}:
                result = self.route(socket.node, socket, path)
            elif socket.type == "SHADER" and socket.node.type not in {"GROUP", "GROUP_INPUT"}:
                result = self.compose(socket.node, path)
            else:
                result = self.lower(socket.node, socket, path)
            self.outputs[key] = result
            return result
        finally:
            self.visiting.remove(key)

    def scoped_input(self, socket, path, scope):
        previous = self.scope
        self.scope = scope
        try:
            return self.input(socket, path)
        finally:
            self.scope = previous

    @staticmethod
    def zone_input(end, kind):
        start = next((n for n in end.id_data.nodes if n.type == kind and n.paired_output == end), None)
        if start is None:
            raise ValueError("missing paired input for " + end.name)
        return start

    def repeat(self, socket, path):
        end = socket.node
        start = self.zone_input(end, "REPEAT_INPUT")
        # Cycles requires a compile-time iteration count. Keep the carried
        # values in the target domain (including closures and lazy bundles).
        evaluator = self if isinstance(self, EvaluatedGraph) else EvaluatedGraph()
        iterations = start.inputs["Iterations"]
        source = self.source(iterations)
        if source and source.node.type in {"AMBIENT_OCCLUSION", "LIGHT_PATH", "NEW_GEOMETRY"}:
            # Blender shader_nodes_inline.cc reports a dynamic count and
            # forwards the initial values, even for a forced unroll.
            print("export_blender: %s: Iterations input has to be a constant value. "
                  "Cycles uses zero iterations." % start.name, file=sys.stderr)
            return self.input(next(s for s in start.inputs if s.identifier == socket.identifier), path)
        if source and source.node.type in {"NodeClosureInput", "REPEAT_INPUT"}:
            count = self.static_integer(iterations, path)
        else:
            count = evaluator.static_integer(iterations, path)
        count = max(0, count)
        if count > self.remaining:
            raise ValueError("Repeat exceeds shader expansion limit")
        items = [s for s in end.inputs if s.identifier != "__extend__"]
        initial = {s.identifier: s for s in start.inputs}
        values = {s.identifier: self.input(initial[s.identifier], path) for s in items}
        for index in range(count):
            bindings = self.scope[1].copy()
            for output in start.outputs:
                if output.identifier == "Iteration":
                    bindings[path, output] = self.constant(index)
                elif output.identifier in values:
                    bindings[path, output] = values[output.identifier]
            scope = (object(), bindings)
            values = {s.identifier: self.scoped_input(s, path, scope) for s in items}
        return values[socket.identifier]

    def scalar_literal(self, value):
        if isinstance(self, EvaluatedGraph):
            return value.item() if value.size == 1 else None
        for (op, *args), name in self.nodes.items():
            if name == value:
                if op == "integer":
                    return int(args[0])
                if op == "value":
                    return float(args[0])
                break
        return None

    def static_integer(self, socket, path):
        value = self.scalar_literal(self.input(socket, path))
        if value is None or not math.isfinite(value):
            raise ValueError("nonuniform " + socket.name)
        return int(value)

    def empty_socket(self, socket):
        if socket.type == "SHADER":
            return Surface(self.emit("closure_empty"))
        if socket.type == "BUNDLE":
            return {}
        if socket.type == "CLOSURE":
            return None
        if socket.type in {"MENU", "STRING"}:
            return ""
        return self.constant((0, 0, 0) if socket.type in {"VECTOR", "RGBA"} else 0)

    def call_closure(self, socket, path):
        call = socket.node
        closure = self.input(call.inputs[0], path)
        if closure is None:
            # A null closure follows the muted node's internal links.
            for link in call.internal_links:
                if link.to_socket == socket:
                    return self.input(link.from_socket, path)
            return self.empty_socket(socket)
        if self.call_depth + len(path) >= bpy.context.preferences.system.nodes_stack_limit:
            print("export_blender: %s: Nodes stack limit reached (too many levels of nested nodes)" %
                  call.name, file=sys.stderr)
            return self.empty_socket(socket)
        end, definition, captured = closure
        start = self.zone_input(end, "NodeClosureInput")
        bindings = captured[1].copy()
        for output in start.outputs:
            if output.is_linked:
                # Input zero is the callee. A parameter can itself be named Closure.
                argument = next((s for s in list(call.inputs)[1:] if s.name == output.name), None)
                if argument is None or argument.type != output.type:
                    raise ValueError("unmatched closure argument " + output.name)
                bindings[definition, output] = self.input(argument, path)
        result = end.inputs.get(socket.name)
        if result is None or result.type != socket.type:
            raise ValueError("unmatched closure result " + socket.name)
        self.call_depth += 1
        try:
            return self.scoped_input(result, definition, (object(), bindings))
        finally:
            self.call_depth -= 1

    def route(self, node, socket, path):
        """Inline typed routing nodes. Keep bundle fields lazy in their defining group."""
        kind = node.type
        inputs = [s for s in node.inputs if s.enabled and s.identifier != "__extend__"]

        def read(s):
            return self.input(s, path)

        def empty():
            return self.empty_socket(socket)

        def choose(factor, off, on):
            if socket.type == "SHADER":
                return Surface(self.emit("closure_mix", factor, off.id, on.id), off.emission or on.emission)
            if socket.type in {"BUNDLE", "MENU"}:
                raise ValueError("dynamic " + socket.type + " switch")
            if socket.type == "INT" and not isinstance(self, EvaluatedGraph):
                # Switch factors are Boolean. Select in wrapping integer lanes
                # so neither an unmatched zero nor a large input loses bits.
                delta = self.emit("int_subtract", on, off)
                return self.emit("int_add", off, self.emit("int_multiply", factor, delta))
            return self.emit("mix", factor, off, on)

        if kind == "NodeCombineBundle":
            return {s.name: (s, path, self.scope) for s in inputs}
        if kind == "NodeJoinBundle":
            result = {}
            for link in sorted(inputs[0].links, key=lambda l: l.multi_input_sort_id):
                if link.is_valid and not link.is_muted:
                    result.update(self.output(link.from_socket, path))
            return result
        if kind == "NodeSeparateBundle":
            field = read(inputs[0]).get(socket.name)
            if not field:
                return empty()
            source, defining_path, scope = field
            if source.type != socket.type:
                raise ValueError("bundle field type mismatch " + socket.name)
            return self.scoped_input(source, defining_path, scope)

        control, *values = inputs
        if kind == "MENU_SWITCH":
            selected = read(control)
            if socket.identifier != "Output":
                return self.constant(float(socket.name == selected))
            for v in values:
                if v.name == selected:
                    return read(v)
            return empty()
        if kind in {"SWITCH", "NodeEnableOutput"}:
            if not control.is_linked:
                return read(values[-1]) if control.default_value else (read(values[0]) if kind == "SWITCH" else empty())
            factor = read(control)
            literal = self.scalar_literal(factor)
            if literal is not None:
                return read(values[-1]) if literal else (read(values[0]) if kind == "SWITCH" else empty())
            return choose(factor, read(values[0]) if kind == "SWITCH" else empty(), read(values[-1]))
        if not control.is_linked:
            i = control.default_value
            return read(values[i]) if 0 <= i < len(values) else empty()
        # Each comparison has a binary result after conversion to integer.
        # The unmatched branch is the socket type's default.
        index = read(control)
        literal = self.scalar_literal(index)
        if literal is not None:
            i = int(literal)
            return read(values[i]) if 0 <= i < len(values) else empty()
        result = empty()
        for i, value in enumerate(values):
            delta = self.emit("sub", index, self.constant(i))
            different = self.saturate(self.emit("mul", delta, delta))
            result = choose(different, read(value), result)
        return result

    def group_input(self, node, socket, path):
        # Interface names need not be unique. Identifiers pair sockets across the boundary.
        for target in node.inputs:
            if target.identifier == socket.identifier and target.enabled and target.type == socket.type:
                if target.type not in {"VALUE", "INT", "BOOLEAN", "VECTOR", "RGBA", "SHADER", "BUNDLE", "MENU", "STRING", "CLOSURE"}:
                    raise ValueError("unsupported group socket %s (%s)" % (socket.name, socket.type))
                return self.input(target, path)
        raise ValueError("missing group socket %s.%s" % (node.name, socket.name))

    def mapping(self, node, read):
        mode, inputs = node.vector_type, node.inputs
        if not self.whole_program and mode == "NORMAL":
            raise ValueError("unsupported Mapping type NORMAL in property binding")
        if not self.whole_program and inputs["Rotation"].is_linked:
            raise ValueError("unsupported linked Mapping Rotation in property binding")
        if mode not in {"POINT", "VECTOR", "TEXTURE", "NORMAL"}:
            raise ValueError("unsupported Mapping type %s" % mode)
        vector = read(inputs["Vector"])
        scale = read(inputs["Scale"])
        location = read(inputs["Location"]) if mode in {"TEXTURE", "POINT"} else None
        if inputs["Rotation"].is_linked:
            rotation = read(inputs["Rotation"])
            axes = list(zip("xyz", ((1, 0, 0), (0, 1, 0), (0, 0, 1))))
            if mode == "TEXTURE":
                vector = self.emit("sub", vector, location)
                axes.reverse()
            else:
                vector = self.emit("div" if mode == "NORMAL" else "mul", vector, scale)
            for key, axis in axes:
                angle = self.emit(key, rotation)
                if mode == "TEXTURE":
                    angle = self.emit("mul", angle, self.constant(-1))
                vector = self.emit("rotate", "0", vector, self.constant((0, 0, 0)), self.constant(axis), angle)
            if mode == "TEXTURE":
                return self.emit("div", vector, scale)
            if mode == "POINT":
                return self.emit("add", vector, location)
            return self.unit_vector(vector) if mode == "NORMAL" else vector
        return self.mapping_transform(vector, mode, scale, inputs["Rotation"].default_value, location)

    def embedded_mapping(self, node, vector):
        if default_mapping(node):
            return vector
        m = node.texture_mapping
        if m.mapping != "FLAT" or m.vector_type not in {"TEXTURE", "VECTOR", "POINT", "NORMAL"}:
            raise ValueError("unsupported %s mapping" % node.bl_label)
        # Blender 5.3 get_tex_mapping transfers the projection axes but does
        # not copy TexMapping's min/max switches to Cycles.
        axes = m.mapping_x, m.mapping_y, m.mapping_z
        if axes != ("X", "Y", "Z"):
            vector = self.emit("combine", *(self.constant(0) if axis == "NONE" else
                                            self.emit(axis.lower(), vector) for axis in axes))
        location = self.constant(m.translation) if m.vector_type in {"POINT", "TEXTURE"} else None
        scale = tuple(m.scale)
        if m.vector_type in {"NORMAL", "TEXTURE"}:
            scale = tuple(math.copysign(max(abs(x), 1e-5), x) for x in scale)
        return self.mapping_transform(vector, m.vector_type, self.constant(scale), m.rotation, location)

    def mapping_transform(self, vector, mode, scale, angles, location):
        if mode == "TEXTURE":
            vector = self.emit("sub", vector, location)
        else:
            vector = self.emit("div" if mode == "NORMAL" else "mul", vector, scale)
        if any(angles):
            rotation = Euler(angles, "XYZ").to_matrix()
            # Multiply by columns. Texture coordinates use the inverse rotation.
            columns = rotation.row if mode == "TEXTURE" else rotation.col
            x, y, z = (self.emit("mul", self.emit(axis, vector), self.constant(column))
                       for axis, column in zip("xyz", columns))
            vector = self.emit("add", self.emit("add", x, y), z)
        if mode == "TEXTURE":
            return self.emit("div", vector, scale)
        if mode == "POINT":
            return self.emit("add", vector, location)
        return self.unit_vector(vector) if mode == "NORMAL" else vector

    def smooth(self, t, smoother=False):
        # Hermite interpolation on a saturated scalar or vector.
        mul = lambda a, b: self.emit("mul", a, b)
        square = mul(t, t)
        if smoother:
            k = self.emit("sub", mul(t, self.constant(6)), self.constant(15))
            return mul(mul(square, t), self.emit("add", mul(t, k), self.constant(10)))
        return mul(square, self.emit("sub", self.constant(3), mul(t, self.constant(2))))

    def blend_color(self, mode, t, a, b):
        """Lower Cycles Mix Color to ordinary scalar and RGB instructions."""
        emit, const = self.emit, self.constant
        zero, one, two = const(0), const(1), const(2)

        def inv(x):
            return emit("sub", one, x)

        def positive(x):
            return emit("ceil", self.saturate(x))

        def select(mask, off, on):
            return emit("add", emit("mul", inv(mask), off), emit("mul", mask, on))

        def absolute(x):
            return emit("max", x, emit("sub", zero, x))

        if mode in {"ADD", "SUBTRACT", "MULTIPLY"}:
            target = emit(self.arithmetic[mode], a, b)
        elif mode == "DIVIDE":
            target = select(positive(absolute(b)), a, emit("div", a, b))
        elif mode in {"LIGHTEN", "DARKEN"}:
            target = emit("max" if mode == "LIGHTEN" else "min", a, b)
        elif mode == "DIFFERENCE":
            target = absolute(emit("sub", a, b))
        elif mode == "EXCLUSION":
            target = emit("sub", emit("add", a, b), emit("mul", two, emit("mul", a, b)))
            return emit("max", zero, emit("mix", t, a, target))
        elif mode == "LINEAR_LIGHT":
            target = emit("add", a, emit("sub", emit("mul", two, b), one))
        elif mode == "OVERLAY":
            low = emit("mul", two, emit("mul", a, b))
            high = inv(emit("mul", two, emit("mul", inv(a), inv(b))))
            target = select(positive(emit("sub", const(.5), a)), high, low)
        elif mode in {"SCREEN", "SOFT_LIGHT"}:
            target = inv(emit("mul", inv(a), inv(b)))
            if mode == "SOFT_LIGHT":
                target = emit("mul", a, emit("add", emit("mul", inv(a), b), target))
        elif mode == "BURN":
            den = emit("add", inv(t), emit("mul", t, b))
            return emit("mul", positive(den), self.saturate(inv(emit("div", inv(a), den))))
        elif mode == "DODGE":
            den = inv(emit("mul", t, b))
            result = select(positive(den), one, emit("min", one, emit("div", a, den)))
            return emit("mul", positive(absolute(a)), result)
        elif mode in {"HUE", "COLOR", "SATURATION", "VALUE"}:
            def hsv(rgb):
                v = emit("rgb_to_hsv", "0", rgb)
                return [emit(k, v) for k in "xyz"]

            h, s, v = hsv(a)
            h2, s2, v2 = hsv(b)
            if mode in {"HUE", "COLOR"}:
                t = emit("mul", t, positive(absolute(s2)))
                target = emit("hsv_to_rgb", "0", emit("combine", h2, s if mode == "HUE" else s2, v))
            else:
                if mode == "SATURATION":
                    s = emit("mix", emit("mul", t, positive(absolute(s))), s, s2)
                else:
                    v = emit("mix", t, v, v2)
                return emit("hsv_to_rgb", "0", emit("combine", h, s, v))
        else:
            raise ValueError("unsupported Mix blend mode %s" % mode)
        return emit("mix", t, a, target)

    def map_range(self, node, inputs, read):
        mode = node.interpolation_type
        if mode not in {"LINEAR", "STEPPED", "SMOOTHSTEP", "SMOOTHERSTEP"}:
            raise ValueError("unsupported Map Range interpolation %s" % mode)
        x, a, b, lo, hi = map(read, inputs[:5])
        t = self.emit("div", self.emit("sub", x, a), self.emit("sub", b, a))
        if mode == "STEPPED":
            steps = read(inputs[5])
            scaled = self.emit("mul", t, self.emit("add", steps, self.constant(1)))
            t = self.emit("div", self.emit("floor", scaled), self.emit("max", steps, self.constant(0)))
        if node.clamp or mode in {"SMOOTHSTEP", "SMOOTHERSTEP"}:
            t = self.saturate(t)
        if mode in {"SMOOTHSTEP", "SMOOTHERSTEP"}:
            t = self.smooth(t, mode == "SMOOTHERSTEP")
        return self.emit("add", lo, self.emit("mul", t, self.emit("sub", hi, lo)))

    def working_rgb(self, rgb):
        # Scene-linear Rec.709 to the built-in scene primaries (AP1 uses
        # the D65 to D60 chromatic adaptation of the bundled OCIO config).
        matrices = {
            "lin_ap1_scene": ((.613097, .070194, .020616), (.339523, .916354, .109570),
                              (.047380, .013452, .869815)),
            "lin_rec2020_scene": ((.627404, .069097, .016391), (.329283, .919540, .088013),
                                  (.043313, .011362, .895595)),
        }
        columns = matrices.get(bpy.data.colorspace.working_space_interop_id) if bpy else None
        if not columns:
            return rgb
        x, y, z = (self.emit("mul", self.emit(axis, rgb), self.constant(column))
                   for axis, column in zip("xyz", columns))
        return self.emit("add", self.emit("add", x, y), z)

    def wavelength(self, nm):
        import numpy as np
        key = ("cie1931",)
        if key not in self.images:
            # Interpolate the signed linear response before gamut clipping.
            xyz = np.asarray(CIE_1931)
            rgb = xyz @ np.array([[3.240454, -.969266, .055643],
                                  [-1.537139, 1.876011, -.204026],
                                  [-.498531, .041556, 1.057225]]) / 2.52
            pixels = ((rgb + 1) / 3)[None].astype(">f4")
            self.images[key] = ("t%d" % len(self.images), ("linear", pixels))
        u = self.emit("div", self.emit("sub", nm, self.constant(377.5)), self.constant(405))
        uv = self.emit("combine", u, self.constant(.5), self.constant(0))
        sample = self.emit("image", self.images[key][0], "linear_extend", uv)
        rgb = self.working_rgb(self.emit("sub", self.emit("mul", sample, self.constant(3)), self.constant(1)))
        # The upper endpoint is exclusive. Outside the visible range
        # the color is black, regardless of the texture extension mode.
        zero = self.constant(0)
        inside = self.emit("ceil", self.saturate(self.emit("sub", self.constant(780), nm)))
        below = self.emit("ceil", self.saturate(self.emit("sub", self.constant(380), nm)))
        return self.emit("mul", self.emit("max", rgb, zero), self.emit("sub", inside, below))

    def color_ramp(self, node, socket, read):
        ramp = node.color_ramp
        if ((ramp.color_mode in {"HSV", "HSL"} and ramp.interpolation == "LINEAR")
                or (ramp.color_mode == "RGB" and ramp.interpolation == "CARDINAL")):
            # Blender evaluates non-RGB and cardinal bands via a table. Reuse the graph
            # texture sampler so all devices see the same hue wrapping and stops.
            import numpy as np
            stops = list(ramp.elements)
            if any(a.position >= b.position for a, b in zip(stops, stops[1:])):
                raise ValueError("unsupported coincident Color Ramp stops")
            key = (node, socket.identifier)
            size = 257
            if key not in self.images:
                values = np.array([ramp.evaluate(i/(size-1))[:] for i in range(size)])
                rgb = values[:, :3] if socket.identifier != "Alpha" else values[:, [3, 3, 3]]
                if not np.isfinite(rgb).all() or rgb.min() < -1e-6 or rgb.max() > 1.000001:
                    raise ValueError("Color Ramp outside texture range")
                self.images[key] = ("t%d" % len(self.images), ("linear", rgb.clip(0,1)[None].astype(">f4")))
            x = self.saturate(read(node.inputs["Fac"]))
            u = self.emit("add", self.emit("mul", x, self.constant((size-1)/size)), self.constant(.5/size))
            uv = self.emit("combine", u, self.constant(.5), self.constant(0))
            value = self.emit("image", self.images[key][0], "linear_extend", uv)
            return self.emit("x", value) if socket.identifier == "Alpha" else value
        if ramp.color_mode != "RGB" or ramp.interpolation not in {"LINEAR", "EASE", "CONSTANT"}:
            raise ValueError("unsupported Color Ramp %s %s" % (ramp.color_mode, ramp.interpolation))
        stops = list(ramp.elements)
        if any(a.position >= b.position for a, b in zip(stops, stops[1:])):
            raise ValueError("unsupported coincident Color Ramp stops")

        def color(stop):
            return self.constant(stop.color[3] if socket.identifier == "Alpha" else stop.color)

        x = read(node.inputs["Fac"])
        if ramp.interpolation == "CONSTANT":
            # Cycles reads a Constant ramp from its RAMP_TABLE_SIZE table, so each step lands on the next
            # multiple of 1/256 at or above its stop (measured against pinned Cycles, tests/cycles_live.py).
            x = self.emit("div", self.emit("floor", self.emit("mul", self.saturate(x), self.constant(256))),
                          self.constant(256))
        value = color(stops[0])
        for a, b in zip(stops, stops[1:]):
            if ramp.interpolation == "CONSTANT":
                # Safe division makes d/d zero at and beyond the new stop.
                d = self.emit("max", self.emit("sub", self.constant(b.position), x), self.constant(0))
                value = self.emit("mix", self.emit("div", d, d), color(b), value)
            else:
                offset = self.emit("sub", x, self.constant(a.position))
                t = self.saturate(self.emit("div", offset, self.constant(b.position - a.position)))
                if ramp.interpolation == "EASE":
                    t = self.smooth(t)
                value = self.emit("mix", t, value, color(b))
        return value

    def local_position(self, generated):
        # Bake the instance transform into ordinary graph arithmetic. Even a
        # failed binding can be representable on the next instance.
        self.per_instance = True
        ob = self.ob
        if generated and ob.type == "MESH" and ob.original.type == "MESH":
            source = ob.original.data
            if source.shape_keys or ob.modifiers:
                # Generated follows the original coordinates, so shading sticks
                # to a bending mesh. Never guess correspondence after remeshing.
                import numpy as np
                if (ob.original not in _diced and not source.texco_mesh and len(source.vertices) == len(ob.data.vertices)
                        and np.array_equal(loop_indices(source), loop_indices(ob.data))):
                    origin, size = source.texspace_location, source.texspace_size
                    self.generated = [tuple(.5 + .5 * (x-o)/d if d else .5
                                            for x, o, d in zip(v.co, origin, size)) + (1.,)
                                      for v in source.vertices]
                    return self.emit("attribute", self.attribute_slot(GENERATED_POSITION))
                evaluated = self.render_mesh or ob.data
                # Array transforms the undeformed mesh as well as the final
                # vertices. A generic rest_position layer only gets copied,
                # losing the offset of each repetition.
                if (not source.texco_mesh and not source.shape_keys and ob.modifiers
                        and all(mod.type == "ARRAY" for mod in ob.modifiers)):
                    origin, size = evaluated.texspace_location, evaluated.texspace_size
                    self.generated = [tuple(.5 + .5 * (x-o)/d if d else .5
                                            for x, o, d in zip(v.co, origin, size)) + (1.,)
                                      for v in evaluated.vertices]
                    return self.emit("attribute", self.attribute_slot(GENERATED_POSITION))
                rest = evaluated.attributes.get(_rest_sources.get(ob.original, "rest_position"))
                coords = None
                if subdivision_position(ob.original) and len(ob.data.vertices) == len(evaluated.vertices):
                    # ob.data precedes displacement on the temporary render
                    # mesh and remains available on linked, read-only objects.
                    coords = (v.co for v in ob.data.vertices)
                elif (not source.texco_mesh and ob.original in _rest_sources and rest is not None
                      and rest.domain == "POINT" and rest.data_type == "FLOAT_VECTOR"
                      and len(rest.data) == len(evaluated.vertices)):
                    coords = (v.vector for v in rest.data)
                if coords is not None:
                    origin, size = source.texspace_location, source.texspace_size
                    self.generated = [tuple(.5 + .5 * (x-o)/d if d else .5
                                            for x, o, d in zip(co, origin, size)) + (1.,)
                                      for co in coords]
                    return self.emit("attribute", self.attribute_slot(GENERATED_POSITION))
                if (not source.texco_mesh and ob.original in _rest_sources and rest is None
                        and any(m.type == "NODES" for m in ob.modifiers)):
                    # If Geometry Nodes discarded the requested rest attribute,
                    # use evaluated positions as Cycles does without CD_ORCO.
                    origin, size = evaluated.texspace_location, evaluated.texspace_size
                    self.generated = [tuple(.5 + .5 * (x-o)/d if d else .5
                                            for x, o, d in zip(v.co, origin, size)) + (1.,)
                                      for v in evaluated.vertices]
                    return self.emit("attribute", self.attribute_slot(GENERATED_POSITION))
                raise ValueError("Generated coordinates require matching mesh topology")
        try:
            inv = self.world.inverted()
        except ValueError:
            raise ValueError("singular object transform")
        point = self.emit("sub", self.emit("position"), self.constant(self.world.translation))
        x, y, z = (self.emit("mul", self.emit(axis, point), self.constant(column))
                   for axis, column in zip("xyz", inv.to_3x3().col))
        local = self.emit("add", self.emit("add", x, y), z)
        if not generated or self.ob.type in {"CURVES", "POINTCLOUD"}:
            # Cycles stores no Generated attribute on Curves and point clouds and reads object coordinates.
            return local
        ob = self.ob
        if (ob.type not in {"MESH", "CURVE", "FONT", "SURF"} or ob.modifiers or ob.data.shape_keys or getattr(ob.data, "texco_mesh", None)):
            raise ValueError("Generated coordinates require an unmodified mesh")
        mesh = ob.data
        centered = self.emit("sub", local, self.constant(mesh.texspace_location))
        relative = self.emit("div", centered, self.constant(mesh.texspace_size))
        return self.emit("add", self.emit("mul", relative, self.constant(.5)), self.constant(.5))

    def procedural(self, node, socket, read):
        kind, out = node.type, socket.identifier
        inputs = {s.identifier: s for s in node.inputs}
        vector = inputs["Vector"]
        if ((kind == "TEX_NOISE" and node.noise_dimensions == "1D") or
                (kind == "TEX_VORONOI" and node.voronoi_dimensions == "1D")):
            w, zero = read(inputs["W"]), self.constant(0)
            p = self.emit("combine", w, zero, zero)
        else:
            p = self.embedded_mapping(node, read(vector) if vector.is_linked else self.local_position(True))

        def params(*names):
            # Ignore links left on inactive sockets after changing a feature.
            return [read(inputs[k]) if inputs[k].enabled else self.constant(inputs[k].default_value)
                    for k in names]

        if kind == "TEX_NOISE":
            lac = inputs["Lacunarity"]
            if (node.noise_dimensions == "3D" and out == "Fac" and node.noise_type == "FBM" and node.normalize and
                    not lac.is_linked and lac.default_value == 2):
                return self.emit("noise", p, *params("Scale", "Detail", "Roughness", "Distortion"))
            mode = ("FBM", "MULTIFRACTAL", "RIDGED_MULTIFRACTAL", "HYBRID_MULTIFRACTAL",
                    "HETERO_TERRAIN").index(node.noise_type)
            if mode == 0 and node.normalize:
                mode |= 8
            mode |= ("3D", "1D", "2D", "4D").index(node.noise_dimensions) << 4
            args = params("Scale", "Detail", "Roughness", "Lacunarity", "Offset", "Gain", "Distortion")
            op = "fractal"
            if node.noise_dimensions == "4D":
                op = "fractal4"
                args.append(read(inputs["W"]))
            return self.emit(op + ("_color" if out == "Color" else ""), str(mode), p, *args)
        if kind == "TEX_WAVE":
            if node.wave_type == "RINGS":
                mode = 4 + ("X", "Y", "Z", "SPHERICAL").index(node.rings_direction)
            else:
                mode = ("X", "Y", "Z", "DIAGONAL").index(node.bands_direction)
            mode += 8 * ("SIN", "SAW", "TRI").index(node.wave_profile)
            value = self.emit("wave", str(mode), p, *params("Scale", "Distortion", "Detail",
                                                           "Detail Scale", "Detail Roughness", "Phase Offset"))
            return self.emit("combine", value, value, value) if out == "Color" else value
        if kind == "TEX_GABOR":
            volume = node.gabor_type == "3D"
            orientation = read(inputs["Orientation " + node.gabor_type])
            if not volume:
                zero = self.constant(0)
                orientation = self.emit("combine", orientation, zero, zero)
            result = self.emit("gabor", str(int(volume)), p, *params("Scale", "Frequency", "Anisotropy"),
                               orientation)
            return self.emit({"Value": "x", "Phase": "y", "Intensity": "z"}[out], result)
        feature = ("F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE", "N_SPHERE_RADIUS").index(node.feature)
        metric = ("EUCLIDEAN", "MANHATTAN", "CHEBYCHEV", "MINKOWSKI").index(node.distance)
        mode = feature + 8 * metric + 32 * (node.voronoi_dimensions == "3D") + 64 * node.normalize
        dimension = {"1D": "1", "4D": "4"}.get(node.voronoi_dimensions, "")
        op = "voronoi" + dimension + {"Color": "_color", "Position": "_position", "W": "_w"}.get(out, "")
        args = params("Scale", "Detail", "Roughness", "Lacunarity", "Smoothness", "Exponent", "Randomness")
        if dimension == "4":
            args.append(read(inputs["W"]))
        return self.emit(op, str(mode), p, *args)

    def pattern(self, node, socket, read):
        kind, inputs = node.type, node.inputs
        dim = node.noise_dimensions if kind == "TEX_WHITE_NOISE" else None
        vector = inputs[0]
        if dim:
            # White Noise has a stored Vector default, unlike textures with
            # implicit Generated coordinates. Ignore disabled links in 1D.
            p = self.constant((0, 0, 0)) if dim == "1D" else read(vector)
        else:
            p = self.embedded_mapping(node, read(vector) if vector.is_linked else self.local_position(True))
        color = socket.identifier == "Color"
        if kind == "TEX_WHITE_NOISE":
            w = read(inputs["W"]) if dim in {"1D", "4D"} else self.constant(0)
            result = self.emit("white_noise", dim[0], p, w)
            return result if color else self.emit("x", result)
        if kind == "TEX_GRADIENT":
            modes = ("LINEAR", "QUADRATIC", "EASING", "DIAGONAL", "RADIAL", "QUADRATIC_SPHERE", "SPHERICAL")
            fac = self.emit("gradient", str(modes.index(node.gradient_type)), p)
            return self.emit("combine", fac, fac, fac) if color else fac
        scale = read(inputs["Scale"])
        if kind == "TEX_MAGIC":
            result = self.emit("magic", str(node.turbulence_depth), p, scale, read(inputs["Distortion"]))
            return result if color else self.emit("div", self.sum_components(result), self.constant(3))
        if kind == "TEX_CHECKER":
            fac = self.emit("checker", "0", p, scale)
            return self.emit("mix", fac, read(inputs["Color2"]), read(inputs["Color1"])) if color else fac
        mode = node.offset_frequency | (node.squash_frequency << 8)
        names = ("Mortar Size", "Mortar Smooth", "Bias", "Brick Width", "Row Height")
        brick = self.emit("brick", str(mode), p, scale, *(read(inputs[k]) for k in names),
                          self.constant(node.offset), self.constant(node.squash))
        fac = self.emit("y", brick)
        if not color:
            return fac
        tint = self.emit("mix", self.emit("x", brick), read(inputs["Color1"]), read(inputs["Color2"]))
        return self.emit("mix", fac, tint, read(inputs["Mortar"]))

    def spatial_curves(self, node, factor, color):
        # Sample Blender's channel transfer functions, never scene pixels.
        import numpy as np
        m = node.mapping
        m.initialize()
        vector = node.type == "CURVE_VEC"
        start, span = (-1., 2.) if vector else (0., 1.)
        key = (node, "curves")
        if key not in self.images:
            values = np.array([[m.evaluate(m.curves[i], start + span*j/256 if vector else m.evaluate(m.curves[3], j/256))
                                for i in range(3)] for j in range(257)])
            if not np.isfinite(values).all():
                raise ValueError("non-finite RGB curve")
            lo = min(float(values.min()), 0.)
            scale = max(float(values.max()) - lo, 1.)
            pixels = ((values-lo)/scale).clip(0, 1)[None].astype(">f4")
            # Cycles extrapolates along the first and last table segments.
            slopes = ((values[1]-values[0])*256, (values[-1]-values[-2])*256)
            self.images[key] = ("t%d" % len(self.images), ("linear", pixels), lo, scale, slopes)
        name, _, lo, scale, slopes = self.images[key]
        channels = []
        coords = self.emit("div", self.emit("sub", color, self.constant(start)), self.constant(span)) if vector else color
        for axis in "xyz":
            x = self.emit(axis, coords)
            u = self.emit("add", self.emit("mul", x, self.constant(256/257)), self.constant(.5/257))
            uv = self.emit("combine", u, self.constant(.5), self.constant(0))
            channels.append(self.emit(axis, self.emit("image", name, "linear_extend", uv)))
        adjusted = self.emit("mul", self.emit("combine", *channels), self.constant(scale))
        adjusted = self.emit("add", adjusted, self.constant(lo))
        if m.extend == "EXTRAPOLATED":
            low = self.emit("min", coords, self.constant(0))
            high = self.emit("max", self.emit("sub", coords, self.constant(1)), self.constant(0))
            for distance, slope in zip((low, high), slopes):
                adjusted = self.emit("add", adjusted, self.emit("mul", distance, self.constant(slope)))
        return self.emit("mix", factor, color, adjusted)

    def object_normal(self):
        if self.render_mesh is not None and not self.particle_path:
            # Use a corner attribute so the two offset Bump evaluations see
            # the normal at their own barycentrics. A context normal is fixed
            # at the central hit and would give a zero gradient on a sphere.
            n = self.unit_vector(self.emit("attribute", self.attribute_slot(OBJECT_NORMAL)))
            return self.emit("mix", self.emit("backfacing"), n, self.emit("mul", n, self.constant(-1)))
        return self.to_object_normal(self.emit("normal"))

    def to_object_normal(self, n):
        self.per_instance = True
        x, y, z = (self.emit("mul", self.emit(k, n), self.constant(row))
                   for k, row in zip("xyz", self.world.to_3x3().row))
        return self.unit_vector(self.emit("add", self.emit("add", x, y), z))

    def box_image(self, name, mode, coord, blend):
        normal = self.object_normal()
        weights = self.emit("box_weights", "0", normal, self.constant(blend))
        zero, one = self.constant(0), self.constant(1)
        parts = []
        for axis, horizontal, vertical in (("x", "y", "z"), ("y", "x", "z"), ("z", "y", "x")):
            sign = self.emit(axis, normal)
            if axis == "x":
                sign = self.emit("sub", zero, sign)
            flip = self.emit("ceil", self.saturate(sign))
            u = self.emit(horizontal, coord)
            u = self.emit("mix", flip, u, self.emit("sub", one, u))
            uv = self.emit("combine", u, self.emit(vertical, coord), zero)
            parts.append(self.emit("mul", self.emit("image", name, mode, uv), self.emit(axis, weights)))
        return self.emit("add", self.emit("add", *parts[:2]), parts[2])

    def vector_rotate(self, node, read):
        vector, center = map(read, (node.inputs["Vector"], node.inputs["Center"]))
        axes = {"X_AXIS": (1, 0, 0), "Y_AXIS": (0, 1, 0), "Z_AXIS": (0, 0, 1)}
        if node.rotation_type == "EULER_XYZ":
            angles = read(node.inputs["Rotation"])
            steps = [(self.constant(axis), self.emit(k, angles)) for k, axis in zip("xyz", axes.values())]
            if node.invert:
                steps.reverse()
        else:
            axis = (self.constant(axes[node.rotation_type]) if node.rotation_type in axes
                    else read(node.inputs["Axis"]))
            steps = [(axis, read(node.inputs["Angle"]))]
        for axis, angle in steps:
            if node.invert:
                angle = self.emit("mul", angle, self.constant(-1))
            vector = self.emit("rotate", "0", vector, center, axis, angle)
        return vector

    def unit_vector(self, v):
        return self.emit("div", v, self.emit("sqrt", self.sum_components(self.emit("mul", v, v))))

    def vector_transform(self, node, read):
        def to_world(space):
            if space == "OBJECT":
                self.per_instance = True
                return self.world
            if space == "WORLD":
                return Matrix.Identity(4)
            camera = bpy.context.scene.camera
            if space == "CAMERA" and camera:
                pose = self.camera_transform if self.camera_transform is not None else camera.matrix_world
                return pose.normalized() @ Matrix.Diagonal((1, 1, -1, 1))
            raise ValueError("unsupported Vector Transform space %s" % space)

        matrix = to_world(node.convert_to).inverted() @ to_world(node.convert_from)
        value = read(node.inputs["Vector"])
        linear = matrix.to_3x3()
        if node.vector_type == "NORMAL":
            linear = linear.inverted().transposed()
        x, y, z = (self.emit("mul", self.emit(k, value), self.constant(v))
                   for k, v in zip("xyz", linear.col))
        result = self.emit("add", self.emit("add", x, y), z)
        if node.vector_type == "POINT":
            return self.emit("add", result, self.constant(matrix.translation))
        return self.unit_vector(result) if node.vector_type == "NORMAL" else result

    def bump(self, node, read):
        inputs = node.inputs
        n = read(inputs["Normal"]) if inputs["Normal"].is_linked else (self.displaced_normal or self.emit("normal"))
        if not inputs["Height"].is_linked:
            return n
        height = read(inputs["Height"])
        strength, distance = read(inputs["Strength"]), read(inputs["Distance"])
        if node.invert:
            distance = self.emit("mul", distance, self.constant(-1))
        width = read(inputs["Filter Width"]) if "Filter Width" in inputs else self.constant(.1)
        # Cycles 5.3 reuses the inner normal at both displaced samples.
        # Only a height graph depending on an earlier Bump can observe this.
        mode = ("center_normals",) if any(op == "bump" for op, *_ in self.nodes) else ()
        return self.emit("bump", height, strength, distance, width, n, *mode)

    def normal_map(self, node, read):
        rgb, strength = read(node.inputs["Color"]), read(node.inputs["Strength"])
        if getattr(node, "convention", "OPENGL") == "DIRECTX":
            rgb = self.emit("add", self.emit("mul", rgb, self.constant((1, -1, 1))), self.constant((0, 1, 0)))
        if node.space == "TANGENT":
            # Cycles perturbs in object space and applies the normal matrix
            # afterwards. Preserve relative axis lengths on scaled instances.
            if self.ob.type != "MESH":
                raise ValueError("tangent Normal Map requires mesh UVs")
            self.per_instance = True
            uv = self.ob.data.uv_layers
            layer = uv.get(node.uv_map) if node.uv_map else next((v for v in uv if v.active_render), uv.active)
            if not layer:
                raise ValueError("missing tangent UV layer")
            basis = [self.emit("attribute", self.attribute_slot((layer.name, k))) for k in range(3)]
            if self.displaced_normal and getattr(node, "base", "DISPLACED") == "ORIGINAL":
                # Original tangent space blends in world space after reconstruction.
                mapped = self.emit("tangent_normal", rgb, self.constant(1), *basis)
                return self.unit_vector(self.emit("mix", self.emit("max", strength, self.constant(0)),
                                                  self.displaced_normal, mapped))
            return self.emit("tangent_normal", rgb, strength, *basis)
        if node.space not in {"OBJECT", "WORLD"}:
            raise ValueError("unsupported Normal Map space %s" % node.space)
        v = self.emit("sub", self.emit("mul", rgb, self.constant(2)), self.constant(1))
        if node.space == "OBJECT":
            self.per_instance = True
            inv = self.world.to_3x3().inverted()
            x, y, z = (self.emit("mul", self.emit(k, v), self.constant(row)) for k, row in zip("xyz", inv.row))
            v = self.emit("add", self.emit("add", x, y), z)
        v = self.emit("mix", self.emit("backfacing"), v, self.emit("mul", v, self.constant(-1)))
        strength = self.emit("max", strength, self.constant(0))
        return self.unit_vector(self.emit("mix", strength, self.displaced_normal or self.emit("normal"), self.unit_vector(v)))

    def splat_color(self):
        if self.ob.data.attributes.get("radiance:sh_0"):
            return self.emit("srgb_to_linear", "0", self.emit("splat_color"))
        return self.emit("attribute", self.attribute_slot(SPLAT_RADIANCE))

    def attribute(self, node, socket):
        self.per_instance = True
        mesh = self.ob.data
        if node.type == "ATTRIBUTE" and node.attribute_type in {"OBJECT", "INSTANCER"}:
            owners = (self.ob, mesh)
            if node.attribute_type == "INSTANCER":
                # Geometry Nodes stores named fields on the evaluated
                # instances component, separate from object properties.
                parent = self.instancer
                if (parent is not None and self.instance_path and parent.type in {"MESH", "POINTCLOUD", "CURVES"}
                        and any(m.type == "NODES" for m in parent.modifiers)):
                    geometry = parent.evaluated_geometry()
                    points = geometry.instances_pointcloud()
                    attr = points.attributes.get(node.attribute_name) if points else None
                    if attr and attr.data_type in {"FLOAT", "FLOAT_VECTOR", "FLOAT_COLOR", "INT", "BOOLEAN"}:
                        transforms = points.attributes.get("instance_transform")
                        for index in reversed(self.instance_path):
                            if not transforms or not 0 <= index < len(attr.data):
                                continue
                            transform = parent.matrix_world @ transforms.data[index].value
                            if any(abs(a-b) > 1e-5 for row, ref in zip(transform, self.world)
                                   for a,b in zip(row,ref)):
                                continue
                            rgba = attribute_value(attr, index)
                            if socket.identifier == "Alpha":
                                return self.constant(rgba[3])
                            return self.constant(sum(rgba[:3])/3 if socket.identifier == "Fac" else rgba[:3])
                owners = (self.particle_settings, parent, *owners)
            return self.constant(numeric_attribute(owners, node.attribute_name, socket.identifier, "Object"))
        cloud = self.ob.type == "POINTCLOUD"
        if self.ob.type not in {"MESH", "CURVES"} and not cloud:
            raise ValueError("attributes require a mesh")
        if node.type == "VERTEX_COLOR":
            name = node.layer_name
            if not name and mesh.color_attributes:
                name = mesh.color_attributes[mesh.color_attributes.render_color_index].name
        else:
            if node.attribute_type != "GEOMETRY":
                raise ValueError("unsupported Attribute source %s" % node.attribute_type)
            name = node.attribute_name
        attr = mesh.attributes.get(name)
        if cloud and getattr(mesh, "type", "") == "GAUSSIAN_SPLAT" and name == "radiance" and not attr:
            if socket.identifier == "Alpha":
                return self.constant(1)
            value = self.splat_color()
            return self.emit("div", self.sum_components(value), self.constant(3)) if socket.identifier == "Fac" else value
        if not attr and self.ob.type == "MESH" and node.type == "ATTRIBUTE":
            # Cycles synthesizes the standard tangent and sign from the
            # render UV map, and exposes layer-specific frames by suffix.
            prefix, _, semantic = name.rpartition(".")
            if semantic in {"tangent", "tangent_sign", "undisplaced_tangent", "undisplaced_tangent_sign"}:
                layers = mesh.uv_layers
                layer = layers.get(prefix) if prefix else next((v for v in layers if v.active_render), layers.active)
                if layer:
                    if semantic.startswith("undisplaced") and self.displaced_normal:
                        raise ValueError("undisplaced tangent attribute on displaced geometry")
                    slot = self.attribute_slot((layer.name, "sign" if semantic.endswith("_sign") else "tangent"))
                    if socket.identifier == "Alpha":
                        return self.constant(1)
                    value = self.emit("attribute", slot)
                    if socket.identifier == "Fac":
                        return self.emit("div", self.sum_components(value), self.constant(3))
                    return value
        if not attr:
            warn("%s %s: missing shader attribute %r, using zero" % ("point cloud" if cloud else "mesh", mesh.name, name))
            return self.constant(0 if socket.type == "VALUE" else (0, 0, 0))
        if attr.domain not in {"CORNER", "POINT", "FACE", "CURVE"} or attr.data_type not in {
                "FLOAT", "INT", "BOOLEAN", "FLOAT_COLOR", "BYTE_COLOR", "FLOAT_VECTOR", "FLOAT2", "QUATERNION"}:
            raise ValueError("unsupported attribute %s %s" % (attr.domain, attr.data_type))
        slot = self.strand_slot(("named", name)) if self.curve_keys else self.attribute_slot(name)
        if socket.identifier == "Alpha":
            return self.emit("attribute_alpha", slot)
        value = self.emit("attribute", slot)
        if socket.identifier == "Fac":
            return self.emit("div", self.sum_components(value), self.constant(3))
        return value

    def strand_slot(self, key):
        if key not in self.strand_channels:
            if len(self.strand_channels) >= 8:
                raise ValueError("more than 8 strand attributes")
            self.strand_channels.append(key)
        return str(self.strand_channels.index(key))

    def attribute_slot(self, name):
        if self.particle_path:
            raise ValueError("mesh attributes unavailable on particle paths")
        if self.ob.type == "POINTCLOUD" and not (isinstance(name, str) or name in (POINT_CENTER, POINT_RANDOM, SPLAT_RADIANCE)):
            raise ValueError("mesh attributes unavailable on point clouds")
        if name not in self.attributes:
            if len(self.attributes) >= 8:
                raise ValueError("more than 8 shader attributes")
            self.attributes.append(name)
        return str(self.attributes.index(name))

    def attribute_records(self, mesh, triangle, frames, corners, normal_matrix):
        for name in self.attributes:
            if name is PARAMETRIC:
                yield " graph_attr 1 0 0 1 0 1 0 1 0 0 0 1"
                continue
            if name is POINTINESS:
                if not hasattr(self, "curvature"):
                    self.curvature = mesh_pointiness(mesh)
                yield " graph_attr " + f(*(x for i in triangle.vertices for x in ((self.curvature[i],)*3 + (1,))))
                continue
            if name is OBJECT_NORMAL:
                normals = [(corners[i].vector if corners else mesh.loops[i].normal)
                           if triangle.use_smooth else triangle.normal for i in triangle.loops]
                yield " graph_attr " + f(*(x for normal in normals for x in (*normal, 1.)))
                continue
            if name is GENERATED_POSITION:
                yield " graph_attr " + f(*(x for i in triangle.vertices for x in self.generated[i]))
                continue
            if name is None:
                # The three distances to opposite edges vary affinely. At each
                # corner two vanish, and the third is the triangle altitude.
                points = [self.world @ mesh.vertices[i].co for i in triangle.vertices]
                a, b, c = points
                area2 = (b-a).cross(c-a).length
                values = [0] * 12
                for i in range(3):
                    edge = (points[i-1]-points[i-2]).length
                    values[5*i] = area2 / edge if edge else 0
                yield " graph_attr " + f(*values)
                continue
            if isinstance(name, tuple):
                layer, axis = name
                frame = frames.get(layer)
                values = []
                if frame and normal_matrix is not None:
                    per_loop, data = frame
                    for j, loop in enumerate(triangle.loops):
                        t, sign = data[loop if per_loop else 3 * triangle.index + j]
                        if axis in {"sign", "tangent"}:
                            # Attribute outputs stay in mesh space. A Normal
                            # Map instead requires the transformed basis below.
                            values.extend((*t, 1) if axis == "tangent" else (sign, sign, sign, 1))
                            continue
                        n = triangle.normal
                        if triangle.use_smooth:
                            n = corners[loop].vector if corners else mesh.loops[loop].normal
                        v = (t, n.cross(t) * sign, n)[axis]
                        values.extend((*(normal_matrix @ v), 1))
                if not values or not all(abs(x) <= COORD_MAX for x in values):
                    values = [0] * 12
                yield " graph_attr " + f(*values)
                continue
            attr = mesh.attributes[name]
            indices = {"CORNER": triangle.loops, "POINT": triangle.vertices,
                       "FACE": (triangle.polygon_index,) * 3}[attr.domain]
            values = []
            for index in indices:
                values.extend(attribute_value(attr, index))
            if not all(abs(x) <= COORD_MAX for x in values):
                warn("mesh %s: invalid attribute %s, using zero on affected face" % (mesh.name, name))
                values = [0] * 12
            yield " graph_attr " + f(*values)

    def radial_tangent(self, axis):
        self.per_instance = True
        centered = self.emit("sub", self.local_position(True), self.constant(.5))
        u, v = {"X": ("y", "z"), "Y": ("x", "z"), "Z": ("x", "y")}[axis]
        matrix = self.world.to_3x3()
        a = self.emit("mul", self.emit(u, centered), self.constant(matrix.col["xyz".index(v)]))
        b = self.emit("mul", self.emit(v, centered), self.constant(matrix.col["xyz".index(u)]))
        tangent = self.emit("sub", a, b)
        n = self.emit("normal")
        projection = self.sum_components(self.emit("mul", tangent, n))
        return self.unit_vector(self.emit("sub", tangent, self.emit("mul", projection, n)))

    def camera_value(self, output):
        scene = bpy.context.scene
        camera = scene.camera
        pose = self.camera_transform if self.camera_transform is not None else camera.matrix_world
        matrix = pose.normalized().inverted()
        delta = self.emit("position")
        if self.ob is not None or output not in {"Camera", "Window"}:
            delta = self.emit("sub", delta, self.constant(pose.translation))
        if output == "View Distance":
            return self.emit("sqrt", self.sum_components(self.emit("mul", delta, delta)))
        x, y, z = (self.emit("mul", self.emit(k, delta), self.constant((v.x, v.y, -v.z)))
                   for k, v in zip("xyz", matrix.to_3x3().col))
        point = self.emit("add", self.emit("add", x, y), z)
        if output == "View Vector":
            return self.unit_vector(point)
        if output == "View Z Depth":
            return self.emit("z", point)
        if output == "Camera":
            self.unbounded_coordinates = True
            return point
        frame = camera.data.view_frame(scene=scene)
        if camera.data.type == "ORTHO":
            a, _, c, _ = frame
            projected = point
        elif camera.data.type == "PANO":
            cam = camera.data
            if cam.panorama_type == "EQUIRECTANGULAR":
                x, y, z = (self.emit(k, self.unit_vector(point)) for k in "xyz")
                u = self.emit("atan2", x, z)
                v = self.emit("asin", y)
                def remap(value, lo, hi):
                    return self.emit("div", self.emit("sub", value, self.constant(lo)), self.constant(hi-lo))
                return self.emit("combine", remap(u, cam.longitude_min, cam.longitude_max),
                                 remap(v, cam.latitude_min, cam.latitude_max), self.constant(0))
            return self.emit("window")
        else:
            a, _, c, _ = (v / abs(v.z) for v in frame)
            projected = self.emit("div", point, self.emit("z", point))
        projected = self.emit("div", self.emit("sub", projected, self.constant(c)), self.constant(a-c))
        if self.ob is None and camera.data.type == "ORTHO":
            # Primary orthographic rays share a direction but start at
            # different raster positions. Secondary rays project as usual.
            return self.emit("mix", self.emit("camera_ray"), projected, self.emit("window"))
        return projected

    def layer(self, node, socket, read):
        n = node.inputs["Normal"]
        normal = self.unit_vector(read(n)) if n.is_linked else self.emit("normal")
        dot = self.sum_components(self.emit("mul", normal, self.emit("incoming")))
        if node.type == "LAYER_WEIGHT":
            blend = read(node.inputs["Blend"])
            if socket.identifier == "Facing":
                return self.emit("facing", dot, blend)
            eta = self.emit("max", self.constant(1e-5), self.emit("sub", self.constant(1), blend))
            reverse = self.emit("div", self.constant(1), eta)
            eta = self.emit("mix", self.emit("backfacing"), reverse, eta)
        else:
            eta = self.emit("max", self.constant(1e-5), read(node.inputs["IOR"]))
            reverse = self.emit("div", self.constant(1), eta)
            eta = self.emit("mix", self.emit("backfacing"), eta, reverse)
        return self.emit("fresnel", dot, eta)

    def lower(self, node, socket, path):
        def read(s):
            return self.input(s, path)

        kind = node.type
        if kind == "INPUT_STRING":
            return node.string
        if kind == "STRING_LENGTH":
            return self.constant(len(read(node.inputs["String"])))
        if kind == "SLICE_STRING":
            text = read(node.inputs["String"])
            start = max(0, self.static_integer(node.inputs["Position"], path))
            length = max(0, self.static_integer(node.inputs["Length"], path))
            return text[start:start + length]
        if kind == "FunctionNodeMatchString":
            text, key = read(node.inputs["String"]), read(node.inputs["Key"])
            mode = read(node.inputs["Operation"])
            if mode == "Starts With":
                return self.constant(int(text.startswith(key)))
            if mode == "Ends With":
                return self.constant(int(text.endswith(key)))
            if mode == "Contains":
                return self.constant(int(key in text))
            raise ValueError("unsupported string match " + mode)
        if kind == "FunctionNodeInputMenu":
            return node.value
        if kind == "INPUT_SCENE_TIME":
            scene = bpy.context.scene
            frame = scene.frame_current_final
            return self.constant(frame if socket.identifier == "Frame" else
                                 frame * scene.render.fps_base / scene.render.fps)
        if kind == "AMBIENT_OCCLUSION":
            if self.render_mesh is None or not hasattr(self, "query_object"):
                raise ValueError("ambient occlusion requires a mesh surface")
            self.per_instance = True
            flags = int(node.only_local) | (int(node.inside) << 1)
            distance = node.inputs["Distance"]
            if not distance.is_linked and distance.default_value == 0:
                settings = getattr(self.depsgraph.scene_eval.world, "light_settings", None)
                radius = self.constant(getattr(settings, "distance", 0.))
            else:
                radius = read(distance)
            normal = node.inputs["Normal"]
            axis = read(normal) if normal.is_linked else self.emit("normal")
            value = self.emit("occlusion", radius, axis, str(self.query_object), str(flags), str(node.samples))
            if socket.identifier == "AO":
                return self.emit("x", value)
            return self.emit("mul", value, read(node.inputs["Color"]))
        if kind == "INPUT_VECTOR":
            return self.constant(node.vector)
        if kind == "INPUT_BOOL":
            return self.constant(float(node.boolean))
        if kind == "BOOLEAN_MATH":
            a = read(node.inputs[0])
            negate = lambda x: self.emit("sub", self.constant(1), x)
            op = node.operation
            if op == "NOT":
                return negate(a)
            b = read(node.inputs[1])
            if op in {"AND", "NAND"}:
                result = self.emit("min", a, b)
            elif op in {"OR", "NOR"}:
                result = self.emit("max", a, b)
            elif op in {"XOR", "XNOR"}:
                result = self.emit("sub", self.emit("max", a, b), self.emit("min", a, b))
            elif op in {"IMPLY", "NIMPLY"}:
                result = self.emit("max", negate(a), b)
            else:
                raise ValueError("unsupported Boolean Math " + op)
            return negate(result) if op in {"NAND", "NOR", "XNOR", "NIMPLY"} else result
        if kind == "INPUT_INT":
            return self.emit("integer", str(node.integer))
        if kind == "INTEGER_MATH":
            return self.emit("int_" + node.operation.lower(), *(read(s) for s in node.inputs if s.enabled))
        if kind == "ATTRIBUTE" and node.attribute_type == "VIEW_LAYER":
            return self.constant(view_layer_value(node.attribute_name, socket.identifier))
        if kind == "GROUP":
            tree = node.node_tree
            if not tree:
                raise ValueError("missing node group %s" % node.name)
            if any(parent.node_tree == tree for parent in path):
                raise ValueError("recursive node group %s" % tree.name)
            for output in tree.nodes:
                if output.type == "GROUP_OUTPUT" and output.is_active_output:
                    return self.group_input(output, socket, path + (node,))
            raise ValueError("missing active Group Output in %s" % tree.name)
        if kind == "GROUP_INPUT":
            if not path:
                raise ValueError("Group Input outside a group")
            return self.group_input(path[-1], socket, path[:-1])
        inputs = [s for s in node.inputs if s.enabled]
        if kind == "REROUTE":
            if not inputs or not inputs[0].is_linked:
                raise ValueError("unconnected reroute %s" % node.name)
            return read(inputs[0])
        if kind in {"TEX_CHECKER", "TEX_GRADIENT", "TEX_MAGIC", "TEX_BRICK", "TEX_WHITE_NOISE"}:
            return self.pattern(node, socket, read)
        if kind == "ShaderNodeRadialTiling" and socket.name == "Segment ID":
            point = read(node.inputs["Vector"])
            sides = self.emit("max", self.constant(2), read(node.inputs["Sides"]))
            x, y = (self.emit(k, point) for k in "xy")
            angle = self.emit("div", self.emit("atan2", y, x), self.constant(math.tau))
            turn = self.emit("sub", angle, self.emit("floor", angle))
            return self.emit("floor", self.emit("mul", sides, turn))
        if kind == "VECTOR_ROTATE":
            return self.vector_rotate(node, read)
        if kind == "VECT_TRANSFORM":
            return self.vector_transform(node, read)
        if kind == "BEVEL" and self.material:
            if self.render_mesh is None or not hasattr(self, "query_object"):
                raise ValueError("Bevel requires a mesh surface")
            self.per_instance = True
            normal = node.inputs["Normal"]
            base = read(normal) if normal.is_linked else self.displaced_normal
            bevel = self.emit("bevel", read(node.inputs["Radius"]), str(self.query_object), str(node.samples))
            if base:
                return self.unit_vector(self.emit("add", base, self.emit("sub", bevel, self.emit("normal"))))
            return bevel
        if kind == "BUMP":
            return self.bump(node, read)
        if kind == "NORMAL_MAP":
            return self.normal_map(node, read)
        if kind == "NORMAL":
            direction = self.constant(node.outputs["Normal"].default_value.normalized())
            if socket.identifier == "Normal":
                return direction
            return self.sum_components(self.emit("mul", direction, self.unit_vector(read(inputs[0]))))
        if kind == "BLACKBODY":
            return self.working_rgb(self.emit("blackbody", "0", read(inputs[0])))
        if kind == "WAVELENGTH":
            return self.wavelength(read(inputs[0]))
        if kind == "GAMMA":
            return self.emit("gamma", "0", *map(read, inputs))
        if kind == "INVERT":
            factor, color = map(read, inputs)
            return self.emit("mix", factor, color, self.emit("sub", self.constant(1), color))
        if kind == "BRIGHTCONTRAST":
            color, brightness, contrast = map(read, inputs)
            gain = self.emit("add", contrast, self.constant(1))
            offset = self.emit("sub", brightness, self.emit("mul", contrast, self.constant(.5)))
            return self.emit("max", self.constant(0), self.emit("add", self.emit("mul", color, gain), offset))
        if kind == "RGBTOBW":
            return self.sum_components(self.emit("mul", read(inputs[0]), self.constant((.2126, .7152, .0722))))
        if kind in {"VALUE", "RGB"}:
            return self.constant(socket.default_value)
        if kind in {"TEX_NOISE", "TEX_WAVE", "TEX_GABOR", "TEX_VORONOI"}:
            return self.procedural(node, socket, read)
        key = socket.identifier
        if kind in {"FRESNEL", "LAYER_WEIGHT"}:
            return self.layer(node, socket, read)
        if kind in {"VERTEX_COLOR", "ATTRIBUTE"}:
            return self.attribute(node, socket)
        if kind == "CAMERA":
            return self.camera_value(key)
        if kind == "WIREFRAME":
            self.per_instance = True
            edges = self.emit("attribute", self.attribute_slot(None))
            x, y, z = (self.emit(k, edges) for k in "xyz")
            nearest = self.emit("min", self.emit("min", x, y), z)
            radius = self.emit("mul", self.constant(.5), read(node.inputs["Size"]))
            if node.use_pixel_size:
                radius = self.emit("mul", radius, self.emit("pixel_width"))
            return self.saturate(self.emit("ceil", self.emit("sub", radius, nearest)))
        if kind == "OBJECT_INFO":
            if key == "Material Index" and self.material:
                return self.constant(self.material.pass_index)
            self.per_instance = True
            if key == "Random" and self.random is not None:
                return self.constant(self.random)
            values = {"Location": self.world.translation, "Color": self.ob.color,
                      "Alpha": self.ob.color[3], "Object Index": self.ob.pass_index}
            if key in values:
                return self.constant(values[key])
        if kind == "LIGHT_FALLOFF":
            strength = read(node.inputs["Strength"])
            if getattr(self, "distant", False):
                return strength
            distance = self.emit("ray_length")
            squared = self.emit("mul", distance, distance)
            if key != "Quadratic":
                strength = self.emit("mul", strength, distance if key == "Linear" else squared)
            smooth = node.inputs["Smooth"]
            if smooth.is_linked or smooth.default_value > 0:
                denominator = self.emit("add", squared, self.emit("max", read(smooth), self.constant(0)))
                strength = self.emit("mul", strength, self.emit("div", squared, denominator))
            return strength
        if kind == "LIGHT_PATH":
            if key == "Ray Length":
                # Cycles starts perspective rays on the camera near plane.
                camera = bpy.context.scene.camera
                pose = self.camera_transform if self.camera_transform is not None else camera.matrix_world
                axis = pose.to_3x3().col[2].normalized()
                cosine = self.sum_components(self.emit("mul", self.emit("incoming"), self.constant(axis)))
                offset = self.emit("div", self.constant(camera.data.clip_start), cosine)
                return self.emit("sub", self.emit("ray_length"), self.emit("mul", self.emit("camera_ray"), offset))
            op = {"Is Camera Ray": "camera_ray", "Is Shadow Ray": "shadow_ray",
                  "Is Diffuse Ray": "diffuse_ray", "Is Glossy Ray": "glossy_ray",
                  "Is Reflection Ray": "reflection_ray", "Is Transmission Ray": "transmission_ray",
                  "Is Singular Ray": "singular_ray", "Is Volume Scatter Ray": "volume_ray",
                  "Portal Depth": "portal_depth",
                  "Ray Depth": "depth", "Diffuse Depth": "diffuse_depth",
                  "Glossy Depth": "glossy_depth", "Transparent Depth": "transparent_depth",
                  "Transmission Depth": "transmission_depth"}.get(key)
            if op:
                return self.emit(op)
        if kind == "TANGENT":
            if node.direction_type == "RADIAL":
                return self.radial_tangent(node.axis)
            if node.direction_type == "UV_MAP":
                if self.ob and self.ob.type == "MESH":
                    self.per_instance = True
                    layers = self.ob.data.uv_layers
                    if node.uv_map and not layers.get(node.uv_map):
                        # svm_node_tangent returns a zero vector for an absent named frame.
                        return self.constant((0, 0, 0))
                    if not layers:
                        # With no active map Cycles derives a Mikk frame from
                        # spherical vertex coordinates, then projects it at the hit.
                        slot = self.attribute_slot((None, 0))
                        t = self.emit("attribute", slot)
                        n = self.emit("normal")
                        along = self.sum_components(self.emit("mul", t, n))
                        return self.unit_vector(self.emit("sub", t, self.emit("mul", n, along)))
                self.uv(node.uv_map)
                return self.emit("tangent")
        if kind == "NEW_GEOMETRY":
            if key in {"Parametric", "Pointiness"} and self.ob and self.ob.type == "MESH":
                self.per_instance = True
                field = PARAMETRIC if key == "Parametric" else POINTINESS
                rgb = self.emit("attribute", self.attribute_slot(field))
                return self.emit("x", rgb) if field is POINTINESS else rgb
            if key == "Tangent":
                return self.radial_tangent("Z")
            op = {"Position": "position", "Normal": "normal", "True Normal": "geometric",
                  "Incoming": "incoming", "Backfacing": "backfacing"}.get(key)
            if op:
                return self.emit(op)
        if kind == "TEX_COORD" and node.from_instancer and key == "Generated":
            self.per_instance = True
            return self.constant(self.instance_generated)
        if kind == "TEX_COORD" and not node.from_instancer:
            if key == "Object" and node.object:
                # Cycles applies the explicitly selected object's inverse
                # to shading position, even for a world or volume shader.
                inverse = node.object.matrix_world.inverted()
                position = self.emit("position")
                terms = [self.emit("mul", self.emit(axis, position), self.constant(col))
                         for axis, col in zip("xyz", inverse.to_3x3().col)]
                return self.emit("add", self.emit("add", *terms[:2]),
                                 self.emit("add", terms[2], self.constant(inverse.translation)))
            if key in {"Camera", "Window"}:
                return self.camera_value(key)
            if key == "Reflection":
                return self.emit("reflection")
            if key == "Normal":
                return self.object_normal()
            if socket.identifier == "UV":
                return self.uv("")
            if socket.identifier == "Generated" or (socket.identifier == "Object" and not node.object):
                return self.local_position(socket.identifier == "Generated")
        if kind == "PARTICLE_INFO" and socket.identifier in {"Index", "Random"}:
            self.per_instance = True
            return self.constant(self.particle_index if socket.identifier == "Index" else index_random(self.particle_index))
        if kind == "HAIR_INFO" and self.particle_path and socket.identifier in {"Length", "Thickness", "Tangent Normal"}:
            key = "axis" if socket.identifier == "Tangent Normal" else "dimensions"
            data = self.emit("attribute", self.strand_slot(key))
            if key == "dimensions":
                return self.emit("x" if socket.identifier == "Length" else "y", data)
            axis = self.unit_vector(data)
            view = self.emit("incoming")
            along = self.sum_components(self.emit("mul", axis, view))
            return self.unit_vector(self.emit("sub", view, self.emit("mul", axis, along)))
        if kind == "HAIR_INFO" and self.particle_path and socket.identifier == "Random":
            self.strand_random = True
            return self.emit("x", self.emit("uv"))
        if kind == "POINT_INFO":
            if self.ob is None or self.ob.type != "POINTCLOUD":
                # Cycles reads point attributes as zero on any other geometry.
                return self.constant((0, 0, 0) if socket.identifier == "Position" else 0)
            self.per_instance = True
            if socket.identifier == "Random":
                return self.emit("x", self.emit("attribute", self.attribute_slot(POINT_RANDOM)))
            slot = self.attribute_slot(POINT_CENTER)
            return self.emit("attribute" if socket.identifier == "Position" else "attribute_alpha", slot)
        if kind == "HAIR_INFO" and self.curve_keys and socket.identifier == "Intercept":
            return self.emit("x", self.emit("attribute", self.strand_slot("intercept")))
        if kind == "HAIR_INFO" and self.particle_path and socket.identifier == "Intercept":
            # Strand geometry reserves V for the normalized path parameter.
            return self.emit("y", self.emit("uv"))
        if kind == "HAIR_INFO" and self.particle_path and socket.identifier == "Is Strand":
            return self.constant(1)
        if kind == "HAIR_INFO" and not self.particle_path:
            # Cycles reads curve attributes as zero on any other geometry.
            if socket.identifier == "Tangent Normal":
                return self.constant((0, 0, 0))
            return self.constant(0)
        if kind in {"UVMAP", "TEX_COORD"} and node.from_instancer and socket.identifier == "UV" and self.instance_uv is not None:
            self.per_instance = True
            return self.constant((*self.instance_uv, 0))
        if kind == "UVMAP" and (not node.from_instancer or self.particle_path):
            return self.uv(node.uv_map)
        if kind == "MATERIAL_RAYCAST":
            if self.render_mesh is None or not hasattr(self, "query_object"):
                raise ValueError("Raycast requires a mesh surface")
            self.per_instance = True
            position, direction, length = node.inputs[:3]
            origin = read(position) if position.is_linked else self.emit("position")
            ray = read(direction) if direction.is_linked else self.emit("normal")
            flags = int(node.only_local) | (2 if not position.is_linked else 0)
            field = {"Hit Position": 1, "Hit Normal": 2}.get(socket.identifier, 0)
            lane = {"Is Hit": "x", "Self Hit": "y", "Hit Distance": "z"}.get(socket.identifier)
            if socket.identifier.startswith("Attribute_"):
                source = node.inputs[3 + int(socket.identifier.split("_")[1])]
                if source.is_linked or source.default_value not in self.query_attributes:
                    raise ValueError("unsupported Raycast attribute " + source.name)
                slot = self.query_attributes.index(source.default_value)
                field = 3 + 2*slot + int(socket.identifier.endswith("_Alpha"))
                if socket.type == "VALUE":
                    lane = "x"
            value = self.emit("raycast", origin, ray, read(length), str(self.query_object), str(flags), str(field))
            return self.emit(lane, value) if lane else value
        if kind == "ShaderNodeRadialTiling":
            vector = node.inputs["Vector"]
            position = read(vector) if vector.is_linked else self.local_position(True)
            x, y = (self.emit(k, position) for k in "xy")
            angle = self.emit("div", self.emit("atan2", y, x), self.constant(math.tau))
            if socket.name == "Segment ID":
                turns = self.emit("sub", angle, self.emit("floor", angle))
                sides = self.emit("max", read(node.inputs["Sides"]), self.constant(2))
                return self.emit("floor", self.emit("mul", sides, turns))
            if node.inputs["Sides"].is_linked or node.inputs["Roundness"].is_linked:
                raise ValueError("Radial Tiling requires uniform Sides and Roundness")
            key = ("radial", node.inputs["Sides"].default_value, node.inputs["Roundness"].default_value,
                   node.normalize, socket.name)
            if key not in self.images:
                self.images[key] = ("t%d" % len(self.images), *radial_pixels(*key[1:]))
            name, (_, pixels), lo, scale = self.images[key]
            u = self.emit("add", angle, self.constant(.5))
            radius = self.emit("sqrt", self.emit("add", self.emit("mul", x, x), self.emit("mul", y, y)))
            denom = self.emit("add", radius, self.constant(1))
            offset = .5 / pixels.shape[0]
            v = self.emit("min", self.emit("add", self.emit("div", radius, denom), self.constant(offset)),
                          self.constant(1-offset))
            uv = self.emit("combine", u, v, self.constant(0))
            sample = self.emit("image", name, "linear", uv)
            field = self.emit("add", self.emit("mul", sample, self.constant(scale)), self.constant(lo))
            along = self.emit("x", field)
            if socket.name != "Segment Coordinates":
                return along
            distance = self.emit("mul", radius, self.emit("y", field))
            if not node.normalize:
                along = self.emit("mul", along, denom)
                distance = self.emit("sub", distance, self.constant(1))
            return self.emit("combine", along, distance, self.constant(0))
        if kind == "TEX_IES" or (kind == "TEX_SKY" and node.sky_type in {"PREETHAM", "HOSEK_WILKIE"}):
            # Only the directional response is tabulated. Position, direction
            # and strength remain live, including on sampled mesh emitters.
            if kind == "TEX_IES":
                if node.mode != "INTERNAL" or not node.ies:
                    raise ValueError("expected a packed IES profile")
                key = ("IES", node.ies.original)
            else:
                key = (node.sky_type, tuple(node.sun_direction), node.turbidity, node.ground_albedo)
            if key not in self.images:
                self.images[key] = ("t%d" % len(self.images), *directional_texture(*key))
            name, _, lo, scale = self.images[key]
            vector = node.inputs["Vector"]
            if vector.is_linked:
                direction = read(vector)
            else:
                direction = self.to_object_normal(self.emit("incoming")) if kind == "TEX_IES" else self.local_position(True)
            d = direction if kind == "TEX_IES" else self.embedded_mapping(node, direction)
            # Cycles Sky uses acos(z) directly even for a non-unit vector.
            if kind == "TEX_IES":
                d = self.unit_vector(d)
            x, y, z = (self.emit(k, d) for k in "xyz")
            u = self.emit("div", self.emit("atan2", y, x), self.constant(-math.tau))
            v = self.emit("div", self.emit("asin", z), self.constant(math.pi))
            pole = .5 - .5 / SKY_SIZE[1]
            v = self.emit("clamp", v, self.constant(-pole), self.constant(pole))
            uv = self.emit("add", self.emit("combine", u, v, self.constant(0)), self.constant(.5))
            value = self.emit("mul", self.emit("image", name, "linear", uv), self.constant(scale))
            if lo:
                value = self.emit("add", value, self.constant(lo))
            if kind == "TEX_IES":
                return self.emit("mul", self.emit("x", value), read(node.inputs["Strength"]))
            return value
        if kind == "TEX_ENVIRONMENT" and socket.identifier == "Color":
            if not node.image or node.projection not in {"EQUIRECTANGULAR", "MIRROR_BALL"} or node.interpolation != "Linear":
                raise ValueError("expected a linear equirectangular map")
            key = ("environment", node.image.original)
            if key not in self.images:
                lo, scale, pixels = image_pixels(node.image.original, environment=True, channel="Color")
                self.images[key] = ("t%d" % len(self.images), pixels, lo, scale)
            name, _, lo, scale = self.images[key]
            vec = node.inputs["Vector"]
            direction = read(vec) if vec.is_linked else self.emit("position")
            d = self.unit_vector(self.embedded_mapping(node, direction))
            x, y, z = (self.emit(k, d) for k in "xyz")
            if node.projection == "MIRROR_BALL":
                divisor = self.emit("sqrt", self.emit("mul", self.constant(8), self.emit("sub", self.constant(1), y)))
                u, v = self.emit("div", x, divisor), self.emit("div", z, divisor)
            else:
                u = self.emit("div", self.emit("atan2", y, x), self.constant(-math.tau))
                v = self.emit("div", self.emit("asin", z), self.constant(math.pi))
            uv = self.emit("add", self.emit("combine", u, v, self.constant(0)), self.constant(.5))
            value = self.emit("mul", self.emit("image", name, "linear", uv), self.constant(scale))
            return self.emit("add", value, self.constant(lo)) if lo else value
        if kind == "TEX_IMAGE" and socket.identifier in {"Color", "Alpha"}:
            if node.image is None:
                # An unassigned socket is Cycles' opaque magenta sentinel.
                # Assigned but unreadable files still raise an image diagnostic.
                return self.constant(1 if socket.identifier == "Alpha" else (1, 0, 1))
            vector = node.inputs["Vector"]
            coord = read(vector) if vector.is_linked else self.uv("")
            coord = self.embedded_mapping(node, coord)
            mode = image_filter(node, "shader image", graph=True)
            if node.projection in {"SPHERE", "TUBE"}:
                square = self.emit("sub", self.emit("mul", coord, self.constant(2)), self.constant(1))
                coord = self.emit("project_uv", "1" if node.projection == "TUBE" else "0", square)
            image = node.image.original
            def tile_sample(channel, coord, tile=None):
                frame = sequence_path(node) if image.source == "SEQUENCE" else None
                key = (image, channel, frame, tile.tile_number if tile else None)
                if key not in self.images:
                    if tile:
                        import tempfile
                        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(tile.filepath)[1]) as file:
                            file.write(tile.packed_file.data)
                            file.flush()
                            lo, scale, pixels = external_pixels(image, file.name, channel)
                    elif frame:
                        lo, scale, pixels = external_pixels(image, frame, channel)
                    else:
                        lo, scale, pixels = image_pixels(image, channel=channel)
                    self.images[key] = ("t%d" % len(self.images), pixels, lo, scale)
                _, _, lo, scale = self.images[key]
                if lo and node.extension == "CLIP":
                    raise ValueError("signed image with Clip extension")
                name = self.images[key][0]
                if node.projection == "BOX":
                    rgb = self.box_image(name, mode, coord, node.projection_blend)
                else:
                    rgb = self.emit("image", name, mode, coord)
                if scale != 1:
                    rgb = self.emit("mul", rgb, self.constant(scale))
                return self.emit("add", rgb, self.constant(lo)) if lo else rgb

            def sample(channel):
                if image.source != "TILED":
                    return tile_sample(channel, coord)
                tiles = {p.tile_number: p for p in image.packed_files}
                if node.projection != "FLAT" or set(tiles) != {t.number for t in image.tiles}:
                    raise ValueError("UDIM requires flat projection and all tiles packed")
                # Select the image before filtering, and keep its own resolution.
                result = self.constant((1, 1, 1) if channel == "Alpha" else (1, 0, 1))
                cell = self.emit("floor", coord)
                for number, tile in tiles.items():
                    y, x = divmod(number - 1001, 10)
                    origin = self.constant((x, y, 0))
                    diff = self.emit("sub", cell, origin)
                    square = self.emit("mul", diff, diff)
                    outside = self.saturate(self.emit("add", self.emit("x", square), self.emit("y", square)))
                    value = tile_sample(channel, self.emit("sub", coord, origin), tile)
                    result = self.emit("mix", outside, value, result)
                return result

            if socket.identifier == "Alpha":
                return self.emit("x", sample("Alpha"))
            unassociate = (node.outputs["Alpha"].is_linked and image.alpha_mode not in {"NONE", "CHANNEL_PACKED"}
                           and not image.colorspace_settings.is_data)
            encoded = (straight_tiff_tiles(image) and not image.packed_file) or (
                unassociate and not image.is_float and image.colorspace_settings.name == "sRGB")
            color = sample("Encoded" if encoded else "Color")
            if unassociate:
                alpha = self.emit("x", sample("Alpha"))
                color = self.emit("div", color, alpha)
            return self.emit("srgb_to_linear", "0", color) if encoded else color
        if kind in {"CURVE_RGB", "CURVE_VEC"}:
            # Resolve uniform colors through group boundaries without folding
            # the factor, which may itself vary over the surface.
            uniform = self if isinstance(self, EvaluatedGraph) else EvaluatedGraph()
            mapping = node.mapping
            try:
                color = uniform.input(inputs[1], path)
            except ValueError:
                if isinstance(self, EvaluatedGraph) or (kind == "CURVE_RGB" and mapping.tone != "STANDARD"):
                    raise
                return self.spatial_curves(node, read(inputs[0]), read(inputs[1]))
            if color.ndim != 1 or (kind == "CURVE_RGB" and mapping.tone != "STANDARD"):
                raise ValueError("unsupported Curves tone or spatial input")
            mapping.initialize()

            def channel(i, x):
                if kind == "CURVE_VEC":
                    return mapping.evaluate(mapping.curves[i], float(x))
                # Shader curves use the combined and per-channel tables directly.
                combined = mapping.evaluate(mapping.curves[3], float(x))
                return mapping.evaluate(mapping.curves[i], combined)
            adjusted = self.constant(tuple(channel(i, x) for i, x in enumerate(color)))
            return self.emit("mix", read(inputs[0]), self.constant(tuple(map(float, color))), adjusted)
        if kind == "HUE_SAT":
            hue, saturation, value, factor, color = map(read, inputs)
            hsv = self.emit("rgb_to_hsv", "0", color)
            h = self.emit("add", self.emit("x", hsv), self.emit("sub", hue, self.constant(.5)))
            h = self.emit("sub", h, self.emit("floor", h))
            s = self.saturate(self.emit("mul", self.emit("y", hsv), saturation))
            v = self.emit("mul", self.emit("z", hsv), value)
            adjusted = self.emit("hsv_to_rgb", "0", self.emit("combine", h, s, v))
            return self.emit("max", self.emit("mix", factor, color, adjusted), self.constant(0))
        if kind == "COMBINE_COLOR" and node.mode == "HSV":
            return self.emit("hsv_to_rgb", "0", self.emit("combine", *map(read, inputs[:3])))
        if kind == "SEPARATE_COLOR" and node.mode == "HSV":
            hsv = self.emit("rgb_to_hsv", "0", read(inputs[0]))
            return self.emit("xyz"[list(node.outputs).index(socket)], hsv)
        if kind in {"COMBINE_COLOR", "SEPARATE_COLOR"} and node.mode != "RGB":
            raise ValueError("unsupported %s mode %s" % (node.bl_label, node.mode))
        if kind in {"COMBXYZ", "COMBINE_COLOR", "COMBRGB"}:
            return self.emit("combine", *(read(s) for s in inputs[:3]))
        if kind in {"SEPXYZ", "SEPARATE_COLOR", "SEPRGB"}:
            for axis, output in zip("xyz", node.outputs):
                if output == socket:
                    return self.emit(axis, read(inputs[0]))
        if kind in {"MATH", "VECT_MATH"}:
            op = node.operation
            if op in self.unary:
                value = self.emit(self.unary[op], read(inputs[0]))
            elif op in self.arithmetic or op == "SCALE":
                value = self.emit(self.arithmetic.get(op, "mul"), read(inputs[0]), read(inputs[1]))
            elif op == "ROUND":
                value = self.emit("floor", self.emit("add", read(inputs[0]), self.constant(.5)))
            elif op == "SNAP":
                a, b = map(read, inputs[:2])
                value = self.emit("mul", b, self.emit("floor", self.emit("div", a, b)))
            elif op == "WRAP":
                a, high, low = map(read, inputs[:3])
                value = self.emit("add", low, self.emit("floor_mod", self.emit("sub", a, low),
                                                       self.emit("sub", high, low)))
            elif op in {"SMOOTH_MIN", "SMOOTH_MAX"}:
                a, b, k = map(read, inputs[:3])
                delta = self.emit("max", self.emit("sub", a, b), self.emit("sub", b, a))
                h = self.emit("div", self.emit("max", self.emit("sub", k, delta), self.constant(0)), k)
                correction = self.emit("div", self.emit("mul", k, self.emit("pow", h, self.constant(3))),
                                       self.constant(6))
                minimum = op == "SMOOTH_MIN"
                value = self.emit("sub" if minimum else "add", self.emit("min" if minimum else "max", a, b), correction)
            elif op == "CROSS_PRODUCT":
                a, b = map(read, inputs[:2])
                def component(i, j):
                    return self.emit("sub", self.emit("mul", self.emit(i, a), self.emit(j, b)),
                                     self.emit("mul", self.emit(j, a), self.emit(i, b)))
                value = self.emit("combine", component("y", "z"), component("z", "x"), component("x", "y"))
            elif op in {"PROJECT", "REFLECT", "REFRACT", "FACEFORWARD"}:
                a, b = map(read, inputs[:2])
                def dot(x, y):
                    return self.sum_components(self.emit("mul", x, y))
                if op == "PROJECT":
                    value = self.emit("mul", b, self.emit("div", dot(a, b), dot(b, b)))
                elif op == "FACEFORWARD":
                    sign = self.emit("ceil", self.saturate(self.emit("mul", self.constant(-1), dot(b, read(inputs[2])))))
                    value = self.emit("mix", sign, self.emit("mul", a, self.constant(-1)), a)
                else:
                    normal = self.unit_vector(b)
                    cosine = dot(a, normal)
                    if op == "REFLECT":
                        value = self.emit("sub", a, self.emit("mul", normal, self.emit("mul", self.constant(2), cosine)))
                    else:
                        eta = read(inputs[-1])
                        one = self.constant(1)
                        k = self.emit("sub", one, self.emit("mul", self.emit("mul", eta, eta),
                                      self.emit("sub", one, self.emit("mul", cosine, cosine))))
                        scale = self.emit("add", self.emit("mul", eta, cosine), self.emit("sqrt", k))
                        refracted = self.emit("sub", self.emit("mul", eta, a), self.emit("mul", scale, normal))
                        tir = self.emit("ceil", self.saturate(self.emit("mul", self.constant(-1), k)))
                        value = self.emit("mul", refracted, self.emit("sub", one, tir))
            elif op == "TRUNC":
                a = read(inputs[0])
                value = self.emit("clamp", self.constant(0), self.emit("floor", a), self.emit("ceil", a))
            elif op in {"LESS_THAN", "GREATER_THAN", "COMPARE"}:
                a, b = map(read, inputs[:2])
                delta = self.emit("sub", b, a) if op == "LESS_THAN" else self.emit("sub", a, b)
                if op == "COMPARE":
                    distance = self.emit("max", delta, self.emit("sub", self.constant(0), delta))
                    tolerance = self.emit("max", read(inputs[2]), self.constant(2 ** -23))
                    outside = self.emit("ceil", self.saturate(self.emit("sub", distance, tolerance)))
                    value = self.emit("sub", self.constant(1), outside)
                else:
                    value = self.emit("ceil", self.saturate(delta))
            elif op == "PINGPONG":
                a, scale = map(read, inputs[:2])
                period = self.emit("add", scale, scale)
                phase = self.emit("div", self.emit("sub", a, scale), period)
                wave = self.emit("sub", self.emit("mul", self.emit("fract", phase), period), scale)
                value = self.emit("max", wave, self.emit("mul", wave, self.constant(-1)))
            elif op == "MULTIPLY_ADD":
                a, b, c = map(read, inputs)
                value = self.emit("add", self.emit("mul", a, b), c)
            elif op == "DOT_PRODUCT":
                value = self.sum_components(self.emit("mul", *map(read, inputs)))
            elif op in {"LENGTH", "DISTANCE", "NORMALIZE"}:
                a = read(inputs[0])
                if op == "DISTANCE":
                    a = self.emit("sub", a, read(inputs[1]))
                length = self.emit("sqrt", self.sum_components(self.emit("mul", a, a)))
                value = self.emit("div", a, length) if op == "NORMALIZE" else length
            elif op == "ABSOLUTE":
                a = read(inputs[0])
                value = self.emit("max", a, self.emit("mul", a, self.constant(-1)))
            else:
                raise ValueError("unsupported %s operation %s" % (node.bl_label, op))
            return self.saturate(value) if kind == "MATH" and node.use_clamp else value
        if kind == "MAPPING":
            return self.mapping(node, read)
        if kind == "MAP_RANGE":
            return self.map_range(node, inputs, read)
        if kind == "VALTORGB":
            return self.color_ramp(node, socket, read)
        if kind == "CLAMP":
            value, low, high = map(read, inputs)
            if node.clamp_type == "RANGE":
                low, high = self.emit("min", low, high), self.emit("max", low, high)
            return self.emit("clamp", value, low, high)
        if kind in {"MIX", "MIX_RGB"}:
            legacy = kind == "MIX_RGB"
            if legacy and node.use_alpha:
                raise ValueError("unsupported MixRGB alpha")
            if not legacy and (node.data_type not in {"FLOAT", "VECTOR", "RGBA"} or inputs[0].type != "VALUE"):
                raise ValueError("unsupported Mix type or non-uniform factor")
            factor, a, b = map(read, inputs)
            if legacy or node.clamp_factor:
                factor = self.saturate(factor)
            color = legacy or node.data_type == "RGBA"
            if color and node.blend_type != "MIX":
                value = self.blend_color(node.blend_type, factor, a, b)
            else:
                value = self.emit("mix", factor, a, b)
            clamp = node.use_clamp if legacy else color and node.clamp_result
            return self.saturate(value) if clamp else value
        raise ValueError("unsupported shader node %s (%s.%s)" % (node.bl_label, node.name, socket.name))


class RadianceGraph(ShaderGraph):
    """The same typed program with an emission-only closure root."""

    def __init__(self, images, instance=None):
        ob = instance.object if instance else None
        super().__init__(images, ob, instance.matrix_world if instance else Matrix.Identity(4))
        self.distant = not ob or ob.data.type == "SUN"
        if instance:
            self.random = object_random(instance)

    def compose(self, node, path):
        if node.type == "BACKGROUND":
            color = self.input(node.inputs["Color"], path)
            strength = self.input(node.inputs["Strength"], path)
            return Surface(self.emit("closure_radiance", self.emit("mul", color, strength)), True)
        if node.type not in {"EMISSION", "MIX_SHADER", "ADD_SHADER", "REROUTE"}:
            raise ValueError("unsupported radiance closure " + node.name)
        return super().compose(node, path)

    def local_position(self, generated):
        return super().local_position(False) if self.ob else self.emit("position")

    def uv(self, layer):
        # Implicit Image Texture coordinates and explicit UV/Parametric
        # sockets use the same emitter projection.
        if not self.ob:
            return self.constant((0, 0, 0))
        light = self.ob.data
        if light.type == "AREA":
            uv = super().uv(layer)
            # The area record reverses U on reflected transforms to preserve
            # the emitting side. Cycles UVs still follow the original local X.
            if self.world.to_3x3().determinant() < 0:
                u = self.emit("sub", self.constant(1), self.emit("x", uv))
                return self.emit("combine", u, self.emit("y", uv), self.constant(0))
            return uv
        try:
            inverse = self.world.to_3x3().inverted()
        except ValueError as error:
            raise ValueError("singular lamp transform") from error
        direction = self.emit("normal" if light.type == "POINT" else "incoming")
        x, y, z = (self.emit("mul", self.emit(k, direction), self.constant(v))
                   for k, v in zip("xyz", inverse.col))
        local = self.emit("add", self.emit("add", x, y), z)
        if light.type == "POINT":
            return self.emit("project_uv", "0", local)
        if light.type == "SPOT":
            scale = -.5 / math.tan(light.spot_size * .5)
            factor = self.emit("div", self.constant(scale), self.emit("z", local))
        elif light.type == "SUN":
            axis = self.world.to_3x3().col[2].normalized()
            delta = self.emit("sub", direction, self.constant(axis))
            length = self.emit("sqrt", self.sum_components(self.emit("mul", delta, delta)))
            scale = -.5 / math.sin(light.angle * .25) if light.angle else 0
            factor = self.emit("div", self.constant(scale), length)
        else:
            raise ValueError("unsupported lamp UV")
        uv = self.emit("add", self.constant(.5), self.emit("mul", local, factor))
        return self.emit("combine", self.emit("x", uv), self.emit("y", uv), self.constant(0))

    def lower(self, node, socket, path):
        if node.type == "LIGHT_PATH" and socket.identifier == "Ray Length":
            return self.emit("ray_length")
        if not self.ob and node.type == "TEX_COORD" and socket.identifier in {"Normal", "Reflection"}:
            return self.emit("incoming")
        if node.type == "NEW_GEOMETRY" and socket.identifier == "Parametric":
            return self.uv("")
        if node.type in {"ATTRIBUTE", "VERTEX_COLOR", "TANGENT", "NORMAL_MAP", "BUMP", "UV_MAP"}:
            raise ValueError("unsupported emitter attribute " + node.name)
        if not self.ob and node.type == "OBJECT_INFO":
            raise ValueError("Object Info has no world instance")
        return super().lower(node, socket, path)


class EvaluatedGraph(ShaderGraph):
    """Lower the same socket graph for uniform outputs or a mesh's point domain.

    Surface programs emit device instructions. These domains instead evaluate
    the instructions at export time, rejecting unavailable runtime inputs.
    """

    def __init__(self, *, camera=None, mesh=None, generated=None):
        super().__init__({}, None, None)
        self.camera = camera
        self.mesh = mesh
        self.generated = generated
        self.remaining = 4096

    def lower(self, node, socket, path):
        if (node.type == "TEX_COORD" and socket.identifier == "Generated"
                and not node.from_instancer and self.generated is not None):
            return self.generated
        if node.type == "LIGHT_PATH" and socket.identifier == "Is Camera Ray" and self.camera is not None:
            return self.constant(float(self.camera))
        if node.type == "OBJECT_INFO" and self.ob is not None:
            return super().lower(node, socket, path)
        if node.type == "ATTRIBUTE" and self.mesh is not None and node.attribute_type == "GEOMETRY":
            import numpy as np
            attr = self.mesh.attributes.get(node.attribute_name)
            if not attr or attr.domain != "POINT":
                raise ValueError("expected a point-domain attribute")
            if attr.data_type in {"FLOAT", "INT", "BOOLEAN"}:
                rgba = [(float(p.value),)*3 + (1.,) for p in attr.data]
            elif attr.data_type == "QUATERNION":
                rgba = [tuple(p.value) for p in attr.data]
            elif attr.data_type == "FLOAT4":
                rgba = [tuple(p.vector) for p in attr.data]
            elif attr.data_type in {"FLOAT_VECTOR", "FLOAT2"}:
                rgba = [(*p.vector, *([0.]*(3-len(p.vector))), 1.) for p in attr.data]
            elif attr.data_type in {"FLOAT_COLOR", "BYTE_COLOR"}:
                rgba = [tuple(p.color) for p in attr.data]
            else:
                raise ValueError("unsupported point attribute " + attr.data_type)
            values = np.asarray(rgba, dtype=np.float32)
            if socket.name == "Alpha":
                return values[:, 3:]
            if socket.name == "Fac":
                return values[:, :3].mean(axis=1, keepdims=True)
            return values[:, :3]
        if node.type == "ATTRIBUTE" and node.attribute_type == "VIEW_LAYER":
            return super().lower(node, socket, path)
        if node.type not in {"INPUT_STRING", "STRING_LENGTH", "SLICE_STRING", "FunctionNodeMatchString",
                             "INPUT_VECTOR", "INPUT_INT", "GROUP", "GROUP_INPUT", "REROUTE", "VALUE", "RGB", "MATH", "VECT_MATH",
                             "CLAMP", "MIX", "MIX_RGB", "MAP_RANGE", "COMBXYZ", "COMBRGB", "COMBINE_COLOR",
                             "SEPXYZ", "SEPRGB", "SEPARATE_COLOR", "RGBTOBW", "INVERT", "BRIGHTCONTRAST",
                             "MAPPING", "VALTORGB", "HUE_SAT", "TEX_GRADIENT", "TEX_CHECKER",
                             "CURVE_VEC", "CURVE_RGB", "GAMMA"}:
            raise ValueError("unsupported uniform graph node " + node.name)
        return super().lower(node, socket, path)

    def local_position(self, generated):
        if generated and self.generated is not None:
            return self.generated
        raise ValueError("texture requires spatial coordinates")

    def compose(self, node, path):
        if node.type == "BACKGROUND":
            strength = self.input(node.inputs["Strength"], path)
            if not strength.any():
                return Surface(self.constant((0, 0, 0)))
            return Surface(self.emit("mul", self.input(node.inputs["Color"], path), strength), True)
        if node.type not in {"EMISSION", "ADD_SHADER", "MIX_SHADER", "REROUTE"}:
            raise ValueError("unsupported emission closure " + node.name)
        return super().compose(node, path)

    def constant(self, value):
        import numpy as np
        return np.atleast_1d(np.asarray(value, dtype=np.float32))[:3]

    def color_ramp(self, node, socket, read):
        import numpy as np
        x = read(node.inputs["Fac"])
        if x.ndim != 1:
            return super().color_ramp(node, socket, read)
        rgba = node.color_ramp.evaluate(float(x[0]))
        return self.constant(rgba[3] if socket.identifier == "Alpha" else rgba)

    def emit(self, op, *args):
        import numpy as np
        if op == "integer":
            return np.array([int(args[0])], dtype=np.int32)
        if op == "gamma":
            _, rgb, gamma = args
            return np.where(gamma == 0, 1, np.where(rgb > 0, np.maximum(rgb, 0)**gamma, rgb))
        if op == "checker":
            _, xyz, scale = args
            cells = np.abs(np.floor((xyz*scale + 1e-6)*.999999))
            return (np.sum(cells, axis=-1, keepdims=True) % 2 == 0).astype(np.float32)
        if op == "gradient":
            mode, xyz = args
            x, y = xyz[..., :1], xyz[..., 1:2]
            t = np.clip(x, 0, 1)
            if mode in {"5", "6"}:
                r = np.maximum(.999999 - np.linalg.norm(xyz, axis=-1, keepdims=True), 0)
                return r*r if mode == "5" else r
            return np.clip((x, t*t, t*t*(3-2*t), (x+y)*.5, np.arctan2(y, x)/math.tau+.5)[int(mode)], 0, 1)
        if op == "rgb_to_hsv":
            rgb = args[1]
            r, g, b = np.moveaxis(rgb, -1, 0)
            v = np.max(rgb, axis=-1)
            d = v - np.min(rgb, axis=-1)
            h = np.where(v == r, (g-b)/d, np.where(v == g, 2+(b-r)/d, 4+(r-g)/d))
            valid = (v != 0) & (d != 0)
            return np.stack((np.where(valid, (h/6)%1, 0), np.where(valid, d/v, 0), v), axis=-1)
        if op == "hsv_to_rgb":
            h, s, v = np.split(args[1], 3, axis=-1)
            h = np.where(h == 1, 0, h)*6
            h = np.where((h < 0) | (h >= 6), 5 + (h - np.floor(h)), h)
            channels = np.concatenate((np.abs(h-3)-1, 2-np.abs(h-2), 2-np.abs(h-4)), axis=-1)
            return v*(1+s*(np.clip(channels, 0, 1)-1))
        if op == "closure_radiance":
            return args[0]
        if op == "closure_empty":
            return self.constant((0, 0, 0))
        if op in {"x", "y", "z"}:
            i = "xyz".index(op)
            return args[0][..., i:i+1]
        if op == "combine":
            return np.concatenate(np.broadcast_arrays(*args), axis=-1)
        if op in {"mix", "closure_mix"}:
            t, a, b = args
            return (1-t)*a + t*b
        if op == "clamp":
            return np.clip(*args)
        if op in {"div", "floor_mod", "mod"}:
            a, b = np.broadcast_arrays(*args)
            if op != "div":
                fn = np.mod if op == "floor_mod" else np.fmod
                return fn(a, b, out=np.zeros_like(a), where=b != 0)
            return np.divide(a, b, out=np.zeros_like(a), where=b != 0)
        if op == "sqrt":
            return np.sqrt(np.maximum(args[0], 0))
        if op == "fract":
            return args[0] - np.floor(args[0])
        fn = {"add": np.add, "closure_add": np.add, "sub": np.subtract, "mul": np.multiply,
              "closure_emission": np.multiply, "min": np.minimum, "max": np.maximum, "abs": np.abs,
              "floor": np.floor, "ceil": np.ceil, "sin": np.sin, "cos": np.cos, "pow": np.power}.get(op)
        if fn is None:
            raise ValueError("unsupported export-time operation " + op)
        return fn(*args)

    def read(self, socket):
        import numpy as np
        self.remaining = 4096
        with np.errstate(all="ignore"):
            value = self.input(socket, ())
        if isinstance(value, Surface):
            value = value.id
        if not np.isfinite(value).all():
            raise ValueError("non-finite graph result")
        return value


def view_layer_value(name, output):
    # Only RNA property lookup is allowed. Never evaluate a path as Python.
    return numeric_attribute((bpy.context.view_layer, bpy.context.scene, bpy.context.scene.world),
                             name, output, "View Layer")


def numeric_attribute(owners, name, output, domain):
    for owner in owners:
        if owner is None:
            continue
        try:
            value = owner[name] if name in owner else owner.path_resolve(name)
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(value, (int, float)):
            rgb, alpha = (float(value),)*3, 1.
        elif not isinstance(value, str) and hasattr(value, "__len__") and 1 <= len(value) <= 4:
            if not all(isinstance(x, (float, int)) for x in value):
                continue
            rgb = tuple(value[:3]) + (0.,)*max(0, 3-len(value))
            alpha = value[3] if len(value) == 4 else 1.
        else:
            continue
        if output == "Alpha":
            return alpha
        return sum(rgb)/3 if output == "Fac" else rgb
    if domain == "Object":
        # Cycles supplies zero for missing per-object custom properties.
        return 0. if output in {"Alpha", "Fac"} else (0., 0., 0.)
    raise ValueError("missing numeric View Layer attribute %r" % name)


def mesh_pointiness(mesh):
    """Cycles two-ring curvature on the evaluated mesh, welding split normals."""
    from collections import defaultdict
    vertices = mesh.vertices
    welded = {}
    ids = [welded.setdefault(tuple(v.co), v.index) for v in vertices]
    normals = defaultdict(lambda: Vector((0, 0, 0)))
    adjacent = defaultdict(set)
    for v in vertices:
        normals[ids[v.index]] += v.normal
    for edge in mesh.edges:
        a, b = (ids[i] for i in edge.vertices)
        if a != b:
            adjacent[a].add(b)
            adjacent[b].add(a)
    angles = {}
    for i, normal in normals.items():
        ring = adjacent[i]
        if not ring:
            angles[i] = 0.
            continue
        origin = vertices[i].co
        direction = sum(((vertices[j].co-origin).normalized() for j in ring), Vector())
        cosine = direction.dot(normal.normalized()) / len(ring)
        angles[i] = math.acos(max(-1., min(1., cosine))) / math.pi
    blurred = {i: (angle + sum(angles[j] for j in adjacent[i])) / (1 + len(adjacent[i]))
               for i, angle in angles.items()}
    return [blurred[i] for i in ids]


def attribute_value(attr, index):
    """One attribute element as the four numbers of a graph_attr corner."""
    item = attr.data[index]
    if attr.data_type in {"FLOAT_COLOR", "BYTE_COLOR"}:
        return tuple(item.color)
    if attr.data_type == "QUATERNION":
        return tuple(item.value)
    if attr.data_type == "FLOAT4":
        return tuple(item.vector)
    if attr.data_type in {"FLOAT_VECTOR", "FLOAT2"}:
        return (*item.vector, *([0] * (3-len(item.vector))), 1)
    return (float(item.value),) * 3 + (1,)


def object_random(inst):
    # Cycles object ID convention (Blender 5.3, blender/object.cpp).
    # Ordinary objects use Jenkins lookup3 on the name hash and a zero word.
    if inst.is_instance:
        return (inst.random_id & 0xffffffff) / 2**32
    key = 0
    for byte in inst.object.name.encode():
        key = (37*key + byte) & 0xffffffff
    return index_random(key)


def index_random(key):
    seed = 0xdeadbeef + 21
    words = [(seed+key) & 0xffffffff, seed, seed]
    for i, shift in enumerate((14, 11, 25, 16, 4, 14, 24)):
        j = (i+2) % 3
        x = words[j-1]
        words[j] = ((words[j] ^ x) - ((x << shift) | (x >> (32-shift)))) & 0xffffffff
    return words[2] / 2**32


def default_mapping(node):
    m = node.texture_mapping
    return (m.vector_type == "POINT" and not any(m.translation) and not any(m.rotation) and
            tuple(m.scale) == (1, 1, 1) and not m.use_min and not m.use_max and
            (m.mapping_x, m.mapping_y, m.mapping_z) == ("X", "Y", "Z") and m.mapping == "FLAT")


def image_link(socket, images, role="base color"):
    link = active_link(socket)
    node = link.from_node
    if node.type != "TEX_IMAGE" or link.from_socket.name != "Color":
        raise ValueError("unsupported %s link" % role)
    vector = node.inputs["Vector"]
    layer = ""
    if vector.is_linked:
        source = active_link(vector)
        if source.from_node.type == "UVMAP":
            layer = source.from_node.uv_map
        elif source.from_node.type != "TEX_COORD" or source.from_socket.name != "UV":
            raise ValueError("unsupported texture coordinates")
    return (*image_texture(node, images, role), layer)


def image_filter(node, role, *, graph=False):
    if ((not graph and not default_mapping(node)) or
            not node.image or node.image.source not in ({"FILE", "GENERATED", "TILED", "SEQUENCE"} if graph else {"FILE", "GENERATED"}) or
            node.projection not in ({"FLAT", "BOX", "SPHERE", "TUBE"} if graph else {"FLAT"}) or
            node.extension not in ({"REPEAT", "EXTEND", "CLIP", "MIRROR"} if graph else {"REPEAT", "EXTEND"}) or
            node.interpolation not in ({"Linear", "Closest", "Cubic"} if graph else {"Linear", "Closest"})):
        raise ValueError("unsupported %s link" % role)
    mode = node.interpolation.lower()
    if node.extension != "REPEAT" or mode == "cubic":
        mode += "_" + node.extension.lower()
    return mode


def image_texture(node, images, role):
    mode = image_filter(node, role)
    image = node.image.original
    if image not in images:
        images[image] = ("t%d" % len(images), image_pixels(image))
    return images[image][0], mode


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


NoiseRamp = namedtuple("NoiseRamp", "scale detail rough stops")


def noise_ramp(link):
    node = link.from_node
    cr = node.color_ramp
    if (link.from_socket.identifier != "Color" or cr.interpolation != "LINEAR" or cr.color_mode != "RGB" or
            len(cr.elements) != 2 or not cr.elements[0].position < cr.elements[1].position or
            any(not 0 <= c <= 1e12 for e in cr.elements for c in e.color[:3])):
        raise ValueError("unsupported base color ramp")
    stops = tuple(c for e in cr.elements for c in (e.position, *e.color[:3]))
    return NoiseRamp(*noise_link(active_link(node.inputs["Fac"]), "base color ramp"), stops)


def noise_link(link, role, *, world=False, generated=False):
    """Normalized 3D fBM Noise Fac on Object coordinates, or scaled Geometry Position on glass."""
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
    scale, detail, rough, lacunarity, distortion = (
        noise.inputs[k].default_value for k in ("Scale", "Detail", "Roughness", "Lacunarity", "Distortion"))
    if world or generated:
        axes = (1, 1, 1)
        node = coords.from_node
        if node.type == "VECT_MATH" and node.operation == "MULTIPLY" and coords.from_socket.name == "Vector":
            a, b = node.inputs[:2]
            if a.is_linked == b.is_linked:
                raise ValueError("unsupported Bump multiply")
            axes = (b if a.is_linked else a).default_value
            coords = active_link(a if a.is_linked else b)
        if generated:
            require_generated(coords)
        elif coords.from_node.type != "NEW_GEOMETRY" or coords.from_socket.name != "Position":
            raise ValueError("unsupported Bump coordinates")
        scales = tuple(scale * axis for axis in axes)
        if (lacunarity != 2 or not 0 <= detail <= 8 or not 0 <= rough <= 1 or
                not all(abs(x) <= BUMP_MAX for x in (*scales, distortion))):
            raise ValueError("unsupported Bump parameters")
        return (*scales, detail, rough, distortion)
    if (coords.from_node.type != "TEX_COORD" or coords.from_node.object or
            coords.from_socket.name != "Object"):
        raise ValueError("unsupported %s coordinates" % role)
    if (not math.isfinite(scale) or distortion or lacunarity != 2 or not 0 <= detail <= 8 or
            (role == "Overlay" and not detail.is_integer()) or
            not 0 <= rough <= 1):
        raise ValueError("unsupported %s parameters" % role)
    return scale, detail, rough


def bump_link(node, *, world=False):
    """Return strength, signed distance, filter width and noise parameters, or None when inert."""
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
    if not width > 0 or (world and width > BUMP_MAX):
        raise ValueError("unsupported Bump filter width")
    noise = noise_link(active_link(height), "Bump height", world=world)
    distance = max(min(distance, BUMP_MAX), -BUMP_MAX)
    return min(strength, BUMP_MAX), -distance if node.invert else distance, width, *noise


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
    if basis is None:
        for i, loop in enumerate(me.loops):
            p = me.vertices[loop.vertex_index].co
            if p.length:
                uv[2*i] = .5 - math.atan2(p.x, p.y) / math.tau if p.x or p.y else 0.
                uv[2*i+1] = 1 - math.acos(max(-1., min(1., p.z / p.length))) / math.pi
    else:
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
    if basis is None:
        return False, triangle_tangents(me, basis, corners)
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


def packed_channel(socket, *, require_data=True):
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
    if image.type != "TEX_IMAGE" or not image.image or (require_data and not image.image.colorspace_settings.is_data):
        raise ValueError("unsupported link (not a Non-Color Image Texture)")
    return source, channel


# Principled inputs outside the exported model: the zero-Metallic dielectric layer opts in only when each is at
# its off value (a constant 0, Alpha a constant 1). Sockets missing from older Blender versions are off.
UNMODELLED_LAYERS = (("Diffuse Roughness", 0.0), ("Transmission Weight", 0.0), ("Sheen Weight", 0.0),
                     ("Subsurface Weight", 0.0), ("Thin Film Thickness", 0.0), ("Anisotropic", 0.0),
                     ("Alpha", 1.0))


def custom_specular(shader):
    inputs = shader.inputs
    level, ior, tint = inputs["Specular IOR Level"], inputs["IOR"], inputs["Specular Tint"]
    if not level.is_linked and not level.default_value:
        return False
    return (level.is_linked or level.default_value != .5 or ior.is_linked or ior.default_value not in (1., 1.5)
            or tint.is_linked or min(tint.default_value[:3]) < .999999)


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


def coat_image(socket, images):
    """Cycles converts Color to float by scene-linear luminance, after image filtering."""
    if active_link(socket).from_node.type == "TEX_IMAGE":
        source, channel = socket, "luma"
    else:
        source, index = packed_channel(socket, require_data=False)
        channel = ("red", "green", "blue")[index]
    return channel, *image_link(source, images, socket.name)


def coat_params(shader, direct, layer, notes, images):
    inputs = shader.inputs
    weight = inputs.get("Coat Weight")
    if weight is None or (not weight.is_linked and weight.default_value <= 0):
        return ""
    linked = [name + " link" for name in ("Coat IOR", "Coat Tint", "Coat Normal")
              if inputs.get(name) and inputs[name].is_linked]
    # Register new textures only if the complete coat can be exported.
    pending, maps = images.copy(), {}
    for name, marker in (("Coat Weight", "coat_weight"), ("Coat Roughness", "coat_roughness")):
        if inputs[name].is_linked:
            try:
                maps[marker] = coat_image(inputs[name], pending)
            except ValueError as e:
                linked.append("%s link (%s)" % (name, e))
    if linked:
        notes.append(", ".join(linked) + ", ignoring coat")
        return None
    if not direct or emits(shader) or any(inputs.get(name) and
            (inputs[name].is_linked or inputs[name].default_value != off) for name, off in UNMODELLED_LAYERS):
        notes.append("unsupported Coat combination with emission, other layers or indirect shader, ignoring coat")
        return None
    w, r, ior = weight.default_value, inputs["Coat Roughness"].default_value, inputs["Coat IOR"].default_value
    tint = inputs["Coat Tint"].default_value[:3]
    if not (0 <= w <= 1 and 0 <= r <= 1 and 1 <= ior <= 1000 and all(0 <= c <= 1 for c in tint)):
        notes.append("unsupported Coat values, ignoring coat")
        return None
    images.update(pending)
    return " coat " + f(w, r, ior, *tint) + (" nospecular" if layer == "off" else ""), maps


def principled_params(shader, surface, images, graph=None):
    """Return ((metallic, roughness) or None, (texture, mode, layer) or None, (coat suffix, bindings), notes).

    Policy: a Principled surface opts into the principled record when its Metallic and Roughness are both
    linked to the green and red channels (Separate XYZ Y and X, or Separate Color Green and Red) of the same
    Non-Color Image Texture Color, when its constant Metallic is above zero, or when its Metallic is zero and
    its dielectric specular layer is on and supported (see dielectric_layer). An active supported coat also
    opts into this record, including on a diffuse base with specular off. Every other Principled material
    keeps the legacy diffuse-like export of its base color. Unsupported Metallic or Roughness links are warned
    about and read as their default values. Cycles clamps both to [0, 1]; so does the export."""
    notes, values, channels, pending = [], [], [], []
    layer, layer_notes = dielectric_layer(shader)
    for name in ("Metallic", "Roughness"):
        socket = shader.inputs[name]
        channel = None
        if socket.is_linked:
            try:
                channel = packed_channel(socket)
            except ValueError as e:
                pending.append((socket, "%s: %s, using default value" % (name, e)))
        channels.append(channel)
        values.append(socket.default_value)
    if not all(math.isfinite(v) for v in values):
        notes.append("non-finite Metallic or Roughness, using diffuse")
        return None, None, "", notes
    values = tuple(min(max(v, 0.0), 1.0) + 0.0 for v in values)  # +0.0 turns -0.0 into 0.0
    mr, packed_error = None, None
    if all(channels):
        (metal_source, metal), (rough_source, rough) = channels
        same = active_link(metal_source).from_node == active_link(rough_source).from_node
        if same and (metal, rough) == (1, 0):
            try:
                mr = image_link(metal_source, images, "packed Metallic/Roughness")
            except ValueError as e:
                packed_error = str(e)
        else:
            packed_error = "Metallic and Roughness must read green and red of one texture"
    elif any(channels):
        packed_error = "Metallic and Roughness must both be linked to one packed texture"
    if packed_error:
        for name, channel in zip(("Metallic", "Roughness"), channels):
            if channel:
                pending.append((shader.inputs[name], "%s: %s, using default value" % (name, packed_error)))
    try:
        direct = surface is not None and active_link(surface).from_node == shader
    except ValueError:
        direct = False
    coat = coat_params(shader, direct, layer, notes, images)
    use_principled = mr or values[0] > 0 or coat or (layer == "on" and direct and coat is not None)
    for socket, fallback in pending:
        if graph is None or not use_principled:
            notes.append(fallback + (" (material exported as diffuse)" if not use_principled else ""))
        else:
            try:
                graph.bind(socket, socket.name.lower())
            except ValueError as reason:
                notes.append("%s (%s)" % (fallback, reason))
    if not use_principled:
        return None, None, "", notes
    if not direct:
        notes.append("Principled BSDF is not the Surface shader, ignoring Metallic and Roughness")
        return None, None, "", notes
    if mr or values[0] < 1 or (graph and "metallic" in graph.bindings):
        notes += layer_notes
    return values, mr, coat or ("", {}), notes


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


def emission_params(shader, surface, mr, graph=None):
    suffix, notes = legacy_emission(shader, surface, mr)
    if not notes or graph is None:
        return suffix, notes
    principled = shader.type == "BSDF_PRINCIPLED"
    color = shader.inputs["Emission Color" if principled else "Color"]
    strength = shader.inputs["Emission Strength" if principled else "Strength"]
    if not (color.is_linked or strength.is_linked):
        return suffix, notes
    try:
        if active_link(surface).from_node != shader:
            return suffix, notes
        if not principled and graph.ob and graph.ob.type == "POINTCLOUD":
            graph.bind(surface, "surface")
        else:
            source = graph.source(color)
            signed = not principled and source and source.type == "VECTOR"
            graph.bind_all(((color, "emission_vector" if signed else "emission_color"),
                            (strength, "emission_strength")))
    except ValueError as reason:
        return "", ["%s (%s)" % (notes[0], reason)]
    # The suffix also marks emitting materials for object visibility and volume export.
    return " emission 1 1 1", []


def legacy_emission(shader, surface, mr):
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
    """Names of emitting nodes omitted when a Surface graph falls back to the legacy material. Nodes inside a group are reached through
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
    if not output or "Volume" not in output.inputs or output.inputs["Surface"].is_linked:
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
    if not output or "Volume" not in output.inputs or not output.inputs["Volume"].is_linked:
        return None
    try:
        return active_link(output.inputs["Volume"])
    except ValueError:
        return None


def constant_input(node, name):
    s = node.inputs[name]
    if s.is_linked:
        try:
            return tuple(map(float, EvaluatedGraph().read(s)))
        except ValueError as error:
            raise ValueError("%s %s is linked (%s)" % (node.name, name, error)) from error
    v = s.default_value
    v = tuple(v[:3]) if hasattr(v, "__len__") else (float(v),)
    if not all(math.isfinite(x) for x in v):
        raise ValueError("%s %s is not finite" % (node.name, name))
    return v


def require_generated(link):
    if (link.from_node.type != "TEX_COORD" or link.from_socket.name != "Generated"
            or link.from_node.from_instancer):
        raise ValueError("expected Generated coordinates")


def density_map(link):
    node = link.from_node
    if (node.type != "MAP_RANGE" or node.data_type != "FLOAT" or not node.clamp
            or node.interpolation_type != "LINEAR" or link.from_socket.name != "Result"):
        raise ValueError("expected clamped linear Map Range")
    a, b, c, d = (constant_input(node, k)[0] for k in ("From Min", "From Max", "To Min", "To Max"))
    if a == b or min(c, d) < 0 or max(abs(a), abs(b), c, d) > STRENGTH_MAX:
        raise ValueError("invalid density range")
    peak = max(c, d)
    return active_link(node.inputs["Value"]), peak, (a, b, c / (peak or 1), d / (peak or 1))


def noise_density(socket):
    """Remapped fBM, optionally multiplied by remapped distance, in Generated space."""
    product = active_link(socket)
    node = product.from_node
    if node.type == "MATH" and node.operation == "MULTIPLY" and not node.use_clamp:
        terms = [density_map(active_link(i)) for i in node.inputs[:2]]
        if terms[1][0].from_node.type == "TEX_NOISE":
            terms.reverse()
        (noise, peak, remap), (distance, weight, radial) = terms
        vector = distance.from_node
        if vector.type != "VECT_MATH" or vector.operation != "DISTANCE" or distance.from_socket.name != "Value":
            raise ValueError("expected Vector Math Distance")
        a, b = vector.inputs[:2]
        if a.is_linked == b.is_linked:
            raise ValueError("expected one constant distance center")
        require_generated(active_link(a if a.is_linked else b))
        center = tuple((b if a.is_linked else a).default_value)
        if not all(abs(x) <= STRENGTH_MAX for x in center):
            raise ValueError("invalid distance center")
        peak *= weight
    else:
        noise, peak, remap = density_map(product)
        center, radial = (0, 0, 0), (0, 1, 1, 1)
    return peak, (*noise_link(noise, "density", generated=True), *remap, *center, *radial)


def generated_density(socket):
    """Evaluate a spatial scalar graph at lattice vertices, X fastest."""
    import numpy as np
    size = 33
    axis = np.linspace(0, 1, size, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    coordinates = np.stack((x,y,z), axis=-1).reshape(-1, 3)
    values = EvaluatedGraph(generated=coordinates).read(socket)
    if values.shape != (size**3, 1):
        raise ValueError("expected a scalar density field")
    values = np.maximum(values[:, 0], 0.)
    peak = float(values.max())
    if not peak:
        return 0., None
    if peak > STRENGTH_MAX:
        raise ValueError("density exceeds supported range")
    indices = np.flatnonzero(values)
    samples = " ".join("%d %.9g" % (i, values[i]/peak) for i in indices)
    return peak, " sparse_density %d %d %d %d %s" % (size, size, size, len(indices), samples)


def medium_params(mat, *, box=False):
    """Volume parameters: (sigma_s, sigma_a, g, alpha, emission, field), or raise ValueError(reason).

    Follows Cycles svm_node_closure_volume: Volume Scatter adds Color x max(Density, 0) to scattering, Volume
    Absorption adds (1 - Color) x max(Density, 0) to absorption, and an Add Shader sums its inputs (an unlinked
    input adds nothing). Scattering closures must share one phase function: Henyey-Greenstein is Draine with
    alpha 0, and g is clamped as in Cycles. Volume Coefficients adds its Absorption, Scatter and Emission
    Coefficients directly."""
    sigma_s, sigma_a, emission = [0.0] * 3, [0.0] * 3, [0.0] * 3
    phases = set()
    root = cycles_volume(mat)
    field = None
    def uniform(n, key):
        if not path:
            return constant_input(n, key)
        return tuple(map(float, EvaluatedGraph().input(n.inputs[key], path)))

    stack = [(root, (), 1.)]
    remaining = 4096
    while stack:
        remaining -= 1
        if remaining < 0:
            raise ValueError("volume graph exceeds 4096 expanded closures")
        link, path, weight = stack.pop()
        n = link.from_node
        while n.type == "REROUTE":
            link = active_link(n.inputs[0])
            n = link.from_node
        if n.type == "GROUP":
            if not n.node_tree or len(path) >= 32 or any(g.node_tree == n.node_tree for g in path):
                raise ValueError("invalid volume group")
            sockets = [i for out in n.node_tree.nodes if out.type == "GROUP_OUTPUT" and out.is_active_output
                       for i in out.inputs if i.identifier == link.from_socket.identifier and i.is_linked]
            if len(sockets) != 1:
                raise ValueError("missing volume group output")
            stack.append((active_link(sockets[0]), path + (n,), weight))
        elif n.type == "ADD_SHADER":
            stack.extend((active_link(i), path, weight) for i in n.inputs if i.is_linked)
        elif n.type == "MIX_SHADER":
            factor = float(EvaluatedGraph().input(n.inputs[0], path)[0])
            if not math.isfinite(factor):
                raise ValueError("non-finite volume mix factor")
            factor = min(1., max(0., factor))
            for branch, share in zip(n.inputs[1:3], (1-factor, factor)):
                if share and branch.is_linked:
                    stack.append((active_link(branch), path, weight*share))
        elif n.bl_idname == "ShaderNodeVolumePrincipled":
            if uniform(n, "Blackbody Intensity")[0] > 0:
                raise ValueError("Principled Volume blackbody is unsupported")
            if n.inputs["Color Attribute"].default_value:
                raise ValueError("Principled Volume color attributes are unsupported")
            color = uniform(n, "Color")
            absorption = uniform(n, "Absorption Color")
            density = weight * max(0., uniform(n, "Density")[0])
            strength = weight * max(0., uniform(n, "Emission Strength")[0])
            tint = uniform(n, "Emission Color")
            if min(color + absorption + tint) < 0:
                raise ValueError("Principled Volume has a negative color")
            if density and any(color):
                g = 0. if getattr(n, "phase", "") == "RAYLEIGH" else uniform(n, "Anisotropy")[0]
                phases.add((max(-PHASE_G_MAX, min(g, PHASE_G_MAX)), 0.))
            sigma_s = [s + c*density for s, c in zip(sigma_s, color)]
            sigma_a = [a + max(0., 1-c)*max(0., 1-math.sqrt(t))*density
                       for a, c, t in zip(sigma_a, color, absorption)]
            emission = [a + strength*c for a, c in zip(emission, tint)]
        elif n.type == "EMISSION":
            color = uniform(n, "Color")
            strength = weight*max(0., uniform(n, "Strength")[0])
            emission = [a + strength*c for a, c in zip(emission, color)]
        elif n.bl_idname == "ShaderNodeVolumeCoefficients":
            if n.phase not in {"HENYEY_GREENSTEIN", "DRAINE", "RAYLEIGH"}:
                raise ValueError("%s phase %s is not supported" % (n.name, n.phase.lower()))
            absorb = tuple(weight*c for c in uniform(n, "Absorption Coefficients"))
            scatter = tuple(weight*c for c in uniform(n, "Scatter Coefficients"))
            emit = tuple(weight*c for c in uniform(n, "Emission Coefficients"))
            if any(c < 0 for c in absorb + scatter + emit):
                raise ValueError("%s has a negative coefficient" % n.name)
            emission = [a + c for a, c in zip(emission, emit)]
            sigma_a = [a + c for a, c in zip(sigma_a, absorb)]
            if any(scatter):
                g = 0. if getattr(n, "phase", "") == "RAYLEIGH" else uniform(n, "Anisotropy")[0]
                g = math.copysign(min(abs(g), PHASE_G_MAX), g)
                alpha = uniform(n, "Alpha")[0] if n.phase == "DRAINE" else float(n.phase == "RAYLEIGH")
                if not 0 <= alpha <= ALPHA_MAX:
                    raise ValueError("%s Alpha is outside [0, %g]" % (n.name, ALPHA_MAX))
                phases.add((g, alpha))
                sigma_s = [a + c for a, c in zip(sigma_s, scatter)]
        elif n.bl_idname in {"ShaderNodeVolumeScatter", "ShaderNodeVolumeAbsorption"}:
            color = uniform(n, "Color")
            try:
                density = max(uniform(n, "Density")[0], 0.0)
            except ValueError:
                if not box or link != root:
                    raise
                try:
                    density, field = noise_density(n.inputs["Density"])
                except ValueError as noise_error:
                    try:
                        density, field = generated_density(n.inputs["Density"])
                    except ValueError as error:
                        raise ValueError("%s Density is linked (%s, %s)" % (n.name, noise_error, error)) from error
            density *= weight
            if n.bl_idname == "ShaderNodeVolumeAbsorption":
                if not all(0 <= c <= 1 for c in color):
                    raise ValueError("%s Color is outside [0, 1]" % n.name)
                sigma_a = [a + (1 - c) * density for a, c in zip(sigma_a, color)]
                continue
            if n.phase not in {"HENYEY_GREENSTEIN", "DRAINE", "RAYLEIGH"}:
                raise ValueError("%s phase %s is not supported" % (n.name, n.phase.lower()))
            if any(c < 0 for c in color):
                raise ValueError("%s Color is negative" % n.name)
            g = 0. if getattr(n, "phase", "") == "RAYLEIGH" else uniform(n, "Anisotropy")[0]
            g = math.copysign(min(abs(g), PHASE_G_MAX), g)
            alpha = uniform(n, "Alpha")[0] if n.phase == "DRAINE" else float(n.phase == "RAYLEIGH")
            if not 0 <= alpha <= ALPHA_MAX:
                raise ValueError("%s Alpha is outside [0, %g]" % (n.name, ALPHA_MAX))
            if density > 0 and any(color):
                phases.add((g, alpha))
                sigma_s = [s + c * density for s, c in zip(sigma_s, color)]
        else:
            raise ValueError("%s (%s) is not a Volume Scatter, Volume Absorption, Volume Coefficients or Add Shader"
                             % (n.name, n.bl_idname))
    if len(phases) > 1:
        raise ValueError("scattering closures use different phase functions")
    g, alpha = phases.pop() if phases else (0.0, 0.0)
    if not all(math.isfinite(x) and x <= STRENGTH_MAX for x in sigma_s + sigma_a + emission):
        raise ValueError("coefficients exceed %g" % STRENGTH_MAX)
    return sigma_s, sigma_a, g, alpha, emission, field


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


def selected_branch(shader):
    """Skip unused branches for constant Mix factors, including a linked Value."""
    factor = shader.inputs[0]
    if factor.is_linked:
        link = active_link(factor)
        if link.from_node.type != "VALUE":
            return None
        factor = link.from_socket
    if factor.default_value <= 0:
        return shader.inputs[1]
    if factor.default_value >= 1:
        return shader.inputs[2]
    return None


def material(mat, images):
    """Return (color, base mapping, normal map, bump); see material_params for Metallic and Roughness."""
    return material_params(mat, images)[:4]


def material_params(mat, images, graph=None):
    """Return (color, base mapping, normal map, bump, principled, emission) where principled is None for the legacy
    diffuse export or ((metallic, roughness), (texture, mode, layer) or None, multiscatter, (coat suffix, bindings)); see
    principled_params. multiscatter is True only for an authored Multiscatter GGX distribution. Emission is the
    material record's emission suffix or ""; see emission_params."""
    if mat and mat.use_nodes and mat.node_tree:
        nodes = mat.node_tree.nodes
        output = mat.node_tree.get_output_node("CYCLES")
        surface = output.inputs["Surface"] if output else None
        shader = None
        composition_error = None
        if surface and not surface.is_linked and not output.inputs["Volume"].is_linked:
            # An active, empty surface absorbs light. Disconnected BSDF nodes
            # elsewhere in the tree do not contribute.
            return (0., 0., 0.), None, None, None, None, ""
        if surface and surface.is_linked:
            shader = surface.links[0].from_node
            layered = shader.type == "BSDF_PRINCIPLED" and (custom_specular(shader) or shader.inputs["Coat Weight"].is_linked or
                any(shader.inputs.get(k) and (shader.inputs[k].is_linked or shader.inputs[k].default_value != off)
                    for k, off in UNMODELLED_LAYERS) or
                ((shader.inputs["Coat Weight"].default_value or shader.inputs["Coat Weight"].is_linked) and
                 (emits(shader) or any(shader.inputs[k].is_linked for k in ("Coat Tint", "Coat IOR", "Coat Normal")))))
            # A Diffuse BSDF with Roughness is Oren-Nayar, which only a surface program carries.
            rough_diffuse = shader.type == "BSDF_DIFFUSE" and (
                shader.inputs["Roughness"].is_linked or shader.inputs["Roughness"].default_value != 0)
            # Bevel and its input normal chain need the surface program.
            bevel = (shader.type in {"BSDF_DIFFUSE", "BSDF_PRINCIPLED"}
                     and shader.inputs["Normal"].is_linked
                     and shader.inputs["Normal"].links[0].from_node.type == "BEVEL")
            if graph and (layered or rough_diffuse or bevel or shader.type in graph.eevee_only or
                    (shader.type == "EMISSION" and shader.inputs["Color"].is_linked and
                     shader.inputs["Color"].links[0].from_node.type == "VECT_MATH") or
                    (graph.displaced_normal and shader.type in {"BSDF_DIFFUSE", "BSDF_PRINCIPLED"}) or shader.type in {
                    "SCRIPT", "BSDF_TRANSLUCENT", "BSDF_TOON", "BSDF_REFRACTION", "BSDF_HAIR", "BSDF_HAIR_PRINCIPLED",
                    "BSDF_GLASS", "BSDF_RAY_PORTAL", "BSDF_METALLIC", "BSDF_GLOSSY", "BSDF_SHEEN", "SUBSURFACE_SCATTERING"}):
                try:
                    boundary = graph.smooth_boundary(shader) if graph.render_mesh is not None else None
                    if boundary:
                        color, suffix = boundary
                        return color, None, None, None, None, suffix
                    composed = graph.bind(surface, "surface")
                except ValueError as reason:
                    composition_error = "%s: %s" % (shader.bl_idname, reason)
                    if layered:
                        warn("material %s: unsupported Principled graph (%s), using the legacy export" %
                             (mat.name, reason))
                else:
                    emission = " emission 1 1 1" if composed.emission else ""
                    return (0.0, 0.0, 0.0), None, None, None, None, emission
            if shader.type in {"BSDF_PRINCIPLED", "BSDF_DIFFUSE"}:
                nodes = [shader]
            elif shader.type == "EMISSION" and not shader.mute:
                # A pure Emission surface reflects nothing.
                emission, notes = emission_params(shader, surface, None, graph)
                for note in notes:
                    warn("material %s: %s" % (mat.name, note))
                return (0.0, 0.0, 0.0), None, None, None, None, emission
            elif graph and (surface.links[0].from_socket.type != "SHADER" or
                    shader.type in {"MIX_SHADER", "ADD_SHADER", "REROUTE", "BSDF_TRANSPARENT", "HOLDOUT", "GROUP",
                                    "INDEX_SWITCH", "MENU_SWITCH", "SWITCH", "NodeEnableOutput", "NodeSeparateBundle",
                                    "REPEAT_OUTPUT", "NodeEvaluateClosure"}):
                try:
                    composed = graph.bind(surface, "surface")
                except ValueError as reason:
                    composition_error = "%s: %s" % (shader.bl_idname, reason)
                else:
                    emission = " emission 1 1 1" if composed.emission else ""
                    return (0.0, 0.0, 0.0), None, None, None, None, emission
        dropped = unexported_emission(surface, mat.name) if shader else []
        issues = []
        if shader and shader.type not in {"BSDF_DIFFUSE", "BSDF_PRINCIPLED", "EMISSION"}:
            link = surface.links[0]
            if composition_error or (link.is_valid and not link.is_muted and not shader.mute and link.from_socket.type == "SHADER"):
                issues.append("unsupported Surface shader %s (%s), using the legacy material fallback"
                              % (shader.name, composition_error or shader.bl_idname))
        if shader and shader.type == "BSDF_DIFFUSE" and (
                shader.inputs["Roughness"].is_linked or shader.inputs["Roughness"].default_value != 0):
            issues.append("Diffuse BSDF Roughness (Oren-Nayar) is not exported%s, using Lambert" %
                          (" (%s)" % composition_error if composition_error else ""))
        if dropped:
            issues.append("emission from %s is not exported" % ", ".join(dropped))
        if issues:
            warn("material %s: %s" % (mat.name, "; ".join(issues)))
        for n in nodes:
            if n.type in {"BSDF_PRINCIPLED", "BSDF_DIFFUSE"}:
                s = n.inputs["Base Color" if n.type == "BSDF_PRINCIPLED" else "Color"]
                mapping = None
                try:
                    direct_graph = graph if surface and active_link(surface).from_node == n else None
                except ValueError:
                    direct_graph = None
                if s.is_linked:
                    try:
                        if s.links[0].from_node.type == "MIX_RGB":
                            if not surface or active_link(surface).from_node != n:
                                raise ValueError("unsupported Mix surface")
                        link = active_link(s)
                        mapping = noise_ramp(link) if link.from_node.type == "VALTORGB" else base_link(s, images)
                    except ValueError as e:
                        if direct_graph is None:
                            warn("material %s: %s, using default value" % (mat.name, e))
                        else:
                            try:
                                direct_graph.bind(s, "base_color")
                                # Preserve the public reflectance binding for color
                                # graphs. Spectral and distance fields can exceed
                                # one and need an unclipped Lambertian weight.
                                if n.type == "BSDF_DIFFUSE" and (direct_graph.unbounded_coordinates or any(
                                        op[0] in {"blackbody", "ray_length"}
                                        for op in direct_graph.nodes)):
                                    direct_graph.bindings["diffuse_weight"] = direct_graph.bindings.pop("base_color")
                            except ValueError as reason:
                                warn("material %s: %s: %s, using default value (%s)" %
                                     (mat.name, s.name, e, reason))
                normal = bump = None
                if n.inputs["Normal"].is_linked:
                    try:
                        normal, bump, notes = normal_link(n, surface, images)
                    except ValueError as e:
                        notes = ["%s, ignoring normal input" % e]
                    # Preserve a complete specialized export (including MikkTSpace).
                    # Before dropping a layer, try the entire typed Normal graph.
                    # The compact noise bump record stores a mesh triangle's
                    # object-space coordinates. Points instead evaluate the
                    # complete height graph at the hit and displaced samples.
                    point_bump = bump and graph is not None and graph.ob.type == "POINTCLOUD"
                    if (notes or point_bump) and direct_graph is not None:
                        try:
                            direct_graph.bind(n.inputs["Normal"], "normal")
                        except ValueError as reason:
                            if notes:
                                notes[-1] += " (Normal graph: %s)" % reason
                            else:
                                notes.append("point bump graph: %s" % reason)
                        else:
                            normal = bump = None
                            notes = []
                    for note in notes:
                        warn("material %s: %s" % (mat.name, note))
                principled = None
                emission = ""
                if n.type == "BSDF_PRINCIPLED":
                    values, mr, coat, notes = principled_params(n, surface, images, direct_graph)
                    for note in notes:
                        warn("material %s: %s" % (mat.name, note))
                    principled = (values, mr, n.distribution == "MULTI_GGX", coat) if values else None
                    # A dielectric's diffuse weight can exceed one. Keep legacy
                    # base_color saturation for conductor reflectance.
                    if (direct_graph and principled and not values[0] and not n.inputs["Metallic"].is_linked
                            and "base_color" in direct_graph.bindings):
                        direct_graph.bindings["principled_weight"] = direct_graph.bindings.pop("base_color")
                    if n == shader:
                        emission, notes = emission_params(n, surface, mr if values else None, direct_graph)
                        for note in notes:
                            warn("material %s: %s" % (mat.name, note))
                return tuple(s.default_value[:3]), mapping, normal, bump, principled, emission
    return (tuple(mat.diffuse_color[:3]) if mat else (0.8, 0.8, 0.8)), None, None, None, None, ""


EXPORT_WARNINGS = []


def warn(m):
    EXPORT_WARNINGS.append(m)
    print("export_blender: warning: " + m, file=sys.stderr)


def environment_mapping(node):
    """Convert Mapping(Generated) to three affine rows on the world ray."""
    if not default_mapping(node):
        raise ValueError("unsupported environment mapping")
    if not node.inputs["Vector"].is_linked:
        return ""
    source = active_link(node.inputs["Vector"])
    mapping = source.from_node
    if mapping.type == "MAPPING":
        mode = mapping.vector_type
        parameters = ("Rotation", "Scale", "Location") if mode in {"POINT", "TEXTURE"} else ("Rotation", "Scale")
        if (source.from_socket.name != "Vector" or not mapping.inputs["Vector"].is_linked or
                any(mapping.inputs[k].is_linked for k in parameters)):
            raise ValueError("unsupported environment mapping")
        source = active_link(mapping.inputs["Vector"])
    if source.from_node.type != "TEX_COORD" or source.from_socket.name != "Generated":
        raise ValueError("unsupported environment mapping")
    if mapping.type != "MAPPING":
        return ""

    location = (Vector(mapping.inputs["Location"].default_value)
                if mode in {"POINT", "TEXTURE"} else Vector((0, 0, 0)))
    rotation = Euler(mapping.inputs["Rotation"].default_value, "XYZ").to_matrix()
    scale = mapping.inputs["Scale"].default_value
    if mode in {"TEXTURE", "NORMAL"}:
        # Cycles divides by scale componentwise, with zero yielding zero.
        scale = tuple(1 / x if x else 0 for x in scale)
    diagonal = Matrix.Diagonal(Vector(scale))
    if mode == "TEXTURE":
        linear = diagonal @ rotation.transposed()
        offset = -(linear @ location)
    else:
        # NORMAL's final normalization is implicit in spherical projection.
        linear = rotation @ diagonal
        offset = location
    rows = tuple(x for row, t in zip(linear, offset) for x in (*row, t))
    if not all(abs(x) <= 1e12 for x in rows):
        raise ValueError("unsupported environment mapping range")
    if rows == (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0):
        return ""
    return " mapping " + f(*rows)


SKY_SIZE = 1024, 512
SKY_SUN_SIZE = 96
SKY_SAMPLES = 16
# Sun record of the last exported Sky Texture world, for write_scene.
WORLD_SUNS = []


def sky_render(world, size, longitude, latitude):
    """Cycles radiance of `world` alone through an equirectangular camera: row 0 is the lowest latitude and
    column 0 the world azimuth -longitude[0]. Each pixel is the box average of its solid angle. No object,
    view transform or scene setting takes part, so the result depends only on the world."""
    import numpy as np
    import tempfile

    width, height = size
    scene = bpy.data.scenes.new("br sky")
    camera = bpy.data.cameras.new("br sky")
    ob = bpy.data.objects.new("br sky", camera)
    folder = tempfile.mkdtemp(prefix="br-sky-")
    path = os.path.join(folder, "sky.exr")
    image = None
    try:
        scene.collection.objects.link(ob)
        scene.camera = ob
        scene.world = world
        # Looking along +X with +Z up, the layout of an Environment Texture.
        ob.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
        camera.type, camera.panorama_type = "PANO", "EQUIRECTANGULAR"
        camera.longitude_min, camera.longitude_max = longitude
        camera.latitude_min, camera.latitude_max = latitude
        r, c = scene.render, scene.cycles
        r.engine = "CYCLES"
        c.device = "CPU"
        c.samples, c.seed = SKY_SAMPLES, 0
        c.use_adaptive_sampling = c.use_denoising = False
        c.pixel_filter_type = "BOX"
        c.sample_clamp_direct = c.sample_clamp_indirect = 0
        c.film_exposure = 1
        r.film_transparent = False
        r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
        r.use_border = r.use_compositing = r.use_sequencer = False
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_mode, r.image_settings.color_depth = "RGB", "32"
        r.filepath = path
        if "FINISHED" not in bpy.ops.render.render(write_still=True, scene=scene.name):
            raise ValueError("sky render failed")
        image = bpy.data.images.load(path)
        if tuple(image.size) != (width, height) or image.channels != 4:
            raise ValueError("sky render unreadable")
        rgba = np.empty((height, width, 4), dtype=np.float32)
        image.pixels.foreach_get(rgba.ravel())
    except RuntimeError as error:
        raise ValueError("sky render failed (%s)" % error) from error
    finally:
        if image:
            bpy.data.images.remove(image)
        bpy.data.objects.remove(ob)
        bpy.data.cameras.remove(camera)
        bpy.data.scenes.remove(scene)
        try:
            os.remove(path)
        except OSError:
            pass
        try:
            os.rmdir(folder)
        except OSError:
            pass
    rgb = rgba[:, :, :3].astype(np.float64)
    if not np.isfinite(rgb).all():
        raise ValueError("non-finite sky")
    return rgb


def radial_pixels(sides, rounded, normalize, output):
    import numpy as np
    from contextlib import ExitStack

    # Sample in polar coordinates so angular resolution stays independent of radius.
    width, height = 2048, 32 if output == "Segment Coordinates" else 1
    angle = ((np.arange(width)+.5)/width - .5)*math.tau
    t = np.arange(height)[:, None] / height
    t[0] = 1e-6
    radius = t / (1-t) if height > 1 else np.ones_like(t)
    positions = np.zeros((height, width, 3), dtype=np.float32)
    positions[:, :, 0] = radius * np.cos(angle)
    positions[:, :, 1] = radius * np.sin(angle)
    with ExitStack() as cleanup:
        scene = bpy.data.scenes.new("br radial field")
        cleanup.callback(bpy.data.scenes.remove, scene)
        mesh = bpy.data.meshes.new("br radial samples")
        cleanup.callback(bpy.data.meshes.remove, mesh)
        mesh.vertices.add(width*height)
        mesh.vertices.foreach_set("co", positions.ravel())
        mesh.update()
        group = bpy.data.node_groups.new("br radial field", "GeometryNodeTree")
        cleanup.callback(bpy.data.node_groups.remove, group)
        ob = bpy.data.objects.new("br radial samples", mesh)
        cleanup.callback(bpy.data.objects.remove, ob, do_unlink=True)
        scene.collection.objects.link(ob)
        for io in ("INPUT", "OUTPUT"):
            group.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
        node = group.nodes.new("ShaderNodeRadialTiling")
        node.normalize = normalize
        node.inputs["Sides"].default_value = sides
        node.inputs["Roundness"].default_value = rounded
        group.links.new(group.nodes.new("GeometryNodeInputPosition").outputs[0], node.inputs["Vector"])
        store = group.nodes.new("GeometryNodeStoreNamedAttribute")
        store.data_type = "FLOAT_VECTOR"
        store.inputs["Name"].default_value = "field"
        group.links.new(group.nodes.new("NodeGroupInput").outputs[0], store.inputs["Geometry"])
        group.links.new(node.outputs[output], store.inputs["Value"])
        group.links.new(store.outputs[0], group.nodes.new("NodeGroupOutput").inputs[0])
        ob.modifiers.new("br radial field", "NODES").node_group = group
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
            evaluated.data.attributes["field"].data.foreach_get("vector", positions.ravel())
    if height > 1:
        # Radial distance is homogeneous. An unnormalized tangential
        # coordinate is affine in radius, so tabulate it divided by (1+r).
        positions[:, :, 1] = (positions[:, :, 1] + (not normalize)) / radius
        if not normalize:
            positions[:, :, 0] *= (1 - t)
    if not np.isfinite(positions).all():
        raise ValueError("non-finite Radial Tiling field")
    lo = min(0., float(positions.min()))
    scale = max(1., float(positions.max()) - lo)
    return ("linear", ((positions-lo)/scale).clip(0, 1).astype(">f4")), lo, scale


def ies_texture(text):
    """Resample packed Type C photometry onto the graph's angular texture."""
    import numpy as np
    payload = text.as_string().partition("TILT=NONE")[2]
    data = np.array([float(token) for token in payload.replace(",", " ").split()])
    if len(data) < 13 or not np.isfinite(data).all() or data[5] != 1:
        raise ValueError("expected a finite Type C IES profile with TILT=NONE")
    nv, nh = map(int, data[3:5])
    if nv < 2 or nh < 1 or len(data) != 13 + nv + nh + nv*nh:
        raise ValueError("invalid IES angle counts")
    v, h = data[13:13+nv], data[13+nv:13+nv+nh]
    samples = data[13+nv+nh:].reshape(nh, nv)
    if h[0] == 90:
        h = h - 90
    if nh == 1:
        h = np.array([0., 360.])
        samples = np.repeat(samples, 2, axis=0)
    for edge in (90, 180):
        if h[-1] == edge:
            h = np.r_[h, 2*edge - h[-2::-1]]
            samples = np.vstack((samples, samples[-2::-1]))
    if h[0] != 0 or h[-1] != 360 or np.any(np.diff(v) <= 0) or np.any(np.diff(h) <= 0):
        raise ValueError("unsupported IES angular range")

    def cubic(angles, values, query, horizontal):
        # Match kernel/util/ies.h in float32. Subtracting 1e-7 from
        # 2*pi rounds back to 2*pi, so an exact 360 endpoint does
        # not pass the strict wrap test. Its last tangent uses b.
        limit = np.float32(math.tau if horizontal else math.pi)
        high = np.float32(angles[-1]) * (np.float32(math.pi) / np.float32(180))
        wrap = high > limit - np.float32(1e-7)
        i = np.searchsorted(angles, query).clip(1, len(angles)-1) - 1
        t = ((query - angles[i]) / (angles[i+1] - angles[i]))[:, None]
        if horizontal:
            left, right = (len(angles)-2, 1) if wrap else (0, len(angles)-2)
        else:
            left, right = int(angles[0] == 0), len(angles)-1-int(wrap)
        a, b = values[np.where(i == 0, left, i-1)], values[i]
        c, d = values[i+1], values[np.where(i+2 == len(angles), right, i+2)]
        return b + .5*t*((c-a) + t*((2*a-5*b+4*c-d) + t*(d+3*(b-c)-a)))

    width, height = SKY_SIZE
    # Equirectangular U measures clockwise from -X. IES measures from -Y.
    azimuth = ((np.arange(width)+.5)*360/width + 90) % 360
    polar = (np.arange(height)+.5)*180/height
    rows = cubic(v, samples.T, polar.clip(v[0], v[-1]), False)
    rows[(polar < v[0]) | (polar > v[-1])] = 0
    watts = cubic(h, rows.T, azimuth, True).T.clip(min=0)
    # Match Cycles' D65 luminous efficacy and isotropic lamp power convention.
    watts *= data[2]*data[10]*data[11]*(4*math.pi/177.83)
    if not np.isfinite(watts).all() or watts.min() < 0:
        raise ValueError("invalid IES intensity")
    scale = max(1., float(watts.max()))
    return ("linear", np.repeat((watts/scale)[:, :, None], 3, axis=2).astype(">f4")), 0., scale


def directional_texture(model, *parameters):
    """Tabulate the directional response independently of material geometry."""
    if model == "IES":
        return ies_texture(parameters[0])
    world = bpy.data.worlds.new("br directional sky")
    try:
        world.use_nodes = True
        tree = world.node_tree
        texture = tree.nodes.new("ShaderNodeTexSky")
        texture.sky_type = model
        texture.sun_direction, texture.turbidity, texture.ground_albedo = parameters
        tree.links.new(texture.outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])
        rgb = sky_render(world, SKY_SIZE, (-math.pi, math.pi), (-math.pi / 2, math.pi / 2))
    finally:
        bpy.data.worlds.remove(world)
    lo = min(0., float(rgb.min()))
    scale = max(1., float(rgb.max()) - lo)
    return ("linear", ((rgb-lo)/scale).clip(0, 1).astype(">f4")), lo, scale


def sky_vector(node):
    """Check the Sky Texture's Vector. Cycles bakes the world with its links, so the baked texture holds any
    mapping of the ray direction: Generated coordinates, directly or through a Mapping with constant inputs.
    Blender 5.3 makes the input unavailable on the Nishita skies; a link to it there is ignored by one session
    and applied after reloading the file, and the Sun model assumes an unmapped sky, so it is refused."""
    vector = node.inputs[0]  # Blender 5.3 does not find this input by name
    if not vector.is_linked:
        return
    if not vector.enabled:
        raise ValueError("Sky Texture %s has no Vector input, but one is linked" % node.sky_type)
    source = active_link(vector)
    mapping = source.from_node
    if mapping.type == "MAPPING":
        if (source.from_socket.name != "Vector" or not mapping.inputs["Vector"].is_linked
                or any(k.is_linked for k in mapping.inputs if k.name != "Vector")):
            raise ValueError("Sky Texture Vector mapping with linked inputs")
        source = active_link(mapping.inputs["Vector"])
    if source.from_node.type != "TEX_COORD" or source.from_socket.name != "Generated":
        raise ValueError("Sky Texture Vector other than Generated coordinates")


def sky_sun(world, node, strength):
    """Measure the Sky Texture Sun from Cycles: direction, angular diameter, the radiance factors
    of the kernel's bottom-to-top gradient and the elevation below which the Earth hides it."""
    import numpy as np

    size, elevation, rotation = node.sun_size, node.sun_elevation, node.sun_rotation
    if not (getattr(node, "sun_disc", False) and size > 0 and node.sun_intensity > 0 and strength > 0):
        return None
    # Blender stores elevation as a full rotation. Fold it into the
    # latitude interval and rotate the meridian when crossing a pole.
    if math.cos(elevation) < 0:
        rotation += math.pi
    elevation = math.asin(math.sin(elevation))
    if not (size <= math.pi and abs(elevation) <= math.pi / 2):
        raise ValueError("unsupported Sky Texture Sun size or elevation")
    half = 0.5 * size
    axis = (math.cos(elevation) * math.sin(rotation), math.cos(elevation) * math.cos(rotation), math.sin(elevation))
    azimuth = math.atan2(axis[1], axis[0])
    margin = 1.25 * half
    bottom, top = max(elevation - margin, -math.pi / 2), min(elevation + margin, math.pi / 2)
    widest = math.cos(min(max(abs(bottom), abs(top)), math.pi / 2))
    spread = min(math.pi, margin / widest) if widest > margin / math.pi else math.pi
    n = SKY_SUN_SIZE
    window = (n, n), (-azimuth - spread, -azimuth + spread), (bottom, top)
    lit = sky_render(world, *window)
    node.sun_disc = False
    try:
        lit -= sky_render(world, *window)
    finally:
        node.sun_disc = True
    lit *= strength
    step = (top - bottom) / n
    latitude = bottom + (np.arange(n) + 0.5) * step
    longitude = azimuth + spread - (np.arange(n) + 0.5) * (2 * spread / n)
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    cosine = (np.cos(lat) * np.cos(lon) * axis[0] + np.cos(lat) * np.sin(lon) * axis[1] + np.sin(lat) * axis[2])
    angle = np.arccos(np.clip(cosine, -1, 1))
    pixel = max(step, 2 * spread / n * math.cos(elevation))
    inside = angle < half - 2 * pixel
    limb = 1 - 0.6 * (1 - np.sqrt(np.clip(1 - (angle / half) ** 2, 0, 1)))
    y = (lat - elevation) / size + 0.5
    total = lit.sum(axis=2)
    bright = total > 0
    solid = bright.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            solid &= np.roll(np.roll(bright, dy, 0), dx, 1)
    solid[[0, -1], :] = False
    solid[:, [0, -1]] = False
    solid &= inside
    if not bright.any():
        return None  # entirely below the horizon
    if solid.sum() < 16:
        raise ValueError("Sky Texture Sun is too thin to measure")
    design = np.stack([limb[solid] * (1 - y[solid]), limb[solid] * y[solid]], axis=1)
    fit = np.linalg.lstsq(design, lit[solid], rcond=None)[0]
    residual = design @ fit - lit[solid]
    error = math.sqrt((residual ** 2).sum() / (lit[solid] ** 2).sum())
    if not error < 0.02:
        raise ValueError("Sky Texture Sun does not follow the Cycles disc profile (residual %.3g)" % error)
    model = (limb * (1 - y))[:, :, None] * fit[0] + (limb * y)[:, :, None] * fit[1]
    expected = np.where(inside, np.clip(model, 0, None).sum(axis=2), 0).sum(axis=1)
    seen = np.where(inside, total, 0).sum(axis=1)
    rows = expected > 0
    coverage = np.clip(seen[rows] / expected[rows], 0, 1)
    horizon = -2.0
    if coverage.min() < 0.98:
        # The hidden part is the lowest one. Its height is the summed dark fraction of the rows.
        low = bottom + step * int(np.flatnonzero(rows)[0])
        dark = np.flatnonzero(coverage < 0.98)[-1] + 1
        horizon = low + step * float((1 - coverage[:dark]).sum())
    scale = float(fit.max())
    if not (scale > 0 and math.isfinite(scale)):
        return None
    energy = scale * math.pi * math.sin(half) ** 2
    return "sun " + f(*axis, size, energy, energy, energy) + " disc " + f(*(fit / scale).ravel(), horizon)


def sky_world(scene, node, strength, images):
    """Sky Texture world as radiance per direction: an equirectangular texture of the sky without its Sun,
    rendered by Cycles from the world alone, and an analytic `sun ... disc` record for the Sun."""
    import numpy as np

    WORLD_SUNS.clear()
    if images is None:
        raise ValueError("Sky Texture requires image export")
    if not default_mapping(node) or node.mute:
        raise ValueError("Sky Texture with a texture mapping")
    sky_vector(node)
    if not (math.isfinite(strength) and strength >= 0):
        raise ValueError("unsupported Sky Texture strength")
    if strength == 0:
        return (0., 0., 0.)
    world = scene.world.copy()
    try:
        tree = world.node_tree
        copy = tree.nodes[node.name]
        output = tree.get_output_node("CYCLES")
        for link in list(output.inputs["Surface"].links) + list(output.inputs["Volume"].links):
            tree.links.remove(link)
        tree.links.new(copy.outputs["Color"], output.inputs["Surface"])
        for kind in ("camera", "diffuse", "glossy", "transmission", "scatter"):
            setattr(world.cycles_visibility, kind, True)
        disc = getattr(copy, "sun_disc", False)
        # Only the scattering models have a separate solar disc.
        sun = sky_sun(world, copy, strength) if copy.sky_type in {"SINGLE_SCATTERING", "MULTIPLE_SCATTERING", "NISHITA"} else None
        if disc:
            copy.sun_disc = False
        sky = sky_render(world, SKY_SIZE, (-math.pi, math.pi), (-math.pi / 2, math.pi / 2))
    finally:
        bpy.data.worlds.remove(world)
    peak = float(sky.max())
    if sun:
        visibility = scene.world.cycles_visibility
        WORLD_SUNS.append(sun + "".join(" no" + kind for kind in ("camera", "diffuse", "glossy", "transmission")
                                        if not getattr(visibility, kind)) + ("" if visibility.scatter else " novolume"))
    if not peak > 0:
        return (0., 0., 0.)
    images.append(("sky", ("linear", (sky / peak).clip(0, 1).astype(">f4")), " poles"))
    return (strength * peak,) * 3


def environment_pixels(socket):
    link = active_link(socket)
    node = link.from_node
    if node.type != "TEX_ENVIRONMENT" or link.from_socket.name != "Color":
        raise ValueError("expected Environment Texture Color")
    if node.projection != "EQUIRECTANGULAR" or node.interpolation != "Linear":
        raise ValueError("expected Equirectangular projection with Linear interpolation")
    transform = environment_mapping(node)
    if not node.image or node.image.source not in {"FILE", "GENERATED"}:
        raise ValueError("missing or unsupported environment image")
    return image_pixels(node.image.original, environment=True), transform


def window_checker(scene, socket):
    """Represent an infinite Window checker by a projective two-by-two tile."""
    import numpy as np
    link = active_link(socket)
    node = link.from_node
    camera = scene.camera
    if (node.type != "TEX_CHECKER" or link.from_socket.identifier != "Color" or not default_mapping(node)
            or not camera or camera.data.type != "PERSP" or scene.render.use_motion_blur
            or camera.data.dof.use_dof):
        raise ValueError("expected a perspective Window checker")
    source = active_link(node.inputs["Vector"])
    if source.from_node.type != "TEX_COORD" or source.from_socket.identifier != "Window":
        raise ValueError("expected Window coordinates")
    graph = EvaluatedGraph()
    a, b = (graph.read(node.inputs[key]) for key in ("Color1", "Color2"))
    scale = float(graph.read(node.inputs["Scale"])[0])
    pixels = np.array([[b, a], [a, b]], dtype=np.float32)
    if pixels.min() < 0:
        raise ValueError("negative checker radiance")
    peak = max(1., float(pixels.max()))
    frame = camera.data.view_frame(scene=scene)
    view = camera.matrix_world.normalized().inverted().to_3x3()
    rows = []
    for axis in (0, 1):
        edges = [p[axis]/-p.z for p in frame]
        span = max(edges)-min(edges)
        row = (view.row[axis] + min(edges)*view.row[2]) * (.5*scale/span)
        rows.extend((*row, 0.))
    rows.extend((*(-view.row[2]), 0.))
    if not all(abs(x) <= 1e12 for x in rows):
        raise ValueError("checker projection out of range")
    return (peak, ("linear", (pixels/peak).astype(">f4"))), " mapping " + f(*rows) + " projective"


def world_rgb(scene, images=None, compile_surface=None):
    w = scene.world
    if not w:
        return (0.0, 0.0, 0.0)
    if w.use_nodes and w.node_tree:
        output = w.node_tree.get_output_node("CYCLES")
        background = None
        try:
            if not output or output.mute:
                raise ValueError("missing active World Output")
            if not output.inputs["Surface"].is_linked:
                return (0., 0., 0.)
            background = active_link(output.inputs["Surface"]).from_node
            if background.type == "TEX_SKY":
                return sky_world(scene, background, 1.0, images)
            if background.type not in {"BACKGROUND", "EMISSION"}:
                return tuple(map(float, EvaluatedGraph().read(output.inputs["Surface"])))
        except ValueError as error:
            if compile_surface and compile_surface(output):
                if background and background.type == "TEX_SKY":
                    warn("Sky Texture uses a tabulated shader lookup instead of a baked environment (%s)" % error)
                return (1.,) * 3
            warn("unsupported world surface, using world color (%s)" % error)
            return tuple(w.color[:3])
        color, strength = background.inputs["Color"], background.inputs["Strength"]
        graph = EvaluatedGraph()
        try:
            s = float(graph.read(strength)[0])
            if s < 0:
                raise ValueError("negative world strength")
        except ValueError as error:
            if (compile_surface and color.is_linked and color.links[0].from_node.type == "TEX_SKY"
                    and images is not None):
                # Bake the direction-dependent sky at unit strength. Keep
                # Light Path inputs live on both the sky and its solar disc.
                baked = []
                try:
                    rgb = sky_world(scene, active_link(color).from_node, 1., baked)
                except ValueError as reason:
                    warn("Sky Texture: %s" % reason)
                else:
                    if compile_surface(output, strength):
                        images.extend(baked)
                        if WORLD_SUNS:
                            WORLD_SUNS.append("shade sun world_program")
                        return rgb
                    WORLD_SUNS.clear()
            if compile_surface and compile_surface(output):
                return (1.,) * 3
            warn("world strength is linked, using default value (%s)" % error)
            return tuple(c * strength.default_value for c in color.default_value[:3])
        # Some saved scenes leave a missing environment connected to a
        # disabled background. It contributes exactly zero on every ray.
        if s == 0:
            return (0., 0., 0.)
        if color.is_linked and color.links[0].from_node.type == "TEX_SKY":
            try:
                return sky_world(scene, active_link(color).from_node, s, images)
            except ValueError as error:
                warn("world color is linked, using default value (%s)" % error)
        elif color.is_linked:
            try:
                rgb = tuple(float(c)*s for c in graph.read(color))
                if min(rgb) < 0:
                    raise ValueError("negative world color")
                return rgb
            except ValueError:
                pass
            try:
                if images is None:
                    raise ValueError("environment requires constant Strength and image export")
                if color.links[0].from_node.type == "TEX_CHECKER":
                    (scale, pixels), transform = window_checker(scene, color)
                else:
                    (scale, pixels), transform = environment_pixels(color)
                images.append(("environment", pixels, transform))
                return (s * scale,) * 3
            except ValueError as error:
                if compile_surface and compile_surface(output):
                    return (1.,) * 3
                warn("world color is linked, using default value (%s)" % error)
        return tuple(c * s for c in color.default_value[:3])
    return tuple(w.color[:3])


def shutter_times(scene):
    r = scene.render
    frame = scene.frame_current + scene.frame_subframe
    span = r.motion_blur_shutter if r.use_motion_blur else 0.
    position = getattr(r, "motion_blur_position", getattr(scene.cycles, "motion_blur_position", "CENTER"))
    start = frame - {"START": 0., "CENTER": .5, "END": 1.}[position] * span
    return start, start + span


def set_time(scene, frame):
    scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))


def camera_pose(ob):
    m = ob.matrix_world.normalized()
    return (*m.translation, *(-m.col[2].xyz), *m.col[1].xyz)


def film_settings(scene):
    return (scene.render.pixel_aspect_x / scene.render.pixel_aspect_y,
            scene.cycles.film_exposure, scene.render.film_transparent)


STEREO_EYE = None
PENCIL_GEOMETRY = False


def camera_line(scene, endpoints=True, transform=None, film=None):
    ob = scene.camera
    if ob is None:
        raise SystemExit("export_blender: scene has no active camera")
    cam = ob.data
    if cam.type not in {"PERSP", "ORTHO", "PANO", "CUSTOM"} or (
            cam.type == "PANO" and cam.panorama_type not in {
                "EQUIRECTANGULAR", "FISHEYE_EQUIDISTANT", "MIRRORBALL", "FISHEYE_EQUISOLID",
                "FISHEYE_LENS_POLYNOMIAL", "EQUIANGULAR_CUBEMAP_FACE", "CENTRAL_CYLINDRICAL"}):
        raise SystemExit("export_blender: expected perspective, orthographic or equirectangular camera")
    frame = cam.view_frame(scene=scene)
    tv = abs((frame[0].y - frame[1].y) / (2 * frame[0].z))
    m = transform if transform is not None else ob.matrix_world
    eye = m.translation
    fwd = (m.to_3x3() @ Vector((0, 0, -1))).normalized()
    up = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
    if cam.type == "CUSTOM":
        r = scene.render
        aspect = r.resolution_x * r.pixel_aspect_x / (r.resolution_y * r.pixel_aspect_y)
        try:
            model = osl_subset.camera_model(cam, aspect)
            if isinstance(model, dict):
                _, height, offset = model.get("perspective", (2., 2., 0.))
            else:
                _, height, offset = model
        except (ValueError, ArithmeticError, LookupError, TypeError, SyntaxError, RecursionError) as exc:
            raise SystemExit("export_blender: unsupported custom camera (%s)" % exc) from exc
        tv = height / 2
        eye = eye + fwd * offset
    line = "camera " + f(*eye, *(eye + fwd), *up, math.degrees(2 * math.atan(tv)))
    stereo_line = ""
    if STEREO_EYE:
        stereo = cam.stereo
        if stereo.convergence_mode == "TOE" or cam.type == "ORTHO":
            raise SystemExit("export_blender: unsupported stereo convergence")
        pivot = {"LEFT": 0, "CENTER": .5, "RIGHT": 1}[stereo.pivot]
        offset = (int(STEREO_EYE == "right") - pivot) * stereo.interocular_distance
        convergence = 0 if stereo.convergence_mode == "PARALLEL" else stereo.convergence_distance
        poles = (-1, -1)
        if stereo.use_spherical_stereo:
            # Cycles spherical stereo always uses a centred eye pair, even
            # for a perspective lens or a rig with an asymmetric pivot.
            offset = (.5 if STEREO_EYE == "right" else -.5) * stereo.interocular_distance
            poles = (stereo.pole_merge_angle_from, stereo.pole_merge_angle_to) if stereo.use_pole_merge else (2, 2)
        stereo_line = "\nstereo " + f(offset, convergence, *poles)
    if cam.type == "CUSTOM" and isinstance(model, dict):
        if cam.shift_x or cam.shift_y:
            line += " shift " + f(cam.shift_x, cam.shift_y)
        if "cross" in model:
            line += "\ncube_cross " + f(model["cross"])
        else:
            base, du, dv = model["response"]
            if model.get("resolution_weight"):
                base = (0., 0., (r.resolution_x + r.resolution_y)*r.resolution_percentage/25600)
            line += "\ncamera_response " + f(*base, *du, *dv)
            if model.get("lens"):
                radius, focus, ratio = model["lens"]
                line += "\nlens " + f(radius, focus) + " aperture " + f(0, 0, ratio)
    elif cam.shift_x or cam.shift_y:
        # view_frame corners (top right, bottom right, bottom left, top left) already apply shift with
        # sensor fit and frame aspect, so the frame center over its full width and height is the br shift.
        width, height = frame[0].x - frame[3].x, frame[0].y - frame[1].y
        shift = [(frame[0].x + frame[3].x) / (2 * width), (frame[0].y + frame[1].y) / (2 * height)]
        if not all(math.isfinite(v) and abs(v) <= SHIFT_LIMIT for v in shift):
            raise SystemExit("export_blender: camera shift %g %g is out of range" % tuple(shift))
        # Drop -0 so a shift that rounds away writes no suffix.
        shift = [float(x) + 0.0 for x in f(*shift).split()]
        if any(shift):
            line += " shift " + f(*shift)
    if getattr(scene.cycles, "use_pixel_jitter", False):
        # blender/sync.cpp: a two-float override_pixel_jitter_sample replaces the Halton jitter.
        custom = scene.get("override_pixel_jitter_sample")
        try:
            custom = [float(v) for v in custom] if custom is not None else None
        except (TypeError, ValueError):
            custom = None
        if custom is not None and len(custom) == 0:
            custom = None
        if custom is not None and (len(custom) != 2 or not all(math.isfinite(v) and abs(v) <= 1000 for v in custom)):
            warn("Pixel Jitter override is not two finite values within 1000 pixels, using the standard sequence")
            custom = None
        line += " pixel_jitter"
        if custom is not None:
            # A fixed jitter makes the update schedule irrelevant.
            line += " offset " + f(*custom)
        elif scene.cycles.use_guiding and scene.cycles.use_deterministic_guiding:
            line += " guided"
        else:
            warn("Pixel Jitter update timing approximated by a single batch after the first sample")
    line += stereo_line
    aspect, gain, transparent = film or film_settings(scene)
    if aspect != 1:
        line += "\npixel_aspect " + f(aspect)
    if m.to_3x3().determinant() < 0:
        line += "\nmirror_x"
    if cam.type == "ORTHO":
        line += "\northographic " + f(abs(frame[0].y - frame[1].y))
    # Cycles starts camera rays on the near plane. Closer geometry is invisible to them.
    if 0 < cam.clip_start <= 1e12:
        line += "\nclip_start " + f(cam.clip_start)
    # Cycles stops camera rays at camera depth Clip End (kernel/camera/camera.h cliplength).
    if 0 < cam.clip_end <= 1e30:
        line += "\nclip_end " + f(cam.clip_end)
    # The film pixel filter (B10). blender/sync.cpp gives Box a width of 1 whatever Filter Width says, and a
    # unit box is br's own jitter, so Box needs no record.
    cy = scene.cycles
    kind = {"GAUSSIAN": "gaussian", "BLACKMAN_HARRIS": "blackman_harris"}.get(cy.pixel_filter_type)
    if kind:
        line += "\npixel_filter %s %s" % (kind, f(min(max(cy.filter_width, .01), 10.)))
    if cam.type == "PANO":
        if cam.panorama_type == "FISHEYE_EQUIDISTANT":
            line += "\nfisheye " + f(min(360, math.degrees(cam.fisheye_fov)))
        elif cam.panorama_type == "MIRRORBALL":
            line += "\nmirrorball"
        elif cam.panorama_type in {"FISHEYE_EQUISOLID", "FISHEYE_LENS_POLYNOMIAL"}:
            render = scene.render
            aspect = render.resolution_x * render.pixel_aspect_x / (render.resolution_y * render.pixel_aspect_y)
            sensor = cam.sensor_height if cam.sensor_fit == "VERTICAL" else cam.sensor_width
            horizontal = cam.sensor_fit == "HORIZONTAL" or (cam.sensor_fit == "AUTO" and aspect >= 1)
            width = sensor if horizontal else sensor * aspect
            bounds = (min(360, math.degrees(cam.fisheye_fov)), width, width / aspect)
            if cam.panorama_type == "FISHEYE_EQUISOLID":
                line += "\nequisolid " + f(*bounds, cam.fisheye_lens)
            else:
                line += "\nfisheye_polynomial " + f(*bounds, *(getattr(cam, f"fisheye_polynomial_k{i}") for i in range(5)))
        elif cam.panorama_type == "EQUIANGULAR_CUBEMAP_FACE":
            line += "\nequiangular"
        elif cam.panorama_type == "CENTRAL_CYLINDRICAL":
            line += "\ncylindrical " + f(math.degrees(cam.central_cylindrical_range_u_min),
                math.degrees(cam.central_cylindrical_range_u_max),
                cam.central_cylindrical_range_v_min / cam.central_cylindrical_radius,
                cam.central_cylindrical_range_v_max / cam.central_cylindrical_radius)
        else:
            line += "\npanorama " + f(*(round(math.degrees(x), 5) for x in (
                cam.longitude_min, cam.longitude_max, cam.latitude_min, cam.latitude_max)))
    if cam.dof.use_dof and cam.type != "CUSTOM":
        dof = cam.dof
        focus = dof.focus_distance
        if dof.focus_object:
            focus = abs((dof.focus_object.matrix_world.translation - eye).dot(fwd))
        if dof.focus_subtarget:
            warn("using object origin for depth of field instead of bone")
        radius = (.5 if cam.type == "ORTHO" else .0005 * cam.lens) / dof.aperture_fstop
        line += "\nlens " + f(radius, max(1e-6, focus))
        if dof.aperture_blades or dof.aperture_ratio != 1:
            line += " aperture " + f(dof.aperture_blades, dof.aperture_rotation, dof.aperture_ratio)
    if gain != 1:
        line += "\nfilm_exposure " + f(gain)
    if transparent:
        line += "\nfilm_transparent"
        if scene.cycles.film_transparent_glass:
            line += "\ntransparent_glass " + f(scene.cycles.film_transparent_roughness)
    if bpy.context.view_layer.pass_alpha_threshold != .5:
        line += "\npass_alpha_threshold " + f(bpy.context.view_layer.pass_alpha_threshold)
    if bpy.context.view_layer.cycles.use_pass_shadow_catcher:
        line += "\nshadow_catcher_pass"
    if endpoints and scene.render.use_motion_blur:
        original = scene.frame_current + scene.frame_subframe
        poses = []
        try:
            for time in shutter_times(scene):
                set_time(scene, time)
                poses.append(camera_pose(ob))
        finally:
            set_time(scene, original)
        if poses[0] != poses[1]:
            line += "\ncamera_motion " + f(*poses[0], *poses[1])
    return line


def affine(matrix):
    return f(*(c for row in matrix[:3] for c in row))


def instance_key(inst):
    parent = inst.parent.original.name_full if inst.parent else ""
    return inst.object.original.name_full, parent, tuple(inst.persistent_id)


def instance_poses(dg):
    # Persistent IDs identify individual instances even when the source object
    # is shared. Copy matrices before advancing Blender's instance iterator.
    return {instance_key(inst): inst.matrix_world.copy() for inst in dg.object_instances if inst.show_self}


def write_instance(tris, start, assets, matrix, motion):
    if len(tris) == start:
        return
    # Compare the full evaluated geometry, including material and corner data.
    # Sharing a Blender Mesh ID alone is insufficient when modifiers differ.
    records = tuple(tris[start:])
    name = assets.get(records)
    if name is None:
        name = assets[records] = "geometry%d" % len(assets)
        tris.insert(start, "asset " + name)
        tris.append("endasset")
    else:
        del tris[start:]
    line = "instance %s " % name
    if motion:
        line += affine(motion[0]) + " motion " + affine(motion[1])
    else:
        line += affine(matrix)
    tris.append(line)


# Blender evaluates these fields on the same vertices as the render modifiers.
# Keep them temporary so loading the .blend later never depends on br.
_displacement_fields = {}
_field_groups = {}


def displacement_output(mat):
    if mat and mat.use_nodes and mat.node_tree:
        out = mat.node_tree.get_output_node("CYCLES")
        socket = out.inputs.get("Displacement") if out else None
        if socket and socket.is_linked:
            return socket


def subdivision_position(ob):
    """Pure subdivision evaluates the undeformed surface at the limit positions.

    A generic point attribute can use linear interpolation instead. Preserve
    the rest attribute if the stack can change the undeformed positions.
    """
    if ob.data.shape_keys or ob.data.texco_mesh or ob in _diced or ob in _diced.values():
        return False
    own = _field_groups.get(ob)
    stack = [m for m in ob.modifiers if m.show_render and not (
        own and m.type == "NODES" and m.node_group and m.node_group.original == own)]
    return bool(stack) and all(m.type == "SUBSURF" and not getattr(m, "use_adaptive_subdivision", False)
                               for m in stack)


def vertex_field(group, ob, socket):
    new, link = group.nodes.new, group.links.new
    cache = {}

    def generated():
        if "generated" in cache:
            return cache["generated"]
        source = ob.data
        if source.texco_mesh or ob not in _rest_sources:
            raise ValueError("no propagated rest coordinates")
        if subdivision_position(ob):
            position = new("GeometryNodeInputPosition").outputs[0]
        else:
            attr = new("GeometryNodeInputNamedAttribute")
            attr.data_type = "FLOAT_VECTOR"
            attr.inputs["Name"].default_value = _rest_sources[ob]
            position = attr.outputs["Attribute"]
        transform = new("ShaderNodeVectorMath")
        transform.operation = "MULTIPLY_ADD"
        link(position, transform.inputs[0])
        scale = Vector([.5 / x if x else 0 for x in source.texspace_size])
        transform.inputs[1].default_value = scale
        transform.inputs[2].default_value = Vector((.5,)*3) - source.texspace_location * scale
        cache["generated"] = transform.outputs[0]
        return transform.outputs[0]

    def clone(src):
        if src in cache:
            if cache[src] is None:
                raise ValueError("recursive field")
            return cache[src]
        if len(cache) >= 128:
            raise ValueError("displacement field too large")
        cache[src] = None
        node = src.node
        if node.mute:
            raise ValueError("muted field")
        if node.type == "TEX_COORD" and src.identifier == "Generated" and not node.from_instancer:
            result = generated()
        elif (node.type == "TEX_COORD" and src.identifier == "Object"
              and not node.object and not node.from_instancer):
            result = new("GeometryNodeInputPosition").outputs[0]
        elif node.type == "UVMAP" or (node.type == "TEX_COORD" and src.identifier == "UV"):
            layer = getattr(node, "uv_map", "") or next((uv.name for uv in ob.data.uv_layers if uv.active_render), "")
            if not layer or node.from_instancer:
                raise ValueError("missing displacement UV layer")
            attr = new("GeometryNodeInputNamedAttribute")
            attr.data_type = "FLOAT_VECTOR"
            attr.inputs["Name"].default_value = layer
            result = attr.outputs["Attribute"]
        elif node.type == "TEX_IMAGE":
            if (not node.image or node.image.source not in {"FILE", "GENERATED"}
                    or node.projection != "FLAT" or not default_mapping(node)
                    or node.interpolation not in {"Linear", "Closest", "Cubic"}):
                raise ValueError("unsupported displacement image")
            sampler = new("GeometryNodeImageTexture")
            sampler.inputs["Image"].default_value = node.image
            sampler.extension, sampler.interpolation = node.extension, node.interpolation
            vector = node.inputs["Vector"]
            if vector.is_linked:
                uv = clone(active_link(vector).from_socket)
            else:
                layer = next((layer for layer in ob.data.uv_layers if layer.active_render), None)
                if not layer:
                    raise ValueError("missing displacement UV layer")
                attr = new("GeometryNodeInputNamedAttribute")
                attr.data_type = "FLOAT_VECTOR"
                attr.inputs["Name"].default_value = layer.name
                uv = attr.outputs["Attribute"]
            link(uv, sampler.inputs["Vector"])
            result = sampler.outputs[src.identifier]
        elif node.type == "REROUTE":
            result = clone(active_link(node.inputs[0]).from_socket)
        else:
            settings = {
                "TEX_NOISE": ("noise_dimensions", "noise_type", "normalize"),
                "TEX_WAVE": ("wave_type", "bands_direction", "rings_direction", "wave_profile"),
                "TEX_MAGIC": ("turbulence_depth",), "TEX_GRADIENT": ("gradient_type",),
                "MATH": ("operation", "use_clamp"), "VECT_MATH": ("operation",),
                "VALUE": (), "RGB": (), "COMBXYZ": (), "SEPXYZ": (),
            }
            if node.type not in settings:
                raise ValueError("unsupported displacement field " + node.name)
            other = new(node.bl_idname)
            for prop in settings[node.type]:
                setattr(other, prop, getattr(node, prop))
            if node.type.startswith("TEX_"):
                mapping = node.texture_mapping
                if (any(mapping.translation) or any(mapping.rotation) or tuple(mapping.scale) != (1, 1, 1)
                        or mapping.use_min or mapping.use_max):
                    raise ValueError("embedded displacement mapping")
            for inp, dst in zip(node.inputs, other.inputs):
                if not inp.enabled:
                    continue
                if inp.is_linked:
                    link(clone(active_link(inp).from_socket), dst)
                elif inp.identifier == "Vector" and node.type.startswith("TEX_"):
                    link(generated(), dst)
                else:
                    dst.default_value = inp.default_value
            result = next(o for o in other.outputs if o.identifier == src.identifier)
            if node.type in {"VALUE", "RGB"}:
                result.default_value = src.default_value
        cache[src] = result
        return result

    return clone(active_link(socket).from_socket)


def dicing_target(scene, modifier, world):
    """Return the requested edge length at a local point, in world units."""
    if modifier.adaptive_space == "OBJECT":
        return lambda p: modifier.adaptive_object_edge_length
    camera = scene.cycles.dicing_camera or scene.camera
    view = camera.matrix_world.normalized().inverted() @ world
    frame = camera.data.view_frame(scene=scene)
    left, right = min(v.x for v in frame), max(v.x for v in frame)
    bottom, top = min(v.y for v in frame), max(v.y for v in frame)
    r = scene.render
    pixels = max(1, r.resolution_x * r.resolution_percentage / 100)
    pixel = (right-left) * modifier.adaptive_pixel_size * scene.cycles.dicing_rate / pixels
    ortho = camera.data.type == "ORTHO"
    offscreen = scene.cycles.offscreen_dicing_scale

    def target(point):
        v = view @ point
        scale = 1 if ortho else v.z / frame[0].z
        visible = (v.z < 0 and left*scale <= v.x <= right*scale and bottom*scale <= v.y <= top*scale)
        size = pixel if ortho else pixel * max(camera.data.clip_start, v.length) / abs(frame[0].z)
        return size if visible else size * offscreen

    return target


def adaptive_modifier(ob):
    # Cycles dices only for a render-enabled subdivision modifier at the end of the stack.
    own = _field_groups.get(ob.original)
    stack = [m for m in ob.modifiers
             if not (own and m.type == "NODES" and m.node_group and m.node_group.original == own)]
    last = stack[-1] if stack else None
    if last and last.type == "SUBSURF" and last.show_render and getattr(last, "use_adaptive_subdivision", False):
        return last


def dicing_footprint(scene):
    """Return Cycles' pixel width at a world point for the dicing camera (Camera::world_to_raster_size)."""
    camera = scene.cycles.dicing_camera or scene.camera
    if not camera or camera.type != "CAMERA" or camera.data.type not in {"PERSP", "ORTHO", "PANO"}:
        raise ValueError("unsupported dicing camera")
    r = scene.render
    width = max(1, r.resolution_x * r.resolution_percentage // 100)
    height = max(1, r.resolution_y * r.resolution_percentage // 100)
    frame = camera.data.view_frame(scene=scene)
    left, right = min(v.x for v in frame), max(v.x for v in frame)
    bottom, top = min(v.y for v in frame), max(v.y for v in frame)
    rows = [tuple(row) for row in camera.matrix_world.normalized().inverted()][:3]
    extra = scene.cycles.offscreen_dicing_scale - 1
    px, py = (right-left) / width, (top-bottom) / height

    def local(p):  # Cycles cameras look along +Z.
        x, y, z = (m[0]*p[0] + m[1]*p[1] + m[2]*p[2] + m[3] for m in rows)
        return x, y, -z

    if camera.data.type == "PANO":
        # Cycles transfers the compact ray differential at film centre to
        # the distance of each patch sample, including the near clip offset.
        cam = camera.data
        aspect = width * r.pixel_aspect_x / (height * r.pixel_aspect_y)
        sensor = cam.sensor_height if cam.sensor_fit == "VERTICAL" else cam.sensor_width
        horizontal = cam.sensor_fit == "HORIZONTAL" or (cam.sensor_fit == "AUTO" and aspect >= 1)
        sx = sensor if horizontal else sensor * aspect

        def direction(x, y):
            x, y = x + cam.shift_x, y + cam.shift_y
            kind = cam.panorama_type
            if kind == "EQUIRECTANGULAR":
                yaw = cam.longitude_min + (.5+x) * (cam.longitude_max - cam.longitude_min)
                pitch = cam.latitude_min + (.5+y) * (cam.latitude_max - cam.latitude_min)
                return Vector((math.cos(yaw)*math.cos(pitch), math.sin(yaw)*math.cos(pitch), math.sin(pitch)))
            if kind == "EQUIANGULAR_CUBEMAP_FACE":
                return Vector((1, math.tan(x*math.pi/2), math.tan(y*math.pi/2))).normalized()
            if kind == "CENTRAL_CYLINDRICAL":
                yaw = x * (cam.central_cylindrical_range_u_max - cam.central_cylindrical_range_u_min)
                lo, hi = cam.central_cylindrical_range_v_min, cam.central_cylindrical_range_v_max
                z = (lo + (.5+y)*(hi-lo)) / cam.central_cylindrical_radius
                return Vector((math.cos(yaw), math.sin(yaw), z)).normalized()
            if kind in {"MIRRORBALL", "FISHEYE_EQUIDISTANT"}:
                radius = 2 * math.hypot(x, y)
                if radius > 1:
                    return Vector()
                theta = 2 * math.asin(radius) if kind == "MIRRORBALL" else radius * cam.fisheye_fov / 2
            else:
                x, y = x*sx, y*sx/aspect
                radius = math.hypot(x, y)
                if kind == "FISHEYE_EQUISOLID":
                    if radius > 2 * cam.fisheye_lens * math.sin(cam.fisheye_fov / 4):
                        return Vector()
                    theta = 2 * math.asin(radius / (2 * cam.fisheye_lens))
                elif kind == "FISHEYE_LENS_POLYNOMIAL":
                    theta = -sum(getattr(cam, "fisheye_polynomial_k%d" % k) * radius**k for k in range(5))
                    if abs(theta) > cam.fisheye_fov / 2:
                        return Vector()
                else:
                    raise ValueError("unsupported panoramic projection")
            phi = math.atan2(y, x) if x or y else math.pi/2
            return Vector((math.cos(theta), math.cos(phi)*math.sin(theta), math.sin(phi)*math.sin(theta)))

        center = direction(0, 0)
        angle = ((direction(1/width, 0)-center).length + (direction(0, 1/height)-center).length) / 2
        if not center.length_squared or not angle:
            raise ValueError("degenerate panoramic ray differential")
        return lambda p: (math.hypot(*local(p)) + cam.clip_start) * angle

    if camera.data.type == "ORTHO":
        pixel = min(px, py)
        corners = [math.sqrt((x*x + y*y) * .5) for x, y in ((right, top), (left, bottom))]

        def size(p):
            if extra <= 0:
                return pixel
            x, y, z = local(p)
            off = math.dist((x, y, z), (max(left, min(right, x)), max(bottom, min(top, y)), max(0., z)))
            return pixel + pixel * off / corners[0] * extra if off > 0 and corners[0] else pixel

        return size

    depth = -frame[0].z
    center = Vector(((left+right) * .5, (bottom+top) * .5, depth))
    forward = center.normalized()
    step = Vector((px, 0, 0)) if px*px < py*py else Vector((0, py, 0))
    turn = (center+step).normalized() - forward
    angle = (turn - turn.dot(forward) * forward).length
    planes = [Vector((depth, 0, -right)).normalized(), Vector((-depth, 0, left)).normalized(),
              Vector((0, depth, -top)).normalized(), Vector((0, -depth, bottom)).normalized()]
    along = [(-planes[0].z, 0, planes[0].x), (planes[1].z, 0, -planes[1].x),
             (0, -planes[2].z, planes[2].y), (0, planes[3].z, -planes[3].y)]

    def size(p):
        x, y, z = local(p)
        distance = math.sqrt(x*x + y*y + z*z)
        result = distance * angle
        if extra <= 0:
            return result
        outside = [n.x*x + n.y*y + n.z*z for n in planes]
        if all(d <= 0 for d in outside):
            return result
        if all(d > 0 for d in outside):
            off = distance
        else:
            off, behind = 0., False
            for d, a in zip(outside, along):
                if d > 0:
                    if a[0]*x + a[1]*y + a[2]*z >= 0:
                        off = max(off, d)
                    else:
                        behind = True
            if behind:
                off = min(off, distance) if off > 0 else distance
        return result + angle * off * extra if off > 0 else result

    return size


# Adaptive subdivision. The split and dice steps follow Cycles' subd/split.cpp, subd/dice.cpp and
# subd/subpatch.h (Blender 5.3, Apache-2.0) so that both renderers draw the same triangle edges.
DSPLIT_NON_UNIFORM, DSPLIT_MAX_DEPTH, DSPLIT_MAX_SEGMENTS = -1, 16, 8
DICING_TRIANGLES = 1 << 20
DICING_NORMAL = "br_dicing_normal"  # Cycles' undisplaced smooth normal at each diced vertex.
# These depend on the original vertices or on a cache, so the diced mesh cannot replace their input.
DICING_UNSUPPORTED = {"PARTICLE_INSTANCE", "CLOTH", "SOFT_BODY", "FLUID", "DYNAMIC_PAINT", "EXPLODE"}


class SubEdge:
    __slots__ = ("start", "end", "mid", "T", "length", "second", "depth")

    def __init__(self, start, end, depth):
        self.start, self.end, self.depth = start, end, depth
        self.mid = self.second = -1
        self.T, self.length = 0, 0.

    def along(self, n):
        return self.start if n == 0 else self.end if n == self.T else self.second + n - 1


class PatchSide:
    __slots__ = ("edge", "reversed", "own_vertex", "own_edge")

    def __init__(self, edge=None, flipped=False, own_vertex=False, own_edge=False):
        self.edge, self.reversed, self.own_vertex, self.own_edge = edge, flipped, own_vertex, own_edge

    def copy(self, owned=True):
        return PatchSide(self.edge, self.reversed, owned and self.own_vertex, owned and self.own_edge)

    def first(self):
        return self.edge.end if self.reversed else self.edge.start

    def last(self):
        return self.edge.start if self.reversed else self.edge.end

    def along(self, n):
        return self.edge.along(self.edge.T - n if self.reversed else n)


class SubPatch:
    __slots__ = ("patch", "triangle", "inner", "uvs", "sides")

    def __init__(self, patch, uvs=((0., 0.), (1., 0.), (1., 1.), (0., 1.)), sides=None, triangle=False):
        self.patch, self.triangle, self.inner = patch, triangle, 0
        self.uvs = list(uvs)
        self.sides = sides or [PatchSide() for _ in range(4)]

    def unowned(self, triangle=False):
        return SubPatch(self.patch, self.uvs, [s.copy(False) for s in self.sides], triangle or self.triangle)

    def factors(self):
        return [s.edge.T for s in self.sides[:3 if self.triangle else 4]]

    def inner_count(self):
        t = self.factors()
        if self.triangle:
            m = max(t)
            return 0 if m <= 2 else m * (m-1) // 2
        return (max(t[0], t[2]) - 1) * (max(t[3], t[1]) - 1)

    def triangle_count(self):
        t = self.factors()
        if self.triangle:
            m = max(t)
            return 1 if m == 1 else sum(t) - 2 if m == 2 else (m-2)**2 + sum(t) + (m-2)*3
        mu, mv = max(t[0], t[2]), max(t[3], t[1])
        if mu == 1:
            return t[3] + t[1]
        if mv == 1:
            return t[0] + t[2]
        return (mu-2) * (mv-2) * 2 + sum(t) + (mu-2)*2 + (mv-2)*2

    def grid(self, i, j):
        return self.inner + j * (j+1) // 2 + i

    def along_grid(self, side, n):
        t = self.factors()
        if self.triangle:
            m = max(t) - 2
            return self.grid(n, n) if side == 0 else self.grid(m-n, m) if side == 1 else self.grid(0, m-n)
        mu, mv = max(t[0], t[2]), max(t[3], t[1])
        if side == 0:
            return self.inner + n
        if side == 1:
            return self.inner + (mu-2) + n * (mu-1)
        if side == 2:
            return self.inner + (mu-1) * (mv-2) + (mu-2) - n
        return self.inner + ((mv-2) - n) * (mu-1)

    def map_uv(self, u, v):
        a, b, c, d = self.uvs
        if self.triangle:
            w = 1 - u - v
            x, y = w*a[0] + u*b[0] + v*c[0], w*a[1] + u*b[1] + v*c[1]
        else:
            x = ((1-u) * ((1-v)*a[0] + v*d[0]) + u * ((1-v)*b[0] + v*c[0]))
            y = ((1-u) * ((1-v)*a[1] + v*d[1]) + u * ((1-v)*b[1] + v*c[1]))
        return min(1., max(0., x)), min(1., max(0., y))


class DiagSplit:
    """Split patches until every edge has a uniform factor. point(patch, u, v) is the dicing-space position."""

    def __init__(self, point, footprint, rate, max_level, from_ngon, base_verts):
        import numpy as np
        self.f32 = np.float32
        self.point, self.footprint, self.rate = point, footprint, np.float32(rate)
        self.max_level, self.from_ngon = max_level, from_ngon
        self.edges, self.subpatches = {}, []
        self.verts, self.triangles = base_verts, 0
        self.owned = [False] * base_verts

    def alloc_verts(self, count):
        self.verts += count
        return self.verts - count

    def edge(self, start, end, depth):
        key = (start, end) if start < end else (end, start)
        found = self.edges.get(key)
        if found is None:
            found = self.edges[key] = SubEdge(start, end, depth)
            return found, True
        return found, False

    def side(self, v0, v1, depth, own_edge, own_vertex):
        edge, missing = self.edge(*((v0, v1) if v0 < v1 else (v1, v0)), depth)
        side = PatchSide(edge, edge.start != v0, False, missing and own_edge)
        if own_vertex:
            if v0 >= len(self.owned):
                side.own_vertex = True
            elif not self.owned[v0]:
                self.owned[v0] = side.own_vertex = True
        return side

    def add(self, sub):
        sub.inner = self.alloc_verts(sub.inner_count())
        self.triangles += sub.triangle_count()
        if self.triangles > DICING_TRIANGLES:
            raise ValueError("more than %d triangles" % DICING_TRIANGLES)
        self.subpatches.append(sub)

    def factor(self, patch, a, b, depth, recursive, level=0):
        f32 = self.f32
        if b[0] < a[0] or b[1] < a[1]:
            a, b = b, a
        total = longest = world = f32(0)
        last = self.point(patch, a[0], a[1])
        for t in (.5, 1.):
            p = self.point(patch, a[0] + t * (b[0]-a[0]), a[1] + t * (b[1]-a[1]))
            length = f32(math.dist(p, last))
            world += length
            if self.footprint:
                pixel = f32(self.footprint(((p[0]+last[0]) * .5, (p[1]+last[1]) * .5, (p[2]+last[2]) * .5)))
                if not pixel > 0:
                    raise ValueError("the dicing camera touches the surface")
                length = f32(length / pixel)
            total += length
            longest = max(longest, length)
            last = p
        if not math.isfinite(total):
            raise ValueError("non-finite edge length")
        low, high = math.ceil(total / self.rate), math.ceil(f32(2) * longest / self.rate)
        result = max(high, 1)
        if high - low > 1:
            if not recursive:
                result = DSPLIT_NON_UNIFORM
            elif level < 24:
                middle = ((a[0]+b[0]) * .5, (a[1]+b[1]) * .5)
                first = self.factor(patch, a, middle, depth, True, level+1)
                second = self.factor(patch, middle, b, depth, True, level+1)
                result, world = first[0] + second[0], f32(first[1] + second[1])
        if not recursive and result > DSPLIT_MAX_SEGMENTS:
            result = DSPLIT_NON_UNIFORM
        limit = int(f32(1 << self.max_level) * f32(math.dist(a, b)))
        if self.from_ngon[patch]:
            limit >>= 1  # The first n-gon split halves the edge.
        result = 1 if limit <= 1 else min(result, limit)
        if depth >= DSPLIT_MAX_DEPTH - 3 and result == DSPLIT_NON_UNIFORM:
            result = DSPLIT_MAX_SEGMENTS
        return result, float(world)

    def assign(self, edge, patch, a, b, recursive=False):
        edge.T, edge.length = self.factor(patch, a, b, edge.depth, recursive)
        if edge.depth == -1 and edge.T == 1:
            edge.T = 2  # A quad must always be able to split once.
        if edge.T > 0:
            edge.second = self.alloc_verts(edge.T - 1)

    def resolve(self, sub):
        count = 3 if sub.triangle else 4
        for i in range(count):
            edge = sub.sides[i].edge
            if edge.T == 0:
                self.assign(edge, sub.patch, sub.uvs[i], sub.uvs[(i+1) % count], True)

    def split_edge(self, patch, side, a, b):
        """Return the two halves of a side, in its direction, and the patch UV between them."""
        if side.reversed:
            a, b = b, a
        edge = side.edge
        if edge.T == DSPLIT_NON_UNIFORM:
            uv = ((a[0]+b[0]) * .5, (a[1]+b[1]) * .5)
            if edge.mid == -1:
                edge.mid = self.alloc_verts(1)
                self.assign(self.edge(edge.start, edge.mid, edge.depth+1)[0], patch, a, uv)
                self.assign(self.edge(edge.mid, edge.end, edge.depth+1)[0], patch, uv, b)
        else:
            # The factor is final. A neighbour may keep this edge whole, so reuse its vertices.
            middle = edge.T // 2
            if edge.mid == -1:
                edge.mid = edge.second - 1 + middle
                first = self.edge(edge.start, edge.mid, edge.depth+1)[0]
                second = self.edge(edge.mid, edge.end, edge.depth+1)[0]
                first.T, second.T = middle, edge.T - middle
                first.second, second.second = edge.second, edge.second + middle
            t = middle / edge.T
            uv = ((1-t)*a[0] + t*b[0], (1-t)*a[1] + t*b[1])
        first = self.side(side.first(), edge.mid, edge.depth+1, False, False)
        second = self.side(edge.mid, side.last(), edge.depth+1, False, False)
        first.own_edge = second.own_edge = second.own_vertex = side.own_edge
        first.own_vertex = side.own_vertex
        return first, second, uv

    def split_quad(self, sub):
        self.resolve(sub)
        s, uvs = sub.sides, sub.uvs
        t = [side.edge.T for side in s]
        low_u, high_u = min(t[0], t[2]), max(t[0], t[2])
        low_v, high_v = min(t[3], t[1]), max(t[3], t[1])
        split_u = (t[0] == DSPLIT_NON_UNIFORM or t[2] == DSPLIT_NON_UNIFORM or
                   (low_u >= 2 and low_v > DSPLIT_MAX_SEGMENTS and high_v // low_v > 1.5))
        split_v = (t[3] == DSPLIT_NON_UNIFORM or t[1] == DSPLIT_NON_UNIFORM or
                   (low_v >= 2 and low_u > DSPLIT_MAX_SEGMENTS and high_u // low_u > 1.5))
        if split_u and split_v:
            # Cycles biases square quads towards U for a stable choice.
            f32 = self.f32
            split_u = (f32(f32(s[0].edge.length) + f32(s[2].edge.length)) * f32(1.00012345)
                       >= f32(f32(s[1].edge.length) + f32(s[3].edge.length)))
            split_v = not split_u
        if not split_u and not split_v:
            return self.add(sub)
        if (t[0] == 1 or t[2] == 1) if split_u else (t[1] == 1 or t[3] == 1):
            return self.split_quad_into_triangles(sub)
        a, b = sub.unowned(), sub.unowned()
        if split_u:
            a.sides[3], b.sides[1] = s[3].copy(), s[1].copy()
            a.sides[0], b.sides[0], uv0 = self.split_edge(sub.patch, s[0], uvs[0], uvs[1])
            b.sides[2], a.sides[2], uv1 = self.split_edge(sub.patch, s[2], uvs[2], uvs[3])
            a.uvs[1] = b.uvs[0] = uv0
            a.uvs[2] = b.uvs[3] = uv1
            depth = max(s[1].edge.depth, s[3].edge.depth)
            a.sides[1] = self.side(s[0].edge.mid, s[2].edge.mid, depth, True, False)
            b.sides[3] = self.side(s[2].edge.mid, s[0].edge.mid, depth, True, False)
            cut = a.sides[1]
        else:
            a.sides[2], b.sides[0] = s[2].copy(), s[0].copy()
            a.sides[3], b.sides[3], uv0 = self.split_edge(sub.patch, s[3], uvs[3], uvs[0])
            b.sides[1], a.sides[1], uv1 = self.split_edge(sub.patch, s[1], uvs[1], uvs[2])
            a.uvs[0] = b.uvs[3] = uv0
            a.uvs[1] = b.uvs[2] = uv1
            depth = max(s[0].edge.depth, s[2].edge.depth)
            a.sides[0] = self.side(s[3].edge.mid, s[1].edge.mid, depth, True, False)
            b.sides[2] = self.side(s[1].edge.mid, s[3].edge.mid, depth, True, False)
            cut = a.sides[0]
        self.assign(cut.edge, sub.patch, uv0, uv1)
        self.split_quad(a)
        self.split_quad(b)

    def split_quad_into_triangles(self, sub):
        s, uvs = sub.sides, sub.uvs
        a, b = sub.unowned(True), sub.unowned(True)
        depth = max(side.edge.depth for side in s)
        a.sides[0], a.sides[1] = s[0].copy(), s[1].copy()
        a.uvs[:3] = uvs[0], uvs[1], uvs[2]
        a.sides[2] = self.side(s[2].first(), s[0].first(), depth, True, False)
        b.sides[1], b.sides[2] = s[2].copy(), s[3].copy()
        b.uvs[:3] = uvs[0], uvs[2], uvs[3]
        b.sides[0] = self.side(s[0].first(), s[2].first(), depth, True, False)
        self.assign(b.sides[0].edge, sub.patch, uvs[0], uvs[2])
        self.split_triangle(a)
        self.split_triangle(b)

    def split_triangle(self, sub):
        self.resolve(sub)
        s, uvs = sub.sides, sub.uvs
        # Split the longest edge that needs it. The bias keeps equal edges stable.
        i0, longest = -1, 0.
        for i in range(3):
            edge = s[i].edge
            if edge.T == DSPLIT_NON_UNIFORM and (i0 == -1 or self.f32(edge.length) > longest):
                i0, longest = i, self.f32(edge.length) * self.f32(1.00012345)
        if i0 == -1:
            return self.add(sub)
        i1, i2 = (i0+1) % 3, (i0+2) % 3
        a, b = sub.unowned(), sub.unowned()
        a.sides[2], b.sides[1] = s[i2].copy(), s[i1].copy()
        a.sides[0], b.sides[0], uv = self.split_edge(sub.patch, s[i0], uvs[i0], uvs[i1])
        a.uvs[:3] = uvs[i0], uv, uvs[i2]
        b.uvs[:3] = uv, uvs[i1], uvs[i2]
        middle, opposite, depth = s[i0].edge.mid, s[i2].first(), s[i0].edge.depth + 1
        a.sides[1] = self.side(middle, opposite, depth, True, False)
        b.sides[2] = self.side(opposite, middle, depth, True, False)
        self.assign(a.sides[1].edge, sub.patch, uv, uvs[i2])
        self.split_triangle(a)
        self.split_triangle(b)

    def split_face(self, corners, patch):
        if len(corners) == 4:
            sub = SubPatch(patch)
            for i in range(4):
                sub.sides[i] = self.side(corners[i], corners[(i+1) % 4], -1, True, True)
                sub.sides[i].edge.T = DSPLIT_NON_UNIFORM  # Match the first split of an n-gon.
            return self.split_quad(sub)
        count = len(corners)
        center = self.alloc_verts(1)
        outer = []
        for i in range(count):
            side = self.side(corners[i], corners[(i+1) % count], 0, True, True)
            if side.edge.mid == -1:
                side.edge.mid = self.alloc_verts(1)
            outer.append(side)
        for i in range(count):
            before, after = outer[i-1], outer[i]
            v0, v1, v3 = after.first(), after.edge.mid, before.edge.mid
            sub = SubPatch(patch + i)
            sub.sides = [self.side(v0, v1, 0, False, False), self.side(v1, center, 0, True, False),
                         self.side(center, v3, 0, True, i == 0), self.side(v3, v0, 0, False, False)]
            sub.sides[0].own_edge, sub.sides[0].own_vertex = after.own_edge, after.own_vertex
            sub.sides[3].own_edge = sub.sides[3].own_vertex = before.own_edge
            self.split_quad(sub)


def dice_subpatches(split, position):
    """Return each vertex's (patch, u, v) and the triangles as (vertices, patch, corner UVs).

    position(patches, uvs) evaluates undisplaced points in bulk. Stitching picks the shorter diagonal.
    """
    import numpy as np
    owner = np.full(split.verts, -1, dtype=np.int64)
    where = np.zeros((split.verts, 2))

    def place(sub, index, uv):
        owner[index] = sub.patch
        where[index] = uv

    for sub in split.subpatches:
        count = 3 if sub.triangle else 4
        for k in range(count):
            side = sub.sides[k]
            t = side.edge.T
            for i in range(0 if side.own_vertex else 1, t if side.own_edge else 1):
                f = i / t
                uv = (((f, 0.), (1-f, f), (0., 1-f)) if sub.triangle else
                      ((f, 0.), (1., f), (1-f, 1.), (0., 1-f)))[k]
                place(sub, side.along(i), sub.map_uv(*uv))
        t = sub.factors()
        if sub.triangle:
            m = max(t)
            d = 1 / (m+1)
            for j in range(m-1 if m > 2 else 0):
                for i in range(j+1):
                    place(sub, sub.grid(i, j), sub.map_uv(d + i*d, d + (j-i)*d))
        else:
            mu, mv = max(t[0], t[2]), max(t[3], t[1])
            if mu > 1 and mv > 1:
                for j in range(1, mv):
                    for i in range(1, mu):
                        place(sub, sub.inner + (i-1) + (j-1) * (mu-1), sub.map_uv(i / mu, j / mv))
    used = owner >= 0
    points = np.zeros((split.verts, 3), dtype=np.float32)
    points[used] = position(owner[used], where[used])
    triangles, patches, corners = [], [], []

    def emit(sub, v0, v1, v2, uv0, uv1, uv2):
        triangles.append((v0, v1, v2))
        patches.append(sub.patch)
        corners.append((uv0, uv1, uv2))

    def shorter(a, b, c, d):
        p, q = points[a] - points[b], points[c] - points[d]
        return np.float32(p.dot(p)) < np.float32(q.dot(q))

    def stitch(sub, near, far, near_count, far_count, near_uv, far_uv, near_step, far_step):
        i = j = 0
        while i < near_count or j < far_count:
            v0, v1 = near(i), far(j)
            uv0, uv1 = sub.map_uv(*near_uv), sub.map_uv(*far_uv)
            if j == far_count or (i != near_count and not shorter(v0, far(j+1), v1, near(i+1))):
                i += 1
                near_uv = (near_uv[0] + near_step[0], near_uv[1] + near_step[1])
                v2, uv2 = near(i), sub.map_uv(*near_uv)
            else:
                j += 1
                far_uv = (far_uv[0] + far_step[0], far_uv[1] + far_step[1])
                v2, uv2 = far(j), sub.map_uv(*far_uv)
            emit(sub, v0, v1, v2, uv0, uv1, uv2)

    for sub in split.subpatches:
        s, t = sub.sides, sub.factors()
        if sub.triangle:
            m = max(t)
            v = [s[0].first(), s[1].first(), s[2].first()]
            uv = [sub.map_uv(0., 0.), sub.map_uv(1., 0.), sub.map_uv(0., 1.)]
            if m == 1:
                emit(sub, *v, *uv)
            elif m == 2:
                mid = [s[i].along(1) for i in range(3)]
                mid_uv = [sub.map_uv(.5, 0.), sub.map_uv(.5, .5), sub.map_uv(0., .5)]
                halves = [i for i in range(3) if t[i] == 2]
                if len(halves) == 3:
                    emit(sub, v[0], mid[0], mid[2], uv[0], mid_uv[0], mid_uv[2])
                    emit(sub, v[1], mid[1], mid[0], uv[1], mid_uv[1], mid_uv[0])
                    emit(sub, v[2], mid[2], mid[1], uv[2], mid_uv[2], mid_uv[1])
                    emit(sub, mid[0], mid[1], mid[2], mid_uv[0], mid_uv[1], mid_uv[2])
                    continue
                i0 = 2 if halves[0] == 0 and t[2] == 2 else halves[0]
                i1, i2 = (i0+1) % 3, (i0+2) % 3
                emit(sub, v[i0], mid[i0], v[i2], uv[i0], mid_uv[i0], uv[i2])
                if len(halves) == 1:
                    emit(sub, mid[i0], v[i1], v[i2], mid_uv[i0], uv[i1], uv[i2])
                else:
                    emit(sub, mid[i0], v[i1], mid[i1], mid_uv[i0], uv[i1], mid_uv[i1])
                    emit(sub, mid[i0], mid[i1], v[i2], mid_uv[i0], mid_uv[i1], uv[i2])
            else:
                inner, d = m - 2, 1 / (m+1)
                for j in range(inner):
                    for i in range(j+1):
                        v0, v1, v2 = sub.grid(i, j), sub.grid(i+1, j+1), sub.grid(i, j+1)
                        uv0 = sub.map_uv(d + i*d, d + (j-i)*d)
                        uv1 = sub.map_uv(d + (i+1)*d, d + (j-i)*d)
                        uv2 = sub.map_uv(d + i*d, d + (j+1-i)*d)
                        emit(sub, v0, v1, v2, uv0, uv1, uv2)
                        if i < j:
                            emit(sub, v0, sub.grid(i+1, j), v1, uv0, sub.map_uv(d + (i+1)*d, d + (j-i-1)*d), uv1)
                starts = [((d, d), (0., 0.), (d, 0.), (1., 0.)),
                          ((1 - 2*d, d), (1., 0.), (-d, d), (-1., 1.)),
                          ((d, 1 - 2*d), (0., 1.), (0., -d), (0., -1.))]
                for k in range(3):
                    near_uv, far_uv, near_step, far = starts[k]
                    stitch(sub, lambda n, k=k: sub.along_grid(k, n), s[k].along, inner, t[k],
                           near_uv, far_uv, near_step, (far[0] / t[k], far[1] / t[k]))
            continue
        mu, mv = max(t[0], t[2]), max(t[3], t[1])
        if mv == 1 or mu == 1:
            # No inner grid: a strip between two opposite sides.
            left, right = (2, 0) if mv == 1 else (3, 1)
            lt, rt = t[left], t[right]
            if right == 0:
                args = ((0., 1.), (0., 0.), (1 / lt, 0.), (1 / rt, 0.))
            else:
                args = ((0., 0.), (1., 0.), (0., 1 / lt), (0., 1 / rt))
            stitch(sub, lambda n, e=s[left]: e.along(e.edge.T - n), s[right].along, lt, rt, *args)
            continue
        du, dv = 1 / mu, 1 / mv
        for j in range(1, mv-1):
            for i in range(1, mu-1):
                i1 = sub.inner + (i-1) + (j-1) * (mu-1)
                i2, i3, i4 = i1 + 1, i1 + mu, i1 + mu - 1
                u, v = i*du, j*dv
                uv1, uv2 = sub.map_uv(u, v), sub.map_uv(u+du, v)
                uv3, uv4 = sub.map_uv(u+du, v+dv), sub.map_uv(u, v+dv)
                emit(sub, i1, i2, i3, uv1, uv2, uv3)
                emit(sub, i1, i3, i4, uv1, uv3, uv4)
        starts = [((du, dv), (0., 0.), (du, 0.), (1., 0.)), ((1-du, dv), (1., 0.), (0., dv), (0., 1.)),
                  ((1-du, 1-dv), (1., 1.), (-du, 0.), (-1., 0.)), ((du, 1-dv), (0., 1.), (0., -dv), (0., -1.))]
        for k in range(4):
            near_uv, far_uv, near_step, far = starts[k]
            stitch(sub, lambda n, k=k: sub.along_grid(k, n), s[k].along, (mv if k % 2 else mu) - 2, t[k],
                   near_uv, far_uv, near_step, (far[0] / t[k], far[1] / t[k]))
    return owner, where, triangles, patches, corners


ATTRIBUTE_VALUES = {"FLOAT": ("value", 1, "f4"), "INT": ("value", 1, "i4"), "INT8": ("value", 1, "i1"),
                    "BOOLEAN": ("value", 1, "?"), "FLOAT2": ("vector", 2, "f4"), "FLOAT_VECTOR": ("vector", 3, "f4"),
                    "FLOAT_COLOR": ("color", 4, "f4"), "BYTE_COLOR": ("color", 4, "f4")}


def dice_mesh(scene, ob, mod, displaced):
    """Return a triangle mesh diced like Cycles from the limit surface of the last modifier.

    Blender evaluates the surface on a fine grid, tagged with each base face's patch coordinates.
    Cubic interpolation of that grid reproduces a regular bicubic patch exactly.
    """
    import numpy as np
    linear = mod.subdivision_type != "CATMULL_CLARK"
    pixels = mod.adaptive_space != "OBJECT"
    if pixels:
        footprint = dicing_footprint(scene)
        rate = max(.1, mod.adaptive_pixel_size * scene.cycles.dicing_rate)
    else:
        footprint, rate = None, mod.adaptive_object_edge_length * scene.cycles.dicing_rate
    if not rate > 0:
        raise ValueError("zero dicing rate")
    if any(m.type in DICING_UNSUPPORTED for m in ob.modifiers):
        raise ValueError("a particle or simulation modifier precedes it")
    made = []
    try:
        if len(ob.modifiers) > 1 or ob.data.shape_keys:
            probe = ob.copy()
            made.append(probe)
            scene.collection.objects.link(probe)
            probe.modifiers.remove(probe.modifiers[-1])
            # Seed the basis before shape keys. Blender's automatic rest_position
            # starts after shape deformation and may also be authored by the user.
            source = rest_mesh(ob)
            made.insert(0, source)
            probe.data = source
            probe.add_rest_position_attribute = False
            probe.hide_viewport = False
            for m in probe.modifiers:
                m.show_viewport = m.show_render
                if hasattr(m, "render_levels") and hasattr(m, "levels"):
                    m.levels = m.render_levels
            dg = bpy.context.evaluated_depsgraph_get()
            base = bpy.data.meshes.new_from_object(probe.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        else:
            base = rest_mesh(ob)
        made.append(base)
        faces = len(base.polygons)
        if not faces:
            raise ValueError("no faces")
        sizes = np.empty(faces, dtype=np.int32)
        base.polygons.foreach_get("loop_total", sizes)
        base_corners = loop_indices(base)
        level = 1 if linear else next((n for n in (5, 4, 3, 2) if int(sizes.sum()) * 4**(n-1) <= 1 << 20), 0)
        if not level:
            raise ValueError("the base mesh is too dense")
        # Tag every corner with its patch coordinates. Vector corner data is interpolated linearly.
        quad = sizes == 4
        turn = 2 * np.pi / np.repeat(sizes, sizes)
        slot = np.arange(len(base_corners)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        tags = np.stack([np.cos(slot * turn), np.sin(slot * turn), np.zeros(len(slot))], axis=1)
        tags[np.repeat(quad, sizes)] = np.tile([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], (int(quad.sum()), 1))
        base.attributes.new("br_patch", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", tags.astype("f4").ravel())
        base.attributes.new("br_face", "INT", "FACE").data.foreach_set("value", np.arange(faces, dtype=np.int32))
        normals = np.empty(len(base.vertices) * 3, dtype=np.float32)
        base.vertices.foreach_get("normal", normals)
        base.attributes.new(DICING_NORMAL, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", normals)
        probe = bpy.data.objects.new("br dicing", base)
        made.append(probe)
        scene.collection.objects.link(probe)
        refine = probe.modifiers.new("br dicing", "SUBSURF")
        for name in ("subdivision_type", "boundary_smooth", "uv_smooth", "use_creases"):
            setattr(refine, name, getattr(mod, name))
        refine.levels = refine.render_levels = level
        refine.use_limit_surface, refine.quality, refine.use_adaptive_subdivision = True, 3, False
        # Generated coordinates follow the undeformed surface. After a deforming modifier, subdivide that too.
        rest_corners = None
        rest = base.attributes.get(REST)
        if not linear and rest and rest.domain == "POINT" and rest.data_type == "FLOAT_VECTOR":
            undeformed, deformed = (np.empty(len(base.vertices) * 3, dtype=np.float32) for _ in range(2))
            rest.data.foreach_get("vector", undeformed)
            base.vertices.foreach_get("co", deformed)
            if not np.array_equal(undeformed, deformed):
                base.vertices.foreach_set("co", undeformed)
                base.update()
                evaluated = probe.evaluated_get(bpy.context.evaluated_depsgraph_get())
                fine = evaluated.to_mesh()
                points = np.empty(len(fine.vertices) * 3, dtype=np.float32)
                fine.vertices.foreach_get("co", points)
                rest_corners = points.reshape(-1, 3).astype(np.float64)[loop_indices(fine)]
                evaluated.to_mesh_clear()
                base.vertices.foreach_set("co", deformed)
                base.update()
        evaluated = probe.evaluated_get(bpy.context.evaluated_depsgraph_get())
        fine = evaluated.to_mesh()
        try:
            return dice_surface(scene, ob, base, fine, sizes, base_corners, level, linear, footprint, rate, displaced,
                                rest_corners)
        finally:
            evaluated.to_mesh_clear()
    finally:
        for block in reversed(made):
            (bpy.data.objects if isinstance(block, bpy.types.Object) else bpy.data.meshes).remove(block)


def dice_surface(scene, ob, base, fine, sizes, base_corners, level, linear, footprint, rate, displaced, rest_corners):
    import numpy as np
    faces, quad = len(sizes), sizes == 4
    fine_faces = len(fine.polygons)
    starts = np.empty(fine_faces, dtype=np.int32)
    fine.polygons.foreach_get("loop_start", starts)
    if (fine_faces != int(sizes.sum()) * 4**(level-1) or len(fine.loops) != 4 * fine_faces
            or not np.array_equal(starts, np.arange(fine_faces) * 4)):
        raise ValueError("unexpected subdivision topology")

    def read(mesh, attr):
        key, width, kind = ATTRIBUTE_VALUES[attr.data_type]
        values = np.empty(len(attr.data) * width, dtype=kind)
        attr.data.foreach_get(key, values)
        return values.reshape(-1, width)

    fine_corners = loop_indices(fine)
    tags = read(fine, fine.attributes["br_patch"]).astype(np.float64)
    fine_base = read(fine, fine.attributes["br_face"])[:, 0]
    first_patch = np.cumsum(np.where(quad, 1, sizes)) - np.where(quad, 1, sizes)
    from_ngon = np.repeat(~quad, np.where(quad, 1, sizes))
    corner_face = np.repeat(fine_base, 4)
    regular = quad[corner_face]
    cells = np.where(regular, 1 << level, 1 << (level-1))
    # N-gon corners carry points of a regular polygon. Each fine face lies in one corner's sector,
    # where the tag is bilinear between the corner, its two edge midpoints and the centre.
    count = sizes[corner_face]
    step = 2 * np.pi / count
    centre = tags.reshape(-1, 4, 3).mean(axis=1)
    sector = np.repeat(np.rint(np.arctan2(centre[:, 1], centre[:, 0]) / step[::4]), 4) % count
    c, s = np.cos(-sector * step), np.sin(-sector * step)
    x, y = tags[:, 0]*c - tags[:, 1]*s, tags[:, 0]*s + tags[:, 1]*c
    difference = 2 * y / np.sin(step)
    a, b = np.cos(step) / 4, (1 - np.cos(step)) / 2
    total = -2 * (x - 1 - np.cos(step) * difference**2 / 4) / (b + np.sqrt(np.maximum(0, b*b - 4*a*(
        x - 1 - np.cos(step) * difference**2 / 4))))
    u = np.where(regular, tags[:, 0], (total+difference) * .5) * cells
    v = np.where(regular, tags[:, 1], (total-difference) * .5) * cells
    iu, iv = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    if max(np.abs(u-iu).max(), np.abs(v-iv).max()) > 1e-3 or min(iu.min(), iv.min()) < 0 or (
            np.maximum(iu, iv) > cells).any():
        raise ValueError("patch coordinates were not preserved")
    patch = first_patch[corner_face] + np.where(regular, 0, sector).astype(np.int64)
    patches = len(from_ngon)
    rank = np.where(from_ngon, np.cumsum(from_ngon) - 1, np.cumsum(~from_ngon) - 1)
    # One node table per grid size: quads and the corners of n-gons.
    tables = []
    for ngon in (False, True):
        n = (1 << (level - ngon)) + 1
        total_patches = int((from_ngon == ngon).sum())
        table = np.full((total_patches, n, n), -1, dtype=np.int64)
        chosen = from_ngon[patch] == ngon
        table[rank[patch[chosen]], iu[chosen], iv[chosen]] = np.nonzero(chosen)[0]
        if (table < 0).any():
            raise ValueError("incomplete patch grid")
        tables.append((n, table))

    def weights(n, t, width, slope):
        width = min(width, n)
        g = t * (n-1)
        first = np.clip(np.floor(g).astype(np.int64) - (width-1) // 2, 0, n - width)
        local = g - first
        result = np.zeros((len(t), width)) if slope else np.ones((len(t), width))
        for i in range(width):
            for j in range(width):
                if i == j:
                    continue
                if not slope:
                    result[:, i] *= (local - j) / (i - j)
                    continue
                term = np.full(len(t), 1 / (i - j))
                for k in range(width):
                    if k != i and k != j:
                        term *= (local - k) / (i - k)
                result[:, i] += term
        return first, result

    def sample(values, which, uv, width=4, slope=(False, False)):
        """Interpolate fine corner values at patch coordinates. width 1 picks the nearest node.

        slope selects the derivative along U or V, up to the grid spacing.
        """
        which, uv = np.asarray(which), np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        result = np.zeros((len(which), values.shape[1]))
        for ngon, (n, table) in enumerate(tables):
            chosen = np.nonzero(from_ngon[which] == bool(ngon))[0]
            if not len(chosen):
                continue
            rows = rank[which[chosen]]
            if width == 1:
                near = np.rint(uv[chosen] * (n-1)).astype(np.int64)
                result[chosen] = values[table[rows, near[:, 0], near[:, 1]]]
                continue
            (i0, wu), (j0, wv) = weights(n, uv[chosen, 0], width, slope[0]), weights(n, uv[chosen, 1], width, slope[1])
            for i in range(wu.shape[1]):
                for j in range(wv.shape[1]):
                    result[chosen] += (wu[:, i] * wv[:, j])[:, None] * values[table[rows, i0+i, j0+j]]
        return result

    positions = np.empty(len(fine.vertices) * 3, dtype=np.float32)
    fine.vertices.foreach_get("co", positions)
    corner_positions = positions.reshape(-1, 3).astype(np.float64)[fine_corners]
    stencil = 2 if linear else 4
    world = [tuple(row) for row in ob.matrix_world][:3] if footprint else None
    cache = {}

    def point(which, u, v):
        key = (which, u, v)
        found = cache.get(key)
        if found is None:
            p = sample(corner_positions, [which], [(u, v)], stencil)[0]
            p = np.float32(p)  # Cycles evaluates patches in single precision.
            if world:
                p = [m[0]*p[0] + m[1]*p[1] + m[2]*p[2] + m[3] for m in world]
            found = cache[key] = (float(p[0]), float(p[1]), float(p[2]))
        return found

    # Cache only plain patch coordinates and connectivity. Never retain RNA
    # pointers across frame changes or reuse correspondence after remeshing.
    key = (ob.name_full, linear, len(base.vertices), sizes.tobytes(), base_corners.tobytes())
    layout = _shutter_layouts.get(key) if _shutter_layouts is not None else None
    if layout is None:
        split = DiagSplit(point, footprint, rate, scene.cycles.max_subdivisions, from_ngon, len(base.vertices))
        offset = 0
        for face in range(faces):
            split.split_face([int(i) for i in base_corners[offset:offset + sizes[face]]], int(first_patch[face]))
            offset += sizes[face]
        owner, where, triangles, tri_patch, tri_uv = dice_subpatches(
            split, lambda which, uv: sample(corner_positions, which, uv, stencil))
        if _shutter_layouts is not None:
            _shutter_layouts[key] = owner, where, triangles, tri_patch, tri_uv
    else:
        owner, where, triangles, tri_patch, tri_uv = layout
    if not triangles:
        raise ValueError("no triangles")
    used = owner >= 0
    points = np.zeros((len(owner), 3), dtype=np.float32)
    base.vertices.foreach_get("co", points[:len(base.vertices)].ravel())
    points[used] = sample(corner_positions, owner[used], where[used], stencil)
    tri_patch, tri_uv = np.array(tri_patch), np.array(tri_uv).reshape(-1, 2)
    patch_face = np.repeat(np.arange(faces), np.where(quad, 1, sizes))
    first_fine = np.full(faces, -1, dtype=np.int64)
    first_fine[fine_base[::-1]] = np.arange(fine_faces)[::-1]

    mesh = bpy.data.meshes.new(ob.data.name)
    try:
        mesh.from_pydata(points.tolist(), [], triangles)
        mesh.update(calc_edges=True)
        # from_pydata defaults to flat faces even when the source has no
        # sharp_face layer (all smooth). Copy the actual shading flags.
        smooth_faces = np.empty(faces, dtype=bool)
        base.polygons.foreach_get("use_smooth", smooth_faces)
        mesh.polygons.foreach_set("use_smooth", smooth_faces[patch_face[tri_patch]])
        for material in base.materials:
            mesh.materials.append(material)
        for attr in fine.attributes:
            if (attr.name.startswith(".") or attr.name in {"position", REST, "sharp_face", "br_patch", "br_face",
                                                           DICING_NORMAL}
                    or attr.data_type not in ATTRIBUTE_VALUES or attr.domain not in {"POINT", "CORNER", "FACE"}):
                continue
            values = read(fine, attr)
            key, width, kind = ATTRIBUTE_VALUES[attr.data_type]
            smooth = 4 if kind == "f4" else 1
            if attr.domain == "FACE":
                values = values[first_fine[patch_face[tri_patch]]]
            elif attr.domain == "CORNER":
                values = sample(values, np.repeat(tri_patch, 3), tri_uv, smooth)
            else:
                moved = np.zeros((len(owner), width))
                moved[used] = sample(values[fine_corners], owner[used], where[used], smooth)
                values = moved
            if attr.data_type == "FLOAT2" and attr.domain == "CORNER":
                mesh.uv_layers.new(name=attr.name, do_init=False)
                target = mesh.attributes[attr.name]
            else:
                target = mesh.attributes.get(attr.name) or mesh.attributes.new(attr.name, attr.data_type, attr.domain)
            target.data.foreach_set(key, np.ascontiguousarray(values, dtype=kind).ravel())
        # Store the undeformed positions explicitly. Blender's own rest positions would be the diced ones.
        if rest_corners is None:
            rest = fine.attributes.get(REST)
            rest_corners = (read(fine, rest)[fine_corners] if linear and rest and rest.domain == "POINT"
                            and rest.data_type == "FLOAT_VECTOR" else corner_positions)
        moved = points.astype(np.float64)
        moved[used] = sample(rest_corners, owner[used], where[used], stencil)
        mesh.attributes.new(REST, "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", moved.astype(np.float32).ravel())
        # Cycles displaces along the limit normal, or along interpolated base normals for linear patches.
        if linear:
            normals = sample(read(fine, fine.attributes[DICING_NORMAL])[fine_corners], owner[used], where[used], 2)
        else:
            normals = np.cross(sample(corner_positions, owner[used], where[used], 4, (True, False)),
                               sample(corner_positions, owner[used], where[used], 4, (False, True)))
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        moved = np.zeros((len(owner), 3))
        moved[used] = np.where(length > 1e-12, normals / np.maximum(length, 1e-30), (0, 0, 1))
        mesh.attributes.new(DICING_NORMAL, "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", moved.astype(np.float32).ravel())
        if not displaced:
            # Cycles shades smooth faces with these normals. It recomputes them only after displacement.
            mesh.normals_split_custom_set_from_vertices(moved.tolist())
        for layer in mesh.uv_layers:
            layer.active_render = fine.uv_layers[layer.name].active_render
        if fine.uv_layers.active and fine.uv_layers.active.name in mesh.uv_layers:
            mesh.uv_layers.active = mesh.uv_layers[fine.uv_layers.active.name]
        for name in ("active_color_name", "default_color_name"):
            if getattr(fine.attributes, name, "") in mesh.attributes:
                setattr(mesh.attributes, name, getattr(fine.attributes, name))
        # Generated coordinates keep the base mesh's texture space, as in Cycles.
        location, size = ob.data.texspace_location.copy(), ob.data.texspace_size.copy()
        mesh.use_auto_texspace = False
        mesh.texspace_location, mesh.texspace_size = location, size
        mesh.texco_mesh = ob.data.texco_mesh
        mesh.update()
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh


REST = "br_undeformed_position"


def rest_mesh(ob):
    import numpy as np
    mesh = ob.data.copy()
    values = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", values)
    mesh.attributes.new(REST, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", values)
    return mesh


def prepare_dicing(scene, ob, mod, cleanup, fields):
    """Evaluate fields on a local proxy. Keep library IDs and particle emitters intact."""
    try:
        mesh = dice_mesh(scene, ob, mod, bool(fields))
    except (ValueError, RuntimeError) as exc:
        warn("object %s: adaptive subdivision uses one uniform level (%s)" % (ob.name, exc))
        if ob.is_editable and fields:
            uniform_dicing(scene, ob, mod, cleanup)
        return False
    cleanup.callback(bpy.data.meshes.remove, mesh)
    proxy = bpy.data.objects.new("br diced", mesh)
    cleanup.callback(bpy.data.objects.remove, proxy, do_unlink=True)
    scene.collection.objects.link(proxy)
    proxy.matrix_world = ob.matrix_world
    _diced[ob] = proxy
    _rest_sources[ob] = _rest_sources[proxy] = REST
    if fields:
        prepare_displacement(proxy, fields, cleanup)
        if proxy in _displacement_fields:
            _displacement_fields[ob] = _displacement_fields[proxy]
    return True


def mesh_owner(ob, dg):
    proxy = _diced.get(ob.original)
    return proxy.evaluated_get(dg) if proxy else ob


def uniform_dicing(scene, ob, mod, cleanup):
    # Sample the middle as well as the corners. Large patches may straddle
    # the dicing camera even when all corners are outside its frustum.
    mesh = ob.data
    target = dicing_target(scene, mod, ob.matrix_world)
    transform = ob.matrix_world.to_3x3()
    ratio = 1.
    for face in mesh.polygons:
        size = target(face.center)
        a = mesh.vertices[face.vertices[-1]].co
        for i in face.vertices:
            b = mesh.vertices[i].co
            length = (b-a).length if mod.adaptive_space == "OBJECT" else (transform @ (b-a)).length
            midpoint = (a+b)*.5
            near = min(size, target(a), target(midpoint), target((midpoint+face.center)*.5))
            ratio = max(ratio, length / max(1e-9, near))
            a = b
    requested = min(scene.cycles.max_subdivisions, max(1, math.ceil(math.log2(ratio))))
    level = min(requested, mod.bl_rna.properties["render_levels"].hard_max)
    while level and len(mesh.loops) * 4**(level-1) > 262144:
        level -= 1
    if level < requested:
        warn("object %s: adaptive subdivision capped at level %d" % (ob.name, level))
    cleanup.callback(setattr, mod, "render_levels", mod.render_levels)
    mod.render_levels = level


def coarsen_patches(scene, ob, mesh, matrix):
    # Recover the last subdivision step by walking opposite quad corners.
    # A split face has one old vertex, two edge midpoints and one center.
    # Remove only interior centers, retaining shared vertices at transitions.
    mod = adaptive_modifier(ob)
    if (not mod or mod.render_levels < 2 or mod.adaptive_space == "OBJECT" or
            not mesh.vertices or any(len(f.vertices) != 4 for f in mesh.polygons)):
        return
    # A later topology modifier invalidates the subdivision corner order.
    following = list(ob.modifiers)[list(ob.modifiers).index(mod)+1:]
    if any(m.show_render and (m.type != "NODES" or not m.node_group or
                              m.node_group.original != _field_groups.get(ob.original)) for m in following):
        return
    import bmesh
    target = dicing_target(scene, mod, matrix)
    transform = matrix.to_3x3()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        seed = bm.verts[0]
        active = set(bm.faces)
        for _ in range(mod.render_levels-1):
            pending = [seed]
            labels = {seed: 0}
            centers = []
            while pending:
                v = pending.pop()
                role = labels[v]
                if role == 2 and len(v.link_edges) == 4 and not v.is_boundary:
                    if (all(f in active and len(f.verts) == 4 for f in v.link_faces)
                            and len({f.material_index for f in v.link_faces}) == 1
                            and all(e.smooth and not e.seam for e in v.link_edges)):
                        longest = max((transform @ (e.other_vert(v).co-v.co)).length for e in v.link_edges)
                        if 2*longest <= target(v.co):
                            centers.append(v)
                for loop in v.link_loops:
                    if loop.face not in active or len(loop.face.verts) != 4:
                        continue
                    opposite = loop.link_loop_next.link_loop_next.vert
                    other = 2-role
                    if opposite not in labels:
                        labels[opposite] = other
                        pending.append(opposite)
                    elif labels[opposite] != other:
                        return
            if not centers:
                break
            adjacent = {e.other_vert(v) for v in centers for e in v.link_edges}
            untouched = set(bm.faces)
            bmesh.ops.dissolve_verts(bm, verts=centers, use_face_split=False)
            redundant = [v for v in adjacent if v.is_valid and len(v.link_edges) == 2]
            if redundant:
                bmesh.ops.dissolve_verts(bm, verts=redundant, use_face_split=False)
            active = set(bm.faces) - untouched
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def prepare_displacement(ob, fields, cleanup):
    group = bpy.data.node_groups.new("br displacement", "GeometryNodeTree")
    cleanup.callback(bpy.data.node_groups.remove, group)
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    geometry = group.nodes.new("NodeGroupInput").outputs[0]
    names = {}
    for mat, socket in fields:
        try:
            src = active_link(socket).from_socket
        except ValueError:
            continue
        if src.node.type in {"DISPLACEMENT", "VECTOR_DISPLACEMENT"}:
            socket = src.node.inputs["Height" if src.node.type == "DISPLACEMENT" else "Vector"]
        if not socket.is_linked:
            continue
        try:
            value = vertex_field(group, ob, socket)
        except ValueError:
            continue  # The ordinary evaluated graph still handles attributes and constants.
        store = group.nodes.new("GeometryNodeStoreNamedAttribute")
        # Preserve both sides of a UV seam until the first displacing
        # triangle selects the corner and material for each shared vertex.
        store.domain = "CORNER" if ob in _diced.values() else "POINT"
        store.data_type = "FLOAT" if socket.type == "VALUE" else "FLOAT_VECTOR"
        name = "br_disp_%x" % store.as_pointer()
        store.inputs["Name"].default_value = name
        group.links.new(geometry, store.inputs["Geometry"])
        group.links.new(value, store.inputs["Value"])
        geometry = store.outputs["Geometry"]
        names[mat] = name
    if names:
        group.links.new(geometry, group.nodes.new("NodeGroupOutput").inputs[0])
        modifier = ob.modifiers.new("br displacement", "NODES")
        cleanup.callback(ob.modifiers.remove, modifier)
        modifier.node_group = group
        _displacement_fields[ob] = names
        _field_groups[ob] = group


def displacement_offsets(ob, mesh, matrix, index, mat, socket):
    import numpy as np
    node = active_link(socket).from_node
    scalar = node.type == "DISPLACEMENT"
    explicit = scalar or node.type == "VECTOR_DISPLACEMENT"
    if scalar and node.inputs["Normal"].is_linked:
        raise ValueError("linked displacement normal")
    if explicit:
        mid, scale = (constant_input(node, key)[0] for key in ("Midlevel", "Scale"))
        socket = node.inputs["Height" if scalar else "Vector"]
    else:
        mid, scale = 0, 1
    size = 1 if scalar else 3
    name = _displacement_fields.get(ob.original, {}).get(mat.original)
    attr = mesh.attributes.get(name) if name else None
    if attr:
        values = np.empty((len(attr.data), size), dtype=np.float32)
        attr.data.foreach_get("value" if scalar else "vector", values.ravel())
        if attr.domain == "CORNER":
            selected = np.zeros((len(mesh.vertices), size), dtype=np.float32)
            for face in reversed(list(mesh.polygons)):
                if face.material_index == index:
                    for loop in face.loop_indices:
                        selected[mesh.loops[loop].vertex_index] = values[loop]
            values = selected
    else:
        values = np.broadcast_to(EvaluatedGraph(mesh=mesh).read(socket), (len(mesh.vertices), size))
    values = (values - mid) * scale
    if not np.all(np.abs(values) <= 1e9):
        raise ValueError("offset out of range")
    space = node.space if explicit else "WORLD"
    inverse = matrix.to_3x3().inverted() if space == "WORLD" else None
    faces = [face for face in mesh.polygons if face.material_index == index]
    if space == "TANGENT":
        uv = next((uv for uv in mesh.uv_layers if uv.active_render), mesh.uv_layers.active)
        if uv:
            try:
                mesh.calc_tangents(uvmap=uv.name)
            except RuntimeError as exc:
                raise ValueError("tangent frame unavailable") from exc
        offsets = {}
        for face in faces:
            if not uv:
                a, b = face.vertices[:2]
                edge = (mesh.vertices[b].co - mesh.vertices[a].co).normalized()
            for loop in face.loop_indices:
                corner = mesh.loops[loop]
                i = corner.vertex_index
                x, y, z = map(float, values[i])
                n = corner.normal
                t, sign = (corner.tangent, corner.bitangent_sign) if uv else (edge, 1.)
                if ob.original not in _diced or i not in offsets:
                    offsets.setdefault(i, []).append(t*x + n*y + n.cross(t).normalized()*(z*sign))
        return {i: sum(v, Vector()) / len(v) for i, v in offsets.items()}
    result = {}
    diced = mesh.attributes.get(DICING_NORMAL)
    if diced and (diced.domain != "POINT" or diced.data_type != "FLOAT_VECTOR" or len(diced.data) != len(mesh.vertices)):
        diced = None
    for i in {i for face in faces for i in face.vertices}:
        if scalar:
            n = mesh.vertices[i].normal
            if diced and diced.data[i].vector.length_squared:
                n = diced.data[i].vector.copy()
            if inverse is not None:
                n = (inverse.transposed() @ n).normalized()
            delta = n * float(values[i, 0])
        else:
            delta = Vector(values[i])
        result[i] = inverse @ delta if inverse is not None else delta
    return result


def apply_displacement(ob, mesh, matrix, frozen, inst):
    if not mesh.vertices:
        return
    changes = {}
    diced = ob.original in _diced
    # Cycles evaluates one displacement vector per diced vertex at the
    # reference pose and adds it to every corresponding motion position.
    cache_key = None
    if diced and frozen is not None:
        cache_key = ("displacement", instance_key(inst), len(mesh.vertices), loop_indices(mesh).tobytes())
    if cache_key is not None and cache_key in frozen:
        changes = frozen[cache_key]
    else:
        owners = {}
        if diced:
            for face in mesh.polygons:
                if face.material_index >= len(ob.material_slots):
                    continue
                mat = ob.material_slots[face.material_index].material
                if displacement_output(mat) and mat.displacement_method != "BUMP":
                    for i in face.vertices:
                        owners.setdefault(i, face.material_index)
        for index, slot in enumerate(ob.material_slots):
            mat = slot.material
            socket = displacement_output(mat)
            if not socket or mat.displacement_method == "BUMP":
                continue
            try:
                for i, delta in displacement_offsets(ob, mesh, matrix, index, mat, socket).items():
                    if not diced or owners.get(i) == index:
                        changes.setdefault(i, []).append(delta)
            except ValueError as e:
                warn("material %s: displacement omitted (%s)" % (mat.name, e))
        if cache_key is not None:
            frozen[cache_key] = changes
    # Cycles starts BOTH from the undisplaced smooth normals and applies
    # the entire height derivative in the shader (mesh_displace.cpp).
    keep_normals = changes and not diced and all(
        face.use_smooth and face.material_index < len(ob.material_slots)
        and (mat := ob.material_slots[face.material_index].material)
        and mat.displacement_method == "BOTH" for face in mesh.polygons)
    if keep_normals:
        original = [corner.vector.copy() for corner in mesh.corner_normals]
    for i, offsets in changes.items():
        mesh.vertices[i].co += sum(offsets, Vector()) / len(offsets)
    if changes:
        mesh.update()
        if keep_normals:
            mesh.normals_split_custom_set(original)
        if diced and any(face.use_smooth for face in mesh.polygons):
            # Cycles sums unit triangle normals without Blender's corner-angle weighting.
            normals = [Vector() for _ in mesh.vertices]
            for face in mesh.polygons:
                if face.material_index >= len(ob.material_slots):
                    continue
                mat = ob.material_slots[face.material_index].material
                if displacement_output(mat) and mat.displacement_method == "DISPLACEMENT":
                    for i in face.vertices:
                        normals[i] += face.normal
            limit = mesh.attributes[DICING_NORMAL]
            mesh.normals_split_custom_set_from_vertices([
                n.normalized() if n.length_squared else limit.data[i].vector for i, n in enumerate(normals)])
    return bool(keep_normals)


def displacement_bump(graph, mat):
    socket = displacement_output(mat)
    if not socket or mat.displacement_method == "DISPLACEMENT":
        return
    node = active_link(socket).from_node
    if node.type != "DISPLACEMENT" or node.inputs["Normal"].is_linked:
        raise ValueError("expected scalar displacement without a custom normal")
    if node.inputs["Midlevel"].is_linked:
        raise ValueError("linked displacement midlevel")
    graph.remaining = 4096
    height = graph.input(node.inputs["Height"], ())
    distance = graph.input(node.inputs["Scale"], ())
    if mat.displacement_method == "BOTH" and not graph.undisplaced_normals:
        # Subtract the linearly interpolated vertex height. The displaced
        # triangle already accounts for that part of the slope.
        attr = _displacement_fields.get(graph.ob.original, {}).get(mat.original)
        if not attr or attr not in graph.render_mesh.attributes:
            if not node.inputs["Height"].is_linked:
                return
            raise ValueError("no vertex heights for residual bump")
        linear = graph.emit("attribute", graph.attribute_slot(attr))
        height = graph.emit("sub", height, graph.emit("x", linear))
    if node.space == "OBJECT":
        graph.per_instance = True
        normal = graph.emit("normal")
        matrix = graph.world.to_3x3()
        projected = [graph.sum_components(graph.emit("mul", normal, graph.constant(axis))) for axis in matrix.col]
        squares = [graph.emit("mul", v, v) for v in projected]
        length = graph.emit("sqrt", graph.emit("add", graph.emit("add", *squares[:2]), squares[2]))
        distance = graph.emit("mul", distance, length)
    graph.displaced_normal = graph.emit("bump", height, graph.constant(1), distance,
                                        graph.constant(.1), graph.emit("normal"))


def hair_material(ob, mat, mats, images, graph=None, kind="hair"):
    name = "%s%d" % (kind, len(mats))
    color, mapping, normal, bump, bsdf, emission = material_params(mat, images, graph=graph)
    record = f(*color)
    # Point cloud instances carry their own shader attributes.
    attributes = graph and graph.attributes and ob.type != "POINTCLOUD"
    if (attributes or (graph and graph.uv_layer is not None) or mapping or normal
            or bump or (bsdf and (bsdf[1] or bsdf[3][0]))):
        warn("%s %s: mesh attributes or texture parameters unavailable" % (kind, ob.name))
    if bsdf:
        record += " principled " + f(*bsdf[0]) + (" multiscatter" if bsdf[2] else "")
    if not getattr(ob, "visible_shadow", True):
        emission += " noshadow"
    mats[name] = record + emission
    return name


def subdivide_hair(points, radii, divisions):
    # Sample the cardinal spline before tessellating each tube or strip.
    positions, widths = [], []
    for i in range(len(points) - 1):
        a, b = points[i], points[i+1]
        da = (b - points[max(0, i-1)]) * .5
        db = (points[min(len(points)-1, i+2)] - a) * .5
        for j in range(divisions):
            t = j / divisions
            p = a + (b-a) * (t*t*(3-2*t)) + (da*(1-t) - db*t) * (t*(1-t))
            positions.append(p)
            widths.append(radii[i] * (1-t) + radii[i+1] * t)
    return positions + points[-1:], widths + radii[-1:]


def particle_hair(inst, dg, mw, mats, tris, images, graphs):
    ob = inst.object
    render = dg.mode == "RENDER"
    curve_index = 0
    for mod in ob.modifiers:
        if mod.type != "PARTICLE_SYSTEM" or not (mod.show_render if render else mod.show_viewport):
            continue
        ps = mod.particle_system
        settings = ps.settings
        if settings.type != "HAIR" or settings.render_type != "PATH":
            continue
        steps = 1 << (settings.render_step if render else settings.display_step)
        parents, children = len(ps.particles), len(ps.child_particles)
        first = parents if children and not settings.use_parent_particles else 0
        end = parents + children
        sides = 8 if (end - first) * steps <= 65536 else 4
        scene = dg.scene_eval
        ribbon = scene.cycles_curves.shape == "RIBBONS"
        if not ob.matrix_world.to_3x3().determinant():
            warn("hair %s: singular emitter transform, paths omitted" % ob.name)
            continue
        inverse = ob.matrix_world.inverted()
        slot = settings.material - 1
        mat = ob.material_slots[slot].material if 0 <= slot < len(ob.material_slots) else None
        graph = ShaderGraph(images, ob, mw, mat)
        graph.random = object_random(inst)
        graph.particle_path = True
        name = hair_material(ob, mat, mats, images, graph)
        graphs[name] = graph
        CLAMP_FACTS["surfaces"][name] = "particle hair on " + ob.name
        divisions = 1 << min(scene.cycles_curves.subdivisions, 10)
        if steps * divisions * (end - first) > 65536:
            divisions = 1
        shape = settings.shape
        exponent = 1 + shape if shape < 0 else 1 / max(1 - shape, 1e-6)
        root = settings.root_radius * settings.radius_scale * .5
        tip = settings.tip_radius * settings.radius_scale * .5
        start = len(tris)
        for i in range(first, end):
            points, lengths = [], []
            for j in range(steps + 1):
                p = inverse @ ps.co_hair(object=ob, particle_no=i, step=j)
                if not points or p != points[-1]:
                    lengths.append(lengths[-1] + (p - points[-1]).length if points else 0.)
                    points.append(p)
            if len(points) < 2 or not 0 < lengths[-1] < math.inf or any(
                    a == b for a, b in zip(points, points[2:])):
                continue
            radii = [tip + (root - tip) * (1 - s / lengths[-1]) ** exponent for s in lengths]
            if settings.use_close_tip:
                radii[-1] = 0.
            if not max(radii):
                continue
            u0 = index_random(curve_index) if graph.strand_random else 0.
            curve_index += 1
            if divisions > 1:
                points, radii = subdivide_hair(points, radii, divisions)
            channels = []
            for field in graph.strand_channels:
                if isinstance(field, tuple) and field[0] == "uv":
                    # Blender resolves child interpolation from the strand index.
                    # Parent particles also require the corresponding RNA pointer.
                    parent = ps.particles[i if i < parents else 0]
                    uv = ps.uv_on_emitter(mod, parent, particle_no=i, uv_no=field[1])
                    channels.append([(*uv, 0, 1)] * len(points))
                elif field == "dimensions":
                    scale = (mw.to_3x3() @ Vector((1., 1., 1.))).length / math.sqrt(3)
                    channels.append([(lengths[-1], 2 * r * scale, 0, 1) for r in radii])
                else:
                    channels.append([(*(mw.to_3x3() @ (points[min(j+1, len(points)-1)] -
                                                         points[max(0, j-1)])).normalized(), 1)
                                     for j in range(len(points))])
            values = (x for p, r in zip(points, radii) for x in (*p, r))
            tris.append("strand %s %d %d " % (name, sides, len(points)) + f(*values)
                        + (" ribbon" if ribbon else " round")
                        + (" strand_u " + f(u0) if graph.strand_random else "")
                        + "".join(" strand_attr " + f(*(x for row in channel for x in row))
                                  for channel in channels))
        if len(tris) == start:
            warn("hair %s: no renderable particle paths" % ob.name)


def spline_keys(keys, divisions):
    """Sample Catmull-Rom keys as Cycles evaluates 3D curves: every component together, with the end keys repeated."""
    last = len(keys) - 1
    out = []
    for i in range(last):
        quads = list(zip(keys[max(i-1, 0)], keys[i], keys[i+1], keys[min(i+2, last)]))
        for j in range(divisions):
            t = j / divisions
            out.append(tuple(.5 * (2*b + (c-a)*t + (2*a - 5*b + 4*c - d)*t*t + (3*b - a - 3*c + d)*t*t*t)
                             for a, b, c, d in quads))
    out.append(tuple(keys[-1]))
    return out


# Refinement stops near this many triangles per Curves or point cloud object.
MODERN_TRIANGLES = 1 << 20


def point_topology(ob):
    if ob.type == "CURVES":
        return tuple(c.points_length for c in ob.data.curves)
    return len(ob.data.points)


def point_keys(ob):
    """Copy local coordinates and radii before frame_set invalidates the data."""
    import numpy as np
    data = ob.data
    coords = np.empty((len(data.points), 4), dtype=np.float32)
    if len(coords):
        xyz = np.empty(3 * len(coords), dtype=np.float32)
        data.attributes["position"].data.foreach_get("vector", xyz)
        coords[:, :3] = xyz.reshape(-1, 3)
        radius = data.attributes.get("radius")
        if radius:
            widths = np.empty(len(coords), dtype=np.float32)
            radius.data.foreach_get("value", widths)
            coords[:, 3] = widths
        else:
            coords[:, 3] = .005 if ob.type == "CURVES" else data.points[0].radius
    return coords, point_topology(ob)


def sampled_points(inst, frozen, sample, motion_keys=None):
    ob = inst.object
    if frozen is not None and ob.type == "POINTCLOUD":
        key = ("velocity_points", instance_key(inst))
        if motion_keys is None:
            velocity = ob.data.attributes.get("velocity")
            if velocity and velocity.domain == "POINT" and velocity.data_type == "FLOAT_VECTOR":
                import numpy as np
                coords, topology = point_keys(ob)
                speed = np.empty(3*topology, dtype=np.float32)
                velocity.data.foreach_get("vector", speed)
                frozen[key] = coords, speed.reshape(-1,3)
        elif key in frozen:
            coords, speed = frozen[key]
            if len(coords) == len(ob.data.points):
                result = coords.copy()
                if ob.cycles.use_motion_blur and ob.cycles.use_deform_motion:
                    render = bpy.context.scene.render
                    seconds = (motion_keys.t-.5)*(motion_keys.end-motion_keys.start)*render.fps_base/render.fps
                    result[:,:3] += speed*seconds
                return result
    if frozen is not None and not (getattr(ob.cycles, "use_motion_blur", True)
                                   and getattr(ob.cycles, "use_deform_motion", True)):
        key = ("point_keys", instance_key(inst))
        if key not in frozen:
            frozen[key] = point_keys(ob)
        coords, topology = frozen[key]
        if topology == point_topology(ob):
            return coords
        warn("object %s: changing topology prevents freezing deformation" % ob.name)
    elif sample:
        a, b, t = sample
        if a[1] is not None and b[1] is not None and a[2] == b[2] == point_topology(ob):
            import numpy as np
            return np.where(a[1] == b[1], a[1], a[1] * (1-t) + b[1] * t)
    return None


def curve_major_axes(data):
    """Evaluate Blender's Normal field on a copy, preserving tilt and the curve's twist mode.
    The RNA normals collection can be all zero even for valid evaluated curves."""
    scene = bpy.data.scenes.new("br curve normals")
    group = bpy.data.node_groups.new("br curve normals", "GeometryNodeTree")
    copy = data.copy()
    obj = bpy.data.objects.new("br curve normals", copy)
    try:
        scene.collection.objects.link(obj)
        for direction in ("INPUT", "OUTPUT"):
            group.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
        src = group.nodes.new("NodeGroupInput")
        dest = group.nodes.new("NodeGroupOutput")
        store = group.nodes.new("GeometryNodeStoreNamedAttribute")
        store.domain = "POINT"
        store.data_type = "FLOAT_VECTOR"
        store.inputs["Name"].default_value = "br_normal"
        normal = group.nodes.new("GeometryNodeInputNormal")
        group.links.new(src.outputs[0], store.inputs["Geometry"])
        group.links.new(normal.outputs[0], store.inputs["Value"])
        group.links.new(store.outputs[0], dest.inputs[0])
        obj.modifiers.new("normals", "NODES").node_group = group
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            # Cycles reads the stored key normal in object space and projects it off world dPdu.
            # Octahedral encoding maps a zero Free normal to the centre
            # of the 16-bit grid, just off the positive Z pole.
            pole = Vector((1, 1, 65533)).normalized()
            return [p.vector.copy() if p.vector.length_squared else pole
                    for p in evaluated.data.attributes["br_normal"].data]
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.hair_curves.remove(copy)
        bpy.data.node_groups.remove(group)
        bpy.data.scenes.remove(scene)


def hair_geometry(inst, scene, mw, mats, tris, images, graphs, positions, query_attributes):
    # Blender's modern Curves data is not a Mesh. Cycles reads its control points as Catmull-Rom keys with
    # per-point radii and shades every curve with the first material slot (blender/curves.cpp). Legacy beveled
    # Curve objects still use to_mesh.
    ob = inst.object
    data = ob.data
    ribbon = scene.cycles_curves.shape == "RIBBONS"
    smooth = scene.cycles_curves.shape in {"RIBBONS", "THICK"}
    mat = ob.material_slots[0].material if ob.material_slots else None
    graph = ShaderGraph(images, ob, mw, mat)
    graph.random = object_random(inst)
    graph.particle_path = graph.curve_keys = True
    name = hair_material(ob, mat, mats, images, graph)
    graphs[name] = graph
    CLAMP_FACTS["surfaces"][name] = "curves on " + ob.name
    major = curve_major_axes(data) if "major" in graph.strand_channels else None
    radii = data.attributes.get("radius")
    segments = sum(max(c.points_length - 1, 0) for c in data.curves)
    # Preserve small emissive tube meshes and their existing shading normals.
    # Large round segments participate in direct lighting analytically.
    native = not ribbon and (" emission " not in mats[name] or segments * 16 > MODERN_TRIANGLES)
    if native:
        sides, divisions = 8, 8
        while divisions > 1 and segments * divisions > MODERN_TRIANGLES:
            divisions >>= 1
    elif ribbon:
        # Cycles splits each ribbon segment into this many straight pieces.
        sides, divisions = 8, 1 << min(scene.cycles_curves.subdivisions, 4)
        while divisions > 1 and segments * divisions > MODERN_TRIANGLES:
            divisions >>= 1
    else:
        # Cycles intersects the smooth tube itself, so refine while the object stays small.
        sides, divisions = next((c for c in ((32, 8), (16, 8), (16, 4), (8, 4), (8, 2))
                                 if 2 * c[0] * c[1] * segments <= MODERN_TRIANGLES), (8, 1))
    if not smooth:
        divisions = 1
    # A regular polygon of this radius has the circumference of the round tube, which keeps its mean width.
    inflate = 1 if ribbon or native else (math.pi / sides) / math.sin(math.pi / sides)
    scale = (mw.to_3x3() @ Vector((1., 1., 1.))).length / math.sqrt(3)
    start = len(tris)
    for curve in data.curves:
        keys, lengths, indices = [], [], []
        for p in curve.points:
            key = tuple(map(float, positions[p.index])) if positions is not None else (
                *p.position, p.radius if radii else .005)
            if not keys:
                lengths.append(0.)
            elif keys[-1][:3] != key[:3]:
                lengths.append(lengths[-1] + (Vector(key[:3]) - Vector(keys[-1][:3])).length)
            else:
                continue
            keys.append(key)
            indices.append(p.index)
        if len(keys) < 2 or not any(k[3] > 0 for k in keys):
            continue
        steps = divisions
        while steps > 1 and (len(keys) - 1) * steps >= 65536:
            steps >>= 1
        if (len(keys) > 65536 or not 0 < lengths[-1] < math.inf
                or any(not (0 <= k[3] <= 1e9 and all(abs(x) <= COORD_MAX for x in k[:3])) for k in keys)):
            warn("hair %s: invalid strand omitted" % ob.name)
            continue
        # Cycles interpolates Intercept and Thickness linearly between keys, unlike the tube itself.
        points, intercepts, widths, samples = [], [], [], []
        for j, key in enumerate(spline_keys(keys, steps) if steps > 1 else keys):
            if points and points[-1][:3] == key[:3]:
                continue
            a, t = divmod(j, steps)
            b = min(a + 1, len(keys) - 1)
            samples.append((indices[a], indices[b], t / steps))
            points.append((*key[:3], min(max(key[3], 0.), 1e9)))
            intercepts.append((lengths[a] + (lengths[b] - lengths[a]) * t / steps) / lengths[-1])
            widths.append(2 * scale * (keys[a][3] + (keys[b][3] - keys[a][3]) * t / steps))
        if len(points) < 2 or any(a[:3] == b[:3] for a, b in zip(points, points[2:])):
            continue
        channels = []
        # Named Raycast fields follow material channels, in reverse
        # order like mesh corner records. Reserve missing fields too.
        if len(graph.strand_channels) + len(query_attributes) > 8:
            raise ValueError("Raycast and local attributes exceed eight strand fields")
        fields = list(graph.strand_channels)
        for attr_name in reversed(query_attributes):
            attr = data.attributes.get(attr_name)
            fields.append(("query", attr_name) if attr and attr.domain in {"POINT", "CURVE"} else None)
        for field in fields:
            if field is None:
                channels.append([(0, 0, 0, 0)] * len(points))
                continue
            if field == "dimensions":
                channels.append([(lengths[-1], width, 0, 1) for width in widths])
            elif isinstance(field, tuple):
                attr = data.attributes[field[1]]
                if attr.domain == "CURVE":
                    channels.append([attribute_value(attr, curve.index)] * len(points))
                else:
                    values = {i: attribute_value(attr, i) for i in indices}
                    channels.append([tuple(x + (y-x)*t for x, y in zip(values[a], values[b]))
                                     for a, b, t in samples])
            elif field == "intercept":
                channels.append([(v, v, v, 1) for v in intercepts])
            elif field == "major":
                values = []
                for j, (a, b, t) in enumerate(samples):
                    n = major[a].lerp(major[b], t)
                    axis = Vector(channels[graph.strand_channels.index("axis")][j][:3])
                    if axis.cross(n).length_squared < 1e-12:
                        # Cycles make_orthonormals for missing or parallel Free normals.
                        n = Vector((-1, 1, 1) if axis.x == axis.y == axis.z else (1, 1, 1))
                        n = axis.cross(n.cross(axis)).normalized()
                    values.append((*n, 1))
                channels.append(values)
            else:
                channels.append([(*(mw.to_3x3() @ (Vector(points[min(j+1, len(points)-1)][:3]) -
                                                     Vector(points[max(0, j-1)][:3]))).normalized(), 1)
                                 for j in range(len(points))])
        tris.append("strand %s %d %d " % (name, sides, len(points))
                    + f(*(x for p in points for x in (*p[:3], p[3] * inflate)))
                    + (" ribbon" if ribbon else " round" if native else "")
                    + (" strand_u " + f(index_random(curve.index)) if graph.strand_random else "")
                    + "".join(" strand_attr " + f(*(x for row in channel for x in row)) for channel in channels))
    if len(data.curves) and len(tris) == start:
        warn("hair %s: no renderable curves" % ob.name)


def unit_sphere(level, cache={}):
    """Triangles of an icosphere whose surface area equals the unit sphere, so emitted power and mean silhouette match."""
    if level not in cache:
        g = (1 + math.sqrt(5)) / 2
        verts = [Vector(v).normalized() for v in (
            (-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
            (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1))]
        faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                 (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                 (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        faces = [tuple(verts[i] for i in face) for face in faces]
        for _ in range(level):
            split = []
            for a, b, c in faces:
                ab, bc, ca = ((a+b).normalized(), (b+c).normalized(), (c+a).normalized())
                split += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
            faces = split
        area = sum((b-a).cross(c-a).length / 2 for a, b, c in faces)
        cache[level] = faces, math.sqrt(4 * math.pi / area)
    return cache[level]


def cull_point_exits():
    # Cycles' native intersector culls sphere back faces. CPU Embree
    # builds choose this at compile time, even for the same Blender hash.
    import ctypes
    import _cycles
    if bpy.context.scene.cycles.device != "CPU" or not _cycles.with_embree:
        return True
    try:
        lib = ctypes.CDLL(None)
        create, prop, release = lib.rtcNewDevice, lib.rtcGetDeviceProperty, lib.rtcReleaseDevice
    except (AttributeError, OSError):
        return True
    create.restype = ctypes.c_void_p
    prop.restype = ctypes.c_ssize_t
    release.restype = None
    device = ctypes.c_void_p(create(b"threads=1"))
    if not device:
        return True
    try:
        # RTC_DEVICE_PROPERTY_BACKFACE_CULLING_SPHERES_ENABLED in Embree 4.
        return prop(device, 0) < 40000 or bool(prop(device, 62))
    finally:
        release(device)


def gaussian_geometry(inst, mw, mats, tris, images, graphs, objects, options, positions):
    """Lower Cycles Gaussian points into independent anisotropic ray primitives."""
    from mathutils import Quaternion
    ob = inst.object
    cloud = ob.data
    mat = ob.material_slots[0].material if ob.material_slots else None
    graph = ShaderGraph(images, ob, mw, mat)
    graph.random = object_random(inst)
    attrs = cloud.attributes
    harmonics = []
    for j in range(15):
        coefficient = attrs.get("radiance:sh_%d" % j)
        if not coefficient:
            break
        harmonics.append(coefficient)
    if harmonics:
        graph.attributes.extend([None]*7)
        inverse = mw.to_3x3().inverted()
    if mat:
        name = hair_material(ob, mat, mats, images, graph, "gaussian")
    else:
        name = "gaussian%d" % len(mats)
        mats[name] = "0 0 0 emission 1 1 1"
        graph.bindings["emission_color"] = graph.splat_color()
    graphs[name] = graph
    CLAMP_FACTS["surfaces"][name] = "Gaussian cloud " + ob.name
    if options:
        tris.append("object %d" % objects + options)
    def linear(x):
        c = .5 + .28209479177387814*x
        return max(c, 0)/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4
    for i, p in enumerate(cloud.points):
        def field(key, default):
            attr = attrs.get(key)
            if attr is None:
                return default
            item = attr.data[i]
            if attr.data_type == "FLOAT_COLOR":
                return tuple(item.color)
            if attr.data_type == "QUATERNION":
                return tuple(item.value)
            return tuple(item.vector)
        center = mw @ (Vector(positions[i,:3]) if positions is not None else p.co)
        base = field("radiance:base", (0, 0, 0, .5))
        scale = field("scale", (.001,)*3)
        rotation = Quaternion(field("rotation", (1,0,0,0))).normalized().to_matrix()
        axes = mw.to_3x3() @ rotation
        widths = [abs(s)*v.length for s,v in zip(scale,axes.col)]
        opacity = base[3]
        if opacity <= .01 or min(widths) == 0:
            continue
        x, y, z = (v.normalized() for v in axes.col)
        if max(abs(x.dot(y)), abs(x.dot(z)), abs(y.dot(z))) > 1e-5:
            raise ValueError("sheared Gaussian point transform")
        line = "splat %s " % name + f(*center, *widths, *x, *y, opacity)
        if harmonics:
            coeff = [base[:3], *(a.data[i].vector for a in harmonics)]
            coeff.extend([(0.,)*3]*(16-len(coeff)))
            line += " harmonics " + f(*(v for row in (*inverse, *coeff) for v in row))
        for key in graph.attributes:
            if key is None:
                continue
            if key is SPLAT_RADIANCE:
                values = (*map(linear,base[:3]), 1.)
            elif key is POINT_CENTER:
                values = (*center, max(widths)*math.sqrt(2*math.log(100*opacity)))
            elif key is POINT_RANDOM:
                values = (index_random(i),)*3 + (1.,)
            else:
                values = attribute_value(attrs[key], i)
            line += " point_attr " + f(*values)
        tris.append(line)
    if options:
        tris.append("object -1")
    return objects + int(bool(options))


def point_geometry(inst, mw, mats, tris, images, graphs, assets, motion, objects, options, positions, lights):
    # Cycles renders each point of a point cloud as a sphere shaded by the first material slot.
    ob = inst.object
    cloud = ob.data
    if getattr(cloud, "type", "") == "GAUSSIAN_SPLAT":
        if motion:
            warn("point cloud %s: continuous Gaussian transform motion unavailable" % ob.name)
        return gaussian_geometry(inst, mw, mats, tris, images, graphs, objects, options, positions)
    spheres = []
    for i, p in enumerate(cloud.points):
        center, radius = ((Vector(positions[i, :3]), float(positions[i, 3])) if positions is not None
                          else (Vector(p.co), p.radius))
        if not (all(abs(x) <= COORD_MAX for x in center) and 0 <= radius <= 1e9):
            warn("point cloud %s: invalid point omitted" % ob.name)
        elif radius > 0:
            spheres.append((i, center, radius))
    if not spheres:
        return objects
    level = next((n for n in (3, 2, 1) if len(spheres) * 20 * 4**n <= MODERN_TRIANGLES), 0)
    native = len(spheres) * 20 > MODERN_TRIANGLES
    mat = ob.material_slots[0].material if ob.material_slots else None
    scale = (mw.to_3x3() @ Vector((1., 1., 1.))).length / math.sqrt(3)
    if volume_only(mat):
        # A cloud enters the stack as one object. Back faces are culled,
        # so a closed icosphere would introduce a spurious exit.
        try:
            if motion or len(spheres) > 1048576 or not 0 < scale:
                raise ValueError("invalid scale, moving or oversized point volume")
            params = medium_params(mat)
            if params[-1]:
                raise ValueError("spatial point volume")
            hidden = hidden_rays(ob)
            points = [(mw @ center, radius * scale) for _, center, radius in spheres]
            lo = [min(p[k]-r for p, r in points) for k in range(3)]
            hi = [max(p[k]+r for p, r in points) for k in range(3)]
            start = len(lights)
            append_medium(lights, lo, hi, params, False)
            if len(lights) > start:
                lights[-1] += " points %d " % len(points) + " ".join(f(*p, r) for p, r in points)
                if cull_point_exits():
                    lights[-1] += " cull_exits"
                if hidden:
                    lights[-1] += " hidden %d" % hidden
        except ValueError as reason:
            warn("point cloud %s: volume is not exported (%s)" % (ob.name, reason))
        return objects
    graph = ShaderGraph(images, ob, mw, mat)
    graph.random = object_random(inst)
    name = hair_material(ob, mat, mats, images, graph, "points")
    graphs[name] = graph
    CLAMP_FACTS["surfaces"][name] = "point cloud " + ob.name
    if not native:
        faces, grow = unit_sphere(level)
    # Keep animated points in object space: interpolating their world-space
    # endpoints would change the trajectory when the cloud rotates.
    start = len(tris)
    if native and not motion and options:
        tris.append("object %d" % objects + options)
    if not native and not motion:
        tris.append("asset " + name)
        for face in faces:
            tris.append("tri %s %s n %s" % (name, f(*(x for v in face for x in v * grow)),
                                            f(*(x for v in face for x in v))))
        tris.append("endasset")
        if options:
            tris.append("object %d" % objects + options)
    for i, center, radius in spheres:
        suffix = ""
        for key in graph.attributes:
            if key is POINT_CENTER:
                values = (*(mw @ center), radius * scale)
            elif key is POINT_RANDOM:
                values = (index_random(i),) * 3 + (1,)
            else:
                values = attribute_value(cloud.attributes[key], i)
            if not all(abs(x) <= COORD_MAX for x in values):
                warn("point cloud %s: invalid shader attribute, using zero on affected point" % ob.name)
                values = (0,) * 4
            if native:
                suffix += " point_attr " + f(*values)
            else:
                suffix += (" graph_attr " + f(*values * 3) if motion else " instance_attr " + f(*values))
        if native:
            if not motion:
                center, radius = mw @ center, radius * scale
            tris.append("sphere %s " % name + f(*center, radius) + suffix)
        elif motion:
            for face in faces:
                tris.append("tri %s %s%s n %s" % (name, f(*(x for v in face for x in center + v * (radius * grow))),
                                                 suffix, f(*(x for v in face for x in v))))
        else:
            transform = mw @ Matrix.Translation(center) @ Matrix.Scale(radius, 4)
            tris.append("instance %s " % name + affine(transform) + suffix)
    if motion:
        return linked_instance(tris, start, assets, mw, motion, objects, options)
    if options:
        tris.append("object -1")
        objects += 1
    return objects


def outside_render(scene, ob, matrix):
    settings = scene.cycles
    distance = settings.use_distance_cull and ob.cycles.use_distance_cull
    camera = settings.use_camera_cull and ob.cycles.use_camera_cull
    if not scene.render.use_simplify or not (distance or camera):
        return False
    cam = scene.camera
    view = cam.matrix_world.normalized().inverted() @ matrix
    points = [view @ Vector(v) for v in ob.bound_box]
    if distance:
        closest = [max(0, min(p[k] for p in points), -max(p[k] for p in points)) for k in range(3)]
        if Vector(closest).length > settings.distance_cull_margin:
            return True
    if camera and cam.data.type in {"PERSP", "ORTHO"}:
        frame = cam.data.view_frame(scene=scene)
        for k in range(2):
            lo, hi = min(p[k] for p in frame), max(p[k] for p in frame)
            margin = (hi-lo)*settings.camera_cull_margin
            scales = [1 if cam.data.type == "ORTHO" else p.z/frame[0].z for p in points]
            if all(p[k] < (lo-margin)*s for p,s in zip(points, scales)) or all(
                    p[k] > (hi+margin)*s for p,s in zip(points, scales)):
                return True
    return False


def receiver_groups(dg, shadows=False):
    """Map each collection to an include/exclude rule and one receiver bit."""
    groups = {}
    for inst in dg.object_instances:
        ob = inst.object
        if (ob.type != "LIGHT" and not shadows) or not inst.show_self:
            continue
        links = getattr(ob.original, "light_linking", None)
        if not links:
            continue
        c = links.blocker_collection if shadows else links.receiver_collection
        if not c or c in groups:
            continue
        if len(groups) >= (7 if shadows else 16):
            warn("light %s: too many linking collections" % ob.name)
            continue
        include, exclude = set(), set()
        for entry, obj in zip(c.collection_objects, c.objects):
            (exclude if entry.light_linking.link_state == "EXCLUDE" else include).add(obj)
        for entry, child in zip(c.collection_children, c.children):
            (exclude if entry.light_linking.link_state == "EXCLUDE" else include).update(child.all_objects)
        groups[c] = len(groups)+1, include, exclude
    return groups


def link_options(ob, groups, shadows, inst):
    """The object record suffix for light linking, shadow linking and ray visibility; empty when nothing applies."""
    excluded = sum(1 << (i-1) for i, include, exclude in groups.values()
                   if ob.original in exclude or (include and ob.original not in include))
    unblock = sum(1 << (i-1) for i, include, exclude in shadows.values()
                  if ob.original in exclude or (include and ob.original not in include))
    links = getattr(ob.original, "light_linking", None)
    blocker = shadows.get(links.blocker_collection) if links else None
    options = (" exclude %d" % excluded if excluded else "") + (" unblock %d" % unblock if unblock else "")
    if blocker:
        options += " blocker %d" % blocker[0]
    # A hidden ray type passes through the object. Shadow rays use noshadow materials.
    for kind in ("camera", "diffuse", "glossy", "transmission"):
        if not getattr(ob, "visible_" + kind, True):
            options += " no" + kind
    if not getattr(ob, "visible_volume_scatter", True):
        options += " novolume"
    parent = inst.parent if inst.is_instance and inst.parent else ob
    if ob.is_shadow_catcher or parent.is_shadow_catcher:
        options += " shadow_catcher"
    if parent.is_holdout or parent.original.holdout_get():
        options += " holdout"
    return options


def linked_instance(tris, start, assets, matrix, motion, objects, options):
    """write_instance, with the instance in its own object record when it has link options. Returns the next object id."""
    write_instance(tris, start, assets, matrix, motion)
    if len(tris) == start or not options:
        return objects
    tris.insert(len(tris) - 1, "object %d" % objects + options)
    tris.append("object -1")
    return objects + 1


def motion_transform(a, b, t):
    # Matrix.lerp decomposes and recomposes even identical transforms. Keep
    # stationary endpoints exact so shutter samples can reuse the base mesh.
    # Matrix.__eq__ is approximate and could discard a small real movement.
    return a.copy() if tuple(map(tuple, a)) == tuple(map(tuple, b)) else a.lerp(b, t)


# The ingestion bridge supplies a list through runpy. Standalone exports
# retain their original report and byte stream.
_instance_trace = globals().get("ingestion_trace")


def traced_instances(dg, tris, lights):
    if _instance_trace is None:
        yield from dg.object_instances
        return
    frame = []
    _instance_trace.append(frame)
    for inst in dg.object_instances:
        ob = inst.object.original
        if ob in _grid_probes:
            continue
        parent = inst.parent.original if inst.is_instance and inst.parent else None
        row = dict(object=[ob.id_type, ob.name, ob.library.name if ob.library else None],
                   parent=[parent.id_type, parent.name, parent.library.name if parent.library else None] if parent else None,
                   type=inst.object.type, persistent_id=list(inst.persistent_id), ranges=[])
        a, b = len(tris), len(lights)
        yield inst
        frame.append(row)
        for start, lines, section in ((a, tris, "geometry"), (b, lights, "lights")):
            if len(lines) > start:
                row["ranges"].append(dict(section=section, start=start, count=len(lines)-start,
                                          records=dict(Counter(line.split(" ", 1)[0] for line in lines[start:]))))
    # Shader and world programs are prepended later. Retain the body length
    # so the writer can locate the original instance span in the final stream.
    for row in frame:
        for span in row["ranges"]:
            if span["section"] == "geometry":
                span["start"] -= len(tris)


def raycast_attributes():
    # Hits can land on a mesh exported before the calling material. Reserve
    # named fields at the end of each corner record in reverse slot order.
    trees = [m.node_tree for m in bpy.data.materials if m.node_tree]
    trees.extend(t for t in bpy.data.node_groups if t.bl_idname == "ShaderNodeTree")
    names = set()
    for tree in trees:
        for node in tree.nodes:
            if node.type != "MATERIAL_RAYCAST":
                continue
            for output in node.outputs:
                if output.is_linked and output.identifier.startswith("Attribute_"):
                    source = node.inputs[3 + int(output.identifier.split("_")[1])]
                    if not source.is_linked and source.default_value:
                        names.add(source.default_value)
    return sorted(names)


def raycast_records(mesh, triangle, names):
    for name in reversed(names):
        attr = mesh.attributes.get(name)
        indices = {"CORNER": triangle.loops, "POINT": triangle.vertices, "FACE": (triangle.polygon_index,)*3}
        if not attr or attr.domain not in indices:
            yield " graph_attr " + f(*([0]*12))
        else:
            yield " graph_attr " + f(*(x for i in indices[attr.domain] for x in attribute_value(attr, i)))


def pencil_geometry(ob, mw, scene, mats, tris):
    """Tessellate evaluated polygon fills and camera-facing ink ribbons."""
    from mathutils.geometry import tessellate_polygon
    from types import SimpleNamespace

    camera = scene.camera
    if camera.data.type not in {"ORTHO", "PERSP"}:
        raise ValueError("Grease Pencil needs a perspective or orthographic camera")
    view = camera.matrix_world.to_3x3().col[2].normalized()
    eye = camera.matrix_world.translation
    camera_frame = camera.data.view_frame(scene=scene)
    pixels = scene.render.resolution_y * scene.render.resolution_percentage / 100
    density = pixels / (max(v.y for v in camera_frame) - min(v.y for v in camera_frame))

    def coverage(point, radius):
        # Blender fades ink narrower than one pixel with smoothstep(0, 1, width).
        width = 2 * radius * density
        if camera.data.type == "PERSP":
            width *= abs(camera_frame[0].z) / max(1e-8, (eye - point).dot(view))
        t = min(1, max(0, width))
        return t*t*(3 - 2*t)

    rank = 0
    materials = {}

    def surface(rgb, alpha, lit):
        key = (*rgb, alpha, lit)
        if key not in materials:
            name = "ink%d" % len(mats)
            materials[key] = name
            if alpha >= 1:
                color = f(*rgb)
                mats[name] = (color if lit else "0 0 0 emission " + color + " nomis novolume") + " noshadow"
            else:
                closure = "closure_diffuse ink" if lit else "closure_emission ink one"
                mats[name] = ("0 0 0 noshadow\n"
                              f"node {name} ink color {f(*rgb)}\n"
                              f"node {name} clear color 1 1 1\n"
                              f"node {name} one value 1\n"
                              f"node {name} opacity value {f(alpha)}\n"
                              f"node {name} paint {closure}\n"
                              f"node {name} veil closure_transparent clear\n"
                              f"node {name} surface closure_mix opacity veil paint\n"
                              f"bind {name} surface surface")
        return materials[key]

    def triangle(mat, a, b, c):
        if (b-a).cross(c-a).length_squared > 1e-24:
            tris.append("tri " + mat + " " + f(*a, *b, *c))

    def paint(material, vertex):
        return tuple(a + (b-a)*vertex[3] for a, b in zip(material[:3], vertex[:3]))

    def gradient(style, stroke, samples, drawing, index, opacity, lit):
        from mathutils.geometry import normal
        from mathutils import Matrix
        def field(key, default):
            attr = drawing.attributes.get(key)
            if not attr:
                return default
            value = attr.data[index]
            return value.value if key == "uv_rotation" else value.vector

        # Blender stores each fill's transform relative to the first edge
        # and the plane normal, independently of the object's world matrix.
        controls = [p.position for p in stroke.points]
        origin = controls[0]
        x = (controls[1] - origin).normalized()
        y = normal(controls).cross(x).normalized()
        scale = field("uv_scale", (1., 1.))
        offset = Vector(field("uv_translation", (0., 0.)))
        rotation = Matrix.Rotation(field("uv_rotation", 0.), 2)
        material_rotation = Matrix.Rotation(-style.texture_angle, 2)
        if not all(scale) or not all(style.texture_scale) or not x.length or not y.length:
            raise ValueError("degenerate Grease Pencil gradient frame")
        coords = []
        for sample in samples:
            d = sample.position - origin
            local = Vector((d.dot(x) / scale[0], d.dot(y) / scale[1]))
            uv = material_rotation @ (rotation @ local + offset + style.texture_offset)
            coords.append((.5 + uv.x / style.texture_scale.x, .5 + uv.y / style.texture_scale.y, 0., 1.))

        ramp = style.gradient
        if (ramp.color_mode != "RGB" or ramp.interpolation not in {"LINEAR", "EASE", "CONSTANT"}
                or any(stop.color[3] != 1 for stop in ramp.elements) or opacity != 1 or stroke.fill_color[3]):
            raise ValueError("unsupported Grease Pencil gradient stops or opacity")
        graph = ShaderGraph({}, ob, mw)
        uv = graph.emit("attribute", "0")
        if style.gradient_type == "RADIAL":
            delta = graph.emit("sub", graph.emit("mul", uv, graph.constant(2)), graph.constant((1, 1, 0)))
            t = graph.emit("sqrt", graph.sum_components(graph.emit("mul", delta, delta)))
        else:
            t = graph.emit("x", uv)
        node = SimpleNamespace(color_ramp=ramp, inputs={"Fac": None})
        color = graph.color_ramp(node, SimpleNamespace(identifier="Color"), lambda _: t)
        graph.bindings["base_color" if lit else "emission_color"] = color
        name = "ink%d" % len(mats)
        base = "1 1 1" if lit else "0 0 0 emission 1 1 1 nomis novolume"
        mats[name] = base + " noshadow\n" + "\n".join(graph.records(name))
        return name, coords

    def vertices(stroke, resolution):
        controls = list(stroke.points)
        if stroke.curve_type == 1 or len(controls) < 2:
            return controls
        if stroke.curve_type not in {0, 2}:
            raise ValueError("unsupported Grease Pencil spline")
        # Sample Catmull-Rom and Bezier spans before building the ribbon.
        span = len(controls) if stroke.cyclic else len(controls) - 1
        def point(i):
            return controls[i % len(controls) if stroke.cyclic else min(max(i, 0), span)]
        result = []
        for i in range(span):
            a, b = point(i), point(i+1)
            p, q = a.position, b.position
            if stroke.curve_type == 2:
                h, k = Vector(a.handle_right.position), Vector(b.handle_left.position)
            else:
                h = p + (q - point(i-1).position) / 6
                k = q - (point(i+2).position - p) / 6
            for j in range(resolution):
                t = j / resolution
                u = 1 - t
                result.append(SimpleNamespace(
                    position=p*u**3 + h*(3*u*u*t) + k*(3*u*t*t) + q*t**3,
                    radius=u*a.radius + t*b.radius, opacity=u*a.opacity + t*b.opacity,
                    vertex_color=tuple(u*x+t*y for x, y in zip(a.vertex_color, b.vertex_color))))
        if not stroke.cyclic:
            result.append(controls[-1])
        return result

    for layer in ob.data.layers:
        frame = layer.current_frame()
        if layer.hide or not frame or not layer.opacity:
            continue
        if layer.blend_mode != "REGULAR" or layer.use_masks and layer.mask_layers:
            raise ValueError("Grease Pencil masks or nonlinear blending")
        transform = mw @ layer.matrix_local
        scale = sum(abs(x) for x in transform.to_scale()) / 3
        fills = set()
        resolutions = frame.drawing.attributes.get("resolution")
        for index, stroke in enumerate(frame.drawing.strokes):
            if not stroke.points:
                continue
            slot = ob.material_slots[stroke.material_index] if stroke.material_index < len(ob.material_slots) else None
            style = slot.material.grease_pencil if slot and slot.material else None
            if not style:
                # Blender material_default_gpencil_init adds .6 to the black ink default.
                style = SimpleNamespace(hide=False, is_fill_visible=False, is_stroke_visible=True, stroke_style="SOLID",
                                        mode="LINE", color=(.6, .6, .6, 1.))
            if style.hide:
                continue
            if getattr(style, "use_stroke_holdout", False) or getattr(style, "use_fill_holdout", False):
                raise ValueError("Grease Pencil holdout")
            rank += 1
            resolution = resolutions.data[index].value if resolutions else 12
            if not 1 <= resolution <= 1024 or len(stroke.points) * resolution > 1000000:
                raise ValueError("Grease Pencil resolution exceeds supported range")
            samples = vertices(stroke, resolution)
            points = [transform @ v.position for v in samples]
            if ob.data.stroke_depth_order == "2D":
                # Maintain painter order for coplanar strokes without
                # changing their projected coordinates.
                points = [p + ((eye-p) if camera.data.type == "PERSP" else view) * (2e-6*rank) for p in points]
            # Since Blender 5.3, the material visibility flags are separate
            # from the drawing's fill IDs. A zero fill ID is outline-only.
            if stroke.fill_id and style.is_fill_visible and len(points) >= 3:
                if stroke.fill_id in fills:
                    raise ValueError("multi-contour Grease Pencil fill")
                fills.add(stroke.fill_id)
                alpha = layer.opacity * stroke.fill_opacity
                coords = None
                if style.fill_style == "GRADIENT":
                    mat, coords = gradient(style, stroke, samples, frame.drawing, index, alpha, layer.use_lights)
                elif style.fill_style == "SOLID":
                    rgba = style.fill_color
                    alpha *= rgba[3]
                    if alpha > 0:
                        mat = surface(paint(rgba, stroke.fill_color), alpha, layer.use_lights)
                else:
                    raise ValueError("textured Grease Pencil fill")
                if alpha > 0:
                    for a, b, c in tessellate_polygon([points]):
                        before = len(tris)
                        triangle(mat, points[a], points[b], points[c])
                        if coords and len(tris) > before:
                            tris[-1] += " graph_attr " + f(*coords[a], *coords[b], *coords[c])
            hidden = frame.drawing.attributes.get("hide_stroke")
            if hidden and hidden.data[index].value:
                continue
            if style.is_stroke_visible:
                if style.stroke_style != "SOLID" or style.mode not in {"LINE", "DOTS", "BOX"}:
                    raise ValueError("unsupported Grease Pencil stroke style")
                if style.mode != "LINE" or len(points) == 1:
                    right = camera.matrix_world.to_3x3().col[0].normalized()
                    up = view.cross(right)
                    count = 4 if style.mode == "BOX" else 12
                    for center, v in zip(points, samples):
                        alpha = style.color[3] * layer.opacity * v.opacity
                        if style.mode != "BOX":
                            alpha *= coverage(center, scale * v.radius)
                        if alpha <= 0:
                            continue
                        mat = surface(paint(style.color, v.vertex_color), alpha, layer.use_lights)
                        radius = scale * v.radius * (math.sqrt(2) if count == 4 else 1)
                        ring = []
                        for j in range(count):
                            angle = math.tau*j/count + (math.pi/4 if count == 4 else 0)
                            ring.append(center + (right*math.cos(angle) + up*math.sin(angle))*radius)
                        for j in range(count):
                            triangle(mat, center, ring[j-1], ring[j])
                    continue
                for i in range(0 if stroke.cyclic else 1, len(points)):
                    a,b = points[i-1], points[i]
                    va, vb = samples[i-1], samples[i]
                    axis = (b-a).cross(view).normalized()
                    ra,rb = axis*(scale*va.radius), axis*(scale*vb.radius)
                    alpha = style.color[3] * layer.opacity * .5 * (
                        va.opacity * coverage(a, scale * va.radius) +
                        vb.opacity * coverage(b, scale * vb.radius))
                    if alpha > 0:
                        mat = surface(paint(style.color, va.vertex_color), alpha, layer.use_lights)
                        triangle(mat, a-ra, a+ra, b+rb)
                        triangle(mat, a-ra, b+rb, b-rb)


def collect(dg, poses=None, frozen=None, motion_keys=None):
    """Collect materials, shader and triangle records, and the trailing records (point, spot, ellipse and area lights, and media)
    from an evaluated depsgraph."""
    mats, tris, lights = {}, [], []
    placements = {}
    assets = {}
    # Alternate light records with finite radii and visibility for glass rays.
    objects = 0
    query_attributes = raycast_attributes()[:8]
    material_ids, images, mappings, normals, bumps, packed, coats = {}, {}, {}, {}, {}, {}, {}
    graphs = {}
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
    groups = receiver_groups(dg)
    shadows = receiver_groups(dg, True)
    curve_like = {"CURVE", "SURF", "META", "FONT"}
    curve_names = {i.object.name for i in dg.object_instances if i.object.type in curve_like}
    for inst in traced_instances(dg, tris, lights):
        ob = inst.object
        if ob.original in _grid_probes or ob.original in _diced.values():
            continue
        layer = dg.view_layer_eval
        particles = layer.use_strand and inst.show_particles and ob.type == "MESH" and bool(ob.particle_systems)
        if (not inst.show_self and not particles) or (ob.hide_render and not trust_depsgraph):
            continue
        if ob.type == "MESH" and inst.is_instance and ob.name in curve_names:
            continue
        mw = inst.matrix_world
        sample = motion_keys.interval(inst) if motion_keys is not None else None
        if sample:
            a, b, t = sample
            mw = motion_transform(a[0], b[0], t)
        if frozen is not None and not getattr(ob.cycles, "use_motion_blur", True):
            mw = frozen.setdefault(("transform", instance_key(inst)), mw.copy())
        if ob.type == "LIGHT":
            falloff = area_falloff(ob.data) if ob.data.type == "AREA" else None
            emission = None
            if not falloff and getattr(ob.data, "use_nodes", False) and ob.data.node_tree:
                try:
                    emission = lamp_emission(ob.data.node_tree, False, inst)
                except ValueError as uniform_error:
                    graph = RadianceGraph(images, inst)
                    try:
                        graph.bind(ob.data.node_tree.get_output_node("CYCLES").inputs["Surface"], "surface")
                    except ValueError as error:
                        warn("light %s: %s (%s), using lamp power without nodes" % (ob.name, uniform_error, error))
                    else:
                        name = "lamp_program_%d" % len(graphs)
                        mats[name] = "0 0 0"
                        graphs[name] = graph
                        emission = name
            lamp_color = lamp_rgb(ob, falloff, emission)
            def add_light(record):
                lights.append(record)
                if isinstance(emission, str):
                    lights.append("shade %s %s" % ("sun" if ob.data.type == "SUN" else "lamp", emission))
            links = getattr(ob.original, "light_linking", None)
            group = groups.get(links.receiver_collection) if links else None
            linked = " link %d" % group[0] if group else ""
            blocker = shadows.get(links.blocker_collection) if links else None
            if blocker:
                linked += " blocker %d" % blocker[0]
            if ob.data.type != "SUN":
                if not ob.data.cycles.use_multiple_importance_sampling:
                    linked += " nomis"
                # Cast Shadow off sends no shadow ray; Max Bounces limits light sampling (B15).
                if not getattr(ob.data, "use_shadow", True):
                    linked += " noshadow"
                bounces = getattr(ob.data.cycles, "max_bounces", 1024)
                if 0 <= bounces < 1024:
                    linked += " max_bounces %d" % bounces
            CLAMP_FACTS["lights"].append(light_clamp_issue(ob))
            # Cycles leaves a light out of volume scattering when its object is hidden from volume scatter rays.
            novolume = "" if getattr(ob, "visible_volume_scatter", True) else " novolume"
            # Glass paths ignore a light for the reflection or transmission event before it when hidden there.
            visibility = ("" if getattr(ob, "visible_diffuse", True) else " nodiffuse") + \
                ("" if getattr(ob, "visible_glossy", True) else " noglossy") + \
                ("" if getattr(ob, "visible_transmission", True) else " notransmission")
            if ob.data.type == "SUN":
                light = ob.data
                axis = mw.to_3x3().col[2]
                if not axis.length or not math.isfinite(axis.length):
                    warn("degenerate Sun %s ignored" % ob.name)
                    continue
                if sum(r.startswith("sun ") for r in lights) >= SUN_MAX:
                    warn("Sun %s ignored: br accepts at most %d Suns" % (ob.name, SUN_MAX))
                    continue
                if not light.use_shadow:
                    linked += " noshadow"
                for issue in sun_issues(ob):
                    warn("Sun %s: %s" % (ob.name, issue))
                # The float32 maximum of pi is just over pi.
                angle = min(light.angle, math.pi)
                energy = light.energy * 2 ** getattr(light, "exposure", 0)
                # Cycles: Normalize makes Strength the irradiance; without it Strength is the disk radiance,
                # so the irradiance is Strength x pi sin^2(angle/2). A zero angle stays a delta of irradiance Strength.
                if not getattr(light, "normalize", True) and angle > 0:
                    energy *= math.pi * math.sin(angle / 2) ** 2
                record = "sun " + f(*axis.normalized(), angle, *(c * energy for c in lamp_color))
                if not getattr(ob, "visible_camera", True):
                    record += " nocamera"
                add_light(record + visibility + novolume + linked)
            elif ob.data.type == "POINT":
                c = lamp_color
                radius = ob.data.shadow_soft_size
                if not math.isfinite(radius) or radius < 0:
                    warn("point light %s has an invalid radius, exported with zero radius" % ob.name)
                    radius = 0.0
                elif radius > RADIUS_MAX:
                    warn("point light %s radius clamped to %g" % (ob.name, RADIUS_MAX))
                    radius = RADIUS_MAX
                e = ob.data.energy * 2 ** getattr(ob.data, "exposure", 0) * POINT_W_TO_SR
                if not getattr(ob.data, "normalize", True):
                    e *= 4 * math.pi * radius * radius if radius > 0 else 4.0
                disk = " radius " + f(radius) if radius > 0 else ""
                # Without Soft Falloff the light is a sphere. With it, a disk faces each receiver.
                if radius > 0 and not getattr(ob.data, "use_soft_falloff", True):
                    disk += " sphere"
                if radius > 0 and getattr(ob, "visible_camera", False):
                    # Cycles evaluates analytic lamp emission as a light sample
                    # even on direct camera hits. Mesh emission uses actual ray state.
                    disk += " camera_power " + f(*(v * e for v in c))
                add_light("point " + f(*mw.translation, *(v * e for v in c)) + disk + visibility + novolume + linked)
            elif ob.data.type == "SPOT":
                # Cycles masks a point light by a smoothstep cone in the light's unscaled local frame,
                # so pass the scaled object axes. Spot Size and Blend do not change the intensity.
                light = ob.data
                axes = mw.to_3x3()
                if not spot_axes_valid((axes.col[0], axes.col[1], -axes.col[2])):
                    warn("degenerate spot light %s ignored" % ob.name)
                    continue
                # A nonzero Radius softens shadows and changes Cycles' irradiance near the light.
                radius = light.shadow_soft_size
                if not 0 <= radius <= RADIUS_MAX:
                    warn("spot light %s has an invalid radius, ignored" % ob.name)
                    continue
                e = light.energy * 2 ** getattr(light, "exposure", 0) * POINT_W_TO_SR
                if not getattr(light, "normalize", True):
                    e *= 4 * math.pi * radius * radius if radius > 0 else 4.0
                # The float32 maximum of pi converts to just over 180 degrees.
                record = "spot " + f(*mw.translation, *axes.col[0], *axes.col[1], *-axes.col[2],
                                     min(math.degrees(light.spot_size), 180), light.spot_blend,
                                     *(c * e for c in lamp_color))
                if radius:
                    record += " radius " + f(radius)
                    if not getattr(light, "use_soft_falloff", True):
                        record += " sphere"
                    # Cycles shows a spot of nonzero radius to camera rays, masked by its cone (B15).
                    if getattr(ob, "visible_camera", False):
                        record += " camera"
                add_light(record + visibility + novolume + linked)
            elif ob.data.type == "AREA" and getattr(ob.data.cycles, "is_portal", False):
                # scene/light.cpp: a portal emits nothing. It only guides world sampling, which br's
                # unbiased world estimate does not need.
                continue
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
                if 0 < light.spread < 2e-6:
                    warn("area light %s approximated with 180 degree spread" % ob.name)
                record = "ellipse " if ellipse else "area "
                record += f(*mw.translation, *u, *v, *(c * power for c in lamp_color))
                if falloff and falloff[1] > 0:
                    record += " falloff " + f(falloff[1])
                if light.spread == 0 or 2e-6 <= light.spread < math.pi - 1e-6:
                    record += " spread " + f(light.spread)
                if getattr(ob, "visible_camera", False):
                    record += " camera"
                add_light(record + visibility + novolume + linked)
            else:
                warn("light %s (%s) ignored" % (ob.name, ob.data.type))
            continue
        motion = None
        if poses and getattr(ob.cycles, "use_motion_blur", True):
            key = instance_key(inst)
            pair = tuple(sample.get(key) for sample in poses)
            if all(m is not None for m in pair) and pair[0] != pair[1]:
                if pair[0].to_3x3().determinant() * pair[1].to_3x3().determinant() > 0:
                    motion = pair
                else:
                    warn("object %s: singular motion, using current transform" % ob.name)
        if particles:
            start = len(tris)
            particle_hair(inst, dg, mw, mats, tris, images, graphs)
            write_instance(tris, start, assets, mw, motion)
            if not inst.show_self:
                continue
        if ob.type == "CURVES" and not layer.use_strand:
            continue
        if ob.type in {"MESH", "CURVE", "SURF", "META", "FONT", "POINTCLOUD"} and not layer.use_solid:
            continue
        if ob.type == "VOLUME":
            if not layer.use_volumes:
                continue
            try:
                if not cycles_volume(ob.active_material):
                    raise ValueError("no linked volume material")
                mat = ob.active_material
                boundary = field_records(ob, mw, mat, images, object_random(inst), lights, dg=dg)
                if boundary and not volume_only(mat):
                    graph = ShaderGraph(images, ob, mw, mat)
                    graph.random = object_random(inst)
                    name = hair_material(ob, mat, mats, images, graph, "volume_surface")
                    graphs[name] = graph
                    CLAMP_FACTS["surfaces"][name] = "volume surface " + ob.name
                    pad = {"LINEAR": 1, "CUBIC": 2}.get(mat.cycles.volume_interpolation, 0)
                    march = getattr(dg.scene_eval.cycles, "volume_biased", False)
                    start = len(tris)
                    transform = next(iter(boundary.values())).transform
                    origin = Vector(transform.indexToWorld((0,0,0)))
                    basis = Matrix([Vector(transform.indexToWorld(tuple(axis)))-origin for axis in Matrix.Identity(3)])
                    for face in volume_export.boundary_faces(boundary, pad, march):
                        if basis.determinant() < 0:
                            face.reverse()
                        for i in (1,2):
                            tris.append("tri %s " % name + f(*(x for j in (0,i,i+1) for x in face[j])))
                    objects = linked_instance(tris, start, assets, mw, motion, objects,
                                              link_options(ob, groups, shadows, inst))
            except ValueError as e:
                warn("object %s: volume is not exported (%s)" % (ob.name, e))
            continue
        if ob.type == "CURVES":
            start = len(tris)
            hair_geometry(inst, dg.scene_eval, mw, mats, tris, images, graphs,
                          sampled_points(inst, frozen, sample), query_attributes)
            options = link_options(ob, groups, shadows, inst)
            if not getattr(ob, "visible_raycast", True):
                options += " noraycast"
            objects = linked_instance(tris, start, assets, mw, motion, objects, options)
            continue
        if ob.type in {"GREASEPENCIL", "GPENCIL"}:
            if PENCIL_GEOMETRY and ob.type == "GREASEPENCIL":
                if not layer.use_grease_pencil or not ob.visible_camera:
                    continue
                start = len(tris)
                try:
                    pencil_geometry(ob, mw, dg.scene_eval, mats, tris)
                except ValueError as exc:
                    warn("object %s: %s" % (ob.name, exc))
                if len(tris) > start:
                    tris.insert(start, "object %d nodiffuse noglossy notransmission novolume" % objects)
                    objects += 1
                    tris.append("object -1")
                continue
            message = "object %s: Grease Pencil skipped, its strokes are not exported" % ob.name
            if message not in EXPORT_WARNINGS:
                warn(message)
            continue
        if ob.type == "POINTCLOUD":
            objects = point_geometry(inst, mw, mats, tris, images, graphs, assets, motion, objects,
                                     link_options(ob, groups, shadows, inst), sampled_points(inst, frozen, sample, motion_keys), lights)
            continue
        if ob.type == "LIGHT_PROBE":
            message = "object %s: light probe skipped (EEVEE data that Cycles does not render)" % ob.name
            if message not in EXPORT_WARNINGS:
                warn(message)
            continue
        if ob.type not in {"MESH", "CURVE", "SURF", "META", "FONT"}:
            continue
        if outside_render(dg.scene_eval, ob, mw):
            continue
        owner = mesh_owner(ob, dg)
        me = owner.to_mesh()
        if me is None:
            continue
        # Geometry Nodes can leave an empty companion mesh next to the
        # point cloud. Its unused materials have no mesh attributes to read.
        if not me.polygons:
            owner.to_mesh_clear()
            continue
        velocity_key = ("velocity_mesh", instance_key(inst))
        if frozen is not None and motion_keys is None and ob.type == "MESH":
            velocity = me.attributes.get("velocity")
            if velocity and velocity.domain == "POINT" and velocity.data_type == "FLOAT_VECTOR":
                # Velocity describes the frame mesh, even if remeshing changes
                # topology at every subframe. Keep an owned mesh, never an
                # evaluated pointer across dependency graph updates.
                import numpy as np
                coords = np.empty(3 * len(me.vertices), dtype=np.float32)
                speeds = np.empty_like(coords)
                me.vertices.foreach_get("co", coords)
                velocity.data.foreach_get("vector", speeds)
                frozen[velocity_key] = me.copy(), coords, speeds
        if frozen is not None and velocity_key in frozen:
            if motion_keys is not None:
                me, coords, speeds = frozen[velocity_key]
                if ob.cycles.use_motion_blur and ob.cycles.use_deform_motion:
                    render = dg.scene_eval.render
                    seconds = (motion_keys.t - .5) * (motion_keys.end - motion_keys.start) * render.fps_base / render.fps
                    me.vertices.foreach_set("co", coords + speeds * seconds)
                    me.update()
        elif frozen is not None and (not getattr(ob.cycles, "use_motion_blur", True)
                                     or not getattr(ob.cycles, "use_deform_motion", True)):
            # Never retain evaluated RNA references across frame_set. Deformation
            # disabled still allows animated instances to move rigidly.
            mesh_key = ("positions", instance_key(inst))
            if mesh_key not in frozen:
                frozen[mesh_key] = [v.co.copy() for v in me.vertices]
            elif len(me.vertices) == len(frozen[mesh_key]):
                for vertex, position in zip(me.vertices, frozen[mesh_key]):
                    vertex.co = position
                me.update()
            else:
                warn("object %s: changing vertex count prevents freezing deformation" % ob.name)
        elif sample and a[1] is not None and b[1] is not None:
            # Interpolate only corresponding vertices. A remesh receives its
            # own evaluated sample instead of blending unrelated indices.
            import numpy as np
            if (len(a[1]) == len(b[1]) == 3 * len(me.vertices)
                    and np.array_equal(a[2], b[2]) and np.array_equal(a[2], loop_indices(me))):
                # A weighted sum can perturb even an unchanged float32 value.
                # Avoid invalidating authored normals on an unchanged mesh.
                coords = np.where(a[1] == b[1], a[1], a[1] * (1 - t) + b[1] * t)
                current = np.empty_like(coords)
                me.vertices.foreach_get("co", current)
                if not np.array_equal(current, coords):
                    me.vertices.foreach_set("co", coords)
                    me.update()
        if ob.type == "MESH" and ob.original in _displacement_fields:
            coarsen_patches(dg.scene_eval, ob, me, mw)
        undisplaced_normals = apply_displacement(ob, me, mw, frozen, inst)
        me.calc_loop_triangles()
        names = []
        layers, normal_layers, frames, mr_layers, coat_layers = {}, {}, {}, {}, {}
        # Record name -> None for a portal or (texture, mode, uv layer) for image emission on this mesh, and record
        # name -> fallback record name for faces that cannot use the special record.
        graph_layers, invalid_graph, local_names = {}, set(), {}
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
            else:
                n = "default"
            if n in graphs and graphs[n].per_instance:
                n = local_names.setdefault(n, "%s_instance%d" % (n, len(graphs)))
            if n not in CLAMP_FACTS["surfaces"]:
                CLAMP_FACTS["surfaces"][n] = surface_clamp_issue(mt)
            if n not in mats:
                local_names[n] = n
                graphs[n] = ShaderGraph(images, ob, mw, mt, motion_keys.camera() if motion_keys else None)
                graphs[n].random = object_random(inst)
                graphs[n].render_mesh = me
                graphs[n].undisplaced_normals = undisplaced_normals
                try:
                    displacement_bump(graphs[n], mt)
                except ValueError as exc:
                    warn("material %s: displacement bump omitted (%s)" % (mt.name, exc))
                    graphs[n] = ShaderGraph(images, ob, mw, mt, motion_keys.camera() if motion_keys else None)
                    graphs[n].random = object_random(inst)
                    graphs[n].render_mesh = me
                if inst.is_instance:
                    graphs[n].instancer = inst.parent
                    graphs[n].instance_path = tuple(inst.persistent_id)
                    graphs[n].instance_uv = tuple(inst.uv)
                    graphs[n].instance_generated = tuple(.5*v-.5 for v in inst.orco)
                    if inst.particle_system:
                        graphs[n].particle_settings = inst.particle_system.settings
                        graphs[n].particle_index = inst.persistent_id[0]
                graphs[n].query_object = objects
                graphs[n].query_attributes = query_attributes
                graphs[n].depsgraph = dg
                color, mappings[n], normals[n], bumps[n], principled, emission = material_params(
                    mt, images, graph=graphs[n])
                graph = graphs[n]
                if graph.displaced_normal and "surface" not in graph.bindings:
                    if normals[n] or bumps[n] or "normal" in graph.bindings:
                        warn("material %s: explicit normal overrides displacement bump" % mt.name)
                    else:
                        graph.bindings["normal"] = graph.displaced_normal
                # Each entry is the rest of the mat record: color, then any principled and emission suffixes.
                mats[n] = f(*color)
                if principled:
                    suffix, coats[n] = principled[3]
                    mats[n] += " principled " + f(*principled[0]) + (" multiscatter" if principled[2] else "") + suffix
                    packed[n] = principled[1]
                mats[n] += emission
                if emission and mt and mt.cycles.emission_sampling == "NONE":
                    mats[n] += " nomis"
            if not getattr(ob, "visible_volume_scatter", True) and " emission " in mats[n]:
                n = visibility_record(n, mats, (mappings, normals, bumps, packed, coats, graphs), "novolume")
            if not getattr(ob, "visible_shadow", True):
                n = visibility_record(n, mats, (mappings, normals, bumps, packed, coats, graphs), "noshadow")
            if n in graphs and graphs[n].uv_layer is not None:
                layer = graphs[n].uv_layer
                uv = me.uv_layers.get(layer) if layer else active
                if uv:
                    graph_layers[n] = uv.name
                else:
                    warn("mesh %s: missing graph UV layer for %s, using (0, 0)" % (me.name, n))
            if mappings.get(n) and not isinstance(mappings[n], NoiseRamp):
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
            if coats.get(n) and n not in coat_layers:
                coat_layers[n] = []
                for marker, (channel, texture, mode, layer) in coats[n].items():
                    uv = me.uv_layers.get(layer) if layer else active
                    if not uv:
                        warn("mesh %s: missing %s UV layer for %s, using (0, 0)" % (me.name, marker, n))
                    coat_layers[n].append((marker, channel, texture, mode, uv.name if uv else None))
            if normals.get(n):
                normal_layers[n] = normal_layer(me, n, active, normals[n])
            names.append(n)
        if not names:
            mats.setdefault("default", f(0.8, 0.8, 0.8))
            names = ["default"]
            if not getattr(ob, "visible_shadow", True):
                names = [visibility_record("default", mats, (), "noshadow")]
        co = [mw @ v.co for v in me.vertices]
        if hasattr(me, "calc_normals_split"):
            me.calc_normals_split()
        normal_layers = {k: v for k, v in normal_layers.items() if v}
        corners = getattr(me, "corner_normals", None)
        # calc_tangents replaces loop data, so copy each requested MikkTSpace frame.
        bases = {m[4] for m in normal_layers.values() if m[0] == "tangent"}
        bases.update(a[0] for n in names if n in graphs for a in graphs[n].attributes if isinstance(a, tuple))
        for basis in bases:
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
        invalid_coat = set()
        omitted = Counter()
        boundaries = {n: "glass" for n in names if n in graphs and any(
            op.endswith("_medium") for op, *_ in graphs[n].nodes)}
        # A flat volume-only mesh has oriented crossings but no extent to
        # integrate as a closed box. Keep it distinct from an incomplete hull.
        used = {min(t.material_index, len(names)-1) for t in me.loop_triangles}
        sheet_slot = next(iter(used)) if len(used) == 1 else None
        null_sheet = sheet_slot is not None and names[sheet_slot] is None and planar_volume_sheet(me)
        if null_sheet:
            mt = ob.material_slots[sheet_slot].material
            n = "volume_sheet%d" % len(mats)
            graph = ShaderGraph(images, ob, mw, mt)
            graph.bindings["surface"] = graph.emit("closure_transparent", graph.constant((1., 1., 1.)))
            graphs[n], mats[n], names[sheet_slot] = graph, "0 0 0", n
            boundaries[n] = "glass"
        glass = set(boundaries)
        volume_start = len(lights)
        reasons = medium_records(ob, me, mw, names, co, lights, images, object_random(inst), glass,
                                 placements if inst.is_instance else None)
        alias = None
        sheet_names = {}
        if boundaries:
            faces = [t for t in me.loop_triangles if names[min(t.material_index, len(names)-1)] in glass]
            sheets = glass_mesh(ob, me, mw, faces)
            if sheets is not None:
                # A disconnected sheet must not disable lens containment
                # for a watertight component sharing the same material.
                original = names.copy()
                for opened in (False, True):
                    group = [t for t in faces if (t.index in sheets) == opened]
                    if not group:
                        continue
                    labels = original.copy() if opened else names
                    alias = interior_medium(ob, me, mw, labels, lights, boundaries, mats, tris, images,
                                            object_random(inst), group, opened)
                    if alias:
                        src, dst = alias
                        for table in (graphs, graph_layers, mappings, layers, bumps, normal_layers, mr_layers, coat_layers):
                            if src in table:
                                table[dst] = table[src]
                    if opened:
                        sheet_names = {t.index: labels[min(t.material_index, len(labels)-1)] for t in group}
        if null_sheet and len(lights) == volume_start:
            # Empty or unsupported volume. Do not leave a transparent BSDF
            # consuming a path bounce when there is no boundary to cross.
            sheet_names.clear()
            del graphs[names[sheet_slot]], mats[names[sheet_slot]]
            names[sheet_slot] = None
        # Screen local rays see only this object (Cycles only_local), so tag its triangles.
        tagged = any(layers[n][4] for n in names if n in layers) or any(
            op == "closure_subsurface" and any(mode in args for mode in ("walk", "skin", "legacy"))
            for n in names if n in graphs for op, *args in graphs[n].nodes)
        options = link_options(ob, groups, shadows, inst)
        if not getattr(ob, "visible_raycast", True):
            options += " noraycast"
        tagged = tagged or bool(options) or any(
            op in {"raycast", "bevel", "occlusion"} for n in names if n in graphs for op, *_ in graphs[n].nodes)
        if tagged:
            tris.append("object %d" % objects + options)
            objects += 1
        # Keep world-space legacy normal and bump frames on their original
        # path. For local assets normals are transformed once at instantiation.
        local = (motion or inst.is_instance or (ob.type == "MESH" and ob.original.data.users > 1))
        can_instance = (not sheet_names and normal_matrix is not None and None not in names and not normal_layers
                        and not any(bumps.get(n) for n in names)
                        and not (motion and (boundaries or any(" medium" in mats[n] for n in names))))
        if motion and not can_instance and frozen is None:
            warn("object %s: using static geometry for unsupported motion bindings" % ob.name)
        use_asset = bool(local and can_instance)
        graph_normal_matrix = normal_matrix
        start = len(tris)
        if use_asset:
            co = [v.co for v in me.vertices]
            normal_matrix = Matrix.Identity(3)
        for t in me.loop_triangles:
            slot = min(t.material_index, len(names) - 1)
            n = sheet_names.get(t.index, names[slot])
            if t.index in sheet_names and mw.to_3x3().determinant() < 0:
                # Reverse both position and corner streams for mirrored instances.
                from types import SimpleNamespace
                t = SimpleNamespace(vertices=t.vertices[::-1], loops=t.loops[::-1], index=t.index,
                                    polygon_index=t.polygon_index, normal=t.normal, use_smooth=t.use_smooth)
            if n is None:
                omitted[ob.material_slots[slot].material.name] += 1
                CLAMP_FACTS["omitted"] = True
                continue
            line = "tri %s %s" % (n, f(*[c for i in t.vertices for c in co[i]]))
            if n in graphs and graphs[n].attributes:
                line += "".join(graphs[n].attribute_records(me, t, frames, corners, graph_normal_matrix))
            if query_attributes:
                if n in graphs and len(graphs[n].attributes) + len(query_attributes) > 8:
                    raise ValueError("Raycast and local attributes exceed eight corner fields")
                line += "".join(raycast_records(me, t, query_attributes))
            if n in graph_layers:
                data = me.uv_layers[graph_layers[n]].data
                uv = [c for i in t.loops for c in data[i].uv]
                if all(abs(c) <= COORD_MAX for c in uv):
                    line += " graph_uv " + f(*uv)
                elif n not in invalid_graph:
                    warn("mesh %s: invalid graph UVs for %s, using (0, 0) on affected faces" % (me.name, n))
                    invalid_graph.add(n)
            if t.use_smooth and normal_matrix is not None:
                # Loop indices preserve sharp edges and custom normals at shared vertices.
                local = [corners[i].vector if corners else me.loops[i].normal for i in t.loops]
                ns = [(normal_matrix @ v).normalized() for v in local]
                if all(v.length_squared > 0 for v in ns):
                    line += " n " + f(*(c for v in ns for c in v))
            if isinstance(mappings.get(n), NoiseRamp):
                scale, detail, rough, stops = mappings[n]
                pos = [scale*c for i in t.vertices for c in me.vertices[i].co]
                if all(abs(c) <= COORD_MAX for c in pos):
                    line += " noise_ramp " + f(detail, rough, *stops, *pos)
                elif n not in invalid_noise:
                    warn("mesh %s: invalid noise position for %s, using default value" % (me.name, n))
                    invalid_noise.add(n)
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
            for marker, channel, texture, mode, layer in coat_layers.get(n, ()):
                # Missing UV attributes read as zero, independent of the socket's stored constant.
                uv = [c for i in t.loops for c in me.uv_layers[layer].data[i].uv] if layer else [0.] * 6
                if not all(abs(c) <= COORD_MAX for c in uv):
                    if (n, marker) not in invalid_coat:
                        warn("mesh %s: invalid %s UVs for %s, using (0, 0) on affected faces" % (me.name, marker, n))
                        invalid_coat.add((n, marker))
                    uv = [0.] * 6
                line += " %s %s %s %s " % (marker, channel, texture, mode) + f(*uv)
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
        if use_asset:
            if alias:
                # Share the original shell, selecting a different interior at
                # placement. The world-space medium bounds stay per object.
                src, dst = alias
                tris[start:] = [line.replace("tri " + dst + " ", "tri " + src + " ", 1)
                                for line in tris[start:]]
            write_instance(tris, start, assets, mw, motion)
            if alias:
                tris[-1] += " boundary " + dst
        for name, count in omitted.items():
            if name not in reasons:
                reasons[name] = "missing boundary material"
            if reasons[name]:
                warn("object %s: material %s is volume-only (Volume linked, Surface unlinked), omitting %d triangles; "
                     "its volume is not exported (%s), so these faces render transparent"
                     % (ob.name, name, count, reasons[name]))
            elif any(line.startswith("medium ") for line in lights[volume_start:]):
                tris.append("# volume_boundary_triangles %d" % count)
        if tagged:
            tris.append("object -1")
        owner.to_mesh_clear()
    for index, matrices in placements.values():
        lights[index] += " placements %d " % len(matrices) + " ".join(matrices)
    world = dg.scene_eval.world
    if cycles_volume(world):
        try:
            params = medium_params(world)
            extinction = [a+b for a,b in zip(*params[:2])]
            if any(e and not k for e,k in zip(params[4],extinction)):
                raise ValueError("unbounded emission in a transparent channel")
            # Beyond this distance all nonzero extinction channels have underflowed.
            extent = max(1e15, 800/min(filter(bool, extinction), default=1.))
            if extent > COORD_MAX:
                raise ValueError("world extinction too small for the supported coordinate range")
            append_medium(lights, [-extent]*3, [extent]*3, params, False)
        except ValueError as e:
            warn("world volume is not exported (%s)" % e)
    tris[:0] = [line for name, graph in graphs.items() for line in graph.records(name)]
    return mats, tris, lights, [record[:2] for record in images.values()]


CLAMP_FACTS = {"lights": [], "surfaces": {}, "omitted": False}

# Ray visibility a light must keep so that every path sees it as Cycles' light selection does.
LIGHT_VISIBILITY = ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter",
                    "visible_shadow")


def lamp_emission(tree, camera=None, instance=None):
    output = tree.get_output_node("CYCLES") if tree else None
    if not output:
        return (1.,) * 3
    try:
        graph = EvaluatedGraph(camera=camera)
        if instance is not None:
            graph.ob, graph.world, graph.random = instance.object, instance.matrix_world, object_random(instance)
        rgb = tuple(map(float, graph.read(output.inputs["Surface"])))
        if len(rgb) != 3 or min(rgb) < 0:
            raise ValueError("invalid light emission")
        return rgb
    except ValueError as error:
        raise ValueError("unsupported light graph (%s)" % error) from error


def area_falloff(light):
    tree = light.node_tree if getattr(light, "use_nodes", False) else None
    output = tree.get_output_node("CYCLES") if tree else None
    if not output or not output.inputs["Surface"].is_linked:
        return None
    shader = active_link(output.inputs["Surface"]).from_node
    if shader.type != "EMISSION" or shader.mute or not shader.inputs["Strength"].is_linked:
        return None
    link = active_link(shader.inputs["Strength"])
    node = link.from_node
    if node.type != "LIGHT_FALLOFF" or node.mute or link.from_socket.name != "Quadratic":
        return None
    try:
        graph = EvaluatedGraph()
        strength = float(graph.read(node.inputs["Strength"])[0])
        smooth = float(graph.read(node.inputs["Smooth"])[0])
        rgb = tuple(float(v)*strength for v in graph.read(shader.inputs["Color"]))
        if len(rgb) == 3 and min(rgb) >= 0 and 0 <= smooth <= 1e30:
            return rgb, smooth
    except ValueError:
        pass
    return None


def lamp_rgb(ob, falloff, emission):
    light = ob.data
    temperature = light.temperature_color if getattr(light, "use_temperature", False) else (1.,) * 3
    factor = falloff[0] if falloff else emission if isinstance(emission, tuple) else (1.,) * 3
    return tuple(a*b*c for a, b, c in zip(light.color, temperature, factor))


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


def sun_issues(ob):
    """Sun settings the sun record cannot represent, each as a warning phrase."""
    light, issues = ob.data, []
    if getattr(light.cycles, "max_bounces", 1024) < 1024:
        issues.append("Max Bounces is not represented; every bounce samples it")
    return issues


def light_clamp_issue(ob):
    """Why the point selection model excludes this light, or None for a positive zero-radius point
    light that every ray sees, without nodes, temperature or light linking. Reads the Blender light itself, since
    the point record preserves the authored radius."""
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
    """Why the point selection model excludes this material, or None for a Lambertian surface: no material,
    no nodes, or a Diffuse BSDF of roughness 0 connected directly to Surface with Normal and Displacement unlinked
    and no Volume."""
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
    if shader.inputs["Normal"].is_linked or displacement_output(mt) is not None:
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


def visibility_record(n, mats, per_name, flag):
    """Copy an ordinary material with an object-specific visibility flag, sharing all texture bindings."""
    name = n + "_" + flag
    if name not in mats:
        mats[name] = mats[n] + " " + flag
        for table in per_name:
            if n in table:
                table[name] = table[n]
        issue = CLAMP_FACTS["surfaces"].get(n)
        if not issue and n.endswith("_legacy"):
            issue = "material record %s is a legacy fallback" % n
        CLAMP_FACTS["surfaces"][name] = issue
    return name


def planar_volume_sheet(me):
    """A consistently oriented plane, including triangulated sediment."""
    if not me.loop_triangles:
        return False
    first = me.loop_triangles[0]
    n = first.normal
    origin = me.vertices[first.vertices[0]].co
    return (all(t.normal.dot(n) > 1 - 1e-6 for t in me.loop_triangles)
            and all(abs((v.co - origin).dot(n)) <= 1e-6 * (v.co - origin).length for v in me.vertices))


def glass_mesh(ob, me, mw, faces):
    """Return triangles in open components, or None for invalid winding."""
    key = [tuple(v.co) for v in me.vertices]
    edges, volume, count = Counter(), 0.0, 0
    for t in faces:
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
    elif any(k != 1 for k in edges.values()):
        reason = "the glass faces are not a closed, consistently wound mesh"
    elif not math.isfinite(volume) or not math.isfinite(mw.determinant()) or not mw.determinant():
        reason = "the glass mesh or its transform is degenerate"
    elif any((b, a) not in edges for a, b in edges):
        # Flood from rim vertices, welding by exact position as above.
        neighbours = {}
        for a, b in edges:
            neighbours.setdefault(a, []).append(b)
        rim = {a for a, b in edges if (b, a) not in edges}
        todo = list(rim)
        while todo:
            for v in neighbours.get(todo.pop(), ()):
                if v not in rim:
                    rim.add(v)
                    todo.append(v)
        return {t.index for t in faces if key[t.vertices[0]] in rim}
    elif volume == 0:
        reason = "the glass mesh or its transform is degenerate"
    if reason:
        warn("object %s: %s, retaining surface shading without an interior medium" % (ob.name, reason))
        return None
    if volume < 0:
        warn("object %s: glass faces are wound inward, so rays entering it are treated as exiting" % ob.name)
    return set()


def append_medium(records, lo, hi, params, interior):
    sigma_s, sigma_a, g, alpha, emission, field = params
    if not (any(sigma_s) or any(sigma_a) or any(emission)):
        return
    # Glass objects must not consume the slots available to volume-only boxes, or vice versa.
    count = sum(r.startswith("medium ") and ("interior" in r.split(None, 16)[:16]) == interior for r in records)
    limit = INTERIOR_MEDIA_MAX if interior else MEDIA_MAX
    if count >= limit:
        raise ValueError("br accepts at most %d %s media" % (limit, "interior" if interior else "global"))
    record = "medium " + f(*lo, *hi, *sigma_s, *sigma_a, g, alpha)
    if interior:
        record += " interior"
    if any(emission):
        record += " emission " + f(*emission)
    if field:
        record += field if isinstance(field, str) else " noise_density " + f(*field)
    records.append(record)


def encloses_camera(points, triangles, origin):
    """The signed solid angles of a closed mesh sum to 4 pi inside and 0 outside."""
    def angle(t):
        a, b, c = (points[i] - origin for i in t.vertices)
        denom = (a.length * b.length * c.length + a.dot(b) * c.length
                 + b.dot(c) * a.length + c.dot(a) * b.length)
        return 2 * math.atan2(a.dot(b.cross(c)), denom)
    return abs(math.fsum(angle(t) for t in triangles)) > 2 * math.pi


def interior_medium(ob, me, mw, names, records, special_layers, mats, tris, images, random, faces, opened):
    """Append an interior medium record for the Volume of this object's supported glass, or warn why not.

    The glass faces bound the medium exactly: br applies an interior medium only on path segments that entered
    a `medium` glass boundary, so its box is just the object's world bounds and the surface may be any closed
    mesh. Open sheets have no enclosing box and start outside. Front crossings activate their volume, including null crossings on volume-only planes."""
    slots = {min(t.material_index, len(names) - 1) for t in faces}
    glass = {ob.material_slots[i].material for i in slots
             if names[i] is not None and special_layers.get(names[i]) == "glass"}
    volumes = {mt for mt in glass if cycles_volume(mt)}
    if not volumes:
        return
    for mt in volumes:
        try:
            if len(glass) > 1:
                raise ValueError("multiple glass materials do not bound one medium")
            hidden = [a for a in BOX_VISIBILITY if not getattr(ob, a, True)]
            hidden += [a for a in ("is_holdout", "is_shadow_catcher") if getattr(ob, a, False)]
            if hidden:
                raise ValueError("object ray visibility %s" % ", ".join(hidden))
            points = [mw @ v.co for v in me.vertices]
            indices = {i for t in faces for i in t.vertices}
            lo = [min(points[i][k] for i in indices) for k in range(3)]
            hi = [max(points[i][k] for i in indices) for k in range(3)]
            domain = (lo, hi, "")
            if opened:
                # Anchor the lattice to the actual boundary. A distant mesh
                # must not stretch the cells near the water surface.
                span = max(b-a for a, b in zip(lo, hi))
                domain = ([a - span*.5 for a in lo], [b + span*.5 for b in hi], "")
                # A transmitted ray stays in the medium until it exits or
                # reaches its next hit, even beyond the sheet's own bounds.
                lo, hi = [-COORD_MAX]*3, [COORD_MAX]*3
            if not all(math.isfinite(a) and math.isfinite(b) and a < b for a, b in zip(lo, hi)) or \
                    max(map(abs, lo + hi)) > COORD_MAX:
                raise ValueError("bounds are degenerate")
            before = len(records)
            try:
                params = medium_params(mt)
            except ValueError:
                field_records(ob, mw, mt, images, random, records, domain, interior=True, opened=opened)
            else:
                if opened and ((any(params[0]) and not volume_only(mt)) or any(params[4]) or params[5]):
                    raise ValueError("open glass requires constant absorption")
                append_medium(records, lo, hi, params, interior=True)
                if opened and len(records) > before:
                    records[-1] += " open"
            if len(records) == before:
                continue
        except ValueError as e:
            warn("object %s: material %s: its Volume is not exported (%s)" % (ob.name, mt.name, e))
            continue
        # Each glass instance needs an independent boundary, even when several
        # instances share one Blender material or their world bounds overlap.
        ordinal = sum(r.startswith("medium ") and "interior" in r.split() for r in records)
        name = names[min(slots)]
        original = name
        if any(t.startswith("boundary " + name + " ") for t in tris):
            src = name
            name += "_interior%d" % ordinal
            while name in mats:
                name += "_"
            mats[name] = mats[src]
            special_layers[name] = "glass"
            for i in slots:
                names[i] = name
        camera = bpy.context.scene.camera
        inside = (not opened and camera and all(lo[k] <= camera.matrix_world.translation[k] <= hi[k] for k in range(3))
                  and encloses_camera(points, faces, camera.matrix_world.translation))
        kind = " sheet" if volume_only(mt) else "" if opened else " closed"
        tris.append("boundary %s %d%s%s" % (name, ordinal, kind, " camera" if inside else ""))
        return (original, name) if name != original else None


def medium_hull(triangles, co, mirrored, force_shell=False):
    """Return outward supporting planes for a closed convex volume boundary."""
    if not 4 <= len(triangles) <= 262144:
        raise ValueError("expected 4 to 262144 boundary triangles")
    faces = [tuple(t.vertices) for t in triangles]
    edges = Counter((face[i-1], face[i]) for face in faces for i in range(3))
    partitioned = any(n != 1 or edges.get((b, a)) != 1 for (a, b), n in edges.items())
    points = [co[i] for i in {i for t in faces for i in t}]
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    if any(not -1e15 <= a < b <= 1e15 for a, b in zip(lo, hi)):
        raise ValueError("degenerate volume bounds")
    tolerance = BOX_TOL * max(b - a for a, b in zip(lo, hi))
    if partitioned:
        # A welded mirror seam can retain the cap of the source volume.
        # Require a complete, convex oriented exterior and an internal
        # sheet whose entire rim is welded to it. Keep the sheet in the
        # ray sweep, since an exit there changes the volume stack.
        if len(faces) > 256:
            raise ValueError("the mesh is not closed")
        exterior, internal = Counter(), Counter()
        for face in faces:
            a, b, c = (co[i] for i in face)
            normal = (b - a).cross(c - a).normalized()
            if mirrored:
                normal.negate()
            distances = [normal.dot(p - a) for p in points]
            if min(distances) >= -tolerance:
                raise ValueError("the mesh is not closed")
            group = internal if max(distances) > tolerance else exterior
            group.update((face[i-1], face[i]) for i in range(3))
        if (not exterior or not internal
                or any(n != 1 or exterior[b, a] != 1 for (a, b), n in exterior.items())
                or any(n != 1 or internal[b, a] + exterior[b, a] != 1
                       for (a, b), n in internal.items())
                or not any(edge in exterior for edge in internal)):
            raise ValueError("the mesh is not closed")

    def shell():
        # The chord sweep expects consistently outward crossings.
        triangles = [(co[i], co[k], co[j]) if mirrored else (co[i], co[j], co[k]) for i, j, k in faces]
        if any((b-a).cross(c-a).length_squared == 0 for a, b, c in triangles):
            raise ValueError("degenerate boundary triangle")
        ref = triangles[0][0]
        if math.fsum((a-ref).dot((b-ref).cross(c-ref)) for a, b, c in triangles) <= 0:
            raise ValueError("inward-facing boundary")
        tag = "partitioned " if partitioned else ""
        return lo, hi, " shell %d " % len(faces) + tag + " ".join(f(*p) for t in triangles for p in t)

    if partitioned or force_shell or len(faces) > 256:
        return shell()
    planes = []
    for face in faces:
        a, b, c = (co[i] for i in face)
        n = (b - a).cross(c - a).normalized()
        if mirrored:
            n.negate()
        if not n.length_squared or any(n.dot(p - a) > tolerance for p in points):
            return shell()
        planes.append((*n, n.dot(a)))
    return lo, hi, " hull %d " % len(planes) + f(*(c for p in planes for c in p))


class FieldGraph(volume_export.VolumeValues, ShaderGraph):
    def lower(self, node, socket, path):
        # A spatially constant mesh attribute has the same value throughout
        # the closed volume, independent of which boundary face was hit.
        if (node.type == "ATTRIBUTE" and node.attribute_type == "GEOMETRY"
                and self.ob.type == "MESH" and not self.grids):
            attr = self.ob.data.attributes.get(node.attribute_name)
            if attr and len(attr.data) and attr.data_type in {
                    "FLOAT", "INT", "BOOLEAN", "FLOAT_COLOR", "BYTE_COLOR",
                    "FLOAT_VECTOR", "FLOAT2", "FLOAT4", "QUATERNION"}:
                rgba = attribute_value(attr, 0)
                if any(attribute_value(attr, i) != rgba for i in range(1, len(attr.data))):
                    raise ValueError("nonuniform mesh attribute inside volume " + attr.name)
                if socket.name == "Alpha":
                    return self.constant(rgba[3])
                if socket.identifier == "Fac":
                    return self.constant(sum(rgba[:3]) / 3)
                return self.constant(rgba[:3])
        return super().lower(node, socket, path)

    link = staticmethod(active_link)
    script_kind = staticmethod(osl_subset.recognize)
    uniform = EvaluatedGraph


def hidden_rays(ob):
    if ob.is_holdout or ob.is_shadow_catcher:
        raise ValueError("holdout or shadow catcher medium")
    return sum(1 << i for i, key in enumerate(BOX_VISIBILITY) if not getattr(ob, key, True))


def field_records(ob, mw, mat, images, random, records, domain=None, fluid=None, interior=False, dg=None, opened=False):
    """Lower one spatial program, specializing ray-dependent inputs per visibility class."""
    grids, scale = {}, 1.
    if ob.type == "VOLUME":
        grids = (volume_export.evaluated_grids(ob, _grid_probes, dg) if ob.modifiers else volume_export.vdb_grids(ob))
        if not grids:
            raise ValueError("no grids in evaluated VDB frame")
        if ob.data.render.space == "OBJECT":
            length = (mw.to_3x3() @ Vector((1, 1, 1))).length
            if not length:
                raise ValueError("singular volume object transform")
            scale = math.sqrt(3)/length
    if fluid:
        grids = {name: None for name in ("density", "temperature", "flame", "color", "heat", "velocity")}
    mask = hidden_rays(ob)
    if interior and mask:
        raise ValueError("partial glass visibility")
    socket = mat.node_tree.get_output_node("CYCLES").inputs["Volume"]
    pending, variants = [], [0]
    boundary = {}
    for ray in variants:
        graph = FieldGraph(images, ob, mw, mat)
        graph.random = random
        lobes = graph.volume(socket, scale, grids, ray)
        if not ray:
            variants.extend(sorted(graph.ray_flags))
        hidden = mask | (63 ^ ray if ray else sum(graph.ray_flags))
        if hidden == 63:
            continue
        if interior and (len(lobes) != 1 or graph.ray_flags):
            raise ValueError("multiple phase or ray-dependent glass fields")
        data = "0 0"
        if grids:
            if not fluid and graph.attributes:
                boundary = volume_export.aligned_grids(grids, list(graph.attributes), ob.data.render.clipping)
            result = (volume_export.fluid_grids(ob, fluid, graph.attributes) if fluid else
                      volume_export.sparse_samples(boundary, graph.attributes))
            if not result:
                return
            shape, transform, samples = result
            if not samples:
                return
            lo, hi = [0]*3, [n-1 for n in shape]
            geometry = " transform " + affine(mw @ transform)
            # Retain scalar density interchange for a separable fog grid.
            if len(graph.attributes) == 1 and not fluid and socket.links[0].from_node.type == "PRINCIPLED_VOLUME":
                node = socket.links[0].from_node
                if (node.inputs["Density Attribute"].default_value == graph.attributes[0]
                        and not any(s.is_linked for s in node.inputs) and not node.inputs["Color Attribute"].default_value
                        and not node.inputs["Blackbody Intensity"].default_value and not node.inputs["Emission Strength"].default_value):
                    params = medium_params(mat)
                    params = tuple([v*scale for v in c] if i in (0, 1) else c for i, c in enumerate(params))
                    entries = [(i, c[0][0]) for i, c in sorted(samples.items()) if c[0][0] != 0.]
                    if any(v < 0 for _, v in entries):
                        raise ValueError("negative VDB density")
                    if entries:
                        sparse = " sparse_density %d %d %d %d " % (*shape, len(entries))
                        sparse += " ".join("%d %.9g" % pair for pair in entries)
                        append_medium(pending, lo, hi, (*params[:-1], sparse), False)
                        if pending:
                            pending[-1] += geometry + (" hidden %d" % hidden if hidden else "")
                    break
            volume_export.complete_source_domain(socket, shape, samples, len(graph.attributes))
            if len(graph.attributes) == 1 and all(c[0] == c[1] == c[2] for (c,) in samples.values()):
                data = "1 %d scalar " % len(samples) + " ".join(
                    "%d %.9g" % (i, row[0][0]) for i, row in sorted(samples.items()))
            else:
                data = "%d %d " % (len(graph.attributes), len(samples)) + " ".join(
                    "%d %s" % (i, f(*(v for c in row for v in c))) for i, row in sorted(samples.items()))
        else:
            lo, hi, geometry = domain
            spatial = ("position",) in graph.nodes
            # Emission is integrated directly. Resolve high-frequency noise
            # before interpolation to retain color through thin layers.
            emitting = any(source != graph.nodes[("color", "0 0 0")] for _, _, _, _, source, _ in lobes)
            noise = any(op in {"noise", "fractal", "fractal4"} for op, *_ in graph.nodes)
            shape = [97 if emitting and noise else 49]*3 if spatial else [2]*3
        for g, alpha, scatter, absorb, emit, params in lobes:
            pending.extend(graph.program((scatter, absorb, emit, *params[1:])))
            # Header marks which transport paths to request. The loader computes
            # actual coefficients and selection weights from the field outputs.
            zero = graph.nodes[("color", "0 0 0")]
            flags = [(float(value != zero),)*3 for value in (scatter, absorb, emit)]
            append_medium(pending, lo, hi, (flags[0], flags[1], g, alpha, flags[2], None), interior)
            if not pending[-1].startswith("medium "):
                raise ValueError("empty field program")
            if opened:
                pending[-1] = pending[-1].replace(" interior", " interior open", 1)
            pending[-1] += geometry + (" hidden %d" % hidden if hidden else "")
            pending[-1] += " field %d %d %d %s %s %s %s" % (*shape, scatter, absorb, emit, " ".join((*params, data)))
    check = lambda r: r.startswith("medium ") and ("interior" in r.split(None, 16)[:16]) == interior
    if sum(map(check, records)) + sum(map(check, pending)) > (INTERIOR_MEDIA_MAX if interior else MEDIA_MAX):
        raise ValueError("too many media for volume graph")
    records.extend(pending)
    return boundary


def medium_records(ob, me, mw, names, co, records, images, random, boundaries, placements):
    """Volume-only faces and closed meshes carrying both surface and volume."""
    if not names:
        return {}
    slots = {min(t.material_index, len(names)-1) for t in me.loop_triangles}
    volumes = {ob.material_slots[i].material for i in slots if i < len(ob.material_slots)
               and names[i] not in boundaries and cycles_volume(ob.material_slots[i].material)}
    reasons = {}
    for mat in sorted(volumes, key=lambda m: m.name_full):
        try:
            # A slot may own a complete disconnected component. Require
            # each material's triangles to close independently.
            triangles = [t for t in me.loop_triangles if ob.material_slots[min(t.material_index, len(names)-1)].material == mat]
            root = cycles_volume(mat).from_node
            reasons[mat.name] = None
            if root.type in {"BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_TRANSPARENT"}:
                continue
            fluid = next((m.domain_settings for m in ob.modifiers if m.type == "FLUID" and m.domain_settings
                          and m.domain_settings.domain_type == "GAS"), None)
            if fluid:
                field_records(ob, mw, mat, images, random, records, fluid=fluid)
                continue
            hidden = hidden_rays(ob)
            geometry = ""
            try:
                lo, hi = medium_box([[co[i] for i in t.vertices] for t in triangles])
            except ValueError as world_error:
                try:
                    lo, hi = medium_box([[me.vertices[i].co for i in t.vertices] for t in triangles])
                except ValueError:
                    try:
                        lo, hi, geometry = medium_hull(triangles, co, mw.to_3x3().determinant() < 0)
                    except ValueError as hull_error:
                        raise ValueError("%s, %s" % (world_error, hull_error)) from hull_error
                else:
                    geometry = " transform " + affine(mw)
            try:
                params = medium_params(mat, box=True)
                if params[-1] and (geometry or not me.use_auto_texspace or ob.modifiers or ob.data.shape_keys
                                   or any(mw[i][i] <= 0 or any(mw[i][j] for j in range(3) if j != i)
                                          for i in range(3))):
                    raise ValueError("requires transformed coordinates")
            except ValueError:
                if geometry.startswith(" hull"):
                    lo, hi, geometry = medium_hull(triangles, co, mw.to_3x3().determinant() < 0, force_shell=True)
                field_records(ob, mw, mat, images, random, records, (lo, hi, geometry))
                continue
            if placements is not None and geometry.startswith(" shell") and not params[-1]:
                # Repeated shells share a definition. Each placement remains an
                # independent domain, even when two instances coincide.
                lo, hi, geometry = medium_hull(triangles, [v.co for v in me.vertices], False, force_shell=True)
                key = (geometry, f(*params[0], *params[1], *params[2:4], *params[4]), hidden)
                if key not in placements:
                    start = len(records)
                    append_medium(records, lo, hi, params, False)
                    if len(records) == start:
                        continue
                    records[-1] += geometry + (" hidden %d" % hidden if hidden else "")
                    placements[key] = (start, [])
                matrices = placements[key][1]
                if len(matrices) >= 1024:
                    raise ValueError("too many volume placements")
                matrices.append(affine(mw))
                continue
            start = len(records)
            append_medium(records, lo, hi, params, False)
            if len(records) != start:
                records[-1] += geometry + (" hidden %d" % hidden if hidden else "")
                if not geometry and not params[-1] and volume_only(mat):
                    records.append("volume_exit_priority")
        except ValueError as e:
            reasons[mat.name] = str(e)
            if not volume_only(mat):
                warn("object %s: material %s: its Volume is not exported (%s)" % (ob.name, mat.name, e))
    return reasons


class _CollectEngine(bpy.types.RenderEngine if bpy else object):
    """Receives the depsgraph that a render would use (render visibility, render modifier levels)."""

    bl_idname = "BR_EXPORT_COLLECT"
    bl_label = "br export"
    result = None
    error = None

    def update(self, data, depsgraph):
        try:
            type(self).result = type(self).extract(depsgraph)
        except BaseException as e:  # reported by the caller; an engine callback cannot raise
            type(self).error = e

    def render(self, depsgraph):
        pass


_RENDER_STATE = ("engine", "use_compositing", "use_sequencer", "use_freestyle", "use_border", "use_crop_to_border", "border_min_x", "border_min_y", "border_max_x", "border_max_y")


def collect_for_render(scene, frozen=None):
    poses = None
    if scene.render.use_motion_blur:
        original = scene.frame_current + scene.frame_subframe
        poses = []
        try:
            for time in shutter_times(scene):
                set_time(scene, time)
                poses.append(_evaluate_render(scene, instance_poses))
        finally:
            set_time(scene, original)
    return evaluate_render(scene, lambda dg: collect(dg, poses, frozen))


_rest_sources = {}
_diced = {}
_shutter_layouts = None
_grid_probes = {}


def evaluate_render(scene, extract):
    from contextlib import ExitStack
    with ExitStack() as cleanup:
        cleanup.callback(_displacement_fields.clear)
        cleanup.callback(_field_groups.clear)
        cleanup.callback(_grid_probes.clear)
        _grid_probes.update(volume_export.grid_probes(scene, cleanup))
        return prepare_render(scene, extract, cleanup)


def prepare_render(scene, extract, cleanup):
    # Request Blender's pre-modifier point positions only during evaluation.
    # Do not overwrite user attributes or modify a linked library.
    changed = []
    try:
        for ob in list(bpy.data.objects):
            if ob.type != "MESH":
                continue
            fields = [(s.material, out) for s in ob.material_slots if (out := displacement_output(s.material))
                      and s.material.displacement_method != "BUMP"]
            mod = adaptive_modifier(ob)
            if mod and prepare_dicing(scene, ob, mod, cleanup, fields):
                continue
            if not ob.is_editable or (not ob.modifiers and not fields):
                continue
            if ob.data.shape_keys or "rest_position" in ob.data.attributes:
                source = rest_mesh(ob)
                cleanup.callback(bpy.data.meshes.remove, source)
                cleanup.callback(setattr, ob, "data", ob.data)
                ob.data = source
                _rest_sources[ob] = REST
            elif hasattr(ob, "add_rest_position_attribute"):
                if not ob.add_rest_position_attribute:
                    if ob.is_property_readonly("add_rest_position_attribute"):
                        continue
                    ob.add_rest_position_attribute = True
                    changed.append(ob)
                _rest_sources[ob] = "rest_position"
            if fields:
                prepare_displacement(ob, fields, cleanup)
        return _evaluate_render(scene, extract)
    finally:
        _rest_sources.clear()
        _diced.clear()
        for ob in changed:
            ob.add_rest_position_attribute = False


def _evaluate_render(scene, extract):
    """Evaluate like Cycles does: render visibility and render modifier levels.

    A throwaway render engine receives the render-mode depsgraph in update(); nothing is rendered.
    The real resolution is kept (resolution-dependent evaluation stays correct); a tiny crop border keeps the
    unused render result small. Compositor and sequencer are off for the call. All scene settings are restored
    on every path. Falls back to the viewport depsgraph, with a warning, if the render evaluation cannot run.
    """
    _CollectEngine.result = _CollectEngine.error = None
    _CollectEngine.extract = staticmethod(extract)
    saved = {k: getattr(scene.render, k) for k in _RENDER_STATE}
    registered = False
    note = None
    try:
        bpy.utils.register_class(_CollectEngine)
        registered = True
        r = scene.render
        r.engine = _CollectEngine.bl_idname
        # Freestyle cannot postprocess an empty result from the collection engine.
        r.use_compositing = r.use_sequencer = r.use_freestyle = False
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
        return extract(bpy.context.evaluated_depsgraph_get())
    return _CollectEngine.result


def has_dispersion(tris):
    """The optics tuple stores inverse Abbe after film thickness and index."""
    zeros = set()
    for line in tris:
        if not line.startswith("node "):
            continue
        tokens = line.split()
        if tokens[3] == "value" and float(tokens[4]) == 0:
            zeros.add((tokens[1], tokens[2]))
        if tokens[3] in {"closure_transmission", "closure_transmission_medium"} and "optics" in tokens[4:]:
            if (tokens[1], tokens[tokens.index("optics", 4) + 3]) not in zeros:
                return True
    return False


def has_glass(mats, tris):
    # Unsupported open meshes can leave unused glass materials. Check the actual faces.
    glass = {n for n, record in mats.items() if " glass " in record}
    glass.update(line.split()[1] for line in tris if line.startswith("node ") and
                 line.split()[3].startswith(("closure_glass", "closure_transmission", "closure_sheet")))
    return bool(glass) and any(line.split(None, 2)[1] in glass for line in tris if line.startswith("tri "))


def write_textures(fh, images):
    for name, (encoding, rgb) in images:
        h, w, _ = rgb.shape
        fh.write("tex %s %d %d %s\n" % (name, w, h, encoding))
        for row in rgb:
            if 1024 <= w <= 65535:
                # Preserve full resolution and exact float bits in large flat tiles.
                import numpy as np
                bits = row.view("V12").reshape(-1)
                starts = np.flatnonzero(bits[1:] != bits[:-1]) + 1
                if 28 * (len(starts) + 1) < 24 * w:
                    bounds = [0, *starts, w]
                    runs = (f"{b-a:04x}" + row[a].tobytes().hex() for a, b in zip(bounds, bounds[1:]))
                    fh.write("row_rle " + "".join(runs) + "\n")
                    continue
            fh.write("row " + row.tobytes().hex() + "\n")


def write_scene(fh, scene, sample_clamp, frozen=None, motion_keys=None):
    endpoints = motion_keys is None
    cam_line = camera_line(scene, endpoints, motion_keys.camera() if motion_keys else None,
                           motion_keys.film if motion_keys else None)
    if endpoints:
        mats, tris, lights, images = collect_for_render(scene, frozen)
    else:
        mats, tris, lights, images = evaluate_render(scene, lambda dg: collect(dg, frozen=frozen, motion_keys=motion_keys))
    environment = []
    WORLD_SUNS.clear()
    def compile_world(output, sky_strength=None):
        if not output or output.mute:
            return False
        # Existing texture names are reserved across the material and world passes.
        textures = dict(enumerate(images))
        graph = RadianceGraph(textures)
        try:
            if sky_strength is None:
                graph.bind(output.inputs["Surface"], "surface")
            else:
                graph.remaining = 4096
                graph.whole_program = True
                factor = graph.input(sky_strength, ())
                rgb = graph.emit("combine", factor, factor, factor)
                graph.bindings["surface"] = graph.emit("closure_radiance", rgb)
                graph.check_capacity()
        except ValueError as error:
            warn("world program: %s" % error)
            return False
        images.extend([v[:2] for v in list(textures.values())[len(images):]])
        mats["world_program"] = "0 0 0"
        tris[:0] = [*graph.records("world_program"), "shade world world_program"]
        return True

    world = world_rgb(scene, environment, compile_world)
    if WORLD_SUNS and sum(r.startswith("sun ") for r in lights) >= SUN_MAX:
        warn("Sky Texture Sun omitted: only %d suns are supported" % SUN_MAX)
    else:
        lights.extend(WORLD_SUNS)
    visibility = getattr(scene.world, "cycles_visibility", None)
    world_flags = "".join(" no" + kind for kind in ("camera", "diffuse", "glossy", "transmission")
                          if not getattr(visibility, kind, True))
    world_volume = getattr(visibility, "scatter", True)
    if not world_volume:
        world_flags += " novolume"
    if environment:
        world_flags += " environment " + environment[0][0] + environment[0][2]
    lines = ["world " + f(*world) + world_flags]
    # Total path depth remains a br CLI setting. Export the independent Cycles lobe limits.
    cy = scene.cycles
    if (cy.pixel_filter_type == "BOX" and cy.sampling_pattern == "AUTOMATIC"
            and not getattr(cy, "use_pixel_jitter", False) and not scene.render.use_motion_blur):
        closures = {line.split()[3] for line in tris if line.startswith("node ") and " closure_" in line}
        # The Cycles draws cover Lambertian emission programs and GGX
        # transmission with a single spherical emitter (no tree selection).
        emission_only = (not lights and "closure_radiance" in closures and closures <= {
            "closure_radiance", "closure_emission", "closure_empty", "closure_mix", "closure_add"}
            and all(len(m.split()) == 3 or m.startswith("0 0 0 emission ") for m in mats.values()))
        glass = (closures == {"closure_glass"} and len(lights) == 1
                 and lights[0].startswith("point ") and "sphere" in lights[0].split())
        # A single distant emitter also has deterministic selection. Keep
        # the path dimensions aligned for refracted rays, including sun shaders.
        distant_glass = (any(kind.startswith("closure_glass") for kind in closures)
                         and sum(line.startswith("sun ") for line in lights) == 1
                         and all(line.startswith(("sun ", "shade sun ")) for line in lights))
        if emission_only or has_dispersion(tris) or glass or distant_glass or scene.camera.data.type == "CUSTOM":
            lines.append("sampler cycles_5_3_box")
    # Match camera coverage of panoramas and finite area emitters. A
    # single area emitter needs no discrete light selection. For other
    # lit views keep the native sequence until path dimensions align.
    area_only = len(lights) == 1 and lights[0].startswith(("area ", "ellipse "))
    if ((scene.camera.data.type == "PANO" or not lights or area_only)
            and cy.sampling_pattern == "TABULATED_SOBOL" and not getattr(cy, "use_pixel_jitter", False)
            and not scene.render.use_motion_blur and cy.scrambling_distance == 1
            and not cy.auto_scrambling_distance):
        lines.append("sampler tabulated_film")
    lines.append("transparent_bounces %d" % cy.transparent_max_bounces)
    if cy.min_transparent_bounces:
        lines.append("transparent_roulette %d" % cy.min_transparent_bounces)
    # The first reflection or transmission is guaranteed in Cycles.
    if cy.min_light_bounces or sample_clamp:
        lines.append("roulette %d" % max(1, cy.min_light_bounces) + (" after_emission" if sample_clamp else ""))
    lines.append("surface_bounces %d %d %d" % (cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces))
    lines.append("filter_glossy " + f(cy.blur_glossy))
    # Cycles applies both switches to every glossy and refractive closure after a diffuse scatter, so
    # they matter for metals and specular layers as much as for glass.
    if not (cy.caustics_reflective and cy.caustics_refractive):
        lines.append("glass_caustics %d %d" % (cy.caustics_reflective, cy.caustics_refractive))
    limits = scene.cycles.sample_clamp_direct, scene.cycles.sample_clamp_indirect
    if any(limits):
        suffix, issues = sample_clamp_issues(scene, world, mats, tris, lights)
        lines.append("hit_clamp " + f(*limits) + (suffix or ""))
        if sample_clamp:
            if suffix:
                warn("Cycles clamp (direct %g, indirect %g) applies to ray hits, world escape and each sampled "
                     "point light at its %s selection probability times the limit. Roulette can differ."
                     % (*limits, suffix.strip()))
            else:
                warn("Cycles clamp (direct %g, indirect %g) applies per contribution. "
                     "Light selection probabilities can differ (%s). MIS and roulette can differ."
                     % (*limits, "; ".join(issues)))
    media = [line.split(None, 20) for line in lights if line.startswith("medium ")]
    source = (world_volume and any(world)) or any("emission" in m for m in media) or any(
        not line.startswith(("medium ", "volume_node ", "shade ")) and not line.endswith(" novolume") for line in lights)
    if media and not source:
        emitters = {name for name, record in mats.items() if " emission " in record and " novolume" not in record}
        source = emitters and any(line.split(None, 2)[1] in emitters for line in tris
                                  if line.startswith(("tri ", "strand ", "sphere ", "splat ", "patch ")))
    # A lamp hidden from direct phase sampling can still illuminate a
    # diffuse receiver along a phase ray.
    indirect = bool(mats) and (any(world) or any(
        line.startswith(("point ", "spot ", "sun ", "area ", "ellipse ")) for line in lights))
    if (source or indirect) and any(any(map(float, m[7:10])) for m in media):
        lines.append("volume_bounces %d" % scene.cycles.volume_bounces)
    lines += ["mat %s %s" % (n, c) for n, c in mats.items()]
    fh.write("# exported by export_blender.py\n" + cam_line + "\n")
    write_textures(fh, [(name, pixels) for name, pixels, _ in environment])
    fh.write("\n".join(lines) + "\n")
    write_textures(fh, images)
    if _instance_trace is not None:
        for row in _instance_trace[-1]:
            for span in row["ranges"]:
                span["from_end"] = len(lights) - span.pop("start")
                del span["section"]
    for line in tris + lights:
        fh.write(line + "\n")
    count = sum(1 for line in tris if line.startswith("tri "))
    return count, len(mats), sum(not r.startswith(("medium ", "volume_node ", "shade ")) for r in lights), len(media)


def shutter_quantiles(scene, count):
    """Invert Blender's normalized shutter response at equal-probability midpoints."""
    start, end = shutter_times(scene)
    mapping = scene.render.motion_blur_shutter_curve
    mapping.initialize()
    n = 1024
    cdf = [0.]
    for i in range(n):
        weight = mapping.evaluate(mapping.curves[0], (i + .5) / n)
        cdf.append(cdf[-1] + max(0., weight))
    if not cdf[-1] > 0:
        raise SystemExit("export_blender: shutter curve has no positive exposure")
    for k in range(count):
        mass = cdf[-1] * (k + .5) / count
        i = bisect_left(cdf, mass) - 1
        t = (i + (mass - cdf[i]) / (cdf[i + 1] - cdf[i])) / n
        yield start + (end - start) * t


def write_stratum(fh, indices, records):
    """Copy monotonically increasing runs. Emit only new or changed records."""
    cursor = start = 0
    for line in records:
        locations = indices.get(line, ())
        i = bisect_left(locations, cursor)
        if i < len(locations) and locations[i] == cursor:
            cursor += 1
            continue
        if cursor != start:
            fh.write("copy %d %d\n" % (start, cursor - start))
        if i == len(locations):
            fh.write("emit " + line + "\n")
            start = cursor
        else:
            start = locations[i]
            cursor = start + 1
    if cursor != start:
        fh.write("copy %d %d\n" % (start, cursor - start))


def loop_indices(mesh):
    import numpy as np
    indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    return indices


class MotionKeys:
    """Cycles interpolates authored motion steps, even for Bezier animation.

    Evaluate surrounding keys in render mode, keeping only intervals that can
    still contribute to a later shutter sample. IDs never cross a frame change.
    """

    def __init__(self, scene):
        self.start, self.end = shutter_times(scene)
        self.film = film_settings(scene)
        self.warned = set()
        self.keys = {}
        self.cameras = {}
        self.steps = {}

    @staticmethod
    def capture(dg, step, steps):
        import numpy as np
        keys = {}
        for inst in dg.object_instances:
            if not inst.show_self or inst.object.original in _diced.values():
                continue
            ob = inst.object
            key = instance_key(inst)
            if step == 0:
                # Cycles Object::MAX_MOTION_STEPS includes both endpoints.
                exponent = getattr(ob.cycles, "motion_steps", 1)
                if inst.is_instance and inst.parent:
                    exponent = max(exponent, getattr(inst.parent.cycles, "motion_steps", 1))
                steps[key] = 2 ** min(7, max(1, exponent))
            # All key times are exact binary fractions. Different objects
            # share evaluations whenever their authored key times coincide.
            if key not in steps or (step * steps[key]) % 1:
                continue
            coords = indices = None
            if (ob.type == "MESH" and getattr(ob.cycles, "use_deform_motion", True)
                    and getattr(ob.cycles, "use_motion_blur", True)
                    and (getattr(ob.original.data, "shape_keys", None) or ob.original.modifiers
                         or getattr(ob.original.data, "animation_data", None))):
                owner = mesh_owner(ob, dg)
                mesh = owner.to_mesh()
                if mesh is not None:
                    try:
                        coords = np.empty(3 * len(mesh.vertices), dtype=np.float32)
                        mesh.vertices.foreach_get("co", coords)
                        indices = loop_indices(mesh)
                    finally:
                        owner.to_mesh_clear()
            if (ob.type in {"CURVES", "POINTCLOUD"} and getattr(ob.cycles, "use_deform_motion", True)
                    and getattr(ob.cycles, "use_motion_blur", True)):
                coords, indices = point_keys(ob)
            keys[key] = inst.matrix_world.copy(), coords, indices
        return keys

    def load(self, scene, i):
        if i in self.keys:
            return
        set_time(scene, self.start + (self.end - self.start) * i)
        self.cameras[i] = scene.camera.name_full, scene.camera.matrix_world.copy()
        self.keys[i] = evaluate_render(scene, lambda dg: self.capture(dg, i, self.steps))

    def bracket(self, steps):
        i = min(steps - 1, int(self.t * steps))
        return i / steps, (i + 1) / steps, self.t * steps - i

    def prepare(self, scene, time):
        self.t = (time - self.start) / (self.end - self.start)
        if not self.keys:
            self.load(scene, 0)
        required = {i for n in {2, *self.steps.values()} for i in self.bracket(n)[:2]}
        for i in list(self.keys):
            if i not in required:
                del self.keys[i], self.cameras[i]
        for i in sorted(required):
            self.load(scene, i)
        set_time(scene, time)
        for name, base, value in zip(("pixel aspect", "film exposure", "film transparency"),
                                     self.film, film_settings(scene)):
            if base != value and name not in self.warned:
                warn("animated %s is unsupported, using the frame setting across the shutter" % name)
                self.warned.add(name)

    def camera(self):
        i, j, t = self.bracket(2)
        a, b = self.cameras[i], self.cameras[j]
        camera = bpy.context.scene.camera
        if a[0] != b[0] or a[0] != camera.name_full:
            return camera.matrix_world.copy()
        return motion_transform(a[1], b[1], t)

    def interval(self, inst):
        key = instance_key(inst)
        if key in self.steps:
            i, j, t = self.bracket(self.steps[key])
            if key in self.keys[i] and key in self.keys[j]:
                return self.keys[i][key], self.keys[j][key], t
        return None


def write_shutter(fh, scene, sample_clamp):
    global _shutter_layouts
    _shutter_layouts = {}
    frozen = {}
    try:
        return write_shutter_samples(fh, scene, sample_clamp, frozen)
    finally:
        _shutter_layouts = None
        for key, value in frozen.items():
            if isinstance(key, tuple) and key[0] == "velocity_mesh":
                bpy.data.meshes.remove(value[0])


def write_shutter_samples(fh, scene, sample_clamp, frozen):
    original = scene.frame_current + scene.frame_subframe
    # Each stratum sees the same dependency graph time for geometry, camera,
    # object attributes, shader sockets, light parameters and volume bounds.
    base = io.StringIO()
    counts = write_scene(base, scene, sample_clamp, frozen)
    times = list(shutter_quantiles(scene, 16))
    header = "shutter %d" % len(times)
    if getattr(scene.cycles, "rolling_shutter_type", "NONE") != "NONE":
        start, end = shutter_times(scene)
        quantiles = [(t-start)/(end-start) for t in times]
        header += " rolling " + f(scene.cycles.rolling_shutter_duration, *quantiles)
        times = [start + (end-start)*(i+.5)/len(times) for i in range(len(times))]
    fh.write(header + "\n")
    fh.write(base.getvalue())
    indices = {}
    for i, line in enumerate(base.getvalue().splitlines()):
        indices.setdefault(line, []).append(i)
    motion_keys = MotionKeys(scene)
    try:
        for k, time in enumerate(times):
            motion_keys.prepare(scene, time)
            sample = io.StringIO()
            write_scene(sample, scene, sample_clamp, frozen, motion_keys)
            fh.write("stratum %d\n" % k)
            write_stratum(fh, indices, sample.getvalue().splitlines())
    finally:
        set_time(scene, original)
    return counts


def main(out, sample_clamp=False):
    scene = bpy.context.scene
    tmp = out + ".tmp"
    try:
        # newline="\n": a scene written on Windows hashes the same as on macOS and Linux.
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            if scene.render.use_motion_blur and scene.render.motion_blur_shutter > 0:
                counts = write_shutter(fh, scene, sample_clamp)
            else:
                counts = write_scene(fh, scene, sample_clamp)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print("export_blender: %d tris, %d mats, %d lights, %d media -> %s" % (*counts, out))


def compatibility_report(path, scene_path):
    """Describe observed export losses and known approximations for this scene."""
    import json
    scene = bpy.context.scene
    issues = {}

    def issue(feature, status, detail):
        issues[feature] = dict(feature=feature, status=status, detail=detail)

    if scene.render.use_motion_blur and scene.render.motion_blur_shutter > 0:
        issue("motion_blur", "approximated", "16 shutter strata with sampled motion keys")
        if getattr(scene.cycles, "rolling_shutter_type", "NONE") != "NONE":
            issue("rolling_shutter", "approximated", "Scanline exposure uses 16 discrete shutter times")
    if scene.cycles.use_denoising:
        issue("denoising", "manual", "Use --oidn for guided Open Image Denoise on a complete frame")
    if scene.cycles.use_adaptive_sampling:
        issue("adaptive_sampling", "manual", "Use --adaptive with a relative error target")
    if scene.view_settings.view_transform != "Raw":
        issue("view_transform", "manual", "Linear by default. --view agx uses the base sRGB display without a look")
    if PENCIL_GEOMETRY and any(ob.type == "GREASEPENCIL" for ob in scene.objects):
        issue("grease_pencil", "approximated", "Tessellated strokes and fills, approximate joins, lighting and depth ordering")
    if scene.render.use_freestyle:
        issue("freestyle", "unsupported", "Freestyle strokes are not exported")
    if scene.render.use_compositing and scene.use_nodes and getattr(scene, "compositing_node_group", None):
        issue("compositor", "unsupported", "Compositor nodes are not exported")
    zero_nodes = set()
    with open(scene_path) as stream:
        for line in stream:
            if line.startswith("emit "):
                line = line[5:]
            if line.startswith("strand "):
                issue("hair", "approximated", "Piecewise strand segments")
            if line.startswith("medium "):
                issue("volume_transport", "approximated", "Finite density sampling and bounded scattering")
            if line.startswith("node "):
                tokens = line.split()
                if tokens[3] == "value":
                    key = (tokens[1],tokens[2])
                    if float(tokens[4]) == 0:
                        zero_nodes.add(key)
                    else:
                        zero_nodes.discard(key)
                if " closure_subsurface " in line:
                    issue("subsurface", "approximated", "RGB distance sampling and finite transport limits")
                if " thin_film " in line or " film " in line:
                    issue("thin_film", "approximated", "RGB interference model")
                if " optics " in line:
                    # The optics tuple holds thickness, film IOR, inverse
                    # Abbe number, anisotropy, rotation and tangent. An
                    # unlinked inactive input is a literal zero node.
                    tokens = line.split()
                    start = tokens.index("optics", 4) + 1
                    for feature, idx, detail in (("thin_film", 0, "RGB interference model"),
                                                 ("anisotropy", 3, "Anisotropic GGX approximation")):
                        if (tokens[1], tokens[start+idx]) not in zero_nodes:
                            issue(feature, "approximated", detail)
                if " closure_anisotropic" in line:
                    issue("anisotropy", "approximated", "Anisotropic GGX approximation")
    view = scene.view_settings
    for i, warning in enumerate(dict.fromkeys(EXPORT_WARNINGS)):
        issue("export_warning_%04d" % i, "warning", warning)
    render, cycles = scene.render, scene.cycles
    # br counts the initial camera ray in its depth limit.
    settings = dict(width=max(1, render.resolution_x * render.resolution_percentage // 100),
                    height=max(1, render.resolution_y * render.resolution_percentage // 100),
                    spp=cycles.samples, depth=cycles.max_bounces + 1, seed=cycles.seed,
                    adaptive=cycles.adaptive_threshold if cycles.use_adaptive_sampling else None,
                    denoise=cycles.use_denoising, transparent=render.film_transparent)
    report = dict(version=1, blender=bpy.app.version_string, scene=scene.name, render=settings,
                  frame=scene.frame_current_final, warnings=list(dict.fromkeys(EXPORT_WARNINGS)),
                  issues=[issues[k] for k in sorted(issues)],
                  display=dict(device=scene.display_settings.display_device, view=view.view_transform,
                               exposure=view.exposure, gamma=view.gamma, look=view.look))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    report = None
    if "--grease-pencil" in a:
        PENCIL_GEOMETRY = True
        a.remove("--grease-pencil")
    if "--eye" in a:
        index = a.index("--eye")
        if index + 1 >= len(a) or a[index + 1] not in {"left", "right"}:
            raise SystemExit("expected --eye left|right")
        STEREO_EYE = a[index + 1]
        del a[index:index + 2]
    if "--report" in a:
        index = a.index("--report")
        if index + 1 >= len(a):
            raise SystemExit("expected --report PATH")
        report = a[index + 1]
        del a[index:index + 2]
    if not a or a[0].startswith("--") or a[1:] not in ([], ["--sample-clamp"]):
        raise SystemExit("usage: blender -b file.blend -P tools/export_blender.py -- out.br [--sample-clamp] [--grease-pencil] [--report PATH]")
    if report and {os.path.realpath(report), os.path.realpath(report + ".tmp")} & {
            os.path.realpath(a[0]), os.path.realpath(a[0] + ".tmp"), os.path.realpath(bpy.data.filepath)}:
        raise SystemExit("report path must differ from scene paths")
    main(a[0], sample_clamp=len(a) == 2)
    if report:
        compatibility_report(report, a[0])
