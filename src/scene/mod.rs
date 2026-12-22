use crate::{Result, Vec3 as V};
mod blend;
pub(crate) use blend::info as blend_info;
mod field;
mod geometry;
pub mod sampling;
mod shutter;
pub(crate) use geometry::interpolate_frame;
use rayon::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

#[derive(Clone, Copy)]
pub struct Image {
    pub offset: usize,
    pub width: usize,
    pub height: usize,
    pub srgb: bool,
}
#[derive(Clone)]
pub struct Mapping {
    pub image: Image,
    pub closest: bool,
    pub extend: bool,
    pub cubic: bool,
    pub clip: bool,
    pub mirror: bool,
    pub uv: [f32; 6],
    pub overlay: Option<[Frame; 3]>,
}
impl Mapping {
    pub(crate) fn shader(image: Image, mode: &str) -> Result<Self> {
        let Some((filter, edge)) = mode.split_once('_') else {
            return Self::identity(image, mode);
        };
        if !matches!(edge, "extend" | "repeat" | "clip" | "mirror") {
            return Err("invalid texture extension".into());
        }
        let cubic = filter == "cubic";
        let mut m = Self::identity(image, if cubic { "linear" } else { filter })?;
        m.cubic = cubic;
        m.extend = edge == "extend";
        m.clip = edge == "clip";
        m.mirror = edge == "mirror";
        Ok(m)
    }

    pub(crate) fn identity(image: Image, filter: &str) -> Result<Self> {
        if !matches!(
            filter,
            "closest" | "linear" | "closest_extend" | "linear_extend"
        ) {
            return Err("invalid texture filter".into());
        }
        Ok(Self {
            image,
            uv: [0., 0., 1., 0., 0., 1.],
            overlay: None,
            closest: filter.starts_with("closest"),
            extend: filter.ends_with("_extend"),
            cubic: false,
            clip: false,
            mirror: false,
        })
    }
}
pub type Frame = [f32; 4];
#[derive(Clone)]
pub struct NormalMap {
    pub mapping: Mapping,
    pub object: bool,
    pub frame: [Frame; 9],
}
#[derive(Clone)]
pub struct Screen {
    pub factor: f32,
    pub offset: f32,
    pub sign: f32,
    pub length: f32,
    pub range: Frame,
    pub clamp: bool,
    pub distance: f32,
    pub samples: u32,
    pub stops: [Frame; 2],
}
#[derive(Default, Clone)]
pub struct Triangle {
    /// Endpoint radii for a ribbon, round segment or sphere (a == b). The third
    /// corner duplicates a, including attributes, so u runs along the strand.
    pub radii: [f32; 2],
    /// Bit 0 closes an interior join, bit 1 selects a round tube, 4 is a sphere.
    pub curve_flags: u8,
    /// Gaussian standard deviations, first two principal axes and peak opacity.
    pub gaussian: Option<Box<(V, V, V, f64)>>,
    /// Shared cross sections on either side of a bend.
    pub curve_tangents: Option<Box<[V; 2]>>,
    pub a: V,
    // Preserve identical endpoints on both sides of every shared edge.
    // Adding rounded edges back to a can move the endpoint by an ulp.
    pub b: V,
    pub c: V,
    pub e1: V,
    pub e2: V,
    pub normal: V,
    pub material: usize,
    pub object: i32,
    pub smooth: Option<usize>,
    pub graph_uv: Option<[f32; 6]>,
    pub graph_attrs: Vec<[Frame; 3]>,
    pub mapping: Option<usize>,
    pub noise_ramp: Option<usize>,
    pub screen: Option<usize>,
    pub normal_map: Option<usize>,
    pub bump: Option<usize>,
    /// Index into `Scene::mappings` of the metallic (green) and roughness
    /// (red) texture. Only on triangles with a principled material.
    pub mr: Option<usize>,
    /// Weight then roughness, each with an independent UV mapping and channel.
    pub coat_maps: [Option<(usize, CoatChannel)>; 2],
}
impl Triangle {
    fn from_vertices(a: V, b: V, c: V, material: usize, object: i32, gpu: bool) -> Self {
        let edge = |b: V| {
            if gpu {
                (b - a).map(|x| x as f32 as f64)
            } else {
                b - a
            }
        };
        let (e1, e2) = (edge(b), edge(c));
        let n = e1.cross(e2);
        Triangle {
            a,
            b,
            c,
            e1,
            e2,
            normal: if n.dot(n) > 0. { n.unit() } else { V::ZERO },
            object,
            material,
            ..Default::default()
        }
    }
}
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum CoatChannel {
    Red = 1,
    Green,
    Blue,
    Luma,
}
/// Constant metallic and roughness of a principled material, in [0,1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Principled {
    pub metallic: f32,
    pub roughness: f32,
    /// Set by the optional `multiscatter` flag after roughness; single
    /// scattering otherwise.
    pub multiscatter: bool,
    pub coat: Option<usize>,
}
/// Constant surface emission of a material: radiance `color`, or, with `blue`,
/// Emission Color times a Map Range of the triangle's `mr` texel blue channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Emission {
    pub color: V,
    pub blue: Option<MapRange>,
}
/// Blender Map Range (Float, Linear): from and to ranges, optional clamp to the to-range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapRange {
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub clamp: bool,
}
impl MapRange {
    pub fn eval(&self, x: f64) -> f64 {
        let [a, b] = self.from;
        let [c, d] = self.to;
        let y = c + (x - a) / (b - a) * (d - c);
        if self.clamp {
            y.clamp(c.min(d), c.max(d))
        } else {
            y
        }
    }
}
/// Binary portal selection from a Radial Tiling segment, scaled radius and Light Path Portal Depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialMix {
    pub center: V,
    pub scale: V,
    pub radius: f64,
    pub sides: f64,
    pub angle: f64,
    pub depth_limit: f64,
    pub repeat: V,
    pub tint: V,
    pub offset: V,
    pub mirror: V,
}

impl RadialMix {
    pub fn alternate(&self, hit: V, depth: usize) -> bool {
        let p = hit - self.center;
        if depth as f64 >= self.depth_limit || (p * self.scale).length() <= self.radius {
            return false;
        }
        // Radial Tiling counts counterclockwise from +X in the rotated XY plane.
        let (sin, cos) = self.angle.sin_cos();
        let y = p.1 * cos - p.2 * sin;
        let turn = y.atan2(p.0) / std::f64::consts::TAU + if y < 0. { 1. } else { 0. };
        (self.sides * turn).floor() as i32 & 1 != 0
    }
}

/// A material that replaces surface shading (`portal`, `image_emission` or `glass` after the color).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Special {
    /// Moves the ray to `mirror * hit + offset` with direction `mirror * direction`, per
    /// component; `mirror` holds axis signs (+1 or -1, all +1 without `mirror`). The
    /// material color is the first tint.
    Portal {
        offset: V,
        mirror: V,
        mix: Option<RadialMix>,
    },
    /// Ends the path with the squared filtered linear texture RGB times
    /// max(floor, bias + scale * diffuse depth), then by each portal gain
    /// (threshold, at or below, above). Hit only, never light sampled.
    ImageEmission {
        scale: f32,
        bias: f32,
        floor: f32,
        gains: [[f32; 3]; 2],
    },
    /// A smooth or GGX dielectric boundary with relative index of refraction `ior`
    /// (inside over outside, by winding). The material color tints reflection and
    /// transmission; with `principled` reflection stays white and transmission
    /// takes the square root of the base color. The remaining Principled weight
    /// uses an opaque dielectric over diffuse, with forward IOR on either side.
    /// `shadow` (Cycles Is Shadow Ray mix with a Transparent BSDF): light-sampling shadow
    /// rays pass through with this tint instead of being blocked. `medium`: the faces
    /// bound the `interior` media, so transmission through them moves a path in or out.
    Glass {
        ior: f32,
        alpha: f32,                // GGX roughness squared, zero for a singular closure
        energy: Option<usize>,     // Multiscatter index into Scene::glass_energy
        transmission: Option<f32>, // None for Glass BSDF
        shadow: Option<V>,
        medium: bool,
        /// Inner first. Each layer has strength/distance/filter width, world-to-noise
        /// scales and detail/roughness/distortion, packed as three xyz frames.
        bumps: [Option<[Frame; 3]>; 2],
    },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecialMaterial {
    pub kind: Special,
    /// Trailing `noshadow`: never occludes light-sampling shadow rays.
    pub no_shadow: bool,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Shape {
    Point,
    Rectangle,
    Ellipse,
    Spot,
}
/// Area lights keep full edges or diameters in u and v and the emitting side in back.
/// Spot lights keep each object axis divided by its squared length in u, v and back
/// (back follows local -Z), so dot products give unscaled local coordinates up to a
/// common factor that makes the longest axis unit length.
#[derive(Clone)]
pub struct Light {
    /// Quadratic Light Falloff smoothing in squared scene units, area lights only.
    pub falloff: f64,
    /// Tangent of the half spread and Cycles' normalization. Zero normalization means unrestricted, zero tangent is collimated.
    pub spread: [f64; 2],
    pub camera_area: bool,
    /// Radiant intensity of a finite point as seen directly by camera rays.
    pub camera_power: V,
    pub blocker: u32,
    pub no_mis: bool,
    /// False for `noshadow` (Cast Shadow off): no shadow ray, nothing occludes or attenuates the light.
    pub shadow: bool,
    /// `max_bounces N`: light sampling skips the light at path vertices after more than N bounces.
    pub max_bounces: usize,
    pub link: u32,
    pub position: V,
    pub power: V,
    pub u: V,
    pub v: V,
    pub back: V,
    pub shape: Shape,
    /// Spot: cosine of half the cone angle.
    pub cone: f64,
    /// Spot: 1 / ((1 - cone) * blend), capped at SPOT_HARD for a hard edge.
    pub smooth: f64,
    /// False for a trailing `novolume`: the light lights surfaces but gives no in-scattering in media.
    pub volume: bool,
    /// Point: radius of the disk that rays leaving glass can hit; 0 is never hit.
    pub radius: f64,
    /// A finite point is a uniformly emitting sphere instead of a disk facing each receiver.
    pub sphere: bool,
    pub diffuse: bool,
    /// False for `noglossy`: rays reflected by glass do not see the light.
    pub glossy: bool,
    /// False for `notransmission`: rays transmitted by glass do not see the light.
    pub transmission: bool,
}
/// Blender Sun in the interchange format. `direction` points from the shaded point toward
/// the source; `angle` in [0, pi] is the full angular diameter and `irradiance` is
/// perpendicular E. A finite disk has uniform radiance E / (pi sin^2(angle / 2)), which camera
/// rays and rays leaving glass see as Cycles does; a zero angle is a delta no ray sees.
#[derive(Clone, Copy)]
pub struct Sun {
    pub shadow: bool,
    pub blocker: u32,
    pub link: u32,
    pub direction: V,
    pub angle: f64,
    pub irradiance: V,
    /// False for `nocamera`: camera rays do not see the disk.
    pub camera: bool,
    pub diffuse: bool,
    /// False for `noglossy`: rays reflected by glass do not see the disk.
    pub glossy: bool,
    /// False for `notransmission`: rays transmitted by glass do not see the disk.
    pub transmission: bool,
    /// False for `novolume`: no in-scattering in media.
    pub volume: bool,
    /// `disc`: the radiance varies over the disk as the Cycles sky Sun does.
    pub disc: Option<SunDisc>,
}
/// Sky Sun profile of a `sun ... disc` record. It multiplies the uniform disk radiance
/// E / (pi sin^2(angle / 2)) toward unit direction d by
/// max(0, bottom + (top - bottom) y) (1 - 0.6 (1 - sqrt(1 - (a / half)^2)))
/// where a is the angle from the axis, half = angle / 2 and
/// y = (elevation(d) - elevation(axis)) / angle + 1/2, with elevation measured from the
/// world XY plane. Directions at or below elevation `horizon` see nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunDisc {
    pub bottom: V,
    pub top: V,
    pub horizon: f64,
}
impl Sun {
    /// RGB factor on the uniform disk radiance toward unit `d` inside the disk.
    pub fn tint(&self, d: V) -> V {
        let Some(disc) = self.disc else {
            return V(1., 1., 1.);
        };
        let elevation = d.2.clamp(-1., 1.).asin();
        if elevation <= disc.horizon {
            return V::ZERO;
        }
        let half = 0.5 * self.angle;
        let chord = d - self.direction;
        let a = 2. * (0.5 * chord.dot(chord).sqrt()).min(1.).asin();
        let x = (a / half).min(1.);
        let limb = 1. - 0.6 * (1. - (1. - x * x).sqrt());
        let y = (elevation - self.direction.2.clamp(-1., 1.).asin()) / self.angle + 0.5;
        (disc.bottom + (disc.top - disc.bottom) * y).map(|c| c.max(0.) * limb)
    }
}
/// The most `sun` records a scene may hold; each takes its own sample dimensions.
pub const MAX_SUNS: usize = 64;
/// A participating medium filling a closed axis-aligned box (`medium` record).
/// Coefficients are per unit length; overlapping media add them. The phase function is
/// Draine(g, alpha), which is Henyey-Greenstein for alpha = 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Medium {
    pub world_to_box: Option<[[f64; 4]; 3]>,
    /// Intersect the extent with these half-spaces, n . position <= offset.
    pub planes: Vec<[f64; 4]>,
    /// Front faces of a volume-only point cloud, in world space.
    pub points: Vec<[f64; 4]>,
    pub cull_point_exits: bool,
    pub exit_priority: bool,
    pub min: V,
    pub max: V,
    pub scatter: V,
    pub absorb: V,
    /// Isotropic emitted radiance per unit length.
    pub emission: V,
    pub g: f64,
    pub alpha: f64,
    /// Optional `interior`: the medium exists only on path segments inside a glass
    /// boundary whose material has `medium`; its box only bounds where it can be.
    pub interior: bool,
    /// A sheet has no far face. Cycles drops its volume on world escape.
    pub open_sheet: bool,
    /// 0 for global, otherwise a one-based bit in the path's active medium set.
    pub boundary: u8,
    pub hidden: u8,
    pub density: Option<crate::medium::Density>,
}
/// Global media and closed glass interiors have independent limits.
pub const MAX_MEDIA: usize = 16;
pub const MAX_INTERIOR_MEDIA: usize = 32;
/// Smoothing factor for a zero blend. Stays finite in float after multiplying by a difference of cosines.
pub const SPOT_HARD: f64 = 1e30;
impl Light {
    pub fn area_power(&self, d2: f64) -> V {
        if self.falloff > 0. {
            self.power * (d2 / (d2 + self.falloff))
        } else {
            self.power
        }
    }

    /// The cone factor seen from the shading point `x`. kernel/light/spot.h applies the
    /// cone only to points outside a sphere light (`d_sq > r_sq`).
    pub fn spot_at(&self, x: V, ray: V) -> f64 {
        let c = self.position - x;
        if self.sphere && self.radius > 0. && c.dot(c) <= self.radius * self.radius {
            1.
        } else {
            self.spot(ray)
        }
    }

    /// Cycles spot_attenuation for a ray leaving the light: smoothstep of the
    /// local cone cosine, without an extra cosine factor.
    pub fn spot(&self, ray: V) -> f64 {
        let local = V(ray.dot(self.u), ray.dot(self.v), ray.dot(self.back));
        let t = (local.2 / local.length() - self.cone) * self.smooth;
        if t.is_nan() || t <= 0. {
            0.
        } else if t >= 1. {
            1.
        } else {
            (3. - 2. * t) * t * t
        }
    }
}
/// `hit_clamp D I uniform|tree` weights each sampled point light as Cycles clamps one
/// selected light sample, at selection probability times the limit. `Uniform` selects with
/// 1/N (light tree off); `Tree` with normalized mean RGB power * max(0, cos) / d^2 before
/// occlusion (light tree on, at most two lights).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointClamp {
    Uniform,
    Tree,
}
#[derive(Default, Clone)]
pub struct Scene {
    pub glow: Option<crate::FogGlow>,
    /// Direct and indirect mean absolute RGB limits per film contribution.
    pub hit_clamp: Option<[f64; 2]>,
    /// Point light selection for hit_clamp; None when absent or both limits are 0.
    pub point_clamp: Option<PointClamp>,
    pub eye: V,
    pub target: V,
    pub up: V,
    pub fov: f64,
    pub ortho_height: Option<f64>,
    /// Camera rays start this far along the view axis, as Cycles Clip Start.
    pub clip_start: f64,
    /// Cycles Clip End: camera rays stop at this camera-space depth (distance for panoramas); 0 is none.
    pub clip_end: f64,
    pub pixel_aspect: Option<f64>,
    pub mirror_x: bool,
    pub projection: u8,
    pub radial: [f64; 4],
    pub stereo: Option<[f64; 4]>,
    pub panorama: Option<[f64; 4]>,
    pub lens: Option<[f64; 2]>,
    pub aperture: Option<[f64; 3]>,
    pub camera_motion: Option<[[V; 3]; 2]>,
    pub transparent_film: bool,
    pub catcher_pass: bool,
    pub pass_alpha_threshold: Option<f32>,
    pub transparent_glass: Option<f32>,
    pub film_exposure: Option<f32>,
    pub pass: crate::Pass,
    /// Perspective lens shift of the image center in fractions of the full frame width and
    /// height, positive toward camera right and up; [0, 0] without a `shift` suffix.
    pub shift: [f64; 2],
    /// Cycles Pixel Jitter, with the deterministic guiding update cadence when true.
    pub pixel_jitter: Option<bool>,
    /// `pixel_jitter ... offset X Y`: Cycles' override_pixel_jitter_sample, one subpixel jitter for
    /// every sample in place of the Halton sequence.
    pub pixel_jitter_offset: Option<[f32; 2]>,
    /// `pixel_filter box|gaussian|blackman_harris WIDTH`: Cycles' importance-sampled pixel filter.
    pub pixel_filter: Option<(PixelFilter, f32)>,
    /// [`filter_table`] of `pixel_filter`, empty without one.
    pub filter_table: Vec<f32>,
    /// Opt into the Cycles 5.3 background Automatic sequence and Box filter.
    pub cycles_box: bool,
    pub tabulated_film: bool,
    pub camera_response: Option<[V; 3]>,
    pub world: V,
    /// Equirectangular map modulated by world RGB, shared with surface textures.
    pub environment: Option<Image>,
    /// Row-major affine transform of world direction before equirectangular projection.
    pub environment_mapping: Option<[[f64; 4]; 3]>,
    /// `poles`: latitude filtering stops at the first and last rows instead of wrapping.
    pub environment_poles: bool,
    /// Baked sky CDF, density per steradian and lower/upper sin(latitude).
    pub sky_distribution: Vec<Frame>,
    /// Nearest repeated image after homogeneous division of the mapped ray.
    pub environment_projective: bool,
    /// World visibility by the event producing the escaping ray.
    pub world_no_camera: bool,
    pub world_no_diffuse: bool,
    pub world_no_glossy: bool,
    pub world_no_transmission: bool,
    pub world_no_volume: bool,
    pub materials: Vec<V>,
    /// Emission programs indexed by domain and analytic light ordinal.
    pub world_program: Option<usize>,
    pub lamp_programs: HashMap<usize, usize>,
    pub sun_programs: HashMap<usize, usize>,
    pub shaders: Vec<Option<crate::shader::Program>>,
    /// Parallel to `materials`; `None` keeps the legacy diffuse BSDF.
    pub principled: Vec<Option<Principled>>,
    pub coats: Vec<crate::coat::Coat>,
    pub glass_energy: Vec<crate::GlassEnergy>,
    /// Parallel to `materials`; `None` emits nothing.
    pub emission: Vec<Option<Emission>>,
    /// Emission Sampling None keeps hit radiance but excludes direct sampling.
    pub unsampled_emission: HashSet<usize>,
    /// Parallel to materials. Exclude this emitter from volume light sampling only.
    pub no_volume: Vec<bool>,
    /// Parallel to `materials`; `None` for ordinary materials.
    pub special: Vec<Option<SpecialMaterial>>,
    /// Parallel to `materials`: a trailing `noshadow` on any material record. Its triangles
    /// never occlude light-sampling shadow rays (Cycles object Ray Visibility > Shadow off).
    pub no_shadow: Vec<bool>,
    pub triangles: Vec<Triangle>,
    pub geometry: geometry::Geometry,
    pub shutter: Option<std::sync::Arc<shutter::Shutter>>,
    pub lights: Vec<Light>,
    pub exclusions: HashMap<i32, u32>,
    pub shadow_hidden: HashSet<i32>,
    pub visibility: HashMap<i32, [u32; 3]>,
    /// `sun` records in file order; empty without Suns.
    pub suns: Vec<Sun>,
    /// Homogeneous box media; empty for scenes without haze.
    pub media: Vec<Medium>,
    /// Additional scattering orders for analytic lights, mesh lights, world and volume emission.
    pub volume_bounces: usize,
    /// Independent straight-through crossings, shared with shadow rays. Defaults to eight.
    pub transparent_bounces: Option<usize>,
    pub transparent_roulette: Option<usize>,
    /// Cycles diffuse, glossy reflection and transmission limits. None leaves only the CLI depth.
    pub surface_bounces: Option<[u32; 3]>,
    /// Cycles Filter Glossy. Omitted in legacy scenes, equivalent to zero.
    pub filter_glossy: Option<f32>,
    /// Allow reflective and refractive glass caustics after a diffuse scatter.
    pub glass_caustics: Option<[bool; 2]>,
    /// The first `outside_media` entries of `media` are global; the rest are `interior`.
    pub outside_media: usize,
    pub boundaries: HashMap<usize, u8>,
    /// Volume-only sheets have no surface event or transparent bounce cost.
    pub volume_sheets: HashMap<usize, u8>,
    pub camera_media: u32,
    /// Closed glass must test actual primary ray origins (lens and shutter).
    pub closed_media: u32,
    pub interior_ior: [f32; MAX_INTERIOR_MEDIA],
    /// Number of ordinary scatters guaranteed before roulette is enabled.
    pub roulette: Option<usize>,
    pub roulette_after_emission: bool,
    pub pixels: std::sync::Arc<Vec<[f32; 3]>>,
    pub normals: Vec<[V; 3]>,
    pub mappings: Vec<Mapping>,
    pub noise_ramps: Vec<[Frame; 6]>,
    pub normal_maps: Vec<NormalMap>,
    pub bumps: Vec<[Frame; 6]>,
    pub screens: Vec<Screen>,
}

// Numeric extraction consumes a decimal prefix, even without a separator.
// Keep a sticky failure so record-specific diagnostics take precedence.
struct Fields<'a> {
    rest: &'a str,
    gpu: bool,
    bad: bool,
}
fn space(c: char) -> bool {
    matches!(c, ' ' | '\t'..='\r')
}
impl<'a> Fields<'a> {
    fn skip(&mut self) {
        self.rest = self.rest.trim_start_matches(space);
    }
    fn word(&mut self) -> &'a str {
        self.skip();
        let n = self.rest.find(space).unwrap_or(self.rest.len());
        let (s, tail) = self.rest.split_at(n);
        self.rest = tail;
        s
    }
    /// A one-based receiver collection becomes a single bit, zero means unrestricted.
    fn link(&mut self) -> u32 {
        if !self.flag("link") {
            return 0;
        }
        let id = self.number();
        if !integer(id, 1., 16.) {
            self.bad = true;
            return 0;
        }
        1 << (id as u32 - 1)
    }
    fn blocker(&mut self) -> u32 {
        if !self.flag("blocker") {
            return 0;
        }
        let id = self.number();
        if !integer(id, 1., 7.) {
            self.bad = true;
            return 0;
        }
        1 << (id as u32 - 1)
    }
    /// Optional `max_bounces N`, N in 0..=1024; absent means every bounce.
    fn max_bounces(&mut self) -> usize {
        if !self.flag("max_bounces") {
            return usize::MAX;
        }
        let n = self.number();
        if !integer(n, 0., 1024.) {
            self.bad = true;
            return 0;
        }
        n as usize
    }
    fn volume(&mut self) -> bool {
        !self.flag("novolume")
    }
    /// Consumes the next word if it is `name`, returning whether it was.
    fn flag(&mut self, name: &str) -> bool {
        let rest = self.rest;
        if self.word() == name {
            return true;
        }
        self.rest = rest;
        false
    }
    fn number(&mut self) -> f64 {
        if self.bad {
            return 0.;
        }
        self.skip();
        let s = self.rest.as_bytes();
        let mut i = usize::from(matches!(s.first(), Some(b'+' | b'-')));
        #[cfg(target_os = "macos")]
        if s[i..].starts_with(b"0x") || s[i..].starts_with(b"0X") {
            let digits = &self.rest[i + 2..];
            let n = digits.bytes().take_while(u8::is_ascii_hexdigit).count();
            if let Ok(v) = u64::from_str_radix(&digits[..n], 16) {
                self.rest = &digits[n..];
                return if s[0] == b'-' { -(v as f64) } else { v as f64 };
            }
        }
        while s.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if s.get(i) == Some(&b'.') {
            i += 1;
            while s.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
        }
        if matches!(s.get(i), Some(b'e' | b'E')) {
            i += 1;
            if matches!(s.get(i), Some(b'+' | b'-')) {
                i += 1;
            }
            while s.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
        }
        let (token, tail) = self.rest.split_at(i);
        self.rest = tail;
        match token.parse::<f64>() {
            Ok(v) if v.is_finite() => {
                #[cfg(target_os = "macos")]
                if v.abs() < f64::MIN_POSITIVE
                    && token
                        .split(['e', 'E'])
                        .next()
                        .unwrap()
                        .contains(['1', '2', '3', '4', '5', '6', '7', '8', '9'])
                {
                    self.bad = true;
                }
                v
            }
            Ok(v) => {
                self.bad = true;
                f64::MAX.copysign(v)
            }
            Err(_) => {
                self.bad = true;
                0.
            }
        }
    }
    fn vec(&mut self) -> V {
        let v = V(self.number(), self.number(), self.number());
        if self.gpu {
            // The device grammar reads positions, colors and lights as float.
            // Reject out-of-range fields before packing them into shader inputs.
            let v = v.map(|x| x as f32 as f64);
            self.bad |= !v.array().into_iter().all(f64::is_finite);
            v
        } else {
            v
        }
    }
    fn triangle(&mut self, material: usize, object: i32) -> Triangle {
        // Device edges are differences of rounded positions. Rounding an
        // edge after subtraction can change visibility on shared seams.
        let (a, b, c) = (self.vec(), self.vec(), self.vec());
        Triangle::from_vertices(a, b, c, material, object, self.gpu)
    }
    fn numbers<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.number())
    }
    fn bounded(&mut self, max: f64, error: &str) -> Result<f32> {
        let v = self.number();
        if self.bad || v.abs() > max {
            return Err(error.into());
        }
        Ok(v as f32)
    }
    fn mapping(&mut self, images: &HashMap<String, Image>, remaining: usize) -> Result<Mapping> {
        let image = *images
            .get(self.word())
            .filter(|_| remaining == 0)
            .ok_or("invalid texture mapping")?;
        let filter = self.word();
        if filter.is_empty() {
            return Err("invalid texture mapping".into());
        }
        let overlay = filter.strip_prefix("overlay_");
        let filter = overlay.unwrap_or(filter);
        let mut m = Mapping::identity(image, filter)?;
        m.uv = self.uv()?;
        let overlay = if overlay.is_some() {
            let [factor, detail, rough] = self.numbers();
            if self.bad
                || !(0. ..=1.).contains(&factor)
                || !integer(detail, 0., 8.)
                || !(0. ..=1.).contains(&rough)
            {
                return Err("invalid overlay parameters".into());
            }
            let mut rows = [[0.; 4]; 3];
            for (row, w) in rows.iter_mut().zip([factor, detail, rough]) {
                for x in &mut row[..3] {
                    *x = self.bounded(1e30, "invalid noise position")?;
                }
                row[3] = w as f32;
            }
            Some(rows)
        } else {
            None
        };
        m.overlay = overlay;
        Ok(m)
    }
    fn uv(&mut self) -> Result<[f32; 6]> {
        let mut uv = [0.; 6];
        for x in &mut uv {
            *x = self.bounded(1e30, "invalid UV")?;
        }
        Ok(uv)
    }
    fn normal_map(&mut self, mapping: Mapping, object: bool) -> Result<NormalMap> {
        if mapping.overlay.is_some() {
            return Err("invalid normal mapping".into());
        }
        let mut value = || self.bounded(1e12, "invalid normal map");
        let mut frame = [[0.; 4]; 9];
        let mut strength = [value()?; 3];
        if object {
            strength[1] = value()?;
            strength[2] = value()?;
        }
        let start = if object { 0 } else { 3 };
        let mut largest = 0f32;
        for (i, row) in frame[..start + 6].iter_mut().enumerate() {
            let (x, y, z) = (value()?, value()?, value()?);
            let v = V::from([x, y, z]);
            let l2 = v.dot(v);
            if l2 == 0. || i < start + 3 && (l2 - 1.).abs() > 1e-3 {
                return Err("invalid normal frame".into());
            }
            let w = if i < start {
                let sign = value()?;
                if sign.abs() != 1. {
                    return Err("invalid tangent sign".into());
                }
                sign
            } else if i < start + 3 {
                strength[i - start]
            } else {
                largest = largest.max(x.abs()).max(y.abs()).max(z.abs());
                0.
            };
            *row = [x, y, z, w];
        }
        let columns = &mut frame[start + 3..start + 6];
        for row in &mut *columns {
            for x in &mut row[..3] {
                *x /= largest;
            }
        }
        let col = |i: usize| {
            let [x, y, z, _] = columns[i];
            V::from([x, y, z])
        };
        if col(0).dot(col(1).cross(col(2))) == 0. {
            return Err("singular normal transform".into());
        }
        Ok(NormalMap {
            mapping,
            object,
            frame,
        })
    }
    fn screen(&mut self) -> Result<Screen> {
        let x = self.numbers::<19>();
        if self.bad
            || x.iter().any(|v| v.abs() > 1e12)
            || !(0. ..=1.).contains(&x[0])
            || x[2].abs() != 1.
            || x[3] <= 0.
            || x[4] as f32 == x[5] as f32
            || !integer(x[8], 0., 1.)
            || x[9] < 0.
            || !integer(x[10], 0., 64.)
            || x[11] < 0.
            || x[11] as f32 >= x[15] as f32
            || x[15] > 1.
        {
            return Err("invalid screen parameters".into());
        }
        let x = x.map(|v| v as f32);
        let four = |i: usize| std::array::from_fn(|k| x[i + k]);
        Ok(Screen {
            factor: x[0],
            offset: x[1],
            sign: x[2],
            length: x[3],
            range: four(4),
            clamp: x[8] != 0.,
            distance: x[9],
            samples: x[10] as u32,
            stops: [four(11), four(15)],
        })
    }
    /// `Er Eg Eb [blue fromMin fromMax toMin toMax clamp]`. The blue form needs a
    /// principled material and a strength that stays nonnegative for blue in [0, 1].
    fn emission(&mut self, principled: bool) -> Option<Emission> {
        let color = self.vec();
        if self.bad || color.smallest() < 0. || color.largest() > 1e12 {
            return None;
        }
        let rest = self.rest;
        if self.word() != "blue" {
            self.rest = rest;
            return Some(Emission { color, blue: None });
        }
        let [a, b, c, d, clamp] = self.numbers();
        let map = MapRange {
            from: [a, b],
            to: [c, d],
            clamp: clamp == 1.,
        };
        if self.bad
            || !principled
            || [a, b, c, d].iter().any(|v| v.abs() > 1e12)
            || (b - a).abs() < 1e-6
            || !integer(clamp, 0., 1.)
            || !(0. ..=1e12).contains(&map.eval(0.))
            || !(0. ..=1e12).contains(&map.eval(1.))
        {
            return None;
        }
        Some(Emission {
            color,
            blue: Some(map),
        })
    }
    fn radial_mix(&mut self) -> Option<RadialMix> {
        // Check exact signs and bounds before conversion to device precision.
        let vector = |[x, y, z]: [f64; 3]| V(x, y, z);
        let center = vector(self.numbers());
        let scale = vector(self.numbers());
        let [radius, sides, angle, depth_limit] = self.numbers();
        let [repeat, tint, offset, mirror] = std::array::from_fn(|_| vector(self.numbers()));
        if self.bad
            || [center, scale, offset]
                .iter()
                .any(|v| v.map(f64::abs).largest() > 1e9)
            || !(0. ..=1e9).contains(&radius)
            || !integer(sides, 3., 1024.)
            || angle.abs() > 1e9
            || !(0. ..=1e9).contains(&depth_limit)
            || [repeat, tint]
                .iter()
                .any(|v| v.smallest() < 0. || v.largest() > 1.)
            || mirror.map(f64::abs) != V::splat(1.)
        {
            return None;
        }
        Some(RadialMix {
            center,
            scale,
            radius,
            sides,
            angle,
            depth_limit,
            repeat,
            tint,
            offset,
            mirror,
        })
    }
    /// The fields after `portal` (with optional `mirror` and `radial_mix`), `image_emission` or `glass`,
    /// with an optional trailing `noshadow`.
    fn special(
        &mut self,
        kind: &str,
        tables: &mut Vec<crate::GlassEnergy>,
    ) -> Option<SpecialMaterial> {
        if kind == "glass" {
            let ior = self.number();
            if self.bad || !(0.1..=10.).contains(&ior) {
                return None;
            }
            let transmission = if self.flag("principled") {
                let w = if self.flag("transmission") {
                    self.number()
                } else {
                    1.
                };
                if self.bad || !(0. ..=1.).contains(&w) {
                    return None;
                }
                Some(w as f32)
            } else {
                None
            };
            let mut energy = None;
            let alpha = if transmission.is_none() && self.flag("roughness") {
                let roughness = self.number();
                if self.bad || !(0. ..=1.).contains(&roughness) {
                    return None;
                }
                let a = (roughness as f32).powi(2);
                // Cycles sets up the albedo even for singular directions,
                // before the almost-specular cutoff and Filter Glossy.
                if self.flag("multiscatter") && roughness > 0. {
                    energy = push(
                        tables,
                        crate::GlassEnergy::new(roughness as f32, ior as f32),
                    );
                }
                if a * a <= 2e-10 { 0. } else { a }
            } else {
                0.
            };
            let rest = self.rest;
            let shadow = if self.word() == "shadow" {
                let tint = self.vec();
                if self.bad || !(tint.smallest() >= 0. && tint.largest() <= 1.) {
                    return None;
                }
                Some(tint)
            } else {
                self.rest = rest;
                None
            };
            let rest = self.rest;
            let medium = self.word() == "medium";
            if !medium {
                self.rest = rest;
            }
            let mut bumps = [None; 2];
            for layer in &mut bumps {
                if !self.flag("world_bump") {
                    break;
                }
                let x = self.numbers::<9>();
                if self.bad
                    || x.iter().any(|v| v.abs() > 1e12)
                    || x[0] as f32 <= 0.
                    || x[2] as f32 <= 0.
                    || !(0. ..=8.).contains(&x[6])
                    || !(0. ..=1.).contains(&x[7])
                {
                    return None;
                }
                let x = x.map(|v| v as f32);
                *layer = Some(std::array::from_fn(|i| {
                    [x[3 * i], x[3 * i + 1], x[3 * i + 2], 0.]
                }));
            }
            return Some(SpecialMaterial {
                kind: Special::Glass {
                    ior: ior as f32,
                    alpha,
                    energy,
                    transmission,
                    shadow,
                    medium,
                    bumps,
                },
                no_shadow: self.no_shadow(),
            });
        }
        let x: [f64; 3] = self.numbers();
        if self.bad {
            return None;
        }
        let kind = if kind == "portal" {
            if x.iter().any(|v| v.abs() > 1e9) {
                return None;
            }
            // Optional `mirror sx sy sz`, each exactly +1 or -1.
            let rest = self.rest;
            let mirror = if self.word() == "mirror" {
                let m: [f64; 3] = self.numbers();
                if self.bad || m.iter().any(|v| v.abs() != 1.) {
                    return None;
                }
                V(m[0], m[1], m[2])
            } else {
                self.rest = rest;
                V::splat(1.)
            };
            let rest = self.rest;
            let mix = if self.word() == "radial_mix" {
                Some(self.radial_mix()?)
            } else {
                self.rest = rest;
                None
            };
            Special::Portal {
                offset: V(x[0], x[1], x[2]),
                mirror,
                mix,
            }
        } else {
            let [scale, bias, floor] = x;
            if scale.abs() > 1e9 || !(0. ..=1e9).contains(&bias) || !(0. ..=1e9).contains(&floor) {
                return None;
            }
            let mut gains = [[0., 1., 1.]; 2];
            for gain in &mut gains {
                let rest = self.rest;
                if self.word() != "portal_gain" {
                    self.rest = rest;
                    break;
                }
                let [threshold, low, high]: [f64; 3] = self.numbers();
                if self.bad
                    || threshold.abs() > 1e9
                    || !(0. ..=1e9).contains(&low)
                    || !(0. ..=1e9).contains(&high)
                {
                    return None;
                }
                *gain = [threshold as f32, low as f32, high as f32];
            }
            Special::ImageEmission {
                gains,
                scale: scale as f32,
                bias: bias as f32,
                floor: floor as f32,
            }
        };
        Some(SpecialMaterial {
            kind,
            no_shadow: self.no_shadow(),
        })
    }
    /// Consumes an optional `noshadow` word.
    fn no_shadow(&mut self) -> bool {
        let rest = self.rest;
        let no_shadow = self.word() == "noshadow";
        if !no_shadow {
            self.rest = rest;
        }
        no_shadow
    }
    fn bump(&mut self) -> Option<[Frame; 6]> {
        let x = self.numbers::<23>();
        if self.bad
            || x[0] <= 0.
            || x[0] > 1e12
            || x[1].abs() > 1e12
            || x[2] <= 0.
            || x[2] > 1e30
            || !(0. ..=8.).contains(&x[3])
            || !(0. ..=1.).contains(&x[4])
            || x[5..].iter().any(|v| v.abs() > 1e30)
        {
            return None;
        }
        let x = x.map(|v| v as f32);
        Some(std::array::from_fn(|i| {
            [
                x[5 + i * 3],
                x[6 + i * 3],
                x[7 + i * 3],
                if i < 5 { x[i] } else { 0. },
            ]
        }))
    }
}
fn integer(v: f64, lo: f64, hi: f64) -> bool {
    (lo..=hi).contains(&v) && v.fract() == 0.
}
fn push<T>(items: &mut Vec<T>, v: T) -> Option<usize> {
    items.push(v);
    Some(items.len() - 1)
}

/// Largest accepted |camera shift| in frame widths or heights.
pub const SHIFT_LIMIT: f64 = 1e6;

#[derive(Default)]
struct Parser {
    asset: Option<(String, usize)>,
    scene: Scene,
    materials: HashMap<String, usize>,
    field: Option<crate::shader::Builder>,
    medium_copies: usize,
    copy_faces: usize,
    shaders: HashMap<usize, crate::shader::Builder>,
    images: HashMap<String, Image>,
    width: usize,
    remaining: usize,
    camera: bool,
    volume_bounces_seen: bool,
    boundaries: Vec<(usize, usize, bool)>,
    closed: Vec<bool>,
    sheets: Vec<bool>,
    object: i32,
    gpu: bool,
}
impl Parser {
    fn header(&mut self, f: &mut Fields) -> Result<()> {
        let name = if self.remaining > 0 { "" } else { f.word() };
        let [w, h] = f.numbers();
        let color = f.word();
        if self.remaining > 0
            || f.bad
            || !matches!(color, "linear" | "srgb")
            || !integer(w, 1., 16777216.)
            || !integer(h, 1., 16777216.)
            || self.scene.pixels.len() as f64 + w * h > i32::MAX as f64
            || self.images.contains_key(name)
        {
            return Err(format!("invalid texture {name}"));
        }
        self.width = w as usize;
        self.remaining = h as usize;
        self.images.insert(
            name.into(),
            Image {
                offset: self.scene.pixels.len(),
                width: self.width,
                height: self.remaining,
                srgb: color == "srgb",
            },
        );
        Ok(())
    }
    fn row(&mut self, f: &mut Fields, runs: bool) -> Result<()> {
        let hex = f.word().as_bytes();
        // A run is a nonzero 16-bit count and one ordinary RGB texel.
        // Bound expansion before appending any pixels from each run.
        let stride = if runs { 28 } else { 24 };
        if self.remaining == 0
            || !hex.len().is_multiple_of(stride)
            || hex.len() / stride > self.width
            || (runs && self.width > 65535)
        {
            return Err("invalid texture row".into());
        }
        let mut left = self.width;
        for entry in hex.chunks_exact(stride) {
            let (count, pixel) = if runs {
                let mut n = 0usize;
                for &b in &entry[..4] {
                    n = n * 16 + (b as char).to_digit(16).ok_or("invalid texture run")? as usize;
                }
                (n, &entry[4..])
            } else {
                (1, entry)
            };
            if count == 0 || count > left {
                return Err("invalid texture run length".into());
            }
            left -= count;
            let mut rgb = [0.; 3];
            for (c, bytes) in rgb.iter_mut().zip(pixel.as_chunks::<8>().0) {
                let mut bits = 0;
                for &b in bytes {
                    bits = bits * 16 + (b as char).to_digit(16).ok_or("invalid texture hex")?;
                }
                *c = f32::from_bits(bits);
                if !(0. ..=1.).contains(c) {
                    return Err("invalid texture color".into());
                }
            }
            std::sync::Arc::make_mut(&mut self.scene.pixels)
                .extend(std::iter::repeat_n(rgb, count));
        }
        if left != 0 {
            return Err("invalid texture row".into());
        }
        self.remaining -= 1;
        Ok(())
    }
    // Plain triangle runs have no side tables. Parse in order into disjoint
    // slots. A suffix or invalid field falls back to the full record grammar.
    fn triangles(&mut self, lines: &[&str], ln: usize) -> Result<()> {
        if lines.len() >= 4096 {
            let start = self.scene.triangles.len();
            let object = self.object;
            let materials = &self.materials;
            let special = &self.scene.special;
            let triangles = &mut self.scene.triangles;
            let fallback = std::sync::atomic::AtomicBool::new(false);
            triangles.par_extend(lines.par_iter().map(|line| {
                let mut f = Fields {
                    rest: &line[4..],
                    gpu: false,
                    bad: false,
                };
                let material = materials.get(f.word());
                let tri = f.triangle(material.copied().unwrap_or_default(), object);
                f.skip();
                // Image emitters need a uv suffix: the record grammar reports it.
                let needs_uv = material.is_some_and(|&m| {
                    special[m].is_some_and(|sp| matches!(sp.kind, Special::ImageEmission { .. }))
                });
                if material.is_none()
                    || needs_uv
                    || f.bad
                    || !f.rest.is_empty()
                    || tri.normal == V::ZERO
                {
                    fallback.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                tri
            }));
            if !fallback.into_inner() {
                return Ok(());
            }
            triangles.truncate(start);
        }
        for (i, line) in lines.iter().enumerate() {
            self.record(line, ln + i + 1)?;
        }
        Ok(())
    }
    fn record(&mut self, line: &str, ln: usize) -> Result<()> {
        let mut f = Fields {
            gpu: self.gpu,
            rest: line.split_once('#').map_or(line, |x| x.0),
            bad: false,
        };
        let kind = f.word();
        let error = |s: &str| format!("line {ln}: {s}");
        if self.asset.is_some()
            && !matches!(
                kind,
                "" | "tri" | "strand" | "sphere" | "splat" | "patch" | "endasset"
            )
        {
            return Err(error("expected asset geometry or endasset"));
        }
        let s = &mut self.scene;
        match kind {
            "asset" | "endasset" | "instance" | "strand" | "sphere" | "splat" | "patch" => {
                self.geometry_record(kind, &mut f).map_err(|e| error(&e))?;
            }
            "" => return Ok(()),
            "camera" if !self.camera => {
                s.eye = f.vec();
                s.target = f.vec();
                s.up = f.vec();
                s.fov = f.number();
                // `shift` needs a separator: the fov prefix of `40shift` is not a field.
                if f.rest.starts_with(space) && f.flag("shift") {
                    let shift: [f64; 2] = f.numbers();
                    // The bound keeps the packed f32 center ray finite for every valid fov and aspect.
                    if f.bad
                        || shift
                            .iter()
                            .any(|v| !v.abs().is_finite() || v.abs() > SHIFT_LIMIT)
                    {
                        return Err(error("invalid camera shift"));
                    }
                    // -0 compares equal to 0: such a shift is no shift.
                    s.shift = shift.map(|v| v + 0.);
                }
                if f.rest.starts_with(space) && f.flag("pixel_jitter") {
                    s.pixel_jitter = Some(f.flag("guided"));
                    if f.rest.starts_with(space) && f.flag("offset") {
                        let offset: [f64; 2] = f.numbers();
                        if f.bad || offset.iter().any(|v| !v.is_finite() || v.abs() > 1000.) {
                            return Err(error("invalid pixel jitter offset"));
                        }
                        s.pixel_jitter_offset = Some(offset.map(|v| (v + 0.) as f32));
                    }
                }
                self.camera = true;
            }
            "camera_response" if s.camera_response.is_none() => {
                let terms = [f.vec(), f.vec(), f.vec()];
                let [bias, du, dv] = terms;
                for corner in [bias, bias + du, bias + dv, bias + du + dv] {
                    if !corner.array().iter().all(|v| (0.0..=1e6).contains(v)) {
                        return Err(error(
                            "camera_response outside the finite nonnegative range",
                        ));
                    }
                }
                s.camera_response = Some(terms);
            }
            "sampler" => {
                let mode = f.word();
                if s.cycles_box
                    || s.tabulated_film
                    || !matches!(mode, "cycles_5_3_box" | "tabulated_film")
                    || !f.word().is_empty()
                {
                    return Err(error(
                        "expected one sampler cycles_5_3_box or tabulated_film",
                    ));
                }
                s.cycles_box = mode == "cycles_5_3_box";
                s.tabulated_film = mode == "tabulated_film";
            }
            "pixel_aspect" if s.pixel_aspect.is_none() => {
                let ratio = f.number();
                if !(0.001..=1000.).contains(&ratio) {
                    return Err(error("invalid pixel aspect ratio"));
                }
                s.pixel_aspect = Some(ratio);
            }
            "orthographic" if s.ortho_height.is_none() && s.panorama.is_none() => {
                let height = f.number();
                if !(1e-9..=1e12).contains(&height) {
                    return Err(error("invalid orthographic height"));
                }
                s.ortho_height = Some(height);
            }
            "clip_start" if s.clip_start == 0. => {
                let near = f.number();
                if !(near > 0. && near <= 1e12) {
                    return Err(error("invalid clip start"));
                }
                s.clip_start = near;
            }
            "clip_end" if s.clip_end == 0. => {
                let far = f.number();
                if !(far > 0. && far <= 1e30) {
                    return Err(error("invalid clip end"));
                }
                s.clip_end = far;
            }
            "stereo" if s.stereo.is_none() => {
                let [offset, distance, start, end] = f.numbers();
                if distance < 0. || start > end || (start < 0. && [start, end] != [-1., -1.]) {
                    return Err(error("invalid stereo convergence or pole merge"));
                }
                s.stereo = Some([offset, distance, start, end]);
            }
            "mirror_x" if !s.mirror_x => s.mirror_x = true,
            mode @ ("cube_cross" | "mirrorball" | "equisolid" | "fisheye_polynomial"
            | "fisheye" | "equiangular" | "cylindrical")
                if s.ortho_height.is_none() && s.panorama.is_none() =>
            {
                let (kind, bounds) = match mode {
                    "fisheye" => {
                        let fov = f.number();
                        if !(0.0 < fov && fov <= 360.) {
                            return Err(error("invalid fisheye angle"));
                        }
                        (3, [fov.to_radians(), 0., 0., 0.])
                    }
                    "cube_cross" => {
                        let scale = f.number();
                        if !(scale > 0. && scale <= 1000.) {
                            return Err(error("invalid cube cross scale"));
                        }
                        (9, [scale, 0., 0., 0.])
                    }
                    "mirrorball" => (6, [std::f64::consts::PI * 2., 2., 2., 0.5]),
                    "equisolid" | "fisheye_polynomial" => {
                        let [angle, width, height, k] = f.numbers();
                        if !(angle > 0. && angle <= 360. && width > 0. && height > 0.) {
                            return Err(error("invalid fisheye sensor or angle"));
                        }
                        let kind = if mode == "equisolid" {
                            if k <= 0. {
                                return Err(error("invalid equisolid lens"));
                            }
                            7
                        } else {
                            s.radial = f.numbers();
                            8
                        };
                        (kind, [angle.to_radians(), width, height, k])
                    }
                    "equiangular" => (4, [0.; 4]),
                    _ => {
                        let [l, r, b, t] = f.numbers();
                        if !(l < r && b < t && l >= -360. && r <= 360. && b >= -1e6 && t <= 1e6) {
                            return Err(error("invalid cylinder bounds"));
                        }
                        (5, [l.to_radians(), r.to_radians(), b, t])
                    }
                };
                s.projection = kind;
                s.panorama = Some(bounds);
            }
            "panorama" if s.ortho_height.is_none() && s.panorama.is_none() => {
                let bounds = f.numbers();
                let [left, right, bottom, top] = bounds;
                if !(left < right
                    && bottom < top
                    && left >= -360.
                    && right <= 360.
                    && bottom >= -90.
                    && top <= 90.)
                {
                    return Err(error("invalid panorama bounds"));
                }
                s.panorama = Some(bounds.map(f64::to_radians));
            }
            "lens" if s.lens.is_none() => {
                let lens = f.numbers();
                if lens.iter().any(|v| !(1e-9..=1e12).contains(v)) {
                    return Err(error("invalid lens"));
                }
                if f.flag("aperture") {
                    let shape = f.numbers();
                    let [blades, rotation, ratio] = shape;
                    // Cycles treats fewer than three blades as a circular aperture.
                    if !(blades == 0. || integer(blades, 1., 64.))
                        || rotation.abs() > 1e4
                        || !(0.01..=100.).contains(&ratio)
                    {
                        return Err(error("invalid aperture"));
                    }
                    s.aperture = Some(shape);
                }
                s.lens = Some(lens);
            }
            "camera_motion" if s.camera_motion.is_none() => {
                let poses = std::array::from_fn(|_| std::array::from_fn(|_| f.vec()));
                for [_, d, u] in poses {
                    if d.cross(u).length() < 1e-10
                        || d.map(f64::abs).largest() > 1e12
                        || u.map(f64::abs).largest() > 1e12
                    {
                        return Err(error("invalid camera motion"));
                    }
                }
                s.camera_motion = Some(poses);
            }
            "film_exposure" if s.film_exposure.is_none() => {
                let gain = f.number();
                if !(0.0..=4294967296.0).contains(&gain) {
                    return Err(error("invalid film exposure"));
                }
                s.film_exposure = Some(gain as f32);
            }
            "shadow_catcher_pass" if !s.catcher_pass => s.catcher_pass = true,
            "pass_alpha_threshold" if s.pass_alpha_threshold.is_none() => {
                let value = f.number();
                if f.bad || !(0.0..=1.0).contains(&value) {
                    return Err(error("invalid pass alpha threshold"));
                }
                s.pass_alpha_threshold = Some(value as f32);
            }
            "transparent_glass" if s.transparent_glass.is_none() => {
                let rough = f.number();
                if !(0.0..=1.0).contains(&rough) {
                    return Err(error("invalid transparent glass roughness"));
                }
                s.transparent_glass = Some(rough as f32);
            }
            "film_transparent" if !s.transparent_film => s.transparent_film = true,
            "hit_clamp" if s.hit_clamp.is_none() => {
                let limits: [f64; 2] = f.numbers();
                if f.bad || limits.iter().any(|v| !(0.0..=1e12).contains(v)) {
                    return Err(error("invalid hit clamp"));
                }
                s.hit_clamp = Some(limits);
                let select = if f.flag("uniform") {
                    Some(PointClamp::Uniform)
                } else if f.flag("tree") {
                    Some(PointClamp::Tree)
                } else {
                    None
                };
                // Explicit 0 0 keeps the unclamped path whatever the suffix.
                s.point_clamp = select.filter(|_| limits != [0., 0.]);
            }
            "world" => {
                s.world = f.vec();
                s.world_no_camera = f.flag("nocamera");
                s.world_no_diffuse = f.flag("nodiffuse");
                s.world_no_glossy = f.flag("noglossy");
                s.world_no_transmission = f.flag("notransmission");
                s.world_no_volume = f.flag("novolume");
                s.environment = if f.flag("environment") {
                    let image = self.images.get(f.word()).filter(|_| self.remaining == 0);
                    Some(*image.ok_or_else(|| error("invalid environment texture"))?)
                } else {
                    None
                };
                s.environment_mapping = if s.environment.is_some() && f.flag("mapping") {
                    let rows: [[f64; 4]; 3] = std::array::from_fn(|_| f.numbers());
                    // Bound the transformed vector and its squared length in device floats.
                    if f.bad || rows.iter().flatten().any(|v| v.abs() > 1e12) {
                        return Err(error("invalid environment mapping"));
                    }
                    let identity = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
                    (rows != identity).then_some(rows)
                } else {
                    None
                };
                s.environment_poles = s.environment.is_some() && f.flag("poles");
                s.environment_projective =
                    s.environment.is_some() && !s.environment_poles && f.flag("projective");
                if self.gpu && s.world.smallest() < 0. {
                    return Err("negative background".into());
                }
            }
            "object" => {
                let id = f.number();
                if f.bad || !integer(id, -1., i32::MAX as f64) {
                    return Err(error("invalid object"));
                }
                self.object = id as i32;
                if f.flag("exclude") {
                    let mask = f.number();
                    if id < 0.
                        || f.bad
                        || !integer(mask, 1., 65535.)
                        || s.exclusions.insert(self.object, mask as u32).is_some()
                    {
                        return Err(error("invalid object light exclusions"));
                    }
                }
                let mask = if f.flag("unblock") {
                    let value = f.number();
                    if !integer(value, 1., 127.) {
                        return Err(error("invalid shadow mask"));
                    }
                    value as u32
                } else {
                    0
                };
                let emitter = f.blocker();
                // Ray types that pass through the object: 1 camera, 2 diffuse, 4 glossy, 8 transmission, 64 volume.
                let mut hidden = 0;
                for (bit, name) in ["nocamera", "nodiffuse", "noglossy", "notransmission"]
                    .into_iter()
                    .enumerate()
                {
                    hidden |= u32::from(f.flag(name)) << bit;
                }
                hidden |= u32::from(f.flag("novolume")) << 6;
                // High bits are film roles, independent of ray visibility.
                hidden |= u32::from(f.flag("shadow_catcher")) << 4;
                hidden |= u32::from(f.flag("holdout")) << 5;
                hidden |= u32::from(f.flag("noraycast")) << 7;
                if [mask, emitter, hidden] != [0; 3] {
                    if id < 0.
                        || s.visibility
                            .insert(self.object, [mask, emitter, hidden])
                            .is_some()
                    {
                        return Err(error("invalid object visibility"));
                    }
                    s.exclusions.entry(self.object).or_default();
                }
            }
            "tex" => self.header(&mut f)?,
            "row" => self.row(&mut f, false)?,
            "row_rle" => self.row(&mut f, true)?,
            "volume_node" => {
                let (id, op) = (f.word(), f.word());
                let args: Vec<_> = f.rest.split_ascii_whitespace().take(20).collect();
                return self
                    .field
                    .get_or_insert_with(crate::shader::Builder::volume)
                    .node(id, op, &args, |name| {
                        self.images
                            .get(name)
                            .copied()
                            .filter(|_| self.remaining == 0)
                    })
                    .map_err(|e| error(&e));
            }
            "shade" => {
                let domain = f.word();
                let name = f.word();
                let &m = self
                    .materials
                    .get(name)
                    .ok_or_else(|| error("unknown shader material"))?;
                let old = match domain {
                    "world" => s.world_program.replace(m),
                    "lamp" if !s.lights.is_empty() => s.lamp_programs.insert(s.lights.len() - 1, m),
                    "sun" if !s.suns.is_empty() => s.sun_programs.insert(s.suns.len() - 1, m),
                    _ => return Err(error("missing shader target")),
                };
                if old.is_some() {
                    return Err(error("duplicate shader target"));
                }
            }
            "node" | "bind" => {
                let name = f.word();
                let invalid = |reason: &str| error(&format!("shader {name}: {reason}"));
                let &m = self
                    .materials
                    .get(name)
                    .ok_or_else(|| invalid("unknown material"))?;
                if s.special[m].is_some() {
                    return Err(invalid("unsupported special material"));
                }
                let shader = self.shaders.entry(m).or_default();
                let (id, op) = (f.word(), f.word());
                if kind == "node" {
                    // Allow a mode plus 18 operands and one extra to reject trailing data.
                    let args: Vec<_> = f.rest.split_ascii_whitespace().take(20).collect();
                    return shader
                        .node(id, op, &args, |name| {
                            self.images
                                .get(name)
                                .copied()
                                .filter(|_| self.remaining == 0)
                        })
                        .map_err(|e| invalid(&e));
                }
                if !f.word().is_empty() {
                    return Err(invalid("trailing data on binding"));
                }
                return shader
                    .bind(id, op, s.principled[m].is_some())
                    .map_err(|e| invalid(&e));
            }
            "mat" => {
                let name = f.word();
                let c = f.vec();
                if c.smallest() < 0.
                    || c.largest() > 1.
                    || self
                        .materials
                        .insert(name.into(), s.materials.len())
                        .is_some()
                {
                    return Err(format!("invalid material {name}"));
                }
                let mut word = f.word();
                if matches!(word, "portal" | "image_emission" | "glass") {
                    let special = f
                        .special(word, &mut s.glass_energy)
                        .filter(|sp| {
                            !matches!(sp.kind, Special::ImageEmission { .. }) || c == V::ZERO
                        })
                        .ok_or_else(|| format!("line {ln}: invalid {word} material {name}"))?;
                    s.materials.push(c);
                    s.principled.push(None);
                    s.emission.push(None);
                    s.no_volume.push(false);
                    s.no_shadow.push(special.no_shadow);
                    s.special.push(Some(special));
                } else {
                    let principled = if word == "principled" {
                        let [m, r] = f.numbers();
                        if f.bad || !(0. ..=1.).contains(&m) || !(0. ..=1.).contains(&r) {
                            return Err(format!("invalid principled material {name}"));
                        }
                        word = f.word();
                        let multiscatter = word == "multiscatter";
                        if multiscatter {
                            word = f.word();
                        }
                        let mut coat = None;
                        if word == "coat" {
                            let [weight, rough, ior, red, green, blue] = f.numbers();
                            if f.bad
                                || !(1. ..=1000.).contains(&ior)
                                || ![weight, rough, red, green, blue]
                                    .iter()
                                    .all(|v| (0. ..=1.).contains(v))
                            {
                                return Err(format!("invalid coat for principled material {name}"));
                            }
                            let no_specular = f.flag("nospecular");
                            word = f.word();
                            // A triangle may replace even a zero constant with a texture.
                            if weight > 0. || word != "emission" {
                                if word == "emission" {
                                    return Err(format!(
                                        "unsupported coat on emitting material {name}"
                                    ));
                                }
                                coat = Some(s.coats.len());
                                s.coats.push(crate::coat::Coat::new(
                                    weight,
                                    rough,
                                    ior,
                                    V(red, green, blue),
                                    no_specular,
                                ));
                            }
                        }
                        if !matches!(word, "" | "emission" | "noshadow") {
                            return Err(format!("invalid principled material {name}"));
                        }
                        Some(Principled {
                            metallic: m as f32,
                            roughness: r as f32,
                            multiscatter,
                            coat,
                        })
                    } else {
                        None
                    };
                    // A trailing `noshadow` ends the record, after any principled or emission fields.
                    let mut no_shadow = word == "noshadow";
                    let mut no_volume = false;
                    let emission = match word {
                        "" | "noshadow" => None,
                        "emission" => {
                            let e = f.emission(principled.is_some()).ok_or_else(|| {
                                format!("line {ln}: invalid emission for material {name}")
                            })?;
                            if f.flag("nomis") {
                                s.unsampled_emission.insert(s.materials.len());
                            }
                            no_volume = !f.volume();
                            no_shadow = f.no_shadow();
                            Some(e)
                        }
                        _ => return Err(error("trailing data")),
                    };
                    s.materials.push(c);
                    s.principled.push(principled);
                    s.emission.push(emission);
                    s.no_volume.push(no_volume);
                    s.no_shadow.push(no_shadow);
                    s.special.push(None);
                }
            }
            "tri" => {
                let name = f.word();
                let material = *self
                    .materials
                    .get(name)
                    .ok_or_else(|| format!("line {ln}: unknown material {name}"))?;
                let mut t = f.triangle(material, self.object);
                let special = s.special[material];
                while !f.bad {
                    let marker = f.word();
                    match marker {
                        "" => break,
                        // Specials take only smooth normals (ignored except on glass) and,
                        // except glass, a plain UV mapping.
                        _ if special.is_some_and(|sp| {
                            !matches!(marker, "n" | "uv")
                                || marker == "uv" && matches!(sp.kind, Special::Glass { .. })
                        }) =>
                        {
                            return Err(error("invalid suffix on special material"));
                        }
                        "graph_attr" if t.graph_attrs.len() < 8 => {
                            let mut attr = [[0.; 4]; 3];
                            for value in attr.iter_mut().flatten() {
                                *value = f
                                    .bounded(1e30, "invalid shader attribute")
                                    .map_err(|e| error(&e))?;
                            }
                            t.graph_attrs.push(attr);
                        }
                        "graph_uv" if t.graph_uv.is_none() => {
                            t.graph_uv = Some(f.uv().map_err(|e| error(&e))?);
                        }
                        "bump" => {
                            t.bump =
                                push(&mut s.bumps, f.bump().ok_or_else(|| error("invalid bump"))?);
                            break;
                        }
                        _ if t.normal_map.is_some() => return Err(error("trailing data")),
                        "coat_weight" | "coat_roughness" => {
                            let Some(i) = s.principled[material].and_then(|p| p.coat) else {
                                return Err(error(
                                    "coat mapping requires a coated principled material",
                                ));
                            };
                            let slot = usize::from(marker == "coat_roughness");
                            if t.coat_maps[slot].is_some() || t.coat_maps[1].is_some() {
                                return Err(error("duplicate or out-of-order coat mapping"));
                            }
                            let channel = match f.word() {
                                "red" => CoatChannel::Red,
                                "green" => CoatChannel::Green,
                                "blue" => CoatChannel::Blue,
                                "luma" => CoatChannel::Luma,
                                _ => return Err(error("invalid coat channel")),
                            };
                            let m = f.mapping(&self.images, self.remaining)?;
                            if m.overlay.is_some() {
                                return Err(error("invalid coat mapping"));
                            }
                            if slot == 1 {
                                s.coats[i].enable_roughness_map();
                            }
                            t.coat_maps[slot] = Some((s.mappings.len(), channel));
                            s.mappings.push(m);
                        }
                        _ if t.coat_maps.iter().any(Option::is_some)
                            && !matches!(marker, "normal" | "object_normal") =>
                        {
                            return Err(error("invalid suffix after coat mapping"));
                        }
                        "n" if t.smooth.is_none()
                            && t.mapping.is_none()
                            && t.noise_ramp.is_none()
                            && t.mr.is_none() =>
                        {
                            let mut normals = [V::ZERO; 3];
                            for v in &mut normals {
                                let q = f.vec();
                                let l = q.dot(q);
                                if f.bad || l <= 0. || !l.is_finite() {
                                    return Err(error("invalid normal"));
                                }
                                *v = if self.gpu { q } else { q.unit() };
                            }
                            t.smooth = push(&mut s.normals, normals);
                        }
                        "noise_ramp"
                            if t.mapping.is_none() && t.noise_ramp.is_none() && t.mr.is_none() =>
                        {
                            let x = f.numbers::<19>();
                            if f.bad
                                || !(0. ..=8.).contains(&x[0])
                                || !(0. ..=1.).contains(&x[1])
                                || x[2] < 0.
                                || x[6] > 1.
                                || x[2] as f32 >= x[6] as f32
                                || x[3..6]
                                    .iter()
                                    .chain(&x[7..10])
                                    .any(|&c| !(0. ..=1e12).contains(&c))
                                || x[10..].iter().any(|v| v.abs() > 1e30)
                            {
                                return Err(error("invalid noise_ramp"));
                            }
                            // First three frames carry noise settings and two linear RGB stops.
                            // Flag 8 selects procedural color instead of a UV image on devices.
                            let x = x.map(|v| v as f32);
                            t.noise_ramp = push(
                                &mut s.noise_ramps,
                                [
                                    [x[0], x[1], 0., 0.],
                                    [x[3], x[4], x[5], 8.],
                                    [x[7], x[8], x[9], 0.],
                                    [x[10], x[11], x[12], x[2]],
                                    [x[13], x[14], x[15], x[6]],
                                    [x[16], x[17], x[18], 0.],
                                ],
                            );
                        }
                        "uv" if t.mapping.is_none() && t.noise_ramp.is_none() && t.mr.is_none() => {
                            let m = f.mapping(&self.images, self.remaining)?;
                            if special.is_some() && m.overlay.is_some() {
                                return Err(error("invalid suffix on special material"));
                            }
                            t.mapping = push(&mut s.mappings, m)
                        }
                        "screen" if t.mapping.is_some() && t.screen.is_none() && t.mr.is_none() => {
                            t.screen = push(&mut s.screens, f.screen()?)
                        }
                        "mr" if t.mr.is_none() => {
                            if s.principled[material].is_none() {
                                return Err(error("mr requires a principled material"));
                            }
                            let mut m = f.mapping(&self.images, self.remaining)?;
                            if m.overlay.is_some() {
                                return Err(error("invalid mr mapping"));
                            }
                            // Non-color data: never decode sRGB.
                            m.image.srgb = false;
                            t.mr = push(&mut s.mappings, m);
                        }
                        "normal" | "object_normal" => {
                            let m = f.mapping(&self.images, self.remaining)?;
                            t.normal_map = push(
                                &mut s.normal_maps,
                                f.normal_map(m, marker == "object_normal")?,
                            );
                        }
                        _ => return Err(error("trailing data")),
                    }
                }
                if !f.bad
                    && t.mapping.is_none()
                    && special.is_some_and(|sp| matches!(sp.kind, Special::ImageEmission { .. }))
                {
                    return Err(error("image_emission requires a uv mapping"));
                }
                if self.gpu || t.normal != V::ZERO {
                    s.triangles.push(t);
                }
            }
            "sun" => {
                let direction = f.vec();
                let angle = f.number();
                let irradiance = f.vec();
                let disc = f.flag("disc").then(|| SunDisc {
                    bottom: f.vec(),
                    top: f.vec(),
                    horizon: f.number(),
                });
                // Fixed order: [nocamera] [nodiffuse] [noglossy] [notransmission] [novolume].
                let camera = !f.flag("nocamera");
                let diffuse = !f.flag("nodiffuse");
                let glossy = !f.flag("noglossy");
                let transmission = !f.flag("notransmission");
                let volume = f.volume();
                let length = direction.length();
                if f.bad
                    || !length.is_finite()
                    || length == 0.
                    || !(0. ..=std::f64::consts::PI).contains(&angle)
                    || irradiance.smallest() < 0.
                    || !irradiance.largest().is_finite()
                    || disc.is_some_and(|d| {
                        angle == 0.
                            || !(d.bottom.smallest().min(d.top.smallest()) >= -1e12
                                && d.bottom.largest().max(d.top.largest()) <= 1e12)
                            || !(-2. ..=2.).contains(&d.horizon)
                    })
                {
                    return Err(error("invalid sun"));
                }
                if s.suns.len() == MAX_SUNS {
                    return Err(error("too many suns"));
                }
                s.suns.push(Sun {
                    link: f.link(),
                    blocker: f.blocker(),
                    shadow: !f.flag("noshadow"),
                    direction: direction * length.recip(),
                    angle,
                    irradiance,
                    camera,
                    diffuse,
                    glossy,
                    transmission,
                    volume,
                    disc,
                });
            }
            "point" | "area" | "ellipse" => {
                let position = f.vec();
                let (shape, u, v) = match kind {
                    "area" => (Shape::Rectangle, f.vec(), f.vec()),
                    "ellipse" => (Shape::Ellipse, f.vec(), f.vec()),
                    _ => (Shape::Point, V::ZERO, V::ZERO),
                };
                let power = f.vec();
                let back = u.cross(v);
                if shape != Shape::Point && (back.dot(back) == 0. || !back.dot(back).is_finite()) {
                    return Err("invalid area light".into());
                }
                // Fixed order: [radius R] (point only) [nodiffuse] [noglossy] [notransmission] [novolume].
                let radius = if shape == Shape::Point && f.flag("radius") {
                    let r = f.number();
                    if f.bad || !(0. ..=1e9).contains(&r) {
                        return Err(error("invalid point radius"));
                    }
                    r
                } else {
                    0.
                };
                let sphere = radius > 0. && f.flag("sphere");
                let camera_power = if radius > 0. && f.flag("camera_power") {
                    let rgb = f.vec();
                    if f.bad || rgb.smallest() < 0. {
                        return Err(error("invalid point camera power"));
                    }
                    rgb
                } else {
                    V::ZERO
                };
                let falloff = if shape != Shape::Point && f.flag("falloff") {
                    let value = f.number();
                    if f.bad || !(0. ..=1e30).contains(&value) {
                        return Err(error("invalid area light falloff"));
                    }
                    value
                } else {
                    0.
                };
                let spread = if shape != Shape::Point && f.flag("spread") {
                    let half = 0.5 * f.number();
                    if f.bad || (half != 0. && !(1e-6..std::f64::consts::FRAC_PI_2).contains(&half))
                    {
                        return Err(error("invalid area spread"));
                    }
                    let tangent = half.tan();
                    [
                        tangent,
                        if half == 0. {
                            1.
                        } else if half > 0.05 {
                            (tangent - half).recip()
                        } else {
                            3. / half.powi(3)
                        },
                    ]
                } else {
                    [0.; 2]
                };
                let camera_area = shape != Shape::Point && f.flag("camera");
                let diffuse = !f.flag("nodiffuse");
                let glossy = !f.flag("noglossy");
                let transmission = !f.flag("notransmission");
                s.lights.push(Light {
                    camera_area,
                    spread,
                    falloff,
                    camera_power,
                    position,
                    power,
                    u,
                    v,
                    back: back.unit(),
                    shape,
                    cone: 0.,
                    smooth: 0.,
                    volume: f.volume(),
                    link: f.link(),
                    blocker: f.blocker(),
                    no_mis: f.flag("nomis"),
                    shadow: !f.flag("noshadow"),
                    max_bounces: f.max_bounces(),
                    radius,
                    sphere,
                    diffuse,
                    glossy,
                    transmission,
                });
            }
            "glass_caustics" => {
                let mut flags = [false; 2];
                for flag in &mut flags {
                    *flag = match f.word() {
                        "0" => false,
                        "1" => true,
                        _ => return Err(error("invalid glass caustics")),
                    };
                }
                if s.glass_caustics.is_some() || !f.word().is_empty() {
                    return Err(error("invalid glass caustics"));
                }
                s.glass_caustics = Some(flags);
            }
            "filter_glossy" => {
                let value = f
                    .word()
                    .parse::<f64>()
                    .map_err(|_| error("invalid filter glossy"))?;
                if !(0.0..=10.0).contains(&value)
                    || s.filter_glossy.is_some()
                    || !f.word().is_empty()
                {
                    return Err(error("invalid filter glossy"));
                }
                s.filter_glossy = Some(value as f32);
            }
            "boundary" => {
                let invalid = || error("invalid medium boundary");
                let &m = self.materials.get(f.word()).ok_or_else(invalid)?;
                let slot = f.word().parse::<usize>().map_err(|_| invalid())?;
                self.sheets.push(f.flag("sheet"));
                self.closed.push(f.flag("closed"));
                let camera = f.flag("camera");
                if !(1..=MAX_INTERIOR_MEDIA).contains(&slot)
                    || self
                        .boundaries
                        .iter()
                        .any(|&(mat, id, _)| mat == m || id == slot)
                    || !f.word().is_empty()
                {
                    return Err(invalid());
                }
                self.boundaries.push((m, slot, camera));
            }
            "roulette" => {
                let token = f.word();
                let n = token
                    .parse::<usize>()
                    .map_err(|_| error("invalid roulette"))?;
                s.roulette_after_emission = f.flag("after_emission");
                if s.roulette.is_some()
                    || token.starts_with('+')
                    || n > 1024
                    || !f.word().is_empty()
                {
                    return Err(error("invalid roulette"));
                }
                s.roulette = Some(n);
            }
            "transparent_roulette" => {
                let n = f
                    .word()
                    .parse::<usize>()
                    .map_err(|_| error("invalid transparent roulette"))?;
                if s.transparent_roulette.is_some() || n > 1024 || !f.word().is_empty() {
                    return Err(error("invalid transparent roulette"));
                }
                s.transparent_roulette = Some(n);
            }
            "transparent_bounces" => {
                let token = f.word();
                let n = token
                    .parse::<usize>()
                    .map_err(|_| error("invalid transparent bounces"))?;
                if s.transparent_bounces.is_some()
                    || token.starts_with('+')
                    || n > 1024
                    || !f.word().is_empty()
                {
                    return Err(error("invalid transparent bounces"));
                }
                s.transparent_bounces = Some(n);
            }
            "surface_bounces" => {
                let mut limits = [0; 3];
                for limit in &mut limits {
                    let token = f.word();
                    *limit = token
                        .parse::<u32>()
                        .map_err(|_| error("invalid surface bounces"))?;
                    if token.starts_with('+') || *limit > 1024 {
                        return Err(error("invalid surface bounces"));
                    }
                }
                if s.surface_bounces.is_some() || !f.word().is_empty() {
                    return Err(error("invalid surface bounces"));
                }
                s.surface_bounces = Some(limits);
            }
            "volume_bounces" => {
                let token = f.word();
                let n = token
                    .parse::<usize>()
                    .map_err(|_| error("invalid volume bounces"))?;
                if self.volume_bounces_seen
                    || token.starts_with('+')
                    || n > 1024
                    || !f.word().is_empty()
                {
                    return Err(error("invalid volume bounces"));
                }
                self.volume_bounces_seen = true;
                s.volume_bounces = n;
            }
            "medium" => {
                let x: [f64; 14] = f.numbers();
                let (min, max) = (V(x[0], x[1], x[2]), V(x[3], x[4], x[5]));
                let (scatter, absorb) = (V(x[6], x[7], x[8]), V(x[9], x[10], x[11]));
                let [g, alpha] = [x[12], x[13]];
                let interior = f.flag("interior");
                let open_sheet = interior && f.flag("open");
                let emission = if f.flag("emission") { f.vec() } else { V::ZERO };
                if f.bad
                    || (0..3).any(|k| x[k] >= x[k + 3])
                    || x[..6].iter().any(|c| c.abs() > 1e30)
                    || x[6..12]
                        .iter()
                        .chain(&emission.array())
                        .any(|c| !(0. ..=1e12).contains(c))
                    || g.abs() > 0.999
                    || !(0. ..=1e6).contains(&alpha)
                {
                    return Err(error("invalid medium"));
                }
                if interior {
                    if s.media.len() - s.outside_media == MAX_INTERIOR_MEDIA {
                        return Err(error("too many interior media"));
                    }
                } else {
                    if s.outside_media - self.medium_copies == MAX_MEDIA {
                        return Err(error("too many media"));
                    }
                    s.outside_media += 1;
                }
                let density = if f.flag("noise_density") {
                    let p = f.numbers::<17>().map(|v| v as f32);
                    if f.bad
                        || interior
                        || emission != V::ZERO
                        || p.iter().any(|v| !v.is_finite() || v.abs() > 1e12)
                        || !(0. ..=8.).contains(&p[3])
                        || !(0. ..=1.).contains(&p[4])
                        || p[6] == p[7]
                        || p[13] == p[14]
                        || [8, 9, 15, 16].iter().any(|&i| !(0. ..=1.).contains(&p[i]))
                        || (0..3).any(|k| (x[k + 3] as f32 - x[k] as f32) < 1e-20)
                    {
                        return Err(error("invalid noise_density"));
                    }
                    Some(crate::medium::Density::new(p))
                } else if f.flag("sparse_density") {
                    let dims = f.numbers::<3>();
                    let n = f.number();
                    if interior
                        || f.bad
                        || dims.iter().any(|&v| !integer(v, 2., 1024.))
                        || !integer(n, 1., 4_194_304.)
                        || (0..3).any(|k| x[k + 3] as f32 - (x[k] as f32) < 1e-20)
                    {
                        return Err(error("invalid sparse_density"));
                    }
                    let shape = dims.map(|v| v as usize);
                    let size = shape.iter().product::<usize>();
                    let (mut indices, mut values) = (Vec::new(), Vec::new());
                    let mut sum = 0.;
                    for _ in 0..n as usize {
                        let [index, value] = f.numbers();
                        if f.bad
                            || !integer(index, 0., (size - 1) as f64)
                            || indices.last().is_some_and(|&j| index <= j as f64)
                            || !(0. ..=1e12).contains(&value)
                        {
                            return Err(error("invalid sparse_density sample"));
                        }
                        indices.push(index as u32);
                        values.push(value as f32);
                        sum += value;
                    }
                    Some(crate::medium::Density {
                        coefficients: vec![],
                        indices,
                        values,
                        shape,
                        mean: sum / size as f64,
                        shell: vec![],
                        partitioned: false,
                    })
                } else if f.flag("shell") {
                    let count = f.number();
                    if interior || !integer(count, 4., 262144.) {
                        return Err(error("invalid medium shell"));
                    }
                    let (min, max) = if f.gpu {
                        (min.map(|v| v as f32 as f64), max.map(|v| v as f32 as f64))
                    } else {
                        (min, max)
                    };
                    let partitioned = f.flag("partitioned");
                    let mut shell = Vec::new();
                    for _ in 0..count as usize {
                        let (v, b, c) = (f.vec(), f.vec(), f.vec());
                        if f.bad
                            || [v, b, c]
                                .into_iter()
                                .any(|p| (p - min).smallest() < 0. || (max - p).smallest() < 0.)
                            || (b - v).cross(c - v).length() == 0.
                        {
                            return Err(error("invalid medium shell triangle"));
                        }
                        shell.push([v, b - v, c - v]);
                    }
                    Some(crate::medium::Density {
                        coefficients: vec![],
                        shell,
                        partitioned,
                        indices: vec![],
                        values: vec![],
                        shape: [2; 3],
                        mean: 1.,
                    })
                } else {
                    None
                };
                let transform = if f.flag("transform") {
                    if interior || density.as_ref().is_some_and(|g| g.indices.is_empty()) {
                        return Err(error("transform requires global box or sparse density"));
                    }
                    Some(geometry::read_transform(&mut f).map_err(|e| error(&e))?)
                } else {
                    None
                };
                let world_to_box = transform.map(|t| t.inverse());
                let mut planes = Vec::new();
                if f.flag("hull") {
                    let count = f.number();
                    if interior
                        || density.is_some()
                        || world_to_box.is_some()
                        || !integer(count, 1., 256.)
                    {
                        return Err(error("invalid medium hull"));
                    }
                    for _ in 0..count as usize {
                        let [a, b, c, h] = f.numbers();
                        let len = V(a, b, c).length();
                        if f.bad || !(1e-12..=1e12).contains(&len) || (h / len).abs() > 1e15 {
                            return Err(error("invalid medium plane"));
                        }
                        planes.push([a / len, b / len, c / len, h / len]);
                    }
                }
                let mut points = Vec::new();
                if f.flag("points") {
                    let count = f.number();
                    if interior
                        || density.is_some()
                        || world_to_box.is_some()
                        || !planes.is_empty()
                        || !integer(count, 1., 1_048_576.)
                    {
                        return Err(error("invalid medium points"));
                    }
                    for _ in 0..count as usize {
                        let [x, y, z, radius] = f.numbers();
                        if f.bad
                            || !(0. < radius && radius <= 1e9)
                            || [x, y, z].iter().any(|c| !c.is_finite() || c.abs() > 1e15)
                        {
                            return Err(error("invalid medium point"));
                        }
                        points.push([x, y, z, radius]);
                    }
                }
                let cull_point_exits = !points.is_empty() && f.flag("cull_exits");
                let hidden = if f.flag("hidden") {
                    let mask = f.number();
                    if !integer(mask, 0., 63.) || interior {
                        return Err(error("invalid medium visibility"));
                    }
                    mask as u8
                } else {
                    0
                };
                let mut m = Medium {
                    open_sheet,
                    hidden,
                    planes,
                    points,
                    cull_point_exits,
                    exit_priority: false,
                    boundary: u8::from(interior && !open_sheet),
                    world_to_box,
                    density,
                    min,
                    max,
                    scatter,
                    absorb,
                    emission,
                    g,
                    alpha,
                    interior,
                };
                if f.flag("field") {
                    if !m.points.is_empty() {
                        return Err(error("field on medium points"));
                    }
                    let graph = self
                        .field
                        .take()
                        .ok_or_else(|| error("missing volume_node"))?;
                    field::compile(&mut f, &mut m, graph, transform, &s.pixels)
                        .map_err(|e| error(&e))?;
                } else if f.flag("placements") {
                    let count = f.number();
                    let faces = m.density.as_ref().map_or(0, |g| g.shell.len());
                    if faces == 0 || !integer(count, 1., 1024.) || transform.is_some() || interior {
                        return Err(error("invalid shell placements"));
                    }
                    let copies = count as usize - 1;
                    self.medium_copies += copies;
                    self.copy_faces += copies * faces;
                    if self.medium_copies > 1024 || self.copy_faces > 1_048_576 {
                        return Err(error("too many shell placements"));
                    }
                    s.outside_media += copies;
                    for i in 0..=copies {
                        m.world_to_box = Some(
                            geometry::read_transform(&mut f)
                                .map_err(|e| error(&e))?
                                .inverse(),
                        );
                        if i < copies {
                            s.media.push(m.clone());
                        }
                    }
                }
                if open_sheet && m.density.is_none() && m.emission != V::ZERO {
                    return Err(error("open glass requires constant absorption"));
                }
                s.media.push(m);
            }
            "volume_exit_priority" => {
                let Some(m) = s.media.last_mut() else {
                    return Err(error("missing volume box"));
                };
                if m.exit_priority
                    || m.interior
                    || m.world_to_box.is_some()
                    || m.density.is_some()
                    || !m.points.is_empty()
                    || !m.planes.is_empty()
                {
                    return Err(error("expected a homogeneous volume box"));
                }
                m.exit_priority = true;
            }
            "spot" => {
                let position = f.vec();
                let axes = [f.vec(), f.vec(), f.vec()].map(|a| a * a.dot(a).recip());
                // Only the direction of the local ray matters. A common scale keeps
                // float dot products and their squares in range on the devices.
                let big = axes.iter().map(|a| a.length()).fold(0., f64::max);
                let axes = axes.map(|a| a * big.recip());
                let [angle, blend] = f.numbers();
                let power = f.vec();
                let radius = if f.flag("radius") { f.number() } else { 0. };
                if !(0. ..=1e9).contains(&radius) {
                    return Err(error("invalid spot radius"));
                }
                let sphere = radius > 0. && f.flag("sphere");
                // Cycles shows a spot light of nonzero radius to camera rays, masked by its cone.
                let camera = radius > 0. && f.flag("camera");
                let det = axes[0].cross(axes[1]).dot(axes[2]);
                if f.bad
                    || !(angle > 0. && angle <= 180. && (0. ..=1.).contains(&blend))
                    || det.is_nan()
                    || det.abs() < 1e-12
                {
                    return Err(error("invalid spot light"));
                }
                let cone = (angle.to_radians() * 0.5).cos();
                let smooth = ((1. - cone) * blend).recip().min(SPOT_HARD);
                s.lights.push(Light {
                    position,
                    power,
                    camera_power: if camera { power } else { V::ZERO },
                    u: axes[0],
                    v: axes[1],
                    back: axes[2],
                    shape: Shape::Spot,
                    spread: [0.; 2],
                    camera_area: false,
                    falloff: 0.,
                    cone,
                    smooth,
                    diffuse: !f.flag("nodiffuse"),
                    glossy: !f.flag("noglossy"),
                    transmission: !f.flag("notransmission"),
                    volume: f.volume(),
                    link: f.link(),
                    blocker: f.blocker(),
                    no_mis: f.flag("nomis"),
                    shadow: !f.flag("noshadow"),
                    max_bounces: f.max_bounces(),
                    radius,
                    sphere,
                });
            }
            "pixel_filter" if s.pixel_filter.is_none() => {
                let kind = match f.word() {
                    "box" => PixelFilter::Box,
                    "gaussian" => PixelFilter::Gaussian,
                    "blackman_harris" => PixelFilter::BlackmanHarris,
                    _ => return Err(error("invalid pixel filter")),
                };
                let width = f.number();
                // Blender limits Filter Width to 0.01..10 pixels.
                if f.bad || !(0.01..=10.).contains(&width) {
                    return Err(error("invalid pixel filter"));
                }
                s.pixel_filter = Some((kind, width as f32));
                s.filter_table = filter_table(kind, width as f32);
            }
            // Guarded single-use records reach here only when repeated.
            "camera"
            | "pixel_filter"
            | "clip_start"
            | "clip_end"
            | "pixel_aspect"
            | "mirror_x"
            | "camera_motion"
            | "film_exposure"
            | "shadow_catcher_pass"
            | "pass_alpha_threshold"
            | "transparent_glass"
            | "film_transparent"
            | "hit_clamp" => {
                return Err(format!("line {ln}: duplicate {kind} record"));
            }
            _ => return Err(format!("line {ln}: unknown record {kind}")),
        }
        if f.bad {
            return Err(format!("line {ln}: malformed {kind}"));
        }
        if !f.word().is_empty() {
            return Err(error("trailing data"));
        }
        Ok(())
    }
}
/// The Cycles Film pixel filter types (scene/film.cpp).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PixelFilter {
    Box,
    Gaussian,
    BlackmanHarris,
}
/// FILTER_TABLE_SIZE in kernel/types.h.
pub const FILTER_TABLE_SIZE: usize = 1024;
/// scene/film.cpp filter_table with util/math_cdf.h: the symmetric inverse CDF of the separable filter,
/// in float32 as Cycles builds it. Entry i is the raster offset, in [0.5 - w/2, 0.5 + w/2], of draw
/// i / (size - 1).
pub fn filter_table(kind: PixelFilter, width: f32) -> Vec<f32> {
    let width = match kind {
        PixelFilter::Box => width,
        PixelFilter::Gaussian => width * 3.,
        PixelFilter::BlackmanHarris => width * 2.,
    };
    let function = |v: f32| -> f32 {
        match kind {
            PixelFilter::Box => 1.,
            PixelFilter::Gaussian => {
                let v = v * (6. / width);
                (-2. * v * v).exp()
            }
            PixelFilter::BlackmanHarris => {
                let v = std::f32::consts::TAU * (v / width + 0.5);
                0.35875 - 0.48829 * v.cos() + 0.14128 * (2. * v).cos() - 0.01168 * (3. * v).cos()
            }
        }
    };
    let range = width * 0.5;
    // util_cdf_evaluate(FILTER_TABLE_SIZE - 1, 0, width / 2, ...)
    let resolution = FILTER_TABLE_SIZE - 1;
    let mut cdf = vec![0f32; resolution + 1];
    for i in 0..resolution {
        let x = range * i as f32 / (resolution - 1) as f32;
        cdf[i + 1] = cdf[i] + function(x).abs();
    }
    let fac = if cdf[resolution] == 0. {
        0.
    } else {
        1. / cdf[resolution]
    };
    for c in &mut cdf {
        *c *= fac;
    }
    cdf[resolution] = 1.;
    // util_cdf_invert(FILTER_TABLE_SIZE, ..., make_symmetric = true)
    let size = FILTER_TABLE_SIZE;
    let mut table = vec![0f32; size];
    let half = (size - 1) / 2;
    for i in 0..=half {
        let x = i as f32 / half as f32;
        let mut index = cdf.partition_point(|&c| c <= x);
        let t = if index < cdf.len() - 1 {
            (x - cdf[index]) / (cdf[index + 1] - cdf[index])
        } else {
            index = cdf.len() - 1;
            0.
        };
        let y = ((index as f32 + t) / (size - 1) as f32) * (2. * range);
        table[half + i] = 0.5 * (1. + y);
        table[half - i] = 0.5 * (1. - y);
    }
    table
}
/// kernel/util/lookup_table.h lookup_table_read on a filter table.
pub fn filter_offset(table: &[f32], u: f32) -> f32 {
    let x = u.clamp(0., 1.) * (table.len() - 1) as f32;
    let index = (x as usize).min(table.len() - 1);
    let next = (index + 1).min(table.len() - 1);
    let t = x - index as f32;
    if t == 0. {
        table[index]
    } else {
        (1. - t) * table[index] + t * table[next]
    }
}
/// Bottom-up raster offsets shared by every pixel in a Cycles Pixel Jitter update.
/// The first render update starts at Halton index 2. With deterministic path
/// guiding, the next update covers samples 1..=4, then 5..=8, etc. Without
/// guiding, approximate a single batch after the initial sample.
/// The raster offset of a Pixel Jitter sample: minus Cycles' jitter (scene/integrator.cpp), either
/// the fixed custom jitter or the Halton sequence on its update schedule.
pub fn pixel_offset(sample: u32, guided: bool, custom: Option<[f32; 2]>) -> [f32; 2] {
    if let Some([x, y]) = custom {
        return [-x + 0., -y + 0.];
    }
    fn radical_inverse(mut n: u32, base: u32) -> f32 {
        let (mut a, mut b) = (0, 1);
        while n > 0 {
            a = a * base + n % base;
            b *= base;
            n /= base;
        }
        a as f32 / b as f32
    }
    let index = 2 + if guided {
        sample.div_ceil(4)
    } else {
        sample.min(1)
    };
    [
        0.5 - radical_inverse(index, 2),
        0.5 - radical_inverse(index, 3),
    ]
}

impl Scene {
    /// An opaque BSDF sample can compete with a light sample only when
    /// both strategies encounter the same blockers and visibility classes.
    pub fn local_light_mis(&self) -> bool {
        !self.lights.iter().any(|l| l.no_mis || l.blocker != 0)
            && self.lights.iter().any(|l| {
                l.diffuse
                    && l.glossy
                    && (l.radius > 0. || matches!(l.shape, Shape::Rectangle | Shape::Ellipse))
            })
            && self.shadow_hidden.is_empty()
            && !self.no_shadow.contains(&true)
            && !self.shaders.iter().flatten().any(|s| s.binds_transparent())
            && !self.special.iter().flatten().any(|sp| {
                matches!(
                    sp.kind,
                    Special::Glass {
                        shadow: Some(_),
                        ..
                    }
                )
            })
    }

    /// A finite, powered Sun can be seen along a chain of delta bounces.
    /// Preserve legacy GGX sampling when no such disk is present.
    pub fn has_sun_disk(&self) -> bool {
        self.suns
            .iter()
            .any(|s| s.angle > 0. && s.irradiance != V::ZERO)
    }

    pub fn load(path: &Path, gpu: bool) -> Result<Self> {
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("blend"))
        {
            return blend::load(path, gpu)
                .map_err(|e| format!("cannot import {}: {e}", path.display()));
        }
        let file = File::open(path).map_err(|_| format!("cannot open scene {}", path.display()))?;
        let large = !gpu
            && file
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() >= 1 << 20);
        let mut reader = BufReader::with_capacity(if large { 2 << 20 } else { 65536 }, file);
        let mut p = Parser {
            object: -1,
            gpu,
            ..Default::default()
        };
        let mut block = String::new();
        let mut ln = 0;
        let read_error = |_| format!("cannot read scene {}", path.display());
        loop {
            block.clear();
            if reader.read_line(&mut block).map_err(read_error)? == 0 {
                break;
            }
            if ln == 0 && block.starts_with("shutter ") {
                return shutter::load(&block, reader, gpu);
            }
            if large {
                // Complete lines from this buffer only. A split record stays in
                // the reader for the next read_line, including UTF-8 boundaries.
                let bytes = reader.buffer();
                if let Some(end) = bytes.iter().rposition(|&b| b == b'\n') {
                    block.push_str(
                        std::str::from_utf8(&bytes[..=end])
                            .map_err(|_| format!("cannot read scene {}", path.display()))?,
                    );
                    reader.consume(end + 1);
                }
            }
            let mut lines = block.lines().peekable();
            while let Some(line) = lines.next() {
                ln += 1;
                p.record(line, ln)?;
                if large
                    && line.starts_with("tri ")
                    && lines.peek().is_some_and(|s| s.starts_with("tri "))
                {
                    let mut batch = Vec::new();
                    while let Some(row) = lines.next_if(|s| s.starts_with("tri ")) {
                        batch.push(row);
                    }
                    p.triangles(&batch, ln)?;
                    ln += batch.len();
                }
            }
        }
        Self::finish(p)
    }

    fn finish(p: Parser) -> Result<Self> {
        if let Some((name, _)) = p.asset {
            return Err(format!("unterminated asset {name}"));
        }
        if p.field.is_some() {
            return Err("unbound volume_node".into());
        }
        let mut s = p.scene;
        if (s.cycles_box || s.tabulated_film) && s.pixel_jitter.is_some() {
            return Err("sampler conflicts with pixel_jitter".into());
        }
        for &m in s
            .world_program
            .iter()
            .chain(s.lamp_programs.values())
            .chain(s.sun_programs.values())
        {
            if !p.shaders.contains_key(&m) {
                return Err("missing radiance program".into());
            }
        }
        s.shaders.resize_with(s.materials.len(), || None);
        if !p.shaders.is_empty() {
            let mut names = vec![""; s.materials.len()];
            for (name, &m) in &p.materials {
                names[m] = name;
            }
            for (m, builder) in p.shaders {
                let shader = builder
                    .finish()
                    .map_err(|e| format!("shader {}: {e}", names[m]))?;
                if shader.binds_emission() {
                    if s.principled[m].is_some_and(|p| p.coat.is_some()) {
                        return Err(format!(
                            "shader {}: emission binding conflicts with coat",
                            names[m]
                        ));
                    }
                    let emission = s.emission[m].get_or_insert(Emission {
                        color: V(1., 1., 1.),
                        blue: None,
                    });
                    if emission.blue.is_some() {
                        return Err(format!(
                            "shader {}: emission binding conflicts with blue mapping",
                            names[m]
                        ));
                    }
                }
                s.shaders[m] = Some(shader);
            }
            for &m in s
                .world_program
                .iter()
                .chain(s.lamp_programs.values())
                .chain(s.sun_programs.values())
            {
                if !s.shaders[m].as_ref().is_some_and(|p| p.radiance_only()) {
                    return Err("expected emission-only shader for world or lamp".into());
                }
            }
            crate::shader::raycast::attach(&mut s)?;
            for t in &s.triangles {
                let Some(shader) = &s.shaders[t.material] else {
                    continue;
                };
                if shader.binds_base()
                    && (t.mapping.is_some() || t.noise_ramp.is_some() || t.screen.is_some())
                    || shader.binds_mr() && t.mr.is_some()
                    || shader.binds_normal() && (t.normal_map.is_some() || t.bump.is_some())
                {
                    return Err(format!(
                        "shader {}: binding conflicts with triangle mapping",
                        names[t.material]
                    ));
                }
            }
        }
        if p.remaining != 0 {
            return Err("incomplete texture".into());
        }
        if !p.camera || s.fov <= 0. || s.fov >= 180. {
            return Err("missing or invalid camera".into());
        }
        if s.world.smallest() < 0. {
            return Err("negative background".into());
        }
        if s.lights.iter().any(|l| l.power.smallest() < 0.) {
            return Err("negative intensity".into());
        }
        if let Some(select) = s.point_clamp {
            // Analytic selection only: one or more positive zero-radius points lighting opaque
            // Lambert surfaces (smooth glass before them allowed) with nothing else emitting.
            let points = s
                .lights
                .iter()
                .all(|l| l.shape == Shape::Point && l.radius == 0. && l.power.largest() > 0.);
            let emissive = s.emission.iter().any(Option::is_some)
                || s.special
                    .iter()
                    .flatten()
                    .any(|sp| matches!(sp.kind, Special::ImageEmission { .. }));
            let mapped = s.triangles.iter().any(|t| {
                t.normal_map.is_some()
                    || t.bump.is_some()
                    || s.shaders[t.material]
                        .as_ref()
                        .is_some_and(|shader| shader.binds_normal())
            });
            if !points
                || s.lights.is_empty()
                || emissive
                || mapped
                || !s.media.is_empty()
                || s.world != V::ZERO
                || s.principled.iter().any(Option::is_some)
                || select == PointClamp::Tree && s.lights.len() > 2
            {
                return Err(
                    "hit_clamp uniform or tree needs one or more positive zero-radius \
                            point lights (at most two for tree), Lambert surfaces without normal \
                            maps or bump, no emission, media or principled materials and a black \
                            world"
                        .into(),
                );
            }
        }
        // Stable order makes boundary IDs independent of interleaved globals.
        s.media.sort_by_key(|m| m.interior);
        // Bit zero is shared by legacy, unbound interiors. It becomes available
        // for individual assignment when all 32 interiors are explicitly bound.
        for (index, (material, ordinal, camera)) in p.boundaries.into_iter().enumerate() {
            if p.sheets[index] {
                if !s.shaders[material]
                    .as_ref()
                    .is_some_and(|shader| shader.is_sheet_surface())
                {
                    return Err("volume sheet requires a transparent surface".into());
                }
            } else if !matches!(
                s.special[material].map(|v| v.kind),
                Some(Special::Glass { medium: true, .. })
            ) && !s.shaders[material].as_ref().is_some_and(|s| s.has_medium())
            {
                return Err("invalid medium boundary: material lacks a medium closure".into());
            }
            let m = s
                .media
                .get_mut(s.outside_media + ordinal - 1)
                .ok_or("invalid medium boundary: missing interior")?;
            let slot = ((index + 1) % MAX_INTERIOR_MEDIA + 1) as u8;
            if m.open_sheet && (p.closed[index] || camera) {
                return Err("open glass cannot enclose the camera or use a closed boundary".into());
            }
            if p.sheets[index] {
                if !m.open_sheet {
                    return Err("volume sheet requires an open interior".into());
                }
                s.volume_sheets.insert(material, slot);
            } else if m.open_sheet && m.density.is_none() && m.scatter != V::ZERO {
                return Err("open glass requires constant absorption".into());
            }
            m.boundary = slot;
            s.boundaries.insert(material, slot);
            if p.closed[index] {
                s.closed_media |= 1 << (slot - 1);
                if let Some(Special::Glass { ior, .. }) = s.special[material].map(|v| v.kind) {
                    s.interior_ior[slot as usize - 1] = ior;
                }
            }
            if camera {
                s.camera_media |= 1 << (slot - 1);
            }
        }
        if s.media.iter().any(|m| m.open_sheet && m.boundary == 0) {
            return Err("open glass requires a named boundary".into());
        }
        // A nonlinear hit clamp would clip the proposal weight itself.
        // Keep cosine continuation whenever either path limit is active.
        if s.environment_poles
            && s.hit_clamp.is_none_or(|limits| limits == [0., 0.])
            && s.environment_mapping.is_none()
            && !s.world_no_diffuse
            && let Some(im) = s.environment
        {
            s.sky_distribution = sampling::sky_distribution(&s.pixels, im, s.world);
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAMERA: &str = "camera 0 0 5 0 0 0 0 1 0 40\n";

    fn load(lights: &str, gpu: bool) -> Result<Scene> {
        let path = std::env::temp_dir().join(format!(
            "br-spot-{}-{:?}.br",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, format!("{CAMERA}{lights}\n")).unwrap();
        let scene = Scene::load(&path, gpu);
        std::fs::remove_file(&path).unwrap();
        scene
    }

    fn spot(record: &str) -> Light {
        let mut s = load(record, false).unwrap_or_else(|e| panic!("{record}: {e}"));
        assert_eq!(s.lights.len(), 1);
        s.lights.pop().unwrap()
    }

    // Unit spot at the origin aiming down -Z: 60 degree cone, blend 0.25.
    const DOWN: &str = "spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 0.25 1 2 3";

    fn ray(theta_degrees: f64, phi_degrees: f64) -> V {
        let (t, p) = (theta_degrees.to_radians(), phi_degrees.to_radians());
        V(t.sin() * p.cos(), t.sin() * p.sin(), -t.cos())
    }

    #[test]
    fn parses_spot_fields() {
        let l = spot(DOWN);
        assert!(l.shape == Shape::Spot);
        assert_eq!(l.power, V(1., 2., 3.));
        assert!((l.cone - 30f64.to_radians().cos()).abs() < 1e-15);
        assert!((l.smooth - 1. / ((1. - l.cone) * 0.25)).abs() < 1e-9);
        assert_eq!(l.back, V(0., 0., -1.));
    }

    #[test]
    fn tiny_and_huge_scales_keep_unit_axes() {
        for k in ["1e-30", "1e30"] {
            let l = spot(&format!("spot 0 0 0 {k} 0 0 0 {k} 0 0 0 -{k} 60 0 1 1 1"));
            assert!((l.u.length().max(l.v.length()).max(l.back.length()) - 1.).abs() < 1e-15);
            assert_eq!(l.spot(ray(29.9, 10.)), 1.);
            assert_eq!(l.spot(ray(30.1, 10.)), 0.);
        }
    }

    #[test]
    fn smoothstep_cone_without_extra_cosine() {
        let l = spot(DOWN);
        assert_eq!(l.spot(ray(0., 0.)), 1.);
        // The blend region spans cosines in (cone, cone + 0.25 (1 - cone)).
        let inner = (l.cone + 0.25 * (1. - l.cone)).acos().to_degrees();
        assert_eq!(l.spot(ray(inner - 0.01, 40.)), 1.);
        assert_eq!(l.spot(ray(30.01, 0.)), 0.);
        assert_eq!(l.spot(ray(120., 0.)), 0.);
        let mid = (l.cone + 0.125 * (1. - l.cone)).acos().to_degrees();
        assert!((l.spot(ray(mid, 70.)) - 0.5).abs() < 1e-12);
        // Rotationally symmetric for uniform scale, and independent of ray length.
        assert!((l.spot(ray(28., 0.)) - l.spot(ray(28., 200.) * 7.)).abs() < 1e-12);
    }

    #[test]
    fn zero_blend_is_a_hard_edge() {
        let l = spot("spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 0 1 1 1");
        assert_eq!(l.smooth, SPOT_HARD);
        assert_eq!(l.spot(ray(29.99, 0.)), 1.);
        assert_eq!(l.spot(ray(30.01, 0.)), 0.);
        assert_eq!(l.spot(ray(30.01, 0.) * 1e-3), 0.);
    }

    #[test]
    fn nonuniform_scale_stretches_the_cone() {
        // Local X scaled by 2 widens the cone along world X only, as in Cycles.
        let l = spot("spot 0 0 0 2 0 0 0 1 0 0 0 -1 60 0 1 1 1");
        let edge = (2. * 30f64.to_radians().tan()).atan().to_degrees();
        assert_eq!(l.spot(ray(edge - 0.01, 0.)), 1.);
        assert_eq!(l.spot(ray(edge + 0.01, 0.)), 0.);
        assert_eq!(l.spot(ray(30.01, 90.)), 0.);
        // Mirroring an axis leaves the cone unchanged.
        let m = spot("spot 0 0 0 -2 0 0 0 1 0 0 0 -1 60 0 1 1 1");
        assert_eq!(m.spot(ray(edge - 0.01, 180.)), 1.);
        // Scaling along the axis narrows it.
        let z = spot("spot 0 0 0 1 0 0 0 1 0 0 0 -3 60 0 1 1 1");
        let edge = (30f64.to_radians().tan() / 3.).atan().to_degrees();
        assert_eq!(z.spot(ray(edge - 0.01, 0.)), 1.);
        assert_eq!(z.spot(ray(edge + 0.01, 0.)), 0.);
    }

    #[test]
    fn full_cone_reaches_the_side() {
        let l = spot("spot 0 0 0 1 0 0 0 1 0 0 0 -1 180 1 1 1 1");
        assert!(l.spot(ray(89., 0.)) > 0.);
        assert_eq!(l.spot(ray(91., 0.)), 0.);
    }

    #[test]
    fn rejects_invalid_spots() {
        for record in [
            "spot 0 0 0 1 0 0 0 1 0 0 0 -1 0 0.5 1 1 1",
            "spot 0 0 0 1 0 0 0 1 0 0 0 -1 180.5 0.5 1 1 1",
            "spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 -0.1 1 1 1",
            "spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 1.5 1 1 1",
            "spot 0 0 0 0 0 0 0 1 0 0 0 -1 60 0.5 1 1 1",
            "spot 0 0 0 1 0 0 2 0 0 0 0 -1 60 0.5 1 1 1",
            "spot 0 0 0 1 0 0 0 1 0 0 0 -1e-7 60 0.5 1 1 1",
            "spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 0.5 1 1",
            "spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 0.5 1 1 1 9",
        ] {
            assert!(load(record, false).is_err(), "{record}");
            assert!(load(record, true).is_err(), "{record}");
        }
        assert_eq!(
            load("spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 0.5 -1 1 1", false)
                .err()
                .as_deref(),
            Some("negative intensity")
        );
    }

    // The exporter's Liberty Prime Cold nave record, as written.
    const NAVE: &str = "medium -13 0.489999771 -6.27999973 13 15.29 22.7200012 \
        0.00470399992 0.008172 0.01056 0 0 0 0.310000002 0.610000014";

    #[test]
    fn parses_media_and_novolume() {
        for gpu in [false, true] {
            let s = load(
                &format!(
                    "{NAVE}\nmedium 0 0 0 1 1 1 0 0 0 0.5 0 0.25 -0.999 0\n\
                 point 0 0 1 1 1 1 novolume\npoint 0 0 1 1 1 1\n\
                 spot 0 0 0 1 0 0 0 1 0 0 0 -1 60 0.5 1 1 1 novolume\n\
                 area 0 0 1 1 0 0 0 1 0 1 1 1 novolume\nellipse 0 0 1 1 0 0 0 1 0 1 1 1\n"
                ),
                gpu,
            )
            .unwrap();
            assert_eq!(
                s.lights.iter().map(|l| l.volume).collect::<Vec<_>>(),
                [false, true, false, false, true]
            );
            assert_eq!(
                s.media[0],
                Medium {
                    world_to_box: None,
                    planes: Vec::new(),
                    points: Vec::new(),
                    cull_point_exits: false,
                    exit_priority: false,
                    min: V(-13., 0.489999771, -6.27999973),
                    max: V(13., 15.29, 22.7200012),
                    scatter: V(0.00470399992, 0.008172, 0.01056),
                    absorb: V::ZERO,
                    emission: V::ZERO,
                    g: 0.310000002,
                    alpha: 0.610000014,
                    interior: false,
                    open_sheet: false,
                    boundary: 0,
                    hidden: 0,
                    density: None,
                }
            );
            assert_eq!(s.media[1].absorb, V(0.5, 0., 0.25));
        }
        assert!(load(&format!("{NAVE}\n").repeat(MAX_MEDIA), false).is_ok());
        assert_eq!(
            load(&format!("{NAVE}\n").repeat(MAX_MEDIA + 1), false)
                .err()
                .as_deref(),
            Some("line 18: too many media")
        );
    }

    #[test]
    fn rejects_invalid_media() {
        for record in [
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 0",
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 0 0 0",
            "medium 1 0 0 1 1 1 1 1 1 0 0 0 0 0",
            "medium 0 0 2 1 1 1 1 1 1 0 0 0 0 0",
            "medium -2e30 0 0 1 1 1 1 1 1 0 0 0 0 0",
            "medium 0 0 0 1 1 1 -1 1 1 0 0 0 0 0",
            "medium 0 0 0 1 1 1 1 1 1 0 0 2e12 0 0",
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 1 0",
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 -0.9991 0",
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 0 -0.1",
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 0 2e6",
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 0 nan",
            "medium 0 0 0 1 1 1 1 1 1 0 0 0 0 0 novolume",
            "point 0 0 1 1 1 1 novolume novolume",
            "point 0 0 1 1 1 1 volume",
        ] {
            assert!(load(record, false).is_err(), "{record}");
            assert!(load(record, true).is_err(), "{record}");
        }
    }

    fn emission(record: &str) -> Result<Option<Emission>> {
        let mut s = load(record, false)?;
        assert!(load(record, true).is_ok(), "{record}");
        Ok(s.emission.pop().unwrap())
    }

    #[test]
    fn parses_emission_suffixes() {
        assert_eq!(emission("mat a 1 1 1").unwrap(), None);
        assert_eq!(
            emission("mat a 0 0 0 emission 7.7 0 2.5").unwrap(),
            Some(Emission {
                color: V(7.7, 0., 2.5),
                blue: None
            })
        );
        let e = emission("mat a .5 .5 .5 principled 0 .3 emission 6.2 1.9 .2")
            .unwrap()
            .unwrap();
        assert_eq!((e.color, e.blue), (V(6.2, 1.9, 0.2), None));
        let e = emission("mat a .8 .8 .8 principled 1 .5 emission .09 .8 1 blue .195 .957 0 7.2 1")
            .unwrap()
            .unwrap();
        let m = e.blue.unwrap();
        assert!(m.clamp);
        assert_eq!(m.eval(0.), 0.);
        assert_eq!(m.eval(1.), 7.2);
        assert!((m.eval(0.576) - 3.6).abs() < 1e-12);
    }

    #[test]
    fn map_range_clamps_only_when_asked() {
        let m = MapRange {
            from: [0.25, 0.75],
            to: [4., 2.],
            clamp: false,
        };
        assert_eq!(m.eval(0.), 5.);
        assert_eq!(m.eval(0.5), 3.);
        assert_eq!(MapRange { clamp: true, ..m }.eval(0.), 4.);
        assert_eq!(MapRange { clamp: true, ..m }.eval(1.), 2.);
    }

    #[test]
    fn rejects_invalid_emission() {
        for record in [
            "mat a 1 1 1 emission",
            "mat a 1 1 1 emission 1 1",
            "mat a 1 1 1 emission -1 1 1",
            "mat a 1 1 1 emission 1 1 1e13",
            "mat a 1 1 1 emission 1 1 1 9",
            "mat a 1 1 1 emission 1 1 1 emission 1 1 1",
            "mat a 1 1 1 emission 1 1 1 principled 0 .5",
            // The blue form needs a principled material and a well-formed nonnegative map.
            "mat a 1 1 1 emission 1 1 1 blue 0 1 0 1 1",
            "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue 0 1 0 1",
            "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue .5 .5 0 1 1",
            "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue 0 1 0 1 .5",
            "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue .5 1 0 1 0",
            "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue 0 1 -1 1 1",
            "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue 0 1e-9 0 1e12 0",
            "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue 0 1 0 1 1 7",
        ] {
            assert!(load(record, false).is_err(), "{record}");
            assert!(load(record, true).is_err(), "{record}");
        }
        // Clamped to a nonnegative to-range, extrapolation below From Min is harmless.
        assert!(
            load(
                "mat a 1 1 1 principled 1 .5 emission 1 1 1 blue .5 1 0 1 1",
                false
            )
            .is_ok()
        );
    }
}
