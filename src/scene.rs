use crate::{Result, Vec3 as V};
use rayon::prelude::*;
use std::{
    collections::HashMap,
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
pub struct Mapping {
    pub image: Image,
    pub closest: bool,
    pub extend: bool,
    pub uv: [f32; 6],
    pub overlay: Option<[Frame; 3]>,
}
pub type Frame = [f32; 4];
pub struct NormalMap {
    pub mapping: Mapping,
    pub object: bool,
    pub frame: [Frame; 9],
}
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
#[derive(Default)]
pub struct Triangle {
    pub a: V,
    pub e1: V,
    pub e2: V,
    pub normal: V,
    pub material: usize,
    pub object: i32,
    pub smooth: Option<usize>,
    pub mapping: Option<usize>,
    pub screen: Option<usize>,
    pub normal_map: Option<usize>,
    pub bump: Option<usize>,
    /// Index into `Scene::mappings` of the metallic (green) and roughness
    /// (red) texture. Only on triangles with a principled material.
    pub mr: Option<usize>,
}
/// Constant metallic and roughness of a principled material, in [0,1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Principled {
    pub metallic: f32,
    pub roughness: f32,
    /// Set by the optional `multiscatter` flag after roughness; single
    /// scattering otherwise.
    pub multiscatter: bool,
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
/// A material that replaces surface shading (`portal`, `image_emission` or `glass` after the color).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Special {
    /// Translates the ray by the offset at the hit, keeping its direction; the
    /// material color is a constant tint.
    Portal(V),
    /// Ends the path with the squared filtered linear texture RGB times
    /// max(floor, bias + scale * diffuse depth). Hit only, never light sampled.
    ImageEmission { scale: f32, bias: f32, floor: f32 },
    /// A smooth dielectric boundary with relative index of refraction `ior`
    /// (inside over outside, by winding). The material color tints reflection and
    /// transmission; with `principled` reflection stays white and transmission
    /// takes the square root of the base color.
    Glass { ior: f32, principled: bool },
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
pub struct Light {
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
    /// False for `noglossy`: rays reflected by glass do not see the light.
    pub glossy: bool,
    /// False for `notransmission`: rays transmitted by glass do not see the light.
    pub transmission: bool,
}
/// A homogeneous participating medium filling a closed axis-aligned box (`medium` record).
/// Coefficients are per unit length; overlapping media add them. The phase function is
/// Draine(g, alpha), which is Henyey-Greenstein for alpha = 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Medium {
    pub min: V,
    pub max: V,
    pub scatter: V,
    pub absorb: V,
    pub g: f64,
    pub alpha: f64,
}
/// The most `medium` records a scene may hold; devices keep per-medium state in registers.
pub const MAX_MEDIA: usize = 16;
/// Smoothing factor for a zero blend. Stays finite in float after multiplying by a difference of cosines.
pub const SPOT_HARD: f64 = 1e30;
impl Light {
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
/// `hit_clamp D I uniform|tree`: also clamp each sampled point light as Cycles clamps one
/// selected light sample, at selection probability times the limit. `Uniform` selects with
/// 1/N (light tree off); `Tree` with normalized mean RGB power * max(0, cos) / d^2 before
/// occlusion (light tree on, at most two lights).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointClamp {
    Uniform,
    Tree,
}
#[derive(Default)]
pub struct Scene {
    pub hit_clamp: Option<[f64; 2]>,
    /// Point light selection for hit_clamp; None when absent or both limits are 0.
    pub point_clamp: Option<PointClamp>,
    pub eye: V,
    pub target: V,
    pub up: V,
    pub fov: f64,
    pub world: V,
    pub materials: Vec<V>,
    /// Parallel to `materials`; `None` keeps the legacy diffuse BSDF.
    pub principled: Vec<Option<Principled>>,
    /// Parallel to `materials`; `None` emits nothing.
    pub emission: Vec<Option<Emission>>,
    /// Parallel to `materials`; `None` for ordinary materials.
    pub special: Vec<Option<SpecialMaterial>>,
    pub triangles: Vec<Triangle>,
    pub lights: Vec<Light>,
    /// Homogeneous box media; empty for scenes without haze.
    pub media: Vec<Medium>,
    pub pixels: Vec<[f32; 3]>,
    pub normals: Vec<[V; 3]>,
    pub mappings: Vec<Mapping>,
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
    /// Consumes an optional trailing `novolume` word and returns false for it.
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
        let edge = |b: V| {
            if self.gpu {
                (b - a).map(|x| x as f32 as f64)
            } else {
                b - a
            }
        };
        let (e1, e2) = (edge(b), edge(c));
        let n = e1.cross(e2);
        Triangle {
            a,
            e1,
            e2,
            normal: if n.dot(n) > 0. { n.unit() } else { V::ZERO },
            object,
            material,
            ..Default::default()
        }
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
        if !matches!(
            filter,
            "closest" | "linear" | "closest_extend" | "linear_extend"
        ) {
            return Err("invalid texture filter".into());
        }
        let mut uv = [0.; 6];
        for x in &mut uv {
            *x = self.bounded(1e30, "invalid UV")?;
        }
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
        Ok(Mapping {
            image,
            uv,
            overlay,
            closest: filter.starts_with("closest"),
            extend: filter.ends_with("_extend"),
        })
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
    /// The fields after `portal`, `image_emission` or `glass`, with an optional trailing `noshadow`.
    fn special(&mut self, kind: &str) -> Option<SpecialMaterial> {
        if kind == "glass" {
            let ior = self.number();
            if self.bad || !(0.1..=10.).contains(&ior) {
                return None;
            }
            let rest = self.rest;
            let principled = self.word() == "principled";
            if !principled {
                self.rest = rest;
            }
            return Some(SpecialMaterial {
                kind: Special::Glass {
                    ior: ior as f32,
                    principled,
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
            Special::Portal(V(x[0], x[1], x[2]))
        } else {
            let [scale, bias, floor] = x;
            if scale.abs() > 1e9 || !(0. ..=1e9).contains(&bias) || !(0. ..=1e9).contains(&floor) {
                return None;
            }
            Special::ImageEmission {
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
            || !integer(x[3], 0., 8.)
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

#[derive(Default)]
struct Parser {
    scene: Scene,
    materials: HashMap<String, usize>,
    images: HashMap<String, Image>,
    width: usize,
    remaining: usize,
    camera: bool,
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
    fn row(&mut self, f: &mut Fields) -> Result<()> {
        let hex = f.word().as_bytes();
        if self.remaining == 0 || hex.len() != self.width * 24 {
            return Err("invalid texture row".into());
        }
        for pixel in hex.as_chunks::<24>().0 {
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
            self.scene.pixels.push(rgb);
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
        let s = &mut self.scene;
        match kind {
            "" => return Ok(()),
            "camera" if !self.camera => {
                s.eye = f.vec();
                s.target = f.vec();
                s.up = f.vec();
                s.fov = f.number();
                self.camera = true;
            }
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
            }
            "tex" => self.header(&mut f)?,
            "row" => self.row(&mut f)?,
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
                        .special(word)
                        .filter(|sp| {
                            !matches!(sp.kind, Special::ImageEmission { .. }) || c == V::ZERO
                        })
                        .ok_or_else(|| format!("line {ln}: invalid {word} material {name}"))?;
                    s.materials.push(c);
                    s.principled.push(None);
                    s.emission.push(None);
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
                        if !matches!(word, "" | "emission") {
                            return Err(format!("invalid principled material {name}"));
                        }
                        Some(Principled {
                            metallic: m as f32,
                            roughness: r as f32,
                            multiscatter,
                        })
                    } else {
                        None
                    };
                    let emission = match word {
                        "" => None,
                        "emission" => Some(f.emission(principled.is_some()).ok_or_else(|| {
                            format!("line {ln}: invalid emission for material {name}")
                        })?),
                        _ => return Err(error("trailing data")),
                    };
                    s.materials.push(c);
                    s.principled.push(principled);
                    s.emission.push(emission);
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
                        "bump" => {
                            t.bump =
                                push(&mut s.bumps, f.bump().ok_or_else(|| error("invalid bump"))?);
                            break;
                        }
                        _ if t.normal_map.is_some() => return Err(error("trailing data")),
                        "n" if t.smooth.is_none() && t.mapping.is_none() && t.mr.is_none() => {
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
                        "uv" if t.mapping.is_none() && t.mr.is_none() => {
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
                // Fixed order: [radius R] (point only) [noglossy] [notransmission] [novolume].
                let radius = if shape == Shape::Point && f.flag("radius") {
                    let r = f.number();
                    if f.bad || !(0. ..=1e9).contains(&r) {
                        return Err(error("invalid point radius"));
                    }
                    r
                } else {
                    0.
                };
                let glossy = !f.flag("noglossy");
                let transmission = !f.flag("notransmission");
                s.lights.push(Light {
                    position,
                    power,
                    u,
                    v,
                    back: back.unit(),
                    shape,
                    cone: 0.,
                    smooth: 0.,
                    volume: f.volume(),
                    radius,
                    glossy,
                    transmission,
                });
            }
            "medium" => {
                let x: [f64; 14] = f.numbers();
                let (min, max) = (V(x[0], x[1], x[2]), V(x[3], x[4], x[5]));
                let (scatter, absorb) = (V(x[6], x[7], x[8]), V(x[9], x[10], x[11]));
                let [g, alpha] = [x[12], x[13]];
                if f.bad
                    || (0..3).any(|k| x[k] >= x[k + 3])
                    || x[..6].iter().any(|c| c.abs() > 1e30)
                    || x[6..12].iter().any(|c| !(0. ..=1e12).contains(c))
                    || g.abs() > 0.999
                    || !(0. ..=1e6).contains(&alpha)
                {
                    return Err(error("invalid medium"));
                }
                if s.media.len() == MAX_MEDIA {
                    return Err(error("too many media"));
                }
                s.media.push(Medium {
                    min,
                    max,
                    scatter,
                    absorb,
                    g,
                    alpha,
                });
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
                    u: axes[0],
                    v: axes[1],
                    back: axes[2],
                    shape: Shape::Spot,
                    cone,
                    smooth,
                    volume: f.volume(),
                    radius: 0.,
                    glossy: true,
                    transmission: true,
                });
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
impl Scene {
    pub fn load(path: &Path, gpu: bool) -> Result<Self> {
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
        let s = p.scene;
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
            let mapped = s
                .triangles
                .iter()
                .any(|t| t.normal_map.is_some() || t.bump.is_some());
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
                    min: V(-13., 0.489999771, -6.27999973),
                    max: V(13., 15.29, 22.7200012),
                    scatter: V(0.00470399992, 0.008172, 0.01056),
                    absorb: V::ZERO,
                    g: 0.310000002,
                    alpha: 0.610000014,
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
