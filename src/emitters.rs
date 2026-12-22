//! Next-event estimation of emissive surfaces, shared by the CPU renderer
//! and the device packer.
//!
//! A triangle is sampled when its material emits, it has positive area and
//! its weight below is positive. One is picked with probability close to
//! weight / total, then a point uniformly over its area. A constant emitter
//! weighs area × (Er + Eg + Eb). A `blue` Map Range emitter weighs area ×
//! (Er + Eg + Eb) × an estimate of its mean strength: first a conservative
//! bound from the texels its UV footprint can reach, which drops dark
//! triangles cheaply, then a quadrature of the filtered strength. The
//! weights only steer sampling: the renderers evaluate the emission at the
//! sampled point, so any positive weight is unbiased, and a triangle left
//! out is found by BSDF rays at full weight.
//!
//! The renderers draw uniforms on a grid of 2^-bits, so the cumulative
//! probabilities are rounded to that grid and each slot's probability is
//! exactly its step. Its area density is that step over its area. A
//! triangle whose step rounds to zero is never light sampled and keeps the
//! full weight of BSDF hits. Light and BSDF samples are combined with the
//! power heuristic.
use crate::{Emission, Image, MapRange, Mapping, Scene, Triangle, Vec3 as V};
use rayon::prelude::*;
use std::collections::HashMap;

pub struct Emitters {
    /// Triangle indices into `Scene::triangles`, ascending.
    pub triangles: Vec<usize>,
    /// Inclusive cumulative selection probabilities, strictly increasing
    /// multiples of 2^-bits; the last is 1.
    pub cdf: Vec<f64>,
    /// Area density of a point on each slot's triangle: its selection
    /// probability over its area. Analytic emitters store selection probability
    /// instead, since their cone density depends on the shading point.
    pub density: Vec<f64>,
}

/// Texels one triangle's footprint may scan for its bound; a larger
/// footprint uses the bound of the whole image.
const SCAN_TEXELS: f64 = 65536.;
/// Texels all footprints together may scan. Past it, triangles use the
/// bound of their whole image, which is scanned at most once per image, so
/// the bounds cost at most this plus the scene's texels.
const SCAN_TOTAL: f64 = 33554432.;
/// Quadrature points per edge of a `blue` triangle: about four per texel
/// of its longest UV edge, from 2 to 64.
const STEPS: (u32, u32) = (2, 64);
/// Filtered lookups across all `blue` triangles; beyond it every
/// triangle's steps shrink in proportion.
const LOOKUPS: f64 = 4194304.;
/// `blue` triangles are left to BSDF rays when even their bounds would draw
/// less than this share of the light samples beside the constant emitters.
const NEGLIGIBLE: f64 = 1e-6;

/// Power heuristic weight of the strategy with density `a` against `b`.
/// Weights of both strategies for the same direction sum to one.
pub fn mis(a: f64, b: f64) -> f64 {
    if a > 0. {
        let r = b / a;
        (1. + r * r).recip()
    } else {
        0.
    }
}

/// Barycentric coordinates (along e1, e2) of uniform (u, v), uniformly
/// distributed over the triangle.
pub fn barycentrics(u: f64, v: f64) -> (f64, f64) {
    let s = u.sqrt();
    (s * (1. - v), s * v)
}

/// Point of the triangle at uniform (u, v), uniformly distributed over its area.
pub fn point(t: &Triangle, u: f64, v: f64) -> V {
    let (b1, b2) = barycentrics(u, v);
    t.a + t.e1 * b1 + t.e2 * b2
}

/// Blue channel of an `mr` texture at barycentrics (b1, b2), filtered as
/// the CPU renderer does (`mr` mappings are linear and have no overlay).
fn blue(pixels: &[[f32; 3]], m: &Mapping, b1: f64, b2: f64) -> f64 {
    let im = m.image;
    let coord = |k: usize, size: usize| {
        let x = m.uv[k] as f64
            + (m.uv[k + 2] - m.uv[k]) as f64 * b1
            + (m.uv[k + 4] - m.uv[k]) as f64 * b2;
        let p = if m.extend {
            x.clamp(0., 1.)
        } else {
            x - x.floor()
        } * size as f64
            - if m.closest { 0. } else { 0.5 };
        if m.extend {
            p.clamp(0., (size - 1) as f64)
        } else {
            p
        }
    };
    let (x, y) = (coord(0, im.width), coord(1, im.height));
    let (i, j) = (x.floor() as i64, y.floor() as i64);
    let texel = |a: i64, b: i64| {
        let (a, b) = (
            a.rem_euclid(im.width as i64),
            b.rem_euclid(im.height as i64),
        );
        pixels[im.offset + b as usize * im.width + a as usize][2] as f64
    };
    if m.closest {
        return texel(i, j);
    }
    let (x, y) = (x - i as f64, y - j as f64);
    (texel(i, j) * (1. - x) + texel(i + 1, j) * x) * (1. - y)
        + (texel(i, j + 1) * (1. - x) + texel(i + 1, j + 1) * x) * y
}

/// Smallest and largest blue over texels [x0, x1] × [y0, y1], wrapped.
fn blue_range(pixels: &[[f32; 3]], im: Image, [x0, x1, y0, y1]: [i64; 4]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for y in y0..=y1 {
        let row = im.offset + y.rem_euclid(im.height as i64) as usize * im.width;
        for x in x0..=x1 {
            let b = pixels[row + x.rem_euclid(im.width as i64) as usize][2] as f64;
            lo = lo.min(b);
            hi = hi.max(b);
        }
    }
    (lo, hi)
}

/// Smallest and largest blue a `blue` triangle can read, within one budget
/// of scanned texels for the whole scene.
struct Bounds {
    /// Texels left to scan.
    budget: f64,
    /// Range of each whole image scanned so far, by pixel offset.
    whole: HashMap<usize, (f64, f64)>,
}
impl Bounds {
    fn new(budget: f64) -> Self {
        Self {
            budget,
            whole: HashMap::new(),
        }
    }
    /// The footprint's range when it is smaller than the image and fits the
    /// budget, else the whole image's, scanned once if it fits, else [0, 1],
    /// which holds every texel.
    fn range(&mut self, pixels: &[[f32; 3]], m: &Mapping) -> (f64, f64) {
        let im = m.image;
        let size = (im.width * im.height) as f64;
        if let Some((r, count)) = footprint(m)
            && count < size
            && count <= self.budget
        {
            self.budget -= count;
            return blue_range(pixels, im, r);
        }
        if let Some(&r) = self.whole.get(&im.offset) {
            return r;
        }
        if size > self.budget {
            return (0., 1.);
        }
        self.budget -= size;
        let r = blue_range(
            pixels,
            im,
            [0, im.width as i64 - 1, 0, im.height as i64 - 1],
        );
        self.whole.insert(im.offset, r);
        r
    }
}

/// Texels [x0, x1, y0, y1] the renderers can read for a point of the
/// triangle, unwrapped, with a margin for rounding, and their count; None
/// when they exceed `SCAN_TEXELS`.
fn footprint(m: &Mapping) -> Option<([i64; 4], f64)> {
    let size = [m.image.width, m.image.height];
    let mut range = [0; 4];
    let mut count = 1.;
    for k in 0..2 {
        let uv = [m.uv[k], m.uv[k + 2], m.uv[k + 4]].map(|x| x as f64);
        let s = size[k] as f64;
        let off = if m.closest { 0. } else { 0.5 };
        let to_texel = |x: f64| {
            let p = if m.extend { x.clamp(0., 1.) } else { x } * s - off;
            if m.extend { p.clamp(0., s - 1.) } else { p }
        };
        let (lo, hi) = (
            to_texel(uv.iter().copied().fold(f64::MAX, f64::min)),
            to_texel(uv.iter().copied().fold(f64::MIN, f64::max)),
        );
        let margin = 1e-3 + 1e-6 * (hi - lo);
        let (a, b) = (
            (lo - margin).floor(),
            (hi + margin).floor() + if m.closest { 0. } else { 1. },
        );
        let (a, b) = if m.extend {
            (a.max(0.), b.min(s - 1.))
        } else if b - a + 1. >= s {
            (0., s - 1.)
        } else {
            (a, b)
        };
        count *= b - a + 1.;
        if count > SCAN_TEXELS {
            return None;
        }
        range[2 * k] = a as i64;
        range[2 * k + 1] = b as i64;
    }
    Some((range, count))
}

/// Largest strength a Map Range can give for blue in [lo, hi]: it is monotone.
fn strongest(map: &MapRange, (lo, hi): (f64, f64)) -> f64 {
    map.eval(lo).max(map.eval(hi)).max(0.)
}

/// Mean strength of a `blue` triangle: midpoint quadrature over the
/// centroids of its steps × steps congruent sub-triangles.
fn mean_strength(pixels: &[[f32; 3]], m: &Mapping, map: &MapRange, steps: u32) -> f64 {
    let n = steps as f64;
    let mut sum = 0.;
    for i in 0..steps {
        for j in 0..steps - i {
            let (x, y) = (i as f64, j as f64);
            sum += map.eval(blue(pixels, m, (x + 1. / 3.) / n, (y + 1. / 3.) / n));
            if i + j + 1 < steps {
                sum += map.eval(blue(pixels, m, (x + 2. / 3.) / n, (y + 2. / 3.) / n));
            }
        }
    }
    (sum / (n * n)).max(0.)
}

/// Quadrature steps for a mapping: about four per texel of its longest UV edge.
fn steps(m: &Mapping) -> u32 {
    let (w, h) = (m.image.width as f64, m.image.height as f64);
    let uv = |k: usize| (m.uv[2 * k] as f64 * w, m.uv[2 * k + 1] as f64 * h);
    let (a, b, c) = (uv(0), uv(1), uv(2));
    let len = |p: (f64, f64), q: (f64, f64)| (p.0 - q.0).hypot(p.1 - q.1);
    let longest = len(a, b).max(len(b, c)).max(len(c, a));
    (4. * longest).ceil().clamp(STEPS.0 as f64, STEPS.1 as f64) as u32
}

/// Area steers selection only. The cap at a round join may overlap the next span.
fn emitter_area(t: &Triangle) -> f64 {
    use std::f64::consts::PI;
    let [a, b] = t.radii.map(f64::from);
    match t.curve_flags {
        4 => 4. * PI * a * a,
        2 | 3 => {
            PI * (a + b) * t.e1.length().hypot(b - a)
                + if t.curve_flags == 3 {
                    4. * PI * b * b
                } else {
                    0.
                }
        }
        _ => 0.5 * t.e1.cross(t.e2).length(),
    }
}

/// Uniform solid angle over a bounding sphere. Use the whole sphere of
/// directions inside it. A miss on the actual tapered span contributes zero.
pub fn cone(t: &Triangle, origin: V) -> (V, f64) {
    let center = t.a + t.e1 * 0.5 - origin;
    let radius = 0.5 * t.e1.length() + f64::from(t.radii[0].max(t.radii[1]));
    let d2 = center.dot(center);
    if d2 <= radius * radius {
        return (V(0., 0., 1.), 2.);
    }
    let s2 = radius * radius / d2;
    (center.unit(), s2 / (1. + (1. - s2).sqrt()))
}

pub fn solid_angle_pdf(t: &Triangle, density: f64, origin: V, dir: V, distance: f64) -> f64 {
    if density == 0. {
        return 0.;
    }
    if t.curve_flags >= 2 {
        density / (std::f64::consts::TAU * cone(t, origin).1)
    } else {
        density * distance * distance / t.normal.dot(dir).abs()
    }
}

impl Emitters {
    /// Table for uniforms u = m / 2^bits, m integer: 53 for the CPU sampler
    /// and 24 for the device samplers. bits is at most 53.
    pub fn new(scene: &Scene, bits: i32) -> Self {
        Self::within(scene, bits, SCAN_TOTAL, LOOKUPS)
    }
    /// `new` with budgets of scanned texels and quadrature lookups.
    fn within(scene: &Scene, bits: i32, scan: f64, lookups: f64) -> Self {
        Self::build(scene, bits, scan, lookups, false)
    }
    /// Use a separate distribution when some lights are hidden from volume rays.
    /// Otherwise both sampling strategies can use the surface table.
    pub fn volume(scene: &Scene, bits: i32) -> Option<Self> {
        (!scene.media.is_empty()
            && (scene.no_volume.iter().any(|&hidden| hidden)
                || scene
                    .special
                    .iter()
                    .flatten()
                    .any(|s| matches!(s.kind, crate::Special::ImageEmission { .. }))))
        .then(|| Self::build(scene, bits, SCAN_TOTAL, LOOKUPS, true))
    }
    fn build(scene: &Scene, bits: i32, scan: f64, lookups: f64, volume: bool) -> Self {
        // (triangle, area, weight); a `blue` weight is completed below.
        let mut candidates = Vec::new();
        // (candidate, mapping, map, steps, bound weight) of each `blue` triangle that may emit.
        let mut masked = Vec::new();
        let mut bounds = Bounds::new(scan);
        let (mut constant, mut bounded) = (0., 0.);
        for (i, t) in scene.triangles.iter().enumerate() {
            // Stochastic splats have no spherical emitting surface.
            // Their emission is evaluated on accepted path hits.
            if t.gaussian.is_some()
                || scene.reference_hidden(t.object)
                || scene.unsampled_emission.contains(&t.material)
                || volume && scene.no_volume[t.material]
            {
                continue;
            }
            if volume
                && scene.special[t.material]
                    .is_some_and(|s| matches!(s.kind, crate::Special::ImageEmission { .. }))
            {
                let area = emitter_area(t);
                if area > 0. && area.is_finite() {
                    constant += area;
                    candidates.push((i, area, area));
                }
                continue;
            }
            let Some(Emission { color, blue }) = &scene.emission[t.material] else {
                continue;
            };
            let area = emitter_area(t);
            // A graph can emit anywhere, including away from its vertices and
            // centroid. Keep every such triangle eligible with unit-white weight.
            let graph = scene
                .shaders
                .get(t.material)
                .and_then(Option::as_ref)
                .is_some_and(|s| s.binds_emission());
            let w = area
                * if graph {
                    3.
                } else {
                    color.0 + color.1 + color.2
                };
            if !(w > 0. && w.is_finite()) {
                continue;
            }
            match (blue, t.mr) {
                (None, _) => {
                    constant += w;
                    candidates.push((i, area, w));
                }
                (Some(map), Some(k)) => {
                    let m = &scene.mappings[k];
                    let bound = strongest(map, bounds.range(&scene.pixels, m));
                    if bound > 0. {
                        bounded += w * bound;
                        masked.push((candidates.len(), m, map, steps(m), w * bound));
                        candidates.push((i, area, w));
                    }
                }
                (Some(_), None) => {}
            }
        }
        if bounded < NEGLIGIBLE * constant {
            for &(c, ..) in &masked {
                candidates[c].2 = 0.;
            }
            masked.clear();
        }
        // Shrink every triangle's steps to fit the lookup budget. Steps stay at
        // least 2, so with very many triangles the brightest bounds come first
        // and the rest, left without quadrature, are left to BSDF rays.
        let wanted: f64 = masked.iter().map(|&(_, _, _, n, _)| (n * n) as f64).sum();
        let shrink = (lookups / wanted).sqrt().min(1.);
        masked.sort_by(|a, b| b.4.total_cmp(&a.4).then(a.0.cmp(&b.0)));
        let mut left = lookups;
        for (c, _, _, n, _) in &mut masked {
            *n = ((*n as f64 * shrink) as u32).max(STEPS.0);
            let cost = (*n * *n) as f64;
            if cost > left {
                candidates[*c].2 = 0.;
                *n = 0;
            } else {
                left -= cost;
            }
        }
        masked.retain(|&(_, _, _, n, _)| n > 0);
        let means: Vec<f64> = masked
            .par_iter()
            .map(|&(_, m, map, n, _)| mean_strength(&scene.pixels, m, map, n))
            .collect();
        for (&(c, ..), mean) in masked.iter().zip(means) {
            candidates[c].2 *= mean;
        }
        candidates.retain(|&(.., w)| w > 0. && w.is_finite());
        let total: f64 = candidates.iter().map(|&(.., w)| w).sum();
        let scale = 2f64.powi(bits);
        let (mut triangles, mut cdf, mut density) = (Vec::new(), Vec::new(), Vec::new());
        let (mut prev, mut acc) = (0., 0.);
        for (j, &(i, area, w)) in candidates.iter().enumerate() {
            acc += w;
            let k = if j + 1 == candidates.len() {
                scale
            } else {
                (acc / total * scale).round().min(scale)
            };
            if k > prev {
                triangles.push(i);
                cdf.push(k / scale);
                let probability = (k - prev) / scale;
                density.push(if scene.triangles[i].curve_flags >= 2 {
                    probability
                } else {
                    probability / area
                });
                prev = k;
            }
        }
        Self {
            triangles,
            cdf,
            density,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }
    /// Picks a slot for uniform `u` in [0, 1) and returns it with `u`
    /// remapped to [0, 1) within the slot.
    pub fn pick(&self, u: f64) -> (usize, f64) {
        let k = self
            .cdf
            .partition_point(|&c| c <= u)
            .min(self.cdf.len() - 1);
        let lo = if k == 0 { 0. } else { self.cdf[k - 1] };
        let r = (u - lo) / (self.cdf[k] - lo);
        (k, r.clamp(0., 1. - f64::EPSILON / 2.))
    }
    /// Stored density or selection probability of scene primitive `i`; zero
    /// when it is never light sampled.
    pub fn density_of(&self, i: usize) -> f64 {
        self.triangles
            .binary_search(&i)
            .map_or(0., |k| self.density[k])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Emission, MapRange};

    fn tri(a: V, b: V, c: V, material: usize) -> Triangle {
        Triangle {
            a,
            e1: b - a,
            e2: c - a,
            normal: (b - a).cross(c - a).unit(),
            material,
            ..Default::default()
        }
    }
    fn scene() -> Scene {
        let constant = |c| {
            Some(Emission {
                color: c,
                blue: None,
            })
        };
        let blue = Some(Emission {
            color: V(1., 1., 1.),
            blue: Some(MapRange {
                from: [0., 1.],
                to: [0., 1.],
                clamp: true,
            }),
        });
        let o = V::ZERO;
        let (x, y) = (V(1., 0., 0.), V(0., 1., 0.));
        Scene {
            emission: vec![
                None,
                constant(V(1., 2., 3.)),
                constant(V(0.5, 0., 0.)),
                blue,
                constant(V::ZERO),
            ],
            triangles: vec![
                tri(o, x, y, 0),             // not emissive
                tri(o, x * 2., y, 1),        // area 1, power 6
                tri(o, x, y, 3),             // blue without an mr texture: never emits
                tri(o, x, y * 4., 2),        // area 2, power 0.5
                tri(o, x, x * 2., 1),        // degenerate
                tri(o, x, y, 4),             // black emission
                tri(o, x * 0.1, y * 0.1, 1), // area 0.005, power 6
                tri(o, x * 1e-7, y, 2),      // area 5e-8, power 0.5: a step below 2^-25
            ],
            ..Default::default()
        }
    }
    fn area(t: &Triangle) -> f64 {
        0.5 * t.e1.cross(t.e2).length()
    }

    #[test]
    fn selects_constant_emitters_by_power() {
        let s = scene();
        let e = Emitters::new(&s, 53);
        assert_eq!(e.triangles, [1, 3, 6, 7]);
        let weights = [6., 1., 0.03, 2.5e-8];
        let total: f64 = weights.iter().sum();
        let mut acc = 0.;
        for (c, w) in e.cdf.iter().zip(weights) {
            acc += w / total;
            assert!((c - acc).abs() < 1e-12);
        }
        assert_eq!(*e.cdf.last().unwrap(), 1.);
        // Each density is the slot's exact step over its area, so the
        // densities integrate to one over the sampled triangles.
        let mut integral = 0.;
        for (k, &i) in e.triangles.iter().enumerate() {
            let step = e.cdf[k] - if k == 0 { 0. } else { e.cdf[k - 1] };
            assert_eq!(e.density_of(i), e.density[k]);
            assert_eq!(e.density[k], step / area(&s.triangles[i]));
            integral += e.density[k] * area(&s.triangles[i]);
        }
        assert!((integral - 1.).abs() < 1e-12);
        for i in [0, 2, 4, 5, 99] {
            assert_eq!(e.density_of(i), 0.);
        }
        assert!(Emitters::new(&Scene::default(), 24).is_empty());
    }

    // On the device grid the tiny triangle's step rounds to zero. It is
    // dropped, so it is never light sampled and BSDF hits keep full weight,
    // and every remaining step is a positive multiple of 2^-24.
    #[test]
    fn device_grid_drops_zero_steps() {
        let s = scene();
        let e = Emitters::new(&s, 24);
        assert_eq!(e.triangles, [1, 3, 6]);
        assert_eq!(e.density_of(7), 0.);
        let mut prev = 0.;
        for (k, &c) in e.cdf.iter().enumerate() {
            let m = c * 16777216.;
            assert!(m == m.round() && c > prev && c as f32 as f64 == c);
            assert_eq!(
                e.density[k],
                (c - prev) / area(&s.triangles[e.triangles[k]])
            );
            prev = c;
        }
        assert_eq!(prev, 1.);
    }

    // Every grid uniform picks exactly the slot its step covers, so the
    // selection probabilities are the steps, and the remapped uniform covers
    // [0, 1) evenly within each slot.
    #[test]
    fn pick_is_exact_on_the_grid() {
        let e = Emitters::new(&scene(), 10);
        let n = 1 << 10;
        let mut counts = vec![0usize; e.cdf.len()];
        let mut mean = vec![0f64; e.cdf.len()];
        for m in 0..n {
            let (k, r) = e.pick(m as f64 / n as f64);
            assert!((0. ..1.).contains(&r));
            counts[k] += 1;
            mean[k] += r;
        }
        let mut prev = 0.;
        for (k, &c) in e.cdf.iter().enumerate() {
            assert_eq!(counts[k] as f64 / n as f64, c - prev);
            let steps = counts[k] as f64;
            assert!((mean[k] / steps - (steps - 1.) / (2. * steps)).abs() < 1e-12);
            prev = c;
        }
    }

    /// A 4 x 4 `mr` texture whose blue is 1 in texel (0, 0), 0.5 in (3, 3)
    /// and 0 elsewhere, and a scene of unit right triangles at the origin
    /// with the given (material, closest, UVs).
    fn masked(emission: Vec<Option<Emission>>, tris: &[(usize, bool, [f32; 6])]) -> Scene {
        let mut pixels = vec![[0.5, 0., 0.]; 16];
        pixels[0][2] = 1.;
        pixels[15][2] = 0.5;
        let image = Image {
            offset: 0,
            width: 4,
            height: 4,
            srgb: false,
        };
        let mut s = Scene {
            emission,
            pixels: pixels.into(),
            ..Default::default()
        };
        for &(material, closest, uv) in tris {
            s.mappings.push(Mapping {
                image,
                closest,
                cubic: false,
                clip: false,
                mirror: false,
                extend: false,
                uv,
                overlay: None,
            });
            s.triangles.push(Triangle {
                mr: Some(s.mappings.len() - 1),
                ..tri(V::ZERO, V(1., 0., 0.), V(0., 1., 0.), material)
            });
        }
        s
    }
    fn map(from: [f64; 2], to: [f64; 2]) -> Option<Emission> {
        Some(Emission {
            color: V(1., 2., 1.),
            blue: Some(MapRange {
                from,
                to,
                clamp: true,
            }),
        })
    }
    fn probability(e: &Emitters, i: usize) -> f64 {
        let k = e.triangles.binary_search(&i).unwrap();
        e.cdf[k] - if k == 0 { 0. } else { e.cdf[k - 1] }
    }

    // A `blue` triangle weighs area × (Er + Eg + Eb) × its mean strength.
    // Triangles whose texels map to zero strength, including nonzero blue
    // below the From range, are left to BSDF rays, and a decreasing Map
    // Range is bounded by its darkest texel.
    #[test]
    fn masked_triangles_weigh_their_mean_strength() {
        let inside = |x: f32, y: f32| [x + 0.05, y + 0.05, x + 0.2, y + 0.05, x + 0.05, y + 0.2];
        let s = masked(
            vec![
                map([0., 1.], [0., 1.]),
                map([0.6, 1.], [0., 3.]),
                map([0., 1.], [1., 0.]),
                Some(Emission {
                    color: V(2., 0., 0.),
                    blue: None,
                }),
            ],
            &[
                (0, true, inside(0., 0.)),     // all in the bright texel: strength 1
                (0, true, inside(0.5, 0.5)),   // all dark
                (1, true, inside(0.75, 0.75)), // blue 0.5 is below 0.6: strength 0
                (2, true, inside(0.5, 0.25)),  // reversed: blue 0 gives strength 1
                (3, false, [0.; 6]),           // constant, power 2
                (0, true, [0.; 6]),            // texel (0, 0) at a corner: strength 1
            ],
        );
        let e = Emitters::new(&s, 53);
        assert_eq!(e.triangles, [0, 3, 4, 5]);
        // Weights 4 × mean strength (1, 1, 1) and 2 for the constant.
        for (i, w) in [(0, 4.), (3, 4.), (4, 2.), (5, 4.)] {
            assert!((probability(&e, i) - w / 14.).abs() < 1e-12, "{i}");
            assert_eq!(e.density_of(i), probability(&e, i) / 0.5);
        }
        for i in [1, 2] {
            assert_eq!(e.density_of(i), 0.);
        }
    }

    // A partly lit triangle weighs close to its lit fraction, with closest
    // and bilinear filtering; a repeating footprint scans the image once.
    #[test]
    fn masked_weights_follow_the_filtered_texture() {
        let s = masked(
            vec![map([0., 1.], [0., 1.]), map([0., 1.], [0., 1.])],
            &[
                // Legs of two texels with closest filtering: the bright
                // texel (0, 0) covers half of the triangle.
                (0, true, [0., 0., 0.5, 0., 0., 0.5]),
                // Repeated 200 times in u and v.
                (1, false, [0., 0., 200., 0., 0., 200.]),
            ],
        );
        let e = Emitters::new(&s, 53);
        assert_eq!(e.triangles, [0, 1]);
        let ratio = probability(&e, 0) / probability(&e, 1);
        // Triangle 1 averages the bilinear texture over whole periods: (1 + 0.5) / 16.
        assert!((ratio - 0.5 / (1.5 / 16.)).abs() < 0.1 * ratio, "{ratio}");
        // The repeating footprint and the rounding margin below u = 0, which
        // wraps to the last texel, both cover the whole image.
        assert_eq!(footprint(&s.mappings[1]), Some(([0, 3, 0, 3], 16.)));
        assert_eq!(footprint(&s.mappings[0]), Some(([0, 3, 0, 3], 16.)));
        // Inside the texture: closest reads the texels the UVs fall in,
        // bilinear also the next ones.
        let m = |closest| Mapping {
            uv: [0.3, 0.55, 0.45, 0.55, 0.3, 0.7],
            closest,
            ..s.mappings[0]
        };
        assert_eq!(footprint(&m(true)), Some(([1, 1, 2, 2], 1.)));
        assert_eq!(footprint(&m(false)), Some(([0, 2, 1, 3], 9.)));
    }

    // A footprint past the scan limit is bounded by the whole image, and
    // the quadrature then decides: a dark region still drops out.
    #[test]
    fn large_footprints_use_the_image_bound() {
        let n = 512;
        let mut s = masked(vec![map([0., 1.], [0., 1.])], &[]);
        // Left half bright, right half dark.
        s.pixels = std::sync::Arc::new(
            (0..n * n)
                .map(|i| [0., 0., if i % n < n / 2 { 1. } else { 0. }])
                .collect(),
        );
        let image = Image {
            offset: 0,
            width: n,
            height: n,
            srgb: false,
        };
        for uv in [[0., 0., 1., 0., 0., 1.], [0.5, 0., 1., 0., 1., 1.]] {
            s.mappings.push(Mapping {
                image,
                closest: true,
                cubic: false,
                clip: false,
                mirror: false,
                extend: true,
                uv,
                overlay: None,
            });
            s.triangles.push(Triangle {
                mr: Some(s.mappings.len() - 1),
                ..tri(V::ZERO, V(1., 0., 0.), V(0., 1., 0.), 0)
            });
        }
        assert_eq!(footprint(&s.mappings[0]), None);
        assert_eq!(footprint(&s.mappings[1]), None);
        let e = Emitters::new(&s, 53);
        assert_eq!(e.triangles, [0]);
    }

    // Footprint scans stop at the shared budget; later triangles use the
    // range of their whole image, scanned once, and past the budget [0, 1].
    #[test]
    fn footprint_scans_share_a_budget() {
        let s = masked(
            vec![map([0., 1.], [0., 1.])],
            &[
                (0, true, [0.55, 0.55, 0.7, 0.55, 0.55, 0.7]), // texel (2, 2) only
                (0, true, [0., 0., 1., 0., 0., 1.]),           // the whole image
            ],
        );
        // The 4 x 4 image's blue ranges over 0, 0.5 and 1.
        let mut b = Bounds::new(17.5);
        assert_eq!(b.range(&s.pixels, &s.mappings[0]), (0., 0.));
        assert_eq!(b.range(&s.pixels, &s.mappings[1]), (0., 1.));
        assert_eq!((b.budget, b.whole.len()), (0.5, 1));
        // Past the budget nothing is scanned, and [0, 1] bounds every texel.
        let mut b = Bounds::new(0.5);
        assert_eq!(b.range(&s.pixels, &s.mappings[0]), (0., 1.));
        assert_eq!((b.budget, b.whole.len()), (0.5, 0));
    }

    // Footprints that cover their whole image, however often they repeat
    // it, read the image's cached range: the image is scanned once.
    #[test]
    fn repeated_whole_images_are_scanned_once() {
        let tris: Vec<_> = (0..1000)
            .map(|k| (0, true, [0., 0., 2. + k as f32, 0., 0., 2.]))
            .collect();
        let s = masked(vec![map([0., 1.], [0., 1.])], &tris);
        let mut b = Bounds::new(20.);
        for m in &s.mappings {
            assert_eq!(b.range(&s.pixels, m), (0., 1.));
        }
        assert_eq!((b.budget, b.whole.len()), (4., 1));
        // Without the budget for one scan, every bound is [0, 1] unscanned.
        let mut b = Bounds::new(15.);
        assert_eq!(b.range(&s.pixels, &s.mappings[0]), (0., 1.));
        assert_eq!((b.budget, b.whole.len()), (15., 0));
    }

    // Quadrature takes at most the lookup budget. With too many triangles
    // for even 2 x 2 steps each, the brightest bounds are integrated and
    // the rest stay out of the table, beside every constant emitter.
    #[test]
    fn quadrature_stays_within_its_lookups() {
        let inside = |x: f32, y: f32| [x + 0.05, y + 0.05, x + 0.2, y + 0.05, x + 0.05, y + 0.2];
        let s = masked(
            vec![
                map([0., 1.], [0., 1.]),
                map([0., 1.], [0., 2.]),
                Some(Emission {
                    color: V(1., 0., 0.),
                    blue: None,
                }),
            ],
            &[
                (0, true, inside(0., 0.)),
                (1, true, inside(0., 0.)),
                (0, true, inside(0.75, 0.75)),
                (2, false, [0.; 6]),
            ],
        );
        let all = Emitters::within(&s, 53, SCAN_TOTAL, LOOKUPS);
        assert_eq!(all.triangles, [0, 1, 2, 3]);
        // Room for two triangles at 2 x 2: the strength-2 triangle, then
        // triangle 0 before triangle 2 (equal bounds, lower index first).
        let two = Emitters::within(&s, 53, SCAN_TOTAL, 8.);
        assert_eq!(two.triangles, [0, 1, 3]);
        assert_eq!(two.density_of(2), 0.);
        let none = Emitters::within(&s, 53, SCAN_TOTAL, 3.);
        assert_eq!(none.triangles, [3]);
        assert_eq!(none.cdf, [1.]);
    }

    // Masked triangles whose bounds would draw under 1e-6 of the light
    // samples beside constant emitters stay out of the table.
    #[test]
    fn negligible_masks_are_left_to_bsdf_rays() {
        let bright = |p| {
            Some(Emission {
                color: V(p, 0., 0.),
                blue: None,
            })
        };
        let tris = [
            (0, true, [0.05, 0.05, 0.2, 0.05, 0.05, 0.2]),
            (1, false, [0.; 6]),
        ];
        let e = Emitters::new(
            &masked(vec![map([0., 1.], [0., 1.]), bright(4e7)], &tris),
            53,
        );
        assert_eq!(e.triangles, [1]);
        let e = Emitters::new(
            &masked(vec![map([0., 1.], [0., 1.]), bright(4e5)], &tris),
            53,
        );
        assert_eq!(e.triangles, [0, 1]);
        assert!((probability(&e, 0) - 2. / (2. + 2e5)).abs() < 1e-15);
    }

    #[test]
    fn points_are_uniform_on_the_triangle() {
        let t = tri(V(1., 2., 3.), V(4., 2., 3.), V(1., 5., 4.), 0);
        let n = 256;
        let mut sum = V::ZERO;
        let mut near_a = 0;
        for i in 0..n {
            for j in 0..n {
                let (u, v) = ((i as f64 + 0.5) / n as f64, (j as f64 + 0.5) / n as f64);
                let p = point(&t, u, v);
                // Barycentric coordinates stay inside the triangle.
                let q = p - t.a;
                let (b1, b2) = (u.sqrt() * (1. - v), u.sqrt() * v);
                assert!((q - (t.e1 * b1 + t.e2 * b2)).length() < 1e-12);
                assert!(b1 >= 0. && b2 >= 0. && b1 + b2 <= 1.);
                // The sub-triangle at A scaled by 1/2 holds a quarter of the area.
                if b1 + b2 < 0.5 {
                    near_a += 1;
                }
                sum = sum + p;
            }
        }
        let centroid = t.a + (t.e1 + t.e2) * (1. / 3.);
        assert!((sum * (1. / (n * n) as f64) - centroid).length() < 1e-3);
        assert!((near_a as f64 / (n * n) as f64 - 0.25).abs() < 1e-3);
    }

    #[test]
    fn power_heuristic_weights_sum_to_one() {
        for (a, b) in [(1., 1.), (3., 0.5), (1e-30, 1e30), (2e6, 7.), (0.25, 0.)] {
            let s = mis(a, b) + mis(b, a);
            assert!((s - 1.).abs() < 1e-12, "{a} {b}: {s}");
        }
        assert_eq!(mis(0., 1.), 0.);
        assert_eq!(mis(1., 0.), 1.);
        assert_eq!(mis(1., f64::INFINITY), 0.);
    }
}
