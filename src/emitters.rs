//! Next-event estimation of constant emissive triangles, shared by the CPU
//! renderer and the device packer.
//!
//! A triangle is sampled when its material has constant emission (no `blue`
//! Map Range) with a positive channel sum and it has positive area. One is
//! picked with probability close to area × (Er + Eg + Eb) / total, then a
//! point uniformly over its area. The renderers draw uniforms on a grid of
//! 2^-bits, so the cumulative probabilities are rounded to that grid and
//! each slot's probability is exactly its step. Its area density is that
//! step over its area. A triangle whose step rounds to zero is never light
//! sampled and keeps the full weight of BSDF hits. Light and BSDF samples
//! are combined with the power heuristic.
use crate::{Scene, Triangle, Vec3 as V};

pub struct Emitters {
    /// Triangle indices into `Scene::triangles`, ascending.
    pub triangles: Vec<usize>,
    /// Inclusive cumulative selection probabilities, strictly increasing
    /// multiples of 2^-bits; the last is 1.
    pub cdf: Vec<f64>,
    /// Area density of a point on each slot's triangle: its selection
    /// probability over its area.
    pub density: Vec<f64>,
}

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

/// Point of the triangle at uniform (u, v), uniformly distributed over its area.
pub fn point(t: &Triangle, u: f64, v: f64) -> V {
    let s = u.sqrt();
    t.a + t.e1 * (s * (1. - v)) + t.e2 * (s * v)
}

impl Emitters {
    /// Table for uniforms u = m / 2^bits, m integer: 53 for the CPU sampler
    /// and 24 for the device samplers. bits is at most 53.
    pub fn new(scene: &Scene, bits: i32) -> Self {
        let mut candidates = Vec::new();
        let mut total = 0.;
        for (i, t) in scene.triangles.iter().enumerate() {
            let Some(e) = &scene.emission[t.material] else {
                continue;
            };
            let area = 0.5 * t.e1.cross(t.e2).length();
            let w = area * (e.color.0 + e.color.1 + e.color.2);
            if e.blue.is_none() && w > 0. && w.is_finite() {
                total += w;
                candidates.push((i, area, total));
            }
        }
        let scale = 2f64.powi(bits);
        let (mut triangles, mut cdf, mut density) = (Vec::new(), Vec::new(), Vec::new());
        let mut prev = 0.;
        for (j, &(i, area, acc)) in candidates.iter().enumerate() {
            let k = if j + 1 == candidates.len() {
                scale
            } else {
                (acc / total * scale).round().min(scale)
            };
            if k > prev {
                triangles.push(i);
                cdf.push(k / scale);
                density.push((k - prev) / scale / area);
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
    /// Area density of light-sampling a point on scene triangle `i`; zero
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
                tri(o, x, y, 3),             // blue mask: BSDF hits only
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
