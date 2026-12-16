//! Next-event estimation of constant emissive triangles, shared by the CPU
//! renderer and the device packer.
//!
//! A triangle is sampled when its material has constant emission (no `blue`
//! Map Range) with a positive channel sum and it has positive area. One is
//! picked with probability proportional to area × (Er + Eg + Eb), then a
//! point uniformly over its area, so the area density of a point on any
//! sampled triangle is (Er + Eg + Eb) / total and needs no per-triangle data.
//! Light and BSDF samples are combined with the power heuristic.
use crate::{Emission, Scene, Triangle, Vec3 as V};

pub struct Emitters {
    /// Triangle indices into `Scene::triangles`, in scene order.
    pub triangles: Vec<usize>,
    /// Inclusive normalized cumulative selection probabilities; the last is 1.
    pub cdf: Vec<f64>,
    /// Sum of area × channel sum over the sampled triangles.
    pub total: f64,
}

/// Selection weight of an emission color.
pub fn power(e: V) -> f64 {
    e.0 + e.1 + e.2
}

/// The emission of `e` is sampled as a light when it is constant and nonzero.
pub fn sampled(e: &Emission) -> bool {
    e.blue.is_none() && power(e.color) > 0.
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
    pub fn new(scene: &Scene) -> Self {
        let mut triangles = Vec::new();
        let mut cdf = Vec::new();
        let mut total = 0.;
        for (i, t) in scene.triangles.iter().enumerate() {
            let Some(e) = &scene.emission[t.material] else {
                continue;
            };
            let w = 0.5 * t.e1.cross(t.e2).length() * power(e.color);
            if sampled(e) && w > 0. && w.is_finite() {
                total += w;
                triangles.push(i);
                cdf.push(total);
            }
        }
        for c in &mut cdf {
            *c /= total;
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.;
        }
        Self {
            triangles,
            cdf,
            total,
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
        let span = self.cdf[k] - lo;
        let r = if span > 0. { (u - lo) / span } else { 0. };
        (k, r.clamp(0., 1. - f64::EPSILON / 2.))
    }
    /// Area density of sampling a point on a sampled triangle with emission `e`.
    pub fn area_pdf(&self, e: V) -> f64 {
        power(e) / self.total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MapRange;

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
            ],
            ..Default::default()
        }
    }

    #[test]
    fn selects_constant_emitters_by_power() {
        let s = scene();
        let e = Emitters::new(&s);
        assert_eq!(e.triangles, [1, 3, 6]);
        let weights = [6., 1., 0.03];
        let total: f64 = weights.iter().sum();
        assert!((e.total - total).abs() < 1e-12);
        let mut acc = 0.;
        for (c, w) in e.cdf.iter().zip(weights) {
            acc += w / total;
            assert!((c - acc).abs() < 1e-12);
        }
        assert_eq!(*e.cdf.last().unwrap(), 1.);
        // Selection probability / area = channel sum / total for each emitter,
        // so the area densities integrate to one over the sampled triangles.
        let mut integral = 0.;
        for (k, &i) in e.triangles.iter().enumerate() {
            let t = &s.triangles[i];
            let area = 0.5 * t.e1.cross(t.e2).length();
            let p = e.cdf[k] - if k == 0 { 0. } else { e.cdf[k - 1] };
            let color = s.emission[t.material].unwrap().color;
            assert!((p / area - e.area_pdf(color)).abs() < 1e-9 * e.area_pdf(color));
            integral += e.area_pdf(color) * area;
        }
        assert!((integral - 1.).abs() < 1e-12);
        assert!(Emitters::new(&Scene::default()).is_empty());
    }

    #[test]
    fn pick_follows_the_cdf_and_remaps_uniformly() {
        let e = Emitters::new(&scene());
        let n = 100_000;
        let mut counts = [0usize; 3];
        let mut mean = [0f64; 3];
        for i in 0..n {
            let u = (i as f64 + 0.5) / n as f64;
            let (k, r) = e.pick(u);
            assert!((0. ..1.).contains(&r));
            counts[k] += 1;
            mean[k] += r;
        }
        for k in 0..3 {
            let p = e.cdf[k] - if k == 0 { 0. } else { e.cdf[k - 1] };
            assert!((counts[k] as f64 / n as f64 - p).abs() < 2. / n as f64);
            assert!((mean[k] / counts[k] as f64 - 0.5).abs() < 0.01);
        }
        assert_eq!(e.pick(0.).0, 0);
        assert_eq!(e.pick(1. - 1e-17).0, 2);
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
