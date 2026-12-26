//! Participating box media: clipping, Beer-Lambert transmittance, the Draine phase function and
//! distance sampling for each scattering event. The CPU renderer uses these in f64; the
//! devices implement the same formulas in f32 (see `~/.cache/br-haze-contract.txt`, v1).
use crate::{Medium, Vec3 as V};
use std::f64::consts::PI;

/// Below this optical depth a medium's free-flight density is treated as uniform over its chord.
const THIN: f64 = 1e-6;

/// A bounded density multiplier sampled at the vertices of a 64³ lattice.
/// Evaluate the same Blender fBM once for all backends. Flat order is X fastest.
#[derive(Clone, Debug, PartialEq)]
pub struct Density {
    /// RGB scattering, extinction and emission at each populated site.
    pub coefficients: Vec<[[f32; 3]; 4]>,
    pub values: Vec<f32>,
    pub indices: Vec<u32>,
    pub shape: [usize; 3],
    pub shell: Vec<[V; 3]>,
    pub partitioned: bool,
    pub mean: f64,
}
const N: usize = 65;
impl Density {
    pub fn new(p: [f32; 17]) -> Self {
        use rayon::prelude::*;
        let remap = |x: f32, i: usize| {
            let t = ((x - p[i]) / (p[i + 1] - p[i])).clamp(0., 1.);
            p[i + 2] * (1. - t) + p[i + 3] * t
        };
        let values: Vec<_> = (0..N * N * N)
            .into_par_iter()
            .map(|i| {
                let uvw = [i % N, i / N % N, i / N / N].map(|v| v as f32 / (N - 1) as f32);
                let radius = (0..3)
                    .map(|k| (uvw[k] - p[10 + k]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                let radial = remap(radius, 13);
                if radial == 0. {
                    return 0.;
                }
                let q = std::array::from_fn(|k| uvw[k] * p[k]);
                radial * remap(crate::noise::distorted(q, p[3], p[4], p[5]), 6)
            })
            .collect();
        let mean = values.iter().map(|&v| v as f64).sum::<f64>() / values.len() as f64;
        Self {
            coefficients: vec![],
            values,
            mean,
            indices: vec![],
            shape: [N; 3],
            shell: vec![],
            partitioned: false,
        }
    }
    // Resolve sparse corners once for all requested coefficient lanes.
    fn at<const L: usize>(&self, pos: V, lanes: [usize; L]) -> [V; L] {
        let [nx, ny, _] = self.shape;
        let p = self.lattice(pos.map(|x| x.clamp(0., 1.))).array();
        let [x, y, z] = std::array::from_fn(|i| (p[i] as usize).min(self.shape[i] - 2));
        let base = x + nx * (y + ny * z);
        let value = |i: usize| {
            let j = if self.indices.is_empty() {
                i
            } else if let Ok(j) = self.indices.binary_search(&(i as u32)) {
                j
            } else {
                return [V::ZERO; L];
            };
            if self.coefficients.is_empty() {
                [V::splat(self.values[j] as f64); L]
            } else {
                lanes.map(|lane| self.coefficients[j][lane].into())
            }
        };
        let mix = |a: [V; L], b: [V; L], t: f64| std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
        let row = |i: usize| mix(value(i), value(i + 1), p[0] - x as f64);
        let plane = |i| mix(row(i), row(i + nx), p[1] - y as f64);
        mix(plane(base), plane(base + nx * ny), p[2] - z as f64)
    }
    fn lattice(&self, p: V) -> V {
        let [x, y, z] = self.shape.map(|n| (n - 1) as f64);
        p * V(x, y, z)
    }

    /// Find successive oriented crossings. Using the nearest face rather than
    /// counting hits avoids double crossings on shared edges. The first exit
    /// determines occupancy even for a camera or shadow origin inside a shell.
    fn crossing(&self, o: V, d: V, t: f64) -> (f64, bool) {
        let mut next = f64::INFINITY;
        let mut exit = false;
        // A partition may cause consecutive entries or exits. Track the
        // last oriented crossing on the incident line, including events
        // behind a camera inside the boundary.
        let mut previous = f64::NEG_INFINITY;
        let mut entered = false;
        for &[v, e, f] in &self.shell {
            let p = d.cross(f);
            let det = e.dot(p);
            if det == 0. {
                continue;
            }
            let q = o - v;
            let x = q.dot(p) / det;
            let y = d.dot(q.cross(e)) / det;
            if x >= 0. && y >= 0. && x + y <= 1. {
                let hit = f.dot(q.cross(e)) / det;
                if hit > t && hit < next {
                    next = hit;
                    exit = det < 0.;
                } else if self.partitioned && hit <= t && hit > previous {
                    previous = hit;
                    entered = det > 0.;
                }
            }
        }
        (next, if self.partitioned { entered } else { exit })
    }
}
/// Visibility and occupancy are independent. Preserve all 32 glass slots.
#[derive(Clone, Copy)]
pub struct Ray {
    pub inside: u32,
    pub kind: u8,
}
impl From<u32> for Ray {
    fn from(inside: u32) -> Self {
        Self { inside, kind: 1 }
    }
}
impl Medium {
    fn active(&self, ray: Ray) -> bool {
        (self.boundary == 0 || ray.inside & (1 << (self.boundary - 1)) != 0)
            && (self.hidden & ray.kind & !8 == 0 || (ray.kind & 8 != 0 && self.hidden & 8 == 0))
    }
    fn local(&self, v: V, w: f64) -> V {
        let Some(rows) = self.world_to_box else {
            return v;
        };
        let [x, y, z] = rows.map(|[x, y, z, t]| V(x, y, z).dot(v) + t * w);
        V(x, y, z)
    }
    fn coefficients<const L: usize>(&self, x: V, lanes: [usize; L]) -> [V; L] {
        let scale = lanes.map(|lane| [self.scatter, self.extinction(), self.emission][lane]);
        let Some(grid) = &self.density else {
            return scale;
        };
        if grid.coefficients.is_empty() && !grid.shell.is_empty() {
            return scale;
        }
        let p = (self.local(x, 1.) - self.min) * (self.max - self.min).map(f64::recip);
        if grid.coefficients.is_empty() {
            let [density] = grid.at(p, [0]);
            scale.map(|v| v * density)
        } else {
            grid.at(p, lanes)
        }
    }
    pub fn scattering_at(&self, x: V, direction: V) -> V {
        if let Some(g) = &self.density
            && !g.shell.is_empty()
            && !g
                .crossing(
                    self.local(x, 1.),
                    if g.partitioned {
                        self.local(direction, 0.)
                    } else {
                        V(1., 0.373, 0.511)
                    },
                    0.,
                )
                .1
        {
            return V::ZERO;
        }
        self.coefficients(x, [0])[0]
    }
    fn steps(&self, d: V, length: f64, rate: f64) -> usize {
        let Some(grid) = &self.density else { return 1 };
        if grid.coefficients.is_empty() && !grid.shell.is_empty() {
            return 1;
        }
        let delta = self.local(d, 0.) * length * (self.max - self.min).map(f64::recip);
        ((grid.lattice(delta).map(f64::abs).largest() * rate).ceil() as usize).clamp(1, 4096)
    }
    fn interval(&self, o: V, d: V, t: f64, end: f64) -> (f64, bool) {
        if let Some(grid) = &self.density
            && !grid.shell.is_empty()
        {
            let (next, exit) = grid.crossing(self.local(o, 1.), self.local(d, 0.), t);
            (end.min(next), exit)
        } else {
            (end, true)
        }
    }

    /// Piecewise constant extinction proposal, with escape probability
    /// redistributed uniformly. Keep a uniform tail even for opaque rays:
    /// a midpoint may miss a narrow lobe, and RGB channels can be clear.
    fn proposal(&self, o: V, d: V, a: f64, b: f64, v: Option<f64>, query: f64) -> (f64, f64) {
        let mut draw = v;
        let mut t = query;
        loop {
            let mut tau = 0.;
            let mut pdf = 0.;
            let mut start = a;
            while start < b {
                let (stop, occupied) = self.interval(o, d, start, b);
                if occupied {
                    let n = self.steps(d, stop - start, 2.);
                    let dt = (stop - start) / n as f64;
                    for i in 0..n {
                        let left = start + i as f64 * dt;
                        let rate = self.coefficients(o + d * (left + 0.5 * dt), [1])[0]
                            .dot(V::splat(1. / 3.));
                        let end = tau + rate * dt;
                        if let Some(u) = draw
                            && rate > 0.
                            && u < 0.98 * (1. - (-end).exp())
                        {
                            t = (left + (-(1. - u / 0.98).ln() - tau) / rate)
                                .max(left)
                                .min(stop);
                            draw = None;
                        }
                        if draw.is_none()
                            && t >= left
                            && (if i + 1 == n {
                                t <= stop
                            } else {
                                t < start + (i + 1) as f64 * dt
                            })
                        {
                            pdf = rate * (-(tau + rate * (t - left))).exp();
                        }
                        tau = end;
                    }
                }
                start = stop;
            }
            let tail = 0.02 + 0.98 * (-tau).exp();
            let Some(u) = draw.take() else {
                return (t, 0.98 * pdf + tail / (b - a));
            };
            t = (a + (b - a) * (u - (1. - tail)) / tail).clamp(a, b);
        }
    }
    fn field_proposal(&self) -> bool {
        self.density.is_some()
    }
    #[cfg(test)]
    pub fn clip(&self, o: V, d: V, t0: f64, t1: f64) -> Option<(f64, f64)> {
        self.clip_ray(o, d, t0, t1, 1)
    }

    /// Positive-length part of the ray segment inside this medium.
    fn clip_ray(&self, o: V, d: V, t0: f64, t1: f64, kind: u8) -> Option<(f64, f64)> {
        if self.open_sheet {
            // The lattice bounds control interpolation, not containment.
            return (t1.is_finite() && t0 < t1).then_some((t0, t1));
        }
        if !self.points.is_empty() {
            // A point does not initialize the camera volume stack. After
            // crossing its front, Cycles skips the same primitive until
            // another front is crossed. Then its back can pop the cloud.
            let inv = d.dot(d).recip();
            let (mut first, mut second, mut back) = (t1, t1, t1);
            let mut inside = 0_f64;
            for &[x, y, z, r] in &self.points {
                let delta = V(x, y, z) - o;
                let center = delta.dot(d) * inv;
                let perp = delta - d * center;
                let chord = r * r - perp.dot(perp);
                if chord >= 0. {
                    let half = (chord * inv).sqrt();
                    let front = center - half;
                    if front < 0. {
                        inside = inside.max(center + half);
                    } else if front < first {
                        second = first;
                        first = front;
                        back = center + half;
                    } else {
                        second = second.min(front);
                    }
                }
            }
            let mut end = t1;
            if inside > 0. && kind != 1 {
                first = 0.;
                if !self.cull_point_exits {
                    end = end.min(inside);
                }
            } else if !self.cull_point_exits {
                if second < back {
                    end = end.min(back);
                }
                if inside > first {
                    end = end.min(inside);
                }
            }
            let start = first.max(t0);
            return (end.is_finite() && start < end).then_some((start, end));
        }
        // Do not normalize d here. The slab parameters remain world distances.
        let (o, d) = (self.local(o, 1.), self.local(d, 0.));
        let (mut lo, mut hi) = (t0, t1);
        for &[x, y, z, h] in &self.planes {
            let n = V(x, y, z);
            let dist = h - n.dot(o);
            let rate = n.dot(d);
            if rate > 0. {
                hi = hi.min(dist / rate);
            } else if rate < 0. {
                lo = lo.max(dist / rate);
            } else if dist < 0. {
                return None;
            }
        }
        let (o, d, min, max) = (o.array(), d.array(), self.min.array(), self.max.array());
        for k in 0..3 {
            if d[k] == 0. {
                if o[k] < min[k] || o[k] > max[k] {
                    return None;
                }
                continue;
            }
            let (a, b) = ((min[k] - o[k]) / d[k], (max[k] - o[k]) / d[k]);
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
        }
        (lo < hi).then_some((lo, hi))
    }
    pub fn extinction(&self) -> V {
        self.scatter + self.absorb
    }
    pub fn phase_at(&self, x: V) -> Phase {
        if let Some(grid) = &self.density
            && !grid.coefficients.is_empty()
        {
            let p = (self.local(x, 1.) - self.min) * (self.max - self.min).map(f64::recip);
            let [V(g, a, w)] = grid.at(p, [3]);
            if w != 0. {
                return Phase(g / w.abs(), a / w.abs(), w < 0.);
            }
        }
        Phase(self.g, self.alpha, false)
    }
    pub fn phase(&self, mu: f64) -> f64 {
        Phase(self.g, self.alpha, false).eval(mu)
    }
}

pub struct Phase(pub f64, pub f64, pub bool);
impl Phase {
    /// Draine phase function, normalised over the sphere; Henyey-Greenstein when alpha = 0.
    /// mu is the cosine between the incident direction of travel and the scattered one:
    /// dot(ray direction, direction to the light) for light reaching the eye along the ray.
    pub fn eval(&self, mu: f64) -> f64 {
        if self.2 {
            return self.fournier()(mu).0;
        }
        let (g, a) = (self.0, self.1);
        let hg = (1. - g * g) / (4. * PI * (1. + g * g - 2. * g * mu).powf(1.5));
        hg * (1. + a * mu * mu) / (1. + a * (1. + 2. * g * g) / 3.)
    }

    // Cycles volume_util.h (Blender Foundation, Apache-2.0). Return
    // solid-angle density and the integrated forward cone probability.
    fn fournier(&self) -> impl Fn(f64) -> (f64, f64) {
        // Inversion queries the same phase at 32 different angles.
        let k = 4. / (3. * (self.0 - 1.).powi(2));
        let r = k * 0.5 - 1.;
        let v = if r.abs() < 1e-6 {
            -2. * self.1
        } else {
            -(2. * self.1 * r).ln_1p() / r.ln_1p()
        };
        let c = if (k - 1.).abs() < 1e-6 {
            -v
        } else {
            (-v * k.ln()).exp_m1() / (k - 1.)
        };
        move |mu| {
            if mu.abs() >= 1. {
                return (0., if mu < 0. { 1. } else { 0. });
            }
            let s = 0.5 * (1. - mu);
            let d = k * s;
            let t = 1. - d;
            let (pdf, cdf) = if t.abs() < 1e-3 {
                (
                    v * ((v - 1.) - (v + 1.) / s) / 2.
                        + v * (v + 1.) * t * (2. * (v - 1.) - (2. * v + 1.) / s) / 6.,
                    1. + v * (1. - s) * (1. - 0.5 * (v + 1.) * t),
                )
            } else {
                let p = d.powf(v);
                (
                    (v * t - (1. - p) + (d * (1. - p) - v * t) / s) / (t * t * p),
                    (1. - p * d - (1. - p) * s) / (t * p),
                )
            };
            (
                ((pdf + 0.25 * c * (3. * mu * mu - 1.)) / (4. * PI)).max(0.),
                cdf + c * mu * (1. - mu * mu) / 8.,
            )
        }
    }
    pub fn sample(&self, u: f64) -> (f64, f64) {
        if self.2 {
            let cone = self.fournier();
            let (mut lo, mut hi) = (-1., 1.);
            for _ in 0..32 {
                let mid = (lo + hi) * 0.5;
                if cone(mid).1 > u {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return ((lo + hi) * 0.5, 1.);
        }
        let g = self.0.abs();
        let ratio = (1. - g) / (1. - g + 2. * g * u);
        let z = (1. - 2. * (1. - u) * (1. + g * u) * ratio * ratio).clamp(-1., 1.);
        (
            if self.0 < 0. { -z } else { z },
            (1. + self.1 * z * z) / (1. + self.1 * (1. + 2. * g * g) / 3.),
        )
    }
}

/// Beer-Lambert transmittance along o + t d for t in [0, t1]: every medium adds its
/// extinction times its clipped length. d must be unit length; t1 may be infinite.
pub fn transmittance(media: &[Medium], o: V, d: V, t1: f64) -> V {
    transmittance_active(
        media,
        Ray {
            inside: u32::MAX,
            kind: 32,
        },
        o,
        d,
        t1,
    )
}

pub fn transmittance_active(media: &[Medium], inside: impl Into<Ray>, o: V, d: V, t1: f64) -> V {
    integrate(media, inside.into(), o, d, t1, false).transmittance
}

/// Integral of transmittance times emission on a unit-direction path segment.
/// Split at box boundaries, then integrate all overlapping fields in order. Re-sum active coefficients to avoid
/// cancellation when a dense medium ends inside a weaker one.
pub fn emission(media: &[Medium], o: V, d: V, tend: f64) -> V {
    emission_active(media, u32::MAX, o, d, tend)
}

pub fn emission_active(media: &[Medium], inside: impl Into<Ray>, o: V, d: V, tend: f64) -> V {
    let inside = inside.into();
    if !media.iter().any(|m| m.emission != V::ZERO) {
        return V::ZERO;
    }
    let end = emission_end(media, inside, o, d, tend);
    integrate(media, inside, o, d, end, true).emission
}

pub struct Segment {
    pub emission: V,
    pub transmittance: V,
}

/// Emission and attenuation share all midpoint samples unless an open
/// sheet attenuates a finite source on a ray that escapes to the world.
pub fn transport_active(media: &[Medium], ray: Ray, o: V, d: V, tend: f64) -> Segment {
    let emitting = media.iter().any(|m| m.emission != V::ZERO);
    let end = if emitting {
        emission_end(media, ray, o, d, tend)
    } else {
        tend
    };
    let mut segment = integrate(media, ray, o, d, end, emitting);
    if end != tend {
        segment.transmittance = transmittance_active(media, ray, o, d, tend);
    }
    segment
}

fn emission_end(media: &[Medium], inside: Ray, o: V, d: V, tend: f64) -> f64 {
    if tend.is_infinite() && media.iter().any(|m| m.open_sheet && m.active(inside)) {
        media
            .iter()
            .filter(|m| m.emission != V::ZERO && m.active(inside))
            .filter_map(|m| m.clip_ray(o, d, 0., tend, inside.kind))
            .map(|(_, end)| end)
            .fold(0., f64::max)
    } else {
        tend
    }
}

fn integrate(media: &[Medium], inside: Ray, o: V, d: V, tend: f64, emitting: bool) -> Segment {
    let (mut t, mut tr, mut sum) = (0., V::splat(1.), V::ZERO);
    let mut active = Vec::new();
    loop {
        let mut next = f64::INFINITY;
        active.clear();
        for m in media.iter().filter(|m| m.active(inside)) {
            if let Some((a, b)) = m.clip_ray(o, d, t, tend, inside.kind) {
                if a > t {
                    next = next.min(a);
                } else {
                    let (end, occupied) = m.interval(o, d, t, b);
                    next = next.min(end);
                    if occupied {
                        active.push(m);
                    }
                }
            }
        }
        if !next.is_finite() {
            return Segment {
                emission: sum,
                transmittance: tr,
            };
        }
        let n = active
            .iter()
            .map(|m| m.steps(d, next - t, 4.))
            .max()
            .unwrap_or(1);
        let length = (next - t) / n as f64;
        for j in 0..n {
            let a = t + j as f64 * length;
            let x = o + d * (a + 0.5 * length);
            let (mut k, mut source) = (V::ZERO, V::ZERO);
            for m in &active {
                if emitting {
                    let [extinction, emission] = m.coefficients(x, [1, 2]);
                    k = k + extinction;
                    source = source + emission;
                } else {
                    k = k + m.coefficients(x, [1])[0];
                }
            }
            if emitting {
                let integral = k.map(|v| {
                    if v == 0. {
                        length
                    } else {
                        -(-v * length).exp_m1() / v
                    }
                });
                sum = sum + tr * source * integral;
            }
            tr = tr * k.map(|v| (-v * length).exp());
        }
        t = next;
    }
}

type Parts = Vec<(f64, f64, f64)>;

/// Clipped interval and selection weight of every scattering medium on the segment, and their sum.
fn selection(media: &[Medium], inside: impl Into<Ray>, o: V, d: V, tend: f64) -> (Parts, f64) {
    let inside = inside.into();
    let mean = |x: V| (x.0 + x.1 + x.2) / 3.;
    let mut parts = vec![(0., 0., 0.); media.len()];
    let mut total = 0.;
    for (i, m) in media.iter().enumerate().filter(|(_, m)| m.active(inside)) {
        let s = mean(m.scatter) * m.density.as_ref().map_or(1., |g| g.mean);
        if s <= 0. {
            continue;
        }
        let Some((a, b)) = m.clip_ray(o, d, 0., tend, inside.kind) else {
            continue;
        };
        let (l, k) = (b - a, mean(m.extinction()));
        let w = if m.density.is_some() || k * l < THIN {
            s * l
        } else {
            s / k * -(-k * l).exp_m1()
        };
        parts[i] = (a, b, w);
        total += w;
    }
    (parts, total)
}

/// Each scattering medium on the segment with its clipped interval, and the joint density
/// with which [`sample_active`] picks that medium at distance `t(index, start, end)`.
/// A light-centered distance proposal combines with it by the balance heuristic.
pub fn densities(
    media: &[Medium],
    inside: impl Into<Ray>,
    o: V,
    d: V,
    tend: f64,
    mut visit: impl FnMut(usize, f64, f64, &dyn Fn(f64) -> f64),
) {
    let inside = inside.into();
    let mean = |x: V| (x.0 + x.1 + x.2) / 3.;
    let (parts, total) = selection(media, inside, o, d, tend);
    if !(total > 0. && total.is_finite()) {
        return;
    }
    for (i, &(a, b, w)) in parts[..media.len()].iter().enumerate() {
        if w <= 0. {
            continue;
        }
        let (l, k) = (b - a, mean(media[i].extinction()));
        let uniform = media[i].density.is_some() || k * l < THIN;
        visit(i, a, b, &|t: f64| {
            if !(a..=b).contains(&t) {
                0.
            } else if media[i].field_proposal() {
                w / total * media[i].proposal(o, d, a, b, None, t).1
            } else if uniform {
                w / total / l
            } else {
                w / total * k * (-k * (t - a)).exp() / -(-k * l).exp_m1()
            }
        });
    }
}

/// A scattering distance chosen by [`sample`].
#[derive(Debug, Clone, Copy)]
pub struct Scatter {
    pub t: f64,
    /// Index of the medium whose scattering this sample estimates.
    pub medium: usize,
    /// Joint density of (t, medium).
    pub pdf: f64,
}

/// Chooses one scattering distance on [0, tend] for the in-scattering estimate
/// sum_i integral T(t) sigma_s,i(t) L_i(t) dt. Medium i is chosen with probability W_i / W,
/// W_i = mean(sigma_s,i) / mean(sigma_t,i) * (1 - exp(-mean(sigma_t,i) l_i)), and t within
/// its clipped interval by the truncated exponential of mean(sigma_t,i) (uniform when the
/// chord is optically thin). Grids use an optical-depth mixture and mean scatter times chord length
/// for selection, applying local scatter at the sampled point. None when no medium on the segment scatters.
pub fn sample(media: &[Medium], o: V, d: V, tend: f64, u: f64, v: f64) -> Option<Scatter> {
    sample_active(media, u32::MAX, o, d, tend, u, v)
}

pub fn sample_active(
    media: &[Medium],
    inside: impl Into<Ray>,
    o: V,
    d: V,
    tend: f64,
    u: f64,
    v: f64,
) -> Option<Scatter> {
    let inside = inside.into();
    let mean = |x: V| (x.0 + x.1 + x.2) / 3.;
    let (parts, total) = selection(media, inside, o, d, tend);
    if !(total > 0. && total.is_finite()) {
        return None;
    }
    let mut run = 0.;
    let mut pick = None;
    for (i, &(_, _, w)) in parts[..media.len()].iter().enumerate() {
        if w > 0. {
            pick = Some(i);
            run += w;
            if u * total < run {
                break;
            }
        }
    }
    let i = pick?;
    let (a, b, w) = parts[i];
    let (l, k) = (b - a, mean(media[i].extinction()));
    let (t, q) = if media[i].field_proposal() {
        media[i].proposal(o, d, a, b, Some(v), 0.)
    } else if media[i].density.is_some() || k * l < THIN {
        (a + v * l, 1. / l)
    } else {
        let e = (-k * l).exp_m1();
        let t = (a - (v * e).ln_1p() / k).clamp(a, b);
        (t, k * (-k * (t - a)).exp() / -e)
    };
    Some(Scatter {
        t,
        medium: i,
        pdf: w / total * q,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn medium(
        min: [f64; 3],
        max: [f64; 3],
        s: [f64; 3],
        a: [f64; 3],
        g: f64,
        alpha: f64,
    ) -> Medium {
        Medium {
            world_to_box: None,
            planes: Vec::new(),
            points: Vec::new(),
            cull_point_exits: false,
            exit_priority: false,
            min: V(min[0], min[1], min[2]),
            max: V(max[0], max[1], max[2]),
            scatter: V(s[0], s[1], s[2]),
            absorb: V(a[0], a[1], a[2]),
            emission: V::ZERO,
            g,
            alpha,
            interior: false,
            open_sheet: false,
            boundary: 0,
            hidden: 0,
            density: None,
        }
    }
    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-300)
    }

    #[test]
    fn clip_handles_inside_axis_parallel_and_escape() {
        let m = medium([-1., -1., -1.], [1., 1., 1.], [1.; 3], [0.; 3], 0., 0.);
        // Origin inside: the chord starts at 0.
        assert_eq!(
            m.clip(V::ZERO, V(1., 0., 0.), 0., f64::INFINITY),
            Some((0., 1.))
        );
        // From outside along an axis, ending inside at a surface hit.
        assert_eq!(
            m.clip(V(-3., 0., 0.), V(1., 0., 0.), 0., 2.5),
            Some((2., 2.5))
        );
        // Parallel to a slab and outside it: empty, without NaN.
        assert_eq!(
            m.clip(V(-3., 2., 0.), V(1., 0., 0.), 0., f64::INFINITY),
            None
        );
        // Grazing the closed face counts as inside but has zero width elsewhere.
        assert_eq!(
            m.clip(V(-3., 1., 0.), V(1., 0., 0.), 0., f64::INFINITY),
            Some((2., 4.))
        );
        // Behind the origin and beyond a hit.
        assert_eq!(
            m.clip(V(3., 0., 0.), V(1., 0., 0.), 0., f64::INFINITY),
            None
        );
        assert_eq!(m.clip(V(-3., 0., 0.), V(1., 0., 0.), 0., 1.), None);
    }

    #[test]
    fn transmittance_is_beer_lambert_and_overlaps_add() {
        // The reference overlap case: A only tau .8, A + B partial overlap tau 2.8.
        let a = medium(
            [-0.5, -5., -5.],
            [0.5, 5., 5.],
            [0.4, 0.4, 0.4],
            [0.4, 0.4, 0.4],
            0.,
            0.,
        );
        let b = medium(
            [0., -5., -5.],
            [1., 5., 5.],
            [1., 1., 1.],
            [1., 1., 1.],
            0.3,
            0.,
        );
        let (o, d) = (V(-4., 0., 0.), V(1., 0., 0.));
        let t = transmittance(std::slice::from_ref(&a), o, d, f64::INFINITY);
        assert!(close(t.0, (-0.8f64).exp(), 1e-12));
        let t = transmittance(&[a, b], o, d, f64::INFINITY);
        assert!(close(t.0, (-2.8f64).exp(), 1e-12));
        // Camera inside, coloured extinction (Liberty Prime's nave), stopped by a surface.
        let air = [0.004704, 0.008172, 0.01056];
        let nave = medium(
            [-13., 0.49, -6.27999973],
            [13., 15.29, 22.72],
            air,
            [0.; 3],
            0.31,
            0.61,
        );
        let t = transmittance(&[nave], V(0., 1., 0.), V(0., 1., 0.), 10.);
        for (c, s) in t.array().into_iter().zip(air) {
            assert!(close(c, (-10. * s).exp(), 1e-12));
        }
        assert_eq!(transmittance(&[], o, d, 1.), V(1., 1., 1.));
    }

    #[test]
    fn phase_is_normalised_and_matches_draine_moments() {
        let n = 200_000;
        for (g, alpha, mean) in [
            (0., 0., 0.),
            (0.31, 0., 0.31),
            (-0.6, 0., -0.6),
            (0.31, 0.61, 0.346687),
        ] {
            let m = medium([0.; 3], [1.; 3], [1.; 3], [0.; 3], g, alpha);
            let (mut sum, mut first) = (0., 0.);
            for j in 0..n {
                let mu = -1. + (j as f64 + 0.5) * 2. / n as f64;
                let p = m.phase(mu) * 2. * PI * 2. / n as f64;
                sum += p;
                first += p * mu;
            }
            assert!(close(sum, 1., 1e-6), "{g} {alpha} {sum}");
            assert!((first - mean).abs() < 1e-5, "{g} {alpha} {first}");
        }
        // Cycles phase_draine at mu = cos(150 deg): ~/.cache/br-haze-graphs/notes.txt.
        let m = medium([0.; 3], [1.; 3], [1.; 3], [0.; 3], 0.31, 0.61);
        assert!(close(m.phase((150f64).to_radians().cos()), 0.04044, 1e-3));
    }

    /// Mean of the estimator T(t) sigma_s,i f_i(t) / pdf over a stratified grid of (u, v),
    /// against midpoint quadrature of sum_i integral T sigma_s,i f_i dt.
    #[test]
    fn single_scatter_estimator_is_unbiased() {
        let media = [
            medium(
                [-2., -1., -1.],
                [1., 1., 1.],
                [0.3, 0.5, 0.7],
                [0.1, 0., 0.2],
                0.31,
                0.61,
            ),
            medium(
                [0., -1., -1.],
                [3., 1., 1.],
                [2., 0., 1.],
                [0., 0., 0.],
                -0.4,
                0.,
            ),
            // Optically thin and absorbing only: never chosen, still attenuates.
            medium(
                [-0.5, -1., -1.],
                [0.5, 1., 1.],
                [0.; 3],
                [0.5, 0.5, 0.5],
                0.,
                0.,
            ),
            medium([2.5, -1., -1.], [2.6, 1., 1.], [1e-9; 3], [0.; 3], 0., 0.),
        ];
        let (o, d, tend) = (V(-4., 0.2, 0.), V(1., 0., 0.), 6.4);
        let light = V(0.5, 1.5, 0.3);
        // In-scattered radiance shape for medium i at x: phase * 1/r^2.
        let f = |i: usize, t: f64| {
            let x = o + d * t;
            let w = light - x;
            let r2 = w.dot(w);
            media[i].scatter * (media[i].phase(d.dot(w * r2.sqrt().recip())) / r2)
        };
        let n = 1 << 21;
        let mut exact = V::ZERO;
        for j in 0..n {
            let t = (j as f64 + 0.5) * tend / n as f64;
            let x = o + d * t;
            for (i, m) in media.iter().enumerate() {
                let inside =
                    (0..3).all(|k| (m.min.array()[k]..=m.max.array()[k]).contains(&x.array()[k]));
                if inside {
                    exact = exact + transmittance(&media, o, d, t) * f(i, t) * (tend / n as f64);
                }
            }
        }
        let side = 1024;
        let mut sum = V::ZERO;
        for a in 0..side {
            for b in 0..side {
                let (u, v) = (
                    (a as f64 + 0.5) / side as f64,
                    (b as f64 + 0.5) / side as f64,
                );
                let s = sample(&media, o, d, tend, u, v).unwrap();
                assert!(s.t >= 0. && s.t <= tend && s.pdf > 0.);
                sum = sum + transmittance(&media, o, d, s.t) * f(s.medium, s.t) * (1. / s.pdf);
            }
        }
        let mean = sum * (1. / (side * side) as f64);
        for (m, e) in mean.array().into_iter().zip(exact.array()) {
            assert!(close(m, e, 2e-3), "{mean:?} {exact:?}");
        }
        // Nothing scatters on a segment that misses every scattering medium.
        assert!(sample(&media, V(-4., 5., 0.), d, f64::INFINITY, 0.5, 0.5).is_none());
        assert!(sample(&media[2..3], o, d, tend, 0.5, 0.5).is_none());
    }
}
