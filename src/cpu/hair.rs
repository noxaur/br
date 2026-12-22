// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
// Adapted for br from Cycles bsdf_hair.h (copyright 2009-2010 Sony Pictures
// Imageworks Inc., et al., 2011-2022 Blender Foundation, BSD-3-Clause) and
// bsdf_principled_hair_chiang.h (copyright 2018-2022 Blender Foundation,
// Apache-2.0).
//! Cycles Hair BSDF and Chiang Principled Hair. Both scatter over the whole
//! sphere around the strand tangent, so values already include the cosine and
//! the integrator must not apply its own or cull the lower hemisphere.
//! `wi` is the direction back along the incoming ray and `wo` the sampled or
//! light direction, as in Cycles.
#[path = "huang.rs"]
mod huang;
use br::Vec3 as V;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy)]
pub struct Hair {
    kind: u8,
    weights: V,
    /// Reflectance of the legacy lobes, absorption coefficient for Chiang.
    color: V,
    tangent: V,
    normal: V,
    /// Legacy: roughness U, roughness V, offset. Chiang: longitudinal
    /// variance, logistic scale, cuticle tilt.
    a: f64,
    b: f64,
    offset: f64,
    eta: f64,
    m0: f64,
    h: f64,
}

fn cos_from_sin(s: f64) -> f64 {
    (1. - s * s).max(0.).sqrt()
}
fn safe_asin(x: f64) -> f64 {
    x.clamp(-1., 1.).asin()
}
fn gray(c: V) -> f64 {
    c.dot(V(0.2126, 0.7152, 0.0722))
}
fn fresnel(cosi: f64, eta: f64) -> f64 {
    let c = cosi.abs();
    let g = eta * eta - 1. + c * c;
    if g <= 0. {
        return 1.;
    }
    let g = g.sqrt();
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.) / (c * (g - c) + 1.);
    0.5 * a * a * (1. + b * b)
}
fn logistic(x: f64, s: f64) -> f64 {
    let v = (-x.abs() / s).exp();
    v / (s * (1. + v) * (1. + v))
}
fn logistic_cdf(x: f64, s: f64) -> f64 {
    (1. + (-x / s).exp()).recip()
}
fn trimmed_logistic(x: f64, s: f64) -> f64 {
    let scale = 1. - 2. * logistic_cdf(-PI, s);
    if scale == 0. {
        0.
    } else {
        logistic(x, s) / scale
    }
}
fn sample_trimmed_logistic(u: f64, s: f64) -> f64 {
    let low = logistic_cdf(-PI, s);
    let x = -s * ((u * (1. - 2. * low) + low).recip() - 1.).ln();
    x.clamp(-PI, PI)
}
fn wrap_angle(a: f64) -> f64 {
    (a + PI) - TAU * ((a + PI) / TAU).floor() - PI
}
fn delta_phi(p: usize, gamma_o: f64, gamma_t: f64) -> f64 {
    2. * p as f64 * gamma_t - 2. * gamma_o + p as f64 * PI
}
fn bessel_i0(x: f64) -> f64 {
    let x = x * x;
    let mut value = 1. + 0.25 * x;
    let mut power = x * x;
    let mut factorial = 1f64;
    let mut four = 16f64;
    for i in 2..10 {
        factorial *= (i * i) as f64;
        let next = value + power / (four * factorial);
        if next == value {
            break;
        }
        value = next;
        power *= x;
        four *= 4.;
    }
    value
}
fn log_bessel_i0(x: f64) -> f64 {
    if x > 12. {
        x + 0.5 * ((8. * x).recip() - TAU.ln() - x.ln())
    } else {
        bessel_i0(x).ln()
    }
}
// Cycles truncates ln 2 in its narrow-lobe branch. Keep its value.
#[allow(clippy::approx_constant)]
const CYCLES_LN_2: f64 = 0.6931;
fn longitudinal(sin_i: f64, cos_i: f64, sin_o: f64, cos_o: f64, v: f64) -> f64 {
    let inv = v.recip();
    let (c, s) = (cos_i * cos_o * inv, sin_i * sin_o * inv);
    if v <= 0.1 {
        (log_bessel_i0(c) - s - inv + CYCLES_LN_2 + (0.5 * inv).ln()).exp()
    } else {
        (-s).exp() * bessel_i0(c) / (inv.sinh() * 2. * v)
    }
}

/// Everything Chiang evaluation and sampling share for one view direction.
struct Lobes {
    frame: [V; 3],
    sin_o: f64,
    cos_o: f64,
    phi_o: f64,
    gamma_o: f64,
    gamma_t: f64,
    weights: [V; 4],
    energy: [f64; 4],
    angles: [f64; 6],
}

impl Hair {
    /// `normal` is the shading normal, `across` the signed ribbon coordinate
    /// in [-1, 1] (None on triangles), `axis` the strand direction or the
    /// triangle edges (dPdu, dPdv). `blur` is the Filter Glossy roughness
    /// floor, which Cycles applies to Chiang but not to the legacy lobes.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lobe: &br::HairLobe,
        color: V,
        normal: V,
        geometric: V,
        view: V,
        axis: [V; 2],
        across: Option<f64>,
        blur: f64,
        coverage: f64,
    ) -> Option<Self> {
        let p = lobe.params.map(f64::from);
        let linked = lobe.tangent.dot(lobe.tangent) > 1e-24;
        if lobe.kind < 2 {
            // Cycles uses dPdv and no offset away from curves.
            let tangent = if linked {
                lobe.tangent
            } else if across.is_some() {
                axis[0]
            } else {
                axis[1]
            };
            let offset = if linked || across.is_some() {
                -p[0]
            } else {
                0.
            };
            return (tangent.dot(tangent) > 0.).then(|| Self {
                kind: lobe.kind,
                weights: V::ZERO,
                color,
                tangent: tangent.unit(),
                normal,
                a: p[1].clamp(0.001, 1.),
                b: p[2].clamp(0.001, 1.),
                offset,
                eta: 1.,
                m0: 0.,
                h: 0.,
            });
        }
        let x = axis[0];
        if x.dot(x) <= 0. {
            return None;
        }
        let x = x.unit();
        let y = x.cross(view).unit();
        let z = x.cross(y).unit();
        if lobe.kind == 3 {
            let b = p[1].clamp(0.001, 1000.);
            let b = b.min(b.recip());
            let projected = lobe.major - x * lobe.major.dot(x);
            let major = if b != 1. && projected.dot(projected) > 1e-12 {
                projected.unit()
            } else {
                y
            };
            let ix = major.dot(view);
            let iz = major.cross(x).dot(view);
            let radius = (1. - (1. - b * b) * ix * ix / (ix * ix + iz * iz).max(1e-20)).sqrt();
            return Some(Self {
                kind: 3,
                weights: lobe.tangent.max(V::ZERO),
                color,
                tangent: x,
                normal: major,
                a: p[0].max(blur).clamp(0.001, 1.),
                b,
                offset: -p[4],
                eta: p[3].max(0.001),
                m0: coverage.max(1e-6) / radius,
                h: (across.map_or_else(|| -normal.dot(y), |v| -v) / radius).clamp(-1., 1.),
            });
        }
        let pow = |v: f64, n: i32| v.powi(n);
        let v = p[0].clamp(0.001, 1.);
        let s = p[1].clamp(0.001, 1.);
        let m0 = ((1. - p[2].clamp(0., 1.)) * v).clamp(0.001, 1.);
        let variance = |v: f64| pow(0.726 * v + 0.812 * v * v + 3.7 * pow(v, 20), 2);
        Some(Self {
            kind: 2,
            weights: V::ZERO,
            color,
            tangent: x,
            normal: y,
            a: variance(v).max(blur),
            b: ((0.265 * s + 1.194 * s * s + 5.372 * pow(s, 22)) * (PI / 8.).sqrt()).max(blur),
            offset: -p[4],
            eta: p[3],
            m0: variance(m0).max(blur),
            h: across
                .map_or_else(|| geometric.cross(x).dot(z), |v| -v)
                .clamp(-1., 1.),
        })
    }

    fn lobes(&self, wi: V) -> Lobes {
        let (x, y) = (self.tangent, self.normal);
        let z = x.cross(y).unit();
        let sin_o = wi.dot(x).clamp(-1., 1.);
        let cos_o = cos_from_sin(sin_o);
        let phi_o = wi.dot(z).atan2(wi.dot(y));
        let cos_t = cos_from_sin(sin_o / self.eta);
        let sin_gamma_o = self.h;
        let cos_gamma_o = cos_from_sin(sin_gamma_o);
        let sin_gamma_t =
            sin_gamma_o * cos_o / (self.eta * self.eta - sin_o * sin_o).max(1e-12).sqrt();
        let cos_gamma_t = cos_from_sin(sin_gamma_t);
        let t = self.color.map(|s| (-s * (2. * cos_gamma_t / cos_t)).exp());
        let f = fresnel(cos_o * cos_gamma_o, self.eta);
        let mut weights = [V::splat(f); 4];
        weights[1] = t * (1. - f).powi(2);
        weights[2] = weights[1] * t * f;
        weights[3] = weights[2] * (t * f).map(|x| if 1. - x == 0. { 0. } else { x / (1. - x) });
        let mut energy = [f, gray(weights[1]), gray(weights[2]), gray(weights[3])];
        let total: f64 = energy.iter().sum();
        let scale = if total == 0. { 0. } else { total.recip() };
        for e in &mut energy {
            *e *= scale;
        }
        let s1 = self.offset.sin();
        let c1 = cos_from_sin(s1);
        let (s2, c2) = (2. * s1 * c1, c1 * c1 - s1 * s1);
        let (s4, c4) = (2. * s2 * c2, c2 * c2 - s2 * s2);
        Lobes {
            frame: [x, y, z],
            sin_o,
            cos_o,
            phi_o,
            gamma_o: safe_asin(sin_gamma_o),
            gamma_t: safe_asin(sin_gamma_t),
            weights,
            energy,
            angles: [
                sin_o * c2 - cos_o * s2,
                (cos_o * c2 + sin_o * s2).abs(),
                sin_o * c1 + cos_o * s1,
                (cos_o * c1 - sin_o * s1).abs(),
                sin_o * c4 + cos_o * s4,
                (cos_o * c4 - sin_o * s4).abs(),
            ],
        }
    }

    fn chiang(&self, l: &Lobes, sin_i: f64, phi: f64) -> (V, f64) {
        let cos_i = cos_from_sin(sin_i);
        let mut value = V::ZERO;
        let mut pdf = 0.;
        for i in 0..3 {
            let v = [self.m0, 0.25 * self.a, 4. * self.a][i];
            let m = longitudinal(sin_i, cos_i, l.angles[2 * i], l.angles[2 * i + 1], v);
            let n = trimmed_logistic(wrap_angle(phi - delta_phi(i, l.gamma_o, l.gamma_t)), self.b);
            value = value + l.weights[i] * (m * n);
            pdf += l.energy[i] * m * n;
        }
        let m = longitudinal(sin_i, cos_i, l.sin_o, l.cos_o, 4. * self.a) / TAU;
        (value + l.weights[3] * m, pdf + l.energy[3] * m)
    }

    /// Legacy longitudinal terms: the half-angle bounds a and b, and theta_r.
    fn legacy(&self, wi: V) -> (V, V, f64, f64, f64) {
        let t = self.tangent;
        let iz = t.dot(wi);
        let y = (wi - t * iz).unit();
        let theta_r = FRAC_PI_2 - iz.clamp(-1., 1.).acos();
        let a = (((FRAC_PI_2 + theta_r) * 0.5 - self.offset) / self.a).atan();
        let b = (((-FRAC_PI_2 + theta_r) * 0.5 - self.offset) / self.a).atan();
        (y, y.cross(t), theta_r, a, b)
    }

    /// Cosine-weighted value and solid-angle PDF of `wo`.
    pub fn eval(&self, wi: V, wo: V) -> (V, f64) {
        let finite = |(f, pdf): (V, f64)| {
            if pdf > 0. && pdf.is_finite() && f.array().into_iter().all(f64::is_finite) {
                (f, pdf)
            } else {
                (V::ZERO, 0.)
            }
        };
        if self.kind == 3 {
            return finite(self.huang_eval(wi, wo));
        }
        if self.kind == 2 {
            let l = self.lobes(wi);
            let [x, y, z] = l.frame;
            let phi = wo.dot(z).atan2(wo.dot(y)) - l.phi_o;
            return finite(self.chiang(&l, wo.dot(x).clamp(-1., 1.), phi));
        }
        let front = self.normal.dot(wo) >= 0.;
        if front != (self.kind == 0) {
            return (V::ZERO, 0.);
        }
        let (y, _, theta_r, a, b) = self.legacy(wi);
        let oz = self.tangent.dot(wo);
        let theta_i = FRAC_PI_2 - oz.clamp(-1., 1.).acos();
        let cos_phi = (wo - self.tangent * oz).unit().dot(y);
        if FRAC_PI_2 - theta_i.abs() < 0.001 || (self.kind == 0 && cos_phi < 0.) {
            return (V::ZERO, 0.);
        }
        let t = (theta_i + theta_r) * 0.5 - self.offset;
        let r1 = self.a;
        let theta_pdf = r1 / (2. * (t * t + r1 * r1) * (a - b) * theta_i.cos());
        let phi_i = cos_phi.clamp(-1., 1.).acos();
        let phi_pdf = if self.kind == 0 {
            ((phi_i / self.b).min(PI) * 0.5).cos() * 0.25 / self.b
        } else {
            let p = PI - phi_i;
            let c = 2. * (FRAC_PI_2 / self.b).atan();
            self.b / (c * (p * p + self.b * self.b))
        };
        let pdf = phi_pdf * theta_pdf;
        finite((self.color * pdf, pdf))
    }

    /// Returns the direction, value over PDF, the PDF and whether it reflects.
    pub fn sample(&self, wi: V, u: [f64; 3]) -> Option<(V, V, f64, bool)> {
        if self.kind == 3 {
            return self.huang_sample(wi, u);
        }
        if self.kind == 2 {
            let l = self.lobes(wi);
            let mut pick = u[2];
            let mut p = 0;
            while p < 3 && pick >= l.energy[p] {
                pick -= l.energy[p];
                p += 1;
            }
            let pick = (pick / l.energy[p]).max(1e-5);
            let v = self.a * [1., 0.25, 4., 4.][p];
            let (sin_o, cos_o) = if p < 3 {
                (l.angles[2 * p], l.angles[2 * p + 1])
            } else {
                (l.sin_o, l.cos_o)
            };
            let fac = 1. + v * (pick + (1. - pick) * (-2. / v).exp()).ln();
            let sin_i =
                (-fac * sin_o + cos_from_sin(fac) * (TAU * u[1]).cos() * cos_o).clamp(-1., 1.);
            let phi = if p < 3 {
                delta_phi(p, l.gamma_o, l.gamma_t) + sample_trimmed_logistic(u[0], self.b)
            } else {
                TAU * u[0]
            };
            let (f, pdf) = self.chiang(&l, sin_i, phi);
            let [x, y, z] = l.frame;
            let cos_i = cos_from_sin(sin_i);
            let angle = l.phi_o + phi;
            let wo = y * (cos_i * angle.cos()) + z * (cos_i * angle.sin()) + x * sin_i;
            let w = f * pdf.recip();
            return (pdf > 0. && pdf.is_finite() && w.array().into_iter().all(f64::is_finite))
                .then_some((wo, w, pdf, p == 0));
        }
        let (y, x, theta_r, a, b) = self.legacy(wi);
        let r1 = self.a;
        let t = r1 * (u[0] * (a - b) + b).tan();
        let theta_i = 2. * (t + self.offset) - theta_r;
        let (sin_i, cos_i) = theta_i.sin_cos();
        let theta_pdf = r1 / (2. * (t * t + r1 * r1) * (a - b) * cos_i);
        let (phi, phi_pdf) = if self.kind == 0 {
            let phi = 2. * safe_asin(1. - 2. * u[1]) * self.b;
            (phi, (phi * 0.5).cos() * 0.25 / self.b)
        } else {
            let c = 2. * (FRAC_PI_2 / self.b).atan();
            let p = self.b * (c * (u[1] - 0.5)).tan();
            (p + PI, self.b / (c * (p * p + self.b * self.b)))
        };
        let pdf = (phi_pdf * theta_pdf).abs();
        let wo = y * (phi.cos() * cos_i) - x * (phi.sin() * cos_i) + self.tangent * sin_i;
        (FRAC_PI_2 - theta_i.abs() >= 0.001 && pdf > 0. && pdf.is_finite()).then_some((
            wo,
            self.color,
            pdf,
            self.kind == 0,
        ))
    }
}
