// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Fresnel fit from Cycles bsdf_util.h, adapted from Open Shading Language.
// Copyright (c) 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
// Copyright (c) 2011-2022 Blender Foundation. See licenses/BSD-3-Clause.txt.
//! Directional albedo for a Principled coat. The escaping GGX
//! reflection attenuates every lobe below it. The tint is applied separately
//! at the refracted angle (Beer attenuation through a slab).
use crate::{Frame, Vec3};
use std::f64::consts::PI;

#[derive(Debug, Clone)]
pub struct Coat {
    pub weight: f64,
    pub roughness: f64,
    pub ior: f64,
    pub tint: Vec3,
    pub no_specular: bool,
    /// Uniform in sqrt(N.V). x: mean Fresnel of escaping light, y: compensation.
    /// The first row is the exact constant roughness. A texture adds 65
    /// rows spaced at 1/64 in roughness, interpolated only for attenuation
    /// and compensation. The actual lobe always uses the sampled roughness.
    pub table: Vec<Frame>,
}

pub fn fresnel(c: f64, eta: f64) -> f64 {
    if eta == 1. {
        return 0.;
    }
    let c = c.clamp(0., 1.);
    let g = (eta * eta - 1. + c * c).sqrt();
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.) / (c * (g - c) + 1.);
    0.5 * a * a * (1. + b * b)
}

// Belcour and Barla's Fourier-domain Airy summation. For Principled
// metallic F0, recover the complex index from F0 and F82 as in Cycles.
pub fn metal_film(c: f64, film: Vec3, base: Vec3, physical: Option<[Vec3; 2]>) -> Vec3 {
    metal_film_tinted(c, film, base, physical, Vec3::splat(1.))
}
pub fn metal_film_tinted(
    c: f64,
    film: Vec3,
    base: Vec3,
    physical: Option<[Vec3; 2]>,
    edge: Vec3,
) -> Vec3 {
    #[expect(
        clippy::excessive_precision,
        reason = "preserve the converted Cycles table verbatim"
    )]
    static CMF: [f32; 3072] = include!("film_cmf.rs");
    let nf = film.1.clamp(1e-5, 1e5);
    let s2 = 1. - c * c;
    if nf * nf <= s2 {
        return Vec3::splat(1.);
    }
    let cf = (nf * nf - s2).sqrt();
    let ct = cf / nf;
    let channel = |id: usize, f0: f64| {
        let r = f0.min(0.999);
        let f = 6_f64 / 7.;
        let g = (f0 + (1. - f0) * f.powi(5)) * edge.array()[id];
        let n = (1. - g) * (1. + r.sqrt()) / (1. - r.sqrt()) + g * (1. - r) / (1. + r);
        let k2 = ((r * (n + 1.).powi(2) - (n - 1.).powi(2)) / (1. - r)).max(0.);
        let (n, k2) = physical.map_or((n, k2), |[eta, k]| (eta.array()[id], k.array()[id].powi(2)));
        let q = n * n - k2;
        let nk = 2. * n * k2.sqrt();
        let t = q - s2;
        let len = t.hypot(nk);
        let u = ((len + t) * 0.5).max(0.).sqrt();
        let v = ((len - t) * 0.5).max(0.).sqrt();
        let f0 = ((n - nf).powi(2) + k2) / ((n + nf).powi(2) + k2);
        let b = 7. * (f0 + (1. - f0) * f.powi(5) - g) / f.powi(6);
        let r23 = (f0 + (1. - f0 - b * ct * (1. - ct)) * (1. - ct).powi(5)).clamp(0., 1.);
        let (rs, rp) = if physical.is_some() {
            let z = ((n * n + k2) * ct).powi(2) + nf * nf * len;
            let y = 2. * cf * (q * u + nk * v);
            (
                ((cf - u).powi(2) + v * v) / ((cf + u).powi(2) + v * v).max(1e-15),
                (z - y) / (z + y).max(1e-15),
            )
        } else {
            (r23, r23)
        };
        let airy = |a: f64, r23: f64, re: f64, im: f64| {
            let r12 = a * a;
            let rs = (1. - r12).powi(2) * r23 / (1. - r12 * r23).max(1e-15);
            let mut value = rs + r12;
            let mut cm = rs + r12 - 1.;
            let phase = im.atan2(re) + if a >= 0. { PI } else { 0. };
            for m in 1..=3 {
                let x = (m as f64 * 4. * PI * cf * film.0 * 511. / 60000.).clamp(0., 511.);
                let i = (x as usize).min(510);
                let lookup = |j: usize| {
                    let k = j * 512 + i;
                    CMF[k] as f64 + (CMF[k + 1] as f64 - CMF[k] as f64) * (x - i as f64)
                };
                let (sin, cos) = (m as f64 * phase).sin_cos();
                cm *= (r12 * r23).sqrt();
                value += 2. * cm * (cos * lookup(id) + sin * lookup(id + 3));
            }
            value
        };
        let s = airy((c - cf) / (c + cf), rs, cf * cf - len, -2. * cf * v);
        let p = airy(
            (nf * c - ct) / (nf * c + ct),
            rp,
            ((n * n + k2) * ct).powi(2) - nf * nf * len,
            2. * cf * (nk * u - q * v),
        );
        (0.5 * (s + p)).clamp(0., 1.)
    };
    Vec3(channel(0, base.0), channel(1, base.1), channel(2, base.2))
}

/// Airy reflectance of a lossless thin film, integrated over three broad
/// Gaussian bands in reciprocal wavelength. Film = (nm, film IOR, substrate
/// IOR) relative to the incident medium. Metallic films use the spectral table.
pub fn iridescence(c: f64, film: Vec3, metal: Option<Vec3>) -> Vec3 {
    let c = c.clamp(0., 1.);
    if let Some(base) = metal {
        return metal_film(c, film, base, None);
    }
    let nf = film.1.clamp(1e-5, 1e5);
    let s2 = 1. - c * c;
    if nf * nf <= s2 {
        return Vec3::splat(1.);
    }
    let cf = (nf * nf - s2).sqrt();
    let path = 4. * PI * cf * film.0.min(1e7);
    let channel = |eta: f64, wavelength: f64, width: f64| {
        if eta * eta <= s2 {
            return 1.;
        }
        let ct = (eta * eta - s2).sqrt();
        let phase = path / wavelength;
        let amplitude = |a: f64, b: f64| {
            let x = a * b;
            let k = (1. - a * a) * (1. - b * b) / (1. - x * x).max(1e-12);
            let mut sum = 1.;
            let mut power = 1.;
            for m in 1..=4 {
                let phi = m as f64 * phase;
                power *= -x;
                sum += 2. * power * phi.cos() * (-0.5 * (width * phi).powi(2)).exp();
            }
            1. - k * sum
        };
        let s = amplitude((c - cf) / (c + cf), (cf - ct) / (cf + ct));
        let p = amplitude(
            (nf * nf * c - cf) / (nf * nf * c + cf),
            (eta * eta * cf - nf * nf * ct) / (eta * eta * cf + nf * nf * ct),
        );
        ((s + p) * 0.5).clamp(0., 1.)
    };
    let eta = Vec3::splat(film.2.clamp(1e-5, 1e5));
    Vec3(
        channel(eta.0, 610., 0.052),
        channel(eta.1, 545., 0.05),
        channel(eta.2, 450., 0.049),
    )
}

/// Sum all internal round trips in a parallel, zero-thickness sheet. The ray
/// exits in the same medium. Entry and exit films see different index ratios.
pub fn sheet_terms(c: f64, base: Vec3, spec: Vec3, film: Vec3) -> (Vec3, Vec3) {
    let c = c.clamp(0., 1.);
    let eta = film.2;
    let u2 = 1. - (1. - c * c) / (eta * eta);
    if u2 <= 0. {
        (Vec3::splat(1.), Vec3::ZERO)
    } else {
        let u = u2.sqrt();
        let a = base.map(|x| x.powf(u.recip()));
        let one = Vec3::splat(1.);
        let (f, g) = if film.0 > 0. {
            (
                iridescence(c, film, None),
                iridescence(u, Vec3(film.0, film.1 / eta, eta.recip()), None),
            )
        } else {
            let f0 = ((eta - 1.) / (eta + 1.)).powi(2);
            let h = (fresnel(c, eta) - f0) / (1. - f0);
            let f = spec * (f0 * (1. - h)) + Vec3::splat(h);
            (f, f)
        };
        let ag = a * g;
        let t = a * (one - f) * (one - g) * (one - ag * ag).map(|x| x.max(1e-12).recip());
        (f + t * ag, t)
    }
}

pub fn sheet_alpha(alpha: f64, eta: f64) -> f64 {
    let width = (3.4 * alpha * (eta - 1.) * (eta - 0.5).powi(2) / eta.powi(3)).clamp(0., 1.);
    if width * width <= 2e-10 { 0. } else { width }
}

// As in tools/ggx_energy.py, integrate ED/E over the GGX half-vector
// distribution. Fold the azimuth about the view plane. Both integrals use
// identical midpoint samples so no normalization constant is needed.
fn mean_fresnel(rough: f64, nv: f64, ior: f64) -> f64 {
    if rough.powi(4) <= 2e-10 || ior == 1. {
        return fresnel(nv, ior);
    }
    let a2 = rough.powi(4);
    let sv = (1. - nv * nv).sqrt();
    let gv = (a2 + (1. - a2) * nv * nv).sqrt();
    let (mut e, mut ed) = (0., 0.);
    for i in 0..48 {
        // Cluster near u=1 to resolve the grazing tail of a smooth lobe.
        let t = (i as f64 + 0.5) / 48.;
        let u = 1. - t * t;
        let nh = t / (t * t + a2 * u).sqrt();
        let sh = (1. - nh * nh).max(0.).sqrt();
        for j in 0..32 {
            let vh = nv * nh + sv * sh * (PI * (j as f64 + 0.5) / 32.).cos();
            let nl = 2. * vh * nh - nv;
            if nl > 0. {
                let gl = (a2 + (1. - a2) * nl * nl).sqrt();
                let w = t * vh * nl / (nh * (nl * gv + nv * gl));
                e += w;
                ed += w * fresnel(vh, ior);
            }
        }
    }
    ed / e
}

impl Coat {
    pub fn new(weight: f64, roughness: f64, ior: f64, tint: Vec3, no_specular: bool) -> Self {
        let mut coat = Self {
            weight,
            roughness,
            ior,
            tint,
            no_specular,
            table: Vec::new(),
        };
        coat.append_row(roughness);
        coat
    }

    pub fn enable_roughness_map(&mut self) {
        if self.table.len() == 33 {
            for row in 0..=64 {
                self.append_row(row as f64 / 64.);
            }
        }
    }

    fn append_row(&mut self, roughness: f64) {
        let ior = self.ior;
        // Kulla–Conty average dielectric Fresnel fit, also used by Cycles.
        let avg = (ior - 1.) / (4.08567 + 1.00071 * ior);
        self.table.extend((0..=32).map(|i| {
            let nv = (i as f64 / 32.).powi(2);
            let (e, eavg, _) = crate::ggx_energy::lookup(roughness, nv);
            let c = 1. + (1. - e) / e * avg * eavg / (1. - avg * (1. - eavg));
            [mean_fresnel(roughness, nv, ior) as f32, c as f32, 0., 0.]
        }));
    }
}
