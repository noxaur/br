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

/// Airy reflectance of a lossless thin film, integrated over three broad
/// Gaussian bands in reciprocal wavelength. Film = (nm, film IOR, substrate
/// IOR) relative to the incident medium. For metallic F0 use the equivalent
/// real refractive index, since RGB alone does not identify complex IOR.
pub fn iridescence(c: f64, film: Vec3, metal: Option<Vec3>) -> Vec3 {
    let c = c.clamp(0., 1.);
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
    let eta = metal.map_or_else(
        || Vec3::splat(film.2.clamp(1e-5, 1e5)),
        |base| base.map(|f| (1. + f.sqrt()) / (1. - f.sqrt()).max(1e-5)),
    );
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
