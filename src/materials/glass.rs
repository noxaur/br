// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Fresnel fit from Cycles bsdf_util.h, adapted from Open Shading Language.
// Copyright (c) 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
// Copyright (c) 2011-2022 Blender Foundation. See licenses/BSD-3-Clause.txt.
//! Multiscatter GGX for Glass BSDF. Cycles preserves the Fresnel split and
//! directional distribution of single scattering, compensating its energy
//! using the directional albedo E and cosine-weighted mean Eavg.
use super::glass_tables::*;
use crate::{Frame, Vec3};

// Frame zero holds Eavg and reflection-only average Fresnel for both
// directions. The remaining 32 frames sample E uniformly in sqrt(N.V).
// The complete table fits a whole number of GPU corner triplets.
#[derive(Clone)]
pub struct GlassEnergy(pub [Frame; 33]);

// Hemispherical dielectric Fresnel fit from Cycles bsdf_util.h, used only
// when the refractive caustic switch suppresses the transmissive tint.
fn fresnel_mean(eta: f32) -> f32 {
    let mean = if eta < 1. {
        0.997118 + eta * (0.1014 - eta * (0.965241 + eta * 0.130607))
    } else {
        (eta - 1.) / (4.08567 + 1.00071 * eta)
    };
    // Cycles clamps the generalized Schlick blend to [F0, 1].
    mean.clamp(((eta - 1.) / (eta + 1.)).powi(2), 1.)
}

impl GlassEnergy {
    // Interpolate the constant directions of the 3D LUT at material setup.
    // Use the original roughness, before any path-dependent Filter Glossy.
    pub fn new(roughness: f32, ior: f32) -> Self {
        let mut table = [[0.; 4]; 33];
        let x = roughness * 31.;
        let i = (x as usize).min(30);
        let u = x - i as f32;
        for (side, eta) in [ior, ior.recip()].into_iter().enumerate() {
            let (e, avg) = if eta < 1. {
                (&INV_E, &INV_EAVG)
            } else {
                (&E, &EAVG)
            };
            let z = ((eta - 1.).abs() / (eta + 1.)).sqrt() * 31.;
            let k = (z as usize).min(30);
            let v = z - k as f32;
            let read = |data: &[f32], stride: usize, offset: usize| {
                let row = |slice: usize| {
                    let p = slice * stride + offset + i;
                    data[p] * (1. - u) + data[p + 1] * u
                };
                row(k) * (1. - v) + row(k + 1) * v
            };
            table[0][side] = read(avg, 32, 0);
            table[0][side + 2] = fresnel_mean(eta);
            for j in 0..32 {
                table[j + 1][side] = read(e, 1024, j * 32);
            }
        }
        Self(table)
    }

    pub fn compensate(&self, tint: Vec3, mu: f64, enter: bool, refract: bool) -> Vec3 {
        let side = usize::from(!enter);
        let y = mu.clamp(0., 1.).sqrt() * 31.;
        let j = (y as usize).min(30);
        let v = y - j as f64;
        let e = self.0[j + 1][side] as f64 * (1. - v) + self.0[j + 2][side] as f64 * v;
        let avg = self.0[0][side] as f64;
        let fresnel = if refract {
            1.
        } else {
            self.0[0][side + 2] as f64
        };
        // Kulla–Conty geometric series, with the first tint already
        // included in the single-scattering lobe. Never scale its PDF.
        tint.map(|c| {
            let f = c * fresnel;
            let multiple = f * avg / (1. - f * (1. - avg));
            c * (1. + multiple * (1. - e) / e)
        })
    }
}

/// Dynamic IOR and roughness need the unsliced Cycles table. Share it
/// across all graph materials and both directions of travel.
pub fn pack_glass_table(data: &mut Vec<Frame>) {
    for i in 0..E.len() {
        let avg = (i / 1024) * 32 + i % 32;
        data.push([E[i], INV_E[i], EAVG[avg], INV_EAVG[avg]]);
    }
}
