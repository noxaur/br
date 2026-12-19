//! Optical models and their tabulated data shared by CPU and GPU setup.
pub mod coat;
pub mod ggx_energy;
mod glass;
mod glass_tables;
pub use glass::{GlassEnergy, pack_glass_table};

/// Cycles microfiber LTC coefficients and directional albedo, in three 32² planes.
pub fn sheen_ltc(mu: f64, roughness: f64) -> [f64; 3] {
    #[expect(
        clippy::approx_constant,
        reason = "Cycles table samples are not mathematical constants"
    )]
    static TABLE: [f32; 3072] = include!("sheen_ltc.rs");
    let x = mu.clamp(0., 1.) * 31.;
    let y = roughness.clamp(0.001, 1.) * 31.;
    let i = (x as usize).min(30);
    let j = (y as usize).min(30);
    let row = |k: usize| {
        let a = f64::from(TABLE[k]);
        a + (f64::from(TABLE[k + 1]) - a) * (x - i as f64)
    };
    let mut result = [0, 1024, 2048].map(|offset| {
        let k = offset + j * 32 + i;
        row(k) + (row(k + 32) - row(k)) * (y - j as f64)
    });
    if result[0].abs() < 1e-5 || result[2] < 1e-5 {
        result[2] = 0.;
    }
    result
}
