//! Cycles kernel/film/read.h. Transport is replayed with identical sample indices.
//! The quotient belongs here, after shutter and sample integration, never in a path.
use super::{Image, Pass};
use crate::{Result, Scene};

impl Scene {
    pub fn catcher(&self, object: i32) -> bool {
        self.visibility
            .get(&object)
            .is_some_and(|v| v[2] & 48 == 16)
    }
    pub fn reference_hidden(&self, object: i32) -> bool {
        self.pass == Pass::Reference && !self.catcher(object)
    }
}

pub(super) struct Layers {
    pub matte: Image,
    pub alpha: Image,
    pub shadow: Image,
}

impl Layers {
    pub fn resolve(
        raw: &mut Image,
        combined_alpha: &mut Option<Image>,
        transparent: bool,
        separate: bool,
        mut plane: impl FnMut(Pass) -> Result<Image>,
    ) -> Result<Self> {
        let matte = plane(Pass::Matte)?;
        let mut alpha = plane(Pass::MatteAlpha)?;
        let mut shadow = plane(Pass::Reference)?;
        let background = (!transparent && !separate)
            .then(|| plane(Pass::Background))
            .transpose()?;
        let mut coverage = plane(Pass::Coverage)?;
        for i in 0..raw.len() {
            let a = coverage[i][0].clamp(0., 1.);
            for c in 0..3 {
                let base = shadow[i][c];
                shadow[i][c] = if base == 0. {
                    1.
                } else {
                    1. - a + a * ((raw[i][c] - matte[i][c]) / base)
                };
            }
            let m = alpha[i][0].clamp(0., 1.);
            alpha[i] = [m; 3];
            raw[i] = matte[i];
            let transmission = (shadow[i].iter().sum::<f32>() / 3.).clamp(0., 1.);
            let clear = (1. - m) * transmission;
            coverage[i] = if separate { alpha[i] } else { [1. - clear; 3] };
            if let Some(bg) = &background {
                for c in 0..3 {
                    raw[i][c] += bg[i][c] * clear;
                }
                coverage[i] = [1.; 3];
            }
        }
        *combined_alpha = Some(coverage);
        Ok(Self {
            matte,
            alpha,
            shadow,
        })
    }
}
