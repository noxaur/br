//! Scene-linear fog glow for a Render Layers → Glare → Image chain.
use crate::Result;
use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex32 as C};

#[derive(Clone, Copy)]
pub struct FogGlow {
    pub threshold: f32,
    pub smoothness: f32,
    pub strength: f32,
    pub size: f32,
    pub tint: [f32; 3],
}

// Smooth positive part with a quadratic transition of total width 2r.
fn highlight(value: f32, threshold: f32, r: f32) -> f32 {
    let x = value - threshold;
    if x.abs() >= r {
        x.max(0.)
    } else {
        (x + r).powi(2) / (4. * r)
    }
}

// Use smooth FFT lengths to minimize padding without expensive prime transforms.
fn padded(mut n: usize) -> usize {
    loop {
        let mut k = n;
        for prime in [2, 3, 5, 7] {
            while k.is_multiple_of(prime) {
                k /= prime
            }
        }
        if k == 1 {
            return n;
        }
        n += 1;
    }
}
fn transform(
    data: &mut [C],
    w: usize,
    temp: &mut [C],
    planner: &mut FftPlanner<f32>,
    inverse: bool,
) {
    let h = data.len() / w;
    let mut rows = |values: &mut [C], width: usize| {
        let fft = if inverse {
            planner.plan_fft_inverse(width)
        } else {
            planner.plan_fft_forward(width)
        };
        values.par_chunks_mut(width).for_each_init(
            || vec![C::default(); fft.get_inplace_scratch_len()],
            |scratch, row| fft.process_with_scratch(row, scratch),
        );
    };
    rows(data, w);
    temp.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        for (y, v) in col.iter_mut().enumerate() {
            *v = data[y * w + x]
        }
    });
    rows(temp, h);
    data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = temp[x * h + y]
        }
    });
}
impl FogGlow {
    pub(super) fn apply(self, rgb: &mut [[f32; 3]], width: usize, height: usize) -> Result<()> {
        if self.strength <= 0. || rgb.is_empty() {
            return Ok(());
        }
        let radius = width.max(height);
        let w = padded(width + radius - 1);
        let h = padded(height + radius - 1);
        let n = w
            .checked_mul(h)
            .filter(|&n| n <= 128 << 20)
            .ok_or("fog glow exceeds FFT buffer limit")?;
        let mut planner = FftPlanner::new();
        let mut temp = vec![C::default(); n];
        let mut kernel = vec![C::default(); n];
        // Spencer et al., Physically-Based Glare Effects for Digital Images
        // (SIGGRAPH 1995), equation 5. Angle is in degrees per pixel.
        let angle = (180. - 170. * self.size.cbrt()) / radius as f32;
        // The radial kernel is even in both axes, including on odd grids.
        let (top, bottom) = kernel.split_at_mut((h / 2 + 1) * w);
        top.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let y = y as f32;
            for (x, k) in row[..=w / 2].iter_mut().enumerate() {
                let x = x as f32;
                let theta = angle * (x * x + y * y).sqrt();
                let inv = (theta + 0.02).recip();
                k.re = 0.384 * 2.61e6 * (-(theta / 0.02).powi(2)).exp()
                    + inv * inv * (0.478 * 20.91 * inv + 0.138 * 72.37);
            }
            for x in w / 2 + 1..w {
                row[x] = row[w - x];
            }
        });
        bottom
            .par_chunks_mut(w)
            .rev()
            .enumerate()
            .for_each(|(i, row)| {
                row.copy_from_slice(&top[(i + 1) * w..(i + 2) * w]);
            });
        let energy: f64 = kernel
            .par_chunks(w)
            .map(|row| row.iter().map(|k| f64::from(k.re)).sum::<f64>())
            .sum();
        transform(&mut kernel, w, &mut temp, &mut planner, false);
        let scale = self.strength / (energy * n as f64) as f32;
        let highlights: Vec<_> = rgb
            .iter()
            .map(|&p| {
                let peak = p[0].max(p[1]).max(p[2]);
                if peak <= 0. {
                    return [0.; 3];
                }
                let weight =
                    highlight(peak, self.threshold, self.smoothness.min(self.threshold)) / peak;
                p.map(|x| x * weight)
            })
            .collect();
        // Pack two independent real channels into one complex transform.
        let mut data = vec![C::default(); n];
        for channel in [0, 2] {
            data.fill(C::default());
            for (row, source) in data.chunks_mut(w).zip(highlights.chunks(width)) {
                for (v, p) in row.iter_mut().zip(source) {
                    *v = C::new(p[channel], if channel == 0 { p[1] } else { 0. });
                }
            }
            transform(&mut data, w, &mut temp, &mut planner, false);
            data.par_iter_mut()
                .zip(&kernel)
                .for_each(|(v, k)| *v *= k.re * scale);
            transform(&mut data, w, &mut temp, &mut planner, true);
            for (row, target) in data.chunks(w).zip(rgb.chunks_mut(width)) {
                for (v, p) in row.iter().zip(target) {
                    p[channel] += self.tint[channel] * v.re;
                    if channel == 0 {
                        p[1] += self.tint[1] * v.im;
                    }
                }
            }
        }
        Ok(())
    }
}
