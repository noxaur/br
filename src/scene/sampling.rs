//! Image lookup shared by surface and medium value programs.
use super::{Image, Mapping, V};
pub fn filtered(pixels: &[[f32; 3]], im: Image, x: f64, y: f64, closest: bool) -> V {
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let pixel = |a: i32, b: i32| {
        let wrap = |v: i32, n: usize| v.rem_euclid(n as i32) as usize;
        V::from(pixels[im.offset + wrap(b, im.height) * im.width + wrap(a, im.width)])
    };
    let mut rgb = pixel(i, j);
    if !closest {
        let (x, y) = (x - i as f64, y - j as f64);
        rgb = (rgb * (1. - x) + pixel(i + 1, j) * x) * (1. - y)
            + (pixel(i, j + 1) * (1. - x) + pixel(i + 1, j + 1) * x) * y;
    }
    decode(rgb, im)
}

fn decode(mut rgb: V, im: Image) -> V {
    if im.srgb {
        rgb = rgb.map(|x| {
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        });
    }
    rgb
}

pub fn sample_uv(pixels: &[[f32; 3]], m: &Mapping, uv: [f64; 2]) -> V {
    let im = m.image;
    if m.cubic || m.clip || m.mirror {
        // Address each tap independently. Clamping the center changes the
        // B-spline footprint, particularly on one-pixel textures.
        let axis = |u: f64, n: usize| {
            let n = n as i64;
            let p = (u * n as f64).clamp(-1e18, 1e18) - if m.closest { 0. } else { 0.5 };
            let i = p.floor() as i64;
            let t = p - i as f64;
            let s = 1. - t;
            let weights = if m.closest {
                [0., 1., 0., 0.]
            } else if m.cubic {
                [
                    s * s * s / 6.,
                    (4. - 6. * t * t + 3. * t * t * t) / 6.,
                    (4. - 6. * s * s + 3. * s * s * s) / 6.,
                    t * t * t / 6.,
                ]
            } else {
                [0., s, t, 0.]
            };
            std::array::from_fn::<_, 4, _>(|k| {
                let j = i + k as i64 - 1;
                let index = if m.extend {
                    j.clamp(0, n - 1)
                } else if m.mirror {
                    let r = j.rem_euclid(2 * n);
                    r.min(2 * n - 1 - r)
                } else if m.clip && !(0..n).contains(&j) {
                    return (0, 0.);
                } else {
                    j.rem_euclid(n)
                };
                (index as usize, weights[k])
            })
        };
        let xs = axis(uv[0], im.width);
        let mut rgb = V(0., 0., 0.);
        for (y, wy) in axis(uv[1], im.height) {
            for (x, wx) in xs {
                rgb = rgb + V::from(pixels[im.offset + y * im.width + x]) * (wx * wy);
            }
        }
        return decode(rgb, im);
    }
    let coord = |k: usize, size: usize| {
        let x = uv[k];
        let p = if m.extend {
            x.clamp(0., 1.)
        } else {
            x - x.floor()
        } * size as f64
            - if m.closest { 0. } else { 0.5 };
        if m.extend {
            p.clamp(0., (size - 1) as f64)
        } else {
            p
        }
    };
    let (x, y) = (coord(0, im.width), coord(1, im.height));
    filtered(pixels, im, x, y, m.closest)
}

/// A lat-long texel subtends d(longitude) * d(sin(latitude)). Include
/// adjacent texels because linear interpolation spreads a bright texel
/// beyond the center cell. The cosine proposal covers any missing mass.
pub(super) fn sky_distribution(pixels: &[[f32; 3]], im: Image, world: V) -> Vec<super::Frame> {
    use std::f64::consts::{PI, TAU};
    let (w, h) = (im.width, im.height);
    let luminance = |i: usize, j: usize| {
        let rgb = decode(pixels[im.offset + j * w + i].into(), im) * world;
        rgb.dot(V(0.2126, 0.7152, 0.0722)).max(0.)
    };
    // Decode each source texel once. Longitude wraps while latitude
    // repeats the nearest row. Preserve the order of both [1, 6, 1] sums.
    let mut raw = vec![0.; w];
    let mut rows = std::array::from_fn::<_, 3, _>(|_| vec![0.; w]);
    let mut horizontal = |j: usize, row: &mut [f64]| {
        for (i, v) in raw.iter_mut().enumerate() {
            *v = luminance(i, j);
        }
        for (i, v) in row.iter_mut().enumerate() {
            *v = raw[(i + w - 1) % w] + 6. * raw[i] + raw[(i + 1) % w];
        }
    };
    let mut cells = Vec::with_capacity(w * h);
    let mut sum = 0.;
    let edge = |j: usize| -(PI * j as f64 / h as f64).cos() as f32;
    horizontal(0, &mut rows[0]);
    for j in 0..h {
        if j + 1 < h {
            horizontal(j + 1, &mut rows[(j + 1) % 3]);
        }
        let above = &rows[j.saturating_sub(1) % 3];
        let row = &rows[j % 3];
        let below = &rows[(j + 1).min(h - 1) % 3];
        let (lo, hi) = (edge(j), edge(j + 1));
        let area = TAU * f64::from(hi - lo) / w as f64;
        for i in 0..w {
            let value = above[i] + 6. * row[i] + below[i];
            sum += value * area;
            cells.push((sum, lo, hi));
        }
    }
    if !sum.is_finite() || sum <= 0. {
        return Vec::new();
    }
    let mut prev = 0.;
    cells
        .into_iter()
        .map(|(total, lo, hi)| {
            let cdf = (total / sum) as f32;
            let pdf = if hi > lo {
                (cdf - prev) * w as f32 / (TAU as f32 * (hi - lo))
            } else {
                0.
            };
            prev = cdf;
            [cdf, pdf, lo, hi]
        })
        .collect()
}
