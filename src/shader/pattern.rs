// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// Modified for br. See THIRD_PARTY_NOTICES.md for upstream terms.
//! Pattern functions for the typed graph. Keep the channel order in pattern.inc.
//! Formulas adapted from Blender Cycles kernel/svm/{brick,checker,gradient,magic,white_noise}.h
//! Copyright 2011-2022 Blender Foundation, Apache-2.0.
use super::procedural::hash;
use std::f32::consts::TAU;

pub(super) fn signature(op: &str) -> Option<(u8, &'static str, bool)> {
    Some(match op {
        "box_weights" => (43, "vs", true),
        "project_uv" => (44, "v", true),
        "gradient" => (32, "v", false),
        "checker" => (33, "vs", false),
        "magic" => (34, "vss", true),
        "white_noise" => (35, "vs", true),
        "brick" => (36, "vssssssss", true),
        "gamma" => (37, "vs", true),
        "rotate" => (38, "vvvs", true),
        "blackbody" => (39, "s", true),
        "rgb_to_hsv" => (40, "v", true),
        "hsv_to_rgb" => (41, "v", true),
        "srgb_to_linear" => (42, "v", true),
        _ => return None,
    })
}

pub(super) fn valid_mode(kind: u8, mode: u16) -> bool {
    match kind {
        44 => mode <= 1,
        32 => mode <= 6,
        34 => mode <= 10,
        35 => (1..=4).contains(&mode),
        36 => true, // two byte-sized row frequencies
        _ => mode == 0,
    }
}

#[path = "blackbody.rs"]
mod blackbody;

fn kelvin(k: f32) -> [f32; 3] {
    if k < 800. {
        return [5.4132943, 0., 0.];
    }
    for (end, [a, b, c, d, e, f, g, h, i, j]) in blackbody::BANDS {
        if k < end {
            let t = k / 1000.;
            let blue = g + t * (h + t * (i + t * j));
            return [a / t + b + c * t, d / t + e + f * t, blue.max(0.)];
        }
    }
    [0.8262955, 0.994508, 1.5663077]
}

fn white(a: [f32; 18], n: usize) -> [f32; 3] {
    let [x, y, z, w] = [a[0], a[1], a[2], a[3]].map(f32::to_bits);
    let key = if n == 1 { [w, 0, 0, 0] } else { [x, y, z, w] };
    let h = |v, k| hash(v, k) as f32 / 4294967296.;
    let extra = |seed: f32| {
        let mut v = key;
        v[n] = seed.to_bits();
        h(v, n + 1)
    };
    if n == 4 {
        [h(key, n), h([z, x, w, y], 4), h([w, z, y, x], 4)]
    } else {
        [h(key, n), extra(1.), extra(2.)]
    }
}

fn magic(a: [f32; 18], depth: u16) -> [f32; 3] {
    let [p, q, r] = [a[0], a[1], a[2]].map(|v| (v * a[3]) % TAU);
    let d = a[4];
    let k = if depth > 0 { d } else { 1. };
    let mut x = ((p + q + r) * 5.).sin() * k;
    let mut y = ((-p + q - r) * 5.).cos() * k;
    let mut z = -((-p - q + r) * 5.).cos() * k;
    if depth > 0 {
        y = -(x - y + z).cos() * d;
    }
    if depth > 1 {
        x = (x - y - z).cos() * d;
    }
    if depth > 2 {
        z = (-x - y - z).sin() * d;
    }
    if depth > 3 {
        x = -(-x + y - z).cos() * d;
    }
    if depth > 4 {
        y = -(-x + y + z).sin() * d;
    }
    if depth > 5 {
        y = -(-x + y + z).cos() * d;
    }
    if depth > 6 {
        x = (x + y + z).cos() * d;
    }
    if depth > 7 {
        z = (x + y - z).sin() * d;
    }
    if depth > 8 {
        x = -(-x - y + z).cos() * d;
    }
    if depth > 9 {
        y = -(x - y + z).sin() * d;
    }
    [x, y, z].map(|v| 0.5 - if d == 0. { v } else { v / (2. * d) })
}

// Pack the two row frequencies in the mode. Return tint and mortar coverage
// separately so colors, including linked expressions, remain ordinary mixes.
fn brick(a: [f32; 18], mode: u16) -> [f32; 3] {
    let [
        px,
        py,
        _,
        scale,
        size,
        smooth,
        bias,
        mut width,
        height,
        offset,
        squash,
        ..,
    ] = a;
    let (of, sf) = ((mode & 255) as i32, (mode >> 8) as i32);
    let cell = |v: f32| v.floor().clamp(-2147483520., 2147483520.) as i32;
    if height == 0. {
        return [0.; 3];
    }
    let row = cell(py * scale / height);
    let mut u = px * scale;
    if of != 0 && sf != 0 {
        if row % sf == 0 {
            width *= squash;
        }
        if row % of == 0 {
            u += width * offset;
        }
    }
    if width == 0. {
        return [0.; 3];
    }
    let col = cell(u / width);
    let x = u - width * col as f32;
    let y = py * scale - height * row as f32;
    let mut n = (((row as u32) << 16) | (col as u32 & 65535)).wrapping_add(1013) & 0x7fffffff;
    n ^= n >> 13;
    let m = n.wrapping_mul(n).wrapping_mul(60493).wrapping_add(19990303);
    let tint = ((n.wrapping_mul(m).wrapping_add(1376312589) & 0x7fffffff) as f32 / 2147483648.
        + bias)
        .clamp(0., 1.);
    let dist = x.min(y).min(width - x).min(height - y);
    let mortar = if dist >= size {
        0.
    } else if smooth == 0. || size == 0. {
        1.
    } else {
        let t = ((1. - dist / size) / smooth).clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    [tint, mortar, 0.]
}

pub(super) fn evaluate(kind: u8, mode: u16, a: [f32; 18]) -> [f32; 3] {
    let [x, y, z, ..] = a;
    match kind {
        // Cycles svm/image.h: three dominant faces, three edge zones
        // and the triangle in which all projections contribute.
        43 => {
            let [x, y, z] = [x.abs(), y.abs(), z.abs()];
            let b = a[3].clamp(0., 1.);
            let h = (1. + b) * 0.5;
            let l = 1. - h;
            let pair = |a: f32, c: f32| ((a / (a + c) - l) / b).clamp(0., 1.);
            if x > h * (x + y) && x > h * (x + z) {
                [1., 0., 0.]
            } else if y > h * (x + y) && y > h * (y + z) {
                [0., 1., 0.]
            } else if z > h * (x + z) && z > h * (y + z) {
                [0., 0., 1.]
            } else if b == 0. || x + y + z == 0. {
                [1., 0., 0.]
            } else if z < l * (x + y) {
                let t = pair(x, y);
                [t, 1. - t, 0.]
            } else if x < l * (y + z) {
                let t = pair(y, z);
                [0., t, 1. - t]
            } else if y < l * (x + z) {
                let t = pair(x, z);
                [t, 0., 1. - t]
            } else {
                [x, y, z].map(|v| ((2. - h) * v / (x + y + z) - l) / b)
            }
        }
        44 => {
            let radial = x * x + y * y;
            let u = if radial > 0. {
                0.5 - x.atan2(y) / TAU
            } else {
                0.
            };
            let v = if mode == 1 {
                if radial > 0. { (z + 1.) * 0.5 } else { 0. }
            } else if radial + z * z > 0. {
                0.5 + z.atan2(radial.sqrt()) * 2. / TAU
            } else {
                0.
            };
            [u, v, 0.]
        }
        32 => {
            let t = x.clamp(0., 1.);
            let r = (0.999999 - (x * x + y * y + z * z).sqrt()).max(0.);
            [match mode {
                0 => x,
                1 => t * t,
                2 => t * t * (3. - 2. * t),
                3 => (x + y) * 0.5,
                4 => y.atan2(x) / TAU + 0.5,
                5 => r * r,
                _ => r,
            }
            .clamp(0., 1.); 3]
        }
        33 => {
            let odd = |v: f32| ((v * a[3] + 1e-6) * 0.999999).floor().abs() % 2. == 1.;
            [if odd(x) ^ odd(y) ^ odd(z) { 1. } else { 0. }; 3]
        }
        34 => magic(a, mode),
        35 => white(a, usize::from(mode.clamp(1, 4))),
        36 => brick(a, mode),
        37 => [x, y, z].map(|v| {
            if a[3] == 0. {
                1.
            } else if v > 0. {
                v.powf(a[3])
            } else {
                v
            }
        }),
        39 => kelvin(x),
        40 => {
            let v = x.max(y).max(z);
            let d = v - x.min(y).min(z);
            if d == 0. || v == 0. {
                return [0., 0., v];
            }
            let h = if v == x {
                (y - z) / d
            } else if v == y {
                2. + (z - x) / d
            } else {
                4. + (x - y) / d
            } / 6.;
            [if h < 0. { h + 1. } else { h }, d / v, v]
        }
        41 => {
            // Cycles puts out-of-range sectors in the final case.
            let h = if x == 1. { 0. } else { x * 6. };
            if !(0. ..6.).contains(&h) {
                return [z, z * (1. - y), z * (1. - y * (h - h.floor()))];
            }
            [
                (h - 3.).abs() - 1.,
                2. - (h - 2.).abs(),
                2. - (h - 4.).abs(),
            ]
            .map(|c| z * (1. + y * (c.clamp(0., 1.) - 1.)))
        }
        42 => [x, y, z].map(|c| {
            if c < 0.04045 {
                c.max(0.) / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }),
        38 => {
            let p = [x - a[3], y - a[4], z - a[5]];
            let axis = [a[6], a[7], a[8]];
            let len = axis.iter().map(|x| x * x).sum::<f32>().sqrt();
            if len == 0. {
                return [x, y, z];
            }
            let u = axis.map(|x| x / len);
            let dot = u[0] * p[0] + u[1] * p[1] + u[2] * p[2];
            let (s, c) = a[9].sin_cos();
            std::array::from_fn(|i| {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                a[3 + i] + p[i] * c + (u[j] * p[k] - u[k] * p[j]) * s + u[i] * dot * (1. - c)
            })
        }
        _ => [0.; 3],
    }
}
