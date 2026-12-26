// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-FileCopyrightText: 2024 Blender Foundation (Gabor)
// SPDX-FileCopyrightText: 2013 Inigo Quilez (Voronoi, MIT)
// Modified for br. See THIRD_PARTY_NOTICES.md for upstream terms.
//! Typed procedural texture operands. A node occupies three frames just like
//! an image. Register pairs fit exactly into a binary32 mantissa.
use super::{Builder, Frame, Result, Value, pattern};
use std::f32::consts::{PI, TAU};
type V = [f32; 3];

#[derive(Clone, Copy)]
pub(super) struct Texture {
    kind: u8,
    mode: u16,
    inputs: [u8; 18],
}

fn signature(op: &str) -> Option<(u8, &'static str, bool)> {
    Some(match op {
        "fractal" => (1, "vsssssss", false),
        "fractal_color" => (2, "vsssssss", true),
        "fractal4" => (8, "vssssssss", false),
        "fractal4_color" => (9, "vssssssss", true),
        "wave" => (3, "vssssss", false),
        "gabor" => (4, "vsssv", true),
        "voronoi" => (5, "vsssssss", false),
        "voronoi_color" => (6, "vsssssss", true),
        "voronoi_position" => (7, "vsssssss", true),
        "voronoi1" => (10, "vsssssss", false),
        "voronoi1_color" => (11, "vsssssss", true),
        "voronoi1_w" => (12, "vsssssss", false),
        "voronoi4" => (13, "vssssssss", false),
        "voronoi4_color" => (14, "vssssssss", true),
        "voronoi4_position" => (15, "vssssssss", true),
        "voronoi4_w" => (16, "vssssssss", false),
        _ => return pattern::signature(op),
    })
}

impl Texture {
    pub(super) fn parse(b: &mut Builder, op: &str, args: &[&str]) -> Option<Result<Value>> {
        let (kind, types, rgb) = signature(op)?;
        Some((|| {
            let Some((mode, args)) = args.split_first().filter(|(_, a)| a.len() == types.len())
            else {
                return Err(format!("invalid arity for {op}"));
            };
            let mode = mode
                .parse::<u16>()
                .map_err(|_| format!("invalid mode for {op}"))?;
            let valid = match kind {
                1 | 2 => mode < 48 && matches!(mode & 15, 0..=4 | 8),
                8 | 9 => matches!(mode, 48..=52 | 56),
                3 => mode < 24,
                4 => mode < 2,
                5..=7 => mode < 128 && mode & 7 <= if kind == 5 { 4 } else { 2 },
                10..=16 => {
                    mode < 128
                        && mode & 32 == 0
                        && mode & 7 <= if matches!(kind, 10 | 13) { 4 } else { 2 }
                }
                _ => pattern::valid_mode(kind, mode),
            };
            if !valid {
                return Err(format!("invalid mode for {op}"));
            }
            let mut inputs = [0; 18];
            let mut dst = &mut inputs[..];
            for (ty, id) in types.bytes().zip(args) {
                let v = b.get(id)?;
                if ty == b'v' {
                    dst[..3].copy_from_slice(&v.triple()?);
                    dst = &mut dst[3..];
                } else {
                    dst[0] = v.scalar()?;
                    dst = &mut dst[1..];
                }
            }
            let r = b.emit(super::Instruction::Texture(Self { kind, mode, inputs }));
            Ok(if rgb {
                Value::Triple([r, r + 1, r + 2])
            } else {
                Value::Scalar(r)
            })
        })())
    }

    pub(super) fn pack(self, data: &mut Vec<Frame>) {
        let mut frames = [[0.; 4]; 3];
        frames[0] = [-3., self.kind.into(), self.mode.into(), 0.];
        for (pair, slot) in self
            .inputs
            .as_chunks::<2>()
            .0
            .iter()
            .zip(frames.iter_mut().flatten().skip(3))
        {
            *slot = u16::from_le_bytes(*pair) as f32;
        }
        data.extend(frames);
    }

    pub(super) fn evaluate(self, load: impl Fn(u8) -> f32, last: &mut Option<Voronoi>) -> V {
        let a = self.inputs.map(load);
        let p = [a[0], a[1], a[2]].map(|x| (x * a[3]).clamp(-1e30, 1e30));
        match self.kind {
            1 | 2 | 8 | 9 => noise(p, self.kind == 2 || self.kind == 9, self.mode, &a),
            3 => [wave(p, self.mode, &a); 3],
            4 => gabor(p, self.mode == 1, &a),
            5..=7 | 10..=16 => {
                let dimensions = match self.kind {
                    10..=12 => 1,
                    13..=16 => 4,
                    _ if self.mode & 32 != 0 => 3,
                    _ => 2,
                };
                let key = (dimensions, self.mode, self.inputs);
                let result = match last {
                    Some(prev) if prev.key == key => prev.result,
                    _ => {
                        let result = voronoi(p, dimensions, self.mode, &a);
                        *last = Some(Voronoi { key, result });
                        result
                    }
                };
                match self.kind {
                    6 | 11 | 14 => result.color,
                    7 | 15 => [result.point[0], result.point[1], result.point[2]],
                    12 | 16 => [result.point[dimensions - 1]; 3],
                    _ => [result.distance; 3],
                }
            }
            _ => pattern::evaluate(self.kind, self.mode, a),
        }
    }
}

// Jenkins lookup3, including the extra mixing round for four coordinates.
pub(super) fn hash([x, y, z, w]: [u32; 4], n: usize) -> u32 {
    let seed = 0xdeadbeef_u32 + 13 + 4 * n as u32;
    let mut a = seed.wrapping_add(x);
    let mut b = seed.wrapping_add(if n > 1 { y } else { 0 });
    let mut c = seed.wrapping_add(if n > 2 { z } else { 0 });
    if n == 4 {
        for k in [4, 6, 8, 16, 19, 4] {
            a = a.wrapping_sub(c) ^ c.rotate_left(k);
            c = c.wrapping_add(b);
            (a, b, c) = (b, c, a);
        }
        a = a.wrapping_add(w);
    }
    for k in [14, 11, 25, 16, 4, 14, 24] {
        c = (c ^ b).wrapping_sub(b.rotate_left(k));
        (a, b, c) = (b, c, a);
    }
    b
}

// Fractal recurrences adapted from Blender Cycles kernel/svm/fractal_noise.h,
// noisetex.h, wave.h, gabor.h and voronoi.h (Blender Foundation, Apache-2.0).
fn random(key: [f32; 4], n: usize) -> f32 {
    hash(key.map(f32::to_bits), n) as f32 / 4294967296.
}

type Point = [f32; 4];

fn dimensions(mode: u16) -> usize {
    [3, 1, 2, 4][usize::from(mode >> 4)]
}

fn perlin(p: Point, n: usize) -> f32 {
    let p = p.map(|t| t.clamp(-1e30, 1e30));
    if n == 3 {
        return crate::noise::perlin([p[0], p[1], p[2]]);
    }
    let p = p.map(|t| t % 100000. + if t.abs() >= 1000000. { 0.5 } else { 0. });
    let frac = p.map(|t| t - t.floor());
    let fade = frac.map(|t| t * t * t * (t * (t * 6. - 15.) + 10.));
    let mut sum = 0.;
    for corner in 0..(1 << n) {
        let mut weight = 1.;
        let mut cell = [0; 4];
        let mut q = [0.; 4];
        for i in 0..n {
            let bit = (corner >> i) & 1;
            weight *= if bit == 1 { fade[i] } else { 1. - fade[i] };
            cell[i] = (p[i].floor() as i32 + bit) as u32;
            q[i] = frac[i] - bit as f32;
        }
        let [x, y, z, w] = q;
        let h = hash(cell, n) & 31;
        let sign = |v: f32, bit: u32| if h & bit == 0 { v } else { -v };
        let grad = match n {
            1 => sign((1 + (h & 7)) as f32 * x, 8),
            2 => {
                sign(if h & 4 == 0 { x } else { y }, 1)
                    + 2. * sign(if h & 4 == 0 { y } else { x }, 2)
            }
            _ => {
                sign(if h < 24 { x } else { y }, 1)
                    + sign(if h < 16 { y } else { z }, 2)
                    + sign(if h < 8 { z } else { w }, 4)
            }
        };
        sum += weight * grad;
    }
    sum * match n {
        1 => 0.25,
        2 => 0.6616,
        _ => 0.8344,
    }
}

fn offset(p: Point, seed: f32, n: usize) -> Point {
    std::array::from_fn(|i| p[i] + (100. + 100. * random([seed, i as f32, 0., 0.], n.min(2))))
}

fn noise(p: V, rgb: bool, mode: u16, a: &[f32; 18]) -> V {
    let n = dimensions(mode);
    let mut p = [p[0], p[1], p[2], (a[10] * a[3]).clamp(-1e30, 1e30)];
    if a[9] != 0. {
        p = std::array::from_fn(|i| {
            if i < n {
                p[i] + a[9] * perlin(offset(p, i as f32, n), n)
            } else {
                0.
            }
        });
    }
    let channel = |q| fractal(q, mode, a[4], a[5], a[6], a[7], a[8]);
    let r = channel(p);
    if rgb {
        [
            r,
            channel(offset(p, n as f32, n)),
            channel(offset(p, (n + 1) as f32, n)),
        ]
    } else {
        [r; 3]
    }
}

fn fractal(
    mut p: Point,
    mode: u16,
    detail: f32,
    rough: f32,
    lac: f32,
    bias: f32,
    gain: f32,
) -> f32 {
    let detail = detail.clamp(0., 15.);
    let kind = mode & 7;
    let mut sum = if kind == 1 { 1. } else { 0. };
    let (mut amp, mut weight, mut total) = (1.0_f32, 1.0_f32, 0.0_f32);
    for i in 0..=detail.ceil() as i32 {
        let fraction = if i as f32 > detail {
            detail.fract()
        } else {
            1.
        };
        let t = perlin(p, dimensions(mode));
        match kind {
            1 => sum *= 1. + fraction * amp * t,
            2 => {
                if fraction < 1. {
                    break;
                }
                weight *= (bias - t.abs()).powi(2);
                sum += weight * amp;
                weight = (weight * gain).clamp(0., 1.);
            }
            3 => {
                if weight <= 0.001 {
                    break;
                }
                let signal = (bias + t) * amp;
                weight = weight.min(1.);
                sum += fraction * weight * signal;
                weight *= gain * signal;
            }
            4 => sum += fraction * (bias + t) * amp * if i == 0 { 1. } else { sum },
            _ => {
                if fraction < 1. && mode & 8 != 0 {
                    let x = sum / total;
                    return 0.5 + 0.5 * (x + fraction * ((sum + t * amp) / (total + amp) - x));
                }
                sum += t * amp * fraction;
                total += amp;
            }
        }
        amp *= rough.max(0.);
        p = p.map(|x| x * lac);
    }
    if kind == 0 && mode & 8 != 0 {
        0.5 + 0.5 * sum / total
    } else {
        sum
    }
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn wave(p: V, mode: u16, a: &[f32; 18]) -> f32 {
    let p = p.map(|x| (x + 0.000001) * 0.999999);
    let axis = usize::from(mode & 3);
    let mut n = if mode & 4 != 0 {
        let mut q = p;
        if axis < 3 {
            q[axis] = 0.;
        }
        dot(q, q).sqrt() * 20.
    } else if axis < 3 {
        p[axis] * 20.
    } else {
        (p[0] + p[1] + p[2]) * 10.
    };
    n += a[8];
    if a[4] != 0. {
        n += a[4]
            * (fractal(
                [p[0] * a[6], p[1] * a[6], p[2] * a[6], 0.],
                8,
                a[5],
                a[7],
                2.,
                0.,
                0.,
            ) * 2.
                - 1.);
    }
    match mode >> 3 {
        1 => n / TAU - (n / TAU).floor(),
        2 => 2. * (n / TAU - (n / TAU + 0.5).floor()).abs(),
        _ => 0.5 - 0.5 * n.cos(),
    }
}

// Each neighboring cell contributes eight oriented, windowed impulses.
// Outputs are three views of the same accumulated complex phasor.
fn gabor(p: V, volume: bool, a: &[f32; 18]) -> V {
    let freq = a[4].max(0.001);
    let isotropy = 1. - a[5].clamp(0., 1.);
    let axis = [a[6], a[7], a[8]];
    let length = dot(axis, axis).sqrt().max(1e-15);
    let inclination = (axis[2] / length).clamp(-1., 1.).acos();
    let azimuth = axis[1].atan2(axis[0]);
    let mut re = 0.;
    let mut im = 0.;
    let zmax = i32::from(volume);
    let floor = p.map(f32::floor);
    for z in -zmax..=zmax {
        for y in -1..=1 {
            for x in -1..=1 {
                let delta = [x as f32, y as f32, z as f32];
                let cell: V = std::array::from_fn(|i| floor[i] + delta[i]);
                let [u, v, w] = cell;
                let h = |s| {
                    if volume {
                        random([u, v, w, s], 4)
                    } else {
                        random([u, v, s, 0.], 3)
                    }
                };
                let second = |s| {
                    if volume {
                        random([w, u, s, v], 4)
                    } else {
                        random([s, u, v, 0.], 3)
                    }
                };
                for i in 0..8 {
                    let s = (i * 3) as f32;
                    let center = [
                        h(s + 1.),
                        second(s + 1.),
                        if volume {
                            random([s + 1., w, v, u], 4)
                        } else {
                            0.
                        },
                    ];
                    let mut q: V = std::array::from_fn(|j| p[j] - floor[j] - delta[j] - center[j]);
                    if !volume {
                        q[2] = 0.;
                    }
                    let r2 = dot(q, q);
                    if r2 >= 1. {
                        continue;
                    }
                    let angle = if volume {
                        let theta = inclination + PI * isotropy * h(s);
                        let phi = azimuth + PI * isotropy * second(s);
                        dot(
                            q,
                            [
                                theta.sin() * phi.cos(),
                                theta.sin() * phi.sin(),
                                theta.cos(),
                            ],
                        )
                    } else {
                        let theta = axis[0] + PI * isotropy * (h(s) - 0.5);
                        q[0] * theta.cos() + q[1] * theta.sin()
                    } * TAU
                        * freq;
                    let weight = if h(s + 2.) < 0.5 { -1. } else { 1. };
                    let envelope = weight * (-PI * r2).exp() * (0.5 + 0.5 * (PI * r2).cos());
                    re += envelope * angle.cos();
                    im += envelope * angle.sin();
                }
            }
        }
    }
    let norm = if volume { 6. * 0.8408964 } else { 6. };
    [
        0.5 + 0.5 * im / norm,
        (im.atan2(re) + PI) / TAU,
        (re * re + im * im).sqrt() / norm,
    ]
}

// Cycles 5.3 hashes Voronoi lattice coordinates with signed PCG. The
// arithmetic right shift matters for negative coordinates and large seeds.
fn cell_random(cell: [i32; 3], volume: bool) -> V {
    let mut h = cell.map(|v| v.wrapping_mul(1664525).wrapping_add(1013904223));
    for round in 0..2 {
        if round == 1 {
            h = h.map(|v| v ^ (v >> 16));
        }
        let k = if volume { h[2] } else { 1664525 };
        h[0] = h[0].wrapping_add(h[1].wrapping_mul(k));
        h[1] = h[1].wrapping_add(h[0].wrapping_mul(k));
        if volume {
            h[2] = h[2].wrapping_add(h[0].wrapping_mul(h[1]));
        }
    }
    h.map(|v| (v & 0x7fffffff) as f32 / 2147483648.)
}

fn cell_sample(key: [i32; 4], dimensions: usize) -> (Point, V) {
    let [x, y, z, _] = key;
    if dimensions == 1 {
        let rgb = std::array::from_fn(|i| {
            random([x as f32, i as f32, 0., 0.], if i == 0 { 1 } else { 2 })
        });
        return ([rgb[0], 0., 0., 0.], rgb);
    }
    if dimensions == 4 {
        let mut h = key.map(|v| v.wrapping_mul(1664525).wrapping_add(1013904223));
        for round in 0..2 {
            if round == 1 {
                h = h.map(|v| v ^ (v >> 16));
            }
            for (dst, a, b) in [(0, 1, 3), (1, 2, 0), (2, 0, 1), (3, 1, 2)] {
                h[dst] = h[dst].wrapping_add(h[a].wrapping_mul(h[b]));
            }
        }
        let q = h.map(|v| (v & 0x7fffffff) as f32 / 2147483648.);
        return (q, [q[0], q[1], q[2]]);
    }
    let color = cell_random([x, y, z], true);
    let [u, v, w] = if dimensions == 3 {
        color
    } else {
        cell_random([x, y, 0], false)
    };
    ([u, v, w, 0.], color)
}

fn dot4(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn distance(q: Point, metric: u16, exponent: f32) -> f32 {
    let [x, y, z, w] = q.map(f32::abs);
    match metric {
        1 => x + y + z + w,
        2 => x.max(y).max(z).max(w),
        3 => (x.powf(exponent) + y.powf(exponent) + z.powf(exponent) + w.powf(exponent))
            .powf(1. / exponent),
        _ => dot4(q, q).sqrt(),
    }
}

#[derive(Clone, Copy)]
struct Cell {
    distance: f32,
    point: Point,
    color: V,
}

fn voronoi_octave(p: Point, dimensions: usize, mode: u16, a: &[f32; 18]) -> Cell {
    let feature = mode & 7;
    let metric = if dimensions == 1 || feature >= 3 {
        0
    } else {
        (mode >> 3) & 3
    };
    let smooth = if feature == 2 {
        a[7].clamp(0., 1.) * 0.5
    } else {
        0.
    };
    let radius = if smooth > 0. { 2 } else { 1 };
    let jitter = a[9].clamp(0., 1.);
    let base = p.map(|x| x.floor().clamp(-2147483520., 2147483520.) as i32);
    let local: Point = std::array::from_fn(|i| p[i] - base[i] as f32);
    let mut first = Cell {
        distance: 1e30,
        point: [0.; 4],
        color: [0.; 3],
    };
    let mut second = first;
    let mut nearest = [0; 4];
    if dimensions == 1 && feature == 3 {
        let point = |i: f32| i + jitter * random([base[0] as f32 + i, 0., 0., 0.], 1);
        let edge = |i| ((point(0.) + point(i)) * 0.5 - local[0]).abs();
        first.distance = edge(-1.).min(edge(1.));
        return first;
    }
    let span = 2_i32 * radius + 1;
    for pass in 0..=i32::from(feature >= 3) {
        let center = if pass == 1 && feature == 4 {
            nearest
        } else {
            [0; 4]
        };
        for mut index in 0..span.pow(dimensions as u32) {
            let mut delta = center;
            for component in &mut delta[..dimensions] {
                *component += index % span - radius;
                index /= span;
            }
            let key = std::array::from_fn(|i| base[i] + delta[i]);
            let (rnd, color) = cell_sample(key, dimensions);
            let q: Point = std::array::from_fn(|i| {
                if i < dimensions {
                    delta[i] as f32 + jitter * rnd[i] - local[i]
                } else {
                    0.
                }
            });
            if pass == 1 {
                let d: Point = std::array::from_fn(|i| q[i] - first.point[i]);
                let l2 = dot4(d, d);
                if feature == 4 {
                    if delta != nearest {
                        second.distance = second.distance.min(0.5 * l2.sqrt());
                    }
                } else if l2 > 0.0001 {
                    let mid = std::array::from_fn(|i| (q[i] + first.point[i]) * 0.5);
                    second.distance = second.distance.min(dot4(mid, d) / l2.sqrt());
                }
                continue;
            }
            let d = distance(q, metric, a[8]);

            let sample = Cell {
                distance: d,
                point: q,
                color,
            };
            if smooth > 0. {
                let t = (0.5 + 0.5 * (first.distance - d) / smooth).clamp(0., 1.);
                let h = t * t * (3. - 2. * t);
                let correction = smooth * h * (1. - h);
                first.distance = first.distance * (1. - h) + d * h - correction;
                let mix = |u: f32, v: f32| u * (1. - h) + v * h - correction / (1. + 3. * smooth);
                first.color = std::array::from_fn(|i| mix(first.color[i], color[i]));
                first.point = std::array::from_fn(|i| mix(first.point[i], q[i]));
            } else if d < first.distance {
                if feature == 1 {
                    second = first;
                }
                first = sample;
                nearest = delta;
            } else if feature == 1 && d < second.distance {
                second = sample;
            }
        }
    }
    let mut hit = if feature == 1 || feature >= 3 {
        second
    } else {
        first
    };
    hit.point = std::array::from_fn(|i| hit.point[i] + p[i]);
    hit.point[dimensions..].fill(0.);
    hit
}

// Different output sockets share the same nearest cells. Keep just the
// latest result, keyed by dimension, exact mode and input registers.
pub(super) struct Voronoi {
    key: (usize, u16, [u8; 18]),
    result: Cell,
}

fn voronoi(p: V, dimensions: usize, mode: u16, a: &[f32; 18]) -> Cell {
    let feature = mode & 7;
    let rough = a[5].clamp(0., 1.);
    let detail = if feature == 4 || rough == 0. {
        0.
    } else {
        a[4].clamp(0., 15.)
    };
    let radius = 0.5 + 0.5 * a[9].clamp(0., 1.);
    let p = [
        p[0],
        p[1],
        if dimensions >= 3 { p[2] } else { 0. },
        (a[10] * a[3]).clamp(-1e30, 1e30),
    ];
    let mut sum = Cell {
        distance: if feature == 3 { 8. } else { 0. },
        point: [0.; 4],
        color: [0.; 3],
    };
    let mut total = if feature == 3 { radius } else { 0. };
    let (mut scale, mut amp) = (1., 1.);
    for i in 0..=detail.ceil() as i32 {
        let cell = voronoi_octave(p.map(|x| x * scale), dimensions, mode, a);
        let w = amp
            * if i as f32 > detail {
                detail.fract()
            } else {
                1.
            };
        if feature == 3 {
            sum.distance += w * ((cell.distance / scale).min(sum.distance) - sum.distance);
            total += w * (radius / scale - total);
        } else {
            total += w;
            sum.distance += w * cell.distance;
            for j in 0..3 {
                sum.color[j] += w * cell.color[j];
            }
            // Position and W use successive interpolation, not the weighted
            // sum used by Distance and Color.
            for j in 0..4 {
                sum.point[j] += w * (cell.point[j] / scale - sum.point[j]);
            }
        }
        amp *= rough;
        scale *= a[6];
        if scale == 0. {
            break;
        }
    }
    sum.point = sum.point.map(|x| super::safe_div(x, a[3]));
    if mode & 64 != 0 && feature != 4 {
        let mut corner = [0.; 4];
        corner[..dimensions].fill(radius);
        let bound = if dimensions == 1 {
            radius
        } else {
            distance(corner, (mode >> 3) & 3, a[8])
        };
        let k = match feature {
            3 => 1.,
            1 => 2. * bound,
            _ => bound,
        };
        sum.distance = super::safe_div(sum.distance, total * k);
        sum.color = sum.color.map(|x| super::safe_div(x, total));
    }
    sum
}
