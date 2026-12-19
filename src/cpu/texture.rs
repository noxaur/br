//! CPU counterparts of the device shaders. Blender noise and authored frame
//! coefficients use f32, even though CPU rays and interpolation use f64.
use crate::bvh::Hit;
use br::{Frame, Image, Mapping, NormalMap, Scene, Vec3 as V};

use br::noise::{distorted, noise};
/// Cycles maps +X to the center, +Y to one quarter, +Z to the top.
/// Linear filtering wraps both axes, including the two rows at the poles.
pub fn environment(scene: &Scene, d: V) -> V {
    let Some(im) = scene.environment else {
        return scene.world;
    };
    let d = if let Some(rows) = scene.environment_mapping {
        let [x, y, z] = rows.map(|[x, y, z, t]| V(x, y, z).dot(d) + t);
        // Fix longitude at a pole and sample the center for the zero vector.
        if x == 0. && y == 0. {
            V(0., 0., z + 0.)
        } else {
            V(x, y, z)
        }
    } else {
        d
    };
    if scene.environment_projective {
        let axis = |v: f64, n: usize| {
            let t = if d.2.abs() > 1e-20 { v / d.2 } else { 0. };
            (t - t.floor()) * n as f64
        };
        return scene.world
            * filtered(
                &scene.pixels,
                im,
                axis(d.0, im.width),
                axis(d.1, im.height),
                true,
            );
    }
    let u = 0.5 - d.1.atan2(d.0) / std::f64::consts::TAU;
    let v = 0.5 + d.2.atan2(d.0.hypot(d.1)) / std::f64::consts::PI;
    let x = u * im.width as f64 - 0.5;
    let mut y = v * im.height as f64 - 0.5;
    if scene.environment_poles {
        y = y.clamp(0., (im.height - 1) as f64);
    }
    scene.world * filtered(&scene.pixels, im, x, y, false)
}

fn filtered(pixels: &[[f32; 3]], im: Image, x: f64, y: f64, closest: bool) -> V {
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

fn interpolate(a: f32, b: f32, c: f32, h: Hit) -> f64 {
    a as f64 + (b - a) as f64 * h.u + (c - a) as f64 * h.v
}
pub fn uv_at(uv: [f32; 6], h: Hit) -> [f64; 2] {
    std::array::from_fn(|k| interpolate(uv[k], uv[k + 2], uv[k + 4], h))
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

pub fn sample(pixels: &[[f32; 3]], m: &Mapping, h: Hit) -> V {
    let mut rgb = sample_uv(pixels, m, uv_at(m.uv, h));
    if let Some([a, b, c]) = m.overlay {
        let amount = noise(
            std::array::from_fn(|k| interpolate(a[k], b[k], c[k], h) as f32),
            a[3],
            b[3],
            c[3],
        );
        rgb = rgb.map(|x| {
            let x = x as f32;
            (x + amount * if x < 0.5 { x } else { 1. - x }) as f64
        });
    }
    rgb
}
fn xyz([x, y, z, _]: Frame) -> V {
    V::from([x, y, z])
}
fn weights(h: Hit) -> [f32; 3] {
    let (u, v) = (h.u as f32, h.v as f32);
    [1. - u - v, u, v]
}
fn blend(f: &[Frame], [w, u, v]: [f32; 3]) -> V {
    xyz(f[0]) * w as f64 + xyz(f[1]) * u as f64 + xyz(f[2]) * v as f64
}
pub fn noise_ramp(f: &[Frame; 6], h: Hit) -> V {
    let p = blend(&f[3..], weights(h)).array().map(|x| x as f32);
    let fac = 0.5 * noise(p, 1., f[0][0], f[0][1]) + 0.5;
    let t = ((fac - f[3][3]) / (f[4][3] - f[3][3])).clamp(0., 1.) as f64;
    xyz(f[1]) * (1. - t) + xyz(f[2]) * t
}

pub fn mapped(map: &NormalMap, rgb: V, h: Hit, n: V, ng: V) -> V {
    let t = &map.frame;
    let f = if map.object { &t[..] } else { &t[3..] };
    let world = |v: V| blend(&f[3..], v.array().map(|x| x as f32));
    let [w, u, v] = weights(h);
    let interp = |a: &[Frame]| a[0][3] * w + a[1][3] * u + a[2][3] * v;
    let mut base = blend(f, [w, u, v]);
    let r = if map.object {
        world(rgb * 2. - V::splat(1.))
    } else {
        let strength = f[0][3];
        if strength == 0. || base.dot(base) <= 1e-20 {
            return n;
        }
        base = base.unit();
        let tangent = blend(t, [w, u, v]);
        let q = tangent * ((2. * rgb.0 - 1.) * strength as f64)
            + base.cross(tangent) * (interp(t) as f64 * (2. * rgb.1 - 1.) * strength as f64)
            + base * (1. + (2. * rgb.2 - 2.) * strength.clamp(0., 1.) as f64);
        world(q)
    };
    if r.dot(r) <= 1e-30 {
        return n;
    }
    let r = if world(base).dot(ng) < 0. {
        -r.unit()
    } else {
        r.unit()
    };
    let strength = interp(f);
    if !map.object || strength == 1. {
        return r;
    }
    let r = n + (r - n) * strength.max(0.) as f64;
    if r.dot(r) > 1e-30 { r.unit() } else { n }
}

// Cycles compact position differential, transformed to noise space by
// the final three rows of the frame.
pub fn bumped(f: &[Frame; 6], h: Hit, n: V, ng: V, dp: f32) -> V {
    let (strength, scale, width) = (f[0][3], f[1][3], f[2][3]);
    let p = blend(f, weights(h)).array();
    let height = |d: V| {
        let q = std::array::from_fn(|k| (p[k] + width as f64 * xyz(f[k + 3]).dot(d)) as f32);
        0.5 * noise(q, 1., f[3][3], f[4][3]) + 0.5
    };
    bump([strength, scale, width], n, ng, dp, height)
}

pub fn world_bumped(layer: &[Frame; 3], p: V, n: V, ng: V, dp: f32) -> V {
    let [strength, distance, width, _] = layer[0];
    let [detail, rough, distortion, _] = layer[2];
    bump([strength, distance, width], n, ng, dp, |d| {
        let pos = (p + d * width as f64).array();
        let q = std::array::from_fn(|k| pos[k] as f32 * layer[1][k]);
        distorted(q, detail, rough, distortion)
    })
}

fn bump([strength, scale, width]: [f32; 3], n: V, ng: V, dp: f32, height: impl Fn(V) -> f32) -> V {
    let V(x, y, z) = ng;
    let a = if x != y || x != z {
        V(z - y, x - z, y - x)
    } else {
        V(z - y, x + z, -y - x)
    }
    .unit();
    let (dx, dy) = (a * dp as f64, ng.cross(a) * dp as f64);
    br::apply_bump(
        [strength, scale, width],
        n,
        [dx, dy],
        [height(V::ZERO), height(dx), height(dy)],
    )
}
pub fn shadow(ns: V, n: V, i: V) -> f64 {
    if ns == n {
        return 1.;
    }
    let (ci, cd) = (ns.dot(i) as f32, ns.dot(n) as f32);
    if ci * cd * (n.dot(i) as f32) < 0. {
        return 0.;
    }
    let (ci, cd) = (ci.abs(), cd.abs());
    if cd >= 1. || ci >= 1. {
        return 1.;
    }
    if ci < 1e-6 {
        return 0.;
    }
    let a2 = (0.125 * (1. / (cd * cd) - 1.)).min(1.);
    let t2 = 1. / (ci * ci) - 1.;
    (1. / (1. + 0.5 * ((1. + a2 * t2.max(0.)).sqrt() - 1.))) as f64
}
