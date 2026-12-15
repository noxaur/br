//! CPU counterparts of the device shaders. Blender noise and authored frame
//! coefficients use f32, even though CPU rays and interpolation use f64.
use crate::bvh::Hit;
use br::{Frame, Mapping, NormalMap, Vec3 as V};

fn gradient([i, j, k]: [i32; 3], [x, y, z]: [f32; 3]) -> f32 {
    // Jenkins lookup3 finalizer at the integer lattice point.
    let seed = 0xdeadbeefu32 + 25;
    let [mut a, mut b, mut c] = [i, j, k].map(|v| seed.wrapping_add(v as u32));
    let step = |x: u32, y: u32, n| (x ^ y).wrapping_sub(y.rotate_left(n));
    c = step(c, b, 14);
    a = step(a, c, 11);
    b = step(b, a, 25);
    c = step(c, b, 16);
    a = step(a, c, 4);
    b = step(b, a, 14);
    let h = step(c, b, 24) & 15;
    let u = if h < 8 { x } else { y };
    let v = match h {
        0..=3 => y,
        12 | 14 => x,
        _ => z,
    };
    (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
}
fn perlin(p: [f32; 3]) -> f32 {
    let p = p.map(|x| x % 100000. + if x.abs() >= 1000000. { 0.5 } else { 0. });
    let base = p.map(|v| v.floor() as i32);
    let frac = p.map(|x| x - x.floor());
    let fade = frac.map(|t| t * t * t * (t * (t * 6. - 15.) + 10.));
    let mut sum = 0.;
    for i in 0..8 {
        let offset: [i32; 3] = std::array::from_fn(|k| (i >> k) & 1);
        let mut weight = 1.;
        for k in 0..3 {
            weight *= if offset[k] == 1 {
                fade[k]
            } else {
                1. - fade[k]
            };
        }
        sum += weight
            * gradient(
                std::array::from_fn(|k| base[k] + offset[k]),
                std::array::from_fn(|k| frac[k] - offset[k] as f32),
            );
    }
    0.982 * sum
}
fn noise(mut p: [f32; 3], factor: f32, detail: f32, roughness: f32) -> f32 {
    let (mut sum, mut weight, mut amplitude) = (0., 0., 1.);
    for _ in 0..=detail as u32 {
        sum += amplitude * perlin(p);
        weight += amplitude;
        amplitude *= roughness;
        p = p.map(|x| x * 2.);
    }
    factor * sum / weight
}
pub fn sample(pixels: &[[f32; 3]], m: &Mapping, h: Hit) -> V {
    let im = m.image;
    let interp = |a: f32, b: f32, c: f32| a as f64 + (b - a) as f64 * h.u + (c - a) as f64 * h.v;
    let coord = |k: usize, size: usize| {
        let x = interp(m.uv[k], m.uv[k + 2], m.uv[k + 4]);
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
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let pixel = |a: i32, b: i32| {
        let wrap = |v: i32, n: usize| v.rem_euclid(n as i32) as usize;
        V::from(pixels[im.offset + wrap(b, im.height) * im.width + wrap(a, im.width)])
    };
    let mut rgb = pixel(i, j);
    if !m.closest {
        let (x, y) = (x - i as f64, y - j as f64);
        rgb = (rgb * (1. - x) + pixel(i + 1, j) * x) * (1. - y)
            + (pixel(i, j + 1) * (1. - x) + pixel(i + 1, j + 1) * x) * y;
    }
    if im.srgb {
        rgb = rgb.map(|x| {
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        });
    }
    if let Some([a, b, c]) = m.overlay {
        let amount = noise(
            std::array::from_fn(|k| interp(a[k], b[k], c[k]) as f32),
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
    let V(x, y, z) = ng;
    let a = if x != y || x != z {
        V(z - y, x - z, y - x)
    } else {
        V(z - y, x + z, -y - x)
    }
    .unit();
    let (dx, dy) = (a * dp as f64, ng.cross(a) * dp as f64);
    let (rx, ry) = (dy.cross(n), n.cross(dx));
    let p = blend(f, weights(h)).array();
    let height = |d: V| {
        let q = std::array::from_fn(|k| (p[k] + width as f64 * xyz(f[k + 3]).dot(d)) as f32);
        0.5 * noise(q, 1., f[3][3], f[4][3]) + 0.5
    };
    let hc = height(V::ZERO);
    let det = dx.dot(rx) as f32;
    let grad = rx * (height(dx) - hc) as f64 + ry * (height(dy) - hc) as f64;
    let r = n * (width * det.abs()) as f64
        - grad
            * if det < 0. {
                -scale as f64
            } else {
                scale as f64
            };
    let l2 = r.dot(r) as f32;
    if l2 <= 0. {
        return n;
    }
    let r = r * (l2.sqrt().recip() as f64);
    if strength == 1. {
        return r;
    }
    let r = r * strength as f64 + n * (1. - strength) as f64;
    if r.dot(r) > 1e-30 { r.unit() } else { n }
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
