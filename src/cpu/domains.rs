//! Emission contexts. The caller owns visibility, emitter normalization and MIS.
use crate::texture;
use br::{PathState, Scene, ShaderContext, Shape, Vec3 as V};

fn evaluate(s: &Scene, m: usize, p: V, n: V, d: V, uv: [f32; 2], path: PathState) -> V {
    let mut context = ShaderContext::point(n, -d, path);
    context.background = !path.sampled;
    s.shaders[m]
        .as_ref()
        .unwrap()
        .evaluate(p, context, uv, |map, u, v| {
            texture::sample_uv(&s.pixels, map, [u.into(), v.into()])
        })
        .radiance(V::ZERO)
}

pub fn world(s: &Scene, d: V, mut path: PathState) -> V {
    let rgb = texture::environment(s, d);
    let Some(m) = s.world_program else { return rgb };
    path.length = f32::MAX as f64;
    rgb * evaluate(s, m, d, -d, d, [0.; 2], path)
}

fn emission(mut path: PathState, t: f64) -> PathState {
    path.length = t;
    path.sampled = true;
    path.depth += 1;
    path.shadow = false;
    path
}

pub fn sun(s: &Scene, k: usize, d: V, path: PathState) -> V {
    let tint = s.suns[k].tint(d);
    let Some(&m) = s.sun_programs.get(&k) else {
        return tint;
    };
    tint * evaluate(s, m, -d, -d, d, [0.; 2], emission(path, f32::MAX as f64))
}

pub fn lamp(s: &Scene, k: usize, o: V, w: V, path: PathState) -> V {
    let l = &s.lights[k];
    let [tangent, norm] = l.spread;
    let gain = if norm > 0. && tangent == 0. {
        if l.back.dot(w) <= 0. || l.back.cross(w).length() > 1e-5 * w.length() {
            return V::ZERO;
        }
        std::f64::consts::PI
    } else if tangent > 0. {
        let c = l.back.dot(w);
        if c <= 0. {
            return V::ZERO;
        }
        (tangent - l.back.cross(w).length() / c).max(0.) * norm
    } else {
        1.
    };
    let Some(&m) = s.lamp_programs.get(&k) else {
        return V::splat(gain);
    };
    let p = o + w;
    let q = p - l.position;
    let d = w.unit();
    let (n, uv) = match l.shape {
        Shape::Rectangle | Shape::Ellipse => {
            let axis = |v: V| (0.5 + (q.dot(v) / v.dot(v)).clamp(-0.5, 0.5)) as f32;
            (-l.back, [axis(l.u), axis(l.v)])
        }
        _ => (if l.sphere { q.unit() } else { -d }, [0.; 2]),
    };
    evaluate(s, m, p, n, d, uv, emission(path, w.length())) * gain
}

/// Intersect the same skewed full-width axes for primary and BSDF rays.
pub fn area_hit(l: &br::Light, o: V, d: V, tend: f64) -> Option<(f64, f64)> {
    use std::f64::consts::PI;
    let facing = d.dot(l.back);
    if facing <= 0. {
        return None;
    }
    let t = l.back.dot(l.position - o) / facing;
    if !(t > 0. && t < tend) {
        return None;
    }
    // Skewed full-width axes: solve q = x u + y v in the light plane.
    let n = l.u.cross(l.v);
    let nn = n.dot(n);
    let q = o + d * t - l.position;
    let (x, y) = (q.cross(l.v).dot(n) / nn, l.u.cross(q).dot(n) / nn);
    let area = nn.sqrt();
    let (inside, area) = if l.shape == Shape::Ellipse {
        (x * x + y * y <= 0.25, area * PI * 0.25)
    } else {
        (x.abs() <= 0.5 && y.abs() <= 0.5, area)
    };
    if !inside {
        return None;
    }
    Some((t, area))
}

// The disk bounds the nonzero angular support in the lamp plane. Samples
// outside the emitter have zero contribution. Never renormalize after rejection.
pub fn spread_disk(l: &br::Light, origin: V) -> Option<(f64, f64, f64)> {
    if l.spread[1] == 0. {
        return None;
    }
    let h = l.back.dot(l.position - origin);
    if h <= 0. {
        return None;
    }
    let r = h * l.spread[0];
    let area = l.u.cross(l.v).length()
        * if l.shape == Shape::Ellipse {
            std::f64::consts::FRAC_PI_4
        } else {
            1.
        };
    let disk = std::f64::consts::PI * r * r;
    (disk < area).then_some((h, r, disk / area))
}

pub fn proposal(l: &br::Light, o: V, u: f64, v: f64) -> Option<(V, f64)> {
    let (h, r, ratio) = spread_disk(l, o)?;
    let axis = l.u.unit();
    let (sin, cos) = (std::f64::consts::TAU * v).sin_cos();
    let w = l.back * h + (axis * cos + l.back.cross(axis) * sin) * (r * u.sqrt());
    let scale = if area_hit(l, o, w.unit(), f64::INFINITY).is_none() {
        0.
    } else if r == 0. {
        let area = l.u.cross(l.v).length()
            * if l.shape == Shape::Ellipse {
                std::f64::consts::FRAC_PI_4
            } else {
                1.
            };
        h * h / area
    } else {
        ratio
    };
    Some((w, scale))
}
