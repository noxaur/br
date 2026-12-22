//! Scene-wide geometry queries for shader programs. CPU and device readers use
//! the same preorder layout. Each node stores the distance to its next sibling.
use crate::{Frame, Result, Scene, Triangle, Vec3 as V};
use std::sync::Arc;

fn frame(v: V, w: f32) -> Frame {
    [v.0 as f32, v.1 as f32, v.2 as f32, w]
}

fn build(out: &mut Vec<Frame>, scene: &Scene, faces: &mut [&Triangle], slots: usize) -> Result<()> {
    let start = out.len();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for tri in faces.iter() {
        let radius = tri.radii[0].max(tri.radii[1]);
        for p in [tri.a, tri.b, tri.c] {
            for (i, x) in p.array().into_iter().enumerate() {
                lo[i] = lo[i].min(x as f32 - radius);
                hi[i] = hi[i].max(x as f32 + radius);
            }
        }
    }
    for k in 0..3 {
        let pad = 1e-6 * (1. + lo[k].abs().max(hi[k].abs()));
        lo[k] -= pad;
        hi[k] += pad;
    }
    out.extend([
        frame(lo.into(), 0.),
        frame(hi.into(), f32::from(faces.len() == 1)),
    ]);
    if let [t] = faces {
        let hidden = scene
            .visibility
            .get(&t.object)
            .is_some_and(|v| v[2] & 128 != 0);
        let attrs = t.graph_attrs.iter().rev().take(slots);
        out.extend([
            frame(t.a, f32::from_bits(t.object as u32)),
            frame(
                t.b,
                f32::from(hidden)
                    + 2. * f32::from(
                        scene.no_shadow[t.material] || scene.shadow_hidden.contains(&t.object),
                    ),
            ),
            frame(t.c, attrs.len() as f32),
        ]);
        if t.has_radii() {
            // A curve leaf stores endpoints, radii and the two axes in
            // the same six frames as a triangle and its corner normals.
            out[start + 1][3] = 2.;
            let (tag, [r0, r1, code]) = t.curve_record();
            let axes = if let Some(&(scale, x, y, _)) = t.gaussian.as_deref() {
                // A splat has coincident endpoints. Store its widths in
                // the second endpoint, retaining the visibility bits.
                out[start + 3] = frame(scale, out[start + 3][3]);
                [x, y]
            } else {
                t.curve_tangents.as_deref().copied().unwrap_or([V::ZERO; 2])
            };
            out.extend([
                [r0, r1, code, tag],
                frame(axes[0], f32::from(t.curve_flags)),
                frame(axes[1], t.radii[0]),
            ]);
        } else {
            let ns = t.smooth.map_or([t.normal; 3], |i| scene.normals[i]);
            out.extend(ns.map(|v| frame(v, 0.)));
        }
        for attr in attrs {
            out.extend(*attr);
        }
    } else if !faces.is_empty() {
        let axis = (0..3)
            .max_by(|&i, &j| (hi[i] - lo[i]).total_cmp(&(hi[j] - lo[j])))
            .unwrap();
        let center = |t: &Triangle| (t.a + t.b + t.c).array()[axis];
        let mid = faces.len() / 2;
        faces.select_nth_unstable_by(mid, |a, b| center(a).total_cmp(&center(b)));
        let (a, b) = faces.split_at_mut(mid);
        build(out, scene, a, slots)?;
        build(out, scene, b, slots)?;
    }
    let skip = i32::try_from(out.len() - start)
        .map_err(|_| "raycast scene exceeds device address range")?;
    out[start][3] = f32::from_bits(skip as u32);
    Ok(())
}

pub(crate) fn attach(scene: &mut Scene) -> Result<()> {
    let Some(field) = scene
        .shaders
        .iter()
        .flatten()
        .flat_map(|s| &s.code)
        .filter_map(|op| match op {
            super::Instruction::Raycast { field, .. } => Some(if *field > 18 { 0 } else { *field }),
            _ => None,
        })
        .max()
    else {
        return Ok(());
    };
    // A self-only bevel or ray query cannot hit geometry belonging to
    // another object. Keep the full tree if any program can query the scene.
    let mut local = std::collections::HashSet::new();
    let mut global = false;
    for op in scene.shaders.iter().flatten().flat_map(|s| &s.code) {
        if let super::Instruction::Raycast { object, flags, .. } = op {
            global |= flags & 1 == 0;
            local.insert(*object);
        }
    }
    let mut faces: Vec<_> = scene
        .triangles
        .iter()
        .filter(|t| global || local.contains(&t.object))
        .collect();
    if faces.is_empty() {
        faces.extend(&scene.triangles)
    }
    let mut data = Vec::new();
    build(
        &mut data,
        scene,
        &mut faces,
        usize::from(field.saturating_sub(1) / 2),
    )?;
    let data: Arc<[Frame]> = data.into();
    for shader in scene.shaders.iter_mut().flatten() {
        if shader
            .code
            .iter()
            .any(|op| matches!(op, super::Instruction::Raycast { .. }))
        {
            shader.queries = data.clone();
        }
    }
    Ok(())
}

// Cosine-weighted directions at the actual shading point. Rotate the
// disk sequence per hit to avoid locking the pattern to a coarse face.
pub(super) fn occlusion(
    tree: &[Frame],
    ctx: super::Context<'_>,
    p: V,
    n: V,
    radius: f64,
    object: i32,
    (flags, samples): (u8, u8),
) -> V {
    if radius <= 0. || n.dot(n) <= 1e-20 {
        return V::splat(1.);
    }
    let n = if flags & 2 != 0 { -n.unit() } else { n.unit() };
    let a = if n.0 != n.1 || n.0 != n.2 {
        V(n.2 - n.1, n.0 - n.2, n.1 - n.0)
    } else {
        V(n.2 - n.1, n.0 + n.2, -n.1 - n.0)
    }
    .unit();
    let b = n.cross(a);
    let mut state = ctx.bary[0].to_bits() ^ ctx.bary[1].to_bits().rotate_left(16);
    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    let rotation = f64::from(state >> 8) * (std::f64::consts::TAU / 16777216.);
    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    let jitter = f64::from(state >> 8) / 16777216.;
    let mut visible = 0;
    for i in 0..samples {
        let r2 = (f64::from(i) + jitter) / f64::from(samples);
        let (sin, cos) = (rotation + f64::from(i) * 2.399963229728653).sin_cos();
        let d = (a * cos + b * sin) * r2.sqrt() + n * (1. - r2).sqrt();
        if cast(
            tree,
            p,
            d,
            radius,
            object,
            (flags, 0, ctx.query_min, ctx.source),
            None,
        )
        .0 == 0.
        {
            visible += 1;
        }
    }
    V::splat(f64::from(visible) / f64::from(samples))
}

// Cycles bevel.h uses a planar cubic density and power weighting between
// three projection axes. Accumulate every intersection along each chord.
struct Disk {
    center: V,
    normal: V,
    radius: f64,
    radial: f64,
    probability: f64,
}

pub(super) fn bevel(
    tree: &[Frame],
    ctx: super::Context<'_>,
    p: V,
    r: f64,
    object: i32,
    samples: u8,
) -> V {
    if r <= 0. || ctx.path.from_diffuse || ctx.path.shadow || ctx.geometric == V::ZERO {
        return ctx.normal;
    }
    let n = ctx.geometric;
    let a = if n.0 != n.1 || n.0 != n.2 {
        V(n.2 - n.1, n.0 - n.2, n.1 - n.0)
    } else {
        V(n.2 - n.1, n.0 + n.2, -n.1 - n.0)
    }
    .unit();
    let b = n.cross(a);
    let mut sum = V::ZERO;
    let mut state = ctx.bary[0].to_bits() ^ ctx.bary[1].to_bits().rotate_left(16);
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 8) as f64 + 0.5) / 16777216.
    };
    for i in 0..samples {
        let pick = (f64::from(i) + random()) / f64::from(samples);
        let (axis, tangent, bitangent, prob, angle) = if pick < 0.5 {
            (n, a, b, 0.5, pick * 2.)
        } else if pick < 0.75 {
            (a, n, b, 0.25, pick * 4. - 2.)
        } else {
            (b, a, n, 0.25, pick * 4. - 3.)
        };
        let xi = random();
        let mut x: f64 = 0.25;
        for _ in 0..10 {
            let f = x * x * (10. + x * (-20. + x * (15. - 4. * x))) - xi;
            let derivative = 20. * x * (1. - x).powi(3);
            if f.abs() < 1e-6 || derivative == 0. {
                break;
            }
            x = (x - f / derivative).clamp(0., 1.);
        }
        let radial = r * x;
        let h = (r * r - radial * radial).max(0.).sqrt();
        let (sin, cos) = (angle * std::f64::consts::TAU).sin_cos();
        let origin = p + axis * h + (tangent * cos + bitangent * sin) * radial;
        let disk = Disk {
            center: p,
            normal: n,
            radius: r,
            radial,
            probability: prob,
        };
        sum = sum
            + cast(
                tree,
                origin,
                -axis,
                2. * h,
                object,
                (1, 0, 0., None),
                Some(disk),
            );
    }
    if sum.dot(sum) <= 1e-20 {
        ctx.normal
    } else if ctx.backfacing {
        -sum.unit()
    } else {
        sum.unit()
    }
}

pub(super) fn trace(
    tree: &[Frame],
    o: V,
    d: V,
    limit: f64,
    object: i32,
    (flags, field): (u8, u8),
    shift: f64,
) -> V {
    cast(tree, o, d, limit, object, (flags, field, shift, None), None)
}

fn cast(
    tree: &[Frame],
    o: V,
    d: V,
    mut limit: f64,
    object: i32,
    (flags, field, shift, source): (u8, u8, f64, Option<&Triangle>),
    disk: Option<Disk>,
) -> V {
    let mut result = if field == 0 && disk.is_none() {
        V(0., 0., limit)
    } else {
        V::ZERO
    };
    let min_t = shift.max(if flags & 6 == 2 { 1e-5 } else { 0. });
    let xyz = |[x, y, z, _]: Frame| V::from([x, y, z]);
    let mut j = 0;
    while j < tree.len() {
        let lo = tree[j];
        let hi = tree[j + 1];
        let next = j + lo[3].to_bits() as usize;
        let (mut near, mut far): (f64, f64) = (min_t, limit);
        for k in 0..3 {
            let (x, v) = (o.array()[k], d.array()[k]);
            let (a, b) = (lo[k] as f64, hi[k] as f64);
            if v == 0. {
                if x < a || x > b {
                    far = -1.;
                }
            } else {
                let (s, t) = ((a - x) / v, (b - x) / v);
                near = near.max(s.min(t));
                far = far.min(s.max(t));
            }
        }
        if near > far {
            j = next;
            continue;
        }
        if hi[3] == 0. {
            j += 2;
            continue;
        }
        let f = &tree[j + 2..next];
        j = next;
        let same = f[0][3].to_bits() as i32 == object;
        let hidden = f[1][3] as u8;
        if if flags & 1 != 0 {
            !same
        } else {
            hidden & (if flags & 4 != 0 { 2 } else { 1 }) != 0
        } {
            continue;
        }
        let (a, b, c) = (xyz(f[0]), xyz(f[1]), xyz(f[2]));
        // AO rejects its originating primitive, not an interval in
        // front of it. A separate blocker can be arbitrarily close.
        if same
            && source
                .is_some_and(|tri| [tri.a, tri.b, tri.c].map(|v| xyz(frame(v, 0.))) == [a, b, c])
        {
            continue;
        }
        let (b, c) = (b - a, c - a);
        let (u, v, t, curve_normal) = if hi[3] == 2. {
            let gaussian = (f[3][3] == 2.5)
                .then(|| Box::new((xyz(f[1]), xyz(f[4]), xyz(f[5]), f64::from(f[3][2]))));
            let curve = Triangle {
                a,
                b: a + b,
                e1: b,
                radii: if gaussian.is_some() {
                    [f[5][3]; 2]
                } else {
                    [f[3][0], f[3][1]]
                },
                gaussian,
                curve_flags: f[4][3] as u8,
                curve_tangents: (f[3][3] >= 3.).then(|| Box::new([xyz(f[4]), xyz(f[5])])),
                ..Default::default()
            };
            let len = d.length();
            if len == 0. {
                continue;
            }
            let dir = d * len.recip();
            let Some((distance, u, v)) = curve.curve_hit(o, dir) else {
                continue;
            };
            let t = distance / len;
            if !(t > min_t && t < limit) {
                continue;
            }
            let n = if u == 1. && curve.curve_flags & 1 != 0 {
                (o + d * t - curve.b).unit()
            } else {
                curve.curve_normal(dir, u, v)
            };
            (u, 0., t, Some(n))
        } else {
            let (p, s) = (d.cross(c), o - a);
            let q = s.cross(b);
            let det = b.dot(p);
            let (u, v, t) = (s.dot(p) / det, d.dot(q) / det, c.dot(q) / det);
            if !(u >= 0. && v >= 0. && u + v <= 1. && t > min_t && t < limit) {
                continue;
            }
            (u, v, t, None)
        };
        if flags & 4 != 0 {
            return V::splat(1.);
        }
        let interpolate =
            |i: usize| xyz(f[i]) * (1. - u - v) + xyz(f[i + 1]) * u + xyz(f[i + 2]) * v;
        if let Some(ref disk) = disk {
            let g = curve_normal.unwrap_or_else(|| b.cross(c).unit());
            let mut normal = curve_normal.unwrap_or_else(|| interpolate(3));
            if normal.dot(normal) < 1e-20 {
                normal = g;
            }
            let pdf = disk.probability * g.dot(d).abs();
            let cosine = g.dot(disk.normal);
            let falloff = ((disk.radius - (o + d * t - disk.center).length())
                / (disk.radius - disk.radial))
                .max(0.);
            result = result
                + normal.unit() * (pdf * 16. / (1. + 3. * cosine * cosine) * falloff.powi(3));
            continue;
        }
        limit = t;
        result = match field {
            0 => V(1., f64::from(same), t),
            1 => o + d * t,
            2 if curve_normal.is_some() => curve_normal.unwrap(),
            2 => {
                let g = b.cross(c);
                let mut n = interpolate(3);
                if n.dot(n) < 1e-20 {
                    n = g;
                }
                if (g.dot(d) > 0.) == (n.dot(g) > 0.) {
                    -n.unit()
                } else {
                    n.unit()
                }
            }
            _ => {
                let i = 6 + 3 * usize::from((field - 3) / 2);
                if i >= f.len() {
                    V::ZERO
                } else {
                    let mut value = interpolate(i);
                    if field % 2 == 0 {
                        value.0 = f[i][3] as f64 * (1. - u - v)
                            + f[i + 1][3] as f64 * u
                            + f[i + 2][3] as f64 * v;
                    }
                    value
                }
            }
        };
    }
    result
}
