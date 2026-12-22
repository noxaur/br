//! Adaptive bilinear patches. Adjacent patches share one ordered set of
//! samples per edge, even when their interior grid resolutions differ.
use super::*;
use crate::Scene;

pub(super) struct Patch {
    pub material: Binding,
    pub smooth: bool,
}

pub(super) fn dice(
    mesh: &mut Mesh,
    quads: &[[usize; 4]],
    Patch { material, smooth }: Patch,
    md: Value<'_>,
    Instance {
        scene: source,
        world,
        ..
    }: Instance<'_>,
    camera: &Scene,
    warnings: &mut Warnings,
) -> Result<()> {
    let props = super::super::cycles(source);
    let pixels = md.int("adaptive_space") == 0;
    let rate = props.get("dicing_rate").copied().unwrap_or(1.)
        * md.float(if pixels {
            "adaptive_pixel_size"
        } else {
            "adaptive_object_edge_length"
        });
    if !rate.is_finite() || rate <= 0. {
        return Err("invalid adaptive edge length".into());
    }
    let rate = if pixels { rate.max(0.1) } else { rate };
    let offscreen = props
        .get("offscreen_dicing_scale")
        .copied()
        .unwrap_or(4.)
        .max(1.);
    let max =
        1usize << (props.get("max_subdivisions").copied().unwrap_or(12.) as usize).clamp(1, 16);
    let height = (source.int("r.ysch") as f64 * source.int("r.size") as f64 / 100.)
        .floor()
        .max(1.);
    let ratio = source.float("r.xasp") / source.float("r.yasp");
    let aspect = ratio * source.int("r.xsch") as f64 / source.int("r.ysch") as f64;
    let eye = DVec3::from_array(camera.eye.array());
    let forward = (DVec3::from_array(camera.target.array()) - eye).normalize();
    let right = forward
        .cross(DVec3::from_array(camera.up.array()))
        .normalize();
    let up = right.cross(forward);
    let half = camera
        .ortho_height
        .map_or_else(|| (camera.fov.to_radians() / 2.).tan(), |h| h / 2.);
    let pitch = 2. * half * ratio.min(1.) / height;
    let footprint = |v: DVec3| {
        if !pixels {
            return 1.;
        }
        let rel = v - eye;
        let depth = rel.dot(forward);
        let extent = if camera.ortho_height.is_some() {
            1.
        } else {
            depth
        };
        let off = |axis: DVec3, span: f64, shift: f64| {
            ((rel.dot(axis) - 2. * shift * span * extent).abs() - span * extent).max(0.)
                / (1. + span * span).sqrt()
        };
        let outside = off(right, half * aspect, camera.shift[0])
            .max(off(up, half, camera.shift[1]))
            .max(-depth);
        if camera.ortho_height.is_some() {
            pitch * (1. + (offscreen - 1.) * outside / half)
        } else {
            pitch * (rel.length() + outside.min(rel.length()) * (offscreen - 1.))
        }
    };
    #[derive(Clone)]
    struct Side {
        ids: Vec<usize>,
        split: bool,
    }
    let mut midpoints = HashMap::new();
    let mut edges = HashMap::<(usize, usize), Side>::new();
    let mut positions = std::mem::take(&mut mesh.positions);
    let mut triangles = Vec::new();
    let mut pending = Vec::new();
    for q in quads {
        // The first bisect of each axis also gives the neighboring patch
        // permanent shared edge midpoints.
        pending.push((
            std::array::from_fn(|k| Side {
                ids: vec![q[k], q[(k + 1) % 4]],
                split: true,
            }),
            0usize,
        ));
        while let Some((mut sides, depth)) = pending.pop() {
            if depth > 32 || positions.len() > 2 << 20 {
                return Err("excessive adaptive patch splitting".into());
            }
            let mut evaluate =
                |a: usize, b: usize, force_two: bool, positions: &mut Vec<DVec3>| -> Result<Side> {
                    let key = (a.min(b), a.max(b));
                    if let std::collections::hash_map::Entry::Vacant(entry) = edges.entry(key) {
                        let (x, y) = (positions[key.0], positions[key.1]);
                        let (u, v) = (world.transform_point3(x), world.transform_point3(y));
                        let span = u.distance(v);
                        let first = span / (rate * footprint(u.lerp(v, 0.25)));
                        let last = span / (rate * footprint(u.lerp(v, 0.75)));
                        if !first.is_finite() || !last.is_finite() {
                            return Err("invalid adaptive camera footprint".into());
                        }
                        let high = first.max(last).ceil();
                        let low = ((first + last) * 0.5).ceil();
                        let split = (high > 8. || high - low > 1.) && depth < 14;
                        let factor = if split {
                            1
                        } else {
                            (high as usize).clamp(if force_two { 2 } else { 1 }, max)
                        };
                        let mut ids = vec![key.0];
                        for i in 1..factor {
                            ids.push(positions.len());
                            positions.push(x.lerp(y, i as f64 / factor as f64));
                        }
                        ids.push(key.1);
                        entry.insert(Side { ids, split });
                    }
                    let mut side = edges[&key].clone();
                    if a > b {
                        side.ids.reverse()
                    }
                    Ok(side)
                };
            let axes = [
                sides[0].split || sides[2].split,
                sides[1].split || sides[3].split,
            ];
            if axes[0] || axes[1] {
                let lengths = sides
                    .each_ref()
                    .map(|s| positions[s.ids[0]].distance(positions[*s.ids.last().unwrap()]));
                let k = usize::from(
                    axes[1]
                        && (!axes[0]
                            || (lengths[0] + lengths[2]) * 1.00012345 < lengths[1] + lengths[3]),
                );
                if [k, k + 2]
                    .iter()
                    .any(|&i| !sides[i].split && sides[i].ids.len() == 2)
                {
                    // A one-segment opposite edge cannot be split without
                    // creating a crack. Resolve the other side as a strip.
                    warnings.insert("irregular adaptive patches use strip stitching");
                    for side in &mut sides {
                        if side.split {
                            let (a, b) = (side.ids[0], side.ids[1]);
                            let mut ids = vec![a];
                            for i in 1..8 {
                                ids.push(positions.len());
                                positions.push(positions[a].lerp(positions[b], i as f64 / 8.));
                            }
                            ids.push(b);
                            *side = Side { ids, split: false };
                        }
                    }
                } else {
                    let mut bisect = |s: &Side| -> Result<(Side, Side, usize)> {
                        let (a, b) = (s.ids[0], *s.ids.last().unwrap());
                        if s.split {
                            let key = (a.min(b), a.max(b));
                            let mid = *midpoints.entry(key).or_insert_with(|| {
                                let i = positions.len();
                                positions.push(positions[a].midpoint(positions[b]));
                                i
                            });
                            Ok((
                                evaluate(a, mid, false, &mut positions)?,
                                evaluate(mid, b, false, &mut positions)?,
                                mid,
                            ))
                        } else {
                            let count = s.ids.len() - 1;
                            let i = if a < b { count / 2 } else { count - count / 2 };
                            Ok((
                                Side {
                                    ids: s.ids[..=i].to_vec(),
                                    split: false,
                                },
                                Side {
                                    ids: s.ids[i..].to_vec(),
                                    split: false,
                                },
                                s.ids[i],
                            ))
                        }
                    };
                    let (first, last, x) = bisect(&sides[k])?;
                    let (other, back, y) = bisect(&sides[k + 2])?;
                    let cut = evaluate(x, y, depth == 0, &mut positions)?;
                    let mut reverse = cut.clone();
                    reverse.ids.reverse();
                    let mut left = sides.clone();
                    let mut right = sides;
                    left[k] = first;
                    left[k + 2] = back;
                    left[k + 1] = cut;
                    right[k] = last;
                    right[k + 2] = other;
                    right[(k + 3) % 4] = reverse;
                    pending.push((right, depth + 1));
                    pending.push((left, depth + 1));
                    continue;
                }
            }
            let q = sides.each_ref().map(|s| s.ids[0]);
            let sides = sides.map(|s| s.ids);
            let nx = sides[0].len().max(sides[2].len()) - 1;
            let ny = sides[1].len().max(sides[3].len()) - 1;
            if nx * ny > 1 << 20 || triangles.len() + 2 * nx * ny > 1 << 20 {
                return Err("excessive adaptive subdivision".into());
            }
            if nx == 1 || ny == 1 {
                let (left, right) = if ny == 1 { (2, 0) } else { (3, 1) };
                let mut near = sides[left].clone();
                near.reverse();
                let far = &sides[right];
                let (mut i, mut j) = (0, 0);
                while i + 1 < near.len() || j + 1 < far.len() {
                    let (x, y) = (near[i], far[j]);
                    let length = |a: usize, b: usize| {
                        (positions[a] - positions[b]).as_vec3().length_squared()
                    };
                    let z = if j + 1 == far.len()
                        || (i + 1 < near.len() && length(x, far[j + 1]) >= length(y, near[i + 1]))
                    {
                        i += 1;
                        near[i]
                    } else {
                        j += 1;
                        far[j]
                    };
                    triangles.push([x, y, z]);
                }
                continue;
            }
            let start = positions.len();
            let [a, b, c, d] = q.map(|i| positions[i]);
            let grid = |i: usize, j: usize| start + (j - 1) * (nx - 1) + i - 1;
            for j in 1..ny {
                let v = j as f64 / ny as f64;
                for i in 1..nx {
                    positions.push(a.lerp(d, v).lerp(b.lerp(c, v), i as f64 / nx as f64));
                    if i + 1 < nx && j + 1 < ny {
                        let (x, y, z, w) = (
                            grid(i, j),
                            grid(i + 1, j),
                            grid(i + 1, j + 1),
                            grid(i, j + 1),
                        );
                        triangles.extend([[x, y, z], [x, z, w]]);
                    }
                }
            }
            for (k, edge) in sides.iter().enumerate() {
                let inner = |i| match k {
                    0 => grid(i + 1, 1),
                    1 => grid(nx - 1, i + 1),
                    2 => grid(nx - 1 - i, ny - 1),
                    _ => grid(1, ny - 1 - i),
                };
                let last = if k % 2 == 0 { nx - 2 } else { ny - 2 };
                let (mut i, mut j) = (0, 0);
                while i < last || j + 1 < edge.len() {
                    let (x, y) = (inner(i), edge[j]);
                    let shorter = |a: usize, b: usize| {
                        (positions[a] - positions[b]).as_vec3().length_squared()
                    };
                    let z = if j + 1 == edge.len()
                        || (i < last && shorter(x, edge[j + 1]) >= shorter(y, inner(i + 1)))
                    {
                        i += 1;
                        inner(i)
                    } else {
                        j += 1;
                        edge[j]
                    };
                    triangles.push([x, y, z]);
                }
            }
        }
    }
    mesh.normals = vec![DVec3::ZERO; positions.len()];
    for indices in triangles {
        let [a, b, c] = indices.map(|i| positions[i]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        for i in indices {
            mesh.normals[i] += n
        }
        mesh.faces.push(Face {
            indices,
            material,
            smooth,
            named: vec![],
            uv: None,
        });
    }
    mesh.positions = positions;
    Ok(())
}
