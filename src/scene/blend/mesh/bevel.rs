//! Round angle-selected edges on closed meshes. At a two-edge junction
//! both incident strips use the same profile. A three-way orthogonal
//! junction gets a spherical corner patch.
use super::*;
use std::collections::BTreeMap;
type Edge = (usize, usize);
fn edge(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}
struct Side {
    face: usize,
    a: usize,
    b: usize,
}
struct Surface {
    vertices: Vec<DVec3>,
    polygons: Vec<(Vec<usize>, bool)>,
    smooth: bool,
}
impl Surface {
    fn add(&mut self, p: DVec3) -> usize {
        let id = self.vertices.len();
        self.vertices.push(p);
        id
    }
    fn polygon(&mut self, mut ids: Vec<usize>, out: DVec3) {
        let [a, b, c] = [ids[0], ids[1], ids[2]].map(|i| self.vertices[i]);
        if (b - a).cross(c - a).dot(out) < 0. {
            ids[1..].reverse()
        }
        self.polygons.push((ids, self.smooth));
    }
    fn finish(self, mesh: &mut Mesh, material: Binding, weighted: bool) {
        mesh.positions = self.vertices;
        mesh.normals = vec![DVec3::ZERO; mesh.positions.len()];
        for (ids, smooth) in self.polygons {
            let a = mesh.positions[ids[0]];
            let mut area = DVec3::ZERO;
            for pair in ids[1..].windows(2) {
                let b = mesh.positions[pair[0]];
                let c = mesh.positions[pair[1]];
                area += (b - a).cross(c - a);
                mesh.faces.push(Face {
                    indices: [ids[0], pair[0], pair[1]],
                    material,
                    smooth,
                    named: vec![],
                    uv: None,
                });
            }
            if smooth {
                let n = if weighted {
                    area
                } else {
                    area.normalize_or_zero()
                };
                for i in ids {
                    mesh.normals[i] += n
                }
            }
        }
    }
}
pub(super) fn apply(
    mesh: &mut Mesh,
    md: Value<'_>,
    faces: Vec<Vec<usize>>,
    material: Binding,
    shading: &[bool],
) -> bool {
    let p = &mesh.positions;
    let width = md.float("value");
    let steps = md.int("res") as usize;
    let weighted = md
        .link("modifier.next")
        .is_some_and(|v| v.kind == "WeightedNormalModifierData" && v.int("modifier.mode") & 2 != 0);
    if !(1..=3).contains(&steps)
        || !width.is_finite()
        || width <= 0.
        || md.int("lim_flags") != 8
        || md.int("affect_type") != 1
        || md.int("val_flags") != 0
        || md.float("profile") != 0.5
        || md.int("profile_type") != 0
        || md.int("mat") != -1
    {
        return false;
    }
    let mut edges: BTreeMap<Edge, Vec<Side>> = BTreeMap::new();
    let mut normals = Vec::with_capacity(faces.len());
    for (f, poly) in faces.iter().enumerate() {
        let mut area = DVec3::ZERO;
        for j in 0..poly.len() {
            let (a, b) = (poly[j], poly[(j + 1) % poly.len()]);
            if a == b {
                return false;
            }
            edges
                .entry(edge(a, b))
                .or_default()
                .push(Side { face: f, a, b });
            area += (p[a] - p[poly[0]]).cross(p[b] - p[poly[0]]);
        }
        let n = area.normalize_or_zero();
        if n == DVec3::ZERO {
            return false;
        }
        // Inset polygons here must be convex.
        for j in 0..poly.len() {
            let v = p[poly[j]];
            let u = p[poly[(j + 1) % poly.len()]];
            let w = p[poly[(j + 2) % poly.len()]];
            if (u - v).cross(w - u).dot(n) < -1e-10 {
                return false;
            }
        }
        normals.push(n);
    }
    let mut degree = vec![0; p.len()];
    let mut selected = std::collections::HashSet::new();
    for (&key, sides) in &edges {
        let [a, b] = sides.as_slice() else {
            return false;
        };
        if a.a != b.b {
            return false;
        }
        if normals[a.face].dot(normals[b.face]) < md.float("bevel_angle").cos() {
            selected.insert(key);
            degree[a.a] += 1;
            degree[a.b] += 1;
        }
    }
    if degree.iter().any(|d| !matches!(d, 0 | 2 | 3)) {
        return false;
    }
    let mut out = Surface {
        vertices: vec![],
        polygons: vec![],
        smooth: shading.iter().all(|&f| f),
    };
    let mut corners = vec![Vec::<usize>::new(); p.len()];
    let mut map = HashMap::new();
    let mut clamp = 1f64;
    for (f, poly) in faces.iter().enumerate() {
        let mut ids = vec![];
        for (j, &i) in poly.iter().enumerate() {
            let before = poly[(j + poly.len() - 1) % poly.len()];
            let after = poly[(j + 1) % poly.len()];
            let u = (p[before] - p[i]).normalize();
            let v = (p[after] - p[i]).normalize();
            let sin = u.cross(v).length();
            if sin < 1e-8 {
                return false;
            }
            let d = if selected.contains(&edge(before, i)) {
                v
            } else {
                DVec3::ZERO
            } + if selected.contains(&edge(i, after)) {
                u
            } else {
                DVec3::ZERO
            };
            let point = p[i] + d * (width / sin);
            let id = if let Some(&id) = corners[i]
                .iter()
                .find(|&&id| out.vertices[id].distance(point) < width * 1e-5)
            {
                id
            } else {
                let id = out.add(point);
                corners[i].push(id);
                id
            };
            map.insert((f, i), id);
            ids.push(id);
        }
        for j in 0..poly.len() {
            let k = (j + 1) % poly.len();
            let e = p[poly[k]] - p[poly[j]];
            let remaining = out.vertices[ids[k]] - out.vertices[ids[j]];
            let relative = remaining.dot(e) / e.length_squared();
            if relative < 0. {
                clamp = clamp.min(1. / (1. - relative))
            }
        }
        out.polygons.push((ids, shading[f]));
    }
    if clamp < 1. {
        for (i, ids) in corners.iter().enumerate() {
            for &id in ids {
                out.vertices[id] = p[i].lerp(out.vertices[id], clamp)
            }
        }
    }
    let mut samples = HashMap::new();
    for (i, ids) in corners.iter().enumerate() {
        if degree[i] == 0 {
            continue;
        }
        if ids.len() != degree[i] {
            return false;
        }
        let center =
            ids.iter().map(|&j| out.vertices[j]).sum::<DVec3>() - (ids.len() - 1) as f64 * p[i];
        let center = if ids.len() == 3 {
            (center + p[i]) * 0.5
        } else {
            center
        };
        let axes: Vec<_> = ids.iter().map(|&j| out.vertices[j] - center).collect();
        if ids.len() == 3
            && (0..3).any(|j| axes[j].normalize().dot(axes[(j + 1) % 3].normalize()).abs() > 1e-4)
        {
            return false;
        }
        for j in 0..ids.len() {
            let k = (j + 1) % ids.len();
            if j == 1 && ids.len() == 2 {
                break;
            }
            for t in 1..steps {
                let angle = std::f64::consts::FRAC_PI_2 * t as f64 / steps as f64;
                // The three-way corner uses the power-of-two profile
                // resampled at equal arc fractions, then projected to the sphere.
                let (s, c) = if steps == 3 && ids.len() == 3 {
                    let (s, c) = std::f64::consts::FRAC_PI_8.sin_cos();
                    let mid = std::f64::consts::FRAC_1_SQRT_2;
                    let v = glam::DVec2::new(2. * s + mid, 2. * c + mid).normalize();
                    if t == 1 { (v.x, v.y) } else { (v.y, v.x) }
                } else {
                    angle.sin_cos()
                };
                let q = out.add(center + c * axes[j] + s * axes[k]);
                samples.insert((ids[j], ids[k], t), q);
                samples.insert((ids[k], ids[j], steps - t), q);
            }
        }
        if ids.len() != 3 {
            continue;
        }
        let normal = p[i] - center;
        if steps == 1 {
            out.polygon(ids.clone(), normal);
            continue;
        }
        let inner: Vec<_> = if steps == 2 {
            vec![out.add(center + normal / 3f64.sqrt()); 3]
        } else {
            // Symmetric unit-sphere patch for the three-segment, circular
            // profile at a right angle. Calibrated on a Blender 5.3 unit cube.
            // The other two components follow from the unit length constraint.
            let pole = 0.7366326_f64;
            let side = ((1. - pole * pole) / 2.).sqrt();
            axes.iter()
                .map(|&axis| out.add(center + pole * axis + side * (normal - axis)))
                .collect()
        };
        for j in 0..3 {
            let (a, b, c) = (ids[j], ids[(j + 1) % 3], ids[(j + 2) % 3]);
            out.polygon(
                vec![a, samples[&(a, b, 1)], inner[j], samples[&(a, c, 1)]],
                normal,
            );
            if steps == 3 {
                out.polygon(
                    vec![
                        samples[&(a, b, 1)],
                        samples[&(b, a, 1)],
                        inner[(j + 1) % 3],
                        inner[j],
                    ],
                    normal,
                )
            }
        }
        if steps == 3 {
            out.polygon(inner, normal)
        }
    }
    for (key, sides) in edges {
        if !selected.contains(&key) {
            continue;
        }
        let (left, right) = (&sides[0], &sides[1]);
        let ends = |i, t| -> Option<usize> {
            let a = map[&(left.face, i)];
            let b = map[&(right.face, i)];
            if t == 0 {
                Some(a)
            } else if t == steps {
                Some(b)
            } else {
                samples.get(&(a, b, t)).copied()
            }
        };
        let (a, b) = key;
        for t in 0..steps {
            let (Some(x), Some(y), Some(z), Some(w)) =
                (ends(a, t), ends(b, t), ends(b, t + 1), ends(a, t + 1))
            else {
                return false;
            };
            out.smooth = shading[if 2 * t < steps { left.face } else { right.face }];
            out.polygon(vec![x, y, z, w], normals[left.face] + normals[right.face]);
        }
    }
    out.finish(mesh, material, weighted);
    true
}
