//! Curve paths, particle points and the corresponding material inputs.
use super::graph::Attribute as Input;
use super::{
    DMat4, DVec3, Parser, Result, V, Value, Warnings, material, scalar, socket, surface,
    textures::{Assets, input},
};
use crate::Triangle;

fn attribute<'a>(geometry: Value<'a>, name: &str) -> Option<&'a [u8]> {
    let attr = geometry
        .link("attribute_storage.dna_attributes")?
        .items()
        .find(|a| a.link("name").is_some_and(|v| v.string() == name))?;
    attr.link("data")?.link("data").map(|v| v.bytes)
}
fn numbers<'a>(data: &'a [u8], count: usize) -> Result<impl Iterator<Item = f32> + 'a> {
    let bytes = data
        .get(..count.checked_mul(4).ok_or("attribute too large")?)
        .ok_or("short curve or point array")?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes))
}
fn positions(data: Value<'_>, count: usize) -> Result<Vec<DVec3>> {
    if count > 10_000_000 {
        return Err("invalid point count".into());
    }
    let xyz = attribute(data, "position").ok_or("missing point positions")?;
    let mut values = numbers(xyz, 3 * count)?;
    (0..count)
        .map(|_| {
            let v = DVec3::from_array(std::array::from_fn(|_| values.next().unwrap() as f64));
            if !v.is_finite() {
                return Err("invalid point coordinate".into());
            }
            Ok(v)
        })
        .collect()
}
fn scale(m: DMat4) -> f64 {
    ((m.x_axis.truncate().length_squared()
        + m.y_axis.truncate().length_squared()
        + m.z_axis.truncate().length_squared())
        / 3.)
        .sqrt()
}
fn vector(v: DVec3) -> V {
    V(v.x, v.y, v.z)
}
fn center(m: DMat4, v: DVec3) -> Result<V> {
    let p = m.transform_point3(v);
    if !p.is_finite() || p.abs().max_element() > 1e12 {
        return Err("invalid strand or point position".into());
    }
    Ok(vector(p))
}
fn radius(r: f64) -> Result<f32> {
    if !(0.0..=1e9).contains(&r) {
        return Err("invalid strand or point radius".into());
    }
    Ok(r as f32)
}
fn index_random(index: u32) -> f32 {
    let seed = 0xdeadbeefu32 + 21;
    let mut words = [seed.wrapping_add(index), seed, seed];
    for (i, shift) in [14, 11, 25, 16, 4, 14, 24].into_iter().enumerate() {
        let j = (i + 2) % 3;
        let x = words[(j + 2) % 3];
        words[j] = (words[j] ^ x).wrapping_sub(x.rotate_left(shift));
    }
    words[2] as f32 / 4294967296.
}
fn point_material(p: &mut Parser, node: Value<'_>) -> Result<Option<usize>> {
    let Some(black) = input(node, "Color").filter(|n| n.text("idname") == "ShaderNodeBlackbody")
    else {
        return Ok(None);
    };
    let (Some(temp), Some(power)) = (input(black, "Temperature"), input(node, "Strength")) else {
        return Ok(None);
    };
    for (map, output) in [(temp, "Random"), (power, "Radius")] {
        if map.text("idname") != "ShaderNodeMapRange"
            || !map
                .list("inputs.first")
                .next()
                .and_then(|v| v.link("link"))
                .is_some_and(|l| {
                    l.link("fromnode")
                        .is_some_and(|n| n.text("idname") == "ShaderNodePointInfo")
                        && l.link("fromsock").is_some_and(|s| s.text("name") == output)
                })
        {
            return Ok(None);
        }
    }
    let mat = p.scene.materials.len();
    p.record(&format!("mat m{mat} 0 0 0 emission 1 1 1"), 1)?;
    let mut emit = |line: &str| p.record(&format!("node m{mat} {line}"), 1);
    emit("a attribute 0")?;
    emit("random x a")?;
    emit("radius attribute_alpha 1")?;
    emit("zero value 0")?;
    emit("one value 1")?;
    for (n, map) in [("random", temp), ("radius", power)] {
        for (i, name) in ["From Min", "From Max", "To Min", "To Max"]
            .iter()
            .enumerate()
        {
            emit(&format!("{n}{i} value {}", scalar(map, name, 0.)))?;
        }
        for op in [
            "d sub @ @0",
            "span sub @1 @0",
            "t div @d @span",
            "delta sub @3 @2",
        ] {
            emit(&format!("{n}{}", op.replace('@', n)))?;
        }
        if map.int("custom1") != 0 {
            emit(&format!("{n}u clamp {n}t zero one"))?;
        }
        let u = if map.int("custom1") != 0 { "u" } else { "t" };
        emit(&format!("{n}mul mul {n}{u} {n}delta"))?;
        emit(&format!("{n}out add {n}2 {n}mul"))?;
    }
    emit("rgb blackbody 0 randomout")?;
    emit("light mul rgb radiusout")?;
    emit("root closure_radiance light")?;
    p.record(&format!("bind m{mat} surface root"), 1)?;
    Ok(Some(mat))
}

pub(super) fn points<'a>(
    p: &mut Parser,
    ob: Value<'a>,
    data: Value<'a>,
    m: DMat4,
    assets: &mut Assets<'a>,
    warnings: &mut Warnings,
) -> Result<bool> {
    let Some(group) = ob
        .link("modifiers.first")
        .and_then(|v| v.link("node_group"))
    else {
        return Ok(false);
    };
    let Some(set) = group
        .list("nodes.first")
        .find(|v| v.text("idname") == "NodeGroupOutput")
        .and_then(|v| input(v, "Geometry"))
        .filter(|v| v.text("idname") == "GeometryNodeSetMaterial")
    else {
        return Ok(false);
    };
    let Some(points) =
        input(set, "Geometry").filter(|v| v.text("idname") == "GeometryNodeMeshToPoints")
    else {
        return Ok(false);
    };
    if !input(points, "Mesh").is_some_and(|v| v.text("idname") == "NodeGroupInput")
        || input(points, "Position").is_some()
        || input(points, "Selection").is_some()
    {
        return Ok(false);
    }
    let Some(id) = socket(set, "Material").and_then(|v| v.link("value")) else {
        return Ok(false);
    };
    let count = data.int("totvert") as usize;
    let xyz = positions(data, count)?;
    let radii = if let Some(attr) = input(points, "Radius") {
        if attr.text("idname") != "GeometryNodeInputNamedAttribute" {
            return Ok(false);
        }
        let key = socket(attr, "Name")
            .ok_or("missing radius name")?
            .text("value");
        let data = attribute(data, key).ok_or("missing radius attribute")?;
        numbers(data, count)?.collect::<Vec<_>>()
    } else {
        vec![scalar(points, "Radius", 0.05) as f32; count]
    };
    let mat = if let Some(&i) = assets.points.get(&id.address) {
        i
    } else {
        let linked = if let Some(node) = surface(id, "ShaderNodeOutputMaterial") {
            point_material(p, node)?
        } else {
            None
        };
        let i = match linked {
            Some(i) => i,
            None => material(p, id, assets, warnings)?.index,
        };
        assets.points.insert(id.address, i);
        i
    };
    for (i, (pos, r)) in xyz.into_iter().zip(radii).enumerate() {
        let a = center(m, pos)?;
        let r = radius(r as f64 * scale(m))?;
        if r == 0. {
            continue;
        }
        let u = index_random(i as u32);
        p.scene.triangles.push(Triangle {
            a,
            b: a,
            c: a,
            material: mat,
            object: p.object,
            radii: [r; 2],
            curve_flags: 4,
            graph_attrs: vec![
                [[u, u, u, 1.]; 3],
                [[a.0 as f32, a.1 as f32, a.2 as f32, r]; 3],
            ],
            ..Default::default()
        });
    }
    Ok(true)
}

#[derive(Default)]
struct StrandAttributes<'a> {
    major: &'a [DVec3],
    intercepts: Option<&'a [f32]>,
}

fn strand(
    p: &mut Parser,
    points: &[(V, f32)],
    material: usize,
    round: bool,
    inverse: DMat4,
    layout: &[Input],
    StrandAttributes { major, intercepts }: StrandAttributes<'_>,
) -> Result<()> {
    if points.len() < 2 {
        return Ok(());
    }
    if p.scene.triangles.len() + points.len() > 25_000_000 {
        return Err("too many curve segments".into());
    }
    let tangent =
        |i: usize| (points[(i + 1).min(points.len() - 1)].0 - points[i.saturating_sub(1)].0).unit();
    let mut distance = vec![0.];
    for pair in points.windows(2) {
        distance.push(distance.last().unwrap() + (pair[1].0 - pair[0].0).length());
    }
    let length = *distance.last().unwrap();
    if length == 0. {
        return Ok(());
    }
    for i in 1..points.len() {
        let (a, ra) = points[i - 1];
        let (b, rb) = points[i];
        if a == b || ra.max(rb) <= 0. {
            continue;
        }
        let mut t = Triangle::from_vertices(a, b, a, material, p.object, p.gpu);
        t.radii = [ra, rb];
        t.curve_flags = if round {
            2 + u8::from(
                i + 1 < points.len()
                    && (b - a).unit().dot((points[i + 1].0 - b).unit()) < 1. - 1e-9,
            )
        } else {
            0
        };
        t.curve_tangents = Some(Box::new([tangent(i - 1), tangent(i)]));
        let intercept = |k: usize| intercepts.map_or((distance[k] / length) as f32, |a| a[k]);
        let (u, v) = (intercept(i - 1), intercept(i));
        t.graph_uv = Some([0., u, 0., v, 0., u]);
        for key in layout {
            let entry = |k: usize| {
                let value = match key {
                    Input::Local => {
                        inverse.transform_point3(DVec3::from_array(points[k].0.array()))
                    }
                    Input::Intercept => DVec3::splat(intercept(k) as f64),
                    Input::StrandAxis => DVec3::from_array(tangent(k).array()),
                    Input::Major => major.get(k).copied().unwrap_or(DVec3::X),
                    _ => DVec3::ZERO,
                };
                value.as_vec3().extend(1.).to_array()
            };
            t.graph_attrs.push([entry(i - 1), entry(i), entry(i - 1)]);
        }
        p.scene.triangles.push(t);
    }
    Ok(())
}

pub(super) fn curves<'a>(
    p: &mut Parser,
    data: Value<'a>,
    m: DMat4,
    assets: &mut Assets<'a>,
    warnings: &mut Warnings,
    shape: i32,
    steps: usize,
) -> Result<()> {
    let id = data.links("mat").next();
    let hair = id
        .and_then(|id| surface(id, "ShaderNodeOutputMaterial"))
        .filter(|n| n.text("idname") == "ShaderNodeBsdfHairPrincipled");
    let mat = if let (Some(n), Some(id)) = (hair, id) {
        super::graph::compile(p, id, n, assets, warnings)?.index
    } else if let Some(id) = id {
        if let Some(bind) = assets.materials.get(&id.address) {
            bind.index
        } else {
            let bind = material(p, id, assets, warnings)?;
            assets.materials.insert(id.address, bind);
            bind.index
        }
    } else {
        0
    };
    let layout = assets
        .layouts
        .get(&mat)
        .map_or(&[][..], |v| v.attrs.as_slice());
    if layout.iter().any(|k| {
        !matches!(
            k,
            Input::Intercept | Input::StrandAxis | Input::Major | Input::Local
        )
    }) {
        warnings.insert("unsupported strand attributes use zero");
    }
    let factor = scale(m);
    if data.kind == "Curves" {
        let geo = data.field("geometry").ok_or("missing curves geometry")?;
        let count = geo.int("point_size") as usize;
        if count == 0 {
            return Ok(());
        }
        let positions = positions(geo, count)?;
        let widths = match attribute(geo, "radius") {
            Some(bytes) => numbers(bytes, count)?.collect(),
            None => vec![0.005; count],
        };
        let offsets = geo
            .link("curve_offsets")
            .ok_or("missing curve offsets")?
            .bytes;
        let num = geo.int("curve_size") as usize;
        if num > count || offsets.len() < (num + 1) * 4 {
            return Err("invalid curve count".into());
        }
        let offset =
            |i: usize| u32::from_le_bytes(offsets[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        for index in 0..num {
            let (start, end) = (offset(index), offset(index + 1));
            if start > end || end > count {
                return Err("invalid curve extent".into());
            }
            if end - start < 2 {
                continue;
            }
            let mut lengths = vec![0.];
            for pair in positions[start..end].windows(2) {
                lengths.push(lengths.last().unwrap() + pair[0].distance(pair[1]));
            }
            let total = *lengths.last().unwrap();
            if total == 0. {
                continue;
            }
            let mut steps = match shape {
                0 => steps,
                1 => 8,
                _ => 1,
            };
            while steps > 1
                && ((count - num) * steps > 1 << 20 || (end - start - 1) * steps >= 65536)
            {
                steps /= 2;
            }
            let keys = &positions[start..end];
            let mut axes = vec![];
            if layout.contains(&Input::Major) {
                // Parallel transport a normal along the control polygon.
                let mut prev = DVec3::ZERO;
                let mut axis = DVec3::ZERO;
                for i in 0..keys.len() {
                    let incoming = (keys[i] - keys[i.saturating_sub(1)]).normalize_or_zero();
                    let outgoing =
                        (keys[(i + 1).min(keys.len() - 1)] - keys[i]).normalize_or_zero();
                    let t = (incoming + outgoing).normalize_or_zero();
                    if t != DVec3::ZERO {
                        axis = if prev == DVec3::ZERO {
                            let side = t.cross(DVec3::Z);
                            if side.length_squared() < 1e-12 {
                                DVec3::X
                            } else {
                                side.normalize()
                            }
                        } else {
                            glam::DQuat::from_rotation_arc(prev, t) * axis
                        };
                        prev = t;
                    }
                    axes.push(axis);
                }
            }
            let mut major = Vec::new();
            let key = |i: usize| positions[i].extend(widths[i] as f64);
            let mut points = Vec::with_capacity((end - start - 1) * steps + 1);
            let mut intercepts = Vec::with_capacity(points.capacity());
            for i in start..end - 1 {
                let [a, b, c, d] = [
                    i.saturating_sub(1).max(start),
                    i,
                    i + 1,
                    (i + 2).min(end - 1),
                ]
                .map(key);
                for j in 0..steps {
                    let t = j as f64 / steps as f64;
                    let v = b + 0.5
                        * t
                        * ((c - a)
                            + t * (2. * a - 5. * b + 4. * c - d + t * (3. * b - a - 3. * c + d)));
                    points.push((center(m, v.truncate())?, radius(v.w.max(0.) * factor)?));
                    let k = i - start;
                    if !axes.is_empty() {
                        major.push(axes[k].lerp(axes[k + 1], t))
                    }
                    intercepts
                        .push(((lengths[k] + t * (lengths[k + 1] - lengths[k])) / total) as f32);
                }
            }
            points.push((
                center(m, positions[end - 1])?,
                radius(widths[end - 1] as f64 * factor)?,
            ));
            intercepts.push(1.);
            if let Some(&last) = axes.last() {
                major.push(last)
            }
            strand(
                p,
                &points,
                mat,
                shape != 0,
                m.inverse(),
                layout,
                StrandAttributes {
                    major: &major,
                    intercepts: Some(&intercepts),
                },
            )?;
        }
        return Ok(());
    }
    let depth = data.float("ext2") * factor;
    if depth <= 0. {
        warnings.insert("unbeveled or custom-profile curves need Blender evaluation");
        return Ok(());
    }
    for spline in data.list("nurb.first") {
        let cyclic = spline.int("flagu") & 1 != 0;
        let mut points = vec![];
        match spline.int("type") {
            1 => {
                let Some(block) = spline.link("bezt") else {
                    continue;
                };
                let resolution = match data.int("resolu_ren") {
                    0 => spline.int("resolu"),
                    n => n,
                }
                .clamp(1, 1024) as usize;
                let mut keys = vec![];
                for pt in block.items() {
                    let a = pt.floats::<9>("vec")?;
                    keys.push((
                        [0, 3, 6].map(|i| DVec3::from_slice(&a[i..i + 3])),
                        pt.float("radius"),
                        pt.int("h1"),
                        pt.int("h2"),
                    ));
                }
                if keys.len() < 2 {
                    continue;
                }
                if keys.len() * resolution > 2_000_000 {
                    return Err("oversized Bezier curve".into());
                }
                for i in 0..keys.len() - usize::from(!cyclic) {
                    let (a, ra, _, h) = keys[i];
                    let (b, rb, k, _) = keys[(i + 1) % keys.len()];
                    let steps = if h == 2 && k == 2 { 1 } else { resolution };
                    for j in 0..steps {
                        let t = j as f64 / steps as f64;
                        let u = 1. - t;
                        let position = a[1] * (u * u * u)
                            + a[2] * (3. * u * u * t)
                            + b[0] * (3. * u * t * t)
                            + b[1] * (t * t * t);
                        points.push((center(m, position)?, radius(depth * (ra * u + rb * t))?));
                    }
                }
                let end = if cyclic { 0 } else { keys.len() - 1 };
                points.push((center(m, keys[end].0[1])?, radius(depth * keys[end].1)?));
            }
            0 => {
                if let Some(block) = spline.link("bp") {
                    for pt in block.items() {
                        points.push((
                            center(m, DVec3::from_array(pt.floats("vec")?))?,
                            radius(depth * pt.float("radius"))?,
                        ));
                    }
                    if cyclic && !points.is_empty() {
                        points.push(points[0])
                    }
                }
            }
            _ => {
                warnings.insert("NURBS curves need Blender evaluation");
                continue;
            }
        }
        strand(
            p,
            &points,
            mat,
            true,
            m.inverse(),
            layout,
            StrandAttributes::default(),
        )?;
    }
    Ok(())
}
