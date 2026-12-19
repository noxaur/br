//! Object-space geometry interchange. All backends lower the same evaluated
//! instances to triangles before building acceleration and emitter tables.
use super::{Fields, Parser, Result, Scene, Special, Triangle, V, integer};
use std::{collections::HashMap, f64::consts::TAU, sync::Arc};

#[derive(Clone, Copy)]
pub(super) struct Transform([[f64; 4]; 3]);
impl Transform {
    fn axes(self) -> [V; 3] {
        [0, 1, 2].map(|i| V(self.0[0][i], self.0[1][i], self.0[2][i]))
    }
    pub(super) fn point(self, p: V) -> V {
        let [x, y, z] = self.0.map(|[x, y, z, t]| V(x, y, z).dot(p) + t);
        V(x, y, z)
    }
    fn det(self) -> f64 {
        let [a, b, c] = self.axes();
        a.dot(b.cross(c))
    }
    pub(super) fn inverse(self) -> [[f64; 4]; 3] {
        let [a, b, c] = self.axes();
        let t = self.point(V::ZERO);
        let inv = self.det().recip();
        [b.cross(c), c.cross(a), a.cross(b)].map(|r| {
            let v = r * inv;
            [v.0, v.1, v.2, -v.dot(t)]
        })
    }
    fn validate(self) -> Result<Self> {
        if self.0.iter().flatten().any(|x| x.abs() > 1e12)
            || self.det() == 0.
            || self
                .inverse()
                .iter()
                .flatten()
                .any(|x| !x.is_finite() || x.abs() > 1e20)
        {
            return Err("invalid geometry transform".into());
        }
        Ok(self)
    }
    // Separate an orthonormal frame from signed scale and shear. Interpolating
    // matrix entries directly would collapse a half-turn at mid-shutter.
    fn frame(self) -> [V; 3] {
        let [a, b, _] = self.axes();
        let x = a.unit();
        let z = x.cross(b).unit();
        [x, z.cross(x), z]
    }
    fn interpolate(self, other: Self, t: f64) -> Result<Self> {
        if t == 0. {
            return Ok(self);
        }
        if t == 1. {
            return Ok(other);
        }
        let (a, b) = (self.frame(), other.frame());
        let basis = interpolate_frame(a, b, t);
        let (u, v) = (self.axes(), other.axes());
        let columns = [0, 1, 2].map(|i| {
            (0..3).fold(V::ZERO, |column, j| {
                column + basis[j] * (a[j].dot(u[i]) * (1. - t) + b[j].dot(v[i]) * t)
            })
        });
        let origin = self.point(V::ZERO) * (1. - t) + other.point(V::ZERO) * t;
        let [x, y, z] = columns.map(V::array);
        Self([0, 1, 2].map(|i| [x[i], y[i], z[i], origin.array()[i]])).validate()
    }
}
/// Interpolate two orthonormal frames of equal handedness along the shortest rotation.
pub(crate) fn interpolate_frame(a: [V; 3], b: [V; 3], t: f64) -> [V; 3] {
    // The antisymmetric part of the relative rotation gives axis*sin(angle).
    let spin = (a[0].cross(b[0]) + a[1].cross(b[1]) + a[2].cross(b[2])) * 0.5;
    let cos = (a[0].dot(b[0]) + a[1].dot(b[1]) + a[2].dot(b[2]) - 1.) * 0.5;
    let axis = if spin.length() < 1e-10 && cos < 0. {
        // At exactly pi, R+I projects onto the rotation axis.
        (0..3)
            .map(|i| a[i] + b[i])
            .max_by(|u, v| u.length().total_cmp(&v.length()))
            .unwrap()
            .unit()
    } else {
        spin.unit()
    };
    let (sn, cs) = (t * spin.length().atan2(cos)).sin_cos();
    a.map(|v| v * cs + axis.cross(v) * sn + axis * (axis.dot(v) * (1. - cs)))
}

pub(super) fn read_transform(f: &mut Fields) -> Result<Transform> {
    let transform = Transform(std::array::from_fn(|_| f.numbers()));
    if f.bad {
        return Err("invalid geometry transform".into());
    }
    transform.validate()
}

#[derive(Default, Clone)]
pub struct Geometry {
    assets: HashMap<String, Arc<[Triangle]>>,
    instances: Vec<Instance>,
}
#[derive(Clone)]
struct Instance {
    asset: Arc<[Triangle]>,
    start: usize,
    open: Transform,
    close: Option<Transform>,
    gpu: bool,
}

fn position(p: V, gpu: bool) -> V {
    if gpu { p.map(|x| x as f32 as f64) } else { p }
}
fn vertices(t: &mut Triangle, [a, b, c]: [V; 3], gpu: bool) -> Result<()> {
    if [a, b, c].iter().any(|v| v.map(f64::abs).largest() > 1e15) {
        return Err("geometry coordinates out of range".into());
    }
    [t.a, t.b, t.c] = [a, b, c].map(|p| position(p, gpu));
    t.e1 = position(t.b - t.a, gpu);
    t.e2 = position(t.c - t.a, gpu);
    t.normal = t.e1.cross(t.e2).unit();
    Ok(())
}

impl Triangle {
    pub fn is_ribbon(&self) -> bool {
        self.ribbon != [0.; 2]
    }
    pub fn geometric(&self, direction: V) -> V {
        if self.is_ribbon() {
            -direction
        } else {
            self.normal
        }
    }
    pub fn ribbon_side(&self, direction: V) -> V {
        direction.cross(self.e1).unit()
    }
    pub fn ribbon_normal(&self, direction: V, across: f64) -> V {
        let side = self.ribbon_side(direction);
        side * across + side.cross(self.e1).unit() * (1. - across * across).max(0.).sqrt()
    }
    pub fn ribbon_radius(&self, u: f64) -> f64 {
        let [r0, r1] = self.ribbon.map(f64::from);
        r0 * (1. - u) + r1 * u
    }
}

impl Instance {
    fn apply(&self, triangles: &mut [Triangle], normals: &mut [[V; 3]], time: f64) -> Result<()> {
        let m = self
            .open
            .interpolate(self.close.unwrap_or(self.open), time)?;
        let [x, y, z] = m.inverse().map(|[x, y, z, _]| V(x, y, z));
        let normal = |n: V| (x * n.0 + y * n.1 + z * n.2).unit();
        for (src, dst) in self.asset.iter().zip(&mut triangles[self.start..]) {
            let mut points = [src.a, src.b, src.c].map(|p| m.point(p));
            if src.is_ribbon() {
                let [a, b, c] = m.axes();
                let scale = ((a.dot(a) + b.dot(b) + c.dot(c)) / 3.).sqrt();
                dst.ribbon = src.ribbon.map(|r| (f64::from(r) * scale) as f32);
            } else if m.det() < 0. {
                points.swap(1, 2);
            }
            vertices(dst, points, self.gpu)?;
            if let (Some(i), Some(j)) = (src.smooth, dst.smooth) {
                let mut ns = normals[i].map(normal);
                if m.det() < 0. {
                    ns.swap(1, 2);
                }
                normals[j] = ns;
            }
        }
        Ok(())
    }
}
impl Scene {
    pub fn geometry_motion(&self) -> bool {
        self.geometry.instances.iter().any(|i| i.close.is_some())
    }
    /// Evaluate from the immutable asset, before building the BVH (which reorders faces).
    pub fn sample_geometry(&mut self, time: f64) -> Result<()> {
        if !(0.0..=1.0).contains(&time) {
            return Err("invalid geometry sample time".into());
        }
        for instance in self.geometry.instances.iter().filter(|i| i.close.is_some()) {
            instance.apply(&mut self.triangles, &mut self.normals, time)?;
        }
        Ok(())
    }
}

impl Parser {
    pub(super) fn geometry_record(&mut self, kind: &str, f: &mut Fields) -> Result<()> {
        let s = &mut self.scene;
        match kind {
            "asset" => {
                let name = f.word();
                if name.is_empty() || s.geometry.assets.contains_key(name) {
                    return Err("invalid or duplicate asset".into());
                }
                self.asset = Some((name.into(), s.triangles.len()));
            }
            "endasset" => {
                let (name, start) = self.asset.take().ok_or("unexpected endasset")?;
                let faces = s.triangles.split_off(start);
                if faces.is_empty() {
                    return Err("empty asset".into());
                }
                if faces
                    .iter()
                    .any(|t| t.normal_map.is_some() || t.bump.is_some())
                {
                    return Err("asset requires object-independent normal frames".into());
                }
                s.geometry.assets.insert(name, faces.into());
            }
            "instance" => {
                let name = f.word();
                let asset = s
                    .geometry
                    .assets
                    .get(name)
                    .ok_or_else(|| format!("unknown asset {name}"))?
                    .clone();
                let open = read_transform(f)?;
                let moving = f.flag("motion");
                let close = if moving { read_transform(f)? } else { open };
                if open.det().signum() != close.det().signum() {
                    return Err("motion changes handedness".into());
                }
                // A shared glass shell needs a distinct medium for each
                // placement. Bind it after copying the asset's corner data.
                let boundary = if f.flag("boundary") {
                    let target = *self
                        .materials
                        .get(f.word())
                        .ok_or("unknown instance boundary")?;
                    let source = asset[0].material;
                    let bound = |id| self.boundaries.iter().any(|&(m, _, _)| m == id);
                    if moving
                        || !bound(source)
                        || !bound(target)
                        || asset.iter().any(|face| face.material != source)
                        || s.special[source].is_some() != s.special[target].is_some()
                    {
                        return Err("incompatible instance boundary".into());
                    }
                    Some(target)
                } else {
                    None
                };
                // Per-instance attributes are constant across the whole asset.
                // Append to its corner slots so sharing never mutates the source.
                let mut attrs = Vec::new();
                while attrs.len() < 8 && f.flag("instance_attr") {
                    let mut value = [0.; 4];
                    for channel in &mut value {
                        *channel = f.bounded(1e30, "invalid instance attribute")?;
                    }
                    attrs.push([value; 3]);
                }
                let start = s.triangles.len();
                if start + asset.len() > 16_777_216 {
                    return Err("too many instanced triangles".into());
                }
                for face in asset.iter() {
                    let mut t = face.clone();
                    t.object = self.object;
                    if t.graph_attrs.len() + attrs.len() > 8 {
                        return Err("too many instance attributes".into());
                    }
                    t.graph_attrs.extend_from_slice(&attrs);
                    if let Some(material) = boundary {
                        t.material = material;
                    }
                    if t.smooth.is_some() {
                        t.smooth = Some(s.normals.len());
                        s.normals.push([V::ZERO; 3]);
                    }
                    // Keep authored facing and corner interpolation under reflection.
                    if open.det() < 0. && !t.is_ribbon() {
                        for attr in &mut t.graph_attrs {
                            attr.swap(1, 2);
                        }
                        if let Some(uv) = &mut t.graph_uv {
                            uv.swap(2, 4);
                            uv.swap(3, 5);
                        }
                        // Mapping w lanes hold parameters, not vertex data.
                        let mut mirror = |i: usize| {
                            let mut m = s.mappings[i].clone();
                            m.uv.swap(2, 4);
                            m.uv.swap(3, 5);
                            if let Some(ref mut rows) = m.overlay {
                                let [_, b, c] = rows;
                                b[..3].swap_with_slice(&mut c[..3]);
                            }
                            s.mappings.push(m);
                            s.mappings.len() - 1
                        };
                        t.mapping = t.mapping.map(&mut mirror);
                        t.mr = t.mr.map(&mut mirror);
                        for (i, _) in t.coat_maps.iter_mut().flatten() {
                            *i = mirror(*i);
                        }
                        if let Some(i) = t.noise_ramp {
                            let mut ramp = s.noise_ramps[i];
                            let [_, _, _, _, b, c] = &mut ramp;
                            b[..3].swap_with_slice(&mut c[..3]);
                            t.noise_ramp = Some(s.noise_ramps.len());
                            s.noise_ramps.push(ramp);
                        }
                    }
                    s.triangles.push(t);
                }
                let instance = Instance {
                    asset,
                    start,
                    open,
                    close: moving.then_some(close),
                    gpu: self.gpu,
                };
                instance.apply(&mut s.triangles, &mut s.normals, 0.)?;
                s.geometry.instances.push(instance);
            }
            "strand" | "patch" => {
                let name = f.word();
                let material = *self
                    .materials
                    .get(name)
                    .ok_or_else(|| format!("unknown material {name}"))?;
                if matches!(
                    s.special[material].map(|m| m.kind),
                    Some(Special::ImageEmission { .. })
                ) {
                    return Err("image_emission requires a uv mapping".into());
                }
                let mut emit = |corners: [Corner; 3],
                                attrs: Vec<[super::Frame; 3]>,
                                ribbon: [f32; 2]|
                 -> Result<()> {
                    let mut t = Triangle {
                        material,
                        ribbon,
                        object: self.object,
                        ..Default::default()
                    };
                    vertices(&mut t, corners.map(|c| c.0), self.gpu)?;
                    if !t.is_ribbon() {
                        if t.normal == V::ZERO {
                            return Ok(());
                        }
                        t.smooth = Some(s.normals.len());
                        s.normals
                            .push(corners.map(|c| if c.1 == V::ZERO { t.normal } else { c.1 }));
                    }
                    t.graph_attrs = attrs;
                    t.graph_uv = Some(std::array::from_fn(|i| corners[i / 2].2[i % 2]));
                    s.triangles.push(t);
                    Ok(())
                };
                if kind == "strand" {
                    strand(f, &mut emit)?;
                } else {
                    patch(f, &mut |c| emit(c, Vec::new(), [0.; 2]))?;
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

type Corner = (V, V, [f32; 2]);

// Sweep tapered rings with a projected frame so adjacent spans share exact endpoints.
fn strand(
    f: &mut Fields,
    emit: &mut impl FnMut([Corner; 3], Vec<[super::Frame; 3]>, [f32; 2]) -> Result<()>,
) -> Result<()> {
    let [sides, count] = f.numbers();
    if !integer(sides, 3., 32.) || !integer(count, 2., 65536.) {
        return Err("invalid strand dimensions".into());
    }
    let sides = sides as usize;
    let mut points = Vec::new();
    for _ in 0..count as usize {
        let (p, r) = (f.vec(), f.number());
        if f.bad || !(0.0..=1e9).contains(&r) || points.last().is_some_and(|&(q, _)| q == p) {
            return Err("invalid strand control point".into());
        }
        points.push((p, r));
    }
    let ribbon = f.flag("ribbon");
    let strand_u = if f.flag("strand_u") {
        let value = f.number();
        if f.bad || !(0. ..=1.).contains(&value) {
            return Err("invalid strand U coordinate".into());
        }
        Some(value as f32)
    } else {
        None
    };
    let mut channels = Vec::new();
    while channels.len() < 8 && f.flag("strand_attr") {
        let mut values = vec![[0.; 4]; points.len()];
        for v in values.iter_mut().flatten() {
            *v = f.bounded(1e30, "invalid strand attribute")?;
        }
        channels.push(values);
    }
    if ribbon {
        let corner = |i: usize| {
            (
                points[i].0,
                V::ZERO,
                [strand_u.unwrap_or(0.), i as f32 / (points.len() - 1) as f32],
            )
        };
        for i in 1..points.len() {
            let widths = [points[i - 1].1 as f32, points[i].1 as f32];
            if widths == [0.; 2] {
                continue;
            }
            let attrs = channels
                .iter()
                .map(|a| [a[i - 1], a[i], a[i - 1]])
                .collect();
            emit([corner(i - 1), corner(i), corner(i - 1)], attrs, widths)?;
        }
        return Ok(());
    }
    let mut axis = V::ZERO;
    let mut prev = Vec::new();
    for (i, &(p, r)) in points.iter().enumerate() {
        let tangent =
            (points[(i + 1).min(points.len() - 1)].0 - points[i.saturating_sub(1)].0).unit();
        if tangent == V::ZERO {
            return Err("degenerate strand tangent".into());
        }
        axis = axis - tangent * tangent.dot(axis);
        if axis.length() < 1e-8 {
            axis = tangent.cross(if tangent.0.abs() < 0.8 {
                V(1., 0., 0.)
            } else {
                V(0., 1., 0.)
            });
        }
        axis = axis.unit();
        let side = tangent.cross(axis);
        let ring: Vec<_> = (0..=sides)
            .map(|j| {
                let (sn, cs) = (TAU * (j % sides) as f64 / sides as f64).sin_cos();
                let n = axis * cs + side * sn;
                (
                    p + n * r,
                    n,
                    [
                        strand_u.unwrap_or(j as f32 / sides as f32),
                        i as f32 / (points.len() - 1) as f32,
                    ],
                )
            })
            .collect();
        if i > 0 {
            for j in 0..sides {
                let attrs = channels
                    .iter()
                    .map(|a| [a[i - 1], a[i - 1], a[i]])
                    .collect();
                emit([prev[j], prev[j + 1], ring[j]], attrs, [0.; 2])?;
                let other = channels.iter().map(|a| [a[i], a[i - 1], a[i]]).collect();
                emit([ring[j], prev[j + 1], ring[j + 1]], other, [0.; 2])?;
            }
        }
        prev = ring;
    }
    Ok(())
}

// Uniform subdivision of a bilinear quad. Per-corner signed displacement
// follows its analytic normal and graph UVs retain the patch parameterization.
fn patch(f: &mut Fields, emit: &mut impl FnMut([Corner; 3]) -> Result<()>) -> Result<()> {
    let level = f.number();
    let [a, b, c, d] = [f.vec(), f.vec(), f.vec(), f.vec()];
    let [ha, hb, hc, hd] = if f.flag("displace") {
        f.numbers()
    } else {
        [0.; 4]
    };
    if f.bad || !integer(level, 0., 8.) || [ha, hb, hc, hd].iter().any(|v| v.abs() > 1e9) {
        return Err("invalid patch".into());
    }
    let n = 1usize << (level as u32);
    let point = |i: usize, j: usize| {
        let u = i as f64 / n as f64;
        let v = j as f64 / n as f64;
        let du = (b - a) * (1. - v) + (c - d) * v;
        let dv = (d - a) * (1. - u) + (c - b) * u;
        let normal = du.cross(dv).unit();
        let height = (ha * (1. - u) + hb * u) * (1. - v) + (hd * (1. - u) + hc * u) * v;
        let pos = (a * (1. - u) + b * u) * (1. - v) + (d * (1. - u) + c * u) * v + normal * height;
        (pos, [u as f32, v as f32])
    };
    let corner = |i: usize, j: usize| {
        let (p, uv) = point(i, j);
        let du = point((i + 1).min(n), j).0 - point(i.saturating_sub(1), j).0;
        let dv = point(i, (j + 1).min(n)).0 - point(i, j.saturating_sub(1)).0;
        (p, du.cross(dv).unit(), uv)
    };
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (
                corner(i, j),
                corner(i + 1, j),
                corner(i + 1, j + 1),
                corner(i, j + 1),
            );
            emit([a, b, c])?;
            emit([a, c, d])?;
        }
    }
    Ok(())
}
