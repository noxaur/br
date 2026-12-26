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
pub(super) fn vertices(t: &mut Triangle, [a, b, c]: [V; 3], gpu: bool) -> Result<()> {
    if [a, b, c].iter().any(|v| v.map(f64::abs).largest() > 1e15) {
        return Err("geometry coordinates out of range".into());
    }
    [t.a, t.b, t.c] = [a, b, c].map(|p| position(p, gpu));
    t.e1 = position(t.b - t.a, gpu);
    t.e2 = position(t.c - t.a, gpu);
    t.normal = t.e1.cross(t.e2).unit();
    Ok(())
}

fn sphere_axis(d: V) -> V {
    d.cross(if d.0.abs() > 0.8 {
        V(0., 1., 0.)
    } else {
        V(1., 0., 0.)
    })
    .unit()
}

impl Triangle {
    // Octahedral unit-vector encoding. Two 11-bit components and two flag
    // bits fit exactly in a float, including when Metal flushes subnormals.
    pub fn curve_direction(v: V) -> u32 {
        let v = v * (v.0.abs() + v.1.abs() + v.2.abs()).recip();
        let encode = |a: f64, b: f64| {
            let x = if v.2 < 0. {
                (1. - b.abs()).copysign(a)
            } else {
                a
            };
            (x * 1023.).round() as i32 + 1023
        };
        (encode(v.0, v.1) + (encode(v.1, v.0) << 11)) as u32
    }

    /// Shared device representation for path and shader intersections.
    pub fn curve_record(&self) -> (f32, [f32; 3]) {
        if let Some(&(_, x, y, opacity)) = self.gaussian.as_deref() {
            // Between the sphere tag and the first encoded ribbon.
            return (
                2.5,
                [
                    Self::curve_direction(x) as f32,
                    Self::curve_direction(y) as f32,
                    opacity as f32,
                ],
            );
        }
        let (tag, code) =
            self.curve_tangents
                .as_ref()
                .map_or((2, u32::from(self.curve_flags)), |axes| {
                    (
                        3 + Self::curve_direction(axes[0]),
                        4 * Self::curve_direction(axes[1]) + u32::from(self.curve_flags),
                    )
                });
        (tag as f32, [self.radii[0], self.radii[1], code as f32])
    }

    pub fn curve_axis(&self, u: f64) -> V {
        self.curve_tangents
            .as_ref()
            .map_or(self.e1, |t| t[0] * (1. - u) + t[1] * u)
    }

    pub fn curve_hit(&self, o: V, d: V) -> Option<(f64, f64, f64)> {
        let ao = o - self.a;
        let dd = d.dot(d);
        let [r0, r1] = self.radii.map(f64::from);
        if let Some(&(scale, x, y, opacity)) = self.gaussian.as_deref() {
            // Cycles gsplat_intersect_test, Blender Foundation (2026), Apache-2.0.
            // Closest approach in the Gaussian's unit frame, not in world space.
            let z = x.cross(y);
            let local = |p: V| V(p.dot(x) / scale.0, p.dot(y) / scale.1, p.dot(z) / scale.2);
            let v = local(d);
            let t = -local(ao).dot(v) / v.dot(v);
            let q = o + d * t;
            let offset = q - self.a;
            if offset.dot(offset) > r0 * r0 {
                return None;
            }
            let w = local(offset);
            let alpha = opacity * (-0.5 * w.dot(w)).exp();
            let random = crate::noise::hash3(q.array().map(|v| (v as f32).to_bits() as i32));
            return (f64::from(random) / f64::from(u32::MAX) <= alpha).then_some((t, 0., 0.));
        }
        if self.curve_flags == 4 {
            let t = -ao.dot(d) / dd;
            let q = ao + d * t;
            let h = r0 * r0 - q.dot(q);
            if h < 0. {
                return None;
            }
            let x = sphere_axis(d);
            let dt = (h / dd).sqrt();
            let hit = if t < dt { t + dt } else { t - dt };
            return Some((hit, q.dot(x) / r0, q.dot(d.cross(x)) / r0));
        }
        if self.curve_flags < 2
            && let Some(tangents) = &self.curve_tangents
        {
            // Split the ray-facing quad at the same diagonal as Cycles.
            // Adjacent spans construct exactly the same two seam vertices.
            let [wa, wb] = tangents.map(|axis| d.cross(axis).unit());
            let [a, b] = [self.a - o, self.b - o];
            let [p, q, s, w] = [a - wa * r0, b - wb * r1, a + wa * r0, b + wb * r1];
            for (origin, x, y, flip) in [(p, q, s, false), (w, s, q, true)] {
                let e = x - origin;
                let f = y - origin;
                let det = e.cross(f).dot(d);
                if det.abs() < 1e-25 {
                    continue;
                }
                let mut u = f.cross(origin).dot(d) / det;
                let mut v = origin.cross(e).dot(d) / det;
                if u < -1e-10 || v < -1e-10 || u + v > 1. + 1e-10 {
                    continue;
                }
                if flip {
                    u = 1. - u;
                    v = 1. - v;
                }
                let t = origin.dot(e.cross(f)) / det;
                if t > 2. * self.curve_radius(u) {
                    return Some((t, u.clamp(0., 1.), (2. * v - 1.).clamp(-1., 1.)));
                }
            }
            return None;
        }
        let axis = self.e1;
        let side = d.cross(axis);
        let den = side.dot(side);
        if den == 0. {
            return None;
        }
        let u = ao.dot(side.cross(d)) / den;
        let t = (axis * u - ao).dot(d) / dd;
        let across = ao.dot(side) / den.sqrt();
        let r = self.curve_radius(u);
        if self.curve_flags & 2 != 0 {
            // Solve the cone in coordinates relative to closest approach.
            // This avoids subtracting squared camera distances for thin hair.
            let aa = axis.dot(axis);
            let du = axis.dot(d) / aa;
            let dr = (r1 - r0) * du;
            let a = den / aa - dr * dr;
            let disc = r * r * den / aa - a * across * across;
            if disc >= 0. && a != 0. {
                let dt = (r * dr - disc.sqrt()) / a;
                let v = u + du * dt;
                if (0. ..=1.).contains(&v) && self.curve_radius(v) > 0. {
                    return Some((t + dt, v, (across / self.curve_radius(v)).clamp(-1., 1.)));
                }
            }
            if self.curve_flags & 1 == 0 || r1 <= 0. {
                return None;
            }
            // Round join at the far end. The near end belongs to the previous span.
            let center = (axis - ao).dot(d) / dd;
            let q = ao + d * center - axis;
            let h = r1 * r1 - q.dot(q);
            return (h >= 0.).then(|| (center - (h / dd).sqrt(), 1., (across / r1).clamp(-1., 1.)));
        }
        ((0. ..=1.).contains(&u) && r > 0. && across.abs() <= r && t > 2. * r).then_some((
            t,
            u,
            across / r,
        ))
    }

    pub fn has_radii(&self) -> bool {
        self.radii != [0.; 2]
    }
    pub fn geometric(&self, direction: V) -> V {
        if self.has_radii() {
            -direction
        } else {
            self.normal
        }
    }
    pub fn ribbon_side(&self, direction: V) -> V {
        direction.cross(self.e1).unit()
    }
    pub fn curve_normal(&self, direction: V, u: f64, across: f64) -> V {
        if let Some(&(s, x, y, _)) = self.gaussian.as_deref() {
            let n = if s.0 <= s.1.min(s.2) {
                x
            } else if s.1 <= s.2 {
                y
            } else {
                x.cross(y)
            };
            return if n.dot(direction) > 0. { -n } else { n };
        }
        if self.curve_flags == 4 {
            let x = sphere_axis(direction);
            return x * u + direction.cross(x) * across
                - direction * (1. - u * u - across * across).max(0.).sqrt();
        }
        let axis = self.curve_axis(u);
        let side = direction.cross(axis).unit();
        side * across + side.cross(axis).unit() * (1. - across * across).max(0.).sqrt()
    }
    pub fn curve_radius(&self, u: f64) -> f64 {
        let [r0, r1] = self.radii.map(f64::from);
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
            if let Some(tangents) = &src.curve_tangents {
                let [a, b, c] = m.axes();
                dst.curve_tangents = Some(Box::new(
                    tangents.map(|v| (a * v.0 + b * v.1 + c * v.2).unit()),
                ));
            }
            if src.gaussian.is_some() {
                return Err("Gaussian splats require world-space coordinates".into());
            }
            if src.has_radii() {
                let [a, b, c] = m.axes();
                let scale = ((a.dot(a) + b.dot(b) + c.dot(c)) / 3.).sqrt();
                dst.radii = src.radii.map(|r| (f64::from(r) * scale) as f32);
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
        if self.geometry_motion() {
            crate::shader::raycast::attach(self)?;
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
                    if open.det() < 0. && !t.has_radii() {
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
            "strand" | "sphere" | "splat" | "patch" => {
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
                                radii: [f32; 2],
                                curve_flags: u8|
                 -> Result<()> {
                    let mut t = Triangle {
                        material,
                        radii,
                        curve_flags,
                        object: self.object,
                        ..Default::default()
                    };
                    vertices(&mut t, corners.map(|c| c.0), self.gpu)?;
                    if t.has_radii() && corners[0].1 != V::ZERO {
                        let axes = [corners[0].1, corners[1].1];
                        if axes.iter().any(|axis| axis.dot(t.e1.unit()) < 1. - 1e-9) {
                            t.curve_tangents = Some(Box::new(axes));
                        }
                    }
                    if !t.has_radii() {
                        if t.normal == V::ZERO {
                            return Ok(());
                        }
                        if kind == "strand" {
                            // The two corners on the same ring carry consecutive
                            // radial normals. Their cross product points root to tip.
                            let other = if corners[0].2[1] == corners[1].2[1] {
                                1
                            } else {
                                2
                            };
                            let axis = corners[0].1.cross(corners[other].1).unit();
                            t.curve_tangents = Some(Box::new([axis; 2]));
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
                } else if matches!(kind, "sphere" | "splat") {
                    let center = f.vec();
                    let mut gaussian = None;
                    let radius = if kind == "splat" {
                        let (scale, x, y) = (f.vec(), f.vec(), f.vec());
                        let opacity = f.bounded(1., "invalid splat opacity")?;
                        if !scale.array().iter().all(|v| (1e-10..=1e8).contains(v))
                            || opacity <= 0.01
                            || opacity > 1.
                            || (x.dot(x) - 1.).abs() > 1e-5
                            || (y.dot(y) - 1.).abs() > 1e-5
                            || x.dot(y).abs() > 1e-5
                        {
                            return Err("invalid Gaussian splat".into());
                        }
                        let x = x.unit();
                        gaussian = Some(Box::new((
                            scale,
                            x,
                            (y - x * x.dot(y)).unit(),
                            f64::from(opacity),
                        )));
                        (scale.largest() * (2. * (100. * f64::from(opacity)).ln()).sqrt()) as f32
                    } else {
                        f.bounded(1e9, "invalid sphere radius")?
                    };
                    if radius <= 0. {
                        return Err("invalid sphere radius".into());
                    }
                    let mut attrs = Vec::new();
                    if gaussian.is_some() && f.flag("harmonics") {
                        // Three world-to-object rows, then sixteen RGB coefficients.
                        let mut frames = [[[0.; 4]; 3]; 7];
                        for rgb in frames.iter_mut().flatten().take(19) {
                            for v in &mut rgb[..3] {
                                *v = f.bounded(1e15, "invalid splat harmonics")?;
                            }
                        }
                        attrs.extend(frames);
                    }
                    while attrs.len() < 8 && f.flag("point_attr") {
                        let mut value = [0.; 4];
                        for channel in &mut value {
                            *channel = f.bounded(1e30, "invalid point attribute")?;
                        }
                        attrs.push([value; 3]);
                    }
                    emit([(center, V::ZERO, [0.; 2]); 3], attrs, [radius; 2], 4)?;
                    s.triangles.last_mut().unwrap().gaussian = gaussian;
                } else {
                    patch(f, &mut |c| emit(c, Vec::new(), [0.; 2], 0))?;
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
    emit: &mut impl FnMut([Corner; 3], Vec<[super::Frame; 3]>, [f32; 2], u8) -> Result<()>,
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
    let round = !ribbon && f.flag("round");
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
    if ribbon || round {
        let corner = |i: usize| {
            (
                points[i].0,
                (points[(i + 1).min(points.len() - 1)].0 - points[i.saturating_sub(1)].0).unit(),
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
            // Straight spans already share a cross section. A cap there can
            // obscure the next span's interpolated attributes or a taper.
            let join = round
                && i + 1 < points.len()
                && (points[i].0 - points[i - 1].0)
                    .unit()
                    .dot((points[i + 1].0 - points[i].0).unit())
                    < 1. - 1e-9;
            emit(
                [corner(i - 1), corner(i), corner(i - 1)],
                attrs,
                widths,
                2 * u8::from(round) + u8::from(join),
            )?;
        }
        return Ok(());
    }
    // The seam has two UVs, but both use angle zero.
    let circle: Vec<_> = (0..sides)
        .map(|j| (TAU * j as f64 / sides as f64).sin_cos())
        .collect();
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
                let (sn, cs) = circle[j % sides];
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
                emit([prev[j], prev[j + 1], ring[j]], attrs, [0.; 2], 0)?;
                let other = channels.iter().map(|a| [a[i], a[i - 1], a[i]]).collect();
                emit([ring[j], prev[j + 1], ring[j + 1]], other, [0.; 2], 0)?;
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
    // Three displaced rows suffice for centered differences. Keep the
    // previous row of completed corners for the next strip of triangles.
    let mut rows = [Vec::new(), Vec::new(), Vec::new()];
    let mut previous = Vec::with_capacity(n + 1);
    let mut current = Vec::with_capacity(n + 1);
    rows[0].extend((0..=n).map(|i| point(i, 0)));
    for j in 0..=n {
        if j < n {
            let next = &mut rows[(j + 1) % 3];
            next.clear();
            next.extend((0..=n).map(|i| point(i, j + 1)));
        }
        let row = &rows[j % 3];
        let above = &rows[j.saturating_sub(1) % 3];
        let below = &rows[(j + 1).min(n) % 3];
        current.clear();
        for i in 0..=n {
            let (p, uv) = row[i];
            let du = row[(i + 1).min(n)].0 - row[i.saturating_sub(1)].0;
            let dv = below[i].0 - above[i].0;
            current.push((p, du.cross(dv).unit(), uv));
        }
        if j > 0 {
            for i in 0..n {
                emit([previous[i], previous[i + 1], current[i + 1]])?;
                emit([previous[i], current[i + 1], current[i]])?;
            }
        }
        std::mem::swap(&mut previous, &mut current);
    }
    Ok(())
}
