mod bevel;
mod dice;
use super::Binding;
use super::graph::Attribute as Input;
use super::{DMat4, DVec3, HashMap, Parser, Result, V, Value, Warnings, material};
use crate::{Mapping, Triangle};

struct Face {
    indices: [usize; 3],
    material: Binding,
    uv: Option<[f32; 6]>,
    smooth: bool,
    named: Vec<[f32; 3]>,
}
pub(super) struct Mesh {
    pub(super) positions: Vec<DVec3>,
    faces: Vec<Face>,
    normals: Vec<DVec3>,
    unique: HashMap<usize, u64>,
    shapes: super::deform::Shapes,
    heights: Vec<f32>,
}
struct Attribute<'a> {
    bytes: &'a [u8],
    single: bool,
}
impl Attribute<'_> {
    fn get<const N: usize>(&self, i: usize) -> Result<[u8; N]> {
        let i = if self.single { 0 } else { i };
        self.bytes
            .get(i * N..i * N + N)
            .ok_or("short mesh attribute".into())
            .map(|v| v.try_into().unwrap())
    }
    fn index(&self, i: usize) -> Result<usize> {
        Ok(u32::from_le_bytes(self.get(i)?) as usize)
    }
}

// An object can override individual slots on a shared mesh, including with
// an empty slot. Keep slot indices intact when a material pointer is null.
pub(super) fn materials<'a>(ob: Value<'a>, data: Value<'a>) -> Result<Vec<Option<Value<'a>>>> {
    let count = data.int("totcol");
    if !(0..=32767).contains(&count) {
        return Err("invalid material slot count".into());
    }
    let bits = ob.link("matbits").map_or(&[][..], |v| v.bytes);
    let base = data.link("mat");
    let overrides = ob.link("mat");
    Ok((0..count as usize)
        .map(|i| {
            let ids = if bits.get(i).copied().unwrap_or(0) != 0 {
                overrides
            } else {
                base
            }?;
            let bytes = ids.bytes.get(8 * i..8 * i + 8)?;
            data.resolve(u64::from_le_bytes(bytes.try_into().ok()?))
                .filter(|id| id.kind == "Material")
        })
        .collect())
}

#[derive(Clone, Copy)]
pub(super) struct Instance<'a> {
    pub data: Value<'a>,
    pub scene: Value<'a>,
    pub world: DMat4,
}

impl Mesh {
    pub(super) fn read<'a>(
        instance: Instance<'a>,
        materials: &[Option<Value<'a>>],
        p: &mut Parser,
        assets: &mut super::textures::Assets<'a>,
        warnings: &mut Warnings,
        actions: &super::animation::Actions,
        modifier: Option<Value<'_>>,
    ) -> Result<Self> {
        let data = instance.data;
        let (nv, nf, nc) = (
            data.int("totvert") as usize,
            data.int("totpoly") as usize,
            data.int("totloop") as usize,
        );
        let mut mesh = Self {
            positions: vec![],
            faces: vec![],
            normals: vec![],
            unique: HashMap::new(),
            shapes: Default::default(),
            heights: vec![],
        };
        if nf == 0 {
            return Ok(mesh);
        }
        if nv > 100_000_000 || nc > 300_000_000 || nf > nc / 3 {
            return Err("invalid mesh counts".into());
        }
        let mut slots = vec![];
        for &slot in materials {
            let mut index = Binding::default();
            if let Some(id) = slot {
                let key = id.address;
                if let Some(&cached) = assets.materials.get(&key) {
                    index = cached
                } else {
                    index = material(p, id, assets, warnings)?;
                    if assets
                        .layouts
                        .get(&index.index)
                        .is_some_and(|v| v.per_object)
                    {
                        mesh.unique.insert(index.index, key);
                    } else {
                        assets.materials.insert(key, index);
                    }
                }
            }
            slots.push(index);
        }
        let uv_name = data
            .link("active_uv_map_attribute")
            .map_or("UVMap", Value::string);
        let mut attrs = HashMap::new();
        let mut domains = HashMap::new();
        let names: std::collections::HashSet<_> = slots
            .iter()
            .filter_map(|s| assets.layouts.get(&s.index))
            .flat_map(|g| &g.attrs)
            .filter_map(|k| {
                if let Input::Named(name) = k {
                    Some(name.as_str())
                } else {
                    None
                }
            })
            .collect();
        if let Some(list) = data.link("attribute_storage.dna_attributes") {
            for a in list.items() {
                let Some(name) = a.link("name").map(Value::string) else {
                    continue;
                };
                if names.contains(name) && a.int("data_type") == 5 {
                    domains.insert(name, a.int("domain"));
                } else if name != uv_name
                    && !matches!(
                        name,
                        "position" | ".corner_vert" | "sharp_face" | "material_index"
                    )
                {
                    continue;
                }
                let storage = a.link("data").ok_or("missing attribute storage")?;
                let bytes = storage.link("data").ok_or("missing attribute data")?.bytes;
                attrs.insert(
                    name,
                    Attribute {
                        bytes,
                        single: storage.kind == "AttributeSingle" || storage.int("is_single") != 0,
                    },
                );
            }
        } else {
            // Before AttributeStorage, these arrays lived in domain-specific CustomData layers.
            for key in ["vdata.layers", "ldata.layers", "pdata.layers"] {
                if let Some(layers) = data.link(key) {
                    for layer in layers.items() {
                        if let Some(block) = layer.link("data") {
                            attrs.insert(
                                layer.text("name"),
                                Attribute {
                                    bytes: block.bytes,
                                    single: false,
                                },
                            );
                        }
                    }
                }
            }
        }
        let xyz = attrs.get("position").ok_or("missing position attribute")?;
        let corners = attrs.get(".corner_vert").ok_or("missing corner vertices")?;
        let offsets = Attribute {
            bytes: data
                .link("poly_offset_indices")
                .ok_or("missing polygon offsets")?
                .bytes,
            single: false,
        };
        if xyz.bytes.len() < nv * 12
            || corners.bytes.len() < nc * 4
            || offsets.bytes.len() < (nf + 1) * 4
        {
            return Err("incomplete Blender mesh".into());
        }
        for i in 0..nv {
            let v = xyz.get::<12>(i)?;
            let point = DVec3::from_array(std::array::from_fn(|j| {
                f32::from_le_bytes(v[j * 4..j * 4 + 4].try_into().unwrap()) as f64
            }));
            if !point.is_finite() {
                return Err("invalid vertex".into());
            }
            mesh.positions.push(point);
        }
        mesh.shapes = super::deform::Shapes::read(data, actions, &mut mesh.positions, warnings)?;
        mesh.normals.resize(nv, DVec3::ZERO);
        if offsets.index(0)? != 0 || offsets.index(nf)? != nc {
            return Err("bad polygon extent".into());
        }
        if let Some(md) = modifier.filter(|m| m.kind == "BevelModifierData") {
            let material = slots.first().copied().unwrap_or_default();
            let mut polygons = vec![];
            let mut shading = Vec::with_capacity(nf);
            for face in 0..nf {
                let start = offsets.index(face)?;
                let end = offsets.index(face + 1)?;
                if end > nc || end < start + 3 {
                    return Err("invalid bevel polygon".into());
                }
                let mut poly = Vec::with_capacity(end - start);
                for j in start..end {
                    let i = corners.index(j)?;
                    if i >= nv {
                        return Err("invalid bevel vertex".into());
                    }
                    poly.push(i);
                }
                shading.push(
                    attrs
                        .get("sharp_face")
                        .map_or(Ok([0]), |a| a.get::<1>(face))?[0]
                        == 0,
                );
                polygons.push(poly);
            }
            if slots.len() <= 1
                && !material.uv
                && !material.skip
                && material.base.is_none()
                && material.mr.is_none()
                && names.is_empty()
                && mesh.shapes.0.is_empty()
                && bevel::apply(&mut mesh, md, polygons, material, &shading)
            {
                return Ok(mesh);
            }
            eprintln!("br: bevel omitted on {}", data.text("id.name"));
            warnings.insert("unsupported bevel topology or attributes use base mesh");
        }
        let subdiv = modifier.filter(|m| m.kind == "SubsurfModifierData");
        if let Some(md) = subdiv {
            let supported = slots
                .iter()
                .all(|s| !s.uv && s.base.is_none() && s.mr.is_none() && !s.skip)
                && names.is_empty()
                && (0..nf).all(|i| offsets.index(i) == Ok(i * 4))
                && nc == nf * 4;
            if supported {
                let mut quads = Vec::with_capacity(nf);
                for i in 0..nf {
                    let mut q = [0; 4];
                    for (j, v) in q.iter_mut().enumerate() {
                        *v = corners.index(4 * i + j)?;
                        if *v >= nv {
                            return Err("invalid subdivision vertex".into());
                        }
                    }
                    quads.push(q);
                }
                if md.int("flags") & 128 != 0 {
                    if md.int("subdivType") == 1 && slots.len() <= 1 && mesh.shapes.0.is_empty() {
                        let smooth = |i| {
                            attrs
                                .get("sharp_face")
                                .map_or(Ok(true), |a| a.get::<1>(i).map(|v| v[0] == 0))
                        };
                        let first = smooth(0)?;
                        if (1..nf).all(|i| smooth(i) == Ok(first)) {
                            dice::dice(
                                &mut mesh,
                                &quads,
                                dice::Patch {
                                    material: slots.first().copied().unwrap_or_default(),
                                    smooth: first,
                                },
                                md,
                                instance,
                                &p.scene,
                                warnings,
                            )?;
                            return Ok(mesh);
                        }
                    }
                    warnings.insert("unsupported adaptive patches use fixed render levels");
                }
                let quads =
                    super::deform::subdivide(&mut mesh.positions, &mut mesh.shapes, quads, md)?;
                mesh.normals.resize(mesh.positions.len(), DVec3::ZERO);
                let children = quads.len() / nf;
                for (i, [a, b, c, d]) in quads.into_iter().enumerate() {
                    let parent = i / children;
                    let slot = attrs
                        .get("material_index")
                        .map_or(Ok(0), |a| a.index(parent))?;
                    let material = slots.get(slot).copied().unwrap_or_default();
                    let smooth = match attrs.get("sharp_face") {
                        Some(a) => a.get::<1>(parent)?[0] == 0,
                        None => true,
                    };
                    if smooth {
                        let n = (mesh.positions[c] - mesh.positions[a])
                            .cross(mesh.positions[d] - mesh.positions[b])
                            .normalize_or_zero();
                        for j in [a, b, c, d] {
                            mesh.normals[j] += n
                        }
                    }
                    for indices in [[a, b, c], [a, c, d]] {
                        mesh.faces.push(Face {
                            indices,
                            material,
                            smooth,
                            uv: None,
                            named: vec![],
                        });
                    }
                }
                return Ok(mesh);
            }
            warnings.insert("subdivision with non-quads or face-varying attributes uses base mesh");
        }
        for face in 0..nf {
            let start = offsets.index(face)?;
            let end = offsets.index(face + 1)?;
            if end > nc || end < start + 3 {
                return Err("invalid polygon offsets".into());
            }
            let slot = attrs
                .get("material_index")
                .map_or(Ok(0), |a| a.index(face))?;
            let material = slots.get(slot).copied().unwrap_or_default();
            if material.skip {
                continue;
            }
            let smooth = match attrs.get("sharp_face") {
                Some(a) => a.get::<1>(face)?[0] == 0,
                None => true,
            };
            let vertex = |corner| -> Result<usize> {
                let i = corners.index(corner)?;
                if i >= nv {
                    return Err("corner vertex out of bounds".into());
                }
                Ok(i)
            };
            let point = |corner| vertex(corner).map(|i| mesh.positions[i]);
            let mut direct = [[start, start + 1, start + 2], [start, start + 2, start + 3]];
            let mut extra = Vec::new();
            let triangles = match end - start {
                3 => &direct[..1],
                4 => {
                    let (a, b, c, d) = (
                        point(start)?,
                        point(start + 1)?,
                        point(start + 2)?,
                        point(start + 3)?,
                    );
                    if (b - a).cross(c - a).dot((c - a).cross(d - a)) < 0. {
                        direct = [
                            [start, start + 1, start + 3],
                            [start + 1, start + 2, start + 3],
                        ];
                    }
                    &direct[..]
                }
                _ => {
                    // Project along the dominant Newell normal. Earcut returns
                    // positive winding regardless of the input's orientation.
                    let mut area = DVec3::ZERO;
                    let mut prev = point(end - 1)?;
                    for j in start..end {
                        let p = point(j)?;
                        area += prev.cross(p);
                        prev = p;
                    }
                    let axis = area.abs().max_position();
                    let mut xy = Vec::with_capacity(2 * (end - start));
                    for j in start..end {
                        let p = point(j)?;
                        xy.extend([p[(axis + 1) % 3], p[(axis + 2) % 3]]);
                    }
                    let ids =
                        earcutr::earcut(&xy, &[], 2).map_err(|_| "invalid Blender polygon")?;
                    if ids.len() / 3 != end - start - 2 {
                        warnings.insert("degenerate polygon corners discarded");
                    }
                    for &[a, b, c] in ids.as_chunks::<3>().0 {
                        extra.push(if area[axis] < 0. {
                            [start + a, start + c, start + b]
                        } else {
                            [start + a, start + b, start + c]
                        });
                    }
                    &extra[..]
                }
            };
            for &[u, v, w] in triangles {
                let indices = [vertex(u)?, vertex(v)?, vertex(w)?];
                if smooth {
                    let [a, b, c] = indices.map(|i| mesh.positions[i]);
                    let n = (b - a).cross(c - a).normalize_or_zero();
                    for i in indices {
                        mesh.normals[i] += n;
                    }
                }
                let mut uv = None;
                if material.uv || material.base.is_some() || material.mr.is_some() {
                    if let Some(layer) = attrs.get(uv_name) {
                        let mut values = [0.; 6];
                        for (pair, corner) in
                            values.as_chunks_mut::<2>().0.iter_mut().zip([u, v, w])
                        {
                            let b = layer.get::<8>(corner)?;
                            pair[0] = f32::from_le_bytes(b[..4].try_into().unwrap());
                            pair[1] = f32::from_le_bytes(b[4..].try_into().unwrap());
                        }
                        if !values.iter().all(|v| v.is_finite() && v.abs() < 1e9) {
                            return Err("invalid UV".into());
                        }
                        uv = Some(values);
                    } else {
                        warnings.insert("missing active UVs");
                    }
                }
                let mut named = Vec::new();
                if let Some(layout) = assets.layouts.get(&material.index) {
                    for input in &layout.attrs {
                        if let Input::Named(key) = input {
                            let mut values = [0.; 3];
                            if let Some(&domain) = domains.get(key.as_str()) {
                                for (k, corner) in [u, v, w].into_iter().enumerate() {
                                    let index = match domain {
                                        0 => indices[k],
                                        2 => face,
                                        3 => corner,
                                        _ => {
                                            return Err(
                                                "unsupported shader attribute domain".into()
                                            );
                                        }
                                    };
                                    values[k] = f32::from_le_bytes(attrs[key.as_str()].get(index)?);
                                    if !values[k].is_finite() {
                                        return Err("nonfinite shader attribute".into());
                                    }
                                }
                            } else {
                                warnings.insert("missing scalar shader attribute");
                            }
                            named.push(values);
                        }
                    }
                }
                mesh.faces.push(Face {
                    named,
                    uv,
                    indices,
                    material,
                    smooth,
                });
            }
        }
        Ok(mesh)
    }
    pub(super) fn displace<'a>(
        &mut self,
        id: Value<'a>,
        node: Value<'a>,
        m: DMat4,
        assets: &mut super::textures::Assets<'a>,
        warnings: &mut Warnings,
    ) -> Result<()> {
        use crate::shader::{Context, ShaderValue};
        if self.faces.is_empty() || id.int("displacement_method") == 0 {
            return Ok(());
        }
        if node.text("idname") != "ShaderNodeDisplacement"
            || ["Scale", "Midlevel", "Normal"]
                .iter()
                .any(|k| super::textures::input(node, k).is_some())
        {
            warnings.insert("unsupported displacement inputs omitted");
            return Ok(());
        }
        let (field, attrs) = match super::graph::height_field(node, assets, warnings) {
            Ok(field) => field,
            Err(e) => {
                eprintln!("br: displacement: {e}");
                warnings.insert("unsupported displacement field omitted");
                return Ok(());
            }
        };
        let world = node.int("custom1") == 2;
        let inverse = m.inverse();
        let scale = super::scalar(node, "Scale", 1.);
        let mid = super::scalar(node, "Midlevel", 0.5);
        let (lo, hi) = self.positions.iter().fold(
            (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
            |(a, b), &v| (a.min(v), b.max(v)),
        );
        let normals = |points: &[DVec3]| {
            let mut sums = vec![DVec3::ZERO; points.len()];
            for face in &self.faces {
                let [a, b, c] = face.indices.map(|i| points[i]);
                let n = (b - a).cross(c - a).normalize_or_zero();
                for i in face.indices {
                    sums[i] += n
                }
            }
            sums
        };
        let directions = normals(&self.positions);
        let mut channels = Vec::with_capacity(attrs.len());
        for (v, n) in self.positions.iter_mut().zip(directions) {
            channels.clear();
            for attr in &attrs {
                let vec = if *attr == Input::Generated {
                    (*v - lo) / (hi - lo).max(DVec3::splat(1e-30))
                } else {
                    *v
                };
                channels.push([vec.as_vec3().extend(1.).to_array(); 3]);
            }
            let pt = m.transform_point3(*v);
            let [ShaderValue::Scalar(h)] = field.evaluate(
                V(pt.x, pt.y, pt.z),
                Context::volume(&channels),
                [0.; 2],
                |_, _, _| V::ZERO,
            ) else {
                return Err("expected scalar displacement".into());
            };
            let amount = (h as f64 - mid) * scale;
            if !amount.is_finite() || amount.abs() > 1e9 {
                return Err("invalid displacement".into());
            }
            let axis = if world {
                inverse
                    .transform_vector3(inverse.transpose().transform_vector3(n).normalize_or_zero())
            } else {
                n.normalize_or_zero()
            };
            *v += axis * amount;
            self.heights.push(h);
        }
        if id.int("displacement_method") == 1 {
            self.normals = normals(&self.positions)
        }
        Ok(())
    }
    pub(super) fn place<'a>(
        &self,
        p: &mut Parser,
        instance: Instance<'a>,
        assets: &mut super::textures::Assets<'a>,
        reuse: bool,
        warnings: &mut Warnings,
        motion: &mut super::animation::Motion,
    ) -> Result<()> {
        let Instance { data, world: m, .. } = instance;
        let object = p.object;
        if m.determinant() == 0. {
            return Ok(());
        }
        if self.faces.len() + p.scene.triangles.len() > 25_000_000 {
            return Err("too many expanded Blender triangles".into());
        }
        let vector = |v: DVec3| V(v.x, v.y, v.z);
        let mut positions = Vec::with_capacity(self.positions.len());
        for &v in &self.positions {
            let pt = m.transform_point3(v);
            if !pt.is_finite() || pt.abs().max_element() > 1e12 {
                return Err("invalid transformed position".into());
            }
            positions.push(vector(pt.as_vec3().as_dvec3()));
        }
        let bounds = |m: DMat4| {
            self.positions.iter().map(|&v| m.transform_point3(v)).fold(
                (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
                |(lo, hi), v| (lo.min(v), hi.max(v)),
            )
        };
        let (lo, hi) = bounds(DMat4::IDENTITY);
        let size = hi - lo;
        let mut remap = HashMap::new();
        for (&index, &key) in &self.unique {
            let mat = if reuse {
                material(
                    p,
                    data.resolve(key).ok_or("missing material")?,
                    assets,
                    warnings,
                )?
                .index
            } else {
                index
            };
            remap.insert(index, mat);
            if let Some(absorb) = assets.layouts.get(&mat).and_then(|g| g.absorption) {
                let (min, max) = bounds(m);
                let pad = DVec3::splat(0.0001);
                p.record(
                    &format!(
                        "medium {} {} 0 0 0 {} 0 0 interior",
                        super::triple(min - pad),
                        super::triple(max + pad),
                        super::triple(absorb)
                    ),
                    1,
                )?;
                let ordinal = p.scene.media.len() - p.scene.outside_media;
                p.record(&format!("boundary m{mat} {ordinal} closed"), 1)?;
            }
        }
        let normal = m.inverse().transpose();
        let normals: Vec<_> = self
            .normals
            .iter()
            .map(|&v| vector(normal.transform_vector3(v).normalize_or_zero()))
            .collect();
        p.scene.triangles.reserve(self.faces.len());
        let mirrored = m.determinant() < 0.;
        let start = p.scene.triangles.len();
        let mut deformed = Vec::new();
        for face in &self.faces {
            let mut indices = face.indices;
            if mirrored {
                indices.swap(1, 2)
            }
            let [a, b, c] = indices.map(|i| positions[i]);
            let mat = remap
                .get(&face.material.index)
                .copied()
                .unwrap_or(face.material.index);
            let mut t = Triangle::from_vertices(a, b, c, mat, object, p.gpu);
            if t.normal == V::ZERO {
                continue;
            }
            if let Some(mut uv) = face.uv {
                if mirrored {
                    uv.swap(2, 4);
                    uv.swap(3, 5);
                }
                if face.material.uv {
                    t.graph_uv = Some(uv);
                }
                for (image, target) in [
                    (face.material.base, &mut t.mapping),
                    (face.material.mr, &mut t.mr),
                ] {
                    if let Some(image) = image {
                        let mut map = Mapping::identity(image, "linear")?;
                        map.uv = uv;
                        *target = Some(p.scene.mappings.len());
                        p.scene.mappings.push(map);
                    }
                }
            }
            if let Some(layout) = assets.layouts.get(&mat) {
                let mut named = face.named.iter();
                for input in &layout.attrs {
                    let data = match input {
                        Input::Named(_) => {
                            let mut values = *named.next().ok_or("missing shader attribute")?;
                            if mirrored {
                                values.swap(1, 2)
                            }
                            values.map(|v| [v, v, v, 1.])
                        }
                        Input::Height => {
                            indices.map(|i| [self.heights.get(i).copied().unwrap_or(0.); 4])
                        }
                        Input::NormalScale => indices.map(|i| {
                            let n = if face.smooth && normals[i] != V::ZERO {
                                normals[i]
                            } else {
                                t.normal
                            };
                            [m.transpose()
                                .transform_vector3(DVec3::from_array(n.array()))
                                .length() as f32; 4]
                        }),
                        Input::NormalColumn(i) => {
                            [normal.col(*i).truncate().as_vec3().extend(1.).to_array(); 3]
                        }
                        _ => indices.map(|i| {
                            let mut v = self.positions[i];
                            if matches!(input, Input::Generated | Input::Radial(_)) {
                                for j in 0..3 {
                                    v[j] = if size[j] == 0. {
                                        0.
                                    } else {
                                        (v[j] - lo[j]) / size[j]
                                    }
                                }
                            }
                            if let Input::Radial(axis) = input {
                                let axis = [DVec3::X, DVec3::Y, DVec3::Z][*axis];
                                v = normal.transform_vector3(axis.cross(v - DVec3::splat(0.5)));
                            }
                            v.as_vec3().extend(1.).to_array()
                        }),
                    };
                    t.graph_attrs.push(data);
                }
            }
            if face.smooth {
                let ns = indices.map(|i| normals[i]);
                if ns.iter().all(|v| v.dot(*v) > 0.) {
                    t.smooth = Some(p.scene.normals.len());
                    p.scene.normals.push(ns);
                }
            }
            if !self.shapes.0.is_empty() {
                deformed.push(indices)
            }
            p.scene.triangles.push(t);
        }
        if !deformed.is_empty() {
            let mut attrs = HashMap::new();
            for t in &p.scene.triangles[start..] {
                if let Some(layout) = assets.layouts.get(&t.material) {
                    attrs
                        .entry(t.material)
                        .or_insert_with(|| layout.attrs.clone());
                }
            }
            motion.deform.push(super::deform::Deformation {
                start,
                indices: deformed,
                positions: self.positions.clone(),
                shapes: super::deform::Shapes(self.shapes.0.clone()),
                matrix: m,
                attrs,
            });
        }
        Ok(())
    }
}
