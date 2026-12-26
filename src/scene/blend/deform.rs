//! Relative mesh keys and quad subdivision. Both operations are linear in
//! positions, so each animated basis only needs subdivision once.
use super::{animation::Actions, *};
#[derive(Default)]
pub(super) struct Shapes(pub Vec<(Vec<DVec3>, Vec<f64>)>);
impl Shapes {
    pub fn read(
        data: Value<'_>,
        actions: &Actions,
        points: &mut [DVec3],
        warnings: &mut Warnings,
    ) -> Result<Self> {
        let mut shapes = Self::default();
        let Some(key) = data.link("key") else {
            return Ok(shapes);
        };
        if key.int("type") != 1 || key.int("elemsize") != 12 {
            warnings.insert("absolute or non-mesh shape keys need Blender evaluation");
            return Ok(shapes);
        }
        let blocks: Vec<_> = key.list("block.first").collect();
        let coords = |i: usize| -> Result<&[[u8; 12]]> {
            let block = blocks.get(i).ok_or("invalid relative shape key")?;
            if block.int("totelem") as usize != points.len() {
                return Err("shape key vertex count mismatch".into());
            }
            block
                .link("data")
                .and_then(|v| v.bytes.get(..points.len() * 12))
                .map(|bytes| bytes.as_chunks::<12>().0)
                .ok_or_else(|| "missing shape key data".into())
        };
        let point = |b: &[u8; 12]| {
            DVec3::from_array(std::array::from_fn(|j| {
                f32::from_le_bytes(b[4 * j..4 * j + 4].try_into().unwrap()) as f64
            }))
        };
        let count = points.len();
        let mut result = Vec::with_capacity(count);
        if blocks.is_empty() {
            return Ok(shapes);
        }
        result.extend(coords(0)?.iter().map(point));
        for (i, block) in blocks.iter().enumerate().skip(1) {
            if block.int("flag") & 1 != 0 {
                continue;
            }
            if !block.text("vgroup").is_empty() {
                warnings.insert("vertex-group masked shape keys omitted");
                continue;
            }
            let (weight, samples) = actions.shape(key, *block);
            if weight == 0. && samples.is_empty() {
                continue;
            }
            let mut delta = Vec::with_capacity(count);
            for ((p, a), b) in result
                .iter_mut()
                .zip(coords(i)?)
                .zip(coords(block.int("relative") as usize)?)
            {
                let d = point(a) - point(b);
                *p += weight * d;
                if !samples.is_empty() {
                    delta.push(d)
                }
            }
            if !samples.is_empty() {
                shapes.0.push((delta, samples))
            }
        }
        points.copy_from_slice(&result);
        Ok(shapes)
    }
}
type Quad = [usize; 4];
#[derive(Default)]
struct Neighbors {
    edges: Vec<usize>,
    faces: Vec<usize>,
    boundary: Vec<usize>,
    diagonals: Vec<usize>,
}
struct Edge {
    a: usize,
    b: usize,
    faces: Vec<usize>,
}
struct Topology {
    neighbors: Vec<Neighbors>,
    edges: Vec<Edge>,
    children: Vec<Quad>,
}
impl Topology {
    fn new(n: usize, quads: &[Quad]) -> Result<Self> {
        let mut neighbors: Vec<Neighbors> = (0..n).map(|_| Neighbors::default()).collect();
        let mut edges = Vec::<Edge>::new();
        let mut lookup = HashMap::new();
        let mut children = Vec::with_capacity(quads.len() * 4);
        for (f, q) in quads.iter().enumerate() {
            let mut mid = [0; 4];
            for j in 0..4 {
                let (a, b) = (q[j], q[(j + 1) % 4]);
                let i = *lookup.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let i = edges.len();
                    edges.push(Edge {
                        a,
                        b,
                        faces: vec![],
                    });
                    neighbors[a].edges.push(b);
                    neighbors[b].edges.push(a);
                    i
                });
                edges[i].faces.push(f);
                if edges[i].faces.len() > 2 {
                    return Err("non-manifold subdivision edge".into());
                }
                neighbors[a].faces.push(f);
                neighbors[a].diagonals.push(q[(j + 2) % 4]);
                mid[j] = n + quads.len() + i;
            }
            for j in 0..4 {
                let mut child = [q[j], mid[j], n + f, mid[(j + 3) % 4]];
                child.rotate_right(j);
                children.push(child)
            }
        }
        for e in &edges {
            if e.faces.len() == 1 {
                neighbors[e.a].boundary.push(e.b);
                neighbors[e.b].boundary.push(e.a)
            }
        }
        Ok(Self {
            neighbors,
            edges,
            children,
        })
    }
    fn refine(&self, p: &[DVec3], q: &[Quad], smooth: bool, limit: bool) -> Vec<DVec3> {
        let centers: Vec<_> = q
            .iter()
            .map(|v| v.iter().map(|&i| p[i]).sum::<DVec3>() * 0.25)
            .collect();
        let mut out = Vec::with_capacity(p.len() + centers.len() + self.edges.len());
        for (i, adj) in self.neighbors.iter().enumerate() {
            let v = p[i];
            let n = adj.edges.len() as f64;
            let sum = |ids: &[usize]| ids.iter().map(|&j| p[j]).sum::<DVec3>();
            let x = if !smooth || n == 0. {
                v
            } else if let &[a, b] = adj.boundary.as_slice() {
                let w = if limit { 1. / 6. } else { 1. / 8. };
                v + w * (p[a] + p[b] - 2. * v)
            } else if adj.faces.len() != adj.edges.len() {
                v
            } else if limit {
                (n * n * v + 4. * sum(&adj.edges) + sum(&adj.diagonals)) / (n * (n + 5.))
            } else {
                let f = adj.faces.iter().map(|&j| centers[j]).sum::<DVec3>() / n;
                (f + sum(&adj.edges) / n + (n - 2.) * v) / n
            };
            out.push(x);
        }
        if !limit {
            out.extend_from_slice(&centers);
            for e in &self.edges {
                let ends = p[e.a] + p[e.b];
                out.push(if smooth && e.faces.len() == 2 {
                    (ends + centers[e.faces[0]] + centers[e.faces[1]]) * 0.25
                } else {
                    ends * 0.5
                });
            }
        }
        out
    }
}
pub(super) fn subdivide(
    positions: &mut Vec<DVec3>,
    shapes: &mut Shapes,
    mut quads: Vec<Quad>,
    modifier: Value<'_>,
) -> Result<Vec<Quad>> {
    let levels = modifier.int("renderLevels");
    let smooth = modifier.int("subdivType") == 0;
    if !(0..=12).contains(&levels) {
        return Err("invalid render subdivision level".into());
    }
    for level in 0..=levels {
        let limit = level == levels;
        if limit && (!smooth || levels == 0 || modifier.int("flags") & 16 == 0) {
            break;
        }
        if quads.len() > 1_000_000 {
            return Err("subdivision exceeds native mesh budget".into());
        }
        let topo = Topology::new(positions.len(), &quads)?;
        *positions = topo.refine(positions, &quads, smooth, limit);
        for (delta, _) in &mut shapes.0 {
            *delta = topo.refine(delta, &quads, smooth, limit)
        }
        if !limit {
            quads = topo.children
        }
    }
    Ok(quads)
}

pub(crate) struct Deformation {
    pub start: usize,
    pub indices: Vec<[usize; 3]>,
    pub positions: Vec<DVec3>,
    pub shapes: Shapes,
    pub matrix: DMat4,
    pub attrs: HashMap<usize, Vec<super::graph::Attribute>>,
}
impl Deformation {
    pub fn apply(&self, scene: &mut Scene, index: usize, gpu: bool) -> Result<()> {
        let mut p = self.positions.clone();
        for (delta, weights) in &self.shapes.0 {
            for (v, d) in p.iter_mut().zip(delta) {
                *v += weights[index] * *d
            }
        }
        let mut normals = vec![DVec3::ZERO; p.len()];
        let tris = &mut scene.triangles[self.start..self.start + self.indices.len()];
        // Generated and Local refer to the deformed object-space positions.
        if !self.attrs.is_empty() {
            let (lo, hi) = p.iter().fold(
                (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
                |(a, b), &v| (a.min(v), b.max(v)),
            );
            for (t, ids) in tris.iter_mut().zip(&self.indices) {
                if let Some(attrs) = self.attrs.get(&t.material) {
                    for (slot, key) in t.graph_attrs.iter_mut().zip(attrs) {
                        use super::graph::Attribute;
                        if matches!(key, Attribute::Generated | Attribute::Local) {
                            *slot = ids.map(|i| {
                                let mut v = p[i];
                                if *key == Attribute::Generated {
                                    v = (v - lo) / (hi - lo).max(DVec3::splat(1e-30))
                                }
                                v.as_vec3().extend(1.).to_array()
                            })
                        }
                    }
                }
            }
        }
        for v in &mut p {
            *v = self.matrix.transform_point3(*v);
        }
        for (t, ids) in tris.iter_mut().zip(&self.indices) {
            let vertices = ids.map(|i| p[i]);
            let [a, b, c] = vertices;
            if t.smooth.is_some() {
                let normal = (b - a).cross(c - a).normalize_or_zero();
                for &i in ids {
                    normals[i] += normal
                }
            }
            super::super::geometry::vertices(t, vertices.map(|v| V(v.x, v.y, v.z)), gpu)?;
        }
        for normal in &mut normals {
            *normal = normal.normalize_or_zero();
        }
        for (t, ids) in tris.iter().zip(&self.indices) {
            if let Some(j) = t.smooth {
                scene.normals[j] = ids.map(|i| {
                    let v = normals[i];
                    V(v.x, v.y, v.z)
                })
            }
        }
        Ok(())
    }
}
