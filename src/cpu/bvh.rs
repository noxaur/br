//! Binned surface-area heuristic. Nodes are stored in preorder so that
//! independent subtrees can be concatenated without fixing up pointers.
use br::{Triangle, Vec3 as V};

#[derive(Clone, Copy)]
struct Bounds {
    lo: V,
    hi: V,
}
impl Bounds {
    const EMPTY: Self = Self {
        lo: V::splat(1e300),
        hi: V::splat(-1e300),
    };
    fn grow(&mut self, b: Self) {
        self.lo = self.lo.min(b.lo);
        self.hi = self.hi.max(b.hi);
    }
    fn area(self) -> f64 {
        let V(x, y, z) = self.hi - self.lo;
        x * y + y * z + z * x
    }
    fn entry(self, o: V, inv: V, mut far: f64) -> Option<f64> {
        let mut near = 0f64;
        let a = ((self.lo - o) * inv).array();
        let b = ((self.hi - o) * inv).array();
        for (mut x, mut y) in a.into_iter().zip(b) {
            if x > y {
                std::mem::swap(&mut x, &mut y)
            }
            near = near.max(x);
            far = far.min(y);
            if near > far {
                return None;
            }
        }
        Some(near)
    }
}
fn bounds(t: &Triangle) -> Bounds {
    if t.is_ribbon() {
        let [x, y] = t.ribbon.map(|r| V::splat(f64::from(r)));
        return Bounds {
            lo: (t.a - x).min(t.b - y),
            hi: (t.a + x).max(t.b + y),
        };
    }
    Bounds {
        lo: t.a.min(t.b.min(t.c)),
        hi: t.a.max(t.b.max(t.c)),
    }
}
fn center(t: &Triangle) -> V {
    if t.is_ribbon() {
        return (t.a + t.b) * 0.5;
    }
    t.a + (t.e1 + t.e2) * (1. / 3.)
}

#[derive(Clone, Copy)]
struct Bin {
    bounds: Bounds,
    count: usize,
}
impl Bin {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        count: 0,
    };
    fn add(&mut self, b: Self) {
        self.bounds.grow(b.bounds);
        self.count += b.count;
    }
    fn cost(self) -> f64 {
        self.bounds.area() * self.count as f64
    }
}

fn split(ts: &mut [Triangle], depth: u32) -> (Bounds, Option<usize>) {
    let mut outer = Bounds::EMPTY;
    let mut centers = Bounds::EMPTY;
    for t in ts.iter() {
        outer.grow(bounds(t));
        let c = center(t);
        centers.grow(Bounds { lo: c, hi: c });
    }
    if ts.len() <= 2 {
        return (outer, None);
    }
    let extent = (centers.hi - centers.lo).array();
    let low = centers.lo.array();
    let scale = extent.map(|v| if v > 0. { 32. / v } else { 0. });
    let bin = |v: V, k: usize| (((v.array()[k] - low[k]) * scale[k]) as usize).min(31);
    let mut best = f64::INFINITY;
    let mut choice = None;
    // After 40 SAH levels median splits bound stack usage even for skewed input.
    if depth < 40 {
        let mut bins = [[Bin::EMPTY; 32]; 3];
        let mut used = [0u32; 3];
        for t in ts.iter() {
            let b = Bin {
                bounds: bounds(t),
                count: 1,
            };
            let c = center(t);
            for k in 0..3 {
                let i = bin(c, k);
                bins[k][i].add(b);
                used[k] |= 1 << i;
            }
        }
        for k in 0..3 {
            let mut right = [0.; 32];
            let mut sum = Bin::EMPTY;
            let mut bits = used[k];
            while bits != 0 {
                let i = 31 - bits.leading_zeros() as usize;
                right[i] = sum.cost();
                sum.add(bins[k][i]);
                bits ^= 1 << i;
            }
            sum = Bin::EMPTY;
            bits = used[k];
            while bits & bits.wrapping_sub(1) != 0 {
                let i = bits.trailing_zeros() as usize;
                sum.add(bins[k][i]);
                bits &= bits - 1;
                let cost = sum.cost() + right[i];
                if cost < best {
                    best = cost;
                    choice = Some((k, i));
                }
            }
        }
    }
    if let Some((axis, cut)) = choice {
        if ts.len() <= 8 && 1. + best / outer.area() >= ts.len() as f64 {
            return (outer, None);
        }
        let (mut l, mut r) = (0, ts.len());
        while l < r {
            if bin(center(&ts[l]), axis) <= cut {
                l += 1
            } else {
                r -= 1;
                if bin(center(&ts[r]), axis) <= cut {
                    ts.swap(l, r);
                    l += 1;
                }
            }
        }
        return (outer, Some(l));
    }
    let axis = (0..3)
        .max_by(|&a, &b| extent[a].total_cmp(&extent[b]))
        .unwrap();
    if ts.len() <= 4 || extent[axis] <= 0. {
        return (outer, None);
    }
    let mid = ts.len() / 2;
    ts.select_nth_unstable_by(mid, |a, b| {
        center(a).array()[axis].total_cmp(&center(b).array()[axis])
    });
    (outer, Some(mid))
}

struct Node {
    bounds: Bounds,
    start: usize,
    count: usize,
}
fn build(ts: &mut [Triangle], start: usize, depth: u32, nodes: &mut Vec<Node>) {
    let (bounds, mid) = split(ts, depth);
    let at = nodes.len();
    nodes.push(Node {
        bounds,
        start,
        count: ts.len(),
    });
    let Some(mid) = mid else { return };
    let parallel = ts.len() > 4096;
    let (left, right) = ts.split_at_mut(mid);
    nodes[at].count = 0;
    if parallel {
        let mut tail = Vec::with_capacity(right.len());
        rayon::join(
            || build(left, start, depth + 1, nodes),
            || build(right, start + mid, depth + 1, &mut tail),
        );
        nodes[at].start = nodes.len() - at;
        nodes.append(&mut tail);
    } else {
        build(left, start, depth + 1, nodes);
        nodes[at].start = nodes.len() - at;
        build(right, start + mid, depth + 1, nodes);
    }
}
pub struct Bvh(Vec<Node>);
#[derive(Clone, Copy)]
pub struct Hit {
    pub index: usize,
    pub t: f64,
    pub u: f64,
    pub v: f64,
}

impl Bvh {
    pub fn new(ts: &mut [Triangle]) -> Self {
        let mut nodes = Vec::with_capacity(ts.len());
        if !ts.is_empty() {
            build(ts, 0, 0, &mut nodes);
        }
        Self(nodes)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn trace(
        &self,
        ts: &[Triangle],
        o: V,
        d: V,
        limit: f64,
        any: bool,
        keep: impl Fn(usize) -> bool,
    ) -> Option<Hit> {
        self.traverse::<false>(ts, o, d, limit, any, keep)
    }
    // Only new path segments after a surface hit use this specialization.
    pub fn post(
        &self,
        ts: &[Triangle],
        o: V,
        d: V,
        limit: f64,
        any: bool,
        keep: impl Fn(usize) -> bool,
    ) -> Option<Hit> {
        self.traverse::<true>(ts, o, d, limit, any, keep)
    }
    fn traverse<const FAST: bool>(
        &self,
        ts: &[Triangle],
        o: V,
        d: V,
        mut limit: f64,
        any: bool,
        keep: impl Fn(usize) -> bool,
    ) -> Option<Hit> {
        let inv = d.map(f64::recip);
        if FAST
            && (!inv.0.is_finite()
                || !inv.1.is_finite()
                || !inv.2.is_finite()
                || inv.0 == 0.
                || inv.1 == 0.
                || inv.2 == 0.
                || !o.0.is_finite()
                || !o.1.is_finite()
                || !o.2.is_finite())
        {
            return self.trace(ts, o, d, limit, any, keep);
        }
        let mut stack = [(0usize, 0.); 128];
        stack[0].1 = self.0.first()?.bounds.entry(o, inv, limit)?;
        let mut size = 1;
        let mut hit = None;
        while size > 0 {
            size -= 1;
            let (i, t) = stack[size];
            if t > limit {
                continue;
            }
            let node = &self.0[i];
            if node.count == 0 {
                let (l, r) = (i + 1, i + node.start);
                let test = |j: usize| {
                    if FAST {
                        self.0[j].bounds.slab(o, inv, limit)
                    } else {
                        self.0[j].bounds.entry(o, inv, limit)
                    }
                };
                match (test(l), test(r)) {
                    (Some(a), Some(b)) => {
                        let (near, far) = if a <= b {
                            ((l, a), (r, b))
                        } else {
                            ((r, b), (l, a))
                        };
                        stack[size] = far;
                        size += 1;
                        stack[size] = near;
                    }
                    (Some(a), None) => stack[size] = (l, a),
                    (None, Some(b)) => stack[size] = (r, b),
                    _ => continue,
                }
                size += 1;
                continue;
            }
            for (offset, tri) in ts[node.start..][..node.count].iter().enumerate() {
                let index = node.start + offset;
                if !keep(index) {
                    continue;
                }
                if tri.is_ribbon() {
                    // Project the segment perpendicular to the viewing ray. Its
                    // closest projected point supplies the intercept and depth.
                    let side = d.cross(tri.e1);
                    let len2 = side.dot(side);
                    if len2 == 0. {
                        continue;
                    }
                    let ao = o - tri.a;
                    let u = ao.dot(side.cross(d)) / len2;
                    if !(0. ..=1.).contains(&u) {
                        continue;
                    }
                    let radius = tri.ribbon_radius(u);
                    let v = ao.dot(side) / (len2.sqrt() * radius);
                    let t = (tri.e1 * u - ao).dot(d) / d.dot(d);
                    if v.abs() <= 1. && t > 2. * radius && t < limit {
                        limit = t;
                        hit = Some(Hit { index, t, u, v });
                        if any {
                            return hit;
                        }
                    }
                    continue;
                }
                let p = d.cross(tri.e2);
                let det = tri.e1.dot(p);
                if det.abs() < 1e-14 {
                    continue;
                }
                // Pluecker edge tests, as in triangle.inc. Keep the existing
                // distance and interpolation arithmetic away from the seam.
                let (a, b, c) = (tri.a - o, tri.b - o, tri.c - o);
                let side = |x: V, y: V| (x - y).cross(x + y).dot(d);
                let (x, y, z) = (side(a, b), side(b, c), side(c, a));
                if !((x >= 0. && y >= 0. && z >= 0.) || (x <= 0. && y <= 0. && z <= 0.)) {
                    continue;
                }
                let inv_det = det.recip();
                let q = o - tri.a;
                let u = (q.dot(p) * inv_det).clamp(0., 1.);
                let r = q.cross(tri.e1);
                let v = (d.dot(r) * inv_det).clamp(0., 1. - u);
                let t = tri.e2.dot(r) * inv_det;
                if t > 1e-9 && t < limit {
                    limit = t;
                    hit = Some(Hit { index, t, u, v });
                    if any {
                        return hit;
                    }
                }
            }
        }
        hit
    }
}

// Fast finite ray slabs. Input bound order is unchanged; avoid branching
// independently on sign and overlap for each axis.
impl Bounds {
    #[inline(always)]
    fn slab(self, o: V, inv: V, limit: f64) -> Option<f64> {
        let a = (self.lo - o) * inv;
        let b = (self.hi - o) * inv;
        let min = |x: f64, y: f64| if x < y { x } else { y };
        let max = |x: f64, y: f64| if x > y { x } else { y };
        let near = max(0., max(min(a.0, b.0), max(min(a.1, b.1), min(a.2, b.2))));
        let far = min(limit, min(max(a.0, b.0), min(max(a.1, b.1), max(a.2, b.2))));
        (near <= far).then_some(near)
    }
}
