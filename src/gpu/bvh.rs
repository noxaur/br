//! Device BVH2 layout shared by Metal and CUDA. Inner references address
//! four-vector nodes. Complemented leaf references pack start:27 and count:4.
use br::Frame;

#[derive(Clone, Copy)]
struct Bounds {
    lo: [f32; 3],
    hi: [f32; 3],
}
impl Bounds {
    const EMPTY: Self = Self {
        lo: [3e38; 3],
        hi: [-3e38; 3],
    };
    fn grow(&mut self, b: Self) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(b.lo[k]);
            self.hi[k] = self.hi[k].max(b.hi[k]);
        }
    }
    fn area(self) -> f32 {
        let [x, y, z] = std::array::from_fn(|k| (self.hi[k] - self.lo[k]).max(0.));
        x * y + y * z + z * x
    }
}
struct Primitive {
    bounds: Bounds,
    center: [f32; 3],
    index: usize,
}
impl Primitive {
    fn new(index: usize, t: &[Frame; 4]) -> Self {
        let mut bounds = Bounds::EMPTY;
        let (mut mag, mut ext) = (0f32, 0f32);
        for k in 0..3 {
            let a = t[0][k];
            let b = t[1][k];
            let range = if t[1][3] == 2.5 {
                let r = t[1][0].max(t[1][1]).max(t[1][2]) * (2. * (100. * t[2][2]).ln()).sqrt();
                [a - r, a + r]
            } else if t[1][3] >= 2. {
                [
                    (a - t[2][0]).min(b - t[2][1]),
                    (a + t[2][0]).max(b + t[2][1]),
                ]
            } else {
                [a.min(b).min(t[2][k]), a.max(b).max(t[2][k])]
            };
            for p in range {
                bounds.lo[k] = bounds.lo[k].min(p);
                bounds.hi[k] = bounds.hi[k].max(p);
                mag = mag.max(p.abs());
            }
            ext = ext.max(bounds.hi[k] - bounds.lo[k]);
        }
        // Cover device slab rounding.
        let pad = 1e-5 * (mag + ext) + 1e-30;
        let center = std::array::from_fn(|k| {
            bounds.lo[k] -= pad;
            bounds.hi[k] += pad;
            let c = 0.5 * (bounds.lo[k] + bounds.hi[k]);
            if c.is_finite() { c } else { 0. }
        });
        Self {
            bounds,
            center,
            index,
        }
    }
}
fn split(items: &mut [Primitive], depth: u32) -> usize {
    let mut centers = Bounds::EMPTY;
    for t in items.iter() {
        centers.grow(Bounds {
            lo: t.center,
            hi: t.center,
        })
    }
    let extent = |k: usize| centers.hi[k] - centers.lo[k];
    let bin = |p: &Primitive, k: usize| {
        (((p.center[k] - centers.lo[k]) * (16. / extent(k))) as usize).min(15)
    };
    let mut best = 3e38;
    let mut choice = None;
    for k in 0..3 {
        if depth >= 32
            || extent(k) <= 0.
            || !extent(k).is_finite()
            || !(16. / extent(k)).is_finite()
        {
            continue;
        }
        let mut bins = [Bounds::EMPTY; 16];
        let mut counts = [0; 16];
        for t in items.iter() {
            let i = bin(t, k);
            bins[i].grow(t.bounds);
            counts[i] += 1;
        }
        let mut right = [0.; 16];
        let mut count = 0;
        let mut acc = Bounds::EMPTY;
        for j in (1..16).rev() {
            acc.grow(bins[j]);
            count += counts[j];
            right[j] = acc.area() * count as f32;
        }
        count = 0;
        acc = Bounds::EMPTY;
        for j in 0..15 {
            acc.grow(bins[j]);
            count += counts[j];
            if count == 0 || count == items.len() {
                continue;
            }
            let cost = acc.area() * count as f32 + right[j + 1];
            if cost < best {
                best = cost;
                choice = Some((k, j));
            }
        }
    }
    if let Some((axis, cut)) = choice {
        let mut mid = 0;
        for i in 0..items.len() {
            if bin(&items[i], axis) <= cut {
                items.swap(mid, i);
                mid += 1;
            }
        }
        return mid;
    }
    // At most 27 median levels after 32 SAH levels fit the device stack.
    let axis = (0..3)
        .max_by(|&a, &b| extent(a).total_cmp(&extent(b)))
        .unwrap();
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| a.center[axis].total_cmp(&b.center[axis]));
    mid
}
fn node(a: Bounds, b: Bounds, l: i32, r: i32) -> [Frame; 4] {
    let pack = |[x, y, z]: [f32; 3], i: i32| [x, y, z, f32::from_bits(i as u32)];
    [pack(a.lo, l), pack(a.hi, r), pack(b.lo, 0), pack(b.hi, 0)]
}
#[derive(Default)]
pub struct Tree {
    pub nodes: Vec<Frame>,
    pub triangles: Vec<Frame>,
    pub depth: u32,
}
impl Tree {
    pub fn new(data: &[[Frame; 4]], cap: usize) -> Self {
        let mut items: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(i, t)| Primitive::new(i, t))
            .collect();
        let mut tree = Self::default();
        let (root, bounds) = tree.build(&mut items, 0, 0, cap);
        if root < 0 {
            tree.nodes.extend(node(bounds, Bounds::EMPTY, root, -1));
        }
        tree.triangles.reserve(items.len() * 3);
        for item in items {
            let [mut a, b, c, _] = data[item.index];
            a[3] = f32::from_bits(item.index as u32);
            tree.triangles.extend([a, b, c]);
        }
        tree
    }
    fn build(
        &mut self,
        items: &mut [Primitive],
        start: usize,
        depth: u32,
        cap: usize,
    ) -> (i32, Bounds) {
        self.depth = self.depth.max(depth);
        if items.len() <= cap {
            let mut bounds = Bounds::EMPTY;
            for p in items.iter() {
                bounds.grow(p.bounds)
            }
            return (!((start << 4 | items.len()) as i32), bounds);
        }
        let mid = split(items, depth);
        let (a, b) = items.split_at_mut(mid);
        let at = self.nodes.len();
        self.nodes.extend([[0.; 4]; 4]);
        let (l, mut left) = self.build(a, start, depth + 1, cap);
        let (r, right) = self.build(b, start + mid, depth + 1, cap);
        self.nodes[at..at + 4].copy_from_slice(&node(left, right, l, r));
        left.grow(right);
        ((at / 4) as i32, left)
    }
}
