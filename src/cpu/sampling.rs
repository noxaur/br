//! Each dimension pair independently shuffles a Sobol net, scrambles the
//! coordinates and applies a per-pixel digital shift.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
fn owen(x: u32, seed: u32) -> u32 {
    let mut x = x.reverse_bits().wrapping_add(seed);
    for factor in [0x6c50b47c, 0xb82f1e52, 0xc7afe638, 0x8d22f6e6] {
        x ^= x.wrapping_mul(factor);
    }
    x.reverse_bits()
}
fn sobol(mut i: u32) -> u32 {
    let mut r = 0;
    let mut v = 1 << 31u32;
    while i != 0 {
        if i & 1 != 0 {
            r ^= v;
        }
        i >>= 1;
        v ^= v >> 1;
    }
    r
}
pub struct Sampler<'a> {
    table: &'a [[f32; 2]],
    pixel_seed: u32,
    key: u64,
    cycles_base: u32,
    mask: u32,
    hashes: [[u64; 4]; 129],
}
impl<'a> Sampler<'a> {
    pub fn new(
        seed: u64,
        x: usize,
        y: usize,
        spp: u32,
        depth: usize,
        cycles_y: usize,
        table: &'a [[f32; 2]],
    ) -> Self {
        let key = mix(seed ^ mix((y as u64) << 32 | x as u64));
        let mut s = Self {
            table,
            pixel_seed: crate::cycles_sampling::pixel_seed(x as u32, cycles_y as u32, seed as u32),
            key,
            cycles_base: crate::cycles_sampling::pixel_base(x, cycles_y, seed as u32, spp),
            mask: spp.max(2).next_power_of_two() - 1,
            hashes: [[0; 4]; 129],
        };
        for d in 0..=depth {
            s.hashes[d] = s.hash(d as u64);
        }
        s
    }
    pub fn tabulated(&self, sample: u32, dimension: u32) -> [f64; 2] {
        crate::cycles_sampling::tabulated(self.table, self.pixel_seed, sample, dimension)
    }
    pub fn cycles(&self, sample: u32, set: u32) -> [f64; 3] {
        crate::cycles_sampling::draw(self.cycles_base.wrapping_add(sample), set)
    }
    fn hash(&self, d: u64) -> [u64; 4] {
        std::array::from_fn(|k| mix(self.key ^ mix(4 * d + k as u64)))
    }
    pub fn get(&self, i: u32, d: usize) -> (f64, f64) {
        self.sample(i, self.hashes[d])
    }
    pub fn light(&self, i: u32, d: u64) -> (f64, f64) {
        self.sample(i, self.hash(d))
    }
    fn sample(&self, i: u32, [p, q, r, s]: [u64; 4]) -> (f64, f64) {
        let j = owen(i, r as u32) & self.mask;
        let a = owen(j.reverse_bits(), (r >> 32) as u32);
        let b = owen(sobol(j), s as u32);
        let unit =
            |x: u32, bits: u64| (((x as u64) << 21) | (bits & 0x1fffff)) as f64 / 9007199254740992.;
        (unit(a ^ p as u32, q), unit(b ^ (q >> 32) as u32, p >> 32))
    }
}
