//! Blender 3D fBM shared by surface textures and volume density.
pub(crate) fn hash3([i, j, k]: [i32; 3]) -> u32 {
    // Jenkins lookup3 finalizer at the integer lattice point.
    let seed = 0xdeadbeefu32 + 25;
    let [mut a, mut b, mut c] = [i, j, k].map(|v| seed.wrapping_add(v as u32));
    let step = |x: u32, y: u32, n| (x ^ y).wrapping_sub(y.rotate_left(n));
    c = step(c, b, 14);
    a = step(a, c, 11);
    b = step(b, a, 25);
    c = step(c, b, 16);
    a = step(a, c, 4);
    b = step(b, a, 14);
    step(c, b, 24)
}

fn gradient(point: [i32; 3], [x, y, z]: [f32; 3]) -> f32 {
    let h = hash3(point) & 15;
    let u = if h < 8 { x } else { y };
    let v = match h {
        0..=3 => y,
        12 | 14 => x,
        _ => z,
    };
    (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
}
pub(crate) fn perlin(p: [f32; 3]) -> f32 {
    let p = p.map(|x| x % 100000. + if x.abs() >= 1000000. { 0.5 } else { 0. });
    let base = p.map(|v| v.floor() as i32);
    let frac = p.map(|x| x - x.floor());
    let fade = frac.map(|t| t * t * t * (t * (t * 6. - 15.) + 10.));
    let mut sum = 0.;
    for i in 0..8 {
        let offset: [i32; 3] = std::array::from_fn(|k| (i >> k) & 1);
        let mut weight = 1.;
        for k in 0..3 {
            weight *= if offset[k] == 1 {
                fade[k]
            } else {
                1. - fade[k]
            };
        }
        sum += weight
            * gradient(
                std::array::from_fn(|k| base[k] + offset[k]),
                std::array::from_fn(|k| frac[k] - offset[k] as f32),
            );
    }
    0.982 * sum
}
pub fn noise(mut p: [f32; 3], factor: f32, detail: f32, roughness: f32) -> f32 {
    let (mut sum, mut weight, mut amplitude) = (0., 0., 1.);
    for _ in 0..=detail as u32 {
        sum += amplitude * perlin(p);
        weight += amplitude;
        amplitude *= roughness;
        p = p.map(|x| x * 2.);
    }
    let base = factor * sum / weight;
    let fraction = detail.fract();
    if fraction == 0. {
        return base;
    }
    let next = factor * (sum + amplitude * perlin(p)) / (weight + amplitude);
    base + fraction * (next - base)
}

pub fn distorted(mut q: [f32; 3], detail: f32, rough: f32, distortion: f32) -> f32 {
    // Cycles random_float3_offset seeds 0..2: 100 + 100 * hash_float2_to_float(seed, axis).
    const OFFSETS: [[f32; 3]; 3] = [
        [186.03128, 114.955956, 154.44751],
        [199.84, 162.2926, 154.04823],
        [111.63384, 157.36938, 199.0881],
    ];
    if distortion != 0. {
        q = std::array::from_fn(|axis| {
            let sample = std::array::from_fn(|k| q[k] + OFFSETS[axis][k]);
            q[axis] + distortion * perlin(sample)
        });
    }
    0.5 * noise(q, 1., detail, rough) + 0.5
}
