// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: 2019-2022 Blender Foundation
//! Film dimensions of Cycles' tabulated Sobol sequence. Adapted from
//! scene/tabulated_sobol.cpp, kernel/sample/tabulated_sobol.h and util/hash.h.
fn scramble(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x21f0_aaad);
    x = (x ^ (x >> 15)).wrapping_mul(0xd35a_2d97);
    x ^ (x >> 15) ^ 0xe6fe_3beb
}

/// Preserve four-dimensional point numbering even though the film uses two lanes.
pub fn film_table(total: u32) -> Vec<[f32; 2]> {
    let n = total.clamp(256, 8192).next_power_of_two() as usize;
    let mut table = vec![[0.; 2]; 256 * n];
    let seed = 0x4460_5a73u32;
    for (pattern, points) in table.chunks_mut(n).enumerate() {
        let base = scramble(pattern as u32 ^ seed ^ (seed << 19));
        let random = |i: usize| scramble(base.wrapping_add(i as u32)) as f32 / 4294967808.;
        points[0] = [random(0), random(1)];
        for (level, y_mask) in [0, 1, 1, 7, 1, 19, 21, 127, 1, 259, 261, 1807, 273]
            .into_iter()
            .enumerate()
        {
            let m = 1usize << level;
            if m == n {
                break;
            }
            let bins = (2 * m) as f32;
            for i in 0..m {
                let j = m + i;
                let other =
                    |p: f32, lane| (((p * bins) as u32 ^ 1) as f32 + random(4 * j + lane)) / bins;
                points[j] = [other(points[i][0], 0), other(points[i ^ y_mask][1], 1)];
            }
        }
    }
    table
}
