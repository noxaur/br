//! Evaluate the typed shader graph at lattice sites once for every backend.
//! Attribute triples on sparse sites are in declared grid order. A missing
//! site represents vacuum, including zero source, not a shader invocation.
use super::{Fields, Medium, Result, V, geometry::Transform, integer, sampling};
use crate::{ShaderContext, medium::Density, shader::Builder};

pub(super) fn compile(
    f: &mut Fields,
    m: &mut Medium,
    mut graph: Builder,
    transform: Option<Transform>,
    pixels: &[[f32; 3]],
) -> Result<()> {
    if m.density.as_ref().is_some_and(|g| g.shell.is_empty())
        || !m.planes.is_empty()
        || (m.max - m.min).smallest() < 1e-20
    {
        return Err("invalid field domain".into());
    }
    let dims = f.numbers::<3>();
    if !dims.iter().all(|&n| integer(n, 2., 1024.)) {
        return Err("invalid field shape".into());
    }
    let shape = dims.map(|n| n as usize);
    let [nx, ny, _] = shape;
    let size = shape.iter().product::<usize>();
    // Reuse the program's three nonnegative, unbounded RGB outputs.
    for slot in ["diffuse_weight", "transparent_weight", "emission_color"] {
        graph.bind(slot, f.word(), false)?;
    }
    let phase = if f.flag("fournier_forand") {
        Some((
            2,
            graph.scalar_register(f.word())?,
            graph.scalar_register(f.word())?,
        ))
    } else if f.flag("mie_hg") {
        Some((0, graph.scalar_register(f.word())?, 0))
    } else if f.flag("mie_draine") {
        Some((1, graph.scalar_register(f.word())?, 0))
    } else {
        None
    };
    let shader = graph.finish()?;
    let [channels, count] = f.numbers();
    if !integer(channels, 0., 8.)
        || !integer(count, 0., size as f64)
        || (channels == 0.) != (count == 0.)
    {
        return Err("invalid field layout".into());
    }
    if !shader.volume_inputs(channels as usize) {
        return Err("invalid volume graph input".into());
    }
    let scalar = channels == 1. && f.flag("scalar");
    let n = if count == 0. { size } else { count as usize };
    if n > 4_194_304 {
        return Err("too many field samples".into());
    }
    // A nonlinear shader can vanish at every original site yet be nonzero
    // between them. Interpolate the inputs before evaluating subvoxel sites.
    // Keep a bounded refinement budget and preserve the original sparse
    // representation when the lattice already exceeds that budget.
    let factor = if channels == 0. {
        1
    } else {
        [32, 16, 8, 4, 2]
            .into_iter()
            .find(|&k| {
                let fine = shape.map(|n| (n - 1) * k + 1);
                fine.iter().all(|&n| n <= 1024) && fine.iter().product::<usize>() <= 524_288
            })
            .unwrap_or(1)
    };
    let mut raw = Vec::new();
    let mut original = Vec::new();
    let fine = shape.map(|n| (n - 1) * factor + 1);
    let mut grid = Density {
        values: vec![],
        indices: vec![],
        shape: fine,
        partitioned: m.density.as_ref().is_some_and(|g| g.partitioned),
        shell: m.density.take().map_or_else(Vec::new, |g| g.shell),
        mean: 1.,
        coefficients: vec![],
    };
    let mut maxima = [V::ZERO; 3];
    let mut attrs = vec![[[0.; 4]; 3]; channels as usize];
    let mut sum = V::ZERO;
    for _ in 0..count as usize {
        let j = f.number();
        if !integer(j, 0., (size - 1) as f64) || original.last().is_some_and(|&k| j <= k as f64) {
            return Err("invalid sparse field index".into());
        }
        original.push(j as u32);
        for _ in 0..channels as usize {
            let value = if scalar {
                [f.number(); 3]
            } else {
                f.numbers::<3>()
            };
            if f.bad || value.iter().any(|v| v.abs() > 1e12) {
                return Err("invalid field attribute".into());
            }
            raw.push(value.map(|x| x as f32));
        }
    }
    let [fx, fy, _] = fine;
    let total = fine.iter().product::<usize>();
    let sites = if factor == 1 { n } else { total };
    for i in 0..sites {
        let mut coverage = 1.;
        let index = if attrs.is_empty() {
            i
        } else if factor == 1 {
            for (a, &[x, y, z]) in attrs.iter_mut().zip(&raw[i * channels as usize..]) {
                *a = [[x, y, z, 1.]; 3];
            }
            original[i] as usize
        } else {
            attrs.fill([[0.; 4]; 3]);
            coverage = 0.;
            let coords = [i % fx, i / fx % fy, i / fx / fy];
            let [x, y, z] = coords.map(|j| j / factor);
            let frac = coords.map(|j| (j % factor) as f32 / factor as f32);
            for corner in 0..8 {
                let [dx, dy, dz] = [corner & 1, (corner >> 1) & 1, corner >> 2];
                let weight = [dx, dy, dz]
                    .into_iter()
                    .zip(frac)
                    .map(|(side, t)| if side == 0 { 1. - t } else { t })
                    .product::<f32>();
                if weight == 0. {
                    continue;
                }
                let j = x + dx + nx * (y + dy + ny * (z + dz));
                let Ok(site) = original.binary_search(&(j as u32)) else {
                    continue;
                };
                coverage += weight;
                for (a, v) in attrs.iter_mut().zip(&raw[site * channels as usize..]) {
                    for (lane, c) in v.iter().enumerate() {
                        a[0][lane] += weight * c;
                    }
                }
            }
            if coverage == 0. {
                continue;
            }
            i
        };
        if !attrs.is_empty() {
            grid.indices.push(index as u32);
        }
        let [x, y, z] = [index % fx, index / fx % fy, index / fx / fy];
        let uvw = V(
            x as f64 / ((fine[0] - 1) as f64),
            y as f64 / ((fine[1] - 1) as f64),
            z as f64 / ((fine[2] - 1) as f64),
        );
        let local = m.min + (m.max - m.min) * uvw;
        let p = transform.map_or(local, |t| t.point(local));
        let evaluate = |inputs| {
            let ctx = ShaderContext::volume(inputs);
            let regs = shader.evaluate_values(p, ctx, [0.; 2], |map, u, v| {
                sampling::sample_uv(pixels, map, [u.into(), v.into()])
            });
            let out = shader.resolve(&regs, ctx, 0., false, false);
            let mut scatter = out.base.unwrap();
            let mut params = V::ZERO;
            if let Some((kind, a, b)) = phase {
                let first = f64::from(regs[a as usize]);
                if kind == 2 {
                    params = V(
                        first.clamp(1.001, 1e6),
                        f64::from(regs[b as usize]).abs().min(0.499),
                        -1.,
                    );
                } else {
                    let (g, alpha, share) = mie(first.max(0.), kind == 1);
                    scatter = scatter * share;
                    params = V(g.clamp(-0.999, 0.999), alpha, 1.);
                }
            }
            (
                [scatter, scatter + out.transparent, out.radiance(V::ZERO)],
                params,
            )
        };
        let (mut values, params) = evaluate(&attrs);
        if coverage < 1. {
            // Inactive sites are vacuum, including the constant part of a shader.
            let (empty, _) = evaluate(&[]);
            for (v, base) in values.iter_mut().zip(empty) {
                *v = (*v - base * f64::from(1. - coverage)).max(V::ZERO);
            }
            values[1] = values[1].max(values[0]);
        }
        for (peak, v) in maxima.iter_mut().zip(values) {
            if v.array().iter().any(|x| !x.is_finite() || *x > 2e12) {
                return Err("invalid field coefficient".into());
            }
            *peak = peak.max(v);
        }
        sum = sum + values[0];
        // Weight by scattering to avoid pulling parameters towards zero
        // near the vacuum border. The signed weight selects the phase family.
        let weighted = params * values[0].largest();
        grid.coefficients
            .push([values[0], values[1], values[2], weighted].map(|v| v.array().map(|x| x as f32)));
    }
    // Means are only selection weights. Peaks conservatively flag channels
    // which can emit or scatter, even when most of the domain is vacuum.
    m.scatter = maxima[0];
    m.absorb = maxima[1] - m.scatter;
    m.emission = maxima[2];
    if m.scatter != V::ZERO {
        grid.mean = sum.dot(V::splat(1.)) / (total as f64 * m.scatter.dot(V::splat(1.)));
    }
    m.density = Some(grid);
    Ok(())
}

// Cycles volume_util.h, phase_mie_fitted_parameters (Blender Foundation,
// Apache-2.0). Evaluate each fitted lobe at the same site as its density.
fn mie(d: f64, draine: bool) -> (f64, f64, f64) {
    let (hg, g, alpha, weight) = if d <= f64::from(0.1_f32) {
        (
            13.8 * d * d,
            1.1456 * d * (9.29044 * d).sin(),
            250.,
            0.252977 - 312.983 * d.powf(4.3),
        )
    } else if d < 1.5 {
        let x = d.ln();
        let a = (x - 0.238604) * (x + 1.00667) / (0.507522 - 0.15677 * x);
        (
            0.862 - 0.143 * x * x,
            0.379685 * (1.19692 * a.cos() + 1.37932 * x + 0.0625835).cos() + 0.344213,
            250.,
            0.146209 * (3.38707 * x + 2.11193).cos() + 0.316072 + 0.0778917 * x,
        )
    } else if d < 5. {
        let x = d.ln();
        (
            0.0604931 * x.ln() + 0.940256,
            0.500411 - 0.081287 / (-2. * x + x.tan() + 1.27551),
            7.30354 * x + 6.31675,
            0.026914 * (x - (5.68947 * (x.ln() - 0.0292149)).cos()) + 0.3764,
        )
    } else {
        (
            (-0.0990567 / (d - 1.67154)).exp(),
            (-2.20679 / (d + 3.91029) - 0.428934).exp(),
            (3.62489 - 8.29288 / (d + 5.52825)).exp(),
            (-0.599085 / (d - 0.641583) - 0.665888).exp(),
        )
    };
    if draine {
        (g, alpha, weight)
    } else {
        (hg, 0., 1. - weight)
    }
}
