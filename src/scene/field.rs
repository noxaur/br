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
    let mut grid = Density {
        values: vec![],
        indices: vec![],
        shape,
        shell: m.density.take().map_or_else(Vec::new, |g| g.shell),
        mean: 1.,
        coefficients: vec![],
    };
    let mut maxima = [V::ZERO; 3];
    let mut attrs = vec![[[0.; 4]; 3]; channels as usize];
    let mut sum = V::ZERO;
    for i in 0..n {
        let index = if attrs.is_empty() {
            i
        } else {
            let j = f.number();
            if !integer(j, 0., (size - 1) as f64)
                || grid.indices.last().is_some_and(|&k| j <= k as f64)
            {
                return Err("invalid sparse field index".into());
            }
            grid.indices.push(j as u32);
            for attr in &mut attrs {
                let [x, y, z] = if scalar {
                    [f.number(); 3]
                } else {
                    f.numbers::<3>()
                };
                if f.bad || [x, y, z].iter().any(|v| v.abs() > 1e12) {
                    return Err("invalid field attribute".into());
                }
                *attr = [[x as f32, y as f32, z as f32, 1.]; 3];
            }
            j as usize
        };
        let [x, y, z] = [index % nx, index / nx % ny, index / nx / ny];
        let uvw = V(
            x as f64 / (dims[0] - 1.),
            y as f64 / (dims[1] - 1.),
            z as f64 / (dims[2] - 1.),
        );
        let local = m.min + (m.max - m.min) * uvw;
        let p = transform.map_or(local, |t| t.point(local));
        let out = shader.evaluate(p, ShaderContext::volume(&attrs), [0.; 2], |map, u, v| {
            sampling::sample_uv(pixels, map, [u.into(), v.into()])
        });
        let s = out.base.unwrap();
        let values = [s, s + out.transparent, out.radiance(V::ZERO)];
        for (peak, v) in maxima.iter_mut().zip(values) {
            if v.array().iter().any(|x| !x.is_finite() || *x > 2e12) {
                return Err("invalid field coefficient".into());
            }
            *peak = peak.max(v);
        }
        sum = sum + s;
        grid.coefficients
            .push(values.map(|v| v.array().map(|x| x as f32)));
    }
    // Means are only selection weights. Peaks conservatively flag channels
    // which can emit or scatter, even when most of the domain is vacuum.
    m.scatter = maxima[0];
    m.absorb = maxima[1] - m.scatter;
    m.emission = maxima[2];
    if m.scatter != V::ZERO {
        grid.mean = sum.dot(V::splat(1.)) / (size as f64 * m.scatter.dot(V::splat(1.)));
    }
    m.density = Some(grid);
    Ok(())
}
