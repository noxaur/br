use super::{
    DMat4, DVec3, Parser, Result, Value, Warnings, color, scalar, textures::input, triple,
};

pub(super) fn volume(id: Value<'_>) -> Option<Value<'_>> {
    let output = super::shader_output(id, "ShaderNodeOutputMaterial")?;
    input(output, "Volume")
}
fn second(n: Value<'_>) -> Option<DVec3> {
    let s = n.list("inputs.first").nth(1)?;
    if s.link("link").is_some() {
        return None;
    }
    Some(DVec3::from_array(
        s.link("default_value")?.floats("value").ok()?,
    ))
}
fn generated(n: Value<'_>) -> bool {
    n.list("inputs.first")
        .next()
        .and_then(|v| v.link("link"))
        .is_some_and(|l| {
            l.link("fromnode")
                .is_some_and(|n| n.text("idname") == "ShaderNodeTexCoord")
                && l.link("fromsock")
                    .is_some_and(|s| s.text("name") == "Generated")
        })
}
fn remap(n: Value<'_>) -> Option<(f64, String)> {
    if n.text("idname") != "ShaderNodeMapRange" || n.int("custom1") == 0 {
        return None;
    }
    let [a, b, c, d] = ["From Min", "From Max", "To Min", "To Max"].map(|k| scalar(n, k, 0.));
    let peak = c.max(d);
    if peak <= 0. || c.min(d) < 0. || a == b {
        return None;
    }
    Some((peak, format!("{a} {b} {} {}", c / peak, d / peak)))
}
fn density(root: Value<'_>) -> Option<(f64, String)> {
    let mut noise = None;
    let mut radius = "0 0 0 0 1 1 1".to_owned();
    let mut peak = 1.;
    let terms = if root.text("idname") == "ShaderNodeMath" && root.int("custom1") == 2 {
        let mut terms = vec![];
        for s in root.list("inputs.first").take(2) {
            terms.push(s.link("link")?.link("fromnode")?);
        }
        terms
    } else {
        vec![root]
    };
    for n in terms {
        let (weight, map) = remap(n)?;
        peak *= weight;
        let v = input(n, "Value")?;
        match v.text("idname") {
            "ShaderNodeTexNoise" => {
                let scale = if generated(v) {
                    DVec3::ONE
                } else {
                    let mul = input(v, "Vector")?;
                    if mul.text("idname") != "ShaderNodeVectorMath"
                        || mul.int("custom1") != 2
                        || !generated(mul)
                    {
                        return None;
                    }
                    second(mul)?
                } * scalar(v, "Scale", 5.);
                let [detail, rough, dist] =
                    ["Detail", "Roughness", "Distortion"].map(|k| scalar(v, k, 0.));
                if scalar(v, "Lacunarity", 2.) != 2. {
                    return None;
                }
                noise = Some(format!("{} {detail} {rough} {dist} {map}", triple(scale)));
            }
            "ShaderNodeVectorMath" if v.int("custom1") == 8 && generated(v) => {
                radius = format!("{} {map}", triple(second(v)?))
            }
            _ => return None,
        }
    }
    Some((peak, format!(" noise_density {} {radius}", noise?)))
}
pub(super) fn place(
    p: &mut Parser,
    id: Value<'_>,
    positions: &[DVec3],
    matrix: DMat4,
    warnings: &mut Warnings,
) -> Result<()> {
    let Some(n) = volume(id) else { return Ok(()) };
    if positions.is_empty() {
        return Ok(());
    }
    let lo = positions
        .iter()
        .copied()
        .fold(DVec3::splat(f64::INFINITY), DVec3::min);
    let hi = positions
        .iter()
        .copied()
        .fold(DVec3::splat(f64::NEG_INFINITY), DVec3::max);
    if positions.len() != 8 || positions.iter().any(|v| !(v.cmpeq(lo) | v.cmpeq(hi)).all()) {
        warnings.insert("non-box volume needs mesh boundary evaluation");
        return Ok(());
    }
    let (strength, field) = if let Some(source) = input(n, "Density") {
        let Some(result) = density(source) else {
            warnings.insert("unsupported procedural volume field");
            return Ok(());
        };
        result
    } else {
        (scalar(n, "Density", 1.), String::new())
    };
    let rgb = color(n, "Color").unwrap_or(DVec3::ONE);
    let (s, a, g, alpha) = match n.text("idname") {
        "ShaderNodeVolumeScatter" => (
            rgb * strength,
            DVec3::ZERO,
            scalar(n, "Anisotropy", 0.).clamp(-0.999, 0.999),
            if n.int("custom1") == 2 {
                scalar(n, "Alpha", 0.)
            } else {
                0.
            },
        ),
        "ShaderNodeVolumeAbsorption" => (DVec3::ZERO, (DVec3::ONE - rgb) * strength, 0., 0.),
        _ => {
            warnings.insert("unsupported volume closure");
            return Ok(());
        }
    };
    let (min, max, transform) = if matrix.x_axis.y == 0.
        && matrix.x_axis.z == 0.
        && matrix.y_axis.x == 0.
        && matrix.y_axis.z == 0.
        && matrix.z_axis.x == 0.
        && matrix.z_axis.y == 0.
        && matrix.x_axis.x > 0.
        && matrix.y_axis.y > 0.
        && matrix.z_axis.z > 0.
    {
        (
            matrix.transform_point3(lo),
            matrix.transform_point3(hi),
            String::new(),
        )
    } else if field.is_empty() {
        let rows = matrix.transpose().to_cols_array();
        (
            lo,
            hi,
            format!(
                " transform {}",
                rows[..12]
                    .iter()
                    .map(f64::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
        )
    } else {
        warnings.insert("rotated procedural volume needs Blender evaluation");
        return Ok(());
    };
    p.record(
        &format!(
            "medium {} {} {} {} {g} {alpha}{field}{transform}",
            triple(min),
            triple(max),
            triple(s),
            triple(a)
        ),
        1,
    )
}
