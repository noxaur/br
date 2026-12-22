//! Direct import of saved Blender data. Evaluate supported modifiers, animation
//! and node graphs without running Blender or embedded scripts.
pub(super) mod animation;
mod curves;
mod deform;
mod dna;
mod graph;
mod mesh;
mod textures;
mod volume;
use super::{Parser, Result, Scene, V};
use dna::{Dna, Value};
use glam::{DMat4, DQuat, DVec3};
use serde_json::json;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    path::Path,
};
use textures::Binding;

fn cycles(scene: Value<'_>) -> HashMap<&str, f64> {
    properties(scene, "cycles")
}
fn properties<'a>(scene: Value<'a>, name: &str) -> HashMap<&'a str, f64> {
    let mut settings = HashMap::new();
    for path in ["id.properties", "id.system_properties"] {
        if let Some(group) = scene
            .link(path)
            .and_then(|id| id.list("data.group.first").find(|p| p.text("name") == name))
        {
            for p in group.list("data.group.first") {
                let value = match p.int("type") {
                    1 | 10 => p.int("data.val") as f64,
                    2 => p.float("data.val"),
                    _ => continue,
                };
                settings.insert(p.text("name"), value);
            }
        }
    }
    settings
}
pub(crate) fn info(path: &Path) -> Result<String> {
    let bytes = dna::read(path)?;
    let file = Dna::parse(&bytes)?;
    let scene = file.scene()?;
    let settings = cycles(scene);
    let get = |key, default| settings.get(key).copied().unwrap_or(default);
    let scale = i64::from(scene.int("r.size"));
    let dim = |k| (i64::from(scene.int(k)) * scale / 100).max(1);
    let report = json!({
        "scene": scene.text("id.name").get(2..).unwrap_or(""),
        "frame": scene.int("r.cfra"),
        "render": {
            "width": dim("r.xsch"),
            "height": dim("r.ysch"),
            "spp": get("samples", 4096.) as i64,
            "depth": (get("max_bounces", 12.) as i64).saturating_add(1),
            "seed": get("seed", 0.) as i64,
            "adaptive": (get("use_adaptive_sampling", 1.) != 0.).then(|| get("adaptive_threshold", 0.01)),
            "denoise": get("use_denoising", 1.) != 0.,
            "transparent": scene.int("r.alphamode") == 1
        },
        "display": {
            "view": scene.text("view_settings.view_transform"),
            "device": scene.text("display_settings.display_device"),
            "look": scene.text("view_settings.look"),
            "gamma": scene.float("view_settings.gamma"),
            "exposure": scene.float("view_settings.exposure")
        }
    });
    Ok(report.to_string())
}

// Cycles omits unchanged properties from the file. Use the Blender 5.3 defaults
// for those fields, and keep the same range checks as manual scene records.
fn integrator(p: &mut Parser, scene: Value<'_>) -> Result<()> {
    let props = cycles(scene);
    let get = |key, default| props.get(key).copied().unwrap_or(default);
    let filter = match get("pixel_filter_type", 2.) as i32 {
        0 => None,
        1 => Some("gaussian"),
        _ => Some("blackman_harris"),
    };
    if let Some(kind) = filter {
        p.record(
            &format!(
                "pixel_filter {kind} {}",
                get("filter_width", 1.5).clamp(0.01, 10.)
            ),
            1,
        )?;
    }
    for line in [
        format!("film_exposure {}", get("film_exposure", 1.)),
        format!("transparent_bounces {}", get("transparent_max_bounces", 8.)),
        format!(
            "surface_bounces {} {} {}",
            get("diffuse_bounces", 4.),
            get("glossy_bounces", 4.),
            get("transmission_bounces", 12.)
        ),
        format!("filter_glossy {}", get("blur_glossy", 1.)),
        format!("volume_bounces {}", get("volume_bounces", 0.)),
        format!(
            "hit_clamp {} {}",
            get("sample_clamp_direct", 0.),
            get("sample_clamp_indirect", 10.)
        ),
    ] {
        p.record(&line, 1)?;
    }
    let reflect = get("caustics_reflective", 1.);
    let refract = get("caustics_refractive", 1.);
    if reflect == 0. || refract == 0. {
        p.record(&format!("glass_caustics {reflect} {refract}"), 1)?;
    }
    Ok(())
}

fn transform_at(
    ob: Value<'_>,
    depth: u32,
    actions: &animation::Actions,
    time: f64,
) -> Result<DMat4> {
    if depth > 64 {
        return Err("cyclic or excessive Blender parent hierarchy".into());
    }
    let vec = |key| actions.values(ob, key, time).map(DVec3::from_array);
    let rotation = match ob.int("rotmode") {
        0 => {
            let [w, x, y, z] = actions.values(ob, "quat", time)?;
            let [a, b, c, d] = ob.floats("dquat")?;
            DQuat::from_xyzw(b, c, d, a).normalize() * DQuat::from_xyzw(x, y, z, w).normalize()
        }
        -1 => DQuat::from_axis_angle(vec("rotAxis")?.normalize(), ob.float("rotAngle")),
        mode => {
            let [a, b, c] = match mode {
                1 => [0, 1, 2],
                2 => [0, 2, 1],
                3 => [1, 0, 2],
                4 => [1, 2, 0],
                5 => [2, 0, 1],
                6 => [2, 1, 0],
                _ => return Err("invalid rotation mode".into()),
            };
            let euler = |r: DVec3| {
                let axis =
                    |i: usize| DQuat::from_axis_angle([DVec3::X, DVec3::Y, DVec3::Z][i], r[i]);
                axis(c) * axis(b) * axis(a)
            };
            euler(vec("drot")?) * euler(vec("rot")?)
        }
    };
    let local = DMat4::from_scale_rotation_translation(
        vec("size")? * vec("dscale")?,
        rotation,
        vec("loc")? + vec("dloc")?,
    );
    let m = if let Some(parent) = ob.link("parent") {
        transform_at(parent, depth + 1, actions, time)?
            * DMat4::from_cols_array(&ob.floats("parentinv")?)
            * local
    } else {
        local
    };
    if !m.is_finite() {
        return Err("invalid Blender object transform".into());
    }
    Ok(m)
}

fn triple(v: DVec3) -> String {
    format!("{} {} {}", v.x, v.y, v.z)
}
fn camera(
    p: &mut Parser,
    scene: Value<'_>,
    actions: &animation::Actions,
    motion: &mut animation::Motion,
) -> Result<()> {
    let ob = scene.link("camera").ok_or("no active Blender camera")?;
    let cam = ob
        .link("data")
        .filter(|v| v.kind == "Camera")
        .ok_or("missing camera data")?;
    let m = transform_at(ob, 0, actions, actions.frame)?;
    actions.track(motion, ob, m, 0..0, true)?;
    let eye = m.w_axis.truncate();
    let forward = -m.z_axis.truncate().normalize();
    let up = m.y_axis.truncate().normalize();
    let pixel = scene.float("r.xasp") / scene.float("r.yasp");
    let aspect = scene.int("r.xsch") as f64 * pixel / scene.int("r.ysch") as f64;
    let fit = cam.int("sensor_fit");
    let horizontal = fit == 1 || (fit == 0 && aspect >= 1.);
    let sensor = cam.float(if fit == 2 { "sensor_y" } else { "sensor_x" });
    let divisor = if horizontal { aspect } else { 1. };
    let fov = 2.
        * (sensor / (2. * cam.float("lens") * divisor))
            .atan()
            .to_degrees();
    let sx = cam.float("shiftx") * divisor / aspect;
    let sy = cam.float("shifty") * divisor;
    p.record(
        &format!(
            "camera {} {} {} {fov} shift {sx} {sy}",
            triple(eye),
            triple(eye + forward),
            triple(up)
        ),
        1,
    )?;
    match cam.int("type") {
        0 => (),
        1 => p.record(
            &format!("orthographic {}", cam.float("ortho_scale") / divisor),
            1,
        )?,
        _ => return Err("native import supports perspective and orthographic cameras".into()),
    }
    for (key, value) in [
        ("clip_start", cam.float("clipsta")),
        ("clip_end", cam.float("clipend")),
        ("pixel_aspect", pixel),
    ] {
        p.record(&format!("{key} {value}"), 1)?;
    }
    if cam.int("dof.flag") & 1 != 0 && cam.int("type") == 0 {
        let focus = if let Some(target) = cam.link("dof.focus_object") {
            (transform_at(target, 0, actions, actions.frame)?
                .w_axis
                .truncate()
                - eye)
                .dot(forward)
                .abs()
        } else {
            cam.float("dof.focus_distance")
        };
        let radius = cam.float("lens") / (2000. * cam.float("dof.aperture_fstop"));
        p.record(
            &format!(
                "lens {radius} {focus} aperture {} {} {}",
                cam.int("dof.aperture_blades"),
                cam.float("dof.aperture_rotation"),
                cam.float("dof.aperture_ratio")
            ),
            1,
        )?;
    }
    Ok(())
}

fn light(p: &mut Parser, ob: Value<'_>, l: Value<'_>, m: DMat4) -> Result<()> {
    let pos = triple(m.w_axis.truncate());
    let [x, y, z] = [m.x_axis, m.y_axis, m.z_axis].map(|v| v.truncate());
    let power = DVec3::new(l.float("r"), l.float("g"), l.float("b"))
        * l.float("energy_new")
        * l.float("exposure").exp2();
    let point = triple(power / (4. * std::f64::consts::PI));
    let radius = if l.float("radius") > 0. {
        format!(" radius {}", l.float("radius"))
    } else {
        String::new()
    };
    let mut line = match l.int("type") {
        0 => format!("point {pos} {point}{radius}"),
        1 => format!(
            "sun {} {} {}",
            triple(z.normalize()),
            l.float("sun_angle").min(std::f64::consts::PI),
            triple(power)
        ),
        2 => format!(
            "spot {pos} {} {} {} {} {} {point}{radius}",
            triple(x),
            triple(y),
            triple(-z),
            l.float("spotsize").to_degrees().min(180.),
            l.float("spotblend")
        ),
        4 => {
            let shape = l.int("area_shape");
            let kind = if shape >= 4 { "ellipse" } else { "area" };
            let u = x * l.float("area_size") * m.determinant().signum();
            let v = y * l.float(if matches!(shape, 1 | 5) {
                "area_sizey"
            } else {
                "area_size"
            });
            let spread = l.float("area_spread");
            let suffix = if spread < std::f64::consts::PI - 1e-6 {
                format!(" spread {spread}")
            } else {
                String::new()
            };
            format!(
                "{kind} {pos} {} {} {}{suffix}",
                triple(u),
                triple(v),
                triple(power)
            )
        }
        _ => return Err("unknown native Blender lamp".into()),
    };
    let hidden = ob.int("restrictflag");
    if l.int("type") == 1 && hidden & 8 != 0 {
        line.push_str(" nocamera");
    }
    for (bit, flag) in [
        (16, " nodiffuse"),
        (32, " noglossy"),
        (64, " notransmission"),
        (128, " novolume"),
    ] {
        if hidden & bit != 0 {
            line.push_str(flag);
        }
    }
    p.record(&line, 1)
}

fn socket<'a>(node: Value<'a>, name: &str) -> Option<Value<'a>> {
    node.list("inputs.first")
        .find(|v| v.text("name") == name)?
        .link("default_value")
}
fn color(node: Value<'_>, name: &str) -> Option<DVec3> {
    socket(node, name)?
        .floats("value")
        .ok()
        .map(DVec3::from_array)
}
fn scalar(node: Value<'_>, name: &str, default: f64) -> f64 {
    socket(node, name).map_or(default, |v| v.float("value"))
}
fn shader_output<'a>(id: Value<'a>, kind: &str) -> Option<Value<'a>> {
    const NODE_DO_OUTPUT: i32 = 1 << 6;
    const ALL: i32 = 0;
    const CYCLES: i32 = 2;
    id.link("nodetree")?
        .list("nodes.first")
        .filter(|n| n.text("idname") == kind && matches!(n.int("custom1"), ALL | CYCLES))
        .max_by_key(|n| {
            (
                n.int("custom1") == CYCLES,
                n.int("flag") & NODE_DO_OUTPUT != 0,
            )
        })
}

fn surface<'a>(id: Value<'a>, output: &str) -> Option<Value<'a>> {
    textures::input(shader_output(id, output)?, "Surface")
}
type Warnings = BTreeSet<&'static str>;
fn material<'a>(
    p: &mut Parser,
    id: Value<'a>,
    assets: &mut textures::Assets<'a>,
    warnings: &mut Warnings,
) -> Result<Binding> {
    let index = p.scene.materials.len();
    let mut bind = Binding {
        index,
        ..Default::default()
    };
    let mut base = DVec3::new(id.float("r"), id.float("g"), id.float("b"));
    let mut suffix = String::new();
    let mut emission = DVec3::ZERO;
    if let Some(node) = surface(id, "ShaderNodeOutputMaterial") {
        if matches!(
            node.text("idname"),
            "ShaderNodeBsdfPrincipled"
                | "ShaderNodeBsdfMetallic"
                | "ShaderNodeMixShader"
                | "ShaderNodeBsdfGlass"
                | "ShaderNodeBsdfTransparent"
                | "ShaderNodeBsdfTranslucent"
        ) {
            match graph::compile(p, id, node, assets, warnings) {
                Ok(binding) => return Ok(binding),
                Err(reason) => {
                    eprintln!("br: {}: {reason}", id.text("id.name"));
                    warnings.insert("unsupported shader graphs use simplified materials");
                }
            }
        }
        if !matches!(
            node.text("idname"),
            "ShaderNodeBsdfRayPortal" | "ShaderNodeEmission"
        ) && node.list("inputs.first").any(|s| s.link("link").is_some())
        {
            warnings.insert("unsupported shader links use socket defaults");
        }
        match node.text("idname") {
            "ShaderNodeBsdfPrincipled" => {
                textures::principled(assets, node, &mut bind, warnings)?;
                base = color(node, "Base Color").unwrap_or(base);
                suffix = format!(
                    " principled {} {} multiscatter",
                    scalar(node, "Metallic", 0.),
                    scalar(node, "Roughness", 0.5)
                );
                emission = color(node, "Emission Color").unwrap_or_default()
                    * scalar(node, "Emission Strength", 0.);
            }
            "ShaderNodeEmission" => {
                base = DVec3::ZERO;
                if let Some(image) = textures::emission(assets, node, &mut bind, warnings)? {
                    suffix = image;
                } else {
                    if textures::input(node, "Color").is_some()
                        || textures::input(node, "Strength").is_some()
                    {
                        warnings.insert("unsupported emission links use socket defaults");
                    }
                    emission =
                        color(node, "Color").unwrap_or_default() * scalar(node, "Strength", 1.);
                }
            }
            "ShaderNodeBsdfRayPortal" => {
                let offset = textures::input(node, "Position")
                    .filter(|v| v.text("idname") == "ShaderNodeVectorMath" && v.int("custom1") == 0)
                    .filter(|v| {
                        v.list("inputs.first")
                            .next()
                            .and_then(|s| s.link("link"))
                            .is_some_and(|l| {
                                l.link("fromnode")
                                    .is_some_and(|n| n.text("idname") == "ShaderNodeNewGeometry")
                                    && l.link("fromsock")
                                        .is_some_and(|s| s.text("name") == "Position")
                            })
                    })
                    .and_then(|v| v.list("inputs.first").nth(1))
                    .and_then(|v| v.link("default_value"))
                    .and_then(|v| v.floats("value").ok())
                    .map(DVec3::from_array);
                if let Some(offset) = offset
                    && color(node, "Direction") == Some(DVec3::ZERO)
                    && textures::input(node, "Direction").is_none()
                {
                    base = color(node, "Color").unwrap_or(DVec3::ONE);
                    suffix = format!(" portal {}", triple(offset));
                } else {
                    warnings.insert("unhandled portal direction or position");
                }
            }
            "ShaderNodeBsdfGlass" => {
                base = color(node, "Color").unwrap_or(base);
                suffix = format!(
                    " glass {} roughness {}",
                    scalar(node, "IOR", 1.45),
                    scalar(node, "Roughness", 0.)
                );
            }
            "ShaderNodeBsdfMetallic" => {
                base = color(node, "Base Color").unwrap_or(base);
                suffix = format!(
                    " principled 1 {} multiscatter",
                    scalar(node, "Roughness", 0.5)
                );
            }
            "ShaderNodeBsdfDiffuse" => base = color(node, "Color").unwrap_or(base),
            _ => {
                warnings.insert("unsupported surface shaders use viewport colors");
            }
        }
    } else if id.link("nodetree").is_some() {
        if volume::volume(id).is_none() {
            warnings.insert("disconnected surfaces omitted");
        }
        bind.skip = true;
    }
    if emission != DVec3::ZERO {
        suffix.push_str(&format!(" emission {}", triple(emission)));
        if cycles(id).get("emission_sampling") == Some(&0.) {
            suffix.push_str(" nomis");
        }
    }
    p.record(
        &format!(
            "mat m{index} {}{suffix}",
            triple(base.clamp(DVec3::ZERO, DVec3::ONE))
        ),
        1,
    )?;
    Ok(bind)
}

fn compositor(scene: Value<'_>, warnings: &mut Warnings) -> Option<crate::FogGlow> {
    const R_DOCOMP: i32 = 1 << 6;
    if scene.int("r.scemode") & R_DOCOMP == 0 {
        return None;
    }
    let tree = scene.link("compositing_node_group")?;
    let parse = || {
        let out = tree
            .list("nodes.first")
            .find(|v| v.text("idname") == "NodeGroupOutput")?;
        fn image(node: Value<'_>) -> Option<Value<'_>> {
            node.list("inputs.first")
                .find(|v| v.text("name") == "Image")?
                .link("link")
        }
        let link = image(out)?;
        let glare = link.link("fromnode")?;
        let layers = image(glare)?;
        if glare.text("idname") != "CompositorNodeGlare"
            || link.link("fromsock")?.text("name") != "Image"
            || layers.link("fromnode")?.text("idname") != "CompositorNodeRLayers"
            || layers.link("fromsock")?.text("name") != "Image"
            || glare
                .list("inputs.first")
                .skip(1)
                .any(|s| s.link("link").is_some())
            || socket(glare, "Type")?.int("value") != 1
            || socket(glare, "Quality")?.int("value") != 0
            || socket(glare, "Clamp")?.int("value") != 0
            || scalar(glare, "Saturation", 1.) != 1.
        {
            return None;
        }
        let val = |key| scalar(glare, key, 0.).max(0.) as f32;
        Some(crate::FogGlow {
            threshold: val("Threshold"),
            smoothness: val("Smoothness"),
            strength: val("Strength"),
            size: val("Size").min(1.),
            tint: color(glare, "Tint")?.as_vec3().to_array(),
        })
    };
    let result = parse();
    if result.is_none() {
        warnings.insert("unsupported compositor chain omitted");
    }
    result
}
fn objects(root: Value<'_>) -> Vec<Value<'_>> {
    let mut stack = vec![root];
    let mut collections = HashSet::new();
    let mut seen = HashSet::new();
    let mut objects = vec![];
    while let Some(c) = stack.pop() {
        if !collections.insert(c.address) || c.int("flag") & 8 != 0 {
            continue;
        }
        for ob in c.list("gobject.first").filter_map(|v| v.link("ob")) {
            if ob.int("restrictflag") & 4 == 0 && seen.insert(ob.address) {
                objects.push(ob)
            }
        }
        stack.extend(
            c.list("children.first")
                .filter_map(|v| v.link("collection")),
        );
    }
    objects
}
pub(super) fn load(path: &Path, gpu: bool) -> Result<Scene> {
    let bytes = dna::read(path)?;
    let file = Dna::parse(&bytes)?;
    let scene = file.scene()?;
    let mut warnings = Warnings::new();
    let mut p = Parser {
        object: -1,
        gpu,
        ..Default::default()
    };
    let root = scene
        .link("master_collection")
        .ok_or("missing Blender master collection")?;
    let objects = objects(root);
    let mut actions = animation::Actions::new(scene, &mut warnings);
    let mut keyed = HashSet::new();
    for &ob in &objects {
        actions.read(ob, &mut warnings)?;
        if let Some(key) = ob
            .link("data")
            .filter(|d| d.kind == "Mesh")
            .and_then(|d| d.link("key"))
            && keyed.insert(key.address)
        {
            actions.read(key, &mut warnings)?
        }
    }
    let mut motion = animation::Motion::default();
    camera(&mut p, scene, &actions, &mut motion)?;
    integrator(&mut p, scene)?;
    p.scene.glow = compositor(scene, &mut warnings);
    let mut world = DVec3::ZERO;
    if let Some(id) = scene.link("world") {
        world = DVec3::new(id.float("horr"), id.float("horg"), id.float("horb"));
        if let Some(bg) = surface(id, "ShaderNodeOutputWorld") {
            world = color(bg, "Color").unwrap_or(world) * scalar(bg, "Strength", 1.);
        }
    }
    p.record(&format!("world {}", triple(world)), 1)?;
    p.record("mat fallback 0.8 0.8 0.8", 1)?;
    let mut assets = textures::Assets::default();
    let mut meshes = HashMap::new();
    let hair_settings = properties(scene, "cycles_curves");
    let hair_shape = hair_settings.get("shape").copied().unwrap_or(0.) as i32;
    let hair_steps =
        1usize << (hair_settings.get("subdivisions").copied().unwrap_or(2.) as usize).min(4);
    for (i, ob) in objects.into_iter().enumerate() {
        let start = p.scene.triangles.len();
        let m = transform_at(ob, 0, &actions, actions.frame)?;
        p.object = i as i32;
        if ob.link("constraints.first").is_some() {
            warnings.insert("constraints use saved transforms");
        }
        let Some(data) = ob.link("data") else {
            continue;
        };
        match data.kind {
            "Curve" | "Curves" => curves::curves(
                &mut p,
                data,
                m,
                &mut assets,
                &mut warnings,
                hair_shape,
                hair_steps,
            )?,
            "Mesh" if curves::points(&mut p, ob, data, m, &mut assets, &mut warnings)? => (),
            "Mesh" => {
                let modifier = ob
                    .link("modifiers.first")
                    .filter(|v| v.int("modifier.mode") & 2 != 0);
                let supported = modifier
                    .filter(|v| matches!(v.kind, "SubsurfModifierData" | "BevelModifierData"));
                if let Some(md) = modifier
                    && (supported.is_none()
                        || md.link("modifier.next").is_some_and(|n| {
                            md.kind != "BevelModifierData"
                                || n.kind != "WeightedNormalModifierData"
                                || n.link("modifier.next").is_some()
                        }))
                {
                    warnings.insert("unhandled modifiers use base meshes");
                }
                let materials = mesh::materials(ob, data)?;
                let displacement = materials
                    .iter()
                    .flatten()
                    .copied()
                    .find_map(|id| graph::displacement(id).map(|node| (id, node)));
                let key = (
                    data.address,
                    materials
                        .iter()
                        .map(|m| m.map_or(0, |id| id.address))
                        .collect::<Vec<_>>(),
                    (supported.is_some() || displacement.is_some()).then_some(ob.address),
                );
                use std::collections::hash_map::Entry;
                let instance = mesh::Instance {
                    data,
                    scene,
                    world: m,
                };
                let (mesh, reuse) = match meshes.entry(key) {
                    Entry::Occupied(entry) => (entry.into_mut(), true),
                    Entry::Vacant(entry) => {
                        let mut mesh = mesh::Mesh::read(
                            instance,
                            &materials,
                            &mut p,
                            &mut assets,
                            &mut warnings,
                            &actions,
                            supported,
                        )
                        .map_err(|e| format!("{}: {e}", data.text("id.name")))?;
                        if let Some((id, node)) = displacement {
                            if data.int("totcol") == 1 && m.determinant() != 0. {
                                mesh.displace(id, node, m, &mut assets, &mut warnings)?;
                            } else {
                                warnings.insert("multi-material displacement omitted");
                            }
                        }
                        (entry.insert(mesh), false)
                    }
                };
                if let Some(id) = materials.iter().flatten().copied().next()
                    && surface(id, "ShaderNodeOutputMaterial").is_none()
                {
                    volume::place(&mut p, id, &mesh.positions, m, &mut warnings)?;
                }
                mesh.place(
                    &mut p,
                    instance,
                    &mut assets,
                    reuse,
                    &mut warnings,
                    &mut motion,
                )?;
            }
            "Lamp" => light(&mut p, ob, data, m)?,
            "Camera" => (),
            _ => {
                warnings.insert("non-mesh geometry omitted");
            }
        }
        let flags = ob.int("restrictflag") as u32;
        if flags & 256 != 0 {
            p.scene.shadow_hidden.insert(i as i32);
        }
        let hidden = ((flags >> 3) & 15) | ((flags & 128) >> 1);
        if hidden != 0 && start < p.scene.triangles.len() {
            p.scene.visibility.insert(i as i32, [0, 0, hidden]);
            p.scene.exclusions.entry(i as i32).or_default();
        }
        actions.track(&mut motion, ob, m, start..p.scene.triangles.len(), false)?;
    }
    actions.attach(&mut p.scene, motion);
    eprintln!(
        "br: native .blend, {} meshes, {} triangles, {} lights",
        meshes.len(),
        p.scene.triangles.len(),
        p.scene.lights.len() + p.scene.suns.len()
    );
    if !warnings.is_empty() {
        eprintln!(
            "br: native approximation: {}. Use --evaluated for Blender evaluation.",
            warnings.into_iter().collect::<Vec<_>>().join("; ")
        );
    }
    p.scene.pixels = assets.decode()?.into();
    Scene::finish(p)
}
