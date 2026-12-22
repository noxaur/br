//! Host for the CUDA and Metal kernels. All ownership stays on the Rust side
//! of the synchronous device call. Integer lanes are bit casts, not floats.
mod bvh;
use br::{Frame, Mapping, Options, PointClamp, Result, Scene, Shape, Special, Vec3};
use bvh::Tree;
use std::{env, process, time::Instant};

#[repr(C)]
struct Job {
    width: i32,
    height: i32,
    spp: i32,
    depth: i32,
    seed: i32,
    ntri: i32,
    nlight: i32,
    /// First global sample index and the full sequence length (--sample-range); spp is the local count.
    sample_start: i32,
    sample_total: i32,
    /// Float4 offset of the optional three-frame Sun record; 0 means absent.
    sun_offset: i32,
    camera_media: u32,
    roulette: i32,
    surface_bounces: [i32; 3],
    filter_glossy: f32,
    jitter_offset: i32,
    camera_offset: i32,
    /// CUDA only (--fp64-accum): nonzero sums samples in double.
    #[cfg(feature = "cuda")]
    fp64_accum: i32,
}
#[repr(C)]
struct Buffers {
    data: *const Frame,
    count: usize,
    pixels: *mut Frame,
    nodes: *const Frame,
    node_count: usize,
    triangles: *const Frame,
}
// br_render_grouped is the grouped light path (--grouped-lights), which both
// the CUDA (cuda.cu) and Metal (metal.mm) backends export with br_render's ABI.
unsafe extern "C" {
    fn br_render(job: Job, buffers: Buffers) -> i32;
    fn br_render_grouped(job: Job, buffers: Buffers) -> i32;
}

fn frame(v: Vec3) -> Frame {
    [v.0 as f32, v.1 as f32, v.2 as f32, 0.]
}
fn cross([a, b, c, _]: Frame, [x, y, z, _]: Frame) -> Frame {
    [b * z - c * y, c * x - a * z, a * y - b * x, 0.]
}
fn scale([x, y, z, _]: Frame, k: f32) -> Frame {
    [x * k, y * k, z * k, 0.]
}
fn unit(v: Frame) -> Result<Frame> {
    let [x, y, z, _] = v;
    let len = (x * x + y * y + z * z).sqrt();
    if len == 0. || !len.is_finite() {
        return Err("invalid vector".into());
    }
    Ok(scale(v, len.recip()))
}
fn bits(n: i32) -> f32 {
    f32::from_bits(n as u32)
}
fn count(n: usize) -> Result<i32> {
    n.try_into().map_err(|_| "scene too large".into())
}
fn mapping(out: &mut Vec<Frame>, m: &Mapping, screen: bool) {
    let im = m.image;
    let flags = m.extend as u8
        + 2 * m.overlay.is_some() as u8
        + 4 * screen as u8
        + 16 * m.cubic as u8
        + 32 * m.clip as u8
        + 64 * m.mirror as u8;
    out.extend([
        [m.uv[0], m.uv[1], im.width as f32, bits(im.offset as i32)],
        [m.uv[2], m.uv[3], im.height as f32, flags as f32],
        [
            m.uv[4],
            m.uv[5],
            m.closest as u8 as f32,
            im.srgb as u8 as f32,
        ],
    ]);
    if let Some(rows) = m.overlay {
        out.extend(rows);
    }
}
fn pack_emitters(data: &mut Vec<Frame>, emitters: &br::emitters::Emitters) -> Result<f32> {
    if emitters.is_empty() {
        return Ok(0.);
    }
    let index = bits(count(data.len())?);
    data.push([bits(count(emitters.triangles.len())?), 0., 0., 0.]);
    for ((&i, &c), &p) in emitters
        .triangles
        .iter()
        .zip(&emitters.cdf)
        .zip(&emitters.density)
    {
        data.push([c as f32, bits(count(i)?), p as f32, 0.]);
    }
    Ok(index)
}
fn pack(scene: &Scene, job: &mut Job, indices: &[u32], gain: f32) -> Result<Vec<Frame>> {
    let has_sun_disk = scene.has_sun_disk();
    let local_mis = scene.local_light_mis();
    // Change radiometric units only after building sampling distributions
    // from the original inputs. Keep reflectances and geometry unchanged.
    let radiance = |v: Vec3| frame(v * f64::from(gain));
    let eye = frame(scene.eye);
    let target = frame(scene.target);
    let fw = unit(std::array::from_fn(|i| target[i] - eye[i]))?;
    let right = unit(cross(fw, frame(scene.up)))?;
    let angle = scene.fov as f32;
    if !(angle > 0. && angle < 180.) {
        return Err("bad fov".into());
    }
    let h = scene
        .ortho_height
        .map_or_else(|| (angle * 0.008726646).tan(), |v| v as f32 * 0.5);
    let rt = scale(
        right,
        h * job.width as f32 / job.height as f32 * scene.pixel_aspect.unwrap_or(1.) as f32,
    );
    let up = scale(cross(right, fw), h);
    // Lens shift: the kernels trace fw + rt * x + up * y for x, y in [-1, 1], so moving the
    // image center by shift frames is fw + 2 * shift * (rt, up), rounded once from f64.
    // Zero shift leaves fw untouched.
    let rt = if scene.mirror_x { scale(rt, -1.) } else { rt };
    let center = if scene.shift == [0., 0.] {
        fw
    } else {
        let [sx, sy] = scene.shift.map(|v| 2. * v);
        let c: Frame =
            std::array::from_fn(|i| (fw[i] as f64 + sx * rt[i] as f64 + sy * up[i] as f64) as f32);
        if !c.iter().all(|v| v.is_finite()) {
            return Err("camera shift out of range".into());
        }
        c
    };
    let mut data = vec![
        eye,
        center,
        rt,
        up,
        radiance(scene.world),
        // Media directory {offset, count} (filled below); zero without media.
        [0.; 4],
    ];
    let mut corners = Vec::new();
    let index = |c: &[Frame]| count(c.len() / 3 + 1);
    let mut objects = Vec::new();
    let mut exclusions = Vec::new();
    let local_rays =
        !scene.screens.is_empty() || scene.shaders.iter().flatten().any(|s| s.uses_random_walk());
    // One frame per triangle when any material is principled: metallic
    // (−1 for legacy diffuse), roughness, one-based mr mapping index or 0,
    // and 1 for multiscatter or 0 for single scattering. For a coated
    // material w instead holds a negative one-based triplet index. The
    // three-frame header stores parameters, tint and {weight channel,
    // roughness channel, table triplet, unused}. Mapped triangles copy
    // this header followed by the enabled mappings in channel order.
    // The shared albedo table has 33 entries per roughness row.
    let mut coat_index = Vec::new();
    for coat in &scene.coats {
        coat_index.push(index(&corners)?);
        corners.push([
            coat.weight as f32,
            coat.roughness as f32,
            coat.ior as f32,
            coat.no_specular as u8 as f32,
        ]);
        corners.push(frame(coat.tint));
        corners.push([0., 0., bits(index(&corners)? + 1), 0.]);
        corners.extend_from_slice(&coat.table);
    }
    let shaders = scene.shaders.iter().any(Option::is_some);
    let has_surfaces = shaders || scene.principled.iter().any(Option::is_some);
    let mut shader_materials = Vec::new();
    let mut surfaces = Vec::new();
    // One frame per triangle when any material emits: radiance, or Emission Color
    // with a one-based Map Range index (negative without clamp) for the mr blue channel.
    let emissive = scene.emission.iter().any(Option::is_some);
    let mut emitted = Vec::new();
    let mut ranges = std::collections::HashMap::new();
    // Light-sampled constant emitters: a header {count} then {cdf, triangle, area density} per
    // emitter in ascending triangle order. The device uniforms are multiples of 2^-24.
    let emitters = br::emitters::Emitters::new(scene, 24);
    let volume_emitters = br::emitters::Emitters::volume(scene, 24);
    // Portal, image-emission and glass materials: color.w is the negated one-based triplet index
    // of {portal offset, 1} {mirror signs, 0}, {scale, bias, floor, 2} or {ior, principled, 0, 3} (two padding
    // frames), shared per material; c.w = -1 marks noshadow. Ordinary smooth and bump indices
    // are nonnegative. Glass keeps its smooth normals in b.w (one-based triplet index or 0) and
    // its color in color.xyz, sqrt(base) for Principled glass.
    let mut specials = std::collections::HashMap::new();
    let image_emission = scene
        .special
        .iter()
        .flatten()
        .any(|s| matches!(s.kind, Special::ImageEmission { .. }));
    data.reserve(4 * scene.triangles.len() + 5 * scene.lights.len() + 4 * scene.media.len());
    let mut shells: [Vec<Frame>; 32] = std::array::from_fn(|_| Vec::new());
    for t in &scene.triangles {
        let role = scene.visibility.get(&t.object).map_or(0, |v| v[2]);
        let hidden_reference = scene.shadow_hidden.contains(&t.object)
            || (scene.pass == br::Pass::Reference && role & 48 != 16);
        if let Some(&slot) = scene.boundaries.get(&t.material)
            && scene.closed_media & (1 << (slot - 1)) != 0
        {
            shells[slot as usize - 1].extend([frame(t.a), frame(t.e1), frame(t.e2)]);
        }
        let (mut a, mut b, mut c) = (frame(t.a), frame(t.b), frame(t.c));
        let mut color = frame(scene.materials[t.material]);
        let special = scene.special[t.material];
        if let Some(sp) = special {
            let id = match specials.get(&t.material) {
                Some(&id) => id,
                None => {
                    let id = index(&corners)?;
                    corners.push(match sp.kind {
                        Special::Portal { offset: v, .. } => {
                            [v.0 as f32, v.1 as f32, v.2 as f32, 1.]
                        }
                        Special::ImageEmission {
                            scale, bias, floor, ..
                        } => [scale * gain, bias * gain, floor * gain, 2.],
                        Special::Glass {
                            ior,
                            transmission,
                            medium,
                            ..
                        } => [
                            ior,
                            transmission.unwrap_or(-1.),
                            if medium {
                                f32::from(*scene.boundaries.get(&t.material).unwrap_or(&1))
                            } else {
                                0.
                            },
                            3.,
                        ],
                    });
                    // Glass: the next frame is the shadow tint, w = crossing budget + 1 when shadow rays pass.
                    // Portal: the next frame is the mirror axis signs.
                    let tint = match sp.kind {
                        Special::Glass {
                            shadow: Some(t), ..
                        } => [
                            t.0 as f32,
                            t.1 as f32,
                            t.2 as f32,
                            (scene.transparent_bounces.unwrap_or(12) + 1) as f32,
                        ],
                        // w = crossing budget + 1, negative when the portal has a radial mix.
                        Special::Portal { mirror: m, mix, .. } => [
                            m.0 as f32,
                            m.1 as f32,
                            m.2 as f32,
                            (scene.transparent_bounces.unwrap_or(8) + 1) as f32
                                * if mix.is_some() { -1. } else { 1. },
                        ],
                        _ => [0.; 4],
                    };
                    if let Special::Portal { mix: Some(m), .. } = sp.kind {
                        // Mark the mirror frame and extend to three triplets. The last four
                        // scalar lanes hold radius, sides and sin/cos of the X rotation.
                        let field =
                            |v: Vec3, w: f64| [v.0 as f32, v.1 as f32, v.2 as f32, w as f32];
                        let (sin, cos) = m.angle.sin_cos();
                        corners.extend([
                            tint,
                            field(m.repeat, m.depth_limit),
                            field(m.center, m.radius),
                            field(m.scale, m.sides),
                            field(m.tint, sin),
                            field(m.offset, cos),
                            frame(m.mirror),
                            [0.; 4],
                        ]);
                    } else if let Special::ImageEmission { gains, .. } = sp.kind {
                        // Each remaining frame is (portal threshold, low gain, high gain, unused).
                        corners
                            .extend(gains.map(|[threshold, low, high]| [threshold, low, high, 0.]));
                    } else if let Special::Glass {
                        bumps,
                        alpha,
                        energy,
                        ..
                    } = sp.kind
                    {
                        // Frame 2 holds the bump count, GGX alpha and relative
                        // offset to the optional multiscatter albedo table.
                        let count = bumps.iter().flatten().count();
                        let offset = if energy.is_some() { 3 + 3 * count } else { 0 };
                        corners.extend([tint, [count as f32, alpha, offset as f32, 0.]]);
                        for layer in bumps.into_iter().flatten() {
                            corners.extend(layer);
                        }
                        if let Some(i) = energy {
                            corners.extend_from_slice(&scene.glass_energy[i].0);
                        }
                    } else {
                        corners.extend([tint, [0.; 4]]);
                    }
                    specials.insert(t.material, id);
                    id
                }
            };
            color[3] = bits(-id);
            // -1 noshadow, -2 shadow glass: light visibility queries pass both; the
            // kernels then walk shadow glass crossings for their tint (lightPass).
            let shadow_glass = matches!(
                sp.kind,
                Special::Glass {
                    shadow: Some(_),
                    ..
                }
            );
            c[3] = bits(if sp.no_shadow || hidden_reference {
                -1
            } else if shadow_glass {
                -2
            } else {
                0
            });
            if let Special::Glass { transmission, .. } = sp.kind {
                if transmission.is_some() {
                    color[..3].iter_mut().for_each(|c| *c = c.sqrt());
                }
                if let Some(i) = t.smooth {
                    b[3] = bits(index(&corners)?);
                    for n in scene.normals[i] {
                        corners.push(unit(frame(n))?);
                    }
                }
            }
        }
        // One-based triplet indices keep the four-vector traversal stride.
        // Other special materials ignore smooth normals: color.w holds their record.
        if let (Some(i), None) = (t.smooth, special) {
            color[3] = bits(index(&corners)?);
            for n in scene.normals[i] {
                corners.push(unit(frame(n))?);
            }
            if let Some(axes) = &t.curve_tangents {
                // Shading only. The tessellated tube keeps triangle traversal.
                let start = corners.len() - 3;
                corners[start][3] = (1 + br::Triangle::curve_direction(axes[0])) as f32;
            }
        }
        if let Some(i) = t.noise_ramp {
            a[3] = bits(index(&corners)?);
            corners.extend(scene.noise_ramps[i]);
        }
        if let Some(i) = t.mapping {
            a[3] = bits(index(&corners)?);
            mapping(&mut corners, &scene.mappings[i], t.screen.is_some());
            if let Some(i) = t.screen {
                let c = &scene.screens[i];
                corners.extend([
                    [c.factor, c.offset, c.sign, c.length],
                    c.range,
                    c.stops[0],
                    c.stops[1],
                    [c.distance, c.samples as f32, c.clamp as u8 as f32, 0.],
                    [0.; 4],
                ]);
            }
        }
        if let Some(i) = t.normal_map {
            let m = &scene.normal_maps[i];
            let id = index(&corners)?;
            b[3] = bits(if m.object { -id } else { id });
            mapping(&mut corners, &m.mapping, false);
            corners.extend_from_slice(&m.frame[..if m.object { 6 } else { 9 }]);
        }
        if let (Some(i), None) = (t.bump, special) {
            c[3] = bits(index(&corners)?);
            corners.extend(scene.bumps[i]);
        }
        // Ordinary noshadow: c.w = -1, or -(bump + 2) <= -3 with a bump, so light visibility
        // queries pass it and -2 stays shadow glass. Kernels decode the bump with bumpIndex.
        if special.is_none()
            && (hidden_reference
                || scene.no_shadow[t.material]
                || scene.shaders[t.material]
                    .as_ref()
                    .is_some_and(|s| s.binds_transparent()))
        {
            let bump = c[3].to_bits() as i32;
            c[3] = bits(if bump > 0 { -(bump + 2) } else { -1 });
        }
        if has_surfaces {
            let mut surface = [-1., 0., bits(0), 0.];
            if let Some(p) = scene.principled[t.material] {
                surface[..2].copy_from_slice(&[p.metallic, p.roughness]);
                surface[3] = if let Some(i) = p
                    .coat
                    .filter(|&i| scene.coats[i].weight > 0. || t.coat_maps[0].is_some())
                {
                    let mut id = coat_index[i];
                    let header = 3 * (id as usize - 1);
                    corners[header + 1][3] = p.multiscatter as u8 as f32;
                    if t.coat_maps.iter().any(Option::is_some) {
                        id = index(&corners)?;
                        let channels = corners.len() + 2;
                        corners.extend_from_within(header..header + 3);
                        for (slot, map) in t.coat_maps.iter().enumerate() {
                            if let Some((m, channel)) = map {
                                corners[channels][slot] = *channel as u8 as f32;
                                mapping(&mut corners, &scene.mappings[*m], false);
                            }
                        }
                    }
                    bits(-id)
                } else {
                    p.multiscatter as u8 as f32
                };
                if let Some(i) = t.mr {
                    surface[2] = bits(index(&corners)?);
                    mapping(&mut corners, &scene.mappings[i], false);
                }
            }
            surfaces.push(surface);
            if shaders {
                let mut uv_index = 0;
                if t.graph_uv.is_some() || !t.graph_attrs.is_empty() {
                    let uv = t.graph_uv.unwrap_or_default();
                    uv_index = index(&corners)?;
                    let count = t.graph_attrs.len() as f32;
                    corners.extend(
                        uv.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|v| [v[0], v[1], 0., count]),
                    );
                    corners.extend(t.graph_attrs.iter().flatten().copied());
                }
                shader_materials.push((t.material, uv_index, hidden_reference));
            }
        }
        if emissive {
            emitted.push(match scene.emission[t.material] {
                None => [0.; 4],
                Some(e) => match (e.blue, t.mr) {
                    (None, _) => radiance(e.color),
                    (Some(_), None) => [0.; 4],
                    (Some(m), Some(_)) => {
                        // Corner indices count triplets, so the range is padded to three frames.
                        let mut f = radiance(e.color);
                        let id = match ranges.get(&t.material) {
                            Some(&id) => id,
                            None => {
                                let id = index(&corners)?;
                                corners.extend([
                                    [m.from[0], m.from[1], m.to[0], m.to[1]].map(|x| x as f32),
                                    [0.; 4],
                                    [0.; 4],
                                ]);
                                ranges.insert(t.material, id);
                                id
                            }
                        };
                        f[3] = bits(if m.clamp { id } else { -id });
                        f
                    }
                },
            });
        }
        if t.has_radii() {
            // b.w = 2.0 (index 2^30) is beyond the corner buffer's maximum
            // triplet index. Keep c.w for all existing shadow visibility flags.
            let (tag, radii) = t.curve_record();
            b[3] = tag;
            c[..3].copy_from_slice(&radii);
            if let Some(&(scale, ..)) = t.gaussian.as_deref() {
                b[..3].copy_from_slice(&frame(scale)[..3]);
            }
        }
        data.extend([a, b, c, color]);
        if !scene.exclusions.is_empty() {
            let [mask, emitter, hidden] =
                scene.visibility.get(&t.object).copied().unwrap_or_default();
            exclusions.push([
                *scene.exclusions.get(&t.object).unwrap_or(&0) as f32,
                mask as f32,
                emitter as f32,
                hidden as f32,
            ]);
        }
        if local_rays || !scene.exclusions.is_empty() {
            objects.push(bits(t.object));
        }
    }
    for l in &scene.lights {
        let mut center = frame(l.position);
        let (mut power, mut u, mut v) = (radiance(l.power), frame(l.u), frame(l.v));
        let mut back = [0.; 4];
        match l.shape {
            // Point lights have no area-light axes. Reuse the first for camera intensity.
            Shape::Point => u = radiance(l.camera_power),
            // Scaled axes in u, v and back; cone cosine in power.w, smoothing in u.w.
            Shape::Spot => {
                center[3] = 3.;
                // A cone cosine raised by 4 marks a spot that camera rays see.
                power[3] = l.cone as f32
                    + if l.camera_power.largest() > 0. {
                        4.
                    } else {
                        0.
                    };
                u[3] = l.smooth as f32;
                back = frame(l.back);
            }
            _ => {
                center[3] = if l.shape == Shape::Ellipse { 2. } else { 1. };
                back = unit(cross(u, v))?;
                power = scale(power, std::f32::consts::FRAC_1_PI);
                power[3] = l.falloff as f32;
                // A negative tangent marks camera visibility. When the
                // normalization is zero, its magnitude is ignored.
                u[3] = if l.camera_area {
                    -l.spread[0].max(1e-8)
                } else {
                    l.spread[0]
                } as f32;
                // Area lamps have no disk radius.
                back[3] = l.spread[1] as f32;
            }
        }
        // The spot uses power.w for its cone so store disk radius here.
        // A negative radius marks a uniformly emitting sphere.
        if matches!(l.shape, Shape::Point | Shape::Spot) {
            back[3] = if l.sphere { -l.radius } else { l.radius } as f32;
        }
        // Visibility after glass: 1 noglossy + 2 notransmission.
        v[3] = (!l.glossy as u8
            + 2 * !l.transmission as u8
            + 4 * !l.diffuse as u8
            + 8 * !l.volume as u8) as f32
            + (l.link << 4) as f32
            + ((32 - l.blocker.leading_zeros()) << 20) as f32
            + ((u32::from(l.no_mis)) << 23) as f32;
        // All 24 magnitude bits are in use. Preserve negative zero for an
        // otherwise unrestricted light with Cast Shadow disabled.
        if !l.shadow {
            v[3] = -v[3];
        }
        if l.shape == Shape::Point {
            power[3] = l.radius as f32;
        }
        data.extend([center, power, u, v, back]);
    }
    data.extend(corners);
    if !objects.is_empty() {
        data.extend(exclusions.into_iter().rev());
        data[3][3] = bits(count(data.len())?);
        objects.resize(objects.len().next_multiple_of(4), bits(-1));
        data.extend_from_slice(objects.as_chunks::<4>().0);
    }
    // Put an identity UV mapping immediately before the shared pixel table.
    // The world direction supplies (u,v) in place of triangle barycentrics.
    if let Some(image) = scene.environment {
        if !scene.sky_distribution.is_empty() {
            data.extend_from_slice(&scene.sky_distribution);
        }
        if let Some(rows) = scene.environment_mapping {
            data.extend(rows.map(|row| row.map(|v| v as f32)));
        }
        mapping(
            &mut data,
            &Mapping {
                image,
                closest: scene.environment_projective,
                cubic: false,
                clip: false,
                mirror: false,
                extend: false,
                uv: [0., 0., 1., 0., 0., 1.],
                overlay: None,
            },
            false,
        );
    }
    if !scene.pixels.is_empty() {
        data[4][3] = bits(count(data.len())?);
        data.extend(scene.pixels.iter().map(|&[x, y, z]| [x, y, z, 0.]));
    }
    let domains = scene.world_program.is_some()
        || !scene.lamp_programs.is_empty()
        || !scene.sun_programs.is_empty();
    if has_surfaces {
        if domains {
            data.resize(
                data.len() + 1 + scene.lights.len() + scene.suns.len(),
                [0.; 4],
            );
        }
        let directory_end = data.len();
        // Every principled material reads the GGX energy LUT at data[0].w − 289.
        data.extend(br::ggx_energy::ENERGY);
        data[0][3] = bits(count(data.len())?);
        data.extend(surfaces);
        if shaders {
            // Bit 10 selects a directory immediately after the surface table,
            // absolute program offset, one-based UV triplet and emission flag per triangle.
            let start = data.len();
            data.resize(start + shader_materials.len(), [0.; 4]);
            let mut offsets = vec![0; scene.materials.len()];
            // Both GPU traces read the observer table just past the two per-hit arrays.
            data.extend(br::spectrum::CIE_D65);
            let query_table = data.len();
            if let Some(tree) = scene
                .shaders
                .iter()
                .flatten()
                .map(|s| s.query_data())
                .find(|t| !t.is_empty())
            {
                data.extend_from_slice(tree);
            }
            let glass_table = data.len();
            if scene.shaders.iter().flatten().any(|s| s.uses_glass_table()) {
                br::pack_glass_table(&mut data);
            }
            for (i, shader) in scene.shaders.iter().enumerate() {
                if let Some(shader) = shader {
                    offsets[i] = count(data.len())?;
                    shader.pack(
                        &mut data,
                        glass_table,
                        query_table,
                        *scene.boundaries.get(&i).unwrap_or(&0),
                        |out, m| mapping(out, m, false),
                    );
                }
            }
            if domains {
                let last = directory_end - 1;
                if let Some(m) = scene.world_program {
                    data[last][0] = bits(offsets[m]);
                }
                for (&k, &m) in &scene.lamp_programs {
                    data[last - 1 - k][0] = bits(offsets[m]);
                }
                for (&k, &m) in &scene.sun_programs {
                    data[last - 1 - scene.lights.len() - k][0] = bits(offsets[m]);
                }
            }
            for (i, (m, uv, hidden_reference)) in shader_materials.into_iter().enumerate() {
                let emits = scene.shaders[m]
                    .as_ref()
                    .is_some_and(|s| s.binds_emission());
                // The sign distinguishes noshadow from a tinted crossing.
                let pass = if scene.shaders[m]
                    .as_ref()
                    .is_some_and(|s| s.binds_transparent())
                {
                    let limit = (scene.transparent_bounces.unwrap_or(8) + 1) as f32;
                    if hidden_reference || scene.no_shadow[m] {
                        -limit
                    } else {
                        limit
                    }
                } else {
                    0.
                };
                data[start + i] = [
                    bits(offsets[m]),
                    bits(uv),
                    // Volume-only sheets never emit. Negative entries carry
                    // the boundary slot for a crossing without a BSDF event.
                    if let Some(&slot) = scene.volume_sheets.get(&m) {
                        -f32::from(slot)
                    } else if emits {
                        gain
                    } else {
                        0.
                    },
                    pass,
                ];
            }
        }
    }
    if emissive {
        data[1][3] = bits(count(data.len())?);
        data.extend(emitted);
    }
    let shadow_glass = scene.visibility.values().any(|v| v[0] != 0 || v[1] != 0)
        || scene.lights.iter().any(|l| l.blocker != 0)
        || scene.suns.iter().any(|l| l.blocker != 0)
        || scene
            .shaders
            .iter()
            .flatten()
            .any(|s| s.binds_transparent())
        || scene.special.iter().flatten().any(|sp| {
            !sp.no_shadow
                && matches!(
                    sp.kind,
                    Special::Glass {
                        shadow: Some(_),
                        ..
                    }
                )
        });
    let volume_emission = scene.media.iter().any(|m| m.emission != Vec3::ZERO);
    if !scene.media.is_empty() || shadow_glass {
        // media[-2].x points to the volume emitter distribution. A legacy
        // image light may be the only emitter and has no surface table.
        data.push([0.; 4]);
        // data[5] = {offset, count}, then per medium {min, g} {max, alpha}
        // {sigma_s, mean sigma_s} {sigma_t, mean sigma_t} (medium.rs, contract v1). The frame
        // before the first medium holds the outside count: that many media are global, the rest
        // exist only inside `medium` glass.
        // media[-1].z is the relative offset of an optional RGB emission table,
        // one frame per medium after all the six-frame records.
        // media[-1].w counts additional scattering events for lights and emission.
        data.push([
            bits(count(scene.outside_media)?),
            if shadow_glass { 1. } else { 0. },
            if volume_emission {
                bits(count(6 * scene.media.len())?)
            } else {
                0.
            },
            bits(count(scene.volume_bounces)?),
        ]);
        data[5] = [
            bits(count(data.len())?),
            bits(count(scene.media.len())?),
            0.,
            0.,
        ];
        let mean = |v: Vec3| ((v.0 + v.1 + v.2) / 3.) as f32;
        let start = data.len();
        for m in &scene.media {
            let t = m.extinction();
            let (mut lo, mut hi, mut s, mut e) =
                (frame(m.min), frame(m.max), frame(m.scatter), frame(t));
            (lo[3], hi[3], s[3], e[3]) = (m.g as f32, m.alpha as f32, mean(m.scatter), mean(t));
            // For a grid, use the field proposal with
            // selection weight proportional to spatial mean scattering.
            if let Some(grid) = &m.density {
                s[3] *= grid.mean as f32;
                e[3] = 0.;
            }
            data.extend([
                lo,
                hi,
                s,
                e,
                [
                    f32::from(m.boundary),
                    if m.exit_priority { -1. } else { 0. },
                    0.,
                    0.,
                ],
                // Low six bits are visibility. Bit six marks open sheets.
                [
                    f32::from(m.hidden | (u8::from(m.open_sheet) << 6)),
                    0.,
                    0.,
                    0.,
                ],
            ]);
        }
        if volume_emission {
            data.extend(scene.media.iter().map(|m| radiance(m.emission)));
        }
        // Closed glass shares the oriented shell intersection used by volume
        // fields. Only its containment test applies, not a second extinction.
        for (i, m) in scene.media.iter().enumerate().skip(scene.outside_media) {
            let index = m.boundary as usize - 1;
            let faces = &shells[index];
            if !faces.is_empty() {
                let at = start + 6 * i;
                data[at + 4][1] = scene.interior_ior[index];
                data[at + 4][2] = bits(count(data.len() - at)?);
                data.push([0., 0., 0., -((faces.len() / 3) as f32)]);
                data.extend([[0.; 4]; 3]);
                data.extend(faces);
            }
        }
        // A negative descriptor offset points at a hull or inverse affine box
        // transform. The ray parameter stays in world units on all devices.
        for (i, m) in scene.media.iter().enumerate() {
            if m.density.is_some() {
                continue;
            }
            if let Some(rows) = m.world_to_box {
                let at = start + 6 * i;
                data[at + 4][3] = -((data.len() - at) as f32);
                data.extend(rows.map(|row| row.map(|x| x as f32)));
            } else if !m.points.is_empty() {
                let at = start + 6 * i;
                data[at + 4][3] = if m.cull_point_exits { -2. } else { -1. };
                data[at + 4][1] = -(m.points.len() as f32);
                data[at + 5][3] = bits(count(data.len() - at)?);
                data.extend(m.points.iter().map(|row| row.map(|x| x as f32)));
            } else if !m.planes.is_empty() {
                let at = start + 6 * i;
                data[at + 4][3] = -((data.len() - at) as f32);
                data[at + 4][1] = m.planes.len() as f32;
                data.extend(m.planes.iter().map(|row| row.map(|x| x as f32)));
            }
        }
        // Positive relative offset to shape/count and inverse transform,
        // followed by dense values, sorted sparse samples or shell triangles.
        for (i, m) in scene.media.iter().enumerate() {
            if let Some(grid) = &m.density {
                let at = start + 6 * i;
                // Keep boundary, IOR and camera containment independent of the grid.
                data[at + 4][3] = 1.;
                data[at + 5][3] = bits(count(data.len() - at)?);
                let [x, y, z] = grid.shape.map(|d| d as f32);
                data[at + 5][1] = if grid.coefficients.is_empty() { 0. } else { 1. };
                data.push([x, y, z, grid.indices.len() as f32]);
                let rows = m.world_to_box.unwrap_or([
                    [1., 0., 0., 0.],
                    [0., 1., 0., 0.],
                    [0., 0., 1., 0.],
                ]);
                data.extend(rows.map(|row| row.map(|x| x as f32)));
                if !grid.coefficients.is_empty() {
                    for (j, samples) in grid.coefficients.iter().enumerate() {
                        let index = grid.indices.get(j).copied().unwrap_or(j as u32);
                        data.extend(samples.iter().enumerate().map(|(lane, &[r, g, b])| {
                            let k = if lane == 2 { gain } else { 1. };
                            [r * k, g * k, b * k, bits(index as i32)]
                        }));
                    }
                } else if !grid.indices.is_empty() {
                    data.extend(
                        grid.indices
                            .iter()
                            .zip(&grid.values)
                            .map(|(&index, &v)| [bits(index as i32), v, 0., 0.]),
                    );
                } else {
                    data.extend(grid.values.chunks(4).map(|v| {
                        let mut packed = [0.; 4];
                        packed[..v.len()].copy_from_slice(v);
                        packed
                    }));
                }
                if !grid.shell.is_empty() {
                    data[at + 5][2] = bits(count(data.len() - at)?);
                    data.push([
                        u8::from(grid.partitioned) as f32,
                        0.,
                        0.,
                        -(grid.shell.len() as f32),
                    ]);
                    data.extend([[0.; 4]; 3]);
                    for &face in &grid.shell {
                        data.extend(face.map(frame));
                    }
                }
            }
        }
    }
    // data[5].z flags: final ray can see image/volume emission (Metal's
    // black skip), world hidden from camera, world hidden from scattering,
    // environment texture present, environment transform present, world
    // hidden from diffuse, glossy and transmission rays respectively.
    // Bits 8 and 9 disable glass reflection and refraction after diffuse scattering.
    // Bit 13 stops environment latitude filtering at the pole rows.
    let [reflect, refract] = scene.glass_caustics.unwrap_or([true; 2]);
    data[5][2] = (u16::from(image_emission || volume_emission)
        | (u16::from(scene.world_no_camera) << 1)
        | (u16::from(scene.world_no_volume) << 2)
        | (u16::from(scene.environment.is_some()) << 3)
        | (u16::from(scene.environment_mapping.is_some()) << 4)
        | (u16::from(scene.world_no_diffuse) << 5)
        | (u16::from(scene.world_no_glossy) << 6)
        | (u16::from(scene.world_no_transmission) << 7)
        | (u16::from(!reflect) << 8)
        | (u16::from(!refract) << 9)
        | (u16::from(shaders) << 10)
        | (u16::from(local_mis) << 11)
        | (u16::from(!scene.exclusions.is_empty()) << 12)
        | (u16::from(scene.environment_poles) << 13)
        | (u16::from(scene.environment_projective) << 14)
        | (u16::from(domains) << 15)) as f32;
    if !scene.sky_distribution.is_empty() {
        data[5][2] += 65536.;
    }
    let surface = pack_emitters(&mut data, &emitters)?;
    data[2][3] = surface;
    if !scene.media.is_empty() {
        let volume = match volume_emitters {
            Some(table) => pack_emitters(&mut data, &table)?,
            None => surface,
        };
        let header = data[5][0].to_bits() as usize - 2;
        data[header][0] = volume;
    }
    // data[5].w points at {direct, indirect, point mode, has light limits}. Keep the original
    // layout when both are off. Point mode (scene.rs PointClamp): 0 per contribution, 1 uniform,
    // 2 tree; br_render also clamps each sampled point light at selection probability * limit.
    let light_limits = scene.lights.iter().any(|l| l.max_bounces != usize::MAX);
    let [direct, indirect] = scene.hit_clamp.unwrap_or_default();
    if light_limits || direct != 0. || indirect != 0. {
        data[5][3] = bits(count(data.len())?);
        let mode = match scene.point_clamp {
            None => 0.,
            Some(PointClamp::Uniform) => 1.,
            Some(PointClamp::Tree) => 2.,
        };
        data.push([
            direct as f32 * gain,
            indirect as f32 * gain,
            mode,
            u8::from(light_limits) as f32,
        ]);
        if light_limits {
            for lamp in &scene.lights {
                let limit = if lamp.max_bounces == usize::MAX {
                    -1.
                } else {
                    lamp.max_bounces as f32
                };
                data.push([limit, 0., 0., 0.]);
            }
        }
    }
    // Suns: {count, has powered disk, has a disc profile} then {direction, angle}, {irradiance, glass mask},
    // {volume, camera} each. With a profile, {bottom, horizon}, {top, present} per Sun follow the last Sun.
    // The mask matches the light table's: 1 noglossy, 2 notransmission.
    if !scene.suns.is_empty() {
        job.sun_offset = count(data.len())?;
        let profiled = scene.suns.iter().any(|sun| sun.disc.is_some());
        data.push([
            scene.suns.len() as f32,
            has_sun_disk as u8 as f32,
            profiled as u8 as f32,
            0.,
        ]);
        for sun in &scene.suns {
            let mut direction = frame(sun.direction);
            direction[3] = sun.angle as f32;
            let mut irradiance = radiance(sun.irradiance);
            irradiance[3] = (u8::from(!sun.glossy)
                | (2 * u8::from(!sun.transmission))
                | (4 * u8::from(!sun.diffuse))) as f32
                + (sun.link << 4) as f32;
            let flags = [
                sun.volume as u8 as f32,
                sun.camera as u8 as f32,
                if sun.shadow { sun.blocker as f32 } else { -1. },
                0.,
            ];
            data.extend([direction, irradiance, flags]);
        }
        for sun in scene.suns.iter().filter(|_| profiled) {
            let disc = sun.disc.unwrap_or(br::SunDisc {
                bottom: br::Vec3::ZERO,
                top: br::Vec3::ZERO,
                horizon: 0.,
            });
            let mut bottom = frame(disc.bottom);
            bottom[3] = disc.horizon as f32;
            let mut top = frame(disc.top);
            top[3] = sun.disc.is_some() as u8 as f32;
            data.extend([bottom, top]);
        }
    }
    // Camera extension, separate from the fixed triangle and light tables.
    job.camera_offset = count(data.len())?;
    let [radius, focus] = scene.lens.unwrap_or_default();
    let [blades, rotation, ratio] = scene.aperture.unwrap_or([0., 0., 1.]);
    let projection = if scene.panorama.is_some() {
        scene.projection.max(2) as f32
    } else if scene.ortho_height.is_some() {
        1.
    } else {
        0.
    };
    data.extend([
        [
            projection,
            radius as f32,
            focus as f32,
            match scene.pass {
                br::Pass::Alpha | br::Pass::Coverage | br::Pass::MatteAlpha => 1.,
                br::Pass::Depth => 2.,
                br::Pass::Albedo => 4.,
                br::Pass::Normal | br::Pass::ShadingNormal => 5.,
                _ => 0.,
            },
        ],
        scene.panorama.unwrap_or_default().map(|x| x as f32),
        [fw[0], fw[1], fw[2], scene.transparent_film as u8 as f32],
        [
            blades as f32,
            rotation as f32,
            ratio as f32,
            scene.clip_start as f32,
        ],
        // Adaptive sampling stores a buffer offset, never reinterpret a lens float as one.
        [
            0.,
            scene.transparent_glass.map_or(-1., |r| r * r),
            scene.pass as u8 as f32,
            scene.pass_alpha_threshold.unwrap_or(0.5),
        ],
        [
            (scene.transparent_roulette.unwrap_or(0) + 1) as f32,
            scene.clip_end as f32,
            0.,
            0.,
        ],
        scene.radial.map(|x| x as f32),
        scene.stereo.unwrap_or_default().map(|x| x as f32),
    ]);
    let identity = [Vec3::splat(1.), Vec3::ZERO, Vec3::ZERO];
    let response = if scene.pass == br::Pass::Combined {
        scene.camera_response.unwrap_or(identity)
    } else {
        identity
    };
    data.extend(response.map(frame));
    if !scene.filter_table.is_empty() {
        // The pixel filter table, four entries per frame; its offset sits in the camera frame 5 z.
        let at = count(data.len())?;
        data[job.camera_offset as usize + 5][2] = bits(at);
        data.extend(
            scene
                .filter_table
                .chunks(4)
                .map(|c| [c[0], c[1], c[2], c[3]]),
        );
    }
    if scene.cycles_box {
        // -1 selects procedural, per-pixel jitter. Positive is a packed table.
        job.jitter_offset = -1;
    } else if scene.tabulated_film {
        // Values below -1 encode the base of the two-coordinate film table.
        job.jitter_offset = -count(data.len())?;
        let film = br::tabulated::film_table(job.sample_total as u32);
        data.extend(
            film.as_chunks::<2>()
                .0
                .iter()
                .map(|p| [p[0][0], p[0][1], p[1][0], p[1][1]]),
        );
    } else if let Some(guided) = scene.pixel_jitter {
        job.jitter_offset = count(data.len())?;
        for s in job.sample_start..job.sample_start + job.spp {
            let sample = indices
                .get((s - job.sample_start) as usize)
                .copied()
                .unwrap_or(s as u32);
            let [x, y] = br::pixel_offset(sample, guided, scene.pixel_jitter_offset);
            data.push([x, y, 0., 0.]);
        }
    }
    count(data.len())?;
    Ok(data)
}

fn use_bvh(n: i32) -> Result<bool> {
    if !(1..1 << 27).contains(&n) {
        return Ok(false);
    }
    let (key, threshold) = if cfg!(feature = "cuda") {
        ("BR_CUDA_ACCEL", 96)
    } else {
        ("BR_ACCEL", 128)
    };
    match env::var(key).as_deref() {
        Ok("linear") => Ok(false),
        Ok("bvh") => Ok(true),
        Err(env::VarError::NotPresent) => Ok(n >= threshold),
        _ => Err(format!("{key} must be linear or bvh")),
    }
}
fn run() -> Result<()> {
    let start = Instant::now();
    let opts = Options::parse(false)?;
    fn render(scene: &Scene, opts: &Options, gain: f32, start: Instant) -> Result<Vec<[f32; 3]>> {
        let mut job = Job {
            width: opts.width as i32,
            height: opts.height as i32,
            spp: opts.spp as i32,
            depth: opts.depth as i32,
            seed: opts.seed as i32,
            ntri: count(scene.triangles.len())?,
            nlight: count(scene.lights.len())?,
            sample_start: opts.sample_start as i32,
            sample_total: opts.sample_total as i32,
            sun_offset: 0,
            camera_media: scene.camera_media,
            // A complemented limit schedules roulette after incoming emission.
            roulette: {
                let n = scene
                    .roulette
                    .unwrap_or(if scene.cycles_box { 1 } else { opts.depth })
                    as i32;
                if scene.roulette_after_emission { !n } else { n }
            },
            jitter_offset: 0,
            camera_offset: 0,
            filter_glossy: scene.filter_glossy.unwrap_or_default(),
            surface_bounces: scene
                .surface_bounces
                .unwrap_or([opts.depth as u32; 3])
                .map(|n| n as i32),
            #[cfg(feature = "cuda")]
            fp64_accum: opts.fp64_accum as i32,
        };
        let grouped_lights = opts.grouped_lights
            && !scene.hit_clamp.is_some_and(|v| v != [0., 0.])
            && !scene.lights.iter().any(|l| l.blocker != 0 || !l.shadow);
        let mut data = pack(scene, &mut job, &opts.film.adaptive_indices, gain)?;
        if !opts.film.adaptive_indices.is_empty() {
            data[job.camera_offset as usize + 5][3] = f32::from_bits(count(data.len())? as u32);
            data.extend(
                opts.film
                    .adaptive_indices
                    .iter()
                    .map(|&s| [s as f32, 0., 0., 0.]),
            );
            count(data.len())?;
        }
        if !opts.film.converged.is_empty() {
            data[job.camera_offset as usize + 4][0] = f32::from_bits(count(data.len())? as u32);
            data.extend(
                opts.film.converged.chunks(4).map(|v| {
                    std::array::from_fn(|i| if v.get(i) == Some(&true) { 1. } else { 0. })
                }),
            );
            count(data.len())?;
        }
        let n = job.ntri as usize;
        let tree = if use_bvh(job.ntri)? {
            let t = Instant::now();
            let cap = if cfg!(feature = "metal") && job.nlight >= 9 {
                2
            } else {
                4
            };
            let tree = Tree::new(data[6..6 + 4 * n].as_chunks::<4>().0, cap);
            if cfg!(feature = "metal") {
                eprint!(
                    "bvh_nodes={} bvh_depth={} bvh_build_ms={:.3} ",
                    tree.nodes.len() / 4,
                    tree.depth,
                    t.elapsed().as_secs_f64() * 1000.
                );
            }
            tree
        } else {
            Tree::default()
        };
        let mut pixels = vec![[0.; 4]; opts.width * opts.height];
        let buffers = Buffers {
            data: data.as_ptr(),
            count: data.len(),
            pixels: pixels.as_mut_ptr(),
            nodes: tree.nodes.as_ptr(),
            node_count: tree.nodes.len(),
            triangles: tree.triangles.as_ptr(),
        };
        // SAFETY: Job and Buffers match device_types.h. pack and Tree provide
        // all referenced lanes, and the backend synchronizes before returning.
        let status = unsafe {
            if grouped_lights {
                br_render_grouped(job, buffers)
            } else {
                br_render(job, buffers)
            }
        };
        if status != 0 {
            return Err("device render failed".into());
        }

        eprintln!(
            "triangles={n} total_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.
        );
        Ok(pixels.into_iter().map(|[r, g, b, _]| [r, g, b]).collect())
    }
    opts.develop(true, |scene, opts| {
        let render = |gain| render(&scene, opts, gain, start);
        let mut pixels = render(1.)?;
        if pixels.iter().flatten().any(|v| !v.is_finite()) {
            // A single sample or a running sum can overflow even when the
            // resolved mean fits. Replay the identical sequence on the same
            // device with a factor of 2^64 of headroom. Restore the units
            // after division, retaining genuine overflow and independent finite lanes.
            let gain = 2f32.powi(-64);
            let replay = render(gain)?;
            // The RGB clamp shares a scale across channels. A single
            // overflowing channel can drive its finite neighbors to zero.
            let coupled = scene.hit_clamp.is_some_and(|v| v != [0., 0.]);
            for (pixel, scaled) in pixels.iter_mut().zip(replay) {
                let replace_all = coupled && pixel.iter().any(|v| !v.is_finite());
                for (v, s) in pixel.iter_mut().zip(scaled) {
                    if (replace_all || !v.is_finite()) && s.is_finite() {
                        *v = s / gain;
                    }
                }
            }
        }
        Ok(pixels)
    })
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
