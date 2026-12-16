//! Host for the CUDA and Metal kernels. All ownership stays on the Rust side
//! of the synchronous device call. Integer lanes are bit casts, not floats.
mod gpu_bvh;
use br::{Frame, Mapping, Options, PointClamp, Result, Scene, Shape, Special, Vec3};
use gpu_bvh::Tree;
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
    /// CUDA only (--fp64-accum): nonzero sums samples in double. Metal's Job keeps its 36 bytes.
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
    let flags = m.extend as u8 + 2 * m.overlay.is_some() as u8 + 4 * screen as u8;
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
fn pack(scene: Scene, job: &Job) -> Result<Vec<Frame>> {
    let eye = frame(scene.eye);
    let target = frame(scene.target);
    let fw = unit(std::array::from_fn(|i| target[i] - eye[i]))?;
    let right = unit(cross(fw, frame(scene.up)))?;
    let angle = scene.fov as f32;
    if !(angle > 0. && angle < 180.) {
        return Err("bad fov".into());
    }
    let h = (angle * 0.008726646).tan();
    let mut data = vec![
        eye,
        fw,
        scale(right, h * job.width as f32 / job.height as f32),
        scale(cross(right, fw), h),
        frame(scene.world),
        // Media directory {offset, count} (filled below); zero without media.
        [0.; 4],
    ];
    let mut corners = Vec::new();
    let index = |c: &[Frame]| count(c.len() / 3 + 1);
    let mut objects = Vec::new();
    // One frame per triangle when any material is principled: metallic
    // (−1 for legacy diffuse), roughness, one-based mr mapping index or 0,
    // and 1 for multiscatter or 0 for single scattering.
    let principled = scene.principled.iter().any(Option::is_some);
    let mut surfaces = Vec::new();
    // One frame per triangle when any material emits: radiance, or Emission Color
    // with a one-based Map Range index (negative without clamp) for the mr blue channel.
    let emissive = scene.emission.iter().any(Option::is_some);
    let mut emitted = Vec::new();
    let mut ranges = std::collections::HashMap::new();
    // Light-sampled constant emitters: a header {count} then {cdf, triangle, area density} per
    // emitter in ascending triangle order. The device uniforms are multiples of 2^-24.
    let emitters = br::emitters::Emitters::new(&scene, 24);
    // Portal, image-emission and glass materials: color.w is the negated one-based triplet index
    // of {portal offset, 1}, {scale, bias, floor, 2} or {ior, principled, 0, 3} (two padding
    // frames), shared per material; e2.w = -1 marks noshadow. Ordinary smooth and bump indices
    // are nonnegative. Glass keeps its smooth normals in e1.w (one-based triplet index or 0) and
    // its color in color.xyz, sqrt(base) for Principled glass.
    let mut specials = std::collections::HashMap::new();
    let image_emission = scene
        .special
        .iter()
        .flatten()
        .any(|s| matches!(s.kind, Special::ImageEmission { .. }));
    data.reserve(4 * scene.triangles.len() + 5 * scene.lights.len() + 4 * scene.media.len());
    for t in scene.triangles {
        let (mut a, mut e1, mut e2) = (frame(t.a), frame(t.e1), frame(t.e2));
        let mut color = frame(scene.materials[t.material]);
        let special = scene.special[t.material];
        if let Some(sp) = special {
            let id = match specials.get(&t.material) {
                Some(&id) => id,
                None => {
                    let id = index(&corners)?;
                    corners.push(match sp.kind {
                        Special::Portal(v) => [v.0 as f32, v.1 as f32, v.2 as f32, 1.],
                        Special::ImageEmission { scale, bias, floor } => [scale, bias, floor, 2.],
                        Special::Glass { ior, principled } => {
                            [ior, if principled { 1. } else { 0. }, 0., 3.]
                        }
                    });
                    corners.extend([[0.; 4]; 2]);
                    specials.insert(t.material, id);
                    id
                }
            };
            color[3] = bits(-id);
            e2[3] = bits(if sp.no_shadow { -1 } else { 0 });
            if let Special::Glass { principled, .. } = sp.kind {
                if principled {
                    color[..3].iter_mut().for_each(|c| *c = c.sqrt());
                }
                if let Some(i) = t.smooth {
                    e1[3] = bits(index(&corners)?);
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
            e1[3] = bits(if m.object { -id } else { id });
            mapping(&mut corners, &m.mapping, false);
            corners.extend_from_slice(&m.frame[..if m.object { 6 } else { 9 }]);
        }
        if let (Some(i), None) = (t.bump, special) {
            e2[3] = bits(index(&corners)?);
            corners.extend(scene.bumps[i]);
        }
        if principled {
            let mut surface = [-1., 0., bits(0), 0.];
            if let Some(p) = scene.principled[t.material] {
                surface[..2].copy_from_slice(&[p.metallic, p.roughness]);
                surface[3] = if p.multiscatter { 1. } else { 0. };
                if let Some(i) = t.mr {
                    surface[2] = bits(index(&corners)?);
                    mapping(&mut corners, &scene.mappings[i], false);
                }
            }
            surfaces.push(surface);
        }
        if emissive {
            emitted.push(match scene.emission[t.material] {
                None => [0.; 4],
                Some(e) => match (e.blue, t.mr) {
                    (None, _) => frame(e.color),
                    (Some(_), None) => [0.; 4],
                    (Some(m), Some(_)) => {
                        // Corner indices count triplets, so the range is padded to three frames.
                        let mut f = frame(e.color);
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
        data.extend([a, e1, e2, color]);
        if !scene.screens.is_empty() {
            objects.push(bits(t.object));
        }
    }
    for l in scene.lights {
        let mut center = frame(l.position);
        let (mut power, mut u, mut v) = (frame(l.power), frame(l.u), frame(l.v));
        let mut back = [0.; 4];
        match l.shape {
            Shape::Point => {}
            // Scaled axes in u, v and back; cone cosine in power.w, smoothing in u.w.
            Shape::Spot => {
                center[3] = 3.;
                power[3] = l.cone as f32;
                u[3] = l.smooth as f32;
                back = frame(l.back);
            }
            _ => {
                center[3] = if l.shape == Shape::Ellipse { 2. } else { 1. };
                back = unit(cross(u, v))?;
                power = scale(power, std::f32::consts::FRAC_1_PI);
            }
        }
        // back.w = 1: novolume, no in-scattering from this light.
        back[3] = if l.volume { 0. } else { 1. };
        if l.shape != Shape::Spot {
            // Point, rectangle and ellipse: v.w = 1 noglossy + 2 notransmission, for the light
            // hits of the segment after a glass reflection or transmission. A point's power.w is
            // its radius (0: never hit).
            v[3] = (!l.glossy as u8 + 2 * !l.transmission as u8) as f32;
            if l.shape == Shape::Point {
                power[3] = l.radius as f32;
            }
        }
        data.extend([center, power, u, v, back]);
    }
    data.extend(corners);
    if !objects.is_empty() {
        data[3][3] = bits(count(data.len())?);
        objects.resize(objects.len().next_multiple_of(4), bits(-1));
        data.extend_from_slice(objects.as_chunks::<4>().0);
    }
    if !scene.pixels.is_empty() {
        data[4][3] = bits(count(data.len())?);
        data.extend(scene.pixels.into_iter().map(|[x, y, z]| [x, y, z, 0.]));
    }
    if principled {
        // Every principled material reads the GGX energy LUT at data[0].w − 289.
        data.extend(br::ggx_energy::ENERGY);
        data[0][3] = bits(count(data.len())?);
        data.extend(surfaces);
    }
    if emissive {
        data[1][3] = bits(count(data.len())?);
        data.extend(emitted);
    }
    if !scene.media.is_empty() {
        // data[5] = {offset, count}, then per medium {min, g} {max, alpha}
        // {sigma_s, mean sigma_s} {sigma_t, mean sigma_t} (medium.rs, contract v1).
        data[5] = [
            bits(count(data.len())?),
            bits(count(scene.media.len())?),
            0.,
            0.,
        ];
        let mean = |v: Vec3| ((v.0 + v.1 + v.2) / 3.) as f32;
        for m in &scene.media {
            let t = m.extinction();
            let (mut lo, mut hi, mut s, mut e) =
                (frame(m.min), frame(m.max), frame(m.scatter), frame(t));
            (lo[3], hi[3], s[3], e[3]) = (m.g as f32, m.alpha as f32, mean(m.scatter), mean(t));
            data.extend([lo, hi, s, e]);
        }
    }
    // data[5].z = 1: image emitters can be hit after the last bounce (Metal's black skip).
    if image_emission {
        data[5][2] = 1.;
    }
    if !emitters.is_empty() {
        data[2][3] = bits(count(data.len())?);
        data.push([bits(count(emitters.triangles.len())?), 0., 0., 0.]);
        for ((&i, &c), &p) in emitters
            .triangles
            .iter()
            .zip(&emitters.cdf)
            .zip(&emitters.density)
        {
            data.push([c as f32, bits(count(i)?), p as f32, 0.]);
        }
    }
    // data[5].w points at the hit limits {direct, indirect, point mode, 0}. Keep the original
    // layout when both are off. Point mode (scene.rs PointClamp): 0 hit clamp only, 1 uniform,
    // 2 tree; br_render also clamps each sampled point light at selection probability * limit.
    if let Some([direct, indirect]) = scene.hit_clamp.filter(|v| *v != [0., 0.]) {
        data[5][3] = bits(count(data.len())?);
        let mode = match scene.point_clamp {
            None => 0.,
            Some(PointClamp::Uniform) => 1.,
            Some(PointClamp::Tree) => 2.,
        };
        data.push([direct as f32, indirect as f32, mode, 0.]);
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
    let mut scene = Scene::load(&opts.scene, true)?;
    // The point clamp is br_render's alone: the grouped estimator keeps the hit clamp only.
    if scene.point_clamp.is_some() && opts.grouped_lights {
        eprintln!(
            "warning: hit_clamp uniform/tree ignored with --grouped-lights; clamping hits only"
        );
        scene.point_clamp = None;
    }
    let job = Job {
        width: opts.width as i32,
        height: opts.height as i32,
        spp: opts.spp as i32,
        depth: opts.depth as i32,
        seed: opts.seed as i32,
        ntri: count(scene.triangles.len())?,
        nlight: count(scene.lights.len())?,
        sample_start: opts.sample_start as i32,
        sample_total: opts.sample_total as i32,
        #[cfg(feature = "cuda")]
        fp64_accum: opts.fp64_accum as i32,
    };
    let data = pack(scene, &job)?;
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
        if opts.grouped_lights {
            br_render_grouped(job, buffers)
        } else {
            br_render(job, buffers)
        }
    };
    if status != 0 {
        return Err("device render failed".into());
    }
    opts.write(pixels.into_iter().map(|[r, g, b, _]| [r, g, b]))?;
    eprintln!(
        "triangles={n} total_ms={:.3}",
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
