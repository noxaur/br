//! Sample ranges, shutter integration and output transforms shared by all launchers.
mod catcher;
mod glow;
use crate::{Options, Result, Scene, Vec3};
pub use glow::FogGlow;
use std::io::{BufWriter, Write};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(u8)]
pub enum Pass {
    #[default]
    Combined,
    Alpha,
    Depth,
    Normal,
    Albedo,
    ShadingNormal,
    Samples,
    Matte,
    MatteAlpha,
    Reference,
    Background,
    Coverage,
    ShadowCatcher,
    Direct,
    Indirect,
}

#[derive(Clone, Default)]
pub struct Film {
    pub pass: Pass,
    pub transparent: bool,
    pub denoise: bool,
    pub srgb: bool,
    pub agx: bool,
    pub oidn: bool,
    pub adaptive: Option<f32>,
    /// Absolute sample indices of a Cycles adaptive half-buffer.
    pub adaptive_indices: std::sync::Arc<[u32]>,
    pub converged: std::sync::Arc<[bool]>,
    /// One table for the full sample sequence, shared by passes and snapshots.
    pub tabulated: std::sync::Arc<[[f32; 2]]>,
    pub exposure: f32,
    pub multilayer: bool,
    /// OCIO look and display for `--view agx` (Blender's Look and Display Device).
    pub look: Option<String>,
    pub display: Option<String>,
    /// Blender's view Gamma: display values are raised to 1 / gamma after the view transform.
    pub gamma: f32,
}

impl Film {
    pub(crate) fn parse(args: &mut Vec<std::ffi::OsString>) -> Result<Self> {
        let mut film = Self {
            gamma: 1.,
            ..Self::default()
        };
        // An OCIO name: printable ASCII, so it can travel as one bridge argument.
        let name = |value: &str, what: &str| -> Result<String> {
            if value.is_empty()
                || value.len() > 128
                || !value.chars().all(|c| (' '..='~').contains(&c))
            {
                return Err(format!("expected {what} NAME, a printable OCIO name"));
            }
            Ok(value.to_string())
        };
        while let Some(flag) = args.get(1).and_then(|a| a.to_str()) {
            let value = args.get(2).and_then(|s| s.to_str()).unwrap_or("");
            let n = match flag {
                "--pass" => {
                    film.pass = match value {
                        "combined" => Pass::Combined,
                        "shadow-catcher" => Pass::ShadowCatcher,
                        "matte" => Pass::Matte,
                        "matte-alpha" => Pass::MatteAlpha,
                        "direct" => Pass::Direct,
                        "indirect" => Pass::Indirect,
                        "alpha" => Pass::Alpha,
                        "depth" => Pass::Depth,
                        "normal" => Pass::Normal,
                        "albedo" => Pass::Albedo,
                        "shading-normal" => Pass::ShadingNormal,
                        "samples" => Pass::Samples,
                        _ => return Err("expected --pass combined|alpha|depth|normal|albedo|shading-normal|samples|shadow-catcher|matte|matte-alpha|direct|indirect".into()),
                    };
                    2
                }
                "--oidn" => {
                    film.oidn = true;
                    1
                }
                "--adaptive" => {
                    film.adaptive = Some(
                        value
                            .parse::<f32>()
                            .ok()
                            .filter(|v| *v > 0. && *v <= 1.)
                            .ok_or("expected --adaptive relative error in (0,1]")?,
                    );
                    2
                }
                "--denoise" => {
                    film.denoise = true;
                    1
                }
                "--transparent" => {
                    film.transparent = true;
                    1
                }
                "--multilayer" => {
                    film.multilayer = true;
                    1
                }
                "--view" => {
                    film.agx = value == "agx";
                    film.srgb = match value {
                        "srgb" => true,
                        "linear" | "agx" => false,
                        _ => return Err("expected --view linear|srgb|agx".into()),
                    };
                    2
                }
                "--look" => {
                    film.look = Some(name(value, "--look")?);
                    2
                }
                "--display" => {
                    film.display = Some(name(value, "--display")?);
                    2
                }
                "--gamma" => {
                    film.gamma = value
                        .parse()
                        .ok()
                        .filter(|v: &f32| *v > 0. && *v <= 5.)
                        .ok_or("expected --gamma in (0,5]")?;
                    2
                }
                "--exposure" => {
                    film.exposure = value
                        .parse()
                        .ok()
                        .filter(|v| (-32.0..=32.0).contains(v))
                        .ok_or("expected --exposure in [-32,32]")?;
                    2
                }
                _ => break,
            };
            args.drain(1..=n);
        }
        if film.oidn && film.denoise {
            return Err("select either --oidn or --denoise".into());
        }
        if (film.look.is_some() || film.display.is_some()) && !film.agx {
            return Err("--look and --display apply to --view agx".into());
        }
        if film.gamma != 1. && !(film.agx || film.srgb) {
            return Err("--gamma applies to --view srgb or agx".into());
        }
        if film.pass != Pass::Combined
            && (film.oidn
                || film.agx
                || film.denoise
                || film.srgb
                || film.exposure != 0.
                || film.gamma != 1.)
        {
            return Err("display transforms and denoising require --pass combined".into());
        }
        if film.adaptive.is_some() && !matches!(film.pass, Pass::Combined | Pass::Samples) {
            return Err("--adaptive requires combined or samples".into());
        }
        Ok(film)
    }
}

type Image = Vec<[f32; 3]>;
impl Options {
    /// Absolute sequence index, including holes in adaptive half-buffers.
    pub fn sample_index(&self, index: usize) -> u32 {
        self.film
            .adaptive_indices
            .get(index)
            .copied()
            .unwrap_or(self.sample_start + index as u32)
    }

    pub fn develop(
        &self,
        gpu: bool,
        mut render: impl FnMut(Scene, &Self) -> Result<Image>,
    ) -> Result<()> {
        self.develop_prepared(gpu, |_| (), |scene, _, opts| render(scene.clone(), opts))
    }

    /// Prepare acceleration and its triangle order together. A static scene
    /// keeps both across all callbacks. Moving snapshots own fresh pairs.
    pub fn develop_prepared<T>(
        &self,
        gpu: bool,
        mut prepare: impl FnMut(&mut [crate::Triangle]) -> T,
        mut render: impl FnMut(&Scene, &T, &Self) -> Result<Image>,
    ) -> Result<()> {
        let exr = self
            .output
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("exr"));
        if self.film.multilayer && (!exr || self.film.pass != Pass::Combined) {
            return Err("--multilayer requires combined EXR output".into());
        }
        let mut scene = Scene::load(&self.scene, gpu)?;
        let moving =
            scene.shutter.is_some() || scene.camera_motion.is_some() || scene.geometry_motion();
        let transparent = self.film.transparent || scene.transparent_film;
        let film_gain = scene.film_exposure.unwrap_or(1.);
        let aspect = scene.pixel_aspect.unwrap_or(1.) as f32;
        // A frame uses one immutable scene revision, including when the input is a FIFO.
        let combined = self.film.pass == Pass::Combined;
        let catchers = scene.visibility.values().any(|v| v[2] & 48 == 16);
        let resolve = catchers
            && matches!(
                self.film.pass,
                Pass::Combined | Pass::Alpha | Pass::ShadowCatcher
            );
        let has_alpha = transparent
            || catchers
            || scene.visibility.values().any(|v| v[2] & 32 != 0)
            || scene.shaders.iter().flatten().any(|s| s.binds_holdout());
        let need_alpha = has_alpha
            && combined
            && (exr || self.film.srgb || self.film.agx || self.film.denoise || self.film.oidn);
        if self.spp != self.sample_total
            && (self.film.adaptive.is_some() || self.film.oidn || self.film.agx)
        {
            return Err("adaptive sampling, OIDN and AgX require a complete sample range".into());
        }
        let total = self.sample_total;
        let count = if moving {
            total.min(scene.shutter.as_ref().map_or(16, |s| s.count()))
        } else {
            1
        };
        // Each adaptive batch visits every shutter interval. Stopping early must
        // never truncate the shutter to the beginning of a moving exposure.
        // Cycles sample/pattern.h sample_is_class_A. Keep the global
        // index for every dimension, including shutter and pixel jitter.
        let class_a = |s: u32| (s & 0xaaaa_aaaa).count_ones() & 1 != 0;
        // Keep intermediate checkpoints aligned to complete four-sample
        // groups when possible. The last batch includes the exact remainder.
        let interval = |start: u32, end: u32, i: u32, batches: u32| {
            let size = end - start;
            let offset = |n: u32| {
                let k = (u64::from(size) * u64::from(n) / u64::from(batches)) as u32;
                start
                    + if n < batches && size >= 4 * batches {
                        k & !3
                    } else {
                        k
                    }
            };
            offset(i)..offset(i + 1)
        };
        let catcher_pass = scene.catcher_pass;
        let glow = scene.glow;
        let indirect = self.film.adaptive.is_some() && {
            // Equal black halves give no information about an indirect
            // emitter which a path has yet to find.
            scene.shaders.iter().any(Option::is_some)
                || !scene.media.is_empty()
                || ((scene.materials.iter().any(|&m| m != Vec3::ZERO)
                    || scene.special.iter().any(Option::is_some))
                    && (scene.emission.iter().any(Option::is_some)
                        || scene.special.iter().flatten().any(|m| {
                            matches!(m.kind, crate::scene::Special::ImageEmission { .. })
                        })
                        || !scene.suns.is_empty()
                        || !scene.lights.is_empty()))
        };
        let fixed = (!moving).then(|| prepare(&mut scene.triangles));
        let mut table: Option<std::sync::Arc<[[f32; 2]]>> = None;
        let mut integrate = |pass,
                             batch: Option<(u32, u32, &[bool], Option<bool>)>|
         -> Result<Image> {
            let mut samples = 0;
            let mut sum = Vec::<[f64; 3]>::new();
            for k in 0..count {
                let start = k * total / count;
                let end = (k + 1) * total / count;
                let (lo, hi) = if let Some((i, batches, _, _)) = batch {
                    let range = interval(start, end, i, batches);
                    (range.start, range.end)
                } else {
                    (
                        start.max(self.sample_start),
                        end.min(self.sample_start + self.spp),
                    )
                };
                if lo >= hi {
                    continue;
                }
                let mut opts = self.clone();
                opts.sample_start = lo;
                opts.spp = hi - lo;
                if let Some((_, _, _, Some(class))) = batch {
                    opts.film.adaptive_indices =
                        (lo..hi).filter(|&s| class_a(s) == class).collect();
                    opts.spp = opts.film.adaptive_indices.len() as u32;
                    if opts.spp == 0 {
                        continue;
                    }
                }
                // Depth is a single camera sample, even for moving shutters.
                if pass == Pass::Depth {
                    opts.spp = 1;
                }
                samples += opts.spp;
                if let Some((_, _, mask, _)) = batch {
                    opts.film.converged = mask.into();
                }
                // Global shutters need just one snapshot per sample bin. A
                // rolling shutter selects a snapshot for each scanline and
                // uses the same absolute sample range across all of them.
                let rows = scene
                    .shutter
                    .as_ref()
                    .and_then(|shutter| shutter.scanlines(k, count, self.height));
                let snapshots = if rows.is_some() {
                    scene.shutter.as_ref().unwrap().count()
                } else {
                    1
                };
                for index in 0..snapshots {
                    if rows.as_ref().is_some_and(|r| !r.contains(&index)) {
                        continue;
                    }
                    let (bin, bins) = if rows.is_some() {
                        (index, snapshots)
                    } else {
                        (k, count)
                    };
                    let mut snapshot;
                    let prepared;
                    let (scene, acceleration) = if let Some(fixed) = &fixed {
                        (&mut scene, fixed)
                    } else {
                        snapshot = if let Some(shutter) = &scene.shutter {
                            shutter.evaluate(bin, bins, &scene, gpu)?
                        } else {
                            scene.clone()
                        };
                        let scene = &mut snapshot;
                        let t = if rows.is_some() {
                            (bin as f64 + 0.5) / bins as f64
                        } else {
                            ((k * total / count) + ((k + 1) * total / count)) as f64
                                / (2. * total as f64)
                        };
                        scene.sample_geometry(t)?;
                        if let Some([a, b]) = scene.camera_motion {
                            let basis = |[_, d, u]: [Vec3; 3]| {
                                let z = -d.unit();
                                let x = u.cross(z).unit();
                                [x, z.cross(x), z]
                            };
                            let [_, up, back] =
                                crate::scene::interpolate_frame(basis(a), basis(b), t);
                            scene.eye = a[0] * (1. - t) + b[0] * t;
                            scene.target = scene.eye - back;
                            scene.up = up;
                        }
                        prepared = prepare(&mut scene.triangles);
                        (scene, &prepared)
                    };
                    scene.pass = pass;
                    scene.transparent_film = transparent;
                    if scene.tabulated_film {
                        opts.film.tabulated = table
                            .get_or_insert_with(|| {
                                std::sync::Arc::from(crate::tabulated::film_table(total))
                            })
                            .clone();
                    }
                    // A rolling shutter uses this snapshot only on the selected rows.
                    let previous_mask = opts.film.converged.clone();
                    if let Some(rows) = &rows {
                        let mut mask = if previous_mask.is_empty() {
                            vec![false; self.width * self.height]
                        } else {
                            previous_mask.to_vec()
                        };
                        for (row, &sample) in mask.chunks_mut(self.width).zip(rows) {
                            if sample != index {
                                row.fill(true);
                            }
                        }
                        opts.film.converged = mask.into();
                    }
                    let frame = render(scene, acceleration, &opts)?;
                    opts.film.converged = previous_mask;
                    if rows.is_none() && (pass == Pass::Depth || count == 1 || opts.spp == self.spp)
                    {
                        return Ok(frame);
                    }
                    if sum.is_empty() {
                        sum.resize(frame.len(), [0.; 3]);
                    }
                    for (y, (dst, src)) in sum
                        .chunks_mut(self.width)
                        .zip(frame.chunks(self.width))
                        .enumerate()
                    {
                        if rows.as_ref().is_some_and(|r| r[y] != index) {
                            continue;
                        }
                        for (px, c) in dst.iter_mut().zip(src) {
                            for i in 0..3 {
                                px[i] += c[i] as f64 * opts.spp as f64;
                            }
                        }
                    }
                }
                if pass == Pass::Depth {
                    break;
                }
            }
            if samples == 0 {
                return Ok(Vec::new());
            }
            Ok(sum
                .into_iter()
                .map(|p| p.map(|c| (c / samples as f64) as f32))
                .collect())
        };
        let mut counts = if self.film.adaptive.is_some()
            || self.film.multilayer
            || self.film.pass == Pass::Samples
        {
            vec![[self.spp as f32; 3]; self.width * self.height]
        } else {
            Vec::new()
        };
        let mut stops = Vec::new();
        let mut rgb = if let Some(error) = self.film.adaptive {
            let batches = (total / count).clamp(1, 64);
            let mut sum = vec![[0f64; 3]; counts.len()];
            let mut aux = sum.clone();
            let mut m2 = sum.clone();
            let mut draws = 0u32;
            let mut done = vec![false; counts.len()];
            let mut samples = 0;
            for i in 0..batches {
                let mut weight = [0u32; 2];
                for k in 0..count {
                    for s in interval(k * total / count, (k + 1) * total / count, i, batches) {
                        weight[usize::from(class_a(s))] += 1;
                    }
                }
                for (class, n) in weight.into_iter().enumerate() {
                    if n == 0 {
                        continue;
                    }
                    let frame =
                        integrate(Pass::Combined, Some((i, batches, &done, Some(class == 1))))?;
                    samples += n;
                    draws += 1;
                    for (j, p) in frame.iter().enumerate() {
                        if done[j] {
                            continue;
                        }
                        for c in 0..3 {
                            let value = f64::from(p[c]) * f64::from(n);
                            // Keep the variance guard. A partly covered
                            // pixel can match both halves by chance.
                            if samples > n {
                                let delta = f64::from(p[c]) - sum[j][c] / f64::from(samples - n);
                                m2[j][c] += delta * delta * f64::from(n) * f64::from(samples - n)
                                    / f64::from(samples);
                            }
                            sum[j][c] += value;
                            if class == 1 {
                                aux[j][c] += 2. * value;
                            }
                        }
                    }
                }
                stops.push(samples);
                for j in 0..done.len() {
                    if done[j] {
                        continue;
                    }
                    counts[j] = [samples as f32; 3];
                    if samples < 16 || samples % 4 != 0 {
                        continue;
                    }
                    let scale = f64::from(film_gain) / f64::from(samples);
                    let intensity = sum[j].iter().sum::<f64>() * scale;
                    if indirect && intensity == 0. {
                        continue;
                    }
                    let difference =
                        (0..3).map(|c| (sum[j][c] - aux[j][c]).abs()).sum::<f64>() * scale;
                    let norm = if intensity < 1. {
                        intensity.sqrt()
                    } else {
                        intensity
                    };
                    done[j] = difference < f64::from(error) * (0.0001 + norm)
                        && (0..3).all(|c| {
                            let mean = sum[j][c] / f64::from(samples);
                            let tolerance = f64::from(error) * mean.abs().max(0.01);
                            m2[j][c]
                                <= tolerance * tolerance * f64::from(samples) * f64::from(draws - 1)
                        });
                }
                if done.iter().all(|&v| v) {
                    break;
                }
            }
            // A batch mean can exceed f32 even if the full mean fits.
            // Such pixels never converge. Recover them with fixed sampling
            // so the backend divides by the full count before conversion.
            if sum.iter().flatten().any(|x| !x.is_finite()) {
                let fixed = integrate(Pass::Combined, None)?;
                for (p, full) in sum.iter_mut().zip(fixed) {
                    if p.iter().any(|v| !v.is_finite()) {
                        *p = full.map(|x| f64::from(x) * f64::from(samples));
                    }
                }
            }
            sum.into_iter()
                .zip(&counts)
                .map(|(p, n)| p.map(|x| (x / f64::from(n[0])) as f32))
                .collect()
        } else if self.film.pass == Pass::Samples {
            Vec::new()
        } else {
            let pass = if resolve || self.film.pass == Pass::Indirect {
                Pass::Combined
            } else {
                self.film.pass
            };
            integrate(pass, None)?
        };
        if self.film.pass == Pass::Samples {
            rgb = std::mem::take(&mut counts);
        }
        // Replay the same accepted sample batches for every component of a quotient.
        let mut plane = |pass| -> Result<Image> {
            if stops.is_empty() {
                return integrate(pass, None);
            }
            let batches = (total / count).clamp(1, 64);
            let mut result = vec![[0.; 3]; counts.len()];
            let mut start = 0;
            for (i, &end) in stops.iter().enumerate() {
                let done: Vec<_> = counts.iter().map(|p| p[0] <= start as f32).collect();
                let frame = integrate(pass, Some((i as u32, batches, &done, None)))?;
                for (j, px) in result.iter_mut().enumerate() {
                    if !done[j] {
                        for c in 0..3 {
                            px[c] += frame[j][c] * (end - start) as f32 / counts[j][0];
                        }
                    }
                }
                start = end;
            }
            Ok(result)
        };
        let mut alpha = None;
        let mut layers = if resolve {
            let layers = catcher::Layers::resolve(
                &mut rgb,
                &mut alpha,
                transparent,
                catcher_pass,
                &mut plane,
            )?;
            if self.film.pass == Pass::Alpha {
                rgb = alpha.take().unwrap();
            }
            if self.film.pass == Pass::ShadowCatcher {
                rgb = layers.shadow.clone();
            }
            Some(layers)
        } else {
            if self.film.pass == Pass::ShadowCatcher {
                rgb.fill([1.; 3]);
            }
            if self.film.pass == Pass::Indirect {
                for (p, d) in rgb.iter_mut().zip(plane(Pass::Direct)?) {
                    for c in 0..3 {
                        p[c] -= d[c];
                    }
                }
            }
            if need_alpha || (exr && self.film.pass == Pass::Matte) {
                alpha = Some(plane(if combined {
                    Pass::Coverage
                } else {
                    Pass::MatteAlpha
                })?);
            }
            None
        };
        if let Some(a) = &mut alpha {
            for p in a {
                *p = p.map(|v| v.clamp(0., 1.));
            }
        }
        if matches!(self.film.pass, Pass::Alpha | Pass::MatteAlpha) {
            for p in &mut rgb {
                *p = p.map(|v| v.clamp(0., 1.));
            }
        }
        if self.film.pass == Pass::Matte {
            for p in &mut rgb {
                *p = p.map(|v| v * film_gain);
            }
        }
        let guides = self.film.oidn || self.film.multilayer;
        let albedo = guides.then(|| integrate(Pass::Albedo, None)).transpose()?;
        let shading = guides
            .then(|| integrate(Pass::ShadingNormal, None))
            .transpose()?;
        if combined {
            if self.film.denoise {
                rgb = bilateral(&rgb, self.width, self.height, alpha.as_deref());
            }
            if self.film.oidn {
                let mut filtered = self.bridge(
                    "oidn",
                    &[&rgb, albedo.as_ref().unwrap(), shading.as_ref().unwrap()],
                )?;
                if let Some(mask) = &alpha {
                    // Keep additive emission and exact background where coverage is zero.
                    for ((p, a), raw) in filtered.iter_mut().zip(mask).zip(&rgb) {
                        if a[0] == 0. {
                            *p = *raw;
                        }
                    }
                }
                rgb = filtered;
            }
            if let Some(glow) = glow {
                if self.spp != self.sample_total {
                    return Err("fog glow requires a complete sample range".into());
                }
                glow.apply(&mut rgb, self.width, self.height)?;
            }
            // Blender's view Gamma acts on display values (see film_bridge.py for AgX).
            let inverse = 1. / self.film.gamma;
            let gamma = |y: f32| {
                if inverse == 1. {
                    y
                } else {
                    y.max(0.).powf(inverse)
                }
            };
            if self.film.srgb || self.film.exposure != 0. || film_gain != 1. {
                let gain = film_gain * self.film.exposure.exp2();
                for (i, px) in rgb.iter_mut().enumerate() {
                    // Apply nonlinear views to straight color, then restore coverage.
                    // Zero-alpha emissive volumes may still contribute radiance.
                    let coverage = alpha.as_ref().map_or(1., |a| a[i][0]);
                    let scale = if coverage > 0. { coverage } else { 1. };
                    *px = px.map(|x| {
                        let x = x * gain;
                        if !self.film.srgb {
                            x
                        } else {
                            let x = x / scale;
                            let y = if x <= 0.0031308 {
                                12.92 * x
                            } else {
                                1.055 * x.powf(1. / 2.4) - 0.055
                            };
                            scale * gamma(y)
                        }
                    });
                }
            }
        }
        if self.film.agx {
            let scale = |i: usize| {
                alpha
                    .as_ref()
                    .map_or(1., |a| if a[i][0] > 0. { a[i][0] } else { 1. })
            };
            for (i, p) in rgb.iter_mut().enumerate() {
                *p = p.map(|x| x / scale(i));
            }
            rgb = self.bridge("agx", &[&rgb])?;
            for (i, p) in rgb.iter_mut().enumerate() {
                *p = p.map(|x| x * scale(i));
            }
        }
        if !exr {
            return self.write(rgb.into_iter());
        }
        let depth = self
            .film
            .multilayer
            .then(|| integrate(Pass::Depth, None))
            .transpose()?;
        let normal = self
            .film
            .multilayer
            .then(|| integrate(Pass::Normal, None))
            .transpose()?;
        let mut channels = vec![("B", &rgb, 2), ("G", &rgb, 1), ("R", &rgb, 0)];
        if combined || self.film.pass == Pass::Matte {
            channels.insert(
                0,
                (
                    "A",
                    alpha.as_ref().unwrap_or(&rgb),
                    if alpha.is_some() { 0 } else { 3 },
                ),
            );
        }
        if let (Some(z), Some(n)) = (&depth, &normal) {
            for (channel, name) in channels.iter_mut().zip([
                "ViewLayer.Combined.A",
                "ViewLayer.Combined.B",
                "ViewLayer.Combined.G",
                "ViewLayer.Combined.R",
            ]) {
                channel.0 = name;
            }
            channels.extend([
                ("ViewLayer.Depth.Z", z, 0),
                ("ViewLayer.Normal.X", n, 0),
                ("ViewLayer.Normal.Y", n, 1),
                ("ViewLayer.Normal.Z", n, 2),
            ]);
            let a = albedo.as_ref().unwrap();
            let n = shading.as_ref().unwrap();
            channels.extend([
                ("ViewLayer.Denoising Albedo.R", a, 0),
                ("ViewLayer.Denoising Albedo.G", a, 1),
                ("ViewLayer.Denoising Albedo.B", a, 2),
                ("ViewLayer.Denoising Normal.X", n, 0),
                ("ViewLayer.Denoising Normal.Y", n, 1),
                ("ViewLayer.Denoising Normal.Z", n, 2),
                ("ViewLayer.Sample Count.X", &counts, 0),
            ]);
            if let Some(l) = &mut layers {
                for p in &mut l.matte {
                    *p = p.map(|v| v * film_gain);
                }
                channels.extend([
                    ("ViewLayer.Shadow Catcher.R", &l.shadow, 0),
                    ("ViewLayer.Shadow Catcher.G", &l.shadow, 1),
                    ("ViewLayer.Shadow Catcher.B", &l.shadow, 2),
                    ("ViewLayer.Shadow Catcher Matte.R", &l.matte, 0),
                    ("ViewLayer.Shadow Catcher Matte.G", &l.matte, 1),
                    ("ViewLayer.Shadow Catcher Matte.B", &l.matte, 2),
                    ("ViewLayer.Shadow Catcher Matte.A", &l.alpha, 0),
                ]);
            }
            channels.sort_by_key(|c| c.0);
        }
        self.exr(&channels, aspect)
            .map_err(|e| format!("cannot write {}: {e}", self.output.display()))
    }

    fn bridge(&self, mode: &str, planes: &[&Image]) -> Result<Image> {
        use std::process::{Command, Stdio};
        let python = std::env::var_os("BR_FILM_PYTHON").unwrap_or_else(|| "python3".into());
        let mut child = Command::new(python)
            .args(["-c", include_str!("film_bridge.py"), mode])
            .arg(self.width.to_string())
            .arg(self.height.to_string())
            .args(if mode == "agx" {
                vec![
                    self.film.display.clone().unwrap_or_else(|| "sRGB".into()),
                    self.film.look.clone().unwrap_or_default(),
                    self.film.gamma.to_string(),
                ]
            } else {
                Vec::new()
            })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{mode}: unable to start BR_FILM_PYTHON: {e}"))?;
        let sent = (|| -> std::io::Result<()> {
            let mut writer = BufWriter::new(child.stdin.take().unwrap());
            for plane in planes {
                for c in plane.iter().flatten() {
                    writer.write_all(&c.to_ne_bytes())?;
                }
            }
            writer.flush()
        })();
        let output = child
            .wait_with_output()
            .map_err(|e| format!("{mode}: {e}"))?;
        if !output.status.success()
            || sent.is_err()
            || output.stdout.len() != self.width * self.height * 12
        {
            return Err(format!(
                "{mode} failed, check BR_FILM_PYTHON and {}",
                if mode == "agx" {
                    "PyOpenColorIO, NumPy and OCIO config"
                } else {
                    "BR_OIDN_LIBRARY (Open Image Denoise 2)"
                }
            ));
        }
        let image: Image = output
            .stdout
            .as_chunks::<12>()
            .0
            .iter()
            .map(|p| {
                std::array::from_fn(|i| f32::from_ne_bytes(p[4 * i..4 * i + 4].try_into().unwrap()))
            })
            .collect();
        if !image.iter().flatten().all(|c| c.is_finite()) {
            return Err(format!("{mode} produced nonfinite values"));
        }
        Ok(image)
    }

    // OpenEXR v2, uncompressed scanlines, FLOAT channels in lexicographic order.
    fn exr(&self, channels: &[(&str, &Image, usize)], aspect: f32) -> std::io::Result<()> {
        let mut out = BufWriter::new(self.open_output()?);
        let mut h = Vec::<u8>::new();
        h.extend(20000630u32.to_le_bytes());
        h.extend(2u32.to_le_bytes());
        let mut attr = |name: &str, kind: &str, value: &[u8]| {
            h.extend(format!("{name}\0{kind}\0").as_bytes());
            h.extend((value.len() as u32).to_le_bytes());
            h.extend(value);
        };
        let mut list = Vec::new();
        for (name, _, _) in channels {
            list.extend(name.as_bytes());
            list.push(0);
            for n in [2u32, 0, 1, 1] {
                list.extend(n.to_le_bytes());
            }
        }
        list.push(0);
        attr("channels", "chlist", &list);
        attr("compression", "compression", &[0]);
        let window = [0, 0, self.width as u32 - 1, self.height as u32 - 1]
            .map(u32::to_le_bytes)
            .concat();
        attr("dataWindow", "box2i", &window);
        attr("displayWindow", "box2i", &window);
        attr("lineOrder", "lineOrder", &[0]);
        attr("pixelAspectRatio", "float", &aspect.to_le_bytes());
        attr("screenWindowCenter", "v2f", &[0; 8]);
        attr("screenWindowWidth", "float", &1f32.to_le_bytes());
        h.push(0);
        out.write_all(&h)?;
        let size = self.width * channels.len() * 4;
        for y in 0..self.height {
            let offset = (h.len() + 8 * self.height + y * (size + 8)) as u64;
            out.write_all(&offset.to_le_bytes())?;
        }
        for y in 0..self.height {
            out.write_all(&(y as u32).to_le_bytes())?;
            out.write_all(&(size as u32).to_le_bytes())?;
            let start = (self.height - 1 - y) * self.width;
            for &(_, image, i) in channels {
                for p in &image[start..start + self.width] {
                    out.write_all(&p.get(i).copied().unwrap_or(1.).to_le_bytes())?;
                }
            }
        }
        out.flush()
    }
}

fn bilateral(src: &[[f32; 3]], w: usize, h: usize, alpha: Option<&[[f32; 3]]>) -> Image {
    let mut dst = Vec::with_capacity(src.len());
    for (i, &p) in src.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let mut sum = Vec3::ZERO;
        let mut weight = 0.;
        let center = Vec3::from(p);
        let scale = 0.08 + 0.2 * center.length();
        for v in y.saturating_sub(2)..=(y + 2).min(h - 1) {
            for u in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                let j = v * w + u;
                if alpha.is_some_and(|a| (a[i][0] - a[j][0]).abs() > 0.05) {
                    continue;
                }
                let q = Vec3::from(src[j]);
                let delta = q - center;
                let distance = (v.abs_diff(y).pow(2) + u.abs_diff(x).pow(2)) as f64;
                let k = (-distance / 4. - delta.dot(delta) / (2. * scale * scale)).exp();
                sum = sum + q * k;
                weight += k;
            }
        }
        dst.push((sum * weight.recip()).array().map(|x| x as f32));
    }
    dst
}
