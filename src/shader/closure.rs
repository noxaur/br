//! A surface is a DAG, not a list of material properties. Edges refer to
//! earlier closures. Leaf parameters refer to typed value registers.
use super::{Frame, LIMIT, Vec3};

/// Numeric values are also carried in the device closure record.
#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum WalkMethod {
    RandomWalk = 0,
    Skin = 1,
    Legacy = 2,
}

#[derive(Clone, Copy)]
pub(super) enum Closure {
    Empty,
    Holdout,
    Diffuse([u8; 3], Normal, bool),
    Translucent([u8; 3], Normal),
    Toon([u8; 3], u8, u8, Normal, bool),
    // Color, roughness sigma: Cycles' energy-conserving Oren-Nayar (kernel/closure/bsdf_oren_nayar.h).
    OrenNayar([u8; 3], u8, Normal),
    Burley([u8; 3], u8, Normal),
    Refraction([u8; 3], u8, u8, Normal, bool),
    Transparent([u8; 3]),
    Portal([u8; 3], [u8; 3], [u8; 3]),
    Emission([u8; 3], Option<u8>),
    Principled([u8; 3], u8, u8, OpaqueFlags, Normal),
    Glass([u8; 3], u8, u8, Normal, GlassFlags),
    Anisotropic([u8; 3], u8, u8, OpaqueFlags, Normal, u8, u8, [u8; 3]),
    // Child, tint, weight, roughness, optional coat IOR (None for sheen), normal.
    Layer(u8, [u8; 3], u8, u8, Option<u8>, Normal, bool),
    Subsurface([u8; 3], u8, [u8; 3], Normal, Option<([u8; 3], WalkMethod)>),
    // Kind (0 reflection, 1 transmission, 2 Chiang), color or absorption,
    // parameters and optional tangent. Legacy: offset, roughness U, roughness V.
    // Chiang: roughness, radial roughness, coat, IOR, offset.
    // Huang (3): roughness, aspect, unused, IOR, offset and R/TT/TRT weights.
    Hair(u8, [u8; 3], [u8; 5], Normal, Normal),
    Add(u8, u8),
    Mix(u8, u8, u8),
}

#[derive(Clone, Copy)]
pub(super) struct OpaqueFlags {
    pub conductor: Option<[[u8; 3]; 2]>,
    pub edge: Option<[u8; 3]>,
    pub glossy: bool,
    pub ashikhmin: bool,
    pub beckmann: bool,
    pub multi: bool,
    pub film: Option<[u8; 3]>,
}

#[derive(Clone, Copy)]
pub(super) struct GlassOptics {
    pub film_dispersion: [u8; 3],
    pub amount: u8,
    pub rotation: u8,
    pub tangent: [u8; 3],
}

#[derive(Clone, Copy)]
pub(super) struct GlassFlags {
    pub beckmann: bool,
    pub optics: Option<GlassOptics>,
    pub multi: bool,
    pub medium: bool,
    pub principled: bool,
    pub sheet: Option<([u8; 3], u8, u8)>,
}

use Closure::*;
type Normal = Option<[u8; 3]>;

impl Closure {
    // Keep only reachable nodes, preserving topological order and sharing.
    pub(super) fn compile(nodes: &[Self], root: u8) -> Vec<Self> {
        let mut live = [false; LIMIT];
        live[root as usize] = true;
        for (i, node) in nodes.iter().enumerate().rev() {
            if !live[i] {
                continue;
            }
            match *node {
                Add(a, b) | Mix(a, b, _) => {
                    live[a as usize] = true;
                    live[b as usize] = true;
                }
                Layer(a, ..) => live[a as usize] = true,
                _ => (),
            }
        }
        let mut remap = [0; LIMIT];
        let mut result = Vec::new();
        for (i, &node) in nodes.iter().enumerate() {
            if !live[i] {
                continue;
            }
            remap[i] = result.len() as u8;
            result.push(match node {
                Add(a, b) => Add(remap[a as usize], remap[b as usize]),
                Mix(a, b, f) => Mix(remap[a as usize], remap[b as usize], f),
                Layer(a, c, w, r, ior, n, spec) => Layer(remap[a as usize], c, w, r, ior, n, spec),
                leaf => leaf,
            });
        }
        result
    }

    fn normal(self) -> Normal {
        match self {
            Diffuse(_, n, _)
            | Translucent(_, n)
            | Toon(_, _, _, n, _)
            | OrenNayar(_, _, n)
            | Burley(_, _, n)
            | Refraction(_, _, _, n, _)
            | Principled(_, _, _, _, n)
            | Glass(_, _, _, n, _)
            | Anisotropic(_, _, _, _, n, ..)
            | Subsurface(_, _, _, n, _)
            | Layer(_, _, _, _, _, n, _) => n,
            _ => None,
        }
    }

    // GPU lowering. The CPU reference interpreter consumes the typed IR directly.
    pub(super) fn pack(self, glass_offset: f32, boundary: u8) -> [Frame; 3] {
        let mut extra = [0.; 4];
        let mut axis = 0.;
        let normal = self.normal();
        let (op, rgb, x, y, z) = match self {
            Holdout => (16, [0; 3], 0, 0, 0),
            Empty => (0, [0; 3], 0, 0, 0),
            Diffuse(c, _, weight) => (1, c, u8::from(weight), 0, 0),
            Translucent(c, _) => (12, c, 0, 0, 0),
            Toon(c, a, b, _, variant) => (13, c, a, b, variant.into()),
            OrenNayar(c, a, _) => (17, c, a, 0, 0),
            Burley(c, a, _) => (17, c, a, 0, 1),
            Refraction(c, a, b, _, variant) => (14, c, a, b, variant.into()),
            Portal(c, p, d) => {
                extra[0] = super::pack_normal(Some(p));
                extra[1] = super::pack_normal(Some(d));
                (18, c, 0, 0, 0)
            }
            Transparent(c) => (2, c, boundary, 0, 0),
            Emission(c, s) => (3, c, s.unwrap_or_default(), u8::from(s.is_none()), 0),
            Principled(c, m, r, flags, _) => {
                extra[3] = super::pack_normal(flags.film);
                (4, c, m, r, u8::from(flags.multi))
            }
            Glass(c, ior, r, _, flags) => {
                extra[0] = glass_offset;
                extra[1] = f32::from(boundary.max(1));
                if let Some((spec, thickness, index)) = flags.sheet {
                    extra[0] = super::pack_normal(Some(spec));
                    extra[2] = f32::from(thickness);
                    extra[3] = f32::from(index);
                }
                if let Some(optics) = flags.optics {
                    extra[2] = super::pack_normal(Some(optics.film_dispersion));
                    extra[3] = super::pack_normal(Some(optics.tangent));
                    axis = super::pack_normal(Some([0, optics.amount, optics.rotation]));
                }
                (
                    5,
                    c,
                    ior,
                    r,
                    u8::from(flags.multi)
                        | (u8::from(flags.medium) << 1)
                        | (u8::from(flags.principled) << 2)
                        | (u8::from(flags.sheet.is_some()) << 3)
                        | (u8::from(flags.beckmann) << 4),
                )
            }
            Anisotropic(c, m, r, flags, _, a, rot, tangent) => {
                extra = [
                    a.into(),
                    rot.into(),
                    super::pack_normal(Some(tangent)),
                    super::pack_normal(flags.film),
                ];
                (11, c, m, r, u8::from(flags.multi))
            }
            Layer(a, c, w, r, ior, _, spec) => {
                extra[1] = u8::from(spec) as f32;
                extra[0] = ior.unwrap_or_default().into();
                (if ior.is_some() { 8 } else { 9 }, c, a, r, w)
            }
            Hair(kind, c, p, tangent, major) => {
                extra = [
                    p[3].into(),
                    p[4].into(),
                    super::pack_normal(tangent),
                    kind.into(),
                ];
                if kind == 3 {
                    return [
                        [15, c[0], c[1], c[2]].map(f32::from),
                        [
                            p[0].into(),
                            p[1].into(),
                            glass_offset,
                            super::pack_normal(major),
                        ],
                        extra,
                    ];
                }
                (15, c, p[0], p[1], p[2])
            }
            Subsurface(c, scale, radius, _, walk) => {
                extra[1] = super::pack_normal(walk.map(|w| w.0));
                extra[2] = walk.map_or(0., |w| w.1 as u8 as f32);
                extra[0] = super::pack_normal(Some(radius));
                (10, c, scale, 0, 0)
            }
            Add(a, b) => (6, [0; 3], a, b, 0),
            Mix(a, b, f) => (7, [0; 3], a, b, f),
        };
        // Physical conductors are fully metallic. Reuse the metallic
        // register and film slot for their two RGB optical constants.
        let (x, z) = if let Principled(_, _, _, flags, _) | Anisotropic(_, _, _, flags, ..) = self {
            let z = z
                | (u8::from(flags.beckmann) << 1)
                | (u8::from(flags.glossy) << 3)
                | (u8::from(flags.ashikhmin) << 4);
            if let Some(edge) = flags.edge {
                (super::pack_normal(Some(edge)), z | 32)
            } else if let Some([eta, k]) = flags.conductor {
                if let Some([t, ior, _]) = flags.film {
                    axis = super::pack_normal(Some([0, t, ior]));
                }
                extra[3] = super::pack_normal(Some(eta));
                (super::pack_normal(Some(k)), z | 4)
            } else {
                (f32::from(x), z)
            }
        } else {
            (f32::from(x), z)
        };
        [
            [op, rgb[0], rgb[1], rgb[2]].map(f32::from),
            [x, y.into(), f32::from(z) + axis, super::pack_normal(normal)],
            extra,
        ]
    }
}

#[derive(Default, Clone, Copy)]
pub struct Scattering {
    pub portal: Option<(Vec3, Vec3)>,
    pub color: Vec3,
    pub metallic: Option<f32>,
    pub multiscatter: bool,
    pub roughness: f32,
    pub ior: Option<f32>,
    pub weight: f32,
    pub pass: bool,
    pub translucent: bool,
    pub toon: Option<(f64, f64, bool)>,
    pub ggx_refraction: bool,
    /// Oren-Nayar roughness sigma, with `color` as the albedo.
    pub oren: Option<f64>,
    pub burley: Option<f64>,
    pub refraction: Option<f64>,
    pub attenuation: Vec3,
    pub medium: bool,
    pub transmission: bool,
    pub sheet_tint: Option<Vec3>,
    pub coat_ior: f64,
    pub sheen: bool,
    pub conductor: Option<[Vec3; 2]>,
    pub edge: Option<Vec3>,
    pub glossy: bool,
    pub ashikhmin: bool,
    pub beckmann: bool,
    pub tangent: Vec3,
    pub aspect: f64,
    pub radius: Vec3,
    pub walk: Option<(Vec3, WalkMethod)>,
    /// Thickness in nm, film index, substrate index (opaque only).
    pub film: Vec3,
    pub inv_abbe: f64,
    pub hair: Option<HairLobe>,
}

/// Cycles Hair BSDF (kind 0 reflection, 1 transmission: offset, roughness U,
/// roughness V) or Chiang Principled Hair (kind 2: roughness, radial
/// roughness, coat, IOR, offset). `tangent` is zero without a Tangent link.
#[derive(Clone, Copy)]
pub struct HairLobe {
    pub major: Vec3,
    pub kind: u8,
    pub params: [f32; 5],
    pub tangent: Vec3,
}

pub(super) fn interpret(
    nodes: &[Closure],
    registers: &[f32],
    ctx: super::Context<'_>,
    pick: f32,
    scatter: bool,
    pass: bool,
) -> super::Outputs {
    let read = |id: u8| registers[id as usize];
    let unit = |id| read(id).clamp(0., 1.);
    let axis = |n, tangent, a, rot| {
        let n = super::read_normal(n, registers).unwrap_or(ctx.normal);
        let axis = super::read_normal(Some(tangent), registers).unwrap_or(ctx.tangent);
        let x = (axis - n * n.dot(axis)).unit();
        let angle = read(rot) as f64 * std::f64::consts::TAU;
        if x.dot(x) < 1e-12 {
            return (Vec3::ZERO, 0.);
        }
        (
            x * angle.cos() + n.cross(x) * angle.sin(),
            (1. - 0.9 * unit(a) as f64).sqrt(),
        )
    };
    let mut weights = [[0f32; 3]; LIMIT];
    weights[nodes.len() - 1] = [1.; 3];
    let mut diffuse = [0.; 3];
    let mut average_normal = Vec3::ZERO;
    let mut data_weight = 0.;
    let mut diffuse_only = true;
    let mut holdout = [0.; 3];
    let mut transparent = [0.; 3];
    let mut emission = [0.; 3];
    let mut total = 0.;
    // Reverse accumulation combines every path to a shared child before visiting it.
    for (i, &node) in nodes.iter().enumerate().rev() {
        let w = weights[i];
        let magnitude = w.into_iter().fold(0f32, f32::max);
        if magnitude == 0. {
            continue;
        }
        match node {
            Empty => (),
            Holdout => {
                for j in 0..3 {
                    holdout[j] += w[j];
                }
            }
            Add(a, b) => {
                for j in 0..3 {
                    weights[a as usize][j] += w[j];
                    weights[b as usize][j] += w[j];
                }
            }
            Mix(a, b, f) => {
                let t = unit(f);
                for j in 0..3 {
                    weights[a as usize][j] += w[j] * (1. - t);
                    weights[b as usize][j] += w[j] * t;
                }
            }
            Layer(child, c, strength, r, ior, n, spec) => {
                let nv = super::read_normal(n, registers)
                    .unwrap_or(ctx.normal)
                    .dot(ctx.incoming)
                    .clamp(0., 1.);
                let amount = unit(strength);
                let (reflectance, depth) = if let Some(ior) = ior {
                    let eta = read(ior).clamp(1., 1000.) as f64;
                    (
                        crate::coat::fresnel(nv, eta) as f32,
                        (eta / (eta * eta - 1. + nv * nv).max(1e-12).sqrt()) as f32,
                    )
                } else {
                    let albedo = crate::sheen_ltc(nv, unit(r) as f64)[2] as f32;
                    let peak = c.map(unit).into_iter().fold(0f32, f32::max);
                    for weight in &mut weights[i] {
                        *weight *= albedo;
                    }
                    (albedo * peak, 0.)
                };
                for j in 0..3 {
                    let tint = if spec {
                        1.
                    } else if ior.is_some() {
                        unit(c[j]).powf(depth)
                    } else {
                        1.
                    };
                    weights[child as usize][j] +=
                        w[j] * ((1. - amount) + amount * (1. - reflectance) * tint);
                    weights[i][j] *= amount;
                }
                if scatter {
                    total += weights[i].into_iter().fold(0f32, f32::max);
                }
            }
            Emission(c, s) => {
                for j in 0..3 {
                    let value = read(c[j]);
                    emission[j] += w[j] * s.map_or(value, |id| value.max(0.) * read(id).max(0.));
                }
            }
            Transparent(c) => {
                for j in 0..3 {
                    transparent[j] += w[j] * read(c[j]).max(0.);
                }
            }
            Diffuse(c, None, weight) => {
                if scatter {
                    for j in 0..3 {
                        diffuse[j] += w[j]
                            * if weight {
                                read(c[j]).max(0.)
                            } else {
                                unit(c[j])
                            };
                    }
                }
            }
            Glass(c, ior, roughness, normal, flags)
                if flags.sheet.is_some() && ctx.path.depth > 0 =>
            {
                let eta = read(ior).clamp(1e-5, 1e5) as f64;
                let alpha = unit(roughness).powi(2) as f64;
                if crate::coat::sheet_alpha(alpha, eta) == 0. {
                    let (spec, thickness, index) = flags.sheet.unwrap();
                    let n = super::read_normal(normal, registers).unwrap_or(ctx.normal);
                    let film = Vec3(read(thickness) as f64, read(index) as f64, eta);
                    let (_, t) = crate::coat::sheet_terms(
                        n.dot(ctx.incoming),
                        c.map(unit).into(),
                        spec.map(unit).into(),
                        film,
                    );
                    for (j, x) in t.array().into_iter().enumerate() {
                        transparent[j] += w[j] * x as f32;
                    }
                }
                if scatter {
                    total += magnitude;
                }
            }
            Portal(..) => {
                if pass {
                    total += magnitude;
                }
            }
            Diffuse(_, Some(_), _)
            | Translucent(..)
            | Toon(..)
            | OrenNayar(..)
            | Burley(..)
            | Refraction(..)
            | Glass(..)
            | Principled(..)
            | Anisotropic(..)
            | Hair(..)
            | Subsurface(..) => {
                if scatter {
                    total += magnitude;
                }
            }
        }
        // Data passes integrate the closure set before random lobe selection.
        if !matches!(node, Empty | Holdout | Emission(..) | Add(..) | Mix(..)) {
            let mut weight = weights[i];
            if let Diffuse(c, ..)
            | Translucent(c, ..)
            | Transparent(c)
            | Portal(c, ..)
            | Glass(c, ..)
            | Refraction(c, ..)
            | Toon(c, ..)
            | OrenNayar(c, ..)
            | Burley(c, ..) = node
            {
                for j in 0..3 {
                    weight[j] *= read(c[j]).max(0.);
                }
            }
            let n = super::read_normal(node.normal(), registers).unwrap_or(ctx.normal);
            let sum = weight.iter().sum::<f32>();
            let diffuse_leaf = matches!(node, Diffuse(..) | OrenNayar(..) | Burley(..));
            diffuse_only &= diffuse_leaf || matches!(node, Transparent(..));
            // Cycles bsdf_alloc drops negligible diffuse closures.
            if !diffuse_leaf || sum / 3. >= 1e-5 {
                average_normal = average_normal + n * f64::from(sum);
                data_weight += sum / 3.;
            }
        }
    }
    // Integrate emission and straight-through shadows exactly. Sample one
    // remaining BSDF for both NEE and continuation, conditioning both PDFs
    // on that choice. Identical Lambertian lobes need only one estimate.
    let mut selected = Scattering {
        attenuation: Vec3::splat(1.),
        ..Default::default()
    };
    let mut normal = None;
    let d = diffuse.into_iter().fold(0f32, f32::max);
    let t = if pass {
        transparent.into_iter().fold(0f32, f32::max)
    } else {
        0.
    };
    let sum = total + d + t;
    let choice = pick * sum;
    if t > 0. && (choice < t || (d == 0. && total == 0.)) {
        selected.pass = true;
        selected.color = transparent.into();
        selected.weight = sum / t;
    } else if total == 0. || choice < t + d {
        selected.color = diffuse.into();
        selected.weight = if d == 0. { 0. } else { sum / d };
    } else {
        let mut end = t + d;
        for (i, &node) in nodes.iter().enumerate().rev() {
            let magnitude = weights[i].into_iter().fold(0f32, f32::max);
            if magnitude == 0. {
                continue;
            }
            if matches!(
                node,
                Empty
                    | Holdout
                    | Add(..)
                    | Mix(..)
                    | Emission(..)
                    | Transparent(..)
                    | Diffuse(_, None, _)
            ) {
                continue;
            }
            if matches!(node, Portal(..)) {
                if !pass {
                    continue;
                }
            } else if !scatter {
                continue;
            }
            selected = Scattering::default();
            match node {
                Portal(c, p, d) => {
                    selected.color = c.map(unit).into();
                    selected.portal = Some((p.map(read).into(), d.map(read).into()));
                }
                Translucent(c, n) | Toon(c, _, _, n, _) | Refraction(c, _, _, n, _) => {
                    normal = n;
                    selected.color = c.map(unit).into();
                    match node {
                        Toon(_, a, b, _, glossy) => {
                            selected.toon = Some((unit(a) as f64, unit(b) as f64, glossy))
                        }
                        Refraction(_, a, b, _, ggx) => {
                            selected.ggx_refraction = ggx;
                            selected.refraction = Some(read(a).clamp(1e-5, 1e5) as f64);
                            selected.roughness = unit(b);
                        }
                        _ => selected.translucent = true,
                    }
                }
                Burley(c, a, n) => {
                    normal = n;
                    selected.color = c.map(unit).into();
                    selected.burley = Some(unit(a) as f64);
                }
                OrenNayar(c, a, n) => {
                    normal = n;
                    selected.color = c.map(unit).into();
                    selected.oren = Some(unit(a) as f64);
                }
                Diffuse(c, Some(n), weight) => {
                    normal = Some(n);
                    selected = Scattering {
                        color: c
                            .map(|id| if weight { read(id).max(0.) } else { unit(id) })
                            .into(),
                        ..Default::default()
                    };
                }
                Layer(_, c, _, r, ior, n, spec) => {
                    if spec {
                        selected.edge = Some(c.map(unit).into());
                    }
                    normal = n;
                    selected.metallic = Some(0.);
                    selected.roughness = unit(r);
                    if let Some(id) = ior {
                        selected.coat_ior = read(id).clamp(1., 1000.) as f64;
                    } else {
                        selected.sheen = true;
                        selected.color = c.map(unit).into();
                    }
                }
                Hair(kind, c, p, tangent, major) => {
                    // The absorption coefficient is unbounded, unlike a color.
                    selected.color = if kind >= 2 {
                        c.map(|id| read(id).max(0.)).into()
                    } else {
                        c.map(unit).into()
                    };
                    selected.metallic = Some(0.);
                    selected.roughness = 1.;
                    selected.hair = Some(HairLobe {
                        major: Vec3::from(major.unwrap_or_default().map(read)),
                        kind,
                        params: p.map(read),
                        tangent: Vec3::from(tangent.unwrap_or_default().map(read)),
                    });
                }
                Subsurface(c, scale, radius, n, walk) => {
                    selected.walk = walk.map(|(ids, mode)| (Vec3::from(ids.map(read)), mode));
                    normal = n;
                    selected.color = c.map(unit).into();
                    selected.radius = radius
                        .map(|i| (read(i) * read(scale)).clamp(0., 1e6))
                        .into();
                }
                Principled(c, m, r, multi, n) | Anisotropic(c, m, r, multi, n, ..) => {
                    if let Anisotropic(_, _, _, _, _, a, rot, tangent) = node {
                        (selected.tangent, selected.aspect) = axis(n, tangent, a, rot);
                        if multi.glossy && selected.aspect > 0. {
                            let a = read(a).clamp(-0.99, 0.99) as f64;
                            selected.aspect = if a < 0. { 1. + a } else { (1. - a).recip() };
                        }
                    }
                    normal = n;
                    selected.color = c.map(unit).into();
                    selected.metallic = Some(unit(m));
                    selected.multiscatter = multi.multi;
                    selected.beckmann = multi.beckmann;
                    selected.glossy = multi.glossy;
                    selected.ashikhmin = multi.ashikhmin;
                    selected.edge = multi.edge.map(|v| Vec3::from(v.map(unit)));
                    selected.conductor = multi
                        .conductor
                        .map(|pair| pair.map(|v| Vec3::from(v.map(|i| read(i).max(0.)))));
                    if selected.conductor.is_some() {
                        selected.metallic = Some(1.);
                    }
                    if let Some(rgb) = multi.film {
                        selected.film = rgb.map(read).into();
                    }
                    selected.ior = None;
                    selected.roughness = unit(r);
                }
                Glass(c, ior, r, n, flags) => {
                    if let Some(o) = flags.optics {
                        let [thickness, index, inv_abbe] = o.film_dispersion.map(read);
                        selected.film = [thickness, index, 0.].into();
                        selected.inv_abbe = (if flags.principled {
                            inv_abbe.max(0.)
                        } else {
                            inv_abbe.clamp(0., 1.)
                        }) as f64;
                        (selected.tangent, selected.aspect) =
                            axis(n, o.tangent, o.amount, o.rotation);
                        if !flags.principled && selected.aspect > 0. {
                            let a = read(o.amount).clamp(-0.99, 0.99) as f64;
                            selected.aspect = if a < 0. { 1. + a } else { (1. - a).recip() };
                        }
                    }
                    if let Some((spec, thickness, index)) = flags.sheet {
                        selected.sheet_tint = Some(spec.map(unit).into());
                        selected.film = [read(thickness), read(index), read(ior)].into();
                    }
                    selected.medium = flags.medium;
                    selected.transmission = flags.principled;
                    selected.multiscatter = flags.multi;
                    selected.beckmann = flags.beckmann;
                    normal = n;
                    selected.color = c.map(unit).into();
                    selected.ior = Some(read(ior).clamp(1e-5, 1e5));
                    selected.metallic = None;
                    selected.roughness = unit(r);
                }
                _ => continue,
            }
            selected.weight = sum;
            selected.attenuation = weights[i].map(|x| x / magnitude).into();
            end += magnitude;
            if choice < end {
                break;
            }
        }
    }
    super::Outputs {
        average_normal: if average_normal.dot(average_normal) > 1e-30 {
            average_normal.unit()
        } else {
            ctx.normal
        },
        holdout: holdout.into(),
        transparent: transparent.into(),
        data_weight: if diffuse_only { data_weight } else { 0. },
        emission_color: Some(emission),
        emission_strength: 1.,
        scattering: Some(selected),
        normal: super::read_normal(normal, registers),
        ..Default::default()
    }
}
