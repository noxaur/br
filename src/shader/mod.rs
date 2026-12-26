// SPDX-License-Identifier: MIT AND Apache-2.0
// Integer Math adapted for br from Cycles integer_math.h, copyright 2026 Blender Authors.
//! Material-local value graphs. Lower in declaration order so every input
//! names a complete, typed value and no graph walk or recursion is needed.
//! One scalar register per instruction, at most three per source node.
use crate::{Frame, Image, Mapping, Result, Vec3};
use std::collections::HashMap;

mod closure;
use closure::Closure;
pub use closure::{HairLobe, WalkMethod};
mod context;
pub use context::{Context, PathState};
use context::{Field, shader_facing, shader_fresnel};
mod pattern;
mod procedural;
pub(crate) mod raycast;

const LIMIT: usize = 64;
const FIRST: usize = 7; // zero, world-space position xyz, UV xyz
include!(concat!(env!("OUT_DIR"), "/shader_ops.rs"));

fn safe_div(a: f32, b: f32) -> f32 {
    if b == 0. { 0. } else { a / b }
}
fn floor(a: f32) -> f32 {
    a.floor()
}
fn ceil(a: f32) -> f32 {
    a.ceil()
}
fn sqrt(a: f32) -> f32 {
    a.sqrt()
}
fn atan2(a: f32, b: f32) -> f32 {
    a.atan2(b)
}
fn safe_asin(a: f32) -> f32 {
    a.clamp(-1., 1.).asin()
}
fn sin(a: f32) -> f32 {
    a.sin()
}
fn cos(a: f32) -> f32 {
    a.cos()
}
fn safe_mod(a: f32, b: f32) -> f32 {
    if b == 0. { 0. } else { a % b }
}
// Integer sockets truncate their inputs. Keep intermediate arithmetic in
// wrapping 32-bit lanes, including the signed minimum divided by -1.
fn integer_math(op: u8, a: i32, b: i32, c: i32) -> i32 {
    match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_sub(b),
        2 => a.wrapping_mul(b),
        3 => a.wrapping_mul(b).wrapping_add(c),
        4..=9 if b == 0 => 0,
        4..=9 => {
            let q = a.wrapping_div(b);
            let r = a.wrapping_rem(b);
            let opposite = (a < 0) != (b < 0);
            match op {
                5 if opposite && r != 0 => q - 1,
                6 if !opposite && r != 0 => q + 1,
                7 if r.unsigned_abs() * 2 >= b.unsigned_abs() => q + if opposite { -1 } else { 1 },
                8 => r,
                9 if opposite && r != 0 => r + b,
                9 => r,
                _ => q,
            }
        }
        10 if b < 0 && a.unsigned_abs() != 1 => 0,
        10 => a.wrapping_pow(b as u32),
        11 => a.min(b),
        12 => a.max(b),
        13 => a.wrapping_abs(),
        14 => a.wrapping_neg(),
        15 => a.signum(),
        _ => {
            let (mut x, mut y) = (a.unsigned_abs(), b.unsigned_abs());
            while y != 0 {
                (x, y) = (y, x % y);
            }
            if op == 17 && x != 0 {
                (a.unsigned_abs() / x).wrapping_mul(b.unsigned_abs()) as i32
            } else {
                x as i32
            }
        }
    }
}

fn safe_floor_mod(a: f32, b: f32) -> f32 {
    if b == 0. { 0. } else { a - (a / b).floor() * b }
}
fn natural_log(a: f32) -> f32 {
    if a > 0. { a.ln() } else { 0. }
}
fn safe_pow(a: f32, b: f32) -> f32 {
    if b == 0. {
        1.
    } else if a == 0. || (a < 0. && b != b.floor()) {
        0.
    } else {
        a.powf(b)
    }
}
fn lower(a: f32, b: f32) -> f32 {
    a.min(b)
}
fn higher(a: f32, b: f32) -> f32 {
    a.max(b)
}

#[derive(Clone, Copy)]
enum Value {
    Scalar(u8),
    Integer(u8),
    Triple([u8; 3]),
}
impl Value {
    fn scalar(self) -> Result<u8> {
        match self {
            Self::Scalar(r) | Self::Integer(r) => Ok(r),
            _ => Err("expected scalar".into()),
        }
    }
    fn triple(self) -> Result<[u8; 3]> {
        match self {
            Self::Triple(r) => Ok(r),
            _ => Err("expected triple".into()),
        }
    }
    fn lane(self, i: usize) -> u8 {
        match self {
            Self::Scalar(r) | Self::Integer(r) => r,
            Self::Triple(r) => r[i],
        }
    }
}

#[derive(Default)]
pub(crate) struct Builder {
    volume: bool,
    nodes: HashMap<String, Value>,
    program: Program,
    closures: HashMap<String, u8>,
    expressions: Vec<Closure>,
    root: Option<u8>,
}

/// Compile value nodes using the scene language, without a surface binding.
#[derive(Default)]
pub struct ValueBuilder(Builder);

#[derive(Clone, Copy, Debug)]
pub enum ShaderValue {
    Scalar(f32),
    Triple([f32; 3]),
}

pub struct ValueProgram<const N: usize> {
    program: Program,
    outputs: [Value; N],
}

impl ValueBuilder {
    pub fn node(
        &mut self,
        id: &str,
        op: &str,
        args: &[&str],
        image: impl Fn(&str) -> Option<Image>,
    ) -> Result<()> {
        if op.starts_with("closure_") {
            return Err("closures are not value nodes".into());
        }
        self.0.node(id, op, args, image)
    }

    pub fn finish<const N: usize>(self, names: [&str; N]) -> Result<ValueProgram<N>> {
        let mut outputs = [Value::Scalar(0); N];
        for (slot, name) in outputs.iter_mut().zip(names) {
            *slot = self.0.get(name)?;
        }
        Ok(ValueProgram {
            program: self.0.program,
            outputs,
        })
    }
}

impl<const N: usize> ValueProgram<N> {
    /// Return unclamped socket values in the order requested at compilation.
    pub fn evaluate(
        &self,
        position: Vec3,
        context: Context<'_>,
        uv: [f32; 2],
        sample: impl Fn(&Mapping, f32, f32) -> Vec3,
    ) -> [ShaderValue; N] {
        let r = self.program.evaluate_values(position, context, uv, sample);
        let load = |i: u8| r[i as usize];
        self.outputs.map(|v| match v {
            Value::Scalar(i) | Value::Integer(i) => ShaderValue::Scalar(load(i)),
            Value::Triple(ids) => ShaderValue::Triple(ids.map(load)),
        })
    }
}

// References are typed before lowering. No device opcodes, float-encoded
// addresses or padding frames enter the reference interpreter.
#[derive(Clone, Copy)]
enum Instruction {
    Raycast {
        origin: [u8; 3],
        direction: [u8; 3],
        distance: u8,
        object: i32,
        flags: u8,
        field: u8,
    },
    Bump {
        center_normals: bool,
        normal: [u8; 3],
        height: u8,
        strength: u8,
        distance: u8,
        width: u8,
    },
    TangentNormal([u8; 3], u8, [[u8; 3]; 3]),
    Context(Field, u8),
    Literal(f32),
    // The first lane is the numeric conversion used by float consumers.
    // The second carries all 32 bits unchanged for subsequent Integer Math.
    Integer(i32),
    IntegerMath(u8, [i16; 3]),
    Texture(procedural::Texture),
    Arithmetic(Op, [u8; 3]),
    Image {
        uv: [u8; 2],
        image: u8,
    },
    Noise {
        position: [u8; 3],
        parameters: [u8; 4],
    },
}

impl Instruction {
    fn width(self) -> usize {
        match self {
            Self::Raycast { .. }
            | Self::Image { .. }
            | Self::Texture(_)
            | Self::Bump { .. }
            | Self::TangentNormal(..) => 3,
            Self::Noise { .. } | Self::Integer(_) | Self::IntegerMath(..) => 2,
            _ => 1,
        }
    }

    fn pack(self, data: &mut Vec<Frame>, query_offset: usize) {
        match self {
            Self::Raycast {
                origin,
                direction,
                distance,
                object,
                flags,
                field,
            } => data.extend([
                [
                    -42.,
                    pack_normal(Some(origin)),
                    pack_normal(Some(direction)),
                    distance.into(),
                ],
                [
                    f32::from_bits(query_offset as u32),
                    f32::from_bits(object as u32),
                    flags.into(),
                    field.into(),
                ],
                [0.; 4],
            ]),
            Self::Texture(t) => t.pack(data),
            Self::Context(field, lane) => data.push([-21., field as u8 as f32, lane.into(), 0.]),
            Self::Bump {
                center_normals,
                normal: [x, y, z],
                height,
                strength,
                distance,
                width,
            } => data.extend([
                [-20., x.into(), y.into(), z.into()],
                [height, strength, distance, width].map(f32::from),
                [u8::from(center_normals) as f32, 0., 0., 0.],
            ]),
            Self::TangentNormal([x, y, z], strength, [t, b, n]) => data.extend([
                [-41., x.into(), y.into(), z.into()],
                [
                    strength.into(),
                    pack_normal(Some(t)),
                    pack_normal(Some(b)),
                    pack_normal(Some(n)),
                ],
                [0.; 4],
            ]),
            Self::Integer(v) => data.extend([[-100., f32::from_bits(v as u32), 0., 0.], [0.; 4]]),
            Self::IntegerMath(op, [a, b, c]) => data.extend([
                [-101. - f32::from(op), a.into(), b.into(), c.into()],
                [0.; 4],
            ]),
            Self::Literal(v) => data.push([0., v, 0., 0.]),
            Self::Arithmetic(op, [a, b, c]) => data.push([op as u8, a, b, c].map(f32::from)),
            Self::Image { uv: [u, v], image } => {
                data.extend([[-1., u.into(), v.into(), image.into()], [0.; 4], [0.; 4]])
            }
            Self::Noise {
                position: [x, y, z],
                parameters,
            } => data.extend([
                [-2., x.into(), y.into(), z.into()],
                parameters.map(f32::from),
            ]),
        }
    }
}

#[derive(Default, Clone)]
pub struct Program {
    queries: std::sync::Arc<[Frame]>,
    code: Vec<Instruction>,
    registers: usize,
    surface: Vec<Closure>,
    images: Vec<Mapping>,
    base: Option<[u8; 3]>,
    normal: Option<[u8; 3]>,
    diffuse_weight: bool,
    transparent: Option<[u8; 3]>,
    metallic: Option<u8>,
    roughness: Option<u8>,
    emission_color: Option<[u8; 3]>,
    signed_emission: bool,
    emission_strength: Option<u8>,
}

impl Builder {
    pub(crate) fn volume() -> Self {
        Self {
            volume: true,
            ..Self::default()
        }
    }

    fn closure(&self, id: &str) -> Result<u8> {
        self.closures
            .get(id)
            .copied()
            .ok_or_else(|| format!("expected earlier closure {id}"))
    }
    pub(crate) fn into_values<const N: usize>(self, names: [&str; N]) -> Result<ValueProgram<N>> {
        ValueBuilder(self).finish(names)
    }
    pub(crate) fn scalar_register(&self, id: &str) -> Result<u8> {
        self.get(id)?.scalar()
    }

    fn get(&self, id: &str) -> Result<Value> {
        self.nodes
            .get(id)
            .copied()
            .ok_or_else(|| format!("unknown or forward node {id}"))
    }
    fn emit(&mut self, instruction: Instruction) -> u8 {
        let r = FIRST + self.program.registers;
        self.program.registers += instruction.width();
        self.program.code.push(instruction);
        r as u8
    }
    fn literal(&mut self, text: &str) -> Result<u8> {
        let v = text
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("invalid literal {text}"))?;
        Ok(self.emit(Instruction::Literal(v)))
    }
    fn arithmetic(&mut self, op: Op, args: [Value; 3]) -> Value {
        let mut lane = |i| self.emit(Instruction::Arithmetic(op, args.map(|arg| arg.lane(i))));
        if args
            .iter()
            .all(|x| matches!(x, Value::Scalar(_) | Value::Integer(_)))
        {
            Value::Scalar(lane(0))
        } else {
            Value::Triple(std::array::from_fn(lane))
        }
    }
    pub(crate) fn node(
        &mut self,
        id: &str,
        op: &str,
        args: &[&str],
        image: impl Fn(&str) -> Option<Image>,
    ) -> Result<()> {
        use Value::*;
        // Host-only volume programs can use more scalar nodes within the
        // same register file. Leave room for a final three-lane operation.
        if self.volume {
            if self.nodes.len() >= 3 * LIMIT
                || FIRST + self.program.registers > 253
                || matches!(
                    op,
                    "raycast" | "uv" | "attribute_alpha" | "bump" | "tangent_normal"
                )
                || op.starts_with("closure_")
            {
                return Err("invalid or oversized volume program".into());
            }
        } else if self.nodes.len() >= 4096
            || (op.starts_with("closure_") && self.closures.len() >= LIMIT)
        {
            return Err("exceeds 4096 values or 64 closures".into());
        }
        if id.is_empty() || self.nodes.contains_key(id) || self.closures.contains_key(id) {
            return Err(format!("missing or duplicate node {id}"));
        }
        if let Some(kind) = op.strip_prefix("closure_") {
            let color = |id| self.get(id)?.triple();
            let scalar = |id| self.get(id)?.scalar();
            let mut optics = None;
            let mut film = None;
            let mut conductor = None;
            let mut beckmann = false;
            let mut glossy = false;
            let mut ashikhmin = false;
            let mut edge = None;
            let args = match (kind, args) {
                (
                    "principled" | "principled_multi" | "anisotropic" | "anisotropic_multi",
                    [core @ .., "film", t, eta, ior],
                ) => {
                    film = Some([scalar(t)?, scalar(eta)?, scalar(ior)?]);
                    core
                }
                _ => args,
            };
            let args = match (kind, args) {
                (
                    "principled" | "principled_multi" | "anisotropic" | "anisotropic_multi",
                    [
                        core @ ..,
                        "glossy",
                        dist @ ("beckmann" | "ashikhmin_shirley" | "ggx" | "multi_ggx"),
                    ],
                ) => {
                    glossy = true;
                    beckmann = *dist == "beckmann";
                    ashikhmin = *dist == "ashikhmin_shirley";
                    core
                }
                (
                    "principled" | "principled_multi" | "anisotropic" | "anisotropic_multi",
                    [
                        core @ ..,
                        "f82",
                        dist @ ("beckmann" | "ggx" | "multi_ggx"),
                        tint,
                    ],
                ) => {
                    edge = Some(color(tint)?);
                    beckmann = *dist == "beckmann";
                    core
                }
                ("principled" | "anisotropic", [core @ .., "beckmann"]) => {
                    beckmann = true;
                    core
                }
                (
                    "principled" | "principled_multi" | "anisotropic" | "anisotropic_multi",
                    [
                        core @ ..,
                        "conductor",
                        distribution @ ("beckmann" | "ggx" | "multi_ggx"),
                        eta,
                        k,
                    ],
                ) => {
                    conductor = Some([color(eta)?, color(k)?]);
                    beckmann = *distribution == "beckmann";
                    core
                }
                (
                    "glass"
                    | "glass_beckmann"
                    | "glass_beckmann_medium"
                    | "glass_multi"
                    | "glass_medium"
                    | "glass_multi_medium"
                    | "transmission"
                    | "transmission_medium",
                    [core @ .., "optics", t, eta, inv_abbe, a, rot, tangent],
                ) => {
                    optics = Some(closure::GlassOptics {
                        film_dispersion: [scalar(t)?, scalar(eta)?, scalar(inv_abbe)?],
                        amount: scalar(a)?,
                        rotation: scalar(rot)?,
                        tangent: color(tangent)?,
                    });
                    core
                }
                _ => args,
            };
            let opaque = closure::OpaqueFlags {
                conductor,
                edge,
                glossy,
                ashikhmin,
                beckmann,
                multi: kind.ends_with("_multi"),
                film,
            };
            let (args, normal) = match (kind, args) {
                ("subsurface", [_, _, _, "walk" | "skin" | "legacy", _, _, _, n])
                | ("subsurface", [_, _, _, "walk", _, n])
                | ("diffuse" | "diffuse_weight" | "translucent", [_, n])
                | (
                    "toon" | "toon_glossy" | "refraction_ggx" | "refraction_beckmann",
                    [_, _, _, n],
                )
                | ("oren_nayar" | "burley", [_, _, n])
                | (
                    "glass"
                    | "glass_beckmann"
                    | "glass_beckmann_medium"
                    | "glass_multi"
                    | "glass_medium"
                    | "glass_multi_medium"
                    | "transmission"
                    | "transmission_medium"
                    | "principled"
                    | "principled_multi"
                    | "subsurface",
                    [_, _, _, n],
                )
                | ("coat" | "specular", [_, _, _, _, _, n])
                | ("sheen", [_, _, _, _, n])
                | ("sheet" | "anisotropic" | "anisotropic_multi", [_, _, _, _, _, _, n]) => {
                    (&args[..args.len() - 1], Some(color(n)?))
                }
                _ => (args, None),
            };
            let expression = match (kind, args) {
                ("empty", []) => Closure::Empty,
                ("holdout", []) => Closure::Holdout,
                ("diffuse" | "diffuse_weight", [c]) => {
                    Closure::Diffuse(color(c)?, normal, kind == "diffuse_weight")
                }
                ("translucent", [c]) => Closure::Translucent(color(c)?, normal),
                ("toon" | "toon_glossy", [c, a, b]) => Closure::Toon(
                    color(c)?,
                    scalar(a)?,
                    scalar(b)?,
                    normal,
                    kind == "toon_glossy",
                ),
                ("burley", [c, a]) => Closure::Burley(color(c)?, scalar(a)?, normal),
                ("oren_nayar", [c, a]) => Closure::OrenNayar(color(c)?, scalar(a)?, normal),
                ("refraction_beckmann" | "refraction_ggx", [c, a, b]) => Closure::Refraction(
                    color(c)?,
                    scalar(a)?,
                    scalar(b)?,
                    normal,
                    kind == "refraction_ggx",
                ),
                ("portal", [c, p, d]) => Closure::Portal(color(c)?, color(p)?, color(d)?),
                ("transparent", [c]) => Closure::Transparent(color(c)?),
                ("emission", [c, s]) => Closure::Emission(color(c)?, Some(scalar(s)?)),
                ("radiance", [c]) => Closure::Emission(color(c)?, None),
                ("principled" | "principled_multi", [c, m, r]) => {
                    Closure::Principled(color(c)?, scalar(m)?, scalar(r)?, opaque, normal)
                }
                (
                    "glass"
                    | "glass_beckmann"
                    | "glass_beckmann_medium"
                    | "glass_multi"
                    | "glass_medium"
                    | "glass_multi_medium"
                    | "transmission"
                    | "transmission_medium",
                    [c, ior, r],
                ) => Closure::Glass(
                    color(c)?,
                    scalar(ior)?,
                    scalar(r)?,
                    normal,
                    closure::GlassFlags {
                        beckmann: kind.starts_with("glass_beckmann"),
                        optics,
                        multi: kind.contains("_multi"),
                        medium: kind.ends_with("_medium"),
                        principled: kind.starts_with("transmission"),
                        sheet: None,
                    },
                ),
                ("sheet", [c, ior, r, spec, thickness, index]) => Closure::Glass(
                    color(c)?,
                    scalar(ior)?,
                    scalar(r)?,
                    normal,
                    closure::GlassFlags {
                        beckmann: kind.starts_with("glass_beckmann"),
                        optics: None,
                        multi: false,
                        medium: false,
                        principled: false,
                        sheet: Some((color(spec)?, scalar(thickness)?, scalar(index)?)),
                    },
                ),
                ("anisotropic" | "anisotropic_multi", [c, m, r, a, rot, t]) => {
                    Closure::Anisotropic(
                        color(c)?,
                        scalar(m)?,
                        scalar(r)?,
                        opaque,
                        normal,
                        scalar(a)?,
                        scalar(rot)?,
                        color(t)?,
                    )
                }
                ("coat" | "specular", [base, tint, w, r, ior]) => Closure::Layer(
                    self.closure(base)?,
                    color(tint)?,
                    scalar(w)?,
                    scalar(r)?,
                    Some(scalar(ior)?),
                    normal,
                    kind == "specular",
                ),
                ("sheen", [base, tint, w, r]) => Closure::Layer(
                    self.closure(base)?,
                    color(tint)?,
                    scalar(w)?,
                    scalar(r)?,
                    None,
                    normal,
                    false,
                ),
                ("subsurface", [c, scale, radius]) => {
                    Closure::Subsurface(color(c)?, scalar(scale)?, color(radius)?, normal, None)
                }
                ("subsurface", [c, scale, radius, "walk", g]) => Closure::Subsurface(
                    color(c)?,
                    scalar(scale)?,
                    color(radius)?,
                    normal,
                    Some(([scalar(g)?, 0, 0], WalkMethod::RandomWalk)),
                ),
                (
                    "subsurface",
                    [
                        c,
                        scale,
                        radius,
                        mode @ ("walk" | "skin" | "legacy"),
                        g,
                        ior,
                        r,
                    ],
                ) => Closure::Subsurface(
                    color(c)?,
                    scalar(scale)?,
                    color(radius)?,
                    normal,
                    Some((
                        [scalar(g)?, scalar(ior)?, scalar(r)?],
                        match *mode {
                            "skin" => WalkMethod::Skin,
                            "legacy" => WalkMethod::Legacy,
                            _ => WalkMethod::RandomWalk,
                        },
                    )),
                ),
                ("hair_reflection" | "hair_transmission", [c, offset, u, v, tangent @ ..])
                    if tangent.len() <= 1 =>
                {
                    Closure::Hair(
                        u8::from(kind == "hair_transmission"),
                        color(c)?,
                        [scalar(offset)?, scalar(u)?, scalar(v)?, 0, 0],
                        tangent.first().map(|t| color(t)).transpose()?,
                        None,
                    )
                }
                ("hair_huang", [sigma, r, aspect, ior, offset, weights, major @ ..])
                    if major.len() <= 1 =>
                {
                    Closure::Hair(
                        3,
                        color(sigma)?,
                        [
                            scalar(r)?,
                            scalar(aspect)?,
                            0,
                            scalar(ior)?,
                            scalar(offset)?,
                        ],
                        Some(color(weights)?),
                        major.first().map(|t| color(t)).transpose()?,
                    )
                }
                ("hair_chiang", [sigma, r, radial, coat, ior, offset]) => Closure::Hair(
                    2,
                    color(sigma)?,
                    [
                        scalar(r)?,
                        scalar(radial)?,
                        scalar(coat)?,
                        scalar(ior)?,
                        scalar(offset)?,
                    ],
                    None,
                    None,
                ),
                ("mix", [f, a, b]) => Closure::Mix(self.closure(a)?, self.closure(b)?, scalar(f)?),
                ("add", [a, b]) => Closure::Add(self.closure(a)?, self.closure(b)?),
                _ => return Err(format!("invalid closure operation or arity for {op}")),
            };
            self.closures
                .insert(id.into(), self.expressions.len() as u8);
            self.expressions.push(expression);
            return Ok(());
        }
        // Instructions may produce three consecutive byte-addressed lanes.
        if FIRST + self.program.registers > 253 {
            return Err("shader register file exhausted (256 lanes)".into());
        }
        if let Some(value) = procedural::Texture::parse(self, op, args) {
            self.nodes.insert(id.into(), value?);
            return Ok(());
        }
        let v = match (op, args) {
            ("bump", [h, s, d, w, n] | [h, s, d, w, n, "center_normals"]) => {
                let first = self.emit(Instruction::Bump {
                    center_normals: args.len() == 6,
                    height: self.get(h)?.scalar()?,
                    strength: self.get(s)?.scalar()?,
                    distance: self.get(d)?.scalar()?,
                    width: self.get(w)?.scalar()?,
                    normal: self.get(n)?.triple()?,
                });
                Triple([first, first + 1, first + 2])
            }
            ("occlusion", [radius, normal, object, flags, count]) if !self.volume => {
                let samples = count
                    .parse::<u8>()
                    .ok()
                    .filter(|v| (1..=128).contains(v))
                    .ok_or("invalid occlusion samples")?;
                let first = self.emit(Instruction::Raycast {
                    origin: [1, 2, 3],
                    direction: self.get(normal)?.triple()?,
                    distance: self.get(radius)?.scalar()?,
                    object: object.parse().map_err(|_| "invalid occlusion object")?,
                    flags: 4 | flags
                        .parse::<u8>()
                        .ok()
                        .filter(|&v| v < 4)
                        .ok_or("invalid occlusion flags")?,
                    field: 18 + samples,
                });
                Triple([first, first + 1, first + 2])
            }
            ("bevel", [radius, object, count]) if !self.volume => {
                let samples = count
                    .parse::<u8>()
                    .ok()
                    .filter(|v| (1..=128).contains(v))
                    .ok_or("invalid bevel samples")?;
                let first = self.emit(Instruction::Raycast {
                    origin: [1, 2, 3],
                    direction: [0; 3],
                    distance: self.get(radius)?.scalar()?,
                    object: object.parse().map_err(|_| "invalid bevel object")?,
                    flags: 1,
                    field: 18 + samples,
                });
                Triple([first, first + 1, first + 2])
            }
            ("raycast", [p, d, length, object, flags, field]) => {
                let first = self.emit(Instruction::Raycast {
                    origin: self.get(p)?.triple()?,
                    direction: self.get(d)?.triple()?,
                    distance: self.get(length)?.scalar()?,
                    object: object.parse().map_err(|_| "invalid raycast object")?,
                    flags: flags
                        .parse::<u8>()
                        .ok()
                        .filter(|&v| v < 4)
                        .ok_or("invalid raycast flags")?,
                    field: field
                        .parse::<u8>()
                        .ok()
                        .filter(|&v| v <= 18)
                        .ok_or("invalid raycast field")?,
                });
                Triple([first, first + 1, first + 2])
            }
            ("tangent_normal", [rgb, strength, t, b, n]) => {
                let first = self.emit(Instruction::TangentNormal(
                    self.get(rgb)?.triple()?,
                    self.get(strength)?.scalar()?,
                    [
                        self.get(t)?.triple()?,
                        self.get(b)?.triple()?,
                        self.get(n)?.triple()?,
                    ],
                ));
                Triple([first, first + 1, first + 2])
            }
            ("integer", [x]) => Integer(self.emit(Instruction::Integer(
                x.parse().map_err(|_| format!("invalid integer {x}"))?,
            ))),
            ("value", [x]) => Scalar(self.literal(x)?),
            ("color", [x, y, z]) => Triple([self.literal(x)?, self.literal(y)?, self.literal(z)?]),
            (name, []) if Field::parse(name).is_some() => {
                let field = Field::parse(name).unwrap();
                let mut load = |i| self.emit(Instruction::Context(field, i));
                if field.vector() {
                    Triple([load(0), load(1), load(2)])
                } else {
                    Scalar(load(0))
                }
            }
            ("attribute" | "attribute_alpha", [slot]) => {
                let slot = slot
                    .parse::<u8>()
                    .ok()
                    .filter(|&i| i < 8)
                    .ok_or("invalid shader attribute slot")?;
                if op == "attribute_alpha" {
                    Scalar(self.emit(Instruction::Context(Field::Alpha, slot * 3)))
                } else {
                    Triple(std::array::from_fn(|i| {
                        self.emit(Instruction::Context(Field::Attribute, slot * 3 + i as u8))
                    }))
                }
            }
            ("uv", []) => Triple([4, 5, 6]),
            ("noise", [coord, scale, detail, rough, distortion]) => {
                let [x, y, z] = self.get(coord)?.triple()?;
                let params = [
                    self.get(scale)?.scalar()?,
                    self.get(detail)?.scalar()?,
                    self.get(rough)?.scalar()?,
                    self.get(distortion)?.scalar()?,
                ];
                Scalar(self.emit(Instruction::Noise {
                    position: [x, y, z],
                    parameters: params,
                }))
            }
            ("image", [name, filter, coord]) => {
                let image =
                    image(name).ok_or_else(|| format!("unknown or incomplete texture {name}"))?;
                let [u, v, _] = self.get(coord)?.triple()?;
                let index = self.program.images.len();
                self.program.images.push(Mapping::shader(image, filter)?);
                let first = self.emit(Instruction::Image {
                    uv: [u, v],
                    image: index as u8,
                });
                Triple([first, first + 1, first + 2])
            }
            ("position", []) => Triple([1, 2, 3]),
            ("x" | "y" | "z", [a]) => {
                Scalar(self.get(a)?.triple()?[(op.as_bytes()[0] - b'x') as usize])
            }
            ("combine", [x, y, z]) => Triple([
                self.get(x)?.scalar()?,
                self.get(y)?.scalar()?,
                self.get(z)?.scalar()?,
            ]),
            ("mix", [f, a, b]) => {
                let f = self.get(f)?.scalar()?;
                let (a, b) = (self.get(a)?, self.get(b)?);
                if std::mem::discriminant(&a) != std::mem::discriminant(&b) {
                    return Err("mix inputs must have the same type".into());
                }
                self.arithmetic(Op::Mix, [Scalar(f), a, b])
            }
            ("clamp", [x, lo, hi]) => {
                let (lo, hi) = (self.get(lo)?.scalar()?, self.get(hi)?.scalar()?);
                self.arithmetic(Op::Clamp, [self.get(x)?, Scalar(lo), Scalar(hi)])
            }
            (name, args) if name.starts_with("int_") => {
                let opcode = integer_op(name, args.len())
                    .ok_or_else(|| format!("invalid operation or arity for {name}"))?;
                let mut lanes = [0; 3];
                for (dst, id) in lanes.iter_mut().zip(args) {
                    // Negative references read the exact second lane.
                    *dst = match self.get(id)? {
                        Integer(r) => -i16::from(r) - 1,
                        v => i16::from(v.scalar()?),
                    };
                }
                Integer(self.emit(Instruction::IntegerMath(opcode, lanes)))
            }
            (_, [a]) => {
                let op = match op {
                    "floor" => Op::Floor,
                    "ceil" => Op::Ceil,
                    "fract" => Op::Fract,
                    "sqrt" => Op::Sqrt,
                    "sin" => Op::Sin,
                    "asin" => Op::Asin,
                    "ln" => Op::Ln,
                    "cos" => Op::Cos,
                    _ => return Err(format!("invalid operation or arity for {op}")),
                };
                self.arithmetic(op, [self.get(a)?, Scalar(0), Scalar(0)])
            }
            (_, [a, b]) => {
                let op = match op {
                    "add" => Op::Add,
                    "sub" => Op::Sub,
                    "mul" => Op::Mul,
                    "div" => Op::Div,
                    "min" => Op::Min,
                    "max" => Op::Max,
                    "mod" => Op::Mod,
                    "atan2" => Op::Atan2,
                    "floor_mod" => Op::FloorMod,
                    "pow" => Op::Pow,
                    "fresnel" => Op::Fresnel,
                    "facing" => Op::Facing,
                    _ => return Err(format!("unknown operation {op}")),
                };
                self.arithmetic(op, [self.get(a)?, self.get(b)?, Scalar(0)])
            }
            _ => return Err(format!("invalid operation or arity for {op}")),
        };
        self.nodes.insert(id.into(), v);
        Ok(())
    }
    pub(crate) fn bind(&mut self, slot: &str, id: &str, principled: bool) -> Result<()> {
        if self.root.is_some() {
            return Err("surface conflicts with other bindings".into());
        }
        if slot == "surface" {
            let p = &self.program;
            if principled
                || p.normal.is_some()
                || p.binds_base()
                || p.binds_mr()
                || p.binds_emission()
                || p.binds_transparent()
            {
                return Err("surface requires an unbound diffuse material".into());
            }
            self.root = Some(self.closure(id)?);
            return Ok(());
        }
        let value = self.get(id)?;
        let p = &mut self.program;
        match slot {
            "normal" if p.normal.is_none() => p.normal = Some(value.triple()?),
            "base_color" if p.base.is_none() => p.base = Some(value.triple()?),
            "diffuse_weight" | "principled_weight"
                if (slot == "principled_weight") == principled && p.base.is_none() =>
            {
                p.base = Some(value.triple()?);
                p.diffuse_weight = true;
            }
            "transparent_weight" if !principled && p.transparent.is_none() => {
                p.transparent = Some(value.triple()?)
            }
            "emission_color" | "emission_vector" if p.emission_color.is_none() => {
                p.signed_emission = slot == "emission_vector";
                p.emission_color = Some(value.triple()?)
            }
            "emission_strength" if p.emission_strength.is_none() => {
                p.emission_strength = Some(value.scalar()?)
            }
            "metallic" if principled && p.metallic.is_none() => p.metallic = Some(value.scalar()?),
            "roughness" if principled && p.roughness.is_none() => {
                p.roughness = Some(value.scalar()?)
            }
            _ => return Err(format!("invalid or duplicate binding {slot}")),
        }
        Ok(())
    }
    pub(crate) fn finish(self) -> Result<Program> {
        let mut p = self.program;
        if let Some(root) = self.root {
            p.surface = Closure::compile(&self.expressions, root);
        }
        if p.normal.is_none()
            && !p.binds_transparent()
            && !p.binds_base()
            && !p.binds_mr()
            && !p.binds_emission()
        {
            return Err("no output binding".into());
        }
        Ok(p)
    }
}

#[derive(Default)]
pub struct Outputs {
    pub normal: Option<Vec3>,
    pub scattering: Option<closure::Scattering>,
    pub transparent: Vec3,
    pub holdout: Vec3,
    pub average_normal: Vec3,
    pub data_weight: f32,
    pub base: Option<Vec3>,
    pub metallic: Option<f32>,
    pub roughness: Option<f32>,
    emission_color: Option<[f32; 3]>,
    emission_strength: f32,
}

impl Outputs {
    pub fn radiance(&self, fallback: Vec3) -> Vec3 {
        let rgb = self
            .emission_color
            .unwrap_or_else(|| fallback.array().map(|v| v as f32));
        rgb.map(|v| (v * self.emission_strength).clamp(-1e12, 1e12))
            .into()
    }
}

// Register indices are bytes. A 24-bit integer fits exactly in the unused
// lane of either a closure or a material header. Zero means no normal input.
fn pack_normal(ids: Option<[u8; 3]>) -> f32 {
    let [x, y, z] = ids.unwrap_or_default();
    u32::from_le_bytes([x, y, z, 0]) as f32
}

fn read_normal(ids: Option<[u8; 3]>, r: &[f32]) -> Option<Vec3> {
    let n = Vec3::from(ids?.map(|i| r[i as usize]));
    (n.dot(n) > 1e-30).then(|| n.unit())
}

/// Cycles surface gradient, shared by the graph and specialized noise paths.
pub fn apply_bump(
    [strength, scale, width]: [f32; 3],
    n: Vec3,
    [dx, dy]: [Vec3; 2],
    heights: [f32; 3],
) -> Vec3 {
    let (rx, ry) = (dy.cross(n), n.cross(dx));
    let [hc, hx, hy] = heights;
    let det = dx.dot(rx) as f32;
    let grad = rx * (hx - hc) as f64 + ry * (hy - hc) as f64;
    let r = n * (width * det.abs()) as f64
        - grad
            * if det < 0. {
                -scale as f64
            } else {
                scale as f64
            };
    let l2 = r.dot(r) as f32;
    if l2 <= 0. || !l2.is_finite() {
        return n;
    }
    let r = r * (l2.sqrt().recip() as f64);
    if strength == 1. {
        return r;
    }
    let r = r * strength as f64 + n * (1. - strength) as f64;
    if r.dot(r) > 1e-30 { r.unit() } else { n }
}

/// Random variate and available continuation events at this path vertex.
#[derive(Default)]
pub struct ClosureSample {
    pub pick: f32,
    pub scatter: bool,
    pub pass: bool,
}

impl Program {
    /// A lattice site only supplies position and the declared grid triples.
    pub(crate) fn volume_inputs(&self, channels: usize) -> bool {
        self.code.iter().all(|op| match op {
            Instruction::Context(Field::Attribute, lane) => usize::from(*lane) / 3 < channels,
            Instruction::Context(..) | Instruction::Bump { .. } => false,
            _ => true,
        })
    }

    pub(crate) fn radiance_only(&self) -> bool {
        self.has_surface()
            && self.surface.iter().all(|c| {
                matches!(
                    c,
                    Closure::Empty | Closure::Emission(..) | Closure::Add(..) | Closure::Mix(..)
                )
            })
    }
    pub fn has_surface(&self) -> bool {
        !self.surface.is_empty()
    }
    pub(crate) fn binds_normal(&self) -> bool {
        self.normal.is_some()
            || self.surface.iter().any(|c| {
                matches!(
                    c,
                    Closure::Diffuse(_, Some(_), _)
                        | Closure::Translucent(_, Some(_))
                        | Closure::Toon(_, _, _, Some(_), _)
                        | Closure::OrenNayar(_, _, Some(_))
                        | Closure::Burley(_, _, Some(_))
                        | Closure::Refraction(_, _, _, Some(_), _)
                        | Closure::Glass(_, _, _, Some(_), _)
                        | Closure::Anisotropic(_, _, _, _, Some(_), ..)
                        | Closure::Layer(_, _, _, _, _, Some(_), _)
                        | Closure::Subsurface(_, _, _, Some(_), _)
                        | Closure::Principled(_, _, _, _, Some(_))
                )
            })
    }
    pub(crate) fn binds_base(&self) -> bool {
        self.has_surface() || self.base.is_some()
    }
    pub(crate) fn binds_mr(&self) -> bool {
        self.metallic.is_some() || self.roughness.is_some()
    }

    pub fn binds_holdout(&self) -> bool {
        self.surface.iter().any(|c| matches!(c, Closure::Holdout))
    }
    pub fn binds_transparent(&self) -> bool {
        self.transparent.is_some()
            || self.surface.iter().any(|c| {
                matches!(c, Closure::Transparent(_) | Closure::Portal(..))
                    || matches!(c, Closure::Glass(_,_,_,_,f) if f.sheet.is_some())
            })
    }
    pub fn binds_emission(&self) -> bool {
        self.surface
            .iter()
            .any(|c| matches!(c, Closure::Emission(..)))
            || self.emission_color.is_some()
            || self.emission_strength.is_some()
    }

    pub(crate) fn is_sheet_surface(&self) -> bool {
        matches!(self.surface.as_slice(), [Closure::Transparent(_)])
    }

    pub(crate) fn has_medium(&self) -> bool {
        self.surface
            .iter()
            .any(|c| matches!(c, Closure::Glass(_,_,_,_,f) if f.medium))
    }
    pub fn uses_random_walk(&self) -> bool {
        self.surface
            .iter()
            .any(|c| matches!(c, Closure::Subsurface(_, _, _, _, Some(_))))
    }
    pub fn uses_glass_table(&self) -> bool {
        self.surface.iter().any(|c| {
            matches!(c, Closure::Glass(_,_,_,_,f) if f.multi) || matches!(c, Closure::Hair(3, ..))
        })
    }
    pub fn query_data(&self) -> &[Frame] {
        &self.queries
    }

    /// GPU header has a count and output register indices. Zero means
    /// retain the existing material value, including any texture mapping.
    pub fn pack(
        &self,
        data: &mut Vec<Frame>,
        glass_table: usize,
        query_table: usize,
        boundary: u8,
        mut mapping: impl FnMut(&mut Vec<Frame>, &Mapping),
    ) {
        let query_offset = data.len() - query_table;
        let [x, y, z] = self.base.unwrap_or_default().map(f32::from);
        data.push([self.registers as f32, x, y, z]);
        data.push([
            self.metallic.unwrap_or_default() as f32,
            self.roughness.unwrap_or_default() as f32,
            f32::from(self.diffuse_weight),
            pack_normal(self.normal),
        ]);
        let [x, y, z] = self.emission_color.unwrap_or_default().map(f32::from);
        // Negative first index marks signed vectors, including register zero.
        let first = if self.signed_emission { -1. - x } else { x };
        data.push([
            first,
            y,
            z,
            self.emission_strength.unwrap_or_default() as f32,
        ]);
        let [x, y, z] = self.transparent.unwrap_or_default().map(f32::from);
        data.push([x, y, z, self.surface.len() as f32]);
        for instruction in &self.code {
            instruction.pack(data, query_offset);
        }
        for node in &self.surface {
            data.extend(node.pack(f32::from_bits((data.len() - glass_table) as u32), boundary));
        }
        for m in &self.images {
            mapping(data, m);
        }
    }

    pub fn evaluate(
        &self,
        position: Vec3,
        ctx: Context<'_>,
        uv: [f32; 2],
        sample: impl Fn(&Mapping, f32, f32) -> Vec3,
    ) -> Outputs {
        self.evaluate_hit(position, ctx, uv, sample, ClosureSample::default())
    }

    pub fn evaluate_hit(
        &self,
        position: Vec3,
        ctx: Context<'_>,
        uv: [f32; 2],
        sample: impl Fn(&Mapping, f32, f32) -> Vec3,
        ClosureSample {
            pick,
            scatter,
            pass,
        }: ClosureSample,
    ) -> Outputs {
        let r = self.evaluate_values(position, ctx, uv, sample);
        self.resolve(&r, ctx, pick, scatter, pass)
    }

    /// Execute the typed value prefix independently of closure selection.
    pub(crate) fn evaluate_values(
        &self,
        position: Vec3,
        ctx: Context<'_>,
        uv: [f32; 2],
        sample: impl Fn(&Mapping, f32, f32) -> Vec3,
    ) -> [f32; 256] {
        let mut r = [0.; 256];
        r[1..4].copy_from_slice(&position.array().map(|v| v as f32));
        r[4..6].copy_from_slice(&uv);
        self.bump_prefix(&self.code, &mut r, ctx, &sample, true);
        r
    }

    // At each displaced height sample recompute earlier bump normals at
    // that point, including their own two offsets. Stop at second order.
    fn bump_prefix(
        &self,
        code: &[Instruction],
        r: &mut [f32; 256],
        ctx: Context<'_>,
        sample: &impl Fn(&Mapping, f32, f32) -> Vec3,
        second_order: bool,
    ) {
        let mut start = 0;
        let mut dst = FIRST;
        for (i, &op) in code.iter().enumerate() {
            let Instruction::Bump {
                center_normals,
                normal,
                height,
                strength,
                distance,
                width,
            } = op
            else {
                continue;
            };
            dst = self.values(&code[start..i], dst, r, ctx, sample);
            let load = |id: u8| r[id as usize];
            let width = load(width).max(0.);
            let offset = |dp: Vec3, duv: [f32; 2], db: [f32; 2]| {
                let mut shifted = ctx;
                shifted.query_min = 1.1 * dp.length() * f64::from(width);
                let mut scratch = *r;
                let p = Vec3::from([r[1], r[2], r[3]]) + dp * width as f64;
                scratch[1..4].copy_from_slice(&p.array().map(|v| v as f32));
                for k in 0..2 {
                    scratch[4 + k] += duv[k] * width;
                    shifted.bary[k] += db[k] * width;
                }
                if second_order && start > 0 && !center_normals {
                    self.bump_prefix(&code[..i], &mut scratch, shifted, sample, false);
                } else {
                    self.values(&code[..i], FIRST, &mut scratch, shifted, sample);
                }
                scratch[height as usize]
            };
            let n = read_normal(Some(normal), r).unwrap_or(ctx.normal);
            let q = apply_bump(
                [load(strength).max(0.), load(distance), width],
                n,
                [ctx.dpdx, ctx.dpdy],
                [
                    load(height),
                    offset(ctx.dpdx, ctx.duvdx, ctx.dbdx),
                    offset(ctx.dpdy, ctx.duvdy, ctx.dbdy),
                ],
            );
            r[dst..dst + 3].copy_from_slice(&q.array().map(|x| x as f32));
            dst += op.width();
            start = i + 1;
        }
        self.values(&code[start..], dst, r, ctx, sample);
    }

    pub(crate) fn resolve(
        &self,
        r: &[f32],
        ctx: Context<'_>,
        pick: f32,
        scatter: bool,
        pass: bool,
    ) -> Outputs {
        if self.has_surface() {
            return closure::interpret(&self.surface, r, ctx, pick, scatter, pass);
        }
        let read = |id: u8| r[id as usize].clamp(0., 1.);
        Outputs {
            average_normal: ctx.normal,
            data_weight: 0.,
            holdout: Vec3::ZERO,
            scattering: None,
            normal: read_normal(self.normal, r),
            transparent: self.transparent.map_or(Vec3::ZERO, |rgb| {
                rgb.map(|id| r[id as usize].max(0.)).into()
            }),
            base: self.base.map(|rgb| {
                if self.diffuse_weight {
                    rgb.map(|id| r[id as usize].max(0.)).into()
                } else {
                    rgb.map(read).into()
                }
            }),
            metallic: self.metallic.map(read),
            roughness: self.roughness.map(read),
            emission_color: self.emission_color.map(|ids| {
                ids.map(|id| {
                    let v = r[id as usize];
                    if self.signed_emission { v } else { v.max(0.) }
                })
            }),
            emission_strength: self
                .emission_strength
                .map_or(1., |id| r[id as usize].max(0.)),
        }
    }

    fn values(
        &self,
        code: &[Instruction],
        mut dst: usize,
        r: &mut [f32],
        ctx: Context<'_>,
        sample: &impl Fn(&Mapping, f32, f32) -> Vec3,
    ) -> usize {
        let finite = |v: f32| if v.is_finite() { v } else { 0. };
        // Registers are single-assignment within this evaluation. A shifted
        // bump context starts a new evaluation with its own values.
        let mut splat = None;
        let mut voronoi = None;
        for &instruction in code {
            let load = |i: u8| r[i as usize];
            match instruction {
                // A differential pass keeps previously computed normal layers.
                Instruction::Bump { .. } => {}
                Instruction::Raycast {
                    origin,
                    direction,
                    distance,
                    object,
                    flags,
                    field,
                } => {
                    let value = if flags & 4 != 0 {
                        raycast::occlusion(
                            &self.queries,
                            ctx,
                            origin.map(load).into(),
                            direction.map(load).into(),
                            load(distance) as f64,
                            object,
                            (flags, field - 18),
                        )
                    } else if field > 18 {
                        raycast::bevel(
                            &self.queries,
                            ctx,
                            origin.map(load).into(),
                            load(distance) as f64,
                            object,
                            field - 18,
                        )
                    } else {
                        raycast::trace(
                            &self.queries,
                            origin.map(load).into(),
                            direction.map(load).into(),
                            load(distance) as f64,
                            object,
                            (flags, field),
                            ctx.query_min,
                        )
                    };
                    r[dst..dst + 3].copy_from_slice(&value.array().map(|x| finite(x as f32)));
                }
                Instruction::TangentNormal(rgb, strength, basis) => {
                    let [x, y, z] = rgb.map(|id| 2. * load(id) - 1.);
                    let s = load(strength).max(0.);
                    let [t, b, n] = basis.map(|ids| Vec3::from(ids.map(load)));
                    let v = t * (x * s) as f64
                        + b * (y * s) as f64
                        + n * (1. + (z - 1.) * s.min(1.)) as f64;
                    let n = if v.dot(v) <= 1e-30 || s == 0. {
                        ctx.normal
                    } else if n.dot(ctx.geometric) < 0. {
                        -v.unit()
                    } else {
                        v.unit()
                    };
                    r[dst..dst + 3].copy_from_slice(&n.array().map(|x| finite(x as f32)));
                }
                Instruction::Texture(t) => {
                    let rgb = t.evaluate(load, &mut voronoi).map(finite);
                    r[dst..dst + 3].copy_from_slice(&rgb);
                }
                Instruction::Context(field, lane) => {
                    r[dst] = finite(ctx.value(field, lane, &mut splat))
                }
                Instruction::Integer(_) | Instruction::IntegerMath(..) => {
                    let value = match instruction {
                        Instruction::Integer(v) => v,
                        Instruction::IntegerMath(op, args) => {
                            let [a, b, c] = args.map(|i| {
                                if i < 0 {
                                    r[(-i) as usize].to_bits() as i32
                                } else {
                                    r[i as usize] as i32
                                }
                            });
                            integer_math(op, a, b, c)
                        }
                        _ => unreachable!(),
                    };
                    r[dst] = value as f32;
                    r[dst + 1] = f32::from_bits(value as u32);
                }
                Instruction::Literal(v) => r[dst] = v,
                Instruction::Arithmetic(op, args) => {
                    let [a, b, c] = args.map(load);
                    r[dst] = finite(apply(op as u8, a, b, c));
                }
                Instruction::Image { uv, image } => {
                    let [u, v] = uv.map(load);
                    let rgb = sample(&self.images[image as usize], u, v);
                    r[dst..dst + 3].copy_from_slice(&rgb.array().map(|x| finite(x as f32)));
                }
                Instruction::Noise {
                    position,
                    parameters,
                } => {
                    let [scale, detail, rough, distortion] = parameters.map(load);
                    let p = position.map(|id| (load(id) * scale).clamp(-1e30, 1e30));
                    r[dst] = crate::noise::distorted(
                        p,
                        detail.clamp(0., 15.),
                        rough.clamp(0., 1.),
                        distortion.clamp(-1e30, 1e30),
                    );
                }
            }
            dst += instruction.width();
        }
        dst
    }
}
