//! Surface-local values for the material interpreter. See context.inc for the
//! corresponding device representation, including the compact ray footprint.
use crate::{Frame, Triangle, Vec3 as V};

#[derive(Clone, Copy, Default)]
pub struct PathState {
    pub depth: usize,
    pub diffuse: u32,
    pub glossy: u32,
    pub transmission: u32,
    pub transparent: usize,
    pub length: f64,
    pub from_diffuse: bool,
    pub transmitted: bool,
    pub shadow: bool,
    pub sampled: bool,
    pub singular: bool,
    pub volume: bool,
    pub portals: usize,
    pub window: V,
}

#[derive(Clone, Copy, Default)]
pub struct Context<'a> {
    pub normal: V,
    pub geometric: V,
    pub incoming: V,
    pub tangent: V,
    pub bitangent: V,
    pub(crate) query_min: f64,
    pub(crate) source: Option<&'a Triangle>,
    pub dpdx: V,
    pub dpdy: V,
    pub duvdx: [f32; 2],
    pub duvdy: [f32; 2],
    pub bary: [f32; 2],
    pub dbdx: [f32; 2],
    pub dbdy: [f32; 2],
    pub backfacing: bool,
    pub background: bool,
    pub path: PathState,
    attributes: &'a [[Frame; 3]],
}

impl<'a> Context<'a> {
    pub(crate) fn volume(attributes: &'a [[Frame; 3]]) -> Self {
        Self {
            attributes,
            ..Self::default()
        }
    }

    /// Point without a mesh, attributes or a differential footprint.
    pub fn point(normal: V, incoming: V, path: PathState) -> Self {
        Self {
            normal,
            geometric: normal,
            incoming,
            path,
            ..Self::default()
        }
    }

    pub fn new(
        tri: &'a Triangle,
        bary: [f32; 2],
        d: V,
        normal: V,
        dp: f64,
        path: PathState,
    ) -> Self {
        let g = tri.geometric(d);
        let backfacing = g.dot(d) > 0.;
        let geometric = if backfacing { -g } else { g };
        let e2 = if tri.has_radii() {
            tri.ribbon_side(d) * tri.curve_radius(bary[0] as f64)
        } else {
            tri.e2
        };
        let [u, v, b, c, e, f] = tri.graph_uv.unwrap_or_default().map(f64::from);
        let (du, dv, eu, ev) = (b - u, c - v, e - u, f - v);
        let det = du * ev - dv * eu;
        let sign = if det < 0. { -1. } else { 1. };
        let axis = if det == 0. {
            tri.e1
        } else {
            (tri.e1 * ev - e2 * dv) * sign
        };
        let tangent = (axis - normal * axis.dot(normal)).unit();
        let bitangent = normal.cross(tangent) * sign;

        // Cycles differential_from_compact(Ng, dP), as in bump.inc. The dual
        // edge basis maps world offsets to barycentric and UV increments.
        let V(x, y, z) = geometric;
        let a = if x != y || x != z {
            V(z - y, x - z, y - x)
        } else {
            V(z - y, x + z, -y - x)
        }
        .unit();
        let area = g.dot(tri.e1.cross(e2));
        let dual = if area == 0. {
            V::ZERO
        } else {
            g * area.recip()
        };
        let offset = |dir: V| {
            let p = dir * dp;
            let s = p.dot(e2.cross(dual));
            let t = p.dot(dual.cross(tri.e1));
            (
                p,
                [s as f32, t as f32],
                [(s * du + t * eu) as f32, (s * dv + t * ev) as f32],
            )
        };
        let (dpdx, dbdx, duvdx) = offset(a);
        let (dpdy, dbdy, duvdy) = offset(geometric.cross(a));
        Self {
            normal,
            geometric,
            incoming: -d,
            tangent,
            bitangent,
            query_min: 0.,
            source: Some(tri),
            dpdx,
            dpdy,
            duvdx,
            duvdy,
            bary,
            dbdx,
            dbdy,
            backfacing,
            background: false,
            path,
            attributes: &tri.graph_attrs,
        }
    }

    pub(super) fn value(self, field: Field, lane: u8, splat: &mut Option<V>) -> f32 {
        let path = self.path;
        let i = lane as usize;
        let surface = path.depth > 0 && !path.shadow && !path.sampled && !path.volume;
        let vector = match field {
            Field::Normal => self.normal,
            Field::Geometric => self.geometric,
            Field::Incoming => self.incoming,
            Field::Tangent => self.tangent,
            Field::Bitangent => self.bitangent,
            Field::Reflection => {
                self.normal * (2. * self.normal.dot(self.incoming)) - self.incoming
            }
            Field::Window => path.window,
            Field::SplatColor => *splat.get_or_insert_with(|| {
                // Object-space real spherical harmonics, degree 0 through 3.
                if self.attributes.len() < 7 {
                    return V::ZERO;
                }
                let vector = |j: usize| {
                    let [x, y, z, _] = self.attributes[j / 3][j % 3];
                    V(x.into(), y.into(), z.into())
                };
                let d = -self.incoming;
                let V(x, y, z) = V(vector(0).dot(d), vector(1).dot(d), vector(2).dot(d)).unit();
                let basis = [
                    0.282094792,
                    -0.488602512 * y,
                    0.488602512 * z,
                    -0.488602512 * x,
                    1.092548431 * x * y,
                    -1.092548431 * y * z,
                    0.315391565 * (3.0 * z * z - 1.0),
                    -1.092548431 * x * z,
                    0.546274215 * (x * x - y * y),
                    -0.590043589 * y * (3.0 * x * x - y * y),
                    2.890611442 * y * x * z,
                    -0.457045799 * y * (5.0 * z * z - 1.0),
                    0.373176332 * z * (5.0 * z * z - 3.0),
                    -0.457045799 * x * (5.0 * z * z - 1.0),
                    1.445305721 * z * (x * x - y * y),
                    -0.5900435899 * x * (x * x - 3.0 * y * y),
                ];
                basis
                    .into_iter()
                    .enumerate()
                    .fold(V::splat(0.5), |sum, (j, b)| sum + vector(3 + j) * b)
            }),
            Field::PixelWidth => {
                let projected = |v: V| (v - self.incoming * v.dot(self.incoming)).length();
                return ((projected(self.dpdx) + projected(self.dpdy)) * 0.5) as f32;
            }
            Field::Length => return path.length as f32,
            // Cycles sets PATH_RAY_EMISSION for background evaluation.
            // Visibility still describes the ray that escaped.
            Field::Depth => return (path.depth + usize::from(self.background)) as f32,
            Field::DiffuseDepth => return path.diffuse as f32,
            Field::GlossyDepth => return path.glossy as f32,
            Field::TransmissionDepth => return path.transmission as f32,
            Field::TransparentDepth => return path.transparent as f32,
            Field::Camera => {
                return (path.depth == 0 && !path.shadow && !path.sampled && !path.volume) as u8
                    as f32;
            }
            Field::Shadow => return path.shadow as u8 as f32,
            Field::Backfacing => return self.backfacing as u8 as f32,
            Field::Singular => return (path.singular && !path.sampled) as u8 as f32,
            Field::Volume => return (path.volume && !path.sampled && !path.shadow) as u8 as f32,
            Field::PortalDepth => return path.portals as f32,
            Field::Diffuse => return (surface && path.from_diffuse) as u8 as f32,
            Field::Glossy => return (surface && !path.from_diffuse) as u8 as f32,
            Field::Transmission => return (surface && path.transmitted) as u8 as f32,
            Field::Reflect => return (surface && !path.transmitted) as u8 as f32,
            Field::Attribute | Field::Alpha => {
                let index = if field == Field::Alpha { 3 } else { i % 3 };
                let Some([a, b, c]) = self.attributes.get(i / 3) else {
                    return 0.;
                };
                let [u, v] = self.bary;
                return a[index] * (1. - u - v) + b[index] * u + c[index] * v;
            }
        };
        vector.array()[i] as f32
    }
}

// Discriminants are shared with shaderContextValue in context.inc.
#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
pub(super) enum Field {
    Normal,
    Geometric,
    Incoming,
    Tangent,
    Bitangent,
    Reflection,
    Length,
    Depth,
    DiffuseDepth,
    GlossyDepth,
    TransmissionDepth,
    TransparentDepth,
    Camera,
    Shadow,
    Backfacing,
    Diffuse,
    Glossy,
    Transmission,
    Reflect,
    Attribute,
    Alpha,
    Singular,
    Volume,
    PortalDepth,
    PixelWidth,
    Window,
    SplatColor,
}

impl Field {
    pub(super) fn parse(op: &str) -> Option<Self> {
        use Field::*;
        Some(match op {
            "splat_color" => SplatColor,
            "normal" => Normal,
            "geometric" => Geometric,
            "incoming" => Incoming,
            "tangent" => Tangent,
            "bitangent" => Bitangent,
            "reflection" => Reflection,
            "ray_length" => Length,
            "depth" => Depth,
            "diffuse_depth" => DiffuseDepth,
            "glossy_depth" => GlossyDepth,
            "transmission_depth" => TransmissionDepth,
            "transparent_depth" => TransparentDepth,
            "camera_ray" => Camera,
            "shadow_ray" => Shadow,
            "backfacing" => Backfacing,
            "diffuse_ray" => Diffuse,
            "glossy_ray" => Glossy,
            "transmission_ray" => Transmission,
            "reflection_ray" => Reflect,
            "singular_ray" => Singular,
            "volume_ray" => Volume,
            "portal_depth" => PortalDepth,
            "window" => Window,
            "pixel_width" => PixelWidth,
            _ => return None,
        })
    }
    pub(super) fn vector(self) -> bool {
        (self as u8) <= Self::Reflection as u8
            || matches!(self, Self::Attribute | Self::Window | Self::SplatColor)
    }
}

// Dielectric Fresnel and Layer Weight, with the relative IOR supplied by the
// exporter so back-face hits can use the reciprocal.
pub(super) fn shader_fresnel(dot: f32, eta: f32) -> f32 {
    let c = dot.abs().min(1.);
    let g2 = eta * eta - 1. + c * c;
    if g2 <= 0. {
        return 1.;
    }
    let g = g2.sqrt();
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.) / (c * (g - c) + 1.);
    0.5 * a * a * (1. + b * b)
}

pub(super) fn shader_facing(dot: f32, blend: f32) -> f32 {
    let b = blend.clamp(0., 0.99999);
    let exponent = if b < 0.5 { 2. * b } else { 0.5 / (1. - b) };
    1. - dot.abs().min(1.).powf(exponent)
}
