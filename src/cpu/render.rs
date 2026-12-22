use crate::domains;
#[path = "transport.rs"]
mod transport;
use crate::{
    bvh::{Bvh, Hit},
    principled::Bsdf,
    sampling::Sampler,
    texture,
};
use br::{
    Emission, Light, Medium, Options, PathState, PointClamp, Result, Scene, Screen, ShaderContext,
    Shape, Special, Triangle, Vec3 as V,
    emitters::{self, Emitters, mis},
    medium,
};
use rayon::prelude::*;
use std::f64::consts::{FRAC_1_PI, PI, TAU};

// A volume-only exit consumes a coplanar surface hit in Cycles. Require
// all three vertices on the exit plane, not just a near intersection.
fn box_exit(m: &Medium, face: &Triangle, o: V, d: V) -> bool {
    if !m.exit_priority || m.hidden & 1 != 0 || face.radii[0] != 0. {
        return false;
    }
    let (lo, hi) = (m.min.array(), m.max.array());
    for k in 0..3 {
        let rate = d.array()[k];
        if rate == 0. {
            continue;
        }
        let plane = if rate > 0. { hi[k] } else { lo[k] };
        if [face.a, face.b, face.c]
            .iter()
            .any(|v| v.array()[k] != plane)
        {
            continue;
        }
        let pos = (o + d * ((plane - o.array()[k]) / rate)).array();
        if (0..3).all(|i| i == k || (lo[i] <= pos[i] && pos[i] <= hi[i])) {
            return true;
        }
    }
    false
}

/// Shadow rays cross at most this many `shadow` glass faces, as Cycles' Transparent Max Bounces
/// 12; one more blocks the light.
const TRANSPARENT_MAX: usize = 12;

/// A shadow segment and the path state inherited at its origin.
#[derive(Clone, Copy)]
struct ShadowRay {
    path: PathState,
    o: V,
    d: V,
    tmax: f64,
    inside: u32,
    crossings: usize,
}

/// Analytic light hit after a smooth or filtered scatter. Only filtered
/// glass competes with a light sample, represented by a positive BSDF PDF.
#[derive(Clone, Copy)]
struct LightRay {
    excluded: u32,
    local_mis: bool,
    reflected: bool,
    diffuse: bool,
    pdf: f64,
}
impl LightRay {
    fn delta(reflected: bool, excluded: u32) -> Self {
        Self {
            excluded,
            local_mis: false,
            reflected,
            diffuse: false,
            pdf: 0.,
        }
    }
    fn visible(self, diffuse: bool, glossy: bool, transmission: bool) -> bool {
        if self.local_mis {
            diffuse && glossy
        } else if self.diffuse {
            // A translucent ray is diffuse and transmitted: a light hidden from either misses it.
            diffuse && (self.reflected || transmission)
        } else if self.reflected {
            glossy
        } else {
            transmission
        }
    }
    fn weight(self, inv_light_pdf: f64) -> f64 {
        if self.pdf > 0. {
            mis(self.pdf * inv_light_pdf, 1.)
        } else {
            1.
        }
    }
}

fn sun_direction(axis: V, angle: f64, u: f64, v: f64) -> V {
    let c = (0.5 * angle).cos();
    direction_about(axis, 1. - u * (1. - c), v)
}

fn direction_about(axis: V, z: f64, v: f64) -> V {
    direction_polar(axis, z, (1. - z * z).sqrt(), v)
}

fn direction_polar(axis: V, z: f64, radius: f64, v: f64) -> V {
    let a = if axis.0.abs() > 0.8 {
        V(0., 1., 0.)
    } else {
        V(1., 0., 0.)
    };
    let tangent = axis.cross(a).unit();
    let bitangent = axis.cross(tangent);
    let p = TAU * v;
    (axis * z + tangent * (radius * p.cos()) + bitangent * (radius * p.sin())).unit()
}

/// GGX glass with an optional Filter Glossy lower bound on alpha. The opaque
/// Principled layer still uses the original Fresnel to attenuate diffuse.
struct GlassFilter {
    base_ior: f64,
    refraction_only: bool,
    beckmann: bool,
    sheet_reflection: Option<bool>,
    tangent: V,
    aspect: f64,
    film: V,
    n: V,
    view: V,
    alpha: f64,
    ior: f64,
    eta: f64, // transmitted / incident IOR
    transmission: f64,
    tint: V,
    principled: bool,
    reflect: bool,
    refract: bool,
}

fn glass_fresnel(c: f64, eta: f64) -> f64 {
    let t2 = eta * eta + c * c - 1.;
    if t2 <= 0. {
        return 1.;
    }
    let t = t2.sqrt();
    let p = eta * eta * c;
    0.5 * (((c - t) / (c + t)).powi(2) + ((p - t) / (p + t)).powi(2))
}

// Principled uses the dispersed Fresnel curve between the authored F0 and white.
fn dispersive_fresnel(f: f64, eta: f64, base: f64) -> f64 {
    if base == 0. {
        return f;
    }
    let f0 = |n: f64| ((n - 1.) / (n + 1.)).powi(2);
    let actual = f0(eta);
    let t = ((f - actual) / (1. - actual)).clamp(0., 1.);
    f0(base) * (1. - t) + t
}

fn sample_sheet(
    c: f64,
    base: V,
    spec: V,
    film: V,
    alpha: f64,
    pick: f64,
    secondary: bool,
) -> (bool, V, f64) {
    let (r, mut t) = br::coat::sheet_terms(c, base, spec, film);
    let width = br::coat::sheet_alpha(alpha, film.2);
    // The closure interpreter already allocated this part to transparent traversal.
    if secondary && width == 0. {
        t = V::ZERO;
    }
    let mean = V::splat(1. / 3.);
    let pr = r.dot(mean) / (r + t).dot(mean).max(1e-12);
    let reflect = pick < pr;
    let (mut tint, alpha) = if reflect {
        (r * pr.recip(), alpha)
    } else {
        (t * (1. - pr).max(1e-12).recip(), width)
    };
    if alpha * alpha <= 2e-10 {
        return (reflect, tint, 0.);
    }
    let (e, avg, _) = br::ggx_energy::lookup(alpha.sqrt(), c);
    let color = if reflect { spec } else { V::splat(1.) };
    tint = tint * color.map(|x| 1. + (1. - e) / e * x * avg / (1. - x * (1. - avg)));
    (reflect, tint, alpha)
}

impl GlassFilter {
    fn ellipse(&self, w: V, aspect: f64) -> f64 {
        (w.dot(self.tangent) * aspect).powi(2)
            + (w.dot(self.n.cross(self.tangent)) / aspect).powi(2)
    }
    fn lambda(&self, c: f64, w: V) -> f64 {
        let tan2 = if self.aspect > 0. && self.aspect != 1. {
            self.ellipse(w, self.aspect.recip()) / (c * c)
        } else {
            1. / (c * c) - 1.
        };
        0.5 * ((1. + self.alpha.powi(2) * tan2).sqrt() - 1.)
    }
    // Directional albedo of the original, smooth closures. Cycles keeps
    // these selection probabilities when it broadens the microfacets.
    fn weights(&self) -> [f64; 3] {
        let nv = self.n.dot(self.view);
        let t = self.transmission;
        let mean = |c: V| (c.0 + c.1 + c.2) / 3.;
        let tint = mean(self.tint);
        let fv = if self.reflect {
            glass_fresnel(nv, self.ior)
        } else {
            0.
        };
        let fg = dispersive_fresnel(glass_fresnel(nv, self.eta), self.eta, self.base_ior);
        let wd = (1. - t) * (1. - fv) * mean(self.tint * self.tint);
        let wr = (1. - t) * fv;
        let wt = if self.principled {
            t * (fg + (1. - fg) * tint)
        } else {
            t
        };
        let total = (wd + wr + wt).max(1e-12);
        [wd / total, wr / total, wt / total]
    }
    /// Cosine-weighted BSDF and the full solid-angle mixture density.
    fn eval(&self, l: V) -> (V, f64) {
        self.eval_visible(l, true, true, true)
    }

    // Light visibility masks the evaluated closures, not the sampling density.
    // Cycles classifies the glass closure as both glossy and transmissive.
    fn eval_visible(
        &self,
        l: V,
        allow_diffuse: bool,
        glossy: bool,
        transmission: bool,
    ) -> (V, f64) {
        let nv = self.n.dot(self.view);
        let nl = self.n.dot(l);
        if nv <= 0. || nl == 0. {
            return (V::ZERO, 0.);
        }
        if self.refraction_only {
            if nl >= 0. || !self.refract || !transmission {
                return (V::ZERO, 0.);
            }
            // Walter et al. transmission half-vector and change of measure.
            // Sample the projected normal distribution without a reflection branch.
            let h = self.view + l * self.eta;
            let h2 = h.dot(h);
            if h2 < 1e-20 {
                return (V::ZERO, 0.);
            }
            let h = h * h2.sqrt().recip().copysign(self.n.dot(h));
            let (nh, vh, lh) = (self.n.dot(h), self.view.dot(h), l.dot(h));
            if nh <= 0. || vh <= 0. || lh >= 0. {
                return (V::ZERO, 0.);
            }
            let a2 = self.alpha.powi(2);
            let d = if self.beckmann {
                ((1. - nh.powi(-2)) / a2).exp() / (PI * a2 * nh.powi(4))
            } else {
                a2 / (PI * (1. - nh * nh + a2 * nh * nh).powi(2))
            };
            let jac = -self.eta.powi(2) * lh / h2;
            let lambda = |c: f64| {
                let a = c / (self.alpha * (1. - c * c).max(0.).sqrt()).max(1e-12);
                if a >= 1.6 {
                    0.
                } else {
                    (1. - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a)
                }
            };
            let g = if self.beckmann {
                (1. + lambda(nv) + lambda(-nl)).recip()
            } else {
                (1. + self.lambda(nv, self.view) + self.lambda(nl, l)).recip()
            };
            return (self.tint * (d * jac * vh * g / nv), d * nh * jac);
        }
        if let Some(reflect) = self.sheet_reflection {
            if (nl > 0.) != reflect
                || !(if reflect {
                    glossy && self.reflect
                } else {
                    transmission && self.refract
                })
            {
                return (V::ZERO, 0.);
            }
            // Fold outgoing transmission onto the reflected hemisphere.
            // Mirroring preserves the solid-angle measure.
            let l = if reflect { l } else { l - self.n * (2. * nl) };
            let h = (self.view + l).unit();
            let a2 = self.alpha.powi(2);
            let den = 1. + self.n.dot(h).powi(2) * (a2 - 1.);
            let common = 0.25 * a2 / (PI * nv * den.powi(2));
            let mask = 1. + self.lambda(nv, self.view);
            return (
                self.tint * (common / (mask + self.lambda(nl, l))),
                common / mask,
            );
        }
        let [wd, wr, wt] = self.weights();
        let t = self.transmission;
        let tint = (self.tint.0 + self.tint.1 + self.tint.2) / 3.;
        // Disabling reflective caustics removes the opaque Fresnel layer,
        // leaving the diffuse part of partial transmission unattenuated.
        let fv = if self.reflect {
            glass_fresnel(nv, self.ior)
        } else {
            0.
        };
        let lambert = if allow_diffuse {
            self.tint * self.tint * ((1. - t) * (1. - fv) * nl.max(0.) * FRAC_1_PI)
        } else {
            V::ZERO
        };
        let diffuse = wd * nl.max(0.) * FRAC_1_PI;
        if self.alpha == 0. || (nl > 0. && !self.reflect) || (nl < 0. && !self.refract) {
            return (lambert, diffuse);
        }
        let h = self.view + l * if nl < 0. { self.eta } else { 1. };
        let h2 = h.dot(h);
        if h2 <= 1e-20 {
            return (lambert, diffuse);
        }
        let h = h.unit();
        let vh = self.view.dot(h).abs();
        let nh = self.n.dot(h);
        let f = dispersive_fresnel(glass_fresnel(vh, self.eta), self.eta, self.base_ior);
        let pr = if self.principled {
            f / (f + (1. - f) * tint).max(1e-12)
        } else {
            f
        };
        let (weight, prob, jac) = if nl < 0. {
            (
                self.tint
                    * (if transmission || glossy {
                        t * (1. - f)
                    } else {
                        0.
                    }),
                wt * (1. - pr),
                self.eta.powi(2) * vh * l.dot(h).abs() / h2,
            )
        } else {
            let color = if self.principled {
                V::splat(1.)
            } else {
                self.tint
            };
            (
                color
                    * ((if glossy || transmission { t * f } else { 0. })
                        + if glossy {
                            (1. - t) * glass_fresnel(vh, self.ior)
                        } else {
                            0.
                        }),
                wr + wt * pr,
                0.25,
            )
        };
        let a2 = self.alpha.powi(2);
        let weight = if self.film.0 > 0. {
            let film = br::coat::iridescence(vh, self.film, None);
            if nl < 0. {
                weight * (V::splat(1.) - film) * (1. - f).max(1e-12).recip()
            } else {
                weight * film * f.max(1e-12).recip()
            }
        } else {
            weight
        };
        let den = if self.aspect > 0. && self.aspect != 1. {
            self.ellipse(h, self.aspect) + a2 * nh * nh
        } else {
            1. + nh * nh * (a2 - 1.)
        };
        let common = jac * a2 / (PI * nv * den.powi(2));
        let mask = 1. + self.lambda(nv, self.view);
        // Retain the visible GGX proposal and its density for both glass distributions.
        let response = if self.beckmann && nh > 0. {
            let lambda = |c: f64, w: V| {
                let a = (4. * self.lambda(c, w) * (1. + self.lambda(c, w)))
                    .sqrt()
                    .max(1e-12)
                    .recip();
                if a >= 1.6 {
                    0.
                } else {
                    (1. - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a)
                }
            };
            let c2 = nh * nh;
            let slope = (den - a2 * c2).max(0.) / (a2 * c2);
            jac * (-slope).exp()
                / (PI * nv * a2 * c2 * c2 * (1. + lambda(nv, self.view) + lambda(nl, l)))
        } else {
            common / (mask + self.lambda(nl, l))
        };
        (lambert + weight * response, diffuse + prob * common / mask)
    }

    /// GGX visible normals by spherical caps or projected disks. A sample below the
    /// wrong hemisphere contributes zero. Keep the chosen lobe label even
    /// though the throughput evaluates every closure for that direction.
    /// Returns the direction, diffuse label and singular transmission PDF (zero otherwise).
    fn sample(
        &self,
        pick: f64,
        u: f64,
        v: f64,
        choice: f64,
        cycles: bool,
    ) -> Option<(V, bool, f64)> {
        let n = self.n;
        let nv = n.dot(self.view);
        if nv <= 0. {
            return None;
        }
        if self.refraction_only {
            let rem = (1. - u).max(1e-12);
            let slope = if self.beckmann { -rem.ln() } else { u / rem };
            let z = (1. + self.alpha.powi(2) * slope).sqrt().recip();
            let h = direction_about(n, z, v);
            let vh = self.view.dot(h);
            let k = self.eta.powi(2) + vh * vh - 1.;
            if k <= 0. || vh <= 0. {
                return None;
            }
            let l = (h * (vh - k.sqrt()) - self.view) * self.eta.recip();
            return (l.dot(n) < 0.).then_some((l, false, 0.));
        }
        let [wd, wr, _] = if self.sheet_reflection.is_some() {
            [0., 1., 0.]
        } else {
            self.weights()
        };
        if pick < wd {
            return Some((hemisphere(n, TAU * u, v), true, 0.));
        }
        let opaque = pick < wd + wr;
        let stretch = |w: V| {
            if self.aspect > 0. && self.aspect != 1. {
                let b = n.cross(self.tangent);
                self.tangent * (self.alpha / self.aspect * w.dot(self.tangent))
                    + b * (self.alpha * self.aspect * w.dot(b))
                    + n * w.dot(n)
            } else {
                w * self.alpha + n * ((1. - self.alpha) * w.dot(n))
            }
        };
        let view = stretch(self.view).unit();
        let z = 1. - v * (1. + view.dot(n));
        let w = if cycles {
            let axis = (self.aspect > 0. && self.aspect != 1.).then_some(self.tangent);
            crate::cycles_sampling::visible(n, view, axis, u, v)
        } else {
            direction_about(n, z, u) + view
        };
        let h = stretch(w).unit();
        let vh = h.dot(self.view);
        let eta = if opaque { self.ior } else { self.eta };
        let f = dispersive_fresnel(glass_fresnel(vh, eta), eta, self.base_ior);
        let tint = if self.principled {
            (self.tint.0 + self.tint.1 + self.tint.2) / 3.
        } else {
            1.
        };
        let reflect = opaque || choice * (f + (1. - f) * tint) < f;
        let l = if reflect {
            h * (2. * vh) - self.view
        } else {
            (h * (vh - (eta * eta + vh * vh - 1.).max(0.).sqrt()) - self.view) * eta.recip()
        }
        .unit();
        let nl = n.dot(l);
        if (nl > 0.) != reflect || nl == 0. {
            return None;
        }
        if self.sheet_reflection == Some(false) {
            return Some((l - n * (2. * nl), false, 0.));
        }
        // As eta approaches one the refractive half-vector degenerates.
        // Cycles keeps the sampled direction but treats the transmission
        // as singular, using a large finite PDF for MIS instead of masking.
        let singular_pdf = if !self.principled && !reflect && (eta as f32 - 1.).abs() < 1e-4 {
            (1. - f) * 1e6
        } else {
            0.
        };
        Some((l, false, singular_pdf))
    }
}

struct World<'a> {
    scene: &'a Scene,
    bvh: &'a Bvh,
    emissive: bool,
    emitters: Emitters,
    volume_emitters: Option<Emitters>,
    /// By triangle index, true for `noshadow` specials that light-sampling shadow
    /// rays pass through. Empty when the scene has none.
    no_shadow: Vec<bool>,
    /// Whether any glass lets shadow rays through (`shadow` tint), so shadow rays must
    /// walk their hits in order instead of stopping at the first.
    shadow_glass: bool,
    sun_disk: bool,
    local_mis: bool,
    /// Some object is hidden from diffuse, glossy or transmission rays.
    typed_visibility: bool,
}
/// A path segment o + t d, t in [0, tend] (tend may be infinite), and whether it runs
/// inside a `medium` glass boundary, where the interior media apply.
#[derive(Clone, Copy)]
struct Segment {
    kind: u8,
    o: V,
    d: V,
    tend: f64,
    inside: u32,
}
struct Surface {
    hit: Hit,
    p: V,
    ng: V,
    ns: V,
}
// Relative to cosine-weighted Lambert sampling. The Toon response is
// constant inside the cone and falls linearly in angle at its rim.
fn toon_weight(params: Option<(f64, f64, bool)>, n: V, view: V, l: V) -> f64 {
    let Some((size, smooth, glossy)) = params else {
        return 1.;
    };
    let limit = (size + smooth).min(1.) * PI * 0.5;
    let cosine = n.dot(l);
    let axis = if glossy {
        2. * n.dot(view) * cosine - view.dot(l)
    } else {
        cosine
    };
    let theta = axis.clamp(0., 1.).acos();
    if theta >= limit || cosine <= 0. {
        return 0.;
    }
    let falloff = if smooth > 0. {
        ((size + smooth - theta * 2. / PI) / smooth).min(1.)
    } else {
        1.
    };
    falloff / (2. * (1. - limit.cos()) * cosine)
}
#[derive(Clone, Copy)]
enum RoughDiffuse {
    Burley(f64),
    OrenNayar(f64, V),
}

/// Energy-conserving Oren-Nayar and Disney diffuse relative to Lambert.
fn rough_diffuse_weight(oren: Option<RoughDiffuse>, n: V, view: V, dir: V) -> V {
    let (roughness, color) = match oren {
        None => return V::splat(1.),
        Some(RoughDiffuse::OrenNayar(sigma, color)) => (sigma, color),
        Some(RoughDiffuse::Burley(roughness)) => {
            // Disney diffuse, relative to Lambert. 2 (L.H)^2 = 1 + L.V.
            let grazing = roughness * (1. + dir.dot(view)) - 0.5;
            let factor = |cosine: f64| 1. + grazing * (1. - cosine.clamp(0., 1.)).powi(5);
            return V::splat(factor(n.dot(dir)) * factor(n.dot(view)));
        }
    };
    let g = |c: f64| {
        if c < 1e-6 {
            return std::f64::consts::FRAC_PI_2 - 2. / 3. - c;
        }
        let s = (1. - c * c).max(0.).sqrt();
        s * (c.clamp(-1., 1.).acos() - 2. / 3. - s * c) + 2. / 3. * (s / c) * (1. - s * s * s)
    };
    let sigma = roughness.clamp(0., 1.);
    let a = 1. / (PI + sigma * (std::f64::consts::FRAC_PI_2 - 2. / 3.));
    let b = sigma * a;
    let nl = n.dot(dir).max(0.);
    if nl <= 0. {
        return V::ZERO;
    }
    if b <= 0. {
        return V::splat(1.);
    }
    let nv = n.dot(view).max(0.);
    let mut t = view.dot(dir) - nl * nv;
    if t > 0. {
        t /= nl.max(nv) + f64::MIN_POSITIVE;
    }
    let eavg = a * PI + ((TAU - 5.6) / 3.) * b;
    let ev = a * PI + b * g(nv);
    let el = a * PI + b * g(nl);
    let ms = |albedo: f64| {
        let albedo = albedo.clamp(0., 1.);
        FRAC_1_PI * albedo * (eavg / (1. - eavg)) / (1. - albedo * (1. - eavg))
    };
    let single = a + b * t;
    let k = (1. - ev) * (1. - el);
    V(
        single + ms(color.0) * k,
        single + ms(color.1) * k,
        single + ms(color.2) * k,
    ) * PI
}
/// A shaded path vertex: lifted origin, geometric, unmapped and final shading
/// normals, and whether directions below ng are cut off and bump shadowing applies.
struct Vertex {
    toon: Option<(f64, f64, bool)>,
    oren: Option<RoughDiffuse>,
    path: PathState,
    index: usize,
    o: V,
    ng: V,
    ns: V,
    n: V,
    view: V,
    smooth: bool,
    mapped: bool,
    /// Inside a `medium` glass boundary, where the interior media apply.
    inside: u32,
}
/// A point on an area or ellipse light for the pair (u, v), as w + offset in light units
/// (the sum keeps the order of the original expression, so frames stay byte-identical).
fn area_point(l: &Light, w: V, u: f64, v: f64) -> V {
    let (x, y) = if l.shape == Shape::Ellipse {
        let r = 0.5 * u.sqrt();
        let phi = TAU * v;
        (r * phi.cos(), r * phi.sin())
    } else {
        (u - 0.5, v - 0.5)
    };
    w + l.u * x + l.v * y
}

/// A single position proposal shared by surface, glass and phase vertices.
/// The disk's projected-area factor is distinct from its geometric distance.
/// A rectangle may instead use a solid-angle proposal, with density 1/omega.
struct LampTarget {
    w: V,
    projection: f64,
    solid: Option<f64>,
}

fn lamp_target(l: &Light, o: V, u: f64, v: f64, solid_angle: bool, cycles: bool) -> LampTarget {
    let mut w = l.position - o;
    let mut projection = 1.;
    let mut solid = None;
    match l.shape {
        Shape::Point | Shape::Spot if l.sphere && w.dot(w) > 0. => {
            // Cycles samples the cone a sphere subtends, or every direction from inside it.
            // The projection keeps intensity * projection / t^2 equal to radiance / pdf.
            let (r2, d2) = (l.radius * l.radius, w.dot(w));
            let d = d2.sqrt();
            let outside = d2 > r2;
            let disk = (cycles && outside).then(|| crate::cycles_sampling::disk(u, v));
            let (cosine, spread) = if outside {
                let u = disk.map_or(u, |(x, y)| x * x + y * y);
                let x = r2 / d2;
                let cap = x / (1. + (1. - x).sqrt());
                (1. - u * cap, 2. * cap)
            } else {
                (1. - 2. * u, 4.)
            };
            let root = (r2 - d2 + d2 * cosine * cosine).max(0.).sqrt();
            let t = if outside {
                d * cosine - root
            } else {
                d * cosine + root
            };
            projection = spread * t * t / r2;
            w = if let Some((x, y)) = disk {
                let axis = w * d.recip();
                let a = crate::cycles_sampling::tangent(axis);
                let scale = (spread * 0.5 * (1. + cosine)).sqrt();
                (axis * cosine + (a * x + axis.cross(a) * y) * scale) * t
            } else {
                direction_about(w * d.recip(), cosine, v) * t
            };
        }
        Shape::Point | Shape::Spot if l.radius > 0. && w.dot(w) > 0. => {
            let dist = (w.dot(w) + u * l.radius * l.radius).sqrt();
            projection = w.length() / dist;
            w = direction_about(w.unit(), projection, v) * dist;
        }
        Shape::Point | Shape::Spot => {}
        _ => {
            if let Some((w, projection)) = domains::proposal(l, o, u, v) {
                return LampTarget {
                    w,
                    projection,
                    solid: None,
                };
            }
            let rect = solid_angle && l.shape == Shape::Rectangle;
            if let Some((offset, ratio)) = rect.then(|| rect_solid_angle(l, o, u, v)).flatten() {
                w = offset;
                solid = Some(ratio);
            } else {
                w = area_point(l, w, u, v);
            }
        }
    }
    LampTarget {
        w,
        projection,
        solid,
    }
}

fn finite_light(l: &Light) -> bool {
    matches!(l.shape, Shape::Rectangle | Shape::Ellipse) || l.radius > 0.
}

/// Largest |cos| between a rectangle's unit edges that still counts as a rectangle: exported
/// edges are float32, so intended right angles arrive with |cos| near 1e-7.
const RECT_ORTHO: f64 = 1e-5;
/// Uniform solid-angle sample of a rectangle light seen from o (Urena, Fajardo and King 2013),
/// for the Sobol pair (u, v) that area sampling would use. Returns the offset from o to the
/// sampled point and omega / A (the solid angle over the light's area |U x V|), or None,
/// decided from o and the light alone, never from (u, v): edges further from a right angle
/// than RECT_ORTHO, zero or non-finite edges, o within 1e-5 of the light's size of its plane,
/// or a solid angle of at most 1e-2 sr (the same gates as cuda_trace.cuh rectSolidAngle).
/// V is made orthogonal to U first; that keeps |U x V| and moves points by under 1e-5 of |V|.
fn rect_solid_angle(l: &Light, o: V, u: f64, v: f64) -> Option<(V, f64)> {
    let (exl, vl) = (l.u.length(), l.v.length());
    if !(exl > 0. && vl > 0. && (exl * vl).is_finite()) {
        return None;
    }
    let x = l.u * exl.recip();
    let along = x.dot(l.v);
    if along.abs() > RECT_ORTHO * vl {
        return None;
    }
    let vp = l.v - x * along;
    let eyl = vp.length();
    let y = vp * eyl.recip();
    let mut z = x.cross(y);
    let d = l.position - l.u * 0.5 - l.v * 0.5 - o;
    let mut z0 = d.dot(z);
    if z0 > 0. {
        z = -z;
        z0 = -z0;
    }
    if z0.is_nan() || z0 >= -1e-5 * (exl + eyl) {
        return None;
    }
    let (x0, y0) = (d.dot(x), d.dot(y));
    let (x1, y1) = (x0 + exl, y0 + eyl);
    let (v00, v01, v10, v11) = (V(x0, y0, z0), V(x0, y1, z0), V(x1, y0, z0), V(x1, y1, z0));
    let n0 = v00.cross(v10).unit();
    let n1 = v10.cross(v11).unit();
    let n2 = v11.cross(v01).unit();
    let n3 = v01.cross(v00).unit();
    let angle = |a: V, b: V| (-a.dot(b)).clamp(-1., 1.).acos();
    let (g0, g1, g2, g3) = (angle(n0, n1), angle(n1, n2), angle(n2, n3), angle(n3, n0));
    let k = TAU - g2 - g3;
    let omega = g0 + g1 - k;
    if !(omega > 1e-2 && omega.is_finite()) {
        return None;
    }
    let (b0, b1) = (n0.2, n2.2);
    let au = u * omega + k;
    let fu = (au.cos() * b0 - b1) / au.sin();
    let cu = ((fu * fu + b0 * b0).sqrt().recip().copysign(fu)).clamp(-1., 1.);
    let xu = -(cu * z0) / (1. - cu * cu).max(0.).sqrt();
    let xu = if xu.is_nan() { x0 } else { xu.clamp(x0, x1) };
    let dd = (xu * xu + z0 * z0).sqrt();
    let h0 = y0 / (dd * dd + y0 * y0).sqrt();
    let h1 = y1 / (dd * dd + y1 * y1).sqrt();
    let hv = h0 + v * (h1 - h0);
    // |hv| near 1 is the near (hv < 0) or far edge.
    let yv = if hv * hv < 1. - 1e-12 {
        hv * dd / (1. - hv * hv).sqrt()
    } else if hv < 0. {
        y0
    } else {
        y1
    };
    let yv = if yv.is_nan() { y0 } else { yv.clamp(y0, y1) };
    Some((x * xu + y * yv + z * z0, omega / (exl * eyl)))
}

/// Preserve chromaticity when limiting one throughput-weighted hit, before summation.
fn cap_hit(rgb: V, limit: f64) -> V {
    if limit <= 0. {
        return rgb;
    }
    // Above three times the largest allowed limit, the clamp always binds.
    // Normalize extreme values before summing to avoid overflow.
    let peak = rgb.map(f64::abs).largest();
    if peak > 3e12 {
        let unit = rgb.map(|v| v / peak);
        return unit * (3. * limit / (unit.0.abs() + unit.1.abs() + unit.2.abs()));
    }
    let mean = (rgb.0.abs() + rgb.1.abs() + rgb.2.abs()) / 3.;
    if mean > limit {
        rgb * (limit / mean)
    } else {
        rgb
    }
}

fn hemisphere(n: V, angle: f64, r2: f64) -> V {
    let axis = if n.0.abs() > 0.5 {
        V(0., 1., 0.)
    } else {
        V(1., 0., 0.)
    };
    let u = axis.cross(n).unit();
    let r = r2.sqrt();
    (u * (angle.cos() * r) + n.cross(u) * (angle.sin() * r) + n * (1. - r2).max(0.).sqrt()).unit()
}
// Cycles bssrdf_setup_radius inverts the dipole reflectance per channel.
fn skin_radius(c: f64, eta: f64) -> f64 {
    let f = (0.710 - 1.440 / eta) / eta + 0.668 + 0.0636 * eta;
    let a = 4. / 3. * (1. + f) / (1. - f);
    let (mut lo, mut hi) = (0., 1.);
    let mut mid = 0.;
    for _ in 0..12 {
        mid = (lo + hi) * 0.5;
        let s = f64::sqrt(3. * (1. - mid));
        if 0.5 * mid * (1. + (-a * s).exp()) * (-s).exp() < c {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if c < 1e-4 {
        mid = 0.;
    } else if c >= 0.995 {
        mid = 0.999999;
    }
    (3. * (1. - mid)).sqrt()
}

// Cycles subsurface_random_walk_remap for Legacy and Skin.
fn legacy_albedo(albedo: f64, g: f64) -> f64 {
    let g2 = g * g;
    let g3 = g2 * g;
    let g4 = g3 * g;
    let g5 = g4 * g;
    let g6 = g5 * g;
    let g7 = g6 * g;

    let a = 1.8260523782
        + -1.28451056436 * g
        + -1.79904629312 * g2
        + 9.19393289202 * g3
        + -22.8215585862 * g4
        + 32.0234874259 * g5
        + -23.6264803333 * g6
        + 7.21067002658 * g7;
    let b = 4.98511194385
        + 0.127355959438
            * f64::exp(
                31.1491581433 * g
                    + -201.847017512 * g2
                    + 841.576016723 * g3
                    + -2018.09288505 * g4
                    + 2731.71560286 * g5
                    + -1935.41424244 * g6
                    + 559.009054474 * g7,
            );
    let c = 1.09686102424
        + -0.394704063468 * g
        + 1.05258115941 * g2
        + -8.83963712726 * g3
        + 28.8643230661 * g4
        + -46.8802913581 * g5
        + 38.5402837518 * g6
        + -12.7181042538 * g7;
    let d = 0.496310210422
        + 0.360146581622 * g
        + -2.15139309747 * g2
        + 17.8896899217 * g3
        + -55.2984010333 * g4
        + 82.065982243 * g5
        + -58.5106008578 * g6
        + 15.8478295021 * g7;
    let e = 4.23190299701
        + 0.00310603949088
            * f64::exp(
                76.7316253952 * g
                    + -594.356773233 * g2
                    + 2448.8834203 * g3
                    + -5576.68528998 * g4
                    + 7116.60171912 * g5
                    + -4763.54467887 * g6
                    + 1303.5318055 * g7,
            );
    let f = 2.40602999408
        + -2.51814844609 * g
        + 9.18494908356 * g2
        + -79.2191708682 * g3
        + 259.082868209 * g4
        + -403.613804597 * g5
        + 302.85712436 * g6
        + -87.4370473567 * g7;

    let blend = f64::powf(albedo, 0.25);

    let alpha = (1.0 - blend) * a * f64::powf(f64::atan(b * albedo), c)
        + blend * d * f64::powf(f64::atan(e * albedo), f);
    alpha.clamp(0., 0.999999)
}

impl World<'_> {
    /// Whether triangle `j` blocks a light-sampling shadow ray.
    fn occludes(&self, j: usize) -> bool {
        self.no_shadow.is_empty() || !self.no_shadow[j]
    }
    fn blocks(&self, j: usize, group: u32) -> bool {
        self.occludes(j)
            && (group == 0
                || self
                    .scene
                    .visibility
                    .get(&self.scene.triangles[j].object)
                    .is_none_or(|v| v[0] & group == 0))
    }
    /// The media a path segment sees: the global ones, plus the interior ones `inside`
    /// a `medium` glass boundary.
    fn media(&self, inside: u32) -> &[Medium] {
        let s = self.scene;
        if s.pass == br::Pass::Reference {
            return if inside != 0 {
                &s.media[s.outside_media..]
            } else {
                &[]
            };
        }
        if inside != 0 {
            &s.media
        } else {
            &s.media[..s.outside_media]
        }
    }
    /// A light-sampling shadow ray o + t d, t in (0, tmax), starting `inside` or outside the
    /// interior media. None when blocked. Otherwise return the product of the transparent
    /// weights, legacy glass tints (at most TRANSPARENT_MAX glass crossings), and
    /// the interior media transmittance on the parts inside. Global media are the caller's.
    /// `fast` picks the traversal the call site used before shadow glass existed, so scenes
    /// without it keep their exact bits.
    fn shadow(&self, ray: ShadowRay, fast: bool, keep: impl Fn(usize) -> bool) -> Option<V> {
        let s = self.scene;
        let ShadowRay {
            o, d, tmax, inside, ..
        } = ray;
        let interior = s.media.len() > s.outside_media;
        let segment = |o: V, t: f64, inside: u32| {
            if inside != 0 && interior {
                medium::transmittance_active(&s.media[s.outside_media..], inside, o, d, t)
            } else {
                V::splat(1.)
            }
        };
        if !self.shadow_glass {
            let hit = if fast {
                self.bvh.post(&s.triangles, o, d, tmax, true, &keep)
            } else {
                self.bvh.trace(&s.triangles, o, d, tmax, true, &keep)
            };
            return hit.is_none().then(|| segment(o, tmax, inside));
        }
        self.walk_shadow(ray, false, keep, |o, t, inside, _, _| segment(o, t, inside))
    }

    // Visit each unobstructed interval, including the one before a blocking surface.
    // The visitor sees the accumulated tint and returns this interval's attenuation.
    fn walk_shadow(
        &self,
        ray: ShadowRay,
        phase: bool,
        keep: impl Fn(usize) -> bool,
        mut segment: impl FnMut(V, f64, u32, V, usize) -> V,
    ) -> Option<V> {
        let s = self.scene;
        let mut tint = V::splat(1.);
        let mut glass = 0;
        let ShadowRay {
            mut o,
            d,
            mut tmax,
            mut inside,
            mut crossings,
            path,
        } = ray;
        loop {
            let Some(h) = self.bvh.trace(&s.triangles, o, d, tmax, false, &keep) else {
                return Some(tint * segment(o, tmax, inside, tint, crossings));
            };
            let attenuation = segment(o, h.t, inside, tint, crossings);
            let tri = &s.triangles[h.index];
            if let Some(&slot) = s.volume_sheets.get(&tri.material) {
                inside = transport::cross(inside, slot, d.dot(tri.geometric(d)) < 0.);
                tint = tint * attenuation;
            } else if let Some(Special::Glass {
                shadow: Some(t),
                medium,
                ..
            }) = s.special[tri.material].map(|sp| sp.kind)
            {
                if glass + crossings >= s.transparent_bounces.unwrap_or(TRANSPARENT_MAX) {
                    return None;
                }
                glass += 1;
                tint = tint * t * attenuation;
                if medium {
                    inside = transport::cross(
                        inside,
                        *s.boundaries.get(&tri.material).unwrap_or(&1),
                        d.dot(tri.geometric(d)) < 0.,
                    );
                }
            } else {
                let shader = s.shaders[tri.material].as_ref()?;
                if !shader.binds_transparent()
                    || crossings + glass >= s.transparent_bounces.unwrap_or(8)
                {
                    return None;
                }
                crossings += 1;
                let uv = texture::uv_at(tri.graph_uv.unwrap_or_default(), h);
                let ctx = self.shader_context(
                    h,
                    d,
                    0.,
                    PathState {
                        length: h.t,
                        transparent: crossings + glass - 1,
                        shadow: !phase,
                        volume: phase,
                        singular: path.singular && !phase,
                        depth: path.depth + 1,
                        ..path
                    },
                );
                let outputs = shader.evaluate(o + d * h.t, ctx, uv.map(|v| v as f32), |m, u, v| {
                    texture::sample_uv(&s.pixels, m, [u.into(), v.into()])
                });
                if let Some(&slot) = s.boundaries.get(&tri.material) {
                    inside = transport::cross(inside, slot, d.dot(tri.geometric(d)) < 0.);
                }
                tint = tint * outputs.transparent * attenuation;
            }
            if tint.largest() <= 0. {
                return None;
            }
            let geometric = tri.geometric(d);
            // Continue past the face from the side the ray leaves to, as glass paths do.
            let p = o + d * h.t;
            let side = if geometric.dot(d) > 0. {
                geometric
            } else {
                -geometric
            };
            o = p + side * (1e-7 * p.map(f64::abs).largest().max(1.));
            tmax = (tmax - h.t).max(0.);
        }
    }
    /// Radiance leaving a hit on an emissive material, the same on both sides.
    fn emitted(&self, e: &Emission, position: V, h: Hit, d: V, dp: f64, path: PathState) -> V {
        let tri = &self.scene.triangles[h.index];
        if let Some(shader) = &self.scene.shaders[tri.material]
            && shader.binds_emission()
        {
            let uv = texture::uv_at(tri.graph_uv.unwrap_or_default(), h);
            return shader
                .evaluate(
                    position,
                    self.shader_context(h, d, dp, path),
                    uv.map(|v| v as f32),
                    |m, u, v| texture::sample_uv(&self.scene.pixels, m, [u.into(), v.into()]),
                )
                .radiance(e.color);
        }
        let Some(map) = &e.blue else {
            return e.color;
        };
        tri.mr.map_or(V::ZERO, |i| {
            let blue = texture::sample(&self.scene.pixels, &self.scene.mappings[i], h).2;
            e.color * map.eval(blue)
        })
    }
    /// Emitter position, solid-angle density and radiance. A missed span returns black.
    fn emitter_point(
        &self,
        table: &Emitters,
        u: f64,
        v: f64,
        origin: V,
        path: PathState,
        sheet_scatter: Option<(V, medium::Phase)>,
    ) -> (usize, V, f64, V, Option<f64>) {
        let (k, u) = table.pick(u);
        let index = table.triangles[k];
        let tri = &self.scene.triangles[index];
        // A scattering point can lie arbitrarily close to an emitting plane.
        // Sample the phase directly there, counting misses as zero.
        let mut phase_weight = None;
        let n = tri.e1.cross(tri.e2);
        let area = 0.5 * n.length();
        let delta = tri.a - origin;
        let center = delta + (tri.e1 + tri.e2) * (1. / 3.);
        let (p, u, v) = if let Some((axis, phase)) = sheet_scatter
            && tri.curve_flags == 0
            && center.dot(center) < 2. * area
            && delta.dot(n).abs() < 2. * area * (0.1 * area).sqrt()
        {
            let (z, correction) = phase.sample(u);
            let d = direction_about(axis, z, v);
            let t = delta.dot(n) / d.dot(n);
            let w = d * t - delta;
            let u = w.cross(tri.e2).dot(n) / n.dot(n);
            let v = tri.e1.cross(w).dot(n) / n.dot(n);
            if !(t > 0. && u >= 0. && v >= 0. && u + v <= 1.) {
                return (index, origin, 0., V::ZERO, None);
            }
            phase_weight = Some(correction);
            (origin + d * t, u, v)
        } else if tri.curve_flags >= 2 {
            let (axis, width) = emitters::cone(tri, origin);
            let delta = width * u;
            let d = direction_polar(axis, 1. - delta, (delta * (2. - delta)).sqrt(), v);
            let Some((r, u, v)) = tri.curve_hit(origin, d).filter(|h| h.0 > 0.) else {
                return (index, origin, 0., V::ZERO, None);
            };
            (origin + d * r, u, v)
        } else {
            let (u, v) = emitters::barycentrics(u, v);
            (tri.a + tri.e1 * u + tri.e2 * v, u, v)
        };
        let h = Hit { index, t: 0., u, v };
        let direction = p - origin;
        let path = PathState {
            depth: path.depth + 1,
            length: direction.length(),
            sampled: true,
            ..path
        };
        let e = if let Some(Special::ImageEmission {
            scale,
            bias,
            floor,
            gains,
        }) = self.scene.special[tri.material].map(|s| s.kind)
        {
            let rgb = tri.mapping.map_or(V::ZERO, |i| {
                texture::sample(&self.scene.pixels, &self.scene.mappings[i], h)
            });
            let mut strength = (floor as f64).max(bias as f64 + scale as f64 * path.diffuse as f64);
            for [threshold, low, high] in gains {
                strength *= if path.portals as f32 > threshold {
                    high
                } else {
                    low
                } as f64;
            }
            rgb * rgb * strength
        } else {
            self.scene.emission[tri.material]
                .as_ref()
                .map_or(V::ZERO, |e| {
                    self.emitted(e, p, h, direction.unit(), 0., path)
                })
        };
        (
            index,
            p,
            if phase_weight.is_some() {
                table.density[k] * area
            } else {
                emitters::solid_angle_pdf(
                    tri,
                    table.density[k],
                    origin,
                    direction.unit(),
                    direction.length(),
                )
            },
            e,
            phase_weight,
        )
    }
    /// One light sample of the emissive triangles, without the path
    /// throughput, weighted by the power heuristic against BSDF sampling.
    /// `bsdf` is None for the legacy Lambertian, whose albedo is already in
    /// the throughput.
    fn next_event<const MEDIA: bool>(
        &self,
        crossings: usize,
        at: &Vertex,
        bsdf: Option<&Bsdf>,
        st: &Sampler,
        si: u32,
        bounce: usize,
    ) -> V {
        let s = self.scene;
        let (u, v) = st.light(si, (1 << 33) + bounce as u64);
        let (i, p, density, e, _) = self.emitter_point(&self.emitters, u, v, at.o, at.path, None);
        if i == at.index || e == V::ZERO {
            return V::ZERO;
        }
        let t = &s.triangles[i];
        let w = p - at.o;
        let r2 = w.dot(w);
        let r = r2.sqrt();
        if r2 <= 0. || !r2.is_finite() {
            return V::ZERO;
        }
        let dir = w * r.recip();
        let spherical = bsdf.is_some_and(|b| b.hair.is_some());
        let cosine = if spherical { 1. } else { at.n.dot(dir) };
        if !density.is_finite()
            || density <= 0.
            || cosine <= 0.
            || at.smooth && at.ng.dot(dir) <= 0.
        {
            return V::ZERO;
        }
        let Some(pass) = self.shadow(
            ShadowRay {
                path: at.path,
                o: at.o,
                d: dir,
                tmax: r * (1. - 1e-7),
                inside: at.inside,
                crossings,
            },
            false,
            |j| {
                j != i
                    && self.occludes(j)
                    && s.visibility.get(&t.object).is_none_or(|m| {
                        s.visibility
                            .get(&s.triangles[j].object)
                            .is_none_or(|v| m[1] & v[0] == 0)
                    })
            },
        ) else {
            return V::ZERO;
        };
        let (f, bsdf_pdf) = match bsdf {
            None => (
                V::splat(FRAC_1_PI * toon_weight(at.toon, at.n, at.view, dir))
                    * rough_diffuse_weight(at.oren, at.n, at.view, dir),
                cosine * FRAC_1_PI,
            ),
            Some(b) => b.eval(at.n, at.view, dir),
        };
        let shadow = if at.mapped {
            // The softening of bump_shadowing_term is for diffuse closures only (B18).
            texture::shadow_for(bsdf.is_some_and(|b| b.glossy_only()), at.ns, at.n, dir)
        } else {
            1.
        };
        let flags = s.visibility.get(&t.object).map_or(0, |v| v[2]);
        let f = if flags & 6 != 0 {
            let share = bsdf.map_or(1., |b| b.diffuse_share(at.n, at.view, dir));
            f * (if flags & 2 == 0 { share } else { 0. }
                + if flags & 4 == 0 { 1. - share } else { 0. })
        } else {
            f
        };
        let light_pdf = density;
        let mut le = e * f * (cosine * shadow * mis(light_pdf, bsdf_pdf) / light_pdf);
        if self.shadow_glass || MEDIA && at.inside != 0 {
            le = le * pass;
        }
        if !MEDIA {
            le
        } else {
            le * medium::transmittance(self.media(0), at.o, dir, r)
        }
    }
    /// At each scattering event, connect to analytic and mesh lights through attenuated
    /// shadow rays. Trace a phase-sampled direction for emission and any additional
    /// scattering events allowed by both the scene and the remaining path depth.
    #[inline(never)]
    fn in_scatter(
        &self,
        parent: PathState,
        throughput: V,
        seg: Segment,
        st: &Sampler,
        si: u32,
        bounces: std::ops::Range<usize>,
    ) -> V {
        let (bounce, depth) = (bounces.start, bounces.end);
        let crossings = parent.transparent;
        let Segment {
            o,
            d,
            tend,
            inside,
            kind: ray_kind,
        } = seg;
        let s = self.scene;
        let media = self.media(inside);
        let (u, v) = st.light(si, 0x1000_0000 + bounce as u64);
        let Some(sc) = medium::sample_active(
            media,
            medium::Ray {
                inside,
                kind: ray_kind,
            },
            o,
            d,
            tend,
            u,
            v,
        ) else {
            return V::ZERO;
        };
        let m = &media[sc.medium];
        let x = o + d * sc.t;
        let limits = s.hit_clamp.unwrap_or_default();
        let scattering = medium::transmittance_active(
            media,
            medium::Ray {
                inside,
                kind: ray_kind,
            },
            o,
            d,
            sc.t,
        ) * m.scattering_at(x, d);
        let initial = throughput * scattering * sc.pdf.recip();
        // Test the full path weight before the common factors are taken
        // outside the sum. Each sampled connection has its own clamp.
        let clamp = |value: V, weight: V, depth: usize| {
            let cap = limits[usize::from(depth > 0)];
            if cap <= 0. {
                return value;
            }
            let [r, g, b] = (value * weight).map(f64::abs).array();
            let total = r + g + b;
            if total > 3. * cap {
                value * (3. * cap / total)
            } else {
                value
            }
        };
        let mesh = self.volume_emitters.as_ref().unwrap_or(&self.emitters);
        // Point and spot lights also get a distance proposal centered on each light. The
        // density of that proposal at distance t along this segment, within [a, b]:
        // equiangular sampling (Kulla and Fajardo 2012) cancels the inverse-square peak.
        let equiangular = |l: &Light, a: f64, b: f64, t: Option<f64>, u: f64| {
            let along = (l.position - o).dot(d);
            let near = (l.position - (o + d * along)).length();
            if !(near > 0. && near.is_finite() && b > a) {
                return (0., 0.);
            }
            let (lo, hi) = (((a - along) / near).atan(), ((b - along) / near).atan());
            if hi <= lo {
                return (0., 0.);
            }
            let offset = match t {
                Some(t) if (a..=b).contains(&t) => t - along,
                Some(_) => return (0., 0.),
                None => near * (lo + u * (hi - lo)).tan(),
            };
            (
                (along + offset).clamp(a, b),
                near / ((hi - lo) * (near * near + offset * offset)),
            )
        };
        let local = |l: &Light| l.volume && matches!(l.shape, Shape::Point | Shape::Spot);
        let direct = |x: V,
                      d: V,
                      inside: u32,
                      m: &Medium,
                      order: usize,
                      reflections: usize,
                      crossings: usize,
                      receiver: Option<usize>,
                      path_weight: V,
                      scale: &dyn Fn(&Light) -> f64| {
            let excluded = receiver
                .and_then(|i| s.exclusions.get(&s.triangles[i].object))
                .copied()
                .unwrap_or(0);
            let angular = |mu: f64| {
                if receiver.is_some() {
                    mu.max(0.) * FRAC_1_PI
                } else {
                    m.phase_at(x).eval(mu)
                }
            };
            let mesh = if receiver.is_some() {
                &self.emitters
            } else {
                mesh
            };
            let path = PathState {
                depth: parent.depth + order + reflections + usize::from(receiver.is_some()),
                glossy: parent.glossy + reflections as u32,
                volume: receiver.is_none(),
                transparent: crossings,
                ..parent
            };
            let contribution = |rgb| clamp(rgb, initial * path_weight, path.depth);
            // Keep first-event samples unchanged and decorrelate subsequent light
            // samples with the same 32-bit dimension offset as the GPU backends.
            let offset = ((order as u32) + u32::from(receiver.is_some()) * 0x10000)
                .wrapping_mul(0x9e37_79b9) as u64;
            let mut sum = V::ZERO;
            let mut dim = 129 + bounce as u64;
            for (li, l) in s.lights.iter().enumerate() {
                // kernel/light/light.h light_select_reached_max_bounces gates light sampling only.
                if bounce > l.max_bounces {
                    continue;
                }
                let (u, v) = if finite_light(l) {
                    let pair = st.light(si, (0x0800_0000 + dim + offset) & 0xffff_ffff);
                    dim += 128;
                    pair
                } else {
                    (0., 0.)
                };
                // A nearby rectangle can subtend almost a hemisphere inside a
                // medium. Sample its solid angle to include the distance and
                // emitter cosine in the proposal density.
                let LampTarget {
                    w,
                    projection,
                    solid,
                } = lamp_target(l, x, u, v, true, false);
                let intensity = if matches!(l.shape, Shape::Rectangle | Shape::Ellipse) {
                    l.area_power(w.dot(w)) * PI.recip()
                } else {
                    l.power
                } * domains::lamp(s, li, x, w, path);
                if receiver.map_or(!l.volume, |_| !l.diffuse || l.link & excluded != 0) {
                    continue;
                }
                let r2 = w.dot(w);
                let r = r2.sqrt();
                let geometry = match l.shape {
                    Shape::Point => projection,
                    Shape::Spot => projection * l.spot_at(x, -w),
                    _ if l.back.dot(w) <= 0. => 0.,
                    _ => solid.map_or_else(|| projection * (l.back.dot(w) / r), |ratio| ratio * r2),
                };
                if !(r2 > 0. && r2.is_finite() && geometry > 0.) {
                    continue;
                }
                let dir = w * r.recip();
                let Some(pass) = self.shadow(
                    ShadowRay {
                        path,
                        o: x,
                        d: dir,
                        tmax: if l.shadow { r * (1. - 1e-7) } else { 0. }, // Cast Shadow off: no shadow ray
                        inside,
                        crossings,
                    },
                    false,
                    |j| self.blocks(j, l.blocker),
                ) else {
                    continue;
                };
                let attenuation = medium::transmittance(self.media(0), x, dir, r) * pass;
                sum = sum
                    + contribution(
                        intensity * attenuation * (geometry * angular(d.dot(dir)) / r2 * scale(l)),
                    );
            }
            for (k, sun) in s.suns.iter().enumerate() {
                if receiver.map_or(!sun.volume, |_| !sun.diffuse || sun.link & excluded != 0) {
                    continue;
                }
                let (su, sv) = st.light(
                    si,
                    (0x5900_0000 + ((k as u64) << 16) + 2 * bounce as u64 + offset) & 0xffff_ffff,
                );
                let dir = sun_direction(sun.direction, sun.angle, su, sv);
                if let Some(pass) = self.shadow(
                    ShadowRay {
                        path,
                        o: x,
                        d: dir,
                        tmax: if sun.shadow { f64::INFINITY } else { 0. },
                        inside,
                        crossings,
                    },
                    true,
                    |j| self.blocks(j, sun.blocker),
                ) {
                    let c = (0.5 * sun.angle).cos();
                    let trans = medium::transmittance(self.media(0), x, dir, f64::INFINITY) * pass;
                    sum = sum
                        + contribution(
                            sun.irradiance
                                * domains::sun(s, k, dir, path)
                                * trans
                                * (2. / (1. + c) * angular(d.dot(dir))),
                        );
                }
            }
            // Phase rays collect volume emission and world light only. A surface emitter therefore
            // gets the full area-to-solid-angle estimator, without a second MIS term.
            if !mesh.is_empty() {
                let (u, v) = st.light(si, (0x2800_0000 + bounce as u64 + offset) & 0xffff_ffff);
                let (i, p, density, e, phase_weight) = self.emitter_point(
                    mesh,
                    u,
                    v,
                    x,
                    path,
                    (receiver.is_none() && m.open_sheet).then(|| (d, m.phase_at(x))),
                );
                let w = p - x;
                let r2 = w.dot(w);
                let [_, group, hidden] = s
                    .visibility
                    .get(&s.triangles[i].object)
                    .copied()
                    .unwrap_or_default();
                let kind = if receiver.is_some() { 2 } else { 64 };
                if hidden & kind == 0 && r2 > 0. && r2.is_finite() && e != V::ZERO {
                    let r = r2.sqrt();
                    let dir = w * r.recip();
                    if density > 0.
                        && density.is_finite()
                        && let Some(pass) = self.shadow(
                            ShadowRay {
                                path,
                                o: x,
                                d: dir,
                                tmax: r,
                                inside,
                                crossings,
                            },
                            false,
                            |j| j != i && self.blocks(j, group),
                        )
                    {
                        let tr = medium::transmittance(self.media(0), x, dir, r) * pass;
                        sum = sum
                            + contribution(
                                e * tr
                                    * (phase_weight.unwrap_or_else(|| angular(d.dot(dir)))
                                        / density),
                            );
                    }
                }
            }
            if receiver.is_some() && !s.world_no_diffuse {
                let (u, v) = st.light(si, (0x5e00_0000 + bounce as u64 + offset) & 0xffff_ffff);
                let wi = direction_about(d, u.sqrt(), v);
                if let Some(pass) = self.shadow(
                    ShadowRay {
                        path,
                        o: x,
                        d: wi,
                        tmax: f64::INFINITY,
                        inside,
                        crossings,
                    },
                    true,
                    |j| self.occludes(j),
                ) {
                    sum = sum
                        + contribution(
                            pass * medium::transmittance(self.media(0), x, wi, f64::INFINITY)
                                * domains::world(
                                    s,
                                    wi,
                                    PathState {
                                        depth: path.depth + 1,
                                        from_diffuse: true,
                                        ..path
                                    },
                                ),
                        );
                }
            }
            sum
        };
        let emission = s
            .media
            .iter()
            .any(|source| (source.emission * m.scatter) != V::ZERO);
        let world = !s.world_no_volume && (s.world * m.scatter) != V::ZERO;
        let extra = s.volume_bounces.min(depth - bounce - 1);
        let mut crossings = crossings;
        // Balance the two distance proposals at the sampled point. The light-centered
        // one covers the interval spanned by every scattering medium on the segment.
        let mut interval = (f64::INFINITY, 0f64);
        let mut distance_pdf = 0.;
        medium::densities(
            media,
            medium::Ray {
                inside,
                kind: ray_kind,
            },
            o,
            d,
            tend,
            |i, a, b, pdf| {
                interval = (interval.0.min(a), interval.1.max(b));
                if i == sc.medium {
                    distance_pdf = pdf(sc.t);
                }
            },
        );
        let mut sum = direct(x, d, inside, m, 0, 0, crossings, None, V::splat(1.), &|l| {
            if !local(l) {
                return 1.;
            }
            let (_, pdf) = equiangular(l, interval.0, interval.1, Some(sc.t), 0.);
            distance_pdf / (distance_pdf + pdf)
        });
        let indirect = extra > 0
            && s.surface_bounces
                .is_none_or(|limits| parent.diffuse < limits[0]);
        let glossy = extra > 0
            && s.surface_bounces
                .is_none_or(|limits| parent.glossy < limits[1]);
        if emission
            || glossy
            || indirect
            || world
            || (extra > 0
                && (!mesh.is_empty()
                    || s.lights.iter().any(|l| l.volume)
                    || s.suns.iter().any(|l| l.volume)))
        {
            let mut weight = V::splat(1.);
            let (mut x, mut d, mut inside, mut m) = (x, d, inside, m);
            let mut reflections = 0;
            for order in 0..=extra {
                if (bounce + order + reflections + 1 >= depth || order == extra)
                    && !emission
                    && !world
                {
                    break;
                }
                let dim = (order as u64) << 16 | bounce as u64;
                let (u, v) = st.light(si, 0x1800_0000 + dim);
                let (z, correction) = m.phase_at(x).sample(u);
                let dir = direction_about(d, z, v);
                let mut incoming = V::ZERO;
                let mut next = None;
                let mut selected_dir = dir;
                let mut reflected_segment = false;
                let mut count = 0.;
                let mut interval = 0;
                let path = PathState {
                    depth: parent.depth + order + reflections,
                    glossy: parent.glossy + reflections as u32,
                    transparent: crossings,
                    ..parent
                };
                let phase_visible = |j: usize| {
                    s.visibility
                        .get(&s.triangles[j].object)
                        .is_none_or(|v| v[2] & 64 == 0)
                };
                let escape = self.walk_shadow(
                    ShadowRay {
                        path,
                        o: x,
                        d: dir,
                        tmax: f64::INFINITY,
                        inside,
                        crossings,
                    },
                    true,
                    phase_visible,
                    |o, t, inside, tint, used| {
                        let media = self.media(inside);
                        if emission {
                            incoming = incoming
                                + tint
                                    * medium::emission_active(
                                        media,
                                        medium::Ray { inside, kind: 16 },
                                        o,
                                        dir,
                                        t,
                                    );
                        }
                        if order < extra && bounce + order + reflections + 1 < depth {
                            // Shadow glass splits a ray into intervals. Keep one
                            // uniformly among those with scattering, multiplying
                            // by their count to estimate the sum over all of them.
                            let slot = dim + (interval << 12);
                            interval += 1;
                            let (u, v) = st.light(si, 0x3000_0000 + slot);
                            if let Some(sc) = medium::sample_active(
                                media,
                                medium::Ray { inside, kind: 16 },
                                o,
                                dir,
                                t,
                                u,
                                v,
                            ) {
                                count += 1.;
                                if count == 1. || st.light(si, 0x3800_0000 + slot).0 * count < 1. {
                                    let m = &media[sc.medium];
                                    let tr = medium::transmittance_active(
                                        media,
                                        medium::Ray { inside, kind: 16 },
                                        o,
                                        dir,
                                        sc.t,
                                    );
                                    next = Some((
                                        used,
                                        o + dir * sc.t,
                                        inside,
                                        m,
                                        tint * tr
                                            * m.scattering_at(o + dir * sc.t, dir)
                                            * sc.pdf.recip(),
                                    ));
                                }
                            }
                        }
                        medium::transmittance_active(
                            media,
                            medium::Ray { inside, kind: 16 },
                            o,
                            dir,
                            t,
                        )
                    },
                );
                // The phase ray has scattered at least once. Its escape term
                // is separate from the unscattered world seen by the camera.
                if world && let Some(tr) = escape {
                    incoming = incoming
                        + tr * domains::world(
                            s,
                            dir,
                            PathState {
                                volume: true,
                                ..path
                            },
                        );
                }
                incoming = clamp(incoming, initial * weight * correction, path.depth);
                // Direct mesh sampling already covers emission on the
                // phase hit. A glossy return can reach a different emitter
                // or contribute another scattering interval.
                if (indirect || glossy)
                    && order < extra
                    && bounce + order + reflections + 1 < depth
                    && let Some(hit) =
                        self.bvh
                            .trace(&s.triangles, x, dir, 1e300, false, phase_visible)
                {
                    let tri = &s.triangles[hit.index];
                    if s.special[tri.material].is_none() {
                        let mut albedo = tri.mapping.map_or(s.materials[tri.material], |i| {
                            texture::sample(&s.pixels, &s.mappings[i], hit)
                        });
                        if let Some(shader) = &s.shaders[tri.material]
                            && !shader.has_surface()
                        {
                            let uv = texture::uv_at(tri.graph_uv.unwrap_or_default(), hit);
                            let context = self.shader_context(
                                hit,
                                dir,
                                0.,
                                PathState {
                                    depth: path.depth + 1,
                                    length: hit.t,
                                    volume: true,
                                    ..path
                                },
                            );
                            let outputs = shader.evaluate(
                                x + dir * hit.t,
                                context,
                                uv.map(|v| v as f32),
                                |m, u, v| texture::sample_uv(&s.pixels, m, [u.into(), v.into()]),
                            );
                            albedo = outputs.base.unwrap_or(albedo);
                        }
                        let fraction =
                            s.principled[tri.material].map_or(1., |p| 1. - p.metallic as f64);
                        if fraction < 1.
                            && glossy
                            && bounce + order + reflections + 2 <= depth
                            && s.surface_bounces
                                .is_none_or(|limits| path.glossy < limits[1])
                        {
                            let surface = s.principled[tri.material].unwrap();
                            let n = tri.geometric(dir);
                            let n = if n.dot(dir) > 0. { -n } else { n };
                            let rough = surface.roughness as f64;
                            let (e, avg, ed) =
                                br::ggx_energy::lookup(rough, n.dot(-dir).clamp(0., 1.));
                            let bsdf = Bsdf::new(albedo, 1., rough)
                                .multiscatter(if surface.multiscatter { e } else { 1. }, avg, ed)
                                .with_sun_disk(true);
                            let (a, b) = st.light(si, 0x7100_0000 + dim);
                            if let Some((wi, w, _, _)) = bsdf.sample_lobe(n, -dir, a, b, hemisphere)
                                && wi.dot(n) > 0.
                            {
                                let p = x + dir * hit.t + n * 1e-7;
                                let ray = medium::Ray { inside, kind: 4 };
                                let media = self.media(inside);
                                let throughput = medium::transmittance_active(
                                    media,
                                    medium::Ray { inside, kind: 16 },
                                    x,
                                    dir,
                                    hit.t,
                                ) * w
                                    * (1. - fraction);
                                let target =
                                    self.bvh.trace(&s.triangles, p, wi, 1e300, false, |i| {
                                        s.visibility
                                            .get(&s.triangles[i].object)
                                            .is_none_or(|v| v[2] & 4 == 0)
                                    });
                                let end = target.map_or(1e300, |h| h.t);
                                let arrival = PathState {
                                    depth: path.depth + 2,
                                    glossy: path.glossy + 1,
                                    volume: false,
                                    from_diffuse: false,
                                    length: end,
                                    ..path
                                };
                                let le = if let Some(h) = target {
                                    let face = &s.triangles[h.index];
                                    s.emission[face.material].as_ref().map_or(V::ZERO, |e| {
                                        self.emitted(e, p + wi * h.t, h, wi, 0., arrival)
                                    })
                                } else if !s.world_no_glossy {
                                    domains::world(s, wi, arrival)
                                } else {
                                    V::ZERO
                                };
                                incoming = incoming
                                    + throughput
                                        * clamp(
                                            medium::emission_active(media, ray, p, wi, end)
                                                + medium::transmittance_active(
                                                    media, ray, p, wi, end,
                                                ) * le,
                                            initial * weight * correction * throughput,
                                            arrival.depth,
                                        );
                                // The pre- and post-reflection chords compete for the
                                // same next-event slot, with one vote per chord.
                                let (u, v) = st.light(si, 0x7200_0000 + dim);
                                if bounce + order + reflections + 2 < depth
                                    && let Some(sc) =
                                        medium::sample_active(media, ray, p, wi, end, u, v)
                                {
                                    count += 1.;
                                    if st.light(si, 0x7300_0000 + dim).0 * count < 1. {
                                        selected_dir = wi;
                                        reflected_segment = true;
                                        let point = p + wi * sc.t;
                                        let material = &media[sc.medium];
                                        next = Some((
                                            crossings,
                                            point,
                                            inside,
                                            material,
                                            throughput
                                                * medium::transmittance_active(
                                                    media, ray, p, wi, sc.t,
                                                )
                                                * material.scattering_at(point, wi)
                                                * sc.pdf.recip(),
                                        ));
                                    }
                                }
                            }
                        }
                        if indirect && fraction > 0. && albedo.largest() > 0. {
                            let geometric = tri.geometric(dir);
                            let ng = if geometric.dot(dir) < 0. {
                                geometric
                            } else {
                                -geometric
                            };
                            let p = x + dir * hit.t + ng * 1e-7;
                            let tr = medium::transmittance_active(
                                self.media(inside),
                                medium::Ray { inside, kind: 16 },
                                x,
                                dir,
                                hit.t,
                            );
                            let reflected = direct(
                                p,
                                ng,
                                inside,
                                m,
                                order,
                                reflections,
                                crossings,
                                Some(hit.index),
                                weight * correction * tr * albedo * fraction,
                                &|_| 1.,
                            );
                            incoming = incoming + tr * albedo * reflected * fraction;
                        }
                    }
                }
                sum = sum + weight * incoming * correction;
                let Some((used, p, interior, material, factor)) = next else {
                    break;
                };
                weight = weight * (correction * count) * factor;
                if weight == V::ZERO {
                    break;
                }
                reflections += usize::from(reflected_segment);
                (x, d, inside, m) = (p, selected_dir, interior, material);
                crossings = used;
                sum = sum
                    + weight
                        * direct(
                            x,
                            d,
                            inside,
                            m,
                            order + 1,
                            reflections,
                            crossings,
                            None,
                            weight,
                            &|_| 1.,
                        );
            }
        }
        let mut total = scattering * sum * sc.pdf.recip();
        // The light-centered proposal, once per light. Sum the media at the drawn
        // point, each balanced against its own distance density.
        if interval.1 > interval.0 {
            let path = PathState {
                volume: true,
                ..parent
            };
            for (k, l) in s.lights.iter().enumerate().filter(|(_, l)| local(l)) {
                // kernel/light/light.h light_select_reached_max_bounces gates light sampling only.
                if bounce > l.max_bounces {
                    continue;
                }
                let dim = (0x6a00_0000 + bounce as u64 + 128 * k as u64) & 0xffff_ffff;
                let (u, _) = st.light(si, dim);
                let (t, proposal) = equiangular(l, interval.0, interval.1, None, u);
                if proposal <= 0. {
                    continue;
                }
                let x = o + d * t;
                let (lu, lv) = if finite_light(l) {
                    st.light(
                        si,
                        (0x6b00_0000 + bounce as u64 + 128 * k as u64) & 0xffff_ffff,
                    )
                } else {
                    (0., 0.)
                };
                let LampTarget { w, projection, .. } = lamp_target(l, x, lu, lv, false, false);
                let r2 = w.dot(w);
                let r = r2.sqrt();
                let geometry = if l.shape == Shape::Spot {
                    projection * l.spot_at(x, -w)
                } else {
                    projection
                };
                if !(r2 > 0. && r2.is_finite() && geometry > 0.) {
                    continue;
                }
                let dir = w * r.recip();
                let Some(pass) = self.shadow(
                    ShadowRay {
                        path,
                        o: x,
                        d: dir,
                        tmax: if l.shadow { r * (1. - 1e-7) } else { 0. }, // Cast Shadow off: no shadow ray
                        inside,
                        crossings: parent.transparent,
                    },
                    false,
                    |j| self.blocks(j, l.blocker),
                ) else {
                    continue;
                };
                let mut scattering = V::ZERO;
                medium::densities(
                    media,
                    medium::Ray {
                        inside,
                        kind: ray_kind,
                    },
                    o,
                    d,
                    tend,
                    |i, a, b, pdf| {
                        if (a..=b).contains(&t) {
                            let m = &media[i];
                            scattering = scattering
                                + m.scattering_at(x, d)
                                    * (m.phase_at(x).eval(d.dot(dir)) / (proposal + pdf(t)));
                        }
                    },
                );
                let attenuation = medium::transmittance(self.media(0), x, dir, r)
                    * pass
                    * medium::transmittance_active(
                        media,
                        medium::Ray {
                            inside,
                            kind: ray_kind,
                        },
                        o,
                        d,
                        t,
                    );
                total = total
                    + clamp(
                        l.power
                            * domains::lamp(s, k, x, w, path)
                            * attenuation
                            * scattering
                            * (geometry / r2),
                        throughput,
                        parent.depth,
                    );
            }
        }
        total
    }
    /// Radiance of the lights the ray o + t d leaving a glass or mirror event meets for t in
    /// (0, tend), each attenuated by media up to the light: rectangles and ellipses on
    /// their front side, and points with a radius as a disk facing o. Lights disabled
    /// for the event (`reflected` or transmitted) are skipped. Lights neither block
    /// nor end the path. With an active limit each light must be weighted before
    /// clamping. Otherwise the caller weights the sum as usual.
    fn lights_seen<const MEDIA: bool>(
        &self,
        seg: Segment,
        ray: LightRay,
        path: PathState,
        throughput: V,
        limit: f64,
    ) -> V {
        let Segment {
            o,
            d,
            tend,
            inside,
            kind: ray_kind,
        } = seg;
        let s = self.scene;
        let mut sum = V::ZERO;
        let attenuate = |le: V, t: f64| {
            let value = if MEDIA {
                le * medium::transmittance_active(
                    self.media(inside),
                    medium::Ray {
                        inside,
                        kind: ray_kind,
                    },
                    o,
                    d,
                    t,
                )
            } else {
                le
            };
            if limit > 0. {
                cap_hit(throughput * value, limit)
            } else {
                value
            }
        };
        for (li, l) in s.lights.iter().enumerate() {
            if l.no_mis
                || ray.excluded & l.link != 0
                || !ray.visible(l.diffuse, l.glossy, l.transmission)
            {
                continue;
            }
            let tend = if l.blocker != 0 && tend.is_finite() {
                self.bvh
                    .trace(&s.triangles, o, d, f64::INFINITY, false, |j| {
                        s.visibility
                            .get(&s.triangles[j].object)
                            .is_none_or(|v| v[0] & l.blocker == 0)
                    })
                    .map_or(f64::INFINITY, |h| h.t)
            } else {
                tend
            };
            if matches!(l.shape, Shape::Point | Shape::Spot) {
                if l.radius <= 0. {
                    continue;
                }
                let c = l.position - o;
                if l.sphere {
                    let (r2, d2, along) = (l.radius * l.radius, c.dot(c), c.dot(d));
                    let root = r2 - d2 + along * along;
                    if !(root >= 0. && d2.is_finite()) {
                        continue;
                    }
                    let outside = d2 > r2;
                    let t = if outside {
                        along - root.sqrt()
                    } else {
                        along + root.sqrt()
                    };
                    if t > 0. && t < tend {
                        let solid = if outside {
                            let x = r2 / d2;
                            TAU * x / (1. + (1. - x).sqrt())
                        } else {
                            2. * TAU
                        };
                        sum = sum
                            + attenuate(
                                l.power
                                    * domains::lamp(s, li, o, d * t, path)
                                    * (PI * r2).recip()
                                    * ray.weight(solid)
                                    * if l.shape == Shape::Spot {
                                        l.spot_at(o, -d)
                                    } else {
                                        1.
                                    },
                                t,
                            );
                    }
                    continue;
                }
                let distance = c.length();
                if !(distance > 0. && distance.is_finite()) {
                    continue;
                }
                let facing = d.dot(c) / distance;
                if facing <= 0. {
                    continue;
                }
                let t = distance / facing;
                let q = d * t - c;
                if t > 0. && t < tend && q.dot(q) <= l.radius * l.radius {
                    let area = PI * l.radius * l.radius;
                    sum = sum
                        + attenuate(
                            l.power
                                * domains::lamp(s, li, o, d * t, path)
                                * area.recip()
                                * ray.weight(area * facing / (t * t))
                                * if l.shape == Shape::Spot {
                                    l.spot_at(o, -d)
                                } else {
                                    1.
                                },
                            t,
                        );
                }
                continue;
            }
            if l.shape != Shape::Rectangle && l.shape != Shape::Ellipse {
                continue;
            }
            let Some((t, area)) = domains::area_hit(l, o, d, tend) else {
                continue;
            };
            let facing = d.dot(l.back);
            let inv_pdf = if let Some((_, _, ratio)) = domains::spread_disk(l, o) {
                area * ratio * facing / (t * t)
            } else if !ray.local_mis && ray.pdf > 0. && l.shape == Shape::Rectangle {
                rect_solid_angle(l, o, 0.5, 0.5)
                    .map_or(area * facing / (t * t), |(_, ratio)| area * ratio)
            } else {
                area * facing / (t * t)
            };
            sum = sum
                + attenuate(
                    l.area_power(t * t)
                        * domains::lamp(s, li, o, d * t, path)
                        * (PI * area).recip()
                        * ray.weight(inv_pdf),
                    t,
                );
        }
        sum
    }
    /// Radiance of the finite Sun disks an escaping ray o + t d leaving a glass or mirror event
    /// points into, weighted like [`Self::lights_seen`]. Cycles shows a Sun of angle a > 0 to
    /// glossy and transmission rays with uniform radiance E / (pi sin^2(a / 2)), so the
    /// disk carries irradiance E; a zero angle is a delta no ray sees.
    /// A blocked ray can still escape for a Sun that excludes all intervening blockers.
    fn suns_seen<const MEDIA: bool>(
        &self,
        seg: Segment,
        ray: LightRay,
        path: PathState,
        throughput: V,
        limit: f64,
    ) -> V {
        let Segment {
            o,
            d,
            inside,
            kind: ray_kind,
            ..
        } = seg;
        let s = self.scene;
        let mut sum = V::ZERO;
        for (k, sun) in s.suns.iter().enumerate() {
            let half = 0.5 * sun.angle;
            let visible = ray.excluded & sun.link == 0
                && ray.visible(sun.diffuse, sun.glossy, sun.transmission);
            if !visible || half <= 0. || d.dot(sun.direction) < half.cos() {
                continue;
            }
            if seg.tend.is_finite()
                && (sun.blocker == 0
                    || self
                        .bvh
                        .trace(&s.triangles, o, d, f64::INFINITY, false, |j| {
                            s.visibility
                                .get(&s.triangles[j].object)
                                .is_none_or(|v| v[0] & sun.blocker == 0)
                        })
                        .is_some())
            {
                continue;
            }
            let mut le = sun.irradiance
                * domains::sun(s, k, d, path)
                * (PI * half.sin().powi(2)).recip()
                * ray.weight(TAU * (1. - half.cos()));
            if MEDIA {
                le = le
                    * medium::transmittance_active(
                        self.media(inside),
                        medium::Ray {
                            inside,
                            kind: ray_kind,
                        },
                        o,
                        d,
                        f64::INFINITY,
                    );
            }
            sum = sum
                + if limit > 0. {
                    cap_hit(throughput * le, limit)
                } else {
                    le
                };
        }
        sum
    }
    fn glass_normal(&self, h: Hit, ng: V, p: V, dp: f32) -> V {
        let mut ns = self.smooth(h, ng);
        let material = self.scene.triangles[h.index].material;
        if let Some(Special::Glass { bumps, .. }) = self.scene.special[material].map(|m| m.kind) {
            for layer in bumps.iter().flatten() {
                ns = texture::world_bumped(layer, p, ns, ng, dp);
            }
        }
        ns
    }

    /// Scatters `d` at a smooth dielectric hit: reflection with the exact
    /// unpolarized Fresnel probability (picked by `u`), else Snell refraction.
    /// The caller supplies the incident-to-transmitted index ratio eta.
    /// Returns the unit outgoing direction, whether it reflected and the chosen normal.
    fn glass(d: V, eta: f64, u: f64, ns: V, ng: V, film: V, base_ior: f64) -> (V, bool, V) {
        let scatter = |n: V| {
            let cosi = -d.dot(n);
            if cosi <= 0. {
                return None;
            }
            let sin2t = eta * eta * (1. - cosi * cosi);
            let (out, reflected) = if sin2t >= 1. {
                (d + n * (2. * cosi), true)
            } else {
                let cost = (1. - sin2t).sqrt();
                let rs = (eta * cosi - cost) / (eta * cosi + cost);
                let rp = (cosi - eta * cost) / (cosi + eta * cost);
                let probability = if film.0 > 0. {
                    br::coat::iridescence(cosi, film, None).dot(V::splat(1. / 3.))
                } else {
                    dispersive_fresnel(0.5 * (rs * rs + rp * rp), eta, base_ior)
                };
                if u < probability {
                    (d + n * (2. * cosi), true)
                } else {
                    (d * eta + n * (eta * cosi - cost), false)
                }
            };
            let out = out.unit();
            let side = out.dot(ng);
            (if reflected { side > 0. } else { side < 0. }).then_some((out, reflected, n))
        };
        if eta == 1. && film.0 <= 0. {
            return (d, false, ns);
        }
        (if ns == ng { None } else { scatter(ns) })
            .or_else(|| scatter(ng))
            .unwrap_or((d, false, ng))
    }
    fn shader_context(&self, h: Hit, d: V, dp: f64, path: PathState) -> ShaderContext<'_> {
        let tri = &self.scene.triangles[h.index];
        let geometric = tri.geometric(d);
        let ng = if geometric.dot(d) > 0. {
            -geometric
        } else {
            geometric
        };
        ShaderContext::new(
            tri,
            [h.u as f32, h.v as f32],
            d,
            self.smooth(h, ng),
            dp,
            path,
        )
    }

    fn smooth(&self, h: Hit, ng: V) -> V {
        let tri = &self.scene.triangles[h.index];
        if tri.has_radii() {
            return tri.curve_normal(-ng, h.u, h.v);
        }
        let Some(i) = tri.smooth else {
            return ng;
        };
        let [a, b, c] = self.scene.normals[i];
        let q = a * (1. - h.u - h.v) + b * h.u + c * h.v;
        if q.dot(q) <= 1e-12 {
            ng
        } else if q.dot(ng) < 0. {
            -q.unit()
        } else {
            q.unit()
        }
    }

    // Enamel uses only the shading object's triangles for Raycast and AO.
    fn screen(
        &self,
        c: &Screen,
        base: V,
        surface: Surface,
        st: &Sampler,
        si: u32,
        bounce: usize,
    ) -> V {
        let Surface { hit, p, ng, ns } = surface;
        let ts = &self.scene.triangles;
        let object = ts[hit.index].object;
        let local = |i: usize| ts[i].object == object;
        let mut value = 0.;
        if object >= 0
            && let Some(h) = self.bvh.trace(
                ts,
                p + ng * c.offset as f64,
                ng * c.sign as f64,
                c.length as f64,
                false,
                local,
            )
        {
            let hn = self.smooth(h, ts[h.index].geometric(ng * c.sign as f64));
            let [a, b, lo, hi] = c.range;
            let mut distance = lo + (h.t as f32 - a) / (b - a) * (hi - lo);
            if c.clamp {
                distance = distance.clamp(lo.min(hi), lo.max(hi));
            }
            value = distance as f64 * hn.dot(ng).abs();
            if value != 0. && c.samples > 0 && c.distance > 0. {
                let mut open = 0;
                for j in 0..c.samples {
                    let (r2, phi) = st.light(si, (1 << 32) + 64 * bounce as u64 + j as u64);
                    let d = hemisphere(ns, phi * TAU, r2);
                    if self
                        .bvh
                        .trace(ts, p, d, c.distance as f64, true, |i| {
                            i != hit.index && local(i)
                        })
                        .is_none()
                    {
                        open += 1;
                    }
                }
                value *= open as f64 / c.samples as f64;
            }
        }
        let [a, b] = c.stops;
        let x = value as f32;
        V::from(std::array::from_fn(|i| {
            let k = i + 1;
            let ramp = if x <= a[0] {
                a[k]
            } else if x >= b[0] {
                b[k]
            } else {
                a[k] + (x - a[0]) / (b[0] - a[0]) * (b[k] - a[k])
            };
            1. - ((1. - c.factor) + c.factor * (1. - ramp)) * (1. - base.array()[i] as f32)
        }))
    }

    /// Light tree probabilities of at most two point lights at `o` with normal `n`:
    /// mean RGB power * max(0, cos) / d^2, before occlusion, normalized without overflow.
    /// A single light is always selected. A light at `o` itself has no importance, so the
    /// other takes p = 1 if it has any; zero total importance selects none.
    fn point_pmf(&self, o: V, n: V) -> [f64; 2] {
        let lights = &self.scene.lights;
        if lights.len() == 1 {
            return [1., 0.];
        }
        let (mut g, mut r2) = ([0.; 2], [0.; 2]);
        for ((gi, ri), l) in g.iter_mut().zip(&mut r2).zip(lights) {
            let w = l.position - o;
            *ri = w.dot(w);
            if *ri > 0. {
                // Mean RGB power, summed in thirds so finite powers cannot overflow.
                let mean = l.power.0 / 3. + l.power.1 / 3. + l.power.2 / 3.;
                *gi = mean * (n.dot(w) / ri.sqrt()).max(0.);
            }
        }
        let live = |i: usize| g[i] > 0. && g[i].is_finite() && r2[i].is_finite();
        match (live(0), live(1)) {
            (true, false) => return [1., 0.],
            (false, true) => return [0., 1.],
            (false, false) => return [0.; 2],
            (true, true) => {}
        }
        // g_i / r2_i normalized: scale the powers and cross-multiply by distances relative to
        // the largest, so every factor stays in [0, 1].
        let (gm, rm) = (g[0].max(g[1]), r2[0].max(r2[1]));
        let x = [g[0] / gm * (r2[1] / rm), g[1] / gm * (r2[0] / rm)];
        let total = x[0] + x[1];
        if total > 0. {
            [x[0] / total, x[1] / total]
        } else {
            [0.; 2]
        }
    }

    /// GGX or cosine entry, exponential free flights and Henyey-Greenstein scattering.
    /// At every collision combine the three free-flight proposals using
    /// balance weights. Zero radii have a separate point mass at entry.
    fn random_walk(
        &self,
        entry: Surface,
        color: V,
        radii: V,
        (settings, mode): (V, br::WalkMethod),
        incident: V,
        mut sample: impl FnMut() -> (f64, f64),
    ) -> Option<(Surface, V)> {
        let g = settings.0.clamp(
            -0.99,
            if mode == br::WalkMethod::RandomWalk {
                0.99
            } else {
                0.9
            },
        );
        let skin = mode == br::WalkMethod::Skin;
        let legacy = mode != br::WalkMethod::RandomWalk && g >= 0.;
        let mut radii = radii;
        if skin {
            radii = radii * color.map(|c| skin_radius(c, settings.1.clamp(1.01, 3.8)));
        }
        if legacy {
            radii = radii * (1. - g);
        }
        let ts = &self.scene.triangles;
        let object = ts[entry.hit.index].object;
        let (u, az) = sample();
        let channel = (3. * u) as usize;
        let radius = radii.array()[channel];
        let balance = radii.smallest() > 0. && radii.largest() != radii.smallest();
        let mut weight = if radii.smallest() > 0. {
            V::splat(1.)
        } else {
            let mut mask = [0f32; 3];
            mask[channel] = 3.;
            mask.into()
        };
        if radius == 0. {
            return Some((entry, weight * color));
        }
        // d'Eon, A Hitchhiker's Guide to Multiple Scattering, Eq. 53.7.
        let alpha = color.map(|c| {
            if legacy {
                return legacy_albedo(c, g);
            }
            let x = 4.20863 * c - (9.59217 + 41.6808 * c + 17.7126 * c * c).sqrt() + 4.09712;
            ((1. - x * x) / (1. - g * x * x)).clamp(0., 1.)
        });
        let diffuse_entry = skin && az < 0.5;
        let az = if skin && az < 0.5 {
            2. * az
        } else if skin {
            2. * az - 1.
        } else {
            az
        };
        let mut dir = if settings.1 > 0. && !diffuse_entry {
            let n = entry.ns;
            let alpha = if skin {
                1.
            } else {
                settings.2.clamp(0., 1.).powi(2)
            };
            let stretch = |w: V| w * alpha + n * ((1. - alpha) * n.dot(w));
            let view = stretch(-incident).unit();
            let z = 1. - az * (1. + view.dot(n));
            let h = stretch(direction_about(n, z, (3. * u).fract()) + view).unit();
            let eta = settings.1.clamp(1.01, 3.8).recip();
            let vh = -incident.dot(h);
            let ray = incident * eta + h * (eta * vh - (1. - eta * eta * (1. - vh * vh)).sqrt());
            if ray.dot(entry.ng) >= 0. {
                return None;
            }
            ray.unit()
        } else {
            direction_about(-entry.ns, (3. * u).fract().sqrt(), az)
        };
        let mut p = entry.p;
        for step in 0..256 {
            let (u, roulette) = sample();
            let sum = weight.0 + weight.1 + weight.2;
            if sum <= 0. {
                return None;
            }
            let (radius, u) = if balance {
                // Split the unit variate into a channel choice and its
                // conditional residual, independent of the roulette draw.
                let x = u * sum;
                if x < weight.0 {
                    (radii.0, x / weight.0)
                } else if x < weight.0 + weight.1 {
                    (radii.1, (x - weight.0) / weight.1)
                } else {
                    (radii.2, (x - weight.0 - weight.1) / weight.2.max(1e-30))
                }
            } else {
                (radius, u)
            };
            let distance = -radius * (1. - u).clamp(1e-12, 1.).ln();
            let exit = self.bvh.trace(ts, p, dir, distance, false, |i| {
                ts[i].object == object && (step != 0 || i != entry.hit.index)
            });
            if balance {
                let t = exit.map_or(distance, |h| h.t);
                let pdf = radii.map(|r| {
                    let tr = (-t / r).exp();
                    if exit.is_some() { tr } else { tr / r }
                });
                weight = weight * pdf * (sum / weight.dot(pdf).max(1e-30));
            }
            if let Some(hit) = exit {
                let mut ng = ts[hit.index].geometric(dir);
                if ng.dot(dir) < 0. {
                    ng = -ng;
                }
                return Some((
                    Surface {
                        hit,
                        p: p + dir * hit.t,
                        ng,
                        ns: self.smooth(hit, ng),
                    },
                    weight,
                ));
            }
            p = p + dir * distance;
            weight = weight * alpha;
            if step >= 3 {
                let survival = weight.largest().min(0.99);
                if roulette >= survival {
                    return None;
                }
                weight = weight * survival.recip();
            }
            let (u, az) = sample();
            let z = if g.abs() < 1e-3 {
                2. * u - 1.
            } else {
                let q = (1. - g * g) / (1. - g + 2. * g * u);
                ((1. + g * g - q * q) / (2. * g)).clamp(-1., 1.)
            };
            dir = direction_about(dir, z, az);
        }
        None
    }

    /// MEDIA is whether the scene has media; without them the loop compiles to its media-free form.
    fn radiance<const MEDIA: bool>(
        &self,
        ray: crate::camera::PrimaryRay,
        depth: usize,
        st: &Sampler,
        si: u32,
    ) -> V {
        let s = self.scene;
        use br::Pass;
        let alpha = matches!(s.pass, Pass::Alpha | Pass::MatteAlpha | Pass::Coverage);
        let mut coverage = 1.;
        let mut split = false;
        let mut survival = 1.;
        let mut glass_depth = 0;
        let mut light = V::ZERO;
        let mut throughput = match (s.pass, s.camera_response) {
            (Pass::Combined, Some([base, du, dv])) => {
                // Wide reconstruction filters can sample beyond the film.
                (base + du * ray.window.0 + dv * ray.window.1).max(V::ZERO)
            }
            _ => V::splat(1.),
        };
        // Clip Start moves the origin only. Ray length and the footprint still count from the lens.
        let (mut o, mut d, mut spread) = (ray.origin, ray.direction, ray.dd);
        let mut dp = ray.dp + ray.clip * ray.dd;
        let mut state = transport::Transport::camera(s, o);
        state.path.window = ray.window;
        state.passed_distance = ray.clip;
        let mut path_wavelength = None;
        let strength = s.filter_glossy.unwrap_or_default() as f64;
        let max_crossings = s.transparent_bounces.unwrap_or(8);
        let mut sheets = 0;
        let events = (depth + max_crossings + 1) * (s.volume_sheets.len() + 1);
        for event in 0..events {
            let step = event - sheets;
            let crossings = state.path.transparent;
            let bounce = step - crossings;
            let inside = state.inside;
            let ray_kind = if state.path.depth == 0 {
                1
            } else {
                (if state.path.from_diffuse { 2 } else { 4 })
                    | if state.path.transmitted { 8 } else { 0 }
            };
            if bounce > depth
                || !s.cycles_box
                    && !s.roulette_after_emission
                    && !state.survive(s, &mut throughput, |n| {
                        st.light(si, 0x6100_0000 + n as u64).0
                    })
            {
                break;
            }
            let previous_light = state.analytic;
            let prior_distance = std::mem::take(&mut state.passed_distance);
            let can_scatter = state.can_scatter(s, depth);
            let limit = s.hit_clamp.map_or(0., |v| v[usize::from(bounce > 1)]);
            let sample_limit = s.hit_clamp.map_or(0., |v| v[usize::from(bounce > 0)]);
            let primary = bounce == glass_depth;
            if !primary
                && (alpha || (!split && matches!(s.pass, Pass::Reference | Pass::Background)))
            {
                break;
            }
            // Clip End limits the camera ray through transparent crossings, not past a portal.
            let reach = if bounce == 0 && state.portals == 0 && ray.far.is_finite() {
                (ray.far - prior_distance).max(0.)
            } else {
                1e300
            };
            let hit = if bounce == 0 {
                self.bvh.trace(&s.triangles, o, d, reach, false, |j| {
                    !(split && s.reference_hidden(s.triangles[j].object))
                        && !(MEDIA && s.media.iter().any(|m| box_exit(m, &s.triangles[j], o, d)))
                        && s.visibility
                            .get(&s.triangles[j].object)
                            .is_none_or(|v| v[2] & 1 == 0)
                })
            } else if self.typed_visibility || split && s.pass == Pass::Reference {
                // Cycles path_state_ray_visibility: a reflected ray tests diffuse or glossy
                // visibility, a transmitted ray transmission visibility only.
                let kind = if state.path.from_diffuse { 2 } else { 4 };
                let transmitted = state.path.transmitted;
                self.bvh.trace(&s.triangles, o, d, 1e300, false, |j| {
                    !(split && s.reference_hidden(s.triangles[j].object))
                        && s.visibility.get(&s.triangles[j].object).is_none_or(|v| {
                            if transmitted {
                                v[2] & 8 == 0
                            } else {
                                v[2] & kind == 0
                            }
                        })
                })
            } else {
                self.bvh.post(&s.triangles, o, d, 1e300, false, |_| true)
            };
            let guide = matches!(
                s.pass,
                br::Pass::Albedo | br::Pass::ShadingNormal | br::Pass::Normal
            );
            if guide && hit.is_none() {
                return V::ZERO;
            }
            let role = hit
                .and_then(|h| s.visibility.get(&s.triangles[h.index].object))
                .map_or(0, |v| v[2]);
            let holdout = primary && role & 32 != 0;
            let sheet = hit.and_then(|h| {
                let tri = &s.triangles[h.index];
                s.volume_sheets
                    .get(&tri.material)
                    .map(|&slot| (h, slot, tri.geometric(d)))
            });
            if let Some((h, _, _)) = sheet
                && (guide || s.pass == Pass::Depth)
            {
                state.passed_distance = prior_distance + h.t;
                o = o + d * (h.t + 1e-7);
                sheets += 1;
                continue;
            }
            if matches!(s.pass, Pass::Depth | Pass::Normal) {
                let Some(h) = hit else { return V::ZERO };
                if crossings > s.transparent_roulette.unwrap_or(0) + 1 {
                    let survival = throughput.map(f64::abs).largest().sqrt().min(1.);
                    let draw = if s.cycles_box {
                        st.cycles(si, 16 + 16 * crossings as u32)[0]
                    } else {
                        st.light(si, 0x6100_0000 + crossings as u64).0
                    };
                    if draw >= survival {
                        return V::ZERO;
                    }
                    throughput = throughput * survival.recip();
                }
                let tri = &s.triangles[h.index];
                let p = o + d * h.t;
                if let Some(shader) = &s.shaders[tri.material]
                    && (shader.binds_holdout() || shader.binds_transparent())
                {
                    let uv = texture::uv_at(tri.graph_uv.unwrap_or_default(), h);
                    let path = PathState {
                        length: prior_distance + h.t,
                        ..state.path
                    };
                    let pick = if s.cycles_box {
                        st.cycles(si, 19 + 16 * crossings as u32)[2]
                    } else {
                        st.light(si, 0x5d00_0000 + step as u64).0
                    };
                    let data = shader.evaluate_hit(
                        p,
                        self.shader_context(h, d, dp + h.t * spread, path),
                        uv.map(|x| x as f32),
                        |m, u, v| texture::sample_uv(&s.pixels, m, [u.into(), v.into()]),
                        br::ClosureSample {
                            pick: pick as f32,
                            scatter: true,
                            pass: true,
                        },
                    );
                    if data.holdout == V::splat(1.) {
                        return V::ZERO;
                    }
                    let threshold = s.pass_alpha_threshold.unwrap_or(0.5);
                    let transparency = data.transparent.dot(V::splat(1. / 3.));
                    let alpha = (V::splat(1.) - data.transparent)
                        .map(|v| v.clamp(0., 1.))
                        .dot(V::splat(1. / 3.));
                    if alpha < f64::from(threshold) {
                        if crossings >= max_crossings {
                            return V::ZERO;
                        }
                        // kernel/film/data_passes.h: a surface below the threshold writes nothing, and a
                        // sample passes it only when its closure pick is the transparent one. Otherwise the
                        // path scatters there: no normal, and the first sample's depth stays at it.
                        // Alpha Threshold uses the absolute transparent weight. The
                        // subsequent closure draw is relative to all sampling weights.
                        let probability = if data.data_weight > 0. {
                            transparency / f64::from(data.data_weight)
                        } else {
                            transparency
                        };
                        let pass = if data.data_weight > 0. {
                            pick >= 1. - probability
                        } else {
                            data.scattering
                                .map_or(pick < transparency, |lobe| lobe.pass)
                        };
                        if !pass {
                            if s.pass == Pass::Depth {
                                let delta = p - s.eye;
                                return V::splat(if s.panorama.is_some() {
                                    delta.length()
                                } else {
                                    delta.dot((s.target - s.eye).unit())
                                });
                            }
                            return V::ZERO;
                        }
                        throughput = throughput * data.transparent * probability.recip();
                        o = p + d * 1e-7;
                        state.path.transparent += 1;
                        state.passed_distance = prior_distance + h.t;
                        continue;
                    }
                }
                if holdout {
                    return V::ZERO;
                }
                if s.pass == Pass::Depth {
                    let delta = p - s.eye;
                    return V::splat(if s.panorama.is_some() {
                        delta.length()
                    } else {
                        delta.dot((s.target - s.eye).unit())
                    });
                }
            }
            if bounce == 0 && !alpha && !guide {
                for (li, lamp) in s.lights.iter().enumerate() {
                    if lamp.camera_area {
                        let Some((t, area)) =
                            domains::area_hit(lamp, o, d, hit.map_or(f64::INFINITY, |h| h.t))
                        else {
                            continue;
                        };
                        let mut le = throughput
                            * lamp.area_power(t * t)
                            * domains::lamp(s, li, o, d * t, state.path)
                            * (PI * area).recip();
                        if MEDIA {
                            le = le
                                * medium::transmittance_active(
                                    self.media(inside),
                                    medium::Ray {
                                        inside,
                                        kind: ray_kind,
                                    },
                                    o,
                                    d,
                                    t,
                                );
                        }
                        light = light + if limit > 0. { cap_hit(le, limit) } else { le };
                        continue;
                    }
                    if lamp.camera_power.largest() <= 0. {
                        continue;
                    }
                    let c = lamp.position - o;
                    let along = c.dot(d);
                    let off = c - d * along;
                    let r2 = lamp.radius * lamp.radius;
                    let disc = r2 - off.dot(off);
                    if disc < 0. {
                        continue;
                    }
                    let t = along - disc.sqrt();
                    if t <= 0. || hit.is_some_and(|h| h.t <= t) {
                        continue;
                    }
                    let cone = if lamp.shape == Shape::Spot {
                        lamp.spot_at(o, -d)
                    } else {
                        1.
                    };
                    let mut le = throughput
                        * lamp.camera_power
                        * domains::lamp(s, li, o, d * t, state.path)
                        * (cone / (PI * r2));
                    if MEDIA {
                        le = le
                            * medium::transmittance_active(
                                self.media(inside),
                                medium::Ray {
                                    inside,
                                    kind: ray_kind,
                                },
                                o,
                                d,
                                t,
                            );
                    }
                    light = light + if limit > 0. { cap_hit(le, limit) } else { le };
                }
            }
            // A linked mesh lamp behind an excluded blocker is visible to the
            // light connection. The original hit still owns surface transport.
            if bounce > 0
                && let Some(front) = hit
                && let Some(mask) = s.visibility.get(&s.triangles[front.index].object)
            {
                let mut groups = mask[0];
                while groups != 0 {
                    let bit = 1 << groups.trailing_zeros();
                    groups &= !bit;
                    let Some(h) = self
                        .bvh
                        .trace(&s.triangles, o, d, f64::INFINITY, false, |j| {
                            s.visibility
                                .get(&s.triangles[j].object)
                                .is_none_or(|v| v[0] & bit == 0)
                        })
                    else {
                        continue;
                    };
                    let tri = &s.triangles[h.index];
                    if s.visibility.get(&tri.object).is_some_and(|v| v[1] == bit)
                        && let Some(e) = &s.emission[tri.material]
                    {
                        let path = PathState {
                            length: prior_distance + h.t,
                            ..state.path
                        };
                        let le = self.emitted(e, o + d * h.t, h, d, dp + h.t * spread, path);
                        let pdf = emitters::solid_angle_pdf(
                            tri,
                            self.emitters.density_of(h.index),
                            o - d * prior_distance,
                            d,
                            path.length,
                        );
                        let w = state.mesh_pdf.map_or(1., |p| mis(p, pdf));
                        light = light + cap_hit(throughput * le * w, limit);
                    }
                }
            }
            if let Some(ray) = state.analytic.take() {
                let seg = Segment {
                    kind: ray_kind,
                    o,
                    d,
                    tend: hit.map_or(f64::INFINITY, |h| h.t),
                    inside,
                };
                let mut sum = self.lights_seen::<MEDIA>(seg, ray, state.path, throughput, limit);
                if !ray.local_mis {
                    sum = sum + self.suns_seen::<MEDIA>(seg, ray, state.path, throughput, limit);
                }
                light = light + if limit > 0. { sum } else { throughput * sum };
            }
            if MEDIA && !split && s.pass == Pass::Reference {
                // The prefix belongs to both paths. Only the continuation drops
                // ordinary volume objects, and prefix radiance belongs to matte.
                let media = if inside == 0 {
                    &s.media[..s.outside_media]
                } else {
                    &s.media
                };
                let tend = hit.map_or(f64::INFINITY, |h| h.t);
                throughput = throughput
                    * medium::transmittance_active(
                        media,
                        medium::Ray {
                            inside,
                            kind: ray_kind,
                        },
                        o,
                        d,
                        tend,
                    );
            } else if MEDIA {
                // The segment to the hit, or to infinity on escape: in-scattering
                // along it while surface NEE would still be allowed, then extinction.
                let tend = hit.map_or(f64::INFINITY, |h| h.t);
                if can_scatter && !alpha {
                    let seg = Segment {
                        o,
                        d,
                        tend,
                        inside,
                        kind: ray_kind,
                    };
                    light = light
                        + throughput
                            * self.in_scatter(state.path, throughput, seg, st, si, bounce..depth);
                }
                // Emission remains visible on the last segment, including inside glass.
                light = light
                    + cap_hit(
                        throughput
                            * medium::emission_active(
                                self.media(inside),
                                medium::Ray {
                                    inside,
                                    kind: ray_kind,
                                },
                                o,
                                d,
                                tend,
                            ),
                        limit,
                    );
                throughput = throughput
                    * medium::transmittance_active(
                        self.media(inside),
                        medium::Ray {
                            inside,
                            kind: ray_kind,
                        },
                        o,
                        d,
                        tend,
                    );
            }
            if let Some((h, slot, ng)) = sheet {
                state.inside = transport::cross(inside, slot, d.dot(ng) < 0.);
                state.passed_distance = prior_distance + h.t;
                state.analytic = previous_light;
                dp += h.t * spread;
                o = o + d * (h.t + 1e-7);
                sheets += 1;
                continue;
            }
            // Cycles records transparency before compensating for this hit's
            // roulette trial. Integrate the trial analytically. Earlier trials
            // cancel against their throughput compensation on surviving paths.
            let mut probability = 1.;
            if s.pass == Pass::MatteAlpha
                && crossings > s.transparent_roulette.unwrap_or(0) + 1
                && survival > 0.
            {
                probability = (throughput.map(f64::abs).largest() / survival)
                    .sqrt()
                    .min(1.);
                survival *= probability;
                if hit.is_some_and(|h| s.emission[s.triangles[h.index].material].is_some()) {
                    probability = 1.;
                }
            }
            if primary && !split && role & 48 == 16 {
                split = true;
                match s.pass {
                    Pass::Matte => return light,
                    Pass::MatteAlpha => {
                        return V::splat(
                            coverage - probability * throughput.dot(V::splat(1. / 3.)),
                        );
                    }
                    Pass::Background => {
                        return throughput * domains::world(s, d, state.path) * state.world;
                    }
                    Pass::Reference => light = V::ZERO,
                    _ => {}
                }
            }
            let Some(h) = hit else {
                if alpha {
                    if primary && (s.transparent_film || s.pass == Pass::Alpha) {
                        coverage -= throughput.dot(V::splat(1. / 3.));
                    }
                    break;
                }
                if primary && s.pass == Pass::Background {
                    return throughput * domains::world(s, d, state.path) * state.world;
                }
                if !split && matches!(s.pass, Pass::Reference | Pass::Background) {
                    return V::ZERO;
                }
                if primary && s.transparent_film {
                    return light;
                }
                let mut sky = domains::world(s, d, state.path) * state.world;
                if bounce == 0 {
                    for (k, sun) in s.suns.iter().enumerate() {
                        let half = 0.5 * sun.angle;
                        if sun.camera && half > 0. && d.dot(sun.direction) >= half.cos() {
                            let disk = sun.irradiance
                                * domains::sun(s, k, d, state.path)
                                * (PI * half.sin().powi(2)).recip();
                            if limit > 0. {
                                light = light + cap_hit(throughput * disk, limit);
                            } else {
                                sky = sky + disk;
                            }
                        }
                    }
                }
                return light + cap_hit(throughput * sky, limit);
            };
            let tri = &s.triangles[h.index];
            let geometric = tri.geometric(d);
            let excluded = *s.exclusions.get(&tri.object).unwrap_or(&0);
            let path = PathState {
                length: prior_distance + h.t,
                ..state.path
            };
            // Camera rays and BSDF rays find every emitter. Emitters in the light
            // table are also light-sampled, so BSDF hits on them take the power
            // heuristic weight; the rest keep full weight.
            if holdout
                && !s.shaders[tri.material]
                    .as_ref()
                    .is_some_and(|p| p.binds_transparent())
            {
                coverage -= throughput.dot(V::splat(1. / 3.));
                break;
            }
            let before_emission = light;
            if !holdout && let Some(e) = &s.emission[tri.material] {
                let mut le = self.emitted(e, o + d * h.t, h, d, dp + h.t * spread, path);
                let density = self.emitters.density_of(h.index);
                if let Some(pdf) = state.mesh_pdf
                    && density > 0.
                {
                    let light_pdf = emitters::solid_angle_pdf(
                        tri,
                        density,
                        o - d * prior_distance,
                        d,
                        prior_distance + h.t,
                    );
                    le = le * mis(pdf, light_pdf);
                }
                light = light + cap_hit(throughput * le, limit);
            }
            if s.pass == Pass::Direct
                && bounce > 0
                && !s.shaders[tri.material]
                    .as_ref()
                    .is_some_and(|p| p.binds_transparent())
            {
                break;
            }
            // Cycles keeps incoming emission and applies roulette to the next scatter.
            if (s.cycles_box || s.roulette_after_emission)
                && !state.survive(s, &mut throughput, |n| {
                    if s.cycles_box {
                        st.cycles(si, 16 + 16 * step as u32)[0]
                    } else {
                        st.light(si, 0x6100_0000 + n as u64).0
                    }
                })
            {
                break;
            }
            let mut glass_diffuse = None;
            let mut graph_normal = None;
            let mut graph_lobe = None;
            let alpha_floor = if state.min_pdf < strength {
                0.5 * (1. - state.min_pdf / strength).sqrt()
            } else {
                0.
            };
            let mut base_ior = 0.;
            let mut special = s.special[tri.material].map(|sp| sp.kind);
            let mut surface = s.principled[tri.material];
            let mut color = s.materials[tri.material];
            if let Some(shader) = &s.shaders[tri.material]
                && shader.has_surface()
            {
                let p = o + d * h.t;
                let uv = texture::uv_at(tri.graph_uv.unwrap_or_default(), h);
                let result = shader.evaluate_hit(
                    p,
                    self.shader_context(h, d, dp + h.t * spread, path),
                    uv.map(|v| v as f32),
                    |m, u, v| texture::sample_uv(&s.pixels, m, [u.into(), v.into()]),
                    br::ClosureSample {
                        pick: st.light(si, 0x5200_0000 + step as u64).0 as f32,
                        scatter: can_scatter,
                        pass: crossings < max_crossings,
                    },
                );
                if s.pass == Pass::Normal {
                    return result.average_normal;
                }
                graph_normal = result.normal;
                let mut lobe = result.scattering.unwrap();
                if holdout {
                    coverage -=
                        (throughput * (V::splat(1.) - result.transparent)).dot(V::splat(1. / 3.));
                    if crossings >= max_crossings || result.transparent.largest() <= 0. {
                        break;
                    }
                    lobe.pass = true;
                    lobe.weight = 1.;
                    lobe.attenuation = V::splat(1.);
                    lobe.color = result.transparent;
                } else if primary {
                    coverage -= (throughput * result.holdout).dot(V::splat(1. / 3.));
                    if result.holdout == V::splat(1.) {
                        light = before_emission;
                        break;
                    }
                }
                if lobe.weight == 0. {
                    break;
                }
                throughput = throughput * f64::from(lobe.weight) * lobe.attenuation;
                graph_lobe = Some(lobe);
                color = lobe.color;
                if let Some((position, direction)) = lobe.portal.filter(|_| !lobe.pass) {
                    throughput = throughput * color;
                    state.path.transparent += 1;
                    state.portals += 1;
                    state.path.portals = state.portals;
                    state.mesh_pdf = None;
                    dp += h.t * spread;
                    o = position;
                    if direction.dot(direction) > 1e-30 {
                        d = direction.unit();
                    }
                    continue;
                }
                if lobe.pass {
                    if let Some(&slot) = s.boundaries.get(&tri.material) {
                        state.inside = transport::cross(inside, slot, geometric.dot(d) < 0.);
                    }
                    let ng = if geometric.dot(d) < 0. {
                        geometric
                    } else {
                        -geometric
                    };
                    throughput = throughput * color;
                    o = p - ng * (1e-7 * p.map(f64::abs).largest().max(1.));
                    state.analytic = previous_light;
                    state.passed_distance = prior_distance + h.t;
                    state.path.transparent += 1;
                    continue;
                }
                if s.pass == Pass::Direct && bounce > 0 {
                    break;
                }
                let rough_refraction = lobe
                    .refraction
                    .filter(|&eta| (eta - 1.).abs() >= 1e-4 && lobe.roughness.powi(4) > 2e-10);
                if let Some(mut ior) = lobe.ior.or(rough_refraction.map(|eta| eta as f32)) {
                    if lobe.inv_abbe > 0. && ior != 1. {
                        if lobe.transmission {
                            base_ior = f64::from(ior);
                        }
                        // Both faces of a slab share the same wavelength and one RGB weight.
                        let wavelength = *path_wavelength.get_or_insert_with(|| {
                            let u = if s.cycles_box {
                                st.cycles(si, 28)[0]
                            } else {
                                st.light(si, 0x5a00_0000).0
                            };
                            let (wave, weight) = if lobe.transmission {
                                br::spectrum::sample(u)
                            } else {
                                // Standalone glass retains the original three-band CLI model.
                                let i = (u * 3.) as usize;
                                let mut mask = [0f32; 3];
                                mask[i] = 3.;
                                ([0.610, 0.545, 0.450][i], V::from(mask))
                            };
                            throughput = throughput * weight;
                            wave
                        });
                        let shift = (wavelength.powi(-2) - 0.5876f64.powi(-2))
                            / (0.4861f64.powi(-2) - 0.6563f64.powi(-2));
                        ior = (ior + (ior - 1.) * (shift * lobe.inv_abbe) as f32).max(1e-5);
                    }
                    let a = lobe.roughness.powi(2);
                    special = Some(Special::Glass {
                        ior,
                        alpha: if a * a <= 2e-10 { 0. } else { a },
                        energy: None,
                        transmission: lobe.transmission.then_some(1.),
                        shadow: None,
                        medium: lobe.medium,
                        bumps: [None; 2],
                    });
                }
                surface = lobe.metallic.map(|metallic| br::Principled {
                    metallic,
                    roughness: lobe.roughness,
                    multiscatter: lobe.multiscatter,
                    coat: None,
                });
            }
            if guide && special.is_some() {
                return if s.pass == br::Pass::Albedo {
                    color
                } else {
                    let ng = if geometric.dot(d) < 0. {
                        geometric
                    } else {
                        -geometric
                    };
                    graph_normal.unwrap_or_else(|| {
                        self.glass_normal(h, ng, o + d * h.t, (dp + h.t * spread) as f32)
                    })
                };
            }
            match special {
                None => {}
                Some(Special::ImageEmission {
                    scale,
                    bias,
                    floor,
                    gains,
                }) => {
                    let rgb = tri
                        .mapping
                        .map_or(V::ZERO, |i| texture::sample(&s.pixels, &s.mappings[i], h));
                    let mut strength =
                        (floor as f64).max(bias as f64 + scale as f64 * state.path.diffuse as f64);
                    for [threshold, low, high] in gains {
                        strength *= if state.portals as f32 > threshold {
                            high
                        } else {
                            low
                        } as f64;
                    }
                    if matches!(s.pass, Pass::Alpha | Pass::MatteAlpha | Pass::Coverage)
                        || !split && matches!(s.pass, Pass::Reference | Pass::Background)
                    {
                        break;
                    }
                    return light + cap_hit(throughput * (rgb * rgb) * strength, limit);
                }
                Some(Special::Glass {
                    ior,
                    alpha,
                    energy,
                    transmission,
                    medium,
                    ..
                }) => {
                    if !can_scatter {
                        break;
                    }
                    let p = o + d * h.t;
                    let (legacy, v) = st.get(si, bounce + 1);
                    let draw = s.cycles_box.then(|| st.cycles(si, 19 + 16 * step as u32));
                    let u = draw.map_or(legacy, |r| r[2]);
                    // Cycles inverts the glass IOR on exit, but the opaque
                    // Principled dielectric uses the forward IOR on both sides.
                    // Only the glass fraction undergoes internal reflection.
                    let opaque = transmission.is_some_and(|w| v >= w as f64);
                    let ior = if medium && !opaque {
                        ior / state.exterior_ior(s, *s.boundaries.get(&tri.material).unwrap_or(&1))
                    } else {
                        ior
                    };
                    let eta = if opaque || geometric.dot(d) < 0. {
                        (ior as f64).recip()
                    } else {
                        ior as f64
                    };
                    let ng = if geometric.dot(d) < 0. {
                        geometric
                    } else {
                        -geometric
                    };
                    let ns = graph_normal
                        .unwrap_or_else(|| self.glass_normal(h, ng, p, (dp + h.t * spread) as f32));
                    let mut film = graph_lobe.map_or(V::ZERO, |l| l.film);
                    let sheet = graph_lobe.and_then(|l| l.sheet_tint);
                    film.2 = if sheet.is_some() {
                        ior as f64
                    } else {
                        eta.recip()
                    };
                    if sheet.is_none() && geometric.dot(d) >= 0. {
                        film.1 *= film.2;
                    }
                    // A rough closure samples its own microfacet below. Do not
                    // choose its normal based on a hypothetical smooth event.
                    let mut sheet_reflection = None;
                    let mut tint = color;
                    let mut alpha = alpha;
                    let (out, reflected, n) = if let Some(spec) = sheet {
                        let mut n = if ns.dot(d) < 0. { ns } else { ng };
                        if (d - n * (2. * d.dot(n))).dot(ng) <= 0. {
                            n = ng;
                        }
                        let (reflect, weight, width) = sample_sheet(
                            -n.dot(d),
                            color,
                            spec,
                            film,
                            alpha as f64,
                            u,
                            path.depth > 0,
                        );
                        alpha = width as f32;
                        tint = weight;
                        film = V::ZERO;
                        sheet_reflection = Some(reflect);
                        (
                            if reflect { d - n * (2. * d.dot(n)) } else { d },
                            reflect,
                            n,
                        )
                    } else if alpha > 0. {
                        (d, false, if ns.dot(d) < 0. { ns } else { ng })
                    } else {
                        Self::glass(d, eta, u, ns, ng, film, base_ior)
                    };
                    let [reflect, refract] = if state.path.from_diffuse {
                        s.glass_caustics.unwrap_or([true; 2])
                    } else {
                        [true; 2]
                    };
                    let dynamic = graph_lobe
                        .filter(|g| g.multiscatter && alpha > 0.)
                        .map(|g| br::GlassEnergy::new(g.roughness, ior));
                    let tint = energy
                        .map(|i| &s.glass_energy[i])
                        .or(dynamic.as_ref())
                        .map_or(tint, |table| {
                            table.compensate(tint, n.dot(-d), geometric.dot(d) < 0., refract)
                        });
                    let filter = GlassFilter {
                        base_ior,
                        refraction_only: graph_lobe.is_some_and(|g| g.refraction.is_some()),
                        beckmann: graph_lobe.is_some_and(|g| {
                            g.beckmann || (g.refraction.is_some() && !g.ggx_refraction)
                        }),
                        sheet_reflection,
                        film,
                        tangent: graph_lobe.map_or(V::ZERO, |g| g.tangent),
                        aspect: graph_lobe.map_or(0., |g| g.aspect),
                        reflect,
                        refract,
                        n,
                        view: -d,
                        alpha: if ior == 1. && sheet.is_none() {
                            0.
                        } else {
                            alpha_floor.max(alpha as f64)
                        },
                        transmission: transmission.unwrap_or(1.) as f64,
                        ior: ior as f64,
                        eta: if geometric.dot(d) < 0. {
                            ior as f64
                        } else {
                            (ior as f64).recip()
                        },
                        tint: if transmission.is_some() {
                            tint.map(f64::sqrt)
                        } else {
                            tint
                        },
                        principled: transmission.is_some(),
                    };
                    let transmitted_media = if medium {
                        transport::cross(
                            inside,
                            *s.boundaries.get(&tri.material).unwrap_or(&1),
                            geometric.dot(d) < 0.,
                        )
                    } else {
                        inside
                    };
                    if filter.alpha > 0. {
                        // Filter Glossy makes even fully transmitting glass non-singular.
                        // Weight each direct sample against the outgoing BSDF strategy.
                        let direct = |l: V,
                                      dist: f64,
                                      power: V,
                                      allow_diffuse: bool,
                                      glossy: bool,
                                      transmission: bool,
                                      blocker: u32,
                                      inv_pdf: f64| {
                            let back = ng.dot(l) < 0.;
                            let origin = p + ng
                                * (if back { -1e-7 } else { 1e-7 }
                                    * p.map(f64::abs).largest().max(1.));
                            let Some(pass) = self.shadow(
                                ShadowRay {
                                    path,
                                    o: origin,
                                    d: l,
                                    tmax: dist * (1. - 1e-7),
                                    inside: if back { transmitted_media } else { inside },
                                    crossings,
                                },
                                true,
                                |j| self.blocks(j, blocker),
                            ) else {
                                return V::ZERO;
                            };
                            let (f, pdf) =
                                filter.eval_visible(l, allow_diffuse, glossy, transmission);
                            let weight = mis(1., pdf * inv_pdf);
                            let mut value = f * power * pass * weight;
                            if MEDIA {
                                value =
                                    value * medium::transmittance(self.media(0), origin, l, dist);
                            }
                            cap_hit(throughput * value, sample_limit)
                        };
                        for (k, lamp) in s.lights.iter().enumerate() {
                            // kernel/light/light.h light_select_reached_max_bounces gates light sampling only.
                            if bounce > lamp.max_bounces {
                                continue;
                            }
                            if excluded & lamp.link != 0 {
                                continue;
                            }
                            if filter.transmission == 1. && !lamp.glossy && !lamp.transmission {
                                continue;
                            }
                            let (a, b) = if s.cycles_box {
                                let [a, b, _] = st.cycles(si, 17 + 16 * step as u32);
                                (a, b)
                            } else {
                                st.light(si, 129 + bounce as u64 + 128 * k as u64)
                            };
                            let LampTarget {
                                w,
                                projection,
                                solid,
                            } = lamp_target(lamp, p, a, b, true, s.cycles_box);
                            let mut power =
                                lamp.area_power(w.dot(w)) * domains::lamp(s, k, p, w, path);
                            let mut inv_pdf = 0.;
                            match lamp.shape {
                                Shape::Rectangle | Shape::Ellipse => {
                                    let cos = lamp.back.dot(w.unit());
                                    if cos <= 0. {
                                        continue;
                                    }
                                    let area = lamp.u.cross(lamp.v).length()
                                        * if lamp.shape == Shape::Ellipse {
                                            PI * 0.25
                                        } else {
                                            1.
                                        };
                                    let ratio = solid.unwrap_or(projection * cos / w.dot(w));
                                    power = power * (ratio * w.dot(w) * FRAC_1_PI);
                                    inv_pdf = if lamp.spread == [0., 1.] {
                                        0.
                                    } else {
                                        area * ratio
                                    };
                                }
                                Shape::Spot => {
                                    power = power * (projection * lamp.spot(-w));
                                    inv_pdf =
                                        PI * lamp.radius * lamp.radius * projection / w.dot(w);
                                }
                                Shape::Point if lamp.radius > 0. => {
                                    power = power * projection;
                                    inv_pdf =
                                        PI * lamp.radius * lamp.radius * projection / w.dot(w);
                                }
                                Shape::Point => {}
                            }
                            if w.dot(w) > 0. {
                                light = light
                                    + direct(
                                        w.unit(),
                                        if lamp.shadow { w.length() } else { 0. },
                                        power * w.dot(w).recip(),
                                        lamp.diffuse,
                                        lamp.glossy,
                                        lamp.transmission,
                                        lamp.blocker,
                                        inv_pdf,
                                    );
                            }
                        }
                        for (k, sun) in s.suns.iter().enumerate() {
                            if excluded & sun.link != 0 {
                                continue;
                            }
                            if filter.transmission == 1. && !sun.glossy && !sun.transmission {
                                continue;
                            }
                            let (a, b) =
                                st.light(si, 0x7000_0000 + ((k as u64) << 16) + bounce as u64);
                            let cos = (0.5 * sun.angle).cos();
                            let toward = sun_direction(sun.direction, sun.angle, a, b);
                            light = light
                                + direct(
                                    toward,
                                    if sun.shadow { f64::INFINITY } else { 0. },
                                    sun.irradiance
                                        * domains::sun(s, k, toward, path)
                                        * (2. / (1. + cos)),
                                    sun.diffuse,
                                    sun.glossy,
                                    sun.transmission,
                                    sun.blocker,
                                    TAU * (1. - cos),
                                );
                        }
                        let (a, b) = draw.map_or_else(
                            || st.light(si, 0x4900_0000 + bounce as u64),
                            |r| (r[0], r[1]),
                        );
                        let Some((l, diffuse, singular_pdf)) =
                            filter.sample(v, a, b, u, s.cycles_box)
                        else {
                            break;
                        };
                        let reflected = n.dot(l) > 0.;
                        if (!diffuse && reflected && !reflect)
                            || (!reflected && !refract)
                            || (ng.dot(l) > 0.) != reflected
                        {
                            break;
                        }
                        let (value, pdf) = if singular_pdf > 0. {
                            (tint * singular_pdf, singular_pdf)
                        } else {
                            filter.eval(l)
                        };
                        if pdf <= 0. || !pdf.is_finite() {
                            break;
                        }
                        throughput = throughput * value * pdf.recip();
                        if throughput.map(f64::abs).largest() <= 0. {
                            break;
                        }
                        state.min_pdf = state.min_pdf.min(pdf);
                        if medium && !reflected {
                            state.inside = transmitted_media;
                        }
                        dp += h.t * spread;
                        // Cycles widens the compact differential by the geometric
                        // mean of the two microfacet widths, scaled by Filter Glossy.
                        let width = if diffuse {
                            1.
                        } else if filter.aspect > 0. && filter.aspect != 1. {
                            let axis = |a: f64| a.clamp(alpha_floor, 1.);
                            (axis(alpha as f64 / filter.aspect)
                                * axis(alpha as f64 * filter.aspect))
                            .sqrt()
                        } else {
                            filter.alpha
                        };
                        spread = spread.max(strength.min(1.) * width);
                        o = p + ng
                            * (if reflected { 1e-7 } else { -1e-7 }
                                * p.map(f64::abs).largest().max(1.));
                        d = l;
                        state.analytic = Some(LightRay {
                            excluded,
                            local_mis: false,
                            reflected,
                            diffuse,
                            pdf,
                        });
                        // Mesh emitters use BSDF sampling alone on this branch.
                        state.mesh_pdf = None;
                        if primary
                            && !reflected
                            && !diffuse
                            && s.transparent_glass.is_some_and(|r| alpha <= r * r)
                        {
                            glass_depth += 1;
                        }
                        state.scatter(s, diffuse, reflected);
                        continue;
                    }
                    if opaque && (!reflected || !reflect) {
                        glass_diffuse = Some(filter);
                    } else {
                        if (reflected && !reflect) || (!reflected && !refract) {
                            break;
                        }
                        dp += h.t * spread;
                        if medium && !reflected {
                            state.inside = transmitted_media;
                        }
                        throughput = throughput
                            * match (transmission, reflected) {
                                (None, _) => tint,
                                (Some(_), true) => V::splat(1.),
                                (Some(_), false) => tint.map(f64::sqrt),
                            };
                        if film.0 > 0. {
                            let f = br::coat::iridescence(-n.dot(d), film, None);
                            let factor = if reflected { f } else { V::splat(1.) - f };
                            throughput = throughput
                                * factor
                                * factor.dot(V::splat(1. / 3.)).max(1e-12).recip();
                        }
                        // Leave from the side the new direction points to, so the
                        // boundary is not hit again.
                        let side = if geometric.dot(out) > 0. {
                            geometric
                        } else {
                            -geometric
                        };
                        o = p + side * (1e-7 * p.map(f64::abs).largest().max(1.));
                        d = out;
                        state.mesh_pdf = None;
                        if primary
                            && !reflected
                            && s.transparent_glass.is_some_and(|r| alpha <= r * r)
                        {
                            glass_depth += 1;
                        }
                        state.scatter(s, false, reflected);
                        state.path.singular = true;
                        state.analytic = Some(LightRay::delta(reflected, excluded));
                        if throughput.map(f64::abs).largest() <= 0. {
                            break;
                        }
                        continue;
                    }
                }
                Some(Special::Portal {
                    mut offset,
                    mut mirror,
                    mix,
                }) => {
                    // Translate (and mirror per axis) without scattering. As in Cycles
                    // (kernel/integrator/path_state.h), a crossing counts as a transparent bounce
                    // and leaves the bounce budget alone. The next hit is not light sampled.
                    if crossings >= max_crossings {
                        break;
                    }
                    state.path.transparent += 1;
                    dp += h.t * spread;
                    let hit = o + d * h.t;
                    let mut tint = s.materials[tri.material];
                    if let Some(m) = mix {
                        if m.alternate(hit, state.portals) {
                            (offset, mirror, tint) = (m.offset, m.mirror, m.tint);
                        } else if state.portals > 0 {
                            tint = m.repeat;
                        }
                    }
                    state.portals += 1;
                    state.path.portals = state.portals;
                    o = hit * mirror + offset;
                    d = d * mirror;
                    throughput = throughput * tint;
                    state.mesh_pdf = None;
                    if throughput.map(f64::abs).largest() <= 0. {
                        break;
                    }
                    continue;
                }
            }
            if !guide
                && !can_scatter
                && !s.shaders[tri.material]
                    .as_ref()
                    .is_some_and(|s| s.binds_transparent())
            {
                break;
            }
            dp += h.t * spread;
            let p = o + d * h.t;
            let ng = if geometric.dot(d) < 0. {
                geometric
            } else {
                -geometric
            };
            let ns = self.smooth(h, ng);
            let mut albedo = tri
                .mapping
                .map_or(color, |i| texture::sample(&s.pixels, &s.mappings[i], h));
            if let Some(i) = tri.noise_ramp {
                albedo = texture::noise_ramp(&s.noise_ramps[i], h);
            }
            if let Some(i) = tri.screen {
                albedo = self.screen(
                    &s.screens[i],
                    albedo,
                    Surface { hit: h, p, ng, ns },
                    st,
                    si,
                    bounce,
                );
            }
            let mut n = glass_diffuse.as_ref().map_or(ns, |g| g.n);
            if let Some(i) = tri.normal_map {
                let map = &s.normal_maps[i];
                n = texture::mapped(map, texture::sample(&s.pixels, &map.mapping, h), h, n, ng);
            }
            if let Some(i) = tri.bump {
                n = texture::bumped(&s.bumps[i], h, n, ng, dp as f32);
            }
            // Red is roughness and green is metallic. glTF packs roughness in green
            // and metallic in blue, so its textures need repacking.
            let mut mr = surface.map_or([0.; 2], |c| [c.metallic, c.roughness]);
            if let Some(shader) = &s.shaders[tri.material]
                && !shader.has_surface()
            {
                let uv = texture::uv_at(tri.graph_uv.unwrap_or_default(), h);
                let outputs = shader.evaluate(
                    p,
                    self.shader_context(h, d, dp, path),
                    uv.map(|v| v as f32),
                    |m, u, v| texture::sample_uv(&s.pixels, m, [u.into(), v.into()]),
                );
                if holdout {
                    coverage -=
                        (throughput * (V::splat(1.) - outputs.transparent)).dot(V::splat(1. / 3.));
                    if crossings >= max_crossings || outputs.transparent.largest() <= 0. {
                        break;
                    }
                    throughput = throughput * outputs.transparent;
                    o = p - ng * (1e-7 * p.map(f64::abs).largest().max(1.));
                    state.passed_distance = prior_distance + h.t;
                    state.path.transparent += 1;
                    continue;
                }
                if s.pass == Pass::Normal {
                    return outputs.normal.unwrap_or(n);
                }
                graph_normal = outputs.normal;
                albedo = outputs.base.unwrap_or(albedo);
                if crossings < max_crossings && outputs.transparent.largest() > 0. {
                    // Choose one continuation after evaluating emission. Both the
                    // diffuse direct estimate and its BSDF ray use the same weight.
                    let t = outputs.transparent.largest();
                    let r = if can_scatter {
                        albedo.largest().max(0.)
                    } else {
                        0.
                    };
                    let chance = t / (t + r);
                    if r == 0. || st.light(si, 0x5200_0000 + step as u64).0 < chance {
                        throughput = throughput * outputs.transparent * chance.recip();
                        o = p - ng * (1e-7 * p.map(f64::abs).largest().max(1.));
                        state.analytic = previous_light;
                        state.passed_distance = prior_distance + h.t;
                        state.path.transparent += 1;
                        continue;
                    }
                    throughput = throughput * ((t + r) / r);
                }
                mr[0] = outputs.metallic.unwrap_or(mr[0]);
                mr[1] = outputs.roughness.unwrap_or(mr[1]);
            }
            if guide {
                return if s.pass == br::Pass::Albedo {
                    albedo
                } else {
                    graph_normal.unwrap_or(n)
                };
            }
            if !can_scatter || (s.pass == Pass::Direct && bounce > 0) {
                break;
            }
            let (mut ng, mut ns, mut n) = (ng, ns, graph_normal.unwrap_or(n));
            let toon = graph_lobe.and_then(|g| g.toon);
            let oren = graph_lobe.and_then(|g| {
                g.burley
                    .map(RoughDiffuse::Burley)
                    .or_else(|| g.oren.map(|r| RoughDiffuse::OrenNayar(r, g.color)))
            });
            let translucent = graph_lobe.is_some_and(|g| g.translucent);
            if translucent {
                ng = -ng;
                ns = -ns;
                n = -n;
            }
            if let Some((ior, g)) = graph_lobe.and_then(|g| g.refraction.map(|ior| (ior, g))) {
                let eta = if geometric.dot(d) < 0. { 1. / ior } else { ior };
                let (u, v) = st.get(si, bounce + 1);
                let alpha = f64::from(g.roughness).powi(2);
                let z = (1. - alpha * alpha * (1. - u).max(1e-12).ln())
                    .sqrt()
                    .recip();
                let micro = direction_about(n, z, v);
                let ci = -d.dot(micro);
                let k = 1. - eta * eta * (1. - ci * ci);
                if k < 0. || ci <= 0. {
                    break;
                }
                let out = d * eta + micro * (eta * ci - k.sqrt());
                if out.dot(ng) >= 0. || out.dot(n) >= 0. {
                    break;
                }
                let masking = |c: f64| {
                    let a = c / (alpha * (1. - c * c).max(0.).sqrt()).max(1e-12);
                    if a >= 1.6 {
                        1.
                    } else {
                        (3.535 * a + 2.181 * a * a) / (1. + 2.276 * a + 2.577 * a * a)
                    }
                };
                let nv = (-d.dot(n)).max(1e-8);
                throughput =
                    throughput * albedo * (ci * masking(nv) * masking(-out.dot(n)) / (nv * z));
                d = out;
                o = p - ng * (1e-7 * p.map(f64::abs).largest().max(1.));
                state.scatter(s, false, false);
                state.path.singular = alpha == 0.;
                state.mesh_pdf = None;
                state.analytic = Some(LightRay::delta(false, excluded));
                continue;
            }
            let mut exit_index = h.index;
            let bsdf = surface.map(|c| {
                let (m, r) = tri.mr.map_or((mr[0] as f64, mr[1] as f64), |i| {
                    let t = texture::sample(&s.pixels, &s.mappings[i], h);
                    (t.1.clamp(0., 1.), t.0.clamp(0., 1.))
                });
                // Single scattering turns the compensation off (E = 1) and keeps the
                // diffuse under ED/E, the dielectric reflectance of escaping light.
                let (e, eavg, ed) = br::ggx_energy::lookup(r, n.dot(-d).clamp(0., 1.));
                let (e, ed) = if c.multiscatter {
                    (e, ed)
                } else {
                    (1., ed / e.max(1e-6))
                };
                let mut base = Bsdf::new(albedo, m, r);
                if let Some(g) = graph_lobe {
                    base.glossy = g.glossy;
                    base.edge = g.edge;
                }
                let base = base
                    .multiscatter(e, eavg, ed)
                    .with_sun_disk(self.sun_disk || graph_lobe.is_some());
                let base = if let Some(g) = graph_lobe {
                    let mut base = base;
                    base.conductor = g.conductor;
                    base.beckmann = g.beckmann;
                    base.ashikhmin = g.ashikhmin;
                    base.graph_lobe(g.tangent, g.aspect, g.coat_ior, g.sheen, r)
                        .with_film(g.film)
                } else {
                    base
                };
                let base = if state.path.from_diffuse && !s.glass_caustics.unwrap_or([true; 2])[0] {
                    base.without_reflective_caustics()
                } else {
                    base
                };
                let Some(i) = c.coat else { return base };
                let coat = &s.coats[i];
                if coat.weight == 0. && tri.coat_maps[0].is_none() {
                    return base;
                }
                let [weight, roughness] = tri.coat_maps.map(|map| {
                    map.map(|(index, channel)| {
                        use br::CoatChannel::*;
                        let rgb = texture::sample(&s.pixels, &s.mappings[index], h);
                        match channel {
                            Red => rgb.0,
                            Green => rgb.1,
                            Blue => rgb.2,
                            Luma => rgb.dot(V(0.2126, 0.7152, 0.0722)),
                        }
                        .clamp(0., 1.)
                    })
                });
                let weight = weight.unwrap_or(coat.weight);
                base.with_sun_disk(weight > 0.)
                    .with_coat(coat, n.dot(-d), weight, roughness)
            });
            let bsdf = bsdf.map(|b| b.filtered(alpha_floor));
            let view = -d;
            let glossy_only = bsdf.as_ref().is_some_and(|b| b.glossy_only());
            // kernel/closure/bsdf_util.h maybe_ensure_valid_specular_reflection: a glossy closure
            // raises a shading normal whose mirror reflection would fall below the surface. A fully
            // metallic lobe is all glossy; mixed lobes keep one normal for their diffuse part.
            if bsdf
                .as_ref()
                .is_some_and(|b| b.metallic >= 1. && b.hair.is_none())
                && graph_lobe.is_none_or(|g| g.hair.is_none() && !g.sheen)
            {
                let up = if ng.dot(view) < 0. { -ng } else { ng };
                if (n - up).dot(n - up) > 1e-18 {
                    n = valid_specular_normal(up, view, n);
                }
            }
            // Hair scatters around the strand in every direction. Its values
            // include the cosine, so no hemisphere of n or ng is culled.
            let hair = graph_lobe.and_then(|g| g.hair).map(|lobe| {
                let axis = [
                    tri.curve_axis(h.u),
                    if tri.has_radii() { tri.e1 } else { tri.e2 },
                ];
                let across = if tri.has_radii() {
                    Some(h.v)
                } else {
                    tri.curve_tangents
                        .as_ref()
                        .map(|_| n.dot(d.cross(axis[0]).unit()))
                };
                let coverage = if path.depth == 0 && tri.has_radii() {
                    0.5 * dp / tri.curve_radius(h.u)
                } else {
                    1.
                };
                crate::hair::Hair::new(
                    &lobe,
                    albedo,
                    n,
                    ng,
                    view,
                    axis,
                    across,
                    alpha_floor,
                    coverage,
                )
            });
            let spherical = hair.is_some();
            let (hair, bsdf) = match hair {
                Some(None) => break,
                Some(lobe) => (
                    lobe,
                    bsdf.map(|mut b| {
                        b.hair = lobe;
                        b
                    }),
                ),
                None => (None, bsdf),
            };
            let mut mapped =
                tri.normal_map.is_some() || tri.bump.is_some() || graph_normal.is_some();
            let mut smooth = mapped || tri.smooth.is_some();
            o = p + ng * (1e-7 * p.map(f64::abs).largest().max(1.));
            if let Some(g) = graph_lobe.filter(|g| g.radius.largest() > 0. && g.walk.is_some()) {
                let mut dimension = 0x5800_0000 + step as u64 * 1024;
                let Some((exit, attenuation)) = self.random_walk(
                    Surface {
                        hit: h,
                        p,
                        ng,
                        ns: n,
                    },
                    albedo,
                    g.radius,
                    g.walk.unwrap(),
                    d,
                    || {
                        dimension += 1;
                        st.light(si, dimension)
                    },
                ) else {
                    break;
                };
                albedo = attenuation;
                ng = exit.ng;
                ns = exit.ns;
                n = ns;
                mapped = false;
                smooth = true;
                exit_index = exit.hit.index;
                o = exit.p + ng * (1e-7 * exit.p.map(f64::abs).largest().max(1.));
            } else if let Some(g) = graph_lobe.filter(|g| g.radius.largest() > 0.) {
                // Sample a channel and a radial diffusion distance, then
                // project the disk back to the same surface. Retain the
                // original point when the disk falls beyond the silhouette.
                let (u, v) = st.light(si, 0x5700_0000 + step as u64);
                let channel = ((u * 3.) as usize).min(2);
                let radius = g.radius.array()[channel];
                let distance = -radius * (1. - v).max(1e-7).ln();
                let reach = distance + 1e-3;
                let start = p
                    + ng * reach
                    + hemisphere(ng, (u * 3.).fract() * std::f64::consts::TAU, 1.) * distance;
                if let Some(exit) =
                    self.bvh
                        .trace(&s.triangles, start, -ng, 2. * reach, false, |_| true)
                    && s.triangles[exit.index].material == tri.material
                {
                    o = start - ng * (exit.t - 1e-7 * p.map(f64::abs).largest().max(1.));
                }
                // Evaluate all three radial PDFs under the same sample.
                // Channels of radius zero are point masses at the entry.
                let pdf = g.radius.map(|r| {
                    if radius == 0. {
                        f64::from(r == 0.)
                    } else if r == 0. {
                        0.
                    } else {
                        (-distance / r).exp() / r
                    }
                });
                throughput = throughput * pdf * (3. / (pdf.0 + pdf.1 + pdf.2));
            }
            let mut dim = 129 + bounce as u64;
            if bsdf.is_none() {
                throughput = throughput * albedo;
            }
            // Point clamp: the first scatter vertex takes the direct limit, later ones the
            // indirect limit. Zero leaves the light loop unchanged.
            let point_limit = s
                .point_clamp
                .and(s.hit_clamp)
                .map_or(0., |v| v[usize::from(bounce > 0)]);
            // A two-point leaf chooses one light by reservoir sampling. The
            // upper bit selects the importance bound (identical for point lights).
            let pair = s.cycles_box
                && point_limit == 0.
                && s.lights.len() == 2
                && s.lights
                    .iter()
                    .all(|l| l.shape == Shape::Point && !finite_light(l));
            let pmf = if pair || point_limit > 0. && s.point_clamp == Some(PointClamp::Tree) {
                self.point_pmf(o, n)
            } else {
                [0.; 2]
            };
            let sphere_mis =
                s.cycles_box && self.local_mis && s.lights.len() == 1 && s.lights[0].sphere;
            let light_draw = s.cycles_box.then(|| st.cycles(si, 17 + 16 * step as u32));
            let pick = if pair {
                usize::from((2. * light_draw.unwrap()[2]).fract() < pmf[1])
            } else {
                0
            };
            let visibility = |dir: V, diffuse: bool, glossy: bool| {
                if diffuse == glossy || bsdf.is_none() {
                    return f64::from(diffuse);
                }
                let share = bsdf.as_ref().unwrap().diffuse_share(n, view, dir);
                if diffuse { share } else { 1. - share }
            };
            for (li, l) in s.lights.iter().enumerate() {
                // kernel/light/light.h light_select_reached_max_bounces gates light sampling only.
                if bounce > l.max_bounces {
                    continue;
                }
                if excluded & l.link != 0 {
                    continue;
                }
                if pair && (li != pick || pmf[li] <= 0.) {
                    continue;
                }
                let (u, v) = if let Some([u, v, _]) = light_draw {
                    (u, v)
                } else if finite_light(l) {
                    // A single area light has deterministic selection. Use
                    // PRNG_LIGHT.xy while keeping other path dimensions stable.
                    let pair = if s.tabulated_film
                        && s.lights.len() == 1
                        && matches!(l.shape, Shape::Rectangle | Shape::Ellipse)
                    {
                        let [u, v] = st.tabulated(si, 17 + 16 * step as u32);
                        (u, v)
                    } else {
                        st.light(si, dim)
                    };
                    dim += 128;
                    pair
                } else {
                    (0., 0.)
                };
                let LampTarget {
                    w,
                    projection,
                    solid,
                } = lamp_target(l, o, u, v, bsdf.is_none(), s.cycles_box);
                let intensity = if matches!(l.shape, Shape::Rectangle | Shape::Ellipse) {
                    l.area_power(w.dot(w)) * PI.recip()
                } else {
                    l.power
                } * domains::lamp(s, li, o, w, path);
                let r2 = w.dot(w);
                let r = r2.sqrt();
                let mut cosine = if spherical { 1. } else { n.dot(w) / r };
                match l.shape {
                    Shape::Point => cosine *= projection,
                    Shape::Spot => cosine *= projection * l.spot_at(o, -w),
                    _ => cosine *= projection * (l.back.dot(w) / r).max(0.),
                }
                if r2 <= 0. || cosine <= 0. || smooth && ng.dot(w) <= 0. {
                    continue;
                }
                let dir = w * r.recip();
                cosine *= visibility(dir, l.diffuse, l.glossy) * toon_weight(toon, n, view, dir);
                if cosine <= 0. {
                    continue;
                }
                let Some(pass) = self.shadow(
                    ShadowRay {
                        path,
                        o,
                        d: dir,
                        tmax: if l.shadow { r * (1. - 1e-7) } else { 0. }, // Cast Shadow off: no shadow ray
                        inside,
                        crossings,
                    },
                    true,
                    |j| self.blocks(j, l.blocker),
                ) else {
                    continue;
                };
                let mut shadow = 1.;
                if mapped {
                    shadow = texture::shadow_for(glossy_only, ns, n, dir);
                    cosine *= shadow;
                }
                // Legacy keeps its exact expression; principled uses f(v, l).
                let mut direct = match &bsdf {
                    None if solid.is_some() => {
                        let ratio = solid.unwrap_or(0.);
                        throughput
                            * intensity
                            * (n.dot(dir)
                                * shadow
                                * ratio
                                * FRAC_1_PI
                                * toon_weight(toon, n, view, dir))
                            * rough_diffuse_weight(oren, n, view, dir)
                    }
                    None => {
                        throughput
                            * intensity
                            * (cosine / (r2 * PI))
                            * rough_diffuse_weight(oren, n, view, dir)
                    }
                    Some(b) => {
                        let (value, pdf) = b.eval(n, view, dir);
                        if self.local_mis && finite_light(l) && l.glossy && l.diffuse {
                            let projected = match l.shape {
                                Shape::Point | Shape::Spot => PI * l.radius * l.radius * projection,
                                _ => {
                                    (if l.spread == [0., 1.] { 0. } else { projection })
                                        * l.u.cross(l.v).length()
                                        * l.back.dot(dir)
                                        * if l.shape == Shape::Ellipse {
                                            PI * 0.25
                                        } else {
                                            1.
                                        }
                                }
                            };
                            cosine *= mis(1., pdf * projected / r2);
                        }
                        throughput * value * intensity * (cosine / r2)
                    }
                };
                if MEDIA {
                    direct = direct * medium::transmittance(self.media(0), o, dir, r);
                }
                if self.shadow_glass || MEDIA && inside != 0 {
                    direct = direct * pass;
                }
                if sphere_mis && bsdf.is_none() {
                    let pdf = n.dot(dir) * FRAC_1_PI;
                    let solid = PI * l.radius * l.radius * projection / r2;
                    direct = direct * mis(1., pdf * solid);
                }
                if pair {
                    direct = direct * pmf[li].recip();
                }
                if point_limit > 0. {
                    // A selected sample weighs direct / p, so its clamp scales back by p.
                    let p = if s.point_clamp == Some(PointClamp::Uniform) {
                        (s.lights.len() as f64).recip()
                    } else {
                        pmf[li]
                    };
                    // An unselectable light, or a limit that underflows to 0, adds nothing.
                    let cap = p * point_limit;
                    if cap <= 0. {
                        continue;
                    }
                    direct = cap_hit(direct, cap);
                } else {
                    direct = cap_hit(direct, sample_limit);
                }
                light = light + direct;
            }
            // Every Sun, one uniform solid-angle sample each; sun k has its own dimensions.
            // A Cycles-singular principled surface reflects each disk as a perfect mirror.
            let mirror = bsdf.as_ref().is_some_and(Bsdf::delta);
            for (k, sun) in s.suns.iter().enumerate() {
                if excluded & sun.link != 0 {
                    continue;
                }
                let (u, v) = st.light(si, 0x7000_0000 + ((k as u64) << 16) + bounce as u64);
                let l = sun_direction(sun.direction, sun.angle, u, v);
                let cosine = if spherical { 1. } else { n.dot(l).max(0.) }
                    * visibility(l, sun.diffuse, sun.glossy)
                    * toon_weight(toon, n, view, l);
                let pass = if cosine > 0. && (!smooth || ng.dot(l) > 0.) {
                    self.shadow(
                        ShadowRay {
                            path,
                            o,
                            d: l,
                            tmax: if sun.shadow { f64::INFINITY } else { 0. },
                            inside,
                            crossings,
                        },
                        true,
                        |j| self.blocks(j, sun.blocker),
                    )
                } else {
                    None
                };
                if let Some(pass) = pass {
                    let c = (0.5 * sun.angle).cos();
                    // Uniform solid angle sampling of the solar disk: L/pdf = 2E/(1+cos r).
                    let le = sun.irradiance * domains::sun(s, k, l, path) * (2. / (1. + c));
                    let f = match &bsdf {
                        Some(b) => b.sun(n, view, l),
                        None => {
                            V(1. / PI, 1. / PI, 1. / PI) * rough_diffuse_weight(oren, n, view, l)
                        }
                    };
                    let mut direct = throughput * f * le * cosine;
                    if mapped {
                        direct = direct * texture::shadow_for(glossy_only, ns, n, l);
                    }
                    if MEDIA {
                        direct = direct * medium::transmittance(self.media(0), o, l, f64::INFINITY);
                    }
                    if self.shadow_glass || MEDIA && inside != 0 {
                        direct = direct * pass;
                    }
                    light = light + cap_hit(direct, sample_limit);
                }
            }
            if !self.emitters.is_empty() {
                let at = Vertex {
                    toon,
                    oren,
                    path,
                    index: exit_index,
                    o,
                    ng,
                    ns,
                    n,
                    view,
                    smooth,
                    mapped,
                    inside,
                };
                light = light
                    + cap_hit(
                        throughput
                            * self.next_event::<MEDIA>(
                                crossings,
                                &at,
                                bsdf.as_ref(),
                                st,
                                si,
                                bounce,
                            ),
                        sample_limit,
                    );
            }
            if throughput.map(f64::abs).largest() <= 0.
                || !cfg!(feature = "trace-black")
                    && bounce + 1 == depth
                    && s.world == V::ZERO
                    && !self.emissive
                    && !mirror
                    && !sphere_mis
                    && !(self.local_mis && bsdf.is_some())
            {
                break;
            }
            let mut sampled_diffuse = true;
            let (phi, r2) = if glass_diffuse.is_some() {
                // The regular pair selected the lobe, so sample its direction independently.
                st.light(si, 0x4800_0000 + bounce as u64)
            } else {
                st.get(si, bounce + 1)
            };
            if let Some(hair) = &hair {
                let third = st.light(si, 0x5b00_0000 + step as u64).0;
                let Some((l, w, pdf, reflected)) = hair.sample(view, [phi, r2, third]) else {
                    break;
                };
                d = l;
                throughput = throughput * w;
                if ng.dot(d) < 0. {
                    o = p - ng * (1e-7 * p.map(f64::abs).largest().max(1.));
                }
                state.mesh_pdf = Some(pdf);
                state.scatter(s, false, reflected);
                if self.local_mis {
                    state.analytic = Some(LightRay {
                        excluded,
                        local_mis: true,
                        diffuse: false,
                        reflected,
                        pdf,
                    });
                }
                state.min_pdf = state.min_pdf.min(pdf);
                spread = spread.max(1.);
                continue;
            }
            if let Some(b) = &bsdf {
                let Some((l, w, pdf, diffuse)) = b.sample_lobe(n, view, phi, r2, hemisphere) else {
                    break;
                };
                sampled_diffuse = diffuse;
                d = l;
                throughput = throughput * w;
                state.mesh_pdf = (pdf > 0.).then_some(pdf);
                state.scatter(s, diffuse, true);
                state.path.singular = pdf == 0.;
                if self.local_mis && pdf > 0. {
                    state.analytic = Some(LightRay {
                        excluded,
                        local_mis: true,
                        diffuse,
                        reflected: true,
                        pdf,
                    });
                }
                if pdf == 0. {
                    state.analytic = Some(LightRay::delta(true, excluded));
                } else if s.world_no_diffuse != s.world_no_glossy {
                    let share = b.diffuse_share(n, view, d);
                    state.world = if s.world_no_diffuse {
                        1. - share
                    } else {
                        share
                    };
                }
            } else {
                if translucent {
                    state.scatter_translucent(s);
                } else {
                    state.scatter(s, true, true);
                }
                d = if !s.sky_distribution.is_empty() && glass_diffuse.is_none() && !translucent {
                    let (wi, ratio) =
                        domains::sky_sample(s, n, phi, r2, |u, v| hemisphere(n, u * TAU, v));
                    if ratio <= 0. {
                        break;
                    }
                    throughput = throughput * ratio;
                    wi
                } else if s.cycles_box && glass_diffuse.is_none() {
                    let [u, v, _] = st.cycles(si, 19 + 16 * step as u32);
                    crate::cycles_sampling::diffuse(n, u, v)
                } else {
                    hemisphere(n, phi * TAU, r2)
                };
                throughput = throughput
                    * toon_weight(toon, n, view, d)
                    * rough_diffuse_weight(oren, n, view, d);
                let pdf = n.dot(d) * FRAC_1_PI;
                state.mesh_pdf = Some(pdf);
                if sphere_mis {
                    state.analytic = Some(LightRay {
                        excluded,
                        local_mis: true,
                        diffuse: true,
                        reflected: !translucent,
                        pdf,
                    });
                }
            }
            if smooth && ng.dot(d) <= 0. {
                break;
            }
            if mapped {
                // A sampled glossy lobe takes no bump shadowing term (B18).
                if sampled_diffuse {
                    throughput = throughput * texture::shadow(ns, n, d);
                }
                if throughput.map(f64::abs).largest() <= 0. {
                    break;
                }
            }
            if let Some(pdf) = state.mesh_pdf {
                state.min_pdf = state
                    .min_pdf
                    .min(glass_diffuse.map_or(pdf, |g| g.eval(d).1));
            }
            spread = spread.max(1.);
        }
        if matches!(
            s.pass,
            br::Pass::Albedo | br::Pass::ShadingNormal | br::Pass::Normal
        ) {
            V::ZERO
        } else if alpha {
            V::splat(coverage)
        } else if !split && matches!(s.pass, Pass::Reference | Pass::Background) {
            V::ZERO
        } else {
            light
        }
    }
}
/// kernel/closure/bsdf_util.h ensure_valid_specular_reflection: rotate the shading normal `n`
/// toward the geometric normal `ng` (facing the view `i`) until the mirror reflection of `i`
/// clears the surface by a cosine of min(0.9 i.ng, 0.01).
pub fn valid_specular_normal(ng: V, i: V, n: V) -> V {
    let r = n * (2. * n.dot(i)) - i;
    let iz = i.dot(ng);
    let threshold = (0.9 * iz).min(0.01);
    if ng.dot(r) >= threshold {
        return n;
    }
    let x = n - ng * n.dot(ng);
    let x = if x.dot(x) > 0. { x.unit() } else { n };
    let ix = i.dot(x);
    let a = ix * ix + iz * iz;
    let b = 2. * (a + iz * threshold);
    let c = (threshold + iz).powi(2);
    let root = (b * b - 4. * a * c).max(0.).sqrt();
    let nz2 = if ix < 0. {
        0.25 * (b + root) / a
    } else {
        0.25 * (b - root) / a
    };
    x * (1. - nz2).max(0.).sqrt() + ng * nz2.max(0.).sqrt()
}
pub fn render(s: &Scene, bvh: &Bvh, opts: &Options) -> Result<Vec<[f32; 3]>> {
    let table = if s.tabulated_film {
        br::tabulated::film_table(opts.sample_total)
    } else {
        Vec::new()
    };
    let world = World {
        scene: s,
        bvh,
        // The final segment can still see image emitters and volume emission.
        emissive: s.emission.iter().any(Option::is_some)
            || s.media.iter().any(|m| m.emission != V::ZERO)
            || s.special
                .iter()
                .flatten()
                .any(|sp| matches!(sp.kind, Special::ImageEmission { .. })),
        // The CPU sampler's uniforms are multiples of 2^-53.
        emitters: Emitters::new(s, 53),
        volume_emitters: Emitters::volume(s, 53),
        sun_disk: s.has_sun_disk(),
        local_mis: s.local_light_mis(),
        typed_visibility: s.visibility.values().any(|v| v[2] & 14 != 0),
        shadow_glass: s.shaders.iter().flatten().any(|s| s.binds_transparent())
            || s.special.iter().flatten().any(|sp| {
                matches!(
                    sp.kind,
                    Special::Glass {
                        shadow: Some(_),
                        ..
                    }
                )
            }),
        // Any `noshadow` material record, ordinary or special (scene.rs no_shadow).
        no_shadow: if s.pass == br::Pass::Reference
            || !s.shadow_hidden.is_empty()
            || s.no_shadow.contains(&true)
        {
            s.triangles
                .iter()
                .map(|t| {
                    s.no_shadow[t.material]
                        || s.shadow_hidden.contains(&t.object)
                        || s.reference_hidden(t.object)
                })
                .collect()
        } else {
            Vec::new()
        },
    };
    let camera = crate::camera::Camera::new(s, opts)?;
    let mut pixels = vec![[0.; 3]; opts.width * opts.height];
    pixels
        .par_chunks_mut(opts.width)
        .rev()
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.iter_mut().enumerate() {
                if !opts.film.converged.is_empty()
                    && opts.film.converged[(opts.height - 1 - y) * opts.width + x]
                {
                    continue;
                }
                let st = Sampler::new(
                    opts.seed,
                    x,
                    y,
                    opts.sample_total,
                    opts.depth,
                    opts.height - 1 - y,
                    &table,
                );
                let mut color = V::ZERO;
                // Global sample indices of this range; the mean stays over its own spp samples.
                for si in opts.sample_start..opts.sample_start + opts.spp {
                    let si = opts
                        .film
                        .adaptive_indices
                        .get((si - opts.sample_start) as usize)
                        .copied()
                        .unwrap_or(si);
                    let ray = camera.sample(&st, si, x, y);
                    if ray.direction == V::ZERO {
                        continue;
                    }
                    color = color
                        + if s.media.is_empty() {
                            world.radiance::<false>(ray, opts.depth, &st, si)
                        } else {
                            world.radiance::<true>(ray, opts.depth, &st, si)
                        };
                }
                *pixel = color.array().map(|x| (x / opts.spp as f64) as f32);
            }
        });
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Mean pixel of a 32 x 32, depth 1 render of `scene` over seeds 1 to 4.
    fn mean(name: &str, scene: &str, spp: u32) -> (Scene, V) {
        let path = std::env::temp_dir().join(format!("br-render-{}-{name}.br", std::process::id()));
        std::fs::write(&path, scene).unwrap();
        let mut s = Scene::load(&path, false).unwrap();
        std::fs::remove_file(&path).unwrap();
        let bvh = Bvh::new(&mut s.triangles);
        let mut sum = V::ZERO;
        for seed in 1..=4 {
            let opts = Options {
                film: Default::default(),
                scene: PathBuf::new(),
                output: PathBuf::new(),
                width: 32,
                height: 32,
                spp,
                depth: 1,
                seed,
                threads: 1,
                grouped_lights: false,
                fp64_accum: false,
                sample_start: 0,
                sample_total: spp,
                scene_id: None,
            };
            for p in render(&s, &bvh, &opts).unwrap() {
                sum = sum + V::from(p) * (1. / (4. * 1024.));
            }
        }
        (s, sum)
    }

    fn load(name: &str, scene: &str) -> (Scene, Bvh) {
        let path = std::env::temp_dir().join(format!("br-render-{}-{name}.br", std::process::id()));
        std::fs::write(&path, scene).unwrap();
        let mut s = Scene::load(&path, false).unwrap();
        std::fs::remove_file(&path).unwrap();
        let bvh = Bvh::new(&mut s.triangles);
        (s, bvh)
    }
    /// One render of `scene` at the given size, samples, depth and seed.
    fn frame(
        name: &str,
        scene: &str,
        size: usize,
        spp: u32,
        depth: usize,
        seed: u64,
    ) -> Vec<[f32; 3]> {
        let (s, bvh) = load(name, scene);
        let opts = Options {
            film: Default::default(),
            scene: PathBuf::new(),
            output: PathBuf::new(),
            width: size,
            height: size,
            spp,
            depth,
            seed,
            threads: 1,
            grouped_lights: false,
            fp64_accum: false,
            sample_start: 0,
            sample_total: spp,
            scene_id: None,
        };
        render(&s, &bvh, &opts).unwrap()
    }
    fn average(pixels: &[[f32; 3]]) -> V {
        pixels.iter().fold(V::ZERO, |a, &p| a + V::from(p)) * (1. / pixels.len() as f64)
    }

    const ROOM: &str = "camera 0 -6 2 0 0 1 0 0 1 50\n\
        world 0.05 0.06 0.07\n\
        mat floor 0.8 0.7 0.6\n\
        mat steel 0.7 0.7 0.7 principled 1 0.3\n\
        mat lamp 0 0 0 emission 6 5 4\n\
        tri floor -9 -9 0 9 -9 0 9 9 0\n\
        tri floor -9 -9 0 9 9 0 -9 9 0\n\
        tri steel -1 0 0 1 0 0 0 0 2\n\
        tri lamp -0.5 1 3 0.5 1 3 0 2 3\n\
        point 2 -1 3 4 4 4\n\
        spot -2 -1 3 1 0 0 0 1 0 0 0 -1 60 0.2 9 9 9\n\
        area 0 3 2.5 1 0 0 0 1 0 5 5 5\n\
        ellipse 0 -3 2.5 1 0 0 0 0.5 0 3 3 3\n";

    // Media that no ray reaches, and novolume flags, leave frames byte-identical.
    #[test]
    fn media_off_every_ray_change_nothing() {
        let far = "medium 100 100 100 101 101 101 1 1 1 1 1 1 0.3 0.6\n";
        let flagged = ROOM
            .replace("4 4 4\n", "4 4 4 novolume\n")
            .replace("5 5 5\n", "5 5 5 novolume\n");
        let base = frame("room", ROOM, 24, 8, 3, 9);
        assert!(average(&base).largest() > 0.);
        assert_eq!(
            frame("room-far", &(ROOM.to_owned() + far), 24, 8, 3, 9),
            base
        );
        assert_eq!(frame("room-flagged", &flagged, 24, 8, 3, 9), base);
    }

    // A non-scattering slab between the camera, the floor and the light: every camera, shadow and
    // emitter segment is attenuated over its full length, so central pixels drop by
    // exp(-sigma_a (camera chord + light chord)), whatever samples the paths take. The light is
    // 0.3 off the axis, so its chord through the slab is sqrt(1 + 0.15^2).
    #[test]
    fn absorbing_slab_attenuates_camera_shadow_and_emitter_segments() {
        let slab = "medium -50 -50 0.5 50 50 1.5 0 0 0 0.5 0.5 0.5 0 0\n";
        for (name, light) in [
            ("point", "point 0.3 0 2 3 3 3\n"),
            (
                "emitter",
                "mat lamp 0 0 0 emission 9 9 9\ntri lamp 0.29 -0.01 2 0.31 -0.01 2 0.3 0.01 2\n",
            ),
        ] {
            let scene = format!(
                "camera 0 0 5 0 0 0 0 1 0 0.5\nmat floor 0.8 0.8 0.8\n\
                 tri floor -9 -9 0 9 -9 0 9 9 0\ntri floor -9 -9 0 9 9 0 -9 9 0\n{light}"
            );
            let clear = frame(name, &scene, 4, 64, 1, 3);
            let hazy = frame(name, &(scene.clone() + slab), 4, 64, 1, 3);
            let (a, b) = (average(&clear), average(&hazy));
            assert!(a.largest() > 0.);
            for (x, y) in a.array().into_iter().zip(b.array()) {
                let want = (-0.5 * (1. + (1f64 + 0.15 * 0.15).sqrt())).exp();
                assert!((y / x - want).abs() < 2e-3 * want, "{name} {a:?} {b:?}");
            }
        }
    }

    // A plane above the ray hides the lights from every scatter point; the ray never meets it.
    #[test]
    fn in_scatter_shadow_rays_see_meshes() {
        let scene = "camera 0 -5 0 0 0 0 0 0 1 10\n\
            medium -3 -6 -3 3 6 3 0.2 0.2 0.2 0 0 0 0.3 0\n\
            mat roof 0.5 0.5 0.5\n\
            tri roof -9 -9 1 9 -9 1 9 9 1\ntri roof -9 -9 1 9 9 1 -9 9 1\n\
            point 0 0 2 9 9 9\nspot 0 2 2 1 0 0 0 1 0 0 0 -1 90 0 9 9 9\narea 0 0 2.5 1 0 0 0 1 0 9 9 9\n";
        assert_eq!(average(&frame("roof", scene, 8, 16, 2, 5)), V::ZERO);
    }

    /// Direct single scattering seen along the central ray of a narrow camera inside a medium, by
    /// quadrature over the ray (and the area light), against the rendered mean of a few pixels.
    #[test]
    fn in_scattering_matches_quadrature() {
        let media = "medium -3 -6 -3 3 6 3 0.06 0.1 0.14 0.03 0.01 0 0.31 0.61\n\
            medium -1 -2 -1 1 1 1 0.2 0.1 0 0 0 0.1 -0.4 0\n";
        let camera = "camera 0 -5 0 0 0 0 0 0 1 0.05\n";
        let lights = [
            "point 1 0 0.5 4 3 2\n",
            "spot 0 2 1.5 1 0 0 0 1 0 0 0 -1 60 0.3 30 30 30\n",
            "area 0 -1 2 1.5 0 0 0 1 0 20 20 20\n",
            "ellipse 0.5 3 -1 0 1 0 0 0 1 20 10 5\n",
        ];
        for light in lights {
            let scene = format!("{camera}{media}{light}");
            let (s, _) = load("quad", &scene);
            let l = &s.lights[0];
            let (o, d) = (V(0., -5., 0.), V(0., 1., 0.));
            // Radiance-weighted single scattering from a point p on the light with intensity i.
            let at = |x: V, p: V, i: V, geometry: &dyn Fn(V, f64) -> f64| {
                let w = p - x;
                let r = w.length();
                let dir = w * r.recip();
                let mut sum = V::ZERO;
                for m in s.media.iter().filter(|m| inside(m, x)) {
                    sum = sum + m.scatter * m.phase(d.dot(dir));
                }
                sum * i * (geometry(w, r) / (r * r)) * medium::transmittance(&s.media, x, dir, r)
            };
            let n = 4000;
            let mut exact = V::ZERO;
            for j in 0..n {
                let t = (j as f64 + 0.5) * 11. / n as f64;
                let x = o + d * t;
                let mut lx = V::ZERO;
                match l.shape {
                    Shape::Point => lx = at(x, l.position, l.power, &|_, _| 1.),
                    Shape::Spot => lx = at(x, l.position, l.power, &|w, _| l.spot_at(x, -w)),
                    _ => {
                        let k = 48;
                        for a in 0..k {
                            for b in 0..k {
                                let (u, v) =
                                    ((a as f64 + 0.5) / k as f64, (b as f64 + 0.5) / k as f64);
                                let p = area_point(l, l.position, u, v);
                                let facing = |w: V, r: f64| (l.back.dot(w) / r).max(0.);
                                lx = lx
                                    + at(x, p, l.power * PI.recip(), &facing)
                                        * (1. / (k * k) as f64);
                            }
                        }
                    }
                }
                exact = exact + medium::transmittance(&s.media, o, d, t) * lx * (11. / n as f64);
            }
            let got = average(&frame("quad", &scene, 4, 4096, 1, 11));
            for (g, e) in got.array().into_iter().zip(exact.array()) {
                assert!((g - e).abs() <= 0.01 * e, "{light} {got:?} {exact:?}");
            }
            let off = scene
                .replace("\n", " novolume\n")
                .replacen(" novolume", "", 3);
            assert_eq!(average(&frame("quad-off", &off, 4, 64, 1, 11)), V::ZERO);
        }
    }
    fn inside(m: &br::Medium, x: V) -> bool {
        (0..3).all(|k| (m.min.array()[k]..=m.max.array()[k]).contains(&x.array()[k]))
    }

    // A `blue` emitter left out of the light table, here because a far
    // brighter constant emitter under the floor makes its share negligible,
    // is found only by BSDF rays, at full weight: the frame keeps the energy
    // it has when the emitter is light sampled.
    #[test]
    fn masked_emitters_left_to_bsdf_rays_keep_their_energy() {
        let plate = "camera 0 0 5 0 0 4 0 1 0 50\n\
            mat floor 0.8 0.8 0.8\n\
            mat steel 0.8 0.8 0.8 principled 0 0.5 emission 0.09 0.8 1 blue 0.195 0.957 0 7.2 1\n\
            tex t 2 2 linear\n\
            row 3f000000000000003f8000003f000000000000003e000000\n\
            row 3f000000000000003f0000003f000000000000003f400000\n\
            tri floor -9 -9 0 9 -9 0 9 9 0\n\
            tri floor -9 -9 0 9 9 0 -9 9 0\n\
            tri steel -0.5 -0.5 1 0.5 -0.5 1 0.5 0.5 1 mr t linear 0 0 1 0 1 1\n\
            tri steel -0.5 -0.5 1 0.5 0.5 1 -0.5 0.5 1 mr t linear 0 0 1 1 0 1\n";
        let sun = "mat sun 0 0 0 emission 1e9 1e9 1e9\ntri sun -1 -1 -1 1 -1 -1 0 1 -1\n";
        let (lit, a) = mean("sampled", plate, 256);
        let steel = |s: &Scene| {
            let e = Emitters::new(s, 53);
            (0..s.triangles.len())
                .filter(|&i| s.emission[s.triangles[i].material].is_some_and(|e| e.blue.is_some()))
                .map(|i| e.density_of(i) > 0.)
                .collect::<Vec<_>>()
        };
        assert_eq!(steel(&lit), [true, true]);
        let (dark, b) = mean("skipped", &(plate.to_owned() + sun), 256);
        assert_eq!(steel(&dark), [false, false]);
        for (x, y) in a.array().into_iter().zip(b.array()) {
            assert!(x > 0. && (x - y).abs() < 0.01 * x, "{a:?} {b:?}");
        }
    }
}
