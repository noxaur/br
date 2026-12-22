//! Single-scatter isotropic GGX with a metallic blend. Specular Fresnel is
//! m·Schlick(base) + (1 − m)·F_d, where F_d is the exact dielectric reflectance
//! of the default IOR 1.5 (0.04 at normal incidence). Diffuse sits under that
//! dielectric, independent of metallic: (1 − m)·base·(1 − R)/π, where R is the
//! layer's reflectance at the view. For single scattering R = E_D/E, the mean
//! Fresnel reflectance of the light the microsurface sends back out (E_D the
//! escaping albedo weighted by F_d(v·h), E the same with F = 1), which is
//! F_d(n·v) on a smooth surface. The renderer always sets R with
//! `multiscatter`; without it, plain `new` falls back to 1 − F_d(v·h) per
//! direction.
//! Shading cosines use the shading normal n. Masking and shadowing use the
//! height-correlated Smith G2 = 1/(1 + Λ(v) + Λ(l)), the same term the energy
//! LUT integrates, folded into the visibility G2/(4·n·v·n·l), which is zero for
//! n·v ≤ 0. Multiscatter scales each specular lobe's Fresnel by a Kulla–Conty style
//! compensation C(F_avg) = 1 + (1 − E)/E · F_avg·E_avg/(1 − F_avg(1 − E_avg)).
//! Like Cycles' layering, its diffuse lobe then sits under the compensated
//! dielectric albedo: clamp(1 − E_D·C_d, 0, 1) per hit, with C_d using F_d's
//! average. Single scattering passes E = 1, so every C is 1, and E_D/E.
use br::Vec3 as V;
use std::f64::consts::{FRAC_1_PI, PI, TAU};

struct CoatLobe {
    a2: f64,
    ior: f64,
    scale: f64,
    probability: f64,
    transmission: V,
    albedo: f64,
}

pub struct Bsdf {
    /// Replaces every other lobe. Values include the cosine, over the whole sphere.
    pub hair: Option<crate::hair::Hair>,
    tangent: V,
    film: V,
    aspect: f64,
    coat_ior: f64,
    sheen: Option<f64>,
    pub conductor: Option<[V; 2]>,
    pub beckmann: bool,
    pub ashikhmin: bool,
    pub glossy: bool,
    pub edge: Option<V>,
    coat: Option<CoatLobe>,
    pub base: V,
    pub metallic: f64,
    a2: f64,
    energy: f64,
    /// Compensation of the conductor and dielectric lobes and the diffuse
    /// remainder under the dielectric when multiscatter.
    ms: Option<(V, f64, f64)>,
    /// Cycles makes GGX singular, a perfect mirror, when alpha_x alpha_y <= 2e-10,
    /// that is roughness^4 <= 2e-10. With a Sun disk, use a delta lobe (a2 = 0).
    singular: bool,
}
/// Fresnel compensation factor for directional albedo `e`, average albedo
/// `eavg` and hemispherical average Fresnel `favg`.
fn compensation(e: f64, eavg: f64, favg: f64) -> f64 {
    let e = e.clamp(1e-6, 1.);
    let denom = (1. - favg * (1. - eavg)).max(1e-6);
    1. + (1. - e) / e * favg * eavg / denom
}
use br::ggx_energy::DIELECTRIC_FAVG;
fn schlick(vh: f64) -> f64 {
    (1. - vh.clamp(0., 1.)).powi(5)
}
/// Exact unpolarized Fresnel reflectance of an IOR 1.5 dielectric seen from
/// outside at cosine `c`: 0.04 at normal incidence, 1 at grazing.
fn dielectric(c: f64) -> f64 {
    let c = c.clamp(0., 1.);
    let g = (1.25 + c * c).sqrt();
    let (a, b) = ((g - c) / (g + c), (c * (g + c) - 1.) / (c * (g - c) + 1.));
    0.5 * a * a * (1. + b * b)
}
impl Bsdf {
    pub fn new(base: V, metallic: f64, roughness: f64) -> Self {
        let alpha = roughness * roughness;
        Self {
            hair: None,
            tangent: V::ZERO,
            film: V::ZERO,
            aspect: 1.,
            coat_ior: 0.,
            sheen: None,
            conductor: None,
            beckmann: false,
            ashikhmin: false,
            glossy: false,
            edge: None,
            coat: None,
            base,
            metallic,
            a2: alpha * alpha,
            energy: 1.,
            ms: None,
            singular: roughness.powi(4) <= 2e-10,
        }
    }
    /// A graph layer is sampled independently of its children. Their
    /// attenuation was already applied during reverse DAG traversal.
    pub fn graph_lobe(
        mut self,
        tangent: V,
        aspect: f64,
        ior: f64,
        sheen: bool,
        roughness: f64,
    ) -> Self {
        if aspect > 0. && tangent.dot(tangent) > 1e-12 {
            self.tangent = tangent.unit();
            self.aspect = aspect;
        }
        if ior > 0. {
            self.coat_ior = ior;
            self.ms = Some((V::splat(1.), 1., 0.));
            self.a2 = if self.singular { 0. } else { roughness.powi(4) };
        }
        if sheen {
            self.singular = false;
            self.a2 = 1.;
            self.sheen = Some(roughness.max(0.001));
        }
        self
    }
    /// kernel/svm/closure.h with Reflective Caustics off on a ray that left a diffuse
    /// scatter: the metallic lobe is dropped but still attenuates the layers below, and the
    /// specular lobe is dropped without attenuating the diffuse. Sheen and coat remain.
    pub fn without_reflective_caustics(mut self) -> Self {
        if self.coat_ior > 0. || self.sheen.is_some() {
            return self;
        }
        self.ms = Some((V::ZERO, 0., 1.));
        self.film = V::ZERO;
        self
    }
    /// Every lobe is glossy (Cycles CLOSURE_IS_BSDF_GLOSSY): a full metal or a graph glossy layer.
    pub fn glossy_only(&self) -> bool {
        self.hair.is_none() && self.sheen.is_none() && (self.metallic >= 1. || self.coat_ior > 0.)
    }
    pub fn with_film(mut self, film: V) -> Self {
        self.film = film;
        if film.0 > 0. && self.singular {
            self.a2 = 0.;
        }
        self
    }
    fn film_reflectance(&self, c: f64) -> V {
        let (cm, cd, _) = self.ms.unwrap_or((V::splat(1.), 1., 0.));
        let fd = br::coat::iridescence(c, self.film, None);
        if self.metallic == 0. {
            return fd * cd;
        }
        let fm = br::coat::metal_film_tinted(
            c,
            self.film,
            self.base,
            self.conductor,
            self.edge.unwrap_or(V::splat(1.)),
        );
        fm * cm * self.metallic + fd * ((1. - self.metallic) * cd)
    }
    fn film_diffuse(&self, c: f64, rest: f64) -> V {
        if self.film.0 <= 0. {
            return V::splat(rest);
        }
        V::splat(1.) - br::coat::iridescence(c, self.film, None)
    }
    fn f82_coefficient(&self) -> V {
        let one = V::splat(1.);
        let x = 6_f64 / 7.;
        (self.base + (one - self.base) * x.powi(5))
            * (one - self.edge.unwrap_or(one))
            * (7. / x.powi(6))
    }
    fn metal(&self, c: f64) -> V {
        let Some([eta, k]) = self.conductor else {
            if self.glossy {
                return self.base;
            }
            let one = V::splat(1.);
            let f = self.base + (one - self.base) * schlick(c);
            if self.edge.is_some() {
                let b = self.f82_coefficient();
                let [x, y, z] = (f - b * (c * (1. - c).powi(6)))
                    .array()
                    .map(|v| v.clamp(0., 1.));
                return V(x, y, z);
            }
            return f;
        };
        let channel = |n: f64, k: f64| {
            // Unpolarized Fresnel for the complex index n + i k.
            let s2 = 1. - c * c;
            let t = n * n - k * k - s2;
            let q = t.hypot(2. * n * k);
            let a = (0.5 * (q + t)).max(0.).sqrt();
            let b = 2. * a * c;
            let rs = (q + c * c - b) / (q + c * c + b).max(1e-30);
            let p = q * c * c + s2 * s2;
            0.5 * rs * (1. + (p - b * s2) / (p + b * s2).max(1e-30))
        };
        V(
            channel(eta.0, k.0),
            channel(eta.1, k.1),
            channel(eta.2, k.2),
        )
    }
    fn fresnel(&self, c: f64) -> f64 {
        if self.coat_ior > 0. {
            br::coat::fresnel(c, self.coat_ior)
        } else {
            dielectric(c)
        }
    }
    // Principled tints normal incidence and keeps white grazing reflectance.
    fn dielectric_rgb(&self, f: f64) -> V {
        if self.coat_ior > 0.
            && let Some(tint) = self.edge
        {
            let f0 = ((self.coat_ior - 1.) / (self.coat_ior + 1.)).powi(2);
            let s = ((f - f0) / (1. - f0)).clamp(0., 1.);
            return tint * (f0 * (1. - s)) + V::splat(s);
        }
        V::splat(f)
    }
    fn ellipse(&self, n: V, w: V, aspect: f64) -> f64 {
        (w.dot(self.tangent) * aspect).powi(2) + (w.dot(n.cross(self.tangent)) / aspect).powi(2)
    }
    /// Cycles blurs the closures after layering and energy compensation.
    pub fn filtered(mut self, floor: f64) -> Self {
        if self.hair.is_some() {
            return self;
        }
        let a2 = floor * floor;
        if a2 > 2e-10 {
            self.singular = false;
            self.a2 = self.a2.max(a2);
            if let Some(c) = &mut self.coat {
                c.a2 = c.a2.max(a2);
            }
        }
        self
    }
    pub fn with_sun_disk(mut self, enabled: bool) -> Self {
        if enabled && self.singular {
            self.a2 = 0.;
        }
        self
    }
    /// For a Cycles-singular surface, the reflectance of the mirror direction of `v`
    /// about `n` (the Fresnel term of [`Bsdf::eval`] at v·h = n·v, with its
    /// compensation) and the Lambert BRDF alone, which light sampling keeps. None
    /// otherwise. Suns use it, so that a smooth surface reflects their disk sharply.
    pub fn mirror(&self, n: V, v: V) -> Option<(V, V)> {
        if !self.singular {
            return None;
        }
        let nv = n.dot(v).clamp(0., 1.);
        let metal = self.metal(nv);
        let fd = self.fresnel(nv);
        let (fresnel, rest) = match self.ms {
            None => (
                metal * self.metallic + self.dielectric_rgb(fd) * (1. - self.metallic),
                1. - fd,
            ),
            Some((cm, cd, rest)) => (
                metal * cm * self.metallic + self.dielectric_rgb(fd) * (cd * (1. - self.metallic)),
                rest,
            ),
        };
        let (fresnel, diffuse) = if self.film.0 > 0. {
            (
                self.film_reflectance(nv),
                self.base * self.film_diffuse(nv, rest) * ((1. - self.metallic) * FRAC_1_PI),
            )
        } else {
            (
                fresnel,
                self.base * ((1. - self.metallic) * rest * FRAC_1_PI),
            )
        };
        Some((fresnel, diffuse))
    }
    /// Sets the layer energy from the GGX directional albedo `e` at the view
    /// angle, the cosine-weighted average albedo `eavg` and `ed`, the
    /// directional albedo weighted by the dielectric Fresnel F_d(v·h).
    /// `e` = 1 is single scattering: no compensation, diffuse 1 − `ed`, where
    /// the caller passes E_D/E as `ed`.
    pub fn multiscatter(mut self, e: f64, eavg: f64, ed: f64) -> Self {
        let favg = if self.glossy {
            self.base
        } else {
            self.base + (V::splat(1.) - self.base) * (1. / 21.)
                - self.f82_coefficient() * (1. / 126.)
        };
        let cd = compensation(e, eavg, DIELECTRIC_FAVG);
        let diffuse = (1. - ed * cd).clamp(0., 1.);
        self.energy = e;
        self.ms = Some((favg.map(|f| compensation(e, eavg, f)), cd, diffuse));
        self
    }
    pub fn with_coat(
        mut self,
        c: &br::coat::Coat,
        nv: f64,
        weight: f64,
        mapped_roughness: Option<f64>,
    ) -> Self {
        if c.no_specular {
            let (cm, _, _) = self.ms.unwrap();
            self.ms = Some((cm, 0., 1.));
        }
        if weight == 0. {
            return self;
        }
        let nv = nv.clamp(0., 1.);
        let x = 32. * nv.sqrt();
        let i = (x as usize).min(31);
        let t = x - i as f64;
        let lerp = |k: usize| {
            let at = |row| {
                let j: usize = 33 * row + i;
                c.table[j][k] as f64 * (1. - t) + c.table[j + 1][k] as f64 * t
            };
            let Some(r) = mapped_roughness else {
                return at(0);
            };
            let y = 64. * r;
            let row = (y as usize).min(63);
            let fraction = y - row as f64;
            at(row + 1) * (1. - fraction) + at(row + 2) * fraction
        };
        let a2 = mapped_roughness.unwrap_or(c.roughness).powi(4);
        let singular = a2 <= 2e-10;
        let (f, compensation) = if singular {
            (br::coat::fresnel(nv, c.ior), 1.)
        } else {
            (lerp(0), lerp(1))
        };
        let depth = c.ior / (c.ior * c.ior - 1. + nv * nv).max(1e-12).sqrt();
        let transmission =
            V::splat(1. - weight) + c.tint.map(|v| v.powf(depth)) * (weight * (1. - f));
        self.coat = Some(CoatLobe {
            a2: if singular { 0. } else { a2 },
            ior: c.ior,
            scale: weight * compensation,
            probability: if c.ior == 1. {
                0.
            } else {
                (weight * f).clamp(0.1, 0.9)
            },
            transmission,
            albedo: weight * f,
        });
        self
    }
    /// A zero-angle Sun cannot be reached by a mirror ray. Uncoated
    /// materials without a finite solar disk keep their legacy GGX floor
    /// for other light types, but must still omit the singular Sun lobe.
    pub fn sun(&self, n: V, v: V, l: V) -> V {
        if self.hair.is_none()
            && self.coat.is_none()
            && let Some((_, diffuse)) = self.mirror(n, v)
        {
            return diffuse;
        }
        self.eval(n, v, l).0
    }
    pub fn delta(&self) -> bool {
        self.hair.is_none() && self.a2 == 0. || self.coat.as_ref().is_some_and(|c| c.a2 == 0.)
    }
    fn spec_probability(&self) -> f64 {
        if self.coat_ior > 0. {
            return 1.;
        }
        if self.sheen.is_some() {
            return 0.;
        }
        if matches!(self.ms, Some((_, 0., _))) {
            return self.metallic;
        }
        0.5 + 0.5 * self.metallic
    }
    fn ndf(&self, nh: f64) -> f64 {
        let t = nh * nh * (self.a2 - 1.) + 1.;
        self.a2 / (PI * t * t)
    }
    /// BRDF value f(v, l) and the mixture PDF of sampling l. Zero for
    /// directions below n or a degenerate half vector.
    pub fn eval(&self, n: V, v: V, l: V) -> (V, f64) {
        if let Some(hair) = &self.hair {
            return hair.eval(v, l);
        }
        let (f, pdf) = self.eval_base(n, v, l);
        let Some(c) = &self.coat else { return (f, pdf) };
        let f = f * c.transmission;
        let pdf = pdf * (1. - c.probability);
        let (nl, nv) = (n.dot(l), n.dot(v));
        let h = (v + l).unit();
        let (nh, vh) = (n.dot(h), v.dot(h));
        if c.a2 == 0. || nl <= 0. || nv <= 0. || nh <= 0. || vh <= 0. {
            return (f, pdf);
        }
        let d = c.a2 / (PI * (nh * nh * (c.a2 - 1.) + 1.).powi(2));
        let k =
            nl * (c.a2 + (1. - c.a2) * nv * nv).sqrt() + nv * (c.a2 + (1. - c.a2) * nl * nl).sqrt();
        let coat = c.scale * br::coat::fresnel(vh, c.ior) * 0.5 * d / k;
        (f + V::splat(coat), pdf + c.probability * d * nh / (4. * vh))
    }
    fn eval_base(&self, n: V, v: V, l: V) -> (V, f64) {
        let nl = n.dot(l);
        let h = v + l;
        let hl = h.dot(h);
        if nl <= 0. || hl <= 1e-24 || !hl.is_finite() {
            return (V::ZERO, 0.);
        }
        // A delta reflection has no solid-angle density. Light sampling and
        // diffuse samples evaluate only the continuous part of the mixture.
        if self.a2 == 0. {
            let (_, diffuse) = self.mirror(n, v).unwrap();
            return (diffuse, (1. - self.spec_probability()) * nl * FRAC_1_PI);
        }
        let h = h * hl.sqrt().recip();
        let nv = n.dot(v).max(0.);
        let (nh, vh) = (n.dot(h), v.dot(h));
        if let Some(r) = self.sheen {
            // The layer weight already includes the directional albedo.
            // Evaluate the transformed cosine against our cosine proposal.
            let [a, b, _] = br::sheen_ltc(nv, r);
            let tangent = v - n * nv;
            let x = if tangent.dot(tangent) > 1e-14 {
                tangent.unit().dot(l)
            } else {
                0.
            };
            let length2 =
                (a * x + b * nl).powi(2) + a * a * (1. - nl * nl - x * x).max(0.) + nl * nl;
            return (
                self.base * ((a / length2).powi(2) * FRAC_1_PI),
                nl * FRAC_1_PI,
            );
        }
        let metal = self.metal(vh);
        let fd = self.fresnel(vh);
        let fresnel = match self.ms {
            None => metal * self.metallic + self.dielectric_rgb(fd) * (1. - self.metallic),
            Some((cm, cd, _)) => {
                metal * cm * self.metallic + self.dielectric_rgb(fd) * (cd * (1. - self.metallic))
            }
        };
        let (d, spec_pdf) = if nh > 0. && vh > 0. {
            let d = if self.aspect == 1. {
                self.ndf(nh)
            } else {
                self.a2 / (PI * (self.ellipse(n, h, self.aspect) + self.a2 * nh * nh).powi(2))
            };
            (d, d * nh / (4. * vh))
        } else {
            (0., 0.)
        };
        // Keep the GGX proposal PDF. Only the physical distribution and
        // correlated Smith masking change for Beckmann conductors.
        let d = if self.ashikhmin && nh > 0. {
            let a = self.aspect;
            let nx = (2. * a * a / self.a2 - 2.).max(0.);
            let ny = (2. / (a * a * self.a2) - 2.).max(0.);
            let e = if a == 1. {
                nx
            } else {
                (nx * h.dot(self.tangent).powi(2) + ny * h.dot(n.cross(self.tangent)).powi(2))
                    / (1. - nh * nh).max(1e-12)
            };
            ((nx + 1.) * (ny + 1.)).sqrt() * nh.min(1.).powf(e) / (8. * PI)
        } else if self.beckmann && nh > 0. {
            let s2 = if self.aspect == 1. {
                (1. - nh * nh).max(0.)
            } else {
                self.ellipse(n, h, self.aspect)
            };
            (-s2 / (self.a2 * nh * nh)).exp() / (PI * self.a2 * nh.powi(4))
        } else {
            d
        };
        let vis = if nv <= 0. {
            0.
        } else {
            let a2 = self.a2;
            let smith = |w, c: f64| {
                if self.aspect == 1. {
                    (a2 + (1. - a2) * c * c).sqrt()
                } else {
                    (a2 * self.ellipse(n, w, self.aspect.recip()) + c * c).sqrt()
                }
            };
            let gv = nl * smith(v, nv);
            let gl = nv * smith(l, nl);
            if self.ashikhmin {
                (vh * nv.max(nl)).max(1e-6).recip()
            } else if self.beckmann {
                let lambda = |w, c: f64| {
                    let sin2 = if self.aspect == 1. {
                        (1. - c * c).max(0.)
                    } else {
                        self.ellipse(n, w, self.aspect.recip())
                    };
                    let a = c / (a2 * sin2).sqrt().max(1e-12);
                    if a >= 1.6 {
                        0.
                    } else {
                        (1. - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a)
                    }
                };
                0.25 / (nv * nl * (1. + lambda(v, nv) + lambda(l, nl)))
            } else {
                0.5 / (gv + gl)
            }
        };
        let rest = match self.ms {
            None => 1. - fd,
            Some((_, _, rest)) => rest,
        };
        let diffuse = (1. - self.metallic) * rest * FRAC_1_PI;
        let f = if self.film.0 > 0. {
            self.base * self.film_diffuse(nv, rest) * ((1. - self.metallic) * FRAC_1_PI)
                + self.film_reflectance(vh) * (d * vis)
        } else {
            self.base * diffuse + fresnel * (d * vis)
        };
        let p = self.spec_probability();
        (f, p * spec_pdf + (1. - p) * nl * FRAC_1_PI)
    }
    /// Approximate the conditional probability that Cycles sampled a diffuse
    /// ray given this direction. Its closure weights follow directional albedo,
    /// and its GGX sampler uses visible normals (D G1(v) / (4 n.v)).
    /// This split affects world visibility only, never our mixture PDF.
    pub fn diffuse_share(&self, n: V, v: V, l: V) -> f64 {
        if self.coat_ior > 0. || self.hair.is_some() {
            return 0.;
        }
        if self.sheen.is_some() {
            return 1.;
        }
        if self.a2 == 0. && self.coat.is_none() {
            return 1.; // delta reflections are handled separately
        }
        let nv = n.dot(v).clamp(0., 1.);
        let (cm, _, rest) = self.ms.unwrap_or((V::splat(1.), 1., 1. - dielectric(nv)));
        let mean = |c: V| (c.0 + c.1 + c.2) / 3.;
        let metal = self.metal(nv);
        let glossy =
            self.metallic * mean(metal * cm) * self.energy + (1. - self.metallic) * (1. - rest);
        let diffuse = (1. - self.metallic) * mean(self.base) * rest;
        let nh = n.dot((v + l).unit()).clamp(0., 1.);
        let ggx = if self.a2 == 0. {
            0.
        } else {
            self.ndf(nh) / (2. * (nv + (self.a2 + (1. - self.a2) * nv * nv).sqrt()))
        };
        let (diffuse, spec) = if let Some(c) = &self.coat {
            let coat_pdf = if c.a2 == 0. {
                0.
            } else {
                let d = c.a2 / (PI * (nh * nh * (c.a2 - 1.) + 1.).powi(2));
                d / (2. * (nv + (c.a2 + (1. - c.a2) * nv * nv).sqrt()))
            };
            let base_weight = mean(c.transmission);
            (
                diffuse * base_weight,
                glossy * ggx * base_weight + c.albedo * coat_pdf,
            )
        } else {
            (diffuse, glossy * ggx)
        };
        let pd = diffuse * n.dot(l) * FRAC_1_PI;
        if pd > 0. { pd / (pd + spec) } else { 0. }
    }
    /// Samples l from the mixture. The first uniform picks the lobe and is
    /// remapped to the azimuth; the second picks the GGX half-vector polar
    /// angle or the cosine-weighted radius. Returns l, f·cos/pdf and the pdf.
    #[cfg(test)]
    pub fn sample(
        &self,
        n: V,
        v: V,
        u1: f64,
        u2: f64,
        frame: impl Fn(V, f64, f64) -> V,
    ) -> Option<(V, V, f64)> {
        self.sample_lobe(n, v, u1, u2, frame)
            .map(|(l, w, pdf, _)| (l, w, pdf))
    }
    /// As `sample`, also returning whether the diffuse lobe was the one sampled.
    /// A zero pdf marks a delta reflection, which takes full weight on emitter hits.
    pub fn sample_lobe(
        &self,
        n: V,
        v: V,
        u1: f64,
        u2: f64,
        frame: impl Fn(V, f64, f64) -> V,
    ) -> Option<(V, V, f64, bool)> {
        let pc = self.coat.as_ref().map_or(0., |c| c.probability);
        let coat = u1 < pc;
        let u1 = if coat { u1 / pc } else { (u1 - pc) / (1. - pc) };
        let p = if coat { 1. } else { self.spec_probability() };
        let diffuse = u1 >= p;
        let a2 = if coat {
            self.coat.as_ref()?.a2
        } else {
            self.a2
        };
        if !diffuse && a2 == 0. {
            let co = n.dot(v);
            let w = if coat {
                let c = self.coat.as_ref()?;
                V::splat(c.scale * br::coat::fresnel(co, c.ior) / pc)
            } else {
                let (fresnel, _) = self.mirror(n, v)?;
                let transmission = self.coat.as_ref().map_or(V::splat(1.), |c| c.transmission);
                fresnel * transmission * ((1. - pc) * p).recip()
            };
            return (co > 0.).then(|| ((n * (2. * co) - v).unit(), w, 0., false));
        }
        let l = if !diffuse {
            let phi = u1 / p;
            let sin2 = a2 * u2 / (1. + (a2 - 1.) * u2);
            let h = if coat || self.aspect == 1. {
                frame(n, phi * TAU, sin2.clamp(0., 1.))
            } else {
                let (s, c) = (phi * TAU).sin_cos();
                (self.tangent * (c * sin2.sqrt() / self.aspect)
                    + n.cross(self.tangent) * (s * sin2.sqrt() * self.aspect)
                    + n * (1. - sin2).max(0.).sqrt())
                .unit()
            };
            let vh = v.dot(h);
            if vh <= 0. {
                return None;
            }
            h * (2. * vh) - v
        } else {
            let phi = ((u1 - p) / (1. - p)).min(1.);
            frame(n, phi * TAU, u2)
        };
        let (f, pdf) = self.eval(n, v, l);
        let w = f * (n.dot(l) / pdf);
        (pdf > 0. && w.array().into_iter().all(f64::is_finite)).then_some((l, w, pdf, diffuse))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hemi(n: V, angle: f64, r2: f64) -> V {
        let u = V(1., 0., 0.).cross(n).unit();
        let r = r2.sqrt();
        (u * (angle.cos() * r) + n.cross(u) * (angle.sin() * r) + n * (1. - r2).max(0.).sqrt())
            .unit()
    }
    fn halton(i: u32, b: u32) -> f64 {
        let (mut f, mut r, mut i) = (1., 0., i);
        while i > 0 {
            f /= b as f64;
            r += f * (i % b) as f64;
            i /= b;
        }
        r
    }
    const N: V = V(0., 0., 1.);

    // The estimator f·cos/pdf integrates the BRDF, so its mean must match
    // a brute-force cosine-weighted estimate of the same albedo.
    #[test]
    fn importance_sampling_is_unbiased() {
        for (m, r, theta) in [
            (0., 0.5, 0.3f64),
            (1., 0.3, 1.0),
            (0.4, 0.8, 1.3),
            (0.7, 0.05, 0.6),
        ] {
            let v = V(theta.sin(), 0., theta.cos());
            let b = Bsdf::new(V(0.9, 0.5, 0.2), m, r);
            let n = 200_000;
            let (mut is, mut brute) = (V::ZERO, V::ZERO);
            for i in 1..=n {
                let (u1, u2) = (halton(i, 2), halton(i, 3));
                if let Some((_, w, _)) = b.sample(N, v, u1, u2, hemi) {
                    is = is + w;
                }
                let l = hemi(N, u1 * TAU, u2);
                brute = brute + b.eval(N, v, l).0 * PI;
            }
            let (is, brute) = (is * (n as f64).recip(), brute * (n as f64).recip());
            let tol = if r < 0.1 { 0.05 } else { 0.01 };
            for (a, b) in is.array().into_iter().zip(brute.array()) {
                assert!((a - b).abs() < tol, "m={m} r={r}: {a} vs {b}");
                assert!(a <= 1.0001, "energy gain {a}");
            }
        }
    }
    fn albedo(b: &Bsdf, v: V) -> V {
        let n = 400_000;
        let mut sum = V::ZERO;
        for i in 1..=n {
            let l = hemi(N, halton(i, 2) * TAU, halton(i, 3));
            sum = sum + b.eval(N, v, l).0 * PI;
        }
        sum * (n as f64).recip()
    }
    // With an uncompensated white metal, E is the directional albedo of the
    // height-correlated lobe. Feeding it back must restore unit albedo.
    #[test]
    fn multiscatter_white_furnace() {
        for (r, theta) in [(0.5, 0.3f64), (0.8, 1.0), (1., 0.6)] {
            let v = V(theta.sin(), 0., theta.cos());
            let white = || Bsdf::new(V::splat(1.), 1., r);
            let e = albedo(&white().multiscatter(1., 0.7, 0.), v).0;
            assert!(e < 0.99, "r={r}: E={e}");
            let a = albedo(&white().multiscatter(e, 0.7, 0.), v);
            for c in a.array() {
                assert!((c - 1.).abs() < 1e-9, "r={r}: {c}");
            }
        }
    }
    // A white dielectric loses no energy either: the diffuse remainder takes
    // up exactly what the compensated dielectric lobe leaves. E and E_D come
    // from the uncompensated white metal and black dielectric lobes (F = 1
    // and F = F_d(v·h)) under the same quadrature.
    #[test]
    fn multiscatter_white_dielectric_furnace() {
        for (r, theta) in [(0.5, 0.3f64), (0.8, 1.0), (1., 0.6), (0.2, 1.2)] {
            let v = V(theta.sin(), 0., theta.cos());
            let lobe = |c, m| Bsdf::new(V::splat(c), m, r).multiscatter(1., 0.7, 0.);
            let (e, ed) = (albedo(&lobe(1., 1.), v).0, albedo(&lobe(0., 0.), v).0);
            let b = Bsdf::new(V::splat(1.), 0., r).multiscatter(e, 0.7, ed);
            assert!(b.ms.unwrap().2 > 0., "r={r}: remainder clamped");
            for c in albedo(&b, v).array() {
                assert!((c - 1.).abs() < 1e-3, "r={r}: {c}");
            }
        }
    }
    // The same furnace with the shared table, at grid nodes so only the
    // table's own integration error remains.
    #[test]
    fn multiscatter_lut_furnace() {
        for (r, j) in [(0.5, 12.), (1., 16.), (0.75, 8.), (0.25, 14.)] {
            let mu: f64 = (j / 16f64).powi(2);
            let v = V((1. - mu * mu).sqrt(), 0., mu);
            let (e, eavg, ed) = br::ggx_energy::lookup(r, mu);
            for m in [0., 1.] {
                let b = Bsdf::new(V::splat(1.), m, r).multiscatter(e, eavg, ed);
                for c in albedo(&b, v).array() {
                    assert!((c - 1.).abs() < 0.01, "m={m} r={r} mu={mu}: {c}");
                }
            }
        }
    }
    #[test]
    fn multiscatter_colored_compensation() {
        let base = V(0.9, 0.5, 0.1);
        let (e, eavg, ed) = (0.6, 0.7, 0.09);
        let ms = Bsdf::new(base, 0.3, 0.7).multiscatter(e, eavg, ed);
        let (cm, cd, rest) = ms.ms.unwrap();
        let fd = DIELECTRIC_FAVG;
        let want = 1. + (1. - e) / e * fd * eavg / (1. - fd * (1. - eavg));
        assert!((cd - want).abs() < 1e-12);
        assert!((rest - (1. - ed * cd)).abs() < 1e-12);
        for (c, b) in cm.array().into_iter().zip(base.array()) {
            let f = b + (1. - b) / 21.;
            let want = 1. + (1. - e) / e * f * eavg / (1. - f * (1. - eavg));
            assert!((c - want).abs() < 1e-12);
        }
        assert!(cm.0 > cm.1 && cm.1 > cm.2 && cm.2 > cd && cd > 1.);
        // E = 1 means no missing energy: the lobe is plain height-correlated.
        let one = Bsdf::new(base, 0.3, 0.7).multiscatter(1., eavg, ed);
        assert_eq!(one.ms, Some((V::splat(1.), 1., 1. - ed)));
        let (v, l) = (V(0.3, 0.1, 0.95).unit(), V(-0.5, 0.2, 0.84).unit());
        let (fs, ps) = Bsdf::new(base, 0.3, 0.7).eval(N, v, l);
        let (f1, p1) = one.eval(N, v, l);
        let (fm, pm) = ms.eval(N, v, l);
        assert_eq!(ps, p1);
        assert_eq!(ps, pm);
        assert!(fm.0 > f1.0 && (f1 - fs).length() > 0.);
        // Grazing view contributes no specular, only the diffuse remainder.
        let g = V(1., 0., 0.);
        let (fg, _) = ms.eval(N, g, l);
        let diffuse = base * ((1. - 0.3) * rest * FRAC_1_PI);
        assert!((fg - diffuse).length() < 1e-12);
    }
    #[test]
    fn multiscatter_sampling_is_unbiased() {
        for (m, r, theta) in [(0., 0.5, 0.3f64), (1., 0.3, 1.0), (0.4, 0.8, 1.3)] {
            let v = V(theta.sin(), 0., theta.cos());
            let b = Bsdf::new(V(0.9, 0.5, 0.2), m, r).multiscatter(0.8, 0.75, 0.04);
            let n = 200_000;
            let mut is = V::ZERO;
            for i in 1..=n {
                if let Some((_, w, _)) = b.sample(N, v, halton(i, 2), halton(i, 3), hemi) {
                    is = is + w;
                }
            }
            let is = is * (n as f64).recip();
            let brute = albedo(&b, v);
            for (a, b) in is.array().into_iter().zip(brute.array()) {
                assert!((a - b).abs() < 0.01, "m={m} r={r}: {a} vs {b}");
            }
        }
    }
    #[test]
    fn dielectric_diffuse_and_reciprocity() {
        let b = Bsdf::new(V(0.8, 0.8, 0.8), 0., 1.);
        let (v, l) = (V(0.3, 0.1, 0.95).unit(), V(-0.5, 0.2, 0.84).unit());
        let (f1, _) = b.eval(N, v, l);
        let (f2, _) = b.eval(N, l, v);
        assert!((f1 - f2).length() < 1e-12);
        assert_eq!(b.eval(N, v, V(0., 0.6, -0.8)).0, V::ZERO);
        let metal = Bsdf::new(V(0.8, 0.8, 0.8), 1., 0.5);
        let (f, _) = metal.eval(N, N, N);
        // At n = v = l the visibility is 1/(2·(1 + 1)) = 1/4 for any roughness.
        let d = metal.ndf(1.) * 0.25;
        assert!((f.0 - 0.8 * d).abs() < 1e-12);
    }
}
