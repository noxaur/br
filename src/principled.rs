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

pub struct Bsdf {
    pub base: V,
    pub metallic: f64,
    a2: f64,
    /// Compensation of the conductor and dielectric lobes and the diffuse
    /// remainder under the dielectric when multiscatter.
    ms: Option<(V, f64, f64)>,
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
        // SCRATCH: alpha floored at f32 machine epsilon, the angular resolution of an f32 unit vector,
        // below which a lobe cannot be told from a mirror; shared by every backend (a2 = eps^2).
        let a2 = (roughness * roughness)
            .powi(2)
            .max((f32::EPSILON as f64).powi(2));
        Self {
            base,
            metallic,
            a2,
            ms: None,
        }
    }
    /// Sets the layer energy from the GGX directional albedo `e` at the view
    /// angle, the cosine-weighted average albedo `eavg` and `ed`, the
    /// directional albedo weighted by the dielectric Fresnel F_d(v·h).
    /// `e` = 1 is single scattering: no compensation, diffuse 1 − `ed`, where
    /// the caller passes E_D/E as `ed`.
    pub fn multiscatter(mut self, e: f64, eavg: f64, ed: f64) -> Self {
        let favg = self.base + (V::splat(1.) - self.base) * (1. / 21.);
        let cd = compensation(e, eavg, DIELECTRIC_FAVG);
        let diffuse = (1. - ed * cd).clamp(0., 1.);
        self.ms = Some((favg.map(|f| compensation(e, eavg, f)), cd, diffuse));
        self
    }
    fn spec_probability(&self) -> f64 {
        0.5 + 0.5 * self.metallic
    }
    /// Only lobes narrowed by removing the old alpha floor need the sharp path.
    pub fn sharp(&self) -> bool {
        self.a2 < 0.0001
    }
    /// GGX D from n.h and s2 = |n x h|^2: nh^2 (a2 - 1) + 1 = nh^2 a2 + s2 without the
    /// cancellation of 1 - nh^2 in narrow lobes.
    fn ndf(&self, nh: f64, s2: f64) -> f64 {
        let t = if self.sharp() {
            nh * nh * self.a2 + s2
        } else {
            nh * nh * (self.a2 - 1.) + 1.
        };
        self.a2 / (PI * t * t)
    }
    /// BRDF value f(v, l) and the mixture PDF of sampling l. Zero for
    /// directions below n or a degenerate half vector.
    pub fn eval(&self, n: V, v: V, l: V) -> (V, f64) {
        let nl = n.dot(l);
        let h = v + l;
        let hl = h.dot(h);
        if nl <= 0. || hl <= 1e-24 || !hl.is_finite() {
            return (V::ZERO, 0.);
        }
        let h = h * hl.sqrt().recip();
        let nv = n.dot(v).max(0.);
        let (nh, vh) = (n.dot(h), v.dot(h));
        let metal = self.base + (V::splat(1.) - self.base) * schlick(vh);
        let fd = dielectric(vh);
        let fresnel = match self.ms {
            None => metal * self.metallic + V::splat(fd * (1. - self.metallic)),
            Some((cm, cd, _)) => {
                metal * cm * self.metallic + V::splat(fd * cd * (1. - self.metallic))
            }
        };
        let (d, spec_pdf) = if nh > 0. && vh > 0. {
            let c = n.cross(h);
            let d = self.ndf(nh, c.dot(c));
            (d, d * nh / (4. * vh))
        } else {
            (0., 0.)
        };
        let vis = if nv <= 0. {
            0.
        } else {
            let a2 = self.a2;
            let gv = nl * (a2 + (1. - a2) * nv * nv).sqrt();
            let gl = nv * (a2 + (1. - a2) * nl * nl).sqrt();
            0.5 / (gv + gl)
        };
        let rest = match self.ms {
            None => 1. - fd,
            Some((_, _, rest)) => rest,
        };
        let diffuse = (1. - self.metallic) * rest * FRAC_1_PI;
        let f = self.base * diffuse + fresnel * (d * vis);
        let p = self.spec_probability();
        (f, p * spec_pdf + (1. - p) * nl * FRAC_1_PI)
    }
    /// Upper bound of `vndf_pdf` over all l at view cosine nv > 0: D peaks at
    /// h = n with 1 / (pi a2), so G1 D / (4 nv) <= 1 / (2 pi a2 (nv + lambda)).
    pub fn vndf_pdf_max(&self, nv: f64) -> f64 {
        let a2 = self.a2;
        (2. * PI * a2 * (nv + (a2 + (1. - a2) * nv * nv).sqrt())).recip()
    }
    /// Solid-angle density of l under spec-only GGX VNDF sampling of the view
    /// direction v (Heitz 2018) reflected about h: G1(v) D(h) / (4 n·v). Zero
    /// where VNDF never samples (n·v ≤ 0, n·h ≤ 0, v·h ≤ 0).
    pub fn vndf_pdf(&self, n: V, v: V, l: V) -> f64 {
        let nv = n.dot(v);
        let h = v + l;
        let hl = h.dot(h);
        if nv <= 0. || hl <= 1e-24 || !hl.is_finite() {
            return 0.;
        }
        let h = h * hl.sqrt().recip();
        let (nh, vh) = (n.dot(h), v.dot(h));
        if nh <= 0. || vh <= 0. {
            return 0.;
        }
        let a2 = self.a2;
        let c = n.cross(h);
        self.ndf(nh, c.dot(c)) * 0.5 / (nv + (a2 + (1. - a2) * nv * nv).sqrt())
    }
    /// Spec-only GGX VNDF sample: u1 the azimuth, u2 the squared radius of the
    /// projected-disk point. Returns l = reflect(v, h), possibly below n.
    pub fn sample_vndf(&self, n: V, v: V, u1: f64, u2: f64) -> Option<V> {
        let axis = if n.0.abs() > 0.5 {
            V(0., 1., 0.)
        } else {
            V(1., 0., 0.)
        };
        let tx = axis.cross(n).unit();
        let ty = n.cross(tx);
        let vz = v.dot(n);
        if vz <= 0. {
            return None;
        }
        let a = self.a2.sqrt();
        let vh = V(a * v.dot(tx), a * v.dot(ty), vz).unit();
        let lensq = vh.0 * vh.0 + vh.1 * vh.1;
        let t1 = if lensq > 0. {
            V(-vh.1, vh.0, 0.) * lensq.sqrt().recip()
        } else {
            V(1., 0., 0.)
        };
        let t2 = vh.cross(t1);
        let r = u2.sqrt();
        let phi = TAU * u1;
        let p1 = r * phi.cos();
        let s = 0.5 * (1. + vh.2);
        let p2 = (1. - s) * (1. - p1 * p1).max(0.).sqrt() + s * (r * phi.sin());
        let nh = t1 * p1 + t2 * p2 + vh * (1. - p1 * p1 - p2 * p2).max(0.).sqrt();
        let hl = V(a * nh.0, a * nh.1, nh.2.max(0.)).unit();
        let h = tx * hl.0 + ty * hl.1 + n * hl.2;
        let vdh = v.dot(h);
        (vdh > 0. && h.dot(h) > 0.).then(|| h * (2. * vdh) - v)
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
    pub fn sample_lobe(
        &self,
        n: V,
        v: V,
        u1: f64,
        u2: f64,
        frame: impl Fn(V, f64, f64) -> V,
    ) -> Option<(V, V, f64, bool)> {
        let p = self.spec_probability();
        let diffuse = u1 >= p;
        let l = if !diffuse {
            let phi = u1 / p;
            let sin2 = self.a2 * u2 / (1. + (self.a2 - 1.) * u2);
            let h = frame(n, phi * TAU, sin2.clamp(0., 1.));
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
        let d = metal.ndf(1., 0.) * 0.25;
        assert!((f.0 - 0.8 * d).abs() < 1e-12);
    }
}
