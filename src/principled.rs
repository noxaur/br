//! Single-scatter isotropic GGX with a metallic blend. Specular uses Schlick
//! with F0 = mix(0.04, base, metallic). Diffuse uses the dielectric Fresnel
//! F0 = 0.04, independent of metallic: (1 − m)·base·(1 − F_d)/π.
//! Shading cosines use the shading normal n. Smith G1 is folded into a
//! visibility term, G/(4·|n·v|·|n·l|), whose denominators stay positive.
//! Multiscatter switches to height-correlated Smith, matching the energy
//! LUT, and scales each specular lobe's Fresnel by a Kulla–Conty style
//! compensation C(F_avg) = 1 + (1 − E)/E · F_avg·E_avg/(1 − F_avg(1 − E_avg)).
//! Like Cycles' layering, its diffuse lobe then sits under the compensated
//! dielectric albedo: 1 − F_d becomes clamp(1 − (0.04·E + 0.96·E1)·C_d, 0, 1)
//! per hit, with E1 the albedo weighted by Schlick's (1 − v·h)⁵.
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
/// Cosine-weighted average of Schlick Fresnel with F0 = 0.04.
const DIELECTRIC_FAVG: f64 = 0.04 + 0.96 / 21.;
fn schlick(vh: f64) -> f64 {
    (1. - vh.clamp(0., 1.)).powi(5)
}
fn lambda(a2: f64, c: f64) -> f64 {
    let c = c.max(0.);
    c + (a2 + (1. - a2) * c * c).sqrt()
}
impl Bsdf {
    pub fn new(base: V, metallic: f64, roughness: f64) -> Self {
        let alpha = (roughness * roughness).max(0.01);
        Self {
            base,
            metallic,
            a2: alpha * alpha,
            ms: None,
        }
    }
    /// Enables multiscatter with the GGX directional albedo `e` at the view
    /// angle, the cosine-weighted average albedo `eavg` and `e1`, the
    /// directional albedo weighted by (1 − v·h)⁵.
    pub fn multiscatter(mut self, e: f64, eavg: f64, e1: f64) -> Self {
        let favg = self.base + (V::splat(1.) - self.base) * (1. / 21.);
        let cd = compensation(e, eavg, DIELECTRIC_FAVG);
        let diffuse = (1. - (0.04 * e + 0.96 * e1) * cd).clamp(0., 1.);
        self.ms = Some((favg.map(|f| compensation(e, eavg, f)), cd, diffuse));
        self
    }
    fn spec_probability(&self) -> f64 {
        0.5 + 0.5 * self.metallic
    }
    fn ndf(&self, nh: f64) -> f64 {
        let t = nh * nh * (self.a2 - 1.) + 1.;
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
        let fw = schlick(vh);
        let fresnel = match self.ms {
            None => {
                let f0 = V::splat(0.04) * (1. - self.metallic) + self.base * self.metallic;
                f0 + (V::splat(1.) - f0) * fw
            }
            Some((cm, cd, _)) => {
                let metal = self.base + (V::splat(1.) - self.base) * fw;
                let fd = 0.04 + 0.96 * fw;
                metal * cm * self.metallic + V::splat(fd * cd * (1. - self.metallic))
            }
        };
        let (d, spec_pdf) = if nh > 0. && vh > 0. {
            let d = self.ndf(nh);
            (d, d * nh / (4. * vh))
        } else {
            (0., 0.)
        };
        let vis = match self.ms {
            None => (lambda(self.a2, nv) * lambda(self.a2, nl)).recip(),
            Some(_) if nv <= 0. => 0.,
            Some(_) => {
                let a2 = self.a2;
                let gv = nl * (a2 + (1. - a2) * nv * nv).sqrt();
                let gl = nv * (a2 + (1. - a2) * nl * nl).sqrt();
                0.5 / (gv + gl)
            }
        };
        let rest = match self.ms {
            None => 1. - (0.04 + 0.96 * fw),
            Some((_, _, rest)) => rest,
        };
        let diffuse = (1. - self.metallic) * rest * FRAC_1_PI;
        let f = self.base * diffuse + fresnel * (d * vis);
        let p = self.spec_probability();
        (f, p * spec_pdf + (1. - p) * nl * FRAC_1_PI)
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
    // up exactly what the compensated dielectric lobe leaves. E and E1 come
    // from the uncompensated white and black metal lobes (Schlick F = 1 and
    // F = (1 − v·h)⁵) under the same quadrature.
    #[test]
    fn multiscatter_white_dielectric_furnace() {
        for (r, theta) in [(0.5, 0.3f64), (0.8, 1.0), (1., 0.6), (0.2, 1.2)] {
            let v = V(theta.sin(), 0., theta.cos());
            let metal = |c| Bsdf::new(V::splat(c), 1., r).multiscatter(1., 0.7, 0.);
            let (e, e1) = (albedo(&metal(1.), v).0, albedo(&metal(0.), v).0);
            let b = Bsdf::new(V::splat(1.), 0., r).multiscatter(e, 0.7, e1);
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
            let (e, eavg, e1) = br::ggx_energy::lookup(r, mu);
            for m in [0., 1.] {
                let b = Bsdf::new(V::splat(1.), m, r).multiscatter(e, eavg, e1);
                for c in albedo(&b, v).array() {
                    assert!((c - 1.).abs() < 0.01, "m={m} r={r} mu={mu}: {c}");
                }
            }
        }
    }
    #[test]
    fn multiscatter_colored_compensation() {
        let base = V(0.9, 0.5, 0.1);
        let (e, eavg, e1) = (0.6, 0.7, 0.05);
        let ms = Bsdf::new(base, 0.3, 0.7).multiscatter(e, eavg, e1);
        let (cm, cd, rest) = ms.ms.unwrap();
        let fd = 0.04 + 0.96 / 21.;
        let want = 1. + (1. - e) / e * fd * eavg / (1. - fd * (1. - eavg));
        assert!((cd - want).abs() < 1e-12);
        assert!((rest - (1. - (0.04 * e + 0.96 * e1) * cd)).abs() < 1e-12);
        for (c, b) in cm.array().into_iter().zip(base.array()) {
            let f = b + (1. - b) / 21.;
            let want = 1. + (1. - e) / e * f * eavg / (1. - f * (1. - eavg));
            assert!((c - want).abs() < 1e-12);
        }
        assert!(cm.0 > cm.1 && cm.1 > cm.2 && cm.2 > cd && cd > 1.);
        // E = 1 means no missing energy: the lobe is plain height-correlated.
        let one = Bsdf::new(base, 0.3, 0.7).multiscatter(1., eavg, e1);
        assert_eq!(one.ms, Some((V::splat(1.), 1., 1. - (0.04 + 0.96 * e1))));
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
        let d = metal.ndf(1.) * (lambda(metal.a2, 1.) * lambda(metal.a2, 1.)).recip();
        assert!((f.0 - 0.8 * d).abs() < 1e-12);
    }
}
