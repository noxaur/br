//! Single-scatter isotropic GGX with a metallic blend. Specular uses Schlick
//! with F0 = mix(0.04, base, metallic). Diffuse uses the dielectric Fresnel
//! F0 = 0.04, independent of metallic: (1 − m)·base·(1 − F_d)/π.
//! Shading cosines use the shading normal n. Smith G1 is folded into a
//! visibility term, G/(4·|n·v|·|n·l|), whose denominators stay positive.
use br::Vec3 as V;
use std::f64::consts::{FRAC_1_PI, PI, TAU};

pub struct Bsdf {
    pub base: V,
    pub metallic: f64,
    a2: f64,
}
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
        }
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
        let f0 = V::splat(0.04) * (1. - self.metallic) + self.base * self.metallic;
        let fresnel = f0 + (V::splat(1.) - f0) * fw;
        let (d, spec_pdf) = if nh > 0. && vh > 0. {
            let d = self.ndf(nh);
            (d, d * nh / (4. * vh))
        } else {
            (0., 0.)
        };
        let vis = (lambda(self.a2, nv) * lambda(self.a2, nl)).recip();
        let diffuse = (1. - self.metallic) * (1. - (0.04 + 0.96 * fw)) * FRAC_1_PI;
        let f = self.base * diffuse + fresnel * (d * vis);
        let p = self.spec_probability();
        (f, p * spec_pdf + (1. - p) * nl * FRAC_1_PI)
    }
    /// Samples l from the mixture. The first uniform picks the lobe and is
    /// remapped to the azimuth; the second picks the GGX half-vector polar
    /// angle or the cosine-weighted radius. Returns l and f·cos/pdf.
    pub fn sample(
        &self,
        n: V,
        v: V,
        u1: f64,
        u2: f64,
        frame: impl Fn(V, f64, f64) -> V,
    ) -> Option<(V, V)> {
        let p = self.spec_probability();
        let l = if u1 < p {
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
        (pdf > 0. && w.array().into_iter().all(f64::is_finite)).then_some((l, w))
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
                if let Some((_, w)) = b.sample(N, v, u1, u2, hemi) {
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
