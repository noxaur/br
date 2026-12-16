//! Homogeneous box media: clipping, Beer-Lambert transmittance, the Draine phase function and
//! the distance sampling of direct single scattering. The CPU renderer uses these in f64; the
//! devices implement the same formulas in f32 (see `~/.cache/br-haze-contract.txt`, v1).
use crate::{MAX_MEDIA, Medium, Vec3 as V};
use std::f64::consts::PI;

/// Below this optical depth a medium's free-flight density is treated as uniform over its chord.
const THIN: f64 = 1e-6;

impl Medium {
    /// The part of [t0, t1] where o + t d lies in the closed box, if it has positive length.
    /// t1 may be infinite; d need not be normalised.
    pub fn clip(&self, o: V, d: V, t0: f64, t1: f64) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (t0, t1);
        let (o, d, min, max) = (o.array(), d.array(), self.min.array(), self.max.array());
        for k in 0..3 {
            if d[k] == 0. {
                if o[k] < min[k] || o[k] > max[k] {
                    return None;
                }
                continue;
            }
            let (a, b) = ((min[k] - o[k]) / d[k], (max[k] - o[k]) / d[k]);
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
        }
        (lo < hi).then_some((lo, hi))
    }
    pub fn extinction(&self) -> V {
        self.scatter + self.absorb
    }
    /// Draine phase function, normalised over the sphere; Henyey-Greenstein when alpha = 0.
    /// mu is the cosine between the incident direction of travel and the scattered one:
    /// dot(ray direction, direction to the light) for light reaching the eye along the ray.
    pub fn phase(&self, mu: f64) -> f64 {
        let (g, a) = (self.g, self.alpha);
        let hg = (1. - g * g) / (4. * PI * (1. + g * g - 2. * g * mu).powf(1.5));
        hg * (1. + a * mu * mu) / (1. + a * (1. + 2. * g * g) / 3.)
    }
}

/// Beer-Lambert transmittance along o + t d for t in [0, t1]: every medium adds its
/// extinction times its clipped length. d must be unit length; t1 may be infinite.
pub fn transmittance(media: &[Medium], o: V, d: V, t1: f64) -> V {
    let mut tau = V::ZERO;
    for m in media {
        if let Some((a, b)) = m.clip(o, d, 0., t1) {
            tau = tau + m.extinction() * (b - a);
        }
    }
    tau.map(|x| (-x).exp())
}

/// A scattering distance chosen by [`sample`].
#[derive(Debug, Clone, Copy)]
pub struct Scatter {
    pub t: f64,
    /// Index of the medium whose scattering this sample estimates.
    pub medium: usize,
    /// Joint density of (t, medium).
    pub pdf: f64,
}

/// Chooses one scattering distance on [0, tend] for the single-scattering estimate
/// sum_i integral T(t) sigma_s,i(t) L_i(t) dt. Medium i is chosen with probability W_i / W,
/// W_i = mean(sigma_s,i) / mean(sigma_t,i) * (1 - exp(-mean(sigma_t,i) l_i)), and t within
/// its clipped interval by the truncated exponential of mean(sigma_t,i) (uniform when the
/// chord is optically thin). None when no medium on the segment scatters.
pub fn sample(media: &[Medium], o: V, d: V, tend: f64, u: f64, v: f64) -> Option<Scatter> {
    let mean = |x: V| (x.0 + x.1 + x.2) / 3.;
    let mut parts = [(0., 0., 0.); MAX_MEDIA];
    let mut total = 0.;
    for (i, m) in media.iter().enumerate() {
        let s = mean(m.scatter);
        if s <= 0. {
            continue;
        }
        let Some((a, b)) = m.clip(o, d, 0., tend) else {
            continue;
        };
        let (l, k) = (b - a, mean(m.extinction()));
        let w = if k * l < THIN {
            s * l
        } else {
            s / k * -(-k * l).exp_m1()
        };
        parts[i] = (a, b, w);
        total += w;
    }
    if !(total > 0. && total.is_finite()) {
        return None;
    }
    let mut run = 0.;
    let mut pick = None;
    for (i, &(_, _, w)) in parts[..media.len()].iter().enumerate() {
        if w > 0. {
            pick = Some(i);
            run += w;
            if u * total < run {
                break;
            }
        }
    }
    let i = pick?;
    let (a, b, w) = parts[i];
    let (l, k) = (b - a, mean(media[i].extinction()));
    let (t, q) = if k * l < THIN {
        (a + v * l, 1. / l)
    } else {
        let e = (-k * l).exp_m1();
        let t = (a - (v * e).ln_1p() / k).clamp(a, b);
        (t, k * (-k * (t - a)).exp() / -e)
    };
    Some(Scatter {
        t,
        medium: i,
        pdf: w / total * q,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn medium(
        min: [f64; 3],
        max: [f64; 3],
        s: [f64; 3],
        a: [f64; 3],
        g: f64,
        alpha: f64,
    ) -> Medium {
        Medium {
            min: V(min[0], min[1], min[2]),
            max: V(max[0], max[1], max[2]),
            scatter: V(s[0], s[1], s[2]),
            absorb: V(a[0], a[1], a[2]),
            g,
            alpha,
        }
    }
    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-300)
    }

    #[test]
    fn clip_handles_inside_axis_parallel_and_escape() {
        let m = medium([-1., -1., -1.], [1., 1., 1.], [1.; 3], [0.; 3], 0., 0.);
        // Origin inside: the chord starts at 0.
        assert_eq!(
            m.clip(V::ZERO, V(1., 0., 0.), 0., f64::INFINITY),
            Some((0., 1.))
        );
        // From outside along an axis, ending inside at a surface hit.
        assert_eq!(
            m.clip(V(-3., 0., 0.), V(1., 0., 0.), 0., 2.5),
            Some((2., 2.5))
        );
        // Parallel to a slab and outside it: empty, without NaN.
        assert_eq!(
            m.clip(V(-3., 2., 0.), V(1., 0., 0.), 0., f64::INFINITY),
            None
        );
        // Grazing the closed face counts as inside but has zero width elsewhere.
        assert_eq!(
            m.clip(V(-3., 1., 0.), V(1., 0., 0.), 0., f64::INFINITY),
            Some((2., 4.))
        );
        // Behind the origin and beyond a hit.
        assert_eq!(
            m.clip(V(3., 0., 0.), V(1., 0., 0.), 0., f64::INFINITY),
            None
        );
        assert_eq!(m.clip(V(-3., 0., 0.), V(1., 0., 0.), 0., 1.), None);
    }

    #[test]
    fn transmittance_is_beer_lambert_and_overlaps_add() {
        // The reference overlap case: A only tau .8, A + B partial overlap tau 2.8.
        let a = medium(
            [-0.5, -5., -5.],
            [0.5, 5., 5.],
            [0.4, 0.4, 0.4],
            [0.4, 0.4, 0.4],
            0.,
            0.,
        );
        let b = medium(
            [0., -5., -5.],
            [1., 5., 5.],
            [1., 1., 1.],
            [1., 1., 1.],
            0.3,
            0.,
        );
        let (o, d) = (V(-4., 0., 0.), V(1., 0., 0.));
        let t = transmittance(&[a], o, d, f64::INFINITY);
        assert!(close(t.0, (-0.8f64).exp(), 1e-12));
        let t = transmittance(&[a, b], o, d, f64::INFINITY);
        assert!(close(t.0, (-2.8f64).exp(), 1e-12));
        // Camera inside, coloured extinction (Liberty Prime's nave), stopped by a surface.
        let air = [0.004704, 0.008172, 0.01056];
        let nave = medium(
            [-13., 0.49, -6.27999973],
            [13., 15.29, 22.72],
            air,
            [0.; 3],
            0.31,
            0.61,
        );
        let t = transmittance(&[nave], V(0., 1., 0.), V(0., 1., 0.), 10.);
        for (c, s) in t.array().into_iter().zip(air) {
            assert!(close(c, (-10. * s).exp(), 1e-12));
        }
        assert_eq!(transmittance(&[], o, d, 1.), V(1., 1., 1.));
    }

    #[test]
    fn phase_is_normalised_and_matches_draine_moments() {
        let n = 200_000;
        for (g, alpha, mean) in [
            (0., 0., 0.),
            (0.31, 0., 0.31),
            (-0.6, 0., -0.6),
            (0.31, 0.61, 0.346687),
        ] {
            let m = medium([0.; 3], [1.; 3], [1.; 3], [0.; 3], g, alpha);
            let (mut sum, mut first) = (0., 0.);
            for j in 0..n {
                let mu = -1. + (j as f64 + 0.5) * 2. / n as f64;
                let p = m.phase(mu) * 2. * PI * 2. / n as f64;
                sum += p;
                first += p * mu;
            }
            assert!(close(sum, 1., 1e-6), "{g} {alpha} {sum}");
            assert!((first - mean).abs() < 1e-5, "{g} {alpha} {first}");
        }
        // Cycles phase_draine at mu = cos(150 deg): ~/.cache/br-haze-graphs/notes.txt.
        let m = medium([0.; 3], [1.; 3], [1.; 3], [0.; 3], 0.31, 0.61);
        assert!(close(m.phase((150f64).to_radians().cos()), 0.04044, 1e-3));
    }

    /// Mean of the estimator T(t) sigma_s,i f_i(t) / pdf over a stratified grid of (u, v),
    /// against midpoint quadrature of sum_i integral T sigma_s,i f_i dt.
    #[test]
    fn single_scatter_estimator_is_unbiased() {
        let media = [
            medium(
                [-2., -1., -1.],
                [1., 1., 1.],
                [0.3, 0.5, 0.7],
                [0.1, 0., 0.2],
                0.31,
                0.61,
            ),
            medium(
                [0., -1., -1.],
                [3., 1., 1.],
                [2., 0., 1.],
                [0., 0., 0.],
                -0.4,
                0.,
            ),
            // Optically thin and absorbing only: never chosen, still attenuates.
            medium(
                [-0.5, -1., -1.],
                [0.5, 1., 1.],
                [0.; 3],
                [0.5, 0.5, 0.5],
                0.,
                0.,
            ),
            medium([2.5, -1., -1.], [2.6, 1., 1.], [1e-9; 3], [0.; 3], 0., 0.),
        ];
        let (o, d, tend) = (V(-4., 0.2, 0.), V(1., 0., 0.), 6.4);
        let light = V(0.5, 1.5, 0.3);
        // In-scattered radiance shape for medium i at x: phase * 1/r^2.
        let f = |i: usize, t: f64| {
            let x = o + d * t;
            let w = light - x;
            let r2 = w.dot(w);
            media[i].scatter * (media[i].phase(d.dot(w * r2.sqrt().recip())) / r2)
        };
        let n = 1 << 21;
        let mut exact = V::ZERO;
        for j in 0..n {
            let t = (j as f64 + 0.5) * tend / n as f64;
            let x = o + d * t;
            for (i, m) in media.iter().enumerate() {
                let inside =
                    (0..3).all(|k| (m.min.array()[k]..=m.max.array()[k]).contains(&x.array()[k]));
                if inside {
                    exact = exact + transmittance(&media, o, d, t) * f(i, t) * (tend / n as f64);
                }
            }
        }
        let side = 1024;
        let mut sum = V::ZERO;
        for a in 0..side {
            for b in 0..side {
                let (u, v) = (
                    (a as f64 + 0.5) / side as f64,
                    (b as f64 + 0.5) / side as f64,
                );
                let s = sample(&media, o, d, tend, u, v).unwrap();
                assert!(s.t >= 0. && s.t <= tend && s.pdf > 0.);
                sum = sum + transmittance(&media, o, d, s.t) * f(s.medium, s.t) * (1. / s.pdf);
            }
        }
        let mean = sum * (1. / (side * side) as f64);
        for (m, e) in mean.array().into_iter().zip(exact.array()) {
            assert!(close(m, e, 2e-3), "{mean:?} {exact:?}");
        }
        // Nothing scatters on a segment that misses every scattering medium.
        assert!(sample(&media, V(-4., 5., 0.), d, f64::INFINITY, 0.5, 0.5).is_none());
        assert!(sample(&media[2..3], o, d, tend, 0.5, 0.5).is_none());
    }
}
