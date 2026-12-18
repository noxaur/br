"""Generate src/materials/ggx_energy.rs, the unit-Fresnel GGX directional albedo table.

  python3 tools/ggx_energy.py [--check]

E(alpha, mu) is the hemispherical integral of the isotropic GGX microfacet BRDF with F = 1 and Cycles'
height-correlated Smith G2 = 1 / (1 + lambdaV + lambdaL), for mu = NdotV. Eavg = 2 * integral E(mu) mu dmu.
ED is the same integral weighted by the exact unpolarized Fresnel reflectance F(VdotH) of a dielectric with
IOR 1.5, the default Principled dielectric; FAVG = 2 * integral F(mu) mu dmu is its hemispherical average.
Grid: roughness r = i / 16 with alpha = max(0.01, r^2), and sqrt(mu) = j / 16.

The integral runs over half vectors h = (theta, phi) with u = tan^2(theta) / (alpha^2 + tan^2(theta)), the GGX
CDF, so D cos(theta) dw = du dphi / 2pi. The reflected direction stays above the horizon exactly for
|phi| < phiMax(theta), which is known in closed form, so both nested integrals are over smooth integrands
with endpoint singularities only, which tanh-sinh quadrature handles. G2 / mu is evaluated in a form that
stays finite at mu = 0, giving the grazing row as a true limit. --check reports convergence and compares a
few entries with 1 - ln 2 (r = 1, mu = 1) and a seeded VNDF Monte Carlo estimate.
"""
import math
from pathlib import Path
import sys

import numpy as np

N = 17
ETA = 1.5


def fresnel(c):
    # Exact dielectric reflectance at cosine c, from outside a medium of relative IOR ETA.
    c = np.clip(c, 0.0, 1.0)
    g = np.sqrt(ETA * ETA - 1 + c * c)
    a, b = (g - c) / (g + c), (c * (g + c) - 1) / (c * (g - c) + 1)
    return 0.5 * a * a * (1 + b * b)


def favg(nodes=64):
    x, w = np.polynomial.legendre.leggauss(nodes)
    mu = 0.5 * (x + 1)
    return float(np.sum(w * fresnel(mu) * mu))
OUT = Path(__file__).resolve().parents[1] / "src" / "materials" / "ggx_energy.rs"


def tanh_sinh(level):
    # Nodes and weights on (0, 1), with the distance to 1 kept exact so endpoint singularities resolve.
    h = 2.0**-level
    t = np.arange(-int(4.0 / h), int(4.0 / h) + 1) * h
    s = 0.5 * math.pi * np.sinh(t)
    x, far = 0.5 * (1 + np.tanh(s)), 0.5 * (1 - np.tanh(s))
    w = h * 0.25 * math.pi * np.cosh(t) / np.cosh(s) ** 2
    keep = (x > 0) & (far > 0) & (w > 0)
    return x[keep], far[keep], w[keep]


def albedo(alpha, mu, level=6):
    a2, s = alpha * alpha, math.sqrt(max(0.0, 1 - mu * mu))
    mu_lv = a2 * s * s / (2 * (math.sqrt(mu * mu + a2 * s * s) + mu))  # mu * lambdaV, finite at mu = 0
    th1 = 0.5 * math.atan2(mu, s)
    cdf = lambda th: math.sin(th) ** 2 / (a2 * math.cos(th) ** 2 + math.sin(th) ** 2)
    x, far, w = tanh_sinh(level)
    total = np.zeros(2)
    for lo, hi in ((0.0, cdf(th1)), (cdf(th1), cdf(0.5 * math.pi - th1))):
        if hi <= lo:
            continue
        u, w_u = lo + (hi - lo) * x, (hi - lo) * w
        one_u = np.where(x < 0.5, 1 - u, (1 - hi) + (hi - lo) * far)
        q = one_u + a2 * u
        cos, sin = np.sqrt(one_u / q), np.sqrt(a2 * u / q)
        # Reflection stays above the horizon for cos(phi) > -mu cos(2 theta) / (s sin(2 theta)).
        num, den = -mu * (cos * cos - sin * sin), s * 2 * sin * cos
        phi_max = np.where(num <= -den, math.pi, np.where(num >= den, 0.0,
                           np.arccos(np.clip(num / np.where(den > 0, den, 1), -1, 1))))
        phi = phi_max[:, None] * x[None, :]
        vh = s * sin[:, None] * np.cos(phi) + mu * cos[:, None]
        c = np.maximum(2 * vh * cos[:, None] - mu, 1e-300)
        mu_ll = mu * a2 * (1 - c * c) / (2 * c * (np.sqrt(c * c + a2 * (1 - c * c)) + c))
        f = vh / (cos[:, None] * (mu + mu_lv + mu_ll))
        total += [np.sum(w_u * phi_max * (g @ w)) for g in (f, f * fresnel(vh))]
    return total / math.pi


def table(level=6, nodes=48):
    gx, gw = np.polynomial.legendre.leggauss(nodes)
    gx, gw = 0.5 * (gx + 1), 0.5 * gw
    e, avg = np.zeros((N, N, 2)), np.zeros(N)
    for i in range(N):
        alpha = max(0.01, (i / (N - 1)) ** 2)
        e[i] = [albedo(alpha, (j / (N - 1)) ** 2, level) for j in range(N)]
        # Eavg = 2 integral E mu dmu = 4 integral E(x^2) x^3 dx with x = sqrt(mu).
        avg[i] = 4 * sum(wk * albedo(alpha, xk * xk, level)[0] * xk**3 for xk, wk in zip(gx, gw))
    return e, avg


def vndf_mc(alpha, mu, n=1 << 22, seed=1):
    # Independent estimate: Heitz 2018 visible-normal sampling, E = mean(G2 / G1(V)).
    rng = np.random.default_rng(seed)
    v = np.array([math.sqrt(1 - mu * mu), 0.0, mu])
    vh = np.array([alpha * v[0], 0.0, v[2]]) / math.hypot(alpha * v[0], v[2])
    t1 = np.array([0.0, 1.0, 0.0]) if vh[2] > 0.9999 else np.cross([0, 0, 1], vh) / np.hypot(vh[0], vh[1])
    t2 = np.cross(vh, t1)
    u1, u2 = rng.random(n), rng.random(n)
    r, ph = np.sqrt(u1), 2 * math.pi * u2
    p1, p2 = r * np.cos(ph), r * np.sin(ph)
    p2 = (1 - 0.5 * (1 + vh[2])) * np.sqrt(1 - p1 * p1) + 0.5 * (1 + vh[2]) * p2
    p3 = np.sqrt(np.maximum(0, 1 - p1 * p1 - p2 * p2))
    nh = p1[:, None] * t1 + p2[:, None] * t2 + p3[:, None] * vh
    h = np.stack([alpha * nh[:, 0], alpha * nh[:, 1], np.maximum(1e-7, nh[:, 2])], 1)
    h /= np.linalg.norm(h, axis=1)[:, None]
    nl = 2 * (h @ v) * h[:, 2] - mu
    lam = lambda c: 0.5 * (np.sqrt(1 + alpha**2 * (1 - c * c) / (c * c)) - 1)
    lv = lam(mu)
    g = np.where(nl > 0, (1 + lv) / (1 + lv + lam(np.maximum(nl, 1e-12))), 0.0)
    g = np.stack([g, g * fresnel(np.abs(h @ v))])
    return g.mean(1), g.std(1) / math.sqrt(n)


def rust(e, avg):
    lit = lambda v: (np.format_float_positional if v == 0 or v >= 1e-3 else np.format_float_scientific)(
        np.float32(v), unique=True, trim="0")
    wrap = lambda vs: "\n".join("    " + " ".join(lit(v) + "," for v in vs[k:k + 6]) for k in (0, 6, 12))
    rows = lambda k: "\n".join(wrap(row[:, k]) for row in e)
    return f"""//! Isotropic GGX directional albedo with Cycles' height-correlated Smith G2: unit Fresnel (E), its
//! cosine-weighted average (Eavg) and the exact Fresnel term of an IOR 1.5 dielectric (ED), the default
//! Principled dielectric layer. DIELECTRIC_FAVG is that Fresnel term's cosine-weighted hemispherical average.
//! Generated by tools/ggx_energy.py; do not edit.

/// Grid size per axis: roughness r = i / 16 (alpha = max(0.01, r^2)) and sqrt(NdotV) = j / 16.
pub const SIZE: usize = {N};

#[rustfmt::skip]
const E: [f32; SIZE * SIZE] = [
{rows(0)}
];

#[rustfmt::skip]
const ED: [f32; SIZE * SIZE] = [
{rows(1)}
];

#[rustfmt::skip]
const E_AVG: [f32; SIZE] = [
{wrap(avg)}
];

/// Cosine-weighted hemispherical average of the exact IOR 1.5 dielectric Fresnel reflectance.
pub const DIELECTRIC_FAVG: f64 = {favg()!r};

/// Row-major by roughness index then view index: x = E(r, mu), y = Eavg(r), z = ED(r, mu), w = 0.
pub const ENERGY: [[f32; 4]; SIZE * SIZE] = {{
    let mut table = [[0.0; 4]; SIZE * SIZE];
    let mut i = 0;
    while i < table.len() {{
        table[i] = [E[i], E_AVG[i / SIZE], ED[i], 0.0];
        i += 1;
    }}
    table
}};

/// Bilinear (E, Eavg, ED) at perceptual roughness and mu = NdotV, both clamped to [0, 1].
pub fn lookup(roughness: f64, mu: f64) -> (f64, f64, f64) {{
    let last = (SIZE - 1) as f64;
    let x = roughness.clamp(0.0, 1.0) * last;
    let y = mu.clamp(0.0, 1.0).sqrt() * last;
    let (i, j) = ((x as usize).min(SIZE - 2), (y as usize).min(SIZE - 2));
    let (fx, fy) = (x - i as f64, y - j as f64);
    let at = |i: usize, j: usize, k: usize| ENERGY[i * SIZE + j][k] as f64;
    let mix = |k| {{
        let a = at(i, j, k) + (at(i, j + 1, k) - at(i, j, k)) * fy;
        let b = at(i + 1, j, k) + (at(i + 1, j + 1, k) - at(i + 1, j, k)) * fy;
        a + (b - a) * fx
    }};
    (mix(0), mix(1), mix(2))
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn known_values() {{
        let (e, _, _) = lookup(1.0, 1.0);
        assert!((e - (1.0 - 2f64.ln())).abs() < 1e-6, "{{e}}");
        // A smooth surface seen head-on reflects the normal-incidence ((1.5 - 1) / (1.5 + 1))^2 = 0.04.
        let (e, avg, ed) = lookup(0.0, 1.0);
        assert!(e > 0.999 && e <= 1.0 && avg > 0.99 && avg <= 1.0 && (ed - 0.04 * e).abs() < 1e-4);
        assert!(DIELECTRIC_FAVG > 0.04 && DIELECTRIC_FAVG < 1.0);
        let k = 8 * SIZE + 8;
        let exact = (E[k] as f64, E_AVG[8] as f64, ED[k] as f64);
        assert_eq!(lookup(0.5, 0.25), exact);
        for (i, v) in ENERGY.iter().enumerate() {{
            assert!(v[0] > 0.0 && v[0] <= 1.0 && v[1] == E_AVG[i / SIZE]);
            assert!(v[2] >= 0.0 && v[2] < v[0] && v[3] == 0.0);
        }}
    }}
}}
"""


def main():
    if "--check" not in sys.argv[1:]:
        OUT.write_text(rust(*table()))
        return
    e, avg = table()
    e2, avg2 = table(level=7, nodes=96)
    d = np.abs(e - e2).max((0, 1))
    print(f"convergence: max |dE| {d[0]:.2e}, |dED| {d[1]:.2e}, |dEavg| {np.abs(avg - avg2).max():.2e}")
    print(f"dielectric Favg {favg():.9f} (128 nodes {favg(128):.9f})")
    print(f"r=1 mu=1: {e[16, 16, 0]:.9f} vs 1-ln2 {1 - math.log(2):.9f}")
    for i, j in ((0, 16), (0, 0), (0, 1), (4, 4), (8, 8), (12, 2), (16, 0), (16, 16)):
        alpha, mu = max(0.01, (i / 16) ** 2), max(1e-6, (j / 16) ** 2)
        (mc, mc1), (sd, sd1) = vndf_mc(alpha, mu)
        print(f"r={i / 16:.4f} mu={mu:.5f}: E {e[i, j, 0]:.6f} MC {mc:.6f}+-{sd:.6f}  "
              f"ED {e[i, j, 1]:.6f} MC {mc1:.6f}+-{sd1:.6f}")
    print("Eavg:", " ".join(f"{v:.5f}" for v in avg))


if __name__ == "__main__":
    main()
