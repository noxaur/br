// SPDX-License-Identifier: Apache-2.0
// Adapted from Cycles bsdf_principled_hair_huang.h, copyright 2023 Blender Foundation.
//! Huang microfacet hair in the frame (across, tangent, towards viewer).
use super::{Hair, PI, TAU, V, cos_from_sin, fresnel, longitudinal};
fn radial(a: f64) -> V {
    V(a.sin(), 0., a.cos())
}
fn tilt(n: V, a: f64) -> V {
    n * a.cos() + V(0., a.sin(), 0.)
}
fn lambda(a: f64, c: f64) -> f64 {
    ((1. + a * a * (1. / (c * c).max(1e-16) - 1.)).sqrt() - 1.) * 0.5
}
fn go(a: f64, i: f64, o: f64) -> f64 {
    let l = 1. + lambda(a, i);
    l / (l + lambda(a, o))
}
fn dg(a: f64, h: f64, i: f64, o: f64) -> f64 {
    if h <= 0. || i <= 0. || o <= 0. {
        return 0.;
    }
    a * a / (PI * (1. + (a * a - 1.) * h * h).powi(2) * (1. + lambda(a, i) + lambda(a, o)))
}
fn refract(v: V, h: V, eta: f64) -> V {
    let c = v.dot(h);
    h * (c / eta - (1. - (1. - c * c) / (eta * eta)).max(0.).sqrt()) - v * eta.recip()
}
fn reflect(v: V, h: V) -> V {
    h * (2. * v.dot(h)) - v
}
fn mean(c: V) -> f64 {
    (c.0 + c.1 + c.2) / 3.
}
struct Draw(u32);
impl Draw {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 as f64 / 4294967296.
    }
    fn facet(&mut self, wi: V, n: V, a: f64) -> V {
        // Sample a spherical cap around the stretched view, then unstretch.
        let v = (wi * a + n * ((1. - a) * wi.dot(n))).unit();
        let z = 1. - self.next() * (1. + v.dot(n));
        let x = if n.1.abs() < 0.99 {
            V(0., 1., 0.).cross(n)
        } else {
            V(1., 0., 0.).cross(n)
        }
        .unit();
        let p = TAU * self.next();
        let h = v + n * z + (x * p.cos() + n.cross(x) * p.sin()) * cos_from_sin(z);
        (h * a + n * ((1. - a) * h.dot(n))).unit()
    }
}
impl Hair {
    fn section(self, i: V, h: f64) -> V {
        if self.b == 1. {
            return V(-h, 0., cos_from_sin(h));
        }
        let gamma = i.2.atan2(-self.b * i.0) - (-h).acos();
        V(gamma.sin(), 0., gamma.cos())
    }
    fn local(self, w: V) -> V {
        V(
            w.dot(self.normal),
            w.dot(self.tangent),
            w.dot(self.normal.cross(self.tangent)),
        )
    }
    fn global(self, w: V) -> V {
        self.normal * w.0 + self.tangent * w.1 + self.normal.cross(self.tangent) * w.2
    }
    // g = (sin gamma, 0, cos gamma) parameterizes an elliptical section.
    // Reflect in the scaled direction to advance gamma by the interior chord.
    fn advance(self, g: V, v: V) -> V {
        reflect(g, V(self.b * v.0, 0., v.2).unit())
    }
    fn arc(self, g: V) -> V {
        V(self.b * g.0, 0., g.2)
    }
    fn absorb(self, v: V, chord: V) -> V {
        let d = V(chord.0, 0., self.b * chord.2).length() / cos_from_sin(v.1).max(1e-5);
        self.color.map(|s| (-s * d).exp())
    }
    pub(super) fn huang_eval(self, view: V, light: V) -> (V, f64) {
        let (i, o) = (self.local(view), self.local(light));
        let (a, eta, weights) = (self.a, self.eta, self.weights);
        let table = br::GlassEnergy::new(a.sqrt() as f32, eta as f32);
        let scale = |c: f64, enter: bool| table.compensate(V::splat(1.), c, enter, true).0;
        let mut draw = Draw((self.h.to_bits() ^ light.1.to_bits()) as u32);
        let (lo, hi) = if self.m0 < 1. {
            ((self.h - self.m0).max(-1.), (self.h + self.m0).min(1.))
        } else {
            (-1., 1.)
        };
        // Integrating over h/r introduces the reciprocal projected radius
        // in d_gamma/d_h. Combine r with the incident cosine here.
        let projected = if self.b == 1. {
            cos_from_sin(i.1)
        } else {
            (self.b * i.0).hypot(i.2)
        };
        let area = projected * (hi - lo);
        let (lo, hi) = (lo.max(-0.999), hi.min(0.999));
        if hi <= lo || area <= 0. {
            return (V::ZERO, 0.);
        }
        let intervals = 2 * ((hi - lo) / (1.4 * a)).ceil() as usize;
        let step = (hi - lo) / intervals as f64;
        let mut sum = V::ZERO;
        let half = (i + o).unit();
        let residual =
            longitudinal(i.1, cos_from_sin(i.1), o.1, cos_from_sin(o.1), 4. * a) / (PI * PI);
        for k in 0..=intervals {
            let h = lo + step * k as f64;
            let g = self.section(i, h);
            let n = self.arc(g).unit();
            let m = tilt(n, self.offset);
            let ci = m.dot(i);
            if ci <= 0. {
                continue;
            }
            let weight = (if k == 0 || k == intervals {
                1.
            } else if k % 2 == 1 {
                4.
            } else {
                2.
            }) / cos_from_sin(h);
            let scale1 = scale(ci, true);
            if o.dot(n) > 0. && i.dot(half) > 0. {
                sum = sum
                    + V::splat(
                        weight
                            * self.arc(g).length()
                            * weights.0
                            * 0.25
                            * fresnel(i.dot(half), eta)
                            * scale1
                            * dg(a, m.dot(half), ci, m.dot(o)),
                    );
            }
            if weights.1 == 0. && weights.2 == 0. {
                continue;
            }
            let f = draw.facet(i, m, a);
            let t = refract(i, f, eta);
            let co = -m.dot(t);
            if co <= 0. || t.dot(n) >= 0. || t.dot(f) >= 0. {
                continue;
            }
            let g2 = self.advance(g, t);
            let n2 = self.arc(g2).unit();
            let m2 = tilt(n2, -self.offset);
            let ci2 = -t.dot(m2);
            if ci2 <= 0. {
                continue;
            }
            let trans = (1. - fresnel(i.dot(f), eta)) * scale1;
            let atten = self.absorb(t, g + g2);
            let factor = weight * trans * go(a, ci, co) * ci / co;
            let scale2 = scale(ci2, false);
            let exit = |incoming: V, m: V, ci: f64| {
                let h = incoming + o * eta.recip();
                let len = h.dot(h);
                let h = h.unit();
                let cos = incoming.dot(h);
                if len < 1e-14 || cos <= 0. || h.dot(o) >= 0. {
                    return 0.;
                }
                (1. - fresnel(cos, eta.recip()))
                    * dg(a, m.dot(h), ci, -m.dot(o))
                    * cos
                    * (-o.dot(h))
                    / (len * eta * eta)
            };
            sum = sum
                + atten * (factor * self.arc(g2).length() * weights.1 * scale2 * exit(-t, m2, ci2));
            if weights.2 == 0. {
                continue;
            }
            let f2 = draw.facet(-t, m2, a);
            let tr = reflect(t, f2);
            let r2 = fresnel(-t.dot(f2), eta.recip());
            let tail = atten.map(|x| x.powi(3) * (1. - r2).max(1e-5) / (1. - x * r2.min(0.99999)));
            sum = sum + tail * (weight * trans * r2 * r2 * residual);
            let co2 = -tr.dot(m2);
            if co2 <= 0. || tr.dot(n2) >= 0. {
                continue;
            }
            let g3 = -self.advance(g2, tr);
            let n3 = self.arc(g3).unit();
            let m3 = tilt(n3, -self.offset);
            let ci3 = tr.dot(m3);
            if ci3 <= 0. || n3.dot(o) >= 0. {
                continue;
            }
            sum = sum
                + atten
                    * self.absorb(tr, g2 - g3)
                    * (weights.2
                        * self.arc(g3).length()
                        * factor
                        * r2
                        * scale2
                        * go(a, ci2, co2)
                        * ci2
                        / co2
                        * scale(ci3, false)
                        * exit(tr, m3, ci3));
        }
        (sum * (step / (3. * area)), 1.)
    }
    pub(super) fn huang_sample(self, view: V, u: [f64; 3]) -> Option<(V, V, f64, bool)> {
        let mut draw = Draw((u[2] * 4294967295.) as u32);
        let i = self.local(view);
        let (a, eta, weights) = (self.a, self.eta, self.weights);
        let table = br::GlassEnergy::new(a.sqrt() as f32, eta as f32);
        let scale = |c: f64, enter: bool| table.compensate(V::splat(1.), c, enter, true).0;
        let h = if self.m0 < 1. { self.h } else { 2. * u[1] - 1. };
        let g = self.section(i, h);
        let n = self.arc(g).unit();
        let m = tilt(n, self.offset);
        let ci = i.dot(m);
        if ci <= 0. {
            return None;
        }
        let f = draw.facet(i, m, a);
        let r = reflect(i, f);
        let r1 = fresnel(i.dot(f), eta);
        let scale1 = scale(ci, true);
        let mut dirs = [r, V::ZERO, V::ZERO, V::ZERO];
        let mut energy = [V::ZERO; 4];
        if r.dot(n) > 0. {
            energy[0] = V::splat(weights.0 * r1 * scale1 * go(a, ci, r.dot(m)));
        }
        let t = refract(i, f, eta);
        let g2 = self.advance(g, t);
        let n2 = self.arc(g2).unit();
        let m2 = tilt(n2, -self.offset);
        let ci2 = -t.dot(m2);
        if ci2 > 0. && t.dot(n) < 0. && t.dot(n2) < 0. {
            let f2 = draw.facet(-t, m2, a);
            let r2 = fresnel(-t.dot(f2), eta.recip());
            let atten = self.absorb(t, g + g2);
            let weight = atten * ((1. - r1) * scale1 * go(a, ci, -t.dot(m)) * scale(ci2, false));
            let tt = refract(-t, f2, eta.recip());
            if tt.dot(n2) < 0. && tt.dot(m2) < 0. {
                dirs[1] = tt;
                energy[1] = weight * (weights.1 * (1. - r2) * go(a, ci2, -tt.dot(m2)));
            }
            let tr = reflect(t, f2);
            let g3 = -self.advance(g2, tr);
            let n3 = self.arc(g3).unit();
            let m3 = tilt(n3, -self.offset);
            let ci3 = tr.dot(m3);
            if ci3 > 0. {
                let f3 = draw.facet(tr, m3, a);
                let r3 = fresnel(tr.dot(f3), eta.recip());
                let trt = refract(tr, f3, eta.recip());
                let atten2 = self.absorb(tr, g2 - g3);
                let weight = weight * atten2 * (r2 * go(a, ci2, -tr.dot(m2)) * scale(ci3, false));
                if trt.dot(n3) < 0. && tr.dot(n3) > 0. {
                    dirs[2] = trt;
                    energy[2] = weight * (weights.2 * (1. - r3) * go(a, ci3, -trt.dot(m3)));
                }
                let trans = (1. - 0.5 * (r2 + r3)).max(1e-5);
                let tail =
                    (atten * atten2).map(|x| x.sqrt() * trans / (1. - x.sqrt() * (1. - trans)));
                energy[3] = weight * tail * (r3 * go(a, ci3, reflect(tr, f3).dot(m3)));
                let q = draw.next().max(1e-5);
                let fac = 1. + 4. * a * (q + (1. - q) * (-0.5 / a).exp()).ln();
                let y = (-fac * i.1
                    + cos_from_sin(fac) * (TAU * draw.next()).cos() * cos_from_sin(i.1))
                .clamp(-1., 1.);
                dirs[3] = radial(TAU * draw.next()) * cos_from_sin(y) + V(0., y, 0.);
            }
        }
        let total = energy.map(mean).iter().sum::<f64>();
        let mut pick = u[0] * total;
        for (k, e) in energy.into_iter().enumerate() {
            let prob = mean(e);
            if pick < prob && total.is_finite() {
                // Cycles labels every Huang sample glossy reflection.
                return Some((self.global(dirs[k]).unit(), e * (total / prob), 1., true));
            }
            pick -= prob;
        }
        None
    }
}
