use crate::{
    bvh::{Bvh, Hit},
    principled::Bsdf,
    sampling::Sampler,
    texture,
};
use br::{
    Emission, Light, Options, PointClamp, Result, Scene, Screen, Shape, Special, Triangle,
    Vec3 as V,
    emitters::{self, Emitters, mis},
    medium,
};
use rayon::prelude::*;
use std::f64::consts::{FRAC_1_PI, PI, TAU};

struct World<'a> {
    scene: &'a Scene,
    bvh: &'a Bvh,
    emissive: bool,
    emitters: Emitters,
    /// By triangle index, true for `noshadow` specials that light-sampling shadow
    /// rays pass through. Empty when the scene has none.
    no_shadow: Vec<bool>,
}
struct Surface {
    hit: Hit,
    p: V,
    ng: V,
    ns: V,
}
/// A shaded path vertex: lifted origin, geometric, unmapped and final shading
/// normals, and whether directions below ng are cut off and bump shadowing applies.
struct Vertex {
    index: usize,
    o: V,
    ng: V,
    ns: V,
    n: V,
    view: V,
    smooth: bool,
    mapped: bool,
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
    let peak = rgb.largest();
    if peak > 3e12 {
        let unit = rgb.map(|v| v / peak);
        return unit * (3. * limit / (unit.0 + unit.1 + unit.2));
    }
    let mean = (rgb.0 + rgb.1 + rgb.2) / 3.;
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
impl World<'_> {
    /// Direct light of rectangle `l` at a Principled vertex: the uniform area
    /// sample (w, already drawn) and one spec-only GGX VNDF sample of the bounce
    /// pair (read, not advanced; the continuation still draws it), each weighted
    /// by the power heuristic of the two solid-angle densities, as one RGB before
    /// the throughput. None leaves the light to the area sample alone: a
    /// degenerate rectangle, a view below n, or a light small enough that its
    /// sample density bounds the VNDF one everywhere (see the bypass below).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn rect_mis<const MEDIA: bool>(
        &self,
        l: &Light,
        b: &Bsdf,
        o: V,
        w: V,
        intensity: V,
        (n, ng, ns, view, smooth, mapped): (V, V, V, V, bool, bool),
        st: &Sampler,
        si: u32,
        bounce: usize,
    ) -> Option<V> {
        let s = self.scene;
        let nrm = l.u.cross(l.v);
        let nn = nrm.dot(nrm);
        // SCRATCH: ellipses too; uniform area sampling (area_point) and the same bound (inside the rectangle).
        let ellipse = l.shape == Shape::Ellipse;
        let area = nn.sqrt() * if ellipse { PI * 0.25 } else { 1. };
        if !(area > 0. && area.is_finite()) {
            return None;
        }
        // Bypass (both strategies or neither), from the hit and the light only:
        // with d a lower bound of the distance to any light point, every area
        // sample has light density r^2 / (A cos_l) >= d^2 / A. When that exceeds
        // the largest VNDF density, the light density dominates the BSDF one
        // over the whole light, so the light-only specular estimate is bounded by
        // L F G2 / G1 <= L and MIS could give the BSDF strategy at most half the
        // weight anywhere. Then the light is sampled alone (the existing path).
        let nv = n.dot(view);
        let c = l.position - o;
        let d = (c.length() - 0.5 * (l.u.length() + l.v.length())).max(l.back.dot(c).abs());
        if !(nv > 0. && nv.is_finite()) || d > 0. && b.vndf_pdf_max(nv) * area <= d * d {
            return None;
        }
        let visible = |dir: V, dist: f64| {
            self.bvh
                .post(&s.triangles, o, dir, dist * (1. - 1e-7), true, |j| {
                    self.occludes(j)
                })
                .is_none()
        };
        let attenuate = |x: V, dir: V, dist: f64| {
            if MEDIA {
                x * medium::transmittance(&s.media, o, dir, dist)
            } else {
                x
            }
        };
        let mut sum = V::ZERO;
        // Light strategy: the uniform area point.
        let r2 = w.dot(w);
        let r = r2.sqrt();
        if r2 > 0. && r.is_finite() {
            let dir = w * r.recip();
            let cl = l.back.dot(dir);
            let mut cosine = n.dot(dir) * cl.max(0.);
            if cosine > 0. && !(smooth && ng.dot(dir) <= 0.) && visible(dir, r) {
                if mapped {
                    cosine *= texture::shadow(ns, n, dir);
                }
                let pa = r2 / (area * cl);
                let weight = mis(pa, b.vndf_pdf(n, view, dir));
                sum = sum
                    + attenuate(
                        b.eval(n, view, dir).0 * intensity * (cosine / r2 * weight),
                        dir,
                        r,
                    );
            }
        }
        // BSDF strategy: the bounce pair, without drawing or advancing anything.
        let (u1, u2) = st.light(si, bounce as u64 + 1);
        if let Some(dir) = b.sample_vndf(n, view, u1, u2) {
            let facing = l.back.dot(dir);
            if facing > 0. && n.dot(dir) > 0. && !(smooth && ng.dot(dir) <= 0.) {
                let t = l.back.dot(l.position - o) / facing;
                let q = o + dir * t - l.position;
                let (x, y) = (q.cross(l.v).dot(nrm) / nn, l.u.cross(q).dot(nrm) / nn);
                let inside = if ellipse {
                    x * x + y * y <= 0.25
                } else {
                    x.abs() <= 0.5 && y.abs() <= 0.5
                };
                if t > 0. && t.is_finite() && inside && visible(dir, t) {
                    let pb = b.vndf_pdf(n, view, dir);
                    if !(pb > 0.) {
                        return Some(sum);
                    }
                    let mut wt = b.eval(n, view, dir).0 * (n.dot(dir) / pb);
                    if !wt.array().into_iter().all(f64::is_finite) {
                        return Some(sum);
                    }
                    if mapped {
                        wt = wt * texture::shadow(ns, n, dir);
                    }
                    let pa = t * t / (area * facing);
                    let radiance = intensity * area.recip();
                    sum = sum + attenuate(wt * radiance * mis(pb, pa), dir, t);
                }
            }
        }
        Some(sum)
    }
    /// Whether triangle `j` blocks a light-sampling shadow ray.
    fn occludes(&self, j: usize) -> bool {
        self.no_shadow.is_empty() || !self.no_shadow[j]
    }
    /// Radiance leaving a hit on an emissive material, the same on both sides.
    fn emitted(&self, e: &Emission, tri: &Triangle, h: Hit) -> V {
        let Some(map) = &e.blue else {
            return e.color;
        };
        tri.mr.map_or(V::ZERO, |i| {
            let blue = texture::sample(&self.scene.pixels, &self.scene.mappings[i], h).2;
            e.color * map.eval(blue)
        })
    }
    /// One light sample of the emissive triangles, without the path
    /// throughput, weighted by the power heuristic against BSDF sampling.
    /// `bsdf` is None for the legacy Lambertian, whose albedo is already in
    /// the throughput.
    fn next_event<const MEDIA: bool>(
        &self,
        at: &Vertex,
        bsdf: Option<&Bsdf>,
        st: &Sampler,
        si: u32,
        bounce: usize,
    ) -> V {
        let s = self.scene;
        let (u, v) = st.light(si, (1 << 33) + bounce as u64);
        let (k, u) = self.emitters.pick(u);
        let i = self.emitters.triangles[k];
        if i == at.index {
            return V::ZERO;
        }
        let t = &s.triangles[i];
        let (b1, b2) = emitters::barycentrics(u, v);
        // A `blue` emitter is evaluated where it is sampled, as a BSDF hit there would.
        let e = s.emission[t.material].as_ref().map_or(V::ZERO, |e| {
            let h = Hit {
                index: i,
                t: 0.,
                u: b1,
                v: b2,
            };
            self.emitted(e, t, h)
        });
        if e == V::ZERO {
            return V::ZERO;
        }
        let w = t.a + t.e1 * b1 + t.e2 * b2 - at.o;
        let r2 = w.dot(w);
        let r = r2.sqrt();
        if r2 <= 0. || !r2.is_finite() {
            return V::ZERO;
        }
        let dir = w * r.recip();
        // Two-sided emitter: either face counts.
        let facing = t.normal.dot(dir).abs();
        let cosine = at.n.dot(dir);
        if facing <= 0. || cosine <= 0. || at.smooth && at.ng.dot(dir) <= 0. {
            return V::ZERO;
        }
        if self
            .bvh
            .trace(&s.triangles, at.o, dir, r * (1. - 1e-7), true, |j| {
                j != i && self.occludes(j)
            })
            .is_some()
        {
            return V::ZERO;
        }
        let (f, bsdf_pdf) = match bsdf {
            None => (V::splat(FRAC_1_PI), cosine * FRAC_1_PI),
            Some(b) => b.eval(at.n, at.view, dir),
        };
        let shadow = if at.mapped {
            texture::shadow(at.ns, at.n, dir)
        } else {
            1.
        };
        let light_pdf = self.emitters.density[k] * r2 / facing;
        let le = e * f * (cosine * shadow * mis(light_pdf, bsdf_pdf) / light_pdf);
        if !MEDIA {
            le
        } else {
            le * medium::transmittance(&s.media, at.o, dir, r)
        }
    }
    /// Direct single scattering of the analytic lights along o + t d, t in [0, tend], without
    /// the path throughput: one distance sample, then every light without `novolume`, each
    /// shadow-tested and attenuated over its full distance (contract v1). Kept out of line so
    /// scenes without media keep the hot loop they had.
    #[inline(never)]
    fn in_scatter(&self, o: V, d: V, tend: f64, st: &Sampler, si: u32, bounce: usize) -> V {
        let s = self.scene;
        let (u, v) = st.light(si, 0x1000_0000 + bounce as u64);
        let Some(sc) = medium::sample(&s.media, o, d, tend, u, v) else {
            return V::ZERO;
        };
        let m = &s.media[sc.medium];
        let x = o + d * sc.t;
        let mut sum = V::ZERO;
        let mut dim = 129 + bounce as u64;
        for l in &s.lights {
            let mut w = l.position - x;
            let mut intensity = l.power;
            if l.shape != Shape::Point && l.shape != Shape::Spot {
                // Area dimensions advance for every area light, so they do not depend on flags.
                let (u, v) = st.light(si, 0x0800_0000 + dim);
                dim += 128;
                w = area_point(l, w, u, v);
                intensity = intensity * PI.recip();
            }
            if !l.volume {
                continue;
            }
            let r2 = w.dot(w);
            let r = r2.sqrt();
            let geometry = match l.shape {
                Shape::Point => 1.,
                Shape::Spot => l.spot(-w),
                _ => (l.back.dot(w) / r).max(0.),
            };
            if !(r2 > 0. && r2.is_finite() && geometry > 0.) {
                continue;
            }
            let dir = w * r.recip();
            if self
                .bvh
                .trace(&s.triangles, x, dir, r * (1. - 1e-7), true, |j| {
                    self.occludes(j)
                })
                .is_some()
            {
                continue;
            }
            let attenuation = medium::transmittance(&s.media, x, dir, r);
            sum = sum + intensity * attenuation * (geometry * m.phase(d.dot(dir)) / r2);
        }
        if sum == V::ZERO {
            return V::ZERO;
        }
        medium::transmittance(&s.media, o, d, sc.t) * m.scatter * sum * sc.pdf.recip()
    }
    /// Radiance of the lights the ray o + t d leaving a glass event meets for t in
    /// (0, tend), each attenuated by media up to the light: rectangles and ellipses on
    /// their front side, and points with a radius as a disk facing o. Lights disabled
    /// for the event (`reflected` or transmitted) are skipped. Lights neither block
    /// nor end the path. With an active limit each light must be weighted before
    /// clamping. Otherwise the caller weights the sum as usual.
    fn lights_seen<const MEDIA: bool>(
        &self,
        o: V,
        d: V,
        tend: f64,
        reflected: bool,
        throughput: V,
        limit: f64,
    ) -> V {
        let s = self.scene;
        let mut sum = V::ZERO;
        let attenuate = |le: V, t: f64| {
            let value = if MEDIA {
                le * medium::transmittance(&s.media, o, d, t)
            } else {
                le
            };
            if limit > 0. {
                cap_hit(throughput * value, limit)
            } else {
                value
            }
        };
        for l in &s.lights {
            if !(if reflected { l.glossy } else { l.transmission }) {
                continue;
            }
            if l.shape == Shape::Point {
                if l.radius <= 0. {
                    continue;
                }
                let c = l.position - o;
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
                    sum = sum + attenuate(l.power * (PI * l.radius * l.radius).recip(), t);
                }
                continue;
            }
            if l.shape != Shape::Rectangle && l.shape != Shape::Ellipse {
                continue;
            }
            let facing = d.dot(l.back);
            if facing <= 0. {
                continue;
            }
            let t = l.back.dot(l.position - o) / facing;
            if !(t > 0. && t < tend) {
                continue;
            }
            // Skewed full-width axes: solve q = x u + y v in the light plane.
            let n = l.u.cross(l.v);
            let nn = n.dot(n);
            let q = o + d * t - l.position;
            let (x, y) = (q.cross(l.v).dot(n) / nn, l.u.cross(q).dot(n) / nn);
            let area = nn.sqrt();
            let (inside, area) = if l.shape == Shape::Ellipse {
                (x * x + y * y <= 0.25, area * PI * 0.25)
            } else {
                (x.abs() <= 0.5 && y.abs() <= 0.5, area)
            };
            if !inside {
                continue;
            }
            sum = sum + attenuate(l.power * (PI * area).recip(), t);
        }
        sum
    }
    /// Scatters `d` at a smooth dielectric hit: reflection with the exact
    /// unpolarized Fresnel probability (picked by `u`), else Snell refraction.
    /// Winding decides entering (relative eta 1 / ior) or exiting (eta ior).
    /// Returns the unit outgoing direction and whether it reflected.
    fn glass(&self, h: Hit, d: V, ior: f64, u: f64) -> (V, bool) {
        if ior == 1. {
            return (d, false);
        }
        let normal = self.scene.triangles[h.index].normal;
        let entering = d.dot(normal) < 0.;
        let eta = if entering { ior.recip() } else { ior };
        let ng = if entering { normal } else { -normal };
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
                if u < 0.5 * (rs * rs + rp * rp) {
                    (d + n * (2. * cosi), true)
                } else {
                    (d * eta + n * (eta * cosi - cost), false)
                }
            };
            let out = out.unit();
            let side = out.dot(ng);
            (if reflected { side > 0. } else { side < 0. }).then_some((out, reflected))
        };
        let ns = self.smooth(h, ng);
        (if ns == ng { None } else { scatter(ns) })
            .or_else(|| scatter(ng))
            .unwrap_or((d, false))
    }
    fn smooth(&self, h: Hit, ng: V) -> V {
        let Some(i) = self.scene.triangles[h.index].smooth else {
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
            let hn = self.smooth(h, ts[h.index].normal);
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

    /// MEDIA is whether the scene has media; without them the loop compiles to its media-free form.
    fn radiance<const MEDIA: bool>(
        &self,
        mut o: V,
        mut d: V,
        depth: usize,
        st: &Sampler,
        si: u32,
        mut spread: f64,
    ) -> V {
        let s = self.scene;
        let mut light = V::ZERO;
        let mut throughput = V::splat(1.);
        let mut dp = 0.;
        // Solid-angle density of the BSDF sample that produced d; None for the camera ray.
        let mut bsdf_pdf = None;
        // Diffuse lobes sampled so far; portals and specular lobes leave it unchanged.
        let mut diffuse_depth = 0u32;
        // Portal translations use traversal depth without adding a scattering event.
        let mut portals = 0;
        // For a segment leaving a glass event, whether it reflected (else transmitted).
        // Only such segments see lights; reset for every segment.
        let mut after_glass: Option<bool> = None;
        for bounce in 0..=depth {
            let limit = s
                .hit_clamp
                .map_or(0., |v| v[usize::from(bounce - portals > 1)]);
            let hit = if bounce == 0 {
                self.bvh.trace(&s.triangles, o, d, 1e300, false, |_| true)
            } else {
                self.bvh.post(&s.triangles, o, d, 1e300, false, |_| true)
            };
            if let Some(reflected) = after_glass.take() {
                let tend = hit.map_or(f64::INFINITY, |h| h.t);
                let sum = self.lights_seen::<MEDIA>(o, d, tend, reflected, throughput, limit);
                light = light + if limit > 0. { sum } else { throughput * sum };
            }
            if MEDIA {
                // The segment to the hit, or to infinity on escape: single scattering
                // along it while surface NEE would still be allowed, then extinction.
                let tend = hit.map_or(f64::INFINITY, |h| h.t);
                if bounce < depth {
                    light = light + throughput * self.in_scatter(o, d, tend, st, si, bounce);
                }
                throughput = throughput * medium::transmittance(&s.media, o, d, tend);
            }
            let Some(h) = hit else {
                return light + cap_hit(throughput * s.world, limit);
            };
            let tri = &s.triangles[h.index];
            // Camera rays and BSDF rays find every emitter. Emitters in the light
            // table are also light-sampled, so BSDF hits on them take the power
            // heuristic weight; the rest keep full weight.
            if let Some(e) = &s.emission[tri.material] {
                let mut le = self.emitted(e, tri, h);
                let density = self.emitters.density_of(h.index);
                if let Some(pdf) = bsdf_pdf
                    && density > 0.
                {
                    let facing = tri.normal.dot(d).abs();
                    le = le * mis(pdf, density * h.t * h.t / facing);
                }
                light = light + cap_hit(throughput * le, limit);
            }
            match s.special[tri.material].map(|sp| sp.kind) {
                None => {}
                Some(Special::ImageEmission { scale, bias, floor }) => {
                    let rgb = tri
                        .mapping
                        .map_or(V::ZERO, |i| texture::sample(&s.pixels, &s.mappings[i], h));
                    let strength =
                        (floor as f64).max(bias as f64 + scale as f64 * diffuse_depth as f64);
                    return light + cap_hit(throughput * (rgb * rgb) * strength, limit);
                }
                Some(Special::Glass { ior, principled }) => {
                    if bounce == depth {
                        break;
                    }
                    dp += h.t * spread;
                    let p = o + d * h.t;
                    let (u, _) = st.get(si, bounce + 1);
                    let (out, reflected) = self.glass(h, d, ior as f64, u);
                    let tint = s.materials[tri.material];
                    throughput = throughput
                        * match (principled, reflected) {
                            (false, _) => tint,
                            (true, true) => V::splat(1.),
                            (true, false) => tint.map(f64::sqrt),
                        };
                    // Leave from the side the new direction points to, so the
                    // boundary is not hit again.
                    let side = if tri.normal.dot(out) > 0. {
                        tri.normal
                    } else {
                        -tri.normal
                    };
                    o = p + side * (1e-7 * p.map(f64::abs).largest().max(1.));
                    d = out;
                    bsdf_pdf = None;
                    after_glass = Some(reflected);
                    if throughput.largest() <= 0. {
                        break;
                    }
                    continue;
                }
                Some(Special::Portal(offset)) => {
                    // Translate without scattering. The jump is free, but the hit
                    // used a depth step, and the next hit is not light sampled.
                    if bounce == depth {
                        break;
                    }
                    dp += h.t * spread;
                    portals += 1;
                    o = o + d * h.t + offset;
                    throughput = throughput * s.materials[tri.material];
                    bsdf_pdf = None;
                    if throughput.largest() <= 0. {
                        break;
                    }
                    continue;
                }
            }
            if bounce == depth {
                break;
            }
            dp += h.t * spread;
            let p = o + d * h.t;
            let ng = if tri.normal.dot(d) < 0. {
                tri.normal
            } else {
                -tri.normal
            };
            let ns = self.smooth(h, ng);
            let mut albedo = tri.mapping.map_or_else(
                || s.materials[tri.material],
                |i| texture::sample(&s.pixels, &s.mappings[i], h),
            );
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
            let mut n = ns;
            if let Some(i) = tri.normal_map {
                let map = &s.normal_maps[i];
                n = texture::mapped(map, texture::sample(&s.pixels, &map.mapping, h), h, n, ng);
            }
            if let Some(i) = tri.bump {
                n = texture::bumped(&s.bumps[i], h, n, ng, dp as f32);
            }
            // Red is roughness and green is metallic. glTF packs roughness in green
            // and metallic in blue, so its textures need repacking.
            let bsdf = s.principled[tri.material].map(|c| {
                let (m, r) = tri.mr.map_or((c.metallic as f64, c.roughness as f64), |i| {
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
                Bsdf::new(albedo, m, r).multiscatter(e, eavg, ed)
            });
            let view = -d;
            let mapped = tri.normal_map.is_some() || tri.bump.is_some();
            let smooth = mapped || tri.smooth.is_some();
            o = p + ng * (1e-7 * p.map(f64::abs).largest().max(1.));
            let mut dim = 129 + bounce as u64;
            if bsdf.is_none() {
                throughput = throughput * albedo;
            }
            // Point clamp: the first scatter vertex takes the direct limit, later ones the
            // indirect limit. Zero leaves the light loop unchanged.
            let point_limit = s
                .point_clamp
                .and(s.hit_clamp)
                .map_or(0., |v| v[usize::from(bounce - portals > 0)]);
            let pmf = if point_limit > 0. && s.point_clamp == Some(PointClamp::Tree) {
                self.point_pmf(o, n)
            } else {
                [0.; 2]
            };
            for (li, l) in s.lights.iter().enumerate() {
                let mut w = l.position - o;
                let mut intensity = l.power;
                // Lambert surfaces sample rectangles by solid angle: same Sobol pair, density
                // 1/omega; solid holds omega / A for the estimate f L cos_n omega.
                let mut solid = None;
                if l.shape != Shape::Point && l.shape != Shape::Spot {
                    let (u, v) = st.light(si, dim);
                    dim += 128;
                    let sa = if bsdf.is_none() && l.shape == Shape::Rectangle {
                        rect_solid_angle(l, o, u, v)
                    } else {
                        None
                    };
                    if let Some((ws, ratio)) = sa {
                        w = ws;
                        solid = Some(ratio);
                    } else {
                        w = area_point(l, w, u, v);
                    }
                    intensity = intensity * PI.recip();
                }
                if (l.shape == Shape::Rectangle || l.shape == Shape::Ellipse)
                    && let Some(b) = &bsdf
                    && b.sharp()
                    && let Some(direct) = self.rect_mis::<MEDIA>(
                        l,
                        b,
                        o,
                        w,
                        intensity,
                        (n, ng, ns, view, smooth, mapped),
                        st,
                        si,
                        bounce,
                    )
                {
                    light = light + throughput * direct;
                    continue;
                }
                let r2 = w.dot(w);
                let r = r2.sqrt();
                let mut cosine = n.dot(w) / r;
                match l.shape {
                    Shape::Point => {}
                    Shape::Spot => cosine *= l.spot(-w),
                    _ => cosine *= (l.back.dot(w) / r).max(0.),
                }
                if r2 <= 0. || cosine <= 0. || smooth && ng.dot(w) <= 0. {
                    continue;
                }
                let dir = w * r.recip();
                if self
                    .bvh
                    .post(&s.triangles, o, dir, r * (1. - 1e-7), true, |j| {
                        self.occludes(j)
                    })
                    .is_some()
                {
                    continue;
                }
                let mut shadow = 1.;
                if mapped {
                    shadow = texture::shadow(ns, n, dir);
                    cosine *= shadow;
                }
                // Legacy keeps its exact expression; principled uses f(v, l).
                let mut direct = match &bsdf {
                    None if solid.is_some() => {
                        let ratio = solid.unwrap_or(0.);
                        throughput * intensity * (n.dot(dir) * shadow * ratio * FRAC_1_PI)
                    }
                    None => throughput * intensity * (cosine / (r2 * PI)),
                    Some(b) => throughput * b.eval(n, view, dir).0 * intensity * (cosine / r2),
                };
                if MEDIA {
                    direct = direct * medium::transmittance(&s.media, o, dir, r);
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
                }
                light = light + direct;
            }
            if !self.emitters.is_empty() {
                let at = Vertex {
                    index: h.index,
                    o,
                    ng,
                    ns,
                    n,
                    view,
                    smooth,
                    mapped,
                };
                light = light
                    + throughput * self.next_event::<MEDIA>(&at, bsdf.as_ref(), st, si, bounce);
            }
            if throughput.largest() <= 0.
                || !cfg!(feature = "trace-black")
                    && bounce + 1 == depth
                    && s.world == V::ZERO
                    && !self.emissive
            {
                break;
            }
            let (phi, r2) = st.get(si, bounce + 1);
            if let Some(b) = &bsdf {
                let Some((l, w, pdf, diffuse)) = b.sample_lobe(n, view, phi, r2, hemisphere) else {
                    break;
                };
                d = l;
                throughput = throughput * w;
                bsdf_pdf = Some(pdf);
                diffuse_depth += u32::from(diffuse);
            } else {
                d = hemisphere(n, phi * TAU, r2);
                bsdf_pdf = Some(n.dot(d) * FRAC_1_PI);
                diffuse_depth += 1;
            }
            if smooth && ng.dot(d) <= 0. {
                break;
            }
            if mapped {
                throughput = throughput * texture::shadow(ns, n, d);
                if throughput.largest() <= 0. {
                    break;
                }
            }
            spread = spread.max(1.);
        }
        light
    }
}
pub fn render(s: &Scene, bvh: &Bvh, opts: &Options) -> Result<Vec<[f32; 3]>> {
    let world = World {
        scene: s,
        bvh,
        // Image emitters are hit only, so the last bounce must still trace to them.
        emissive: s.emission.iter().any(Option::is_some)
            || s.special
                .iter()
                .flatten()
                .any(|sp| matches!(sp.kind, Special::ImageEmission { .. })),
        // The CPU sampler's uniforms are multiples of 2^-53.
        emitters: Emitters::new(s, 53),
        no_shadow: if s.special.iter().flatten().any(|sp| sp.no_shadow) {
            s.triangles
                .iter()
                .map(|t| s.special[t.material].is_some_and(|sp| sp.no_shadow))
                .collect()
        } else {
            Vec::new()
        },
    };
    let fw = (s.target - s.eye).unit();
    let right = fw.cross(s.up).unit();
    if right.dot(right) == 0. {
        return Err("camera up is parallel to view direction".into());
    }
    let up = right.cross(fw);
    let (w, h) = (opts.width as f64, opts.height as f64);
    let th = (s.fov * PI / 360.).tan();
    let tw = th * w / h;
    let mut pixels = vec![[0.; 3]; opts.width * opts.height];
    pixels
        .par_chunks_mut(opts.width)
        .rev()
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.iter_mut().enumerate() {
                let st = Sampler::new(opts.seed, x, y, opts.sample_total, opts.depth);
                let mut color = V::ZERO;
                // Global sample indices of this range; the mean stays over its own spp samples.
                for si in opts.sample_start..opts.sample_start + opts.spp {
                    let (jx, jy) = st.get(si, 0);
                    let px = (2. * (x as f64 + jx) / w - 1.) * tw;
                    let py = (1. - 2. * (y as f64 + jy) / h) * th;
                    let dir = fw + right * px + up * py;
                    let n = dir.unit();
                    let step = |e| ((dir + e).unit() - n).length();
                    let spread = if s.bumps.is_empty() {
                        0.
                    } else {
                        0.5 * (step(right * (2. * tw / w)) + step(up * (2. * th / h)))
                    };
                    color = color
                        + if s.media.is_empty() {
                            world.radiance::<false>(s.eye, n, opts.depth, &st, si, spread)
                        } else {
                            world.radiance::<true>(s.eye, n, opts.depth, &st, si, spread)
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
                    Shape::Spot => lx = at(x, l.position, l.power, &|w, _| l.spot(-w)),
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
