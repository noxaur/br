use crate::{
    bvh::{Bvh, Hit},
    principled::Bsdf,
    sampling::Sampler,
    texture,
};
use br::{
    Emission, Options, Result, Scene, Screen, Shape, Triangle, Vec3 as V,
    emitters::{self, Emitters, mis},
};
use rayon::prelude::*;
use std::f64::consts::{FRAC_1_PI, PI, TAU};

struct World<'a> {
    scene: &'a Scene,
    bvh: &'a Bvh,
    emissive: bool,
    emitters: Emitters,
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
    fn next_event(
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
            .trace(&s.triangles, at.o, dir, r * (1. - 1e-7), true, |j| j != i)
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
        e * f * (cosine * shadow * mis(light_pdf, bsdf_pdf) / light_pdf)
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

    fn radiance(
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
        for bounce in 0..=depth {
            let Some(h) = self.bvh.trace(&s.triangles, o, d, 1e300, false, |_| true) else {
                return light + throughput * s.world;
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
                light = light + throughput * le;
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
                let b = Bsdf::new(albedo, m, r);
                if c.multiscatter {
                    let (e, eavg, e1) = br::ggx_energy::lookup(r, n.dot(-d).clamp(0., 1.));
                    b.multiscatter(e, eavg, e1)
                } else {
                    b
                }
            });
            let view = -d;
            let mapped = tri.normal_map.is_some() || tri.bump.is_some();
            let smooth = mapped || tri.smooth.is_some();
            o = p + ng * (1e-7 * p.map(f64::abs).largest().max(1.));
            let mut dim = 129 + bounce as u64;
            if bsdf.is_none() {
                throughput = throughput * albedo;
            }
            for l in &s.lights {
                let mut w = l.position - o;
                let mut intensity = l.power;
                if l.shape != Shape::Point && l.shape != Shape::Spot {
                    let (u, v) = st.light(si, dim);
                    dim += 128;
                    let (x, y) = if l.shape == Shape::Ellipse {
                        let r = 0.5 * u.sqrt();
                        let phi = TAU * v;
                        (r * phi.cos(), r * phi.sin())
                    } else {
                        (u - 0.5, v - 0.5)
                    };
                    w = w + l.u * x + l.v * y;
                    intensity = intensity * PI.recip();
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
                    .trace(&s.triangles, o, dir, r * (1. - 1e-7), true, |_| true)
                    .is_some()
                {
                    continue;
                }
                if mapped {
                    cosine *= texture::shadow(ns, n, dir);
                }
                // Legacy keeps its exact expression; principled uses f(v, l).
                light = light
                    + match &bsdf {
                        None => throughput * intensity * (cosine / (r2 * PI)),
                        Some(b) => throughput * b.eval(n, view, dir).0 * intensity * (cosine / r2),
                    };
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
                light = light + throughput * self.next_event(&at, bsdf.as_ref(), st, si, bounce);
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
                let Some((l, w, pdf)) = b.sample(n, view, phi, r2, hemisphere) else {
                    break;
                };
                d = l;
                throughput = throughput * w;
                bsdf_pdf = Some(pdf);
            } else {
                d = hemisphere(n, phi * TAU, r2);
                bsdf_pdf = Some(n.dot(d) * FRAC_1_PI);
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
        emissive: s.emission.iter().any(Option::is_some),
        // The CPU sampler's uniforms are multiples of 2^-53.
        emitters: Emitters::new(s, 53),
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
                let st = Sampler::new(opts.seed, x, y, opts.spp, opts.depth);
                let mut color = V::ZERO;
                for si in 0..opts.spp {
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
                    color = color + world.radiance(s.eye, n, opts.depth, &st, si, spread);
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
            };
            for p in render(&s, &bvh, &opts).unwrap() {
                sum = sum + V::from(p) * (1. / (4. * 1024.));
            }
        }
        (s, sum)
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
