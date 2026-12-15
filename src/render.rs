use crate::{
    bvh::{Bvh, Hit},
    principled::Bsdf,
    sampling::Sampler,
    texture,
};
use br::{Emission, Options, Result, Scene, Screen, Shape, Triangle, Vec3 as V};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};

struct World<'a> {
    scene: &'a Scene,
    bvh: &'a Bvh,
    emissive: bool,
}
struct Surface {
    hit: Hit,
    p: V,
    ng: V,
    ns: V,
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
        for bounce in 0..=depth {
            let Some(h) = self.bvh.trace(&s.triangles, o, d, 1e300, false, |_| true) else {
                return light + throughput * s.world;
            };
            let tri = &s.triangles[h.index];
            // Emitters are found only by camera and BSDF rays, like the world.
            if let Some(e) = &s.emission[tri.material] {
                light = light + throughput * self.emitted(e, tri, h);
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
                let Some((l, w)) = b.sample(n, view, phi, r2, hemisphere) else {
                    break;
                };
                d = l;
                throughput = throughput * w;
            } else {
                d = hemisphere(n, phi * TAU, r2);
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
