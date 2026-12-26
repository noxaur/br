//! Primary ray generation and compact differentials. Device equivalent in camera.inc.
use crate::sampling::Sampler;
use br::{Options, Result, Scene, Special, Vec3 as V};
use std::f64::consts::PI;

#[derive(Clone, Copy)]
pub struct PrimaryRay {
    pub window: V,
    pub origin: V,
    pub direction: V,
    pub dp: f64,
    pub dd: f64,
    /// Distance from the lens to the origin, skipped by Clip Start.
    pub clip: f64,
    /// Distance from the lens at which Clip End stops the ray, or infinity.
    pub far: f64,
}

pub struct Camera<'a> {
    s: &'a Scene,
    fw: V,
    right: V,
    up: V,
    w: f64,
    h: f64,
    tw: f64,
    th: f64,
    sx: f64,
    sy: f64,
    has_bumps: bool,
    jitter: Vec<[f32; 2]>,
    sectors: Vec<[f64; 4]>,
}

impl<'a> Camera<'a> {
    pub fn new(s: &'a Scene, opts: &Options) -> Result<Self> {
        let fw = (s.target - s.eye).unit();
        let right = fw.cross(s.up).unit();
        if right.dot(right) == 0. {
            return Err("camera up is parallel to view direction".into());
        }
        let up = right.cross(fw);
        let right = if s.mirror_x { -right } else { right };
        let (w, h) = (opts.width as f64, opts.height as f64);
        let th = s
            .ortho_height
            .map_or_else(|| (s.fov * PI / 360.).tan(), |h| h * 0.5);
        let tw = th * w / h * s.pixel_aspect.unwrap_or(1.);
        // Lens shift moves the image center by whole frames: 2 * shift in screen units [-1, 1].
        let [sx, sy] = s.shift.map(|v| 2. * v);
        let center = fw + right * (sx * tw) + up * (sy * th);
        if !center.array().into_iter().all(f64::is_finite) {
            return Err("camera shift out of range".into());
        }
        let has_bumps = s.shaders.iter().any(Option::is_some)
            || !s.bumps.is_empty()
            || s.special.iter().flatten().any(|sp| {
                matches!(
                    sp.kind,
                    Special::Glass {
                        bumps: [Some(_), _],
                        ..
                    }
                )
            });

        let mut jitter = Vec::new();
        if !s.cycles_box
            && !s.tabulated_film
            && let Some(guided) = s.pixel_jitter
        {
            jitter
                .extend((0..opts.spp as usize).map(|i| {
                    br::pixel_offset(opts.sample_index(i), guided, s.pixel_jitter_offset)
                }));
        }
        // Construct both endpoints with the original sector arithmetic.
        let mut sectors = Vec::new();
        if let Some([blades, rotation, _]) = s.aperture
            && blades >= 3.
        {
            for sector in 0..blades as usize {
                let a = rotation + PI * (2. * sector as f64 - 1.) / blades;
                let b = a + 2. * PI / blades;
                sectors.push([a.cos(), a.sin(), b.cos(), b.sin()]);
            }
        }
        Ok(Self {
            jitter,
            sectors,
            s,
            fw,
            right,
            up,
            w,
            h,
            tw,
            th,
            sx,
            sy,
            has_bumps,
        })
    }

    pub fn sample(&self, st: &Sampler, si: u32, index: usize, x: usize, y: usize) -> PrimaryRay {
        let Self {
            s,
            fw,
            right,
            up,
            w,
            h,
            tw,
            th,
            sx,
            sy,
            has_bumps,
            ..
        } = *self;
        // kernel/camera/camera.h camera_sample: the filter table maps each draw to a raster offset.
        let filtered = |u: f64| f64::from(br::filter_offset(&s.filter_table, u as f32));
        let (jx, jy) = if s.cycles_box || s.tabulated_film {
            let [u, v] = if si == 0 {
                [0.5; 2]
            } else if s.tabulated_film {
                st.tabulated(si, 0)
            } else {
                let [u, v, _] = st.cycles(si, 0);
                [u, v]
            };
            if s.filter_table.is_empty() {
                (
                    crate::cycles_sampling::box_offset(u),
                    1. - crate::cycles_sampling::box_offset(v),
                )
            } else {
                (filtered(u), 1. - filtered(v))
            }
        } else if let Some(&[u, v]) = self.jitter.get(index) {
            // CPU rows count down from the top, raster offsets count up.
            (u as f64, 1. - v as f64)
        } else if !s.filter_table.is_empty() {
            let (u, v) = st.get(si, 0);
            (filtered(u), 1. - filtered(v))
        } else {
            st.get(si, 0)
        };
        let mut px = (2. * (x as f64 + jx) / w - 1.) * tw;
        let mut py = (1. - 2. * (y as f64 + jy) / h) * th;
        // Zero shift skips the adds so unshifted renders keep their exact bits.
        if sx != 0. {
            px += sx * tw;
        }
        if sy != 0. {
            py += sy * th;
        }

        let mut eye = s.eye;
        let mut dir = if let Some([l, r, b, t]) = s.panorama {
            let u = (x as f64 + jx) / w + sx * 0.5;
            let v = 1. - (y as f64 + jy) / h + sy * 0.5;
            let yaw = l + (r - l) * u;
            let pitch = b + (t - b) * v;
            let horizontal = fw * yaw.cos() + right * yaw.sin();
            match s.projection {
                3 => {
                    let (x, y) = (2. * u - 1., 2. * v - 1.);
                    let radius = x.hypot(y);
                    let a = radius * l * 0.5;
                    if radius > 1. {
                        V::ZERO
                    } else if radius == 0. {
                        fw
                    } else {
                        fw * a.cos() + (right * x + up * y) * (a.sin() / radius)
                    }
                }
                4 => fw + right * ((u - 0.5) * PI / 2.).tan() + up * ((v - 0.5) * PI / 2.).tan(),
                5 => horizontal + up * pitch,
                9 => {
                    let (x, y) = (u * 4. * l, v * 3. * l);
                    let (a, b) = (x.fract() - 0.5, y.fract() - 0.5);
                    match (x.floor() as i32, y.floor() as i32) {
                        (0, 1) => right * -0.5 + up * b + fw * a,
                        (1, 1) => right * a + up * b + fw * 0.5,
                        (2, 1) => right * 0.5 + up * b - fw * a,
                        (3, 1) => right * -a + up * b - fw * 0.5,
                        (1, 2) => right * a + up * 0.5 - fw * b,
                        (1, 0) => right * a - up * 0.5 + fw * b,
                        _ => V::ZERO,
                    }
                }
                6..=8 => {
                    let (x, y) = ((u - 0.5) * r, (v - 0.5) * b);
                    let radius = x.hypot(y);
                    let angle = if s.projection == 8 {
                        let [k1, k2, k3, k4] = s.radial;
                        -(t + radius * (k1 + radius * (k2 + radius * (k3 + radius * k4))))
                    } else {
                        2. * (radius / (2. * t)).asin()
                    };
                    if !angle.is_finite() || angle.abs() > l * 0.5 {
                        V::ZERO
                    } else {
                        let tangent = if radius == 0. {
                            up
                        } else {
                            (right * x + up * y) * (1. / radius)
                        };
                        fw * angle.cos() + tangent * angle.sin()
                    }
                }
                _ => horizontal * pitch.cos() + up * pitch.sin(),
            }
        } else if s.ortho_height.is_some() {
            eye = eye + (right * px + up * py);
            fw
        } else {
            fw + right * px + up * py
        };
        if let Some([radius, focus]) = s.lens
            && dir != V::ZERO
        {
            let (u, mut v) = if s.cycles_box {
                let [_, a, b] = st.cycles(si, 1);
                (a, b)
            } else {
                st.light(si, 0x5300_0000)
            };
            let [blades, _, ratio] = s.aperture.unwrap_or([0., 0., 1.]);
            let (dx, dy) = if blades >= 3. {
                let sector = (u * blades).floor();
                let t = u * blades - sector;
                // kernel/sample/mapping.h regular_polygon_sample: corners at rotation +- pi/n.
                let [ax, ay, bx, by] = self.sectors[sector as usize];
                ((1. - t) * ax + t * bx, (1. - t) * ay + t * by)
            } else if s.cycles_box {
                let xy = crate::cycles_sampling::disk(u, v);
                v = 1.;
                xy
            } else {
                let a = 2. * PI * u;
                (a.cos(), a.sin())
            };
            // Panoramic focus lies on a sphere. Project the camera's forward
            // axis into each ray's tangent plane, as Cycles does.
            let (right, up) = if s.panorama.is_some() {
                dir = dir.unit();
                let tangent = fw - dir * fw.dot(dir);
                let u = if tangent.length() > 1e-10 {
                    tangent.unit()
                } else {
                    right
                };
                (u, dir.cross(u).unit())
            } else {
                (right, up)
            };
            let disk = (right * (dx / ratio) + up * dy) * (radius * v.sqrt());
            eye = eye + disk;
            dir = dir - disk * focus.recip();
        }
        if let Some([offset, distance, start, end]) = s.stereo
            && dir != V::ZERO
        {
            let displacement = if start < 0. {
                right * offset
            } else {
                dir = dir.unit();
                let vertical = V(0., 0., 1.);
                let latitude = dir.dot(vertical).abs().min(1.).asin();
                let factor = if latitude <= start {
                    1.
                } else if latitude >= end {
                    0.
                } else {
                    (PI * 0.5 * (latitude - start) / (end - start)).cos()
                };
                dir.cross(vertical).unit() * (offset * factor)
            };
            eye = eye + displacement;
            if distance > 0. {
                dir = dir - displacement * distance.recip();
            }
        }
        let n = dir.unit();
        let step = |e| ((dir + e).unit() - n).length();
        let dd = if !has_bumps || s.ortho_height.is_some() {
            0.
        } else if s.projection != 0 {
            0.5 * (step(right * (2. / w)) + step(up * (2. / h)))
        } else if let Some([l, r, b, t]) = s.panorama {
            0.5 * ((r - l) * (t - (t - b) * (y as f64 + jy) / h).cos() / w + (t - b) / h)
        } else {
            0.5 * (step(right * (2. * tw / w)) + step(up * (2. * th / h)))
        };

        let dp = if has_bumps && s.ortho_height.is_some() {
            tw / w + th / h
        } else {
            0.
        };
        // Cycles starts camera rays on the near plane, or on a sphere for panoramas.
        let clip = if s.clip_start > 0. && n != V::ZERO {
            if s.panorama.is_some() {
                s.clip_start
            } else {
                s.clip_start / n.dot(fw).max(1e-6)
            }
        } else {
            0.
        };
        if clip > 0. {
            eye = eye + n * clip;
        }
        // kernel/camera/camera.h: tmax = cliplength / z, so the far plane is at camera depth Clip End.
        let far = if s.clip_end > 0. && n != V::ZERO {
            if s.panorama.is_some() || s.ortho_height.is_some() {
                s.clip_end
            } else {
                s.clip_end / n.dot(fw).max(1e-6)
            }
        } else {
            f64::INFINITY
        };
        PrimaryRay {
            clip,
            far,
            window: V((x as f64 + jx) / w, 1. - (y as f64 + jy) / h, 0.),
            origin: eye,
            direction: n,
            dp,
            dd,
        }
    }
}
