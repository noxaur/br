//! Keyed object transforms sampled at the renderer's shutter strata.
//! Keep transforms per object, never copies of the static mesh or texture set.
use super::{DMat4, DVec3, Result, Scene, V, Value, Warnings, cycles};
use std::{collections::HashMap, ops::Range};

const BINS: usize = 16;
struct Key {
    p: [f64; 9],
    interpolation: i32,
}
struct Channel {
    path: String,
    index: usize,
    keys: Vec<Key>,
    offset: f64,
}
impl Channel {
    fn eval(&self, time: f64) -> f64 {
        let t = time - self.offset;
        let i = self.keys.partition_point(|k| k.p[3] <= t);
        if i == 0 {
            return self.keys[0].p[4];
        }
        let a = &self.keys[i - 1];
        let Some(b) = self.keys.get(i) else {
            return a.p[4];
        };
        let span = b.p[3] - a.p[3];
        match a.interpolation {
            0 => a.p[4],
            1 => a.p[4] + (b.p[4] - a.p[4]) * ((t - a.p[3]) / span),
            _ => {
                // Correct overlapping handles in time, then invert x(u) before
                // evaluating the value coordinate. The parameter is not linear time.
                let dx = (a.p[6] - a.p[3]).abs() + (b.p[3] - b.p[0]).abs();
                let scale = if dx > span { span / dx } else { 1. };
                let bezier = |u: f64, j: usize| {
                    let (p, q) = (a.p[3 + j], b.p[3 + j]);
                    let (r, s) = (p + (a.p[6 + j] - p) * scale, q + (b.p[j] - q) * scale);
                    let v = 1. - u;
                    v * v * v * p + 3. * u * v * v * r + 3. * v * u * u * s + u * u * u * q
                };
                let (mut lo, mut hi) = (0., 1.);
                for _ in 0..40 {
                    let u = (lo + hi) * 0.5;
                    if bezier(u, 0) < t { lo = u } else { hi = u }
                }
                bezier((lo + hi) * 0.5, 1)
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Actions {
    channels: HashMap<u64, Vec<Channel>>,
    pub frame: f64,
    times: Vec<f64>,
    start: f64,
    span: f64,
    rolling: Option<(f64, Vec<f64>)>,
}
impl Actions {
    pub fn new(scene: Value<'_>, warnings: &mut Warnings) -> Self {
        let frame = scene.int("r.cfra") as f64 + scene.float("r.subframe");
        let mut out = Self {
            frame,
            ..Default::default()
        };
        let span = scene.float("r.blurfac");
        if scene.int("r.mode") & 0x4000 == 0 || span <= 0. {
            return out;
        }
        let start = frame
            - span
                * match scene.int("r.motion_blur_position") {
                    1 => 0.,
                    2 => 1.,
                    _ => 0.5,
                };
        let settings = cycles(scene);
        let times: Vec<_> = (0..BINS).map(|i| (i as f64 + 0.5) / BINS as f64).collect();
        out.start = start;
        out.span = span;
        out.times = times.clone();
        if settings.get("rolling_shutter_type").copied().unwrap_or(0.) != 0. {
            out.rolling = Some((
                settings
                    .get("rolling_shutter_duration")
                    .copied()
                    .unwrap_or(0.1)
                    .clamp(0., 1.),
                times,
            ));
        }
        if let Some(curve) = scene
            .field("r.mblur_shutter_curve.cm")
            .and_then(|v| v.items().next())
            && let Some(points) = curve.link("curve")
            && points.items().any(|v| v.float("y") != 1.)
        {
            warnings.insert("custom shutter curve uses uniform exposure");
        }
        out
    }
    pub fn read(&mut self, ob: Value<'_>, warnings: &mut Warnings) -> Result<()> {
        let Some(adt) = ob.link("adt") else {
            return Ok(());
        };
        if adt.link("drivers.first").is_some() || adt.link("nla_tracks.first").is_some() {
            warnings.insert("drivers and NLA blending are not evaluated");
        }
        let Some(action) = adt.link("action") else {
            return Ok(());
        };
        let mut list = Vec::new();
        for layer in action.links("layer_array") {
            if action.int("layer_array_num") != 1 || layer.float("influence") != 1. {
                warnings.insert("layered actions need Blender evaluation");
                continue;
            }
            for strip in layer.links("strip_array") {
                if strip.int("strip_type") != 0 {
                    warnings.insert("unsupported action strip");
                    continue;
                }
                let data = action
                    .links("strip_keyframe_data_array")
                    .nth(strip.int("data_index") as usize)
                    .ok_or("missing action keyframe data")?;
                for bag in data
                    .links("channelbag_array")
                    .filter(|v| v.int("slot_handle") == adt.int("slot_handle"))
                {
                    for f in bag.links("fcurve_array") {
                        list.push((f, strip.float("frame_offset")));
                    }
                }
            }
        }
        list.extend(action.list("curves.first").map(|f| (f, 0.)));
        for (f, offset) in list {
            if f.int("flag") & 16 != 0 {
                continue;
            }
            let path = f.link("rna_path").map_or("", Value::string);
            let index = f.int("array_index") as usize;
            if !matches!(
                path,
                "location"
                    | "scale"
                    | "rotation_euler"
                    | "rotation_quaternion"
                    | "delta_location"
                    | "delta_rotation_euler"
                    | "delta_scale"
            ) && !(ob.kind == "Key"
                && path.starts_with("key_blocks[")
                && path.ends_with("].value"))
                || index >= 4
            {
                warnings.insert("unsupported animation channels use saved values");
                continue;
            }
            let Some(data) = f.link("bezt") else {
                warnings.insert("sampled F-curves need Blender evaluation");
                continue;
            };
            if f.link("modifiers.first").is_some() || f.int("extend") != 0 {
                warnings.insert("F-curve modifiers and extrapolation need Blender evaluation");
            }
            let mut keys = vec![];
            for k in data.items() {
                let interpolation = k.int("ipo");
                if !(0..=2).contains(&interpolation) {
                    warnings.insert("unsupported F-curve easing");
                    keys.clear();
                    break;
                }
                keys.push(Key {
                    p: k.floats("vec")?,
                    interpolation,
                });
            }
            if keys.is_empty() {
                continue;
            }
            if !keys.windows(2).all(|w| w[0].p[3] < w[1].p[3]) {
                return Err("unordered Blender keyframes".into());
            }
            self.channels.entry(ob.address).or_default().push(Channel {
                path: path.to_owned(),
                index,
                keys,
                offset,
            });
        }
        Ok(())
    }
    pub fn shape(&self, key: Value<'_>, block: Value<'_>) -> (f64, Vec<f64>) {
        let path = format!("key_blocks[{:?}].value", block.text("name"));
        let Some(c) = self
            .channels
            .get(&key.address)
            .and_then(|v| v.iter().find(|c| c.path == path))
        else {
            return (block.float("curval"), vec![]);
        };
        let base = c.eval(self.frame);
        let keys = [0., 0.5, 1.].map(|t| c.eval(self.start + self.span * t));
        let delta = self
            .times
            .iter()
            .map(|t| {
                let u = t * 2.;
                let i = (u as usize).min(1);
                keys[i] + (keys[i + 1] - keys[i]) * (u - i as f64) - base
            })
            .collect();
        (base, delta)
    }
    pub fn values<const N: usize>(&self, ob: Value<'_>, key: &str, time: f64) -> Result<[f64; N]> {
        let mut v = ob.floats(key)?;
        let path = match key {
            "loc" => "location",
            "rot" => "rotation_euler",
            "size" => "scale",
            "quat" => "rotation_quaternion",
            "dloc" => "delta_location",
            "drot" => "delta_rotation_euler",
            "dscale" => "delta_scale",
            _ => return Ok(v),
        };
        if let Some(channels) = self.channels.get(&ob.address) {
            for c in channels.iter().filter(|c| c.path == path && c.index < N) {
                v[c.index] = c.eval(time);
            }
        }
        Ok(v)
    }
    pub fn track(
        &self,
        motion: &mut Motion,
        ob: Value<'_>,
        base: DMat4,
        range: Range<usize>,
        camera: bool,
    ) -> Result<()> {
        if self.times.is_empty() || self.channels.is_empty() || (range.is_empty() && !camera) {
            return Ok(());
        }
        let mut ancestor = Some(ob);
        while let Some(o) = ancestor {
            if self.channels.contains_key(&o.address) {
                break;
            }
            ancestor = o.link("parent");
        }
        if ancestor.is_none() {
            return Ok(());
        }
        let settings = cycles(ob);
        if settings.get("use_motion_blur") == Some(&0.) {
            return Ok(());
        }
        let steps = if camera {
            2
        } else {
            1usize << (settings.get("motion_steps").copied().unwrap_or(1.) as usize).clamp(1, 7)
        };
        let samples = (0..=steps)
            .map(|k| {
                super::transform_at(
                    ob,
                    0,
                    self,
                    self.start + self.span * k as f64 / steps as f64,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let inverse = base.inverse();
        let mut keys = Vec::new();
        for &t in &self.times {
            // Cycles interpolates the object's authored motion keys, even
            // when the underlying animation curve is nonlinear.
            let u = t * steps as f64;
            let j = (u as usize).min(steps - 1);
            let (a, b) = (samples[j], samples[j + 1]);
            let m = if a == b {
                a
            } else {
                let w = u - j as f64;
                let (sa, qa, pa) = a.to_scale_rotation_translation();
                let (sb, qb, pb) = b.to_scale_rotation_translation();
                DMat4::from_scale_rotation_translation(
                    sa.lerp(sb, w),
                    qa.normalize().slerp(qb.normalize(), w),
                    pa.lerp(pb, w),
                )
            };
            if !m.is_finite() || m.determinant() == 0. || !inverse.is_finite() {
                return Err("singular animated transform".into());
            }
            keys.push(if camera { m } else { m * inverse });
        }
        if camera {
            motion.camera = keys
        } else {
            motion.transforms.push((range, keys))
        }
        Ok(())
    }
    pub fn attach(self, scene: &mut Scene, motion: Motion) {
        if !motion.transforms.is_empty() || !motion.camera.is_empty() || !motion.deform.is_empty() {
            scene.shutter = Some(std::sync::Arc::new(super::super::shutter::Shutter::native(
                motion,
                self.rolling,
                BINS,
            )));
        }
    }
}
#[derive(Default)]
pub(crate) struct Motion {
    transforms: Vec<(Range<usize>, Vec<DMat4>)>,
    camera: Vec<DMat4>,
    pub(super) deform: Vec<super::deform::Deformation>,
}
impl Motion {
    pub(crate) fn apply(&self, s: &mut Scene, index: usize, gpu: bool) -> Result<()> {
        let v = |p: DVec3| V(p.x, p.y, p.z);
        if let Some(m) = self.camera.get(index) {
            s.eye = v(m.w_axis.truncate());
            s.target = s.eye - v(m.z_axis.truncate().normalize());
            s.up = v(m.y_axis.truncate().normalize());
        }
        for d in &self.deform {
            d.apply(s, index, gpu)?
        }
        for (range, keys) in &self.transforms {
            let m = keys[index];
            let n = m.inverse().transpose();
            let point = |p: V| v(m.transform_point3(DVec3::from_array(p.array())));
            let scale = (m.x_axis.truncate().length_squared()
                + m.y_axis.truncate().length_squared()
                + m.z_axis.truncate().length_squared())
            .sqrt()
                / 3f64.sqrt();
            for tri in &mut s.triangles[range.clone()] {
                super::super::geometry::vertices(tri, [tri.a, tri.b, tri.c].map(point), gpu)?;
                if tri.has_radii() {
                    tri.radii = tri.radii.map(|r| r * scale as f32);
                }
                if let Some(t) = &mut tri.curve_tangents {
                    **t = t.map(|p| {
                        v(m.transform_vector3(DVec3::from_array(p.array()))
                            .normalize_or_zero())
                    });
                }
                if let Some(i) = tri.smooth {
                    s.normals[i] = s.normals[i].map(|p| {
                        v(n.transform_vector3(DVec3::from_array(p.array()))
                            .normalize_or_zero())
                    });
                }
            }
        }
        if !self.transforms.is_empty() || !self.deform.is_empty() {
            crate::shader::raycast::attach(s)?;
        }
        Ok(())
    }
}
