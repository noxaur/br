//! Per-ray state shared by all surface closures. Transparent traversal and
//! portal jumps never charge a scattering budget or resample roulette.
use br::{PathState, Scene, Vec3};

#[derive(Default)]
pub struct Transport {
    pub path: PathState,
    pub inside: u32,
    pub portals: usize,
    pub mesh_pdf: Option<f64>,
    pub min_pdf: f64,
    pub passed_distance: f64,
    pub analytic: Option<super::LightRay>,
    pub world: f64,
    last_trial: usize,
}

pub fn cross(inside: u32, slot: u8, enter: bool) -> u32 {
    let bit = 1 << (slot - 1);
    if enter { inside | bit } else { inside & !bit }
}

impl Transport {
    fn camera_inside(s: &Scene, o: Vec3) -> u32 {
        let mut inside = s.camera_media;
        if s.closed_media != 0 {
            let d = Vec3(1., 0.373, 0.511);
            let mut distances = [f64::INFINITY; 32];
            inside &= !s.closed_media;
            for tri in &s.triangles {
                let Some(&slot) = s.boundaries.get(&tri.material) else {
                    continue;
                };
                let bit = 1u32 << (slot - 1);
                if s.closed_media & bit == 0 {
                    continue;
                }
                let p = d.cross(tri.e2);
                let det = tri.e1.dot(p);
                if det == 0. {
                    continue;
                }
                let q = o - tri.a;
                let u = q.dot(p) / det;
                let v = d.dot(q.cross(tri.e1)) / det;
                if u >= 0. && v >= 0. && u + v <= 1. {
                    let t = tri.e2.dot(q.cross(tri.e1)) / det;
                    let nearest = &mut distances[slot as usize - 1];
                    if t > 0. && t < *nearest {
                        *nearest = t;
                        inside = cross(inside, slot, det < 0.);
                    }
                }
            }
        }
        inside
    }

    pub fn camera(s: &Scene, o: Vec3, at_eye: &std::sync::OnceLock<u32>) -> Self {
        // Only identical origins can share containment. Lens, stereo,
        // orthographic and near-clipped rays may straddle an interface.
        let inside = if s.closed_media == 0 {
            s.camera_media
        } else if o == s.eye {
            *at_eye.get_or_init(|| Self::camera_inside(s, o))
        } else {
            Self::camera_inside(s, o)
        };
        Self {
            inside,
            min_pdf: f64::INFINITY,
            world: f64::from(!s.world_no_camera),
            ..Self::default()
        }
    }

    /// Among enclosing, strictly nested shells, the smallest bounds belong
    /// to the immediate exterior of the interface being crossed.
    pub fn exterior_ior(&self, s: &Scene, slot: u8) -> f32 {
        let mut span = f64::INFINITY;
        let mut ior = 1.;
        if s.closed_media & (1 << (slot - 1)) == 0 {
            return 1.;
        }
        for m in &s.media[s.outside_media..] {
            let index = m.boundary as usize - 1;
            let next = (m.max - m.min).array().iter().sum::<f64>();
            if m.boundary != slot
                && self.inside & (1 << index) != 0
                && next < span
                && s.interior_ior[index] > 0.
            {
                span = next;
                ior = s.interior_ior[index];
            }
        }
        ior
    }

    pub fn can_scatter(&self, s: &Scene, depth: usize) -> bool {
        let [d, g, t] = s.surface_bounces.unwrap_or([depth as u32; 3]);
        self.path.depth < depth
            && self.path.diffuse <= d
            && self.path.glossy <= g
            && self.path.transmission <= t
    }

    pub fn scatter(&mut self, s: &Scene, diffuse: bool, reflected: bool) {
        let p = &mut self.path;
        p.depth += 1;
        p.singular = false;
        p.from_diffuse = diffuse;
        p.transmitted = !diffuse && !reflected;
        let hidden = if diffuse {
            p.diffuse += 1;
            s.world_no_diffuse
        } else if reflected {
            p.glossy += 1;
            s.world_no_glossy
        } else {
            p.transmission += 1;
            s.world_no_transmission
        };
        self.world = f64::from(!hidden);
    }

    /// Translucent scatter: Cycles labels it LABEL_TRANSMIT | LABEL_DIFFUSE (kernel/closure/bsdf_diffuse.h),
    /// so it counts as a transmission bounce on a ray that is both diffuse and transmitted, and a world
    /// hidden from either kind of ray is hidden from it.
    pub fn scatter_translucent(&mut self, s: &Scene) {
        let p = &mut self.path;
        p.depth += 1;
        p.singular = false;
        p.from_diffuse = true;
        p.transmitted = true;
        p.transmission += 1;
        self.world = f64::from(!(s.world_no_diffuse || s.world_no_transmission));
    }

    pub fn survive(
        &mut self,
        s: &Scene,
        weight: &mut Vec3,
        draw: impl FnOnce(usize) -> f64,
    ) -> bool {
        let depth = self.path.depth;
        if depth <= self.last_trial
            || depth
                <= s.roulette
                    .unwrap_or(if s.cycles_box { 1 } else { usize::MAX })
        {
            return true;
        }
        self.last_trial = depth;
        let p = weight.map(f64::abs).largest().sqrt().min(1.);
        if draw(depth) >= p {
            return false;
        }
        *weight = *weight * p.recip();
        true
    }
}
