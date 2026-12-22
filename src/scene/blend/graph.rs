//! Lower connected Blender sockets into the renderer's typed shader program.
//! Cache expressions per material. Geometry attributes remain instance-local.
use super::{
    textures::{self, Assets},
    *,
};
use crate::shader::Builder;

#[derive(Clone, PartialEq)]
pub(super) enum Attribute {
    Local,
    Intercept,
    StrandAxis,
    Major,
    Height,
    NormalScale,
    Generated,
    NormalColumn(usize),
    Radial(usize),
    Named(String),
}
#[derive(Default)]
pub(super) struct Layout {
    pub attrs: Vec<Attribute>,
    pub uv: bool,
    pub per_object: bool,
    pub absorption: Option<DVec3>,
}
struct Graph<'a, 'b> {
    assets: &'b mut Assets<'a>,
    warnings: &'b mut Warnings,
    layout: Layout,
    builder: Builder,
    ids: HashMap<String, String>,
    outputs: HashMap<u64, String>,
    depth: usize,
    object: i32,
    emissive: bool,
    displaced: Option<String>,
}
fn linked(n: Value<'_>, key: &str) -> bool {
    textures::input(n, key).is_some()
}
fn active(n: Value<'_>, key: &str) -> bool {
    linked(n, key) || scalar(n, key, 0.) != 0.
}
fn new_graph<'a, 'b>(
    assets: &'b mut Assets<'a>,
    warnings: &'b mut Warnings,
    object: i32,
) -> Graph<'a, 'b> {
    Graph {
        assets,
        warnings,
        layout: Layout::default(),
        builder: Builder::default(),
        ids: HashMap::new(),
        outputs: HashMap::new(),
        depth: 0,
        object,
        displaced: None,
        emissive: false,
    }
}
pub(super) fn displacement(id: Value<'_>) -> Option<Value<'_>> {
    let output = super::shader_output(id, "ShaderNodeOutputMaterial")?;
    textures::input(output, "Displacement")
}
pub(super) fn height_field<'a>(
    node: Value<'a>,
    assets: &mut Assets<'a>,
    warnings: &mut Warnings,
) -> Result<(crate::shader::ValueProgram<1>, Vec<Attribute>)> {
    let mut g = new_graph(assets, warnings, -1);
    let height = g.get(node, "Height")?;
    if g.layout.uv
        || g.layout
            .attrs
            .iter()
            .any(|a| !matches!(a, Attribute::Local | Attribute::Generated))
        || g.ids
            .keys()
            .any(|op| op.starts_with("image ") || op.starts_with("bevel "))
    {
        return Err("unsupported displacement field inputs".into());
    }
    g.builder.scalar_register(&height)?;
    Ok((g.builder.into_values([&height])?, g.layout.attrs))
}
pub(super) fn compile<'a>(
    p: &mut Parser,
    id: Value<'a>,
    root: Value<'a>,
    assets: &mut Assets<'a>,
    warnings: &mut Warnings,
) -> Result<Binding> {
    let mut g = new_graph(assets, warnings, p.object);
    if let Some(node) = displacement(id)
        && id.int("displacement_method") != 1
    {
        if node.text("idname") == "ShaderNodeDisplacement"
            && !linked(node, "Normal")
            && !linked(node, "Midlevel")
        {
            g.bump_displacement(node, id.int("displacement_method") == 2)?;
        } else {
            g.warnings.insert("unsupported displacement bump omitted");
        }
    }
    if let Some(vol) = volume::volume(id) {
        if vol.text("idname") != "ShaderNodeVolumeAbsorption"
            || linked(vol, "Density")
            || linked(vol, "Color")
        {
            return Err("unsupported interior volume".into());
        }
        g.layout.absorption = Some(
            (DVec3::ONE - color(vol, "Color").ok_or("missing absorption")?)
                * scalar(vol, "Density", 1.),
        );
        g.layout.per_object = true;
    }
    let result = g.node(root, "Shader")?;
    g.builder.bind("surface", &result, false)?;
    let index = p.scene.materials.len();
    let emission = if !g.emissive {
        ""
    } else if cycles(id).get("emission_sampling") == Some(&0.) {
        " emission 1 1 1 nomis"
    } else {
        " emission 1 1 1"
    };
    p.record(&format!("mat m{index} 0 0 0{emission}"), 1)?;
    p.shaders.insert(index, g.builder);
    let uv = g.layout.uv;
    g.assets.layouts.insert(index, g.layout);
    Ok(Binding {
        index,
        uv,
        ..Default::default()
    })
}
macro_rules! emit {
    ($g:expr,$($a:tt)*)=>{$g.emit(format!($($a)*))?}
}
impl<'a> Graph<'a, '_> {
    fn emit(&mut self, expr: String) -> Result<String> {
        if let Some(id) = self.ids.get(&expr) {
            return Ok(id.clone());
        }
        let id = format!("n{}", self.ids.len());
        let mut words = expr.split_ascii_whitespace();
        let op = words.next().ok_or("empty shader operation")?;
        self.builder
            .node(&id, op, &words.collect::<Vec<_>>(), |name| {
                self.assets.images.get(&name.parse().ok()?).copied()
            })
            .map_err(|e| format!("{expr}: {e}"))?;
        self.ids.insert(expr, id.clone());
        Ok(id)
    }
    fn attr(&mut self, key: Attribute) -> Result<String> {
        let slot = self
            .layout
            .attrs
            .iter()
            .position(|k| *k == key)
            .unwrap_or_else(|| {
                self.layout.attrs.push(key);
                self.layout.attrs.len() - 1
            });
        self.emit(format!("attribute {slot}"))
    }
    fn socket(&mut self, s: Value<'a>) -> Result<String> {
        if let Some(l) = s.link("link") {
            let out = l.link("fromsock").ok_or("missing output")?;
            let source = l.link("fromnode").ok_or("missing source")?;
            if let Some(id) = self.outputs.get(&out.address) {
                return Ok(id.clone());
            }
            if self.depth >= 64 {
                return Err("cyclic or excessive shader graph".into());
            }
            self.depth += 1;
            let id = self.node(source, out.text("name"))?;
            self.depth -= 1;
            self.outputs.insert(out.address, id.clone());
            return Ok(id);
        }
        if s.text("name") == "Normal" {
            return self.emit("normal".into());
        }
        let v = s.link("default_value").ok_or("missing socket default")?;
        match v.kind {
            "bNodeSocketValueFloat" => self.emit(format!("value {}", v.float("value"))),
            "bNodeSocketValueVector" | "bNodeSocketValueRGBA" => self.emit(format!(
                "color {}",
                triple(DVec3::from_array(v.floats("value")?))
            )),
            _ => Err(format!("unsupported socket {}", v.kind)),
        }
    }
    fn get(&mut self, n: Value<'a>, name: &str) -> Result<String> {
        self.socket(
            n.list("inputs.first")
                .find(|s| s.text("name") == name)
                .ok_or_else(|| format!("missing {name}"))?,
        )
    }
    fn at(&mut self, n: Value<'a>, i: usize) -> Result<String> {
        self.socket(
            n.list("inputs.first")
                .nth(i)
                .ok_or("missing shader socket")?,
        )
    }
    fn dot(&mut self, a: &str, b: &str) -> Result<String> {
        let p = emit!(self, "mul {a} {b}");
        let x = emit!(self, "x {p}");
        let y = emit!(self, "y {p}");
        let z = emit!(self, "z {p}");
        let xy = emit!(self, "add {x} {y}");
        self.emit(format!("add {xy} {z}"))
    }
    fn project(&mut self, v: &str, axis: &str) -> Result<String> {
        let d = self.dot(v, axis)?;
        let parallel = emit!(self, "mul {axis} {d}");
        let cross = emit!(self, "sub {v} {parallel}");
        self.unit(&cross)
    }
    fn unit(&mut self, v: &str) -> Result<String> {
        let square = emit!(self, "mul {v} {v}");
        let x = emit!(self, "x {square}");
        let y = emit!(self, "y {square}");
        let z = emit!(self, "z {square}");
        let xy = emit!(self, "add {x} {y}");
        let sum = emit!(self, "add {xy} {z}");
        let len = emit!(self, "sqrt {sum}");
        self.emit(format!("div {v} {len}"))
    }
    fn remap(&mut self, x: &str, a: &str, b: &str, clamp: bool) -> Result<String> {
        let dx = emit!(self, "sub {x} {a}");
        let span = emit!(self, "sub {b} {a}");
        let t = emit!(self, "div {dx} {span}");
        if !clamp {
            return Ok(t);
        }
        let zero = emit!(self, "value 0");
        let one = emit!(self, "value 1");
        self.emit(format!("clamp {t} {zero} {one}"))
    }
    fn bump_displacement(&mut self, node: Value<'a>, residual: bool) -> Result<()> {
        let mut height = self.get(node, "Height")?;
        let mut distance = self.get(node, "Scale")?;
        if residual {
            let attr = self.attr(Attribute::Height)?;
            let linear = emit!(self, "x {attr}");
            height = emit!(self, "sub {height} {linear}");
        }
        if node.int("custom1") == 1 {
            let v = self.attr(Attribute::NormalScale)?;
            let scale = emit!(self, "x {v}");
            distance = emit!(self, "mul {distance} {scale}");
        }
        let n = emit!(self, "normal");
        let w = emit!(self, "value 0.1");
        let one = emit!(self, "value 1");
        self.displaced = Some(emit!(self, "bump {height} {one} {distance} {w} {n}"));
        Ok(())
    }
    fn node(&mut self, n: Value<'a>, out: &str) -> Result<String> {
        let kind = n.text("idname");
        let storage = || n.link("storage").ok_or("missing shader storage");
        let zero = emit!(self, "value 0");
        let one = emit!(self, "value 1");
        let result = match kind {
            "ShaderNodeUVMap" | "ShaderNodeTexCoord" if out == "UV" => {
                self.layout.uv = true;
                emit!(self, "uv")
            }
            "ShaderNodeTexCoord" if out == "Object" && n.link("id").is_none() => {
                self.attr(Attribute::Local)?
            }
            "ShaderNodeTexCoord" if out == "Generated" => self.attr(Attribute::Generated)?,
            "ShaderNodeNewGeometry" if out == "Position" => emit!(self, "position"),
            "ShaderNodeAttribute" if out == "Factor" => {
                let v = self.attr(Attribute::Named(storage()?.text("name").to_owned()))?;
                emit!(self, "x {v}")
            }
            "ShaderNodeTexImage" if out == "Color" => {
                let st = storage()?;
                let filter = match (st.int("interpolation"), st.int("extension")) {
                    (0, 0) => "linear",
                    (0, 1) => "linear_extend",
                    (1, 0) => "closest",
                    (1, 1) => "closest_extend",
                    _ => return Err("image sampling mode".into()),
                };
                if st.int("projection") != 0 {
                    return Err("image projection".into());
                }
                textures::packed(self.assets, n, self.warnings)?.ok_or("missing packed image")?;
                let key = n.link("id").ok_or("missing image")?.address;
                let uv = if linked(n, "Vector") {
                    self.get(n, "Vector")?
                } else {
                    self.layout.uv = true;
                    emit!(self, "uv")
                };
                emit!(self, "image {key} {filter} {uv}")
            }
            "ShaderNodeTexWave" => {
                let st = storage()?;
                let mode = if st.int("wave_type") == 1 {
                    4 + st.int("rings_direction")
                } else {
                    st.int("bands_direction")
                } + 8 * st.int("wave_profile");
                let p = if linked(n, "Vector") {
                    self.get(n, "Vector")?
                } else {
                    self.attr(Attribute::Generated)?
                };
                let mut args = vec![];
                for key in [
                    "Scale",
                    "Distortion",
                    "Detail",
                    "Detail Scale",
                    "Detail Roughness",
                    "Phase Offset",
                ] {
                    args.push(self.get(n, key)?)
                }
                // Wave Color is grayscale. Float sockets receive the same value as Factor.
                emit!(self, "wave {mode} {p} {}", args.join(" "))
            }
            "ShaderNodeHairInfo" if out == "Intercept" => {
                let v = self.attr(Attribute::Intercept)?;
                emit!(self, "x {v}")
            }
            "ShaderNodeBsdfHairPrincipled" => {
                let st = storage()?;
                let huang = st.int("model") == 1;
                let r = self.get(n, "Roughness")?;
                let radial = if huang {
                    r.clone()
                } else {
                    self.get(n, "Radial Roughness")?
                };
                let ior = self.get(n, "IOR")?;
                let offset = self.get(n, "Offset")?;
                let sigma = match st.int("parametrization") {
                    2 => self.get(n, "Absorption Coefficient")?,
                    0 | 1 => {
                        let melanin = st.int("parametrization") == 1;
                        let rgb = self.get(n, if melanin { "Tint" } else { "Color" })?;
                        let mut scale = emit!(self, "value 0.245");
                        for c in [5.574, -10.73, 2.532, -0.215, 5.969] {
                            let k = emit!(self, "value {c}");
                            let m = emit!(self, "mul {scale} {radial}");
                            scale = emit!(self, "add {m} {k}");
                        }
                        let floor = emit!(self, "value 1e-37");
                        let color = emit!(self, "max {rgb} {floor}");
                        let log = emit!(self, "ln {color}");
                        let x = emit!(self, "div {log} {scale}");
                        let absorption = emit!(self, "mul {x} {x}");
                        if melanin {
                            let m = self.get(n, "Melanin")?;
                            let redness = self.get(n, "Melanin Redness")?;
                            let remain = emit!(self, "sub {one} {m}");
                            let limit = emit!(self, "value 0.0001");
                            let remain = emit!(self, "max {remain} {limit}");
                            let log = emit!(self, "ln {remain}");
                            let a = emit!(self, "color 0.506 0.841 1.653");
                            let b = emit!(self, "color 0.343 0.733 1.924");
                            let pigment = emit!(self, "mix {redness} {a} {b}");
                            let term = emit!(self, "mul {log} {pigment}");
                            emit!(self, "sub {absorption} {term}")
                        } else {
                            absorption
                        }
                    }
                    _ => return Err("unknown hair parametrization".into()),
                };
                if active(n, "Random Roughness") || active(n, "Random Color") {
                    self.warnings.insert("hair random variation omitted");
                }
                if huang {
                    let aspect = self.get(n, "Aspect Ratio")?;
                    let a = self.get(n, "Reflection")?;
                    let b = self.get(n, "Transmission")?;
                    let c = self.get(n, "Secondary Reflection")?;
                    let w = emit!(self, "combine {a} {b} {c}");
                    if active(n, "Aspect Ratio")
                        && (linked(n, "Aspect Ratio") || scalar(n, "Aspect Ratio", 1.) != 1.)
                    {
                        let axis = self.attr(Attribute::StrandAxis)?;
                        let axis = self.unit(&axis)?;
                        let major = self.attr(Attribute::Major)?;
                        let major = self.project(&major, &axis)?;
                        let view = emit!(self, "incoming");
                        let view = self.project(&view, &axis)?;
                        let normal = emit!(self, "normal");
                        let d = self.dot(&view, &normal)?;
                        let v = self.dot(&view, &major)?;
                        let d2 = emit!(self, "mul {d} {d}");
                        let v2 = emit!(self, "mul {v} {v}");
                        let inv = emit!(self, "div {one} {aspect}");
                        let ratio = emit!(self, "min {aspect} {inv}");
                        let b2 = emit!(self, "mul {ratio} {ratio}");
                        let e2 = emit!(self, "sub {one} {b2}");
                        let offset2 = emit!(self, "mul {e2} {v2}");
                        let margin = emit!(self, "sub {d2} {offset2}");
                        let margin = emit!(self, "clamp {margin} {zero} {one}");
                        let inside = emit!(self, "ceil {margin}");
                        let white = emit!(self, "color 1 1 1");
                        let clear = emit!(self, "closure_transparent {white}");
                        let hair = emit!(
                            self,
                            "closure_hair_huang {sigma} {r} {aspect} {ior} {offset} {w} {major}"
                        );
                        emit!(self, "closure_mix {inside} {clear} {hair}")
                    } else {
                        emit!(
                            self,
                            "closure_hair_huang {sigma} {r} {aspect} {ior} {offset} {w}"
                        )
                    }
                } else {
                    let coat = self.get(n, "Coat")?;
                    emit!(
                        self,
                        "closure_hair_chiang {sigma} {r} {radial} {coat} {ior} {offset}"
                    )
                }
            }
            "ShaderNodeTexNoise" | "ShaderNodeTexGabor" => {
                let st = storage()?;
                let p = if linked(n, "Vector") {
                    self.get(n, "Vector")?
                } else {
                    self.attr(Attribute::Generated)?
                };
                let scale = self.get(n, "Scale")?;
                if kind == "ShaderNodeTexNoise" {
                    if st.int("dimensions") != 3
                        || st.int("type") != 1
                        || st.int("normalize") == 0
                        || scalar(n, "Lacunarity", 2.) != 2.
                        || linked(n, "Lacunarity")
                        || out == "Color"
                    {
                        return Err("noise mode".into());
                    }
                    let d = self.get(n, "Detail")?;
                    let r = self.get(n, "Roughness")?;
                    let t = self.get(n, "Distortion")?;
                    emit!(self, "noise {p} {scale} {d} {r} {t}")
                } else {
                    let f = self.get(n, "Frequency")?;
                    let a = self.get(n, "Anisotropy")?;
                    let mode = st.int("type");
                    let dir = if mode == 0 {
                        let angle = self.at(n, 4)?;
                        emit!(self, "combine {angle} {zero} {zero}")
                    } else {
                        self.at(n, 5)?
                    };
                    let v = emit!(self, "gabor {mode} {p} {scale} {f} {a} {dir}");
                    let axis = match out {
                        "Value" => "x",
                        "Phase" => "y",
                        _ => "z",
                    };
                    emit!(self, "{axis} {v}")
                }
            }
            "ShaderNodeValToRGB" if out == "Color" => {
                let st = storage()?;
                if st.int("ipotype") != 0 || st.int("color_mode") != 0 {
                    return Err("nonlinear color ramp".into());
                }
                let x = self.at(n, 0)?;
                let mut last: Option<(String, String)> = None;
                for stop in st
                    .field("data")
                    .ok_or("missing ramp")?
                    .items()
                    .take(st.int("tot") as usize)
                {
                    let pos = emit!(self, "value {}", stop.float("pos"));
                    let rgb = emit!(
                        self,
                        "color {} {} {}",
                        stop.float("r"),
                        stop.float("g"),
                        stop.float("b")
                    );
                    let v = if let Some((a, prev)) = last {
                        let t = self.remap(&x, &a, &pos, true)?;
                        emit!(self, "mix {t} {prev} {rgb}")
                    } else {
                        rgb
                    };
                    last = Some((pos, v));
                }
                last.ok_or("empty color ramp")?.1
            }
            "ShaderNodeSeparateXYZ" => {
                let v = self.at(n, 0)?;
                emit!(self, "{} {v}", out.to_ascii_lowercase())
            }
            "ShaderNodeMath" | "ShaderNodeVectorMath" if (0..=3).contains(&n.int("custom1")) => {
                let op = ["add", "sub", "mul", "div"][n.int("custom1") as usize];
                let a = self.at(n, 0)?;
                let b = self.at(n, 1)?;
                let v = emit!(self, "{op} {a} {b}");
                if n.int("custom2") & 1 != 0 {
                    emit!(self, "clamp {v} {zero} {one}")
                } else {
                    v
                }
            }
            "ShaderNodeMapRange" if storage()?.int("interpolation_type") == 0 => {
                let x = self.at(n, 0)?;
                let a = self.at(n, 1)?;
                let b = self.at(n, 2)?;
                let c = self.at(n, 3)?;
                let d = self.at(n, 4)?;
                let t = self.remap(&x, &a, &b, storage()?.int("clamp") != 0)?;
                emit!(self, "mix {t} {c} {d}")
            }
            "ShaderNodeMixRGB" if matches!(n.int("custom1"), 0 | 9) => {
                let f = self.at(n, 0)?;
                let a = self.at(n, 1)?;
                let mut b = self.at(n, 2)?;
                let f = emit!(self, "clamp {f} {zero} {one}");
                if n.list("inputs.first")
                    .nth(2)
                    .and_then(|s| s.link("link")?.link("fromsock"))
                    .is_some_and(|s| s.int("type") == 0)
                {
                    b = emit!(self, "combine {b} {b} {b}");
                }
                if n.int("custom1") == 9 {
                    let two = emit!(self, "value 2");
                    let half = emit!(self, "value 0.5");
                    let ab = emit!(self, "mul {a} {b}");
                    let low = emit!(self, "mul {two} {ab}");
                    let ca = emit!(self, "sub {one} {a}");
                    let cb = emit!(self, "sub {one} {b}");
                    let inv = emit!(self, "mul {ca} {cb}");
                    let inv = emit!(self, "mul {two} {inv}");
                    let high = emit!(self, "sub {one} {inv}");
                    let diff = emit!(self, "sub {half} {a}");
                    let test = emit!(self, "clamp {diff} {zero} {one}");
                    let mask = emit!(self, "ceil {test}");
                    let other = emit!(self, "sub {one} {mask}");
                    let x = emit!(self, "mul {low} {mask}");
                    let y = emit!(self, "mul {high} {other}");
                    b = emit!(self, "add {x} {y}");
                }
                emit!(self, "mix {f} {a} {b}")
            }
            "ShaderNodeNormalMap" if storage()?.int("space") == 1 => {
                let rgb = self.get(n, "Color")?;
                let strength = self.get(n, "Strength")?;
                let two = emit!(self, "value 2");
                let v = emit!(self, "mul {rgb} {two}");
                let v = emit!(self, "sub {v} {one}");
                let mut sum = None;
                for (i, axis) in ["x", "y", "z"].into_iter().enumerate() {
                    let col = self.attr(Attribute::NormalColumn(i))?;
                    let lane = emit!(self, "{axis} {v}");
                    let term = emit!(self, "mul {lane} {col}");
                    sum = Some(if let Some(prev) = sum {
                        emit!(self, "add {prev} {term}")
                    } else {
                        term
                    });
                }
                let dir = self.unit(&sum.unwrap())?;
                let back = emit!(self, "backfacing");
                let neg = emit!(self, "sub {zero} {dir}");
                let dir = emit!(self, "mix {back} {dir} {neg}");
                let normal = emit!(self, "normal");
                let s = emit!(self, "max {strength} {zero}");
                let blend = emit!(self, "mix {s} {normal} {dir}");
                self.unit(&blend)?
            }
            "ShaderNodeBevel" => {
                self.layout.per_object = true;
                let r = self.get(n, "Radius")?;
                let normal = self.get(n, "Normal")?;
                let v = emit!(self, "bevel {r} {} {}", self.object, n.int("custom1"));
                let base = emit!(self, "normal");
                let delta = emit!(self, "sub {v} {base}");
                let sum = emit!(self, "add {normal} {delta}");
                self.unit(&sum)?
            }
            "ShaderNodeBump" => {
                let h = self.get(n, "Height")?;
                let s = self.get(n, "Strength")?;
                let mut d = self.get(n, "Distance")?;
                if n.int("custom1") & 1 != 0 {
                    d = emit!(self, "sub {zero} {d}")
                }
                let w = self.get(n, "Filter Width")?;
                let normal = self.get(n, "Normal")?;
                emit!(self, "bump {h} {s} {d} {w} {normal}")
            }
            "ShaderNodeTangent" if storage()?.int("direction_type") == 0 => {
                let axis = storage()?.int("axis");
                if !(0..3).contains(&axis) {
                    return Err("invalid tangent axis".into());
                }
                let v = self.attr(Attribute::Radial(axis as usize))?;
                let normal = emit!(self, "normal");
                let proj = emit!(self, "mul {v} {normal}");
                let x = emit!(self, "x {proj}");
                let y = emit!(self, "y {proj}");
                let z = emit!(self, "z {proj}");
                let xy = emit!(self, "add {x} {y}");
                let dot = emit!(self, "add {xy} {z}");
                let offset = emit!(self, "mul {dot} {normal}");
                let tangent = emit!(self, "sub {v} {offset}");
                self.unit(&tangent)?
            }
            "ShaderNodeBsdfMetallic" if n.int("custom1") == 4 && n.int("custom2") == 0 => {
                let ior = self.get(n, "IOR")?;
                let k = self.get(n, "Extinction")?;
                let k2 = emit!(self, "mul {k} {k}");
                let a = emit!(self, "sub {ior} {one}");
                let b = emit!(self, "add {ior} {one}");
                let a = emit!(self, "mul {a} {a}");
                let b = emit!(self, "mul {b} {b}");
                let a = emit!(self, "add {a} {k2}");
                let b = emit!(self, "add {b} {k2}");
                let c = emit!(self, "div {a} {b}");
                let r = self.get(n, "Roughness")?;
                let a = self.get(n, "Anisotropy")?;
                let rot = self.get(n, "Rotation")?;
                let tangent = self.get(n, "Tangent")?;
                let t = self.get(n, "Thin Film Thickness")?;
                let film = self.get(n, "Thin Film IOR")?;
                emit!(
                    self,
                    "closure_anisotropic_multi {c} {one} {r} {a} {rot} {tangent} conductor multi_ggx {ior} {k} film {t} {film} {one}"
                )
            }
            "ShaderNodeBsdfPrincipled" => self.principled(n)?,
            "ShaderNodeBsdfGlass" => {
                let c = self.get(n, "Color")?;
                let i = self.get(n, "IOR")?;
                let r = self.get(n, "Roughness")?;
                let suffix = if self.layout.absorption.is_some() {
                    "_medium"
                } else {
                    ""
                };
                let dist = match n.int("custom1") {
                    4 => "_multi",
                    1 => "_beckmann",
                    _ => "",
                };
                emit!(self, "closure_glass{dist}{suffix} {c} {i} {r}")
            }
            "ShaderNodeMixShader" => {
                let f = self.at(n, 0)?;
                let a = self.at(n, 1)?;
                let b = self.at(n, 2)?;
                emit!(self, "closure_mix {f} {a} {b}")
            }
            "ShaderNodeBsdfTranslucent" | "ShaderNodeBsdfTransparent" | "ShaderNodeBsdfDiffuse" => {
                let c = self.get(n, "Color")?;
                let op = match kind {
                    "ShaderNodeBsdfTranslucent" => "translucent",
                    "ShaderNodeBsdfTransparent" => "transparent",
                    _ => "diffuse",
                };
                emit!(self, "closure_{op} {c}")
            }
            _ => return Err(format!("unsupported {kind}.{out}")),
        };
        Ok(result)
    }
    fn principled(&mut self, n: Value<'a>) -> Result<String> {
        let c = self.get(n, "Base Color")?;
        let m = self.get(n, "Metallic")?;
        let r = self.get(n, "Roughness")?;
        let i = self.get(n, "IOR")?;
        let one = emit!(self, "value 1");
        let zero = emit!(self, "value 0");
        let normal = if linked(n, "Normal") {
            format!(" {}", self.get(n, "Normal")?)
        } else if let Some(id) = &self.displaced {
            format!(" {id}")
        } else {
            String::new()
        };
        let mut base = if active(n, "Transmission Weight")
            || active(n, "Subsurface Weight")
            || i != emit!(self, "value 1.5")
            || scalar(n, "Specular IOR Level", 0.5) != 0.5
        {
            let mut b = emit!(self, "closure_diffuse {c}{normal}");
            if active(n, "Subsurface Weight") {
                let s = self.get(n, "Subsurface Scale")?;
                let radius = self.get(n, "Subsurface Radius")?;
                let a = self.get(n, "Subsurface Anisotropy")?;
                let w = self.get(n, "Subsurface Weight")?;
                let sub = emit!(
                    self,
                    "closure_subsurface {c} {s} {radius} walk {a} {i} {r}{normal}"
                );
                b = emit!(self, "closure_mix {w} {b} {sub}");
            }
            let tint = self.get(n, "Specular Tint")?;
            if active(n, "Specular IOR Level") {
                let level = self.get(n, "Specular IOR Level")?;
                let two = emit!(self, "value 2");
                let scale = emit!(self, "mul {two} {level}");
                let scale = emit!(self, "sqrt {scale}");
                let a = emit!(self, "sub {i} {one}");
                let d = emit!(self, "add {i} {one}");
                let ratio = emit!(self, "div {a} {d}");
                let ratio = emit!(self, "mul {ratio} {scale}");
                let limit = emit!(self, "value 0.999");
                let ratio = emit!(self, "clamp {ratio} {zero} {limit}");
                let a = emit!(self, "add {one} {ratio}");
                let d = emit!(self, "sub {one} {ratio}");
                let eta = emit!(self, "div {a} {d}");
                b = emit!(self, "closure_specular {b} {tint} {one} {r} {eta}{normal}");
            }
            let t = self.get(n, "Thin Film Thickness")?;
            let eta = self.get(n, "Thin Film IOR")?;
            if active(n, "Transmission Weight") {
                let w = self.get(n, "Transmission Weight")?;
                let dispersion = if active(n, "Transmission Dispersion Scale") {
                    let scale = self.get(n, "Transmission Dispersion Scale")?;
                    let abbe = self.get(n, "Transmission Dispersion Abbe Number")?;
                    emit!(self, "div {scale} {abbe}")
                } else {
                    zero.clone()
                };
                let tangent = emit!(self, "color 0 0 0");
                let medium = if self.layout.absorption.is_some() {
                    "_medium"
                } else {
                    ""
                };
                let glass = emit!(
                    self,
                    "closure_transmission{medium} {c} {i} {r}{normal} optics {t} {eta} {dispersion} {zero} {zero} {tangent}"
                );
                b = emit!(self, "closure_mix {w} {b} {glass}");
            }
            if active(n, "Metallic") {
                let metal = emit!(
                    self,
                    "closure_principled_multi {c} {one} {r}{normal} film {t} {eta} {i}"
                );
                b = emit!(self, "closure_mix {m} {b} {metal}");
            }
            b
        } else {
            let film = if active(n, "Thin Film Thickness") {
                let t = self.get(n, "Thin Film Thickness")?;
                let eta = self.get(n, "Thin Film IOR")?;
                format!(" film {t} {eta} {i}")
            } else {
                String::new()
            };
            emit!(self, "closure_principled_multi {c} {m} {r}{normal}{film}")
        };
        if active(n, "Emission Strength") {
            self.emissive = true;
            let color = self.get(n, "Emission Color")?;
            let s = self.get(n, "Emission Strength")?;
            let e = emit!(self, "closure_emission {color} {s}");
            base = emit!(self, "closure_add {base} {e}");
        }
        if active(n, "Coat Weight") {
            let tint = self.get(n, "Coat Tint")?;
            let w = self.get(n, "Coat Weight")?;
            let rough = self.get(n, "Coat Roughness")?;
            let ior = self.get(n, "Coat IOR")?;
            base = emit!(self, "closure_coat {base} {tint} {w} {rough} {ior}");
        }
        if active(n, "Sheen Weight") {
            let tint = self.get(n, "Sheen Tint")?;
            let w = self.get(n, "Sheen Weight")?;
            let rough = self.get(n, "Sheen Roughness")?;
            base = emit!(self, "closure_sheen {base} {tint} {w} {rough}");
        }
        if linked(n, "Alpha") || scalar(n, "Alpha", 1.) != 1. {
            let a = self.get(n, "Alpha")?;
            let white = emit!(self, "color 1 1 1");
            let tr = emit!(self, "closure_transparent {white}");
            base = emit!(self, "closure_mix {a} {tr} {base}");
        }
        Ok(base)
    }
}
