//! Only decode packed images referenced by a supported binding. Never resolve
//! arbitrary external paths from a scene or decode unconnected reference images.
use super::{Result, Value, Warnings};
use crate::Image;
use image::ImageReader;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Cursor;

pub(super) fn input<'a>(node: Value<'a>, name: &str) -> Option<Value<'a>> {
    node.list("inputs.first")
        .find(|s| s.text("name") == name)?
        .link("link")?
        .link("fromnode")
}
#[derive(Default)]
pub(super) struct Assets<'a> {
    pub materials: HashMap<u64, Binding>,
    pub points: HashMap<u64, usize>,
    pub layouts: HashMap<usize, super::graph::Layout>,
    pub images: HashMap<u64, Image>,
    pending: Vec<(&'a [u8], Image)>,
    pixels: usize,
}
impl Assets<'_> {
    // Reserve each image once. Workers decode only referenced images and write
    // disjoint slices of the renderer's final texture buffer in bottom-up order.
    pub fn decode(self) -> Result<Vec<[f32; 3]>> {
        let mut pixels = vec![[0.; 3]; self.pixels];
        let mut remaining = pixels.as_mut_slice();
        let mut jobs = Vec::new();
        for (data, image) in self.pending {
            let (out, next) = remaining.split_at_mut(image.width * image.height);
            remaining = next;
            jobs.push((data, image, out));
        }
        jobs.into_par_iter()
            .try_for_each(|(data, image, out)| -> Result<()> {
                let decoded = image::load_from_memory(data).map_err(|e| e.to_string())?;
                let stride = image.width * 3;
                match decoded {
                    image::DynamicImage::ImageRgb8(rgb) => {
                        for (dst, src) in out
                            .chunks_exact_mut(image.width)
                            .zip(rgb.as_raw().rchunks_exact(stride))
                        {
                            for (pixel, bytes) in dst.iter_mut().zip(src.as_chunks::<3>().0) {
                                *pixel = bytes.map(|x| x as f32 / 255.);
                            }
                        }
                    }
                    other => {
                        let rgb = other.into_rgb32f();
                        for (dst, src) in out
                            .chunks_exact_mut(image.width)
                            .zip(rgb.as_raw().rchunks_exact(stride))
                        {
                            dst.copy_from_slice(src.as_chunks::<3>().0);
                        }
                    }
                }
                Ok(())
            })?;
        Ok(pixels)
    }
}
pub(super) fn packed<'a>(
    p: &mut Assets<'a>,
    node: Value<'a>,
    warnings: &mut Warnings,
) -> Result<Option<Image>> {
    if node.text("idname") != "ShaderNodeTexImage" {
        return Ok(None);
    }
    let Some(id) = node.link("id") else {
        return Ok(None);
    };
    let key = id.address;
    if let Some(image) = p.images.get(&key) {
        return Ok(Some(*image));
    }
    let Some(file) = id
        .link("packedfiles.first")
        .and_then(|item| item.link("packedfile"))
        .or_else(|| id.link("packedfile"))
    else {
        warnings.insert("external images omitted");
        return Ok(None);
    };
    let data = file
        .link("data")
        .and_then(|v| v.bytes.get(..file.int("size") as usize))
        .ok_or("invalid packed image size")?;
    let reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    if !matches!(
        reader.format(),
        Some(image::ImageFormat::Png | image::ImageFormat::Jpeg)
    ) {
        warnings.insert("only packed PNG and JPEG textures are supported");
        return Ok(None);
    }
    let decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    use image::ImageDecoder;
    let (w, h) = decoder.dimensions();
    let (width, height) = (w as usize, h as usize);
    let offset = p.pixels;
    if width == 0 || height == 0 || width * height > 64 << 20 || offset + width * height > 128 << 20
    {
        return Err("oversized packed texture set".into());
    }
    let image = Image {
        offset,
        width,
        height,
        srgb: id.text("colorspace_settings.name") == "sRGB",
    };
    p.pending.push((data, image));
    p.pixels += width * height;
    p.images.insert(key, image);
    Ok(Some(image))
}
#[derive(Default, Clone, Copy)]
pub(super) struct Binding {
    pub index: usize,
    pub base: Option<Image>,
    pub mr: Option<Image>,
    pub skip: bool,
    pub uv: bool,
}
pub(super) fn principled<'a>(
    p: &mut Assets<'a>,
    node: Value<'a>,
    bind: &mut Binding,
    warnings: &mut Warnings,
) -> Result<()> {
    if let Some(mut base) = input(node, "Base Color") {
        if base.text("idname") == "ShaderNodeMixRGB"
            && let Some(first) = input(base, "Color1")
        {
            warnings.insert("color mixes use the first texture");
            base = first;
        }
        bind.base = packed(p, base, warnings)?;
    }
    if let (Some(r), Some(m)) = (input(node, "Roughness"), input(node, "Metallic"))
        && r.address == m.address
        && r.text("idname") == "ShaderNodeSeparateXYZ"
        && let Some(tex) = input(r, "Vector")
    {
        let channel = |key| {
            node.list("inputs.first")
                .find(|s| s.text("name") == key)?
                .link("link")?
                .link("fromsock")
                .map(|s| s.text("name"))
        };
        if channel("Roughness") == Some("X") && channel("Metallic") == Some("Y") {
            bind.mr = packed(p, tex, warnings)?.map(|image| Image {
                srgb: false,
                ..image
            });
        }
    }
    Ok(())
}
// Match the existing image_emission primitive only for a squared image and
// max(diffuse_depth * scale + bias, floor). Other graphs use the usual fallback.
pub(super) fn emission<'a>(
    p: &mut Assets<'a>,
    node: Value<'a>,
    bind: &mut Binding,
    warnings: &mut Warnings,
) -> Result<Option<String>> {
    let Some(square) = input(node, "Color")
        .filter(|n| n.text("idname") == "ShaderNodeVectorMath" && n.int("custom1") == 2)
    else {
        return Ok(None);
    };
    let mut factors = square
        .list("inputs.first")
        .take(2)
        .filter_map(|s| s.link("link")?.link("fromnode"));
    let (Some(a), Some(b)) = (factors.next(), factors.next()) else {
        return Ok(None);
    };
    if a.address != b.address {
        return Ok(None);
    }
    let math = |n: Value<'_>, op| n.text("idname") == "ShaderNodeMath" && n.int("custom1") == op;
    let Some(max) = input(node, "Strength").filter(|&n| math(n, 13)) else {
        return Ok(None);
    };
    let Some(add) = input(max, "Value").filter(|&n| math(n, 0)) else {
        return Ok(None);
    };
    let Some(mul) = input(add, "Value").filter(|&n| math(n, 2)) else {
        return Ok(None);
    };
    let Some(link) = mul.list("inputs.first").next().and_then(|s| s.link("link")) else {
        return Ok(None);
    };
    if !link
        .link("fromnode")
        .is_some_and(|n| n.text("idname") == "ShaderNodeLightPath")
        || !link
            .link("fromsock")
            .is_some_and(|s| s.text("name") == "Diffuse Depth")
    {
        return Ok(None);
    }
    let second = |n: Value<'_>| {
        n.list("inputs.first")
            .nth(1)?
            .link("default_value")
            .map(|v| v.float("value"))
    };
    let (Some(scale), Some(bias), Some(floor)) = (second(mul), second(add), second(max)) else {
        return Ok(None);
    };
    bind.base = packed(p, a, warnings)?;
    Ok(bind
        .base
        .map(|_| format!(" image_emission {scale} {bias} {floor}")))
}
