//! A shutter sample is a complete evaluated scene. Unchanged runs reference the
//! base by line number so large static textures and meshes are only stored once.
//! Keep the source in memory for split passes, including non-seekable input.
use super::{Parser, Result, Scene};
use std::{io::BufRead, ops::Range, sync::Arc};

pub struct Shutter {
    native: Option<super::blend::animation::Motion>,
    base: Vec<String>,
    samples: Vec<Vec<Record>>,
    gpu: bool,
    rolling: Option<(f64, Vec<f64>)>,
}

enum Record {
    Copy(Range<usize>),
    Literal(String),
}

impl Shutter {
    pub(super) fn native(
        motion: super::blend::animation::Motion,
        rolling: Option<(f64, Vec<f64>)>,
        count: usize,
    ) -> Self {
        Self {
            native: Some(motion),
            rolling,
            gpu: false,
            base: vec![],
            samples: (0..count).map(|_| vec![]).collect(),
        }
    }
    fn parser(&self) -> Parser {
        Parser {
            object: -1,
            gpu: self.gpu,
            ..Default::default()
        }
    }

    fn parse(&self, index: usize) -> Result<Scene> {
        let mut p = self.parser();
        let mut n = 0;
        let mut accept = |line: &str| {
            n += 1;
            p.record(line, n)
        };
        for record in &self.samples[index] {
            match record {
                Record::Copy(range) => {
                    for line in &self.base[range.clone()] {
                        accept(line)?;
                    }
                }
                Record::Literal(line) => accept(line)?,
            }
        }
        Scene::finish(p)
    }

    pub(crate) fn count(&self) -> u32 {
        self.samples.len() as u32
    }

    // PFM rows start at the bottom. Cycles exposes the top scanline first,
    // then shifts the shaped response by the row's readout time.
    pub(crate) fn scanlines(&self, k: u32, count: u32, height: usize) -> Option<Vec<u32>> {
        let (duration, times) = self.rolling.as_ref()?;
        let quantile = times[((2 * k + 1) * self.count() / (2 * count)) as usize];
        Some(
            (0..height)
                .map(|y| {
                    let row = 1. - y as f64 / height as f64;
                    let t = duration * quantile + (1. - duration) * row;
                    ((t * self.count() as f64) as u32).min(self.count() - 1)
                })
                .collect(),
        )
    }

    pub(crate) fn evaluate(&self, k: u32, count: u32, source: &Scene, gpu: bool) -> Result<Scene> {
        // For fewer samples than snapshots, choose the midpoint of each bin.
        let index = (2 * k + 1) * self.count() / (2 * count);
        if let Some(motion) = &self.native {
            let mut s = source.clone();
            s.shutter = None;
            motion.apply(&mut s, index as usize, gpu)?;
            return Ok(s);
        }
        self.parse(index as usize)
    }
}

pub(super) fn load(header: &str, reader: impl BufRead, gpu: bool) -> Result<Scene> {
    let mut fields = header[8..].split_whitespace();
    let count = fields
        .next()
        .unwrap_or_default()
        .parse::<usize>()
        .ok()
        .filter(|x| matches!(x, 2 | 4 | 8 | 16))
        .ok_or("invalid shutter count, expected 2, 4, 8 or 16")?;
    let rolling = match fields.next() {
        None => None,
        Some("rolling") => {
            let mut read = || {
                fields
                    .next()
                    .and_then(|x| x.parse::<f64>().ok())
                    .filter(|x| (0. ..=1.).contains(x))
                    .ok_or("invalid rolling shutter time")
            };
            let duration = read()?;
            let times = (0..count)
                .map(|_| read())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if !times.is_sorted() || fields.next().is_some() {
                return Err("invalid rolling shutter response".into());
            }
            Some((duration, times))
        }
        _ => return Err("invalid shutter header".into()),
    };
    let mut shutter = Shutter {
        native: None,
        rolling,
        gpu,
        base: Vec::new(),
        samples: Vec::new(),
    };
    let mut base = shutter.parser();
    let mut cursor = 0;
    for (index, row) in reader.lines().enumerate() {
        let ln = index + 2;
        let line = row.map_err(|_| format!("cannot read shutter line {ln}"))?;
        let error = || format!("line {ln}: invalid shutter record");
        if let Some(id) = line.strip_prefix("stratum ") {
            if shutter.samples.len() >= count
                || id.trim().parse::<usize>().ok() != Some(shutter.samples.len())
            {
                return Err(error());
            }
            shutter.samples.push(Vec::new());
            cursor = 0;
        } else if let Some(sample) = shutter.samples.last_mut() {
            if let Some(span) = line.strip_prefix("copy ") {
                let mut numbers = span.split_ascii_whitespace();
                let mut number = || {
                    numbers
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .ok_or_else(error)
                };
                let start = number()?;
                let end = start.checked_add(number()?).ok_or_else(error)?;
                // A row can be referenced once per sample. Disallow recursive
                // or repeated copies and bound expansion by the input size.
                if numbers.next().is_some()
                    || start < cursor
                    || end <= start
                    || end > shutter.base.len()
                {
                    return Err(error());
                }
                sample.push(Record::Copy(start..end));
                cursor = end;
            } else if let Some(record) = line.strip_prefix("emit ") {
                sample.push(Record::Literal(record.to_owned()));
            } else if !line.trim().is_empty() && !line.trim_start().starts_with('#') {
                return Err(error());
            }
        } else {
            base.record(&line, ln)?;
            shutter.base.push(line);
        }
    }
    if shutter.samples.len() != count {
        return Err("incomplete shutter sequence".into());
    }
    let mut scene = Scene::finish(base)?;
    // Even a partial render must diagnose invalid unselected samples.
    for index in 0..count {
        let sample = shutter
            .parse(index)
            .map_err(|e| format!("stratum {index}: {e}"))?;
        if sample.pixel_aspect != scene.pixel_aspect
            || sample.pass_alpha_threshold != scene.pass_alpha_threshold
            || sample.catcher_pass != scene.catcher_pass
            || sample.transparent_roulette != scene.transparent_roulette
            || sample.transparent_glass != scene.transparent_glass
            || sample.transparent_film != scene.transparent_film
            || sample.film_exposure != scene.film_exposure
        {
            return Err(format!(
                "stratum {index}: film settings changed during shutter"
            ));
        }
    }
    scene.shutter = Some(Arc::new(shutter));
    Ok(scene)
}
