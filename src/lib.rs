//! Scene interchange and file I/O shared by the CPU and device launchers.
pub mod emitters;
mod film;
pub use film::{Film, Pass};
mod materials;
pub use materials::{GlassEnergy, coat, ggx_energy, pack_glass_table};
mod math;
pub mod medium;
pub mod noise;
mod scene;
mod shader;
pub use math::Vec3;
pub use scene::*;
pub use shader::{
    ClosureSample, Context as ShaderContext, HairLobe, PathState, ShaderValue, ValueBuilder,
    ValueProgram, apply_bump,
};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    process,
};

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone)]
pub struct Options {
    pub film: Film,
    pub scene: PathBuf,
    pub output: PathBuf,
    pub width: usize,
    pub height: usize,
    pub spp: u32,
    pub depth: usize,
    pub seed: u64,
    pub threads: usize,
    /// `--grouped-lights`, accepted only first and only by the CUDA and Metal renderers.
    pub grouped_lights: bool,
    /// `--sample-range START TOTAL`: render global samples `sample_start .. sample_start + spp`
    /// of the `sample_total`-sample sequence, averaged over `spp`. Without it, 0 and `spp`.
    pub sample_start: u32,
    pub sample_total: u32,
    /// `--fp64-accum`, accepted only by the CUDA renderer, after `--grouped-lights` and before
    /// `--sample-range`: per-pixel sample sums in double, divided by spp before one float32 rounding.
    pub fp64_accum: bool,
}

pub const GROUPED_LIGHTS: &str = "--grouped-lights";
pub const SAMPLE_RANGE: &str = "--sample-range";
pub const FP64_ACCUM: &str = "--fp64-accum";

impl Options {
    pub fn parse(cpu: bool) -> Result<Self> {
        let mut args: Vec<_> = env::args_os().collect();
        let grouped_lights = args.get(1).is_some_and(|a| a == GROUPED_LIGHTS);
        if grouped_lights {
            args.remove(1);
        }
        if grouped_lights && cpu {
            eprintln!(
                "{GROUPED_LIGHTS} needs the CUDA or Metal renderer (build/br-cuda or \
                 build/br-metal {GROUPED_LIGHTS} ...); the CPU renderer does not support it"
            );
            process::exit(2);
        }
        // --fp64-accum follows --grouped-lights and precedes the range switch.
        let fp64_accum = args.get(1).is_some_and(|a| a == FP64_ACCUM);
        if fp64_accum {
            args.remove(1);
        }
        let fp64_supported = !cpu && cfg!(feature = "cuda");
        if fp64_accum && !fp64_supported {
            eprintln!(
                "{FP64_ACCUM} needs the CUDA renderer (build/br-cuda [{GROUPED_LIGHTS}] \
                 {FP64_ACCUM} ...); the {} renderer does not support it",
                if cpu { "CPU" } else { "Metal" }
            );
            process::exit(2);
        }
        // The range switch and its two values follow --grouped-lights and precede the scene.
        let range =
            (args.get(1).is_some_and(|a| a == SAMPLE_RANGE) && args.len() >= 4).then(|| {
                let mut r = args.drain(1..4).skip(1);
                (r.next().unwrap(), r.next().unwrap())
            });
        let film = Film::parse(&mut args)?;
        if !(args.len() == 8 || cpu && args.len() == 9)
            || args[1..]
                .iter()
                .any(|a| a == GROUPED_LIGHTS || a == SAMPLE_RANGE || a == FP64_ACCUM)
        {
            eprintln!(
                "usage: {} {}{}[{SAMPLE_RANGE} start total] [film options] scene.br output.pfm|output.exr width height spp \
                 depth seed{}",
                args[0].display(),
                if cpu { "" } else { "[--grouped-lights] " },
                if fp64_supported {
                    "[--fp64-accum] "
                } else {
                    ""
                },
                if cpu { " [threads]" } else { "" }
            );
            process::exit(2);
        }
        let parse = |a: &std::ffi::OsString, min, max| {
            let s = a.to_string_lossy();
            s.trim_start()
                .parse::<usize>()
                .ok()
                .filter(|v| (min..=max).contains(v))
                .ok_or_else(|| format!("bad argument: {s}"))
        };
        let number = |i: usize, min, max| parse(&args[i], min, max);
        let mut options = Self {
            film,
            scene: args[1].clone().into(),
            output: args[2].clone().into(),
            width: number(3, 1, 16384)?,
            height: number(4, 1, 16384)?,
            spp: number(5, 1, 1_000_000)? as u32,
            depth: number(6, 1, 128)?,
            seed: number(7, 0, i32::MAX as usize)? as u64,
            threads: if args.len() == 9 {
                number(8, 1, 256)?
            } else {
                std::thread::available_parallelism().map_or(1, usize::from)
            },
            grouped_lights,
            fp64_accum,
            sample_start: 0,
            sample_total: 0,
        };
        let spp = options.spp as usize;
        let (start, total) = match &range {
            None => (0, spp),
            Some((start, total)) => (parse(start, 0, 999_999)?, parse(total, 1, 1_000_000)?),
        };
        if start + spp > total {
            return Err(format!(
                "bad {SAMPLE_RANGE}: samples {start}..{} run past total {total}",
                start + spp
            ));
        }
        (options.sample_start, options.sample_total) = (start as u32, total as u32);
        Ok(options)
    }

    // Both renderers provide pixels in PFM order, starting on the bottom row.
    pub fn write(&self, rgb: impl Iterator<Item = [f32; 3]>) -> Result<()> {
        let mut out = BufWriter::with_capacity(
            65536,
            File::create(&self.output)
                .map_err(|_| format!("cannot open output {}", self.output.display()))?,
        );
        (|| -> std::io::Result<()> {
            writeln!(out, "PF\n{} {}\n-1.0", self.width, self.height)?;
            for pixel in rgb {
                for c in pixel {
                    out.write_all(&c.to_le_bytes())?;
                }
            }
            out.flush()
        })()
        .map_err(|_| "write failed".into())
    }
}
