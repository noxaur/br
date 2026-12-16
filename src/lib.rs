//! Scene interchange and file I/O shared by the CPU and device launchers.
pub mod emitters;
pub mod ggx_energy;
mod math;
pub mod medium;
mod scene;
pub use math::Vec3;
pub use scene::*;
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    process,
};

pub type Result<T> = std::result::Result<T, String>;

pub struct Options {
    pub scene: PathBuf,
    pub output: PathBuf,
    pub width: usize,
    pub height: usize,
    pub spp: u32,
    pub depth: usize,
    pub seed: u64,
    pub threads: usize,
    /// `--grouped-lights`, accepted only first and only by the CUDA renderer.
    pub grouped_lights: bool,
}

pub const GROUPED_LIGHTS: &str = "--grouped-lights";

impl Options {
    pub fn parse(cpu: bool) -> Result<Self> {
        let mut args: Vec<_> = env::args_os().collect();
        let grouped_lights = args.get(1).is_some_and(|a| a == GROUPED_LIGHTS);
        if grouped_lights {
            args.remove(1);
        }
        let cuda = !cpu && cfg!(feature = "cuda");
        if grouped_lights && !cuda {
            eprintln!(
                "{GROUPED_LIGHTS} needs the CUDA renderer (build/br-cuda {GROUPED_LIGHTS} ...); \
                 the {} renderer does not support it",
                if cpu { "CPU" } else { "Metal" }
            );
            process::exit(2);
        }
        if !(args.len() == 8 || cpu && args.len() == 9)
            || args[1..].iter().any(|a| a == GROUPED_LIGHTS)
        {
            eprintln!(
                "usage: {} {}scene.br output.pfm width height spp depth seed{}",
                args[0].display(),
                if cuda { "[--grouped-lights] " } else { "" },
                if cpu { " [threads]" } else { "" }
            );
            process::exit(2);
        }
        let number = |i: usize, min, max| {
            let s = args[i].to_string_lossy();
            s.trim_start()
                .parse::<usize>()
                .ok()
                .filter(|v| (min..=max).contains(v))
                .ok_or_else(|| format!("bad argument: {s}"))
        };
        Ok(Self {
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
        })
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
