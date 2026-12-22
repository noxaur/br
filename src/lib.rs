//! Scene interchange and file I/O shared by the CPU and device launchers.
pub mod emitters;
mod film;
pub mod spectrum;
pub mod tabulated;
pub use film::{Film, FogGlow, Pass};
mod materials;
pub use materials::{GlassEnergy, coat, ggx_energy, pack_glass_table, sheen_ltc};
mod math;
pub mod medium;
pub mod noise;
mod scene;
mod shader;
pub use math::Vec3;
pub use scene::*;
pub use shader::{
    ClosureSample, Context as ShaderContext, HairLobe, PathState, ShaderValue, ValueBuilder,
    ValueProgram, WalkMethod, apply_bump,
};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    process,
};

pub type Result<T> = std::result::Result<T, String>;

/// Device and inode of a regular file or FIFO, the kinds of file a scene and a frame could share.
fn file_id(metadata: std::io::Result<std::fs::Metadata>) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        let m = metadata.ok()?;
        (m.is_file() || m.file_type().is_fifo()).then(|| (m.dev(), m.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = metadata;
        None
    }
}

/// Whether two paths name one existing file, through any links or spelling.
fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    if cfg!(unix) {
        let id = file_id(std::fs::metadata(a));
        return id.is_some() && id == file_id(std::fs::metadata(b));
    }
    matches!((a.canonicalize(), b.canonicalize()), (Ok(p), Ok(q)) if p == q)
}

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
    /// Device and inode of the scene when the arguments were parsed, so the frame cannot replace
    /// it even after a rename. None for other kinds of input and off Unix.
    pub scene_id: Option<(u64, u64)>,
}

pub const GROUPED_LIGHTS: &str = "--grouped-lights";
pub const SAMPLE_RANGE: &str = "--sample-range";
pub const FP64_ACCUM: &str = "--fp64-accum";

impl Options {
    pub fn parse(cpu: bool) -> Result<Self> {
        let mut args: Vec<_> = env::args_os().collect();
        if args.len() == 3 && args[1] == "--blend-info" {
            println!("{}", scene::blend_info(std::path::Path::new(&args[2]))?);
            process::exit(0);
        }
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
        // The diagnostic names the operand and quotes the text, escaping control characters.
        let parse = |a: &std::ffi::OsString, name: &str, min, max| {
            let s = a.to_string_lossy();
            s.trim_start()
                .parse::<usize>()
                .ok()
                .filter(|v| (min..=max).contains(v))
                .ok_or_else(|| {
                    format!(
                        "bad argument: {name} must be an integer from {min} to {max}, got {s:?}"
                    )
                })
        };
        let number = |i: usize, name, min, max| parse(&args[i], name, min, max);
        let mut options = Self {
            film,
            scene: args[1].clone().into(),
            output: args[2].clone().into(),
            width: number(3, "width", 1, 16384)?,
            height: number(4, "height", 1, 16384)?,
            spp: number(5, "spp", 1, 1_000_000)? as u32,
            depth: number(6, "depth", 1, 128)?,
            seed: number(7, "seed", 0, i32::MAX as usize)? as u64,
            threads: if args.len() == 9 {
                number(8, "threads", 1, 256)?
            } else {
                std::thread::available_parallelism().map_or(1, usize::from)
            },
            grouped_lights,
            fp64_accum,
            sample_start: 0,
            sample_total: 0,
            scene_id: None,
        };
        let spp = options.spp as usize;
        let (start, total) = match &range {
            None => (0, spp),
            Some((start, total)) => (
                parse(start, "--sample-range start", 0, 999_999)?,
                parse(total, "--sample-range total", 1, 1_000_000)?,
            ),
        };
        if start + spp > total {
            return Err(format!(
                "bad {SAMPLE_RANGE}: samples {start}..{} run past total {total}",
                start + spp
            ));
        }
        (options.sample_start, options.sample_total) = (start as u32, total as u32);
        // Writing the frame would destroy the input it was rendered from.
        if same_file(&options.scene, &options.output) {
            return Err(format!(
                "output {} is the scene file; choose another output path",
                options.output.display()
            ));
        }
        options.scene_id = file_id(std::fs::metadata(&options.scene));
        Ok(options)
    }

    // Check the opened file before truncating it. The path may have changed during rendering.
    fn open_output(&self) -> std::io::Result<File> {
        let file = File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.output)?;
        // Compare with the scene as parsed and as named now: either may have been renamed.
        let opened = file_id(file.metadata());
        if opened.is_some()
            && (opened == self.scene_id || opened == file_id(std::fs::metadata(&self.scene)))
            || !cfg!(unix) && same_file(&self.scene, &self.output)
        {
            return Err(std::io::Error::other(
                "output would overwrite the input scene",
            ));
        }
        if file.metadata()?.is_file() {
            file.set_len(0)?;
        }
        Ok(file)
    }

    // Both renderers provide pixels in PFM order, starting on the bottom row.
    pub fn write(&self, rgb: impl Iterator<Item = [f32; 3]>) -> Result<()> {
        let mut out = BufWriter::with_capacity(
            65536,
            self.open_output()
                .map_err(|e| format!("cannot open output {}: {e}", self.output.display()))?,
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
