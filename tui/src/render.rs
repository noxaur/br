use serde::Deserialize;
use std::fs::{self, File};
use std::io;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use tempfile::TempDir;

#[derive(Deserialize)]
pub struct Options {
    pub launcher: PathBuf,
    pub scene: PathBuf,
    pub output: PathBuf,
    pub backend: String,
    pub model: String,
    pub image: String,
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub depth: u32,
    pub seed: u32,
    #[serde(default)]
    pub film: Vec<String>,
}

#[derive(Default)]
pub struct Stats {
    pub model: String,
    pub threads: u64,
    pub rss: u64,
    pub cpu: f64,
    pub allocated: u64,
    pub vram: u64,
    pub bytes: u64,
}

impl Stats {
    fn record(&mut self, log: &str) {
        for line in log.lines() {
            if let Some(device) = line.strip_prefix("device=")
                && let Some((model, _)) = device
                    .split_once(" group=")
                    .or_else(|| device.split_once(" vram_bytes="))
            {
                self.model = model.to_owned();
            }
            let mut fields = line.split_whitespace();
            while let Some(field) = fields.next() {
                if field == "threads" {
                    self.threads = fields
                        .next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_default();
                } else if let Some((key, value)) = field.split_once('=') {
                    let n = value.parse().unwrap_or_default();
                    match key {
                        "peak_rss" => self.rss = self.rss.max(n),
                        "cpu_seconds" => self.cpu += value.parse::<f64>().unwrap_or_default(),
                        "allocated" => self.allocated = self.allocated.max(n),
                        "vram_bytes" => self.vram = n,
                        _ => (),
                    }
                }
            }
        }
    }
}

#[derive(Default)]
pub struct Frame {
    pub done: u32,
    pub stats: Stats,
    pixels: Vec<u8>,
}

impl Frame {
    // PFM is bottom-up. A completed Blender render may already be display encoded.
    pub fn rgba(&self, width: u32, stops: f64, display_encoded: bool) -> Vec<u8> {
        let gain = stops.exp2();
        let mut out = Vec::with_capacity(self.pixels.len() / 3);
        for row in self.pixels.chunks_exact(width as usize * 12).rev() {
            for pixel in row.as_chunks::<12>().0 {
                for channel in pixel.as_chunks::<4>().0 {
                    let v = (gain * f32::from_le_bytes(*channel) as f64).clamp(0., 1.);
                    let encoded = if display_encoded {
                        v
                    } else if v < 0.0031308 {
                        12.92 * v
                    } else {
                        1.055 * v.powf(1. / 2.4) - 0.055
                    };
                    out.push((encoded * 255.).round() as u8);
                }
                out.push(255);
            }
        }
        out
    }
}

pub struct Job {
    dir: TempDir,
    child: Option<Child>,
    sum: Vec<f64>,
    count: u32,
}

impl Drop for Job {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            // The public launcher handles SIGTERM by releasing its queue ticket
            // and stopping the renderer. Wait before removing the temporary files.
            unsafe {
                libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
            }
            let _ = child.wait();
        }
    }
}

pub enum Update {
    Pending,
    Preview,
    Complete,
    Cancelled,
}

impl Job {
    pub fn start(o: &Options) -> io::Result<Self> {
        let dir = tempfile::Builder::new()
            .prefix(".br-tui-")
            .tempdir_in(o.output.parent().unwrap())?;
        let mut job = Self {
            dir,
            child: None,
            sum: vec![],
            count: 0,
        };
        job.spawn(o, 0)?;
        Ok(job)
    }

    fn spawn(&mut self, o: &Options, done: u32) -> io::Result<()> {
        // Nonlinear transforms, OIDN and adaptive sampling need a complete frame.
        // Show one sample first, then replace it with the full render.
        // A native scene may contain large packed images. Avoid loading them
        // again for every sample range, including when film effects are off.
        let native = o
            .scene
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("blend"));
        let complete = (native || !o.film.is_empty()) && (done > 0 || o.spp == 1);
        self.count = if complete {
            o.spp
        } else if done == 0 {
            1
        } else {
            (o.spp - done).min((o.spp - 1).div_ceil(31))
        };
        let mut command = Command::new(&o.launcher);
        command.arg(&o.backend);
        if complete {
            command.args(&o.film);
        } else if !native {
            // Native previews are standalone one-sample frames. A saved
            // compositor cannot apply nonlinear effects to a partial range.
            command
                .arg("--sample-range")
                .arg(done.to_string())
                .arg(o.spp.to_string());
        }
        let child = command
            .arg(&o.scene)
            .arg(self.dir.path().join("part.pfm"))
            .args([o.width, o.height, self.count, o.depth, o.seed].map(|n| n.to_string()))
            .env("BR_TUI_STATS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(File::create(self.dir.path().join("stderr"))?)
            .spawn()?;
        self.child = Some(child);
        Ok(())
    }

    pub fn poll(&mut self, o: &Options, frame: &mut Frame) -> io::Result<Update> {
        let Some(status) = self.child.as_mut().unwrap().try_wait()? else {
            return Ok(Update::Pending);
        };
        self.child = None;
        let log = fs::read(self.dir.path().join("stderr"))?;
        let log = String::from_utf8_lossy(&log);
        if status.code() == Some(130) {
            return Ok(Update::Cancelled);
        }
        if !status.success() {
            return Err(io::Error::other(
                log.trim()
                    .lines()
                    .last()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("br exited with {status}")),
            ));
        }
        frame.stats.record(&log);
        let path = self.dir.path().join("part.pfm");
        let mut data = fs::read(&path)?;
        let header = format!("PF\n{} {}\n-1.0\n", o.width, o.height);
        let channels = o.width as usize * o.height as usize * 3;
        if !data.starts_with(header.as_bytes()) || data.len() != header.len() + channels * 4 {
            return Err(io::Error::other("Renderer returned an invalid PFM frame"));
        }
        frame.stats.bytes = data.len() as u64;
        if self.count == o.spp {
            frame.done = 0;
            self.sum.clear();
        }
        frame.done += self.count;
        self.sum.resize(channels, 0.);
        for (sum, channel) in self
            .sum
            .iter_mut()
            .zip(data[header.len()..].as_chunks_mut::<4>().0)
        {
            *sum += self.count as f64 * f32::from_le_bytes(*channel) as f64;
            channel.copy_from_slice(&((*sum / frame.done as f64) as f32).to_le_bytes());
        }
        if frame.done == o.spp {
            fs::write(&path, &data)?;
            fs::rename(path, &o.output)?;
        } else {
            self.spawn(o, frame.done)?;
        }
        data.drain(..header.len());
        frame.pixels = data;
        Ok(if frame.done == o.spp {
            Update::Complete
        } else {
            Update::Preview
        })
    }
}
