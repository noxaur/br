use super::Dashboard;
use opentui::prelude::*;

const BG: Color = Color::rgb(19, 22, 25);
const INK: Color = Color::rgb(237, 241, 244);
const MUTED: Color = Color::rgb(162, 171, 182);
const LINE: Color = Color::rgb(54, 59, 66);
const ACCENT: Color = Color::rgb(128, 223, 203);
const ALERT: Color = Color::rgb(255, 159, 133);

struct Layout {
    split: bool,
    pad: i32,
    top: i32,
    side: i32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

impl Layout {
    fn new(w: i32, h: i32) -> Self {
        let split = w >= 74 && h >= 21;
        let pad = if split && w >= 100 { 3 } else { 2 };
        let top = if split && h >= 30 { 2 } else { 1 };
        let side = if split {
            ((w * 34 + 50) / 100).clamp(32, 42)
        } else {
            w
        };
        let x = if split { side + pad + 1 } else { pad };
        let y = if split { top } else { top + 3 };
        Self {
            split,
            pad,
            top,
            side,
            x,
            y,
            width: w - x - pad,
            height: h - y - top - if split { 0 } else { 2 },
        }
    }
}

pub fn resize(image: &ImageView, w: u16, h: u16) {
    let b = Layout::new(w.into(), h.into());
    image
        .visible(w >= 36 && h >= 11)
        .position(Edge::Left, b.x)
        .position(Edge::Top, b.y)
        .size(b.width.max(1), b.height.max(1));
}

fn elapsed(t: f64) -> String {
    if t > 0. && t < 0.1 {
        format!("{} ms", (t * 1000.).ceil())
    } else if t < 60. {
        format!("{t:.1} s")
    } else {
        format!("{}m {:02}s", t as u64 / 60, t as u64 % 60)
    }
}

fn scaled(mut n: f64, base: f64, units: &[&str]) -> String {
    if n <= 0. || !n.is_finite() {
        return "–".into();
    }
    let mut i = 0;
    while n >= base && i + 1 < units.len() {
        n /= base;
        i += 1;
    }
    let digits = if n < 10. && base == 1000. {
        2
    } else if n < 100. {
        1
    } else {
        0
    };
    format!("{n:.digits$}{}", units[i])
}

fn bytes(n: u64) -> String {
    scaled(n as f64, 1024., &[" B", " KiB", " MiB", " GiB", " TiB"])
}

fn clean(text: &str) -> String {
    text.replace(char::is_control, " ")
}

fn text(p: &mut Painter, x: i32, y: i32, s: &str, color: Color) {
    p.text(x, y, s, Style::new().fg(color).bg(BG));
}

impl Component for Dashboard {
    fn paint(&self, p: &mut Painter) {
        let (w, h) = p.size();
        p.fill(0, 0, w, h, BG);
        let (w, h) = (w as i32, h as i32);
        let b = Layout::new(w, h);
        let o = &self.opt;
        let done = self.frame.done;
        let (phase, color) = if self.error.is_some() {
            ("Failed", ALERT)
        } else if self.job.is_some() {
            ("Rendering", ACCENT)
        } else if done == o.spp {
            ("Complete", ACCENT)
        } else {
            ("Cancelled", MUTED)
        };
        let pct = format!("{}%", done * 100 / o.spp);
        if w < 36 || h < 11 {
            text(p, 0, 0, &format!("{phase} {pct}  ·  q quit"), color);
            return;
        }
        let inner = b.side - 2 * b.pad;
        let footer = h - b.top - 1;
        let field = |p: &mut Painter, y: i32, key: &str, value: &str, left: Color, right: Color| {
            let x = b.side - b.pad - p.text_width(value) as i32;
            let room = (x - b.pad - 1).max(0) as u32;
            if p.text_width(key) <= room {
                text(p, b.pad, y, key, left);
            } else if room > 0 {
                p.clip(b.pad, y, room - 1, 1, |p| text(p, b.pad, y, key, left));
                text(p, x - 2, y, "…", left);
            }
            text(p, x, y, value, right);
        };
        let metric =
            |p: &mut Painter, y, key: &str, value: &str| field(p, y, key, value, MUTED, INK);
        let action = if self.job.is_some() {
            "c cancel"
        } else {
            "r rerun"
        };
        let hint = if inner >= 32 {
            "+/− exposure"
        } else {
            "+/− EV"
        };
        field(p, footer, action, "q quit", ACCENT, ACCENT);
        text(
            p,
            b.pad + (inner - p.text_width(hint) as i32) / 2 + 1,
            footer,
            hint,
            MUTED,
        );
        let name = clean(&o.scene.file_name().unwrap().to_string_lossy());
        let backend = match o.backend.as_str() {
            "metal" => "GPU · Metal",
            "cuda" => "GPU · CUDA",
            _ => "CPU",
        };
        let ev = format!(
            "{}{:.1} EV",
            if self.exposure > 0. { "+" } else { "" },
            self.exposure
        );
        let mode = format!("{:?}", self.mode);
        if !b.split {
            field(p, b.top, &name, backend, INK, MUTED);
            field(
                p,
                b.top + 1,
                &format!("{phase}  {pct}"),
                &format!("{mode}  {ev}"),
                color,
                MUTED,
            );
        } else {
            for y in b.top..=footer {
                text(p, b.side, y, "│", LINE);
            }
            field(
                p,
                b.top,
                &name,
                &format!("{} × {}", o.width, o.height),
                INK,
                MUTED,
            );
            let spare = h - b.top * 2 - 19;
            let gap = 1 + i32::from(spare >= 7);
            let device_gap = 1 + i32::from(spare >= 10);
            let settings_gap = 1 + i32::from(spare >= 13);
            let row = b.top + 1 + i32::from(spare >= 3);
            field(p, row, &format!("● {phase}"), &pct, color, color);
            text(p, b.pad, row + 1, &"━".repeat(inner as usize), LINE);
            text(
                p,
                b.pad,
                row + 1,
                &"━".repeat((inner as u32 * done / o.spp) as usize),
                color,
            );
            let metrics = row + 2 + i32::from(spare >= 2);
            let last = metrics + 3 * gap;
            let stats = &self.frame.stats;
            metric(p, metrics, "Samples", &format!("{done} / {} spp", o.spp));
            let rate = done as f64 * o.width as f64 * o.height as f64 / self.sampled;
            metric(
                p,
                metrics + gap,
                "Samples/s",
                &scaled(rate, 1000., &["", "k", "M", "G", "T"]),
            );
            metric(p, metrics + 2 * gap, "Elapsed", &elapsed(self.elapsed));
            if phase == "Complete" {
                metric(p, last, "PFM size", &bytes(stats.bytes));
            } else if self.job.is_some() {
                let eta = if done == 0 {
                    "–".into()
                } else {
                    elapsed(self.sampled * (o.spp - done) as f64 / done as f64)
                };
                metric(p, last, "ETA", &eta);
            }
            let output = footer - 1 - i32::from(spare >= 1);
            let start = output - 1 - i32::from(spare >= 4) - 3 * settings_gap;
            let device = last + (start - last - device_gap * 3) / 2;
            let rule = "─".repeat(inner as usize);
            text(p, b.pad, (last + device) / 2, &rule, LINE);
            let model = clean(&stats.model)
                .replace("(R)", "")
                .replace("(TM)", "")
                .replace("NVIDIA GeForce", "GeForce");
            field(
                p,
                device,
                if model.is_empty() { "Device" } else { &model },
                backend,
                INK,
                INK,
            );
            let (label, value) = match o.backend.as_str() {
                "metal" => ("Metal allocated", bytes(stats.allocated)),
                "cuda" => ("VRAM total", bytes(stats.vram)),
                _ => (
                    "Threads",
                    if stats.threads == 0 {
                        "–".into()
                    } else {
                        stats.threads.to_string()
                    },
                ),
            };
            metric(p, device + device_gap, label, &value);
            metric(
                p,
                device + 2 * device_gap,
                "Peak host RAM",
                &bytes(stats.rss),
            );
            metric(
                p,
                device + 3 * device_gap,
                "Total CPU time",
                &elapsed(stats.cpu),
            );
            text(
                p,
                b.pad,
                (start + device + 3 * device_gap + 1) / 2,
                &rule,
                LINE,
            );
            metric(p, start, "Preview", &mode);
            metric(p, start + settings_gap, "Exposure", &ev);
            metric(
                p,
                start + 2 * settings_gap,
                "Path depth",
                &o.depth.to_string(),
            );
            metric(p, start + 3 * settings_gap, "Seed", &o.seed.to_string());
            let prefix = if phase == "Complete" {
                "Saved"
            } else {
                "Output"
            };
            let mut path = clean(&o.output.to_string_lossy());
            if p.text_width(&path) as i32 + 8 > inner {
                path = format!(
                    "…/{}",
                    clean(&o.output.file_name().unwrap().to_string_lossy())
                );
            }
            if p.text_width(&path) as i32 + 8 > inner {
                p.clip(b.pad, output, inner as u32, 1, |p| {
                    text(p, b.pad, output, &format!("{prefix}  {path}"), MUTED)
                });
            } else {
                metric(p, output, prefix, &path);
            }
        }
        if done == 0 || self.error.is_some() {
            let msg = clean(self.error.as_deref().unwrap_or(if self.job.is_some() {
                "Waiting for the first sample"
            } else {
                "Press r to render again"
            }));
            let x = b.x + ((b.width - p.text_width(&msg) as i32) / 2).max(0);
            p.clip(b.x, b.y, b.width as u32, b.height as u32, |p| {
                text(
                    p,
                    x,
                    b.y + b.height / 2,
                    &msg,
                    if self.error.is_some() { ALERT } else { MUTED },
                )
            });
        }
    }
}
