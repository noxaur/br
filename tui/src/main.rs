mod display;
mod render;

use opentui::native::{CapabilityFlags, Image, ImageProtocol};
use opentui::prelude::*;
use render::{Frame, Job, Options, Update};
use std::env;
use std::time::{Duration, Instant};

fn protocol(request: &str) -> ImageProtocol {
    use ImageProtocol::*;
    match request {
        "kitty" => return Kitty,
        "sixel" => return Sixel,
        "blocks" => return Blocks,
        _ => (),
    }
    let term = env::var("TERM").unwrap_or_default();
    let program = env::var("TERM_PROGRAM").unwrap_or_default().to_lowercase();
    if env::var_os("TMUX").is_none()
        && env::var_os("STY").is_none()
        && !term.starts_with("screen")
        && !term.starts_with("tmux")
    {
        if matches!(
            term.strip_prefix("xterm-").unwrap_or(&term),
            "kitty" | "ghostty"
        ) || matches!(program.as_str(), "kitty" | "ghostty" | "wezterm")
        {
            return Kitty;
        }
        if program == "iterm.app" {
            return Sixel;
        }
    }
    Auto
}

fn effective_mode(app: &App, requested: ImageProtocol) -> ImageProtocol {
    use ImageProtocol::*;
    let available = |mode| match mode {
        Sixel if app.session().resolution().is_none() => Blocks,
        _ => mode,
    };
    if requested != Auto {
        return available(requested);
    }
    if let Ok(caps) = app.session().capabilities() {
        if caps.multiplexer == opentui::native::Multiplexer::Tmux {
            return Blocks;
        }
        if caps.image_protocol != Auto {
            return available(caps.image_protocol);
        }
        if caps.flags.contains(CapabilityFlags::KITTY_GRAPHICS) {
            return Kitty;
        }
        if caps.flags.contains(CapabilityFlags::SIXEL) {
            return available(Sixel);
        }
    }
    Blocks
}

struct Dashboard {
    opt: Options,
    image: ImageView,
    mode: ImageProtocol,
    frame: Frame,
    job: Option<Job>,
    started: Instant,
    elapsed: f64,
    sampled: f64,
    exposure: f64,
    error: Option<String>,
}

impl Dashboard {
    fn start(&mut self) {
        self.frame = Frame::default();
        self.frame.stats.model.clone_from(&self.opt.model);
        self.image.image(None);
        self.error = None;
        self.started = Instant::now();
        self.elapsed = 0.;
        self.sampled = 0.;
        match Job::start(&self.opt) {
            Ok(job) => self.job = Some(job),
            Err(e) => self.fail(e),
        }
    }

    fn fail(&mut self, error: impl ToString) {
        self.error = Some(error.to_string());
        self.job = None;
        self.image.image(None);
    }

    fn preview(&mut self, app: &App) {
        if self.frame.done == 0 || self.error.is_some() {
            return;
        }
        let o = &self.opt;
        let encoded = self.frame.done == o.spp && o.film.iter().any(|arg| arg == "--view");
        let rgba = self.frame.rgba(o.width, self.exposure, encoded);
        match Image::from_rgba(app.session().context(), o.width, o.height, &rgba) {
            Ok(image) => {
                self.image.image(Some(image));
            }
            Err(e) => self.fail(e),
        }
    }

    fn tick(&mut self, app: &App) {
        let Some(job) = &mut self.job else {
            return;
        };
        self.elapsed = self.started.elapsed().as_secs_f64();
        match job.poll(&self.opt, &mut self.frame) {
            Ok(Update::Pending) => (),
            Ok(Update::Cancelled) => self.job = None,
            Ok(update) => {
                if matches!(update, Update::Complete) {
                    self.job = None;
                }
                self.sampled = self.started.elapsed().as_secs_f64();
                self.elapsed = self.sampled;
                self.preview(app);
            }
            Err(e) => self.fail(e),
        }
    }
}

fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let opt: Options = serde_json::from_str(&env::args().nth(1).ok_or("use ./br tui")?)?;
    let mut options = AppOptions {
        light_theme: None,
        ..Default::default()
    };
    options.host.terminal.mouse = opentui::native::MouseTracking::Off;
    let app = App::new(options)?;
    let requested = protocol(&opt.image);
    let mode = effective_mode(&app, requested);
    let image = ImageView::new(&app).absolute().protocol(requested);
    let (w, h) = app.size();
    display::resize(&image, w, h);
    let panel = Custom::new(
        &app,
        Dashboard {
            opt,
            image: image.clone(),
            mode,
            frame: Frame::default(),
            job: None,
            started: Instant::now(),
            elapsed: 0.,
            sampled: 0.,
            exposure: 0.,
            error: None,
        },
    )
    .grow(1.);
    app.root().add(&panel).add(&image);
    app.on_resize(move |_, w, h| display::resize(&image, w, h));
    panel.update(Dashboard::start);
    let timer = panel.clone();
    app.set_interval(Duration::from_millis(40), move |cx| {
        let mode = effective_mode(cx.app(), requested);
        if timer.with(|d| d.job.is_some() || d.mode != mode) {
            timer.update(|d| {
                d.mode = mode;
                d.tick(cx.app());
            });
        }
    });
    let keys = panel.clone();
    app.on_key(move |cx, key| {
        if matches!(key.code, KeyCode::Char('q' | 'Q')) || key.matches("ctrl+c") {
            cx.quit();
            return;
        }
        keys.update(|d| match key.code {
            KeyCode::Char('c' | 'C') | KeyCode::Escape => d.job = None,
            KeyCode::Char('r' | 'R') if d.job.is_none() => d.start(),
            KeyCode::Char(ch @ ('+' | '=' | '-')) => {
                d.exposure = (d.exposure + if ch == '-' { -0.5 } else { 0.5 }).clamp(-12., 12.);
                d.preview(cx.app());
            }
            _ => (),
        });
    });
    app.run()?;
    if let Some(error) = panel.update(|d| {
        d.job = None;
        d.error.take()
    }) {
        return Err(error.into());
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    if let Err(e) = run() {
        eprintln!("br tui: {e}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
