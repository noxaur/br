mod bvh;
mod camera;
mod cycles_sampling;
mod domains;
mod hair;
mod principled;
mod render;
mod sampling;
mod texture;
use br::{Options, Result};
use std::time::{Duration, Instant};
fn run() -> Result<()> {
    let opts = Options::parse(true)?;
    let start = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.threads)
        .build()
        .map_err(|e| e.to_string())?;
    let mut setup = Duration::ZERO;
    let mut bvh_time = Duration::ZERO;
    let mut tracing = Duration::ZERO;
    let mut last = start;
    let mut counts = (0, 0, 0);
    pool.install(|| {
        opts.develop_prepared(
            false,
            |triangles| {
                let parsed = Instant::now();
                let tree = bvh::Bvh::new(triangles);
                bvh_time += parsed.elapsed();
                tree
            },
            |s, tree, opts| {
                let built = Instant::now();
                let pixels = render::render(s, tree, opts)?;
                let rendered = Instant::now();
                setup += built - last;
                tracing += rendered - built;
                last = rendered;
                counts = (s.triangles.len(), s.lights.len() + s.suns.len(), tree.len());
                Ok(pixels)
            },
        )
    })?;
    setup = setup.saturating_sub(bvh_time);
    let end = Instant::now();
    let ms = |t: Duration| t.as_secs_f64() * 1000.;
    eprintln!(
        "tris {} lights {} nodes {} threads {}",
        counts.0, counts.1, counts.2, opts.threads
    );
    eprintln!(
        "parse {:.2} ms, bvh {:.2} ms, render {:.2} ms, write {:.2} ms, total {:.2} ms",
        ms(setup),
        ms(bvh_time),
        ms(tracing),
        ms(end - last),
        ms(end - start)
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1)
    }
}
