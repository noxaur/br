mod bvh;
mod principled;
mod render;
mod sampling;
mod texture;
use br::{Options, Result, Scene};
use std::time::Instant;
fn run() -> Result<()> {
    let opts = Options::parse(true)?;
    let start = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.threads)
        .build()
        .map_err(|e| e.to_string())?;
    let mut s = pool.install(|| Scene::load(&opts.scene, false))?;
    let parsed = Instant::now();
    let tree = pool.install(|| bvh::Bvh::new(&mut s.triangles));
    let built = Instant::now();
    let pixels = pool.install(|| render::render(&s, &tree, &opts))?;
    let rendered = Instant::now();
    opts.write(pixels.into_iter())?;
    let end = Instant::now();
    let ms = |t: Instant, u: Instant| u.duration_since(t).as_secs_f64() * 1000.;
    eprintln!(
        "tris {} lights {} nodes {} threads {}",
        s.triangles.len(),
        s.lights.len(),
        tree.len(),
        opts.threads
    );
    eprintln!(
        "parse {:.2} ms, bvh {:.2} ms, render {:.2} ms, write {:.2} ms, total {:.2} ms",
        ms(start, parsed),
        ms(parsed, built),
        ms(built, rendered),
        ms(rendered, end),
        ms(start, end)
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1)
    }
}
