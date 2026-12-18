# Third-party notices

[MIT](LICENSE) covers original br code and documentation unless marked otherwise.
The [exporter](tools/export_blender.py), [inventory](tools/shader_coverage.py) and GPL-marked Blender scripts use [GPL-3.0-or-later](licenses/GPL-3.0-or-later.txt).
Preserve their notices and corresponding source rights. The standalone renderer reads exported scenes independently.

## Cycles

[Blender 5.3.0 Cycles](https://github.com/blender/blender/tree/v5.3.0/intern/cycles), [Apache-2.0](licenses/Apache-2.0.txt).
Copyright 2011–2022 Blender Foundation. Gabor noise copyright 2024 Blender Foundation.

- The [exporter](tools/export_blender.py) reproduces the object ID convention from `blender/object.cpp` and the Jenkins lookup3 hash in `util/hash.h` in Python.
- [Glass tables](src/materials/glass_tables.rs) convert four GGX tables from `scene/shader.tables` to Rust without reordering.
- [Pattern](src/shader/pattern.rs) and [GPU equivalent](src/gpu/shared/pattern.inc) adapt brick, checker, gradient, magic and white noise from `kernel/svm`.
- [Procedurals](src/shader/procedural.rs) and [GPU equivalent](src/gpu/shared/procedural.inc) adapt fractal_noise.h, noisetex.h, wave.h, gabor.h, voronoi.h and util/hash.h. Voronoi also credits [MIT](licenses/Voronoi-MIT.txt) code copyright © 2013 Inigo Quilez.
- [Integer Math](src/shader/mod.rs) and its [GPU equivalent](src/gpu/shared/shader.inc) follow `kernel/svm/integer_math.h`, copyright 2026 Blender Authors.
- [Glass](src/materials/glass.rs), [coat](src/materials/coat.rs) and [GPU shading](src/gpu/shared/shader.inc) use the hemispherical Fresnel fit from [bsdf_util.h](https://github.com/blender/blender/blob/v5.3.0/intern/cycles/kernel/closure/bsdf_util.h), credited to Open Shading Language. [BSD-3-Clause](licenses/BSD-3-Clause.txt), Sony Pictures Imageworks Inc., et al. (2009–2010) and Blender Foundation (2011–2022).

## Redistribution

- Include LICENSE, this notice, applicable [license texts](licenses/) and upstream notices, conditions and disclaimers with source and binaries. Identify modifications. Refresh [Rust MIT notices](licenses/Rust-dependencies.txt) when dependencies change.
- [OpenTUI](https://github.com/anomalyco/opentui) core 0.9.18 uses MIT. The macOS ARM64 native package declares MIT AND LGPL-2.1-or-later and statically links FFmpeg. Check each bundled target's LICENSE and FFMPEG-SOURCE.md for notice, source and relinking obligations.
- Check separate terms before bundling Blender, CUDA, Metal, OCIO configurations, OIDN libraries or weights.
- Keep downloaded scenes, textures and derived images local until asset-specific rights are verified. Record provenance, revision, checksum, creator and terms. Software licenses alone cannot clear artwork.
