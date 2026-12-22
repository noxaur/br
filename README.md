# br

A headless path tracer for CPU, Metal and CUDA. The goal is [Blender Cycles parity](docs/parity.md).

## Build and render

Install rustup for the pinned Rust toolchain. GPU builds require the platform SDK and a C++17 compiler.

```sh
make build/br
./br cpu scenes/room.br build/frame.pfm 640 480 128 4 37
python3 tools/preview.py build/frame.pfm build/frame.png
```

Use `./br BACKEND SCENE OUTPUT WIDTH HEIGHT SPP DEPTH SEED`. For Metal or CUDA, build
`build/br-metal` or `build/br-cuda` and select `metal` or `cuda`. Compare linear PFM files before display conversion.

## Blender 5.3

The CLI and TUI read saved meshes directly in Rust. No Blender executable or intermediate
scene file is required for native import. Start with a small preview if the saved sample count is high.

```sh
./br blend-info input.blend
./br input.blend
./br tui input.blend
./br cpu input.blend --size 640x480 --spp 8 --linear --no-denoise -o build/preview.pfm
```

The native path reads the active camera, scaled resolution, Cycles samples, bounce limits, seed,
pixel filter, adaptive threshold and film settings. Override individual values with `--size`,
`--spp`, `--depth` or `--seed`. The br depth includes the camera ray (max bounces + 1).
Output defaults to `build/input.pfm` or `build/input-tui.pfm`. Saved display transforms are baked
into these frames. `--linear` disables them and `--no-denoise` skips OIDN. Use both to avoid
the optional [film dependencies](docs/camera-film.md#optional-film-dependencies).
For a direct linear render with explicit settings and no Python launcher, use
`build/br input.blend build/preview.pfm 640 480 8 4 37`.

Native import evaluates selected animation, motion blur, modifiers, shader graphs, volumes,
strands and Fog Glow compositing. It reports detected approximations. Some Blender features
still require evaluation in Blender, and native image parity varies by scene. See
[native ingestion](docs/ingestion.md#native-rendering) for coverage and limits.
For Blender evaluation use `./br input.blend --evaluated` or `./br tui input.blend --evaluated`.
These commands run Blender and keep a temporary export for the render. To retain it for reuse, run

```sh
./br export input.blend build/input.br --report build/input.json
./br cpu build/input.br build/input.pfm 640 480 128 4 37
```

Check the report for omitted features and manual film settings. See [camera and output](docs/camera-film.md).
For [lossless ingestion](docs/ingestion.md), run `./br ingest capture input.blend PACKAGE --root FOLDER` and then `./br export PACKAGE build/input.br --report build/input.json`. The package keeps the source bytes, serialized schema and evaluated frame. The report describes rendering gaps.

## Interactive render

Build the local renderer and the optional [OpenTUI](https://opentui.com/docs/bindings/rust/) Rust interface.

```sh
make build/br build/br-tui
./br tui scenes/room.br --size 640x480 --spp 32 -o build/room.pfm
```

The first TUI build downloads and verifies the matching native OpenTUI archive for Linux or macOS. Set `OPENTUI_LIB_DIR` to an extracted OpenTUI 0.9.19 release to use a local copy. Headless builds skip this dependency.

Use `c` to cancel, `r` to rerun, `+/-` for preview exposure and `q` to quit. Only completion replaces the PFM. Use `--image kitty|sixel|blocks` to override terminal detection.

With Blender, the film dependencies and Python’s `pyte` installed, run `python3 tests/blend_render.py` to check direct input, compression, overrides and evaluated rendering. With `pyte` installed, run `python3 tests/tui_smoke.py` to check the interactive controls, terminal graphics and saved frame.

## Repository map

- [CPU](src/cpu/) · [GPU host](src/gpu/) · [shared device code](src/gpu/shared/) · [Metal](src/gpu/metal/) · [CUDA](src/gpu/cuda/)
- [Scenes](src/scene/) · [shaders](src/shader/) · [materials](src/materials/) · [film](src/film/) · [Blender exporter](tools/export_blender.py)
- [Testing and workers](docs/testing.md) · [public contracts](docs/blackbox.md) · [real scenes](docs/corpus.md) · [open requests](REQUESTS.md)

Run `./br test` or `make test` for all available backends and configured workers. The suite fetches pinned public inputs and tests 844 scenes. Use `./br test --backend cuda` to select one backend or `./br test --plan` to preview without dispatching.

## License

[MIT](LICENSE) covers original br code. See [third-party notices](THIRD_PARTY_NOTICES.md) for Cycles portions, GPL Blender scripts and asset terms.
