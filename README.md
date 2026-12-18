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

```sh
./br export input.blend build/input.br --report build/input.json
./br cpu build/input.br build/input.pfm 640 480 128 4 37
```

Check the report for omitted features and manual film settings. See [camera and output](docs/camera-film.md).
Use `./br ingest capture input.blend PACKAGE --root FOLDER` to keep the scene, its files and a snapshot in a [portable package](docs/ingestion.md) first.

## Interactive render

With Bun 1.3.14+ and a local build, run

```sh
bun install --cwd tui --frozen-lockfile
./br tui scenes/room.br --size 640x480 --spp 32 -o build/room.pfm
```

Use `c` to cancel, `r` to rerun, `+/-` for preview exposure and `q` to quit. Only completion replaces the PFM.

## Repository map

- [CPU](src/cpu/) · [GPU host](src/gpu/) · [shared device code](src/gpu/shared/) · [Metal](src/gpu/metal/) · [CUDA](src/gpu/cuda/)
- [Scenes](src/scene/) · [shaders](src/shader/) · [materials](src/materials/) · [film](src/film/) · [Blender exporter](tools/export_blender.py)
- [Testing and workers](docs/testing.md) · [public contracts](docs/blackbox.md) · [real scenes](docs/corpus.md) · [open requests](REQUESTS.md)

Run `make test` for local and configured worker checks. Review outgoing files with `python3 tools/test_workers.py --plan --verbose`.

## License

[MIT](LICENSE) covers original br code. See [third-party notices](THIRD_PARTY_NOTICES.md) for Cycles portions, GPL Blender scripts and asset terms.
