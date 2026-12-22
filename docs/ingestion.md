# Lossless Blender ingestion

A package preserves the original Blender file and captured dependencies byte for byte. Its serialized index covers every block in the main file and linked libraries. Blender supplies a primary evaluated frame and optional additional frame samples. Rendering support is measured separately.

```sh
./br ingest capture shot.blend pkg --root .
./br ingest inspect pkg --json
./br ingest verify pkg --replay
./br export pkg shot.br --report shot.json
./br ingest restore pkg restored
```

Use new directories for capture and restore. Restore reproduces the source tree relative to `--root` without rewriting absolute paths or recompressing files. It will refuse an incomplete package.

## Native rendering

`./br input.blend` and `./br tui input.blend` load the source directly. `./br blend-info input.blend`
prints the saved scene name, frame and render and display settings as JSON. Native rendering and
metadata inspection do not execute embedded scripts, run Blender or open external asset paths.
The independent package capture and replay commands above still require Blender for evaluation.

The Rust loader supports little-endian 64-bit Blender files, tested with 5.3, uncompressed,
gzip or Zstandard, up to 4 GiB decoded. It uses the file's SDNA schema, scopes local data
addresses to the owning ID and walks the active scene's collection tree.

- Cameras support perspective and orthographic projection. Lights include point, spot,
  area and sun. Camera, diffuse, glossy, transmission, volume and shadow visibility are
  recorded per object, including when objects share materials.
- The loader triangulates indexed meshes, including concave polygons, and shares the
  source mesh across compatible instances and resolves object material overrides.
  It handles a subset of angle-based circular
  bevels, area-weighted normals, quad subdivision, adaptive bilinear patches, scalar
  displacement and relative shape keys. Beveled legacy curves use swept segments.
  Modern strands use Catmull–Rom samples, ribbon or round intersections and hair shaders.
  Mesh-to-points graphs with a named radius attribute can produce particle geometry.
- Constant, linear and Bézier transform curves and parent transforms are evaluated at
  the saved frame. Motion blur uses 16 shutter intervals and supports rolling exposure.
  Textures are shared between snapshots.
- Surface, volume and displacement use the active output for Cycles. Surface programs
  support selected Principled, glass, metallic, translucent, transparent,
  emission, portal and hair graphs, including procedural noise, ramps, Gabor, wave,
  normal maps, bump, thin film, dispersion and subsurface inputs. Packed PNG and JPEG
  textures are decoded on demand in parallel. Volume support includes absorbing glass
  interiors and constant or selected procedural scattering boxes.
- A Render Layers → high-quality Fog Glow → Group Output chain runs after denoising,
  before the display transform. It requires a complete sample range. The TUI renders
  a standalone one-sample preview before the full frame. Linear output
  retains Cycles Film Exposure and the compositor effect. The evaluated exporter omits compositing.

The importer does not implement Blender's full dependency graph. Custom normals, bevel
corner topology, adaptive tessellation, texture coordinate generation, hair frames and
motion interpolation can differ. External libraries and textures,
instanced collections, view-layer exclusions, drivers, NLA, constraints, simulations, arbitrary
Geometry Nodes, shader groups and other compositor graphs require additional evaluation.
Detected approximations are reported on stderr. A clean diagnostic does not certify parity.
Use `--evaluated` for the Blender-backed path and `./br export` for its compatibility report.
Neither path writes to the source's output path.

Run `python3 tests/blend_features.py` after building to compare native linear images and depth
against separately evaluated scenes and a live Cycles compositor control. The tests invoke
Blender to generate the fixtures, then launch the Rust renderer with an empty PATH.
`tests/blend_render.py` additionally exercises the CLI, TUI, saved settings and compression.

## Read the serialized data without Blender

```sh
./br ingest index shot.blend --output index.json
./br ingest query shot.blend --schema Object
./br ingest query pkg --type Object --field id.name --field data --field 'loc[0]'
./br ingest query pkg --file source/libs/props.blend --code OB
./br ingest query pkg --block 8 --element 0
./br ingest query pkg --block 8 --raw 0 4
```

Quote field names containing brackets in shells that expand them. `index` works independently of whether Blender can evaluate a scene. It prints coverage and optionally writes the full index to a new file. Gzip, plain and Zstandard containers are supported. Zstandard needs Python 3.14+, python-zstandard or libzstd.

Queries use the file's own SDNA type declarations. A pointer returns its original address and the matching block numbers. Unresolved pointers return an empty list. Follow a link explicitly with `--block`. Fields accept dotted names and flat array indices. Use `--element` for arrays of records, `--offset` and `--limit` to page through blocks, and `--raw OFFSET SIZE` for up to 1 MiB of payload as hex. Numbers and strings are convenience views. Raw bytes preserve invalid text, float bit patterns and padding.

## Package layout

| Path | Contents |
| --- | --- |
| `manifest.json` | `br-ingest` v2, package ID, file hashes, dependencies, diagnostics, coverage and snapshot digests |
| `source/...` | Original containers, libraries, textures, sequences, UDIM tiles and other named inputs |
| `scene/serialized.json` | `br-blend-index` v1 with file metadata, block offsets and schema |
| `scene/datablocks.json` | Loaded Blender properties, node graphs and settings |
| `scene/evaluated.json`, `geometry/SHA256.bin` | Evaluated instances, transforms, render settings, lights, meshes and attributes |

Every `files[]` entry in the index has a `records` array in file order. Each row contains the decoded header offset, block code, old address, SDNA index, element count and payload size. Add `block_header_bytes` to the offset to locate the payload. Each `schema.structs[sdna].fields` row holds the type index, declaration index, byte offset and flat element count. Resolve these using `schema.types`, `schema.names` and `schema.sizes`. The original file supplies the payload and exact compressed framing.

The manifest, inspect JSON and both export modes report per-file `serialized` coverage. `covered_bytes` accounts for the decoded header, block headers, typed payloads, schema, opaque data and trailing bytes. `opaque_blocks` have no declared structure. `unknown_blocks` have unresolved layouts and stay accessible as raw bytes. `schema_complete` describes layout resolution only. Packed assets, scripts, simulations, custom data and animation survive even where br has no evaluator. Unknown file-header formats, malformed SDNA and truncated streams fail indexing.

## Verification and safety

`verify` checks canonical JSON, every digest, the geometry layout and the regenerated serialized index. It rejects symlinks, absolute package paths, traversal and unlisted files. It also reads v1 packages. Query builds their index on demand. To authenticate a package, compare its ID against a trusted copy.

Capture evaluates both the original and staged files. `verify --replay` and export evaluate the packaged source and compare every requested sample again. Replay redirects absolute paths and refreshes linked libraries, images, sounds, fonts and Alembic caches. The manifest retains the original source bytes even when the originals no longer exist.

### Animation and motion blur

```sh
./br ingest capture shot.blend pkg --frame 7 --sample 6.875 --sample 7.125
./br export pkg early.br --snapshot-only --frame 6.875 --report early.json
./br export pkg blur.br --snapshot-only --shutter --report blur.json
```

The primary frame defaults to the saved scene time. Repeat `--sample` to capture additional evaluated times, including subframes. Geometry blobs are shared across samples. Inspect JSON lists the extra times in `sample_times`. With `--snapshot-only`, select a single stored time using `--frame` or use all 2, 4, 8 or 16 additional times as equally weighted shutter strata in command order. Choose times within the desired exposure interval when using `--shutter`. The primary scene provides the base records. Live export still uses Blender's shutter settings.

### Color configuration

For a custom OpenColorIO configuration, put the config and all relative LUTs in a dedicated subdirectory under the capture root. Use `--ocio color/config.ocio` or set `BLENDER_OCIO` or `OCIO`. Capture includes every regular file in that directory and rejects symlinks. Replay sets the configuration before Blender starts. Avoid absolute LUT paths or search paths that lead outside the directory. They cannot be relocated by copying the tree.

### Isolated loading

For untrusted files, pass `--sandbox` on **each** capture, replay verification and live export. Use a narrow capture root containing only the intended inputs. The flag starts Blender under macOS sandbox-exec or Linux bubblewrap before opening the main file or any libraries. It requires the corresponding OS tool and fails closed if unavailable. Use the application binary on macOS and an installed Blender or dedicated runtime directory on Linux. The process can read its runtime, system resources, bridge code and inputs, with writes confined to scratch space. The Linux namespace has its own temporary filesystem and mounts installed ROCm, CUDA and Intel compiler runtime libraries under `/opt` read-only. This is an additional boundary around Blender. The host still parses serialized data. Keep using a disposable environment for hostile inputs.

Blender always runs offline with factory settings and auto-execution disabled. Without OS isolation, Blender may read linked libraries before auditing their paths. The source contains all original strings, paths and scripts. Keep private packages local.

### Cross-build replay

Transfer the intact package and run `./br ingest verify pkg --replay --blender /path/to/blender` on the receiving host. A build change prints the captured and replayed versions, revisions and platforms. A tolerance result preserves both digests. A drift result reports the first differing properties and exits 5.

The Linux Blender 5.3.0 `02f0899d78e3` capture of the pinned `attributes/attribute_pointcloud_color.blend` was checked on macOS arm64 using its preserved snapshot and source in a v1 envelope. The same 5.3.0 revision replayed within tolerance with a different authored digest. Blender 5.2.0 LTS `fbe6228777e7` reported drift in the brush properties, including `curve_auto_smooth`. These observations apply to this fixture. See [Bevel UV replay](corpus.md#replaying-bevel-uvs-on-linux) for the separate pointer-order investigation. Raw UV differences remain observable in `python3 tests/ingestion.py --only tolerance --seed 135`.

### Reproduce the portable scene checks

Run `python3 tests/ingestion.py --br build/br --only portable,isolation,tolerance --seed 135` for the generated volume, animation, relocated inputs, library boundary and raw UV regression. The fixture keeps the source in a separate directory and moves it away before replay. It checks the reported object ranges against the exported text and renders the sampled shutter. The surface program comparison against Cycles runs in `python3 tests/shader_groups.py build/br` with seed 7029.

For a baked gas volume, use the pinned Blender corpus with `openvdb/cache_smoke_sim_offset` alongside its scene. The following commands capture the baked configuration and VDB, then export and render the stored gas field.

```sh
./br ingest capture build/corpus/cache/blender/openvdb/smoke_sim_offset.blend gas
./br ingest verify gas --replay
./br export gas gas.br --snapshot-only --report gas.json
./br cpu gas.br gas.pfm 8 8 2 2 135
```

## Export and exit status

The [compatibility report](parity.md#scene-compatibility-report) adds an `ingestion` section with provenance, replay evidence, diagnostics, per-feature lowering status and totals. `--strict` refuses unsupported features and exporter warnings. `--snapshot-only` gives a Blender-free structural preview with meshes, cameras and basic lights. The preview compiles supported material links from the evaluated sockets, including Math, HSV, Geometry, Light Path, Principled, Mix Shader and Add Shader. Links that need live Blender data, including groups, UV textures and attributes, fall back to a flat material with a diagnostic. File-backed OpenVDB, generated Geometry Nodes grids and evaluated Mantaflow gas domains use captured voxel values and supported volume graphs. Bake simulations before capture. The preview does not simulate missing caches, interpolate unsampled times or lower hair.

The report's `ingestion.instances` holds one list per expanded scene, starting with the base followed by shutter strata. Each row names the object, parent, type and Blender persistent ID. Its `ranges` locate directly emitted geometry, placements, lights and media. For each range, take `count` lines starting at zero-based index `len(lines) - from_end` after expanding any shutter `copy` and `emit` commands. The `records` map counts line types. Empty ranges identify objects without direct records. Shared shader definitions, camera and world records are scene-wide. A shared asset definition belongs to its first emitter and later placements own their instance lines.

| Exit | Meaning |
| ---: | --- |
| 0 | Success |
| 1 / 2 | Internal error / invalid invocation |
| 3 | Invalid input, package or index |
| 4 | Missing or out-of-root dependency, incomplete package or failed closure check |
| 5 | Snapshot drift. Export can continue with explicit `--allow-drift` |
| 6 | Export refused, including strict lowering failures |
| 7 | Blender unavailable or unable to load the scene |

Failed capture or export leaves no new result. Explicit `--allow-incomplete` retains the partial package or outputs and still exits 4. Export removes stale output and report files before checking the package.
