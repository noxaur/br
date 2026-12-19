# Lossless Blender ingestion

A package preserves the original Blender file and captured dependencies byte for byte. Its serialized index covers every block in the main file and linked libraries. Blender also supplies one evaluated frame. Rendering support is measured separately.

```sh
./br ingest capture shot.blend pkg --root .
./br ingest inspect pkg --json
./br ingest verify pkg --replay
./br export pkg shot.br --report shot.json
./br ingest restore pkg restored
```

Use new directories for capture and restore. Restore reproduces the source tree relative to `--root` without rewriting absolute paths or recompressing files. It will refuse an incomplete package.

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

Capture evaluates both the original and staged files. `verify --replay` and export evaluate the packaged source and compare the snapshots again. Linked libraries and images with absolute paths are reloaded from the package during replay. Other absolute paths are redirected without reloading. Different Blender builds can report tolerance or drift. Use `--frame N` at capture to override the saved frame.

Blender runs offline with factory settings and auto-execution disabled. It can load linked libraries before auditing paths. Use OS isolation for untrusted files. The source contains all original strings, paths and scripts. Keep private packages local.

## Export and exit status

The [compatibility report](parity.md#scene-compatibility-report) adds an `ingestion` section with provenance, replay evidence, diagnostics, per-feature lowering status and totals. `--strict` refuses unsupported features and exporter warnings. `--snapshot-only` gives a Blender-free structural preview with meshes, cameras and basic lights. The preview compiles supported material links from the evaluated sockets, including Math, HSV, Geometry, Light Path, Principled, Mix Shader and Add Shader. Links that need live Blender data, including groups, UV textures and attributes, fall back to a flat material with a diagnostic. File-backed OpenVDB previews lower supported volume graphs using the captured frame and the active sites of referenced grids. The preview omits animation, hair, generated volumes and motion blur.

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
