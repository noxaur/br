# Lossless scene ingestion

An ingestion package keeps a Blender scene before br lowers it. It holds the exact source bytes, every file the scene needs, and a snapshot of the authored and evaluated scene.
Lowering to `.br` stays lossy. The package never claims a lossless render. The export report lists what br approximated, skipped or could not lower.

## Commands

```sh
python3 tools/ingest.py capture INPUT.blend PACKAGE --root ROOT
python3 tools/ingest.py verify PACKAGE
python3 tools/ingest.py export PACKAGE OUTPUT.br --report REPORT.json
```

`./br ingest ...` forwards to the same tool.

| Command | Needs Blender | Result |
| --- | --- | --- |
| `capture` | yes | Writes the directory `PACKAGE` with `manifest.json`. `PACKAGE` must not exist. |
| `verify` | no | Checks every digest, the manifest and the snapshot. Prints `ok` and the package id. |
| `verify --replay` | yes | Also reopens the packaged source and compares the evaluated scene with the snapshot. |
| `export` | yes | Verifies, replays the packaged source, checks it against the snapshot, then writes `OUTPUT.br` and `REPORT.json`. |
| `export --snapshot-only` | no | Writes a structural preview from the snapshot alone. See [Preview without Blender](#preview-without-blender). |
| `inspect` | no | Prints a summary. `--json` prints it as JSON. |

Options:

- `capture --root ROOT`. Every file the scene needs must be inside `ROOT`. The default is the folder of `INPUT.blend`. Capture copies only the files the scene names, never the whole folder.
- `capture --frame N`. Snapshot frame. The default is the frame saved in the file.
- `capture --allow-incomplete`. Writes the package even when files are missing or outside `ROOT`, marks it `"complete": false` and exits 4.
- `export --report PATH` is required. The report is where the losses are listed.
- `export --sample-clamp`. Passed to the exporter.
- `export --strict`. Exits 6 when the report contains an unsupported feature or an exporter warning.
- `export --allow-drift`. Continues when the replayed scene differs from the snapshot, and records the difference.
- `export --allow-incomplete`. Exports an incomplete package. Still exits 4.
- `--blender PATH` on any command that needs Blender. The default is `$BLENDER`, then `blender` on `PATH`.
- `--log PATH` keeps the output of the last Blender run. `--timeout SECONDS` limits each run.

## Exit status

| Code | Meaning |
| ---: | --- |
| 0 | The command did what it says. |
| 1 | Internal error. |
| 2 | Usage error, including an input that is not a `.blend` inside `ROOT` and a `PACKAGE` that already exists. |
| 3 | Invalid package. A digest, the manifest, the version or a path failed validation. |
| 4 | Incomplete. A required file is missing or outside `ROOT`, or the package is marked incomplete. |
| 5 | Replay drift. The packaged source no longer evaluates to the captured snapshot. |
| 6 | Lowering refused. The exporter rejected the scene, or `--strict` found a loss. |
| 7 | Blender is unavailable, failed or cannot read the file. |

A failed `capture` leaves no `PACKAGE`, unless `--allow-incomplete` was given.
`export` deletes an existing `OUTPUT.br` and report first. A failed `export` leaves neither, except when `--allow-incomplete` writes both and exits 4.
Diagnostics go to stderr as `ingest: error: ...` or `ingest: warning: ...`. Capture prints the local path of each missing file there. The manifest never stores it.

## Package layout

```text
PACKAGE/
  manifest.json            version, digests, dependencies, diagnostics
  source/...               INPUT.blend and its files at their paths relative to ROOT, byte for byte
  scene/datablocks.json    authored data: node trees, groups, links, socket values, objects, cameras, lights, settings
  scene/evaluated.json     evaluated instances, transforms, cameras, lights and geometry records
  geometry/SHA256.bin      evaluated geometry and attributes, one file per distinct content
```

The package holds only regular files. `verify` rejects symbolic links, files the manifest does not list, absolute paths and `..`.
The package can be moved, copied or archived. Paths written relative to the `.blend` resolve inside `source/`. Absolute paths into `ROOT` are redirected to `source/` in memory during replay. The stored bytes never change.

## Manifest

`manifest.json` has sorted keys, two-space indentation, ASCII escapes and one trailing newline. Any other spelling fails `verify`.
It holds no timestamps and no host paths.
Capturing the same files from two different folders with the same Blender build gives byte-identical packages.

| Field | Content |
| --- | --- |
| `format`, `version` | `"br-ingest"` and `1`. Other versions fail with exit 3. |
| `package_id` | `sha256:` of the manifest text in that form without this field. |
| `complete` | `false` when a required file is missing, outside `ROOT`, or the closure check failed. |
| `blender` | Version, build hash and platform used for the capture. |
| `source` | Package path, size and SHA-256 of the main `.blend`. |
| `files` | Every file in the package except the manifest: `path`, `size`, `sha256`, `role`. |
| `dependencies` | Every external path the scene names: `raw`, `raw_sha256`, `users`, `kind`, `status`, `files`. |
| `snapshot` | `scene`, `frame`, `subframe`, counts, render size, `state_digest`, `authored_digest` and the closure result. |
| `diagnostics` | Sorted records with `code`, `severity`, `subject` and `detail`. |
| `claims` | What the package asserts. `rendering` is always `not claimed`. |

Digests are lowercase hexadecimal SHA-256. Roles are `main`, `dependency`, `snapshot` and `geometry`.
`raw` is the path as authored when it is relative. An absolute path becomes `<ROOT>/...` or `<EXTERNAL>/name`. `raw_sha256` identifies the authored string.

| Dependency status | Meaning |
| --- | --- |
| `present` | Copied into `source/`. |
| `packed` | Stored inside a `.blend`. No file is needed. |
| `embedded_library` | A library archive stored inside the `.blend`. |
| `provenance` | Blender only remembers where a data-block came from. |
| `blender_builtin` | Shipped with Blender. |
| `optional_missing` | An absent script source or simulation cache folder. Blender evaluates without it. |
| `missing`, `outside_root` | Required and not packaged. The package is incomplete. Files outside `ROOT` are never copied. |

### Closure check

Capture evaluates the scene twice. The first run reads the original files. The second run reads only the staged package.
The stored snapshot comes from the second run. Capture fails with exit 4 when the two runs differ or a packaged file resolves outside the package.
`"closure": "verified by replay from the package"` records the result.

## What the snapshot preserves

- **Source bytes.** The main `.blend`, linked libraries, images, UDIM tiles, image and volume sequences and other named files are stored unmodified. Packed files stay inside their `.blend`.
- **Authored data.** Every data-block Blender loaded, by a generic walk of its properties. Each node keeps its type, properties, sockets, default values and custom properties. Links name their nodes and sockets by index. Group nodes name their group. A node or setting br cannot lower is still recorded in full.
- **Evaluated scene.** Every instance of the render dependency graph at the snapshot frame, with its world matrix, instancer, persistent id, visibility and material slots. Meshes keep face offsets, corner normals and every attribute with its domain and type. Curve, text and metaball objects are stored as the meshes Blender renders. Hair curves, point clouds and particle hair keep their evaluated points.
- **Cameras, lights and settings.** Authored values, evaluated values at the frame, world matrices and the camera view frame. Cycles, film, color management and view layer settings.

Path properties never hold a host path. A packaged file reads `<ROOT>/...` and any other absolute path reads `<ABSOLUTE>/name`.
Text blocks and Python driver expressions are recorded by SHA-256 and length, not repeated. The source bytes keep them.
References inside a data-block look like `{"ref": "nodes[2].outputs[0]"}`. References to another data-block look like `{"id": ["MATERIAL", "Name", library]}`.
Each geometry record lists its arrays with `name`, `domain`, `data_type`, `dtype`, `components`, `count`, `offset` and `nbytes`. Arrays are little-endian and contiguous in `geometry/SHA256.bin`.

Diagnostic severities:

| Severity | Meaning |
| --- | --- |
| `retained` | Kept in the source bytes only. Animation, simulations, particle state, volume voxels and Grease Pencil strokes need Blender to evaluate again. |
| `approximated` | The snapshot differs from a render evaluation, such as viewport evaluation of a scene without a camera. |
| `unsupported` | br cannot use the feature. It is still in the package. |
| `blocked` | A script, Python driver or OSL shader was recorded but not run. The evaluated snapshot reflects that. |
| `incomplete` | A required file is not in the package. |

New snapshots record SHA-256 hashes for external dependencies. Replay detects a replaced texture even if the manifest hashes were updated. Older packages need recapture for this check. Anyone who can rewrite both the snapshot and manifest can change the package. Compare its ID with a trusted copy to verify provenance.

## Safety

Blender runs with `-b --factory-startup --disable-autoexec --offline-mode` and a private configuration folder. User preferences cannot enable scripts.
Text blocks, Python drivers and add-ons do not run. OSL is not compiled.
Blender opens linked libraries while loading a file. Run untrusted scenes in an OS sandbox.
`verify`, `inspect` and `export --snapshot-only` never start Blender and never open a file outside `PACKAGE`.

## Export report

`REPORT.json` is the exporter's [compatibility report](parity.md#scene-compatibility-report) with one added key, `ingestion`:

- `package_id`, `source_sha256`, `complete`, `incomplete`
- `replay`: `matches` is true or false. `match` is `exact`, `tolerance` or `drift`. It holds both digests, both Blender builds and the differing paths.
- `lowering`: one entry per feature with `feature`, `status`, `detail` and counts
- `lowering_totals`, `diagnostics`, `render` with a suggested br command
- `mode`: `replay`, or `snapshot-only` for the preview below
- `fidelity`: exactly `"source": "exact"` and `"rendering": "not claimed"`

With a matching replay, `OUTPUT.br` is byte-identical to `./br export` on the original files. The exporter's `warnings` and `issues` keep their meaning.

| Lowering status | Meaning |
| --- | --- |
| `lowered` | Records were written. This is not a parity claim. |
| `approximated`, `manual` | br changes the feature, or needs a CLI option. |
| `limited` | A shader node with image checks for a limited use. See the [shader inventory](shader-coverage.md). |
| `unverified` | A shader node without image evidence. |
| `unsupported` | Nothing was written. This includes point clouds, Grease Pencil and unlowered volumes, which the exporter skips without a warning. |
| `warning` | An exporter warning. |
| `retained`, `blocked` | A package diagnostic. |

## Preview without Blender

`export --snapshot-only` lowers the stored snapshot with no Blender installed. It writes evaluated mesh faces, the perspective or orthographic camera with depth of field, point, spot, sun and area lamps, a constant world and one flat color per material.
It ignores node graphs, hair, volumes, UVs, normals and motion, and lists each loss in the report. Its report sets `"mode": "snapshot-only"` and `"replay": null`.
Use it to inspect a package or to check captured geometry against the exporter. The check is independent, because this path never runs the exporter.
On BMW27, with 1.68 million triangles in 112 instances, `./br cpu --pass depth` gave the same depth at every pixel of a 160 by 90 frame for both files. The largest difference was 0.00008.
Expect differences where the exporter displaces, blurs motion or writes hair.

## Limits

- The snapshot holds one frame. Other frames need the packaged source and Blender.
- `verify` checks integrity, not meaning. A consistent package with a wrong snapshot passes. `verify --replay` and `export` catch it with exit 5.
- Evaluated state can differ between Blender versions and platforms. Small numeric differences report `tolerance`. Larger ones stop with exit 5 unless `--allow-drift` is given.
- Absolute paths to non-library, non-image files are redirected during replay but not reloaded. The closure check fails when that changes the scene.
- Free-form strings such as custom properties are stored as authored. They can hold a path that a person typed.
- Lowering totals count features, not pixels. Use the [corpus](corpus.md) and the [feature matrix](parity.md) to compare images with Cycles.
