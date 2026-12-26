# Public compatibility corpus

Use the [pinned catalog](../corpus/sources.json) with Blender 5.3 and Python 3.10+. Review asset terms first.
The default `./br test` prepares [844 pinned inputs](../corpus/broad.txt) and uses the farm automatically. The standalone `tools/corpus.py` runs locally unless given `--farm`. Only verified public inputs and allowlisted source files leave the machine.

The runner indexes every Blender source before rendering. The original 104 retain their direct export protocol. The additional 740 use ingestion packages with exact replay. Batches discard temporary packages and exported scenes after scoring. Reports retain source hashes, byte coverage, previews and replay commands.

The [86 clean inputs at 8b61716](../corpus/required.txt) are regression checks on every selected backend. Other image mismatches, omissions and unsupported features remain visible in the coverage totals. Missing pinned inputs, invalid package evidence, timeouts, execution errors and incomplete runs fail the test. `./br test --strict` requires every scene to pass.

```sh
python3 tools/corpus_catalog.py prepare --offline
python3 tools/scene_tests.py --backend cpu --offline blender/attributes/attribute_pointcloud_color
```

For another matrix run after renderer edits, pass `--reuse-index RUN` to
`python3 tools/scene_tests.py`. Give it a trusted earlier matrix directory containing
`report.json`. The runner verifies catalog pins and file bytes again. It can reuse
the source coverage summary for each unchanged file when the index scripts, Python
version and saved summaries still match. The report records `reused_indexes`.
Older reports trigger a fresh scan. Ingestion, export, rendering and scoring still run.
Omit the flag to exercise the index CLI on every input.

Blender may load linked libraries before path checks.
Isolate untrusted files at the OS level even with auto-execution disabled.
Blender records pasted materials’ source files as provenance. Only exclusively weak references and fully embedded library archives bypass external file checks.

```sh
make build/br
python3 tools/corpus_catalog.py fetch blender/shader/blackbody
python3 tools/corpus.py preflight blender/shader/blackbody
python3 tools/corpus.py run blender/shader/blackbody --aux
```

Fetch dependencies with `--dependencies`. Only acquisition and pin updates need the network.
The active image in `big_quad_50452.blend` comes from the original [Blender report](https://projects.blender.org/blender/blender/issues/50452). The catalog pins the archived PNG by byte count and SHA-256. Preparation and farm transport verify it independently of the scene and reference image.
Open the printed run's `index.html` for logs and replay commands. The run is a new folder under `build/corpus/runs/` with one numbered folder per scene. A row's replay command runs it again this way. Use `--mutation both --reduce` to isolate exposure and shift changes.

Add `--ingest` to capture and verify each Blender input before opening the packaged source for export and Cycles.
Capture failures stop that scene. Local packages stay in the run folder. Farm packages stay on the worker for the job and only their replay evidence returns with the usual results.

Use `--reference-spp 2048 --reference-seed 9631` for a separate Cycles diagnostic, locally or on the farm.
The candidate and mutations still use `--spp` and `--seed`. Keep these diagnostics separate from the 32-sample score.

## Farm

```sh
python3 tools/corpus.py run --expanded --farm --plan
make corpus-farm
python3 tools/corpus.py agree RUN_LOCAL RUN_FARM --pair cpu:cpu --pair metal:metal
```

`--farm` sends each scene to a trusted worker from the [workers file](testing.md#workers). The worker exports it, renders the Cycles reference in its own Blender 5.3 and renders `cpu` and `cuda`.
By default Metal renders here from the `scene.br` and reference that the worker returned.

For a Linux controller, start the bridge from an updated checkout on the Mac.
Keep it running while the controller dispatches the Metal job.

```sh
# Mac
python3 tools/job_reverse.py connect USER@CONTROLLER
# Linux controller with the pinned input cached and BR_MAC_HOST unset
python3 tools/corpus.py run --farm --farm-only --device mac --farm-metal --backend metal blender/shader/blackbody
```

The Mac runs Blender and Metal and returns the report, scene and linear images.
On current snapshots Blender releases the CPU queue before the Metal render waits
for the GPU. An older bridge rejects the corpus request before receiving any files.
Run `python3 tests/corpus_reverse.py` for an offline check with two synthetic inputs.

On 2026-12-19 the command above passed through the reverse socket on Omarchy.
The returned report identified the Mac for Blender and rendering, with Blender
5.3.0 build `02f0899d78e3` matching the pin. At 64×64, 32 spp, depth 9 and seed
237 the combined linear RMSE was 0.02374 against a 0.17554 limit.
Both PFM files and the exported scene returned to the controller. `--plan` prints the workers, the files and their hashes without sending anything.

A worker receives the public test snapshot, the run settings and the scene's cached files. Each file must match its pin in `corpus/sources.json`. The worker checks the pins again.
Scenes with a missing, changed, symlinked or oversized input stay here, as do archives and native configs. Private files, caches, credentials and other paths are never read for sending.

Each row's `provenance` names the route, worker, job, snapshot, Blender build and the host of each stage. Use `replay` to reproduce a row on one machine.
A dropped worker is asked again and its scenes move to another worker. Scenes no worker finishes run here. `--farm-only` skips them instead, as the controller always does.
A row whose hashes, settings or Blender version differ from the request becomes an error. `agree` compares outcomes and references between two runs.

Inside WSL2 the worker uses the Windows Blender 5.3 install. Use `--device NAME` to pick workers and `--farm-wait SECONDS` to keep asking a silent farm.

On 2026-12-18, pc1, pc2, pc4 and pc5 handled 101 public inputs. Three stayed local.
After separating the adaptive mask offset from camera clipping, CUDA rendered all 94 comparable scenes.
CPU, Metal and CUDA matched the local baseline on all 104 classifications each (76 clean, 11 omissions, 7 image failures, 6 unsupported, 4 skipped).
The largest cross-host Cycles RMSE was 0.109, within that scene's limit.
Windows exports use CRLF line endings and differ from macOS exports in triangle coordinates by about 1e-5, so `scene.br` hashes differ between hosts.
The link to the workers dropped three times that morning. Runs that lost every worker finished here and say so in `provenance`.

## Safety limits

A step stops when its process tree holds more memory than the limit. The default is half of physical memory, at least 4 GiB, leaving 2 GiB for the host.
Set `--memory-mib` or `BR_CORPUS_MEMORY_MIB` to change it. `--disk-reserve-mib` sets the free disk space to keep (default 2048).
No step may write a file larger than 256 MiB. A larger output fails the step with a write error. When the user's Metal shader cache is larger, Metal renders without saving the new kernel, so each such step compiles again.
The row's detail gives the measured use, the limit and the host's memory. `python3 tools/corpus_host.py` prints this host's limit and Blender.

## Expanded set

[104 pinned IDs](../corpus/expanded.txt) include the pilot and additional Blender regression scenes.
After caching inputs, use `python3 tools/corpus.py run --expanded --backend cpu --backend metal`.
Add `--aux` only when checking data passes. Blender 5.3 can store each pass in a separate EXR part. The reader collects channels from all parts. `python3 tests/cycles_passes.py build/br --seed 37` checks the resulting depth and normals against an independent OpenImageIO read.

At `8b61716`, CPU, Metal and CUDA agreed on all 104 inputs at 64 px, 32 spp, depth 9 and seed 237.
Each recorded **86 clean passes**, six omissions, seven image failures and five unsupported inputs.
The seven gains since `260dd7b` cover two dicing scenes, three hair scenes, linked emitters and the enlarged Sun disc.

### Check the reference noise first

Run `python3 tools/corpus_replicates.py RUN_A RUN_B ...` with distinct candidate and reference seeds and otherwise identical settings.
It reports per-render variance and the mean cross-product of residuals from different seed pairs. That estimate of squared bias can be negative near zero. Two runs are exploratory. Neither the estimate nor a higher sample count changes the original score.

`python3 tools/corpus_bias.py SWEEP_A SWEEP_B` needs only the kept images of two sweeps with different seeds.
It screens for failures that more samples may pass and for passes with a difference that survives a change of seeds. Its labels are exploratory: one pair of seed pairs is not a convergence study, and its band uses spread across pixels, not across seeds. `python3 tests/corpus_bias.py` checks the tool on seeded synthetic sweeps. See the [results at 50d679b](cycles-correctness.md#corpus-mismatches).

Two Cycles renders at 32 spp can differ by more than the threshold. Render the scene at 2048 spp and
compare the seed 237 reference with it before debugging br. The difference estimates sampling noise for this pair. It does not bound the error of another renderer.

| Scene | Cycles RMSE, 32 vs 2048 spp | Limit |
| --- | --- | --- |
| bsdf/ggx_low_roughness | 0.153 | 0.140 |
| bsdf/glass_anisotropy | 0.309 | 0.114 |
| integrator/light_path_is_camera_ray | 0.607 | 0.352 |
| principled_bsdf/principled_bsdf_anisotropic_transmission | 0.208 | 0.088 |
| principled_bsdf/principled_bsdf_thin_glass | 0.140 | 0.092 |
| principled_bsdf/principled_bsdf_thinfilm_transmission | 0.0653 | 0.0656 |
| texture/sky_single_default | 122 | 0.47 |
| volume/volume_instance | 1.36 | 0.29 |
| light/all_light_types_in_volume | 5.8 | 0.15 |

Eight pairs exceeded the limit. Thin-film transmission came close. Check independent seeds before attributing a mismatch to the renderer.

## Original pilot

With the [pilot inputs](../corpus/pilot.txt) cached and both binaries built, run

```sh
python3 tools/corpus.py run --pilot --backend cpu --backend metal --aux --timeout 60
```

Blender 5.3.0, 64 px, 32 spp, depth 9, seed 237. Each backend had **4 clean passes, 10 omissions, 2 image failures and 3 unsupported inputs**.
Nine of 16 compared images met the exploratory linear RGB threshold (RMSE ≤ 0.02 + 0.20 × reference RMS). Five of those still lost features.

- Four scenes rejected Generated coordinates after topology changes. Only autosmooth had no other omission category.
- At 256 spp, seed 841, hair still exported no surface geometry. Light linking narrowly missed (0.0967 vs 0.0922). Isolate receiver masks before assigning a cause.
- Equidistant fisheye and two native LuxCore configurations were unsupported. LuxCore blends test Blender's interpretation. Native scores need matched camera, materials, lighting, transport and linear film.

Cycles uses box filtering and one fewer bounce than br depth. Compare fresh scene-linear RGB. Auxiliary passes and upstream display PNGs are diagnostic only.

## Replaying Bevel UVs on Linux

Blender 5.3.0 averages UVs in a set keyed by loop pointers. Address-dependent iteration can change the last bits between two independent evaluations. The optional [replay allocator](../tools/blender/replay_alloc.c) aligns allocations in the BMesh loop pool size range. It changes memory layout only. Snapshot comparison still requires identical raw digests. Other scenes or builds can still report differences.

For Ubuntu 24.04 x86-64 with glibc, extract the verified Blender 5.3.0 Linux release in a private directory. From the checkout, set `runtime` to that directory's absolute path and run the following commands.

```sh
cc -shared -fPIC -o "$runtime/slabs.so" tools/blender/replay_alloc.c
cat >"$runtime/blender" <<'SH'
#!/bin/sh
here=$(dirname "$0")
export LD_PRELOAD="$here/slabs.so:/lib/x86_64-linux-gnu/libc.so.6"
exec "$here/blender-5.3.0-linux-x64/blender" "$@"
SH
chmod 700 "$runtime/blender"
export BR_INGEST_BLENDER="$runtime/blender"
python3 tools/corpus.py preflight blender/shader/texture_coordinate_camera --ingest
```

On other glibc distributions, preload that distribution's libc instead, such as `/usr/lib/libc.so.6` on Arch Linux. With it, the eight `shader/texture_coordinate_*` inputs replay exactly with Blender 5.3.0; without it they replay within tolerance and the corpus row stops at ingestion.

Set the variable in the process running the corpus on each participating worker. The controller does not forward environment variables. The override applies only to ingestion. The worker continues to use its regular Blender for export and Cycles. The report records the ingestion build and rejects an override that does not match the pinned Blender revision. Keep the allocator local to the launcher. It uses glibc-specific symbols and can increase virtual memory use.

## Native LuxCore camera control

The pinned `3-spheres` scene lets us test framing and linear film independently
of scattering. Run the optional check in a Python environment with
`pyluxcore==2.11.2` on Linux. Use a fresh output directory and the shared
compute queue.

```sh
python3 tests/luxcore_camera.py build/br build/corpus/cache/luxcore/scenes/3-spheres build/lux-camera-237 --seed 237
```

The test verifies the source and three ASCII PLY files before making a
separate scene with the original camera and triangles. It replaces glass
with red, green and blue emitters and leaves out the fog and point light.
It supplies its own PATHCPU, Sobol and box filter settings. The original
configuration's output paths and batch directives are never read.
LuxCore's raw RGB film and br's linear PFM must both peak at 1, 2 and 4
in the corresponding channels. Each intensity centroid must agree to
0.1 pixel on each axis. The usual image error limit also applies.

For this perspective camera and default screen window the specified field
of view spans the longer image dimension. Convert it to a vertical angle
by multiplying the tangent of the half angle by `min(1, height / width)`.
The br vertical shift is `1 / height`. At 64 × 48, seed 237, using the
source angle directly gave RMSE 0.441. Converting the angle alone gave
0.190 and including the shift gave 0.0082. Replays at 64 × 48, 96 × 72,
64 × 64 and 48 × 64 with seeds 237 and 1237 on Linux CPU had maximum
centroid error below 0.023 pixel. Native sampling can overshoot the
32-sample stop condition between updates, so retain the reference,
settings and metrics from each run.

This control does not score either native input. The three spheres still
need the homogeneous exterior, dispersive glass interiors, point source
and bidirectional transport. LuxCore 2.11.2 warns about the legacy
`cauchyc` properties. LuxBall also needs its own thin lens, Disney and
glossy2 materials, mapped textures, area emitters and film settings.
