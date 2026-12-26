# Open requests

## Next

- Compare native motion blur with Cycles on custom shutter curves, constrained cameras and NLA tracks.
- Add native subdivision for meshes with face-varying attributes and non-quad topology.
- Compare native bevel junctions and weighted normals against Cycles on mixed smooth and flat faces.
- Extend native shader translation to nested groups with paired Cycles fixtures.
- Support additional compositor chains and saved PNG output when rendering a .blend directly.
- Run the OpenTUI terminal smoke suite on CUDA and Metal workers with the matching GPU renderer and Python pyte installed.
- Add a public end-to-end wake check using an idle, authorized worker with a confirmed sleep state and a private relay.
- Provide an opt-in way to retrieve complete remote fixture logs after reviewing them for private worker paths and credentials.
- Resolve the 32 spp failure of the 5° disk in `ellipse_light_spread` (RMSE 0.09432 against 0.06492 with MIS on and off). See [paired controls](docs/light-pairs.md).

## Corpus

- Add named linear AOV and Cryptomatte comparisons for each authored view layer and eye.
- Trace UV bake margins through adjacent mesh faces and compare discontinuous tangent frames across seams.
- Add camera-free AO and Combined bake jobs with independent surface and visibility queries.
- Compare scene outcomes across run directories by scene, backend, snapshot and input digest, flagging incompatible settings and missing coverage.
- Add a retry command that selects failed or missing scene rows from a run and records new evidence in a separate folder.
- Match native LuxCore camera, materials, lighting and film before scoring.
- Give br-metal its own compiled-kernel cache (an `MTLBinaryArchive` under `build/`). Once the user's Metal cache passes the 256 MiB corpus cap, every corpus Metal step recompiles (20–80 s) and can reach `--timeout`.

## Shading and lights

- Measure the [diagonal density replay](docs/renderer-math.md#volume-replays) against live Cycles over a range of volume step sizes before changing the midpoint quadrature.
- Implement wavelength-dependent transmission and verify the Principled dispersion spectrum against Cycles.
- Match Cycles bump differentials for glass and displaced tangent-space normal maps.
- Match the bright paths from `Ray Depth Spot light` with Filter Glossy 1 in `light_path_ray_depth`. The isolated lamp fails at seeds 237 and 1237. See [paired controls](docs/light-pairs.md).
- Resolve the 32 spp image error in `volume/implicit_volume` with both sediment and water active (CPU RMSE 0.04836 against 0.04684 at 64 × 64, depth 9, seed 237).

## Cycles correctness

Measured cases and sources are in [the reference](docs/cycles-correctness.md). Move a case from `OPEN` to `CONTROLS` in `tests/cycles_correctness.py` with each fix.

- Correct the persistent +7.95% brightness error in `image_mipmap_world_sun` across eight 2048 spp pairs (docs/corpus-screen.md).

## Media and geometry

- Resolve the RTX 5060 CUDA timeout for `volume/implicit_volume` with both open boundaries active at 64 × 64, 32 spp, depth 9 and seed 237 within the existing 90-second corpus limit.
- Resolve the CUDA `sequence1.br` timeout in `tests/medium_fields.py --seed 7519` on the RTX 5060 at 16 × 16, 256 spp, depth 4, without raising the 120-second limit.

## Workers

- Compare split Mac/pc1–pc5 renders with unsplit output after disconnects.
- Install Linux Blender 5.3 with NumPy inside WSL on pc1–pc5, so corpus references stop depending on the Windows install.
- Bring pc3 back onto the tailnet. It has been offline for every corpus farm run.

## Ingestion

- Reproduce and eliminate nondeterministic UV replay drift on subdivision surfaces under multithreaded dependency graph evaluation.

## Deferred until performance work resumes

- Recover room CPU performance at matched error while preserving panel variance and dark masks.
