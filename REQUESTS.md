# Open requests

## Next

- Run the OpenTUI terminal smoke suite on CUDA and Metal workers with the matching GPU renderer and Python pyte installed.
- Add a public end-to-end wake check using an idle, authorized worker with a confirmed sleep state and a private relay.
- Provide an opt-in way to retrieve complete remote fixture logs after reviewing them for private worker paths and credentials.
- Isolate the persistent orthographic image residual at 256 spp after Generated coordinates are restored.
- Match Cycles mip filtering for projected image textures on finite area emitters.
- Isolate residuals on narrow and collimated ellipse lights with paired spread and MIS controls.

## Corpus

- Add named linear AOV and Cryptomatte comparisons for each authored view layer and eye.
- Trace UV bake margins through adjacent mesh faces and compare discontinuous tangent frames across seams.
- Add camera-free AO and Combined bake jobs with independent surface and visibility queries.
- Compare scene outcomes across run directories by scene, backend, snapshot and input digest, flagging incompatible settings and missing coverage.
- Add a retry command that selects failed or missing scene rows from a run and records new evidence in a separate folder.
- Match native LuxCore camera, materials, lighting and film before scoring.
- Give br-metal its own compiled-kernel cache (an `MTLBinaryArchive` under `build/`). Once the user's Metal cache passes the 256 MiB corpus cap, every corpus Metal step recompiles (20–80 s) and can reach `--timeout`.

## Shading and lights

- Implement wavelength-dependent transmission and verify the Principled dispersion spectrum against Cycles.
- Match Cycles bump differentials for glass and displaced tangent-space normal maps.
- Isolate the spot-light contributions after glossy bounces in the Light Path Ray Depth scene with paired Filter Glossy controls.
- Support volume boundaries on open water surfaces and degenerate volume-only sediment geometry where Cycles defines them.
- Extend Raycast and Bevel to shutter-time geometry and curves, with moving-hit and visibility image checks.

- Check grazing Charlie sheen and tint against microfiber.
- Preserve finite GPU means across float32 sample overflow.
- Evaluate Ambient Occlusion per hit instead of the vertex bake: `tests/cycles_live.py --only ao-coarse-mesh` gives br 0.915 against Cycles 0.848 on a coarse cube (#27).
- Validate photometric IES textures against calibrated Cycles lights.

## Cycles correctness

Measured cases and sources are in [the reference](docs/cycles-correctness.md). Move a case from `OPEN` to `CONTROLS` in `tests/cycles_correctness.py` with each fix.

- Implement per-light Max Bounces on CUDA and Metal and check paths immediately below and above the limit.
- Match unnormalized legacy tangent frames (B20). Map Range with equal From values, the 256-entry Constant Ramp table and the Bump strength clamp now match live Cycles.
- Match Cycles for a volume-only point cloud. The one-point `point-volume` and `point-diffuse` controls in tests/corpus_witnesses.py render identically in br.
- Match the Texture Coordinate to Surface conversion on the cube in `camera_equirectangular`. Hiding the cube reduces the brightness difference to 0.003% (docs/corpus-screen.md).
- Correct the persistent +7.95% brightness error in `image_mipmap_world_sun` across eight 2048 spp pairs (docs/corpus-screen.md).

## Glass and portals

- Extend portal masks beyond binary radial depth mixes.
- Check bounced squared emission across portal thresholds.

## Media and geometry

- Match a volume box whose face lies in a lit surface: `tests/cycles_live.py --only fog-on-floor --strict` gives br 0.91 against Cycles 0.56.
- Sample the baked Sky Texture environment by importance. Diffuse surfaces now reach it by BSDF sampling only.
- Align noncircular Huang cross sections with the authored curve normal and test projected silhouettes at oblique angles.
- Include analytic spheres and round strands in direct emitter sampling alongside emissive triangles.

## Camera and input

- Stop adaptive sampling with Cycles' half-buffer error (kernel/film/adaptive_sampling.h `film_adaptive_sampling_convergence_check`). A 0.02-unit emitter of 4000 W over a floor, 16x16, `--adaptive .05` at 4096 spp stops every pixel at 256 samples and renders the frame 10% dark (0.370 against 0.412). A partly covered edge pixel stays within 0.5%.

## Workers

- Compare split Mac/pc1–pc5 renders with unsplit output after disconnects.
- Install Linux Blender 5.3 with NumPy inside WSL on pc1–pc5, so corpus references stop depending on the Windows install.
- Bring pc3 back onto the tailnet. It has been offline for every corpus farm run.

## Ingestion

- Reproduce and eliminate nondeterministic UV replay drift on subdivision surfaces under multithreaded dependency graph evaluation.

## Deferred until performance work resumes

- Recover room CPU performance at matched error while preserving panel variance and dark masks.
