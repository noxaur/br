# Cycles correctness reference

What br computes differently from Blender 5.3 Cycles, how each difference was established, and what to correct first.
Upstream paths are relative to `intern/cycles/` at Blender `02f0899d78e374b63e7181d9061e1f7ab03419cc`. br lines are at `50d679b`.

```sh
python3 tests/cycles_correctness.py build/br             # controls must hold, open differences are listed
python3 tests/cycles_correctness.py build/br --strict    # also fail while a difference is open
python3 tests/cycles_correctness.py - --emit build/cc    # write every scene and command, render nothing
./br run --fixture cycles_correctness_open --device NAME --backend cpu|cuda|metal   # measured table from a worker
```

Each case renders a generated scene through the CLI and compares pixels with the closed form of the cited kernel code.
`./br test` runs the controls on every backend. [Saved replays](../tests/cycles_correctness/failures.json) hold the scenes, commands and values measured for the open cases.

Evidence levels used below:

- **Measured**: a CLI case reproduces it on CPU and CUDA. The Metal rerun below used a later revision.
- **Source**: both sides were read and the difference is unambiguous, but nothing was rendered. Exporter findings stay at this level because Omarchy runs no Blender.
- **Likely**: one side was inferred. Check before acting.

## Film corrections since the audit

B4 and B5 are now controls. Depth uses the first camera sample and axial distance for perspective and orthographic views. Normal uses the facing shading normal. The measurements below describe the original renderer. See [film passes](camera-film.md#shadow-catchers-and-holdouts) for the shadow catcher and holdout rerun.

## Backlog

Ordered by how many real scenes each item changes and by how far the pixels move. B1 to B7, B9, B12 and B13 are measured.

| | Difference | Measured or predicted effect | Evidence |
| --- | --- | --- | --- |
| B1 (fixed) | Reflective and Refractive Caustics switches reach glass only | Floor lit through a metal ceiling: br 0.42, Cycles 0 | Measured |
| B2 (fixed) | Principled GGX alpha has a floor of 0.01 | Highlight peak at roughness 0.05: br 88.4, Cycles 1415 (16×). At 0.03: 123× | Measured |
| B3 | Direct and indirect clamps apply to each sampled contribution and export by default. Light selection probabilities can still differ outside point-only scenes. | Area and point controls both return 0.2 | Controls |
| B6 (fixed) | Glossy closures do not raise a shading normal that reflects below the surface | Metal with a 55° tilted normal under a unit world: br 0.002, Cycles about 0.5 | Measured, Cycles value estimated |
| B8 (fixed) | Glossy uses constant reflectance and signed anisotropy | White-world sphere mean 0.64 in both renderers | Live controls |
| B10 (fixed) | The pixel filter is never exported | Default Blackman-Harris 1.5 px puts 11.9% of an edge into the next pixel. br puts 0 | Source |
| B4 (fixed) | `--pass depth` stored ray distance and averaged samples | Plane 5 units away at 90° field of view: br up to 8.29, Cycles 5 | Measured |
| B5 (fixed) | `--pass normal` stored the triangle's winding normal | Back face seen from +z: br −1, Cycles +1. Smooth and bumped normals are lost too | Measured |
| B13 | Sheen uses the Cycles LTC lobe and directional albedo | White sheen under a unit world returns 0.01865 at roughness 0.5 and 0.34187 at 1 | Controls |
| B11 (fixed) | Area light Spread is ignored with a warning | Spread 90°: br 4.66× too dark on axis and lit beyond 45°, where Cycles is black | Source |
| B14 | Metallic BSDF preserves the complex IOR and Beckmann distribution | Copper grazing and tail controls have RMSE at most 0.000003 | Live controls |
| B15 (fixed on CPU) | Portal lights export as emitters. Cast Shadow off, camera-visible area and spot lights and light Max Bounces are dropped | A portal adds its default 10 W to the room. A shadowless lamp casts shadows | Source |
| B16 | Burley and Legacy scale the radius by 0.25/π. Skin uses dipole inversion and splits diffuse and rough refracted entry equally. Current Random Walk uses the d’Eon mapping. | Textured Skin across material slots has RMSE 0.02453 | Live control |
| B7 (fixed) | A portal crossing uses the bounce budget | Emitter behind two portals at depth 1: br 0, Cycles 0.75 | Measured |
| B17 (fixed) | Translucent scatter counts as a diffuse bounce | Differs when Transmission and Diffuse bounces differ, and leaks a world hidden from transmission | Source |
| B18 (fixed) | The bump shadowing term scales glossy closures | 30° tilt at cos 0.1: glossy darker by a factor 0.61, Cycles 1 | Source |
| B9 (fixed) | Polygonal aperture is turned by π/n | Three blades: blur skewness +0.54 in br, −0.54 in Cycles (corner on the opposite side) | Measured |
| B19 (fixed) | Specular Tint controls dielectric F0 and metallic F82 | Grazing spheres mean 0.7532 against 0.7534 at seed 361 | Live control |
| B12 (fixed) | A spot sphere light applies its cone to points inside the sphere | Floor point inside the sphere, outside the cone: br 0.041, Cycles 0.159 | Measured |
| B20 | Node boundary cases | Equal From values, Constant ramp steps, negative Bump strength and unnormalized legacy tangent frames match Cycles | Controls |
| B21 (partly fixed) | Film and camera gaps | Far clip, denoising albedo and normal definitions, panorama shift on the short axis, 16-step shutter, aperture blades 1 or 2 rejected | Source |

Corrections should land with the matching case moved from `OPEN` to `CONTROLS` in the [test](../tests/cycles_correctness.py).

Status after the parity pass: B1, B2, B6, B7, B9, B10, B11, B12, B17 and B18 are fixed on CPU, CUDA and Metal sources and
pass live Cycles cases in `tests/cycles_live.py` or controls in `tests/cycles_correctness.py`. B6 measures Cycles 0.7261
and br 0.7258 (`tests/cycles_correctness_blender.py`). B15 is fixed on CPU; CUDA and Metal refuse Cast Shadow off and light
Max Bounces with a diagnostic. For B20, live Cycles renders `to_min` for equal From values and clamps a negative Bump
strength, as br does; the Constant ramp now steps on the 256-entry table; the legacy tangent map preserves the interpolated normal length through reconstruction (`tests/inputs.py`). For B21, Clip End
and 1- or 2-blade apertures are fixed. The live suite now enforces `glossy-fresnel`, `glossy-anisotropy` and `specular-tint-grazing`.

Found and fixed by live Cycles cases in the same pass, on CPU, CUDA and Metal sources:

| Finding | Cycles source | Before | After |
| --- | --- | --- | --- |
| A transmitted ray tests transmission visibility only | `kernel/integrator/path_state.h` `path_state_ray_visibility` | Glass hidden from transmission still refracted its own rays: mean 0.906, Cycles 1.067 | 1.062 |
| Diffuse BSDF Roughness is energy-conserving Oren-Nayar | `kernel/closure/bsdf_oren_nayar.h` | Exported as Lambert | 0.4785, Cycles 0.4786 |
| Data passes behind a surface below the Alpha Threshold keep only the samples that pass it | `kernel/film/data_passes.h` | Normal behind a 30% transparent veil at full length | Mean length 0.297, Cycles 0.297 |
| Simplify's texture limit box-downscales stored bytes | `scene/image_cache.cpp` | Full-resolution 8-bit texture | Matches per block |
| A custom Pixel Jitter replaces the sequence | `blender/sync.cpp` `override_pixel_jitter_sample` | Warned and ignored | Matches per pixel |

The live suite also enforces exact integer chains beyond 2^24, coincident volume exits
on a lit floor (0.562 against Cycles 0.563), and Ambient Occlusion at the shading
point (0.845 against Cycles 0.848 on the coarse mesh). Local, inside and shadow
visibility controls exercise the same occlusion query. Run these with
`python3 tests/cycles_live.py build/br --only ao- --only exact-integers --only fog-on-floor --strict`.

The shader query hierarchy uses each shutter pose and includes ribbons, round
strands and spheres. The geometry suite checks moving hit distances, object-local
and hidden targets, and a moving bevel against two static poses. Run
`python3 tests/geometry_assets.py build/br --seed 8261 --blender none`.

### Rerun the renderer against saved Cycles images

For renderer edits, keep a live comparison and then replay the exported scenes.
The second command uses the saved seed and compares new frames in a temporary directory.

```sh
python3 tests/cycles_live.py build/br --only ao- --seed 237 --keep build/ao-live
python3 tests/cycles_live.py build/br --replay build/ao-live --strict
```

Replay checks the suite, exported scene and reference hashes. It lists any cases
that failed export checks and runs the valid pairs. Use `--only` to narrow the selection.
Explicitly selecting a case without a saved pair is an error.
Run live again to check Blender or exporter changes. Only the live command runs those programs
and checks exporter warnings. Use a separate keep directory for each set of comparisons.

### Where each difference lives

| | Cycles | br |
| --- | --- | --- |
| B1 | `kernel/svm/closure.h` `svm_node_closure_bsdf`: `!kernel_data.integrator.caustics_reflective && (ray_visibility & PATH_RAY_VISIBILITY_DIFFUSE)` at lines 251, 500, 604, 676, 719, 830 | `src/cpu/render.rs:2266` reads `glass_caustics` only in `Special::Glass`. `tools/export_blender.py:6672` writes it only when the scene has glass |
| B2 | `kernel/closure/bsdf_microfacet.h` `bsdf_microfacet_ggx_setup` (1181): `alpha_x = saturatef(alpha_x)`, singular only when `alpha_x * alpha_y <= 2e-10` | `src/cpu/principled.rs:72` `(roughness * roughness).max(0.01)`, `src/gpu/cuda/cuda_trace.cuh:1646` |
| B3 | `kernel/film/light_passes.h` `film_clamp_light` (126), called for direct light at 495 and for emission and background at 638, 668, 688. `scene/integrator.cpp:319` multiplies the setting by 3 for the RGB sum. Clamp Indirect defaults to 10 (`:133`) | `src/cpu/render.rs` applies the absolute RGB limit after throughput to hits, volume terms and direct samples. `uniform` and `tree` account for point selection. |
| B4 | `kernel/film/data_passes.h:55` `camera_z_depth`, written once with `film_overwrite_pass_float`. `kernel/camera/camera.h:550` | `src/cpu/render.rs:1925` `h.t + ray.clip` |
| B5 | `kernel/film/data_passes.h:77` `surface_shader_average_normal` | `src/cpu/render.rs:1926` `geometric(d)`, `src/scene/geometry.rs:129` |
| B6 | `kernel/closure/bsdf_util.h` `ensure_valid_specular_reflection` (322) through `maybe_ensure_valid_specular_reflection` (399) | `src/cpu/render.rs:3153` ends the path: `if smooth && ng.dot(d) <= 0. { break; }` |
| B7 | `kernel/integrator/path_state.h:122` `label & (LABEL_TRANSPARENT \| LABEL_RAY_PORTAL)` returns before `bounce` increases | `src/cpu/transport.rs:89` `self.path.depth + self.portals < depth` |
| B8 | `kernel/svm/closure.h:596` Glossy: `bsdf_microfacet_ggx_setup` with no Fresnel. Multiscatter GGX uses `bsdf_microfacet_setup_fresnel_constant(color)` (664). Anisotropy is `r(1 − a)`, `r / (1 − a)` (646) | `tools/export_blender.py:560` exports Glossy as `principled` with metallic 1, so `src/cpu/principled.rs:349` applies Schlick, and anisotropy uses the Principled mapping in `src/shader/closure.rs:243` |
| B9 | `kernel/sample/mapping.h` `regular_polygon_sample` (188): corners at `rotation ± π/n` | `src/cpu/camera.rs:153`, `src/gpu/shared/camera.inc:52`: corners at `rotation + 2πk/n` |
| B10 | `scene/film.cpp` `filter_table` (43), Blackman-Harris with `width *= 2` (58) | `src/cpu/camera.rs:92` box jitter. `tools/export_blender.py` has no pixel filter record or warning |
| B11 | `scene/light.cpp:264` `normalize_spread`, `kernel/light/area.h` `area_light_spread_attenuation` (106) | `tools/export_blender.py:5548` warns and exports 180° |
| B12 | `kernel/light/spot.h:101` `if (d_sq > r_sq) eval_fac *= spot_light_attenuation`, and `:190` | `src/cpu/render.rs:2895` `cosine *= projection * l.spot(-w)` |
| B13 | `kernel/closure/bsdf_sheen.h` `bsdf_sheen_setup` with the `table_sheen_ltc` albedo | `src/materials/sheen_ltc.rs` supplies both the transform and the albedo for layer attenuation |
| B14 | `kernel/svm/closure.h:564` `bsdf_microfacet_setup_fresnel_conductor` | `tools/export_blender.py` exports RGB n and k with the distribution. `src/cpu/principled.rs` evaluates complex Fresnel and the Beckmann lobe. |
| B15 | `scene/light.cpp:389` a portal has no contribution. `kernel/integrator/state_util.h:459` `SHADER_CAST_SHADOW`. `kernel/light/light.h` `light_select_reached_max_bounces` | `tools/export_blender.py:5527` has no portal test. `use_shadow` is read only for warnings (`:5985`) |
| B16 | `kernel/integrator/subsurface_random_walk.h:73` `sigma_t = sigma_t_prime / (1 − g)`. `kernel/closure/bssrdf.h:66` `bssrdf_setup_radius` scales Burley and Legacy by `0.25 / π` and treats Skin apart (73, 305) | `src/cpu/render.rs:1755` `random_walk`, `:2794` disk sampling, `tools/export_blender.py:570` |
| B17 | `kernel/closure/bsdf_diffuse.h:124` `LABEL_TRANSMIT \| LABEL_DIFFUSE` | `src/cpu/render.rs:3132` `state.scatter(s, true, true)`, `src/cpu/transport.rs:99` |
| B18 | `kernel/closure/bsdf.h` `bump_shadowing_term` (94) softens only `CLOSURE_IS_BSDF_DIFFUSE` (123) | `src/cpu/render.rs:899`, `:3157` `texture::shadow` on the whole BSDF |
| B19 | `kernel/svm/closure.h` Principled: `f0 = F0 * tint`, `f90 = 1`, metallic F82 from Specular Tint | `tools/export_blender.py:604`, `src/shader/closure.rs:293` |
| B20 | `kernel/svm/map_range.h:32`, `kernel/svm/ramp.h` `rgb_ramp_lookup` (57), `kernel/svm/tex_coord.h` `svm_node_normal_map`, `kernel/svm/bump.h` | `tools/export_blender.py:784`, `:814`, `src/cpu/texture.rs:132`, `src/shader/mod.rs:740` |
| B21 | `kernel/camera/camera.h:170` far clip, `kernel/film/denoising_passes.h:113`, `kernel/film/adaptive_sampling.h`, `blender/camera.cpp:466` | `tools/export_blender.py:3668`, `:3694`, `src/cpu/render.rs:2642`, `src/film/mod.rs:229`, `src/film/mod.rs:121` |

## Contracts that hold

Checked against the same revision. The last column names the control in the new test, or says that the code was only read. Other suites guard many of these already.

| Area | Contract | Cycles | Control |
| --- | --- | --- | --- |
| Depth | br `depth` is Max Bounces + 1. Per-type limits allow `limit + 1` scatters. The last vertex still finds emission | `kernel/integrator/path_state.h` `path_state_next` | read |
| Roulette | `min(sqrt(max(throughput)), 1)`, one draw per bounce. The start is one bounce early when Min Bounces is 2 or more (variance only) | `path_state_continuation_probability`, `scene/integrator.cpp:226` | read |
| MIS | Power heuristic, weight 1 after the camera and after singular lobes, transparent crossings keep the previous pdf | `kernel/integrator/shade_surface.h` | read |
| Filter Glossy | `alpha_floor = 0.5 sqrt(1 − min_pdf / strength)` | `kernel/integrator/shade_surface.h` | read |
| Point light | L = ρ I cos / (π d²). A sphere light seen from inside reads ρ I / (π r²) | `kernel/light/point.h`, `scene/light.cpp` | `point-lambert`, `point-inside-sphere` |
| Area light | L = ρ P / (π² d²) below a small rectangle. Ellipse area is π/4 of its box | `kernel/light/area.h` | `area-lambert` |
| Sun, spot, visibility | Disk radiance E / (π sin²(angle/2)), spot smoothstep cone, per-closure light visibility | `kernel/light/distant.h`, `spot.h`, `common.h` | `light-nodiffuse`, rest read |
| Clamp | Mean absolute RGB at most the setting per contribution | `kernel/film/light_passes.h` | `clamp-point-direct` and `clamp-area-direct` |
| GGX | D, height-correlated Smith G and the peak at roughness 0.1 and 0.2. Multiscatter factor and LUTs match | `kernel/closure/bsdf_microfacet.h` | `ggx-peak-0.1`, `ggx-peak-0.2`, `glossy-normal-20deg` |
| Principled layering | Sheen over coat over emission, metallic, transmission, specular, diffuse, with albedo scaling | `kernel/svm/closure.h` | read |
| Glass | Rough refraction Jacobian, 1/ior when backfacing, alpha 1 behind glass on a transparent film | `bsdf_microfacet.h`, `path_state.h:159` | `alpha-glass` |
| Volumes | HG and Draine phase, Principled Volume coefficients, emission integral, Beer–Lambert. Scatter distance sampling is unbiased with a different strategy | `kernel/closure/volume*.h`, `kernel/integrator/shade_volume.h` | read |
| Hair | Chiang lobes, melanin and reflectance mappings | `kernel/closure/bsdf_principled_hair_chiang.h` | read |
| Camera and passes | Sensor fit, shift, near clip, perspective depth of field, equirect and equidistant fisheye, shutter position. Depth on the axis and the front-face normal | `kernel/camera/camera.h` | `bokeh-side`, `depth-on-axis`, `normal-front` |
| Nodes | Noise hashes and bases, fBM variants, Voronoi, Wave, Magic, Checker, Brick, Gradient, Gabor, White Noise, Mapping, Math safe operations, blackbody within 2.8e-7 | `kernel/svm/` | read |
| Portals and world | A portal chain shows what lies behind it when depth allows. A convex Lambertian plane under a unit world reads its albedo | `kernel/integrator/path_state.h:122`, `shade_background.h` | `portals-depth-3`, `world-lambert`, `caustics-on` |

## Measurements

50d679b on render-pc5 and render-pc1, seed 4409, 2026-12-18. All 15 controls passed on CPU and CUDA, and both hosts returned the same values.

| Case | br CPU | br CUDA | Cycles | |
| --- | --- | --- | --- | --- |
| `ggx-peak-0.05` | 88.42 | 88.40 | 1415 | B2 |
| `ggx-peak-0.03` | 88.42 | 88.40 | 10 920 | B2 |
| `depth-perspective` | 8.285 | 8.415 | 5 | B4 |
| `normal-back` | −1 | −1 | 1 | B5 |
| `caustics-off-metal` | 0.4222 | 0.4213 | 0 | B1 |
| `bokeh-polygon` | 0.537 | 0.542 | −0.544 | B9 |
| `sheen-albedo-0.5` | 0.0833 | 0.0833 | 0.0186 | B13 |
| `sheen-albedo-1` | 0.1414 | 0.1414 | 0.3419 | B13 |
| `clamp-area-direct` | 0.9998 | 0.9999 | 0.2 | B3 |
| `portals-depth-1` | 0 | 0 | 0.75 | B7 |
| `glossy-normal-55deg` | 0.0020 | 0 | 0.5 ± 0.3 | B6 |
| `spot-inside-sphere` | 0.0405 | 0.0421 | 0.159 | B12 |

The CPU and CUDA values of the stochastic cases come from independent sample streams and agree within 4%. Two streams are not a calibrated uncertainty, but each gap to Cycles is larger than their difference by an order of magnitude or more.
The value for `glossy-normal-55deg` is a bound: the raised normal puts the reflection on the horizon and half of a narrow lobe stays above it. Confirm it with a live Cycles render before using it as a tolerance.

### Metal rerun

On 2026-12-19, Omarchy dispatched `./br run --fixture cycles_correctness_open --device mac --backend metal`
at `12a7353` through the reverse bridge. The strict fixture exited 1 with these ten differences.
The right column is the fixture target, including the approximate B6 bound above.

| Case | br Metal | Target |
| --- | ---: | ---: |
| `ggx-peak-0.05` | 88.4 | 1.41e3 |
| `ggx-peak-0.03` | 88.4 | 1.09e4 |
| `caustics-off-metal` | 0.421 | 0 |
| `bokeh-polygon` | 0.542 | −0.544 |
| `sheen-albedo-0.5` | 0.0833 | 0.0186 |
| `sheen-albedo-1` | 0.141 | 0.342 |
| `clamp-area-direct` | 1 | 0.2 |
| `portals-depth-1` | 0 | 0.75 |
| `glossy-normal-55deg` | 0.00418 | 0.5 |
| `spot-inside-sphere` | 0.0421 | 0.159 |

## Corpus mismatches

See the [CPU follow-up](corpus-screen.md) for the archived row selection, dark-image analysis and 2048 spp replays. The tables below preserve the original screen.

Baseline: the renderer and exporter of 50d679b. Every worker snapshot (`9bfa85c8`, `5921acf0`, `23d48abb`, and `3367b986` and `6bda54c7` for the last 69 replicate inputs) has the `src` and exporter trees of 50d679b and differs only in the test and check files of this audit. Later commits on the feature base and pending shader graph changes are not in these numbers.
All 844 inputs ran on CPU and CUDA at 64 px, 32 spp, depth 9, seed 237, on 2026-12-18.

| Sweep part | Rows | Worker |
| --- | --- | --- |
| `matrix-hof0q707`, 344 inputs | 440 | render-pc1 |
| | 244 | render-pc5 |
| | 4 | none: two LuxCore inputs skipped by the controller |
| `matrix-kh0kq0c3`, 500 inputs | 1000 | render-pc1 |
| Replicate, 219 inputs | 438 | render-pc1 |

The renderer binary hash changes with every snapshot and worker (CPU on render-pc1: `f3fdeb9b`, `3b7dff18`, `66f012a6`, `9275c477`, `b24f9e3b`; on render-pc5: `0b1ec835`) although the renderer source is the same. A snapshot that changed only `tools/check.py` still produced a new hash. The [build-path check](#build-path-check) reproduces this effect on a single worker. `tools/corpus_bias.py` flags a row whose two binaries differ.
The earlier report (`build/corpus/runs/combined-844-replays/report.json`) was not on this host, so its 70 and 71 mismatches cannot be matched row by row.

| | pass | fail | omission | unsupported | error | skipped |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | 486 | 67 | 234 | 46 | 9 | 2 |
| CUDA | 487 | 66 | 234 | 46 | 9 | 2 |

- The one backend difference is `denoise/denoise_passes_specular`, which fails on CPU only, as before.
- The 9 errors are ingestion refusals, not image results: `reports/big_quad_50452` (missing texture) and eight `shader/texture_coordinate_*` inputs ("replay within tolerance, not exact: geometry of Background Plate").
- Metal was not run. Its 70 earlier mismatches are unverified here.

```sh
BR_TEST_BACKENDS=cpu,cuda BR_TEST_LOCAL_BACKENDS= BR_TEST_REMOTE_BACKENDS=cpu,cuda python3 tools/scene_tests.py --offline
python3 tools/corpus.py run IDS --compact --farm --backend cpu --backend cuda --seed 1237 --reference-seed 9631 [--ingest]
python3 tools/corpus_bias.py SWEEP_A SWEEP_B --backend cpu --json bias.json
```

### What the corpus cannot see

`tools/blender/corpus.py:167` forces a box pixel filter, clamps 0, adaptive sampling off, denoising off and one bounce budget. B3, B10 and the adaptive and denoise parts of B21 can never fail a corpus row.
The limit is 0.02 + 0.20 × reference RMS. In a dark image the absolute term dominates, so a large relative error passes.

### `denoise_passes_specular`

- Original settings: CPU RMSE 0.0578 against limit 0.0474 (fail), CUDA 0.0461 (pass).
- The 32 spp reference differs from one 2048 spp reference by RMSE 0.0346.
- Against that 2048 spp reference (seed 9631) at candidate seeds 237, 1237 … 7237, all 16 rows pass. Mean RMSE is 0.0333 on CPU (0.025 to 0.0425) and 0.0271 on CUDA.
- The 8-seed mean image has RMSE 0.0141 on CPU and 0.0085 on CUDA. Noise alone predicts 0.0120 and 0.0097. Brightness differs by +0.12% and −0.15%.
- CPU is noisier than CUDA in 6 of 8 seeds.

This is consistent with reference noise at the threshold and shows no bias above about 1% RMSE. It is eight seeds against one reference, not a convergence study. It does not show that CPU and CUDA have equal variance, and it does not rule out a small correction.

### Two-seed screen of failures and passes

A second sweep used candidate seed 1237 and reference seed 9631. Each worker log shows br called with seed 1237, Blender recorded seed 9631 in each row, and every non-flat image differs between the sweeps.
The mean over pixels of (candidate₁ − reference₁)(candidate₂ − reference₂) estimates the squared error that more samples would not remove. The band is ±5 standard errors across pixels.
Read every label as exploratory. There is one pair of seed pairs, pixels are not independent, and the band is not a seed-to-seed interval. A label ranks a row for a many-seed or high-sample study. It proves neither convergence nor that no fix is needed.
The replicate returned 219 of the 219 selected inputs. On CPU 219 rows were compared: 67 failing in at least one sweep (40 above the limit, 5 below, 22 ambiguous) and 152 passing in both (66 detected, 54 without a detected difference, 32 ambiguous). 0 rows were unavailable and 0 did not reach a comparison in the second sweep.

Failing rows whose band lies above both limits (`bias-above-limit`). Columns: estimated RMSE on CPU and CUDA, the larger limit, relative brightness, estimate over pixel standard error.

| Family | Scenes | CPU | CUDA | Limit | Brightness | Pixel z |
| --- | --- | --- | --- | --- | --- | --- |
| pointcloud | `points_volume` | 0.852 | 0.853 | 0.030 | +739% | 22 |
| bake | `bake_from_multires_displacement`, `bake_from_multires_displacement_use_lowres`, `bake_from_multires_normal`, `bake_from_multires_vector_displacement_object`, `bake_from_multires_vector_displacement_tangent` | 0.114 | 0.114 | 0.029 | +95% | 14 |
| principled_bsdf | `principled_bsdf_thin_subsurface` | 0.199 | 0.199 | 0.057 | -84% | 24 |
| shadow_catcher | `shadow_catcher_pt_fully_transparent` | 0.057 | 0.058 | 0.020 | n/a | 69 |
| opengl | `input_light_pass_ray_length` | 0.365 | 0.365 | 0.129 | -65% | 116 |
| bake | `bake_cage` | 0.121 | 0.121 | 0.043 | +61% | 22 |
| mesh | `texture_space_mesh_modifier` | 0.353 | 0.353 | 0.131 | -31% | 22 |
| light_linking | `light_link_instanced_receiver` | 0.131 | 0.131 | 0.049 | -54% | 10 |
| opengl | `input_texture_coordinate_camera` | 0.273 | 0.273 | 0.103 | -57% | 115 |
| bake | `bake_from_selected` | 0.107 | 0.107 | 0.044 | +45% | 19 |
| opengl | `converter_backbody` | 0.162 | 0.162 | 0.068 | -54% | 113 |
| shadow_catcher | `shadow_catcher_pt_simple_semi_transparent_surface` | 0.047 | 0.047 | 0.020 | n/a | 58 |
| openvdb | `smoke_sim_offset` | 0.459 | 0.459 | 0.202 | -32% | 43 |
| shadow_catcher | `shadow_catcher_pt_volume_sparse` | 0.049 | 0.049 | 0.022 | +673% | 58 |
| shadow_catcher | `transparent_glass` | 0.048 | 0.048 | 0.023 | +417% | 54 |
| light | `light_tree_multi_distant` | 0.206 | 0.206 | 0.101 | -49% | 13 |
| sss | `subsurface_thickness` | 0.072 | 0.072 | 0.037 | -100% | 16 |
| shadow_catcher | `shadow_catcher_pt_volume` | 0.041 | 0.041 | 0.023 | +307% | 45 |
| shadow_catcher | `shadow_catcher_cornell_box_instanced`, `shadow_catcher_cornell_box_real` | 0.062 | 0.062 | 0.035 | -74% | 132 |
| shadow_catcher | `shadow_catcher_pt_volume_dense` | 0.038 | 0.038 | 0.023 | +242% | 40 |
| motion_blur | `fluid_motion_blur` | 0.175 | 0.175 | 0.108 | -35% | 78 |
| sss | `subsurface_random_walk_thin` | 0.051 | 0.051 | 0.034 | +50% | 48 |
| render_layer | `aov_transparency` | 0.126 | 0.126 | 0.084 | +22% | 21 |
| openvdb | `openvdb_overlap` | 0.051 | 0.051 | 0.035 | -31% | 34 |
| shadow_catcher | `shadow_catcher_pt_simple_transparent_mix_surface` | 0.041 | 0.041 | 0.029 | +109% | 42 |
| camera | `camera_polygonal_bokeh` | 0.507 | 0.493 | 0.365 | +1% | 16 |
| reports | `sobol_uniform_41143` | 0.200 | 0.203 | 0.147 | +20% | 14 |
| openvdb | `openvdb_smoke` | 0.046 | 0.046 | 0.035 | -34% | 29 |
| gsplat | `gsplat_radiance_attr` | 0.092 | 0.092 | 0.078 | -3% | 25 |
| hair | `principled_hair_directcoloring` | 0.042 | 0.041 | 0.035 | +3% | 19 |
| denoise | `denoise_oidn_catcher_matte`, `denoise_oidn_catcher_matte_adaptive`, `denoise_oidn_catcher_pass`, `denoise_oidn_catcher_pass_adaptive` | 0.040 | 0.039 | 0.036 | +43% | 38 |
| shadow_catcher | `shadow_catcher_pt_simple_transparent_film` | 0.040 | 0.039 | 0.036 | +43% | 38 |

Failing rows whose band lies below both limits (`bias-below-limit`): more samples may pass them.

| Family | Scenes | CPU | CUDA | Limit | Brightness | Pixel z |
| --- | --- | --- | --- | --- | --- | --- |
| principled_bsdf | `principled_bsdf_thinfilm_transmission` | 0.024 | 0.031 | 0.066 | -3% | 1 |
| bsdf | `ggx_low_roughness` | 0.029 | 0.000 | 0.141 | -0% | 1 |
| light | `translucent_inside_outside` | 0.014 | 0.016 | 0.076 | -1% | 1 |
| integrator | `raytrace_backface_off`, `raytrace_backface_on` | 0.006 | 0.025 | 0.105 | +4% | 0 |

Failing rows left ambiguous: the band straddles the limit.

| Family | Scenes | CPU | CUDA | Limit | Brightness | Pixel z |
| --- | --- | --- | --- | --- | --- | --- |
| integrator | `shading_offset` | 0.756 | 0.795 | 0.194 | +39% | 1 |
| denoise | `denoise_gradients` | 3.087 | 3.400 | 1.156 | -10% | 1 |
| light | `light_tree_node_subtended_angle` | 1.524 | 1.121 | 0.969 | +10% | 1 |
| bake | `bake_from_active_camera_smooth` | 0.523 | 0.278 | 0.345 | +12% | 2 |
| hair | `principled_hair_absorptioncoefficient` | 0.036 | 0.036 | 0.032 | +2% | 19 |
| light | `cast_shadow_versioning` | 0.060 | 0.060 | 0.057 | -15% | 16 |
| hair | `principled_hair_melaninconcentration` | 0.030 | 0.030 | 0.029 | +1% | 18 |
| gsplat | `gsplat_small_model` | 0.112 | 0.112 | 0.111 | -3% | 37 |
| light | `sphere_spot_light` | 0.057 | 0.058 | 0.058 | -17% | 9 |
| image_texture_limit | `image_texture_limit_byte1_16bit`, `image_texture_limit_byte3_16bit`, `image_texture_limit_byte4_16bit` | 0.056 | 0.056 | 0.056 | +19% | 25 |
| denoise | `denoise_passes_specular` | 0.037 | 0.000 | 0.049 | +1% | 2 |
| guiding | `guiding_caustics` | 0.027 | 0.000 | 0.080 | +1% | 1 |
| integrator | `light_path_is_camera_ray` | 0.077 | 0.053 | 0.376 | +0% | 0 |
| bsdf | `glass_anisotropy` | 0.000 | 0.000 | 0.114 | -2% | -1 |
| image_mipmap | `image_mipmap_world_sun` | 0.000 | 0.000 | 0.136 | +24% | -3 |
| principled_bsdf | `principled_bsdf_anisotropic_transmission` | 0.000 | 0.060 | 0.111 | +5% | -1 |
| principled_bsdf | `principled_bsdf_thin_glass` | 0.000 | 0.058 | 0.092 | -0% | -1 |
| texture | `sky_multiple_default` | 0.000 | 0.000 | 34.515 | +83% | -1 |
| texture | `sky_single_default` | 0.000 | 0.000 | 30.810 | +87% | -1 |
| volume | `overlapping_different_anisotropy` | 0.000 | 0.000 | 0.834 | -4% | -0 |

Among the ambiguous rows, `image_texture_limit_byte{1,3,4}_16bit` are 19% brighter than Cycles in both sweeps with the estimate 1% under the limit. `sky_single_default` (+87%) and `image_mipmap_world_sun` (+24%) are dominated by sun-disc outliers, and two 32 spp sweeps say nothing about their bias.

Passing rows with a detected difference (`bias-detected`): the band excludes zero and the estimate is at least 5% of the reference RMS.

| Family | Scenes | CPU | CUDA | Limit | Brightness | Pixel z |
| --- | --- | --- | --- | --- | --- | --- |
| light | `light_tree_bump_map_no_correction` | 0.076 | 0.076 | 0.084 | -25% | 20 |
| bsdf | `metallic_beckmann_physical` | 0.069 | 0.069 | 0.079 | -12% | 10 |
| shadow_catcher | `shadow_catcher_pt_simple_transparent_mix_surface_film` | 0.030 | 0.030 | 0.035 | -6% | 47 |
| image_texture_limit | `image_texture_limit_generated_byte` | 0.048 | 0.048 | 0.056 | +16% | 25 |
| image_texture_limit | `image_texture_limit_byte1`, `image_texture_limit_byte3`, `image_texture_limit_byte4`, `image_texture_limit_packed_byte1`, `image_texture_limit_packed_byte3`, `image_texture_limit_packed_byte4` | 0.047 | 0.047 | 0.056 | +16% | 24 |
| motion_blur | `hair_topology_change` | 0.044 | 0.044 | 0.055 | -8% | 16 |
| sss | `sss_hair` | 0.023 | 0.024 | 0.031 | +28% | 28 |
| denoise | `denoise_oidn_catcher_matte_with_shadow`, `denoise_oidn_catcher_matte_with_shadow_adaptive` | 0.030 | 0.030 | 0.039 | -8% | 43 |
| shadow_catcher | `shadow_catcher_pt_simple` | 0.030 | 0.030 | 0.039 | -8% | 43 |
| openvdb | `openvdb_interpolation`, `openvdb_slice` | 0.017 | 0.017 | 0.024 | -88% | 47 |
| denoise | `denoise_oidn_catcher_matte_exposure`, `denoise_oidn_catcher_pass_exposure` | 0.020 | 0.020 | 0.028 | +43% | 38 |
| shader | `diffuse_normal_map` | 0.053 | 0.053 | 0.084 | +7% | 18 |
| camera | `camera_equirectangular` | 0.054 | 0.054 | 0.090 | +11% | 38 |
| bsdf | `velvet` | 0.018 | 0.018 | 0.031 | -22% | 31 |
| guiding | `guiding_sss` | 0.030 | 0.031 | 0.054 | -6% | 16 |
| sss | `subsurface_cubic`, `subsurface_gaussian`, `subsurface_random_walk` | 0.021 | 0.021 | 0.037 | +2% | 24 |
| bsdf | `glossy_multiscatter_ggx` | 0.019 | 0.019 | 0.036 | +2% | 11 |
| motion_blur | `velocity_custom_normals` | 0.037 | 0.037 | 0.071 | +2% | 18 |
| reports | `sss_and_volume_39823` | 0.092 | 0.090 | 0.178 | +5% | 32 |
| attributes | `attribute_volume_element_mesh` | 0.037 | 0.037 | 0.073 | -2% | 23 |
| denoise | `denoise_oidn_catcher_matte_with_shadow_exposure` | 0.015 | 0.015 | 0.030 | -8% | 43 |
| sss | `sss_concave_clamp` | 0.023 | 0.022 | 0.047 | -1% | 23 |
| sss | `sss_reflection_clamp` | 0.017 | 0.017 | 0.036 | -9% | 36 |
| light_linking | `shadow_link_volume` | 0.028 | 0.028 | 0.059 | -3% | 13 |
| render_layer | `shadow_catcher_ao_pass` | 0.019 | 0.019 | 0.041 | +11% | 33 |
| displacement | `vector_displacement_tangent` | 0.017 | 0.017 | 0.037 | -3% | 22 |
| sss | `subsurface_random_walk_anisotropy` | 0.018 | 0.018 | 0.040 | -9% | 23 |
| bsdf | `glossy_ggx` | 0.015 | 0.015 | 0.035 | +0% | 11 |
| bsdf | `metallic_multiggx_physical` | 0.031 | 0.032 | 0.074 | -7% | 8 |
| pointcloud | `points_transparent` | 0.010 | 0.009 | 0.024 | +17% | 10 |
| camera | `camera_equiangular_cubemap_face` | 0.027 | 0.027 | 0.071 | -0% | 10 |
| integrator | `ao_approximate` | 0.013 | 0.013 | 0.033 | -6% | 48 |
| volume | `volume_transparent_shadow` | 0.020 | 0.020 | 0.057 | +4% | 10 |
| shader | `invert` | 0.048 | 0.048 | 0.138 | +1% | 9 |
| reports | `sss_spatial_splits_48860`, `sss_spatial_splits_mblur_48860` | 0.017 | 0.017 | 0.049 | -6% | 12 |
| bsdf | `metallic_ggx_physical` | 0.026 | 0.026 | 0.074 | -6% | 7 |
| volume | `volume_output_surface` | 0.009 | 0.009 | 0.031 | +9% | 19 |
| sss | `subsurface_base_color_mix` | 0.010 | 0.010 | 0.034 | -1% | 18 |
| reports | `sss_spatial_splits_48860_camera_only` | 0.013 | 0.013 | 0.047 | -4% | 13 |
| camera | `camera_fisheye_equidistant` | 0.018 | 0.018 | 0.067 | +1% | 20 |
| opengl | `converter_vector_math` | 0.014 | 0.014 | 0.057 | -4% | 37 |
| image_texture_limit | `image_texture_limit_packed_byte3_16bit` | 0.015 | 0.014 | 0.063 | -0% | 15 |
| displacement | `displacement_flat_smooth_shading` | 0.008 | 0.008 | 0.034 | -7% | 46 |
| displacement | `both_displacement` | 0.007 | 0.007 | 0.036 | -6% | 22 |
| displacement | `both_displacement_corner_normals` | 0.006 | 0.006 | 0.032 | -6% | 20 |
| denoise_animation | `denoise`, `denoise_multipart`, `merge`, `merge_denoise` | 0.008 | 0.008 | 0.040 | -4% | 8 |
| displacement | `compare_bump` | 0.006 | 0.006 | 0.031 | -6% | 34 |
| sss | `subsurface_burley` | 0.006 | 0.006 | 0.037 | -2% | 7 |
| sss | `subsurface_behind_glass` | 0.006 | 0.006 | 0.037 | -2% | 5 |
| motion_blur | `curve_motion_blur` | 0.004 | 0.004 | 0.031 | +0% | 15 |
| opengl | `input_geometry_position` | 0.004 | 0.004 | 0.033 | -2% | 17 |
| hair | `hair_geom_transmission` | 0.003 | 0.003 | 0.030 | -6% | 15 |

Of the other replicated passes, 54 have a band under 5% of the reference RMS (`no-bias-detected`) and 32 are ambiguous. Neither label certifies a row.
The 60 passing inputs chosen as controls, without regard to the first screen, give 47 `no-bias-detected`, 10 ambiguous and 3 `bias-detected` on CPU (`image_texture_limit_packed_byte3_16bit`, `converter_vector_math`, `input_geometry_position`). Whether those three are real small differences or false detections is not known, so the screen's false-positive rate is not calibrated.
`openvdb/openvdb_interpolation` and `openvdb/openvdb_slice` pass while 87.5% darker than Cycles in the first sweep. The image is dark, so the absolute term carries the limit.
CPU and CUDA labels differ on 4 rows: `camera/camera_negative_scale` (no-bias-detected, ambiguous), `guiding/guiding_caustics` (ambiguous, bias-below-limit), `light/spot_light_adaptive_split` (no-bias-detected, ambiguous), `mesh/double_instance_transformation` (ambiguous, bias-detected).

### Links to the backlog

| Corpus evidence | Item |
| --- | --- |
| `camera_polygonal_bokeh` fails in both sweeps | B9, measured by `bokeh-polygon` |
| `metallic_beckmann_physical` passes 12% too dark | B14 |
| `subsurface_random_walk_thin` fails, subsurface rows pass with a detected difference, `principled_bsdf_thin_subsurface` is 84% too dark | B16 |
| `camera_equirectangular` passes 11% too bright | B21, cause not isolated |
| Shadow catcher, bake, multires, gsplat, point cloud volume, OpenVDB, hair and light linking failures | Outside B1–B21. Shadow catchers and bake were not audited |

The links above were by subsystem only in the original audit. See the [controlled replays](corpus-screen.md#three-minimal-controls) for subsequent evidence.

## Build-path check

Two clean `make build/br` runs from one `git archive 12a7353` in separate, equal-length
directories on the same Mac produced SHA-256 prefixes `09316498` and `d641b032`.
`strings` showed different absolute Cargo build directories in the embedded source
location ending in `/out/shader_ops.rs`. The generated Rust code is included from
`OUT_DIR`. Before the code signature identified by `otool -l`, `cmp -l` found
differences only in that directory component and the Mach-O UUID.
Repeating both clean builds with `RUSTFLAGS=--remap-path-prefix=BUILD_ROOT=/br-build`,
substituting each observed directory prefix before `/release/build/` for `BUILD_ROOT`,
produced byte-identical executables. Both had SHA-256
`5353baea8a36c378a3682caa663830040a23f96646f6449b151a9ff877d23dff`.
The remapping was confined to the experiment.

The absolute path also occurs in a retained Linux CPU worker executable
(`ece7cacc`) under a job-specific scratch root. A snapshot can change that root
without changing the renderer. Keep comparing the original hashes. This experiment
cannot establish that paths explain every byte of the historical PC binaries or
that two workers agree on rendered pixels.

## Unresolved

- The first sweep stopped at 344 inputs and was resumed. render-pc5 rendered 244 of its rows and then left the network, so every later row and the whole replicate come from render-pc1. Comparing the saved reports by input SHA-256 and backend reveals 33 shared inputs. All 66 CPU and CUDA pairs have matching scene hashes and classifications. The initial sweep used seed 237 and the replicate used 1237 with reference seed 9631, so agreement at identical settings remains untested.
- The two-seed screen is exploratory. No label in it is a confidence statement, and rows whose renderer binaries differ between the sweeps are only flagged.
- The [follow-up](corpus-screen.md#confirming-the-original-screen) covers the 40 above-limit failures. A smaller witness can still admit multiple causes.
- The [high-sample follow-up](corpus-screen.md#eight-independent-sun-pairs) found a persistent brightness error in `image_mipmap/image_mipmap_world_sun`. Its cause remains open.
- The Metal mismatches of the earlier report and its row-by-row list were not available for comparison.
- No exporter finding (B8, B10, B11, B14, B15, B19, B20) was executed. Each needs a Blender host: build the node or light, export, and compare with live Cycles.
- B6 has no exact expected value, and B16 and B21 have no closed-form case. Their scenes need shader graphs or Blender.
- CUDA and Metal ports were compared with CPU only where a case ran or a line is cited.
- Guiding, light tree selection, OSL, light and shadow linking internals, cryptomatte and shadow catchers were not audited. Holdout and shadow catcher are refused by the exporter.

### Adaptive stopping (B21)

The film compares the full RGB sum with twice the class A sum, using Cycles' alternating-bit sample parity, film exposure and intensity normalization. It also keeps the variance guard for partial coverage. Equal black halves cannot establish convergence in a lit scene with scattering surfaces. The rare-light case in `tests/production_film.py` uses a 0.02-unit emitter with emission 4000 above a diffuse floor. At seed 873 on Linux CPU, the former adaptive result was 0.02136 against the 4096-sample mean 0.32959. The new result matches that mean. The existing edge check still stops flat pixels at 16 and samples the edge through 32.
