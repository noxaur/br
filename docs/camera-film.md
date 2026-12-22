# Camera and film

Use the saved aspect ratio and [sensor shift](camera-shift.md). Camera and object motion share [shutter samples](geometry.md#sampled-shutters).

```sh
./br cpu --pass depth scenes/room.br build/depth.pfm 320 240 16 4 37
./br metal --transparent --multilayer scenes/room.br build/room.exr 320 240 16 4 37
```

`clip_start N` starts camera rays on the near plane, as Cycles does. Closer geometry is invisible to them.
The orthographic corpus scene failed only on the floor edge that Clip Start cuts. `clip_end N` ends camera rays at Clip End, measured as Cycles does along the view axis for perspective cameras.

Use `lens radius focus_distance` with `panorama`, `fisheye`, `equiangular` or `cylindrical` to focus at a constant radial distance from the camera. The aperture lies perpendicular to each viewing direction.
The Blender exporter supports equidistant and equisolid fisheye, a radial polynomial, mirror ball and stereo eyes. See [render jobs](render-jobs.md) for the camera records and limits.

Transparent RGB is premultiplied. PFM rows start at the bottom. Compare linear HDR before exposure, denoising or display transforms.
Use fixed samples for parity. Adaptive stopping can miss rare bright paths.

Add `sampler cycles_5_3_box` to a scene to match Cycles 5.3 background Automatic draws for Box jitter, circular defocus, Lambert bounces, GGX glass, sphere light cones and two unclamped point lights in scene order.
Surface roulette starts after one guaranteed scatter unless `roulette N` is set. Keep the original total with `--sample-range START TOTAL`. Remove `pixel_jitter` first. Other path decisions, grouped lights, general light trees and non-Box filters remain independent.
Run `python3 tests/cycles_sampling.py build/br` for live sample-subset checks.

## Shadow catchers and holdouts

Enable Transparent Film and the view layer's Shadow Catcher pass for a replacement plate. Export the scene, then render a linear multilayer EXR.

```sh
./br export plate.blend build/plate.br --report build/plate.json
./br cpu --multilayer build/plate.br build/plate.exr 640 360 128 9 237
```

Multiply the new plate by the RGB shadow pass in linear light. Alpha-over the premultiplied matte once.

```
output = matte.rgb + (1 - matte.a) * shadow.rgb * plate.rgb
```

| CLI pass | Multilayer EXR | Meaning |
| --- | --- | --- |
| `shadow-catcher` | ViewLayer.Shadow Catcher.R/G/B | Per-channel multiplier. One is neutral. Reflected light can raise it above one. |
| `matte`, `matte-alpha` | ViewLayer.Shadow Catcher Matte.R/G/B/A | Foreground radiance and coverage up to the first catcher hit. |
| `combined`, `alpha` | ViewLayer.Combined.R/G/B/A | With the separate catcher pass enabled, Combined is the matte. Otherwise it includes the approximate grayscale shadow in alpha or over the visible background. |

Catcher layers are written when a catcher is present. The standalone matte EXR also has alpha. Film exposure affects matte RGB once and cancels out of the multiplier. Use linear output with no view transform for compositing. The separate `direct` and `indirect` diagnostics partition raw radiance before catcher processing and film exposure. Direct includes camera emission, background and single-scatter lighting. These aggregate diagnostics do not split out individual Cycles BSDF passes.

Scene records use `object ID shadow_catcher` or `object ID holdout` after any visibility options. Holdout takes precedence. A Holdout material can also be a weighted `closure_holdout` in a surface graph. `shadow_catcher_pass` selects the separate pass behavior. `transparent_glass R` preserves background eligibility for refracted paths up to the roughness threshold. The exporter records non-default minimum transparent bounces with `transparent_roulette N`. Matte alpha integrates the survival probability at the catcher before throughput compensation, as in Cycles. Use `pass_alpha_threshold A` for data passes (default 0.5). For a diffuse and transparent mix, the threshold uses alpha clamped per channel before averaging. Smooth and rough diffuse lobes both contribute to the draw when their mean weight reaches 0.00001. Below the alpha threshold, the probability of passing through equals the transparent weight divided by the sum of the transparent and diffuse weights, each averaged over RGB. For example, mixing a 50% gray diffuse shader with 70% white transparency gives alpha 0.3 and a pass probability of 0.7 / (0.7 + 0.3 × 0.5). If the sample scatters at the veil, it writes no normal and its depth stays at that surface. Surviving paths carry the transparency divided by the sampling probability into the next roulette trial. The explicit `cycles_5_3_box` sampler uses the Cycles BSDF and termination draws for these steps. `tests/cycles_passes.py` compares depth and normal with live Cycles. Depth uses the first sample of the requested range, axial distance for perspective and orthographic cameras, radial distance for panoramas and zero for misses. Normal uses facing, smooth or bumped shading normals.

The renderer replays each camera sample with the same random draws up to the split. The reference continuation sees catcher geometry, analytic lights and the world. The ordinary continuation sees the full scene. The film subtracts the foreground from the full sum, divides by the reference sum channel by channel, and blends toward white by uncovered area. A zero denominator returns one. This follows Cycles 5.3 `kernel/integrator/shadow_catcher.h`, `kernel/film/light_passes.h` and `kernel/film/read.h`. Resolve a complete sample range together. Averaging already divided shadow images from separate runs generally gives a different result.

### Verification

Run `python3 tests/shadow_catcher.py build/br --seed 8219` or substitute `build/br-metal` and held-out seed 46093. The live check reads Blender's multipart EXR and br's scanline EXR. It compares independent Cycles channels and replacement plates, including Diffuse Direct and Diffuse Indirect for a white diffuse camera surface. A transparent plane in front of empty space yields Cycles EXR depth 1e10, represented by zero in br. Failures retain the commands, scene and images in `build/catcher-*`.

Local Blender 5.3 (02f0899d78e3), 64 px, 32 spp, depth 9, seed 237, Box filter. The table uses the same cached Blender inputs and Cycles references for the starting CPU renderer (101ae17) and both candidates. The limit is unchanged at 0.02 plus 0.20 times reference RMS. Names below omit the `shadow_catcher/` directory.

| Scene | CPU before | CPU after | Metal after | Limit |
| --- | ---: | ---: | ---: | ---: |
| `shadow_catcher_cornell_box_instanced` | 0.06237 | 0.00597 | 0.00577 | 0.03489 |
| `shadow_catcher_cornell_box_real` | 0.06237 | 0.00597 | 0.00577 | 0.03488 |
| `shadow_catcher_pt_fully_transparent` | 0.05747 | 0.0 | 0.0 | 0.02 |
| `shadow_catcher_pt_simple` | 0.02993 | 0.0046 | 0.00453 | 0.03936 |
| `shadow_catcher_pt_simple_semi_transparent_surface` | 0.04651 | 0.0 | 0.0 | 0.02 |
| `shadow_catcher_pt_simple_transparent_film` | 0.03969 | 0.00419 | 0.00412 | 0.03608 |
| `shadow_catcher_pt_simple_transparent_mix_surface` | 0.04133 | 0.00485 | 0.00488 | 0.02927 |
| `shadow_catcher_pt_simple_transparent_mix_surface_film` | 0.03074 | 0.00481 | 0.00479 | 0.03454 |
| `shadow_catcher_pt_transparent_lamp_only_0.2` | 0.01471 | 0.0 | 0.0 | 0.02 |
| `shadow_catcher_pt_transparent_lamp_only_0.8` | 0.01662 | 0.0 | 0.0 | 0.02 |
| `shadow_catcher_pt_transparent_lamp_only_1.0` | 0.01887 | 0.0 | 0.0 | 0.02 |
| `shadow_catcher_pt_volume` | 0.04148 | 0.00249 | 0.00247 | 0.02301 |
| `shadow_catcher_pt_volume_dense` | 0.03795 | 0.00417 | 0.00421 | 0.02299 |
| `shadow_catcher_pt_volume_sparse` | 0.04898 | 0.00186 | 0.00183 | 0.02187 |
| `shadow_catcher_world` | 0.07284 | 0.0727 | 0.0727 | 0.03521 |
| `transparent_glass` | 0.04811 | 0.00307 | 0.00317 | 0.02308 |

All ten previously failing inputs from the audit pass. Five other passing inputs stayed within their limits. The extra `shadow_catcher_world` input fails on both revisions with an unsupported Sky Texture warning.

The separate `shader/holdout` input lost all three Holdout fallback warnings. Before integrating programmable world shaders, RGB RMSE improved from 0.08740 to 0.06395. Re-exporting the same input after integration produced no warnings and passed the 0.03396 limit on both backends. RGB RMSE was 0.00347 on CPU and 0.00353 on Metal. Alpha RMSE fell from 0.45402 to 0.00840 on CPU and 0.00868 on Metal. The extra Sky Texture input still measured 0.07270 on CPU after integration. No CUDA device was used.

The RGB limits do not measure coverage. On the same 32-sample CPU renders, alpha RMSE was 0.01754 for the semi-transparent surface, 0.02506 for simple transparent film, 0.05882 for the transparent mix and 0.03912 for transparent glass. Lamp-only cases ranged from 0.05492 to 0.11755. Those residuals remain visible when replacing the plate. The two renderers sample transparent paths and small light sources differently.

## Optional film dependencies

`BR_FILM_PYTHON` selects the bridge interpreter (default `python3`).

- `--view agx` requires NumPy, PyOpenColorIO and an `OCIO` config with scene_linear and an AgX view. `--look NAME` and `--display NAME` select Blender's Look and Display Device for it (default sRGB). `--gamma G` is Blender's view Gamma, a power of 1/G on display values after `--view srgb` or `agx`, and `--exposure` is its Exposure. `tests/production_film.py --external` compares them with Blender's own display output.
- `--oidn` requires Open Image Denoise 2 and its CPU plugin. Set `BR_OIDN_LIBRARY` if needed. `--denoise` uses a separate bilateral filter.

Without `OCIO` or a system library, the bridge uses the config and OIDN library of the Blender 5.3 on `PATH`, a system install under `share/blender`, or the macOS app bundle. Verify with `python3 tests/production_film.py build/br --external`, which also checks that guided OIDN lowers the error across a glossy and a transparent edge without moving it.
