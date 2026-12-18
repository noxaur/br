# Measurements

The CSV and JSON files here contain selected measurements. Raw archives, render frames and logs are kept locally. Reproduction steps that use those archives require a local copy.

## Split shading normals

Run `python3 tests/smooth_normals.py build/br build/br-metal` with Blender 5.3 and NumPy. These Apple M4 results use relative L2 on linear RGB at 512 spp, depth 4 and seed 37. Each flat control removes only the normal suffix from the same export.

| Region | CPU flat | CPU smooth | Metal flat | Metal smooth |
| --- | ---: | ---: | ---: | ---: |
| Foundry pipe | 0.048239 | 0.039341 | 0.045807 | 0.039664 |
| Mirrored torus with a sharp seam | 0.138290 | 0.012399 | 0.138246 | 0.012440 |

Foundry uses 82 pixels within 0.02 of object index 14 at 160×120 and the mean of two 1024 spp Cycles CPU renders. The torus uses the entire 128×96 frame and one 1024 spp Cycles CPU render. The CUDA change compiled for SM 120 but these comparisons cover only CPU and Metal.

## Spot lights

`python3 tests/spotlights.py --blender -v build/br build/br-cuda` with Blender 5.3 rebuilt the nine fixtures in `tests/spotlights` and matched them byte for byte. It compared 64×64 frames at 256 spp, depth 1 and seed 37 with the closed form from each exported record. Relative errors are on fully lit pixels away from steep edges. Every case left the closed-form dark pixels black.

| Case | Checks | Cycles mean / max | CPU mean / max | CUDA mean / max |
| --- | --- | ---: | ---: | ---: |
| cone | 60°, blend 0 | 0.00005 / 0.00026 | 0.00002 / 0.00003 | 0.00006 / 0.00007 |
| blend | 90°, blend 1 | 0.00011 / 0.00058 | 0.00005 / 0.00007 | 0.00002 / 0.00007 |
| wide | 150°, blend 0.3 | 0.00021 / 0.00065 | 0.00014 / 0.00025 | 0.00006 / 0.00012 |
| tilt | rotation and offset | 0.00009 / 0.00142 | 0.00003 / 0.00140 | 0.00006 / 0.00123 |
| ellipse | mirrored nonuniform scale | 0.00007 / 0.00095 | 0.00003 / 0.00097 | 0.00007 / 0.00093 |
| flip | Z scale −1 under a 180° turn | 0.00006 / 0.00023 | 0.00002 / 0.00020 | 0.00006 / 0.00011 |
| near | height 1.5, color, exposure | 0.00010 / 0.00045 | 0.00001 / 0.00006 | 0.00003 / 0.00008 |
| far | height 3 | 0.00005 / 0.00026 | 0.00000 / 0.00001 | 0.00003 / 0.00005 |
| shadow | box blocker | 0.00006 / 0.00080 | 0.00002 / 0.00067 | 0.00006 / 0.00067 |

CPU and CUDA ran on Linux with an RTX 5060. Against the Cycles frames, CPU energy ratios were 0.99993–1.00001, with relative L2 up to 0.0035 on the shadow case. In Cycles, the central 2×2 pixels were 3.9893 times brighter at height 1.5 than at height 3, against 3.9894 in the closed form. Metal has not been measured. On a Mac, run `make build/br-metal && python3 tests/spotlights.py -v build/br-metal`.

## Surface emission

`python3 tests/emission.py --blender -v build/br build/br-cuda` with Blender 5.3 rebuilt the five fixtures in `tests/emission` and matched them byte for byte. It also wrote the 8×8 block means of 1024 spp Cycles CPU frames to `tests/emission/cycles.json`. Frames are 64×64 at seed 37. br ran at depths 1 and 4, which gave identical frames, and linear and BVH traversal matched. The closed form is described in the script. Emitter pixels are pixels that see only an emitter. Their error is relative to the exported emission. Bias is the whole-frame relative error on diffuse receivers.

| Case | Checks | Emitter max error, Cycles / CPU / CUDA | Receiver bias, Cycles / CPU / CUDA |
| --- | --- | ---: | ---: |
| camera | Emission shader and metallic Principled | 4e-8 / 4e-8 / 4e-8 | — |
| pure | Emission shader under a point light | 1e-5 / 2e-9 / 1e-5 | −0.00002 / −0.00002 / +0.00015 |
| bounce | tilted Emission quad lighting a floor | 1e-5 / 7e-10 / 1e-5 | −0.00024 / −0.00126 / +0.00066 |
| reflect | emissive Principled floor that reflects the quad | 1e-5 / 7e-10 / 1e-5 | −0.00007 / −0.00031 / −0.00001 |
| mask | Map Range of the blue `mr` channel, 16 texels | 1e-5 / 5e-8 / 1e-5 | — |

Bias shows the worst channel. Against the Cycles block means, br's relative L2 was at most 0.0008 on CPU and CUDA. Every block was within 0.27 of its limit of 5 standard deviations of BSDF sampling plus 0.2%. A 2% change in the bounce panel's strength exceeds that limit (score 1.28). CPU and CUDA ran on Linux with an RTX 5060. Metal has not been measured. On a Mac, run `make build/br-metal && python3 tests/emission.py build/br-metal`.

Exporting the Liberty Prime asset wrote emission for eight materials, which matches a node dump of its graphs. Six are Emission shaders, Marrow is a Principled BSDF with constant emission, and Weathered steel uses the blue-channel form on all 24,638 of its triangles. Two materials warn and export without emission. Totality's color is the square of its texture, and its strength depends on Light Path Diffuse Depth. Motes take Blackbody color from Point Info on a point cloud, and point clouds are not exported. Emitters are found only by BSDF-sampled rays, so small bright emitters are noisy. The exporter still writes a Principled BSDF with metallic 0 as Lambertian and drops its dielectric specular layer. The `reflect` scene sets Specular IOR Level to 0 to match. Marrow's emission is exact, but its reflection is an approximation. It keeps the default level of 0.5 and a Subsurface Weight of 0.94, and br does not render subsurface scattering.

## Mesh light sampling

`python3 tests/mesh_lights.py build/br [build/br-metal build/br-cuda]` checks emissive meshes used as lights. It needs only Python 3, so `./br run --fixture mesh_lights` runs it on any backend. It renders three 64×64 fixtures in `tests/mesh_lights` at 1024 spp and seed 37. `small` has a 0.1×0.1 quad of radiance (400, 320, 200) whose winding faces away from the floor, beside a dim panel. `shadow` has an emitter over a black blocker. `corner` has an emitter beside a leaning diffuse wall. For `small` and `shadow`, a closed form gives each floor pixel from Lambert's formula, with the emitter clipped exactly against the blocker's shadow. Both cases render at depths 1 and 4, which must agree. `corner` renders at depths 1, 2 and 4 against Cycles at Max Bounces 0, 1 and 3. Light counted twice or lost on the emitter's back face fails the energy checks. On `small`, the lit floor's relative L2 error must be at most half of what BSDF sampling alone would give.

`python3 tests/mesh_lights.py --blender -v` with Blender 5.3 built the fixtures from their records and rendered 4096 spp Cycles CPU frames. Cycles agreed with the closed form within a lit-floor bias of 1.3e-5 on `small` and 3.9e-6 on `shadow`. Its 106 umbra pixels were exactly black. The relative L2 error between Cycles and the closed form was 5.8e-4 on `small` and 7.7e-5 on `shadow`. That is the floor set by evaluating each pixel at 4×4 points.

The table compares 2c400bf, which samples constant emissive triangles as lights, with d878460, which finds emitters only with BSDF rays. Rel L2 is the lit floor's relative L2 error against the closed form. Ratio divides it by the error expected from independent BSDF samples. Energy is the lit floor's total against the closed form, worst channel. Cycles is the 8×8 block relative L2 error. All values are at 1024 spp and seed 37 on Linux, on a shared 16-thread CPU and an RTX 5060.

| Case | Build | Rel L2 | Ratio | Energy | Cycles |
| --- | --- | ---: | ---: | ---: | ---: |
| small | d878460 CPU | 0.718 | 0.90 | +3.7% | 0.0135 |
| small | 2c400bf CPU / CUDA | 0.00088 / 0.00091 | 0.0011 | +0.002% / +0.006% | 0.0004 / 0.0007 |
| shadow | d878460 CPU | 0.221 | 0.54 | −0.40% | 0.0015 |
| shadow | 2c400bf CPU / CUDA | 0.00017 / 0.00015 | 0.0004 | −0.001% / +0.003% | 0.0002 / 0.0001 |
| corner, depths 1/2/4 | d878460 CPU | — | — | — | 0.0030 / 0.0037 / 0.0036 |
| corner, depths 1/2/4 | 2c400bf CPU | — | — | — | 0.00004 / 0.00006 / 0.00011 |

2c400bf passed every check on CPU and CUDA. d878460 is unbiased, but on `small` its noise fails the 0.5 limit, and noise alone also takes its lit energy past the 1% limit. Ratios are below 1 because br's sampler is stratified. Emitter pixels matched exactly, umbra pixels were exactly 0, and depths 1 and 4 gave identical frames in both builds. Both builds' `corner` energy was within 0.1% of Cycles. 2c400bf on `small` is close to the 5.8e-4 floor of the closed form, so its error and the gains below are upper and lower bounds.

`python3 tests/mesh_lights.py --compare [--spp N] BASE CANDIDATE` measured matched wall time at depth 4 over seeds 1000–1007. It ran with the CPU and CUDA builds of each commit, both built outside the repository from `git archive`. The candidate spp is the count that takes the baseline's wall time at N spp. Times are median whole-process wall times. MSE × time is relative to the baseline, and lower is better.

| Backend, budget | Case | d878460 spp, ms, rel L2 | 2c400bf spp, ms, rel L2 | MSE × time |
| --- | --- | ---: | ---: | ---: |
| CPU, 1024 spp | small | 1024, 122, 0.681 | 634, 124, 0.0021 | 1.0e-5 |
| CPU, 1024 spp | shadow | 1024, 123, 0.218 | 614, 127, 0.00027 | 1.6e-6 |
| CPU, 64 spp | small | 64, 12.9, 2.95 | 50, 16.1, 0.021 | 6.3e-5 |
| CPU, 64 spp | shadow | 64, 11.4, 1.42 | 49, 14.6, 0.0022 | 3.0e-6 |
| CUDA, equal 1024 spp | small | 1024, 155, 0.683 | 1024, 162, 0.00089 | 1.8e-6 |
| CUDA, equal 1024 spp | shadow | 1024, 164, 0.221 | 1024, 164, 0.00017 | 5.7e-7 |

On CPU, each sample costs about 1.65 times as much: at 1024 spp a frame took 201–211 ms against 122 ms. At matched time, error is still 140 to 800 times lower. CUDA wall time is mostly 150–220 ms of process startup, which varied more than rendering took. So matched spp is not meaningful there, and the CUDA rows compare equal spp at near-equal wall time. With the same binary on both sides, CPU MSE × time varied by up to ±15% at 256 spp, so only large differences are meaningful.

Review found that 2c400bf's CUDA and Metal shadow rays stopped 10⁻⁴ of the distance short of the sampled point. A black cover 5×10⁻⁵ under an emitter at height 2 therefore let CUDA light through, with a mean of 1.214 where the CPU was black. 8736f2c takes the closest hit up to just past the point instead, which must be the sampled triangle or lie at or beyond the point. It also rounds the selection probabilities to each sampler's grid, so they are exact. `tests/mesh_light_endpoint.py` now runs from the mesh light fixture. It requires a floor that is exactly black under a cover 2×10⁻⁵ of the ray length in front of the emitter. It also requires an unblocked emitter of two triangles to match the closed form within 1%. 2c400bf CUDA fails it with a maximum of 0.103, and 8736f2c passes on CPU and CUDA. On a 0.5×0.5 emitter split into 2048 triangles, flat and tilted by 69°, CPU and CUDA stayed within 10⁻⁴ of the closed form, so shared edges do not shadow the emitter. All `mesh_lights` checks still pass on CPU and CUDA.

A final CPU `--compare --spp 64` of 8736f2c against d878460 ran over seeds 1000–1007 at a load average of 3–5. `small` used 44 spp in 12.3 ms against 11.4 ms, with a relative L2 error of 0.021 against 2.95, and MSE × time of 5.3e-5. `shadow` used 44 spp in 11.2 ms against 9.8 ms, with 0.0022 against 1.42, and MSE × time of 2.6e-6. With the new endpoint rule, CUDA `small` at 256×256 and 1024 spp took 198–204 ms, against 198–207 ms for 2c400bf.

Limitations: only diffuse receivers and constant-emission quads of two triangles are covered. Emitters with `blue` Map Range emission are not sampled as lights in 2c400bf and were not measured. Glossy receivers belong to the separate glossy area benchmark, and scenes with many emitting triangles were not tested. Metal was not run. On a Mac, run `make build/br-metal && python3 tests/mesh_lights.py build/br-metal`. Times come from 64×64 frames on a loaded machine (load average 6–12). The noise limit compares with BSDF sampling at equal spp, so it does not depend on the machine.

## Masked mesh light sampling

Triangles with `blue` Map Range emission now share the light table with constant emitters. Each is weighted by its area, its emission color sum and a quadrature mean of its filtered strength, after a texel bound drops dark triangles. These measurements used a CPU build of adc9cd3 against 585f7c1 built with the same flags. A build of 9a31fc1 gave byte-identical frames on every fixture and Liberty frame below, because no scan or lookup budget is reached. `python3 tests/masked_mesh_lights.py build/br` passes at 9a31fc1, with noise 0.066, 0.027 and 0.0011 of BSDF-only sampling on `occluded`, `mixed` and `sparse`.

On Liberty Prime, Weathered steel puts the blue form on 24,638 triangles. Only 42 emit, all on the visor strip, and they cover 0.010% of the material's area. Applying the table build to the exported mesh and texture gives 50 triangles with a positive bound and 42 slots with a positive weight. No emitting triangle is dropped. The weights agree with a 65,536-point integral per triangle within 0.8%, and their sum agrees within 0.01%. The bounds scan 8.0 million texels of the 33.5 million budget, and the quadrature takes 90,213 lookups. The mask holds 1.4e-4 of the table's weight, so about one light sample in 7,100 picks it. On the 2^-24 device grid, 34 of the 42 slots keep a nonzero step, and the other 8 are left to BSDF rays. Within the mask, the second moment is 1.20 times that of ideal importance sampling. Weighting each triangle by its bound instead would give 1.55. A bound that ignores the texture would send 67% of light samples to the 0.010% of area that emits.

Matched wall time against 585f7c1 used an independent local harness with analytic or quadrature references. It ran 8 seeds at depth 1 with 4 threads, the baseline at 256 spp, at a load average of 4–6. `sparse` copies the asset's structure: 4 of 16,384 texels active, small fully lit triangles and threshold-edge texels. In `mixed`, a red constant lamp sits beside the mask.

| Case | 585f7c1 rel L2 | adc9cd3 spp, rel L2 | MSE × wall time | Energy bias, 585f7c1 / adc9cd3 |
| --- | ---: | ---: | ---: | ---: |
| sparse | 12.2 | 146, 0.0227 | 3.5e-6 | +10% / +0.02% |
| mixed | 0.106 | 255, 0.0236 | 0.050 | +0.48% / +0.06%, blue |
| occluded | 0.963 | 153, 0.154 | 0.027 | +0.96% / −0.02% |

The baseline's bias is noise: BSDF rays rarely find the sparse emitter. A setup cost of 1.4 ms per process shows on `sparse`.

End-to-end CPU wall time on Liberty covers parse, BVH, table and render in one process. It used 16 threads with runs alternating between builds, 4 runs each, at a load average of 5–20. Two visor frames streamed the export with a different camera line, and one used the exported camera. Parsing the 1 GB export takes 2.7–3.2 s and dominates. Every difference is within the run-to-run spread.

| Frame | 585f7c1 median, range | adc9cd3 median, range |
| --- | ---: | ---: |
| visor, 96×96, 64 spp, depth 1 | 4.41 s, 3.85–6.00 | 4.31 s, 3.95–5.00 |
| visor, 96×96, 16 spp, depth 4 | 4.48 s, 4.38–5.68 | 4.97 s, 4.32–5.93 |
| exported camera, 128×96, 16 spp, depth 4 | 5.65 s, 5.49–6.64 | 5.60 s, 4.76–8.15 |

The shared table changes which constant emitter each sample picks, so mask-on minus mask-off frames are not paired in the new build. In 585f7c1 they are paired, because the mask is never light sampled. To isolate the mask, a second scene removes every other emitter, light and the world color, and keeps all geometry and materials. On it, the mask's light on non-visor pixels of the visor frame was 0.361 ± 0.011 over 4 seeds at 64 spp, against 0.365 ± 0.065 for 585f7c1. Summed per-pixel variance fell to 0.022 times. In the full scene, that light is 2.3e-5 of those pixels' radiance. More than 1% comes from the mask on only 22 pixels of the collar facing the visor. So the frame's summed per-pixel variance is unchanged: 112.5 against 112.7. The visor itself is seen directly and does not change.

Limitations: CPU only. No CUDA build exists here because nvcc is not installed, and Metal was not measured. Liberty frames are 96×96 crops with few seeds. The mask's indirect light is too faint in that scene to show a visible gain. A separate light sample for masked emitters reduced that light's variance 38 times at 14% more frame time in a prototype, but it is not implemented. Commands: `python3 tests/masked_mesh_lights.py build/br`, and for Liberty `br SCENE OUT 96 96 64 1 SEED 16` on an export whose `camera` line frames the visor.

## Homogeneous box media (CPU)

Scenes without `medium` records render byte for byte as before. That held for 38 frames of this branch against origin/main 1f0b5b7: all 19 `.br` files under `scenes/` and `tests/` at depths 1 and 3, 48×36, 8 spp. Speed also holds. Both builds were made in one scratch target directory and run alternately on `scenes/room.br` and `tests/emission/reflect.br`, 320×240, 32 spp, depth 3, 8 threads, 16 paired runs each, at a load average of 4–7. The median paired ratios were 1.009 and 0.993, and both interquartile ranges include 1. The radiance loop is instantiated separately for scenes with and without media, so the media-free loop has no media checks.

The haze case checked against Cycles is the Liberty Prime nave: a box from (−13, 0.49, −6.28) to (13, 15.29, 22.72) with scattering (0.004704, 0.008172, 0.01056), Draine g 0.31 and alpha 0.61, lit by a 100 W point light at (0, 8, 6). It was viewed along +Y from y = −10019 with a 0.011437° field, so the footprint at the nave is close to Cycles' 2 m orthographic one. At 16×16 and 4,096 spp, depth 1, the CPU mean differs from the numerically integrated single scattering by 1.1×10⁻⁴ and from Cycles 5.3 at Volume Bounces 0 by 8.8×10⁻⁵ in every channel (`~/.cache/br-haze-reference`, case `nave`).

`python3 tests/media.py build/br` checks the model on tiny generated scenes against pure-Python closed forms, so it needs no Blender and runs as `./br run --fixture media` on any backend. It covers a camera outside and inside boxes, overlapping and nested boxes, a box cut off by the emitter it covers, and slab shadows from point, spot, rectangle, ellipse and mesh lights. It also covers Draine and HG single scattering, with a black card shadowing part of the box, plus `novolume` lights, the depth rule on the bounce segment, no-volume byte controls, and a 3e38 light whose unattenuated terms overflow float32: sealed, open, and attenuated to finite values checked against closed forms. At f6944be on the CPU, all 2,264 checks pass in 25 s. Transmittance pixels agree within 2e-4. Shadow blocks and scattering quadrants agree within 5 standard errors plus 0.05–0.2% over 4 seeds. Four deliberately wrong closed forms each fail it: shadows attenuated by absorption only, HG in place of Draine, `novolume` ignored, and no in-scattering on the bounce segment.

The closed forms were checked against Cycles 5.3 at Volume Bounces 0. Transmittance, shadows and overlap agree to float precision, and the nave point light to 3e-6. For the fixture's spot and point scattering scenes, quadrant means agree within 4e-4.

Finite area lights were checked the same way. The setup was one box from (−2, −2, −2) to (2, 2, 2) with σs = (0.04704, 0.08172, 0.1056), σa = (0.01, 0, 0.02) and Draine g 0.31, α 0.61. It was seen by a 2 m orthographic camera along +Y against a black world, at 16×16, 4,096 spp, Volume Bounces 0 and seeds 0 and 1. Two lights faced −Z above the box, outside it: a 1.2 × 0.8 rectangle of 80 W and a 1.0 m disk of 60 W, both with spread 180° and normalized power. First, a diffuse receiver in vacuum gave their radiance as P / (π A) within 3e-5 and 7e-5. br's area `power` is therefore the Blender power P. The reference integrates σs p(μ) L_e cos θ_l / r² · T_camera · T_light over the footprint, the ray and the emitter, with 6×6, 64 and 12×12 Gauss points, where T = exp(−σt · length in the box). Cycles' frame means agree with it within 1.0e-4 for the rectangle and 2.5e-4 for the disk; the two seeds differ by 1.3e-4 and 0.8e-4. With the rectangle's Ray Visibility › Volume Scatter off, every pixel is exactly 0. Adding a five times brighter disk with that visibility off changes the rectangle's result by −4.4e-4, while the two seeds of that render differ by 4e-4. This matches `novolume`: no in-scattering, with surface light and shadow transmittance unchanged.

Cycles disagrees in one case: two overlapping boxes whose phases and colours both differ. There it is off by −10% to +15% per channel. br matches the per-channel mixture Σᵢ σs,ᵢ(c) pᵢ within the fixture's noise. The Cycles 5.3 kernel gives each phase closure a scalar weight wᵢ = |mean(σs,ᵢ)| and evaluates Σᵢ wᵢ pᵢ / Σᵢ wᵢ. It then multiplies by the summed RGB σs, giving σs,tot(c) · Σᵢ wᵢ pᵢ / Σᵢ wᵢ. That equals the physical mixture only when the overlapping media have proportional colours or equal phases. Integrated independently, that expression reproduces the Cycles render within 0.04–0.4% in every quadrant and channel, while the physical mixture differs from Cycles by up to 14.5%. With equal phases, or with grey media, Cycles agrees within 0.5%. br and `tests/media.py` keep the physical mixture. Liberty Prime has no such overlap among the supported media.

CUDA (RTX 5060) and Metal (Apple M4) pass the same fixture, default and `--grouped-lights`. With the flag it repeats the many-light shadow, many-light scattering and overflow cases, so it covers both the picked-light path and the path that gives a term of 2^115 or more its own shadow ray. Before the GPU fix, that path turned Metal grouped pixels NaN: a sealed 3e38 light gave 22 NaN pixels, and so did the same light without media on origin/main 4d309b1. Both GPUs also returned +inf where only the unattenuated term overflows: 40 to 134 non-finite pixels in the overflow cases. Removing that path's contribution makes the fixture fail on CUDA. Frames without media match origin/main byte for byte: CUDA in 76 of 76 (every committed scene at depths 1 and 3, default and grouped) and Metal in 40 of 40 (depth 3). Paired CUDA timings against origin/main were within 1% (room 0.999 and 0.982, nine-light shadow scene 0.997 and 1.008).

Haze costs one distance sample and one shadow ray per volume-scattering light on each segment that may still sample lights. On a tiny export with one medium box, a floor, two point lights, a spot and an area light (two of them `novolume`), 96×72 at 64 spp and depth 2 took 39 ms against 11 ms without the medium. The exporter wrote that scene's `medium` and `novolume` records from a synthetic `.blend`, and they loaded and rendered unchanged. Liberty Prime's exported Cold nave record is a loader test. No full Liberty frame with haze has been rendered yet, and CUDA and Metal are not covered here.

## Current release

The sampler uses the requested sample count. Seeded images changed on all three backends. The current `tests/verify.py` run at 96×72, 128 spp, depth 4 and seed 37 measured the following relative L2 errors against the 512 spp Cycles CPU references. The limit is 0.085 on each scene.

| Backend | Room | Offset |
| --- | ---: | ---: |
| Apple M4 CPU | 0.01984 | 0.01505 |
| Apple M4 Metal | 0.02000 | 0.01530 |
| RTX 5060 CUDA | 0.01985 | 0.01553 |

The RTX verification logs (`rtx/v3-verified.tar.gz`) cover the earlier per-pixel writer. The current CUDA build with the batched writer and automatic traversal passed the input and image checks above.

The [Metal silhouette measurements](quality/metal-silhouette.json) compare seed 37 at 640×480 and 128 spp with the mean of two Cycles references. Signed luminance differences on the selected bands were +0.020% on room and −0.079% on offset. One seed cannot establish systematic bias. A separate RTX diagnostic found that changing the secondary-ray distance cutoff shifted band luminance by about 0.03–0.04%, concentrated at contact creases. Production cutoffs are unchanged.

### RTX 5060 CUDA traversal

[Paired wall times](rtx/cuda-dense.csv) compare `5bec49c` with the split-module BVH on Linux, driver 620.85.02 and NVCC 13.5.79. Both used `make build/br-cuda` with default flags. Launch order alternated by seed. Each pair used matching inputs at depth 4. Times include the full renderer process through PFM output. Every timed pair matched byte for byte. The separate `tests/cuda_dense.py` run also matched the baseline across 19 cases including split normals in automatic, forced linear and forced BVH modes.

Dense scenes used 1920×1080, 1 spp, seeds 5101 and 5102 and primed CUDA caches. Times are medians in milliseconds. Speedup is the median of the two paired ratios. These two seeds give a spot check on one GPU.

| Scene | Triangles | Linear ms | Auto ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Atrium | 992 | 458 | 241 | 1.90× |
| Gallery | 1,334 | 303 | 214 | 1.42× |
| Plaza | 43,720 | 6,569 | 351 | 18.70× |
| Heldout | 71,768 | 27,210 | 406 | 67.09× |
| Heldout2 | 114,008 | 49,631 | 539 | 92.15× |

Both 48-triangle scenes kept the linear kernel. Each row uses 24 pairs (seeds 5101–5124). Each executable had a private CUDA cache, primed for warm runs and freshly emptied for each cold run. Ratios are geometric means of auto / baseline wall time with 95% bootstrap intervals from 10,000 paired resamples. All runs are included, without filtering for desktop activity.

| Scene | Cache | Linear ms | Auto ms | Wall ratio [95% interval] |
| --- | --- | ---: | ---: | ---: |
| Room 640×480, 128 spp | Cold | 344.2 | 349.7 | 1.020 [1.013, 1.029] |
| Room 640×480, 128 spp | Warm | 273.8 | 278.8 | 1.017 [1.011, 1.025] |
| Offset 96×72, 512 spp | Cold | 272.7 | 272.9 | 0.998 [0.989, 1.007] |
| Offset 96×72, 512 spp | Warm | 199.4 | 199.0 | 0.997 [0.983, 1.012] |

Building the second CUDA module increased median compile time from 3.14 to 5.72 seconds over three forced rebuilds per revision (`make -B build/br-cuda`).

### M4 dense scenes at 1080p

The paired measurements and checksums (`m4-v3-1080p.tar.gz`) compare the original V3 build against two changes. The Metal BVH kernel assigns nearby rays to the same SIMD group in 8×4 tiles when both dimensions fit. Other sizes keep raster order. The shared GPU output writer packs 4,096 RGB pixels at a time. Pixel indices, sample counts and traversal rules are unchanged.

Each scene used eight alternating-order pairs at 1920×1080, 4 spp, depth 4, seeds 411–418. Wall time includes process startup, parsing, BVH build and upload, rendering and PFM output. The table gives separate medians for each build. The paired column is the median of per-seed time ratios.

| Scene | Triangles | Wall ms before → after | GPU ms before → after | Paired wall ratio |
| --- | ---: | ---: | ---: | ---: |
| Plaza | 43,720 | 588 → 519 | 431 → 390 | 0.878 |
| Held out | 71,768 | 740 → 695 | 539 → 517 | 0.933 |
| Foundry | 2,856 | 532 → 486 | 426 → 409 | 0.915 |
| Unseen geometry | 25,396 | 515 → 450 | 344 → 329 | 0.895 |

The geometric mean of the four ratios was **0.905** (95% bootstrap interval 0.898–0.914, resampling pairs within each scene). This measures these workloads on one M4. Only the last scene was withheld throughout tuning. All 32 paired PFMs, eight depth-one frames and eight separate per-light visibility captures matched byte for byte. The integrated executable repeated one full-size frame per scene. The 120-run Metal suite also exercises partial tiles and output block boundaries.

Reported Metal allocations were unchanged, peaking at 43.16 MB. Peak process RSS stayed below 107 MB. BVH build medians ranged from 0.6 to 18.4 ms, with uploads below 0.34 ms. Three fresh-source builds per arm had median compile times of 762 → 761 ms. Median first Plaza launch took 793 → 709 ms. A compile, one first launch and seven median warm jobs cost an estimated 5.62 → 5.08 s. At 96×72 and 128 spp, 20 pairs per scene gave wall ratios of 1.002 on room and 0.991 on offset. At 640×480 and 64 spp, four pairs gave 0.994 and 1.019.

The RTX 5060 build with the shared writer passed input and image tests. Six output comparisons matched the prior writer, including 64×64, 65×65 and 1920×1080. These comparisons did not measure the writer’s speed.

### GPU sampling

The table compares the previous sampler with scrambled Sobol at the same sample count, keeping each backend's traversal fixed. Each row reports the mean of per-seed linear RGB relative L2 and the median time for a complete CLI process, including launch, parsing, scene preparation and output. Compilation is separate. The two 160×120 scenes used eight paired seeds (1101–1108), 64 spp and depth 4. Each reference averages two independent 2048 spp Cycles frames. The 2,174-triangle blind scene was revealed after both GPU sources were frozen. It is labeled `sampler` in the Metal records (`m4-sampling.tar.gz`).

| Scene | Metal L2 | Metal ms | CUDA L2 | CUDA ms |
| --- | ---: | ---: | ---: | ---: |
| Foundry, 2,856 triangles | 0.08106 → 0.05539 | 135 → 134 | 0.08685 → 0.05572 | 2659 → 2610 |
| Blind | 0.04674 → 0.03283 | 81 → 81 | 0.04651 → 0.03277 | 922 → 912 |
| Room, 640×480 | 0.03271 → 0.01725 | 580 → 596 | 0.03269 → 0.01729 | 340 → 330 |
| Offset, 640×480 | 0.02753 → 0.01294 | 576 → 593 | 0.02749 → 0.01292 | 336 → 331 |

The 640×480 cases used 128 spp, two Metal pairs and four CUDA pairs. The hosts and traversal methods differ. In this sampler comparison Metal used a software BVH for the dense scenes and CUDA scanned triangles. Other work ran on the CUDA host. Small timing differences are inconclusive. Median host compile time went from 0.92 to 0.77 s on Metal and 3.46 to 4.26 s on CUDA. The first Metal Foundry launch after compilation took 441 → 464 ms. Peak reported Metal allocation was 5.39 MB across these jobs.

**Keep the requested spp.** With 32 samples against the previous 64, interior error rose 22.7% on Foundry and 12.1% on the blind scene for Metal, and 16.1% and 13.2% for CUDA. Interiors exclude the top 15% of reference luminance gradients. Manual 48-sample trials passed the regional and global criteria on those two scenes only. A CUDA Foundry mean-image discrepancy concentrated in four bright pixels. A targeted 256-seed host replay was consistent with sampling variation, but cannot establish zero bias.

### CPU and geometry

On a Ryzen 7 3700X pinned to CPUs 0–7, the combined parser, BVH and sampling changes reduced median process time at 64 spp from 1690 to 443 ms on the dense fixture and 1215 to 367 ms on held-out geometry. Four paired seeds (701–704) ran at depth 4. Compared with the parser and BVH alone (`cpu-exact.tar.gz`), the new sampler (`cpu-v3.tar.gz`) added roughly 1–8% at fixed spp across four fixtures. Compilation increased from 1.81 to about 3.05 s. Peak RSS on held-out geometry rose from 46 to 63 MiB even in the 32-sample trial.

The Metal traversal trials (`m4-dense.tar.gz`) and native ray tracing experiments (`m4-native.tar.gz`) predate the sampler update. Native box traversal preserved frame bytes but was slower at 1080p. Hardware triangle intersections changed visibility. The software BVH remains the default from 128 triangles.

Exporter probes (`quality/exporter-probes.log`) checked visibility, render modifiers, subdivision, curves and baseline equivalence in Blender 5.3. Render evaluation restored 1,126 triangles and one light in Foundry. Holding the earlier Metal sampler fixed, four paired seeds (`quality/exporter-paired.log`) at 160×120, 256 spp and depth 4 reduced mean frame error from 0.31835 to 0.05647. Signed mean RGB error fell from −10.56% to +0.064%. Separate Linux trials measured export time rising from 0.715 to 0.934 s and CPU render time from 9.60 to 13.09 s. The exporter now includes more geometry and lighting. Mixed boundary pixels still differ from Cycles. Smooth shading and specular transport remain outside this comparison.

## Earlier measurements

The following records describe the builds tested at the time. Their frame hashes, traversal methods, sample streams and tuning choices can differ from the current release. Keep both executables from the same sampling generation when replaying byte comparisons.

The Apple M4 trials cover the CPU executable (`build/br`) and the Metal backend (`build/br-metal`). Each M4 wall timing covers a full process launch. M4 error is relative L2 over all linear RGB channels, measured against the independent 512 spp Cycles CPU references built by `make references`.

| Backend | Chosen configuration | Workload | Result |
| --- | --- | --- | --- |
| CPU | `skip` stops at the last bounce when the world is black | 96×72, 256 spp, depth 1, 4 threads | Median wall time 38% lower on room and 46% lower on offset. Pixels identical. |
| Metal | 32 sample slices, group 64, black-world skip | 96×72, 512 spp, depth 4 | Median wall time fell 25% on room and 23% on offset. |
| CUDA | Production CLI, 16×16 blocks | 96×72, 128 spp, depth 4 | [RTX 5060](#production-cuda) passed both scenes. |

## M4 sample splitting

At 96×72 the old kernel dispatched 6,912 threads, each walking 512 samples in series. Splitting each pixel into 32 independent jobs exposes more parallelism. A second dispatch sums the partials in a fixed order. The final build also skips the last visibility query for split jobs when the world is black.

| Scene | Median wall ms, old → final | Median GPU ms, old → final | Median relative L2, old → final |
| --- | --- | --- | --- |
| room | 125.36 → 93.76 | 81.73 → 52.08 | 0.019147 → 0.019115 |
| offset, held out | 121.63 → 94.18 | 80.04 → 52.29 | 0.015820 → 0.015902 |

Each scene used eight paired seeds at 512 spp and depth four, alternating launch order after separate warmups. The final build won all 16 wall comparisons. The acceptance test required at least 10% lower median wall and GPU times per scene, at most 5% relative growth in median Cycles error, deterministic output and passing image checks. A separate rerun of [bench_slices.py](../tests/bench_slices.py) passed with wall reductions of 23% and 22%. Use the original executable as its argument to reproduce the comparison.

Metal allocation rose from 589,824 to 4,128,768 bytes. Median peak RSS rose by 32 KiB on each scene. Single host builds took 883 and 651 ms respectively, too few observations to infer a compile speedup. Runtime shader compilation is in wall time. Frames of at least 131,072 pixels use one slice. At 640×480, 16 spp, depth four and seed 37, both scenes matched the original output byte for byte. No speedup is claimed at that size.

The raw archive (`m4-slices.tar.gz`) includes the original source, patches, references, 108 raw trial and warmup images with hashes, and CSVs for three comparisons. Extract into an empty directory and run `shasum -a 256 -c SHA256SUMS`.

* **rejected** used XOR to combine identically multiplied pixel and slice indices. Swapped pairs could share a random stream. It also rounded some slice counts above the sample count. We discarded it despite a wall improvement.
* **split** seeds from a unique thread index and bounds the slice count by spp. It reduced wall time about 20% on both scenes. Two subsequent threadgroup sweeps selected 64 threads and black-world skipping. All other group sizes missed the 2% decision rule.
* **final** adds that skip for split jobs. All retained images matched the corrected split run byte for byte. The archived paired logger also checks equality with the original renderer and exits 1 for changed noise on all 16 pairs. The statistical quality test above governs the split path. Use `BR_SLICES=1` for original seeded output. [Focused tests](../tests/slices.py) cover uneven splits, overrides and group independence.

## Production CUDA

The production archive (`rtx/production.tar.gz`) contains the nvcc 13.5.79 build and test logs, trial CSV, linear images, reference frames, reproduction commands and checksums. SHA-256 is `2db617880cc08680136ad71ef877d09620aadeafdd2591b75e3bf5f0f80e54ab`. The RTX 5060 ran the repository CLI with its default flags. Input tests and image checks passed. At 96×72, 128 spp, depth four and seed 37, recomputing relative L2 from the archived PFMs gave 0.03406 on room and 0.02880 on offset against both Omarchy and Mac Cycles references.

The complete 96×72 sweep (`rtx/production-frames.tar.gz`) contains 48 CPU and CUDA frames across both scenes, four depths and three seeds, plus both Cycles references. Its SHA-256 is `89b2d158a9794d202f1fbaee2fec14e5ab48a0628f9a41f87e7d66ff808a4335`. All 55 manifest entries verified. Recomputing every relative L2 matched the recorded precision. The original manifest also lists six separate 640×480 JIT comparison images, which are excluded from this archive.

Median warm-cache wall time at 512 spp was 207.3 ms on room and 197.2 ms on offset. Disabling the JIT cache raised these to 290.1 and 254.2 ms. Native code took 214.6 and 187.9 ms, so there was no consistent warm-cache win. The optional `make -B build/br-cuda NVCCFLAGS="-O3 -std=c++17 -arch=sm_120"` avoids first-use JIT on this card. Defaults remain portable. The driver harness below is a separate historical experiment.

## Original M4 raw trials

The three files contain 178 process launches, one per row. The files were copied unchanged from the Mac.

| File | Contents | Rows | SHA-256 |
| --- | --- | --- | --- |
| [m4-cpu.csv](m4-cpu.csv) | CPU, `base` vs `skip`, room and offset | 32 | `b7d3e124…5170d2` |
| [m4-512.csv](m4-512.csv) | Metal at 512 spp with the threadgroup and black-skip sweep on room, then the offset check | 1 + 80 | `b633a1d3…ac05e` |
| [m4-first.csv](m4-first.csv) | First exploratory Metal sweep at 128 spp, room only | 1 + 64 | `b9f1e76e…e024f3` |

The CSVs record the following measurements.

* `compile_ms` is the host build time for that executable. It is recorded once per build and repeated on every row.
* `wall_ms` covers process launch, scene parsing, runtime shader compilation on Metal, rendering and PFM output.
* `gpu_ms` is `GPUEndTime − GPUStartTime` for the single Metal command buffer.
* `render_ms` is the CPU render loop.
* `metal_bytes` is `MTLDevice.currentAllocatedSize`.
* `peak_rss_bytes` comes from `/usr/bin/time -l`.

The first Metal row in each Metal file is a warm-up trial with seed 0. It is not part of any comparison.

## M4 method

Each comparison runs 8 seeds. For each seed, both variants render the same frame back to back, and the order alternates between seeds to spread out thermal and cache drift. The scripts assert that the two frames in a pair are equal as arrays of float values after logging both trials. Every pair passed, so per-seed error is the same for both variants of that seed.

**Metal decision rule**

Adopt the challenger only if its median `wall_ms` *and* its median `gpu_ms` are both more than 2% below the incumbent's (`y < 0.98·x`). Tuning runs one variable at a time.

1. Black-world skip (`BR_BLACK` 0 → 1).
2. Threadgroup size 32, 128 and 256, each against the current winner.
3. The winner is checked on the offset scene.

On CPU, `base` is compiled with `-DBR_TRACE_BLACK`, which traces the final escape ray even though a black world contributes nothing. `skip` is the default build. It returns before that ray but still draws the same two random numbers, so later samples stay paired.

## CPU at 256 spp, depth 1, 4 threads

| Scene | Seeds | Variant | Median wall ms | Median render ms | Render ms range | Mean rel. L2 |
| --- | --- | --- | --- | --- | --- | --- |
| room | 11–18 | base | 1301.7 | 1216.0 | 814–2057 | 0.209725 |
| room | 11–18 | **skip** | **802.8** | **713.2** | 298–1316 | 0.209725 |
| offset | 31–38 | base | 1303.1 | 1286.9 | 1201–1768 | 0.201713 |
| offset | 31–38 | **skip** | **701.5** | **688.9** | 570–995 | 0.201713 |

* On **room**, `skip` divided by `base` is 0.617 for wall time and 0.587 for render time. The per-seed median ratio for render time is 0.560, and `skip` was faster on 8 of 8 seeds.
* On **offset**, the corresponding ratios were 0.538 and 0.535. The median per-seed render ratio was 0.506. All eight seeds were faster with `skip`.

`skip` wins, and its pixels are identical to `base`. At depth 1 with a black world, the escape ray after the only bounce never adds light, which is why the saving is about half.

The error of about 0.21 is expected. A depth 1 frame contains only direct light, while the Cycles reference has three diffuse bounces. This error does not test accuracy.

The scripts compiled `base` first (17.90 s) and `skip` second (2.85 s). A single build per variant cannot separate the effects of build order and caching.

We rejected the generic `base` build (`BR_TRACE_BLACK`).

## Original Metal sweep at 512 spp, depth 4

Host compile time was 2 365 ms. The warm-up trial (room, `64-0`, seed 0) took 234.1 ms wall and 103.9 ms GPU, with rel. L2 0.019008.

| Step | Scene | Incumbent → challenger | Median wall ms (inc / chal) | Wall ratio | Median GPU ms (inc / chal) | GPU ratio | Challenger faster on GPU | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | room | 64-0 → 64-1 | 221.3 / 217.3 | 0.982 | 87.2 / 78.6 | 0.902 | 8/8 | wall time missed the 2% bar |
| 2 | room | 64-0 → 32-0 | 203.9 / 239.0 | 1.172 | 86.7 / 88.0 | 1.015 | 3/8 | rejected |
| 3 | room | 64-0 → 128-0 | 232.6 / 227.9 | 0.980 | 88.7 / 88.3 | 0.996 | 3/8 | rejected |
| 4 | room | 64-0 → 256-0 | 245.0 / 272.1 | 1.111 | 86.9 / 94.1 | 1.083 | 1/8 | rejected |
| check | offset | 64-0 vs 64-1 | 216.9 / 193.9 | 0.894 | 83.9 / 73.9 | 0.880 | 7/8 | room sweep had already fixed the choice |

The sweep retained **`64-0`** (threadgroup 64, `BR_BLACK=0`), the default at the time.

Mean rel. L2 was 0.019100 on room and 0.015827 on offset, the same for every variant, because the pixels are identical.

Black-world skip reduced median GPU time by about 10% on room, but median wall time fell only 1.79%. On offset it cleared both thresholds. When room retains the baseline, the offset comparison is informational and does not change the selected configuration. All trials, including outliers, contribute to the medians.

## First exploratory Metal run, 128 spp, depth 4

This was an earlier version of `tests/bench.py` at 128 spp. It covers room only, with seeds 11–18. Host compile time was 2 816 ms. The warm-up trial took 256.7 ms wall and 28.3 ms GPU, with rel. L2 0.034199. There are no offset rows.

| Incumbent → challenger | Wall ratio | GPU ratio | Challenger faster on GPU | Result |
| --- | --- | --- | --- | --- |
| 64-0 → 64-1 | 1.022 | 0.930 | 5/8 | rejected |
| 64-0 → 32-0 | 1.015 | 0.711 | 5/8 | rejected |
| 64-0 → 128-0 | 1.124 | 1.075 | 3/8 | rejected |
| 64-0 → 256-0 | 1.393 | 1.205 | 0/8 | rejected |

The lower median GPU time for `32-0` at 128 spp did not repeat at 512 spp. The exploratory sweep did not determine the default. Mean relative L2 was 0.034331.

## Accuracy against Cycles

`tests/verify.py` compares frames at 96×72, 128 spp, depth 4, seed 37, against the independent 512 spp Cycles CPU references. The threshold is 8.5% per scene.

| Backend | room | offset |
| --- | --- | --- |
| CPU (`build/br`) | 0.03459 | 0.02988 |
| Metal, original | 0.03417 | 0.02891 |
| Metal, split | 0.03394 | 0.02888 |

All are well under the threshold. The two backends use different precision and random generators, so their numbers differ slightly. These figures come from the Mac runs and are not stored in the CSV files.

## Reproduce the original M4 trials

Use the source.tgz snapshot inside the sample splitting archive for the original Metal measurements. These steps were run on an Apple M4 Mac with Xcode command line tools, Python 3, and Blender 5.3 with Cycles on `PATH`. Run them from the project root.

```sh
make check                     # builds build/br, the Cycles references and exports, then verifies CPU
make build/br-metal
python3 tests/verify.py build/br-metal
python3 tests/inputs.py build/br-metal
python3 tests/bench_cpu.py     # writes build/cpu.csv    (archived as results/m4-cpu.csv)
python3 tests/bench.py         # writes build/trials.csv (archived as results/m4-512.csv)
```

* Both bench scripts need macOS `/usr/bin/time -l`.
* `bench.py` rebuilds the Metal binary (`make -B`) to time compilation.
* Metal variants can be selected by hand with `BR_GROUP=<1..maxThreadsPerThreadgroup>` and `BR_BLACK=<0|1>`.
* To repeat the room portion of the exploratory run, change `'512'` to `'128'` in the `br-metal` arguments in `tests/bench.py`.
* Check copied results against the SHA-256 values above.

## RTX harness

The GeForce RTX 5060 run used Clang to compile device code to PTX for `sm_120`. A CUDA Driver API harness used substitute headers with a different `Job` field order and seed width from [the production header](../src/device.h). The corrected kernel body matches the local source apart from a comment.

The [2,688 timing records](rtx/timing_runs.json) cover two scenes, two kernel variants, 16 block shapes in randomized order, seeds 11–16 and seven repetitions at 16 spp and depth 1. Times below are medians of 42 runs at 16×16. CUDA events measure the kernel launches. Job time includes allocation, transfers, rendering, host normalization and buffer release. It excludes image file output. The run log (`rtx/run_all.log`) reports mean per-seed RGB RMSE and signed bias (GPU minus reference) against the average of two CPU `br` renders.

| Measurement | Training (512×384) | Held out (641×359) |
| --- | ---: | ---: |
| Original kernel (ms) | 60.65 | 334.92 |
| Corrected kernel (ms) | 46.04 | 200.98 |
| Corrected full harness job (ms) | 47.19 | 202.23 |
| Original RMSE | 0.21506 | 0.02234 |
| Corrected RMSE | 0.01559 | 0.02133 |
| Corrected bias | +0.000002 | +0.000017 |

**The depth fix changes the image and does less work.** [The kernel](../src/gpu/cuda/cuda.cu) still adds world light on a miss. On a hit at the depth limit it now stops before shading, avoiding an extra round of direct lighting and shadow rays. The timing difference cannot establish an equal-quality speedup.

The operator reported about 82 ms for PTX compilation, separate from driver JIT time in the log. Reported device memory was 6 MiB and register use fell from 72 to 64 per thread. All 16 block shapes produced bit-identical images for each variant and seed. No alternative beat 16×16 on both workloads, so [the launch configuration](../src/gpu/cuda/cuda.cu#L98) stays at 16×16.

The depth 0 and 2 checks (`rtx/depths.log`) used one CPU reference each. On the held-out scene at depth 2, corrected RMSE was 0.00033 higher. The depth 1 error improvement does not extend to every case.

### RTX evidence and replay

The original archive (`rtx/rtx-evidence.tar.gz`) contains the harness, headers, kernel variants, PTX, scenes, scripts, logs and timing JSON. Its SHA-256 is `2c16dce507f43b4948c64ea1ce29400d88bf24aebb7397e7a0fdc9a530416ffe`. The main sweep images and CPU references are absent. Timing medians can be recomputed directly, but image comparisons rely on the logs. The original reference seeds and sample counts are unavailable.

To repeat the timing workload on a compatible Linux GPU with the NVIDIA driver, a C++17 compiler and Clang with NVPTX support, extract into a fresh directory. Use the archived kernels directly. `mkvariants.py` expects the earlier, uncorrected source.

```sh
tar -xzf results/rtx/rtx-evidence.tar.gz
cd t3-cudatest
bash compile.sh orig
bash compile.sh fix
c++ -std=c++17 -O3 -Iinc harness.cpp -l:libcuda.so.1 -o build/harness
mkdir -p out/replay
python3 -c 'from run_all import run, SHAPES, SEEDS, REPS
import json
with open("out/replay/timings.json", "w") as f:
    json.dump({s: run(s,w,h,16,1,SHAPES,SEEDS,REPS,"replay/"+s)[1]
               for s,w,h in [("train",512,384),("held",641,359)]}, f)'
```

The Python scripts require NumPy. These replay commands have not been run on the Mac. For a new accuracy comparison, supply a CPU `build/br` and use `mkref.sh` to populate `ref/` with the PFM names expected by `run_all.py` and `depths.py`. Run in a scratch copy because `run_all.py` overwrites the timing JSON.

## Limitations

* **Original M4 trials on one machine in one session.** There was no control for thermal state or power source, and no repeat on another day. The CSVs do not record the device name, macOS version or compiler version. The M4 identification comes from the operator.
* **Tiny frames.** At 96×72, with scenes of four boxes and one point light, fixed per-launch costs can account for much of the wall time. The conclusions may not hold at production resolution or with high-poly meshes, where these earlier GPU kernels scanned every triangle.
* **8 pairs per original M4 comparison.** Medians are given without confidence intervals. The 2% rule is a practical cutoff with no claim of statistical significance.
* **Black skip only applies to black worlds.** With a non-black world, both CPU and Metal trace the final ray as before.
* **Original sequential tuning.** Threadgroup size was swept with black skip fixed at 0. Combinations such as `32-1` and `128-1` were not measured.
* **The CPU thread count was fixed at 4.** Scaling was not studied.
* **Limited accuracy coverage.** Two small diffuse scenes against Cycles with three diffuse bounces. There is no specular transport, emissive geometry or texture.
* **CUDA.** Production verification covers one GPU and toolkit. Harness job times and RMSE are separate from the M4 process timings and Cycles relative L2 measurements.
