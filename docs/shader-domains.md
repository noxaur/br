# Shading domains against Cycles 5.3

The cached shader sweep (`matrix-5a9vlym5`) has 424 unique CPU inputs.
246 passed, 103 had omissions, 44 failed the linear comparison without
reported omissions and 31 were unsupported. Metal had the same counts.
Count each ID once within each omission group. Groups overlap, so adding
the columns would double count scenes. Image failures alone cannot identify
a shader bug.

| Omission family | Unique inputs |
| --- | ---: |
| Material | 37 |
| Other exporter warning | 31 |
| Volume-only | 12 |
| Light | 11 |
| World | 10 |
| Raycast | 7 |
| Separate Bundle, Freestyle | 3 each |
| Boolean, Bevel, Light, Menu, Repeat, Shader, undefined node | 2 each |
| Enable, Evaluate, IES, Index, Radial, Switch, UV, mesh | 1 each |

These are the existing corpus labels, including broad groups such as
`node/Light`. To reproduce the ranking, take CPU rows with status
`omission` from the matrix report and count distinct `id` per entry in
`omissions`. The sweep selected candidates. The measurements below use
fresh paired replays against `101ae17`, since the sweep included earlier
shader revisions.

## Paired replays

The [replay manifest](../tests/shader_domains_replay.json) records the input
hashes and linear RMSE for each renderer. Use the Blender corpus wrapper with
the cached `<id>.blend`, checking SHA-256 before opening it. Use factory
startup, offline mode, disabled auto-execution, size 64, 32 spp, depth 9,
seed 237 and mutation `none`. Reuse the same live Cycles PFM for both exports.
Render each scene with the dimensions and transparent flag from its metadata.
Use `corpus_images.compare` with the existing RMSE limit of 0.02 plus 20%
of reference RMS, and require an empty `corpus.omission_groups` result.
An omission takes precedence over an image match.

CPU and Metal each went from 7 to 26 clean scenes on the same 36 inputs. The 19 gains include
directional world and environment mapping, light path depths and lamp UVs,
projected images and curves, complex Principled emission and alpha, and
socket routing across groups. Seven held-out clean controls stayed clean on both backends.
The controls cover area lighting, light normalization, mixed lamp types,
input vectors, equirectangular environments, normal mapping and checker textures.
No clean input regressed. One existing failure had higher RMSE on both
backends. The mipmapped area light went from 1.37271 to 1.39065 on CPU
and from 1.37271 to 1.39025 on Metal. The set is targeted, so these numbers
cannot be extrapolated to the full sweep. CUDA was unavailable locally.

Ten inputs remain unclean. Camera Data Vector has signed channels clipped
by the surface emission property binding. Mipmapped area lighting and narrow
ellipse spread still fail the image limit. The camera-ray scene remains an
unattributed image failure. The other six retain diagnostics for Holdout
(diffuse and glossy ray tests and Light Falloff), unsupported bump coordinates
and rough glass or glossy distributions. Raycast, light accumulation,
repeat zones and closure zones remain outside these gains.

## Generated controls

Run `python3 tests/shader_domains.py build/br --seed 743 --seed 61937`
through the local queue, or substitute `build/br-metal`. The second seed
is held out. Each seed generates a 40 by 12 mixed scene at 512 spp, a
lamp-off reference and the same mapped lamp over a mirror. Check both
halves of each region in linear RGB, including transmission through a
closed glass slab and a chain of more than 64 operations feeding shared
Add and Mix branches. Invalid roots, duplicate bindings and register
exhaustion must fail the CLI. The held-out run also compares point, spot
and sun UV projections on a diffuse plane and an orthographic world with
HDR curves and ray depth. A fog control checks that a phase escape cannot
select the camera branch. A balanced Noise graph must diagnose exhaustion
before an oversized program reaches the CLI. A failing run keeps its blend files, exported
scenes, reference pixels and logs under the supplied artifacts directory.
