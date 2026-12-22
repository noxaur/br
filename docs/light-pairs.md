# Paired lighting controls

These diagnostics use the pinned Blender scenes with factory startup, disabled
auto-execution, offline mode, the authored camera and frame, 64 × 64 pixels,
depth 9, a box filter and no denoising. The original scene is always included.
The script verifies the input SHA-256 before opening it and retains the exports,
settings, compatibility reports, linear images and metrics under the output
directory. It reports every comparison against the existing corpus limit
of 0.02 plus 20% of reference RMS. An omission invalidates the comparison.
Use `--strict` to exit unsuccessfully if any image exceeds the limit.

Run these commands through the shared compute queue with a fresh output
directory for each run. Both renderers use the specified seed.

```sh
cache=build/corpus/cache/blender
for n in 32 256; do
    python3 tests/light_pairs.py build/br "$cache/light/ellipse_light_spread.blend" "build/ellipse-$n" --seed 237 --spp "$n"
done
for seed in 237 1237; do
    python3 tests/light_pairs.py build/br "$cache/integrator/light_path_ray_depth.blend" "build/spots-$seed" --seed "$seed" --spp 256
done
```

## Ellipse spread

Linux CPU, Blender 5.3.0 build `02f0899d78e3`. Each row keeps one authored
lamp and all original receivers. Each pair changes only the lamp's Multiple
Importance Sampling switch. Values are linear RGB RMSE.

| Light and full spread | 32 spp MIS on | 32 spp MIS off | 256 spp MIS on | 256 spp MIS off |
| --- | ---: | ---: | ---: | ---: |
| Ellipse 90° | 0.03314 | 0.03349 | 0.01311 | 0.01318 |
| Disk 5° | 0.09432 | 0.09432 | 0.03460 | 0.03460 |
| Disk 0.1° | 0.03338 | 0.03338 | 0.01168 | 0.01168 |
| Disk 0° | 0.04006 | 0.04006 | 0.02104 | 0.02104 |

At 32 spp the original scene reproduced the archived 0.16782 against
0.10170. Only the 5° disk exceeded its individual limit (0.06492). At
256 spp that disk passed against 0.06443 and the original passed at 0.05879
against 0.09905. The collimated disk passed both times. The three disk
pairs show no measurable MIS effect at this precision. The smaller errors
at higher sample counts are consistent with sampling noise. The 32 spp
failure remains reproducible. These controls do not establish zero bias.

The independent `cycles_live.py --only ellipse- --strict` cases hold the
unequal axes and diffuse receiver fixed and vary spread and MIS. At 2048
spp the narrow and collimated means were 0.3820 in br and 0.3820 and
0.3821 respectively in Cycles.

## Light Path Ray Depth

Spot 1 is `Ray Depth Spot light`. Spot 2 is `Spotlight`. The point lamp,
mesh emitters, mirror surfaces, portal, blockers and glass remain in every
comparison. The mask selects the visible spots. The original has both spots
and Filter Glossy 1. Each cell is linear RGB RMSE at 256 spp.

| Spots | Seed 237 filter 0 | Seed 237 filter 1 | Seed 1237 filter 0 | Seed 1237 filter 1 |
| --- | ---: | ---: | ---: | ---: |
| Neither | 0.00597 | 0.00599 | 0.00598 | 0.00599 |
| 1 only | 0.00743 | 0.39506 | 0.00754 | 0.27692 |
| 2 only | 0.01178 | 0.03627 | 0.01236 | 0.04190 |
| Both | 0.01435 | 0.37945 | 0.01504 | 0.30614 |

On both seeds only the two rows containing spot 1 with Filter Glossy 1
exceed the corpus limit. Spot 1 alone exceeds 0.11242 and 0.09739
respectively. The complete scene exceeds 0.13561 and 0.12882. At seed
237, pixel (10, 63) in bottom-up PFM order reaches 14.648 in Cycles
and 0.295 in br in the isolated first spot render. This is a localized
difference, with a signed frame bias of only −0.000039. The paired renders
isolate the light and filter setting. They do not establish whether the
bright paths have different expected values or sampling distributions.
The authored scene and its original scoring settings remain unchanged.
