# Cycles material compiler comparisons

These comparisons use Blender 5.3 revision `02f0899d78e3` and the same
input SHA-256 as each baseline row at `595e210`. The unmutated public
scene runner uses size 64, 32 samples, depth 9 and seed 237. Both the
renderer and Cycles use the same sample count. The ledgers give the
combined linear RGB RMSE and the runner's reference-dependent limit for
each run. A warning can prevent a pass even if RGB meets its limit.

## Coverage

The [material ledger](../results/quality/materials-595e210.csv) has four
rows per scene. The `material` group covers all 45 shared material
omissions. Of these, 36 had material as their sole omission and 28 of
those logged a legacy diagnostic on Linux. The
`other` group adds 18 scenes with a legacy diagnostic classified elsewhere.
The [control ledger](../results/quality/material-controls-595e210.csv)
tracks each baseline pass individually. Its `clean` group passed everywhere
and `backend` covers the remaining passes on each host and backend.

### CPU agreement between workers

Pairing the Linux and Mac CPU rows by scene and nonempty input SHA-256
gives 613 pairs in the control ledger and 63 in the material ledger.
All 613 control pairs passed on both workers. The material pairs agreed
on all 63 verdicts, with 57 shared passes and six shared failures.
One control scene lacks a CPU pair and is excluded. This compares each
worker’s verdict against its own Cycles reference at seed 237. It does
not establish pixel identity between machines.

The check for `legacy_before` and `legacy_after` looks for “legacy” in
exporter warning lines. The narrower `explicit_fallback_before` field
matches the literal diagnostic. The original Mac report did not include
exporter logs, so its baseline diagnostic columns are blank. A blank
metric indicates that the runner did not produce a comparison.

## Results against 595e210

All four host/backend combinations improved RMSE on all 45 original
scenes. Six already met their RGB limits but had omissions. Another 34
now meet their limits. No scene lost a previous RGB pass in either
affected group. The same scenes pass on all four combinations.

| Group | Scenes | Met RGB limit everywhere before | Pass everywhere now |
| --- | ---: | ---: | ---: |
| Original material omissions | 45 | 6 | 40 |
| Material as sole omission | 36 | 4 | 32 |
| Sole omission plus a legacy warning | 28 | 1 | 25 |
| Literal “legacy material fallback” anywhere in original group | 28 | 0 | 27 |
| Additional legacy warnings | 18 | 3 | 17 |

The two sets of 28 share 23 scenes. The sole-omission group includes
glass and portal warnings phrased as “legacy export”. The literal match
also includes scenes with multiple omissions. None of the 63 affected
scenes passed the baseline status check. Of the additional 18, 17
improved in RMSE. In `sss_glowing_149904`, RMSE rose from about 0.00186
to 0.00300–0.00303 when Bevel became active. It passes the 0.03017 limit.

The [export-only ledger](../results/quality/material-exports-595e210.csv)
covers the remaining 163 Blender inputs outside the 677 unique Linux
comparison scenes. Another 116 exported successfully. No legacy warning
appeared in those 116 or in any of the 677 compared Linux inputs. These
793 inputs account for every successful Blender export in the audit.
Preflight stopped the remaining 47 for disabled OSL (18), missing cameras
(12), working color spaces (6), active view layers (5), panorama projections
(3), multiple views (2) and an external asset path (1). Export-only rows
have no new image score. Four LuxCore inputs bypass the Blender exporter.

### Baseline pass retention

All 2,450 baseline passes held, including 609 scenes on every backend.
The error counts compare raw RMSE without rounding, so even a tiny
floating-point change counts. The largest increase was 0.00687 on
`filter_glossy_refraction_45609`. No control crossed its limit.

| Host and backend | Retained | Lower RMSE | Equal | Higher RMSE |
| --- | ---: | ---: | ---: | ---: |
| Linux CPU | 613/613 | 54 | 541 | 18 |
| Linux CUDA | 610/610 | 331 | 74 | 205 |
| Mac CPU | 614/614 | 56 | 542 | 16 |
| Mac Metal | 613/613 | 60 | 536 | 17 |

The Mac control job ran the union of both pass lists. Three additional
pairings repeated baseline problems outside these lists. Specular Denoise
exceeded its CPU limit. Cast Shadow Versioning and Light Falloff require
CPU support for lights with shadows disabled. The other two initial
errors were the ingestion retries described below.

On each backend, 126 seeded black-box cases, 60 malformed query cases,
six extended image properties of 20 cases each and three saved replays
passed. Both live shader-domain seeds and the mixed closure checks passed.

## Examples on Linux CPU

| Public scene | Baseline RMSE | New RMSE | Limit |
| --- | ---: | ---: | ---: |
| Glass Beckmann | 0.02728 | 0.01044 | 0.03359 |
| Glossy Ashikhmin-Shirley | 0.04969 | 0.01046 | 0.03534 |
| Metallic Multiscatter GGX F82 | 0.18757 | 0.03966 | 0.06015 |
| Ray Portal | 0.37186 | 0.02051 | 0.07271 |
| Refraction GGX | 0.05193 | 0.00459 | 0.03107 |
| Glossy Toon | 0.04246 | 0.01302 | 0.03619 |
| Bump Normal Texture | 0.17211 | 0.05532 | 0.09998 |
| Repeat Zones | 0.37220 | 0.00417 | 0.10949 |
| Bevel | 0.01493 | 0.00973 | 0.04851 |
| Mix Color | 8307.01 | 18.45 | 1661.42 |
| IES Light | 0.21116 | 0.01009 | 0.06261 |
| Raycast Attribute | 0.45741 | 0.000000073 | 0.11623 |
| Raycast Bump | 0.09527 | 0.01459 | 0.03085 |

Mix Color includes division by a sinusoidal Wave close to zero. A Metal
trial produced RMSE 27889.38 with fast cosine and 8121.92 with precise
cosine. Computing the half angle near minima and preserving the float
cosine rounding step reduced it to 18.46. The [reduced replay](../tests/wave_divide_replay.json)
checks the first nonzero step. All ten Wave scenes identified in the export
scan passed the Metal replay.

## Remaining differences

- Bump Glass and Normal Map Displaced still exceed the RGB limit. The
  normal chains now export, but the displacement differentials and
  refracted paths need further comparison.
- Principled Dispersion still exceeds the 32-sample limit. See the
  [wavelength replay](#wavelength-replay) for the point-light isolation.
- Light Path Ray Depth still exceeds the limit. The portal now executes.
  A diagnostic render isolated bright differences around spot lighting
  after glossy bounces. The scored run retains the original lights and
  Filter Glossy setting.
- Implicit Volume exceeds the limit and remains an omission. The sediment
  plane has degenerate volume bounds and the water has an open boundary.
  The exporter retains surface shading and reports both limitations.
- Raycast Visibility meets its RGB limit and still reports skipped Eevee
  light probes. The warning remains part of the score.

The [shader program reference](shader-graphs.md) describes the remaining
approximations and capacity limits. Unsupported graphs can still emit
diagnostics and fall back outside the measured set. The program uses
values, closures and explicit roots independent of Blender node names.
This change does not add an OSL frontend.

## Replay

Build the renderer for the target worker and use its pinned corpus cache.
Use `cuda` on Linux or `metal` on macOS in place of `cpu` for the device
run. Select `material-controls` instead of `materials` for the controls.

```sh
backend=cpu
ids=$(python3 - "$backend" materials <<'PY'
import csv, platform, sys
host = "Mac" if platform.system() == "Darwin" else "Linux"
with open(f"results/quality/{sys.argv[2]}-595e210.csv") as f:
    for r in csv.DictReader(f):
        if r["host"] == host and r["backend"] == sys.argv[1]:
            print(r["scene"])
PY
)
python3 tools/scene_tests.py --offline --backend "$backend" $ids
python3 tests/blackbox.py build/br --seed 595210
for name in closure-composition portal-graph texture-runs; do
  python3 tests/blackbox.py build/br --extended --only "$name" --seed 595210
done
python3 tests/shader_domains.py build/br --seed 743 --seed 61937
python3 tests/shader_closures.py build/br
```

See [black-box replays](blackbox.md) for mesh queries and Wave. The Linux
controller had no active configured workers when the regular test entry
point ran. The Linux scene jobs used a local Python wrapper overriding
`platform.node` and `platform.release` for worker routing. No scoring code,
thresholds or input assets changed. The Mac used the project runner on
an isolated source snapshot with a copy of its pinned cache. PC1–5
remained paused.

Validation was staged. Linux CUDA controls ran during the mesh-query
build. None used Bevel or Raycast. The final CUDA binary reran all 63
affected scenes, the Wave controls and the controls whose earlier
export hash differed from the final CPU export or lacked a CPU counterpart.
Metal repeated all ten Wave scenes after the precision change. Device
checks used an NVIDIA RTX 5060 with `-arch=sm_120 -Xptxas=-O0` and
an Apple M4. The optional Liberty Prime file was unavailable. The
synthetic Bump export checks ran.

The initial Mac control run stopped before rendering Object Texture
Coordinates on both backends. Re-evaluating the background plate changed
12 UV components by up to 2.98 × 10⁻⁸. Ordinary retries and `-t 1` alone
still showed drift. The ledger uses a separate exact replay with
`BR_INGEST_BLENDER` pointing at a wrapper that executes
`blender -t 1 --debug-depsgraph-no-threads "$@"`. Both backends passed.
The wrapper applied only to ingestion. The exporter, reference renderer,
input digest check and exact replay requirement stayed unchanged.

### CUDA proposal validation

On the RTX 5060 the CUDA build from `a855abf` (identical renderer and
build sources to `870cab0`) passed both generated cases in each family
below. These cover a sphere light from inside and outside, object ray
visibility, and a single-scatter image compared with quadrature including
the 32-sample noise bound.

```sh
for family in sphere-light ray-visibility medium-light-noise; do
    python3 tests/blackbox.py build/br-cuda --only "$family" --seed 361 -v
done
```

### Wavelength replay

The Principled transmission closure samples a continuous wavelength and
uses the daylight-weighted CIE observer to accumulate signed linear RGB.
The standalone glass closure keeps its three-band CLI behavior. The public
edge tests exercise both cases, including a negative blue response, an
index-matched pane and roulette on a blue transmission path.

Run `python3 tests/surface_optics.py build/br --seed 4703` with Blender
5.3.0 `02f0899d78e3`. On Mac CPU and Metal all 44 CLI cases passed.
Against live Cycles the single-interface Abbe case measured RGB RMSE
0.01677 and 0.01678 respectively. The stacked case measured 0.02093 and
0.02088. The limit is 0.035.

The pinned `principled_bsdf/principled_bsdf_dispersion.blend` still has
a bright point-light residual. At 64 × 64, depth 9 and seed 237, the Mac
CPU replay with matched Automatic Box draws measured 6.20347 against
2.62958 at 32 spp and 0.64495 against 1.13197 at 256 spp. The 32-sample
failure remains open.

In a separate isolation run before matching the draws and correcting
normal-incidence Fresnel, the 256-sample CPU pair measured 4.59948.
Hiding only the point light in both renderers gave 0.01923 against
0.03912. Setting only the Glass material's Transmission Dispersion Scale
to zero gave 0.33786 against 1.25727. Combining the two changes gave
0.00456 against 0.03906. These controls leave the scored input intact.

### Generated coordinates on subdivided surfaces

With a render stack consisting only of nonadaptive subdivision, the
evaluated positions before material displacement give the undeformed
surface. A linearly interpolated point attribute can diverge near curved
boundaries. Both the displacement field and the surface graph need the
same coordinates in the original mesh's texture space.

Run `python3 tests/cycles_live.py build/br --seed 237 --only subdivision-generated`.
Before the fix the surface test measured 0.1471 against 0.2187 in block 9
and the height test measured 0.7516 against 0.4847 in block 7. Those two cases and a linked-library control now
pass on Linux CPU. The height test reads the displaced position back
through an emission shader.

The pinned Linux CPU comparisons at 64 × 64, depth 9 and seed 237 gave
the following linear RGB errors. Each reference uses the listed sample count.

| Input | Samples | RMSE | Limit |
|---|---:|---:|---:|
| `shader/normal_map_displaced` | 32 | 0.04163 | 0.06963 |
| `shader/normal_map_displaced` | 256 | 0.04098 | 0.06960 |
| `displacement/bump_glass` | 32 | 0.89812 | 0.72361 |
| `displacement/bump_glass` | 256 | 0.57278 | 0.74751 |

The displaced normal map previously measured 0.08716 at 256 samples.
The glass comparison remains open. Its 32-sample replay with explicit
`sampler cycles_5_3_box` still measured 0.89498. In the unmodified export,
the pixel at (43, 39) from the lower left accounts for 30.5% of the
squared error. Its red channel measures 67.68 against 122.63 in Cycles.
