# Rechecking the two-seed CPU screen

The [original measurements](cycles-correctness.md#two-seed-screen-of-failures-and-passes) describe br at `50d679b`. The [219 recorded rows](../corpus/screen.tsv) retain that selection, including the controls. Each row is one pinned input. Some inputs produce identical frames.

## Confirming the original screen

**All 219 inputs have a 2048 spp Cycles reference.** The follow-up CPU build at `12a7353` reports 178 passes, 40 failures and one omission. Later renderer commits are outside this study.

The table counts images over the unchanged limit. It groups all columns by the historical CPU label, including the two CUDA columns. A and B denote archived br seeds 237 and 1237 respectively.

| Original CPU label | Inputs | CPU A | CPU B | CUDA A | CUDA B | Follow-up CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bias-above-limit | 40 | 40 | 40 | 40 | 40 | 17 |
| bias-below-limit | 5 | 2 | 2 | 1 | 2 | 2 |
| ambiguous | 54 | 21 | 16 | 17 | 20 | 21 |
| bias-detected | 66 | 0 | 0 | 0 | 0 | 1 |
| no-bias-detected | 54 | 0 | 0 | 0 | 0 | 0 |
| Total | 219 | 63 | 58 | 58 | 62 | 41 |

The 41 over-limit follow-up images include one volume-only omission. `attribute_volume_element_mesh` went from a historical CPU RMSE of 0.03668 to a black image with RMSE 0.26326 against 0.07265. Omission takes precedence over the RGB verdict. Of the original 67 failures, 27 now pass. Of 152 original passes, 151 still pass.

The [recheck ledger](../results/quality/corpus-2048.tsv) scores the archived 32 spp CPU and CUDA candidates from both original sweeps against the same fresh 2048 spp Cycles image used for the Mac CPU candidate. Every original above-limit row still exceeds the limit on both historical seeds and both backends. Of those 40 rows, 23 now pass on Mac CPU. Those are all seven bake files, all 14 catcher and denoise files, `openvdb_overlap` and `smoke_sim_offset`. The other 17 still fail. These comparisons do not establish present-day CUDA or Metal status.

The original CPU and CUDA renders ran on the Windows workers described in the [audit](cycles-correctness.md#corpus-mismatches). Only their saved linear images were used. The new references and CPU candidates ran on the Mac. Rechecking matches the source and sidecar digests, Blender build, frame, camera, view layer, dimensions, bounce budget, filter, transparency and working space. The renderer and exporter changed between studies. Seed 9631 was also the short second sweep's reference seed. This diagnostic replaces the short reference and is not an independent third pair.

The ledger records historical CPU errors in `old_a_rmse` and `old_b_rmse`, historical CUDA errors in `cuda_a_rmse` and `cuda_b_rmse`, and the follow-up CPU error in `rmse`. All five share `limit`. The status, ingestion flag, export hash and linear means describe the follow-up run. Its executable SHA-256 was `95cf346bfc6f74d840a606e761bab3bbdcc30811ea9700ba037777817dfd2ab8`. A better reference cannot remove noise in a 32 spp candidate. An above-limit single draw alone cannot establish bias.

To repeat a row on the recorded tree, substitute the ID from the ledger. Append `--ingest` for rows marked 1. The six focused inputs used direct export. Other inputs outside `corpus/expanded.txt` used exact ingestion. Keep one run per ID for the rescore, with each historical sweep containing both archived backends. Provide the two run lists in the format accepted by `tools/corpus_bias.py`. Count identical repeated captures only once.

```sh
python3 tools/corpus.py run blender/pointcloud/points_volume --backend cpu --ingest \
    --size 64 --depth 9 --seed 237 --spp 32 --reference-seed 9631 --reference-spp 2048 --timeout 600
python3 tools/corpus_screen.py --rescore SWEEP_A SWEEP_B RUN_DIRECTORY... > corpus-2048.tsv
```

## Dark images

**Keep the score and report relative error alongside it.** The absolute allowance exceeds the relative allowance when reference RMS is below 0.1. At or below 0.025, even an all-black prediction meets `RMSE <= 0.02 + 0.20 × RMS`. Report the ratio for nonzero signal and retain the absolute error for black references.

Among the 152 CPU rows passing both historical sweeps, 71 had nonzero cross-seed reference RMS below 0.1. Removing the absolute allowance would reject 24 of those 71 in at least one sweep and 23 in both. Only 17 have a cross-seed residual estimate over 20% of reference RMS. For example, `glass_multiggx_tinted` gives 28.8% and 28.1% relative RMSE but a nonpositive residual cross-product. A hard relative gate on one noisy image would conflate these cases with the OpenVDB pair, whose relative RMSE exceeded 87% in both sweeps and whose estimated persistent component was 86.7%. These are selected rows. The counts cannot calibrate a corpus-wide false-positive rate.

Regenerate the TSV from the two archived run lists with the existing diagnostic. Columns are the original label, square root of reference cross-power, the two RMSEs divided by each frame's own reference RMS, the nonnegative cross-seed estimate divided by cross-seed RMS, signed fractional change in mean linear RGB, and the two outcomes. Undefined ratios are `NA`.

```sh
python3 tools/corpus_bias.py SWEEP_A SWEEP_B --backend cpu --json cpu.json
python3 tools/corpus_screen.py cpu.json > screen.tsv
awk -F '\t' '$8 == "pass" && $9 == "pass" && $3 != "NA" && $3 > 0 && $3 < .1 {
    n++; either += ($4 > .2 || $5 > .2); both += ($4 > .2 && $5 > .2); persistent += ($6 > .2)
} END {print n, either, both, persistent}' screen.tsv
```

The TSV sorts the 40 above-limit failures first, then the other 27 failures, then the 152 passes. Two historical reference images are black. Their relative errors are undefined.

## Fixed-reference replays

The Mac CPU run used the `12a7353` tree, Blender 5.3 build `02f0899d78e3`, a 64-pixel long edge, depth 9, box filtering and a 2048 spp Cycles reference at seed 9631. The six focused inputs were exported directly. Their reference is shared across candidate seeds. These are diagnostics, separate from the canonical 32 spp score and from independent seed pairs. Changes since the historical screen include the exporter, renderer and host.

| Input | Mean brightness change | Range across draws | RMSE of mean image | Limit |
| --- | ---: | ---: | ---: | ---: |
| metallic_beckmann_physical | −12.48% | −13.04 to −12.22% | 0.06930 | 0.07831 |
| camera_equirectangular | +11.43% | +11.37 to +11.50% | 0.05419 | 0.08994 |
| openvdb_interpolation | +0.50% | +0.35 to +0.64% | 0.000798 | 0.02385 |
| sky_single_default | −13.40% | −68.35 to +47.33% | 27.568 | 25.142 |
| image_mipmap_world_sun | +12.38% | −14.60 to +50.45% | 3.103 | 0.1362 |

Each row averages eight 32 spp candidates. Every individual metal, camera and volume draw passes. Both sun inputs fail on every draw. The two OpenVDB inputs have identical scene exports, 2048 spp reference bytes and seed-237 candidate bytes. `openvdb_slice` therefore shares the interpolation replay after its first draw (+0.64%). The original −87.55% loss does not recur. This pair cannot independently demonstrate two distinct volume filtering behaviors.

The metal and panorama discrepancies survive the seed changes. The metal scene includes four metallic surfaces, including anisotropy and a custom normal. The panorama uses a shifted square frame with checker textures. Neither measurement alone assigns the difference to conductor Fresnel or camera shift.

### Replay the six inputs

Use a local CPU renderer from the recorded tree and the pinned offline cache. Run the block under the local compute queue. The first command prints the new run directory and returns nonzero for the two measured image failures. Set `run` to that directory. The order matters because the loop reuses each numbered export. All six images are square with opaque film.

```sh
python3 tools/corpus.py run --backend cpu --timeout 600 --reference-spp 2048 --reference-seed 9631 \
    blender/texture/sky_single_default blender/image_mipmap/image_mipmap_world_sun \
    blender/bsdf/metallic_beckmann_physical blender/camera/camera_equirectangular \
    blender/openvdb/openvdb_interpolation blender/openvdb/openvdb_slice
run=build/corpus/runs/run-EXAMPLE
for index in 0000 0001 0002 0003 0004; do
    dir="$run/$index-none"
    for seed in 1237 2237 3237 4237 5237 6237 7237; do
        build/br "$dir/scene.br" "$dir/$seed.pfm" 64 64 32 9 "$seed"
    done
done
for index in 0000 0001; do
    dir="$run/$index-none"
    for seed in 10237 11237 12237 13237 14237 15237 16237 17237; do
        build/br "$dir/scene.br" "$dir/$seed.pfm" 64 64 2048 9 "$seed"
    done
done
python3 tools/corpus_screen.py "$run"
```

The analyzer reads the seed-237 image from the corpus runner, checks its RMSE against the report, then reads extra draws by filename. Use a fresh run directory for each experiment. Brightness change is the ratio of average candidate to reference RGB minus one. `brightness_se` is the standard error of the candidate mean in linear units. `mean_image_noise_rms` estimates RMS sampling noise in the candidate average from per-pixel variation between draws. Neither includes reference uncertainty.

### What changes with higher candidate sampling

[Per-seed measurements](../results/quality/corpus-focus.jsonl) include the scene and reference hashes. Holding Cycles fixed, eight new 2048 spp candidates give the following results.

| Input | Brightness change | Range | RMSE of mean | Candidate noise RMS in mean | Fraction of squared error in worst pixel |
| --- | ---: | ---: | ---: | ---: | ---: |
| sky_single_default | −1.26% | −4.06 to −0.02% | 3.855 | 1.110 | 99.0% |
| image_mipmap_world_sun | +7.95% | +3.60 to +13.98% | 0.3523 | 0.3545 | 1.1% |

All eight high-sample sky draws fall below the original diagnostic limit. All eight world draws remain above it. A change in signed brightness can coexist with a mean image error near the sampling noise level because the mean measures signed energy over the whole frame and RMSE gives large outliers more weight.

### Eight independent sun pairs

We also paired the eight 2048 spp br draws in ascending order with eight 2048 spp Cycles draws. Each export had the same SHA-256 as the first export of its scene. The following uncertainties are the sample standard deviations of the eight signed frame-mean differences divided by √8 and by mean reference brightness. They describe seed variation, with no independence assumption across pixels.

| Scene | Historical brightness | Paired brightness | Standard error | Positive pairs | RMSE between mean images |
| --- | ---: | ---: | ---: | ---: | ---: |
| sky_single_default | +86.67% | +0.46% | 0.80 pp | 5/8 | 2.4371 |
| image_mipmap_world_sun | +23.97% | +7.95% | 1.23 pp | 8/8 | 0.3523 |

The sky result is consistent with a missed or oversampled solar disc in the original low-sample screen. It gives no evidence for a persistent +87% excess. A smaller effect remains possible. For the mipmapped world, sampling explains part of the original magnitude. The positive difference persists at over six standard errors. Its cause remains open.

To add the seven independent references to the six-input replay, run the following after the candidate draws. The first reference is already present. Use the verified offline cache, including the pinned `world_sun.tx` sidecar.

```sh
cache="$PWD/build/corpus/cache/blender"
for index in 0000 0001; do
    dir="$run/$index-none"
    src=texture/sky_single_default.blend
    if [ "$index" = 0001 ]; then src=image_mipmap/image_mipmap_world_sun.blend; fi
    for seed in 19631 20631 21631 22631 23631 24631 25631; do
        blender -b --factory-startup --disable-autoexec --offline-mode -t 4 --python-exit-code 1 \
            -P tools/blender/corpus.py -- "$cache/$src" "$dir/ref-extra" --root "$cache" \
            --size 64 --spp 2048 --depth 9 --seed "$seed" --mutation-seed 237 || exit 1
        cmp "$dir/scene.br" "$dir/ref-extra/scene.br" || exit 1
        mv "$dir/ref-extra/cycles.pfm" "$dir/cycles-$seed.pfm"
    done
done
python3 tools/corpus_screen.py "$run"
```

## Isolating the passing differences

Four single-change experiments used the same box filter, film, 64 px resolution and depth, with 2048 spp on **both** sides (br seed 237, Cycles seed 9631). Reopen the original file for each change before export and reference rendering.

| Scene | Blender change | Mean brightness change | RMSE |
| --- | --- | ---: | ---: |
| camera_equirectangular | Set both camera shifts to zero | +10.30% | 0.04516 |
| camera_equirectangular | Set `Cube.hide_render` with the authored shifts | −0.003% | 0.00104 |
| metallic_beckmann_physical | Change each Metallic BSDF distribution to GGX | −6.93% | 0.02571 |
| metallic_beckmann_physical | Connect a new default Diffuse BSDF to each metal material's Surface | −0.001% | 0.00112 |

The panorama difference persists without shift and almost disappears without the cube. Its Texture Coordinate node feeds Surface directly. Look at that object and its implicit conversion before changing the projection. The metal result depends on the metallic surfaces and persists at lower magnitude under GGX. It does not isolate Fresnel from the rest of the closure.

## Three minimal controls

[Generate the six inputs](../tests/corpus_witnesses.py) with Blender 5.3. Each scene has an orthographic camera, one point light and one subject filling the view. The two error columns use the original exporter and renderer source at `50d679b` and the follow-up at `12a7353`. The cached Mac executables came from `7443803` and `03c6512` respectively, with matching renderer source. Both use the same 16 × 16 Cycles image per input, 2048 spp on both sides, depth 9, candidate seed 237 and reference seed 9631.

| Input | Cycles mean | Original RMSE | Follow-up RMSE |
| --- | ---: | ---: | ---: |
| point-volume | 0.050001 | 0.391509 | 0.391509 |
| point-diffuse | 0.410218 | 0.000424 | 0.000424 |
| empty-output | 0 | 0.269133 | 0 |
| diffuse | 0.269000 | 0.00000148 | 0.00000148 |
| catcher-on | 0 | 0.269133 | 0 |
| catcher-off | 0.269000 | 0.00000148 | 0.00000148 |

- **Point cloud.** A single point with Principled Volume linked only to Volume is enough. Switching it to diffuse changes Cycles while br produces byte-identical images with mean 0.409875. The full `points_volume` input still fails at 0.85464 against 0.03009.
- **Bake.** The multires material has an unconnected Material Output and an unused image node. A plane with the empty output reproduces the old diffuse fallback without a modifier, image or bake operation. All five multires inputs produce the same export, reference and error at follow-up (0.000213 against 0.02918). The original sweep also had matching exports and identical candidate and reference images across the five for each seed. This checks the camera render only.
- **Catcher.** A single diffuse plane with transparent film reproduces the old error by toggling only Shadow Catcher. No sphere, checker texture or subdivision is required. The full transparent-sphere input now has zero RGB error. The simple transparent film and denoise matte inputs each measure 0.00297 against 0.03606. The plane alone cannot validate volume, glass or indirect-light cases.

### Reproduce the controls

Use separate trees with built CPU executables. From the follow-up checkout, set `old` to the original tree's absolute path. Use fresh output directories under each build tree and run through the local queue.

```sh
blender_run() {
    blender -b --factory-startup --disable-autoexec --offline-mode -t 4 --python-exit-code 1 -P "$@"
}
blender_run tests/corpus_witnesses.py -- build/witness-inputs
for src in "$PWD"/build/witness-inputs/*.blend; do
    id=$(basename "$src" .blend)
    flag=""
    case "$id" in catcher-*) flag=--transparent ;; esac
    for tree in "$old" "$PWD"; do
        dir="$tree/build/witness/$id"
        extra=""
        if [ "$tree" = "$old" ]; then extra=--export-only; fi
        blender_run "$tree/tools/blender/corpus.py" -- "$src" "$dir" --root "$PWD/build/witness-inputs" \
            --size 16 --depth 9 --spp 2048 --seed 9631 $extra
        "$tree/build/br" $flag "$dir/scene.br" "$dir/cpu.pfm" 16 16 2048 9 237
    done
done
python3 - "$old" <<'PY'
from pathlib import Path
from statistics import fmean
import sys
from tools.corpus_images import compare, read
for case in sorted(Path('build/witness').iterdir()):
    ref = case / 'cycles.pfm'
    print(case.name, fmean(read(ref)[1]), *[compare(ref, root / case / 'cpu.pfm')['rmse']
                                          for root in (Path(sys.argv[1]), Path.cwd())])
PY
```

### Connecting the controls to the original files

These interventions use the original renderer and exporter. Keep the corpus protocol and seeds above, with the long edge set to 16 px. Only change the indicated Blender property or material link before **both** export and Cycles rendering. Each intervention pair produced identical br export bytes, so reuse the candidate image. At this size the absolute RMSE can differ from the 64 px screen.

- For each of the seven bake files, link a new default Diffuse BSDF to every unconnected active Surface. RMSE falls from 0.10574 to 0.000481 on all five multires files, from 0.10837 to 0.00374 on `bake_cage`, and from 0.09320 to 0.00390 on `bake_from_selected`. This isolates the material fallback across the group.
- In each of the [14 catcher or denoise inputs](../results/quality/corpus-catchers.tsv), disable `is_shadow_catcher` on all non-light objects. Thirteen fall below 0.001 RMSE. This includes both Cornell boxes, all four denoise files and all three volume densities.
- In `transparent_glass`, disabling the receiver alone lowers RMSE from 0.04682 to 0.03447, still above 0.02724. Repeat with the Glass BSDF replaced by a default Transparent BSDF at Surface. RMSE is 0.03751 with the receiver on and 0.000185 with it off. The plane control explains only part of this case. A transmission-dependent error remains in the original renderer.

## Other above-limit reductions

### Packed Blender cases

For eight further inputs the [accepted edits and linear measurements](../results/quality/corpus-reductions.json) preserve a same-sign regional difference through a held-out seed pair. The [diagnosis protocol](diagnose.md) fixes the channel, bottom-left region and sign before reduction. Each row below uses 24 px, depth 9 and the original renderer and exporter. The last column is the mean of br minus Cycles in that region at seeds 31915 and 39834. A search with ten proposals can leave further reductions possible.

| Input | spp | Objects | Shader nodes | Channel | Held-out change |
| --- | ---: | ---: | ---: | --- | ---: |
| gsplat_radiance_attr | 16 | 2 → 2 | 10 → 5 | R | −0.3472 |
| principled_hair_directcoloring | 128 | 3 → 3 | 8 → 7 | R | −0.0440 |
| light_tree_multi_distant | 16 | 4 → 3 | 10 → 5 | R | −0.4062 |
| light_link_instanced_receiver | 16 | 4 → 3 | 12 → 7 | B | −0.2510 |
| input_texture_coordinate_camera | 16 | 3 → 3 | 7 → 6 | B | −0.2897 |
| aov_transparency | 16 | 7 → 3 | 50 → 26 | B | +0.2959 |
| sobol_uniform_41143 | 128 | 4 → 4 | 10 → 6 | R | +1.1705 |
| subsurface_random_walk_thin | 16 | 4 → 3 | 10 → 6 | B | +0.1442 |

The 16 spp search was inconclusive on hair and Sobol. The higher-sample runs used the same selection criteria. The splat difference persists without the material attribute node, and the distant lighting case needs just one light. The Sobol case gets brighter after node removal. These witnesses preserve the local discrepancy and do not prove a particular implementation defect.

To reproduce, use a disposable copy of the original tools and the matching original CPU binary. The diagnosis driver and pinned catalog came later. From this checkout, with `old` as above, run the following. The measured jobs held the Mac CPU ticket for each entire diagnosis. The standard driver queues each stage individually.

```sh
scratch=$(mktemp -d)
cp -R "$old/tools" "$scratch/tools"
cp -R corpus "$scratch/corpus"
cp tools/diagnose.py tools/diagnose_images.py tools/corpus_catalog.py "$scratch/tools/"
cp tools/blender/diagnose.py "$scratch/tools/blender/"
python3 "$scratch/tools/diagnose.py" blender/gsplat/gsplat_radiance_attr \
    --renderer "$old/build/br" --cache "$PWD/build/corpus" --size 24 --spp 16 --budget 10 -o "$scratch/result"
```

Substitute the ID and sample count from each record and use a fresh result directory. This regenerates the reduced Blender file locally from the pinned input. Four more cases already have [recorded reduced replays](diagnose.md#recorded-examples) on `101ae17` for `texture_space_mesh_modifier`, `converter_backbody`, `input_light_pass_ray_length` and `principled_bsdf_thin_subsurface`. The 2048 spp screen still fails all four on the follow-up build.

### Cases with external caches

Packing failed on the two simulations. The packed OpenVDB cases did not survive validation. For these controls, preserve the pinned sidecars at their original relative paths under the staged root. Starting with an unmodified copy each time, apply the indicated Blender edit before export and Cycles rendering. Use the original renderer and exporter, size 16, depth 9, br 128 spp seed 237, Cycles 2048 spp seed 9631. The two edited columns are separate runs.

| Input | Original RMSE | Smaller scene | RMSE / limit | Control on original | Control RMSE |
| --- | ---: | --- | ---: | --- | ---: |
| fluid_motion_blur | 0.17420 | Delete collision `Plane` | 0.17791 / 0.11727 | Disable motion blur | 0.00868 |
| openvdb_overlap | 0.04984 | Delete mesh `Volume`, keeping `smoke` | 0.05940 / 0.03358 | Hide only the VDB object | 0.00051 |
| openvdb_smoke | 0.04205 | Delete `Plane` and set scene world to None | 0.05031 / 0.03275 | Hide only the VDB object | 0.00029 |
| smoke_sim_offset | 0.44579 | Delete `Sphere`, keeping the cached domain | 0.44579 / 0.20101 | Hide both objects with Fluid modifiers | 0.000014 |

Removing the floor alone from `openvdb_smoke` lowered the error to 0.03821 against 0.04017. Removing the world as well preserves an above-limit dark residual. The offset case already has the same export with or without the flow object. The cached domain is essential to this replay. Hiding the subject establishes sensitivity only.

### One-mesh cases

Use the original renderer and exporter at 32 × 32, depth 9, br 2048 spp seed 237 and Cycles 2048 spp seed 9631. Keep the camera, light and world. Delete every mesh except the named one before export and reference rendering.

- `camera_polygonal_bokeh` needs only `Icosphere`. With the three authored aperture blades the error is 0.12487 against 0.07134. Set camera DOF aperture blades to zero and it falls to 0.01800 against 0.05550. See also the independent B9 triangle orientation control.
- `subsurface_thickness` needs only `Plane.001`, whose Thickness input is unlinked. Cycles RMS is 0.03770 and br is black, so RMSE is 0.03770 against 0.02754. Linking Generated → Separate XYZ → X to Thickness on that plane gives identical results. Keeping only `Plane.003` also fails at 0.03811 against 0.02762. Keeping only `Plane` or `Plane.002` gives black on both sides. This is a manual black-frame comparison. The automated reducer correctly declined a signal-preserving witness. The failure does not require a linked Thickness input.

## Camera recheck on ea42a9f

The Linux CPU renderer and exporter from `7bf0462` are identical to the
corresponding sources merged at `ea42a9f`. Blender 5.3.0 build `02f0899d78e3`
rendered the pinned inputs at 64 × 64, depth 9, seed 9631, with a box filter.
The candidate used seed 237. Both exports were free of warnings.

| Scene | Samples on each side | Linear RGB RMSE | Corpus limit | Mean signed difference |
| --- | ---: | ---: | ---: | ---: |
| camera_ortho | 256 | 0.002326 | 0.048807 | +0.000021 |
| camera_ortho with only the candidate Clip Start removed | 256 | 0.052914 | 0.048807 | +0.008469 |
| camera_equirectangular | 2048 | 0.001030 | 0.089941 | −0.000008 |

Removing only `clip_start 0.400999993` changes 180 pixels and reproduces
the orthographic failure. The current orthographic export retains the near
plane. The shifted panorama retains the cube. Its material projects the
camera-relative position into longitude and latitude and feeds those values
to the radiance closure. The original +11.43% brightness difference is
now −0.0033% with the cube present.

To reproduce, use the pinned files in the offline cache and the shared CPU
queue. The orthographic SHA-256 is
`87fd75110c77993b0c1a98e5643435037c76c65bcf8ce1e83411d5dd1e5af418`.
The panorama SHA-256 is
`6ae6979ed16c1fc726a3001162b0ca5c8ae658b3a218947ed6f24f5edd1ef5a6`.

```sh
cache="$PWD/build/corpus/cache/blender"
for id in camera_ortho camera_equirectangular; do
    n=256
    if [ "$id" = camera_equirectangular ]; then n=2048; fi
    dir="$PWD/build/recheck-$id"
    blender -b --factory-startup --disable-autoexec --offline-mode -t 2 --python-exit-code 1 \
        -P tools/blender/corpus.py -- "$cache/camera/$id.blend" "$dir" --root "$cache" \
        --size 64 --spp "$n" --depth 9 --seed 9631 --mutation-seed 237
    build/br "$dir/scene.br" "$dir/br.pfm" 64 64 "$n" 9 237
done
dir=build/recheck-camera_ortho
sed '/^clip_start /d' "$dir/scene.br" > "$dir/noclip.br"
build/br "$dir/noclip.br" "$dir/noclip.pfm" 64 64 256 9 237
python3 - <<'PY'
from pathlib import Path
from tools.corpus_images import compare
for path in Path("build").glob("recheck-camera_*/*.pfm"):
    if path.name in ("br.pfm", "noclip.pfm"):
        print(path, compare(path.with_name("cycles.pfm"), path))
PY
```

### World sun channel replay

Blender maketx stores this linear EXR tile as R, channel1, channel2 and
channel3. The Blender pixel buffer repeats R in all three color slots.
Reading the source channels restores the green and blue environment radiance.
The live `maketx-environment` case exercises that layout with a vertical
gradient to check row order.

On Mac CPU the eight 2048 spp pairs above reproduce +7.95% with the grayscale
export. Using the same Cycles images and renderer seeds, the corrected export
gives +2.03% (standard error 1.15 percentage points, five positive pairs).
Mean RGB changes from (0.4722, 0.4722, 0.4722) to (0.4722, 0.4621, 0.4198)
against (0.4630, 0.4530, 0.4112). RMSE between the two averaged images
falls from 0.3523 to 0.3249. All eight individual images still exceed the
existing limit. Keep the world sun request open.
