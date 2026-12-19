# Rechecking the two-seed CPU screen

The [original measurements](cycles-correctness.md#two-seed-screen-of-failures-and-passes) describe br at `50d679b`. The [219 recorded rows](../corpus/screen.tsv) retain that selection, including the controls. Each row is one pinned input. Some inputs produce identical frames.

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

[Generate the six inputs](../tests/corpus_witnesses.py) with Blender 5.3. Each scene has an orthographic camera, one point light and one subject filling the view. The two columns use the original exporter and renderer source at `50d679b` and the follow-up at `12a7353`. The cached Mac executables came from `7443803` and `03c6512` respectively, with matching renderer source. Both use the same 16 × 16 Cycles image per input, 2048 spp on both sides, depth 9, candidate seed 237 and reference seed 9631.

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

Use separate trees with built CPU executables. From the follow-up checkout, set `old` to the original tree's absolute path. Run in a fresh output directory through the local queue.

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
