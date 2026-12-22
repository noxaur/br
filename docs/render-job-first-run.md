# First render job comparison at f124fce

**717 of 844** scenes passed on all four backends, 33 short of 750. The full run gained 51 shared passes and lost 0 of the 666 previously demonstrated shared passes.

| Backend | Required | Pass | Gained | Lost | Above limit | Omission | Unsupported | Error | Timeout | RGB within limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linux CPU | 86/86 | 718 | 48 | 0 | 57 | 37 | 23 | 9 | 0 | 735 |
| Linux CUDA | 86/86 | 719 | 52 | 0 | 55 | 37 | 23 | 10 | 0 | 736 |
| Mac CPU | 86/86 | 719 | 48 | 0 | 57 | 41 | 23 | 4 | 0 | 737 |
| Mac Metal | 86/86 | 721 | 51 | 0 | 55 | 41 | 23 | 4 | 0 | 739 |

An omission takes precedence over image error. The RGB column includes omitted jobs whose measured pixels met the threshold. Those jobs remain outside the pass count.

## Selected linear Combined errors

| Scene | Linux CPU before | Linux CPU | CUDA | Mac CPU | Metal | Linux CPU limit |
|---|---:|---:|---:|---:|---:|---:|
| `area_light` | 0.66201 | 0.04224 | 0.04393 | 0.04224 | 0.04417 | 0.14251 |
| `attribute_quaternion` | 0.16252 | 0.00408 | 0.00387 | 0.00408 | 0.00387 | 0.05981 |
| `attribute_volume_element_mesh` | 0.26415 | 0.00544 | 0.00526 | 0.00544 | 0.00526 | 0.07283 |
| `ggx_low_roughness` | 0.21042 | 0.00233 | 0.00391 | 0.00229 | 0.00389 | 0.14039 |
| `render_passes_normal` | 0.00516 | 0.00516 | 0.00506 | 0.00515 | 0.00513 | 0.05108 |
| `all_light_types_in_volume` | 9.24464 | 9.25814 | 12.01632 | 9.25795 | 11.92255 | 0.15298 |
| `light_path_is_camera_ray` | 0.72352 | 0.72242 | 0.67802 | 0.72242 | 0.65169 | 0.35169 |
| `sky_single_default` | 133.20675 | 133.20675 | 162.53256 | 133.20675 | 162.53213 | 0.46912 |

## Replays

- Linux CPU recorded 9 error → error, 3 fail → fail.
- Linux CUDA recorded 10 error → error, 3 fail → fail.
- Mac CPU recorded 4 error → omission, 3 fail → fail.
- Mac Metal recorded 4 error → omission, 3 fail → fail.

Across all four, 55 image failures, 37 omissions, 23 unsupported jobs and four errors were common to the same scene IDs.

Two process interruptions broke the first CUDA run into fragments. The
first 641 completed inputs were recovered from four partial matrices and
eight batch reports. Four new shards ran the other 203 inputs on the
same binary. The ledger generator's `--fragments` option allows individual
reports to be incomplete while still requiring exactly 3,376 unique rows.
A clean run can omit this option. All 39 replay rows are separate.

On Linux, eight Bevel UV captures changed by up to 5.96 × 10⁻⁸, and a
system brush library lay outside the capture root for `image_mapping_udim`.
The CUDA launch for `image_mipmap_large_tex` ran out of memory. All ten
CUDA errors repeated. The four Mac errors per backend were also UV replay
differences. Those eight retries reached comparison but still had omissions.

The later [integrated comparison](render-job-results.md) has its own
source revision, ledger and Linux ingestion setup.

## What ran

The [per-scene ledger](../results/quality/render-jobs-f124fce.csv) covers revision
`f124fce3cf34d405d9938c648f328438df43619b` on all four backends. The scene
manifests and scoring parameters were unchanged. The earlier branch base and
main pointed at the same commit, `870cab0`, when the PR was retargeted.
The ledger compares with the 595e210 scene table after overlaying both
[material compiler ledgers](material-compiler-results.md). That yields
666 shared passes from targeted demonstrations. It was not a fresh #64 sweep.

Each host used Blender 5.3 build `02f0899d78e3`. The comparison used 64 px
on the long edge, 32 samples, depth 9 and seed 237. Each enabled view layer
and stereo eye has its own linear RGB comparison. Every Combined pass must
meet RMSE ≤ 0.02 + 0.20 × reference RMS. Warnings can still prevent a pass.
The ledger includes the individual outputs when a job has several, and the
main metric is the largest normalized error. The 86 required scenes are
a subset of the 844. The tests do not establish that every authored pass,
compositor effect or AOV is present.

See [render jobs](render-jobs.md) for limitations. In particular, a
recognized OSL model is rendered by Cycles from a trusted reference
template. Arbitrary OSL source and supplied bytecode are never used as
reference code. The reference shares the static reduction, so these rows
cannot detect every parser mistake. Bake comparisons use fresh Cycles bake
targets. The normal-map seam treatment and margin extension are approximate.

## Reproduction

Use the current ledger tool with reports from the repository snapshot above with the pinned cache and Blender build.
On Linux build with `make build/br` and
`NVCCFLAGS='-arch=sm_120 -Xptxas=-O0' make build/br-cuda`. On the M4 use
`make build/br build/br-metal`. The GPU jobs use the shared project queue.
Automatic routing with `./br test --backend cpu --verbose` found no active
workers on the Omarchy controller. As in #64, the local Python routing shim
set `platform.node()` to `local-renderer` and `platform.release()` to
`7.3.10` on Linux. Only the controller detection and reported host label
were overridden. PC1–5 remained paused. Mac jobs ran via SSH in an isolated
checkout. Both hosts used this ingestion-only wrapper through
`BR_INGEST_BLENDER`.

```sh
#!/bin/sh
exec blender -t 1 --debug-depsgraph-no-threads "$@"
```

Run the following from the checkout on each host. Set
`BR_TEST_BACKENDS=cpu` with 5 shards and `BR_TEST_BACKENDS=cuda` with 4
shards on Linux, then `BR_TEST_BACKENDS=cpu,metal` with 4 shards on the Mac.
The script passes each ID exactly once per backend. Matrix reports remain
authoritative when the runner exits nonzero for ingestion or device errors.

```python
import concurrent.futures, os, pathlib, subprocess, sys
ids = pathlib.Path("corpus/broad.txt").read_text().splitlines()
assert len(ids) == len(set(ids)) == 844
n = 5 if os.environ["BR_TEST_BACKENDS"] == "cpu" else 4
def run(i):
    with open(f"build/{os.environ['BR_TEST_BACKENDS']}-{i}.log", "w") as log:
        return subprocess.call([sys.executable, "tools/scene_tests.py",
                                "--offline", "--verbose", *ids[i::n]],
                               stdout=log, stderr=subprocess.STDOUT)
with concurrent.futures.ThreadPoolExecutor(n) as pool:
    print(list(pool.map(run, range(n))))
```

Use the dashboard paths in those logs to collect each shard's `report.json`.
Repeat the same command on each group with just the error, timeout and
skipped IDs plus `blender/texture/sky_single_default`,
`blender/light/all_light_types_in_volume` and
`blender/integrator/light_path_is_camera_ray`. The replay columns keep
these second outcomes separate. The `exact_replay` columns refer to
evaluated ingestion, which the runner requires outside its original set.
The baseline CSV is a local artifact of the original 595e210 validation.
The distributed ledger retains the overlaid status, detail and available
metrics, so the gains and losses can be counted without that artifact.

```sh
python3 tools/render_ledger.py "$BASELINE/scenes.csv" render-jobs.csv \
  --revision f124fce3cf34d405d9938c648f328438df43619b \
  --linux linux/*/report.json --mac mac/*/report.json \
  --linux-replay linux-retry/*/report.json --mac-replay mac-retry/*/report.json
```

## Other checks

All four passed 27 correctness controls, 126 black-box cases at seed 595210,
the Blender-free camera-film cases, live depth and normal at seeds 37 and
595210, and generated [render jobs](../tests/render_jobs.py) at seeds 595210
and 646415. Linux CPU also passed exporter regression, parity exports, Sun,
Sun visibility, camera film, shader closures, rectangle light parity, Cycles
sampling, shader exports, shader domains, live correctness and live Cycles.

Two diagnostic checks failed during the preceding trial and also on the
870cab0 exporter. The mapped-sky test expects a warning for a Window-driven
Preetham sky. Four synthetic Principled cases expect warnings for Box
projection links. The graph exporter already handles these paths without
the expected diagnostics. Both checks are retained. The rectangle-light
fixture now imports its host-only helper outside Blender, and the shader
export check passes with the public base-color binding preserved.
