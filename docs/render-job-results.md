# Render job validation

**758 of 844** scenes passed on all four backends against a target of 750. The full run gained 92 shared passes and lost 0 of the 666 previously demonstrated shared passes.

| Backend | Required | Pass | Gained | Lost | Above limit | Omission | Unsupported | Error | Timeout | RGB within limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linux CPU | 86/86 | 761 | 91 | 0 | 47 | 18 | 17 | 1 | 0 | 773 |
| CUDA | 86/86 | 761 | 94 | 0 | 46 | 18 | 17 | 2 | 0 | 773 |
| Mac CPU | 86/86 | 760 | 89 | 0 | 46 | 17 | 17 | 4 | 0 | 771 |
| Metal | 86/86 | 761 | 91 | 0 | 45 | 17 | 17 | 4 | 0 | 772 |

An omission takes precedence over image error. The RGB column includes omitted jobs whose measured pixels met the threshold. Those jobs remain outside the pass count.

## Selected linear Combined errors

| Scene | Linux CPU before | Linux CPU | CUDA | Mac CPU | Metal | Linux CPU limit |
|---|---:|---:|---:|---:|---:|---:|
| `area_light` | 0.66201 | 0.04224 | 0.04393 | 0.04224 | 0.04417 | 0.14251 |
| `attribute_quaternion` | 0.16252 | 0.00408 | 0.00387 | 0.00408 | 0.00387 | 0.05981 |
| `attribute_volume_element_mesh` | 0.26415 | 0.00544 | 0.00526 | 0.00544 | 0.00526 | 0.07283 |
| `ggx_low_roughness` | 0.21042 | 0.00233 | 0.00391 | 0.00229 | 0.00389 | 0.14039 |
| `render_passes_normal` | 0.00516 | 0.00417 | 0.00419 | 0.00416 | 0.00416 | 0.05108 |
| `all_light_types_in_volume` | 9.24464 | 9.25814 | 12.01632 | 9.25795 | 11.92255 | 0.15298 |
| `light_path_is_camera_ray` | 0.72352 | 0.72242 | 0.67802 | 0.72242 | 0.65169 | 0.35169 |
| `sky_single_default` | 133.20675 | 0.02834 | 0.03098 | 0.02834 | 0.03373 | 0.46912 |
| `denoise_passes_specular` | 0.05780 | 0.00806 | 0.00834 | 0.00805 | 0.00827 | 0.04736 |
| `image_mipmap_area_light` | 1.39065 | 0.03603 | 0.03580 | 0.03603 | 0.03525 | 0.29458 |
| `camera_in_volume_simple` | 0.00285 | 0.00285 | 0.00282 | 0.00285 | 0.00282 | 0.02623 |
| `camera_in_volume_nested` | 0.00416 | 0.00416 | 0.00409 | 0.00416 | 0.00411 | 0.02957 |
| `light_path_ray_depth` | 0.79257 | 0.79258 | 0.21291 | 0.79258 | 0.64223 | 0.12256 |
| `image_mipmap_world_sun` | 8.43124 | 7.87554 | 8.28762 | 7.87554 | 7.86732 | 0.13630 |

## Replays

- Linux CPU recorded 1 error → error, 2 fail → fail, 1 pass → pass.
- CUDA recorded 2 error → error, 2 fail → fail, 1 pass → pass.
- Mac CPU recorded 2 error → omission, 2 error → pass, 2 fail → fail, 1 pass → pass.
- Metal recorded 2 error → omission, 2 error → pass, 2 fail → fail, 1 pass → pass.

## Residual gaps

Of the 86 IDs without a shared pass, 45 exceeded the image limit on all
four backends, 16 had omissions on all four and 17 were unsupported
everywhere. The remaining eight had different outcomes by backend.

- `mesh_light` passed on both GPUs and failed on both CPUs. `points_volume`
  passed on Mac CPU and Metal and failed on Linux CPU and CUDA.
- `image_mapping_udim` referenced Blender's system sculpt brush library
  outside the capture root on Linux. The error repeated. Both Mac results
  had omissions. CUDA ran out of memory on `image_mipmap_large_tex`
  twice. Its other three results passed.
- On each Mac backend, the original Blender Bevel UV snapshots differed
  for four texture coordinate jobs. Camera and Object With Reference
  passed on retry. Normal and UV retained omissions. All four original
  ingestion errors remain in the totals.

The largest shared errors include the volume with all light types,
the world sun mipmap and ray depth. The unsupported group includes
camera-free jobs without a well-defined bake, procedural bevel normals
and native LuxCore descriptions. Untrusted scripts remain disabled.
Two older diagnostic checks for mapped sky and Principled Box links
still expect warnings where the exporter produces shaders. The failures
also reproduced on the #64 base. Those checks remain in place.

## Reproducing the integrated run

The [scene ledger](../results/quality/render-jobs-7b938bb.csv) uses
`7b938bb04a17215ff07d4a04e0ec161ae52f5813`. The 595e210 input table
is overlaid with both [material compiler ledgers](material-compiler-results.md)
before calculating gains and losses. The resulting 666 shared passes were
demonstrated by earlier targeted runs. No targeted result replaces a sweep
row. Each backend must pass independently for a scene to count as shared.

All comparisons use the pinned Blender 5.3 build `02f0899d78e3`, 64 px on
the long edge, 32 samples, depth 9 and seed 237. The Cycles reference uses
eight bounces. A linear Combined image must meet RMSE ≤ 0.02 + 0.20 ×
reference RMS. The controlling output has the highest error divided by its
limit. An omission can prevent a pass even when the image meets the limit.
See [render jobs](render-jobs.md) for camera, pass, OSL and bake limits.
In particular, the trusted OSL reference and the candidate share a static
recognizer, and the sweep does not compare every auxiliary pass.

The [first complete run](render-job-first-run.md) reached 717 shared
passes. The [interim run](render-job-interim.md) and the [interrupted
attempt](render-job-interrupted.md) each have separate ledgers. This
comparison uses the entire Linux CPU sweep from the latter attempt, a
new complete CUDA sweep with the first run's build settings, and full
Mac repeats with the original binaries. No individual rows were selected
from the two attempts. The repeat matters because the first Mac capture
lost a prior pass to nondeterministic Bevel UV evaluation, and the first
CUDA binary timed out even on a required volume job.

Linux CPU gained 40 former omissions, 31 unsupported jobs, 14 image
failures and six errors. It retained all 670 earlier individual passes.

## Public controls

All four backends passed 27 correctness controls, 126 black-box cases at
seed 595210, 99 live Cycles sample subsets at seed 646415 and the default
depth and normal check at seed 37. Both CPUs also passed the independent
depth and normal seed 595210. Both GPUs failed it at one pixel. The
[saved replay](../tests/transparent_normal_replay.json) shows the difference
between independent and matched seeds. The matched-seed check passed on
all four backends. The failed check remains outside the corpus counts.

The generated render jobs, camera film, medium fields and geometry tests
passed on all four at seeds 595210 and 646415. The CUDA strict light
visibility and bounce-limit checks passed, as did the shutter tests.
Use each built executable in place of `$BR`. Tests against live Blender
require the pinned build on PATH.

```sh
python3 tests/cycles_correctness.py "$BR"
python3 tests/blackbox.py "$BR" --seed 595210
python3 tests/cycles_sampling.py "$BR" --seed 646415
python3 tests/cycles_passes.py "$BR" --seed 37
python3 tests/cycles_passes.py "$BR" --seed 595210
for seed in 595210 646415; do
  python3 tests/render_jobs.py "$BR" --seed "$seed"
  for test in camera_film medium_fields geometry_assets; do
    python3 "tests/$test.py" "$BR" --seed "$seed" --blender none
  done
done
python3 tests/cycles_live.py build/br-cuda --only cast-shadow-off --only light-max-bounces --strict
python3 tests/shutter.py build/br-cuda --seed 595210
```

## Build and run

Build with `make build/br`, `NVCCFLAGS='-arch=sm_120 -Xptxas=-O0' make build/br-cuda`
on the RTX 5060 and `make build/br build/br-metal` on the Mac. Each host
verified the source manifest before rendering. As in #64, no active farm
worker was available to the Omarchy controller. Local Linux runs used
a Python routing shim setting `platform.node()` to `local-renderer` and
`platform.release()` to `7.3.10`. This changes the controller role and
reported host label. The local binaries still execute their named backends.
GPU renders use the project queues. PC1–5 stayed paused.

On Linux, build the [ingestion replay allocator](corpus.md) with
`cc -shared -fPIC -o build/slabs.so tools/blender/replay_alloc.c`.
Set `BR_INGEST_BLENDER` to the absolute path of this executable wrapper
in `build/`. It applies only to ingestion. The Mac uses the same serial
options without the preload and with its own Blender executable.

```sh
#!/bin/sh
export LD_PRELOAD="$(dirname "$0")/slabs.so:/usr/lib/libc.so.6"
exec /usr/bin/blender -t 1 --debug-depsgraph-no-threads "$@"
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
  --revision 7b938bb04a17215ff07d4a04e0ec161ae52f5813 \
  --linux linux/*/report.json --mac mac/*/report.json \
  --linux-replay linux-retry/*/report.json --mac-replay mac-retry/*/report.json
```

