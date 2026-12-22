# Render job validation

The integrated Linux CPU run passed **760 of 844**, including **86 of 86**
required scenes. It recorded 48 image failures, 18 omissions, 17 unsupported
jobs and one ingestion error. Mac CPU and Metal each passed 757 of 844,
including 86 of 86 required, with 47 image failures, 17 omissions,
17 unsupported jobs and six errors each. The superseded CUDA sweep stopped
after 11 results, ten passing. The ledger keeps all 2,543 original rows
and 22 replay outcomes. Use `--partial` with the three complete groups
and four interrupted CUDA batch reports to reproduce this interim ledger.

All six Mac ingestion failures repeated on both backends. The Bevel UVs
changed by up to 5.96 × 10⁻⁸ between Blender evaluations. The exact replay
requirement blocked comparison for `texture_coordinate_object`, a prior
pass on both Mac backends. Metal also lost `denoise_passes_specular`
at 0.04843 against 0.04736. Subsequent single-area sampling changes
reduced its targeted Metal error to 0.00827. That measurement belongs
to a later revision.

See the [first four-backend comparison](render-job-first-run.md) for the earlier 717 shared passes and its separate ledger.

## Reproducing the integrated run

The [scene ledger](../results/quality/render-jobs-2bc7da9.csv) uses
`2bc7da97516d4a32ac03f39c8d9b51ccee2cade2`. The 595e210 input table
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

Linux CPU gained 40 former omissions, 31 unsupported jobs, 13 image
failures and six errors. It retained all 670 earlier individual passes.
The remaining ingestion error, `image_mapping_udim`, repeated because
Blender referenced its system sculpt brush library outside the pinned
root. The run kept the original path check. On replay the camera-ray and
all-lights volume errors were unchanged at 0.72242 and 9.25814, against
limits of 0.35169 and 0.15298. The single-scattering sky replay passed
at 0.02682 against 0.46912.

Build with `make build/br`, `NVCCFLAGS='-arch=sm_120 -Ofc=max' make build/br-cuda`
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
  --partial --revision 2bc7da97516d4a32ac03f39c8d9b51ccee2cade2 \
  --linux linux/*/report.json --mac mac/*/report.json \
  --linux-replay linux-retry/*/report.json --mac-replay mac-retry/*/report.json
```
