# First attempt at 7b938bb

The [interrupted comparison](../results/quality/render-jobs-7b938bb-interrupted.csv)
records all 2,780 completed originals and 25 replays from the first attempt
at `7b938bb04a17215ff07d4a04e0ec161ae52f5813`. The procedure follows
[the interim run](render-job-results.md), including the CUDA build with
`NVCCFLAGS='-arch=sm_120 -Ofc=max'`. For the partial ledger, pass the
four CUDA matrix reports and the three disjoint in-progress batch reports
to `tools/render_ledger.py --partial` alongside the complete CPU and Metal
reports. The three remaining backends each completed all 844 IDs.

| Backend | Pass | Required passed | Gained | Lost | Above limit | Omission | Unsupported | Error | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linux CPU | 761 | 86 | 91 | 0 | 47 | 18 | 17 | 1 | 0 |
| CUDA, 248 results | 221 | 84 | 30 | 3 | 11 | 3 | 8 | 2 | 3 |
| Mac CPU | 758 | 86 | 88 | 1 | 46 | 16 | 17 | 7 | 0 |
| Metal | 759 | 86 | 90 | 1 | 45 | 16 | 17 | 7 | 0 |

The Linux CPU sweep retained all prior passes. The UDIM ingestion error
repeated. On both Mac backends, seven Blender Bevel UV snapshots differed
between evaluations. On replay four passed and three retained omissions.
The original ingestion failure on `texture_coordinate_object` cost one
prior pass on each. Its UVs differed in four components by up to 2.98 ×
10⁻⁸. The independent Mac repeats use the same two binaries.

CUDA timed out at 900 seconds on `camera_in_volume_simple`,
`camera_in_volume_nested` and `volume_instance`. Host memory pressure
interrupted `hair_reflection` and `instance_types`. The first two camera
cases and hair reflection were prior passes. The simple camera case
timed out again on replay. With the [first full run's CUDA build
settings](render-job-first-run.md), it passed at 0.00282 against 0.02623.
The superseded sweep stopped after 248 IDs. The independent CUDA sweep
starts from the full manifest, with no rows carried over.

## Independent normal samples

The [saved replay](../tests/transparent_normal_replay.json) contains
commands, exported scene hashes and pixel values for the extra public
depth and normal check at seed 595210. Both GPUs failed at pixel (36, 33)
at the default alpha threshold, including on retry. The normal magnitude
was 63/64 of the reference. The explicit matched-seed comparison passed
with whole-image RMSE below 0.000004. The default independent seed 37
passed. These checks are separate from the corpus scores.
