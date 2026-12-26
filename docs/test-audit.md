# Test audit at `6457b1f`

From 26 November through 26 December 2026, 105 of 140 PR checks finished.
Seven failed on the first attempt. Four failed formatting, two exposed stale fixtures
or expectations, and [one cold download](https://github.com/noxaur/br/actions/runs/50948727444/attempts/1)
failed with HTTP 403 and passed on an unchanged retry. That puts confirmed infrastructure
failures at 1/105 (0.95%). None of the 35 cancelled runs had a failed step.

All [ten repetitions of the PR suite](https://github.com/noxaur/br/actions/runs/51972127538)
passed. Median test time including the terminal smoke check was 22m07s.
Median job time was 22m35s, ranging from 17m20s to 31m40s. Each run skipped 24
Blender-dependent stages. The catalog indexed 842 Blender files without live rendering.
The repetitions provide no flake estimate for live Blender, CUDA or Metal runs.

## Good tests

These cases exposed errors in PRs or local development, failed on earlier revisions,
or detected deliberately introduced faults. The evidence column distinguishes the
failures. Keep the behavior covered when changing a fixture or combining tests.
Paths are relative to `tests/`.

| Cases | Evidence |
| --- | --- |
| `workflow/test_workflow_workers.py`, default fleet run | [PR #57](https://github.com/noxaur/br/actions/runs/50437387528/job/155625285087) caught the missing reverse-corpus command in the simulated checkout. Fixed in `24ad9e1`. |
| `test_cycles_correctness.py`, both audit exit-status tests | [PR #63](https://github.com/noxaur/br/actions/runs/50457517302/job/155689386511) exposed stale bokeh and spot expectations. Missing measurements and measured mismatches need distinct diagnostics. See `e981c53`. |
| `cli_args.py` | Seed 37 found valid flag orders rejected and unsafe handling of input and output aliases. See `caa0acc`. |
| `split_cli.py` and `split_sequence.py` | The old CLI failed range, equality and output-preservation checks. See `da50c7e` and `ff9cc14`. |
| `glass_parity.py` and `glass_paths.py` | All 14 parity cases failed against `128cb5f` with passing controls. Critical angles and refraction also have path checks. |
| `cycles_live.py` and `blend_features.py` | Seeds 237 and 361 exposed glass differentials, water, sediment and generated-coordinate errors. Export checks caught adaptive subdivision depth errors. |
| `cycles_correctness.py` | Seed 4409 measured 10285.97 against 10915.98 for `ggx-peak-0.03`. |
| `media.py`, `medium_fields.py` and `volume_exports.py` | CUDA overflow affected 84 pixels. Angular comparisons exposed a Mie diameter boundary. Nine volume-only cases failed against the previous exporter in the check introduced by `f654c18`. |
| `principled.py`, `properties.py` and `slices.py` | Negative controls caught incorrect furnace energy, roughness and direct lighting, injected gain and offset errors, and faulty sample slicing. |
| `tui_smoke.py` | Local runs missed the completion message in the terminal. |
| `corpus_farm.py` and `scene_tests.py` | Worker results, batch ownership and interrupted runs exposed problems keeping reports and files together in PR #48. |
| `workflow/test_job_cache.py`, concurrent build and waiter after empty scan | A stale Btrfs directory scan allowed duplicate builds. See `f51bc0c`. |
| `workflow/test_workflow_workers.py`, declared roles and shared wake window | The real host leaked into simulations and a probe close race masked the wake timeout. See `de6e6c0`. |
| `workflow/test_check.py`, noisy failure and empty NVCC, plus `workflow/test_cuda_build_errors.py`, nonstandard cudart | A fixture ran the real build tool. CUDA checks cover lost diagnostics and toolkit paths containing spaces. See `de6e6c0` and `d451071`. |
| `workflow/test_job_reverse.py` and `workflow/test_job_transport.py`, timeout phase, message and older revisions | The bridge hid the timeout reason before `4f4cce8`. Pinned revisions can predate the worker script. |

## Decisions

The inventory counted 475 named Python methods, 41 Rust tests and 190 Python script
or helper families. A family can generate many cases. Of those 706 entries, 36 were
flagged above, 651 kept, 11 trimmed and eight named methods removed or consolidated.

Two of the 651 kept tests also caught a problem during this change. In
`workflow/test_job_worker.py`, grouped lights and stopped CUDA renders both picked up the
CPU build's deliberately invalid `NVCC`. The simulated CUDA workers now use their own tools.

- Two no-worker cases now share the declared-role check. The required CPU build uses
  an invalid `NVCC` instead of compiling another binary just for that assertion.
- Dropped a test of a fake PATH builder, a live host result-shape check, two checks of
  private archive contents or omissions, and a CUDA run against a hardcoded old revision.
- Seven worker scenarios now avoid unrelated fixtures, backends or repeated assertions.
  Three Rust tests check sampled points, density and energy without duplicating storage
  details or the sampling formula.
- The 348 default clamp render cases use 294 distinct exports. Each runs at two seeds,
  saving 108 launches while retaining all comparisons and the separate grammar cases.
