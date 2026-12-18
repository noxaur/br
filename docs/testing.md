# Testing

```sh
./br test
./br test --backend metal
./br test --plan
```

`make test` uses the same runner. Set `BACKEND=cpu`, `metal` or `cuda` to select one. An unavailable requested backend fails. The plan lists possible checks without probes, downloads or renders.

By default the runner summarizes each backend and prints occasional progress during long stages. Captured output stays plain. Set `NO_COLOR=1` to disable terminal styling. For individual checks, worker probes and scene results, use `./br test --verbose` or `make test TEST_FLAGS=--verbose`. The standalone check, worker, scene, corpus, parity and black-box runners also accept `--verbose`. Local checks share a progress summary. Other queued commands report waits after five seconds. Set `BR_QUEUE_VERBOSE=1` for immediate notices and reminders every ten seconds.

For a failure, start with the printed diagnostic and replay command. The test report directory contains a log per local step under its backend, a default worker transcript in `workers.log` and a worker failure log with the diagnostics returned by remote jobs. Standalone local failures write logs under `build/check-logs/`. The scene dashboard has a sibling `batches.log` with batch commands and output. Its `report.json` includes every row, comparison and available replay command. The console shows one representative scene failure and up to three failures from other stages.

Each reachable worker gets initial work on every eligible backend while fixtures last. Workers share the remaining queue. The local host runs its own checks, including [ingestion](ingestion.md) and live Cycles comparisons. Omarchy only dispatches. The [scene matrix](corpus.md) follows even if a fixture failed.

Reports under `build/test-runs/` identify workers, unavailable hosts, results and the scene dashboard. A cold run can require several hours. Missing Blender skips local live checks. Use `--strict` to require prerequisites and all scene passes.

- [Black-box checks and replay](blackbox.md) cover CLI behavior.
- [Workflow tests](../tests/workflow/) cover job dispatch and recovery.
- `make ingestion` runs the seeded preservation, replay and corruption tests.

## Versioned parity matrix

```sh
make parity PARITY_FLAGS="--backend cpu --backend metal"
python3 tools/parity.py --backend cpu --feature transport --feature materials --offline
```

Find commands, hashes, logs and skips under `build/parity/`. Offline results cover only the Blender-free subset of the [matrix](parity-v1.json).

## Workers

```sh
python3 tools/test_workers.py --plan --verbose
python3 tools/test_workers.py --report build/parity/workers.json
./br run --device mac --backend metal --fixture glass_paths
./br queue
./br queue cancel ID
```

Worker tests can send uncommitted files from the public allowlist. Review the plan before dispatch.
Ordinary remote jobs use committed revisions. Use trusted hosts only. Keep private scenes, corpus downloads and reports outside the snapshot.
Corpus farm jobs send pinned inputs separately from the snapshot. See [what leaves this machine](corpus.md#farm).
A worker pass establishes renderer behavior against fixtures. Live export and Cycles comparisons run separately.
