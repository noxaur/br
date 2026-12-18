# Testing

`make test` builds and checks local backends, then dispatches affected public fixtures to configured workers.
Omarchy acts as controller only. Missing Blender, NumPy or hardware can skip checks. Use `make check` for strict prerequisites.

- [Black-box checks and replay](blackbox.md) cover CLI behavior.
- [Workflow tests](../tests/workflow/) cover job dispatch and recovery.
- [Corpus runs](corpus.md) stay local unless `--farm` sends pinned public scenes to workers.
- `make ingestion` covers [scene packages](ingestion.md): capture, replay, refusals and seeded corruption.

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
