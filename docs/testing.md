# Testing

```sh
./br test
./br test --backend metal
./br test --plan
```

`make test` uses the same runner. Set `BACKEND=cpu`, `metal` or `cuda` to select one. An unavailable requested backend fails. The plan lists possible checks without probes, downloads or renders.

By default the runner summarizes each backend and prints occasional progress during long stages. Captured output stays plain. Set `NO_COLOR=1` to disable terminal styling. For individual checks, worker probes and scene results, use `./br test --verbose` or `make test TEST_FLAGS=--verbose`. The standalone check, worker, scene, corpus, parity and black-box runners also accept `--verbose`. Local checks share a progress summary. Other queued commands report waits after five seconds. Set `BR_QUEUE_VERBOSE=1` for immediate notices and reminders every ten seconds.

For a failure, start with the printed diagnostic and replay command. The test report directory contains a log per local step under its backend, a default worker transcript in `workers.log` and a worker failure log with the diagnostics returned by remote jobs. Standalone local failures write logs under `build/check-logs/`. Beside the scene dashboard, `batches.log` has the batch commands and output, and `report.json` has every row, comparison and available replay command. The console shows one representative scene failure and up to three failures from other stages.

Each reachable worker gets initial work on every eligible backend while fixtures last. Workers share the remaining queue. The local host runs its own checks, including [ingestion](ingestion.md) and live Cycles comparisons. Omarchy only dispatches. The [scene matrix](corpus.md) follows even if a fixture failed.

Each run writes one new folder under `build/test-runs/`. A cold run can require several hours. Missing Blender skips local live checks. Use `--strict` to require prerequisites and all scene passes.

| In the run folder | Contents |
| --- | --- |
| `summary.json` | What ran, on which backends, and what failed. |
| `workers.json`, `workers.log` | The result of each worker fixture, and the worker transcript. |
| `cpu/` and its like | A log per local step on that backend. |
| `report.json`, `index.html`, `batches.log` | The scene report, its dashboard and the batch log. |
| `blender+bsdf+diffuse.cpu-cuda/` and its like | One scene's logs, images and metadata. The name is the scene and the backends that share its Cycles reference. |

A scene that stops before Blender has rows and no folder. `python3 tools/scene_tests.py` on its own writes the scene files to a new `build/corpus/runs/matrix-*` folder.
Scenes run in batches through `tools/corpus.py`, and each scene's folder moves into the run when its batch is accepted. A batch that is interrupted or refused stays in its `build/corpus/runs/run-*` folder, and the failure names that folder. Earlier runs, including those whose rows link to `../run-*/` folders, are never changed or removed.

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

### Wake sleeping workers

Use `./br test --device NAME` to limit the remote fixtures and scene jobs to one worker.
Repeat the flag for several workers. Local checks still follow the host role. Omarchy only dispatches.
The existing `BR_WORKERS` override and `--plan` behavior still apply.

Wake is opt-in. In the private workers file, append a relay SSH alias and the backends
that justify waking that worker. For example, `west west-ssh via=wsl wake=lan-relay/cpu,cuda`
allows a CPU or CUDA suite to request wake. The renderer probe determines actual availability.
Leave the option off for workers without verified Ethernet addresses.

After a timeout, the fixture runner asks the relay to send a packet while ready workers run.
It checks readiness for up to two minutes while eligible work remains, with at most three
packets per worker. An SSH refusal or failed authentication needs investigation. A timeout
can mean a VPN failure. A relay acknowledgement confirms only a local UDP send. A worker
joins after a successful SSH and renderer probe. The scene stage probes again and can
admit late arrivals during the run.

On a dedicated always-on Linux guest, use a bridged Ethernet interface on the same LAN
as the workers. Enable guest autostart and persistent private VPN access. Install
[the relay](../tools/wake_relay.py) root-owned at `/usr/local/libexec/br-wake`. Create an
unprivileged account with a working shell, no password login, and only the controller's
dedicated public key. Prefix the key in its authorized_keys with
`restrict,command="/usr/bin/python3 -I /usr/local/libexec/br-wake"`. Restrict SSH access
to the controller over the private VPN. Pin the guest's verified SSH host key on the
controller. Do not enable VPN SSH that bypasses the forced command.

Store the relay account's private `~/.config/br/relay.json` outside the checkout.
Use the actual guest interface, connected subnet and verified physical Ethernet MACs.
The following values are examples only.

```json
{"interface":"ens18","network":"192.0.2.0/24","workers":{"west":"02:00:00:00:00:01"}}
```

Check with `ssh -T lan-relay wake west`. The only successful reply is `sent`.
For a wake test, use an idle worker with a known power state, verify wired link and
standby power, then check SSH readiness and a public fixture. On Windows, enable
magic-packet wake, shutdown wake and device wake in the wired adapter settings.
Check firmware PCIe wake and disable ErP if standby power is cut. Recheck after reboot.

### Metal cache from the December 2026 audit

Leave the regenerated Darwin `com.apple.metal` cache in place. On December 19
it received writes and the strict Metal fixture completed with the old cache
still aside. The separate `com.apple.metal.aside-parity100-20261218` directory
measured 657 MiB and its latest file modification was December 18. It can be
removed during owner-approved cleanup. Restoring it would replace newer state.
