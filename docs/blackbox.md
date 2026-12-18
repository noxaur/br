# Public renderer contracts

Test the CLI, diagnostics, exported records and linear pixels. For rejected inputs check exit status and absence of output.
Use independent references or invariants that would reject a plausible wrong renderer. Keep a negative control.

```sh
make blackbox-extended
python3 tests/blackbox.py build/br --only texture-lookup --extended --seed 61217
make blackbox-replay REPLAY=build/blackbox-failures/NAME/failure.json
```

`python3 tests/cycles_correctness.py build/br` checks closed forms of the pinned Cycles kernel and lists the [open differences](cycles-correctness.md).
`python3 tests/corpus_bias.py` checks the two-sweep bias diagnostic on seeded synthetic sweeps.

## Time limits

Each renderer call must exit within `--timeout` (60 s). The first use of a GPU kernel compiles it, which can take longer.
A call that exits within `--cold-timeout` (300 s) is repeated and must then exit within `--timeout`. A call that never exits fails either way.
The summary counts these slow first calls. `--cold-timeout 0` allows none.

## Failure records

Keep the seed, exact command, device, input and reference with the failure under `build/blackbox-failures/`.
Replay before editing, then check a held-out seed. Separate sampling noise from systematic error before adjusting a tolerance.
See the [runner](../tests/blackbox.py) and [backend checks](testing.md).
