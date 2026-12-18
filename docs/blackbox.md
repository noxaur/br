# Public renderer contracts

Test the CLI, diagnostics, exported records and linear pixels. For rejected inputs check exit status and absence of output.
Use independent references or invariants that would reject a plausible wrong renderer. Keep a negative control.

```sh
make blackbox-extended
python3 tests/blackbox.py build/br --only texture-lookup --extended --seed 61217
make blackbox-replay REPLAY=build/blackbox-failures/NAME/failure.json
```

## Failure records

Keep the seed, exact command, device, input and reference with the failure under `build/blackbox-failures/`.
Replay before editing, then check a held-out seed. Separate sampling noise from systematic error before adjusting a tolerance.
See the [runner](../tests/blackbox.py) and [backend checks](testing.md).
