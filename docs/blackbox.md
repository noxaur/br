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

## Command lines

The renderer takes `[--grouped-lights] [--fp64-accum] [--sample-range START TOTAL] [film options] scene output
width height spp depth seed`, and on the CPU an optional thread count. The leading switches keep this order and
appear once. Film options may come in any order. A repeated switch has no further effect, and the last value of a
repeated valued option wins. Integers are ASCII digits with an optional `+` and leading zeros or blanks.
A bad integer names its operand. The output must not be the scene file under any spelling or link.
`br run` accepts its options before, between or after the seven operands, and accepts the same integers.

```sh
python3 tests/cli_args.py build/br
python3 tests/cli_args.py build/br --seed 90211 --cases 40 --only paths
python3 tests/cli_args.py build/br --front run
python3 tests/cli_args.py build/br --replay build/blackbox-failures/cli-args-FAMILY-SEED-INDEX-RANDOM/failure.json
```

The [suite](../tests/cli_args.py) generates seeded cases. It permutes options, drops operands and option values,
repeats or misplaces flags, adds invalid numbers, and uses paths with spaces, quotes and other characters.
It checks that the renderer, `./br BACKEND` and the `br run` parser agree. Equivalent command lines must
write byte-identical frames. Rejected command lines must exit nonzero with a diagnostic that contains no terminal
escape. They must leave every input unchanged and create no file. Each failure saves a `failure.json` with the
seed, the index, the case files and the exact commands. `--replay` reruns that case. `--front run` uses only the
`br run` parser, which renders nothing, so it can run on a controller.
