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
`br bench` and `br tui` read `--spp`, `--depth`, `--seed`, `--runs` and both `--size` numbers with the same rule,
so `4_0`, non-ASCII digits and trailing blanks fail before anything renders (`--only tools`).

## Numeric boundaries

Each operand is checked before the scene is read. A value outside its range exits 1 with a diagnostic that names the operand and its range.

| Operand | Accepted | Rejected examples |
| --- | --- | --- |
| width, height | 1 to 16384 | `0`, `16385`, `4.0`, `4_0` |
| spp | 1 to 1000000 | `0`, `1000001`, `1e3` |
| depth | 1 to 128 (Cycles Max Bounces + 1) | `0`, `129` |
| seed | 0 to 2147483647 | `-1`, `2147483648`, `0x10` |
| `--sample-range START TOTAL` | 0 ≤ START, START + spp ≤ TOTAL ≤ 1000000 | `--sample-range 3 2` with spp 4 |

```sh
build/br scenes/room.br out.pfm 640 480 32 4 37         # every operand at an ordinary value
build/br scenes/room.br out.pfm +0640 480 032 " 4" 37   # the same frame: +, leading zeros and leading blanks
build/br scenes/room.br out.pfm 16385 480 32 4 37       # exit 1: "width must be an integer from 1 to 16384", no out.pfm
build/br scenes/room.br out.pfm 640 480 32 4 2147483648 # exit 1: "seed must be an integer from 0 to 2147483647"
```

A scene record that may appear once (`camera`, `clip_start`, `clip_end`, `pixel_aspect`, `mirror_x`,
`camera_motion`, `film_exposure`, `film_transparent`, `pass_alpha_threshold`, `transparent_glass`,
`shadow_catcher_pass`, `hit_clamp`) is refused on its second line as `line N: duplicate KIND record`.

## Texture rows

A `row_rle` may replace any ordinary row up to 65535 texels wide. Each run consists of
a four-digit hexadecimal count followed by one 24-digit RGB texel, with no separators.
Counts must be positive and sum to the declared width. Both row forms use the same
range and finite-value checks. For example, `row_rle 00023f8000000000000000000000`
represents two red texels.

A `tex NAME WIDTH HEIGHT linear|srgb` record is followed by HEIGHT rows of WIDTH texels.
A `row` contains three float32 bit patterns per texel in RGB order, each written as eight hex digits,
most significant digit first. The first row is v = 0, the bottom of the image, which is also the
order Blender stores pixels in. Texel x of row y covers u in [x, x + 1) / WIDTH and v in [y, y + 1) / HEIGHT.

```sh
# A 1 x 2 texture, red at the bottom (v = 0) and green at the top (v = 1).
python3 -c 'import struct; print("tex t 1 2 linear"); [print("row " + struct.pack(">3f", *c).hex()) for c in ((1, 0, 0), (0, 1, 0))]'
```

### Mesh query replays

```sh
python3 tests/blackbox.py build/br --only raycast --extended --seed 595211
python3 tests/blackbox.py build/br --only bevel --extended --seed 595211
python3 tests/blackbox.py build/br --only shader-query --extended --seed 595211
python3 tests/blackbox.py build/br --replay tests/raycast_replay.json
```

The ray oracle varies object identity, local visibility, maximum distance
and the returned field. The saved replay reads alpha through a local ray
on a globally hidden object. The planar bevel oracle preserves a constant
normal across the triangle seam. The rejection cases exercise malformed
flags, fields, argument types and sample counts. The live domain suite also
feeds fractional radial coordinates and Unicode string length into an
asymmetric packed IES profile and compares all linear pixels to Cycles.

### Wave minima

```sh
python3 tests/blackbox.py build/br-metal --only wave-divide --extended --seed 595211
python3 tests/blackbox.py build/br-metal --replay tests/wave_divide_replay.json
```

At the first nonzero step of a sinusoidal Wave, dividing 2⁻²⁵ by the
texture should give one. The reduced Metal failure produced 1.233497.
The property varies the period and the distance from a minimum, including
exact zero where Divide must return zero.
