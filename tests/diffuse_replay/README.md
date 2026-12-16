# Diffuse panel replay (validation scratch, not for main)

This tree is d9a49f1 plus two additions:

- b5b800b's unchanged `tests/panel_parity.py` and `tests/panel_parity/`, the frozen fixture.
- This directory.

Candidate commits are children of this one that change only renderer sources.

## Run

From a detached checkout or an extracted `git archive` of the commit:

```sh
bash tests/diffuse_replay/replay.sh LABEL            # results in target/diffuse-replay/LABEL/
```

**Prerequisites:**
- rustup, which installs the pinned toolchain from `rust-toolchain.toml`.
- python3 3.9 or later.
- On macOS, the Xcode command line tools for Metal. Metal compiles its shaders at run time.
- No Blender, NumPy, Cycles or network beyond the toolchain.

**What it runs, serially:**
- It builds `br` (CPU) and, on macOS, `br-gpu --features metal`, using the Makefile's target directories.
- For each backend:
  - `tests/panel_parity.py --case diffuse_panel`, the frozen anchor;
  - the held-out `panel_parity.py`, every case;
  - `dark_check.py`, every case.
  All three use master seed 1520157727.
- `study.py` then times each render process: process start to exit, including Metal setup and shader compilation.

**Settings:** see the comments in `replay.sh` for `FROZEN_CASES`, `BACKENDS`, `CONTROLS`, `STUDY` and `SPP_LIST`.

**Output:** `summary.txt` holds the exit code and wall time of each step. There are also `--report` JSON files,
logs, `env.txt` and `binaries.sha256`. No frames are kept. Report timings only as measured.

## Held-out pack

`heldout/` holds scoring files only, checked against `SHA256SUMS` before anything runs.

- `tests/panel_parity.py`, `tests/cycles_parity.py` and `tests/panel_parity/regenerate.py` are b5b800b's,
  byte for byte.
- `tests/panel_parity/scene.py` is the held-out case table.
- There are 10 diffuse-floor cases:
  - `diffuse_panel`: the anchor;
  - `near`, `far`, `tilt_p30`, `tilt_m30`, `small`, `wide`, `tall`: holdouts;
  - `occluded` and `far_occluded`: holdouts with a black half plate.
- The references are Cycles CPU, Blender 5.3.0, 4 seeds × 8192 spp, with the noise bounds from 6 seeds at 64 spp.
- The geometry is in each `CASE.br`.
- `dark.json` holds the dark and shadow masks that `dark_check.py` scores against panel_parity's energy constants.

See `PROVENANCE.md`.
