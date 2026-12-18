# br

## Current priority

Match Blender Cycles feature for feature, and prove it with extensive black-box behavior tests.

- Close the largest gaps between a Blender scene rendered in Cycles and the same scene exported and rendered by br. See `docs/parity.md`.
- Test only what a user can observe: the public CLI and its exit status and diagnostics, the Blender exporter's output and warnings, and the rendered linear images. Use property, fuzz and regression tests, with seeds and saved replays that reproduce a failure. See `docs/blackbox.md`.
- Do not add tests of internal functions, data structures or implementation details. Keep existing checks; do not delete them.
- `make test` runs `tests/blackbox.py` and `tests/camera_shift.py` on `build/br`. Run `make blackbox-extended` for longer generated cases, and `make blackbox-cuda` or `make blackbox-metal` for a GPU backend.
- All performance research is stopped. Do not start benchmarks, profiling or speedups. Performance work may resume only when the user asks for it.

## Deferred goals

These goals are paused until the user resumes performance work. They are kept for reference.

**What is the minimum amount of new information we must compute to produce a physically correct image?**

Match Blender Cycles quality headlessly on Apple Metal and NVIDIA GPUs in a fraction of the time. Preserve externally observable correctness.

## Requests

Add requests for anything that would improve the project to `REQUESTS.md`. One actionable request per line.
