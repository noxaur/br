# br

## Current priority

Match Blender Cycles feature for feature, and prove it with extensive black-box behavior tests.

- Close the largest gaps between a Blender scene rendered in Cycles and the same scene exported and rendered by br. See `docs/parity.md`.
- Test only what a user can observe: the public CLI and its exit status and diagnostics, the Blender exporter's output and warnings, and the rendered linear images. Use property, fuzz and regression tests, with seeds and saved replays that reproduce a failure. See `docs/blackbox.md`.
- Do not add tests of internal functions, data structures or implementation details. Keep existing checks; do not delete them.
- Run `./br test` or `make test` to distribute checks and public scenes across available local backends and workers. Use `./br test --backend cpu|metal|cuda` to restrict the run. See `docs/testing.md`.
- For long runs use `./br test start`, then `./br test status RUN`, `./br test watch RUN` or `./br test failures RUN --json`. Use `watch` to wait for completion instead of sleeping between status checks. Group names after one flag, e.g. `./br test status RUN -b cuda -s area_light light_falloff`. Use `./br test workers` for remote queues and `./br test workflow` for isolated workflow checks.
- All performance research is stopped. Do not start benchmarks, profiling or speedups. Performance work may resume only when the user asks for it.

## Deferred goals

These goals are paused until the user resumes performance work. They are kept for reference.

**What is the minimum amount of new information we must compute to produce a physically correct image?**

Match Blender Cycles quality headlessly on Apple Metal and NVIDIA GPUs in a fraction of the time. Preserve externally observable correctness.

## Requests

Add requests for anything that would improve the project to `REQUESTS.md`. One actionable request per line.
