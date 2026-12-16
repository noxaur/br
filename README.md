<img src="assets/icon.svg" width="64" height="64" alt="">

# br

A headless diffuse path tracer with a Rust CPU renderer, Apple Metal compute backend and a CUDA backend tested on an RTX 5060. The first scene is an open room with a gray block, red wall and a single point light.

## Render a frame

```sh
make
./br cpu scenes/room.br build/frame.pfm 640 480 128 4 37
python3 tools/preview.py build/frame.pfm build/frame.png
```

Install Rust through rustup and run `make`. The toolchain file pins nightly-2026-12-15 for the `future` preview edition. The CPU renderer uses Rayon. The GPU targets also need a C++17 compiler and the corresponding device SDK. Cargo builds the device code through the optional `cc` build dependency. Use `make fmt` for Rust formatting while cargo-fmt lacks support for the preview edition.

The preview tool uses the Python standard library. It applies optional exposure in stops as its third argument, clips highlights and encodes sRGB. Lighting comparisons use the original linear frame.

```sh
# Apple, using runtime Metal shader compilation
make build/br-metal
./br metal scenes/room.br build/gpu.pfm 640 480 128 4 37

# NVIDIA with CUDA toolkit and compatible GPU
make cuda-preflight
make build/br-cuda
./br cuda scenes/room.br build/gpu.pfm 640 480 128 4 37
```

All executables take `scene.br output.pfm width height spp depth seed`. Width and height are 1–16384, samples per pixel 1–1000000, depth 1–128 and seed 0–2147483647. The CPU accepts an optional final thread count (1–256) and defaults to Rust’s available parallelism, or one if unknown. Timings go to stderr. Output is RGB PFM, bottom row first, little-endian float32, scale −1, with linear RGB values that can exceed one.

Depth counts shaded surfaces. Depth one evaluates direct lighting and samples the world through a diffuse bounce. Depth four also shades up to three secondary surfaces. Each sample jitters the pinhole ray, tests visibility to each point light and one sampled position on each area light, then draws cosine-weighted directions. Rectangle lights seen from Lambertian surfaces are sampled uniformly in solid angle (see [Rectangle light sampling](#rectangle-light-sampling)); other area lights are sampled uniformly over their area.

## Compute queue

Use `./br` for scheduled renders on macOS and Linux. All checkouts for the same user share one CPU slot and one GPU slot on the machine. CPU and GPU work can overlap. Metal and CUDA share the GPU slot. Direct calls to `build/br*` bypass scheduling.

```sh
./br queue                 # list waiting and running jobs
./br queue cancel ID       # use the ID from the list, or press Ctrl-C in the launcher
python3 tools/contention.py  # inspect external load
```

Interactive renders go ahead of waiting benchmarks. Within each class the oldest request runs first. Running frames finish uninterrupted. Each warmup and timed trial joins separately, so an interactive frame can run between trials. Queue waits and load checks are excluded from reported times.

Benchmarks wait when other processes use at least 20% of CPU capacity (minimum half a core) for CPU trials or 15% GPU utilization for GPU trials. Set `BR_CONTENTION_CPU` in cores or `BR_CONTENTION_GPU` in percent to tune these thresholds. Probes use Linux procfs, NVIDIA SMI, AMD sysfs, or macOS ps and ioreg. Missing probes allow work to proceed. Checks happen before launch and cannot guarantee an uncontended run. Interactive frames skip external load checks.

The launcher holds a file lock that the renderer inherits. If the launcher crashes, its running frame retains the slot until it exits. The next queue operation removes abandoned tickets. Cancellation requests require a live launcher. For isolated tests, set `BR_QUEUE_DIR` to a private local directory (mode 700) and run `python3 -m unittest discover -s tests -p 'test_*.py'`.

## Run on another device

`./br run` builds an exact commit in a private scratch tree and renders or checks it on whichever machine suits the job: this one, the Linux CUDA box (Omarchy) or the Metal Mac. Uncommitted edits are never shipped, so commit first. Success prints nothing.

```sh
./br run scenes/room.br build/frame.pfm 640 480 128 4 37       # best free device and backend
./br run --device mac --backend metal --check                    # make check-metal
./br run --device omarchy --backend cuda --fixture dense         # one named check
./br run --device mac --backend metal --fixture principled_spot  # any tests/NAME.py in the commit
./br run --commit HEAD~3 --timeout 600 --verbose scenes/room.br build/old.pfm 320 240 64 4 37
```

`--device` is `auto` (default), `local`, `omarchy`, `mac` or a worker named in the [workers file](#render-farm), and `--backend` is `auto`, `cpu`, `cuda` or `metal`. With `auto`, the launcher probes every configured device in parallel, at most 16 at a time and for at most 10 s. It prefers compatible slots with no queued jobs and less than 50% load, then shorter queues, GPUs over CPUs, the higher configured speed and lower load. Remaining ties favor local execution. Unreachable devices, and devices without `make` and `cargo`, are skipped. If the chosen device cannot be reached when the job starts, the next one is tried, up to three devices. A pinned device or backend is never replaced; if it cannot run the job, `br run` says why. `--commit` defaults to `HEAD`. `--timeout` (default 3600 s) covers probing, queue waits, the build and the render. On expiry, Ctrl-C or a dropped connection, every process the job started is stopped and the scratch tree is removed. The output frame must not exist yet; it is written only when the job succeeds.

The job takes one of three forms:

- Render arguments, as for `./br`. Scenes inside the repository come from the selected commit. For a generated scene, use a file outside the checkout with the local or Mac-initiated worker. Direct SSH needs a committed scene. The frame comes back to the given path.
- `--check` runs the backend's regression checks from that commit: `tests/inputs.py` for all backends, then `tests/cpu_boundaries.py` and `tests/metal_dense.py --cpu` on CPU, `tests/cuda_dense.py` (which also runs `tests/cuda_grouped.py`) on CUDA (after the CUDA preflight), or `tests/slices.py` and `tests/metal_dense.py` (which also runs `tests/metal_grouped.py`) on Metal. Scripts the commit does not have are skipped. None of them need Blender, NumPy or Cycles references.
- `--fixture NAME` runs `python3 tests/NAME.py` from that commit with the built renderer and no input or output file. `principled_spot` runs `tests/principled_spot.py`; `emission` is valid for any commit that contains `tests/emission.py`. `dense` is the exception and runs the backend's traversal check above. `NAME` is ASCII letters, digits and underscores, starts with a letter or underscore and has at most 64 characters. The script must be a regular file in a real `tests` directory; symlinks are refused. A bad name, or a script missing from the commit, fails before the build with an error naming the path and commit.

The Mac runs only `metal`, and `metal` runs only on the Mac. Omarchy runs `cpu`, and `cuda` when an NVIDIA GPU is present and nvcc resolves the way Cargo finds it (`NVCC_<target>`, `HOST_NVCC`, `NVCC`, then `PATH`, `/opt/cuda/bin` or `/usr/local/cuda/bin`). A set but empty override counts as missing. Set `BR_OMARCHY_HOST=user@host` to reach Omarchy over SSH from elsewhere.

Only the Mac can open SSH connections to Omarchy, so the Mac dials in and serves Metal jobs back. The Mac needs no SSH server. Run this from a trusted snapshot on the Mac and leave it running. The connected Omarchy account can execute code from submitted commits on the Mac, so use only a trusted account and trusted commits.

```sh
/opt/homebrew/bin/python3 tools/job_reverse.py connect USER@OMARCHY
```

It forwards a private socket to `~/.cache/br/mac.sock` on Omarchy (mode 0700 directory, no network port) and reconnects when SSH drops. On Omarchy, `--device mac` uses that socket when it exists. `BR_MAC_HOST=user@trustedhost` instead names a Mac that accepts SSH directly, and `BR_MAC_HOST=unix:/path/to/mac.sock` names another socket. SSH runs in batch mode with strict host keys and never prompts.

The Mac builds `build/br-metal` with Cargo. Install rustup (`brew install rustup` or rustup.rs); `rust-toolchain.toml` selects nightly-2026-12-15, and the worker also looks in `~/.cargo/bin` and Homebrew's rustup directories when a non-login shell leaves them off `PATH`. Metal compiles its shaders at run time, so the standalone `xcrun metal` compiler is not needed, and neither is Blender.

Each machine runs jobs through `tools/job_worker.py`. Every render, `--check` and `--fixture` job uses the calling checkout's worker, `tools/compute_queue.py`, `tools/contention.py`, `tools/job_cache.py` and `tools/job_fingerprint.py`, placed beside the scratch tree and never over the commit's files. The commit supplies only its source, Makefile, tests and assets, so older commits such as Metal revision `00fbeda`, and commits whose worker predates a fixture script, run unchanged. The Mac needs one restart of `job_reverse.py` from a snapshot with this support; after that, new fixture scripts need only a commit, not a restart.

On Linux, jobs prefer private scratch under `~/.cache/br/jobs` so builds and compiler temporary files can use disk space even when `/tmp` has a small quota. If that location is unavailable, jobs use the system temporary directory. Set `TMPDIR` on the worker to choose a different writable directory. Build failures report the compiler diagnostic and available exit statuses. If the worker reports a full disk or exceeded quota, check both free space and the account’s quota on the worker.

Verified jobs reuse built executables. The scratch side hashes the exact archive bytes it receives (SHA-256) and checks that the archive is the requested commit. The worker then keys the executable by that digest, the backend and the toolchain, and keeps it in a private per-user cache on the machine that runs the job (`~/.cache/br/executables`, mode 700; `BR_JOB_CACHE_DIR` moves it). The cache keeps at most 16 executables and 2 GiB, dropping the least recently used first. Cached files are read-only and checked against their SHA-256 on every use, and a hit copies one into the fresh scratch tree as the job's own private executable, so a job never runs or modifies the cached file itself. A hit skips the build, but the CUDA preflight, checks, fixtures and renders still run. Only executables are cached, never outputs or assets, and the source digest is never taken from the caller's environment. Jobs run directly with `job_worker.py` outside the transport always build. To opt out, set `BR_JOB_CACHE=0` where the worker runs: in the shell that runs `./br run` for local jobs, in the environment of the Mac's `job_reverse.py connect` process for Mac jobs, or in the environment SSH commands get on the remote account for direct SSH jobs.

`./br run --verbose` ends with `br run: cache hit on omarchy cuda` (or `miss` or `bypass`) for local, direct SSH and Mac jobs alike, so a second run of the same commit and backend shows the reuse. `bypass` means the build ran without the cache: the cache was turned off, unusable or busy, or the toolchain could not be pinned. A Mac worker started before this report says `cache unknown` until it restarts. The worker's own output never travels back on success; only this one validated word does.

```sh
python3 tools/job_worker.py probe       # JSON: backends, queued jobs per slot, CPU and GPU load fractions
python3 tools/job_worker.py run cpu 600 scenes/room.br /tmp/f.pfm 64 48 16 4 37
python3 tools/job_worker.py run metal 1800                   # --check
python3 tools/job_worker.py run cuda 900 --fixture dense
python3 tools/job_worker.py run cpu 900 --fixture principled_spot
```

Builds take the machine's CPU slot and renders and checks take the backend's slot in the shared compute queue, so `./br queue` on that machine lists them and `./br queue cancel ID` stops them. The worker exits 0 silently on success, 1 with the failing step, a build diagnostic or output tail, and a fix, 2 for usage or an unsupported backend, 124 on timeout and 130 when cancelled. When you run `job_worker.py` yourself, `BR_JOB_VERBOSE=1` lists each step and skipped script on stderr. `./br run` never passes the worker's output on, so use `./br run --verbose` for the cache result.

## Render farm

`br run` can spread work over a fixed list of trusted machines: the built-in devices plus workers you name in one file. There is no service, database or discovery. Each run probes the listed machines over SSH, then either picks one (as above) or, with `--split N`, gives one expensive frame to all of them.

```sh
# ~/.config/br/workers (or the file BR_WORKERS names); chmod 600
# NAME      DESTINATION   [speed=X] [via=wsl[:DISTRO]]
render-pc1  render-pc1    speed=2.0 via=wsl
render-pc2  render-pc2    speed=2.0 via=wsl
render-pc3  render-pc3    speed=1.6 via=wsl
render-pc4  render-pc4    speed=1.6 via=wsl
render-pc5  render-pc5    speed=1.6 via=wsl
omarchy     builtin       speed=1.0
```

- `NAME` becomes a `--device` value: lower-case letters, digits, `-` and `_`, starting with a letter. `auto`, `local`, `omarchy` and `mac` are reserved. A built-in device may appear with the destination `builtin`, which only sets its speed.
- `DESTINATION` is an SSH destination or an `~/.ssh/config` alias. SSH uses the same settings as `BR_OMARCHY_HOST`: batch mode, strict host keys, no agent or X11 forwarding. Add each host key to `known_hosts` yourself first. Every listed worker can run code from the commits you send, so list only machines and accounts you trust.
- `speed` (default 1) is relative throughput. Among free slots of the same kind (GPU or CPU), the fastest wins.
- `via=wsl` reaches Linux inside WSL2 through the Windows OpenSSH server, whether its default shell is cmd.exe or PowerShell. The job runs as `wsl.exe -e /usr/bin/python3` in the default distribution, or in `DISTRO` with `via=wsl:DISTRO`. Its code arrives on standard input, so it stays clear of the Windows command-line length limit.

The file must be a regular file you own and that group and others cannot write. A malformed line fails the run with exit status 2 and names the line. `BR_WORKERS=` (empty) ignores the file.

### Split one render

```sh
./br run --split 8 scenes/room.br build/frame.pfm 1920 1080 4096 4 37
./br run --split 8 --backend cuda scenes/room.br build/frame.pfm 1920 1080 4096 4 37  # CUDA workers only
```

`--split N` (1–1024, at most spp) renders N full-frame parts with disjoint sample budgets and seeds and merges them:

- Part k (0 ≤ k < N) renders spp_k = ⌊spp / N⌋ samples, plus one when k < spp mod N. Its seed is (seed + k · 2654435761) mod 2³¹. Part 0 keeps the requested seed, and no two parts share one.
- The frame is Σ spp_k · part_k / spp per channel, summed in double precision in part order and rounded once to float32. Every sample counts once with weight 1/spp. `--split 1` writes the same bytes as an unsplit render.
- The plan depends only on spp, seed and N, not on which workers ran which parts. A repeat with the same backend and devices therefore writes the same bytes.

Each part is one ordinary `br run` job, with its build, cache, compute queue, timeout and cancellation. The parts go to every free reachable slot, one per machine and each on its best backend. When any free GPU slot exists, CPU slots are skipped. When every slot is busy, all parts go to the best busy slot. A pinned `--device` or `--backend` holds for every part. `--grouped-lights` and `--fp64-accum` pass to every part and every retry.

Workers pull parts from a shared queue, so faster machines take more. Failures and stragglers are handled as follows:

- A failed or dropped part goes back to the queue for another worker.
- A worker that fails twice in a row is dropped.
- Once the queue is empty, the fastest idle worker starts a second copy of any part that has run more than 1.5 times the median part time (and at least 1 s). The first copy to finish is used and the other is stopped.
- The run fails if one part fails on three workers, if every worker is dropped, or at `--timeout`.

Parts land in a private directory next to the output. Each part is folded into one double-precision sum, in part order, as soon as it and every earlier part are done, and its file is then deleted. Memory therefore holds the sum and one part frame, whatever N is. The merged frame is linked into place only on success, and never over an existing file. Width, height, spp, depth and seed are checked against the renderers' limits before anything is probed or planned, so an out-of-range seed fails with exit status 2 with or without `--split`. Ctrl-C or SIGTERM stops every part on every machine, removes the parts and exits with status 130. `--verbose` lists the parts, the machine each ran on, the dropped workers and the cache result.

**Splitting trades a little convergence for wall time.** Each part scrambles its own Sobol sequence, so N parts behave like N independent renders. The merged frame is unbiased, but at the same total spp it is noisier than one render. On the CPU, the room at 160×120, depth 4 and 256 spp (two seeds against an 8192-spp reference) gave these RMSE ratios against an unsplit render. Image means matched the reference to 0.01%.

| N | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| RMSE ratio | 1.00 | 1.08 | 1.20 | 1.35 | 1.48 |

Use roughly one or two parts per worker, and spend the time saved on more samples.

On five CUDA GPUs, the penalty shrank as spp grew, and splitting paid off once a frame took more than about 15 s on one GPU. The GPUs were two RTX 5080, two RTX 5070 Ti over WSL2 and one RTX 5060. The workload was the room at 960×540, depth 4, with three seeds each. It was scored against two independent 1M-spp references; the error between them was subtracted. Times are whole `br run` wall time, with probes, transfers and cached builds. The single GPU was the fastest one, pinned.

| Single RTX 5080 | RMSE | `--split 5` at matched RMSE | `--split 10` at matched RMSE |
|---|---|---|---|
| 4096 spp, 5.8 s | 0.000448 | 1.16× spp, 7.4 s (0.79×) | 1.27× spp, 9.4 s (0.62×) |
| 16384 spp, 14.7 s | 0.000221 | 1.10× spp, 13.1 s (1.13×) | 1.16× spp, 12.5 s (1.17×) |
| 65536 spp, 50.8 s | 0.000110 | 1.02× spp, 34.1 s (1.49×) | 1.03× spp, 23.7 s (2.15×) |

Each split costs about 3–8 s of fixed overhead for probing five hosts and moving frames. The first run of a new commit also builds once on each worker, which took 40–50 s.

### Split along one sample sequence

```sh
./br run --split-sequence 5 --backend cuda scenes/room.br build/frame.pfm 1920 1080 4096 4 37
```

`--split-sequence N` is opt-in and cannot be combined with `--split`. It uses the same budgets spp_k, the same scheduling, retries, straggler copies and merge, but every part keeps the requested seed and renders a consecutive range of the unsplit render's sample indices: part k starts at start_k = spp_0 + … + spp_(k−1), so the ranges tile [0, spp) exactly once, uneven budgets included. A retry or straggler copy of a part renders the same range. Each part is sent as

```text
[--grouped-lights] [--fp64-accum] --sample-range START TOTAL scene.br part.pfm width height COUNT depth SEED
```

with TOTAL the full spp and SEED the original seed. `--split-sequence 1` sends one part with `--sample-range 0 spp`. Every worker and renderer that takes a part must understand `--sample-range`. One that does not fails the part, which is retried elsewhere and fails the run as usual; the part is never sent as an ordinary render. A Mac worker needs a `tools/job_reverse.py connect` restarted from a snapshot with this support for this mode only; `--split` and unsplit runs need no restart.

### Windows workers (WSL2 CUDA over SSH)

These steps set up one Windows PC with an NVIDIA GPU. They match render-pc1 through render-pc4, which run Windows 11 with the built-in OpenSSH server and Ubuntu 24.04 in WSL2.

1. Windows: install the current NVIDIA driver. Do not install a Linux driver in WSL. Enable the OpenSSH server and authorize the controller's public key. Administrators use `C:\ProgramData\ssh\administrators_authorized_keys`.
2. Windows, as an administrator: `wsl --install -d Ubuntu-24.04`, then reboot if asked. `nvidia-smi` must work inside WSL; it lives in `/usr/lib/wsl/lib`, which the job adds to `PATH`.
3. WSL, as root: install the build tools and the WSL-Ubuntu CUDA toolkit. RTX 50-series GPUs need CUDA 12.8 or later.
   ```sh
   apt-get install -y build-essential make curl ca-certificates python3
   curl -fsSLO https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
   dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update && apt-get install -y cuda-toolkit-12-9
   ```
4. WSL, as the default user: install rustup and the pinned toolchain. The worker finds `~/.cargo/bin` and `/usr/local/cuda/bin` without a login shell.
   ```sh
   curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
   ~/.cargo/bin/rustup toolchain install nightly-2026-12-15 --profile minimal --component rustfmt,clippy
   ```
5. Controller: pin the host key, for example by connecting once and checking its fingerprint. Then add the PC to the workers file with `via=wsl`. `./br run --verbose --device render-pc1 --backend cuda --check` builds, runs the CUDA preflight and checks it.

Steps 3 and 4 also work remotely, with no WSL login: `ssh render-pcN 'wsl.exe -u root -e bash -s' < root.sh`, then `ssh render-pcN 'wsl.exe -e bash -s' < user.sh`.

Alternatively, give WSL its own SSH server, through Tailscale inside WSL or WSL's mirrored networking. Then list it without `via`, like any Linux host. Jobs keep scratch under `~/.cache/br/jobs` and executables under `~/.cache/br/executables` inside WSL, and they use that distribution's own compute queue.

## Terminal benchmark

After building the backends you want to compare, run the Python 3 launcher from the repository root. With no scene argument it uses the bundled room.

```sh
./br bench
./br bench scenes/room.br --size 640x480 --spp 32 --depth 4 --runs 5
./br bench scenes/room.br --backend cpu
```

Each bar shows median wall time from process launch through writing a temporary PFM. Shorter is faster. Each backend gets one untimed warmup. Timed runs alternate backend order and use matching seeds starting at 37. Compilation, scene conversion and PNG preview are excluded. The benchmark removes its temporary frames on exit. Use `./br --help` for commands that save a render.

## Sampling and backend defaults

All three backends use scrambled Sobol sampling and render **exactly the requested spp**. A given seed produces different pixels from earlier releases. Regenerate stored frame hashes when upgrading. Repeating a run with the same build, device and settings is deterministic. CPU thread count does not change the frame. Floating-point precision and sampling details differ across backends, so compare linear images against a reference when switching devices.

- **CPU** builds a parallel BVH using a binned surface-area heuristic.
- **Metal** scans small scenes directly and uses a software BVH from 128 triangles. Force either path with `BR_ACCEL=linear` or `BR_ACCEL=bvh`. Small frames can split each pixel across up to 64 threads and sum partial results in a second dispatch. `BR_SLICES=1` disables splitting. Both modes use the same sample indices, with small rounding differences from the order of addition. Large jobs can hit Metal command timeouts.
- **CUDA** launches one kernel per sample. Below 96 triangles it scans directly. Larger scenes use a host-built BVH in a separate CUDA module so lazy loading skips its JIT cost on small scenes. Use `BR_CUDA_ACCEL=linear|bvh` to force traversal and `BR_CUDA_STATS=1` to print the selected path. The default build uses `nvcc -O3 -std=c++17`. Override `NVCCFLAGS` to supply target-specific compiler flags.

## Rectangle light sampling

On Lambertian (non-Principled) surfaces, the CPU, CUDA and Metal renderers sample each rectangle light uniformly in the solid angle it subtends (Ureña, Fajardo and King 2013) instead of uniformly over its area. Close, large or grazing rectangles can then light a diffuse floor with less noise at the same sample count. The estimate is f · L · cos θ · Ω. For an exactly rectangular light this is unbiased, so the expected image is that of area sampling. Exported edges are float32 and usually miss a right angle by about 1e-7. The sampler then first makes V orthogonal to U. That keeps the light's area |U × V| but samples a rectangle whose points lie within 1e-5 of |V| of the exported parallelogram, so the expected image can differ slightly from area sampling's. The difference is not bounded by that offset where an occluder's edge or the light's own edge crosses it. The sample uses the same Sobol pair as area sampling, and the shadow ray goes to the sampled point, so other dimensions of the sequence do not move.

A rectangle falls back to uniform area sampling, decided from the shading point and the light alone and never from the random numbers, when:

- the cosine between its edges exceeds 1e-5 in magnitude (exported float32 edges are within about 1e-7), or an edge is zero or non-finite;
- the shading point is not in front of the light's emitting side by more than 1e-5 times the sum of its edge lengths;
- or the solid angle it subtends is 1e-2 sr or less, or not finite (small or distant lights).

Principled surfaces, ellipses, in-scattering in media and the `--grouped-lights` estimator on CUDA and Metal keep area sampling. The GPUs evaluate the solid angle in float32 and the CPU in float64, so their noise differs slightly. Frames of Lambertian scenes with rectangle lights change at a given seed. Their expected values change only through the orthogonalization above. `tests/diffuse_panel.py` checks ten frozen diffuse-floor cases against Cycles (see [Test commands](#test-commands)).

## Grouped GPU lights

For CUDA and Metal scenes with many point, spot, rectangular or elliptical lights, try `--grouped-lights` before the scene path. Exhaustive sampling remains the default, regardless of the number of lights.

```sh
./br cuda --grouped-lights scenes/room.br build/grouped.pfm 640 480 128 4 37
./br metal --grouped-lights scenes/room.br build/metal-grouped.pfm 640 480 128 4 37
./br run --backend cuda --grouped-lights scenes/room.br build/job.pfm 640 480 128 4 37
./br run --backend metal --grouped-lights scenes/room.br build/metal-job.pfm 640 480 128 4 37
```

The flag also works directly with `build/br-cuda` and `build/br-metal`. For `br run`, select `--backend cuda` or `--backend metal` explicitly and use a commit that supports the flag on that backend. The CPU renderer, automatic backend selection, `--check` and `--fixture` reject it. Remote Metal jobs also need a Mac worker that knows the flag. A `tools/job_reverse.py connect` started from an older snapshot refuses it, so restart it on the Mac from an updated snapshot.

Both GPU backends group up to four analytic lights in scene order. For each group the renderer estimates the unoccluded contribution of every light and traces one shadow ray if any can contribute. The selection probability mixes the largest absolute RGB channel of each contribution with a 1/32 uniform share among contributors. A visible sample is weighted by the reciprocal of its probability. The selection uses a separate hash, preserving the Sobol sequence and emissive triangle sampling.

**Spend the saved time on more samples.** At a fixed sample count, grouping can increase noise. In an eight-seed RTX 5060 test on a synthetic gallery with 26 lights, grouping raised mean absolute error by 11% at 16 samples per pixel. With the scene already on the GPU, 31 grouped samples took about as long as 16 exhaustive samples and reduced that error by 10%. The gain depends on the scene and GPU.

Check glossy highlights separately. Rare bright pixels can get worse even when average error falls. In a second scene, two such pixels also appeared with exhaustive sampling at the same sample indices. Grouping raised their red values by about 2.4%.

On an Apple M4, the same gallery at 128×96 and depth 4 took a median of 51.24 ms of GPU time at 16 exhaustive samples and 22.42 ms at 16 grouped samples across four seeds. At 36 grouped samples, GPU time was 51.47 ms and mean absolute error fell 15% compared with 16 exhaustive samples. At 16 samples each, grouping raised error by 10.7%.

GPU time excludes job dispatch. A cached distributed `./br run` took about 0.78 s for either matched-time configuration in the test harness, which rendered one warm-up and three timed passes per job. Small remote jobs can spend most of their time outside the renderer.

`tests/metal_grouped.py` checks Metal the way `tests/cuda_grouped.py` checks CUDA, using the same generated scenes and limits. It also requires frames to match across `BR_ACCEL=linear` and `bvh` and requires `BR_SLICES=1` to match the split frame up to rounding.

## Double-precision CUDA accumulation

At high sample counts, or with very bright samples, a float32 running sum per pixel can lose precision or overflow to +inf before it is divided by the sample count. `--fp64-accum` keeps that sum in double on the CUDA device. It is opt-in and CUDA only; the defaults, the other flags and all shading are unchanged.

```sh
./br cuda --fp64-accum scenes/room.br build/fp64.pfm 640 480 4096 4 37
./br cuda --grouped-lights --fp64-accum scenes/room.br build/fp64-grouped.pfm 640 480 4096 4 37
./br run --backend cuda --fp64-accum scenes/room.br build/fp64-job.pfm 640 480 4096 4 37
./br run --backend cuda --fp64-accum --split-sequence 4 scenes/room.br build/fp64-split.pfm 1920 1080 4096 4 37
```

The renderer syntax is `build/br-cuda [--grouped-lights] [--fp64-accum] [--sample-range START TOTAL] scene.br out.pfm width height spp depth seed`, flags in that order and once each. Every sample still comes out of the unchanged float32 shading code. The renderer adds those float32 values into a double per channel, divides that sum by the sample count in double and rounds once to float32, so the frame is the same float32 PFM. The device accumulator grows from 12 to 24 bytes per pixel. The host frame stays 12 bytes per pixel.

The flag helps most at high spp and with bright samples, where float32 sums lose low bits or overflow although the mean fits. It cannot fix a sample that is already +inf or beyond float32 before accumulation, for example from an extremely bright light very close to a surface. Such a sample still makes its pixel +inf. It also cannot help a mean that exceeds float32. That mean becomes +inf when the result is rounded.

For `br run`, select `--backend cuda` explicitly. `auto`, `cpu` and `metal`, `--check` and `--fixture` reject the flag with exit status 2. A split sends it with every part and retry. The flag goes to the renderer literally, so a commit whose renderer predates it rejects the extra argument and the job fails, with no frame and no fallback to float32 accumulation. `tests/cuda_fp64.py` checks the renderer (`make check-cuda` runs it), and `python3 tests/cuda_fp64_cli.py WORKER SHA` checks `br run` against one trusted CUDA worker.

## Scene interchange

```sh
blender -b input.blend --python-exit-code 1 -P tools/export_blender.py -- build/input.br
python3 tools/obj.py model.obj build/model.br --world .1 .1 .1 --light 2 4 3 20 20 20
```

Use the Blender frame aspect ratio and an active perspective camera. The exporter evaluates the current frame using Blender's render settings for visibility, instances, subdivision, modifiers and curve resolution. A temporary render engine collects geometry and restores the scene settings afterward. If render evaluation is unavailable, stderr reports `render evaluation unavailable` and the exporter uses the viewport instead. Check for that warning when triangle counts, lights or silhouettes differ.

The format supports a constant background, point and spot lights and one-sided square, rectangular, disk and elliptical area lights. Blender point and spot power is divided by 4π after exposure. Spot Size and Blend mask that intensity without changing it. Area lights use the evaluated world-space dimensions, color and exposure. With Normalize off, total power scales with surface area, including the π/4 factor for disks and ellipses. The exporter warns for narrower spreads (approximated as 180°).

Surface emission is exported from an Emission shader or a Principled BSDF connected directly to the material Surface. Constant Color and Strength export as their product. An Emission Surface exports a base color of zero, so it does not reflect. A Principled Surface keeps its reflection and adds Emission Color × Emission Strength. Its Emission Strength can also be a Float Linear Map Range, with unlinked ranges, of the blue channel (Separate XYZ Z or Separate Color Blue) of the texture that drives its packed Metallic and Roughness. The exporter rejects a Map Range whose result can be negative or exceed 10¹² for blue values in [0, 1]. The squared image graph below is also supported. Other Color or Strength links, including Blackbody, warn and drop the emission. Negative or non-finite values and emitters inside Mix or Add shaders also warn and are dropped. Point clouds are not exported.

**Smooth glass** supports a Glass BSDF or a fully transmissive, nonmetallic Principled BSDF connected directly to Surface. Use constant color and IOR, closed meshes with outward winding, and the default white Principled specular tint. The exporter warns when it approximates roughness up to 0.03 as smooth or omits dispersion, thin film or volume absorption. These omissions can change the color and location of highlights.

By default the exporter ignores Cycles sample clamps and warns when glass is present and either limit is active. The default export is unchanged. To clamp, explicitly append `--sample-clamp` after the output path.

```sh
blender -b input.blend --python-exit-code 1 -P tools/export_blender.py -- build/input.br --sample-clamp
```

This reads the scene's direct and indirect limits. When either is nonzero, the exporter writes one `hit_clamp` record, which limits ray hits on lights and emitters and world escape. For lighting sampled at a surface, it also adds a `uniform` or `tree` suffix, but only for the scenes listed below, where the light selection probability has a closed form. Cycles picks one light per shading point and clamps that sample after dividing by its selection probability p. That is the same as limiting the light's unweighted contribution to p × limit. The renderer evaluates every light at each vertex, so it applies p × limit to each one. Even with the suffix, results can still differ from Cycles because of the caveats below.

- **`uniform`** is written when Light Tree is off. Then p is 1/N for N lights. Each enabled limit must be at least the Light Threshold (`light_sampling_threshold`). Otherwise, Cycles' threshold can change which samples count.
- **`tree`** is written when Light Tree is on, with at most two lights. Then p is proportional to mean RGB power × max(0, cos) / distance², computed before any shadow test. A light that is blocked keeps its probability share.

A scene is eligible only when it has at least one light and every light is a point light with Radius 0 and positive power. Lights must be visible to every ray type, cast shadows, and use no color temperature, light or shadow linking, or light nodes beyond the default (a Light Output fed by an Emission node with unlinked white Color and Strength 1). Every surface hit after the camera must be one of the following:

- a Diffuse BSDF connected directly to Surface, with Roughness 0 and nothing linked to Normal or Displacement (no material also counts)
- smooth glass
- a Ray Portal

Surfaces must have no emission, Principled shading, normal maps, bump or volumes. This applies to every exported material record, including unused ones, because the loader checks them all. The world must be black, without a volume.

Base Color textures, Screen and Overlay color graphs and smooth shading normals are allowed. Lights are checked against the Blender data, not the exported records, because the point record omits Radius in scenes without glass.

Any other scene gets the plain hit-only record. One warning names every reason and states that sampled lights and volume scattering stay unclamped. In that case, sampled mesh lights, area and spot lights, and ordinary direct lighting at a diffuse surface are not clamped. Opting in can then darken the frame while bright sampled lighting stays the same.

These caveats apply to both forms:

- **Roulette.** The renderer does not stop paths with Russian roulette as Cycles does, so a limit can be reached more or less often. Its multiple importance sampling (MIS) weights also differ from Cycles.
- **Grouped lights.** With `--grouped-lights` on CUDA or Metal, the renderer warns, ignores the suffix and keeps only the hit clamp.
- **Threshold.** The exporter does not model Light Threshold. Uniform export is refused when the threshold is above an enabled limit. Tree export assumes the threshold does not change selection.

Set both Cycles limits to zero for an unclamped comparison.

A **Ray Portal BSDF** connected directly to Surface can translate the hit position. Connect Geometry Position and a constant offset to Vector Math Add, then connect the result to Position. Leave Direction unlinked at zero and use a constant Color. The ray continues in its incident direction from the translated point, tinted by Color. Each crossing uses one depth step. The jump itself traverses no medium. Unsupported portal graphs produce a warning.

An **Emission** surface can use the square of an image color. Connect the same UV Image Texture Color to both inputs of Vector Math Multiply. The renderer squares the filtered linear channels. Strength can be constant or `max(floor, bias + scale × Diffuse Depth)` using Light Path and Math Multiply, Add and Maximum. The depth counts diffuse scattering events. Camera rays, specular bounces and portal crossings leave it unchanged. These emitters contribute on ray hits only, so a small emitter can need more samples than a constant mesh light.

Diffuse Color and Principled Base Color accept constants or a direct Image Texture Color link. The exporter embeds packed and external images once per image datablock. It uses the render UV layer by default and also handles UV Map and Texture Coordinate UV links. Flat projection, Repeat or Extend extension and Linear or Closest filtering are supported. Missing UV layers and unsupported links warn and use the socket default. Alpha is ignored. Camera shift, lens blur, finite spot radius and arbitrary node graphs are unsupported.

Legacy MixRGB in Overlay mode can also drive either color socket. Connect Image Texture Color to Color1 and normalized 3D fBM Noise Factor to Color2. Use Texture Coordinate Object (self), a constant mix factor, integer detail 0–8, roughness 0–1, lacunarity 2 and zero distortion. The renderer evaluates noise at each hit and applies Overlay in scene-linear RGB after texture filtering and decoding.

A legacy MixRGB Screen can sit over that color (or over a plain Image Texture). Its Color2 must be a two-stop linear ColorRamp of `Is Hit × Map Range(Hit Distance) × |dot(Hit Normal, True Normal)| × AO`, built with Math Multiply and Absolute and Vector Math Dot Product. The Raycast and Ambient Occlusion nodes must both use Only Local. The Raycast starts at Position plus a constant times True Normal and points along ±True Normal. AO keeps its default normal. The exporter tags each such object's triangles with `object` records. Renderers trace these rays only against the same object and take AO samples per path vertex, as Cycles does.

A Normal Map node can drive the Diffuse or Principled Normal input. Its Color input takes the same direct Image Texture links, with its own UV layer and filter. Tangent space uses the node's UV map (render UV by default) to compute MikkTSpace tangents. It handles smooth, flat, split and mirrored faces, OpenGL and DirectX conventions, and a constant strength. Blender's own tangent computation rejects meshes with n-gons, so those meshes get tangents from a triangulated copy of the evaluated loop triangles. The copy keeps vertex positions, per-corner UVs and seams, and split normals, as Cycles does when it computes tangents over triangles. Object space accepts a constant strength or a Geometry Attribute Factor naming a float point, face or corner mesh attribute. Attribute values are exported unclamped. Triangles whose three strengths are all zero or negative, and constant strengths of zero or less, export no map. A triangle whose tangent, base normal, UV or strength is not finite, or cannot be normalized, keeps its unmapped shading normal. The exporter warns once per mesh and material, and the rest of the scene still loads. Bevel nodes between the Normal Map and the shader are skipped with a warning naming each omitted effect, and the renderer follows their Normal input. Bump nodes follow the rules below. A missing attribute or UV layer, linked tangent strength or other node warns and ignores the normal input, matching an unmapped export.

A Bump node can also drive the Normal input, alone or over a Normal Map, through any Bevels. Only the outermost Bump is exported. Its Height must be a normalized 3D fBM Noise Fac on Texture Coordinate Object with the same Noise limits as Overlay. Strength, Distance and Filter Width must be unlinked. Invert is supported. Zero or negative strength, zero distance and an unlinked or muted Height leave the normal unchanged without a warning. Deeper Bumps, other Height sources and linked parameters warn, and the renderer follows their Normal input. An unsupported Normal Map under a supported Bump keeps the Bump. Coordinates out of range or a singular object transform drop only the Bump. On every backend the renderer applies the Bump after any normal map. Like Cycles, it takes finite differences of the noise height in object coordinates and blends normalize(s·bumped + (1 − s)·input).

Principled Metallic and Roughness are opt-in. A Principled BSDF connected directly to the material Surface exports as `principled` when its constant Metallic is above zero, or when Metallic and Roughness read the green and red channels of one Non-Color Image Texture through Separate XYZ (Y and X) or Separate Color (Green and Red). The packed texture uses the same UV, extension and filter rules as Base Color and becomes an `mr` suffix. Constants are clamped to [0, 1]. A Metallic of zero, including the default, also exports as `principled`, so its dielectric specular layer is kept, when that layer is on and supported. It is on unless Specular IOR Level is a constant zero or IOR a constant 1. It is supported when Transmission, Coat, Sheen, Subsurface, Thin Film Thickness and Anisotropic are unlinked zeros and Alpha an unlinked 1. The renderer models that layer as IOR 1.5 with Specular IOR Level 0.5 and a white Specular Tint. On a `principled` export that is not a constant pure metal and whose layer is on and supported, other IOR, Specular IOR Level or Specular Tint values, or links into them, warn. Every other Principled BSDF keeps the old diffuse export of its Base Color. That covers a zero-Metallic one whose layer is off, which is genuinely diffuse, one with an unsupported layer, and one that is not the Surface shader. An eligible Principled BSDF whose Distribution is Multiscatter GGX (`MULTI_GGX`) also gets the `multiscatter` flag. GGX exports without it, and the Distribution never makes an otherwise legacy diffuse material principled. Unsupported Metallic or Roughness links warn and use the socket values.

OBJ reads positions, signed vertex indices and MTL Kd, fan-triangulates convex faces and frames from +Z by default. Use `--help` for camera overrides.

The text format uses whitespace, one record per line, and # for comments. Coordinates are Cartesian, with the camera up vector setting the orientation. Declare named materials before triangles.

```text
camera eyeX eyeY eyeZ targetX targetY targetZ upX upY upZ verticalFovDegrees
world R G B
hit_clamp direct indirect [uniform | tree]
mat name R G B [principled metallic roughness [multiscatter]] [emission Er Eg Eb [blue fromMin fromMax toMin toMax clamp]]
mat name R G B glass ior [principled] [noshadow]
mat name R G B portal dx dy dz [noshadow]
mat name 0 0 0 image_emission scale bias floor [noshadow]
tex id width height encoding
row hexRGB32F
tri name Ax Ay Az Bx By Bz Cx Cy Cz [n NAx NAy NAz NBx NBy NBz NCx NCy NCz] [uv id filter Au Av Bu Bv Cu Cv]
    [mr id filter Au Av Bu Bv Cu Cv]
    [normal id filter Au Av Bu Bv Cu Cv strength (Tx Ty Tz sign)×3 (Nx Ny Nz)×3 (Mx My Mz)×3
     | object_normal id filter Au Av Bu Bv Cu Cv strengthA strengthB strengthC (Nx Ny Nz)×3 (Mx My Mz)×3]
    [bump strength distance filterWidth detail roughness (Px Py Pz)×3 (Rx Ry Rz)×3]
point X Y Z intensityR intensityG intensityB [radius R] [noglossy] [notransmission] [novolume]
spot X Y Z Ux Uy Uz Vx Vy Vz Dx Dy Dz angle blend intensityR intensityG intensityB [novolume]
area X Y Z Ux Uy Uz Vx Vy Vz powerR powerG powerB [noglossy] [notransmission] [novolume]
ellipse X Y Z Ux Uy Uz Vx Vy Vz powerR powerG powerB [noglossy] [notransmission] [novolume]
medium xmin ymin zmin xmax ymax zmax scatterR scatterG scatterB absorbR absorbG absorbB g alpha
```

The optional `hit_clamp` record can appear once. Each limit is finite in [0, 10¹²], with zero disabling that class. Emission and world hits after zero or one scattering event use the direct limit. Later hits use the indirect limit. Each glass reflection or transmission counts once. Portal translations still use traversal depth but add no scattering event.

For each hit, the renderer applies throughput, segment attenuation and any MIS weight first. If the mean of R, G and B exceeds the active limit, all three channels scale by the limit divided by that mean. This applies separately to surface emission, world escape and each finite point, rectangle or ellipse light seen immediately after glass. Multiple hits can therefore sum above the limit in one sample.

The optional `uniform` or `tree` suffix also clamps every sampled point light at each shading vertex. The first scattering vertex uses the direct limit and later vertices the indirect limit. Portal crossings do not count. Each light's shadowed contribution is limited, by the same RGB mean rule, to p × limit. With `uniform`, p is 1/N. With `tree`, p is mean RGB power × max(0, cos) / distance², before occlusion, normalized over at most two lights. A single light has p = 1, and a light with p = 0 contributes nothing. The loader rejects the suffix unless every light is a positive point light with radius 0, the world is black and no material or triangle has emission, `image_emission`, `principled` (except glass), a normal map, `bump` or a medium. `tree` also requires at most two lights. Smooth normals, textured albedo, `screen` and portals are allowed. With both limits zero, the suffix changes nothing.

An `area` record gives the center, two full edge vectors U and V, and nonnegative RGB power in watts. An `ellipse` record uses the same fields with U and V giving full diameters. A disk with nonuniform object scale can therefore become an ellipse. Emission faces along −(U × V), matching Blender’s local −Z for ordinary transforms. Uniform sampling cancels the area term in the radiance, leaving power × emitter cosine × receiver cosine / (π² × distance²) before albedo and visibility. The light itself is invisible to camera rays.

A `spot` record is a point light masked by a cone, as in Cycles. U, V and D are the light object's world-space X, Y and −Z axes, including scale. The angle is the full cone in degrees, in (0, 180], and blend is in [0, 1]. For a ray r leaving the light, renderers form the local direction q = normalize(r·U/|U|², r·V/|V|², r·D/|D|²), so nonuniform scale stretches the cone. With c = cos(angle/2), the intensity is multiplied by smoothstep((q.z − c) / ((1 − c) · blend)), with no extra cosine factor. Blend zero gives a hard edge. Renderers reject a spot whose axes, each divided by its squared length and then scaled so the longest is unit length, have a determinant below 10⁻¹² in magnitude, and with it the whole scene. The exporter applies the same test to the values it writes and skips such spots with a warning, for example a Z scale of 10⁻⁷. A nonzero Radius is exported as zero, a point source, with a warning, because Cycles' soft shadows and near-field falloff for a sized spot can differ by tens of percent.

A `medium` record fills a closed axis-aligned box with a homogeneous participating medium. Each box has its own RGB scattering and absorption coefficients per unit length, and extinction is their sum. The phase function is Cycles' Draine with anisotropy g and alpha: p(μ) = (1 − g²)(1 + αμ²) / (4π (1 + α(1 + 2g²)/3) (1 + g² − 2gμ)^1.5). With alpha 0 it is Henyey–Greenstein. μ is the cosine between the ray's direction of travel and the direction to the light. Renderers reject a record with min ≥ max on an axis, a coordinate beyond 10³⁰, a coefficient outside [0, 10¹²], |g| > 0.999 or alpha outside [0, 10⁶], and a scene with more than 16 media. The record may appear anywhere in the file. Media add no surfaces, and real surfaces inside or across a box render as before. Overlapping boxes add their coefficients, as Cycles' volume stack does. Membership is by position, so a camera inside a box needs no special handling.

Transmittance is exact Beer–Lambert: exp(−Σ extinction × clipped length) over every box, per channel, with no ray marching or random tracking. It applies over the full geometric length of every segment. These are camera and BSDF rays up to their hit, or to infinity before the world colour on escape, shadow rays to analytic lights, and shadow rays to sampled mesh emitters. Screen Raycast and AO rays are not attenuated, as in Cycles. Renderers add direct single scattering of the analytic lights to each camera or BSDF segment that would still sample lights at its far end, so a path of depth d scatters on its first d segments. Each segment takes one distance sample. A box is picked with probability proportional to its scattering probability along its own chord, mean(scatter)/mean(extinction) × (1 − exp(−mean(extinction) × length)). The distance within it follows the truncated exponential of its mean extinction, and is uniform when the chord is thinner than 10⁻⁶ optical depths. At that point, every point, spot, area and ellipse light without `novolume` contributes intensity × spot or emitter cosine × phase / distance². The light is shadow-tested against all triangles and attenuated over its full distance. The estimate divides by the sample's density, so it is unbiased for any overlap. `novolume` marks a light whose Blender object has Volume Scatter ray visibility off. Such a light still lights surfaces and is still attenuated, but it scatters nothing in media. Blender's light Volume factor is not exported, because Cycles ignores it.

Scattering stops at that single scattering of analytic lights. Scatter points spawn no rays, so there is no multiple scattering, and media do not scatter mesh emitters or the world. This matches Cycles with Volume Bounces 0 for the analytic lights. Heterogeneous density, rotated or non-box volumes, other phase functions and the interior Volume of a material that also has a Surface are not supported. The CPU, CUDA and Metal renderers implement media alike, including with `--grouped-lights`, which picks among a group's lights by their unattenuated terms and attenuates only the traced one. The exporter writes a medium only for an object whose evaluated mesh is a closed axis-aligned box, with all ray visibilities on and every face using one volume-only material. That material's Volume must be a Volume Scatter (Henyey–Greenstein or Draine), a Volume Absorption, or an Add Shader of these, with unlinked inputs. Scatter is Density × Color and absorption is Density × (1 − Color), in world units. Anything else keeps the volume-only warning and stays transparent. It is never flattened into an opaque proxy. Scenes without `medium` records render byte for byte as they did before media existed.

A `tex` record precedes use and has one `row` per image row, bottom to top. Each pixel contains three float32 bit patterns in RGB order, eight hexadecimal digits per channel, most significant digit first, without separators. Values are in [0,1]. The `uv` suffix replaces the constant material color with a texture sample using barycentrically interpolated corner coordinates. Shared vertices can have different UVs across seams. The filter is `closest` or `linear` (bilinear with pixel centers at half-integers). Append `_extend` to clamp to edge texels instead of repeating. Prefix the filter with `overlay_` to append 12 numbers after the six UV components, in order of mix factor, detail, roughness and the XYZ positions of A, B and C in object space multiplied by Noise Scale. For `srgb` encoding, the renderer decodes after filtering to match Cycles byte textures. The `linear` encoding passes samples through unchanged, including Non-Color data.

The optional `n` suffix gives three nonzero world-space shading normals in corner order. Blender exports evaluated split normals on smooth faces, including sharp edges and custom normals, using the inverse transpose of each instance transform. Flat faces and singular transforms omit the normals. Renderers normalize the three vectors, interpolate them at the hit, and normalize again for diffuse lighting and sampling. The geometric normal determines the visible side, ray offset and which directions can leave the surface.

A triangle can end with at most one normal-map suffix, after `n` and `uv` if present. Each normal-map suffix names a `tex` and a filter without the `overlay_` prefix, followed by its own six UV components. Next come the object-space shading normals of A, B and C. On smooth faces these are the split normals. On flat faces each corner repeats the face normal. The suffix ends with the three columns of the instance's inverse-transpose 3×3 matrix. Renderers decode the texel as 2·rgb − 1, transform with those columns, normalize, and flip the result to the front side of the geometric normal.

`normal` is tangent space and perturbs before the transform. A single positive strength follows the UVs. Next come three unit MikkTSpace tangents with bitangent signs of ±1. DirectX maps are written with the signs negated. Renderers interpolate the tangent, sign and base normal barycentrically. They form the bitangent as sign × (normal × tangent), apply strength to X and Y, and use 1 + (2·b − 2)·min(strength, 1) for Z, matching Cycles.

`object_normal` is object space and has no tangents. It gives three corner strengths in place of one, so a per-corner, per-point or per-face attribute interpolates as Cycles reads it. Strengths may be negative. Renderers interpolate them first and then clamp the result at zero, so a triangle whose corners change sign fades out partway across. The decoded texel is an object-space normal. Like Cycles, renderers transform it to world space, normalize it and flip it to the front side, giving N. The base normals only choose that side. With S the unmapped shading normal at the hit (the interpolated `n` normal, or the geometric normal on flat faces) and clamped strength s, the result is normalize(S + s·(N − S)).

The optional `principled` material suffix gives metallic and roughness in [0, 1]. Materials without it keep the Lambertian BSDF and render as before. Principled materials use single-scatter isotropic GGX with alpha = max(roughness², 0.01), the height-correlated Smith masking-shadowing term G2 = 1/(1 + Λ(v) + Λ(l)), and Fresnel metallic·F_m + (1 − metallic)·F_d. F_m is Schlick's metal Fresnel with F0 = base. F_d is the exact unpolarized Fresnel reflectance of a dielectric with the default IOR 1.5, which is 0.04 at normal incidence and rises to 1 at grazing. A diffuse lobe of (1 − metallic)·base·(1 − E_D/E)/π sits under that dielectric whatever the metallic value. E_D is the dielectric lobe's escaping albedo at the view cosine and E the same albedo with unit Fresnel, both read from the energy table described below. Their ratio is the mean Fresnel reflectance of the light the microsurface sends back out, so the diffuse takes what that layer transmits. It is F_d(n·v) on a smooth surface and about 0.04 at normal view for any roughness. The light the single-scatter lobe loses to masking is not moved into the diffuse. A metallic of 0 is a plain dielectric over a Lambertian base. There is no coat, sheen or transmission.

The optional `multiscatter` word after roughness turns on view-dependent energy compensation. Records without it, including older files, stay single-scatter, and legacy Lambertian materials are unchanged. Multiscatter principled materials scale the metallic and dielectric Fresnel by a Kulla–Conty style factor C = 1 + (1 − E)/E · F_avg·E_avg/(1 − F_avg·(1 − E_avg)). E is the GGX directional albedo at the hit's roughness and view cosine, E_avg its cosine-weighted average, and E_D the same albedo weighted by the dielectric F_d(v·h). All three are read from a 17×17 table shared by the CPU and GPU renderers. tools/ggx_energy.py integrates the table independently of the renderer's own sampling. F_avg is base + (1 − base)/21 for the metallic lobe and 0.0917780 for the dielectric lobe, which is the cosine-weighted average of F_d. As in Cycles, the diffuse lobe sits under the compensated dielectric layer. Its single-scatter 1 − E_D/E factor becomes clamp(1 − E_D·C_d, 0, 1), one value per hit, so a white dielectric reflects close to all incoming light. This approximates the energy that multiple microfacet bounces return. It does not trace those bounces explicitly.

A standalone `glass` material uses the ratio of inside to outside IOR in [0.1, 10]. For example, a glass shell of IOR 1.5 enclosing an air bubble uses 1.5 on the outer mesh and 0.66666667 on the bubble. Each boundary uses its own ratio. Triangle winding determines entry and exit. Optional corner normals smooth the interface. At each hit the renderer samples reflection or Snell refraction using dielectric Fresnel, including total internal reflection. Each hit consumes one depth step, so crossing a slab takes two. Glass tints both events by RGB. With the `principled` flag, reflection stays white and transmission uses the square root of RGB at each crossing. At a glass boundary the renderer samples only the outgoing direction. That ray sees emissive geometry, the world and analytic lights before the next surface. Each light adds radiance without blocking the ray. Each contribution includes medium attenuation up to the light.

On the segment leaving glass, rectangle and ellipse lights emit from their front face. A point light with positive `radius` appears as a disk facing the ray origin, with radiance equal to its intensity divided by πR². A zero or omitted radius gives no visible disk. The flags `noglossy` and `notransmission` hide a light on reflected and transmitted glass rays respectively. These options leave ordinary direct lighting and volume sampling unchanged. Direct camera visibility of analytic lights is unsupported.

The `portal` and `image_emission` forms are standalone materials. Use a zero translation to pass through in place with the specified tint. An image emitter needs a `uv` mapping on every triangle. On glass, portals and image emitters, `noshadow` preserves a Blender object's disabled shadow visibility for direct lighting, including single scattering in media. Camera and bounce rays still see the surface.

The optional `emission` material suffix comes last and gives emitted radiance in scene-linear RGB, in [0, 10¹²], as Cycles defines it. A white surface of strength one that fills the view renders as one. Emission is two-sided and constant across directions. It adds to the surface's reflection without replacing it. Renderers add throughput × radiance whenever a camera or BSDF-sampled ray hits the triangle, including the ray after the last shaded surface, where the world is added on escape. Emissive triangles are also sampled as lights. Each shaded vertex picks one with probability proportional to a weight and takes a uniform point on it. A triangle with constant emission weighs area × (Er + Eg + Eb). A triangle with a `blue` Map Range weighs area × (Er + Eg + Eb) × an estimate of its mean strength. A bound from the texels its UV footprint can reach first drops triangles that cannot emit. A midpoint quadrature of the filtered strength, about four points per texel of the longest UV edge, then sets the weight, and a triangle that integrates to zero is dropped too. The emission of a light sample is evaluated at the sampled point exactly as a BSDF hit there would evaluate it, so the weights steer sampling but cannot bias it. Preparation is bounded. Bounds scan at most 33,554,432 texels for the whole scene. A footprint that covers its whole image, or larger than 65,536 texels, or past that budget, uses the bound of the whole image, which is scanned at most once per image. When the budget cannot cover that scan either, the bound is the whole range [0, 1] of blue. Quadrature takes 2 to 64 steps per edge and at most 4,194,304 texture lookups in all. Steps shrink in proportion to fit, and when even 2 per edge do not fit, the triangles with the largest bounds are integrated first and the rest are left out. When the bounds of all `blue` triangles together would draw less than 10⁻⁶ of the light samples beside the constant emitters, none of them is integrated or light sampled. The cumulative probabilities are rounded to the grid of the renderer's random numbers, 2⁻⁵³ on the CPU and 2⁻²⁴ on the GPUs, so each triangle's probability is exactly its step. A triangle whose step rounds to zero, or that is left out above, is never light sampled and keeps the full weight of BSDF hits. The area density is the step over the triangle's area, and distance² / |cos θ| at the emitter converts it to solid angle. The absolute value keeps both faces visible. The shadow ray reaches the sampled point without a fixed margin. The CPU ignores the sampled triangle and stops 10⁻⁷ of the distance short. The GPUs take the closest hit up to just past the point, which must be the sampled triangle itself or lie at or beyond the point. A blocker in front of the emitter is the closest hit however near it is. The light sample and BSDF hits on these triangles are combined with the power heuristic, weight p² / (p_light² + p_BSDF²), where p_BSDF is the material's own sampling density: cosine / π for Lambertian materials and the lobe mixture for principled ones. Small, bright emitters therefore converge quickly, glossy reflections of them keep their BSDF samples, and nothing is counted twice. Light samples follow the same shading-normal, geometric-normal and bump-shadowing rules as BSDF rays. A path of depth d samples lights at its first d shaded vertices, which pairs each light sample with the BSDF ray after it. Camera rays are not weighted. Scenes without `blue` emitters render byte for byte as they did before `blue` emitters were light sampled. `blue` is allowed only on principled materials. E is then the Emission Color, and the strength is a Blender Map Range (Linear) of the blue channel of the triangle's `mr` texel after filtering. The strength is toMin + (b − fromMin) / (fromMax − fromMin) × (toMax − toMin), limited to the To range when clamp is 1. Clamp is 0 or 1, and |fromMax − fromMin| must be at least 10⁻⁶. The strength at b = 0 and b = 1 must lie in [0, 10¹²]. Triangles of that material without an `mr` suffix do not emit.

The optional `mr` suffix is allowed only on triangles with a principled material. It follows `n`, `uv` and any `screen`, precedes normal-map and `bump` suffixes, and takes the `uv` syntax without the `overlay_` prefix. The texture is read raw, without sRGB decoding. Red is roughness and green is metallic, both clamped to [0, 1], replacing the material's constants.

The optional `bump` suffix comes last, after any normal-map suffix. Strength is in (0, 10¹²]. Distance is signed and negative when Invert is on. Detail and roughness are the Noise inputs. P gives the object-space corner positions multiplied by Noise Scale. R gives the rows of Scale times the inverse world 3×3, mapping a world-space offset to a noise-space offset. Positions and rows are limited to 10³⁰ in magnitude.

Use one camera, optional constant world (default black), two-sided Lambertian or principled reflectances in [0,1], and nonnegative radiant intensities in W/sr for point and spot lights, optional constant surface emission, and homogeneous box media with single scattering of the analytic lights. Use ordinary room-scale coordinates. Fixed GPU intersection tolerances can fail on tiny or very large geometry. There is no OptiX backend, specular transport beyond the principled GGX lobe, textured emission colors, heterogeneous or multiple-scattering volumetrics, or denoising.

## Verify and profile

### Generated renderer properties

`make test` and CI run `python3 tests/properties.py build/br` on CPU. It uses the public scene format and renderer executable, with no Blender, private assets or Python packages required. Each property gets six cases by default, starting with deliberate edges. Success is silent.

```sh
python3 tests/properties.py build/br --seed 2026 --cases 40
python3 tests/properties.py build/br --property box-absorption --verbose
python3 tests/properties.py build/br --replay box-absorption:37:4
./br run --device omarchy --backend cuda --fixture properties
./br run --device mac --backend metal --fixture properties
```

The generator derives each case from the property name, seed and zero-based index. On failure it tries up to 48 simpler inputs that still fail at the same assertion. Run the printed `--replay` command against the same revision and backend. Its extra numbers are the reduced parameter values in sorted key order. Omit them to see the original case. Use `--verbose` to see the named parameters.

The suite checks linear RGB against point-light falloff, spotlight footprints, area and ellipse irradiance, diffuse reflection under a constant world and Beer–Lambert attenuation along clipped rays. It also tests radiance scaling, light superposition and rigid motion. Noise allowances depend on the measurement. For example, the transform check compares spatial blocks over four seeds using five estimated standard errors plus a 0.5% relative margin and a small absolute floor. Invalid inputs must fail with a diagnostic and leave no frame. The standalone `inputs` fixture retains the migrated edge cases on every backend.

For Cycles comparisons, `tests/cycles_parity.py` provides `Render` and `read_pfm` for linear RGB triples in bottom-row-first order. Store `provenance(scene_path, frame=..., camera=..., width=..., height=..., depth=..., inputs=...)` with the generated reference. Call `require_match(reference, candidate)` before scoring, using independently recorded candidate settings. The fingerprint covers the public scene source and any additional input files in the supplied order. Use the authored source for exporter comparisons and separately verify the exported file digest for frozen exports. Frame, camera, dimensions, depth and color space must match. Seeds and sample counts may differ. Keep Blender regeneration separate from ordinary fixture execution.

### Test commands

Run `make test` before committing. It builds `build/br`, then runs formatting, Clippy, CLI and parser, queue, preflight, regression-tool, silhouette and Blender exporter checks in parallel. It never needs a GPU, CUDA or Metal. Like `make check` and `make check-cuda`, it prints nothing when everything passes. A failing step prints its command, the end of its output and a fix. Checks that need NumPy or Blender are skipped when those are missing, and the skips are listed only when another check fails or with `CHECK_FLAGS=--verbose`. `python3 tools/check.py --list` shows each step, and `python3 tools/check.py NAME` runs one check after the build. Set `BR_CHECK_JOBS` to a positive integer to limit parallel checks, and `BLENDER` to choose the Blender executable. Pushes and pull requests run `make test` in GitHub Actions without Blender.

`make hooks` makes `git push` run `make test` first, for every worktree of this clone, by setting `core.hooksPath` to `tools/hooks`. That setting replaces `.git/hooks`, so `make hooks` changes nothing and explains what to do if the clone already sets `core.hooksPath` or has active hooks in `.git/hooks`. Skip the hook once with `git push --no-verify`, and remove it with `git config --unset core.hooksPath`.

Metal checks compare rendered images across the default settings and the public `BR_SLICES=1` and `BR_ACCEL=linear|bvh` overrides. The renderer can change its automatic scheduling and diagnostic output without changing the expected image. To replay the grouped point-light test on an 8×8 floor grid, run `python3 tests/metal_grouped.py build/br-metal --floor 8`. The test bounds each channel using the nearest and farthest points in the pixel footprint. The grid sizes 1, 7, 8 and 9 use 1, 7, 31 and 65 samples per pixel respectively.

`make check-metal` runs `./br run --device mac --backend metal --check`: it builds this checkout's `HEAD` on the Mac and runs `tests/inputs.py`, `tests/slices.py` and `tests/metal_dense.py` against `build/br-metal` there, with no Blender on the Mac. Run it from the Mac itself, or from Omarchy while the Mac worker is connected (see [Run on another device](#run-on-another-device)). `CHECK_FLAGS=--verbose` shows routing and each step.

`make check` is `make test` plus the Cycles references and `tests/verify.py`, and it fails, rather than skips, when NumPy or Blender is missing. `make check-cuda` is `make check` plus `build/br-cuda` and runs `tests/inputs.py`, `tests/verify.py`, `tests/cuda_dense.py` and `tests/cuda_fp64.py` on it. Each target runs its stages in this order and stops after the first failing stage: the CUDA preflight (`make check-cuda` only), the NumPy and Blender check (`make check` and `make check-cuda`), `build/br`, `build/br-cuda`, the references, then the remaining checks in parallel. The preflight and prerequisite checks therefore fail before anything is built, even under `make -j`. When the preflight fails, only its `FAIL` lines are printed. `python3 tools/check.py --cuda --list` shows every step. The commands below cover other GPU backends, optional fixtures and benchmarks.

```sh
make check
make check-cuda  # NVIDIA: CUDA preflight, then make check plus the CUDA backend
make check-metal  # Mac: Metal inputs, slices and dense traversal on HEAD, from either machine
python3 tests/exporter_regression.py
python3 tests/smooth_normals.py build/br build/br-metal  # NumPy, Cycles, select built backends
python3 tests/textures.py build/br build/br-metal  # packed images, UV seams, Extend, noise Overlay and tangent normal maps
python3 tests/normal_map_exports.py build/br build/br-metal  # n-gon tangents, mixed-sign object strengths, invalid frames
python3 tests/scene_parity.py build/br  # translated ray portals and equivalent direct views
python3 tests/sky_parity.py build/br  # UV emission and Diffuse Depth
python3 tests/portal_paths.py build/br  # filtering, visibility, media and invalid input
python3 tests/glass_parity.py build/br  # slabs, smooth spheres and a nested air bubble
python3 tests/glass_paths.py build/br  # critical angles, grazing reflection, tint and area lights
python3 tests/glass_points.py build/br  # point-light radius and visibility through glass
# Diffuse floors under a rectangle light: frozen Cycles energy, tile bias, noise, dark and shadow masks over ten
# cases, 6 seeds from master 1520157727 at 64 spp (part of make test). --case NAME, --seed N, --report OUT.json.
python3 tests/diffuse_panel.py build/br
python3 tests/diffuse_panel.py build/br-cuda  # or build/br-metal
# Optional reference regeneration with Blender and Cycles
python3 tests/glass_parity/regenerate.py --rerender
python3 tests/glass_paths/regenerate.py
python3 tests/glass_points/regenerate.py
python3 tests/diffuse_panel/regenerate.py  # no arguments: every case, metrics.json and dark.json (Blender 5.3)
python3 tests/glass_paths/clamp.py build/br  # live Cycles comparison of default and opt-in exports
python3 tests/hit_clamp.py build/br  # frozen colored hit, transmission and portal controls
python3 tests/hit_clamp/regenerate.py
python3 tests/clamp_paths.py build/br  # held-out Fresnel, world and transmission cases plus unclamped controls
python3 tests/clamp_paths/regenerate.py
# Include cases with Russian roulette or sampled lighting. Exits 1 on mismatches.
python3 tests/clamp_paths.py build/br --all
# Frozen sampled point light clamp (uniform/tree) suite: record grammar, the original 48 cases, held-out controls
# and caps. No Blender. Silent on parity; exits 1 on any mismatch.
python3 tests/clamp_selection.py build/br
# Every case, one line each, plus the diagnostic cases (light tree on, three lights, active cap). Some diagnostics
# may match; exits 1 on any mismatch.
python3 tests/clamp_selection.py build/br --all
python3 tests/clamp_selection.py build/br --case 'GLOB'  # only matching cases; --list shows names and groups
python3 tests/clamp_selection/regenerate.py  # --export keeps the Cycles values and redoes only the exports
# Live exporter check, needs Blender: --sample-clamp records and fallback warnings for light tree, Light Threshold
# and light count. Exits 1 on any failure.
python3 tests/clamp_selection/export_check.py
python3 tests/scene_parity/regenerate.py
python3 tests/sky_parity/regenerate.py
python3 tests/bump_exports.py  # Bump record layout, guards and warnings
python3 tests/volume_exports.py  # box media and novolume export; other volume-only faces omitted with a warning
python3 tests/spot_exports.py build/br  # spot record layout, clamped angle, near-singular transforms, Radius warning
python3 tests/spotlights.py build/br build/br-metal  # spot cone, blend, direction and falloff fixtures; --blender rechecks Cycles
cargo test --release --locked --lib  # medium clipping, Beer-Lambert overlap, Draine normalisation and the single-scatter estimator against quadrature; medium and novolume parsing; spot and emission record parsing, cone attenuation, Map Range, emitter selection (including `blue` bounds, quadrature and budgets) and MIS weights
cargo test --release --locked --bin br  # CPU principled sampling; a `blue` emitter left out of the light table keeps its energy through BSDF hits; media: unreached boxes and novolume leave frames byte-identical, camera, shadow and emitter segments attenuate, in-scattering of point, spot, area and ellipse lights matches quadrature
python3 tests/principled.py build/br  # principled and mr records against Lambertian controls
python3 tests/principled_exports.py  # Principled Metallic/Roughness opt-in, clamping, mr export and dielectric warnings; with build/br, off and unsupported dielectric layers render as Diffuse BSDF
python3 tests/emission_exports.py  # Emission and Principled emission export, blue Map Range, dropped links; loads with build/br
python3 tests/mesh_light_endpoint.py build/br  # emitter shadow rays: a blocker 2e-5 of the distance in front, no self-shadowing; add GPU executables
python3 tests/principled_spot.py build/br build/br-metal  # metallic GGX lit by a spot: matches a point on axis, black outside the cone
python3 tests/layered_bump.py build/br build/br-metal  # optional: Bump alone and over Normal Maps against Cycles
python3 tests/area_lights.py build/br  # add built GPU executables to compare with Cycles
python3 tests/cpu_boundaries.py build/br

# Apple Metal on the Mac directly (make check-metal runs the first three remotely)
make build/br-metal
python3 tests/slices.py build/br-metal
python3 tests/inputs.py build/br-metal
python3 tests/verify.py build/br-metal
python3 tests/metal_dense.py build/br-metal

# Optional paired benchmarks on macOS
python3 tests/bench_cpu.py
python3 tests/bench.py
```

Run from the project root with Python 3.9+ and Blender with Cycles on PATH (tested with Blender 5.3). The paired benchmarks use macOS `/usr/bin/time -l`. For CUDA, `make cuda-preflight` checks nvcc, the runtime headers, the `libcudart_static.a` that Cargo links and GPU access. It is silent when all pass and otherwise prints one `FAIL` line with a fix for each problem. `python3 tools/cuda_preflight.py --verbose` also shows passing and skipped checks. `tests/cuda_dense.py` compares bytes across traversal modes. Add `--baseline PATH` to compare against a previous CUDA executable and `--scene FILE` for additional scenes. It then runs `tests/cuda_grouped.py`, which checks `--grouped-lights` on generated scenes. Frames must match across linear and BVH traversal and between repeated runs, full and partial groups and groups that add nothing must match the exhaustive energy per channel, shadowed pixels must stay black, and single-light, mesh-only and light-free frames must match the exhaustive ones. The optional fidelity and regression analysis scripts also use NumPy. Raw EXR audits require the OpenEXR Python bindings.

To inspect geometric coverage independently of lighting, run `python3 tests/silhouette/brcov.py pixel build/room.br 174 320` after generating references. The arguments are row and column, with row zero at the bottom. Run `python3 -m unittest discover -s tests/silhouette/tests` for the coverage tests.

`make references` builds two scenes inside Blender, renders independent 512 spp Cycles CPU references to EXR, saves linear PFM, and exports the scenes. Tests compare 96×72, 128 spp, depth four frames using relative L2 over all linear RGB channels. The acceptance threshold is 8.5% for each scene. Separate checks cover analytic plane lighting, shadows, red indirect light, lower error with bounces, deterministic output, OBJ materials and malformed inputs. These fixtures measure a small diffuse subset of Cycles. At fixed spp the GPU sampler reduced measured error, with similar or slightly higher elapsed time on the tested M4 workloads. Halving spp increased interior error on two dense scenes. See [measurements](results/README.md) for hardware coverage and trial logs.
