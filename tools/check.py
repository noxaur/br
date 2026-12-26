"""Run the regression checks behind make test, make check and make check-cuda. Silent on success.

  python3 tools/check.py [--full | --cuda] [--strict] [--verbose] [--list] [NAME ...]

Default (make test): build build/br, then run formatting, lint, CLI and parser, unit and exporter checks in
parallel. It also picks this machine's GPU backends: Metal on any Apple silicon Mac (its kernels compile at run
time, so no Xcode is needed), CUDA where nvidia-smi lists a GPU and tools/cuda_preflight.py passes. For each it
builds build/br-metal or build/br-cuda and runs the public black-box, camera shift, Sun, area light, portal and water
checks on it, one GPU step at a time through the shared br queue. BR_TEST_GPU=none skips them; BR_TEST_GPU=metal,
cuda or metal,cuda requires those backends and fails if one is unusable. Without a GPU nothing else is needed.
Checks whose prerequisites are missing (NumPy, Blender) are skipped; the skips are listed only with --verbose
or when another check fails. --strict fails instead. Without Blender, the Sun gate still runs its frozen Cycles
comparison (tests/sun.py EXE --frozen). Sun visibility, area lights, portals and noise ramps retain their
renderer checks (--blender none). The skipped live comparisons are listed with --verbose.
--full (make check): strict, and also regenerates the Cycles references and runs tests/verify.py.
--cuda (make check-cuda): runs tools/cuda_preflight.py first and stops there if it fails, then does
everything in --full plus building build/br-cuda and running inputs, verify, cuda_dense and cuda_fp64
on it.
Stages run in order and stop at the first failure: preflight, prerequisites, builds, references, checks.
A failing step prints its command, a short diagnostic, its log path and a fix, and the exit status is 1. A failing
preflight prints only its own FAIL lines, unless it crashed or timed out.
Set BLENDER to choose the Blender executable and BR_CHECK_JOBS to a positive integer to limit parallelism.
ARTIFACTS sets where black-box failures are saved (default build/blackbox-failures).

  python3 tools/check.py --role   print controller on Omarchy (make test then only dispatches), else local
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import hrid  # noqa: E402
PY = sys.executable
MAKE = ["make", "-s", "--no-print-directory"]


class Check(NamedTuple):
    name: str
    cmd: list
    needs: list
    fix: str
    timeout: int = 900
    forward: bool = False  # on an ordinary failure, print only the step's own FAIL lines
    queue: str = ""  # "gpu" waits for a ticket in the shared br queue, so local renders never overlap
    degraded: tuple = ()  # (cmd, what it leaves out) run instead when needs are missing outside strict mode


def blender():
    return shutil.which(os.environ.get("BLENDER", "blender"))


def blender_path(env):
    """The Sun, Sun visibility and water gates run plain `blender`; make BLENDER the first `blender` on PATH.

    Prepending the executable's own folder (for example /usr/bin) would put every other tool there ahead of the
    user's, so a folder under build/ that holds only a `blender` link goes first instead."""
    found = shutil.which(env.get("BLENDER", "blender"), path=env.get("PATH"))
    # A case-insensitive name match also covers /Applications/Blender.app/Contents/MacOS/Blender.
    if not found or Path(found).name.lower() != "blender":
        return
    first = shutil.which("blender", path=env.get("PATH"))
    if first and Path(first).resolve() == Path(found).resolve():
        return
    shim = ROOT / "build/check-blender"
    shim.mkdir(parents=True, exist_ok=True)
    link = shim / "blender"
    if not (link.is_symlink() and os.readlink(link) == str(Path(found).resolve())):
        temporary = shim / (".blender-%d" % os.getpid())
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(Path(found).resolve())
        os.replace(temporary, link)
    env["PATH"] = os.pathsep.join([str(shim), env.get("PATH", "")])


def blender_cli():
    """The Sun, Sun visibility and water gates run `blender` by name; blender_path makes BLENDER that name."""
    found = blender()
    return found if found and Path(found).name.lower() == "blender" else None


def numpy():
    return importlib.util.find_spec("numpy") is not None


NEEDS = {
    "numpy": (numpy, "NumPy is not installed; run python3 -m pip install numpy"),
    "blender": (blender, "Blender is not on PATH; install Blender 5.3 or set BLENDER to its path"),
    "blender-cli": (blender_cli, "these gates run Blender as `blender`, which is not on PATH; install Blender 5.3 "
                                "or set BLENDER to an executable named blender"),
}

PREFLIGHT = Check("cuda-preflight", [PY, "tools/cuda_preflight.py"], [],
                  "fix each FAIL line above (python3 tools/cuda_preflight.py --verbose shows every check), "
                  "then rerun make check-cuda. make test and make check need no CUDA", 300, forward=True)
BUILD = Check("build", MAKE + ["build/br"], [], "fix the compile error above, then rerun", 1800)
BUILD_CUDA = Check("build-cuda", MAKE + ["build/br-cuda"], [],
                   "fix the CUDA build error above; python3 tools/cuda_preflight.py --verbose shows the toolchain "
                   "Cargo uses", 1800)
REFERENCES = Check("references", MAKE + ["references"], ["blender"],
                   "make references failed inside Blender; see the error above. It needs Blender 5.3 with Cycles",
                   3600)

CHECKS = [
    Check("scene-tests", [PY, "tests/scene_tests.py"], [], "check offline public scene test routing"),
    Check("corpus-catalog", [PY, "tests/corpus_catalog.py"], [], "check the pinned catalog and safe extraction"),
    Check("corpus-cli", [PY, "tests/corpus.py"], [], "check offline metrics, replay and dashboard output"),
    Check("corpus-bias", [PY, "tests/corpus_bias.py"], [],
          "the two-sweep bias diagnostic mislabelled a synthetic sweep; rerun python3 tests/corpus_bias.py --keep"),
    Check("diagnose", [PY, "tests/diagnose.py"], ["blender-cli"],
          "check paired rendering, injected graph failure and clean replay with python3 tests/diagnose.py"),
    Check("corpus-reverse", [PY, "tests/corpus_reverse.py"], [], "check reverse Metal corpus routing"),
    Check("corpus-farm", [PY, "tests/corpus_farm.py"], [],
          "check what tools/corpus.py run --farm sends, where it routes, how it falls back and that scores match "
          "a single-machine run; rerun python3 tests/corpus_farm.py --keep to inspect the throwaway farm"),
    Check("format", MAKE + ["fmt", "RUSTFMT_FLAGS=--check"], [], "run make fmt"),
    Check("clippy", ["cargo", "clippy", "--release", "--locked", "--quiet", "--target-dir", "target", "--",
                     "-D", "warnings"], [],
          "fix the lints above; cargo clippy --fix --release --target-dir target applies the mechanical ones"),
    Check("inputs", [PY, "tests/inputs.py", "build/br"], [],
          "the CPU renderer or tools/obj.py changed scene parsing, CLI validation or shading; see the assertion"),
    Check("properties", [PY, "tests/properties.py", "build/br"], [],
          "use the printed replay command to reproduce the failing public renderer property"),
    Check("scene-parity", [PY, "tests/scene_parity.py", "build/br"], [],
          "check translated rays and portal tint against the frozen Cycles controls"),
    Check("sky-parity", [PY, "tests/sky_parity.py", "build/br"], [],
          "check filtered image emission and diffuse depth against Cycles"),
    Check("portal-paths", [PY, "tests/portal_paths.py", "build/br"], [],
          "check portal visibility, segment extinction and input handling"),
    Check("glass-parity", [PY, "tests/glass_parity.py", "build/br"], [],
          "compare transmitted patterns and reflected highlights with the Cycles slabs and spheres"),
    Check("glass-paths", [PY, "tests/glass_paths.py", "build/br"], [],
          "check dielectric reflection, refraction and tint at the critical and grazing angles"),
    Check("glass-points", [PY, "tests/glass_points.py", "build/br"], [],
          "compare finite point lights after reflection and transmission with Cycles"),
    Check("hit-clamp", [PY, "tests/hit_clamp.py", "build/br"], [],
          "compare individual ray hits, tint and depth boundaries with the frozen Cycles controls"),
    # Start the subprocess suite alongside the clamp renders on the two check slots.
    Check("unit", [PY, "-m", "unittest", "discover", "-q", "-s", "tests", "-p", "test_*.py"], [],
          "rerun with python3 -m unittest discover -v -s tests -p 'test_*.py' and BR_QUEUE_DIR set to a "
          "private directory"),
    Check("clamp-paths", [PY, "tests/clamp_paths.py", "build/br"], [],
          "check held-out Fresnel, world and transmission controls against Cycles"),
    Check("clamp-selection", [PY, "tests/clamp_selection.py", "build/br"], [],
          "compare sampled point-light clamping and its record grammar with the frozen Cycles cases; "
          "--all adds the three-light tree diagnostics and --case GLOB selects a subset"),
    Check("diffuse-panel", [PY, "tests/diffuse_panel.py", "build/br"], [],
          "compare diffuse floors under a rectangle light with the frozen Cycles references; replay with "
          "python3 tests/diffuse_panel.py build/br --seed 1520157727 --report OUT.json"),
    Check("clamp-export", [PY, "tests/glass_paths/clamp.py", "build/br"], ["blender"],
          "compare default and opt-in sample clamping with Cycles"),
    Check("cpu-boundaries", [PY, "tests/cpu_boundaries.py", "build/br"], [],
          "the CPU renderer's thread count, size limits or seed range changed behavior; see the assertion"),
    Check("split-sequence", [PY, "tests/split_sequence.py", "build/br"], [],
          "merged --sample-range chunks no longer reproduce the unsplit CPU frame; run the printed replay "
          "commands"),
    Check("regression-tools", [PY, "-m", "unittest", "discover", "-q", "-s", "tests/regression/tests"], ["numpy"],
          "rerun with python3 -m unittest discover -v -s tests/regression/tests"),
    Check("silhouette", [PY, "-m", "unittest", "discover", "-q", "-s", "tests/silhouette/tests"], ["numpy"],
          "rerun with python3 -m unittest discover -v -s tests/silhouette/tests"),
    Check("blend-features", [PY, "tests/blend_features.py"], ["blender-cli"],
          "compare native Blender input with evaluated geometry and Cycles using python3 tests/blend_features.py"),
    Check("exporter-regression", [PY, "tests/exporter_regression.py"], ["blender-cli"],
          "tools/export_blender.py changed render visibility, line endings or skip warnings; rerun "
          "python3 tests/exporter_regression.py"),
    Check("bump-exports", [PY, "tests/bump_exports.py"], ["blender"],
          "tools/export_blender.py changed Bump export; rerun python3 tests/bump_exports.py"),
    Check("principled-exports", [PY, "tests/principled_exports.py", "--synthetic"], ["blender-cli"],
          "check Principled material export and unsupported input warnings"),
    Check("volume-exports", [PY, "tests/volume_exports.py"], ["blender"],
          "tools/export_blender.py changed volume-only material export; rerun python3 tests/volume_exports.py"),
    Check("parity-exports", [PY, "tests/parity_exports.py", "build/br"], ["blender-cli"],
          "clip, sphere light, ray visibility or dense hair export changed; rerun python3 tests/parity_exports.py"),
]


def artifacts():
    return os.environ.get("ARTIFACTS") or "build/blackbox-failures"


def public_checks(exe, suffix="", queue=""):
    """Public black-box gates on one renderer; each joins only when this checkout has its script."""
    out = []
    if suffix:  # make test runs blackbox.py and camera_shift.py on build/br itself, after this script
        out += [Check("blackbox" + suffix, [PY, "tests/blackbox.py", exe, "--artifacts", artifacts()], [],
                      "rerun the printed replay command, or make blackbox BR=%s" % exe, queue=queue),
                Check("camera-shift" + suffix, [PY, "tests/camera_shift.py", exe], [],
                      "camera shift or sensor fit no longer matches Cycles; rerun python3 tests/camera_shift.py %s"
                      % exe, queue=queue)]
    sun = ROOT / "tests/sun.py"
    if sun.is_file():
        # A Sun gate without --frozen has no Blender-free part, so it is skipped whole without Blender.
        frozen = "--frozen" in sun.read_text(errors="replace")
        out.append(Check("sun" + suffix, [PY, "tests/sun.py", exe, "tools/export_blender.py"], ["blender-cli"],
                         "the Sun lighting contract changed; rerun python3 tests/sun.py %s tools/export_blender.py"
                         % exe, queue=queue,
                         degraded=([PY, "tests/sun.py", exe, "--frozen"], "its live Blender exporter part")
                         if frozen else ()))
    if (ROOT / "tests/sun_visibility.py").is_file():
        out.append(Check("sun-visibility" + suffix, [PY, "tests/sun_visibility.py", exe], ["blender-cli"],
                         "a Sun disk or shadow visibility property or its Cycles control failed; rerun python3 "
                         "tests/sun_visibility.py %s (add the printed --seed S --cases 1 to replay)" % exe,
                         queue=queue, degraded=([PY, "tests/sun_visibility.py", exe, "--blender", "none"],
                                                "its live Cycles part")))
    if (ROOT / "tests/sky.py").is_file():
        out.append(Check("sky" + suffix, [PY, "tests/sky.py", exe], ["blender-cli"],
                         "a Sky Texture world, its Sun disc or their Cycles control failed; rerun python3 "
                         "tests/sky.py %s (add the printed --seed S --cases 1 to replay)" % exe,
                         queue=queue, degraded=([PY, "tests/sky.py", exe, "--blender", "none"],
                                                "its live Cycles part")))
    for gate in ("medium_fields", "surface_optics", "shutter", "production_film", "mixed_parity",
                 "camera_film", "shadow_catcher", "geometry_assets", "transport", "shader_layers",
                 "shader_context", "shader_bump", "shader_procedural",
                 "shader_closures", "transparent", "portal_mirror", "portal_mix", "portal_emission",
                 "ellipse_light_parity", "rectangle_light_parity", "noise_ramp", "noise_density", "pixel_jitter",
                 "cycles_sampling", "emitter_geometry", "point_instances", "hair"):
        script = f"tests/{gate}.py"
        if (ROOT / script).is_file():
            out.append(Check(gate.replace("_", "-") + suffix, [PY, script, exe], ["blender-cli"],
                             f"replay the failing case with python3 {script} {exe} and the printed arguments",
                             queue=queue, degraded=([PY, script, exe, "--blender", "none"],
                                                    "its live Cycles part")))
    if (ROOT / "tests/dicing.py").is_file():
        out.append(Check("dicing" + suffix, [PY, "tests/dicing.py", exe], ["blender-cli"],
                         f"replay adaptive subdivision with python3 tests/dicing.py {exe} and the printed seed",
                         queue=queue))
    script = "tests/volume_emission_blender/check.py"
    if (ROOT / script).is_file():
        out.append(Check("volume-emission" + suffix, [PY, script, exe], ["blender-cli"],
                         f"compare volume emission with Cycles using python3 {script} {exe}", queue=queue))
    for layer in ("coat", "transmission"):
        for script, deps in ((f"tests/{layer}.py", []), (f"tests/{layer}_blender.py", ["blender-cli"])):
            if (ROOT / script).is_file():
                out.append(Check(Path(script).stem.replace("_", "-") + suffix, [PY, script, exe], deps,
                                 f"check Principled {layer} with python3 {script} {exe}", queue=queue))
    for name in ("shader_exports", "shader_groups", "shader_transforms", "shader_patterns", "shader_domains"):
        script = f"tests/{name}.py"
        if (ROOT / script).is_file():
            out.append(Check(name.replace("_", "-") + suffix, [PY, script, exe, "--artifacts", artifacts()],
                             ["blender-cli"], f"compare shader links with Cycles using python3 {script} {exe}",
                             queue=queue))
    script = "tests/environment.py"
    if (ROOT / script).is_file():
        out.append(Check("environment" + suffix, [PY, script, exe, "--live"], ["blender-cli"],
                         f"compare environment lighting with Cycles using python3 {script} {exe} --live",
                         queue=queue, degraded=([PY, script, exe], "its live Cycles part")))
    script = "tests/world_volume_blender/check.py"
    if (ROOT / script).is_file():
        out.append(Check("world-volume" + suffix, [PY, script, exe], ["blender-cli"],
                         f"compare world scattering with Cycles using python3 {script} {exe}", queue=queue))
    if (ROOT / "tests/cli_args.py").is_file():
        out.append(Check("cli-args" + suffix, [PY, "tests/cli_args.py", exe], [],
                         "a command line property failed; run the printed replay command, or python3 "
                         "tests/cli_args.py %s --seed S" % exe, queue=queue))
    if (ROOT / "tests/water_paths.py").is_file():
        out.append(Check("water-paths" + suffix, [PY, "tests/water_paths.py", exe], [],
                         "a water light path property failed; rerun python3 tests/water_paths.py %s" % exe,
                         queue=queue))
    if (ROOT / "tests/cycles_correctness.py").is_file():
        out.append(Check("cycles-correctness" + suffix, [PY, "tests/cycles_correctness.py", exe], [],
                         "a closed-form Cycles contract failed (docs/cycles-correctness.md); rerun python3 "
                         "tests/cycles_correctness.py %s" % exe, queue=queue))
    if (ROOT / "tests/cycles_correctness_blender.py").is_file():
        out.append(Check("cycles-correctness-live" + suffix, [PY, "tests/cycles_correctness_blender.py", exe],
                         ["blender-cli"], "a live Cycles value moved (docs/cycles-correctness.md); rerun python3 "
                         "tests/cycles_correctness_blender.py %s --keep DIR" % exe, queue=queue))
    if (ROOT / "tests/cycles_live.py").is_file():
        out.append(Check("cycles-live" + suffix, [PY, "tests/cycles_live.py", exe], ["blender-cli"],
                         "a Blender scene rendered by br diverged from live Cycles; rerun python3 "
                         "tests/cycles_live.py %s --only CASE --keep DIR" % exe, 5400, queue=queue))
    if (ROOT / "tests/render_jobs.py").is_file():
        out.append(Check("render-jobs" + suffix, [PY, "tests/render_jobs.py", exe], ["blender-cli"],
                         "replay the authored outputs with python3 tests/render_jobs.py "
                         "%s --seed 595210" % exe, 1800, queue=queue))
    if (ROOT / "tests/cycles_passes.py").is_file():
        out.append(Check("cycles-passes" + suffix, [PY, "tests/cycles_passes.py", exe], ["blender-cli"],
                         "a depth or normal pass diverged from live Cycles; rerun python3 tests/cycles_passes.py "
                         "%s --keep DIR" % exe, 1800, queue=queue))
    if (ROOT / "tests/water.py").is_file():
        out.append(Check("water" + suffix, [PY, "tests/water.py", exe], ["blender-cli"],
                         "glass, volume or glass-with-volume export or shading diverged from Cycles; rerun "
                         "python3 tests/water.py %s" % exe, 1800, queue=queue))
    return [c for c in out if Path(ROOT / c.cmd[1]).is_file()]


# Optional public regressions join this workflow without making older commits fail to list or run checks.
CHECKS += public_checks("build/br")
FULL_CHECKS = [
    Check("verify", [PY, "tests/verify.py", "build/br"], [],
          "the CPU renderer no longer matches the analytic or Cycles expectations; see the assertion", 1800),
]
CUDA_CHECKS = [
    Check("inputs-cuda", [PY, "tests/inputs.py", "build/br-cuda"], [],
          "the CUDA backend changed scene parsing, CLI validation or shading; see the assertion"),
    Check("verify-cuda", [PY, "tests/verify.py", "build/br-cuda"], [],
          "the CUDA backend no longer matches the analytic or Cycles expectations; see the assertion", 1800),
    Check("cuda-dense", [PY, "tests/cuda_dense.py", "build/br-cuda"], [],
          "CUDA BVH and linear traversal disagree; rerun python3 tests/cuda_dense.py build/br-cuda", 1800),
    Check("cuda-fp64", [PY, "tests/cuda_fp64.py", "build/br-cuda"], [],
          "CUDA --fp64-accum frames are wrong; run the printed replay commands", 1800),
]


GPU_BUILDS = {"metal": Check("build-metal", MAKE + ["build/br-metal"], [],
                              "fix the Metal build error above, or set BR_TEST_GPU=none to skip local GPU checks",
                              1800),
              "cuda": BUILD_CUDA}


def detect_gpus(env, probe=None):
    """Return ([backends], [skip reasons], [failures]) for make test, following BR_TEST_GPU."""
    raw = env.get("BR_TEST_GPU", "auto").strip().lower() or "auto"
    if raw == "none":
        return [], ["skip local GPU checks: BR_TEST_GPU=none"], []
    wanted = ["metal", "cuda"] if raw == "auto" else [w.strip() for w in raw.split(",") if w.strip()]
    bad = [w for w in wanted if w not in GPU_BUILDS]
    if bad:
        return [], [], ["FAIL setup: BR_TEST_GPU=%r names %s; use auto, none, metal, cuda or metal,cuda"
                        % (raw, ", ".join(bad))]
    probe = probe or gpu_problem
    picked, skips, failures = [], [], []
    for backend in wanted:
        problem = probe(backend, env)
        if not problem:
            picked.append(backend)
        elif raw == "auto":
            skips.append("skip %s checks: %s" % (backend, problem))
        else:
            failures.append("FAIL %s checks: %s\n  fix: make the backend usable, or unset BR_TEST_GPU to "
                            "pick usable backends automatically" % (backend, problem))
    return picked, skips, failures


def gpu_problem(backend, env):
    """None when this machine can build and run the backend, else why not."""
    quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                 errors="replace", env=env, cwd=ROOT)
    try:
        if backend == "metal":
            # The kernels compile at run time, so no Xcode or standalone Metal compiler is needed.
            if platform.system() != "Darwin" or platform.machine() != "arm64":
                return "Metal runs only on an Apple silicon Mac"
            return None
        if not shutil.which("nvidia-smi", path=env.get("PATH")):
            return "no NVIDIA GPU (nvidia-smi is not on PATH)"
        listed = subprocess.run(["nvidia-smi", "-L"], timeout=60, **quiet)
        if listed.returncode or "GPU" not in listed.stdout:
            return "nvidia-smi lists no GPU: " + (listed.stdout.strip().splitlines() or ["no output"])[-1]
        pre = subprocess.run([PY, "tools/cuda_preflight.py"], timeout=300, **quiet)
        if pre.returncode:
            fails = [l for l in pre.stdout.splitlines() if l.startswith("FAIL")] or pre.stdout.splitlines()[-1:]
            return "the CUDA toolchain is not usable (%s); run make cuda-preflight" % "; ".join(fails)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "probe failed: %s" % e
    return None


def backend_plan(backend):
    """One local br test backend, with no implicit CPU build for GPU runs."""
    gpu = backend != "cpu"
    suffix = "-" + backend if gpu else ""
    exe = "build/br" + suffix
    queue = "gpu" if gpu else ""
    checks = public_checks(exe, suffix, queue) if gpu else list(CHECKS)
    if not gpu:
        checks.extend([
            Check("blackbox", [PY, "tests/blackbox.py", exe, "--artifacts", artifacts(),
                              *shlex.split(os.getenv("BLACKBOX_FLAGS", ""))], [],
                  "rerun the printed replay command, or make blackbox"),
            Check("camera-shift", [PY, "tests/camera_shift.py", exe], [],
                  "camera shift or sensor fit no longer matches Cycles"),
        ])
    # Keep the local device-specific controls available even with no farm.
    scripts = {"cpu": [("metal_dense", ["--cpu"])],
               "metal": [("inputs", []), ("metal_dense", []), ("slices", []), ("split_sequence", [])],
               "cuda": [("inputs", []), ("cuda_dense", []), ("cuda_fp64", []), ("split_sequence", [])]}
    for name, args in scripts[backend]:
        label = "dense" if name.endswith("_dense") else name.replace("_", "-")
        checks.append(Check(label + suffix, [PY, f"tests/{name}.py", exe, *args], [],
                            f"rerun python3 tests/{name}.py {exe} {' '.join(args)}", 1800, queue=queue))
    checks.append(Check("ingestion" + suffix, [PY, "tests/ingestion.py", "--br", exe,
                        "--artifacts", f"build/ingestion/{backend}-failures"], ["blender-cli"],
                        f"replay with python3 tests/ingestion.py --br {exe}", 1800, queue=queue))
    return [], [GPU_BUILDS[backend] if gpu else BUILD], checks


def plan(mode, gpus=()):
    """Return (preflight, serial builds, parallel checks) for "test", "full" or "cuda".

    gpus lists the local GPU backends make test also builds and checks."""
    if mode == "test":
        gpu_checks = [c for b in gpus for c in public_checks("build/br-" + b, "-" + b, "gpu")]
        return [], [BUILD] + [GPU_BUILDS[b] for b in gpus], CHECKS + gpu_checks
    builds = [BUILD] + ([BUILD_CUDA] if mode == "cuda" else []) + [REFERENCES]
    return ([PREFLIGHT] if mode == "cuda" else []), builds, CHECKS + FULL_CHECKS + (CUDA_CHECKS if mode == "cuda" else [])


def queued(resource, *, notices=True):
    """A ticket in the shared br queue (BR_QUEUE_DIR of this process, not of the checks) for resource."""
    sys.path.insert(0, str(ROOT))
    from tools import compute_queue
    return compute_queue.admitted(resource, interactive=True, notices=notices)


def label(text, width=0):
    """Emphasize short labels only on colour-capable terminals."""
    padding = " " * max(0, width - len(text))
    if not sys.stdout.isatty() or "NO_COLOR" in os.environ or os.getenv("TERM") == "dumb":
        return text + padding
    code = {"PASS": "1;32", "FAIL": "1;31", "SKIP": "1;33"}.get(text.split()[0], "1")
    return f"\033[{code}m{text}\033[0m" + padding


def compact(text, limit=220):
    line = " ".join(text.split())
    return line if len(line) <= limit else line[:limit-3] + "..."


def excerpt(output):
    """Prefer an actionable diagnostic and a saved replay over wrapper noise."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    errors = [line for line in lines if re.search(
        r"^FAIL |error\b|error:|panic|exception|fatal|cannot|denied|not found|no such", line, re.I)
        and not line.startswith(("make", "error: could not compile"))]
    replay = next((line for line in lines if re.match(r"(?:replay|rerun):? ", line, re.I)), "")
    cause = next((line for line in errors if line.startswith("FAIL ")), None)
    cause = cause or (errors or lines or [""])[-1]
    shown = [compact(cause, 260)] if cause else []
    if replay and replay != cause:
        shown.append(replay if len(replay) <= 600 else "See log for the full replay command")
    return shown


@contextmanager
def progress(describe):
    """Give slow stages a heartbeat, doubling the interval for captured runs."""
    stop = threading.Event()

    def watch():
        delay = 30
        start = time.monotonic()
        while not stop.wait(delay):
            print(f"{describe()} ({time.monotonic() - start:.0f}s elapsed)", file=sys.stderr, flush=True)
            delay *= 2

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def run(check, env, *, log_dir=None, verbose=False, admitted=None):
    """Run one check quietly. Return None on success, else a diagnostic with the replay and log."""
    start = time.monotonic()
    try:
        kw = dict(cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                  stderr=subprocess.STDOUT, text=True, errors="replace", timeout=check.timeout)
        if check.queue:
            # The step inherits the ticket, so an orphaned renderer still holds the GPU slot.
            with queued(check.queue, notices=verbose) as (ticket, _):
                if admitted:
                    admitted()
                proc = subprocess.run(check.cmd, pass_fds=(ticket.fileno(),), **kw)
        else:
            proc = subprocess.run(check.cmd, **kw)
        ok, out = proc.returncode == 0, proc.stdout
        status = "exit status %d" % proc.returncode
        if check.forward and proc.returncode == 1 and "Traceback" not in out:
            # The step already printed one actionable line per problem; wrapping them adds only noise.
            fails = [line for line in out.splitlines() if line.startswith("FAIL ")]
            if fails:
                return "\n".join(fails)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else e.stdout or ""
        ok = False
        status = "timed out after %d s" % check.timeout
    except OSError as e:
        ok, out, status = False, "", str(e)
    command = shlex.join(list(map(str, check.cmd)))
    if log_dir is None and not ok:
        logs = ROOT / "build/check-logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_dir = hrid.directory(logs)
    if log_dir is not None:
        log = log_dir / (check.name + ".log")
        log.write_text(f"$ {command}\n{out}")
    if ok:
        return None
    shown = out.splitlines() if verbose else excerpt(out)
    shown_command = command if verbose or len(command) <= 500 else "see log for full command"
    return "\n".join(["FAIL %s (%s, %.1f s)" % (check.name, status, time.monotonic() - start),
                      *("  " + line for line in shown), "  $ " + shown_command,
                      "  fix: " + check.fix, f"  log: {log}"])


def jobs_from_env(env):
    """Return the BR_CHECK_JOBS limit (0 = automatic) or raise ValueError with a readable reason."""
    raw = env.get("BR_CHECK_JOBS", "").strip()
    if not raw:
        return 0
    try:
        jobs = int(raw)
    except ValueError:
        jobs = 0
    if jobs < 1:
        raise ValueError("BR_CHECK_JOBS must be a positive integer, not %r; unset it or use, for example, "
                         "BR_CHECK_JOBS=4" % raw)
    return jobs


def execute(mode, names=(), strict=False, verbose=False, env=None, runner=run, out=sys.stderr, gpus=(), backend=None,
            steps=None):
    """Run the plan for mode. Return the exit status. runner(check, env) is injectable for tests.

    gpus lists make test's GPU backends; None detects them from BR_TEST_GPU and this machine."""
    env = dict(os.environ if env is None else env)
    say = lambda line: print(line, file=out, flush=True)
    try:
        jobs = jobs_from_env(env)
    except ValueError as e:
        say("FAIL setup: %s" % e)
        return 2
    if runner is run and verbose:
        runner = lambda step, env: run(step, env, verbose=True)
    strict = strict or mode != "test"
    gpu_skips = []
    if mode == "test" and gpus is None:
        gpus, gpu_skips, failures = detect_gpus(env)
        if failures:
            for line in failures:
                say(line)
            return 1
    preflight, builds, checks = steps or (backend_plan(backend) if backend else plan(mode, gpus or ()))
    if names:
        checks = [c for c in checks if c.name in names]
        if mode == "test":
            # A GPU build is needed only when a chosen check runs on that backend.
            used = {str(arg) for c in checks for arg in c.cmd}
            builds = [b for b in builds if b is BUILD or b.cmd[-1] in used]
    blender_path(env)

    with tempfile.TemporaryDirectory(prefix="br-check-") as queue:
        os.chmod(queue, 0o700)
        # Tests use a private queue so they never wait on, or block, renders in other checkouts.
        # GPU steps additionally hold a ticket in the shared queue, taken by this process (see run).
        env.update(BR_QUEUE_DIR=queue, PYTHONDONTWRITEBYTECODE="1")

        # Cheap gates first, so a missing CUDA toolkit or Blender fails before minutes of building.
        for check in preflight:
            failure = runner(check, env)
            if failure:
                say(failure)
                return 1
            if verbose:
                say("ok   %s" % check.name)
        todo, missing = [], {}
        for check in builds + checks:
            lacks = [NEEDS[n][1] for n in check.needs if not NEEDS[n][0]()]
            if lacks and check.degraded and not strict:
                # Run what still works without the prerequisite and name the part left out.
                cmd, part = check.degraded
                todo.append(check._replace(cmd=cmd, needs=[]))
                missing.setdefault("; ".join(lacks), []).append("%s (%s)" % (check.name, part))
            elif lacks:
                # One line per distinct reason, naming every check it affects.
                missing.setdefault("; ".join(lacks), []).append(check.name)
            else:
                todo.append(check)
        lines = []
        for reason, affected in missing.items():
            label = ", ".join(affected) if verbose or len(affected) <= 5 else f"{len(affected)} checks"
            lines.append("%s %s: %s" % ("FAIL" if strict else "skip", label, reason))
        problems, skips = (lines, []) if strict else ([], gpu_skips + lines)
        if problems:
            for line in problems:
                say(line)
            say("  fix: install the prerequisites above, or run make test, which skips these checks")
            return 1

        for check in [c for c in todo if c in builds]:
            failure = runner(check, env)
            if failure:
                say(failure)
                return 1
            if verbose:
                say("ok   %s" % check.name)
        todo = [c for c in todo if c not in builds]
        if todo:
            with ThreadPoolExecutor(jobs or min(len(todo), os.cpu_count() or 1)) as pool:
                results = list(pool.map(lambda c: runner(c, env), todo))
            problems = [r for r in results if r]
            if verbose:
                for check, result in zip(todo, results):
                    if not result:
                        say("ok   %s" % check.name)
    if verbose or (problems and not backend):
        for line in skips:
            say(line)
    if len(problems) > 3 and not verbose:
        logs = ROOT / "build/check-logs"
        logs.mkdir(parents=True, exist_ok=True)
        with hrid.log_file(logs, "checks-") as stream:
            stream.write("\n".join(problems))
        say(f"FAIL {len(problems)} checks, showing 3. All failures: {stream.name}")
        problems = problems[:3]
    for problem in problems:
        say(problem)
    return 1 if problems else 0


def role():
    """controller on Omarchy, which only dispatches farm work (tools/dispatch.py's detection), else local."""
    sys.path.insert(0, str(ROOT))
    from tools import dispatch
    return "controller" if dispatch.is_omarchy() else "local"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_const", const="full", dest="mode",
                       help="make check: also regenerate references and run tests/verify.py; implies --strict")
    group.add_argument("--cuda", action="store_const", const="cuda", dest="mode",
                       help="make check-cuda: CUDA preflight first, then --full plus the CUDA backend")
    ap.add_argument("--strict", action="store_true", help="fail instead of skipping checks with missing prerequisites")
    ap.add_argument("-v", "--verbose", action="store_true", help="also print passing and skipped steps")
    ap.add_argument("--list", action="store_true", help="list the steps for the chosen mode and exit")
    ap.add_argument("--role", action="store_true", help="print controller on Omarchy, else local, and exit")
    ap.add_argument("names", nargs="*", help="run only these checks (preflight, builds and references always run)")
    a = ap.parse_args(argv)
    if a.role:
        print(role())
        return 0
    mode = a.mode or "test"
    preflight, builds, checks = plan(mode, list(GPU_BUILDS) if mode == "test" else ())
    if a.list:
        for c in preflight + builds + checks:
            print("%-17s %s%s" % (c.name, " ".join(map(str, c.cmd)), "  [needs %s]" % ", ".join(c.needs) if c.needs else ""))
        return 0
    unknown = set(a.names) - {c.name for c in checks}
    if unknown:
        ap.error("unknown check %s for this mode; see --list" % ", ".join(sorted(unknown)))
    try:
        with progress(lambda: "Local checks running"):
            return execute(mode, a.names, a.strict, a.verbose, gpus=None)
    except KeyboardInterrupt:
        print("check interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
