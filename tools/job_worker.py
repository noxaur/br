#!/usr/bin/env python3
"""Build and run br jobs on this machine for ./br run. Python 3.9+, stdlib only.

  python3 tools/job_worker.py probe
  python3 tools/job_worker.py run BACKEND TIMEOUT [scene.br frame.pfm width height spp depth seed]
  python3 tools/job_worker.py run cuda|metal TIMEOUT --grouped-lights scene.br frame.pfm width height spp depth seed
  python3 tools/job_worker.py run BACKEND TIMEOUT [--grouped-lights] --sample-range START TOTAL scene.br frame.pfm width height spp depth seed
  python3 tools/job_worker.py run cuda TIMEOUT [--grouped-lights] --fp64-accum [--sample-range START TOTAL] scene.br frame.pfm width height spp depth seed
  python3 tools/job_worker.py run BACKEND TIMEOUT --fixture NAME

probe prints one JSON object: the backends this machine runs, waiting plus running jobs per compute
queue slot, and current load as fractions of capacity, for example
  {"backends": ["cpu", "cuda"], "queue": {"cpu": 0, "gpu": 1}, "load": {"cpu": 0.12, "gpu": 0.0}}
A machine without make or cargo reports no backends and says what is missing in "missing".
It needs only tools/job_worker.py, tools/compute_queue.py and tools/contention.py.

run builds the backend in the checkout that contains this file (the exact commit the transport
prepared) and renders through the shared compute queue. With no render arguments after TIMEOUT it
runs the backend's regression checks instead (--check), using the commit's own test scripts.
--fixture NAME runs one check from this commit with no input or output file: python3 tests/NAME.py
with the built renderer path, for example inputs, spotlights, principled, principled_spot or
emission. NAME is ASCII letters, digits and underscores, starts with a letter or underscore and is at
most 64 characters. dense is special: tests/metal_dense.py (Metal; --cpu on CPU) or
tests/cuda_dense.py (CUDA). The script must be a regular file, not a symlink, in a real tests
directory. A bad or missing name fails with a fix before anything is built.
--grouped-lights renders with build/br-cuda or build/br-metal --grouped-lights. It is refused, before
anything is built, on the cpu backend and on a commit whose renderer for the backend predates it:
src/gpu.rs must call br_render_grouped and the backend's own source (src/cuda.cu or src/metal.mm) must
define it, so a commit with only the CUDA grouped path cannot run a Metal grouped job.
--sample-range START TOTAL renders samples START .. START+spp-1 of a TOTAL-sample sequence. It comes
right before the scene (after --grouped-lights when both are given), needs START >= 0, TOTAL at most
1000000 and START + spp <= TOTAL, and goes to the renderer literally, with no check of the commit's
source: a renderer that predates it rejects the extra arguments and the render fails.
--fp64-accum keeps the per-pixel sample sums in double on the CUDA device. It comes after
--grouped-lights and before --sample-range, and is refused, before anything is built, on other
backends and on a commit whose source never mentions --fp64-accum.
macOS workers run Metal only; Linux workers run CPU and, with nvcc and an NVIDIA GPU, CUDA. No
check needs Blender, NumPy or the standalone Metal compiler. TIMEOUT counts queue waits, builds and
renders; on expiry, cancellation, SIGTERM or SIGHUP every process the job started is killed.
Success prints nothing. A failure prints the step, a build diagnostic or output tail, and a fix.
Set BR_JOB_VERBOSE=1 to list each step and skipped check on stderr; tools/job_transport.py never passes
that output on, so ./br run --verbose reports the cache result through BR_JOB_CACHE_REPORT instead.

A job that tools/job_transport.py verified (BR_JOB_SCRATCH=1 with BR_JOB_SOURCE_DIGEST, the SHA-256
of the received archive) reuses a privately cached executable for the same source, backend and
toolchain instead of rebuilding: tools/job_fingerprint.py names the key and tools/job_cache.py stores
the executable under BR_JOB_CACHE_DIR. BR_JOB_CACHE=0 turns this off. Any other run builds as usual.
In such a job the transport also sets BR_JOB_CACHE_REPORT to a private file outside the commit; the
worker writes exactly one word there after the build, hit, miss or bypass, and the transport hands
only that validated word back to the caller.

Exit status: 0 success, 1 build/render/check failure, 2 usage or unsupported backend,
124 timeout, 129/143 hangup/terminate, 130 cancelled.
"""
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import compute_queue, contention  # noqa: E402
# Read once and removed, so no build, renderer or test script inherits them.
SCRATCH = os.environ.pop("BR_JOB_SCRATCH", None) == "1"
SOURCE_DIGEST = os.environ.pop("BR_JOB_SOURCE_DIGEST", None)
CACHE_REPORT = os.environ.pop("BR_JOB_CACHE_REPORT", None)
if SCRATCH:
    ROOT = Path.cwd().resolve()  # job_transport runs this copy beside the commit, from its root

PY = sys.executable
TAIL = 30
EXES = {"cpu": "build/br", "cuda": "build/br-cuda", "metal": "build/br-metal"}
GROUPED = "--grouped-lights"
FP64 = "--fp64-accum"
SAMPLE_RANGE = "--sample-range"
USAGE = ("usage: job_worker.py probe\n"
         "       job_worker.py run BACKEND TIMEOUT [scene.br frame.pfm width height spp depth seed]\n"
         "       job_worker.py run cuda|metal TIMEOUT --grouped-lights scene.br frame.pfm width height spp depth seed\n"
         "       job_worker.py run BACKEND TIMEOUT [--grouped-lights] --sample-range START TOTAL "
         "scene.br frame.pfm width height spp depth seed\n"
         "       job_worker.py run cuda TIMEOUT [--grouped-lights] --fp64-accum [--sample-range START TOTAL] "
         "scene.br frame.pfm width height spp depth seed\n"
         "       job_worker.py run BACKEND TIMEOUT --fixture NAME")

# Each check is (script, extra args). Missing scripts (older commits) are skipped.
# tests/verify.py is left out: it needs Cycles references, which need Blender.
CHECKS = {
    "cpu": [("tests/inputs.py", []), ("tests/cpu_boundaries.py", []), ("tests/metal_dense.py", ["--cpu"])],
    "cuda": [("tests/inputs.py", []), ("tests/cuda_dense.py", [])],
    "metal": [("tests/inputs.py", []), ("tests/slices.py", []), ("tests/metal_dense.py", [])],
}
DENSE = {"cpu": ("tests/metal_dense.py", ["--cpu"]), "cuda": ("tests/cuda_dense.py", []),
         "metal": ("tests/metal_dense.py", [])}
# --fixture NAME runs tests/NAME.py; these are only the names hints suggest.
FIXTURES = ("inputs", "dense", "spotlights", "principled")
FIXTURE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z", re.ASCII)
FIXES = {
    "tests/inputs.py": "the backend changed scene parsing, CLI validation or shading; see the assertion",
    "tests/cpu_boundaries.py": "the CPU renderer's thread count, size limits or seed range changed behavior",
    "tests/metal_dense.py": "BVH and linear traversal or shadowing disagree with the Python reference",
    "tests/cuda_dense.py": "CUDA BVH and linear traversal disagree",
    "tests/slices.py": "check Metal sample weighting, repeatability and BR_SLICES=1 agreement",
    "tests/spotlights.py": "spot light export or shading changed; see the assertion",
    "tests/principled.py": "Principled BSDF export or shading changed; see the assertion",
}


def fixture_script(name, backend):
    """(script, extra args) for --fixture NAME, or Failure(status 2) for a name that is not one."""
    if not (isinstance(name, str) and FIXTURE_NAME.match(name)):
        raise Failure("bad fixture name %r: use ASCII letters, digits and underscores, starting with a letter "
                      "or underscore, at most 64 characters, naming tests/NAME.py (for example %s)"
                      % (name, ", ".join(FIXTURES)), 2)
    return DENSE[backend] if name == "dense" else ("tests/%s.py" % name, [])


def available_fixtures():
    """Fixture names this commit offers: dense plus every regular tests/NAME.py with a valid NAME."""
    names = {"dense"}
    tests = ROOT / "tests"
    if tests.is_dir() and not tests.is_symlink():
        for path in tests.iterdir():
            if (path.suffix == ".py" and FIXTURE_NAME.match(path.stem) and not path.is_symlink()
                    and path.is_file()):
                names.add(path.stem)
    return sorted(names)


def require_script(name, script):
    """Fail before building unless ROOT/script is a regular file reached through no symlink."""
    tests, path = ROOT / "tests", ROOT / script
    try:
        mode = os.lstat(tests).st_mode
        if not stat.S_ISDIR(mode):
            why = "tests is %s in this commit" % ("a symlink" if stat.S_ISLNK(mode) else "not a directory")
        else:
            mode = os.lstat(path).st_mode
            why = None if stat.S_ISREG(mode) else "%s is %s" % (
                script, "a symlink" if stat.S_ISLNK(mode) else "not a regular file")
    except FileNotFoundError:
        shown = ", ".join(available_fixtures())
        raise Failure("fixture %s needs %s, which this commit does not have; pick a commit that has it "
                      "(--commit) or one of this commit's fixtures: %s" % (name, script, shown)) from None
    if why:
        raise Failure("fixture %s refused: %s; commit the script itself as tests/%s" % (
            name, why, Path(script).name))


class Stop(BaseException):
    """Raised from a signal handler so queue tickets and process groups unwind."""

    def __init__(self, status, why):
        super().__init__(why)
        self.status, self.why = status, why


class Failure(Exception):
    def __init__(self, text, status=1):
        super().__init__(text)
        self.status = status


def say(text):
    print(text, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- probe

def host_triple():
    """Rust's host target, which names Cargo's target-specific overrides for a native build."""
    out = contention._run(["rustc", "-vV"]) or ""
    for line in out.splitlines():
        if line.startswith("host: "):
            return line.split()[1]
    return "%s-unknown-linux-gnu" % platform.machine()


def nvcc_override(env=None, triple=None):
    """(key, value) of the NVCC override cc-rs and build.rs use, or (None, None), as tools/cuda_preflight.py."""
    env = os.environ if env is None else env
    if not any(k == "NVCC" or k.startswith("NVCC_") or k == "HOST_NVCC" for k in env):
        return None, None
    target = triple or host_triple()
    underscored = target.replace("-", "_").replace(".", "_")
    for key in ("NVCC_" + target, "NVCC_" + underscored, "HOST_NVCC", "NVCC"):
        if key in env:
            return key, env[key]
    return None, None


def find_nvcc(env=None, which=shutil.which, triple=None):
    """(path, None) or (None, reason). An override wins and is never replaced by a PATH search.

    Without one, also try standard toolkit directories that a non-login SSH shell leaves off PATH,
    and put the one found on PATH so Cargo's cc-rs finds the same nvcc.
    """
    env = os.environ if env is None else env
    key, value = nvcc_override(env, triple)
    if value == "":
        return None, "%s is set but empty, so Cargo cannot find nvcc; unset it or set it to the nvcc path" % key
    if value is not None:
        path = which(value, path=env.get("PATH"))
        return (path, None) if path else (None, "%s=%s is not an executable" % (key, value))
    path = which("nvcc", path=env.get("PATH"))
    if path:
        return path, None
    for folder in ("/opt/cuda/bin", "/usr/local/cuda/bin"):
        path = which("nvcc", path=folder)
        if path:
            env["PATH"] = folder + os.pathsep + env.get("PATH", "")
            return path, None
    return None, ("nvcc was not found on PATH, /opt/cuda/bin or /usr/local/cuda/bin; install the CUDA toolkit "
                  "(on Arch: pacman -S cuda) or set NVCC to its path")


def cuda_missing():
    """None when this machine can build and run CUDA, else what is missing."""
    smi = contention._run(["nvidia-smi", "-L"])
    if not (smi and "GPU" in smi):
        return "nvidia-smi sees no NVIDIA GPU"
    return find_nvcc()[1]


def supported():
    if sys.platform == "darwin":
        return ["metal"]
    if not sys.platform.startswith("linux"):
        return []
    return ["cpu"] + ([] if cuda_missing() else ["cuda"])


def cpu_load(window=0.2):
    first = contention._read("/proc/stat")
    if first is not None:
        time.sleep(window)
        second = contention._read("/proc/stat")
        try:
            (b0, t0), (b1, t1) = contention.parse_proc_stat(first), contention.parse_proc_stat(second or "")
        except (ValueError, IndexError):
            return 0.0
        return (b1 - b0) / (t1 - t0) if t1 > t0 else 0.0
    text = contention._run(["ps", "-A", "-o", "pid=,%cpu=,comm="])
    if text is None:
        return 0.0
    return sum(r[0] for r in contention.parse_ps(text, {os.getpid()})) / 100 / (os.cpu_count() or 1)


def gpu_load():
    if sys.platform == "darwin":
        text = contention._run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        util = contention.parse_ioreg(text or "")
        return (util or 0) / 100
    text = contention._run(contention._NV_UTIL)
    rows = contention.parse_nvidia_util(text or "")
    return max((u for _, _, u in rows), default=0) / 100


def queue_counts():
    counts = {"cpu": 0, "gpu": 0}
    root = compute_queue.directory()
    with compute_queue.locked(root):
        for path in compute_queue.jobs(root):
            resource = compute_queue.fields(path)[2]
            if resource in counts:
                counts[resource] += 1
    return counts


def clamp(x):
    return round(min(1.0, max(0.0, x if math.isfinite(x) else 0.0)), 3)


def probe():
    backends = supported()
    try:
        find_tools()  # a machine that cannot build runs nothing, so it offers nothing
        missing = None
    except Failure as e:
        backends, missing = [], str(e)
    report = {"backends": backends, "queue": queue_counts(),
              "load": {"cpu": clamp(cpu_load()), "gpu": clamp(gpu_load())}}
    if missing:
        report["missing"] = missing
    print(json.dumps(report, sort_keys=True))
    return 0


# ---------------------------------------------------------------- run

def parse_render(args):
    """Validate render arguments like the renderers do, so mistakes fail before a build."""
    if len(args) != 7:
        raise Failure("expected 7 render arguments (scene.br frame.pfm width height spp depth seed), "
                      "got %d; pass none to run --check" % len(args), 2)
    scene, frame = Path(args[0]), Path(args[1])
    limits = [("width", 1, 16384), ("height", 1, 16384), ("spp", 1, 1000000), ("depth", 1, 128),
              ("seed", 0, 2147483647)]
    for value, (name, lo, hi) in zip(args[2:], limits):
        if not value.isdigit() or not lo <= int(value) <= hi:
            raise Failure("%s must be an integer from %d to %d, not %r" % (name, lo, hi, value), 2)
    if not scene.is_file():
        raise Failure("scene not found: %s (paths are relative to %s)" % (scene, os.getcwd()), 2)
    if not frame.resolve().parent.is_dir():
        raise Failure("output directory does not exist: %s" % frame.resolve().parent, 2)
    return [str(scene.resolve()), str(frame.resolve()), *args[2:]]


def check_sample_range(values, spp):
    """[--sample-range, START, TOTAL] as given, or Failure(status 2) for a range spp cannot fit."""
    start, total = values
    for name, value, hi in (("START", start, 999999), ("TOTAL", total, 1000000)):
        if not (value.isascii() and value.isdigit()) or int(value) > hi:
            raise Failure("%s %s must be an integer from 0 to %d, not %r" % (SAMPLE_RANGE, name, hi, value), 2)
    if int(start) + int(spp) > int(total):
        raise Failure("%s %s %s with spp %s runs past sample %s; START + spp must be at most TOTAL"
                      % (SAMPLE_RANGE, start, total, spp, total), 2)
    return [SAMPLE_RANGE, start, total]


def check_fp64(backend, root=None):
    """Fail with status 2 unless backend is cuda and this commit's source knows --fp64-accum."""
    root = ROOT if root is None else root
    if backend != "cuda":
        raise Failure("%s runs only on the cuda backend, not %s; use --backend cuda" % (FP64, backend), 2)

    def has(path):
        try:
            return FP64.encode() in path.read_bytes()
        except OSError:
            return False

    if not any(has(p) for p in sorted((root / "src").glob("*")) if p.suffix in (".rs", ".cu")):
        raise Failure("this commit's CUDA renderer predates %s, so it cannot honor it; pick a newer "
                      "--commit or render without %s" % (FP64, FP64), 2)


# The source that must define br_render_grouped for each backend that renders --grouped-lights.
GROUPED_SOURCES = {"cuda": ("CUDA", "src/cuda.cu"), "metal": ("Metal", "src/metal.mm")}


def check_grouped(backend, root=None):
    """Fail with status 2 unless this commit's backend renders --grouped-lights."""
    root = ROOT if root is None else root
    if backend not in GROUPED_SOURCES:
        raise Failure("%s runs only on the cuda and metal backends, not %s; use --backend cuda or "
                      "--backend metal" % (GROUPED, backend), 2)
    name, source = GROUPED_SOURCES[backend]

    def has(path):
        try:
            return b"br_render_grouped" in (root / path).read_bytes()
        except OSError:
            return False

    # The host must call it and this backend must export it: a CUDA-only commit calls it from
    # src/gpu.rs too, but its Metal build would not link.
    if not (has("src/gpu.rs") and has(source)):
        raise Failure("this commit's %s renderer predates %s, so it cannot honor it; pick a newer --commit "
                      "or render without %s" % (name, GROUPED, GROUPED), 2)


def check_backend(backend):
    if backend not in EXES:
        raise Failure("unknown backend %r; use cpu, cuda or metal" % backend, 2)
    have = supported()
    if backend not in have:
        where = "this Mac" if sys.platform == "darwin" else "this machine"
        if sys.platform == "darwin":
            hint = "Mac workers run Metal only; use --backend metal, or --device omarchy for cpu and cuda"
        elif backend == "metal":
            hint = "Metal needs a Mac; use --device mac"
        elif backend == "cuda":
            hint = cuda_missing() + "; python3 tools/cuda_preflight.py --verbose shows every CUDA prerequisite"
        else:
            hint = "br workers run on Linux and macOS only"
        raise Failure("%s cannot run the %s backend (supported: %s). %s"
                      % (where, backend, ", ".join(have) or "none", hint), 2)


def find_tools():
    """Ensure make and cargo are reachable, also from non-login shells that skip ~/.cargo/env."""
    if not shutil.which("cargo"):
        # rustup's own proxies, then Homebrew's rustup (Apple silicon, Intel). rust-toolchain.toml picks nightly.
        for folder in (Path.home() / ".cargo/bin", Path("/opt/homebrew/opt/rustup/bin"), Path("/opt/homebrew/bin"),
                       Path("/usr/local/opt/rustup/bin"), Path("/usr/local/bin")):
            if (folder / "cargo").exists():
                os.environ["PATH"] = "%s%s%s" % (folder, os.pathsep, os.environ.get("PATH", ""))
                break
    for tool, fix in (("make", "install make (macOS: xcode-select --install)"),
                      ("cargo", "install rustup (https://rustup.rs, or brew install rustup) and add its bin directory to PATH")):
        if not shutil.which(tool):
            raise Failure("%s is not on PATH; %s" % (tool, fix))


def cache_digest(scratch=None, digest=None, env=None):
    """The verified source digest when this job may use the executable cache, else None."""
    scratch = SCRATCH if scratch is None else scratch
    digest = SOURCE_DIGEST if digest is None else digest
    env = os.environ if env is None else env
    if not scratch or env.get("BR_JOB_CACHE", "") == "0":
        return None
    if not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
        return None
    return digest


CACHE_STATUSES = ("hit", "miss", "bypass")


def report_cache(status, path=None, scratch=None):
    """Tell the transport this job's cache result through its private report file, if it gave one.

    Only verified scratch jobs report. The file must be new (never a symlink or an existing file);
    any failure to write it is ignored, so the job's own result never depends on it.
    """
    path = CACHE_REPORT if path is None else path
    scratch = SCRATCH if scratch is None else scratch
    if not (scratch and path and status in CACHE_STATUSES and os.path.isabs(path)):
        return
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError:
        return
    with os.fdopen(fd, "w") as f:
        f.write(status + "\n")


def build_diagnostic(output):
    """Select one compiler diagnostic before the worker and transport truncate output.

    Cargo's final summary and make's status can be many pages after the real
    error. Never forward the raw tail, source excerpts or process command lines.
    """
    reason = summary = location = process = recipe = storage = None
    lines = re.sub(r"\x1b\[[0-9;]*m", "", output).splitlines()
    for i, raw in enumerate(lines):
        line = raw.strip()
        # Disk errors may appear only in a nested Cargo cause or a linker note.
        # Keep the error itself, never a path or a command from that line.
        if not storage:
            if re.search(r"disk quota exceeded|\bEDQUOT:|\(os error 122\)", line, re.I):
                storage = "Disk quota exceeded (EDQUOT)"
            elif re.search(r"no space left on device|\bENOSPC:|\(os error 28\)", line, re.I):
                storage = "No space left on device (ENOSPC)"
        if re.match(r"g?make(?:\[\d+\])?: \*\*\*", line):
            match = re.search(r"Error (\d+)\b", line)
            if match and not recipe:
                recipe = "recipe exit status " + match[1]
            continue
        if "process didn't exit successfully" in line or "could not execute process" in line:
            # The command can include the entire environment. Keep only its status.
            match = re.search(r"\((exit status: \d+|signal: \d+(?:, SIG[A-Z0-9]+)?)[:)]", line)
            if match and not process:
                process = match[1]
            continue
        if re.match(r"error: (could not compile|aborting due to|failed to run custom build)", line):
            summary = summary or line
            continue
        if reason:
            continue
        if line.startswith(("cargo::error=", "cargo:error=")):
            line = "error: " + line.partition("=")[2]
        if "CUDA build failed: nvcc rejected host compiler" in line:
            reason = "CUDA build failed: nvcc rejected the host compiler; set CXX to a supported compiler"
            continue
        if "CUDA build failed:" in line and "NVCCFLAGS" in line:
            # build.rs interpolates flags and nvcc stderr, which can contain credentials.
            reason = "CUDA build failed with NVCCFLAGS; check or unset NVCCFLAGS and run make cuda-preflight"
            continue
        if re.match(r"(?:[^\s]+:\s+)?(?:fatal )?error(?:\[E\d+\])?:|nvcc fatal\s*:|"
                    r"[^\s]+\(\d+\): error|nvcc error|ld: cannot find|rustc-LLVM ERROR:", line, re.I):
            reason = line
            if i + 1 < len(lines):
                span = re.fullmatch(r"\s*-->\s+(\S+:\d+:\d+)\s*", lines[i + 1])
                if span:
                    location = span[1]
        elif i and lines[i - 1].strip() == "Caused by:" and re.search(
                r"\(os error \d+\)|permission denied|no space left|not found", line, re.I):
            reason = line

    if storage:
        return "; ".join(part for part in (storage, process, recipe) if part)
    text = reason or summary or "no compiler diagnostic reported"
    if location:
        text += " at " + location
    text = text.replace(str(ROOT) + "/", "")
    # Drop suspect diagnostics as a unit, including command prefixes.
    if (re.search(r"(?i)://|\b\w+\s*=|authorization|password|token\s*[:=]|access.token|secret|credential|bearer |"
                  r"private.key|api.key|--\w+|[\x00-\x1f\x7f]", text)
            or any(value in text for key, value in os.environ.items()
                   if value and re.search(r"TOKEN|SECRET|PASSW|CREDENTIAL|KEY|AUTH", key, re.I))):
        text = "sensitive build diagnostic omitted"
    if len(text) > 180:
        text = text[:177] + "..."
    return "; ".join(part for part in (text, process, recipe) if part)


class Job:
    def __init__(self, backend, verbose):
        self.backend = backend
        self.resource = "cpu" if backend == "cpu" else "gpu"
        self.verbose = verbose
        self.phase = "starting"

    def step(self, name, resource, cmd, fix, env=None, *, building=False):
        """Run cmd through the queue in ROOT. Report a build diagnostic or the output tail on failure."""
        self.phase = "waiting in the %s queue for %s" % (resource, name)
        start = time.monotonic()

        def started():
            self.phase = name

        result, _ = compute_queue.run_job(
            resource, [str(c) for c in cmd], interactive=True, on_start=started, cwd=ROOT,
            env=dict(os.environ, **(env or {})), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = result.stdout.decode(errors="replace")
        if result.returncode:
            code = result.returncode
            why = "signal %d" % -code if code < 0 else "exit status %d" % code
            if building:
                diagnostic = build_diagnostic(out)
                if diagnostic.startswith(("Disk quota exceeded", "No space left on device")):
                    fix = "check the worker's quota and free space or set TMPDIR to writable storage there"
                raise Failure("FAIL %s (%s, %.1f s)\n  %s\n  fix: %s" % (
                    name, why, time.monotonic() - start, diagnostic, fix))
            lines = out.rstrip().splitlines()
            shown = (["  ... %d earlier lines" % (len(lines) - TAIL)] if len(lines) > TAIL else []) + lines[-TAIL:]
            raise Failure("\n".join(["FAIL %s (%s, %.1f s)" % (name, why, time.monotonic() - start),
                                     "  $ " + " ".join(map(str, cmd)), *("  " + l for l in shown),
                                     "  fix: " + fix]))
        if self.verbose:
            say("ok   %s (%.1f s)" % (name, time.monotonic() - start))
        return out

    def build(self):
        find_tools()
        if self.backend == "cuda" and (ROOT / "tools/cuda_preflight.py").is_file():
            try:
                self.step("cuda-preflight", "cpu", [PY, "tools/cuda_preflight.py"],
                          "fix each FAIL line above; python3 tools/cuda_preflight.py --verbose shows every check")
            except Failure as e:
                fails = [l.strip() for l in str(e).splitlines() if l.strip().startswith("FAIL ")][1:]
                if fails and "Traceback" not in str(e):
                    raise Failure("\n".join(fails)) from None
                raise
        exe = EXES[self.backend]

        def compile():
            self.step("build " + exe, "cpu", ["make", "-s", "--no-print-directory", exe],
                      "run make %s on the worker at this commit" % exe, building=True)

        digest = cache_digest()
        if digest is None:
            compile()
            report_cache("bypass")
            return ROOT / exe
        try:
            from tools import job_cache, job_fingerprint
        except ImportError:  # shipped without the cache modules: build as before
            compile()
            report_cache("bypass")
            return ROOT / exe
        key = job_fingerprint.cache_key(ROOT, self.backend, digest)
        if key is None:  # the fingerprint could not pin the toolchain; never reuse
            compile()
            status = "bypass"
        else:
            folder = ROOT / Path(exe).parent
            if not os.path.lexists(folder):
                folder.mkdir(mode=0o755)
            if folder.is_symlink() or not folder.is_dir():
                raise Failure("%s in this commit is not a real directory, so the job cannot place %s there"
                              % (folder.relative_to(ROOT), exe))
            status = job_cache.materialize(key, ROOT / exe, compile)
        report_cache(status)
        if self.verbose:
            say("cache %s %s%s" % (status, exe, " (%s)" % key[:12] if key else ""))
        return ROOT / exe

    def render(self, args):
        exe = self.build()
        fix = "the renderer rejected the scene or arguments, or crashed; see its message above"
        if SAMPLE_RANGE in args:
            fix += "; a renderer that predates %s rejects it, so pick a newer --commit" % SAMPLE_RANGE
        self.step("render", self.resource, [exe, *args], fix)

    def fixture(self, name):
        script, extra = fixture_script(name, self.backend)
        require_script(name, script)
        exe = self.build()
        self.run_script(script, extra, exe)

    def run_script(self, script, extra, exe):
        self.step(script, self.resource, [PY, script, exe, *extra],
                  FIXES.get(script, "see the assertion above") + "; rerun python3 %s %s" % (script, exe),
                  env={"PYTHONDONTWRITEBYTECODE": "1"})

    def check(self):
        exe = self.build()
        todo = [(s, a) for s, a in CHECKS[self.backend] if (ROOT / s).is_file()]
        for script, _ in CHECKS[self.backend]:
            if not (ROOT / script).is_file() and self.verbose:
                say("skip %s: not in this commit" % script)
        if not todo:
            raise Failure("this commit has none of %s, so --check has nothing to run for %s"
                          % (", ".join(s for s, _ in CHECKS[self.backend]), self.backend))
        for script, extra in todo:
            self.run_script(script, extra, exe)


def run(args):
    if len(args) < 2:
        raise Failure(USAGE, 2)
    backend, raw = args[0], args[1]
    try:
        timeout = float(raw)
    except ValueError:
        timeout = float("nan")
    if not (math.isfinite(timeout) and timeout > 0):
        raise Failure("TIMEOUT must be a positive number of seconds, not %r" % raw, 2)
    rest, fixture, render_args = args[2:], None, None
    grouped = rest[:1] == [GROUPED]
    if grouped:
        rest = rest[1:]
        if not rest or rest[:1] == ["--fixture"]:
            raise Failure("%s applies to a render: %s scene.br frame.pfm width height spp depth seed"
                          % (GROUPED, GROUPED), 2)
        check_grouped(backend)
    fp64 = rest[:1] == [FP64]
    if fp64:
        rest = rest[1:]
        if not rest or rest[:1] == ["--fixture"]:
            raise Failure("%s applies to a render: %s scene.br frame.pfm width height spp depth seed"
                          % (FP64, FP64), 2)
        check_fp64(backend)
    sample_range = []
    if rest[:1] == [SAMPLE_RANGE]:
        sample_range, rest = rest[:3], rest[3:]
        if len(sample_range) != 3 or not rest or rest[:1] == ["--fixture"]:
            raise Failure("%s applies to a render: %s START TOTAL scene.br frame.pfm width height spp "
                          "depth seed" % (SAMPLE_RANGE, SAMPLE_RANGE), 2)
    if GROUPED in rest or FP64 in rest or SAMPLE_RANGE in rest:
        raise Failure("render flags must come first, once each, in the order %s, %s, %s START TOTAL, "
                      "before the scene" % (GROUPED, FP64, SAMPLE_RANGE), 2)
    if rest[:1] == ["--fixture"]:
        if len(rest) != 2:
            raise Failure("--fixture takes one name, as in tests/NAME.py (for example %s)"
                          % ", ".join(FIXTURES), 2)
        fixture = rest[1]
        fixture_script(fixture, "cpu")  # rejects paths, option-like and non-ASCII names before anything runs
    check_backend(backend)
    if rest and not fixture:
        render_args = parse_render(rest)
    if sample_range:
        render_args = [*check_sample_range(sample_range[1:], render_args[4]), *render_args]
    if fp64:
        render_args = [FP64, *render_args]
    if grouped:
        render_args = [GROUPED, *render_args]
    job = Job(backend, os.environ.get("BR_JOB_VERBOSE", "") not in ("", "0"))

    def expire(signum, frame):
        raise Stop(124, "timed out after %g s while %s; raise --timeout or check ./br queue on this "
                        "machine" % (timeout, job.phase))

    def hangup(signum, frame):
        raise Stop(128 + signum, "stopped by %s while %s" % (signal.Signals(signum).name, job.phase))

    signal.signal(signal.SIGALRM, expire)
    signal.signal(signal.SIGTERM, hangup)
    signal.signal(signal.SIGHUP, hangup)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        if fixture:
            job.fixture(fixture)
        elif render_args:
            job.render(render_args)
        else:
            job.check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv == ["probe"]:
            return probe()
        if argv[:1] == ["run"]:
            return run(argv[1:])
        if argv and argv[0] in ("-h", "--help", "help"):
            print(__doc__)
            return 0
        raise Failure(USAGE, 2)
    except Failure as e:
        text = str(e)
        say(text if text.startswith(("FAIL", "usage")) else "job_worker: " + text)
        return e.status
    except Stop as e:
        say("job_worker: " + e.why)
        return e.status
    except SystemExit as e:  # a cancelled queue job raises SystemExit(130)
        if e.code == 130:
            say("job_worker: cancelled with br queue cancel")
        return e.code if isinstance(e.code, int) else 1
    except KeyboardInterrupt:
        say("job_worker: interrupted")
        return 130
    except PermissionError as e:
        say("job_worker: %s" % e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
