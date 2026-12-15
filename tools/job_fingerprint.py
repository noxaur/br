#!/usr/bin/env python3
"""Cache keys for br job builds: what a built renderer depends on besides its source. Stdlib only.

  cache_key(root, backend, source_digest) -> 64 hex characters, or None

source_digest is the trusted SHA-256 of the pinned git archive the transport delivered, so the
checkout itself is not hashed again. The key adds the backend, OS and architecture, the toolchain
Cargo would use from root (rustc -vV and cargo -vV under rust-toolchain.toml), the native C/C++
compiler and linker, the environment variables that change flags or tools (target-specific
overrides included), the Cargo config files Cargo reads from root, on macOS the SDK and Xcode
toolchain, for Metal the OS build and Metal.framework that compile its shaders at run time, and
for CUDA nvcc.

None means the identity is uncertain and the caller must bypass the cache: a required tool is
missing, a probe fails or times out, or a config file cannot be read. Probes run concurrently with
short timeouts and never compile anything, nor run the standalone Metal compiler. Nothing that
depends on root's own path goes into the key, so fresh temp checkouts of one commit share it, and
tools are identified by what they report rather than where PATH found them (rustup, Homebrew).
"""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import shlex
import shutil
import subprocess
import sys

# Bump when the key's contents change meaning, so old entries are never reused.
FORMAT = 1
BACKENDS = ("cpu", "cuda", "metal")
PROBE_TIMEOUT = 10
DIGEST = re.compile(r"[0-9a-f]{64}")

# Variables read by Cargo, rustc, rustup, cc-rs, nvcc, the Apple toolchain or the CUDA runtime.
ENV_NAMES = {
    "RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTC_BOOTSTRAP",
    "RUSTUP_TOOLCHAIN", "CARGO_HOME", "RUSTUP_HOME", "CARGO_ENCODED_RUSTFLAGS",
    "CRATE_CC_NO_DEFAULTS", "CC_SHELL_ESCAPED_FLAGS", "CC_FORCE_DISABLE", "CC_ENABLE_DEBUG_OUTPUT",
    "SDKROOT", "DEVELOPER_DIR", "CUDA_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER", "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH",
}
# Prefixes cover target-specific forms: CC_<triple>, HOST_CXX, TARGET_CFLAGS, NVCC_<triple>, ...
ENV_PREFIXES = (
    "CARGO_BUILD_", "CARGO_TARGET_", "CARGO_PROFILE_", "CARGO_UNSTABLE_", "CARGO_REGISTRIES_",
    "CARGO_NET_", "CARGO_INCREMENTAL", "CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS",
    "AR", "RANLIB", "HOST_", "TARGET_", "NVCC", "CUDAFLAGS", "MACOSX_DEPLOYMENT_TARGET",
)
# Variables under those prefixes that only move output or change logging.
ENV_IGNORED = {"CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR",
               "CARGO_BUILD_DEP_INFO_BASEDIR", "CARGO_BUILD_JOBS"}
NVCC_DIRS = ("/opt/cuda/bin", "/usr/local/cuda/bin")
SYSTEM_VERSION = "/System/Library/CoreServices/SystemVersion.plist"
METAL_PLISTS = ("/System/Library/Frameworks/Metal.framework/Versions/A/Resources/Info.plist",
                "/System/Library/Frameworks/Metal.framework/Resources/Info.plist")


class Uncertain(Exception):
    """The fingerprint cannot be trusted; bypass the cache."""


def run(args, cwd, env):
    """stdout and stderr of a successful probe, else raise Uncertain. Never prompts or installs."""
    try:
        out = subprocess.run(args, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=PROBE_TIMEOUT)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise Uncertain("%s: %s" % (args[0], e))
    if out.returncode != 0:
        raise Uncertain("%s exited %d" % (" ".join(args), out.returncode))
    return out.stdout.decode("utf-8", "replace"), out.stderr.decode("utf-8", "replace")


def relevant_env(env):
    keep = {}
    for key, value in env.items():
        if key in ENV_IGNORED:
            continue
        if key in ENV_NAMES or key.startswith(ENV_PREFIXES) or key.endswith("_DEPLOYMENT_TARGET"):
            keep[key] = value
    return dict(sorted(keep.items()))


def target_vars(name, triple, env):
    """Values of name as cc-rs looks it up for a native build, most specific first."""
    keys = (name + "_" + triple, name + "_" + re.sub(r"[-.]", "_", triple), "HOST_" + name, name)
    return [(key, env[key]) for key in keys if key in env]


def tool_command(value, what):
    """Split an override such as "ccache clang++" into words; an empty one breaks the build."""
    try:
        words = shlex.split(value)
    except ValueError:
        words = value.split()
    if not words:
        raise Uncertain("%s is set but empty" % what)
    return words


def cargo_configs(root, env):
    """Contents of the config files Cargo reads from root, deepest first, then $CARGO_HOME.

    Paths are left out so the key does not change with the temp directory a job lands in.
    """
    home = Path(env.get("CARGO_HOME") or Path(env.get("HOME") or Path.home()) / ".cargo")
    try:
        home_real = os.path.realpath(home)
    except OSError:
        home_real = str(home)
    found = []
    seen = set()

    def read(folder, label):
        for name in ("config.toml", "config"):
            path = Path(folder) / name
            try:
                real = os.path.realpath(path)
                if real in seen or not path.exists():
                    continue
                seen.add(real)
                found.append([label, name, hashlib.sha256(path.read_bytes()).hexdigest()])
            except OSError as e:
                raise Uncertain("cannot read %s: %s" % (path, e))

    root = Path(os.path.realpath(root))
    for depth, folder in enumerate([root] + list(root.parents)):
        dot = folder / ".cargo"
        if os.path.realpath(dot) == home_real:
            continue  # always read below as CARGO_HOME, so a job under $HOME keys like one in /tmp
        read(dot, "checkout" if depth == 0 else "ancestor")
    read(home, "cargo-home")
    return found


def find_nvcc(triple, env):
    """The nvcc cc-rs would run, resolved like tools/job_worker.py find_nvcc."""
    overrides = target_vars("NVCC", triple, env)
    path = env.get("PATH")
    if overrides:
        key, value = overrides[0]
        if value == "":
            raise Uncertain("%s is set but empty" % key)
        found = shutil.which(value, path=path)
        if not found:
            raise Uncertain("%s=%s is not an executable" % (key, value))
        return found
    found = shutil.which("nvcc", path=path)
    for folder in NVCC_DIRS:
        found = found or shutil.which("nvcc", path=folder)
    if not found:
        raise Uncertain("nvcc not found")
    return found


def read_plist(path):
    try:
        with open(path, "rb") as f:
            data = plistlib.load(f)
    except (OSError, plistlib.InvalidFileException, ValueError) as e:
        raise Uncertain("cannot read %s: %s" % (path, e))
    return {k: data.get(k) for k in ("ProductName", "ProductVersion", "ProductBuildVersion",
                                     "CFBundleVersion", "CFBundleShortVersionString")
            if k in data}


def macos_sdk(root, env, probe):
    """Identity of the SDK cc and clang link against: its settings and version files."""
    sdk = env.get("SDKROOT")
    if not sdk:
        sdk = probe(["xcrun", "--sdk", "macosx", "--show-sdk-path"])[0].strip()
    if not sdk:
        raise Uncertain("xcrun returned no SDK path")
    try:
        settings = hashlib.sha256((Path(sdk) / "SDKSettings.json").read_bytes()).hexdigest()
    except OSError as e:
        raise Uncertain("cannot read the SDK settings: %s" % e)
    return {"settings": settings,
            "version": read_plist(Path(sdk) / "System/Library/CoreServices/SystemVersion.plist")}


def metal_runtime():
    """The Metal runtime is part of the OS, so its framework version and the OS build name it."""
    info = {"os": read_plist(SYSTEM_VERSION)}
    for path in METAL_PLISTS:
        if os.path.exists(path):
            info["metal"] = read_plist(path)
            break
    else:
        raise Uncertain("Metal.framework has no Info.plist")
    return info


def fingerprint(root, backend, source_digest, env=None, system=None, machine=None, probe=None):
    """Everything the key hashes, as a JSON-ready dict. Raises Uncertain."""
    root = Path(root)
    env = dict(os.environ if env is None else env)
    system = system or sys.platform
    machine = machine or platform.machine()
    if backend not in BACKENDS:
        raise Uncertain("unknown backend %r" % backend)
    if not isinstance(source_digest, str) or not DIGEST.fullmatch(source_digest):
        raise Uncertain("source_digest is not a lowercase SHA-256 hex digest")
    if not root.is_dir():
        raise Uncertain("%s is not a directory" % root)
    darwin = system == "darwin"
    if backend == "metal" and not darwin or backend == "cuda" and not system.startswith("linux"):
        raise Uncertain("%s does not build on %s" % (backend, system))

    # A missing pinned toolchain must fail the probe, not download for minutes.
    probe_env = dict(env, RUSTUP_AUTO_INSTALL="0", LC_ALL="C", LANG="C")
    if probe is None:
        def probe(args):
            return run(args, root, probe_env)

    data = {"format": FORMAT, "backend": backend, "source": source_digest, "system": system,
            "machine": machine, "env": relevant_env(env)}
    if hasattr(os, "confstr"):
        try:
            data["libc"] = os.confstr("CS_GNU_LIBC_VERSION")
        except (ValueError, OSError):
            data["libc"] = None

    rustc = env.get("RUSTC") or "rustc"
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        first = {
            "rustc": pool.submit(probe, [rustc, "-vV"]),
            "cargo": pool.submit(probe, [env.get("CARGO") or "cargo", "-vV"]),
            "configs": pool.submit(cargo_configs, root, env),
        }
        if darwin:
            first["ld"] = pool.submit(probe, ["ld", "-v"])
            first["sdk"] = pool.submit(macos_sdk, root, env, probe)
            if backend == "metal":
                first["metal"] = pool.submit(metal_runtime)
        else:
            first["ld"] = pool.submit(probe, ["ld", "--version"])
        results = {k: f.result() for k, f in first.items()}

        rustc_out = results["rustc"][0]
        host = re.search(r"^host: (\S+)$", rustc_out, re.M)
        if not host:
            raise Uncertain("rustc -vV names no host")
        triple = host.group(1)
        data["rustc"] = rustc_out
        data["cargo"] = results["cargo"][0]
        data["cargo_configs"] = results["configs"]
        data["ld"] = "".join(results["ld"]).strip()
        for key in ("sdk", "metal"):
            if key in results:
                data[key] = results[key]

        # Rust links through cc unless the target's linker is overridden.
        linker_env = "CARGO_TARGET_%s_LINKER" % re.sub(r"[-.]", "_", triple).upper()
        tools = {"linker": tool_command(env[linker_env], linker_env) if linker_env in env
                 else ["cc"]}
        if backend != "cpu":
            # cc-rs compiles metal.mm with CXX, and nvcc uses the same compiler as -ccbin.
            cxx = target_vars("CXX", triple, env)
            tools["cxx"] = tool_command(cxx[0][1], cxx[0][0]) if cxx else ["c++"]
        if backend == "cuda":
            tools["nvcc"] = [find_nvcc(triple, env)]
        second = {k: pool.submit(probe, words + ["--version"]) for k, words in tools.items()}
        for key, future in second.items():
            out, err = future.result()
            text = out if out.strip() else err
            data[key] = {"command": [os.path.basename(tools[key][0])] + tools[key][1:],
                         "version": text.strip()}
    return data


def cache_key(root, backend, source_digest, env=None, system=None, machine=None, probe=None):
    """SHA-256 hex of the job's build identity, or None when it is uncertain and the cache must be
    bypassed. env, system, machine and probe(args) -> (stdout, stderr) exist for tests."""
    try:
        data = fingerprint(root, backend, source_digest, env, system, machine, probe)
    except Uncertain:
        return None
    blob = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


if __name__ == "__main__":
    import time
    if len(sys.argv) != 4:
        sys.exit("usage: job_fingerprint.py ROOT BACKEND SOURCE_SHA256")
    start = time.monotonic()
    try:
        detail = fingerprint(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    except Uncertain as e:
        sys.exit("bypass: %s" % e)
    print(json.dumps(detail, indent=2, sort_keys=True))
    print(cache_key(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
    print("%.3fs" % (time.monotonic() - start), file=sys.stderr)
