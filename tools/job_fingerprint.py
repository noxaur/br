#!/usr/bin/env python3
"""Cache keys for br job builds: what a built renderer depends on besides its source. Stdlib only.

  cache_key(root, backend, source_digest) -> 64 hex characters, or None

source_digest is the trusted SHA-256 of the pinned git archive the transport delivered, so the
checkout itself is not hashed again. The key adds the backend, OS and architecture, the toolchain
Cargo would use from root (rustc -vV and cargo -vV under rust-toolchain.toml, plus any rustc
wrapper), the native C/C++ compiler and linker, the environment that changes flags or tools
(target-specific overrides and make's command-line overrides included), the Cargo config files
Cargo reads from root, on macOS the SDK and Xcode linker, for Metal the OS build and
Metal.framework that compile its shaders at run time, and for CUDA nvcc. Each tool is named by
what it reports and by the file PATH resolves it to (real path, size, modification time), so
putting a different tool first on PATH changes the key while symlinked spellings of one install
(rustup proxies, Homebrew's bin links) do not.

None means the identity is uncertain and the caller must bypass the cache: a required tool is
missing, a probe fails or times out, a config file cannot be read, or an override names a tool
the key cannot pin (a linker in RUSTFLAGS or Cargo config, rustc or tools set in Cargo config,
compiler overrides with extra words, MAKEFILES). Probes run concurrently with short timeouts and
never compile anything, nor run the standalone Metal compiler. Nothing that depends on root's own
path goes into the key, so fresh temp checkouts of one commit share it. Registry, network and
credential variables are never read into the key.

  python3 tools/job_fingerprint.py ROOT BACKEND SOURCE_SHA256

prints the key, or "bypass: reason" with exit status 1, and the time taken on stderr.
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
FORMAT = 2
BACKENDS = ("cpu", "cuda", "metal")
PROBE_TIMEOUT = 10
DIGEST = re.compile(r"[0-9a-f]{64}")

# Variables read by Cargo, rustc, rustup, cc-rs, nvcc or the Apple toolchain that change a build.
ENV_NAMES = {
    "RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTC_BOOTSTRAP",
    "RUSTUP_TOOLCHAIN", "RUSTUP_HOME", "CARGO_HOME", "CARGO_ENCODED_RUSTFLAGS", "CARGO_INCREMENTAL",
    "CRATE_CC_NO_DEFAULTS", "SDKROOT", "DEVELOPER_DIR", "CUDA_PATH", "CUDA_HOME", "LIBRARY_PATH",
    "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH",
    "NVCCFLAGS", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN", "MAKEFILES",
}
ENV_PATTERNS = re.compile(
    r"(HOST_|TARGET_)?(CC|CXX|CXXSTDLIB|CFLAGS|CPPFLAGS|CXXFLAGS|LDFLAGS|AR|ARFLAGS|RANLIB|RANLIBFLAGS|NVCC)(_.+)?"
    r"|CARGO_(BUILD|TARGET|PROFILE|UNSTABLE)_.+"
    r"|[A-Z]+_DEPLOYMENT_TARGET")
# Matched above but only move output, set parallelism or change logging.
ENV_IGNORED = {"CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR",
               "CARGO_BUILD_DEP_INFO_BASEDIR", "CARGO_BUILD_JOBS", "CC_ENABLE_DEBUG_OUTPUT"}
# Never read into the key, whatever else they match.
PRIVATE = re.compile(r"CARGO_(REGISTRIES|REGISTRY|NET|HTTP|CREDENTIAL)_|TOKEN|SECRET|PASSW|CREDENTIAL|_KEY$")
# Overrides that name a tool the key does not probe.
UNPINNED_FLAGS = re.compile(r"linker|fuse-ld|ld-path|ccbin")
CONFIG_UNPINNED = re.compile(
    r"^\s*(rustc|rustc-workspace-wrapper|linker|include)\s*="
    r"|^\s*\[\s*env\s*\]|^\s*env\s*=|^\s*\[\s*env\.|linker=|fuse-ld|ld-path", re.M)
WRAPPERS = {"ccache", "sccache"}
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
        raise Uncertain("%s: %s" % (os.path.basename(args[0]), e.__class__.__name__))
    if out.returncode != 0:
        raise Uncertain("%s %s exited %d" % (os.path.basename(args[0]), args[-1], out.returncode))
    return out.stdout.decode("utf-8", "replace"), out.stderr.decode("utf-8", "replace")


def make_flags(value):
    """The parts of MAKEFLAGS that can change what make builds: command-line variable overrides
    and -e (environment overrides). Silence, job counts and the jobserver change only how it runs."""
    words = value.split()
    keep = [w for w in words if "=" in w and not w.startswith("-")]
    letters = words[0] if words and not words[0].startswith("-") and "=" not in words[0] else ""
    if "e" in letters or "--environment-overrides" in words or "-e" in words:
        keep.insert(0, "-e")
    return " ".join(keep)


def relevant_env(env):
    keep = {}
    for key, value in env.items():
        if key in ENV_IGNORED or PRIVATE.search(key):
            continue
        if key in ENV_NAMES or ENV_PATTERNS.fullmatch(key):
            keep[key] = value
    for key in ("MAKEFLAGS", "GNUMAKEFLAGS", "MAKEOVERRIDES"):
        flags = make_flags(env.get(key, ""))
        if flags:
            keep[key] = flags
    return dict(sorted(keep.items()))


def check_overrides(env):
    """Raise Uncertain for overrides that pick a tool the key does not probe."""
    if env.get("MAKEFILES", "").strip():
        raise Uncertain("MAKEFILES adds makefiles outside the checkout")
    for key, value in env.items():
        flags = key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "NVCCFLAGS",
                        "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS") or \
            re.fullmatch(r"CARGO_TARGET_.+_RUSTFLAGS", key)
        if flags and UNPINNED_FLAGS.search(value):
            raise Uncertain("%s chooses a linker or host compiler" % key)
    if env.get("NVCC_CCBIN", "").strip():
        raise Uncertain("NVCC_CCBIN chooses nvcc's host compiler")


def target_vars(name, triple, env):
    """Values of name as cc-rs looks it up for a native build, most specific first."""
    keys = (name + "_" + triple, name + "_" + re.sub(r"[-.]", "_", triple), "HOST_" + name, name)
    return [(key, env[key]) for key in keys if key in env]


def tool_command(value, what, wrappers=True):
    """Split an override into words: one tool, or ccache/sccache and one tool. Anything else,
    such as extra flags, is unusual enough to bypass."""
    try:
        words = shlex.split(value)
    except ValueError:
        raise Uncertain("%s cannot be split into words" % what)
    if len(words) == 1 or (wrappers and len(words) == 2
                           and os.path.basename(words[0]) in WRAPPERS and not words[1].startswith("-")):
        return words
    raise Uncertain("%s is empty or not a plain command" % what)


def binary(word, env):
    """Where PATH resolves word, by real path, size and modification time; no subprocess."""
    found = shutil.which(word, path=env.get("PATH", os.defpath))
    if not found:
        raise Uncertain("%s is not on PATH" % os.path.basename(word))
    real = os.path.realpath(found)
    try:
        st = os.stat(real)
    except OSError:
        raise Uncertain("cannot stat %s" % os.path.basename(word))
    return [real, st.st_size, st.st_mtime_ns]


def cargo_configs(root, env):
    """Contents of the config files Cargo reads from root, deepest first, then $CARGO_HOME.

    Paths are left out so the key does not change with the temp directory a job lands in.
    """
    home = Path(env.get("CARGO_HOME") or Path(env.get("HOME") or Path.home()) / ".cargo")
    home_real = os.path.realpath(home)
    found = []
    configured_wrapper = None
    seen = set()

    def read(folder, label):
        nonlocal configured_wrapper
        for name in ("config.toml", "config"):
            path = Path(folder) / name
            try:
                real = os.path.realpath(path)
                if real in seen or not path.exists():
                    continue
                seen.add(real)
                data = path.read_bytes()
            except OSError:
                raise Uncertain("cannot read a Cargo config file")
            text = "\n".join(l.split("#", 1)[0] for l in data.decode("utf-8", "replace").splitlines())
            if CONFIG_UNPINNED.search(text):
                raise Uncertain("a Cargo config file sets rustc, a wrapper, a linker, [env] or include")
            if "rustc-wrapper" in text:
                # Only probe a known PATH command, never execute a path from the archive.
                try:
                    import tomllib
                    build = tomllib.loads(data.decode("utf-8")).get("build", {})
                except (ImportError, ValueError):
                    raise Uncertain("cannot verify Cargo's rustc-wrapper")
                if not isinstance(build, dict) or build.get("rustc-wrapper") != "sccache":
                    raise Uncertain("unsupported Cargo rustc-wrapper")
                configured_wrapper = "sccache"
            found.append([label, name, hashlib.sha256(data).hexdigest()])

    root = Path(os.path.realpath(root))
    for depth, folder in enumerate([root] + list(root.parents)):
        dot = folder / ".cargo"
        if os.path.realpath(dot) == home_real:
            continue  # always read below as CARGO_HOME, so a job under $HOME keys like one in /tmp
        read(dot, "checkout" if depth == 0 else "ancestor")
    read(home, "cargo-home")
    return found, configured_wrapper


def find_nvcc(triple, env):
    """The nvcc cc-rs would run, resolved like tools/job_worker.py find_nvcc."""
    overrides = target_vars("NVCC", triple, env)
    path = env.get("PATH", os.defpath)
    if overrides:
        key, value = overrides[0]
        found = shutil.which(value, path=path) if value else None
        if not found:
            raise Uncertain("%s does not name an executable" % key)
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
    except (OSError, plistlib.InvalidFileException, ValueError):
        raise Uncertain("cannot read %s" % os.path.basename(path))
    return {k: data.get(k) for k in ("ProductName", "ProductVersion", "ProductVersionExtra",
                                     "ProductBuildVersion", "CFBundleVersion",
                                     "CFBundleShortVersionString") if k in data}


def macos_sdk(env, probe):
    """Identity of the SDK cc and clang link against: its settings and version files."""
    sdk = env.get("SDKROOT")
    if not sdk:
        sdk = probe(["xcrun", "--sdk", "macosx", "--show-sdk-path"])[0].strip()
    if not sdk:
        raise Uncertain("xcrun returned no SDK path")
    try:
        settings = hashlib.sha256((Path(sdk) / "SDKSettings.json").read_bytes()).hexdigest()
    except OSError:
        raise Uncertain("cannot read the SDK settings")
    return {"name": os.path.basename(os.path.realpath(sdk)), "settings": settings,
            "version": read_plist(Path(sdk) / "System/Library/CoreServices/SystemVersion.plist")}


def metal_runtime():
    """The Metal runtime is part of the OS, so its framework version and the OS build name it."""
    info = {"os": read_plist(SYSTEM_VERSION)}
    if not info["os"].get("ProductBuildVersion"):
        raise Uncertain("SystemVersion.plist has no build version")
    for path in METAL_PLISTS:
        if os.path.exists(path):
            info["metal"] = read_plist(path)
            return info
    raise Uncertain("Metal.framework has no Info.plist")


def fingerprint(root, backend, source_digest, env=None, system=None, machine=None, probe=None):
    """Everything the key hashes, as a JSON-ready dict. Raises Uncertain. Holds environment
    values, so it is for hashing only, never for printing or logging."""
    root = Path(root)
    env = dict(os.environ if env is None else env)
    system = system or sys.platform
    machine = machine or platform.machine()
    if backend not in BACKENDS:
        raise Uncertain("unknown backend %r" % backend)
    if not isinstance(source_digest, str) or not DIGEST.fullmatch(source_digest):
        raise Uncertain("source_digest is not a lowercase SHA-256 hex digest")
    if not root.is_dir():
        raise Uncertain("the checkout is not a directory")
    darwin = system == "darwin"
    if backend == "metal" and not darwin or backend == "cuda" and not system.startswith("linux"):
        raise Uncertain("%s does not build on %s" % (backend, system))
    check_overrides(env)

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

    def identify(words, args):
        """A command's report and the files it runs: a wrapper and its tool are both pinned."""
        out, err = probe(words + args)
        return {"command": [os.path.basename(w) for w in words],
                "binaries": [binary(w, env) for w in words],
                "version": (out if out.strip() else err).strip()}

    # make runs cargo from PATH; Cargo runs RUSTC, else CARGO_BUILD_RUSTC, else rustc from PATH.
    rustc = env.get("RUSTC") or env.get("CARGO_BUILD_RUSTC") or "rustc"
    tools = {"rustc": ([rustc], ["-vV"]), "cargo": (["cargo"], ["-vV"]),
             "ld": (["ld"], ["-v"] if darwin else ["--version"])}
    data["configs"], configured_wrapper = cargo_configs(root, env)
    for key, fallback in (("RUSTC_WRAPPER", "CARGO_BUILD_RUSTC_WRAPPER"),
                          ("RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER")):
        default = configured_wrapper if key == "RUSTC_WRAPPER" else None
        value = env.get(key, env.get(fallback, default))
        if value:  # empty disables the wrapper
            tools[key.lower()] = (tool_command(value, key, wrappers=False), ["--version"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        first = {k: pool.submit(identify, *v) for k, v in tools.items()}
        if darwin:
            first["sdk"] = pool.submit(macos_sdk, env, probe)
            if backend == "metal":
                first["metal"] = pool.submit(metal_runtime)
        for key, future in first.items():
            data[key] = future.result()

        host = re.search(r"^host: (\S+)$", data["rustc"]["version"], re.M)
        if not host:
            raise Uncertain("rustc -vV names no host")
        triple = host.group(1)

        # Rust links through cc unless the target's linker is overridden.
        linker_env = "CARGO_TARGET_%s_LINKER" % re.sub(r"[-.]", "_", triple).upper()
        second = {"linker": tool_command(env[linker_env], linker_env, wrappers=False)
                  if linker_env in env else ["cc"]}
        if backend != "cpu":
            # cc-rs compiles metal.mm with CXX, and nvcc uses the same compiler as -ccbin.
            cxx = target_vars("CXX", triple, env)
            second["cxx"] = tool_command(cxx[0][1], cxx[0][0]) if cxx else ["c++"]
        if backend == "cuda":
            second["nvcc"] = [find_nvcc(triple, env)]
        futures = {k: pool.submit(identify, words, ["--version"]) for k, words in second.items()}
        for key, future in futures.items():
            data[key] = future.result()
    return data


def cache_key(root, backend, source_digest, env=None, system=None, machine=None, probe=None):
    """SHA-256 hex of the job's build identity, or None when it is uncertain and the cache must be
    bypassed. env, system, machine and probe(args) -> (stdout, stderr) exist for tests."""
    try:
        return digest(fingerprint(root, backend, source_digest, env, system, machine, probe))
    except Uncertain:
        return None


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main(argv):
    import time
    if len(argv) != 3:
        print("usage: job_fingerprint.py ROOT BACKEND SOURCE_SHA256", file=sys.stderr)
        return 2
    start = time.monotonic()
    try:
        print(digest(fingerprint(Path(argv[0]), argv[1], argv[2])))
        status = 0
    except Uncertain as e:
        print("bypass: %s" % e)
        status = 1
    print("%.3fs" % (time.monotonic() - start), file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
