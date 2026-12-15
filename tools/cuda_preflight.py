#!/usr/bin/env python3
"""Check that this machine can build and run the CUDA backend before testing.

    python3 tools/cuda_preflight.py   # or: make cuda-preflight

Checks, in order:
  nvcc     NVCC or nvcc on PATH runs and reports its release
  headers  nvcc preprocesses #include <cuda_runtime.h> with Cargo's host compiler
  cudart   Cargo can link libcudart_static from where build.rs and cc-rs look
  gpu      a probe built with NVCCFLAGS sees a device and runs a kernel on it

Like cc-rs, nvcc gets -ccbin=<CXX, or c++>, which overrides NVCC_CCBIN.

Prints one line per check and a fix for each failure. Exits 1 if any check
fails. Stdlib only. The CPU backend needs none of this.
"""
import os
import functools
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LIB = 'libcudart_static.a'
WRAPPERS = {'ccache', 'sccache', 'distcc', 'cachepot', 'buildcache'}
HOST_ERROR = re.compile(r'host compiler|unsupported (GNU|clang|Microsoft)|ccbin', re.I)

PROBE = r'''#include <cstdio>
#include <cuda_runtime.h>
__global__ void one(int* p) { *p = 1; }
static int fail(const char* what, cudaError_t e) {
  printf("error %s %d %s: %s\n", what, (int)e, cudaGetErrorName(e), cudaGetErrorString(e));
  return 1;
}
int main() {
  int driver = 0, runtime = 0, n = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  printf("versions %d %d\n", driver, runtime);
  cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess) return fail("count", e);
  cudaDeviceProp p;
  if ((e = cudaGetDeviceProperties(&p, 0)) != cudaSuccess) return fail("properties", e);
  printf("device %d %d.%d %s\n", n, p.major, p.minor, p.name);
  int *d, h = 0;
  if ((e = cudaMalloc(&d, sizeof h)) != cudaSuccess) return fail("malloc", e);
  one<<<1, 1>>>(d);
  if ((e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
  if ((e = cudaMemcpy(&h, d, sizeof h, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy", e);
  cudaFree(d);
  if (h != 1) { printf("error result 0 none: kernel wrote %d instead of 1\n", h); return 1; }
  return 0;
}
'''


def version(v):
    return f'{v // 1000}.{v % 1000 // 10}'


@functools.lru_cache(maxsize=None)
def host_triple():
    """Rust's host target, which a native Cargo build compiles for."""
    try:
        out = subprocess.run(['rustc', '-vV'], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r'^host: (\S+)$', out, re.M)
        if m:
            return m.group(1)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return f'{platform.machine()}-unknown-linux-gnu'


def target_env(env, name, target=None):
    """cc-rs and build.rs read NAME_<target>, NAME_<target with underscores>, HOST_NAME, then NAME."""
    target = target or host_triple()
    underscored = target.replace('-', '_').replace('.', '_')
    for key in (f'{name}_{target}', f'{name}_{underscored}', f'HOST_{name}', name):
        if key in env:
            return key, env[key]
    return None, None


def host_cxx(env=os.environ):
    """Return (compiler, origin) for the -ccbin cc-rs passes to nvcc."""
    key, value = target_env(env, 'CXX')
    words = shlex.split(value or '')
    if words and words[0] in WRAPPERS:
        words = words[1:]
    return (words[0], key) if words else ('c++', 'default')


def host_hint(text, cxx, origin):
    """Point a host compiler failure at CXX, which Cargo uses for -ccbin."""
    if not HOST_ERROR.search(text):
        return None
    where = 'the default c++' if origin == 'default' else f'{origin}'
    return (f'nvcc rejected host compiler {cxx} ({where}), which Cargo passes as -ccbin. '
            f'Set CXX to a host compiler this nvcc supports, for example CXX=g++-14')


def find_nvcc(env=os.environ, which=shutil.which):
    """Return (path, None) or (None, reason) the way cc-rs resolves nvcc."""
    key, value = target_env(env, 'NVCC')
    if value == '':
        return None, f'{key} is set but empty, so Cargo cannot find nvcc. Unset it or set it to the nvcc path'
    if value is not None:
        path = which(value)
        return (path, None) if path else (None, f'{key}={value} is not an executable')
    path = which('nvcc')
    return (path, None) if path else (
        None, 'nvcc is not on PATH. Install the CUDA toolkit (on Arch: pacman -S cuda, '
              'then add /opt/cuda/bin to PATH) or set NVCC to its path')


def first_error(text, limit=3):
    lines = [l for l in text.splitlines() if l.strip()]
    hits = [l for l in lines if re.search(r'error|fatal|not found|unsupported', l, re.I)]
    return ' | '.join((hits or lines)[:limit]) or 'no output'


def dryrun_dirs(nvcc, ccbin, source):
    """Include and library directories nvcc would pass, from --dryrun."""
    r = subprocess.run([nvcc, ccbin, '--dryrun', str(source), '-o', os.devnull],
                       capture_output=True, text=True, timeout=60)
    found = {}
    for key in ('INCLUDES', 'LIBRARIES'):
        m = re.search(r'^#\$ %s=(.*)$' % key, r.stdout + r.stderr, re.M)
        found[key] = [os.path.normpath(p[2:]) for p in shlex.split(m.group(1))
                      if p.startswith(('-I', '-L')) and len(p) > 2] if m else []
    return found['INCLUDES'], found['LIBRARIES']


def rustflag_dirs(env):
    if env.get('CARGO_ENCODED_RUSTFLAGS'):
        flags = env['CARGO_ENCODED_RUSTFLAGS'].split('\x1f')
    else:
        flags = env.get('RUSTFLAGS', '').split()
    dirs = []
    for i, f in enumerate(flags):
        d = flags[i + 1] if f == '-L' and i + 1 < len(flags) else f[2:] if f.startswith('-L') else None
        if d:
            dirs.append(d.split('=', 1)[1] if '=' in d else d)
    return dirs


def linker_dirs(env):
    dirs = [d for d in env.get('LIBRARY_PATH', '').split(':') if d]
    try:
        out = subprocess.run(['cc', '-print-search-dirs'], capture_output=True,
                             text=True, timeout=10).stdout
        m = re.search(r'^libraries: =?(.*)$', out, re.M)
        dirs += m.group(1).split(':') if m else []
    except (OSError, subprocess.TimeoutExpired):
        pass
    return dirs


def cc_dir(nvcc, machine=None):
    """The one directory cc-rs adds for cudart: <nvcc dir>/../targets/<arch>-linux/lib."""
    arch = machine or platform.machine()
    root = Path(nvcc).parent / '..' / 'targets'
    d = root / f'{arch}-linux'
    if not d.exists() and arch == 'aarch64':
        d = root / 'sbsa-linux'
    return d / 'lib'


def check_cudart(nvcc, nvcc_libs, env=os.environ):
    """Return (ok, message) for whether Cargo's link of -lcudart_static will resolve.

    cc-rs adds <nvcc>/../targets/<arch>-linux/lib, build.rs adds the -L directories
    nvcc --dryrun reports, and RUSTFLAGS and the linker add their own."""
    searched = [str(cc_dir(nvcc))] + list(nvcc_libs) + rustflag_dirs(env) + linker_dirs(env)
    for d in searched:
        if (Path(d) / LIB).is_file():
            return True, f'{LIB} in {os.path.normpath(d)}'
    return False, (f'{LIB} is missing from the toolkit and linker paths. Install the CUDA '
                   f'runtime libraries for this nvcc, then pass their directory with RUSTFLAGS="-L DIR"')


def gpu_hint(code, driver=None, env=os.environ, dev=Path('/dev')):
    """driver is cudaDriverGetVersion's result, 0 when no driver library loaded, None if unknown."""
    if driver == 0 or not (dev / 'nvidiactl').exists():
        return 'no NVIDIA driver is loaded (/dev/nvidiactl or libcuda is missing). Install it or load the nvidia module'
    if code == 100:  # cudaErrorNoDevice
        if env.get('CUDA_VISIBLE_DEVICES') is not None:
            return (f'no GPU matches CUDA_VISIBLE_DEVICES={env["CUDA_VISIBLE_DEVICES"]!r}. '
                    f'Unset it or use an index from nvidia-smi -L')
        return 'the driver sees no CUDA GPU. Check nvidia-smi'
    if code == 35:  # cudaErrorInsufficientDriver
        return 'the NVIDIA driver is older than this CUDA runtime. Update the driver or use an older toolkit'
    if code in (209, 222, 218):  # no kernel image, unsupported PTX, invalid PTX
        return 'NVCCFLAGS targets an architecture this GPU or driver cannot run. Drop -arch or match the GPU'
    nodes = sorted(dev.glob('nvidia*'))
    if nodes and not all(os.access(n, os.R_OK | os.W_OK) for n in nodes if n.is_char_device()):
        return 'this user cannot open /dev/nvidia*. Add it to the group that owns them'
    return 'check nvidia-smi and the driver log (journalctl -k | grep -i nvrm)'


def main():
    failed = False

    def report(name, ok, text):
        nonlocal failed
        failed |= ok is False
        mark = 'ok  ' if ok else 'skip' if ok is None else 'FAIL'
        print(f'{mark} {name:8} {text}', flush=True)

    nvcc, reason = find_nvcc()
    if not nvcc:
        report('nvcc', False, reason)
        for name in ('headers', 'cudart', 'gpu'):
            report(name, None, 'needs nvcc')
        return 1
    r = subprocess.run([nvcc, '--version'], capture_output=True, text=True, timeout=60)
    release = re.search(r'release ([\d.]+), V([\d.]+)', r.stdout)
    if r.returncode or not release:
        report('nvcc', False, f'{nvcc} --version failed: {first_error(r.stdout + r.stderr)}')
        return 1
    report('nvcc', True, f'{release.group(2)} at {nvcc}')

    with tempfile.TemporaryDirectory(prefix='br-cuda-preflight-') as tmp:
        src = Path(tmp) / 'probe.cu'
        src.write_text(PROBE)
        cxx, origin = host_cxx()
        ccbin = f'-ccbin={cxx}'
        includes, libs = dryrun_dirs(nvcc, ccbin, src)
        r = subprocess.run([nvcc, ccbin, '-std=c++17', '-E', str(src), '-o', os.devnull],
                           capture_output=True, text=True, timeout=120)
        headers = r.returncode == 0
        report('headers', headers, f'cuda_runtime.h with {ccbin}' if headers else
               f'nvcc cannot preprocess cuda_runtime.h ({first_error(r.stderr)}). ' + (
                   host_hint(r.stderr, cxx, origin) or
                   f'Searched {", ".join(includes) or "no include directories"}. Install the CUDA runtime headers'))

        if sys.platform.startswith('linux'):
            report('cudart', *check_cudart(nvcc, libs))
        else:
            report('cudart', None, 'only checked on Linux')

        if not headers:
            report('gpu', None, 'needs cuda_runtime.h')
            return 1
        exe = Path(tmp) / 'probe'
        flags = shlex.split(os.environ.get('NVCCFLAGS', ''))
        r = subprocess.run([nvcc, ccbin, '-std=c++17', *flags, str(src), '-o', str(exe)],
                           capture_output=True, text=True, timeout=300)
        if r.returncode:
            hint = host_hint(r.stderr, cxx, origin)
            report('gpu', False, f'nvcc could not build the probe: {first_error(r.stderr)}' + (f'. {hint}' if hint else ''))
            return 1
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            report('gpu', False, 'the probe did not finish in 120 s. Check nvidia-smi for a hung GPU')
            return 1
        out = r.stdout
        versions = re.search(r'^versions (\d+) (\d+)$', out, re.M)
        drv = f'driver CUDA {version(int(versions.group(1)))}, runtime {version(int(versions.group(2)))}' if versions else ''
        err = re.search(r'^error (\w+) (-?\d+) (\S+): (.*)$', out, re.M)
        device = re.search(r'^device (\d+) (\S+) (.*)$', out, re.M)
        if r.returncode == 0 and device:
            report('gpu', True, f'{device.group(3)} (sm_{device.group(2).replace(".", "")}, '
                                f'{device.group(1)} visible), {drv}, kernel ran')
        elif err:
            report('gpu', False, f'{err.group(1)} failed with {err.group(3)} ({err.group(4)}); {drv}. '
                                 f'{gpu_hint(int(err.group(2)), int(versions.group(1)) if versions else None)}')
        else:
            report('gpu', False, f'probe exited {r.returncode}: {first_error(out + r.stderr)}')
    if not failed:
        print('CUDA preflight passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
