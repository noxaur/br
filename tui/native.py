"""Locate or install the native archive matching the pinned OpenTUI Rust crate."""
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import sys
import tempfile
import urllib.request
import zipfile

VERSION = "0.9.19"
DIGESTS = {
    "darwin-arm64": "101f670350c17bce1d6c286feb1ea6cc3ca537527bb0673b08755f272bebdf7b",
    "darwin-x64": "5fccf3c7533cab4bf767ec4e581bac7a16d69668a495115737998c6212fc92eb",
    "linux-arm64": "947a01c6e9766e9754fffa0b200dac11f1f0646919c6c03aa0dd65d329c238d4",
    "linux-x64": "0605fc5730ecfbd6a115ae339e1a149c03f6f65df0e3b47304d502f3110d90f3",
    "linux-arm64-musl": "1d7402526c4202902f516414aa2403ddc9c2ec985e1edad9becbdca6aabf0f5e",
    "linux-x64-musl": "99246c5c80504d0ae65e3a8af0d41870ecf452697152ac3cc83241a5c8907297",
}


def library():
    if os.getenv("OPENTUI_LIB_DIR"):
        return Path(os.environ["OPENTUI_LIB_DIR"]).resolve()
    arch = {"x86_64": "x64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
    target = f"{sys.platform}-{arch}"
    if sys.platform == "linux" and any(Path("/lib").glob("ld-musl-*.so.1")):
        target += "-musl"
    if target not in DIGESTS:
        sys.exit(f"Unsupported OpenTUI platform {target}. Set OPENTUI_LIB_DIR to a local build.")
    name = f"opentui-native-v{VERSION}-{target}"
    dest = Path("build", name).resolve()
    with dest.with_name(name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_dir():
            return dest
        url = f"https://github.com/anomalyco/opentui/releases/download/v{VERSION}/{name}.zip"
        print(f"Downloading {url}", file=sys.stderr)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            archive = Path(tmp, "native.zip")
            urllib.request.urlretrieve(url, archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGESTS[target]:
                sys.exit(f"Checksum mismatch for {name}")
            with zipfile.ZipFile(archive) as release:
                release.extractall(Path(tmp, "lib"))
            Path(tmp, "lib").rename(dest)
    return dest


if __name__ == "__main__":
    print(library())
