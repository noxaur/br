# SPDX-License-Identifier: MIT
"""Compare all integer Kelvin samples in a synthetic Cycles chart through the public exporter."""
import argparse
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from cycles_parity import read_pfm

ROOT = Path(__file__).resolve().parents[1]


def check(args, folder):
    blender = [args.blender, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1"]
    subprocess.run([*blender, "-P", ROOT / "tools/blender/blackbody.py", "--", folder],
                   check=True, timeout=120)
    scene = folder / "chart.br"
    result = subprocess.run([*blender, folder / "chart.blend", "-P", ROOT / "tools/export_blender.py",
                             "--", scene], capture_output=True, text=True, timeout=120)
    log = result.stdout + result.stderr
    assert result.returncode == 0 and "export_blender: warning:" not in log, log
    reference = [tuple(map(float, row.split())) for row in (folder / "chart.txt").read_text().splitlines()]
    assert len(reference) == 16384
    for exe in args.renderer:
        output = folder / f"{exe.name}.pfm"
        subprocess.run([exe.resolve(strict=True), scene, output, "16384", "4", "1", "1", "237"],
                       check=True, timeout=120)
        pixels = read_pfm(output, 16384, 4)
        # Four independent rays per strip. A hit very close to a strip edge
        # may round across the UV boundary at this resolution.
        error, k, c = max((abs(median(p[c] for p in pixels[k::16384]) - rgb[c]), k, c)
                          for k, rgb in enumerate(reference) for c in range(3))
        print(f"{exe} blackbody peak channel error {error:.7g} at {k} K, channel {c}")
        assert error < 1e-5, (exe, k, c, error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", nargs="+", type=Path)
    parser.add_argument("--blender", default="blender")
    with tempfile.TemporaryDirectory(prefix="br-blackbody-") as root:
        check(parser.parse_args(), Path(root))
