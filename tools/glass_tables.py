"""Convert the four Cycles glass albedo arrays to Rust, preserving their values.

Run python3 tools/glass_tables.py path/to/intern/cycles/scene/shader.tables path/to/Apache-2.0.txt
with Blender revision 02f0899d78e3. This is an offline data import, never a build step.
"""
from pathlib import Path
import re
import sys

source, license_file = map(Path, sys.argv[1:])
text = source.read_text()
out = """// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-License-Identifier: Apache-2.0
// Converted from Blender 02f0899d78e3 intern/cycles/scene/shader.tables by
// tools/glass_tables.py. Only the four GGX glass arrays are retained.
// Values and axis order unchanged. See license below.
// Tabulated albedos can coincide with rounded mathematical constants.
#![allow(clippy::approx_constant)]
"""
for suffix, size in (("E", 32768), ("inv_E", 32768), ("Eavg", 1024), ("inv_Eavg", 1024)):
    body = text.split(f"table_ggx_glass_{suffix}[{size}] = {{", 1)[1].split("}", 1)[0]
    values = re.findall(r"([0-9]+[.][0-9]+)f", body)
    assert len(values) == size
    out += f"\n#[rustfmt::skip]\npub static {suffix.upper()}: [f32; {size}] = [\n"
    for start in range(0, size, 8):
        out += "    " + ", ".join(values[start:start+8]) + ",\n"
    out += "];\n"
out += "\n" + "".join(("// " + line).rstrip() + "\n" for line in license_file.read_text().splitlines())
(Path(__file__).resolve().parents[1] / "src/materials/glass_tables.rs").write_text(out)
