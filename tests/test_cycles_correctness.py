# SPDX-License-Identifier: MIT
"""Exercise the public audit command with failed and synthetic renderer output."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AuditExitStatus(unittest.TestCase):
    def test_open_case_requires_a_measurement(self):
        script = Path(__file__).with_name("cycles_correctness.py")
        with tempfile.TemporaryDirectory() as tmp:
            renderer = Path(tmp) / "renderer"
            for mode, status, code in (("crash", "FAIL", 1), ("truncated", "FAIL", 1),
                                       ("black", "FAIL", 1), ("uniform", "OPEN", 0), ("strict", "OPEN", 1)):
                with self.subTest(mode=mode):
                    renderer.write_text(f"""#!/usr/bin/env python3
import struct, sys
mode = {mode!r}
if mode == 'crash':
    sys.exit(7)
with open(sys.argv[-6], 'wb') as frame:
    frame.write(b'PF\\n48 48\\n-1.0\\n')
    if mode != 'truncated':
        frame.write(struct.pack('<f', float(mode != 'black')) * (48 * 48 * 3))
""")
                    renderer.chmod(0o755)
                    saved = Path(tmp) / mode
                    cmd = [sys.executable, script, renderer, "--only", "bokeh-polygon", "--save", saved]
                    if mode == "strict":
                        cmd.append("--strict")
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                    record = json.loads((saved / "failure.json").read_text(), parse_constant=self.fail)
                    row, = record["results"]
                    self.assertEqual(row["status"], status)
                    self.assertEqual(row["measured"] is None, status == "FAIL")
                    self.assertTrue((saved / record["commands"][0]["scene"]).is_file())

    def test_depth_outlier_and_spot_sampling(self):
        script = Path(__file__).with_name("cycles_correctness.py")
        with tempfile.TemporaryDirectory() as tmp:
            renderer = Path(tmp) / "renderer"
            renderer.write_text("""#!/usr/bin/env python3
import struct, sys
pixels = [5.] + [0.] * 63 if '--pass' in sys.argv else [0.1471105] * 64
with open(sys.argv[-6], 'wb') as frame:
    frame.write(b'PF\\n8 8\\n-1.0\\n')
    for value in pixels:
        frame.write(struct.pack('<f', value) * 3)
""")
            renderer.chmod(0o755)
            for name, code in (("depth-on-axis", 1), ("depth-perspective", 1), ("spot-inside-sphere", 0)):
                with self.subTest(name=name):
                    result = subprocess.run([sys.executable, script, renderer, "--only", name, "--strict",
                                             "--seed", "21", "--artifacts", tmp],
                                            capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                    self.assertIn("br 0 " if code else "FIXED", result.stdout)
