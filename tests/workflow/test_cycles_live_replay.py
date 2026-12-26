"""Exercise saved Cycles comparisons through the public test CLI."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CyclesLiveReplay(unittest.TestCase):
    def test_saved_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = root / "live"
            blender = root / "blender"
            blender.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
args = sys.argv[sys.argv.index("--") + 1:]
if len(args) == 3:
    folder, name, seed = args
    (Path(folder) / (name + ".cycles.json")).write_text(json.dumps([[0, 0, 0]] * 64))
else:
    Path(args[0]).write_text("world 0 0 0")
""")
            renderer = root / "renderer"
            renderer.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
assert sys.argv[-1] == "237"
Path(sys.argv[2]).write_bytes(b"PF\\n8 8\\n-1.0\\n" + bytes(64 * 12))
""")
            for path in (blender, renderer):
                path.chmod(0o755)

            def run(*args, code=0):
                result = subprocess.run([sys.executable, Path(__file__).resolve().parents[1] / "cycles_live.py",
                                         renderer, "--blender", blender, *args],
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                return result.stdout + result.stderr

            # The simulated export lacks clip_end. Its failure must stay
            # visible without preventing replay of the valid AO comparison.
            run("--only", "ao-single-sample", "--only", "clip-end", "--seed", "237", "--keep", saved, code=1)
            blender.unlink()
            frame = saved / "ao-single-sample.pfm"
            frame.write_bytes(b"previous result")
            replay = run("--replay", saved)
            self.assertIn("1 cases, 0 failed", replay)
            self.assertIn("No saved pair after export checks for clip-end", replay)
            self.assertEqual(frame.read_bytes(), b"previous result")
            self.assertIn("saved seed", run("--replay", saved, "--seed", "42", code=2))
            self.assertIn("no saved pair", run("--replay", saved, "--only", "clip-end", code=2))
            for suffix in ("br", "cycles.json"):
                path = saved / ("ao-single-sample." + suffix)
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                self.assertIn("changed scene or reference", run("--replay", saved, code=2))
                path.write_bytes(original)
