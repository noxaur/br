"""Public reference pairing contract. No Blender, renderer or private assets needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cycles_parity import provenance, require_match


class ReferencePairing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scene = Path(tmp.name) / "scene.br"
        self.scene.write_text("camera 0 0 1 0 0 0 0 1 0 45\nworld 1 0 0\n")
        self.asset = Path(tmp.name) / "colors.ppm"
        self.asset.write_bytes(b"P6\n1 1\n255\n\xff\x00\x00")
        self.settings = dict(frame=24, camera="Camera", width=8, height=6, depth=3,
                             color_space="scene-linear", inputs=[self.asset])
        self.reference = json.loads(json.dumps(dict(self.record(), seed=19, spp=512)))

    def record(self, **changes):
        return provenance(self.scene, **dict(self.settings, **changes))

    def test_independent_sampling_is_allowed(self):
        require_match(self.reference, dict(self.record(), seed=37, spp=16))

    def test_stale_frame_or_different_view_is_rejected(self):
        for key, value in dict(frame=1, camera="Other", width=9, height=5, depth=1, color_space="sRGB").items():
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                require_match(self.reference, self.record(**{key: value}))

    def test_missing_metadata_is_rejected_on_either_side(self):
        for key in self.record():
            incomplete = self.record()
            del incomplete[key]
            with self.subTest(key=key):
                with self.assertRaisesRegex(AssertionError, key):
                    require_match(self.reference, incomplete)
                with self.assertRaisesRegex(AssertionError, key):
                    require_match(incomplete, self.record())

    def test_changed_scene_or_asset_at_same_path_is_rejected(self):
        changed = [(self.scene, b"camera 0 0 1 0 0 0 0 1 0 45\nworld 0 1 0\n"),
                   (self.asset, b"P6\n1 1\n255\n\x00\xff\x00")]
        for path, content in changed:
            old = path.read_bytes()
            path.write_bytes(content)
            with self.subTest(path=path.name), self.assertRaises(AssertionError):
                require_match(self.reference, self.record())
            path.write_bytes(old)
