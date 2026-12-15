"""Executable tests for dense_check.py: synthetic controls plus the existing real room/offset frames (no renders).
Run from the bundle root:  python3 -B -m unittest -v tests/test_dense_check.py   (single-threaded)
Synthetic 'metal' sets only exercise plumbing; they are not Metal output."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import dense_check as D  # noqa: E402

W, H = D.W, D.H
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
SIGMA_REF = 0.01                       # relative per-sample noise of a 512 spp Cycles ref (synthetic)
SIGMA_T = SIGMA_REF * (128 * 3) ** .5  # 4 spp frame, production variance 3x Cycles per-sample variance (model default assumes 4x)


def base():
    y, x = np.mgrid[0:H, 0:W]
    g = 0.25 + 0.6 * np.exp(-(((x - 320) / 180.) ** 2 + ((y - 240) / 120.) ** 2)) + 0.08 * np.sin(x / 40.) * np.cos(y / 30.)
    r = np.stack([g, 0.9 * g, 0.8 * g], -1)
    r[:, :100] = 0  # black strip like a real scene's background
    return r


def noisy(r, sigma, seed):
    return np.clip(r * (1 + sigma * np.random.default_rng(seed).standard_normal(r.shape)), 0, None).astype("<f4")


def write_pfm(p, a):
    Path(p).write_bytes(D.HEADER + np.ascontiguousarray(a, "<f4").tobytes())


def write_scene(p, quads=64, extra=(), drop=()):
    lines = ["camera 0 -6 2.4 0 0 1 0 0 1 35", "world 0 0 0", "mat gray 0.7 0.7 0.7"]
    for i in range(quads):
        x, y = (i % 8) * .5, (i // 8) * .5
        lines += [f"tri gray {x} {y} 0 {x + .4} {y} 0 {x + .4} {y + .4} 0", f"tri gray {x} {y} 0 {x + .4} {y + .4} 0 {x} {y + .4} 0"]
    lines += ["point -1 -1 3 20 20 20"]
    lines = [l for l in lines if not any(l.startswith(d) for d in drop)] + list(extra)
    Path(p).write_text("\n".join(lines) + "\n")


class Env:
    def __init__(self, tc, **scene_kw):
        self.d = Path(tempfile.mkdtemp(prefix="dense-test-"))
        tc.addCleanup(shutil.rmtree, self.d, True)
        self.scene, self.A, self.B, self.json = self.d / "dense.br", self.d / "A.pfm", self.d / "B.pfm", self.d / "out.json"
        write_scene(self.scene, **scene_kw)
        self.r = base()
        write_pfm(self.A, noisy(self.r, SIGMA_REF, 1))
        write_pfm(self.B, noisy(self.r, SIGMA_REF, 2))

    def frame(self, name, arr):
        p = self.d / name
        write_pfm(p, arr)
        return p

    def triple(self, label, seed, lin=None, auto=None, forced=None):
        lin = noisy(self.r, SIGMA_T, seed) if lin is None else lin
        paths = {"linear": self.frame(f"{label}_linear.pfm", lin),
                 "auto": self.frame(f"{label}_auto.pfm", lin if auto is None else auto),
                 "forced": self.frame(f"{label}_forced.pfm", lin if forced is None else forced)}
        return f"{label}=" + ",".join(f"{k}:{v}" for k, v in paths.items()), paths

    def run(self, sets, *extra, check_json=True):
        a = [sys.executable, "-I", str(ROOT / "dense_check.py"), "--scene", self.scene, "--ref-a", self.A, "--ref-b", self.B, "--json", self.json]
        for s in sets:
            a += ["--set", s]
        p = subprocess.run([str(x) for x in a + list(extra)], capture_output=True, text=True, env=ENV)
        return p.returncode, p.stdout + p.stderr, (json.loads(self.json.read_text()) if self.json.exists() else None)


class TestSyntheticControls(unittest.TestCase):
    def test_pass_cuda_and_metal_pairs(self):
        e = Env(self)
        rc, out, j = e.run([e.triple("cuda", 37)[0], e.triple("metal", 38)[0]])
        self.assertEqual((rc, j["status"]), (0, "pass"), out)
        self.assertEqual(sorted(j["sets"]), ["cuda", "metal"])
        self.assertTrue(all(i["byte_identical"] for s in j["sets"].values() for i in s["identity"].values()))

    def test_one_ulp_difference_in_auto_is_hard_failure(self):
        e = Env(self)
        lin = noisy(e.r, SIGMA_T, 37)
        auto = lin.copy()
        auto[200, 300, 1] = np.nextafter(auto[200, 300, 1], np.float32(10))
        rc, out, j = e.run([e.triple("cuda", 37, lin=lin, auto=auto)[0]])
        self.assertEqual(rc, 1, out)
        i = j["sets"]["cuda"]["identity"]["auto"]
        self.assertEqual((i["differing_pixels"], i["differing_values"], i["max_abs_at"]["x"], i["max_abs_at"]["y"]), (1, 1, 300, 200))
        self.assertEqual(i["diff_tiles"][0]["tile"], [300 // 32, 200 // 32])
        self.assertTrue(j["sets"]["cuda"]["identity"]["forced"]["byte_identical"])
        self.assertIn("HARD FAIL", out)

    def test_block_difference_in_forced_reports_pixels_and_location(self):
        e = Env(self)
        lin = noisy(e.r, SIGMA_T, 37)
        forced = lin.copy()
        forced[64:128, 96:160] *= 0.9
        want = int((forced != lin).any(-1).sum())
        rc, out, j = e.run([e.triple("cuda", 37, lin=lin, forced=forced)[0]])
        self.assertEqual(rc, 1, out)
        i = j["sets"]["cuda"]["identity"]["forced"]
        self.assertEqual(i["differing_pixels"], want)
        self.assertEqual(i["bbox_xyxy"], [100, 64, 160, 128])  # columns < 100 are the black strip, unchanged by scaling
        self.assertTrue(all(3 <= t["tile"][0] <= 4 and 2 <= t["tile"][1] <= 3 for t in i["diff_tiles"]))
        self.assertGreater(i["max_abs_err"], 0)

    def test_metal_pair_failure_fails_run_even_if_cuda_pair_is_identical(self):
        e = Env(self)
        lin = noisy(e.r, SIGMA_T, 38)
        bad = lin.copy()
        bad[10:20, 400:410] += 0.5
        rc, out, j = e.run([e.triple("cuda", 37)[0], e.triple("metal", 38, lin=lin, auto=bad)[0]])
        self.assertEqual(rc, 1, out)
        self.assertTrue(j["sets"]["cuda"]["identity"]["auto"]["byte_identical"])
        self.assertFalse(j["sets"]["metal"]["identity"]["auto"]["byte_identical"])

    def test_localized_error_shared_by_all_frames_is_reported_as_outlier_not_failure(self):
        e = Env(self)
        lin = noisy(e.r, SIGMA_T, 37)
        lin[224:256, 320:352] *= 0.88  # tile (10, 7): identical in linear/auto/forced, so only Cycles can see it
        rc, out, j = e.run([e.triple("cuda", 37, lin=lin)[0]])
        self.assertEqual((rc, j["status"]), (0, "pass_with_outliers"), out)
        bad = {g["id"] for g in j["diagnostics"] if not g["ok"]}
        self.assertIn("cuda/linear/tile max|z|<=", bad)
        self.assertNotIn("cuda/linear/max|bias_z| (R,G,B,Y)<=", bad, "global numbers must not see a one-tile error")
        w = j["sets"]["cuda"]["frames"]["linear"]["stats"]["tiles"]["worst"][0]
        self.assertEqual((w["tile"], w["flagged"]), ([10, 7], True))
        self.assertIn("OUTLIER", out)
        self.assertIn("not enforced", out)
        rc, out, j = e.run([e.triple("cuda", 37, lin=lin)[0]], "--enforce-noise-gates")
        self.assertEqual((rc, j["status"]), (1, "fail"), out)

    def test_global_gain_is_seen_by_signed_bias_not_tiles(self):
        e = Env(self)
        lin = noisy(e.r, SIGMA_T, 37) * np.float32(1.01)
        rc, out, j = e.run([e.triple("cuda", 37, lin=lin)[0]], "--enforce-noise-gates")
        self.assertEqual(rc, 1, out)
        bad = {g["id"] for g in j["diagnostics"] if not g["ok"]}
        self.assertIn("cuda/linear/max|bias_z| (R,G,B,Y)<=", bad)
        self.assertNotIn("cuda/linear/tile max|z|<=", bad)
        self.assertTrue(all(g["ok"] for g in j["hard_gates"]))
        self.assertGreater(j["sets"]["cuda"]["frames"]["linear"]["stats"]["bias_rgby"][3], 0.005)

    def test_near_copy_of_reference_is_flagged_low_noise_outlier(self):
        e = Env(self)
        lin = np.clip(np.fromfile(e.A, "<f4", offset=len(D.HEADER)).reshape(H, W, 3) * (1 + 1e-4 * np.random.default_rng(5).standard_normal((H, W, 3))), 0, None).astype("<f4")
        rc, out, j = e.run([e.triple("cuda", 37, lin=lin)[0]])
        self.assertEqual((rc, j["status"]), (0, "pass_with_outliers"), out)
        self.assertIn("cuda/linear/global_l2/noise>=", {g["id"] for g in j["diagnostics"] if not g["ok"]})

    def test_exact_reference_copy_invalid(self):
        e = Env(self)
        lin = np.fromfile(e.A, "<f4", offset=len(D.HEADER)).reshape(H, W, 3)
        rc, out, _ = e.run([e.triple("cuda", 37, lin=lin)[0]])
        self.assertEqual(rc, 3, out)
        self.assertIn("reference leaked", out)

    def test_invalid_frames(self):
        e = Env(self)
        for what in ("nan", "neg", "hdr", "trunc"):
            lin = noisy(e.r, SIGMA_T, 37)
            s, paths = e.triple("cuda", 37, lin=lin)
            a = lin.copy()
            if what == "nan":
                a[5, 5, 0] = np.nan
                write_pfm(paths["auto"], a)
            elif what == "neg":
                a[5, 5, 0] = -1
                write_pfm(paths["auto"], a)
            elif what == "hdr":
                paths["forced"].write_bytes(paths["forced"].read_bytes().replace(b"640 480", b"639 480", 1))
            else:
                paths["linear"].write_bytes(paths["linear"].read_bytes()[:-100])
            rc, out, _ = e.run([s])
            self.assertEqual(rc, 3, f"{what}: {out}")

    def test_invalid_references(self):
        e = Env(self)
        s = e.triple("cuda", 37)[0]
        shutil.copyfile(e.A, e.B)
        self.assertEqual(e.run([s])[0], 3)
        write_pfm(e.B, np.fromfile(e.A, "<f4", offset=len(D.HEADER)).reshape(H, W, 3) * np.float32(1 + 1e-6))
        rc, out, _ = e.run([s])
        self.assertEqual(rc, 3, out)
        self.assertIn("not independent", out)
        write_pfm(e.B, noisy(e.r, SIGMA_REF, 2))
        self.assertEqual(e.run([s], "--ref-seeds", "1701,1701")[0], 3)
        self.assertEqual(e.run([s], "--ref-seeds", "1701,2701")[0], 0)

    def test_same_file_or_symlink_pair_invalid(self):
        e = Env(self)
        s, p = e.triple("cuda", 37)
        self.assertEqual(e.run([f"cuda=linear:{p['linear']},auto:{p['linear']}"])[0], 3)
        link = e.d / "link.pfm"
        link.symlink_to(p["linear"])
        rc, out, _ = e.run([f"cuda=linear:{p['linear']},auto:{link},forced:{p['forced']}"])
        self.assertEqual(rc, 3, out)
        self.assertIn("same file", out)

    def metal_two_file(self, e, seed=38, lin=None, auto=None):
        _, p = e.triple("metal", seed, lin=lin, auto=auto)
        return f"metal=linear:{p['linear']},auto:{p['auto']}", p

    def test_metal_two_file_pair_passes_and_reports_forced_unavailable(self):
        e = Env(self)  # 128 triangles: exactly the auto threshold
        rc, out, j = e.run([e.triple("cuda", 37)[0], self.metal_two_file(e)[0]], "--forced-unavailable", "metal")
        self.assertEqual((rc, j["status"]), (0, "pass"), out)
        m, c = j["sets"]["metal"], j["sets"]["cuda"]
        self.assertEqual(m["forced"]["status"], "unavailable")
        self.assertEqual((m["forced"]["auto_min_tris"], m["forced"]["scene_tris"]), (128, 128))
        self.assertEqual(sorted(m["frames"]), ["auto", "linear"])
        self.assertEqual(sorted(m["identity"]), ["auto"], "no forced comparison may be fabricated")
        self.assertEqual((c["forced"]["status"], sorted(c["identity"])), ("provided", ["auto", "forced"]), "CUDA stays strict three-way")
        self.assertIn("[metal] forced: UNAVAILABLE", out)
        self.assertIn("[cuda] forced: PROVIDED", out)

    def test_metal_two_file_auto_difference_is_hard_failure(self):
        e = Env(self)
        lin = noisy(e.r, SIGMA_T, 38)
        auto = lin.copy()
        auto[300:310, 200:210] *= 1.5
        rc, out, j = e.run([self.metal_two_file(e, lin=lin, auto=auto)[0]], "--forced-unavailable", "metal")
        self.assertEqual(rc, 1, out)
        self.assertGreater(j["sets"]["metal"]["identity"]["auto"]["differing_pixels"], 0)

    def test_two_file_requires_explicit_declaration(self):
        e = Env(self)
        rc, out, _ = e.run([self.metal_two_file(e)[0]])
        self.assertEqual(rc, 3, out)
        self.assertIn("strict three-way", out)
        rc, out, _ = e.run([f"cuda=linear:{e.triple('cuda', 37)[1]['linear']}"])
        self.assertEqual(rc, 3, out)

    def test_cuda_cannot_be_declared_forced_unavailable(self):
        e = Env(self)
        _, p = e.triple("cuda", 37)
        rc, out, _ = e.run([f"cuda=linear:{p['linear']},auto:{p['auto']}"], "--forced-unavailable", "cuda")
        self.assertEqual(rc, 3, out)
        self.assertIn("only accepted for metal", out)

    def test_forced_file_with_unavailable_declaration_is_contradiction(self):
        e = Env(self)
        s, _ = e.triple("metal", 38)  # forced is a byte copy of linear: must not be silently accepted or ignored
        rc, out, _ = e.run([s], "--forced-unavailable", "metal")
        self.assertEqual(rc, 3, out)
        self.assertIn("contradiction", out)

    def test_unavailable_declaration_for_unknown_set_invalid(self):
        e = Env(self)
        rc, out, _ = e.run([e.triple("cuda", 37)[0]], "--forced-unavailable", "metal")
        self.assertEqual(rc, 3, out)
        self.assertIn("no such --set", out)

    def test_two_file_below_auto_threshold_invalid(self):
        e = Env(self, quads=48, extra=["tri gray 0 0 0 1 0 0 0 1 0"])  # 97 triangles: dense (>96) but auto would not pick it by itself
        rc, out, _ = e.run([self.metal_two_file(e)[0]], "--forced-unavailable", "metal")
        self.assertEqual(rc, 3, out)
        self.assertIn("auto to select the dense path", out)
        rc, out, j = e.run([self.metal_two_file(e)[0]], "--forced-unavailable", "metal", "--auto-min-tris", "97")
        self.assertEqual(rc, 0, out)

    def test_two_file_degenerate_triangles_do_not_reach_threshold(self):
        e = Env(self, quads=63, extra=["tri gray 0 0 0 1 0 0 0 1 0", "tri gray 1 1 1 1 1 1 1 1 1", "tri gray 2 2 2 2 2 2 2 2 2"])  # 127 real + 2 degenerate
        rc, out, _ = e.run([self.metal_two_file(e)[0]], "--forced-unavailable", "metal", "--allow-degenerate")
        self.assertEqual(rc, 3, out)

    def test_stderr_for_unavailable_forced_invalid(self):
        e = Env(self)
        s, _ = self.metal_two_file(e)
        log = e.d / "e.txt"
        log.write_text("triangles=128 total_ms=1\n")
        self.assertEqual(e.run([s], "--forced-unavailable", "metal", "--stderr", f"metal:auto={log}")[0], 0)
        self.assertEqual(e.run([s], "--forced-unavailable", "metal", "--stderr", f"metal:forced={log}")[0], 3)

    def test_same_linear_under_two_sets_invalid(self):
        e = Env(self)
        s1, p1 = e.triple("cuda", 37)
        lin = np.fromfile(p1["linear"], "<f4", offset=len(D.HEADER)).reshape(H, W, 3)
        s2, _ = e.triple("metal", 37, lin=lin)
        rc, out, _ = e.run([s1, s2])
        self.assertEqual(rc, 3, out)
        self.assertIn("same frame under two sets", out)

    def test_set_syntax_errors(self):
        e = Env(self)
        s, p = e.triple("cuda", 37)
        for bad in (f"cuda=linear:{p['linear']}", f"cuda=auto:{p['auto']}", f"cuda=linear:{p['linear']},weird:{p['auto']}", "nolabel"):
            self.assertEqual(e.run([bad])[0], 3, bad)
        self.assertEqual(e.run([])[0], 3)
        self.assertEqual(e.run([s], "--tile", "30")[0], 3)

    def test_scene_checks(self):
        cases = [("96 tris", dict(quads=48), "need >="), ("unknown material", dict(extra=["tri nosuch 0 0 0 1 0 0 0 1 0"]), "unknown material"),
                 ("unknown record", dict(extra=["spaceship 1 2 3"]), "unknown record"), ("second camera", dict(extra=["camera 0 0 0 1 1 1 0 0 1 40"]), "unknown record"),
                 ("no light", dict(drop=("point",)), "no point light"), ("short tri", dict(extra=["tri gray 0 0 0 1 0 0"]), "needs 10 fields"),
                 ("degenerate", dict(extra=["tri gray 1 1 1 1 1 1 1 1 1"]), "degenerate")]
        for name, kw, text in cases:
            e = Env(self, **kw)
            rc, out, _ = e.run([e.triple("cuda", 37)[0]])
            self.assertEqual(rc, 3, f"{name}: {out}")
            self.assertIn(text, out, name)
        e = Env(self, quads=48, extra=["tri gray 0 0 0 1 0 0 0 1 0"])  # 97 records
        self.assertEqual(e.run([e.triple("cuda", 37)[0]])[0], 0)

    def test_triangle_counts_and_stderr_cross_check(self):
        e = Env(self, extra=["tri gray 1 1 1 1 1 1 1 1 1"])  # 128 real + 1 degenerate
        s = e.triple("cuda", 37)[0]
        rc, out, j = e.run([s], "--allow-degenerate")
        self.assertEqual((rc, j["scene"]["tri_records"], j["scene"]["tri_nondegenerate"]), (0, 129, 128), out)

        def log(text):
            p = e.d / "stderr.txt"
            p.write_text(text)
            return f"cuda:linear={p}"
        ok = ["--allow-degenerate", "--stderr"]
        self.assertEqual(e.run([s], *ok, log("triangles=129 total_ms=1.0\n"))[0], 0)
        self.assertEqual(e.run([s], *ok, log("tris 128 lights 1 nodes 9 threads 4\nparse 0 ms\n"))[0], 0)
        rc, out, _ = e.run([s], *ok, log("triangles=128 total_ms=1.0\n"))  # device.h counts degenerate records, so 128 is wrong
        self.assertEqual(rc, 3, out)
        self.assertEqual(e.run([s], *ok, log("tris 129 lights 1 nodes 9 threads 4\n"))[0], 3)
        self.assertEqual(e.run([s], *ok, log("nothing useful\n"))[0], 3)
        self.assertEqual(e.run([s], "--allow-degenerate", "--expect-tris", "128")[0], 3)
        self.assertEqual(e.run([s], "--allow-degenerate", "--expect-tris", "129")[0], 0)

    def test_cmd_cross_check(self):
        e = Env(self)
        s, p = e.triple("cuda", 37)
        good = f"cuda:linear=BR_DENSE=linear build/br-cuda somewhere/dense.br out/{p['linear'].name} 640 480 4 4 37"
        rc, out, j = e.run([s], "--cmd", good)
        self.assertEqual(rc, 0, out)
        self.assertEqual(j["sets"]["cuda"]["frames"]["linear"]["cmd"]["env"], {"BR_DENSE": "linear"})
        for old, new in (("640 480 4 4 37", "640 480 64 4 37"), ("4 4 37", "4 1 37"), ("4 37", "4 38"), ("640 480", "320 240"), ("dense.br", "other.br")):
            self.assertEqual(e.run([s], "--cmd", good.replace(old, new))[0], 3, new)
        self.assertEqual(e.run([s], "--cmd", "cuda:forced=exe a b")[0], 3)


@unittest.skipUnless((ROOT / "frames/cuda").is_dir() and (ROOT / "frames/cpu").is_dir(),
                     "requires the private CPU and CUDA frame corpus")
class TestRealFrames(unittest.TestCase):
    """Existing production CUDA/CPU frames vs the existing 2048 spp Cycles refs: validates the noise model on real data."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="dense-real-"))
        self.addCleanup(shutil.rmtree, self.d, True)

    def run_real(self, scene, *, edit=None, auto_be="cuda", extra=()):
        lin_src = ROOT / f"frames/cuda/cuda_{scene}_640x480_d4_spp128_s37.pfm"
        a, _ = D.read_pfm(lin_src)
        lin = a.copy()
        if edit:
            edit(lin)
        auto_src, _ = D.read_pfm(ROOT / f"frames/{auto_be}/{auto_be}_{scene}_640x480_d4_spp128_s37.pfm")
        auto = auto_src.copy() if auto_be != "cuda" else lin
        if edit and auto_be != "cuda":
            edit(auto)
        paths = {}
        for role, arr in (("linear", lin), ("auto", auto), ("forced", lin)):
            paths[role] = self.d / f"{scene}_{role}.pfm"
            write_pfm(paths[role], arr)
        j = self.d / f"{scene}.json"
        cmd = [sys.executable, "-I", str(ROOT / "dense_check.py"), "--scene", ROOT / f"build/{scene}.br", "--ref-a", ROOT / f"ref/A/{scene}_A.pfm",
               "--ref-b", ROOT / f"ref/B/{scene}_B.pfm", "--ref-spp", "2048", "--ref-seeds", "1001,2002", "--test-spp", "128", "--min-tris", "1",
               "--set", "cuda=" + ",".join(f"{k}:{v}" for k, v in paths.items()), "--json", j, *extra]
        p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, env=ENV)
        return p.returncode, p.stdout + p.stderr, json.loads(j.read_text())

    def test_real_frames_pass_with_default_diagnostics(self):
        for scene in ("room", "offset"):
            rc, out, j = self.run_real(scene, extra=["--enforce-noise-gates"])
            self.assertEqual((rc, j["status"]), (0, "pass"), f"{scene}: {out}")
            q = j["sets"]["cuda"]["frames"]["linear"]["stats"]
            self.assertTrue(0.8 < q["l2_over_noise"] < 1.05, (scene, q["l2_over_noise"]))  # F=4 default vs true 3.4-3.7

    def test_real_localized_block_is_flagged_with_location(self):
        def dim(a):
            a[224:256, 320:352] *= 0.9
        rc, out, j = self.run_real("room", edit=dim)
        self.assertEqual((rc, j["status"]), (0, "pass_with_outliers"), out)
        self.assertEqual(j["sets"]["cuda"]["frames"]["linear"]["stats"]["tiles"]["worst"][0]["tile"], [10, 7])
        self.assertEqual(self.run_real("room", edit=dim, extra=["--enforce-noise-gates"])[0], 1)

    def test_real_cpu_frame_as_auto_is_hard_failure(self):
        rc, out, j = self.run_real("offset", auto_be="cpu")
        self.assertEqual(rc, 1, out)
        i = j["sets"]["cuda"]["identity"]["auto"]
        self.assertFalse(i["byte_identical"])
        self.assertGreater(i["differing_pixels"], 50000)
        self.assertGreater(i["max_abs_err"], 0)
        self.assertTrue(j["sets"]["cuda"]["identity"]["forced"]["byte_identical"])

    def test_real_room_has_48_tris_so_dense_threshold_rejects_it(self):
        p = subprocess.run([sys.executable, "-I", str(ROOT / "dense_check.py"), "--scene", ROOT / "build/room.br", "--ref-a", ROOT / "ref/A/room_A.pfm",
                            "--ref-b", ROOT / "ref/B/room_B.pfm", "--set", f"cuda=linear:{ROOT / 'frames/cuda/cuda_room_640x480_d4_spp128_s37.pfm'},auto:{ROOT / 'frames/cuda/cuda_room_640x480_d4_spp128_s101.pfm'}"],
                           capture_output=True, text=True, env=ENV)
        self.assertEqual(p.returncode, 3, p.stdout)
        self.assertIn("48 tri records", p.stdout)


if __name__ == "__main__":
    unittest.main()
