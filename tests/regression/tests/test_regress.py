"""Executable tests for regress.py. Real existing frames/refs; failing controls are derived from them.
Run:  python3 -m unittest -v tests/test_regress.py   (from the bundle root; single-threaded, no renders)
Candidates named "metal" here are SYNTHETIC (perturbed copies of bundled CUDA frames) and only exercise plumbing."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import regress as R  # noqa: E402

ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
EXE = "a1" * 32


def setUpModule():
    if not (ROOT / "frames/cuda").is_dir() or not (ROOT / "frames/cpu").is_dir():
        raise unittest.SkipTest("requires the private CPU and CUDA frame corpus")


def cli(*args, bundle=ROOT, cwd=None):
    p = subprocess.run([sys.executable, "-I", str(Path(bundle) / "regress.py"), *map(str, args)], capture_output=True, text=True, env=ENV, cwd=cwd)
    return p.returncode, p.stdout + p.stderr


def frame(be, scene, spp, seed, depth=4):
    return R.read_pfm(ROOT / "frames" / be / R.canon_name(be, scene, spp, seed, depth))[0]


def ref(k, scene):
    return R.read_pfm(ROOT / "ref" / k / f"{scene}_{k}.pfm")[0]


def synth(scene, spp, seed, gain=1.0, rel_noise=2e-3, src=None):
    """Zero-mean multiplicative perturbation of a real CUDA frame (distinct bytes, same statistics)."""
    t = frame("cuda", scene, spp, seed) if src is None else src
    rng = np.random.default_rng(hash((scene, spp, seed)) % (2 ** 32))
    return t * gain * (1 + rel_noise * rng.standard_normal(t.shape))


def write_pfm(p, arr):
    Path(p).write_bytes(R.HEADER + np.ascontiguousarray(arr, "<f4").tobytes())


class Cand:
    """Writes frames into a temp dir and registers them (supplied provenance)."""

    def __init__(self, tc, backend="metal", exe=EXE):
        self.tmp = Path(tempfile.mkdtemp(prefix="regress-test-"))
        tc.addCleanup(shutil.rmtree, self.tmp, True)
        self.backend, self.exe, self.specs = backend, exe, []

    def add(self, scene, spp, seed, arr=None, name=None, label=None):
        name = name or R.canon_name(self.backend, scene, spp, seed)
        if arr is not None:
            write_pfm(self.tmp / name, arr)
        sc, sp, sd = label or (scene, spp, seed)
        self.specs.append(f"{sc}:{sp}:{sd}={self.tmp / name}")

    def register(self, **kw):
        a = ["register", "--overwrite", "--backend", self.backend, "--frames-dir", self.tmp]
        if self.exe:
            a += ["--exe-sha256", self.exe]
        for s in self.specs:
            a += ["--frame", s]
        return cli(*a, *sum([[k, v] for k, v in kw.items()], []))

    def score(self, suite, **kw):
        rc, out = self.register()
        assert rc == 0, out
        return cli("score", "--backend", kw.get("backend", self.backend), "--candidate", self.tmp / "candidate.json", "--suite", suite)

    def edit_json(self, fn):
        p = self.tmp / "candidate.json"
        c = json.loads(p.read_text())
        fn(c)
        p.write_text(json.dumps(c))


def smoke_cand(tc, **kw):
    c = Cand(tc, **kw)
    for s in R.SCENES:
        c.add(s, 128, 37, synth(s, 128, 37))
    return c


class TestReplayOfExistingFrames(unittest.TestCase):
    def test_verify(self):
        rc, out = cli("verify")
        self.assertEqual(rc, 0, out)

    def test_cuda_smoke_128_and_all(self):
        for suite in ("smoke", "128", "all"):
            rc, out = cli("score", "--backend", "cuda", "--suite", suite)
            self.assertEqual(rc, 0, out)
            self.assertIn("UNRECORDED", out)  # inferred binary hash is never presented as definitive

    def test_cpu_smoke_128(self):
        for suite in ("smoke", "128"):
            rc, out = cli("score", "--backend", "cpu", "--suite", suite)
            self.assertEqual(rc, 0, out)

    def test_cpu_has_no_convergence_frames(self):
        rc, out = cli("score", "--backend", "cpu", "--suite", "convergence")
        self.assertEqual(rc, 3, out)

    def test_json_output(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out = cli("score", "--backend", "cuda", "--suite", "smoke", "--json", Path(d) / "r.json")
            r = json.loads((Path(d) / "r.json").read_text())
            self.assertEqual((rc, r["status"]), (0, "pass"))
            self.assertEqual(len(r["frames"]), 2)


class TestFailingControls(unittest.TestCase):
    def fails(self, cand, suite, rc, text=None, **kw):
        got, out = cand.score(suite, **kw)
        self.assertEqual(got, rc, out)
        if text:
            self.assertIn(text, out)
        return out

    def test_synthetic_plumbing_passes(self):
        self.fails(smoke_cand(self), "smoke", 0)

    def test_signed_bias_gate_catches_small_gain(self):  # 0.2%: L2 gate alone cannot see it
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, synth(s, 128, 37, gain=1.002))
        out = self.fails(c, "smoke", 1)
        self.assertRegex(out, r"\[FAIL\] smoke/room/spp128/\|bias\|")
        self.assertNotRegex(out, r"\[FAIL\] smoke/room/spp128/l2_vs_A<=hi")

    def test_l2_gate_catches_large_gain(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, synth(s, 128, 37, gain=1.03))
        self.assertRegex(self.fails(c, "smoke", 1), r"\[FAIL\] smoke/room/spp128/l2_vs_A<=hi")

    def test_negative_bias_also_fails(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, synth(s, 128, 37, gain=0.998))
        self.fails(c, "smoke", 1, "FAIL")

    def test_extra_noise_fails_l2(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, synth(s, 128, 37, rel_noise=0.15))
        self.assertRegex(self.fails(c, "smoke", 1), r"\[FAIL\] smoke/room/spp128/l2_vs_A<=hi")

    def test_reference_leak_exact_copy_invalid(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, ref("A", s))
        self.fails(c, "smoke", 3, "reference leaked")

    def test_reference_leak_near_copy_fails_noise_floor(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, ref("A", s) * (1 + 1e-4 * np.random.default_rng(1).standard_normal((R.H, R.W, 3))))
        self.assertRegex(self.fails(c, "smoke", 1), r"\[FAIL\] smoke/room/spp128/l2_vs_A>=lo")

    def test_mislabelled_spp_2048_as_128(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, frame("cuda", s, 2048, 37) * 1.0000001)
        self.assertRegex(self.fails(c, "smoke", 1), r"\[FAIL\] smoke/room/spp128/l2_vs_A>=lo")

    def test_mislabelled_depth1_as_depth4(self):
        # depth-1 frames are existing production CUDA output but are not part of the minimal bundle: read them from the source tree
        src = Path(os.environ.get("BR_SRC_TREE", ROOT.parent)) / "frames/cuda"
        files = {s: src / R.canon_name("cuda", s, 128, 37, depth=1) for s in R.SCENES}
        if not all(f.exists() for f in files.values()):
            self.skipTest(f"depth-1 frames not found under {src} (set BR_SRC_TREE)")
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, R.read_pfm(files[s])[0])
        self.fails(c, "smoke", 1, "FAIL")

    def test_copy_of_other_backend_frame_invalid(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, frame("cpu", s, 128, 37))
        self.fails(c, "smoke", 3, "copied frame")

    def test_scene_label_swap_fails(self):
        c = Cand(self)
        c.add("room", 128, 37, synth("offset", 128, 37), name="metal_room_640x480_d4_spp128_s37.pfm")
        c.add("offset", 128, 37, synth("room", 128, 37), name="metal_offset_640x480_d4_spp128_s37.pfm")
        self.fails(c, "smoke", 1, "FAIL")

    def test_nan_invalid(self):
        c = Cand(self)
        a = synth("room", 128, 37)
        a[10, 10, 1] = np.nan
        c.add("room", 128, 37, a)
        c.add("offset", 128, 37, synth("offset", 128, 37))
        self.fails(c, "smoke", 3, "non-finite")

    def test_negative_value_invalid(self):
        c = Cand(self)
        for s in R.SCENES:
            a = synth(s, 128, 37)
            a[3, 3, 0] = -0.5
            c.add(s, 128, 37, a)
        self.fails(c, "smoke", 3, "negative")

    def test_wrong_shape_header_invalid(self):
        c = smoke_cand(self)
        p = c.tmp / "metal_room_640x480_d4_spp128_s37.pfm"
        p.write_bytes(p.read_bytes().replace(b"640 480", b"639 480", 1))
        self.fails(c, "smoke", 3, "shape/format mismatch")

    def test_truncated_invalid(self):
        c = smoke_cand(self)
        p = c.tmp / "metal_offset_640x480_d4_spp128_s37.pfm"
        p.write_bytes(p.read_bytes()[:-1200])
        self.fails(c, "smoke", 3, "truncated")

    def test_tampered_after_registration_invalid(self):
        c = smoke_cand(self)
        self.assertEqual(c.register()[0], 0)
        p = c.tmp / "metal_room_640x480_d4_spp128_s37.pfm"
        b = bytearray(p.read_bytes())
        b[-5] ^= 0x01
        p.write_bytes(bytes(b))
        rc, out = cli("score", "--backend", "metal", "--candidate", c.tmp, "--suite", "smoke")
        self.assertEqual(rc, 3, out)
        self.assertIn("tampered", out)

    def test_missing_seed_invalid(self):
        c = Cand(self)
        for s in R.SCENES:
            for seed in (37, 101):  # suite 128 needs 37,101,202,303
                c.add(s, 128, seed, synth(s, 128, seed))
        out = self.fails(c, "128", 3, "missing frame")
        self.assertIn("seed=202", out)

    def test_duplicate_bytes_under_two_seeds_invalid(self):
        c = Cand(self)
        for s in R.SCENES:
            a = synth(s, 128, 37)
            for seed in (37, 101, 202, 303):
                write_pfm(c.tmp / f"x_{s}_{seed}.pfm", a if seed in (37, 101) else synth(s, 128, seed))
                c.add(s, 128, seed, name=f"x_{s}_{seed}.pfm")
        self.fails(c, "128", 3, "same data under two")

    def test_duplicate_key_invalid(self):
        c = smoke_cand(self)
        write_pfm(c.tmp / "dup.pfm", synth("room", 128, 37, rel_noise=3e-3))
        c.add("room", 128, 37, name="dup.pfm")
        self.fails(c, "smoke", 3, "duplicate frame")

    def test_filename_metadata_disagreement_invalid(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, synth(s, 128, 37))
        c.specs[0] = c.specs[0].replace(":37=", ":101=")  # file is ..._s37.pfm but declared seed 101
        self.fails(c, "smoke", 3, "filename says seed=37")

    def test_scene_hash_mismatch_invalid(self):
        c = smoke_cand(self)
        c.register()
        c.edit_json(lambda j: j["scene_sha256"].update(room="0" * 64))
        rc, out = cli("score", "--backend", "metal", "--candidate", c.tmp, "--suite", "smoke")
        self.assertEqual(rc, 3, out)
        self.assertIn("different scene", out)

    def test_backend_mismatch_invalid(self):
        c = smoke_cand(self)
        c.register()
        rc, out = cli("score", "--backend", "cuda", "--candidate", c.tmp, "--suite", "smoke")
        self.assertEqual(rc, 3, out)

    def test_missing_exe_provenance_rejected(self):
        c = smoke_cand(self, exe=None)
        rc, out = c.register()
        self.assertEqual(rc, 3, out)
        c = smoke_cand(self)
        c.register()
        c.edit_json(lambda j: j["exe"].update(sha256=None))
        rc, out = cli("score", "--backend", "metal", "--candidate", c.tmp, "--suite", "smoke")
        self.assertEqual(rc, 3, out)
        self.assertIn("exe.sha256", out)

    def test_argv_disagreement_invalid(self):
        c = smoke_cand(self)
        c.register()
        c.edit_json(lambda j: j["frames"][0].update(argv=["metal", "build/room.br", "o.pfm", "640", "480", "64", "4", "37"]))
        rc, out = cli("score", "--backend", "metal", "--candidate", c.tmp, "--suite", "smoke")
        self.assertEqual(rc, 3, out)
        self.assertIn("argv", out)

    def test_path_escape_invalid(self):
        c = smoke_cand(self)
        c.register()
        c.edit_json(lambda j: j["frames"][0].update(file="../x.pfm"))
        rc, out = cli("score", "--backend", "metal", "--candidate", c.tmp, "--suite", "smoke")
        self.assertEqual(rc, 3, out)

    def test_unknown_suite_usage_error(self):
        self.assertEqual(cli("score", "--backend", "cuda", "--suite", "nope")[0], 2)

    def ladder(self, c, gain=1.0, broken=False):
        for s in R.SCENES:
            for seed in (37, 101):
                for spp in (8, 32, 128, 512, 2048):
                    src = frame("cuda", s, 128, seed) if (broken and spp in (512, 2048)) else None
                    c.add(s, spp, seed, synth(s, spp, seed, gain=gain, rel_noise=3e-4, src=src))

    def test_convergence_synthetic_pass(self):
        c = Cand(self)
        self.ladder(c)
        self.fails(c, "convergence", 0)

    def test_convergence_stalled_fails(self):  # 512/2048 spp frames are really 128 spp data
        c = Cand(self)
        self.ladder(c, broken=True)
        out = self.fails(c, "convergence", 1)
        self.assertRegex(out, r"\[FAIL\] convergence/room/(floor_total|fit_a|loglog)")

    def test_convergence_biased_fails(self):
        c = Cand(self)
        self.ladder(c, gain=1.003)
        self.assertRegex(self.fails(c, "convergence", 1), r"\[FAIL\] convergence/room/spp2048/\|bias\|")


class TestRegisterOutputs(unittest.TestCase):
    def test_two_paired_manifests_same_dir(self):
        c = Cand(self)
        for s in R.SCENES:
            write_pfm(c.tmp / f"good_{s}.pfm", synth(s, 128, 37))
            write_pfm(c.tmp / f"biased_{s}.pfm", synth(s, 128, 37, gain=1.002))
        sentinel = c.tmp / "candidate.json"
        sentinel.write_text('{"sentinel": true}')

        def reg(out, prefix, **kw):
            a = ["register", "--backend", "metal", "--frames-dir", c.tmp, "--exe-sha256", EXE, "--out", out]
            for s in R.SCENES:
                a += ["--frame", f"{s}:128:37={c.tmp / (prefix + '_' + s + '.pfm')}"]
            return cli(*a)

        self.assertEqual(reg(c.tmp / "pair_good.json", "good")[0], 0)
        self.assertEqual(reg(c.tmp / "pair_biased.json", "biased")[0], 0)
        self.assertEqual(sentinel.read_text(), '{"sentinel": true}', "custom --out must not touch candidate.json")
        rc, out = reg(c.tmp / "pair_good.json", "good")  # no silent overwrite
        self.assertEqual(rc, 3, out)
        self.assertEqual(cli("score", "--backend", "metal", "--candidate", c.tmp / "pair_good.json", "--suite", "smoke")[0], 0)
        rc, out = cli("score", "--backend", "metal", "--candidate", c.tmp / "pair_biased.json", "--suite", "smoke")
        self.assertEqual(rc, 1, out)
        self.assertIn(f"candidate={c.tmp / 'pair_biased.json'}", out)
        self.assertNotEqual(json.loads((c.tmp / "pair_good.json").read_text())["frames"][0]["sha256"],
                            json.loads((c.tmp / "pair_biased.json").read_text())["frames"][0]["sha256"])

    def test_out_outside_frames_dir_rejected(self):
        c = Cand(self)
        for s in R.SCENES:
            c.add(s, 128, 37, synth(s, 128, 37))
        with tempfile.TemporaryDirectory() as other:
            rc, out = c.register(**{"--out": Path(other) / "x.json"})
            self.assertEqual(rc, 3, out)
            self.assertFalse((Path(other) / "x.json").exists())

    def test_nested_out_stores_paths_relative_to_json_dir(self):
        c = Cand(self)
        (c.tmp / "sub").mkdir()
        for s in R.SCENES:
            write_pfm(c.tmp / "sub" / f"m_{s}.pfm", synth(s, 128, 37))
            c.specs.append(f"{s}:128:37={c.tmp / 'sub' / ('m_' + s + '.pfm')}")
        rc, out = c.register(**{"--out": c.tmp / "sub" / "pair.json"})
        self.assertEqual(rc, 0, out)
        j = json.loads((c.tmp / "sub" / "pair.json").read_text())
        self.assertEqual(sorted(f["file"] for f in j["frames"]), ["m_offset.pfm", "m_room.pfm"])
        self.assertFalse((c.tmp / "candidate.json").exists())
        self.assertEqual(cli("score", "--backend", "metal", "--candidate", c.tmp / "sub" / "pair.json", "--suite", "smoke")[0], 0)
        # frames outside the JSON's directory cannot be referenced
        write_pfm(c.tmp / "up.pfm", synth("room", 128, 37))
        rc, out = cli("register", "--backend", "metal", "--frames-dir", c.tmp, "--exe-sha256", EXE, "--out", c.tmp / "sub" / "bad.json", "--frame", f"room:128:37={c.tmp / 'up.pfm'}")
        self.assertEqual(rc, 3, out)
        self.assertFalse((c.tmp / "sub" / "bad.json").exists())


class TestDryRunAndGen(unittest.TestCase):
    def test_build_metal_dry_run(self):
        rc, out = cli("build", "--backend", "metal", "--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"make -C {ROOT} build/br-metal", out)

    def test_gen_metal_dry_run_commands(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "cand"
            rc, out = cli("gen", "--backend", "metal", "--exe", "build/br-metal", "--out", out_dir, "--suite", "smoke", "--dry-run")
            self.assertEqual(rc, 0, out)
            lines = [l.strip() for l in out.splitlines() if l.strip().startswith("build/br-metal ")]
            self.assertEqual(len(lines), 2, out)
            self.assertIn(f"{ROOT}/build/offset.br {out_dir}/metal_offset_640x480_d4_spp128_s37.pfm 640 480 128 4 37", lines[0])
            self.assertIn("metal_room_640x480_d4_spp128_s37.pfm 640 480 128 4 37", lines[1])
            self.assertFalse(out_dir.exists(), "dry-run must not write anything")
            rc, out = cli("gen", "--backend", "metal", "--exe", "build/br-metal", "--out", out_dir, "--suite", "all", "--dry-run")
            n = len([l for l in out.splitlines() if l.strip().startswith("build/br-metal ")])
            self.assertEqual(n, 2 * (4 + (5 * 2 - 2)), out)  # per scene: 4 seeds@128 + convergence (5 spp x 2 seeds, minus shared 128 s37/s101)

    def test_run_metal_dry_run_prints_score(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out = cli("run", "--backend", "metal", "--exe", "build/br-metal", "--out", Path(d) / "c", "--suite", "smoke", "--dry-run")
            self.assertEqual(rc, 0, out)
            self.assertIn("score --backend metal --candidate", out)

    def fake_exe(self, d, fail=False):
        p = Path(d) / "fake-br"
        p.write_text(f"""#!{sys.executable}
import sys, numpy as np
sys.path.insert(0, {str(ROOT)!r})
import regress as R
scene_path, out, w, h, spp, depth, seed = sys.argv[1:8]
if {fail!r}: sys.exit(7)
scene = 'room' if 'room' in scene_path else 'offset'
t = R.read_pfm({str(ROOT)!r} + f'/frames/cuda/cuda_{{scene}}_640x480_d{{depth}}_spp{{spp}}_s{{seed}}.pfm')[0]
rng = np.random.default_rng(int(seed))
open(out, 'wb').write(R.HEADER + (t * (1 + 2e-3 * rng.standard_normal(t.shape))).astype('<f4').tobytes())
""")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
        return p

    def test_gen_with_fake_exe_then_score(self):  # exercises gen/run plumbing; the 'renderer' is a stand-in, not a backend
        with tempfile.TemporaryDirectory() as d:
            exe = self.fake_exe(d)
            rc, out = cli("run", "--backend", "metal", "--exe", exe, "--out", Path(d) / "c", "--suite", "smoke")
            self.assertEqual(rc, 0, out)
            c = json.loads((Path(d) / "c" / "candidate.json").read_text())
            self.assertEqual((c["provenance_source"], len(c["frames"]), c["exe"]["sha256"] == R.sha256_file(exe)), ("generated", 2, True))
            self.assertIn("provenance_source=generated", out)

    def test_gen_failure_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out = cli("gen", "--backend", "metal", "--exe", self.fake_exe(d, fail=True), "--out", Path(d) / "c", "--suite", "smoke")
            self.assertEqual(rc, 4, out)
            self.assertFalse((Path(d) / "c" / "candidate.json").exists())


class TestLightAndRelocated(unittest.TestCase):
    def light(self):
        d = Path(tempfile.mkdtemp(prefix="regress-light-"))
        self.addCleanup(shutil.rmtree, d, True)
        shutil.copyfile(ROOT / "regress.py", d / "regress.py")
        shutil.copyfile(ROOT / "manifest.json", d / "manifest.json")
        with tarfile.open(ROOT / "refs.tar") as t:
            t.extractall(d, filter="data")
        return d

    def test_refs_tar_contents(self):
        with tarfile.open(ROOT / "refs.tar") as t:
            self.assertEqual(sorted(t.getnames()), sorted(["build/room.br", "build/offset.br", *[f"ref/{k}/{s}_{k}.pfm" for k in "AB" for s in R.SCENES]]))

    def test_light_replay_scores_local_candidate_without_frames(self):
        d = self.light()
        self.assertFalse((d / "frames").exists())
        rc, out = cli("verify", bundle=d)
        self.assertEqual(rc, 0, out)
        rc, out = cli("verify", "--require-frames", bundle=d)
        self.assertEqual(rc, 3, out)
        c = smoke_cand(self)
        c.register()
        rc, out = cli("--bundle", d, "score", "--backend", "metal", "--candidate", c.tmp, "--suite", "smoke", bundle=d)
        self.assertEqual(rc, 0, out)
        self.assertIn("cross-backend: SKIPPED", out)
        # a copy of a bundled cuda frame is still caught via manifest hashes even though the frame is not present
        c2 = Cand(self)
        for s in R.SCENES:
            c2.add(s, 128, 37, frame("cuda", s, 128, 37))
        c2.register()
        rc, out = cli("--bundle", d, "score", "--backend", "metal", "--candidate", c2.tmp, "--suite", "smoke", bundle=d)
        self.assertEqual(rc, 3, out)
        rc, out = cli("score", "--backend", "cuda", "--suite", "smoke", bundle=d)  # no bundled frames in light mode
        self.assertEqual(rc, 3, out)

    def test_tampered_ref_or_scene_detected(self):
        for rel in ("ref/A/room_A.pfm", "ref/B/offset_B.pfm", "build/room.br"):
            d = self.light()
            b = bytearray((d / rel).read_bytes())
            b[-2] ^= 0x10
            (d / rel).write_bytes(bytes(b))
            self.assertEqual(cli("verify", bundle=d)[0], 3, rel)
            c = smoke_cand(self)
            c.register()
            self.assertEqual(cli("score", "--backend", "metal", "--candidate", c.tmp, "--suite", "smoke", bundle=d)[0], 3, rel)

    def test_relocated_full_bundle_replay(self):
        d = Path(tempfile.mkdtemp(prefix="regress-reloc-")) / "somewhere" / "else"
        self.addCleanup(shutil.rmtree, d.parent.parent, True)
        shutil.copytree(ROOT, d, ignore=shutil.ignore_patterns("__pycache__", ".*", "cand*"), copy_function=lambda s, t: os.link(s, t))
        rc, out = cli("verify", bundle=d, cwd="/")
        self.assertEqual(rc, 0, out)
        rc, out = cli("score", "--backend", "cpu", "--suite", "smoke", bundle=d, cwd="/")
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main()
