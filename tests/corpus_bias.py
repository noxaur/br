# SPDX-License-Identifier: MIT
"""Seeded black-box tests of tools/corpus_bias.py on synthetic sweeps. Nothing is rendered.

  python3 tests/corpus_bias.py [--seed 6151] [--keep]

A failure names the seed, and --keep leaves the sweeps of the failing case on disk as its replay.
"""
import argparse
from array import array
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools" / "corpus_bias.py"
SEEDS = ((237, 237), (1237, 9631))


def pfm(path, width, height, values):
    data = array("f", values)
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(b"PF\n%d %d\n-1.0\n" % (width, height) + data.tobytes())


class Case:
    """Two one-row sweeps. `images` maps (sweep, name) to a function of the true pixel value."""

    def __init__(self, root, name, rng, size=(48, 48), status="pass", limit=.05, truth=None):
        self.folder, self.rng, self.size, self.status, self.limit = root / name, rng, size, status, limit
        count = 3 * size[0] * size[1]
        self.truth = truth if truth is not None else [rng.uniform(.2, .8) for _ in range(count)]
        self.settings = [dict(seed=c, reference_seed=r, spp=32, reference_spp=32, size=64, depth=9) for c, r in SEEDS]
        self.rows = [dict(id="synthetic/scene", backend="cpu", status=status, folder="../run/0000-none",
                          input_sha256="ab" * 32, metadata=dict(seed=r), metrics=dict(combined=dict(limit=limit, rmse=0.)),
                          replay="python3 tools/corpus.py run synthetic/scene --backend cpu --seed %d" % c)
                     for c, r in SEEDS]
        self.sizes = {(s, n): size for s in (0, 1) for n in ("cpu", "cycles")}
        self.values = {}

    def image(self, sweep, name, offset=0., noise=0., values=None):
        w, h = self.sizes[sweep, name]
        base = (self.truth * 4)[:3 * w * h]
        self.values[sweep, name] = values if values is not None else [
            v + offset + (self.rng.gauss(0., noise) if noise else 0.) for v in base]

    def run(self, *args, code=0, duplicate=False):
        for sweep in (0, 1):
            case = self.folder / ("sweep%d" % sweep) / "0000-none"
            case.mkdir(parents=True, exist_ok=True)
            for name in ("cpu", "cycles"):
                if (sweep, name) in self.values:
                    pfm(case / (name + ".pfm"), *self.sizes[sweep, name], self.values[sweep, name])
            (case.parent / "report.json").write_text(json.dumps(dict(settings=self.settings[sweep],
                                                                     results=[self.rows[sweep]] * (2 if duplicate else 1))))
        out = self.folder / "out.json"
        result = subprocess.run([sys.executable, str(CLI), str(self.folder / "sweep0"), str(self.folder / "sweep1"),
                                 "--json", str(out), *args], capture_output=True, text=True, timeout=60)
        assert "Traceback" not in result.stderr, result.stderr
        assert result.returncode == code, (result.returncode, result.stderr)
        if code:
            assert not out.exists(), "a refused run wrote a report"
            return result.stderr
        assert result.stdout.startswith("exploratory"), result.stdout
        report = json.loads(out.read_text(), parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))
        assert report["exploratory"] and report["diagnostic"]
        return report["results"][0]

    def noisy(self, candidate=0., noise=.05):
        for sweep in (0, 1):
            self.image(sweep, "cycles", noise=noise)
            self.image(sweep, "cpu", offset=candidate, noise=noise)
        return self


def cases(root, rng):
    def new(name, **kw):
        return Case(root, name, random.Random(rng.random()), **kw)

    def noise_only():
        for i in range(8):
            row = new("noise-fail-%d" % i, status="fail").noisy().run()
            assert row["label"] in ("bias-below-limit", "ambiguous"), row
            assert abs(row["signed_bias_squared"]) < 3e-4, row
        assert new("noise-fail-tight", status="fail", limit=.1).noisy(noise=.02).run()["label"] == "bias-below-limit"
        row = new("noise-pass").noisy(noise=.01).run()
        assert row["label"] == "no-bias-detected", row

    def offsets():
        row = new("offset-fail", status="fail").noisy(candidate=.2).run()
        assert row["label"] == "bias-above-limit" and abs(row["estimate_rmse"] - .2) < .01, row
        row = new("offset-pass", limit=.2).noisy(candidate=.08, noise=.02).run()
        assert row["label"] == "bias-detected" and abs(row["estimate_rmse"] - .08) < .005, row
        assert abs(row["brightness"] - .08 / .5) < .02, row
        # An offset near the limit with strong noise is not decided either way.
        row = new("offset-straddle", status="fail", limit=.05, size=(8, 8)).noisy(candidate=.05, noise=.2).run()
        assert row["label"] == "ambiguous" and "straddles" in row["reason"], row

    def constant_residual():
        # candidate = reference + 0.1 exactly: every pixel product is equal, so there is no spread at all.
        case = new("constant", truth=[.5] * (3 * 48 * 48))
        for sweep in (0, 1):
            case.image(sweep, "cycles")
            case.image(sweep, "cpu", offset=.1)
        row = case.run()
        assert row["label"] == "bias-detected" and abs(row["estimate_rmse"] - .1) < 1e-5, row
        assert row["pixel_z"] is None or row["pixel_z"] > 1e3, row
        case = new("constant-fail", status="fail", truth=[.5] * (3 * 48 * 48))
        for sweep in (0, 1):
            case.image(sweep, "cycles")
            case.image(sweep, "cpu", offset=.1)
        assert case.run()["label"] == "bias-above-limit"
        case = new("black-reference", truth=[0.] * (3 * 48 * 48))
        for sweep in (0, 1):
            case.image(sweep, "cycles")
            case.image(sweep, "cpu", offset=.3, noise=.01)
        row = case.run()
        assert row["relative"] is None and row["brightness"] is None and row["label"] == "ambiguous", row
        assert "no measurable signal" in row["reason"], row

    def single_pixel():
        case = new("one-pixel", size=(1, 1))
        row = case.noisy(candidate=.3).run()
        assert row["label"] == "ambiguous" and "one pixel" in row["reason"] and row["pixels"] == 1, row

    def shared_images():
        for name in ("cycles", "cpu"):
            case = new("shared-" + name).noisy(candidate=.1)
            case.values[1, name] = case.values[0, name]
            row = case.run()
            assert row["label"] == "ambiguous" and "identical" in row["reason"], row

    def sizes():
        for sweep in (0, 1):
            for name in ("cpu", "cycles"):
                for size in ((48, 24), (24, 48)):
                    case = new("size-%d-%s-%d" % (sweep, name, size[0]))
                    case.sizes[sweep, name] = size
                    row = case.noisy().run()
                    assert "label" not in row and "sizes differ" in row["unavailable"], row
        case = new("missing").noisy()
        del case.values[1, "cycles"]
        assert "label" not in case.run()
        case = new("truncated").noisy()
        case.values[0, "cpu"] = case.values[0, "cpu"][:-3]
        assert "label" not in case.run()
        case = new("nonfinite").noisy()
        case.values[0, "cpu"][5] = float("nan")
        assert "nonfinite" in case.run()["unavailable"]

    def pairing():
        case = new("reference-seed").noisy()
        case.rows[1]["metadata"]["seed"] = 237
        assert "reference was rendered with seed 237" in case.run()["unavailable"]
        case = new("candidate-seed").noisy()
        case.rows[1]["replay"] = case.rows[1]["replay"].replace("1237", "237")
        assert "candidate seed 237" in case.run()["unavailable"]
        case = new("inputs").noisy()
        case.rows[1]["input_sha256"] = "cd" * 32
        assert "different inputs" in case.run()["unavailable"]
        case = new("renderers").noisy()
        case.rows[0]["renderer_sha256"], case.rows[1]["renderer_sha256"] = "a", "b"
        assert case.run()["renderer_differs"] is True
        case = new("status").noisy()
        case.rows[1]["status"] = "error"
        row = case.run()
        assert "label" not in row and "unavailable" not in row, row

    def refusals():
        for key, value, text in (("seed", 237, "candidate seed and the reference seed"),
                                 ("reference_seed", 237, "candidate seed and the reference seed"),
                                 ("spp", 64, "settings differ"), ("reference_spp", 2048, "settings differ"),
                                 ("size", 128, "settings differ"), ("depth", 4, "settings differ"),
                                 ("aux", True, "settings differ")):
            case = new("refuse-" + key).noisy()
            case.settings[1][key] = value
            assert text in case.run(code=2), key
        case = new("swapped").noisy()
        case.settings[0].update(seed=1, reference_seed=2)
        case.settings[1].update(seed=2, reference_seed=1)
        assert "overlap" in case.run(code=2)
        case = new("duplicate").noisy()
        assert "duplicate scene/backend" in case.run(code=2, duplicate=True)
        case = new("mutation").noisy()
        for row in case.rows:
            row["mutation"] = "camera"
        assert "mutations" in case.run(code=2)
        case = new("refuse-flag").noisy()
        assert "positive" in case.run("--z", "0", code=2)
        assert "positive" in case.run("--relative", "nan", code=2)
        result = subprocess.run([sys.executable, str(CLI), str(root / "absent"), str(root / "absent")],
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 2 and "Traceback" not in result.stderr, result

    def omission():
        case = new("omission", status="omission", limit=.12).noisy(candidate=.2)
        for row in case.rows:
            row["metrics"]["combined"].update(rmse=.2, within_limit=False)
        assert case.run()["label"] == "bias-above-limit"

    def thresholds():
        # The same images move between labels only through the two flags. No limit is rewritten.
        case = new("flags", limit=.2).noisy(candidate=.02, noise=.02)
        assert case.run()["label"] == "no-bias-detected"
        row = case.run("--relative", "0.02")
        assert row["label"] == "bias-detected" and row["limits"] == [.2, .2], row

    return [noise_only, offsets, constant_residual, single_pixel, shared_images, sizes, pairing, refusals, thresholds, omission]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=6151)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix="br-corpus-bias-"))
    rng = random.Random(args.seed)
    try:
        for case in cases(root, rng):
            try:
                case()
            except AssertionError as exc:
                print("corpus_bias %s failed with --seed %d: %s" % (case.__name__, args.seed, str(exc)[:600]))
                if args.keep:
                    print("sweeps kept in", root)
                return 1
        print("corpus_bias: all cases passed with --seed %d" % args.seed)
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
