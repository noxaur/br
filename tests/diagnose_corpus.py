# SPDX-License-Identifier: MIT
"""Recreate the small public diagnosis study offline, including clean-room replays."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests/diagnose/failures.json").read_bytes())["results"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "build/corpus")
    parser.add_argument("--backend", choices=["cpu", "metal", "cuda"], default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for row in CASES:
        key = row["id"]
        case = args.out / Path(key).name
        subprocess.run([ROOT / "br", "diagnose", key, "--cache", args.cache, "--backend", args.backend,
                        "--size", "24", "--spp", "16", "--budget", str(row["attempts"]), "-o", case], check=True)
        report = json.loads((case / "report.json").read_text())
        assert report["input_sha256"] == row["input_sha256"]
        assert report["baseline"]["status"] == "persistent-pixel-error", key
        assert report["final"]["complexity"]["nodes"] < report["baseline"]["complexity"]["nodes"], key
        scratch = case / "clean"
        scratch.mkdir()
        for name in ("case.blend", "replay.json"):
            shutil.copyfile(case / name, scratch / name)
        subprocess.run([ROOT / "br", "diagnose", "replay.json", "-o", "verified"], cwd=scratch, check=True)
        replay = json.loads((scratch / "verified/report.json").read_text())
        assert replay["reproduced"] and len(replay["baseline"]["effects"]) == 4, key
        print(key, report["baseline"]["effects"], "->", replay["baseline"]["effects"])


if __name__ == "__main__":
    main()
