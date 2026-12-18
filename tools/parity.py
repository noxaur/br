"""Run the versioned public comparison matrix and retain per-gate evidence.

python3 tools/parity.py --backend cpu --backend metal
python3 tools/parity.py --feature geometry --feature camera-film --offline
Worker-only CUDA evidence is recorded by tools/test_workers.py --report FILE.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import check

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "docs/parity-v1.json"


def main():
    manifest = json.loads(MATRIX.read_text())
    if manifest["schema"] != 1:
        raise SystemExit("Unsupported parity matrix")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", action="append", choices=["cpu", "metal", "cuda"])
    parser.add_argument("--feature", action="append", choices=manifest["features"])
    parser.add_argument("-v", "--verbose", action="store_true", help="show every gate result")
    parser.add_argument("--offline", action="store_true", help="run only Blender-free controls")
    parser.add_argument("--output", type=Path, default=ROOT / "build/parity")
    args = parser.parse_args()
    if check.role() == "controller":
        raise SystemExit("Omarchy is controller only. Run python3 tools/test_workers.py --all --report FILE")
    os.chdir(ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=args.output)).resolve()
    report = dict(schema=1, matrix_sha256=hashlib.sha256(MATRIX.read_bytes()).hexdigest(),
                  blender=None, renderers={}, results=[])
    if not args.offline:
        if not check.blender_cli():
            parser.error("Live comparisons require Blender. Use --offline for CLI controls.")
        version = subprocess.check_output([check.blender_cli(), "--version"], text=True).splitlines()
        report["blender"] = version[0]
    env = dict(os.environ, ARTIFACTS=str(folder / "failures"))
    check.blender_path(env)
    print("Evidence", folder, flush=True)
    for backend in dict.fromkeys(args.backend or ["cpu"]):
        counts = Counter()
        exe = "build/br" + ("" if backend == "cpu" else "-" + backend)
        subprocess.run(["make", exe], check=True)
        report["renderers"][backend] = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
        # Use the exact same public commands and offline substitutions as make test.
        gates = {c.name.removesuffix("-matrix"): c for c in check.public_checks(exe, "-matrix")}
        for feature in dict.fromkeys(args.feature or manifest["features"]):
            for name in manifest["features"][feature]["gates"]:
                gate = gates.get(name)
                if not gate:
                    raise SystemExit(f"Matrix refers to missing gate {name}")
                live = bool(gate.needs)
                cmd = gate.cmd
                if args.offline and live:
                    cmd = gate.degraded[0] if gate.degraded else None
                    live = False
                row = dict(feature=feature, backend=backend, gate=name, command=cmd, live_requested=live,
                           status="skipped" if cmd is None else "pending")
                report["results"].append(row)
                if cmd:
                    log = folder / f"{backend}-{name}.log"
                    row["log"] = log.name
                    with log.open("w") as out:
                        print(shlex.join(cmd), file=out, flush=True)
                        def run():
                            return subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT,
                                                  timeout=gate.timeout).returncode
                        try:
                            if backend == "cpu":
                                code = run()
                            else:
                                with check.queued("gpu"):
                                    code = run()
                            row["status"] = "fail" if code else "pass"
                        except subprocess.TimeoutExpired:
                            row["status"] = "timeout"
                counts[row["status"]] += 1
                if args.verbose:
                    print(backend, name, row["status"], flush=True)
                elif row["status"] in ("fail", "timeout") and counts["fail"] + counts["timeout"] <= 3:
                    print(backend, name, row["status"])
                    for line in check.excerpt(log.read_text(errors="replace")):
                        print(" ", line)
                    print(f"  $ {shlex.join(cmd)}\n  log: {log}", flush=True)
                (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{backend}: " + ", ".join(f"{n} {status}" for status, n in counts.items()), flush=True)
    return int(any(r["status"] not in ("pass", "skipped") for r in report["results"]))


if __name__ == "__main__":
    sys.exit(main())
