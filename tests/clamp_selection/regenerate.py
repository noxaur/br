"""Rebuild tests/clamp_selection/exports.tar.xz and metrics.json. Needs Blender 5.3+ with Cycles. Runs no renderer.

  python3 tests/clamp_selection/regenerate.py            # Cycles references and exports for every case
  python3 tests/clamp_selection/regenerate.py --export   # keep the frozen Cycles references, redo the exports

For every case in scene.py, renders Cycles CPU at scene.SPP for each seed in SEEDS and records the per-seed RGB
means of each ROI, then exports the scene with the public exporter as `-- OUT.br --sample-clamp`. --export
requires the frozen record to match scene.py's provenance and case list, keeps its Cycles values and sources
and only rebuilds each scene and re-exports it, for example after an exporter change. Export warnings are
recorded, not judged. Exports are stored once per distinct file, named by SHA-256, in one deterministic xz tar.

Environment: BLENDER (default blender), EXPORTER (default tools/export_blender.py), JOBS parallel Blender
processes (default 4), BLENDER_THREADS for Blender -t (default: Blender's choice). A Windows blender.exe
launched from WSL gets Windows paths through wslpath; its CRLF exports are stored with LF line endings like
every other platform's.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import scene  # noqa: E402
from cycles_parity import provenance, require_match  # noqa: E402

BLENDER = os.environ.get("BLENDER", "blender")
EXPORTER = Path(os.environ.get("EXPORTER", HERE.parents[1] / "tools" / "export_blender.py")).resolve()
OPTION = "--sample-clamp"
SEEDS = (101, 202)
WINDOWS = BLENDER.lower().endswith(".exe")


def path(p):
    p = str(p)
    if WINDOWS:
        return subprocess.run(["wslpath", "-w", p], check=True, capture_output=True, text=True).stdout.strip()
    return p


def blender(*args):
    threads = ["-t", os.environ["BLENDER_THREADS"]] if os.environ.get("BLENDER_THREADS") else []
    proc = subprocess.run([BLENDER, "-b", "--factory-startup", "-noaudio", *threads, "--python-exit-code", "1",
                           *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    log = (proc.stdout + proc.stderr).replace("\r\n", "\n")
    if proc.returncode:
        sys.exit(f"blender {' '.join(args)} exited {proc.returncode}:\n{log[-1200:]}")
    return log


def build(case, tmp, export_only):
    blend, target = Path(tmp) / f"{case}.blend", Path(tmp) / f"{case}.br"
    script = path(HERE / "scene.py")
    cycles = None
    if export_only:
        # scene.py's build mode cannot set a seed, and editing it would change the frozen provenance. Build the
        # scene exactly as a full regeneration does (saved before the first seed's render) and drop the render.
        out = Path(tmp) / f"{case}-discarded.json"
        blender("--python", script, "--", case, str(SEEDS[0]), path(out), path(blend))
    else:
        cycles = []
        for i, seed in enumerate(SEEDS):
            out = Path(tmp) / f"{case}-{seed}.json"
            blender("--python", script, "--", case, str(seed), path(out), *([path(blend)] if i == 0 else []))
            cycles.append({k: [round(v, 7) for v in rgb] for k, rgb in json.loads(out.read_text()).items()})
    log = blender(path(blend), "--python", path(EXPORTER), "--", path(target), OPTION)
    warnings = [line.split("export_blender: warning: ", 1)[1] for line in log.splitlines()
                if "export_blender: warning: " in line]
    print(case, "ok", flush=True)
    return case, target.read_bytes().replace(b"\r\n", b"\n"), warnings, cycles


def write(record, exports):
    """metrics.json with one line per case, and the deduplicated export archive."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", format=tarfile.USTAR_FORMAT, preset=9) as archive:
        for name in exports:  # first use in case order keeps similar files adjacent for xz
            info = tarfile.TarInfo(f"{name}.br")
            info.size, info.mtime, info.mode = len(exports[name]), 0, 0o644
            archive.addfile(info, io.BytesIO(exports[name]))
    (HERE / "exports.tar.xz").write_bytes(buffer.getvalue())
    head = {k: v for k, v in record.items() if k != "cases"}
    lines = [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()]
    cases = [f"  {json.dumps(c)}: {json.dumps(e, separators=(',', ':'))}" for c, e in record["cases"].items()]
    (HERE / "metrics.json").write_text("{\n" + "\n".join(lines) + '\n "cases": {\n' + ",\n".join(cases)
                                       + "\n }\n}\n")


def main(export_only):
    reference = provenance(HERE / "scene.py", frame=scene.FRAME, camera=scene.CAMERA, width=scene.W,
                           height=scene.H, depth=scene.DEPTH, inputs=())
    found = re.search(r"^VERSION (\S+) (\S+)$", blender(
        "--python-expr", "import bpy; print('VERSION', bpy.app.version_string, bpy.app.build_platform.decode())"),
        re.M)
    if export_only:
        old = json.loads((HERE / "metrics.json").read_text())
        require_match(old["reference"], reference)
        if old["cases"].keys() != scene.CASES.keys():
            sys.exit("case list changed; regenerate the Cycles references")
        record = {k: v for k, v in old.items() if k not in ("exporter_sha256", "exporter_option", "warnings")}
    else:
        record = dict(reference=reference, blender=found.group(1), device="CPU", seeds=list(SEEDS), spp=scene.SPP,
                      rois={k: list(v) for k, v in scene.ROIS.items()},
                      sources=[f"Blender {found.group(1)} {found.group(2)} CPU"], cases={})
    record.update(exporter_sha256=hashlib.sha256(EXPORTER.read_bytes()).hexdigest(), exporter_option=OPTION,
                  warnings=[])
    exports, cases = {}, {}
    with tempfile.TemporaryDirectory(prefix="clamp-selection-") as tmp, \
            ThreadPoolExecutor(int(os.environ.get("JOBS", "4"))) as pool:
        for case, data, warnings, cycles in pool.map(lambda c: build(c, tmp, export_only), scene.CASES):
            name = hashlib.sha256(data).hexdigest()
            exports[name] = data
            for w in warnings:
                if w not in record["warnings"]:
                    record["warnings"].append(w)
            entry = dict(export=name, warnings=[record["warnings"].index(w) for w in warnings])
            if export_only:
                entry.update(source=record["cases"][case]["source"], cycles=record["cases"][case]["cycles"])
            else:
                entry.update(source=0, cycles=cycles)
            cases[case] = entry
    record["cases"] = cases
    write(record, exports)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--export"]):
        sys.exit(__doc__)
    main(sys.argv[1:] == ["--export"])
