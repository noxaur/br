# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Per William Krogstad-Østensen
# See licenses/GPL-3.0-or-later.txt for the Blender integration license.
"""Blender subprocess for tools/ingest.py. Only opens inputs with autoexec disabled. See docs/ingestion.md."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import ingest_snapshot as snap  # noqa: E402


class Refused(Exception):
    pass


class Unreadable(Exception):
    pass


def run_exporter(args, trace):
    """Run the public exporter in this session. Returns its failure message, or None."""
    script = Path(__file__).resolve().parent.parent / "export_blender.py"
    argv = [str(script), "--", str(args.br), "--report", str(args.report)]
    if args.sample_clamp:
        argv.append("--sample-clamp")
    original = sys.argv
    try:
        sys.argv = argv
        runpy.run_path(str(script), run_name="__main__", init_globals={"ingestion_trace": trace})
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return str(exc.code)
    finally:
        sys.argv = original
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("snapshot", "replay", "export"))
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--frame", type=int)
    parser.add_argument("--sample", type=float, action="append", default=[])
    parser.add_argument("--remap", type=Path)
    parser.add_argument("--expect", type=Path)
    parser.add_argument("--br", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sample-clamp", action="store_true")
    parser.add_argument("--allow-drift", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(status="error", detail="", mode=args.mode, dependencies=[], diagnostics=[],
                  blender=dict(version=bpy.app.version_string, build_hash=bpy.app.build_hash.decode(),
                               build_platform=bpy.app.build_platform.decode()))
    diagnostics = snap.Diagnostics()

    def save():
        result["diagnostics"] = diagnostics.sorted()
        tmp = args.out / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n")
        tmp.replace(args.out / "result.json")

    try:
        flags = set(sys.argv[:sys.argv.index("--")])
        if ("--factory-startup" not in flags or not {"--disable-autoexec", "-Y"} & flags
                or "--offline-mode" not in flags or not bpy.app.background
                or bpy.context.preferences.filepaths.use_scripts_auto_execute or bpy.app.online_access):
            raise Refused("require -b --factory-startup --disable-autoexec --offline-mode")
        root = args.root.resolve(strict=True)
        source = Path(os.path.abspath(args.input))
        paths = snap.Paths(str(root), json.loads(args.remap.read_text()) if args.remap else None)
        if paths.inside(str(source)) is None or source.suffix.lower() != ".blend" or not source.is_file():
            raise Refused("expected a .blend file inside the root")
        try:
            loaded = bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
        except RuntimeError as exc:
            raise Unreadable(str(exc).strip().splitlines()[0].replace(str(source), source.name)) from None
        if "FINISHED" not in loaded:
            raise Unreadable("the load was cancelled")
        scene = bpy.context.scene
        dependencies = snap.scan_dependencies(paths, diagnostics)
        result["dependencies"] = dependencies
        result["snapshot"] = snap.snapshot(scene, paths, diagnostics, str(args.out), args.frame, dependencies,
                                           args.expect, args.sample)
        result["status"] = "ok"
        if args.mode in ("replay", "export"):
            incomplete = [d["raw"] for d in dependencies if d["status"] in ("missing", "outside_root")]
            replay = snap.compare_snapshots(str(args.expect), str(args.out))
            replay["unresolved"] = incomplete
            result["replay"] = replay
            if replay["match"] == "drift" and not args.allow_drift:
                result.update(status="drift", detail="; ".join(replay["differences"][:6]))
            elif args.mode == "export":
                save()
                result["instances"] = []
                failure = run_exporter(args, result["instances"])
                if failure is not None:
                    result.update(status="export_failed", detail=failure)
                    for path in (args.br, args.report):
                        path.unlink(missing_ok=True)
    except Refused as exc:
        result.update(status="refused", detail=str(exc))
    except Unreadable as exc:
        result.update(status="unreadable", detail=str(exc))
    except Exception as exc:
        result.update(status="error", detail="%s: %s" % (type(exc).__name__, exc))
        traceback.print_exc()
    finally:
        for record in result["dependencies"]:
            record.pop("_abs", None)
        save()


if __name__ == "__main__":
    main()
