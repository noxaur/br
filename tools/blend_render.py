"""Resolve a saved Blender frame for the local renderer and terminal preview."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def film_options(report, linear, no_denoise):
    render, display = report["render"], report["display"]
    flags = []
    if render["transparent"]:
        flags.append("--transparent")
    if render["denoise"] and not no_denoise:
        flags.append("--oidn")
    if render["adaptive"]:
        flags.extend(["--adaptive", str(render["adaptive"])])
    elif render["adaptive"] == 0:
        print("br: automatic noise threshold unavailable, using the full sample count", file=sys.stderr)
    if linear:
        return flags
    view = display["view"]
    if view == "AgX":
        flags.extend(["--view", "agx", "--display", display["device"]])
        if display["look"] != "None":
            flags.extend(["--look", display["look"]])
    elif view == "Standard" and display["device"] == "sRGB":
        flags.extend(["--view", "srgb"])
    elif view != "Raw":
        print(f"br: unsupported view {view}, using linear RGB", file=sys.stderr)
    if "--view" in flags:
        flags.extend(["--gamma", str(display["gamma"])])
    if display["exposure"]:
        flags.extend(["--exposure", str(display["exposure"])])
    return flags


@contextmanager
def export_frame(root, source):
    with tempfile.TemporaryDirectory(prefix=".br-blend-", dir=root / "build") as folder:
        scene = Path(folder) / (source.stem + ".br")
        report = Path(folder) / "report.json"
        print(f"br: exporting {source} …", file=sys.stderr, flush=True)
        result = subprocess.run(["blender", "-b", "-Y", str(source.absolute()), "--python-exit-code", "1",
                                 "-P", root / "tools/export_blender.py", "--", scene, "--report", report],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if result.returncode or not report.is_file():
            print(result.stdout, file=sys.stderr)
            sys.exit("br: Blender export failed")
        data = json.loads(report.read_text())
        for warning in data["warnings"]:
            print(f"br: {warning}", file=sys.stderr)
        for issue in data["issues"]:
            if issue["status"] == "unsupported":
                print(f'br: {issue["detail"]}', file=sys.stderr)
        yield scene, data["render"], data

@contextmanager
def native_frame(binary, source):
    result = subprocess.run([binary, "--blend-info", source], stdout=subprocess.PIPE, text=True)
    if result.returncode:
        sys.exit(result.returncode)
    data = json.loads(result.stdout)
    yield source.absolute(), data["render"], data
