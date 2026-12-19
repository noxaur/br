# SPDX-License-Identifier: MIT
"""Live black-box diagnosis checks. python3 tests/diagnose.py [new scratch directory]"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compute_queue import run_job


def check(root):
    print(root, flush=True)
    run_job("cpu", ["blender", "-b", "--factory-startup", "--disable-autoexec", "--offline-mode",
                    "--python-exit-code", "1", "-P", ROOT / "tests/diagnose_blender.py", "--", root],
            interactive=True, check=True)
    source = root / "packed.blend"
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    # Inject a red-channel error only when a cubic texture is still evaluated.
    # The renderer does the actual work. A wrong cut produces a green error.
    fault = root / "defect"
    fault.write_text(f"""#!{sys.executable}
from array import array
from pathlib import Path
import subprocess, sys
subprocess.run([{str(ROOT / 'build/br')!r}, *sys.argv[1:]], check=True)
scene, image = map(Path, sys.argv[-7:-5])
if sys.argv[2] == 'combined':
    channel = 0 if 'cubic_mirror' in scene.read_text() else 1
    header = image.read_bytes().split(b'\\n', 3)
    values = array('f', header.pop())
    if values[0] > 5:
        # Removing two cubes switches off only the held-out green defect.
        holdout = sys.argv[-1] == '32088'
        for i in range(0, len(values), 3):
            values[i] += 1
            if not holdout or scene.read_text().count('tri default') == 36:
                values[i+1] += .5
    else:
        for i in range(channel, len(values), 3):
            values[i] += 0.5
    image.write_bytes(b'\\n'.join(header+[values.tobytes()]))
""")
    fault.chmod(0o755)

    def run(name, *flags, code=0):
        out = root / name
        cmd = [ROOT / "br", "diagnose", *flags, "-o", out]
        result = subprocess.run(cmd)
        assert result.returncode == code, cmd
        return json.loads((out / "report.json").read_bytes())

    noise = run("control", root / "noise.blend", "--size", "16", "--spp", "16")
    assert noise["baseline"]["status"] == "inconclusive" and not noise["attempts"]
    assert len(set(noise["baseline"]["effects"])) > 1
    omission = run("warning", root / "warning.blend", "--size", "16", "--spp", "16", "--budget", "0")
    assert omission["baseline"]["status"] == "export-omission"
    assert any("spread" in i["detail"] for i in omission["baseline"]["issues"])
    flat = root / "flat.json"
    flat.write_text(json.dumps([dict(blend=source.name, input_sha256=original, backend="cpu",
                                     replay="legacy --size 16 --spp 4 --seed 410")]))
    flags = [flat, "--renderer", fault, "--region", "5,5,5,5"]
    first = run("result", *flags, "--budget", "1")
    assert first["signature"]["channel"] == "R" and first["signature"]["sign"] == 1
    assert first["signature"]["region"] == [5, 5, 5, 5]
    assert first["baseline"]["complexity"]["images"] == 1
    assert set(first["probes"]["normals"]["components"]) == set("XYZ")
    case = root / "result/case.blend"
    case.unlink()
    case.hardlink_to(source)
    run("result", *flags, "--resume", "--budget", "2", code=1)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original
    case.unlink()
    result = run("result", *flags, "--resume", "--budget", "22")
    assert result["attempts"][:1] == first["attempts"]
    assert result["final"]["complexity"]["objects"] < result["baseline"]["complexity"]["objects"]
    assert result["reproduced"] and len(result["final"]["effects"]) == 4
    assert any("signed-effect" in a["result"].get("rejected", []) for a in result["attempts"])
    assert any(a["accepted"] and a["edits"][0][0] == "links" for a in result["attempts"])
    assert any(not a["accepted"] and a["edits"][0][0] == "sampling" for a in result["attempts"])
    assert any(p.get("edit", [""])[0] == "sampling" for p in result["suspects"])
    assert {p.get("probe") for p in result["suspects"]} >= {"material-inputs"}
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original
    scratch = root / "isolated"
    scratch.mkdir()
    for name in ("case.blend", "replay.json"):
        shutil.copyfile(root / "result" / name, scratch / name)
    assert run("fresh", scratch / "replay.json", "--renderer", fault)["reproduced"]
    assert not run("fixed", scratch / "replay.json", code=1)["reproduced"]
    for name, body, status in [
            ("crash", "exit 19", "renderer-failure"),
            ("unstable", f'"{fault}" "$@" || exit 1\nif [ -f 0-br.pfm ] && [ -f 3-br.pfm ]; then '
                         'printf x | dd of=3-br.pfm bs=1 seek=60 conv=notrunc; fi', "nondeterminism")]:
        bad = root / name
        bad.write_text("#!/bin/sh\n" + body + "\n")
        bad.chmod(0o755)
        obs = run(name+"-run", flat, "--renderer", bad, code=int(name == "crash"))
        assert obs["baseline"]["status"] == status and not obs["attempts"]
    # Both layouts must reject an unrelated historical pair even when
    # the live renderer now produces a strong, repeatable discrepancy.
    for name, folder in (("old", "../run-old/0000-none"), ("flat", "shader-cpu")):
        matrix = root / name
        matrix.mkdir()
        images = matrix / folder
        images.mkdir(parents=True)
        for backend in ("cycles", "cpu"):
            shutil.copyfile(root / "result/original/0-cycles.pfm", images / (backend + ".pfm"))
        row = dict(backend="cpu", blend="../packed.blend", folder=folder, input_sha256=original,
                   replay="old --size 16 --spp 4 --seed 410")
        (matrix / "report.json").write_text(json.dumps(dict(results=[row])))
        saved = run(name+"-out", matrix, *flags[1:], code=1)
        assert saved["archive"]["status"] == "different-signature" and not saved["attempts"]
    legacy = root / "legacy.json"
    legacy.write_text(json.dumps(dict(blend=source.name, replay="legacy --mutation shift")))
    invalid = subprocess.run([ROOT / "br", "diagnose", legacy, "-o", root / "invalid"],
                             capture_output=True, text=True)
    assert invalid.returncode and "mutated corpus row" in invalid.stderr
    bright = run("fallback", root / "bright.blend", "--renderer", fault, "--size", "16",
                 "--spp", "4", "--seed", "410", "--budget", "3")
    assert bright["signature"]["channel"] == "G"
    assert bright["failed_validation"]["result"]["rejected"] and bright["selected"] == "packed"
    assert bright["reproduced"]
    print("PASS diagnosis controls and clean replay")


if __name__ == "__main__":
    if sys.argv[1:]:
        folder = Path(sys.argv[1]).resolve()
        folder.mkdir()
        check(folder)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp))
