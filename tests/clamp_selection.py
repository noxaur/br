"""Cycles sample clamping of sampled point lights against frozen Cycles CPU references. Public CLI only.

  python3 tests/clamp_selection.py RENDERER                 # supported cases: silent on parity
  python3 tests/clamp_selection.py RENDERER --all           # every case, diagnostics included: one line each
  python3 tests/clamp_selection.py RENDERER --case GLOB ...  # only cases whose name matches a glob
  python3 tests/clamp_selection.py --list                   # case names and groups, no rendering

RENDERER is any public executable (build/br, build/br-cuda, build/br-metal); no Blender is needed. Exit status
0 when every selected case matches, 1 when any mismatches or fails to render, 2 for an inconsistent fixture.
--case may be repeated and combines with --all; without --all, diagnostic cases stay out unless matched.

Groups:
  input       record grammar through tiny public scenes: each rejected input renders without its selection
              mode but exits with a diagnostic and no image with it; limits of 0 render identically with or
              without a selection mode or record
  original    the 48 cases of #38: one, two equal, two unequal and blocked lights, tree off and on, cap off,
              on the family's own class (1) or on the other class only (1)
  control     held-out light sets with every cap off
  heldout     held-out light sets with caps 0.5, 2 and 8 on the family's own class
  diagnostic  held-out cases with the light tree on, three lights and an active cap (--all only)

tests/clamp_selection/scene.py describes the scenes: a Lambert floor, zero-radius point lights, optional black
cards just below a light and an optional IOR-1 glass box that moves the light samples to the second vertex.
The renderer sees only the frozen exports in exports.tar.xz, stored once per distinct file and named by
SHA-256; metrics.json maps each case to its export and the two Cycles seeds' ROI means.
tests/clamp_selection/regenerate.py rebuilds them.

Each distinct export runs at two seeds. Cases sharing the same bytes still compare against their own
Cycles measurements. A channel of an ROI mean matches when
|Cycles - renderer| <= 0.001 + 0.01 |Cycles| + 3 (Cycles seed spread + renderer seed spread),
the rule of the original live comparison. Every case is judged by that rule alone.
"""
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycles_parity import Render, provenance, require_match  # noqa: E402

HERE = Path(__file__).resolve().parent / "clamp_selection"
sys.path.insert(0, str(HERE))
import scene  # noqa: E402

# Candidate settings, stated here independently of the frozen record and checked against it.
FRAME, CAMERA, WIDTH, HEIGHT, DEPTH = 1, "SelectionCam", 16, 16, 4
SPP, SEEDS = 1024, (7, 8)
ABS, REL, SPREAD = 0.001, 0.01, 3.0

# Record grammar: RECORD direct indirect [uniform|tree]. Tiny scenes, 4 x 4 pixels.
RECORD = "hit_clamp"
TINY = dict(width=4, height=4, spp=4, depth=2, seed=1)
FLOOR = ("camera 0 0 5 0 0 0 0 1 0 30\nmat w 1 1 1\n"
         "tri w -2 -2 0 2 -2 0 2 2 0\ntri w -2 -2 0 2 2 0 -2 2 0\n")
P1, P2, P3 = "point -1 0 2 10 10 10\n", "point 1 0 2 5 5 5\n", "point 0 1 2 3 3 3\n"
REJECT = {
    "input-tree-three-points": f"{RECORD} 1 0 tree\n{FLOOR}{P1}{P2}{P3}",
    "input-tree-indirect-only-three-points": f"{RECORD} 0 1 tree\n{FLOOR}{P1}{P2}{P3}",
    "input-uniform-no-lights": f"{RECORD} 1 0 uniform\n{FLOOR}",
    "input-tree-no-lights": f"{RECORD} 0 1 tree\n{FLOOR}",
    "input-unknown-mode":f"{RECORD} 1 0 power\n{FLOOR}{P1}",
    "input-two-modes": f"{RECORD} 1 0 tree uniform\n{FLOOR}{P1}",
    "input-uniform-point-radius": f"{RECORD} 1 0 uniform\n{FLOOR}point -1 0 2 10 10 10 radius 0.1\n",
    "input-uniform-zero-point": f"{RECORD} 1 0 uniform\n{FLOOR}{P1}point 1 0 2 0 0 0\n",
    "input-uniform-area": f"{RECORD} 1 0 uniform\n{FLOOR}{P1}area -1 0 2 0.5 0 0 0 0.5 0 10 10 10\n",
    "input-tree-spot": f"{RECORD} 1 0 tree\n{FLOOR}spot -1 0 2 1 0 0 0 1 0 0 0 -1 45 0 10 10 10\n",
    "input-uniform-medium": f"{RECORD} 1 0 uniform\n{FLOOR}{P1}medium -1 -1 0 1 1 1 0.1 0.1 0.1 0 0 0 0 1\n",
    "input-tree-world": f"{RECORD} 1 0 tree\nworld 0.1 0.1 0.1\n{FLOOR}{P1}",
    "input-uniform-emission": (f"{RECORD} 1 0 uniform\n{FLOOR}{P1}mat e 0 0 0 emission 1 1 1\n"
                               "tri e -1 -1 0.5 1 -1 0.5 1 1 0.5\n"),
}
ACCEPT = {  # (record lines, scene), rendered and compared byte for byte with the first entry of each set
    "input-zero-limits-identical": [
        ("", f"{FLOOR}{P1}{P2}{P3}"),
        (f"{RECORD} 0 0\n", f"{FLOOR}{P1}{P2}{P3}"),
        (f"{RECORD} 0 0 uniform\n", f"{FLOOR}{P1}{P2}{P3}"),
        (f"{RECORD} 0 0 tree\n", f"{FLOOR}{P1}{P2}{P3}"),
    ],
    "input-zero-limits-ignore-scope": [
        ("", f"world 0.1 0.1 0.1\n{FLOOR}{P1}area 1 0 2 0.5 0 0 0 0.5 0 10 10 10\n"),
        (f"{RECORD} 0 0 tree\n", f"world 0.1 0.1 0.1\n{FLOOR}{P1}area 1 0 2 0.5 0 0 0 0.5 0 10 10 10\n"),
    ],
    "input-tree-two-points-accepted": [(f"{RECORD} 1 0 tree\n", f"{FLOOR}{P1}{P2}")],
    "input-uniform-three-points-accepted": [(f"{RECORD} 1 0 uniform\n", f"{FLOOR}{P1}{P2}{P3}")],
}


class FixtureError(Exception):
    pass


def group(case):
    spec = scene.CASES[case]
    if spec["set"] == "original":
        return "original"
    if spec["clamp"] == (0.0, 0.0):
        return "control"
    if spec["tree"] and len(scene.LIGHTS[spec["lights"]]) > 2:
        return "diagnostic"
    return "heldout"


def groups():
    return {**{c: "input" for c in (*REJECT, *ACCEPT)}, **{c: group(c) for c in scene.CASES}}


def load():
    metrics = json.loads((HERE / "metrics.json").read_text())
    try:
        require_match(metrics["reference"], provenance(HERE / "scene.py", frame=FRAME, camera=CAMERA,
                                                       width=WIDTH, height=HEIGHT, depth=DEPTH, inputs=()))
    except AssertionError as error:
        raise FixtureError(f"scene.py provenance: {error}") from None
    if metrics["cases"].keys() != scene.CASES.keys():
        raise FixtureError("metrics.json and scene.py list different cases")
    with tarfile.open(HERE / "exports.tar.xz", "r:xz") as archive:
        exports = {m.name.removesuffix(".br"): archive.extractfile(m).read() for m in archive.getmembers()}
    for name, data in exports.items():
        if hashlib.sha256(data).hexdigest() != name:
            raise FixtureError(f"exports.tar.xz member {name}.br does not match its name")
    if {e["export"] for e in metrics["cases"].values()} != exports.keys():
        raise FixtureError("metrics.json and exports.tar.xz list different exports")
    return metrics, exports


def channel_means(px, box):
    x0, y0, x1, y1 = box
    n = (x1 - x0) * (y1 - y0)
    return [sum(px[(HEIGHT - 1 - y) * WIDTH + x][c] for y in range(y0, y1) for x in range(x0, x1)) / n
            for c in range(3)]


def judge(cycles, frames, rois):
    """(match, detail of the channel closest to or furthest past its limit)."""
    ok, worst = True, None
    for name, box in rois.items():
        a, b = cycles[0][name], cycles[1][name]
        c, d = (channel_means(px, box) for px in frames)
        for ch in range(3):
            want, got = (a[ch] + b[ch]) / 2, (c[ch] + d[ch]) / 2
            limit = ABS + REL * abs(want) + SPREAD * (abs(a[ch] - b[ch]) + abs(c[ch] - d[ch]))
            excess = abs(want - got) - limit
            ok &= excess <= 0
            if worst is None or excess > worst[0]:
                worst = (excess, f"{name}.{'rgb'[ch]} Cycles {want:.5f} renderer {got:.5f} limit {limit:.5f}")
    return ok, worst[1]


def input_case(render, case):
    """(match, detail) for one grammar case."""
    t = TINY
    args = (t["width"], t["height"], t["spp"], t["depth"], t["seed"])
    try:
        if case in REJECT:
            # The same scene without a selection mode must render, so only the mode can cause the rejection.
            record, rest = REJECT[case].split("\n", 1)
            render(" ".join(record.split()[:3]) + "\n" + rest, *args)
            render.reject(REJECT[case], *args)
            return True, "rejected; renders without the mode"
        frames = [render(record + body, *args) for record, body in ACCEPT[case]]
    except AssertionError as error:  # how cycles_parity.Render reports a failed render or a wrong acceptance
        return False, str(error)
    if any(f != frames[0] for f in frames[1:]):
        return False, "renders differ"
    return True, "rendered" + (" identically" if len(frames) > 1 else "")


def main(renderer, show_all, globs):
    try:
        metrics, exports = load()
    except FixtureError as error:
        print(f"fixture error: {error}")
        return 2
    names = groups()
    selected = [c for c, g in names.items()
                if (any(fnmatchcase(c, p) for p in globs) if globs else show_all or g != "diagnostic")]
    failed = 0
    # The export digest identifies the entire input. Dimensions, depth and seeds are fixed for this run.
    rendered = {}
    with Render(renderer) as render:
        for case in selected:
            if names[case] == "input":
                ok, detail = input_case(render, case)
            else:
                entry = metrics["cases"][case]
                digest = entry["export"]
                try:
                    if digest not in rendered:
                        path = render.root / f"{case}.br"
                        path.write_bytes(exports[digest])
                        rendered[digest] = [render.file(path, WIDTH, HEIGHT, SPP, DEPTH, seed) for seed in SEEDS]
                    ok, detail = judge(entry["cycles"], rendered[digest], metrics["rois"])
                except AssertionError as error:  # cycles_parity.Render: the renderer failed
                    ok, detail = None, str(error)
            failed += not ok
            if show_all or not ok:
                status = "match" if ok else "MISMATCH" if ok is False else "ERROR"
                print(f"{names[case]} {case} {status} {detail}", flush=True)
    if show_all or failed:
        print(f"{failed}/{len(selected)} mismatches")
    return int(failed != 0)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--list"]:
        for case, g in groups().items():
            print(g, case)
        sys.exit(0)
    show_all = "--all" in args
    args = [a for a in args if a != "--all"]
    globs = args[2::2] if args[1::2] == ["--case"] * len(args[1::2]) else None
    if not args or args[0].startswith("-") or len(args) % 2 != 1 or globs is None:
        sys.exit(__doc__)
    sys.exit(main(args[0], show_all, globs))
