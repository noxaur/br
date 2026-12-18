# SPDX-License-Identifier: MIT
"""Regenerate the metadata-only corpus lock from public API snapshots."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BLENDER = "02f0899d78e374b63e7181d9061e1f7ab03419cc"  # v5.3.0
RENDER = "c93de2883911162b21d01c6ae912f94c7221d86c"  # tests/files/render
LUX = "74d882572a6c290b662c027ac59a1cd2ebdcc301"
LUX_TREE = "6d5ae1fa60f9c16fc2d57d073baa68b42526be83"
SOURCES = {
    "tree.json": f"https://api.github.com/repos/blender/blender/git/trees/{RENDER}?recursive=1",
    "luxscenes": f"https://api.github.com/repos/LuxCoreRender/LuxCoreTestScenes/git/trees/{LUX}?recursive=1",
    "bench": "https://opendata.blender.org/benchmarks/metadata/",
}
UNKNOWN = "Unknown asset terms. Review upstream before use. Local only."
DEMOS = {
    "AtvBuggy.zip": ("buggy2.1.blend", 529635, "f463db5e652365d8dd3ccd4e3eaebb3b9ed7fdf1c519f5ee5f45b0ca291071f6"),
    "BMW27.blend.zip": ("BMW27.blend", 3009385, "08170de260488c14855a13db81c8d5ad844bc6162c3db13e1d9ba8094f55fe2b"),
}


def verify_tree(snapshot, root):
    """Check every subtree against the pinned Git tree, including excluded files."""
    if snapshot.get("truncated", True):
        raise ValueError("incomplete tree")
    children = defaultdict(list)
    for row in snapshot["tree"]:
        folder, _, name = row["path"].rpartition("/")
        children[folder].append((name, row))

    def check(folder, expected):
        data = bytearray()
        rows = children.pop(folder, [])
        for name, row in sorted(rows, key=lambda pair: pair[0] + ("/" if pair[1]["type"] == "tree" else "")):
            if row["type"] == "tree":
                check(row["path"], row["sha"])
            elif row["mode"] not in ("100644", "100755"):
                raise ValueError(row["path"])
            data.extend((row["mode"].lstrip("0") + " " + name + "\0").encode())
            data.extend(bytes.fromhex(row["sha"]))
        if hashlib.sha1(f"tree {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(f"unverified Git tree {folder!r}")
    check("", root)
    if children:
        raise ValueError("unreachable files in Git tree")


def git_family(family, snapshot):
    blender = family == "blender"
    verify_tree(snapshot, RENDER if blender else LUX_TREE)
    result = {
        "revision": BLENDER if blender else LUX,
        "repository": "blender/blender" if blender else "LuxCoreRender/LuxCoreTestScenes",
        "prefix": "tests/files/render/" if blender else "",
        "terms": UNKNOWN if blender else "Repository declares Apache-2.0 for software. " + UNKNOWN,
        "metadata": SOURCES["tree.json" if blender else "luxscenes"],
    }
    blobs = {r["path"]: r["sha"] for r in snapshot["tree"] if r["type"] == "blob"}
    scenes = {}
    for path in sorted(blobs):
        p = PurePosixPath(path)
        if p.suffix not in (".blend", ".cfg"):
            continue
        if blender:
            category = p.parts[0]
            key = str(p.with_suffix(""))
            ref = str(p.parent / "cycles_renders" / (p.stem + ".png"))
        else:
            category = p.parts[1]
            key = str((p.with_suffix("") if p.suffix == ".blend" else p).relative_to("scenes"))
            ref = f"scenes/{category}/reference.png"
        scenes[f"{family}/{key}"] = dict(category=category, path=path, kind=p.suffix[1:],
                                        reference=ref if ref in blobs else None)
    refs = {s["reference"] for s in scenes.values()}
    result["scenes"] = scenes
    result["blobs"] = {p: sha for p, sha in sorted(blobs.items())
                       if p in refs or (not any(i.endswith("_renders") for i in p.split("/"))
                                        and not p.endswith((".py", ".txt", ".blend_DISABLED"))
                                        and (blender or p.startswith("scenes/")))}
    return result


def archives(metadata):
    versions = metadata["message"]["blender_versions"]
    scenes = next(v for v in versions if v["label"] == "5.3.0")["available_scenes"]
    open_data = {}
    if {item["label"] for item in scenes} != {"monster", "classroom", "junkshop"}:
        raise ValueError("review changed Open Data inventory")
    for item in scenes:
        if not item["url"].startswith("https://opendata.blender.org/cdn/BlenderBenchmark2.0/scenes/"):
            raise ValueError("unexpected Open Data source")
        open_data["opendata/" + item["label"]] = dict(
            category="5.3.0", path=item["url"].split("/")[-1], kind="archive", reference=None,
            url=item["url"], size=item["size"], revision=item["checksum"],
            entrypoint=item["label"] + "/main.blend")
    demo = {}
    index = "https://download.blender.org/demo/test/"
    for path, (entrypoint, size, sha) in DEMOS.items():
        demo["demo/" + path.split(".")[0]] = dict(
            category="test", path=path, kind="archive", reference=None,
            url=index + path, size=size, revision=sha, entrypoint=entrypoint)
    return {"opendata": dict(metadata=SOURCES["bench"], terms=UNKNOWN, scenes=open_data),
            "demo": dict(metadata=index, terms=UNKNOWN, scenes=demo)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, help="offline directory containing tree.json, luxscenes and bench")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    def read(key):
        if args.snapshots:
            return json.loads((args.snapshots / key).read_bytes())
        request = Request(SOURCES[key], headers={"User-Agent": "br-conformance/1 (local renderer conformance)"})
        with urlopen(request, timeout=20) as response:
            return json.loads(response.read(8 << 20))

    data = {"blender": git_family("blender", read("tree.json")),
            "luxcore": git_family("luxcore", read("luxscenes")), **archives(read("bench"))}
    lock = ROOT / "corpus" / "sources.json"
    content = json.dumps({"version": 1, "families": data}, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.check:
        if lock.read_text(encoding="utf-8") != content:
            raise SystemExit("corpus lock differs")
    else:
        lock.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
