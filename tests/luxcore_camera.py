"""Compare the pinned three-sphere camera and linear film with a native LuxCore control."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from corpus_images import compare, read

INPUTS = {
    "scene.scn": "2981d405a80bbf7ebe7c60d98f4be33cf3455e143df184ff6ae0019811f71f0a",
    "sphere-left.ply": "f04225306c4c09802ec6c2c30c0b4cb3de2db9f1fe9b3f91201daea0465b3afb",
    "sphere-mid.ply": "8015ed169bce252baf58be78013de406212a5d9243d81833e5c51be05628a44c",
    "sphere-right.ply": "930340122900a8aaf27e61d0e1821db968a2b258fdf312d797e8fd85e2859d1f",
}


def prepare(source, out):
    for name, digest in INPUTS.items():
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Expected pinned 3-spheres input {name}")
        if name.endswith(".ply"):
            (out / name).write_bytes(data)
        else:
            lines = data.decode().splitlines()
    native = [l for l in lines if l.startswith(("scene.camera.", "scene.objects."))]
    camera = dict(l.split(" = ") for l in native if l.startswith("scene.camera."))
    scene = ["world 0 0 0"]
    for name, color in (("left", "1 0 0"), ("mid", "0 2 0"), ("right", "0 0 4")):
        key = "scene.materials.glass-" + name
        native.extend([key + ".type = matte", key + ".kd = 0 0 0", key + ".emission = " + color])
        scene.append(f"mat {name} 0 0 0 emission {color}")
        # These pinned ASCII triangles need only positions for constant emission.
        mesh = (out / f"sphere-{name}.ply").read_text().splitlines()
        count = int(next(l for l in mesh if l.startswith("element vertex ")).split()[-1])
        rows = mesh[mesh.index("end_header") + 1:]
        points = [" ".join(l.split()[:3]) for l in rows[:count]]
        for row in rows[count:]:
            n, a, b, c = map(int, row.split())
            if n != 3:
                raise ValueError("Expected triangle")
            scene.append(f"tri {name} {points[a]} {points[b]} {points[c]}")
    (out / "scene.scn").write_text("\n".join(native) + "\n")
    return camera, "\n".join(scene) + "\n"


def reference(width, height, seed):
    import pyluxcore as lux
    lux.Init()
    props = lux.Properties()
    settings = {"scene.file": "scene.scn", "film.width": width, "film.height": height,
                "renderengine.seed": seed, "batch.haltspp": 32, "native.threads.count": 4,
                "film.filter.type": "BOX", "film.filter.width": .5, "sampler.type": "SOBOL",
                "renderengine.type": "PATHCPU"}
    for key, value in settings.items():
        props.Set(lux.Property(key, value))
    config = lux.RenderConfig(props)
    session = lux.RenderSession(config)
    session.Start()
    try:
        while not session.HasDone():
            time.sleep(.05)
            session.UpdateStats()
        pixels = array("f", [0]) * (width * height * 3)
        session.GetFilm().GetOutputFloat(lux.FilmOutputType.RGB, pixels)
        if sys.byteorder != "little":
            pixels.byteswap()
        Path("native.pfm").write_bytes(f"PF\n{width} {height}\n-1.0\n".encode() + pixels.tobytes())
        Path("settings.json").write_text(json.dumps(dict(version=lux.Version(), settings=settings), indent=2))
    finally:
        session.Stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=237)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for w, h in ((64, 48), (96, 72), (64, 64), (48, 64)):
        out = args.out / f"{w}x{h}"
        out.mkdir()
        camera, body = prepare(args.source, out)
        with (out / "native.log").open("w") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--native", str(w), str(h),
                            str(args.seed)], cwd=out, stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
        angle = math.radians(float(camera["scene.camera.fieldofview"]))
        # Default LuxCore screen window spans the longer axis. Its raster Y
        # origin differs by one row from br at every tested resolution.
        vertical = math.degrees(2 * math.atan(math.tan(angle / 2) * min(1, h / w)))
        origin, target = (camera["scene.camera.lookat." + key] for key in ("orig", "target"))
        scene = out / "scene.br"
        scene.write_text(f"camera {origin} {target} 0 0 1 {vertical} shift 0 {1/h}\n" + body)
        subprocess.run([str(args.exe.resolve()), str(scene), str(out / "br.pfm"), str(w), str(h),
                        "32", "9", str(args.seed)], timeout=90, check=True)
        centers = []
        for name in ("native.pfm", "br.pfm"):
            shape, pixels = read(out / name)
            if shape != (w, h) or any(abs(max(pixels[i::3]) - 2**i) > .001 for i in range(3)):
                raise ValueError(f"{out / name}: expected linear emission peaks of 1, 2, 4")
            coords = []
            for channel in range(3):
                weights = pixels[channel::3]
                for axis in (lambda j: j % w, lambda j: j // w):
                    coords.append(sum(axis(j) * v for j, v in enumerate(weights)) / sum(weights))
            centers.append(coords)
        result = compare(out / "native.pfm", out / "br.pfm")
        result["center_error_px"] = max(abs(x - y) for x, y in zip(*centers))
        (out / "metrics.json").write_text(json.dumps(result, indent=2))
        print(w, h, result["rmse"], result["limit"], result["center_error_px"])
        if not result["within_limit"] or result["center_error_px"] > .1:
            raise SystemExit(f"Camera mismatch, replay retained in {out}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native"]:
        reference(*map(int, sys.argv[2:]))
    else:
        main()
