#!/usr/bin/env python3
"""Compare full CUDA PFMs against linear traversal and optionally a pre-BVH executable, then run
tests/cuda_grouped.py on the same executable."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import cuda_grouped
from metal_dense import FULL, CORE, CAM, write_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", nargs="?", default="build/br-cuda")
    parser.add_argument("--baseline")
    parser.add_argument("--scene", type=Path, action="append", default=[])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        frame = Path(tmp) / "out.pfm"

        def render(exe, scene, mode, expected, spp, depth):
            env = dict(os.environ, BR_CUDA_STATS="1")
            env.pop("BR_CUDA_ACCEL", None)
            if mode:
                env["BR_CUDA_ACCEL"] = mode
            frame.unlink(missing_ok=True)
            run = subprocess.run([exe, scene, frame, "48", "36", str(spp), str(depth), "37"],
                                 env=env, stderr=subprocess.PIPE, text=True)
            if run.returncode or (expected and f"accel={expected}" not in run.stderr.splitlines()):
                raise RuntimeError(f"{scene} {mode} expected {expected}: {run.stderr}")
            data = frame.read_bytes()
            if not data.startswith(b"PF\n48 36\n-1.0\n") or len(data.split(b"\n", 3)[-1]) != 48*36*12:
                raise ValueError("invalid PFM")
            return data

        def compare(scene, count, spp=3, depth=3):
            ref = render(args.exe, scene, "linear", "linear", spp, depth)
            if args.baseline and render(args.baseline, scene, None, None, spp, depth) != ref:
                raise AssertionError(f"{scene} linear output changed from baseline")
            auto = "bvh" if count >= 96 else "linear"
            for mode in (None, "bvh"):
                if render(args.exe, scene, mode, mode or auto, spp, depth) != ref:
                    raise AssertionError(f"{scene} {mode or 'auto'} differs from linear")
            print(f"PASS {scene.name} ({count} triangles, {spp} spp, depth {depth})")

        for n in (1, 4, 5, 95, 96, 97):
            scene = Path(tmp) / f"boundary-{n}.br"
            write_scene(scene, CORE[100:100+n])
            compare(scene, n)
        for name, tris, fov in (("ties", FULL, 40), ("needle", FULL, .002),
                                ("coincident", CORE[100:102] * 64, 40)):
            scene = Path(tmp) / f"{name}.br"
            write_scene(scene, tris, cam=(*CAM[:3], fov))
            compare(scene, len(tris), 1, 1)
            compare(scene, len(tris), 7, 4)
        # Interpolate corner normals using the winning hit, including exact ties.
        scene = Path(tmp) / "smooth.br"
        write_scene(scene, FULL)
        lines = scene.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith("tri ") and i % 3:
                lines[i] += " n 0 0 1 0.6 0 0.8 0 0.6 0.8"
        scene.write_text("\n".join(lines) + "\n")
        compare(scene, len(FULL), 7, 4)

        for scene in [Path("scenes/room.br"), *args.scene]:
            count = sum(line.split()[:1] == ["tri"] for line in scene.read_text().splitlines())
            compare(scene, count)
    cuda_grouped.main([args.exe])


if __name__ == "__main__":
    main()
