#!/usr/bin/env python3
"""Check CUDA --grouped-lights against the default exhaustive analytic-light loop.

  python3 tests/cuda_grouped.py [build/br-cuda]

tests/cuda_dense.py runs this after its traversal checks, so make check-cuda, ./br run --backend cuda --check
and --fixture dense cover it. Scenes are generated in a temporary directory with a 200-triangle floor so the
default path is the BVH. Success prints one PASS line per scene; a failure raises with the scene and limit.

Every grouped frame must be byte-identical under BR_CUDA_ACCEL=linear and bvh and on a repeated run, and must
change with the seed. With more than four lights it must differ from the exhaustive frame at the same seed,
proving the flag reaches the kernel. Energy: over 8x8 blocks, the per-channel mean of grouped minus
exhaustive must be within 5 standard errors of zero (estimated from the block spread, so the limit scales with
noise) and within 2% of the exhaustive mean. Light colors differ per group, so a dropped, double-counted or
misweighted group, partial last group or group of lights that contribute nothing shows as a channel bias.
Occlusion: behind a wall at depth 1 every pixel the exhaustive frame leaves exactly black must stay exactly
black. The group pick is hashed and moves no Sobol dimension, so where no group has two contributors (one
light, mesh-only emitters, world only) the grouped frame must match the exhaustive one: bytes, or a relative L2
of at most 1e-4 for rounding in the separately compiled kernel, far below the ~1e-2 of a reseed at 256 spp.
A misplaced flag must exit 2 without writing a frame.
"""
import array
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

W, H, SPP, SEED = 64, 48, 256, 37
CAM = "camera 0 0 4 0 0 0 0 1 0 50"
# Colored analytic lights. Each group of four mixes hues so a lost or misweighted group biases a channel.
A = ["point -1.5 -1 1.5 6 1 1",
     "spot 1.5 1 2 1 0 0 0 1 0 0 0 -1 70 0.3 1 6 1",
     "area 0 1.5 1.2 0.6 0 0 0 0.4 0 20 20 60",
     "ellipse -1 1.5 1.5 0.5 0 0 0 0.3 0 40 30 5"]
C = "point 1 -1.5 1 2 2 6"
# Lights that contribute nothing to the visible floor: below it, black, or a spot aimed up.
Z = ["point 0 0 -1 50 50 50", "point 0.5 0.5 2 0 0 0", "area 1 1 1 0.4 0 0 0 0.4 0 0 0 0",
     "spot -1 0 2 1 0 0 0 -1 0 0 0 1 40 0 30 30 30"]
EMIT = ["mat lamp 0 0 0 emission 8 6 3", "tri lamp -0.3 -0.3 1 0.3 -0.3 1 0.3 0.3 1",
        "tri lamp -0.3 -0.3 1 0.3 0.3 1 -0.3 0.3 1"]
SCENES = {  # name: (extra records, depth); groups are runs of four in this order
    "four": (A, 3),
    "partial": (A + [C], 3),                 # 4 + 1
    "empty": (A + Z + [C], 3),               # 4 + 4 that add nothing + 1
    "seven": (A[:3] + [C, A[3]] + Z[:2], 2),  # 4 + 3
    "mixed": (A + [C] + EMIT, 3),            # analytic groups beside emissive triangles
}
# No group with two contributors, so grouped must match exhaustive. "dark" has only the world.
SAME = {"one": (A[:1], "0 0 0"), "mesh": (EMIT, "0 0 0"), "dark": ([], "0.3 0.4 0.5")}
# Wall in the x=0 plane, taller than every light, all on the x<0 side: the x>0 floor is in umbra.
WALL = ["tri white 0 -9 0 0 9 0 0 9 3", "tri white 0 -9 0 0 9 3 0 -9 3",
        "point -1.5 -1 1.5 6 1 1", "spot -1.5 1 2 1 0 0 0 1 0 0 0 -1 70 0.3 1 6 1",
        "area -1 -1.5 1.2 0.6 0 0 0 0.4 0 20 20 60", "ellipse -1 1.5 1.5 0.5 0 0 0 0.3 0 40 30 5",
        "point -1 -1.5 1 2 2 6"]


def floor(lo=-3, hi=3, n=10):
    s, out = (hi - lo) / n, []
    for j in range(n):
        for i in range(n):
            x, y = lo + i * s, lo + j * s
            out += [f"tri white {x} {y} 0 {x+s} {y} 0 {x+s} {y+s} 0", f"tri white {x} {y} 0 {x+s} {y+s} 0 {x} {y+s} 0"]
    return out


def write(path, records, world="0 0 0"):
    path.write_text("\n".join([CAM, f"world {world}", "mat white 0.6 0.6 0.6", *floor(), *records]) + "\n")


def render(exe, scene, out, grouped, depth, seed=SEED, accel=None, spp=SPP):
    env = dict(os.environ, BR_CUDA_STATS="1")
    env.pop("BR_CUDA_ACCEL", None)
    if accel:
        env["BR_CUDA_ACCEL"] = accel
    out.unlink(missing_ok=True)
    cmd = [exe, *(["--grouped-lights"] if grouped else []), scene, out, W, H, spp, depth, seed]
    run = subprocess.run([str(a) for a in cmd], env=env, stderr=subprocess.PIPE, text=True)
    if run.returncode or f"accel={accel or 'bvh'}" not in run.stderr.splitlines():
        raise RuntimeError(f"{scene.name} grouped={grouped} accel={accel}: exit {run.returncode}: {run.stderr}")
    data = out.read_bytes()
    head = f"PF\n{W} {H}\n-1.0\n".encode()
    if not data.startswith(head) or len(data) != len(head) + W * H * 12:
        raise ValueError(f"{scene.name}: invalid PFM")
    return data


def pixels(data):
    px = array.array("f")
    px.frombytes(data[-W * H * 12:])
    if sys.byteorder != "little":
        px.byteswap()
    return px


def blocks(px):
    """Per-channel means of 8x8 blocks: list of (r, g, b)."""
    out = []
    for by in range(0, H, 8):
        for bx in range(0, W, 8):
            s = [0.0] * 3
            for y in range(by, by + 8):
                for x in range(bx, bx + 8):
                    for c in range(3):
                        s[c] += px[3 * (y * W + x) + c]
            out.append([v / 64 for v in s])
    return out


def energy(name, grouped, exhaustive):
    g, e = blocks(pixels(grouped)), blocks(pixels(exhaustive))
    n = len(g)
    for c in range(3):
        d = [a[c] - b[c] for a, b in zip(g, e)]
        mean = sum(d) / n
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
        ref = sum(b[c] for b in e) / n
        if abs(mean) > 5 * se + 1e-7 or abs(mean) > 0.02 * ref + 1e-7:
            raise AssertionError(f"{name} channel {'RGB'[c]}: grouped-exhaustive {mean:.4g}, "
                                 f"limit 5 SE {5 * se:.4g} and 2% of {ref:.4g}")


def rel_l2(a, b):
    a, b = pixels(a), pixels(b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / max(sum(y * y for y in b), 1e-30))


def main(argv=None):
    exe = (argv if argv is not None else sys.argv[1:] or ["build/br-cuda"])[0]
    with tempfile.TemporaryDirectory() as tmp:
        tmp, out = Path(tmp), Path(tmp) / "out.pfm"
        for name, (records, depth) in SCENES.items():
            scene = tmp / f"{name}.br"
            write(scene, records)
            ref = render(exe, scene, out, False, depth)
            frame = render(exe, scene, out, True, depth)
            for accel in ("linear", "bvh"):
                if render(exe, scene, out, True, depth, accel=accel) != frame:
                    raise AssertionError(f"{name}: grouped {accel} differs from the default traversal")
            if render(exe, scene, out, True, depth) != frame:
                raise AssertionError(f"{name}: grouped frame is not deterministic")
            if render(exe, scene, out, True, depth, seed=SEED + 1) == frame:
                raise AssertionError(f"{name}: grouped frame ignores the seed")
            lights = sum(r.split()[0] in ("point", "spot", "area", "ellipse") for r in records)
            if lights > 4 and frame == ref:
                raise AssertionError(f"{name}: {lights} lights but grouped equals exhaustive; flag ignored?")
            energy(name, frame, ref)
            print(f"PASS grouped {name} ({lights} lights, depth {depth})")

        scene = tmp / "wall.br"
        write(scene, WALL)
        ref, frame = render(exe, scene, out, False, 1), render(exe, scene, out, True, 1)
        e, g = pixels(ref), pixels(frame)
        dark = [i for i in range(W * H) if not any(e[3 * i:3 * i + 3])]
        if len(dark) < W * H // 3:
            raise AssertionError(f"wall: only {len(dark)} exactly black exhaustive pixels; umbra geometry broken")
        leaks = [i for i in dark if any(g[3 * i:3 * i + 3])]
        if leaks:
            raise AssertionError(f"wall: {len(leaks)} umbra pixels lit by grouped lights, first {leaks[0]}")
        if frame == ref:
            raise AssertionError("wall: 5 lights but grouped equals exhaustive")
        energy("wall", frame, ref)
        print(f"PASS grouped wall occlusion ({len(dark)} umbra pixels)")

        for name, (records, world) in SAME.items():
            scene = tmp / f"{name}.br"
            write(scene, records, world)
            ref, frame = render(exe, scene, out, False, 3), render(exe, scene, out, True, 3)
            err = rel_l2(frame, ref)
            if err > 1e-4:
                reseed = rel_l2(render(exe, scene, out, False, 3, seed=SEED + 1), ref)
                raise AssertionError(f"{name}: grouped differs from exhaustive by relative L2 {err:.3g}, "
                                     f"limit 1e-4 (a reseed gives {reseed:.3g})")
            print(f"PASS grouped {name} ({'identical' if frame == ref else f'relative L2 {err:.2g}'})")

        out.unlink(missing_ok=True)
        run = subprocess.run([exe, scene, out, str(W), str(H), "1", "1", "37", "--grouped-lights"],
                             stderr=subprocess.DEVNULL)
        if run.returncode != 2 or out.exists():
            raise AssertionError(f"misplaced --grouped-lights: exit {run.returncode}, frame written {out.exists()}")


if __name__ == "__main__":
    main()
