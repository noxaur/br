#!/usr/bin/env python3
"""Check Metal --grouped-lights against the default exhaustive analytic-light loop.

  python3 tests/metal_grouped.py [build/br-metal] [--floor N]

tests/metal_dense.py runs this after its traversal checks on a Metal executable, so make check-metal,
./br run --backend metal --check and --fixture dense cover it. It reuses the generated scenes, energy test and
limits of tests/cuda_grouped.py (Python stdlib only, no NumPy, no CUDA): a 200-triangle floor and colored
lights in groups of four, the last possibly partial, plus dark lights and emissive triangles.
Success prints one PASS line per scene; a failure raises with the scene and limit.

Every grouped frame must be byte-identical under BR_ACCEL=linear and bvh and on a repeated run, and must change
with the seed. Global sample indices do not depend on slicing, so BR_SLICES=1 must match the default split up to
summation order (relative L2 at most 1e-5). A point-lit floor must obey inverse-square falloff across
tessellations. With more than four lights the grouped frame must differ from the exhaustive one at the same seed, proving the flag reaches the
shader. Energy per channel must match the exhaustive frame (cuda_grouped.energy). Behind a wall at depth 1, every
pixel the exhaustive frame leaves exactly black must stay exactly black. Where no group has two contributors (one
light, mesh-only emitters, world only) the grouped frame must match the exhaustive one within relative L2 1e-4,
so emissive triangle sampling is untouched. A misplaced flag must exit 2 without writing a frame.
"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import tempfile

from cuda_grouped import W, H, SPP, SEED, SCENES, SAME, WALL, floor, write, pixels, energy, rel_l2

FLOORS = {1: 1, 7: 7, 8: 31, 9: 65}  # grid side -> samples per pixel


def render(exe, scene, out, grouped, depth, seed=SEED, accel=None, slices=None, spp=SPP):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BR_")}
    if accel:
        env["BR_ACCEL"] = accel
    if slices:
        env["BR_SLICES"] = str(slices)
    out.unlink(missing_ok=True)
    cmd = [exe, *(["--grouped-lights"] if grouped else []), scene, out, W, H, spp, depth, seed]
    label = f"{scene.name} grouped={grouped} accel={accel} slices={slices} seed={seed} spp={spp}"
    run = subprocess.run([str(a) for a in cmd], env=env, stderr=subprocess.PIPE, text=True, timeout=900)
    if run.returncode:
        raise RuntimeError(f"{label}: exit {run.returncode}: {run.stderr.strip()[-400:]}")
    data = out.read_bytes()
    head = f"PF\n{W} {H}\n-1.0\n".encode()
    if not data.startswith(head) or len(data) != len(head) + W * H * 12:
        raise ValueError(f"{label}: invalid PFM")
    if any(not math.isfinite(v) or v < 0 for v in pixels(data)):
        raise AssertionError(f"{label}: invalid linear radiance")
    return data


def split_close(name, a, b):
    """Default split vs BR_SLICES=1: only the order of addition differs."""
    x, y = pixels(a), pixels(b)
    diff = sum((p - q) ** 2 for p, q in zip(x, y))
    if diff > 1e-10 * max(sum(q * q for q in y), 1e-30):
        raise AssertionError(f"{name}: grouped BR_SLICES=1 differs from the split frame by relative L2 above 1e-5")


def check_floor(values, label):
    """Bound every sample by the closest and farthest points of its pixel footprint.

    The camera is four units above a horizontal Lambertian floor. A point
    light at (0, 0, 2) gives rho * intensity * 2 / (pi * distance**3).
    These bounds need no assumption about jitter, sample order or traversal.
    """
    pitch = 8 * math.tan(math.radians(25)) / H
    for i, value in enumerate(values):
        pixel, channel = divmod(i, 3)
        row, col = divmod(pixel, W)
        x = abs(col + 0.5 - W / 2)
        y = abs(row + 0.5 - H / 2)

        def radiance(offset):
            d2 = 4 + pitch**2 * ((x + offset)**2 + (y + offset)**2)
            return 0.6 * (6, 3, 1)[channel] * 2 / (math.pi * d2**1.5)

        lo, hi = radiance(0.5), radiance(-0.5)
        if not lo * (1 - 1e-5) <= value <= hi * (1 + 1e-5):
            raise AssertionError(f"{label}: pixel ({col},{row}) {'RGB'[channel]} measured {value:.7g}, "
                                 f"expected [{lo:.7g}, {hi:.7g}] from point-light falloff")


def test_floor(exe, tmp, out, only):
    # Retessellating a uniformly shaded plane cannot change its radiance.
    for n, spp in FLOORS.items():
        if only and n != only:
            continue
        scene = tmp / f"floor-{n}.br"
        scene.write_text("\n".join(["camera 0 0 4 0 0 0 0 1 0 50", "world 0 0 0",
                                    "mat white 0.6 0.6 0.6", *floor(n=n), "point 0 0 2 6 3 1"]) + "\n")
        label = f"--floor {n} spp={spp} seed={SEED}"
        frame = render(exe, scene, out, True, 1, spp=spp)
        check_floor(pixels(frame), label)
        single = render(exe, scene, out, True, 1, slices=1, spp=spp)
        check_floor(pixels(single), label + " BR_SLICES=1")
        split_close(label, frame, single)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", nargs="?", default="build/br-metal")
    parser.add_argument("--floor", type=int, choices=FLOORS, help="replay a single point-lit floor")
    args = parser.parse_args(argv)
    exe = args.exe
    with tempfile.TemporaryDirectory() as tmp:
        tmp, out = Path(tmp), Path(tmp) / "out.pfm"
        test_floor(exe, tmp, out, args.floor)
        if args.floor:
            return
        for name, (records, depth) in SCENES.items():
            scene = tmp / f"{name}.br"
            write(scene, records)
            ref = render(exe, scene, out, False, depth)
            frame = render(exe, scene, out, True, depth)
            for accel in ("linear", "bvh"):
                if render(exe, scene, out, True, depth, accel=accel) != frame:
                    raise AssertionError(f"{name}: grouped {accel} differs from the default traversal")
            split_close(name, frame, render(exe, scene, out, True, depth, slices=1))
            if render(exe, scene, out, True, depth) != frame:
                raise AssertionError(f"{name}: grouped frame is not deterministic")
            if render(exe, scene, out, True, depth, seed=SEED + 1) == frame:
                raise AssertionError(f"{name}: grouped frame ignores the seed")
            lights = sum(r.split()[0] in ("point", "spot", "area", "ellipse") for r in records)
            if lights > 4 and frame == ref:
                raise AssertionError(f"{name}: {lights} lights but grouped equals exhaustive; flag ignored?")
            energy(name, frame, ref)
            print(f"PASS metal grouped {name} ({lights} lights, depth {depth})", flush=True)

        scene = tmp / "wall.br"
        write(scene, WALL)
        ref, frame = render(exe, scene, out, False, 1), render(exe, scene, out, True, 1)
        if render(exe, scene, out, True, 1, accel="linear") != frame:
            raise AssertionError("wall: grouped linear differs from the default traversal")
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
        print(f"PASS metal grouped wall occlusion ({len(dark)} umbra pixels)", flush=True)

        for name, (records, world) in SAME.items():
            scene = tmp / f"{name}.br"
            write(scene, records, world)
            ref, frame = render(exe, scene, out, False, 3), render(exe, scene, out, True, 3)
            err = rel_l2(frame, ref)
            if err > 1e-4:
                reseed = rel_l2(render(exe, scene, out, False, 3, seed=SEED + 1), ref)
                raise AssertionError(f"{name}: grouped differs from exhaustive by relative L2 {err:.3g}, "
                                     f"limit 1e-4 (a reseed gives {reseed:.3g})")
            print(f"PASS metal grouped {name} ({'identical' if frame == ref else f'relative L2 {err:.2g}'})",
                  flush=True)

        out.unlink(missing_ok=True)
        run = subprocess.run([exe, scene, out, str(W), str(H), "1", "1", "37", "--grouped-lights"],
                             stderr=subprocess.DEVNULL)
        if run.returncode != 2 or out.exists():
            raise AssertionError(f"misplaced --grouped-lights: exit {run.returncode}, frame written {out.exists()}")


if __name__ == "__main__":
    main()
