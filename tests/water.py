"""Synthetic water material parity through Blender's public export and br's public CLI.

Run with: python3 tests/water.py build/br [build/br-metal ...] [--keep DIR] [--case NAME ...]
Requires Blender on PATH. Creates all scenes and references in a temporary directory, or in DIR with --keep
(an existing DIR with references is reused, so a failure replays exactly: same scenes, references and seed).

Backdrop cases view the water against an emissive backdrop. many_interiors adds 15 off-camera copies of
the glass slab and a foreground volume that must still attenuate the image. Lit cases put a Sun-lit
diffuse floor under the water, so the floor's direct light depends on how the water treats shadow rays.
Ripple cases isolate refraction through two world-space noise Bumps with submerged emission stripes.
volume_overflow checks the exported records and warnings for 33 interiors and 17 global volumes without rendering.
Each lit case changes one property of the Is Shadow Ray glass/transparent mix used by real water materials.
Lit cases use a delta Sun, smooth glass and Cycles caustics off, so no caustic path exists; lit_caustics
(rough glass, 2 degree Sun, caustics on) uses the same 12-bounce budget as its Cycles reference.
"""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "tests" / "water" / "generate.py"
EXPORTER = ROOT / "tools" / "export_blender.py"
SIZE = 64
SPP = 256
DEPTH = 6
SEED = 17
BACKDROP = ("mixed", "glass", "volume", "many_interiors")
# Caustic paths can cross both interfaces repeatedly. Keep the short
# diagnostic render and compare at the full reference depth.
CAUSTIC_DEPTH = 12
CAUSTIC_SPP = 2048
# br must match Cycles on these: the Is Shadow Ray mix, its tint and a box volume are what real water uses.
# Plain glass is the dark control: Cycles blocks its shadow rays, and with a delta Sun, smooth glass and
# Cycles caustics off no caustic path exists.
STRICT = ("lit_glass", "lit_shadow", "lit_tint", "lit_volume", "lit_bump0", "lit_caustics")
# br must match Cycles on these or the exporter must warn about the water material; silent divergence fails.
MATCH_OR_WARN = ("lit_scatter", "lit_coeffs", "lit_bump", "lit_reversed", "lit_wavy")
EXPORT_ONLY = ("volume_overflow",)
RIPPLES = ("ripples_flat", "ripples_fine", "ripples_coarse", "ripples_both")
CASES = BACKDROP + RIPPLES + STRICT + MATCH_OR_WARN + EXPORT_ONLY
TINT = (0.858, 0.939, 0.967)
ABSORB = (0.342, 0.082, 0.102)
SCATTER = (0.024, 0.061, 0.07)
PHASE = (0.45, 0.68)
RMSE_LIMIT = 0.08
# Supported graphs must export as records, whatever else the exporter prints, so a warning cannot hide a
# regression: shadow mix -> "glass IOR shadow r g b", supported volume -> "medium ... interior" with the
# Cycles coefficients, supported glass Bumps -> world_bump layers in inner-to-outer order.
SHADOW_TINT = {c: (1, 1, 1) for c in ("mixed", "lit_shadow", "lit_volume", "lit_scatter", "lit_coeffs",
                                     "lit_bump0", "lit_bump", "lit_wavy", "lit_caustics")}
SHADOW_TINT["lit_tint"] = TINT
SHADOW_TINT.update(dict.fromkeys(RIPPLES, TINT))
INTERIOR = {"lit_volume": ((0, 0, 0), ABSORB, None), "lit_wavy": ((0, 0, 0), ABSORB, None),
            "lit_scatter": (SCATTER, ABSORB, PHASE), "lit_coeffs": (SCATTER, ABSORB, PHASE)}


def run(cmd):
    p = subprocess.run(list(map(str, cmd)), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if p.returncode:
        raise AssertionError(f"command failed ({p.returncode}): {' '.join(map(str, cmd))}\n{p.stdout}\n{p.stderr}")
    return p.stdout + p.stderr


def read_pfm(path):
    with open(path, "rb") as f:
        header = [f.readline().split() for _ in range(3)]
        if header[:2] != [[b"PF"], [b"64", b"64"]] or header[2][0] not in (b"-1", b"-1.0"):
            raise AssertionError(f"bad PFM header in {path}: {header}")
        data = f.read()
    if len(data) != SIZE * SIZE * 3 * 4:
        raise AssertionError(f"bad PFM length in {path}: {len(data)}")
    return struct.unpack("<" + "f" * (SIZE * SIZE * 3), data)


def rmse(a, b):
    return (sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)) ** 0.5


def region_mean(pixels, mask, label):
    """Mean RGB over pixels whose first camera hit is label ("w" water, "f" floor). mask rows are top first."""
    sums, n = [0.0, 0.0, 0.0], 0
    for y, row in enumerate(mask):
        for x, m in enumerate(row):
            if m == label:
                i = 3 * ((SIZE - 1 - y) * SIZE + x)
                for c in range(3):
                    sums[c] += pixels[i + c]
                n += 1
    if not n:
        raise AssertionError(f"mask has no {label!r} pixels")
    return [s / n for s in sums]


def close(got, ref, rel=0.1, floor=0.02):
    return all(abs(g - r) <= floor + rel * abs(r) for g, r in zip(got, ref))


def fmt(v):
    return "(" + ", ".join(f"{x:.4g}" for x in v) + ")"


def check_export(case, text, log, failures):
    """Records the exporter must write for supported water graphs (tools/export_blender.py format)."""
    if case in ("many_interiors", "volume_overflow"):
        media = [line for line in text.splitlines() if line.startswith("medium ")]
        interiors = sum(line.endswith(" interior") for line in media)
        expected = (16, 1) if case == "many_interiors" else (32, 16)
        if (interiors, len(media) - interiors) != expected:
            failures.append(f"{case}: expected {expected[0]} glass interiors and {expected[1]} global, got "
                            f"{interiors} interiors and {len(media) - interiors} global")
        if case == "volume_overflow":
            for limit, material in (("32 interior", "Water mixed"), ("16 global", "Water volume")):
                reason = f"br accepts at most {limit} media"
                warnings = [line for line in log.splitlines() if "warning: object " in line and reason in line]
                if len(warnings) != 1 or material not in warnings[0] or "not exported" not in warnings[0]:
                    failures.append(f"{case}: expected one omission warning for {material} ({reason}), got {warnings}")
        return
    if case not in SHADOW_TINT and case not in INTERIOR and case not in ("lit_reversed", "lit_bump", "lit_bump0"):
        return
    mats = [l.split() for l in text.splitlines() if l.startswith("mat ") and "_Water_" in l.split()[1]]
    if len(mats) != 1:
        failures.append(f"{case}: expected one water material record, got {len(mats)}")
        return
    m = mats[0]
    # Generated Bump coordinates make lit_bump a surface program, whose shadow rays take the Transparent
    # half of the Light Path mix there; its program, not a glass record, carries the shadow tint.
    program = case == "lit_bump" and m[2:5] == ["0", "0", "0"] and any(
        l.startswith("bind " + m[1] + " surface") for l in text.splitlines())
    if case in SHADOW_TINT and not program:
        if "glass" not in m or "shadow" not in m:
            failures.append(f"{case}: shadow-mix water did not export as 'glass ... shadow': {' '.join(m)}")
        else:
            i = m.index("shadow")
            got = [float(v) for v in m[i + 1:i + 4]]
            if any(abs(a - b) > 1e-4 for a, b in zip(got, SHADOW_TINT[case])):
                failures.append(f"{case}: shadow tint {fmt(got)}, expected {fmt(SHADOW_TINT[case])}")
    if case == "lit_reversed":
        if "shadow" in m:
            failures.append(f"{case}: glass selected for shadow rays exported as shadow glass: {' '.join(m)}")
        if "unsupported glass graph" not in log:
            failures.append(f"{case}: no 'unsupported glass graph' warning for glass on shadow rays")
    # Generated coordinates use a surface program instead of world_bump layers. Zero strength is an exact no-op.
    if case in RIPPLES or case == "lit_bump0" or case == "lit_bump" and not program:
        layers = [float(m[i + 1]) for i, word in enumerate(m) if word == "world_bump"]
        expected = {"ripples_fine": [.195], "ripples_coarse": [.201], "ripples_both": [.195, .201]}.get(case, [])
        if len(layers) != len(expected) or not close(layers, expected, 0, 1e-6):
            failures.append(f"{case}: exported Bump strengths {layers}, expected {expected}")
        if case != "lit_bump" and "glass Normal link" in log:
            failures.append(f"{case}: exporter warned about a supported or inert Bump")
    if case == "lit_bump" and not program and "glass Normal link (Bump) is ignored" not in log:
        failures.append(f"{case}: no explicit warning that the glass Bump normal is ignored")
    if case == "lit_bump" and program and "glass Normal link" in log:
        failures.append(f"{case}: warned that a rendered glass Bump is ignored")
    if case in INTERIOR:
        sigma_s, sigma_a, phase = INTERIOR[case]
        media = [l.split() for l in text.splitlines() if l.startswith("medium ")]
        if "medium" not in m or len(media) != 1 or media[0][-1] != "interior":
            failures.append(f"{case}: glass Volume did not export one interior medium "
                            f"(water record {' '.join(m)!r}, {len(media)} medium records)")
        else:
            v = [float(x) for x in media[0][7:15]]
            want = list(sigma_s) + list(sigma_a)
            if any(abs(a - b) > 1e-4 + 1e-4 * abs(b) for a, b in zip(v[:6], want)) or (
                    phase and any(abs(a - b) > 1e-4 for a, b in zip(v[6:8], phase))):
                failures.append(f"{case}: medium coefficients {fmt(v)}, expected scatter {fmt(sigma_s)} "
                                f"absorb {fmt(sigma_a)} phase {phase}")


def ensure_references(blender, root, cases):
    missing = [c for c in cases if not (root / f"{c}.blend").exists() or
               (c not in EXPORT_ONLY and not all((root / f"{c}{s}").exists() for s in (".pfm", ".mask.json")))]
    if missing:
        run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", GENERATOR, "--", root, *missing])
    # Always export again, so a replay exercises the current exporter on the saved scenes.
    for case in cases:
        log = run([blender, "-b", root / f"{case}.blend", "--python-exit-code", "1", "-P", EXPORTER, "--",
                   root / f"{case}.br"])
        (root / f"{case}.export.log").write_text(log)


def check_renderer(renderer, root, cases, failures):
    tag = Path(renderer).name
    stats, water, images = {}, {}, {}
    for case in cases:
        scene = root / f"{case}.br"
        log = (root / f"{case}.export.log").read_text()
        frame = root / f"{case}-{tag}.pfm"
        run([renderer, scene, frame, SIZE, SIZE, SPP, DEPTH, SEED])
        ref, got = read_pfm(root / f"{case}.pfm"), read_pfm(frame)
        if case == "lit_caustics":
            print(f"{tag} {case} depth {DEPTH} diagnostic RMSE {rmse(got, ref):.5g}")
            mask = json.loads((root / f"{case}.mask.json").read_text())
            if not close(region_mean(got, mask, "f"), region_mean(ref, mask, "f"), .05, .01):
                failures.append(f"{tag} {case}: short-path floor control failed")
            frame = root / f"{case}-{tag}-full.pfm"
            run([renderer, scene, frame, SIZE, SIZE, CAUSTIC_SPP, CAUSTIC_DEPTH, SEED])
            got = read_pfm(frame)
        images[case] = got
        stats[case] = rmse(got, ref)
        if case in RIPPLES:
            # Even omitting just the fine layer changes Cycles by RMSE .023.
            if not stats[case] <= .010:
                failures.append(f"{tag} {case}: RMSE {stats[case]:.6g} vs Cycles exceeds .010")
            continue
        if case in BACKDROP:
            # Control scenes guard against treating all glass or all volume as the source of a failure.
            limit = 0.01 if case == "many_interiors" else RMSE_LIMIT
            if not stats[case] <= limit:
                failures.append(f"{tag} {case}: RMSE {stats[case]:.6g} vs Cycles exceeds {limit}")
            continue
        mask = json.loads((root / f"{case}.mask.json").read_text())
        floor_ref, floor_got = region_mean(ref, mask, "f"), region_mean(got, mask, "f")
        water_ref, water_got = region_mean(ref, mask, "w"), region_mean(got, mask, "w")
        water[case] = (water_got, water_ref)
        # The bare lit floor is the Sun control: a failure here is not about water.
        if not close(floor_got, floor_ref, 0.05, 0.01):
            failures.append(f"{tag} {case}: lit floor outside the water {fmt(floor_got)} vs Cycles {fmt(floor_ref)}")
        ok = close(water_got, water_ref) and stats[case] <= RMSE_LIMIT
        detail = (f"{tag} {case}: through-water mean {fmt(water_got)} vs Cycles {fmt(water_ref)}, "
                  f"RMSE {stats[case]:.4g}")
        if case in STRICT and not ok:
            failures.append(detail)
        elif case in MATCH_OR_WARN and not ok and "warning: material Water " + case not in log:
            failures.append(detail + " with no exporter warning about the water material")
    if stats:
        print(f"{tag} water RMSE (Cycles vs br): " + ", ".join(f"{k}={v:.4g}" for k, v in stats.items()))
    for case, (got, ref) in water.items():
        print(f"  {case:13s} through water br {fmt(got)} Cycles {fmt(ref)}")
    if "ripples_both" in images:
        both = read_pfm(root / "ripples_both.pfm")
        for case in RIPPLES[:-1]:
            if case in images:
                effect = rmse(both, read_pfm(root / f"{case}.pfm"))
                rendered = rmse(images["ripples_both"], images[case])
                print(f"  both vs {case}: br RMSE {rendered:.5g}, Cycles {effect:.5g}")
                if not effect > .018 or not abs(rendered - effect) < .005:
                    failures.append(f"{tag}: both vs {case} RMSE {rendered:.5g}, expected Cycles {effect:.5g}")
    # Reference-free properties of br's own images, with Cycles' ratio as the expectation.
    if {"lit_shadow", "lit_glass"} <= water.keys():
        g, s = water["lit_glass"][0], water["lit_shadow"][0]
        if not sum(s) > 2 * sum(g):
            failures.append(f"{tag}: transparent shadow rays did not light the floor under water "
                            f"(shadow mix {fmt(s)} vs plain glass {fmt(g)})")
    if {"lit_shadow", "lit_tint"} <= water.keys():
        ratio = [t / max(s, 1e-9) for t, s in zip(water["lit_tint"][0], water["lit_shadow"][0])]
        expect = [t / max(s, 1e-9) for t, s in zip(water["lit_tint"][1], water["lit_shadow"][1])]
        if not close(ratio, expect, 0.05, 0.03):
            failures.append(f"{tag}: Transparent tint changed the floor under water by {fmt(ratio)}, Cycles by "
                            f"{fmt(expect)} (Transparent Color {fmt(TINT)})")
    if {"lit_scatter", "lit_coeffs"} <= images.keys():
        # Cycles renders both identically; one node graph must not be exported differently from the other.
        diff = rmse(images["lit_scatter"], images["lit_coeffs"])
        warned = "warning: material Water lit_coeffs" in (root / "lit_coeffs.export.log").read_text()
        if diff > 0.02 and not warned:
            failures.append(f"{tag}: Volume Coefficients and equivalent Absorption + Scatter differ by RMSE "
                            f"{diff:.4g} with no exporter warning")
    return images


def main(argv):
    renderers, keep, cases = [], None, []
    it = iter(argv)
    for a in it:
        if a == "--keep":
            keep = Path(next(it))
        elif a == "--case":
            cases.append(next(it))
        else:
            renderers.append(a)
    if not renderers or any(c not in CASES for c in cases):
        raise SystemExit(__doc__)
    cases = cases or list(CASES)
    blender = shutil.which("blender")
    if not blender:
        raise AssertionError("Blender is required to generate synthetic Cycles references")
    with tempfile.TemporaryDirectory(prefix="br-water-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        ensure_references(blender, root, cases)
        failures, results = [], {}
        for case in cases:
            text = (root / f"{case}.br").read_text()
            if case == "mixed" and "medium " not in text:
                failures.append("glass with a supported Volume did not export its medium coefficients")
            if case == "volume" and "medium " not in text:
                failures.append("volume-only control did not export a medium")
            check_export(case, text, (root / f"{case}.export.log").read_text(), failures)
            if case in EXPORT_ONLY and not failures:
                print(f"{case}: export records and warnings passed")
        cases = [case for case in cases if case not in EXPORT_ONLY]
        for renderer in renderers:
            results[renderer] = check_renderer(renderer, root, cases, failures)
        # Backends render the same exported scene with the same seed; they must agree within noise.
        first, *rest = renderers
        for other in rest:
            for case in cases:
                d = rmse(results[first][case], results[other][case])
                if d > 0.05:
                    failures.append(f"{case}: {Path(first).name} and {Path(other).name} differ by RMSE {d:.4g}")
        if failures:
            replay = f"python3 tests/water.py {' '.join(renderers)} --keep {root}"
            raise AssertionError("water parity failed:\n  " + "\n  ".join(failures) +
                                 (f"\nreplay: {replay}" if keep else
                                  "\nrerun with --keep DIR to save scenes and references for replay"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
