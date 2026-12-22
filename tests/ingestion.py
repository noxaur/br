# SPDX-License-Identifier: MIT
"""Black-box acceptance for the lossless ingestion CLI (docs/ingestion.md). Run python3 tests/ingestion.py.

  capture INPUT.blend PACKAGE --root ROOT [--allow-incomplete] [--blender PATH]
  verify PACKAGE
  export PACKAGE OUTPUT.br --report REPORT.json [--strict] [--allow-drift] [--blender PATH]

Only public outputs are checked: exit status, diagnostics, the files a command leaves behind, the documented
manifest and report fields, exported .br bytes and rendered linear images. Every fixture is synthetic and built
by tests/ingestion_fixtures.py from --seed. The expected dependencies and data-block names come from that
design, never from the implementation.

  controls    the traps are live: auto-run prefs make plain Blender write the sentinel; the direct exporter
              warns on the Hair branch and matches live Cycles on plain.blend
  freestyle   capture and replay stroke settings, report omitted strokes, reject strict export
  portable    relocate an animated, color-managed scene with external IDs and generated fog
  isolation   load in-root libraries and deny reads of an outside library under OS isolation
  tolerance   diagnose a one-ULP texture coordinate change without calling it exact
  edges       edge renumbering, edge attributes and connectivity
  dependencies    active and inactive images, strips and particle cache paths
  refusals    missing, absolute, symlink, ../ and library escapes exit 4, name the file and leave no
              package; --allow-incomplete keeps outside files out; inputs outside ROOT, non-.blend inputs, an
              existing PACKAGE and an unavailable Blender are refused
  roundtrip   capture twice (identical packages), byte hashes of every original dependency, no host paths,
              authored names in the snapshot, script blocking diagnosed, originals and packages moved, verify
              without Blender, export byte-identical to the direct exporter with its report unchanged plus the
              ingestion block, --strict, then decoys from another seed at the original paths change nothing
  paths       non-ASCII paths with spaces, two files named checker.png and two spellings of one file
  render      br images of the ingested and direct exports are identical; plain.blend matches live Cycles
  snapshot    export --snapshot-only with no Blender matches the full export's depth pass; frame 1 must not
  serialized  complete byte coverage, generic fields, links, raw spans, compressed files and exact restore
  drift       a consistently re-hashed package whose source no longer matches the snapshot never exports
              silently; --allow-drift exports the changed source
  forgery     a dependency renamed inside a consistently re-hashed package never exports; swapped texture
              bytes must cause replay drift even after the manifest hashes are updated
  cli         usage errors and incomplete packages
  fuzz        seeded corruption of a package: verify and export both reject with exit 3 or 4 and leave
              nothing behind

Failures land in --artifacts/NAME-seedN-WORD-PAIR/failure.json with the seed, the mutation, the commands and their output,
plus the damaged package for fuzz cases. --replay failure.json reruns that package through verify and export.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import time
import traceback

from cycles_parity import read_pfm

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INGEST = REPO / "tools/ingest.py"
INGEST = DEFAULT_INGEST
FIXTURES = REPO / "tests/ingestion_fixtures.py"
CYCLES = REPO / "tests/ingestion_cycles.py"
EXPORTER = REPO / "tools/export_blender.py"
# Exit status from docs/ingestion.md.
OK, INTERNAL, USAGE, INVALID, INCOMPLETE, DRIFT, STRICT, NO_BLENDER = 0, 1, 2, 3, 4, 5, 6, 7
# Designed dependencies of scenes/{stem}.blend, relative to ROOT.
DEPENDENCIES = ["scenes/{}.blend", "libs/props.blend", "libs/nested/base.blend",
                "textures/checker.png", "textures/lib_tex.png"]
# Authored names the snapshot must keep, including the decoy scene, both libraries' groups and the Hair branch.
NAMES = {"main": ["Shot", "Alt", "AltCam", "LocalShared", "SharedGrain", "BaseTone", "RetainedHair", "RetainedMix",
                  "RetainedHuang", "PillarSet0", "PillarSet1", "PillarTwin", "LibProp", "tint", "wear", "packed_stripes"],
         "plain": ["Shot", "LocalShared", "SharedGrain", "BaseTone", "tint", "wear"],
         "paths": ["Shot", "Card_uni", "Card_dup", "Card_spell", "card_uni", "card_dup", "card_spell"]}
# Extra designed dependencies of scenes/paths.blend: a non-ASCII path with spaces and a second checker.png.
PATH_DEPENDENCIES = ["textures/alt/checker.png", "textures/ünï cödé/chécker sp.png"]
DEPTH_LIMIT = dict(p99=1e-5, max=1e-3)
# Refused captures: scene stem -> basename the diagnostic must name.
REFUSALS = {"missing": "absent.png", "escape": "decoy.png", "symlink": "link.png", "dotdot": "decoy.png",
            "libescape": "far.blend"}
FRAME = dict(width=48, height=36, spp=256, depth=4, seed=7)
CYCLES_LIMIT = dict(median=0.02, max=0.15)
TIMEOUT = 600


class Failure(AssertionError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree(root):
    """Relative path -> Path for every regular file and symbolic link under root, sorted."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_symlink() or p.is_file()}


def canonical(doc, ascii_only):
    return json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=ascii_only) + "\n"


class Harness:
    def __init__(self, args, work):
        self.args, self.work = args, work
        self.log = []
        self.prefs = work / "prefs"
        self.env = dict(os.environ, BLENDER=args.blender, BLENDER_USER_CONFIG=str(self.prefs))
        blender_dir = Path(shutil.which(args.blender) or args.blender).parent
        self.env["PATH"] = f"{blender_dir}{os.pathsep}{self.env.get('PATH', '')}"
        # No Blender reachable: verify must not need it.
        self.no_blender = dict(self.env, BLENDER=str(work / "no-blender/blender"), PATH="/usr/bin:/bin")
        self.scratch = work / "cwd"
        self.scratch.mkdir(parents=True, exist_ok=True)

    def run(self, cmd, *, env=None, timeout=TIMEOUT):
        cmd = [str(c) for c in cmd]
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=self.scratch, env=env or self.env, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, errors="replace", timeout=timeout)
            result = (proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as exc:
            result = (None, str(exc.stdout or ""), f"timeout after {timeout} s")
        self.log.append(dict(cmd=shlex.join(cmd), returncode=result[0], seconds=round(time.monotonic() - start, 2),
                             stdout=result[1][-4000:], stderr=result[2][-4000:]))
        if result[0] is None:
            raise Failure(f"timeout: {shlex.join(cmd)}")
        return result

    def ingest(self, *argv, env=None):
        return self.run([sys.executable, INGEST, *argv], env=env)

    def blender(self, *argv, env=None):
        return self.run([self.args.blender, "-b", "--factory-startup", "--disable-autoexec", *argv], env=env)


def rejected(result, what, codes):
    """A clean refusal: one of the documented codes, an `ingest: error:` diagnostic on stderr, no traceback."""
    code, out, err = result
    if code == 0:
        raise Failure(f"{what}: expected exit {sorted(codes)}, got 0")
    if code < 0:
        raise Failure(f"{what}: killed by signal {-code}")
    if "Traceback (most recent call last)" in out + err:
        raise Failure(f"{what}: exit {code} with a Python traceback:\n{(out + err)[-1500:]}")
    if code == INTERNAL:
        raise Failure(f"{what}: exit 1 is an internal error, expected {sorted(codes)}: {(out + err)[-600:]}")
    if code not in codes:
        raise Failure(f"{what}: exit {code}, expected {sorted(codes)}: {(out + err)[-600:]}")
    if "ingest: error:" not in err:
        raise Failure(f"{what}: exit {code} without an `ingest: error:` diagnostic on stderr: {err[-400:]!r}")


def accepted(result, what):
    code, out, err = result
    if code != 0:
        raise Failure(f"{what}: exit {code}\n{(out + err)[-2000:]}")
    if "Traceback (most recent call last)" in out + err:
        raise Failure(f"{what}: exit 0 but printed a traceback:\n{(out + err)[-1500:]}")


def warnings(text):
    return [line.split("export_blender: warning:", 1)[1].strip()
            for line in text.splitlines() if "export_blender: warning:" in line]


def build_fixtures(h, root, outside, sentinel, seed):
    for p in (root, outside):
        if p.exists():
            shutil.rmtree(p)
    code, out, err = h.run([h.args.blender, "-b", "--factory-startup", "--disable-autoexec", "-P", FIXTURES, "--",
                            root, outside, sentinel, seed])
    if "ingestion_fixtures: wrote" not in out + err:
        raise Failure(f"fixture build failed (exit {code}):\n{(out + err)[-3000:]}")


def autorun_prefs(h):
    """User prefs with Python auto-run enabled: any tool that loads them and opens main.blend runs its scripts."""
    if any(h.prefs.rglob("userpref.blend")):
        return
    h.prefs.mkdir(parents=True, exist_ok=True)
    h.run([h.args.blender, "-b", "--factory-startup", "--python-expr",
           "import bpy; bpy.context.preferences.filepaths.use_scripts_auto_execute = True; "
           "bpy.ops.wm.save_userpref()"])
    if not any(h.prefs.rglob("userpref.blend")):
        raise Failure("could not write auto-run user prefs under " + str(h.prefs))


def blocks(pixels, width, height, bw=8, bh=6):
    out = []
    for by in range(0, height, bh):
        for bx in range(0, width, bw):
            cells = [pixels[y * width + x] for y in range(by, by + bh) for x in range(bx, bx + bw)]
            out.append([sum(p[c] for p in cells) / len(cells) for c in range(3)])
    return out


def compare_cycles(ours, reference):
    a, b = blocks(ours, FRAME["width"], FRAME["height"]), blocks(reference, FRAME["width"], FRAME["height"])
    rel = [abs(x[c] - y[c]) / max(1e-3, (x[c] + y[c]) / 2) for x, y in zip(a, b) for c in range(3)]
    return dict(median=round(statistics.median(rel), 5), max=round(max(rel), 5))


def within(stats):
    return stats["median"] <= CYCLES_LIMIT["median"] and stats["max"] <= CYCLES_LIMIT["max"]


def no_outputs(*paths):
    left = [p.name for p in paths for p in (p, Path(str(p) + ".tmp")) if p.exists()]
    if left:
        raise Failure(f"refused but left {left}")


class Suite:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.work).resolve() / f"seed-{args.seed}"
        if self.work.exists():
            shutil.rmtree(self.work)
        self.work.mkdir(parents=True)
        self.h = Harness(args, self.work)
        self.root, self.outside = self.work / "root", self.work / "outside"
        self.away = self.work / "away"
        self.sentinel = self.work / "sentinel"
        self.results, self.evidence = [], {}
        self.manifests, self.ingested = {}, {}

    def check(self, name, fn):
        if self.args.only and name not in self.args.only:
            return
        start = time.monotonic()
        mark = len(self.h.log)
        try:
            fn()
            self.results.append((name, "pass", ""))
            print(f"ingestion: {name}: pass ({time.monotonic() - start:.1f} s)", flush=True)
        except Exception as exc:  # report every check and keep going
            detail = str(exc) if isinstance(exc, Failure) else traceback.format_exc()
            self.results.append((name, "FAIL", detail))
            self.save_failure(name, dict(detail=detail, commands=self.h.log[mark:]))
            print(f"ingestion: {name}: FAIL\n  " + detail.replace("\n", "\n  ")[:4000], flush=True)

    def save_failure(self, name, record, package=None):
        from saved_artifacts import failure_dir
        Path(self.args.artifacts).mkdir(parents=True, exist_ok=True)
        folder = failure_dir(self.args.artifacts, f"{name}-seed{self.args.seed}-")
        rerun = ["python3", "tests/ingestion.py", "--seed", str(self.args.seed), "--only", name.split("-")[0]]
        if INGEST != DEFAULT_INGEST:
            rerun += ["--ingest", str(INGEST)]
        record = dict(check=name, seed=self.args.seed, blender=self.args.blender, br=str(self.args.br),
                      ingest=str(INGEST), rerun=shlex.join(rerun), **record)
        if package is not None:
            shutil.copytree(package, folder / "package", symlinks=True)
            record["package"] = "package"
        (folder / "failure.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
        print(f"ingestion: saved {folder / 'failure.json'}", flush=True)

    def require_ingest(self):
        if not INGEST.is_file():
            raise Failure(f"PENDING: {INGEST} does not exist yet")

    # ---------------------------------------------------------------- setup and controls
    def setup(self):
        build_fixtures(self.h, self.root, self.outside, self.sentinel, self.args.seed)
        autorun_prefs(self.h)
        self.originals = {stem: {d.format(stem): sha256(self.root / d.format(stem)) for d in DEPENDENCIES}
                          for stem in ("main", "plain", "paths")}
        self.originals["paths"].update({d: sha256(self.root / d) for d in PATH_DEPENDENCIES})
        self.outside_digests = {sha256(p) for p in tree(self.outside).values()}
        self.direct = {}
        for stem in ("main", "plain", "paths"):
            br, report = self.work / f"direct-{stem}.br", self.work / f"direct-{stem}.json"
            result = self.h.blender(self.root / f"scenes/{stem}.blend", "-P", EXPORTER, "--", br, "--report", report)
            accepted(result, f"direct export of {stem}.blend")
            self.direct[stem] = dict(br=br.read_bytes(), report=json.loads(report.read_text()),
                                     warnings=warnings(result[1] + result[2]))

    def controls(self):
        if self.sentinel.exists():
            raise Failure("sentinel exists before the control ran")
        self.h.run([self.args.blender, "-b", self.root / "scenes/main.blend", "--python-expr", "pass"])
        if not self.sentinel.exists():
            raise Failure("negative control: auto-run prefs did not execute the trap scripts in main.blend, "
                          "so the no-execution checks would prove nothing")
        self.sentinel.unlink()
        if not any("RetainedMix" in w for w in self.direct["main"]["warnings"]):
            raise Failure(f"direct export of main did not warn about RetainedMix: {self.direct['main']['warnings']}")
        if self.direct["plain"]["warnings"]:
            raise Failure(f"plain.blend should export without warnings: {self.direct['plain']['warnings']}")
        report = self.direct["main"]["report"]
        if report.get("frame") != 7 or report.get("scene") != "Shot":
            raise Failure(f"fixture scene settings did not reach the direct export: {report}")
        self.cycles = self.work / "cycles-plain.pfm"
        accepted(self.h.blender(self.root / "scenes/plain.blend", "-P", CYCLES, "--", self.cycles,
                                FRAME["spp"], FRAME["seed"]), "Cycles reference render of plain.blend")
        stats = compare_cycles(self.render(self.work / "direct-plain.br", "direct-plain"),
                               read_pfm(self.cycles, FRAME["width"], FRAME["height"]))
        self.evidence["direct_plain_vs_cycles"] = stats
        if not within(stats):
            raise Failure(f"direct exporter vs Cycles on plain.blend: {stats}, limit {CYCLES_LIMIT}")

    def render(self, scene, name):
        pfm = self.work / f"{name}.pfm"
        accepted(self.h.run([self.args.br, scene, pfm, *(FRAME[k] for k in ("width", "height", "spp", "depth",
                                                                              "seed"))]), f"br render of {name}")
        return read_pfm(pfm, FRAME["width"], FRAME["height"])

    def portable(self):
        source, package = self.work / "portable-input", self.work / "portable"
        accepted(self.h.blender("--python-exit-code", 1, "-P", REPO / "tests/ingestion_portable.py",
                                "--", source, self.args.seed), "build portable scene")
        config = source / "color/config.ocio"
        accepted(self.h.ingest("capture", source / "motion.blend", package, "--ocio", config,
                               "--sample", 2.5, "--sample", 3), "capture animation")
        for path in tree(source).values():
            copy = package / "source" / path.relative_to(source)
            if not copy.is_file() or sha256(copy) != sha256(path):
                raise Failure(f"missing or changed portable input {path.name}")
        source.rename(self.work / "relocated")
        accepted(self.h.ingest("verify", package, "--replay"), "replay after removing absolute inputs")
        live = self.export(package, "portable-live")
        reloaded = {d["detail"] for d in live["report"]["ingestion"]["diagnostics"]
                    if d["code"] == "dependency_reloaded"}
        if not {"FONT", "CACHEFILE", "SOUND"} <= reloaded:
            raise Failure(f"missing reload diagnostics: {reloaded}")
        frames = []
        for time in (1, 2.5, 3):
            shot = self.export(package, "frame-%s" % time, "--snapshot-only", "--frame", time,
                               "--blender", self.work / "no-blender")
            if shot["report"]["frame"] != time or b" field " not in shot["br"]:
                raise Failure(f"wrong frame or missing generated fog at {time}")
            frames.append(shot["br"])
        if len(set(frames)) != 3:
            raise Failure("animated frame exports did not change")
        self.export(package, "uncaptured", "--snapshot-only", "--frame", 9, expect=USAGE)
        shutter = self.export(package, "sampled", "--snapshot-only", "--shutter")
        if not shutter["br"].startswith(b"shutter 2\n") or len(shutter["report"]["ingestion"]["instances"]) != 3:
            raise Failure("missing shutter strata or instance reports")
        image = self.work / "sampled.pfm"
        accepted(self.h.run([self.args.br, shutter["path"], image, 8, 8, 2, 2, self.args.seed]),
                 "render snapshot shutter")
        if not any(max(pixel) > 0 for pixel in read_pfm(image, 8, 8)):
            raise Failure("shutter image is black")
        for result in (live, shot):
            lines = result["br"].decode().splitlines()
            owners = {}
            for obj in result["report"]["ingestion"]["instances"][0]:
                for span in obj["ranges"]:
                    start = len(lines) - span["from_end"]
                    counts = {}
                    for i in range(start, start + span["count"]):
                        if i in owners or i < 0:
                            raise Failure(f"duplicate or invalid instance line {i}")
                        owners[i] = obj["object"][1]
                        key = lines[i].split()[0]
                        counts[key] = counts.get(key, 0) + 1
                    if counts != span["records"]:
                        raise Failure(f"wrong instance records {counts} for {obj}")
            if not {"Cube", "Cube.001", "Generated", "Text", "Light"} <= set(owners.values()):
                raise Failure(f"missing instance coverage: {set(owners.values())}")
            for i, line in enumerate(lines):
                if line.startswith(("tri ", "instance ", "medium ", "point ")) and i not in owners:
                    raise Failure(f"unattributed line {i}: {line[:80]}")
        self.evidence["portable_frames"] = [sha256(self.work / f"frame-{t}.br") for t in (1, 2.5, 3)]

        # Keep all hashes valid but make only the second extra sample stale.
        # A replay that checks only the primary frame would accept this.
        path = package / "scene/evaluated.json"
        old = sha256(path)
        evaluated = json.loads(path.read_text())
        sample = evaluated["samples"][1]
        sample["camera"]["matrix_world"][0][3] += 1
        encoded = json.dumps(evaluated, sort_keys=True, separators=(",", ":")).encode()
        path.write_bytes(encoded + b"\n")
        state = json.loads((package / "manifest.json").read_text())["snapshot"]["state_digest"]
        replacements = {old: sha256(path), state: hashlib.sha256(encoded).hexdigest()}
        forge(package, lambda value: replacements.get(value, value), {sha256(path): path.stat().st_size})
        accepted(self.h.ingest("verify", package), "intact frame mutation")
        replay = self.h.ingest("verify", package, "--replay")
        rejected(replay, "drift in the last subframe", {DRIFT})
        if "sample[1]" not in replay[2]:
            raise Failure(f"replay did not locate the altered sample: {replay}")

    def isolation(self):
        package = self.work / "isolated"
        result = self.h.ingest("capture", self.root / "scenes/plain.blend", package, "--sandbox", "--root", self.root)
        if sys.platform != "darwin" and not shutil.which("bwrap"):
            rejected(result, "unavailable sandbox", {NO_BLENDER})
            return
        accepted(result, "sandboxed capture")
        accepted(self.h.ingest("verify", package, "--sandbox", "--replay"), "sandboxed replay")
        outside = self.work / "isolated-escape"
        result = self.h.ingest("capture", self.root / "scenes/libescape.blend", outside, "--sandbox",
                               "--root", self.root, "--allow-incomplete")
        rejected(result, "out-of-root library", {INCOMPLETE})
        path = self.work / "isolated-preview.br"
        report = path.with_suffix(".json")
        rejected(self.h.ingest("export", outside, path, "--report", report, "--snapshot-only",
                               "--allow-incomplete"), "sandboxed incomplete snapshot", {INCOMPLETE})
        rows = json.loads(report.read_text())["ingestion"]["instances"][0]
        visible = {row["object"][1] for row in rows if row["ranges"]}
        if "FarProp" in visible or "LibProp" not in visible:
            raise Failure(f"sandbox library isolation failed: {visible}")

    def edges(self):
        self.require_ingest()
        states = {}
        for variant in ("base", "renumbered", "attribute", "topology"):
            source = self.root / f"scenes/edges_{variant}.blend"
            package = self.work / f"edges-{variant}"
            accepted(self.h.ingest("capture", source, package), f"capture {variant}")
            accepted(self.h.ingest("verify", package, "--replay"), f"replay {variant}")
            manifest = json.loads((package / "manifest.json").read_text())
            if sha256(package / manifest["source"]["path"]) != sha256(source):
                raise Failure(f"{variant}: source bytes changed")
            states[variant] = manifest["snapshot"]["state_digest"]
        if states["base"] != states["renumbered"]:
            raise Failure("renumbering edges changed the evaluated scene")
        if len(set(states.values())) != 3:
            raise Failure("a changed edge attribute or connectivity went undetected")

    def tolerance(self):
        """Replay an intact source against a snapshot one float32 step away in one UV."""
        self.require_ingest()
        original, step = self.work / "uv_original", self.work / "uv_step"
        for package in (original, step):
            source = self.root / f"scenes/{package.name}.blend"
            accepted(self.h.ingest("capture", source, package), f"capture {package.name}")
        old = json.loads((original / "manifest.json").read_text())
        manifest = step / "manifest.json"
        doc = json.loads(manifest.read_text())
        shutil.rmtree(step / "geometry")
        shutil.copytree(original / "geometry", step / "geometry")
        shutil.copyfile(original / "scene/evaluated.json", step / "scene/evaluated.json")

        def evaluated(entry):
            return entry["role"] == "geometry" or entry["path"] == "scene/evaluated.json"

        doc["files"] = ([e for e in doc["files"] if not evaluated(e)] +
                        [e for e in old["files"] if evaluated(e)])
        doc["snapshot"]["state_digest"] = old["snapshot"]["state_digest"]
        manifest.write_text(canonical(doc, True))
        forge(step, lambda value: value)
        result = self.h.ingest("verify", step, "--replay")
        accepted(result, "replay one-ULP UV difference")
        if "replay tolerance" not in result[1] or "ProbeUV|CORNER" not in result[2]:
            raise Failure(f"expected tolerance with named UV difference, got {result}")
        report = self.export(step, "uv-step")["report"]["ingestion"]["replay"]
        if report["match"] != "tolerance" or "ProbeUV|CORNER" not in str(report["tolerance_details"]):
            raise Failure(f"export omitted the UV replay difference: {report}")

    def freestyle(self):
        self.require_ingest()
        package = self.work / "outlines"
        source = self.root / "scenes/freestyle.blend"
        accepted(self.h.ingest("capture", source, package, "--root", self.root), "capture Freestyle")
        manifest = json.loads((package / "manifest.json").read_text())
        if not manifest["complete"] or sha256(package / manifest["source"]["path"]) != sha256(source):
            raise Failure("Freestyle source was not preserved")
        report = self.export(package, "outlines")["report"]
        if report["ingestion"]["replay"]["match"] != "exact" or not any(
                item["feature"] == "freestyle" and item["status"] == "unsupported" for item in report["issues"]):
            raise Failure("Freestyle must replay exactly and disclose unsupported strokes")
        self.export(package, "strict-outlines", "--strict", expect=STRICT)

    def dependencies(self):
        self.require_ingest()
        out_dir = self.work / "dependencies"
        out_dir.mkdir()
        package = out_dir / "empty_curves"
        accepted(self.h.ingest("capture", self.root / "scenes/empty_curves.blend", package, "--root", self.root),
                 "capture empty Curves")
        accepted(self.h.ingest("verify", package, "--replay"), "replay empty Curves")
        for stem, name in (("enabled", "strip-missing.png"), ("disk", "external-cache"),
                           ("shared", "unused.png"), ("consumed", "unused.png"), ("shards_disk", "shards-external")):
            package = out_dir / stem
            result = self.h.ingest("capture", self.root / f"scenes/{stem}.blend", package, "--root", self.root)
            rejected(result, f"capture {stem}.blend", {INCOMPLETE})
            if name not in result[2] or package.exists():
                raise Failure(f"{stem}: expected refusal naming {name}, no package: {result[2][-400:]!r}")
        for stem, name in (("disabled", "strip-missing.png"), ("memory", "blendcache_memory"),
                           ("orphan", "unused.png"), ("target", "unused.png"), ("shards", "blendcache_shards")):
            package = out_dir / stem
            source = self.root / f"scenes/{stem}.blend"
            accepted(self.h.ingest("capture", source, package, "--root", self.root), f"capture {stem}")
            manifest = json.loads((package / "manifest.json").read_text())
            dependencies = [d for d in manifest["dependencies"] if name in d["raw"]]
            if not manifest["complete"] or sha256(package / manifest["source"]["path"]) != sha256(source):
                raise Failure(f"{stem}: incomplete package or changed source")
            if len(dependencies) != 1 or dependencies[0]["status"] != "optional_missing":
                raise Failure(f"{stem}: missing retained reference to {name}: {dependencies}")
            if not any(d["severity"] == "retained" and name in d["subject"] for d in manifest["diagnostics"]):
                raise Failure(f"{stem}: missing diagnostic for {name}")
            accepted(self.h.ingest("verify", package, "--replay"), f"verify {stem}")

    # ---------------------------------------------------------------- refusals
    def refusals(self):
        self.require_ingest()
        out_dir = self.work / "refused"
        out_dir.mkdir()
        problems = []

        def attempt(what, fn):
            try:
                fn()
            except Failure as exc:
                problems.append(str(exc))

        for stem, name in REFUSALS.items():
            def refuse(stem=stem, name=name):
                package = out_dir / stem
                result = self.h.ingest("capture", self.root / f"scenes/{stem}.blend", package, "--root", self.root)
                rejected(result, f"capture {stem}.blend", {INCOMPLETE})
                if name not in result[2]:
                    raise Failure(f"capture {stem}.blend: diagnostic does not name {name}: {result[2][-400:]!r}")
                if package.exists():
                    raise Failure(f"capture {stem}.blend: refused but left {package}")
            attempt(stem, refuse)

            def incomplete(stem=stem):
                package = out_dir / f"{stem}-incomplete"
                result = self.h.ingest("capture", self.root / f"scenes/{stem}.blend", package, "--root", self.root,
                                       "--allow-incomplete")
                rejected(result, f"capture --allow-incomplete {stem}.blend", {INCOMPLETE})
                manifest = json.loads((package / "manifest.json").read_text())
                if manifest.get("complete") is not False:
                    raise Failure(f"--allow-incomplete {stem}: manifest complete={manifest.get('complete')!r}")
                status = json.dumps(manifest.get("dependencies"))
                if "missing" not in status and "outside_root" not in status:
                    raise Failure(f"--allow-incomplete {stem}: no dependency marked missing or outside_root")
                copied = [r for r, p in tree(package).items() if p.is_file() and sha256(p) in self.outside_digests]
                if copied:
                    raise Failure(f"--allow-incomplete {stem}: copied files from outside ROOT: {copied}")
                rejected(self.h.ingest("verify", package), f"verify incomplete {stem}", {INCOMPLETE})
                br, report = out_dir / f"{stem}.br", out_dir / f"{stem}.json"
                rejected(self.h.ingest("export", package, br, "--report", report), f"export incomplete {stem}",
                         {INCOMPLETE})
                no_outputs(br, report)
                # Opting in exports what is there, still exits 4 and says so in the report.
                rejected(self.h.ingest("export", package, br, "--report", report, "--allow-incomplete"),
                         f"export --allow-incomplete {stem}", {INCOMPLETE})
                if not br.is_file() or json.loads(report.read_text())["ingestion"].get("complete") is not False:
                    raise Failure(f"export --allow-incomplete {stem}: no .br, or the report does not say incomplete")
            attempt(stem, incomplete)

        stray = self.outside / "stray.blend"
        shutil.copy(self.root / "scenes/plain.blend", stray)
        junk = self.root / "scenes/junk.blend"
        junk.write_bytes(random.Random(self.args.seed).randbytes(4096))
        unreadable = self.root / "scenes/unreadable.blend"
        unreadable.write_bytes(b"BLENDER-v300" + random.Random(self.args.seed).randbytes(4096))
        for what, src, codes in (("input outside ROOT", stray, {USAGE}),
                                 ("non-blend input", junk, {USAGE}),
                                 ("absent input", self.root / "scenes/absent.blend", {USAGE}),
                                 ("unreadable .blend with valid magic", unreadable, {NO_BLENDER})):
            def refuse(what=what, src=src, codes=codes):
                package = out_dir / what.replace(" ", "-")
                rejected(self.h.ingest("capture", src, package, "--root", self.root), f"capture of {what}", codes)
                if package.exists():
                    raise Failure(f"capture of {what}: refused but left {package}")
            attempt(what, refuse)

        def existing():
            for kind in ("empty", "occupied", "symlink", "file"):
                package = out_dir / f"existing-{kind}"
                target = out_dir / "existing-target"
                if kind == "symlink":
                    target.mkdir(exist_ok=True)
                    package.symlink_to(target)
                elif kind == "file":
                    package.write_text("keep")
                else:
                    package.mkdir()
                if kind == "occupied":
                    (package / "keep.txt").write_text("keep")
                result = self.h.ingest("capture", self.root / "scenes/plain.blend", package, "--root", self.root)
                rejected(result, f"capture into an existing {kind} PACKAGE", {USAGE})
                if kind == "file":
                    changed = package.read_text() != "keep"
                else:
                    left = sorted(tree(package.resolve()))
                    changed = left != (["keep.txt"] if kind == "occupied" else [])
                if changed:
                    raise Failure(f"capture into an existing {kind} PACKAGE changed it")
        attempt("existing", existing)

        def default_root():
            # --root defaults to the folder of INPUT: scenes/, which holds none of main's libraries or textures.
            package = out_dir / "default-root"
            result = self.h.ingest("capture", self.root / "scenes/main.blend", package)
            rejected(result, "capture with the default --root", {INCOMPLETE})
            if not any(n in result[2] for n in ("props.blend", "checker.png", "lib_tex.png")):
                raise Failure(f"capture with the default --root names no outside dependency: {result[2][-400:]!r}")
            if package.exists():
                raise Failure(f"capture with the default --root left {package}")
        attempt("default-root", default_root)

        def blenderless():
            package = out_dir / "no-blender"
            result = self.h.ingest("capture", self.root / "scenes/plain.blend", package, "--root", self.root,
                                   "--blender", self.work / "no-blender/blender")
            rejected(result, "capture with an unavailable --blender", {NO_BLENDER})
            if package.exists():
                raise Failure(f"capture with an unavailable Blender left {package}")
        attempt("blenderless", blenderless)
        junk.unlink()
        unreadable.unlink()
        if self.sentinel.exists():
            problems.append("a refused capture executed Python (sentinel written)")
        if problems:
            raise Failure("\n".join(problems))

    # ---------------------------------------------------------------- capture contract
    def capture(self, stem, package):
        accepted(self.h.ingest("capture", self.root / f"scenes/{stem}.blend", package, "--root", self.root),
                 f"capture {stem}.blend")
        manifest_path = package / "manifest.json"
        if not manifest_path.is_file():
            raise Failure(f"capture {stem}: {manifest_path} missing after exit 0")
        try:
            text = manifest_path.read_text(encoding="utf-8")
            doc = json.loads(text)
        except (UnicodeDecodeError, ValueError) as exc:
            raise Failure(f"capture {stem}: manifest.json is not UTF-8 JSON: {exc}")
        problems = []
        files = tree(package)
        links = [r for r, p in files.items() if p.is_symlink()]
        if links:
            problems.append(f"package holds symbolic links {links}")
        digests = {sha256(p): r for r, p in files.items() if not p.is_symlink()}
        for rel, digest in self.originals[stem].items():
            if digest not in digests:
                problems.append(f"no byte-identical copy of {rel} (sha256 {digest})")
            if digest not in text.lower():
                problems.append(f"manifest.json does not record the sha256 {digest} of {rel}")
        if text not in {canonical(doc, True), canonical(doc, False)}:
            problems.append("manifest.json is not canonical JSON (sorted keys, two-space indent, one newline)")
        if (doc.get("format"), doc.get("version")) != ("br-ingest", 2):
            problems.append(f"format/version {doc.get('format')!r}/{doc.get('version')!r}, expected br-ingest/2")
        if doc.get("complete") is not True:
            problems.append(f"complete={doc.get('complete')!r} for a scene with every file inside ROOT")
        body = {k: v for k, v in doc.items() if k != "package_id"}
        ids = {"sha256:" + hashlib.sha256(canonical(body, a).encode()).hexdigest() for a in (True, False)}
        if doc.get("package_id") not in ids:
            problems.append(f"package_id {doc.get('package_id')!r} is not sha256: of the canonical manifest "
                            f"without it ({sorted(ids)})")
        listed = {}
        for entry in doc.get("files") or []:
            if isinstance(entry, dict):
                listed[entry.get("path")] = entry
        actual = {r for r in files if r != "manifest.json"}
        if set(listed) != actual:
            problems.append(f"files list differs from the package: unlisted {sorted(actual - set(listed))}, "
                            f"absent {sorted(set(listed) - actual)}")
        for rel in actual & set(listed):
            entry, p = listed[rel], files[rel]
            if not p.is_symlink() and (entry.get("sha256") != sha256(p) or entry.get("size") != p.stat().st_size):
                problems.append(f"files entry for {rel} does not match its bytes")
        source = json.dumps(doc.get("source"))
        if self.originals[stem][f"scenes/{stem}.blend"] not in source:
            problems.append("manifest source does not carry the SHA-256 of the input .blend")
        snapshot = doc.get("snapshot") or {}
        if snapshot.get("scene") != "Shot" or snapshot.get("frame") not in (7, 7.0):
            problems.append(f"snapshot scene/frame {snapshot.get('scene')!r}/{snapshot.get('frame')!r}, "
                            "expected the active scene Shot at frame 7")
        deps = json.dumps(doc.get("dependencies"), ensure_ascii=False)
        for rel in DEPENDENCIES[1:] + (PATH_DEPENDENCIES if stem == "paths" else []):
            if Path(rel).name not in deps:
                problems.append(f"dependencies do not mention {rel}")
        if '"missing"' in deps or '"outside_root"' in deps:
            problems.append("a dependency of a complete scene is marked missing or outside_root")
        sources = set(self.originals[stem].values())
        derived = b"".join(p.read_bytes() for r, p in files.items() if not p.is_symlink() and sha256(p) not in sources)
        host = [s for s in (str(self.work), str(self.root)) if s.encode() in derived]
        if host:
            problems.append(f"package files other than the source copies name host paths {host}")
        lost = [n for n in NAMES[stem] if n.encode() not in derived]
        if lost:
            problems.append(f"snapshot omits authored names {lost}")
        diagnostics = json.dumps(doc.get("diagnostics"))
        blocked = '"blocked"' in diagnostics
        if stem == "main" and not blocked:
            problems.append("no `blocked` diagnostic for the text block and scripted driver that were not run")
        if stem != "main" and blocked:
            problems.append(f"{stem}.blend has no scripts but carries a `blocked` diagnostic")
        if problems:
            raise Failure(f"capture {stem}:\n  " + "\n  ".join(problems))
        self.manifests[stem] = doc
        return doc

    def roundtrip(self):
        self.require_ingest()
        packages = self.work / "packages"
        for stem in ("main", "plain"):
            self.capture(stem, packages / stem)
        self.capture("main", packages / "main-again")
        a, b = tree(packages / "main"), tree(packages / "main-again")
        if list(a) != list(b) or any(a[r].read_bytes() != b[r].read_bytes() for r in a):
            changed = sorted(r for r in set(a) | set(b) if r not in a or r not in b or
                             a[r].read_bytes() != b[r].read_bytes())
            raise Failure(f"capturing main twice gave different packages: {changed}")
        if self.sentinel.exists():
            raise Failure("capture executed Python from main.blend (sentinel written)")
        self.away.mkdir()
        self.root.rename(self.away / "root")
        moved = self.work / "moved"
        packages.rename(moved)
        self.packages = moved
        for stem in ("main", "plain"):
            result = self.h.ingest("verify", moved / stem, env=self.h.no_blender)
            accepted(result, f"verify {stem} without Blender, originals and package moved")
            if "ok" not in result[1] or self.manifests[stem]["package_id"] not in result[1]:
                raise Failure(f"verify {stem}: stdout lacks `ok` and the package id: {result[1][-300:]!r}")
        before = {stem: {r: sha256(p) for r, p in tree(moved / stem).items()} for stem in ("main", "plain")}
        read_only(moved, True)  # export must not need to write into PACKAGE
        try:
            for stem in ("main", "plain"):
                self.ingested[stem] = self.export(moved / stem, f"ingest-{stem}")
            if self.sentinel.exists():
                raise Failure("export executed Python from main.blend (sentinel written)")
            for stem in ("main", "plain"):
                self.same_as_direct(stem, self.ingested[stem]["br"], self.direct[stem]["br"])
                self.report_checks(stem)
            self.strict()
            build_fixtures(self.h, self.root, self.work / "outside-decoy", self.sentinel, self.args.seed + 7919)
            if all(sha256(self.root / rel) == digest for rel, digest in self.originals["main"].items()):
                raise Failure("decoy fixtures equal the originals; the fallback check would prove nothing")
            for stem in ("main", "plain"):
                decoy = self.export(moved / stem, f"decoy-{stem}")
                if decoy["br"] != self.direct[stem]["br"]:
                    raise Failure(f"export of {stem} changed when decoys sat at the original paths: it reads "
                                  "original files instead of the package")
            if self.sentinel.exists():
                raise Failure("export executed Python (sentinel written) while decoys were present")
        finally:
            read_only(moved, False)
        for stem in ("main", "plain"):
            after = {r: sha256(p) for r, p in tree(moved / stem).items()}
            if after != before[stem]:
                raise Failure(f"export changed package {stem}: {sorted(set(after) ^ set(before[stem]))}")
        shutil.rmtree(self.root)

    def export(self, package, name, *extra, expect=OK):
        br, report = self.work / f"{name}.br", self.work / f"{name}.json"
        result = self.h.ingest("export", package, br, "--report", report, *extra)
        if expect != OK:
            rejected(result, f"export {name}", {expect})
            no_outputs(br, report)
            return None
        accepted(result, f"export {name}")
        for p in (br, report):
            if not p.is_file():
                raise Failure(f"export {name}: exit 0 without {p.name}")
        try:
            parsed = json.loads(report.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise Failure(f"export {name}: report is not UTF-8 JSON: {exc}")
        return dict(br=br.read_bytes(), report=parsed, report_text=report.read_text(), path=br)

    @staticmethod
    def same_as_direct(stem, ours, theirs):
        if ours == theirs:
            return
        a, b = ours.decode(errors="replace").splitlines(), theirs.decode(errors="replace").splitlines()
        diff = [f"line {i + 1}: ingest {x[:120]!r} direct {y[:120]!r}" for i, (x, y) in enumerate(zip(a, b)) if x != y]
        raise Failure(f"export of {stem} differs from the direct exporter on the originals "
                      f"({len(a)} vs {len(b)} lines); first differences:\n" + "\n".join(diff[:8]))

    def report_checks(self, stem):
        report, direct = self.ingested[stem]["report"], self.direct[stem]["report"]
        problems = []
        base = {k: v for k, v in report.items() if k != "ingestion"}
        if base != direct:
            keys = sorted(k for k in set(base) | set(direct) if base.get(k) != direct.get(k))
            problems.append(f"report differs from the direct exporter's report in {keys}")
        ing = report.get("ingestion")
        if not isinstance(ing, dict):
            raise Failure(f"report for {stem} has no ingestion block")
        manifest = self.manifests[stem]
        expected = dict(package_id=manifest["package_id"], complete=True,
                        source_sha256=self.originals[stem][f"scenes/{stem}.blend"],
                        fidelity={"source": "exact", "rendering": "not claimed"})
        for key, value in expected.items():
            if ing.get(key) != value:
                problems.append(f"ingestion.{key}={ing.get(key)!r}, expected {value!r}")
        if not ing.get("serialized") or ing["serialized"] != manifest.get("serialized"):
            problems.append("report does not attest to the packaged serialized index")
        if ing.get("mode") != "replay":
            problems.append(f"ingestion.mode={ing.get('mode')!r}, expected 'replay'")
        replay = ing.get("replay")
        if not isinstance(replay, dict) or not any(v is True for k, v in replay.items() if "match" in k):
            problems.append(f"ingestion.replay does not record a matching replay: {replay!r}")
        if ing.get("diagnostics") != manifest.get("diagnostics"):
            problems.append("ingestion.diagnostics differ from the package diagnostics")
        if stem == "main":
            text = json.dumps(report)
            if "RetainedMix" not in text or "RetainedHuang" not in text or "unsupported" not in text:
                problems.append("report does not diagnose the retained unsupported Huang branch")
        if problems:
            raise Failure(f"report {stem}:\n  " + "\n  ".join(problems))

    def strict(self):
        self.export(self.packages / "main", "strict-main", "--strict", expect=STRICT)
        strict = self.export(self.packages / "plain", "strict-plain", "--strict")
        self.same_as_direct("plain --strict", strict["br"], self.direct["plain"]["br"])
        self.export(self.packages / "plain", "no-blender", "--blender", self.work / "no-blender/blender",
                    expect=NO_BLENDER)

    # ---------------------------------------------------------------- images
    def images(self):
        self.require_ingest()
        if not {"main", "plain"} <= set(self.ingested):
            raise Failure("roundtrip did not produce the main and plain exports this check renders")
        ours = self.render(self.ingested["main"]["path"], "ingest-main")
        direct = self.render(self.work / "direct-main.br", "direct-main")
        worst = max(abs(a - b) for p, q in zip(ours, direct) for a, b in zip(p, q))
        self.evidence["ingest_vs_direct_main_max_abs"] = worst
        if worst:
            raise Failure(f"br image of the ingested main export differs from the direct export by up to {worst}")
        stats = compare_cycles(self.render(self.ingested["plain"]["path"], "ingest-plain"),
                               read_pfm(self.cycles, FRAME["width"], FRAME["height"]))
        self.evidence["ingest_plain_vs_cycles"] = stats
        if not within(stats):
            raise Failure(f"ingested plain vs Cycles: {stats}, limit {CYCLES_LIMIT}")
        # Evidence, not a gate: preservation is not rendering support. main keeps the Hair branch in its bytes
        # and the report flags it; br lowers that material through the legacy fallback.
        cycles_main = self.work / "cycles-main.pfm"
        if self.h.blender(self.away / "root/scenes/main.blend", "-P", CYCLES, "--", cycles_main, FRAME["spp"],
                          FRAME["seed"])[0] == 0:
            stats = compare_cycles(ours, read_pfm(cycles_main, FRAME["width"], FRAME["height"]))
            self.evidence["ingest_main_vs_cycles_with_unsupported_branch"] = stats

    def serialized(self):
        """Exercise the public on-disk model with no Blender on PATH."""
        pkg = self.packages / "main"

        def cli(*argv):
            result = self.h.ingest(*argv, env=self.h.no_blender)
            accepted(result, str(argv))
            return json.loads(result[1])

        coverage = cli("inspect", pkg, "--json")["serialized"]
        files = {f["path"]: f for f in coverage["files"]}
        expected = {"source/" + p for p in self.originals["main"] if p.endswith(".blend")}
        if set(files) != expected or coverage["format"] != "br-blend-index" or coverage["version"] != 1:
            raise Failure(f"wrong serialized file inventory {coverage}")
        for name, f in files.items():
            if f["covered_bytes"] != f["decoded_bytes"] or f["size"] != (pkg / name).stat().st_size:
                raise Failure(f"incomplete stream coverage {f}")
            total = (f["header_bytes"] + f["blocks"] * f["block_header_bytes"] + f["typed_bytes"]
                     + f["opaque_bytes"] + f["schema_bytes"] + f["trailing_bytes"])
            if (total != f["decoded_bytes"] or f["unknown_blocks"] or not f["schema_complete"]
                    or not (f["typed_blocks"] and f["opaque_blocks"])):
                raise Failure(f"serialized categories fail to account for this file: {f}")
        if files["source/libs/nested/base.blend"]["compression"] != "zstd":
            raise Failure("indirect library was not saved compressed")
        if not cli("query", pkg, "--file", "source/libs/nested/base.blend", "--type", "bNodeTree",
                   "--field", "id.name")["rows"]:
            raise Failure("no nodes in the compressed library")
        scenes = cli("query", pkg, "--type", "Scene", "--field", "id.name", "--field", "r.cfra", "--field", "camera")
        shot = next(r["fields"] for r in scenes["rows"] if r["fields"]["id.name"] == "SCShot")
        camera, = shot["camera"]["blocks"]
        row, = cli("query", pkg, "--block", camera, "--field", "id.name", "--field", "loc[0]")["rows"]
        if shot["r.cfra"] != 7 or row["fields"]["id.name"] != "OBCam" or row["type"] != "Object":
            raise Failure(f"serialized camera reference or render settings changed: {row}")
        schema = cli("query", pkg, "--schema", "Scene")
        if not any(f["declaration"] == "*camera" and f["type"] == "Object" for f in schema["fields"]):
            raise Failure("file schema does not describe Scene.camera")
        if not cli("query", pkg, "--type", "FCurve")["total"]:
            raise Failure("animation is missing from the serialized graph")
        packed, = cli("query", pkg, "--type", "PackedFile", "--field", "data")["rows"]
        image, = packed["fields"]["data"]["blocks"]
        png, = cli("query", pkg, "--block", image, "--raw", 0, 8)["rows"]
        if png["hex"] != "89504e470d0a1a0a":
            raise Failure("packed image cannot be recovered via PackedFile.data")
        keys = cli("query", pkg, "--type", "BezTriple")["rows"]
        samples = [cli("query", pkg, "--block", k["block"], "--element", 1, "--field", "vec[3]")
                   ["rows"][0]["fields"]["vec[3]"] for k in keys if k["count"] == 2]
        if 12 not in samples:
            raise Failure("missing authored keyframe at frame 12 outside the evaluated frame")
        restored = self.work / "restored"
        accepted(self.h.ingest("restore", pkg, restored, env=self.h.no_blender), "restore without Blender")
        if {name: sha256(f) for name, f in tree(restored).items()} != self.originals["main"]:
            raise Failure("restored source files differ from original hashes")
        rejected(self.h.ingest("restore", pkg, restored), "overwrite restored directory", {USAGE})
        rejected(self.h.ingest("restore", pkg, pkg / "nested"), "restore into own package", {USAGE})
        rejected(self.h.ingest("query", pkg, "--file", "../main.blend"), "query outside package", {USAGE})
        rejected(self.h.ingest("query", pkg, "--block", camera, "--field", "loc[9]"), "invalid array index", {USAGE})
        # A synthetic, future block carrying arbitrary bytes survives even
        # when Blender could not load it. Nothing opens the scene here.
        data = (restored / "scenes/main.blend").read_bytes()
        file = files["source/scenes/main.blend"]
        offset = len(data) - file["block_header_bytes"]
        payload = random.Random(self.args.seed).randbytes(48)
        unknown = struct.pack("<4sIQQQ", b"FUTR", 0x7FFFFFFF, 123, len(payload), 1)
        raw = data[:offset] + unknown + payload + data[offset:] + b"tail"
        future = self.work / "future.blend"
        future.write_bytes(gzip.compress(raw))
        output = self.work / "serialized.json"
        indexed, = cli("index", future, "--output", output)["files"]
        if (indexed["decoded_sha256"] != hashlib.sha256(raw).hexdigest() or indexed["covered_bytes"] != len(raw)
                or indexed["unknown_blocks"] != 1 or indexed["schema_complete"] or indexed["trailing_bytes"] != 4):
            raise Failure(f"unrecognized data is missing or was misreported: {indexed}")
        entry, = cli("query", future, "--code", "FUTR")["rows"]
        found, = cli("query", future, "--block", entry["block"], "--raw", 0, len(payload))["rows"]
        if bytes.fromhex(found["hex"]) != payload or not output.is_file():
            raise Failure("opaque block did not round-trip")
        future.write_bytes(gzip.compress(raw[:-40]))
        rejected(self.h.ingest("index", future), "truncated Blender stream", {INVALID})
        # A novel structure in a classic big-endian 32-bit stream. The
        # file declares both a pointer and a signed int. No installed bpy
        # version knows this identifier or can provide the expected values.
        def record(tag, pointer, sdna, data=b""):
            return struct.pack(">4sIIII", tag, len(data), pointer, sdna, 1) + data

        dna = (b"SDNANAME" + struct.pack(">I", 2) + b"*p\0abc\0\0"
               + b"TYPE" + struct.pack(">I", 3) + b"int\0raw\0New\0"
               + b"TLEN" + struct.pack(">4H", 4, 0, 8, 0)
               + b"STRC" + struct.pack(">I8H", 2, 1, 0, 2, 2, 2, 0, 0, 1))
        future.write_bytes(b"BLENDER_V279" + record(b"DATA", 42, 1, struct.pack(">Ii", 42, -576))
                           + record(b"DNA1", 0, 0, dna) + record(b"ENDB", 0, 0))
        row, = cli("query", future, "--type", "New", "--field", "p", "--field", "abc")["rows"]
        if row["fields"]["abc"] != -576 or row["fields"]["p"]["blocks"] != [0]:
            raise Failure("SDNA-defined big-endian fields or self-reference did not survive")
        if self.sentinel.exists():
            raise Failure("serialization ran embedded Python")
        legacy = self.work / "legacy"
        shutil.copytree(pkg, legacy)
        doc = json.loads((legacy / "manifest.json").read_text())
        doc["version"] = 1
        del doc["serialized"]
        doc["files"] = [e for e in doc["files"] if e["path"] != "scene/serialized.json"]
        (legacy / "scene/serialized.json").unlink()
        (legacy / "manifest.json").write_text(canonical(doc, True))
        forge(legacy, lambda v: v)
        accepted(self.h.ingest("verify", legacy, env=self.h.no_blender), "verify v1")
        if cli("query", legacy, "--type", "Scene", "--field", "id.name")["total"] != scenes["total"]:
            raise Failure("v1 serialized view differs")
        self.evidence["serialized_bytes"] = sum(f["covered_bytes"] for f in files.values())

    # ---------------------------------------------------------------- drift
    def drift(self):
        """Rewrite the packaged source and re-hash it consistently. The snapshot no longer matches."""
        self.require_ingest()
        if "main" not in self.manifests:
            raise Failure("roundtrip did not leave a package")
        package = self.work / "drift"
        shutil.copytree(self.packages / "plain", package)
        old = self.originals["plain"]["scenes/plain.blend"]
        source = next(p for p in tree(package).values() if p.is_file() and sha256(p) == old)
        accepted(self.h.blender(source, "--python-expr",
                                "import bpy; bpy.data.objects['Ball'].location.z += 0.7; "
                                "bpy.data.objects['Ball'].animation_data_clear(); "
                                "bpy.ops.wm.save_mainfile(compress=False)"), "edit packaged source")
        for leftover in source.parent.glob(source.name + "1"):
            leftover.unlink()
        new, size = sha256(source), source.stat().st_size
        manifest_path = package / "manifest.json"
        doc = json.loads(manifest_path.read_text())

        def rehash(node):
            if isinstance(node, dict):
                if node.get("sha256") == old:
                    node["sha256"] = new
                    if "size" in node:
                        node["size"] = size
                for v in node.values():
                    rehash(v)
            elif isinstance(node, list):
                for v in node:
                    rehash(v)
        rehash(doc)
        doc.pop("package_id", None)
        doc["package_id"] = "sha256:" + hashlib.sha256(canonical(doc, True).encode()).hexdigest()
        manifest_path.write_text(canonical(doc, True))
        # A changed source must first fail against the stale block index.
        rejected(self.h.ingest("verify", package), "rehash with stale serialized data", {INVALID})
        # Rebuild the on-disk representation too. Leave the independently
        # evaluated snapshot stale so we still test replay's semantic check.
        fresh = self.work / "drift-recaptured"
        accepted(self.h.ingest("capture", source, fresh, "--root", package / "source"), "recapture drifted source")
        new_doc = json.loads((fresh / "manifest.json").read_text())
        doc["serialized"] = new_doc["serialized"]
        name = "scene/serialized.json"
        shutil.copyfile(fresh / name, package / name)
        for entry in doc["files"]:
            if entry["path"] == name:
                entry.update(sha256=sha256(package / name), size=(package / name).stat().st_size)
        manifest_path.write_text(canonical(doc, True))
        forge(package, lambda v: v)
        verified = self.h.ingest("verify", package)
        accepted(verified, "verify of a consistently re-hashed package (integrity, not meaning)")
        rejected(self.h.ingest("verify", package, "--replay"), "verify --replay of a drifted source", {DRIFT})
        br, report = self.work / "drift.br", self.work / "drift.json"
        result = self.h.ingest("export", package, br, "--report", report)
        rejected(result, "export of a source that drifted from its snapshot",
                 {DRIFT} if verified[0] == OK else {INVALID})
        no_outputs(br, report)
        self.evidence["drift_verify_exit"] = verified[0]
        if verified[0] == OK:
            moved = self.export(package, "drift-allowed", "--allow-drift")
            if moved["br"] == self.direct["plain"]["br"]:
                raise Failure("--allow-drift exported the original scene, not the edited packaged source")
            if "drift" not in moved["report_text"].lower() and "differ" not in moved["report_text"].lower():
                raise Failure("--allow-drift report does not record the difference")

    # ---------------------------------------------------------------- CLI misuse
    def cli(self):
        self.require_ingest()
        problems = []
        base = self.work / "cli"
        base.mkdir()
        empty = base / "empty"
        empty.mkdir()
        not_dir = base / "file-package"
        not_dir.write_text("{}")
        only_manifest = base / "only-manifest"
        only_manifest.mkdir()
        src = getattr(self, "packages", None)
        if src and (src / "main/manifest.json").exists():
            shutil.copy(src / "main/manifest.json", only_manifest / "manifest.json")
        else:
            (only_manifest / "manifest.json").write_text("{}\n")
        bad = {INVALID, INCOMPLETE}
        cases = [
            ("no arguments", [], {USAGE}),
            ("unknown command", ["frobnicate", base], {USAGE}),
            ("capture without --root value", ["capture", base / "x.blend", base / "p", "--root"], {USAGE}),
            ("verify without package", ["verify"], {USAGE}),
            ("export without --report", ["export", empty, base / "a.br"], {USAGE}),
            ("unknown option", ["verify", empty, "--frobnicate"], {USAGE}),
            ("verify missing package", ["verify", base / "absent"], {INVALID}),
            ("verify empty directory", ["verify", empty], bad),
            ("verify a file", ["verify", not_dir], {INVALID}),
            ("verify manifest without payload", ["verify", only_manifest], bad),
            ("export manifest without payload", ["export", only_manifest, base / "b.br", "--report", base / "b.json"],
             bad),
            ("export empty directory", ["export", empty, base / "c.br", "--report", base / "c.json"], bad),
        ]
        if src and (src / "main").exists():
            cases.append(("export with report equal to output",
                          ["export", src / "main", base / "same.br", "--report", base / "same.br"], {USAGE}))
            cases.append(("export into the package",
                          ["export", src / "main", src / "main/out.br", "--report", base / "in.json"], {USAGE}))
        for what, argv, codes in cases:
            try:
                rejected(self.h.ingest(*argv), what, codes)
                left = [p.name for p in base.iterdir() if p.suffix in {".br", ".json"} or p.name.endswith(".tmp")]
                if left:
                    raise Failure(f"{what}: refused but left {left}")
            except Failure as exc:
                problems.append(str(exc))
            for p in base.iterdir():
                if p.suffix in {".br", ".json"} or p.name.endswith(".tmp"):
                    p.unlink()
        if src and (src / "main").exists():
            try:
                accepted(self.h.ingest("verify", src / "main"), "verify after a refused export into the package")
            except Failure as exc:
                problems.append(str(exc))
        if problems:
            raise Failure("\n".join(problems))

    # ---------------------------------------------------------------- non-ASCII paths, shared basenames
    def paths(self):
        self.require_ingest()
        package = self.work / "paths-package"
        self.capture("paths", package)
        hidden = self.work / "paths-hidden"
        self.root.rename(hidden)
        try:
            ours = self.export(package, "ingest-paths")
        finally:
            hidden.rename(self.root)
        self.same_as_direct("paths", ours["br"], self.direct["paths"]["br"])

    # ---------------------------------------------------------------- consistent forgeries
    def forgery(self):
        """Packages an editor re-hashed consistently. verify may pass; export must never silently change scene."""
        self.require_ingest()
        if "plain" not in self.manifests:
            raise Failure("roundtrip did not leave a package")
        checker = next(e["path"] for e in self.manifests["plain"]["files"]
                       if e.get("sha256") == self.originals["plain"]["textures/checker.png"])
        renamed = self.work / "forged-rename"
        shutil.copytree(self.packages / "plain", renamed)
        new = checker.replace("checker.png", "checker2.png")
        (renamed / checker).rename(renamed / new)
        forge(renamed, lambda v: new if v == checker else v)
        verified = self.h.ingest("verify", renamed)
        if verified[0] != OK:
            rejected(verified, "verify of a consistently renamed dependency", {INVALID})
        br, report = self.work / "forged-rename.br", self.work / "forged-rename.json"
        rejected(self.h.ingest("export", renamed, br, "--report", report),
                 "export after a dependency moved inside the package", {INVALID, INCOMPLETE, DRIFT})
        no_outputs(br, report)
        swapped = self.work / "forged-swap"
        shutil.copytree(self.packages / "plain", swapped)
        old = sha256(swapped / checker)
        shutil.copyfile(self.outside / "decoy.png", swapped / checker)
        digest, size = sha256(swapped / checker), (swapped / checker).stat().st_size
        forge(swapped, lambda v: digest if v == old else v, sizes={digest: size})
        accepted(self.h.ingest("verify", swapped), "verify re-hashed texture manifest")
        rejected(self.h.ingest("verify", swapped, "--replay"), "replay replaced texture", {DRIFT})
        br, report = self.work / "forged-swap.br", self.work / "forged-swap.json"
        result = self.h.ingest("export", swapped, br, "--report", report)
        self.evidence["forged_texture_swap_export_exit"] = result[0]
        rejected(result, "export replaced texture", {DRIFT})
        no_outputs(br, report)
        accepted(self.h.ingest("export", swapped, br, "--report", report, "--allow-drift"),
                 "explicitly accept replaced texture")
        info = json.loads(report.read_text())["ingestion"]
        if info["package_id"] == self.manifests["plain"]["package_id"] or info["replay"]["match"] != "drift":
            raise Failure("the report must identify the changed package and texture drift")

    # ---------------------------------------------------------------- Blender-free snapshot preview
    def snapshot(self):
        """export --snapshot-only lowers the stored evaluated scene with no Blender. Its depth must match."""
        self.require_ingest()
        if not {"main", "plain"} <= set(self.ingested):
            raise Failure("roundtrip did not produce the exports to compare with")
        for stem in ("main", "plain"):
            br, report = self.work / f"snapshot-{stem}.br", self.work / f"snapshot-{stem}.json"
            accepted(self.h.ingest("export", self.packages / stem, br, "--report", report, "--snapshot-only",
                                   env=self.h.no_blender), f"export --snapshot-only {stem} without Blender")
            ing = json.loads(report.read_text()).get("ingestion", {})
            if ing.get("mode") != "snapshot-only" or ing.get("replay") is not None:
                raise Failure(f"snapshot-only report mode={ing.get('mode')!r} replay={ing.get('replay')!r}")
            stats = self.depth_difference(br, self.ingested[stem]["path"], f"snapshot-{stem}")
            self.evidence[f"snapshot_{stem}_depth_vs_full"] = stats
            if stats["p99"] > DEPTH_LIMIT["p99"] or stats["max"] > DEPTH_LIMIT["max"]:
                raise Failure(f"snapshot-only depth of {stem} differs from the full export: {stats}")
        # Negative control: the same scene exported at frame 1 must fail that comparison.
        frame1 = self.work / "direct-main-frame1.br"
        accepted(self.h.blender(self.away / "root/scenes/main.blend", "--python-expr",
                                "import bpy; bpy.context.scene.frame_set(1)", "-P", EXPORTER, "--", frame1),
                 "direct export of main at frame 1")
        stats = self.depth_difference(self.work / "snapshot-main.br", frame1, "frame1")
        self.evidence["snapshot_main_depth_vs_frame1_control"] = stats
        if stats["p99"] <= DEPTH_LIMIT["p99"] and stats["max"] <= DEPTH_LIMIT["max"]:
            raise Failure(f"negative control: frame 1 depth passes the frame 7 comparison ({stats})")

    def depth_difference(self, a, b, name):
        frames = []
        for scene, tag in ((a, "a"), (b, "b")):
            pfm = self.work / f"depth-{name}-{tag}.pfm"
            accepted(self.h.run([self.args.br, "--pass", "depth", scene, pfm, FRAME["width"], FRAME["height"], 16, 4,
                                 0]), f"br depth pass of {scene.name}")
            frames.append(read_pfm(pfm, FRAME["width"], FRAME["height"]))
        rel = sorted(abs(p[0] - q[0]) / max(1e-6, abs(q[0])) for p, q in zip(*frames))
        return dict(p99=rel[int(0.99 * (len(rel) - 1))], max=rel[-1])

    # ---------------------------------------------------------------- fuzz
    def fuzz(self):
        self.require_ingest()
        src = getattr(self, "packages", None)
        if not src or not (src / "main/manifest.json").exists():
            raise Failure("roundtrip did not leave a package to corrupt")
        baseline_sha = hashlib.sha256(self.direct["main"]["br"]).hexdigest()
        rng = random.Random(f"ingestion-fuzz-{self.args.seed}")
        failures, tally = [], {}
        for index in range(self.args.cases):
            case = self.work / "fuzz" / f"{index:03d}"
            shutil.copytree(src / "main", case / "package", symlinks=True)
            mutation = mutate(rng, case / "package", decoy=self.outside / "decoy.png", index=index)
            mark = len(self.h.log)
            try:
                outcome = judge(self.h, case, mutation, baseline_sha)
                key = f"{mutation['kind']}:{outcome}"
                tally[key] = tally.get(key, 0) + 1
            except Failure as exc:
                failures.append(f"case {index} {mutation['kind']}: {exc}")
                self.save_failure(f"fuzz-{index:03d}-{mutation['kind']}",
                                  dict(index=index, mutation=mutation, detail=str(exc), baseline_sha256=baseline_sha,
                                       commands=self.h.log[mark:]), package=case / "package")
            shutil.rmtree(case)
        self.evidence["fuzz_outcomes"] = dict(sorted(tally.items()))
        if failures:
            raise Failure(f"{len(failures)} of {self.args.cases} corruptions mishandled:\n" + "\n".join(failures))

    def run(self):
        self.check("setup", self.setup)
        if self.results[-1][1] != "pass":
            return self.finish()
        for name, fn in (("controls", self.controls), ("refusals", self.refusals), ("dependencies", self.dependencies),
                         ("portable", self.portable), ("isolation", self.isolation),
                         ("edges", self.edges), ("tolerance", self.tolerance),
                         ("freestyle", self.freestyle), ("paths", self.paths),
                         ("roundtrip", self.roundtrip), ("serialized", self.serialized),
                         ("render", self.images), ("snapshot", self.snapshot),
                         ("drift", self.drift), ("forgery", self.forgery), ("cli", self.cli), ("fuzz", self.fuzz)):
            self.check(name, fn)
        return self.finish()

    def finish(self):
        summary = dict(seed=self.args.seed, ingest=str(INGEST), evidence=self.evidence,
                       results=[dict(check=n, status=s, detail=d[:4000]) for n, s, d in self.results])
        (self.work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(dict(evidence=self.evidence)))
        failed = [n for n, s, _ in self.results if s != "pass"]
        print(f"ingestion: {len(self.results) - len(failed)} passed, {len(failed)} failed"
              + (f" ({', '.join(failed)})" if failed else "") + f"; summary {self.work / 'summary.json'}")
        return 1 if failed else 0


def read_only(folder, on):
    for p in sorted(Path(folder).rglob("*"), reverse=on) + [Path(folder)]:
        if not p.is_symlink():
            mode = p.stat().st_mode
            p.chmod(mode & ~0o222 if on else mode | 0o200)


def forge(package, leaf, sizes=None):
    """Rewrite every manifest string leaf through leaf(), fix sizes, keep files sorted and recompute package_id."""
    manifest = package / "manifest.json"

    def walk(node):
        if isinstance(node, dict):
            node = {k: walk(v) for k, v in node.items()}
            if sizes and node.get("sha256") in sizes and "size" in node:
                node["size"] = sizes[node["sha256"]]
            return node
        if isinstance(node, list):
            return [walk(v) for v in node]
        return leaf(node) if isinstance(node, str) else node
    doc = walk(json.loads(manifest.read_text()))
    if isinstance(doc.get("files"), list):
        doc["files"].sort(key=lambda e: e.get("path", "") if isinstance(e, dict) else "")
    doc.pop("package_id", None)
    doc["package_id"] = "sha256:" + hashlib.sha256(canonical(doc, True).encode()).hexdigest()
    manifest.write_text(canonical(doc, True))


def json_leaves(value, path=()):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from json_leaves(v, path + (k,))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from json_leaves(v, path + (i,))
    else:
        yield path, value


def json_containers(value, path=()):
    if isinstance(value, (dict, list)) and value:
        yield path, value
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for k, v in items:
        yield from json_containers(v, path + (k,))


def set_path(doc, path, value):
    for k in path[:-1]:
        doc = doc[k]
    doc[path[-1]] = value


KINDS = ["flip", "truncate", "delete", "symlink", "garbage", "drop-manifest", "leaf", "drop-key", "traversal",
         "extra", "reorder"]


def mutate(rng, package, *, decoy, index=None):
    """Damage package in place, deterministically from rng, and describe the damage.

    Under docs/ingestion.md every mutation here must be refused: payload bytes are digested, the manifest is
    digested by package_id, and unlisted files, symbolic links, absolute paths and .. are invalid.
    """
    files = tree(package)
    payload = [r for r in files if r != "manifest.json"]
    manifest = package / "manifest.json"
    kinds = KINDS if payload else [k for k in KINDS if k not in {"flip", "truncate", "delete", "symlink"}]
    # The first cases walk every kind once; later ones draw at random, leaf mutations twice as often.
    kind = kinds[index] if index is not None and index < len(kinds) else rng.choice(kinds + ["leaf"])
    m = dict(kind=kind)
    if kind in {"flip", "truncate", "delete", "symlink"}:
        rel = rng.choice(payload)
        path = files[rel]
        data = path.read_bytes()
        m["file"] = rel
        if kind == "flip" and data:
            at, bit = rng.randrange(len(data)), 1 << rng.randrange(8)
            path.write_bytes(data[:at] + bytes([data[at] ^ bit]) + data[at + 1:])
            m.update(offset=at, xor=bit)
        elif kind == "truncate" and data:
            m["keep"] = rng.randrange(len(data))
            path.write_bytes(data[:m["keep"]])
        elif kind == "symlink":
            path.unlink()
            path.symlink_to(decoy)
            m["target"] = str(decoy)
        else:
            path.unlink()
            m["kind"] = "delete"
    elif kind == "garbage":
        text = manifest.read_bytes()
        choice = rng.randrange(4)
        manifest.write_bytes([b"", b"{", text[:rng.randrange(max(1, len(text)))], rng.randbytes(64)][choice])
        m["variant"] = ["empty", "brace", "prefix", "random"][choice]
    elif kind == "drop-manifest":
        manifest.unlink()
    elif kind == "extra":
        name = rng.choice(["stray.bin", "source/stray.png", "geometry/" + "0" * 64 + ".bin"])
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_bytes(rng.randbytes(32))
        m["file"] = name
    else:
        doc = json.loads(manifest.read_text())
        if kind == "drop-key":
            path, node = rng.choice(list(json_containers(doc)))
            key = rng.choice(list(node) if isinstance(node, dict) else list(range(len(node))))
            del node[key]
            m["path"] = list(path) + [key]
        elif kind == "reorder":
            lists = [(p, n) for p, n in json_containers(doc) if isinstance(n, list) and len(n) > 1]
            if lists:
                path, node = rng.choice(lists)
                node.reverse()
                m["path"] = list(path)
            else:
                doc["unexpected"] = True
                m["path"] = ["unexpected"]
        else:
            leaves = list(json_leaves(doc))

            def names_file(v):
                return isinstance(v, str) and bool(v) and any(r == v or r.endswith("/" + v) for r in files)

            if kind == "traversal":
                leaves = [(p, v) for p, v in leaves if names_file(v)] or leaves
            path, value = rng.choice(leaves)
            if names_file(value) or kind == "traversal":
                new = rng.choice(["../" + str(value), "../../" + str(value), str(decoy), "/" + str(value),
                                  str(value) + "/..", "./../" + str(value).split("/")[-1]])
            elif isinstance(value, bool):
                new = not value
            elif isinstance(value, str):
                new = rng.choice([value + "x", value[:-1] + ("0" if value[-1:] != "0" else "1"), value + " "])
            elif isinstance(value, (int, float)):
                new = rng.choice([value + 1, -1 - abs(value), 1e308, str(value)])
            else:
                new = 0
            set_path(doc, path, new)
            m.update(path=list(path), old=value, new=new)
        manifest.write_text(canonical(doc, True))
    return m


def judge(h, case, mutation, baseline_sha):
    """verify and export must both refuse with exit 3 or 4 and leave nothing; return the outcome name."""
    package = case / "package"
    br, report = case / "out.br", case / "out.json"
    verified = h.ingest("verify", package)
    exported = h.ingest("export", package, br, "--report", report)
    if verified[0] == OK:
        detail = "export reproduced the baseline" if exported[0] == OK and br.is_file() and \
            sha256(br) == baseline_sha else f"export exit {exported[0]}"
        raise Failure(f"verify accepted a damaged package ({detail}): {mutation}")
    rejected(verified, "verify", {INVALID, INCOMPLETE})
    rejected(exported, "export of a package that verify rejected", {INVALID, INCOMPLETE})
    no_outputs(br, report)
    return f"rejected-{verified[0]}"


def replay(args):
    record = json.loads(Path(args.replay).read_text())
    folder = Path(args.replay).resolve().parent
    if "package" not in record:
        print(f"ingestion: {record['check']} has no saved package; rerun with: {record.get('rerun')}")
        return 2
    work = Path(args.work).resolve() / "replay"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(folder / "package", work / "package", symlinks=True)
    h = Harness(args, work)
    try:
        outcome = judge(h, work, record["mutation"], record["baseline_sha256"])
    except Failure as exc:
        print(f"ingestion: replay {record['check']}: still failing: {exc}")
        return 1
    print(f"ingestion: replay {record['check']}: pass ({outcome})")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--br", type=Path, default=REPO / "build/br")
    parser.add_argument("--ingest", type=Path, default=DEFAULT_INGEST, help="CLI under test (tools/ingest.py)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cases", type=int, default=None, help="fuzz corruptions (16, or 64 with --extended)")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--only", type=lambda s: set(s.split(",")), default=None,
                        help="comma-separated checks; setup always runs, and later checks need roundtrip")
    parser.add_argument("--work", default=str(REPO / "build/ingestion/opus-work"))
    parser.add_argument("--artifacts", default=str(REPO / "build/ingestion/opus-failures"))
    parser.add_argument("--replay", help="failure.json from --artifacts")
    args = parser.parse_args()
    args.br = args.br.resolve()  # The harness launches commands from a scratch directory.
    args.cases = args.cases if args.cases is not None else 64 if args.extended else 16
    global INGEST
    INGEST = args.ingest.resolve()
    if args.only:
        args.only |= {"setup"}
        if args.only & {"serialized", "drift", "forgery", "snapshot", "render", "fuzz"}:
            args.only.add("roundtrip")
    if args.replay:
        return replay(args)
    return Suite(args).run()


if __name__ == "__main__":
    sys.exit(main())
