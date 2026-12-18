#!/usr/bin/env python3
"""Cross-backend (cpu / cuda / metal) accuracy + convergence regression for the 640x480 room/offset scenes.

Compares raw linear PFM frames from the production CLI (`exe scene.br out.pfm W H spp depth seed`) against two
independent Cycles references (A, B: 2048 spp, different seeds). Needs only python3 + numpy. No rendering happens
here except `gen`/`run`, which invoke the candidate's own production CLI.

  stage     copy existing frames/refs/scenes from a source tree into this bundle and write manifest.json (+ refs.tar)
  verify    sha256 / shape / finiteness check of every bundle file that is present
  build     make the production CLI for a backend (--dry-run prints the command)
  gen       run the production CLI for a suite and write DIR/candidate.json provenance (--dry-run prints commands)
  register  write candidate.json for PFMs that were generated elsewhere (explicit, user-supplied provenance)
  score     validate a candidate (or replay the bundle's own backend frames) and apply the gates
  run       gen + score

Exit codes: 0 pass | 1 gate failure | 2 usage | 3 invalid input (provenance/shape/finite/seed/settings/hash) | 4 generation failed.
Light replay: only regress.py, manifest.json, build/{room,offset}.br and ref/{A,B}/*.pfm (refs.tar) are required;
bundled cpu/cuda frames are optional (cross-backend checks are reported SKIPPED when absent).
"""
import argparse
import hashlib
import json
import math
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.stderr.write("regress.py needs numpy (pip install numpy)\n")
    sys.exit(2)

EXIT_OK, EXIT_GATE, EXIT_USAGE, EXIT_INVALID, EXIT_GENFAIL = 0, 1, 2, 3, 4
W, H, DEPTH = 640, 480, 4
HEADER = b"PF\n%d %d\n-1.0\n" % (W, H)
NBYTES = len(HEADER) + W * H * 12
SCENES = ("room", "offset")
REFS = ("A", "B")
LUM = np.array([.2126, .7152, .0722])
SCHEMA_M, SCHEMA_C = "br-regress-manifest/1", "br-regress-candidate/1"
TARGETS = {"cpu": "build/br", "cuda": "build/br-cuda", "metal": "build/br-metal"}
NAME_RE = re.compile(r"^(?P<backend>[a-z0-9]+)_(?P<scene>[a-z0-9]+)_(?P<w>\d+)x(?P<h>\d+)_d(?P<depth>\d+)_spp(?P<spp>\d+)_s(?P<seed>\d+)\.pfm$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ROOT = Path(__file__).resolve().parent

DEFAULT_SUITES = {
    "smoke": [dict(name="smoke", spps=[128], seeds=[37], ladder=False)],
    "128": [dict(name="128spp", spps=[128], seeds=[37, 101, 202, 303], ladder=False)],
    "convergence": [dict(name="convergence", spps=[8, 32, 128, 512, 2048], seeds=[37, 101], ladder=True)],
}
DEFAULT_SUITES["all"] = DEFAULT_SUITES["128"] + DEFAULT_SUITES["convergence"]


class Invalid(Exception):
    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


# ------------------------------------------------------------------ io / metrics
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon_name(backend, scene, spp, seed, depth=DEPTH):
    return f"{backend}_{scene}_{W}x{H}_d{depth}_spp{spp}_s{seed}.pfm"


def read_pfm(path):
    """Strict reader: exact 640x480 little-endian 3-channel header, exact byte count, finite, non-negative."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise Invalid(f"{path}: unreadable: {e}")
    if not data.startswith(HEADER):
        raise Invalid(f"{path}: header {data[:24]!r} != {HEADER!r} (shape/format mismatch)")
    if len(data) != NBYTES:
        raise Invalid(f"{path}: {len(data)} bytes, expected {NBYTES} (truncated or padded)")
    a = np.frombuffer(data, "<f4", offset=len(HEADER)).reshape(H, W, 3)
    bad = int((~np.isfinite(a)).sum())
    if bad:
        raise Invalid(f"{path}: {bad} non-finite values")
    if (a < 0).any():
        raise Invalid(f"{path}: {int((a < 0).sum())} negative values (radiance must be >= 0)")
    return a.astype(np.float64), hashlib.sha256(data).hexdigest()


def l2(t, r):
    return math.sqrt(float(((t - r) ** 2).sum()) / float((r ** 2).sum()))


def signed_bias(t, r):
    """Global signed relative bias (sum(t-r)/sum(r)) for R, G, B and luminance."""
    d = (t - r).reshape(-1, 3).sum(0)
    s = r.reshape(-1, 3).sum(0)
    return [float(x) for x in d / s] + [float((d @ LUM) / (s @ LUM))]


def load_refs(root, manifest):
    refs = {}
    problems = []
    for scene in SCENES:
        R = {}
        for k in REFS:
            rel = manifest["refs"][k]["files"][scene]
            try:
                a, sha = read_pfm(root / rel)
            except Invalid as e:
                problems += e.problems
                continue
            if sha != manifest["files"][rel]["sha256"]:
                problems.append(f"{rel}: sha256 {sha[:16]} != manifest {manifest['files'][rel]['sha256'][:16]}")
            R[k] = a
        if len(R) == 2:
            if l2(R["A"], R["B"]) < 1e-3:
                problems.append(f"{scene}: references A and B are not independent (L2 {l2(R['A'], R['B']):.2e})")
            R["nr2"] = {k: float(((R["A"] - R["B"]) ** 2).sum() / 2 / (R[k] ** 2).sum()) for k in REFS}
            refs[scene] = R
    if problems:
        raise Invalid(problems)
    return refs


def frame_metrics(t, R):
    return {f"l2_{k}": l2(t, R[k]) for k in REFS} | {f"bias_{k}": signed_bias(t, R[k]) for k in REFS}


def fit_ladder(spps, l2s):
    """l2^2 = a/spp + b (relative least squares, as in the hires analysis); log-log slope over spp<=128."""
    x = 1 / np.array(spps, float)
    y = np.array(l2s) ** 2
    A = np.stack([x, np.ones_like(x)], 1) / y[:, None]
    (a, b), *_ = np.linalg.lstsq(A, np.ones_like(y), rcond=None)
    low = [i for i, s in enumerate(spps) if s <= 128]
    slope = float(np.polyfit(np.log([spps[i] for i in low]), np.log([l2s[i] for i in low]), 1)[0])
    return float(a), float(b), slope


def sig(x, n=5):
    return float(f"{x:.{n}g}")


# ------------------------------------------------------------------ manifest / bundle
def load_manifest(root):
    p = root / "manifest.json"
    if not p.exists():
        raise Invalid(f"{p}: manifest missing (run `stage` or copy manifest.json)")
    m = json.loads(p.read_text())
    if m.get("schema") != SCHEMA_M:
        raise Invalid(f"{p}: schema {m.get('schema')!r} != {SCHEMA_M!r}")
    return m


def verify_bundle(root, manifest, require_frames=False):
    """Returns (problems, notes). Scenes and refs are mandatory; frames/sources are optional unless require_frames."""
    problems, notes = [], []
    absent_frames = absent_other = 0
    for rel, meta in manifest["files"].items():
        p = root / rel
        if not p.exists():
            if meta["role"] in ("scene", "ref"):
                problems.append(f"{rel}: required {meta['role']} missing")
            else:
                absent_other += 1
            continue
        if p.stat().st_size != meta["bytes"] or sha256_file(p) != meta["sha256"]:
            problems.append(f"{rel}: size/sha256 differs from manifest")
    for f in manifest["frames"]:
        p = root / f["file"]
        if not p.exists():
            absent_frames += 1
            continue
        if sha256_file(p) != f["sha256"]:
            problems.append(f"{f['file']}: sha256 differs from manifest")
        else:
            try:
                read_pfm(p)
            except Invalid as e:
                problems += e.problems
    if absent_frames:
        (problems if require_frames else notes).append(f"{absent_frames}/{len(manifest['frames'])} bundled frames absent (light replay)")
    if absent_other:
        notes.append(f"{absent_other} optional source files absent")
    return problems, notes


def scene_hashes(root, manifest):
    return {s: sha256_file(root / manifest["scenes"][s]) for s in SCENES}


# ------------------------------------------------------------------ candidates
def parse_groups(manifest, suite):
    if suite not in manifest["suites"]:
        raise Invalid(f"unknown suite {suite!r}; manifest has {sorted(manifest['suites'])}")
    return manifest["suites"][suite]["groups"]


def required_keys(groups):
    return {(s, spp, seed) for g in groups for s in SCENES for spp in g["spps"] for seed in g["seeds"]}


def backend_exe_text(manifest, backend):
    b = manifest["backends"].get(backend)
    if not b:
        return "n/a"
    if b.get("exe_sha256"):
        return b["exe_sha256"]
    return f"UNRECORDED (inferred candidate {b.get('exe_sha256_candidate')}, not definitive: {b.get('exe_status')})"


def candidate_from_manifest(manifest, backend, root):
    frames = [f for f in manifest["frames"] if f["backend"] == backend]
    if not frames:
        raise Invalid(f"manifest has no bundled {backend} frames; pass --candidate DIR|candidate.json")
    entries = [dict(scene=f["scene"], spp=f["spp"], seed=f["seed"], depth=f["depth"], w=f["w"], h=f["h"],
                    path=root / f["file"], sha256=f["sha256"], argv=None, declared_name=Path(f["file"]).name) for f in frames]
    meta = dict(source="bundle-replay", backend=backend, exe_sha256=None, exe_text=backend_exe_text(manifest, backend),
                scene_sha256=None, candidate_file=None)
    return meta, entries


def candidate_from_file(cand_arg, backend):
    p = Path(cand_arg)
    p = p / "candidate.json" if p.is_dir() else p
    if not p.exists():
        raise Invalid(f"{p}: candidate.json not found")
    try:
        c = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise Invalid(f"{p}: bad JSON: {e}")
    prob = []
    if c.get("schema") != SCHEMA_C:
        prob.append(f"schema {c.get('schema')!r} != {SCHEMA_C!r}")
    if c.get("backend") != backend:
        prob.append(f"candidate backend {c.get('backend')!r} != --backend {backend!r}")
    if c.get("provenance_source") not in ("generated", "supplied"):
        prob.append("provenance_source must be 'generated' or 'supplied'")
    exe = (c.get("exe") or {}).get("sha256")
    if not isinstance(exe, str) or not HEX64.match(exe):
        prob.append("exe.sha256 missing or not 64 lowercase hex chars (binary provenance is required)")
    ss = c.get("scene_sha256")
    if not isinstance(ss, dict) or set(ss) != set(SCENES):
        prob.append("scene_sha256 must map room and offset")
    if not isinstance(c.get("frames"), list) or not c["frames"]:
        prob.append("frames list missing/empty")
    if prob:
        raise Invalid([f"{p}: {x}" for x in prob])
    entries = []
    for i, f in enumerate(c["frames"]):
        miss = [k for k in ("file", "scene", "w", "h", "spp", "depth", "seed", "sha256") if k not in f]
        if miss:
            prob.append(f"frames[{i}]: missing {miss}")
            continue
        rel = Path(f["file"])
        if rel.is_absolute() or ".." in rel.parts:
            prob.append(f"frames[{i}]: file path must be relative without '..': {f['file']}")
            continue
        path = (p.parent / rel).resolve()
        if p.parent.resolve() not in path.parents:
            prob.append(f"frames[{i}]: {f['file']} escapes candidate directory (symlink?)")
            continue
        entries.append(dict(scene=f["scene"], spp=f["spp"], seed=f["seed"], depth=f["depth"], w=f["w"], h=f["h"],
                            path=path, sha256=f["sha256"], argv=f.get("argv"), declared_name=rel.name))
    if prob:
        raise Invalid([f"{p}: {x}" for x in prob])
    meta = dict(source=c["provenance_source"], backend=backend, exe_sha256=exe, exe_text=exe + (" (" + c["exe"]["path"] + ")" if c["exe"].get("path") else ""),
                scene_sha256=ss, candidate_file=str(p), candidate_sha256=sha256_file(p), note=c.get("note"), host=c.get("host"))
    return meta, entries


def validate_candidate(manifest, root, meta, entries, groups, backend):
    """All strict provenance/shape/finite/seed/settings checks. Returns {key: {path, sha256, m, t}}-ready dict (frames
    loaded lazily by the caller) and notes. Raises Invalid with every problem found."""
    prob, notes = [], []
    need = required_keys(groups)
    if meta["scene_sha256"] is not None:
        actual = scene_hashes(root, manifest)
        for s in SCENES:
            if meta["scene_sha256"][s] != actual[s]:
                prob.append(f"scene {s}: candidate scene_sha256 {meta['scene_sha256'][s][:16]} != bundle {actual[s][:16]} (different scene rendered)")
    by_key, ignored = {}, 0
    for e in entries:
        if e["scene"] not in SCENES:
            prob.append(f"{e['declared_name']}: unknown scene {e['scene']!r}")
            continue
        if not all(isinstance(e[k], int) and not isinstance(e[k], bool) for k in ("spp", "seed", "depth", "w", "h")):
            prob.append(f"{e['declared_name']}: spp/seed/depth/w/h must be integers")
            continue
        m = NAME_RE.match(e["declared_name"])
        if m:  # canonical filename must agree with the declared metadata
            fm = dict(scene=m["scene"], w=int(m["w"]), h=int(m["h"]), depth=int(m["depth"]), spp=int(m["spp"]), seed=int(m["seed"]))
            for k, v in fm.items():
                if e[k] != v:
                    prob.append(f"{e['declared_name']}: filename says {k}={v} but metadata says {e[k]}")
            if m["backend"] != backend:
                prob.append(f"{e['declared_name']}: filename backend {m['backend']!r} != {backend!r}")
        if e["argv"] is not None:
            a = e["argv"]
            ok = isinstance(a, list) and len(a) >= 8 and [str(x) for x in a[-5:]] == [str(e["w"]), str(e["h"]), str(e["spp"]), str(e["depth"]), str(e["seed"])] \
                and Path(str(a[-7])).name == Path(manifest["scenes"][e["scene"]]).name
            if not ok:
                prob.append(f"{e['declared_name']}: argv {a!r} disagrees with scene/size/spp/depth/seed metadata")
        if (e["w"], e["h"], e["depth"]) != (W, H, DEPTH):
            ignored += 1
            notes.append(f"{e['declared_name']}: settings {e['w']}x{e['h']} d{e['depth']} do not match suite ({W}x{H} d{DEPTH}); ignored")
            continue
        k = (e["scene"], e["spp"], e["seed"])
        if k in by_key:
            prob.append(f"duplicate frame for scene={k[0]} spp={k[1]} seed={k[2]}")
            continue
        by_key[k] = e
    missing = sorted(need - set(by_key))
    for k in missing:
        have = sorted(s for (sc, sp, s) in by_key if sc == k[0] and sp == k[1])
        prob.append(f"missing frame scene={k[0]} spp={k[1]} seed={k[2]} (candidate seeds at that spp: {have})")
    extra = sorted(set(by_key) - need)
    if extra:
        notes.append(f"{len(extra)} candidate frame(s) outside this suite not scored")
    # file level checks only for frames the suite uses
    ref_hashes = {manifest["files"][manifest["refs"][r]["files"][s]]["sha256"]: f"ref {r}/{s}" for r in REFS for s in SCENES}
    other_hashes = {f["sha256"]: f["file"] for f in manifest["frames"] if f["backend"] != backend}
    seen = {}
    frames = {}
    for k in sorted(need & set(by_key)):
        e = by_key[k]
        if not HEX64.match(str(e["sha256"])):
            prob.append(f"{e['declared_name']}: declared sha256 malformed")
            continue
        if not e["path"].exists():
            prob.append(f"{e['path']}: frame file missing")
            continue
        try:
            t, sha = read_pfm(e["path"])
        except Invalid as x:
            prob += x.problems
            continue
        if sha != e["sha256"]:
            prob.append(f"{e['declared_name']}: sha256 {sha[:16]} != declared {e['sha256'][:16]} (tampered or stale provenance)")
            continue
        if sha in ref_hashes:
            prob.append(f"{e['declared_name']}: byte-identical to {ref_hashes[sha]} (reference leaked into candidate)")
            continue
        if sha in other_hashes:
            prob.append(f"{e['declared_name']}: byte-identical to bundled frame {other_hashes[sha]} of another backend (copied frame)")
            continue
        if sha in seen:
            prob.append(f"{e['declared_name']}: byte-identical to {seen[sha]} (same data under two scene/spp/seed labels)")
            continue
        seen[sha] = e["declared_name"]
        frames[k] = dict(path=str(e["path"]), sha256=sha, t=t)
    if prob:
        raise Invalid(prob)
    return frames, notes


# ------------------------------------------------------------------ gates
class Gates:
    def __init__(self):
        self.items, self.notes = [], []

    def add(self, gid, values, op, limit):
        values = [float(v) for v in values]
        worst = {"<=": max, ">=": min, ">": min}[op](values)
        ok = {"<=": worst <= limit, ">=": worst >= limit, ">": worst > limit}[op]
        self.items.append(dict(id=gid, op=op, limit=limit, worst=worst, values=values, ok=bool(ok)))

    @property
    def failed(self):
        return [g for g in self.items if not g["ok"]]


def evaluate(manifest, root, backend, groups, frames, refs, no_cross=False):
    G = Gates()
    gt = manifest["gates"]
    others = sorted(b for b in manifest["backends"] if b != backend)
    cross_used = 0
    mets = {}
    for k, f in frames.items():
        mets[k] = frame_metrics(f["t"], refs[k[0]])
    for g in groups:
        name = g["name"]
        for scene in SCENES:
            sg = gt["scenes"][scene]
            for spp in g["spps"]:
                keys = [(scene, spp, s) for s in g["seeds"]]
                pre = f"{name}/{scene}/spp{spp}"
                if spp == 128:
                    for r in REFS:
                        v = [mets[k][f"l2_{r}"] for k in keys]
                        G.add(f"{pre}/l2_vs_{r}<=hi", v, "<=", sg["l2_128_hi"])
                        G.add(f"{pre}/l2_vs_{r}>=lo", v, ">=", sg["l2_128_lo"])
                if spp >= 128:
                    for r in REFS:
                        G.add(f"{pre}/|bias|_vs_{r} per frame (R,G,B,lum)", [abs(x) for k in keys for x in mets[k][f"bias_{r}"]], "<=", gt["bias_frame_abs"])
                        if len(keys) >= 2:
                            mean = np.mean([mets[k][f"bias_{r}"] for k in keys], 0)
                            G.add(f"{pre}/|mean bias|_vs_{r} over {len(keys)} seeds", [abs(x) for x in mean], "<=", gt["bias_mean_abs"])
                if spp == 128 and not no_cross:
                    for ob in others:
                        vals = []
                        for k in keys:
                            fr = next((x for x in manifest["frames"] if x["backend"] == ob and (x["scene"], x["spp"], x["seed"]) == k), None)
                            if fr and (root / fr["file"]).exists():
                                o, sha = read_pfm(root / fr["file"])
                                if sha != fr["sha256"]:
                                    raise Invalid(f"{fr['file']}: sha256 differs from manifest")
                                vals.append(l2(frames[k]["t"], o))
                        if vals:
                            cross_used += len(vals)
                            G.add(f"{pre}/cross_l2 vs bundled {ob} (paired seeds)", vals, "<=", sg["cross_128_hi"])
            if g.get("ladder"):
                spps = sorted(g["spps"])
                for r in REFS:
                    per_seed = [[mets[(scene, sp, s)][f"l2_{r}"] for sp in spps] for s in g["seeds"]]
                    drops = [per_seed[i][j] - per_seed[i][j + 1] for i in range(len(per_seed)) for j in range(len(spps) - 1)]
                    G.add(f"{name}/{scene}/paired-seed monotone drop vs {r} (min l2[k]-l2[k+1] over seeds/steps)", drops, ">", 0.0)
                    mean = [float(np.mean([ps[j] for ps in per_seed])) for j in range(len(spps))]
                    a, b, slope = fit_ladder(spps, mean)
                    G.add(f"{name}/{scene}/fit_a(noise coeff) vs {r}", [a], "<=", sg["conv_a_max"])
                    G.add(f"{name}/{scene}/loglog_slope(spp<=128) vs {r}", [slope], "<=", gt["slope_max"])
                    G.add(f"{name}/{scene}/floor_total=sqrt(b) vs {r}", [math.sqrt(max(b, 0))], "<=", sg["conv_floor_total_max"])
                    G.add(f"{name}/{scene}/bias_floor=sqrt(b-noise_ref^2) vs {r}", [math.sqrt(max(b - refs[scene]["nr2"][r], 0))], "<=", gt["bias_floor_abs"])
    if no_cross:
        G.notes.append("cross-backend: DISABLED (--no-cross)")
    elif cross_used == 0:
        G.notes.append(f"cross-backend: SKIPPED (no bundled {'/'.join(others)} frames present for 128spp paired seeds)")
    return G, mets


def do_score(a, root=None, quiet=False):
    root = Path(a.bundle).resolve() if a.bundle else ROOT
    result = dict(status="invalid", backend=a.backend, suite=a.suite, bundle=str(root))
    try:
        manifest = load_manifest(root)
        result["manifest_sha256"] = sha256_file(root / "manifest.json")
        problems, notes = verify_bundle(root, manifest)
        if problems:
            raise Invalid(problems)
        groups = parse_groups(manifest, a.suite)
        refs = load_refs(root, manifest)
        meta, entries = (candidate_from_file(a.candidate, a.backend) if a.candidate else candidate_from_manifest(manifest, a.backend, root))
        result["provenance"] = {k: v for k, v in meta.items() if k != "scene_sha256"}
        frames, vnotes = validate_candidate(manifest, root, meta, entries, groups, a.backend)
        G, mets = evaluate(manifest, root, a.backend, groups, frames, refs, no_cross=a.no_cross)
        result.update(status="pass" if not G.failed else "gate_fail", gates=G.items, notes=notes + vnotes + G.notes,
                      frames={f"{k[0]}/spp{k[1]}/s{k[2]}": dict(sha256=f["sha256"], **mets[k]) for k, f in sorted(frames.items())})
        code = EXIT_OK if not G.failed else EXIT_GATE
    except Invalid as e:
        result.update(status="invalid", problems=e.problems)
        code = EXIT_INVALID
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1, default=str))
    print_report(result)
    return code


def print_report(r):
    p = print
    p(f"== regress score backend={r['backend']} suite={r['suite']} status={r['status'].upper()}")
    if "manifest_sha256" in r:
        p(f"   manifest.json sha256={r['manifest_sha256'][:16]}")
    pv = r.get("provenance")
    if pv:
        p(f"   provenance_source={pv['source']} exe_sha256={pv['exe_text']}")
        if pv.get("candidate_file"):
            p(f"   candidate={pv['candidate_file']} sha256={pv.get('candidate_sha256', '')[:16]}")
    if r["status"] == "invalid":
        for x in r["problems"]:
            p(f"   INVALID: {x}")
        return
    for g in r["gates"]:
        p(f"   [{'ok' if g['ok'] else 'FAIL'}] {g['id']}: worst={g['worst']:.6g} {g['op']} {g['limit']:.6g}")
    for n in r["notes"]:
        p(f"   note: {n}")
    p(f"   {len(r['gates'])} gates, {sum(1 for g in r['gates'] if not g['ok'])} failed -> {r['status'].upper()}")


# ------------------------------------------------------------------ generation
def suite_jobs(manifest, suite, backend):
    keys = sorted(required_keys(parse_groups(manifest, suite)), key=lambda k: (k[0], k[1], k[2]))
    return keys


def gen_commands(a, manifest, root):
    exe = Path(a.exe) if a.exe else root / TARGETS[a.backend]
    out = Path(a.out)
    cmds = []
    for scene, spp, seed in suite_jobs(manifest, a.suite, a.backend):
        dst = out / canon_name(a.backend, scene, spp, seed)
        cmds.append((dict(scene=scene, spp=spp, seed=seed, name=dst.name), [str(exe), str(root / manifest["scenes"][scene]), str(dst), str(W), str(H), str(spp), str(DEPTH), str(seed)]))
    return exe, cmds


def write_candidate(path, backend, source, exe_path, exe_sha, scene_sha, frames, note=None, overwrite=False):
    """Writes the provenance JSON directly at `path` (never touches any other file). Frame `file` entries are relative to path's directory."""
    p = Path(path)
    if p.exists() and not overwrite:
        raise Invalid(f"{p}: exists (use --overwrite)")
    c = dict(schema=SCHEMA_C, backend=backend, provenance_source=source, exe=dict(path=str(exe_path) if exe_path else None, sha256=exe_sha),
             scene_sha256=scene_sha, host=dict(platform=platform.platform(), machine=platform.machine()),
             created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), frames=frames)
    if note:
        c["note"] = note
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(c, indent=1))
    return p


def do_gen(a):
    root = Path(a.bundle).resolve() if a.bundle else ROOT
    try:
        manifest = load_manifest(root)
        problems, _ = verify_bundle(root, manifest)
        if problems:
            raise Invalid(problems)
        exe, cmds = gen_commands(a, manifest, root)
    except Invalid as e:
        for x in e.problems:
            print("INVALID:", x)
        return EXIT_INVALID
    out = Path(a.out)
    if a.dry_run:
        print(f"DRY-RUN gen backend={a.backend} suite={a.suite}: {len(cmds)} commands, nothing executed, nothing written")
        for _, c in cmds:
            print("  " + shlex.join(c))
        print(f"  then write {out / 'candidate.json'} (exe sha256 of {exe} recorded at run time)")
        return EXIT_OK
    if not exe.exists():
        print(f"INVALID: executable {exe} not found (build it with `build --backend {a.backend}`)")
        return EXIT_INVALID
    if (out / "candidate.json").exists() and not a.overwrite:
        print(f"INVALID: {out / 'candidate.json'} exists (use --overwrite)")
        return EXIT_INVALID
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for info, c in cmds:
        r = subprocess.run(c, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"GENERATION FAILED rc={r.returncode}: {shlex.join(c)}\n{r.stderr}")
            return EXIT_GENFAIL
        try:
            _, sha = read_pfm(c[2])
        except Invalid as e:
            print("INVALID output:", e)
            return EXIT_INVALID
        frames.append(dict(file=info["name"], scene=info["scene"], w=W, h=H, spp=info["spp"], depth=DEPTH, seed=info["seed"], sha256=sha, argv=c))
    p = write_candidate(out / "candidate.json", a.backend, "generated", exe, sha256_file(exe), scene_hashes(root, manifest), frames, overwrite=a.overwrite)
    print(f"generated {len(frames)} frames; provenance {p}")
    return EXIT_OK


def do_register(a):
    root = Path(a.bundle).resolve() if a.bundle else ROOT
    try:
        manifest = load_manifest(root)
        exe_sha, exe_path = a.exe_sha256, None
        if a.exe:
            exe_path = a.exe
            exe_sha = sha256_file(a.exe)
        if not exe_sha or not HEX64.match(exe_sha):
            raise Invalid("--exe PATH or --exe-sha256 <64 lowercase hex> is required (binary provenance must be supplied explicitly)")
        d = Path(a.frames_dir)
        todo = []
        for spec in a.frame or []:
            m = re.match(r"^(\w+):(\d+):(\d+)=(.+)$", spec)
            if not m:
                raise Invalid(f"--frame {spec!r}: expected scene:spp:seed=path")
            todo.append((m[1], int(m[2]), int(m[3]), Path(m[4])))
        if a.pattern:
            for sc in a.scenes.split(","):
                for spp in map(int, a.spp.split(",")):
                    for seed in map(int, a.seeds.split(",")):
                        todo.append((sc, spp, seed, d / a.pattern.format(backend=a.backend, scene=sc, spp=spp, seed=seed, w=W, h=H, depth=DEPTH)))
        if not todo:
            raise Invalid("nothing to register: give --pattern with --spp/--seeds and/or --frame")
        out = Path(a.out) if a.out else d / "candidate.json"
        base = d.resolve()
        out_dir = out.parent.resolve()
        if out_dir != base and base not in out_dir.parents:
            raise Invalid(f"--out {out} must be inside --frames-dir {d} (frame paths are stored relative to the JSON's directory)")
        frames = []
        for sc, spp, seed, p in todo:
            if not p.exists():
                raise Invalid(f"{p}: missing")
            try:
                rel = p.resolve().relative_to(out_dir)  # relative to the JSON's own directory, which is how score resolves it
            except ValueError:
                raise Invalid(f"{p}: must live under the output JSON's directory {out_dir}")
            frames.append(dict(file=rel.as_posix(), scene=sc, w=W, h=H, spp=spp, depth=DEPTH, seed=seed, sha256=sha256_file(p)))
        write_candidate(out, a.backend, "supplied", exe_path, exe_sha, scene_hashes(root, manifest), frames, note=a.note, overwrite=a.overwrite)
        print(f"registered {len(frames)} frames (provenance_source=supplied) -> {out}")
        return EXIT_OK
    except Invalid as e:
        for x in e.problems:
            print("INVALID:", x)
        return EXIT_INVALID


def do_build(a):
    root = Path(a.bundle).resolve() if a.bundle else ROOT
    cmd = ["make", "-C", str(root), TARGETS[a.backend]]
    if a.dry_run:
        print("DRY-RUN build: " + shlex.join(cmd))
        return EXIT_OK
    if not (root / "Makefile").exists():
        print("INVALID: Makefile/src not present in this (light) bundle; build from the repository instead")
        return EXIT_INVALID
    return subprocess.run(cmd).returncode


def do_run(a):
    code = do_gen(a)
    if a.dry_run:
        print("  then: " + shlex.join([sys.executable, str(Path(__file__).resolve()), "score", "--backend", a.backend, "--candidate", str(Path(a.out) / "candidate.json"), "--suite", a.suite]))
        return code
    if code:
        return code
    a.candidate = str(Path(a.out) / "candidate.json")
    return do_score(a)


def do_verify(a):
    root = Path(a.bundle).resolve() if a.bundle else ROOT
    try:
        manifest = load_manifest(root)
    except Invalid as e:
        print("INVALID:", e)
        return EXIT_INVALID
    problems, notes = verify_bundle(root, manifest, require_frames=a.require_frames)
    try:
        load_refs(root, manifest)
    except Invalid as e:
        problems += e.problems
    for n in notes:
        print("note:", n)
    for p in problems:
        print("INVALID:", p)
    print(f"verify: {'FAIL' if problems else 'ok'} (manifest sha256 {sha256_file(root / 'manifest.json')[:16]})")
    return EXIT_INVALID if problems else EXIT_OK


# ------------------------------------------------------------------ stage
def do_stage(a):
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    import csv
    out.mkdir(parents=True, exist_ok=True)
    files = {}

    def put(rel, role, srcrel=None):
        s = src / (srcrel or rel)
        d = out / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists() or sha256_file(d) != sha256_file(s):
            shutil.copyfile(s, d)
        files[rel] = dict(role=role, bytes=d.stat().st_size, sha256=sha256_file(d))

    for s in SCENES:
        put(f"build/{s}.br", "scene")
    refs = {}
    logtxt = (src / "logs/cycles_A.log").read_text()
    blender = re.search(r"Blender [\d.]+ \(hash \w+ built [\d-]+ [\d:]+\)", logtxt)[0]
    refs_meta = dict(A=1001, B=2002)
    for k in REFS:
        refs[k] = dict(files={}, seed=refs_meta[k], spp=2048, renderer=f"Cycles CPU, {blender}",
                       settings="ref_hires.py: box filter, Blender default filter_width, max_bounces=diffuse_bounces=3, no denoise/adaptive, black world",
                       generator_sha256=sha256_file(src / "tools/ref_hires.py"), exr_sha256={}, blend_sha256={})
        for s in SCENES:
            rel = f"ref/{k}/{s}_{k}.pfm"
            put(rel, "ref")
            refs[k]["files"][s] = rel
            refs[k]["exr_sha256"][s] = sha256_file(src / f"ref/{k}/{s}_{k}.exr")
            refs[k]["blend_sha256"][s] = sha256_file(src / f"ref/{k}/{s}_{k}.blend")
    put("Makefile", "source", "inputs/Makefile")
    inputs = src / "inputs"
    for path in sorted((inputs / "src").rglob("*")):
        if not path.is_symlink() and path.is_file():
            rel = path.relative_to(inputs).as_posix()
            put(rel, "source", f"inputs/{rel}")
    # frames
    rows = {}
    for be in ("cpu", "cuda"):
        for r in csv.DictReader(open(src / f"logs/{be}_frames.csv")):
            rows[(be, r["scene"], int(r["spp"]), int(r["depth"]), int(r["seed"]))] = r
    want = [("cuda", sc, spp, seed) for g in DEFAULT_SUITES["all"] for sc in SCENES for spp in g["spps"] for seed in g["seeds"]]
    want += [("cpu", sc, spp, seed) for g in DEFAULT_SUITES["128"] for sc in SCENES for spp in g["spps"] for seed in g["seeds"]]
    frames = []
    for be, sc, spp, seed in sorted(set(want)):
        name = canon_name(be, sc, spp, seed)
        rel = f"frames/{be}/{name}"
        s = src / rel
        r = rows[(be, sc, spp, DEPTH, seed)]
        sha = sha256_file(s)
        if not sha.startswith(r["sha256_16"]):
            sys.exit(f"stage: {rel} sha256 {sha[:16]} != generation log {r['sha256_16']}")
        read_pfm(s)
        d = out / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists() or sha256_file(d) != sha:
            shutil.copyfile(s, d)
        frames.append(dict(file=rel, backend=be, scene=sc, w=W, h=H, spp=spp, depth=DEPTH, seed=seed, sha256=sha, bytes=NBYTES, gen_log=f"logs/{be}_frames.csv", gen_log_sha256_16=r["sha256_16"]))
    bh = {l.split()[1]: l.split()[0] for l in (src / "logs/binary_hashes.txt").read_text().splitlines()}
    backends = dict(
        cpu=dict(exe="build/br", exe_sha256=None, exe_sha256_candidate=bh["build/br"],
                 exe_status="not recorded by the generation run; candidate = hash of build/br in logs/binary_hashes.txt (single binary, built 14:49 before frames)"),
        cuda=dict(exe="build/br-cuda", exe_sha256=None, exe_sha256_candidate=sha256_file(src / "build/br-cuda"),
                  exe_status="not recorded by the generation run; candidate inferred from build/br-cuda mtime (14:50:22) preceding the first frame (14:51:11). "
                             "nvcc rebuilds of identical source gave different hashes (b55d.., e2c0..), so the build is not bit-reproducible"))
    manifest = dict(schema=SCHEMA_M, image=dict(w=W, h=H, depth=DEPTH, header=HEADER.decode()),
                    scenes={s: f"build/{s}.br" for s in SCENES}, refs=refs, files=files, frames=frames, backends=backends,
                    suites={k: dict(groups=v) for k, v in DEFAULT_SUITES.items()}, gates={})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    # calibrate gates from the bundled frames with the same code paths score uses
    manifest["gates"] = calibrate(out, manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    if a.refs_tar:
        write_refs_tar(out, manifest, Path(a.refs_tar))
    print(f"staged {len(files)} files + {len(frames)} frames into {out}; manifest sha256 {sha256_file(out / 'manifest.json')[:16]}")
    return EXIT_OK


def calibrate(root, manifest):
    refs = load_refs(root, manifest)
    gates = dict(scenes={}, observed={}, bias_frame_abs=1e-3, bias_mean_abs=3e-4, bias_floor_abs=1e-3, slope_max=-0.45)
    for scene in SCENES:
        l2s, cross, bias = [], [], []
        by = {}
        for f in manifest["frames"]:
            if f["scene"] == scene and f["spp"] == 128:
                t, _ = read_pfm(root / f["file"])
                by[(f["backend"], f["seed"])] = t
                m = frame_metrics(t, refs[scene])
                l2s += [m["l2_A"], m["l2_B"]]
                bias += [abs(x) for k in REFS for x in m[f"bias_{k}"]]
        for s in {k[1] for k in by}:
            if ("cpu", s) in by and ("cuda", s) in by:
                cross.append(l2(by[("cuda", s)], by[("cpu", s)]))
        conv = [g for g in manifest["suites"]["convergence"]["groups"]][0]
        fits = []
        for r in REFS:
            per = []
            for sp in sorted(conv["spps"]):
                v = []
                for s in conv["seeds"]:
                    fr = next(x for x in manifest["frames"] if (x["backend"], x["scene"], x["spp"], x["seed"]) == ("cuda", scene, sp, s))
                    v.append(l2(read_pfm(root / fr["file"])[0], refs[scene][r]))
                per.append(float(np.mean(v)))
            a_, b_, sl = fit_ladder(sorted(conv["spps"]), per)
            fits.append((a_, math.sqrt(max(b_, 0)), sl, math.sqrt(max(b_ - refs[scene]["nr2"][r], 0))))
        gates["scenes"][scene] = dict(l2_128_hi=sig(max(l2s) * 1.01), l2_128_lo=sig(min(l2s) * 0.95), cross_128_hi=sig(max(cross) * 1.02),
                                      conv_a_max=sig(max(f[0] for f in fits) * 1.15), conv_floor_total_max=sig(max(f[1] for f in fits) * 1.15))
        gates["observed"][scene] = dict(l2_128_min=min(l2s), l2_128_max=max(l2s), cross_128_max=max(cross), bias_frame_abs_max=max(bias),
                                        conv_fit_a=[f[0] for f in fits], conv_floor_total=[f[1] for f in fits], conv_slope=[f[2] for f in fits], conv_bias_floor=[f[3] for f in fits])
    gates["policy"] = ("regression gates, not proofs of accuracy: l2_128_hi=1.01*max observed cpu+cuda 128spp L2 (vs A and B); l2_128_lo=0.95*min observed "
                       "(guards reference leakage/mislabelled spp); cross_128_hi=1.02*max observed cpu-vs-cuda paired-seed L2; conv_a_max/conv_floor_total_max=1.15*observed cuda fit; "
                       "bias/slope limits are fixed round numbers with observed values listed under 'observed'.")
    return gates


def write_refs_tar(root, manifest, dest):
    names = sorted([manifest["scenes"][s] for s in SCENES] + [manifest["refs"][k]["files"][s] for k in REFS for s in SCENES])
    with tarfile.open(dest, "w") as t:
        for n in names:
            ti = t.gettarinfo(str(root / n), arcname=n)
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname, ti.mode = 0, 0, 0, "", "", 0o644
            with open(root / n, "rb") as f:
                t.addfile(ti, f)
    print(f"refs.tar {dest} sha256 {sha256_file(dest)} ({len(names)} files)")


# ------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", help="bundle root (default: directory of regress.py)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, gen=False):
        p.add_argument("--backend", required=True, choices=sorted(TARGETS))
        p.add_argument("--suite", default="128", choices=sorted(DEFAULT_SUITES))
        p.add_argument("--json", help="write full result JSON here")
        p.add_argument("--no-cross", action="store_true", help="skip cross-backend paired-seed comparison")
        if gen:
            p.add_argument("--exe", help="production CLI (default: <bundle>/build/br[-cuda|-metal])")
            p.add_argument("--out", required=True, help="output directory for frames + candidate.json")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("stage"); p.add_argument("--src", required=True); p.add_argument("--out", required=True); p.add_argument("--refs-tar")
    sub.add_parser("verify").add_argument("--require-frames", action="store_true")
    p = sub.add_parser("build"); p.add_argument("--backend", required=True, choices=sorted(TARGETS)); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("gen"); common(p, True)
    p = sub.add_parser("run"); common(p, True)
    p = sub.add_parser("score"); common(p); p.add_argument("--candidate", help="DIR or candidate.json (default: replay bundled frames of --backend)")
    p = sub.add_parser("register")
    p.add_argument("--backend", required=True, choices=sorted(TARGETS)); p.add_argument("--frames-dir", required=True)
    p.add_argument("--pattern", help="e.g. 'metal_{scene}_640x480_d4_spp{spp}_s{seed}.pfm' ({backend} {scene} {spp} {seed} {w} {h} {depth})")
    p.add_argument("--scenes", default="room,offset"); p.add_argument("--spp", default="128"); p.add_argument("--seeds", default="37")
    p.add_argument("--frame", action="append", help="scene:spp:seed=path (repeatable)")
    p.add_argument("--exe"); p.add_argument("--exe-sha256"); p.add_argument("--note")
    p.add_argument("--out", help="provenance JSON path, must be inside --frames-dir (default <frames-dir>/candidate.json); never overwrites unless --overwrite")
    p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    return {"stage": do_stage, "verify": do_verify, "build": do_build, "gen": do_gen, "run": do_run, "score": lambda a: do_score(a),
            "register": do_register}[a.cmd](a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Invalid as e:
        print("INVALID:", e)
        sys.exit(EXIT_INVALID)
