#!/usr/bin/env python3
"""Dense-scene visibility regression: paired production `linear` vs candidate `auto` / `forced` frames against Cycles A/B.

Self-contained (python3 + numpy). Never renders; scores raw linear 640x480 PFMs you already produced (cpu, cuda or metal).

  dense_check.py --scene dense.br --ref-a A.pfm --ref-b B.pfm \\
      --set cuda=linear:L.pfm,auto:A.pfm,forced:F.pfm  [--set metal=linear:...,auto:...,forced:...] \\
      [--stderr cuda:linear=log.txt ...] [--cmd "cuda:linear=BR_DENSE=linear build/br-cuda dense.br L.pfm 640 480 4 4 37" ...] \\
      [--json out.json]

Two tiers. HARD (always enforced): input/log validity (exit 3) and paired byte identity (exit 1).
EXPLORATORY (reported as OUTLIERS for investigation, exit 0, enforced only with --enforce-noise-gates): the Cycles noise diagnostics.
Exit codes: 0 pass or pass_with_outliers, 1 identity failure (or outlier with --enforce-noise-gates), 2 usage, 3 invalid input.
  scene   : strict .br parse (same record grammar as the production loaders), tri-record count > 96 (--min-tris),
            non-degenerate count (what CPU prints as `tris N`) vs record count (what GPU prints as `triangles=N`),
            degenerate triangles rejected unless --allow-degenerate, every tri's material defined, >= 1 point light.
  files   : sha256 of every input; exact 640x480 little-endian PFM header + byte count; finite; non-negative;
            A != B (independent: different declared seeds, differing bytes, L2(A,B) >= --min-ab-l2);
            no frame byte-identical to a reference; paired files must be distinct files; linear frames of different sets distinct.
  pairs   : strict three-way by default; a metal* set may instead be linear+auto only when declared --forced-unavailable LABEL (and the
            scene has >= --auto-min-tris, default 128, triangles so auto picks the dense path itself); the report then states
            "forced: UNAVAILABLE" and no forced file is ever substituted. auto / forced must be byte-identical to linear. Otherwise reports differing pixels, max abs / rel error and its
            location, bounding box and a tile map of the differences.
  cycles  : (diagnostic tier) each frame vs mean(A,B): global relative L2 (banded by a noise model), signed RGB+luminance bias as a z-score
            against the model's standard deviation, and per-tile (default 32 px) signed-sum z / sum-of-squares ratio to catch
            localized mismatches that the global numbers hide.
Noise model: Var[t - mean(A,B)] per pixel/channel = F * (ref_spp/test_spp) * s + s/2 + eps, s = (A-B)^2/2 (unbiased one-ref variance),
F = production-vs-Cycles per-sample variance inflation. F was ~3.4 (room) / ~3.7 (offset) on existing 8-128 spp CUDA frames; default 4.
Defaults for the gates (bias z 5, tile z 10, tile ratio 60) were calibrated at 8-128 spp, not at 4 spp: the report prints the observed
maxima so they can be retuned with flags. Settings (spp/depth/seed) are asserted by flags (PFM files carry no metadata); pass --cmd
to have the recorded command line cross-checked against them.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shlex
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.stderr.write("dense_check.py needs numpy (pip install numpy)\n")
    sys.exit(2)

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
W, H = 640, 480
HEADER = b"PF\n%d %d\n-1.0\n" % (W, H)
NBYTES = len(HEADER) + W * H * 12
LUM = np.array([.2126, .7152, .0722])
ROLES = ("linear", "auto", "forced")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


CALIBRATED = dict(noise_factor=4.0, l2_slack=1.5, l2_floor=0.25, bias_z=5.0, tile=32, tile_z=10.0, tile_ratio=60.0)


class Invalid(Exception):
    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_pfm(path):
    """Strict: exact header, exact byte count, finite, non-negative. Returns (float32 HxWx3, sha256)."""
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
        raise Invalid(f"{path}: {int((a < 0).sum())} negative values")
    return a, hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ scene
def parse_scene(path, min_tris, allow_degenerate):
    """Same record grammar as the renderer. Returns counts; raises Invalid on anything the production loaders reject
    or that would make the triangle count ambiguous."""
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise Invalid(f"{path}: unreadable scene: {e}")
    prob, mats, used = [], {}, set()
    records = nondeg = lights = 0
    degenerate = []
    cam = False
    seen_limits = False
    for ln, raw in enumerate(text.splitlines(), 1):
        tok = raw.split("#", 1)[0].split()
        if not tok:
            continue
        k = tok[0]

        def nums(first, n):
            if len(tok) != first + n:
                prob.append(f"line {ln}: {k} needs {first + n - 1} fields, has {len(tok) - 1}")
                return None
            try:
                v = [float(x) for x in tok[first:]]
            except ValueError:
                prob.append(f"line {ln}: malformed number in {k}")
                return None
            if not all(math.isfinite(x) for x in v):
                prob.append(f"line {ln}: non-finite number in {k}")
                return None
            return v

        if k == "camera" and not cam:
            cam = True
            v = nums(1, 10)
            if v and not (0 < v[9] < 180):
                prob.append(f"line {ln}: fov {v[9]} outside (0,180)")
        elif k == "surface_bounces":
            if seen_limits or len(tok) != 4 or not all(
                    re.fullmatch(r"0*[0-9]{1,4}", n) and int(n[-4:]) <= 1024 for n in tok[1:]):
                prob.append(f"line {ln}: invalid surface bounce limits")
            seen_limits = True
        elif k == "world":
            v = nums(1, 3)
            if v and min(v) < 0:
                prob.append(f"line {ln}: negative background")
        elif k == "mat":
            v = nums(2, 3) if len(tok) > 1 else None
            if v is None:
                continue
            if tok[1] in mats or min(v) < 0 or max(v) > 1:
                prob.append(f"line {ln}: invalid material {tok[1]} (duplicate or albedo outside [0,1])")
            mats[tok[1]] = v
        elif k == "tri":
            if len(tok) == 21 and tok[11] == "n":
                ns = nums(12, 9)
                if ns and any(not any(ns[i:i+3]) for i in (0, 3, 6)):
                    prob.append(f"line {ln}: zero corner normal")
                tok = tok[:11]
            v = nums(2, 9) if len(tok) > 1 else None
            if v is None:
                continue
            if tok[1] not in mats:
                prob.append(f"line {ln}: unknown material {tok[1]}")
                continue
            used.add(tok[1])
            records += 1
            a, b, c = v[0:3], v[3:6], v[6:9]
            e1 = [b[i] - a[i] for i in range(3)]
            e2 = [c[i] - a[i] for i in range(3)]
            cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]
            if sum(x * x for x in cr) > 0:
                nondeg += 1
            else:
                degenerate.append(ln)
        elif k == "point":
            v = nums(1, 6)
            if v and min(v[3:]) < 0:
                prob.append(f"line {ln}: negative light intensity")
            lights += 1
        else:
            prob.append(f"line {ln}: unknown record {k!r}")
    if not cam:
        prob.append("missing camera")
    if lights < 1:
        prob.append("no point light (image would be black)")
    if records < min_tris:
        prob.append(f"{records} tri records, need >= {min_tris} (dense scene must have > {min_tris - 1})")
    if nondeg < min_tris and records >= min_tris:
        prob.append(f"only {nondeg} non-degenerate triangles, need >= {min_tris}")
    if degenerate and not allow_degenerate:
        prob.append(f"{len(degenerate)} degenerate (zero-area) triangles at lines {degenerate[:8]}: CPU drops them (prints tris {nondeg}) "
                    f"but GPU keeps them (prints triangles={records}); fix the scene or pass --allow-degenerate")
    if prob:
        raise Invalid([f"{path}: {x}" for x in prob])
    return dict(path=str(path), sha256=sha256_file(path), tri_records=records, tri_nondegenerate=nondeg, degenerate_lines=degenerate,
                materials=len(mats), materials_used=len(used), lights=lights)


def stderr_count(text, scene):
    """cpu br prints `tris N` (non-degenerate), device CLIs print `triangles=N` (all records). Returns (style, n, expected)."""
    m = re.search(r"\btris (\d+) lights (\d+)", text)
    if m:
        return "CPU", int(m[1]), scene["tri_nondegenerate"]
    m = re.search(r"\btriangles=(\d+)", text)
    if m:
        return "GPU", int(m[1]), scene["tri_records"]
    return None, None, None


# ------------------------------------------------------------------ statistics
def tsum(x, t):
    return x.reshape(H // t, t, W // t, t, -1).sum((1, 3))


class Model:
    def __init__(self, A, B, ref_spp, test_spp, F):
        A, B = A.astype(np.float64), B.astype(np.float64)
        self.r = (A + B) / 2
        s = (A - B) ** 2 / 2
        eps = (1e-3 * self.r.mean()) ** 2
        self.var = F * (ref_spp / test_spp) * s + s / 2 + eps
        self.sumr = self.r.reshape(-1, 3).sum(0)
        if not (self.sumr > 0).all():
            raise Invalid(f"reference mean has an all-zero channel: sums {self.sumr.tolist()}")
        self.sumr2 = float((self.r ** 2).sum())
        self.sumrY = float(self.sumr @ LUM)
        self.sumvar = self.var.reshape(-1, 3).sum(0)
        self.l2_noise = math.sqrt(float(self.var.sum()) / self.sumr2)


def frame_stats(t32, M, a):
    t = t32.astype(np.float64)
    d = t - M.r
    out = {}
    out["l2"] = math.sqrt(float((d ** 2).sum()) / M.sumr2)
    out["l2_expected_noise"] = M.l2_noise
    out["l2_over_noise"] = out["l2"] / M.l2_noise
    ds = d.reshape(-1, 3).sum(0)
    bias = list(ds / M.sumr) + [float((ds @ LUM) / M.sumrY)]
    sd = list(np.sqrt(M.sumvar) / M.sumr) + [math.sqrt(float((M.sumvar * LUM ** 2).sum())) / M.sumrY]
    out["bias_rgby"] = [float(x) for x in bias]
    out["bias_sd_model"] = [float(x) for x in sd]
    out["bias_z_rgby"] = [float(b / s) for b, s in zip(bias, sd)]
    T = a.tile
    dt, vt, rt = tsum(d, T), tsum(M.var, T), tsum(M.r, T)
    z = dt / np.sqrt(vt)
    ratio = tsum(d ** 2, T).sum(-1) / vt.sum(-1)
    zmax = np.abs(z).max(-1)
    score = np.maximum(zmax / a.tile_z, ratio / a.tile_ratio)
    flagged = score > 1.0
    order = np.argsort(-score, axis=None)[: a.top]
    worst = []
    for idx in order:
        ty, tx = divmod(int(idx), W // T)
        worst.append(dict(tile=[tx, ty], bbox_xyxy=[tx * T, ty * T, (tx + 1) * T, (ty + 1) * T], z_rgb=[float(x) for x in z[ty, tx]],
                          sumsq_ratio=float(ratio[ty, tx]), rel_signed_dev=float(dt[ty, tx].sum() / rt[ty, tx].sum()) if rt[ty, tx].sum() > 0 else None,
                          flagged=bool(flagged[ty, tx])))
    out["tiles"] = dict(size=T, n=int(score.size), max_abs_z=float(zmax.max()), max_sumsq_ratio=float(ratio.max()),
                        flagged=int(flagged.sum()), worst=worst)
    return out


def identity(lin, other, T, top):
    """Bit-level comparison of two float32 frames."""
    neq = (lin.view(np.uint32) != other.view(np.uint32))
    pix = neq.any(-1)
    n = int(pix.sum())
    res = dict(differing_pixels=n, differing_values=int(neq.sum()))
    if n == 0:
        res.update(max_abs_err=0.0, max_rel_err=0.0)
        return res
    d = np.abs(lin.astype(np.float64) - other.astype(np.float64))
    i = np.unravel_index(int(d.argmax()), d.shape)
    rel = d / np.maximum(np.abs(lin.astype(np.float64)), 1e-8)
    ys, xs = np.nonzero(pix)
    res.update(max_abs_err=float(d.max()), max_abs_at=dict(x=int(i[1]), y=int(i[0]), channel="RGB"[i[2]], linear=float(lin[i]), other=float(other[i])),
               max_rel_err=float(rel.max()), rel_l2_of_diff=math.sqrt(float((d ** 2).sum()) / float((lin.astype(np.float64) ** 2).sum())),
               bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
    cnt = tsum(pix[..., None].astype(np.int64), T)[..., 0]
    mx = d.max(-1).reshape(H // T, T, W // T, T).max((1, 3))
    order = np.argsort(-cnt, axis=None)[:top]
    res["diff_tiles"] = [dict(tile=[int(k % (W // T)), int(k // (W // T))], differing_pixels=int(cnt.flat[k]), max_abs_err=float(mx.flat[k]))
                         for k in order if cnt.flat[k] > 0]
    res["tiles_with_differences"] = int((cnt > 0).sum())
    return res


class Gates:
    def __init__(self):
        self.items = []

    def add(self, gid, value, op, limit):
        value = float(value)
        ok = {"<=": value <= limit, ">=": value >= limit}[op]
        self.items.append(dict(id=gid, value=value, op=op, limit=limit, ok=bool(ok)))

    @property
    def failed(self):
        return [g for g in self.items if not g["ok"]]


# ------------------------------------------------------------------ inputs
def parse_sets(specs, forced_unavailable=()):
    """Strict three-way (linear+auto+forced) by default. A set may be two-file (linear+auto) only when its label is listed in
    --forced-unavailable AND starts with 'metal' (the Metal build has no forced knob). A forced file is never invented."""
    sets = {}
    prob = []
    fu = set(forced_unavailable or ())
    for s in specs or []:
        m = re.match(r"^([A-Za-z0-9_.-]+)=(.+)$", s)
        if not m:
            prob.append(f"--set {s!r}: expected LABEL=linear:PATH,auto:PATH[,forced:PATH]")
            continue
        label, roles = m[1], {}
        if label in sets:
            prob.append(f"--set label {label!r} given twice")
            continue
        for part in m[2].split(","):
            r, _, p = part.partition(":")
            if r not in ROLES or not p or r in roles:
                prob.append(f"--set {label}: bad or duplicate role in {part!r} (roles: {ROLES})")
                continue
            roles[r] = p
        if label in fu:
            if not label.lower().startswith("metal"):
                prob.append(f"--set {label}: --forced-unavailable is only accepted for metal* labels; cuda/cpu sets are strict three-way")
            if "forced" in roles:
                prob.append(f"--set {label}: declared --forced-unavailable but a forced file was supplied (contradiction)")
            if not {"linear", "auto"} <= set(roles):
                prob.append(f"--set {label}: two-file set needs linear and auto")
        else:
            missing = [r for r in ROLES if r not in roles]
            if missing:
                prob.append(f"--set {label}: missing {missing}; strict three-way linear+auto+forced required "
                            f"(Metal two-file sets must be declared with --forced-unavailable {label})")
        sets[label] = roles
    for l in fu - set(sets):
        prob.append(f"--forced-unavailable {l}: no such --set")
    if not sets:
        prob.append("at least one --set is required")
    if prob:
        raise Invalid(prob)
    return sets


def parse_kv(specs, what, sets):
    out = {}
    for s in specs or []:
        m = re.match(r"^([A-Za-z0-9_.-]+):(linear|auto|forced)=(.*)$", s, re.S)
        if not m or m[1] not in sets or m[2] not in sets[m[1]]:
            raise Invalid(f"--{what} {s!r}: expected LABEL:ROLE=VALUE for a frame given in --set")
        out[(m[1], m[2])] = m[3]
    return out


def check_cmd(cmd, label, role, frame_path, scene_path, a):
    toks = shlex.split(cmd)
    env = {}
    while toks and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[0]):
        k, _, v = toks.pop(0).partition("=")
        env[k] = v
    prob = []
    if len(toks) not in (8, 9):
        return env, [f"{label}:{role}: --cmd needs `exe scene out W H spp depth seed [threads]`, got {len(toks)} tokens"]
    exe, sc, out, w, h, spp, depth, seed = toks[:8]
    if Path(sc).name != Path(scene_path).name:
        prob.append(f"scene {Path(sc).name} != --scene {Path(scene_path).name}")
    if Path(out).name != Path(frame_path).name:
        prob.append(f"output {Path(out).name} != frame {Path(frame_path).name}")
    for nm, got, want in (("width", w, W), ("height", h, H), ("spp", spp, a.test_spp), ("depth", depth, a.depth), ("seed", seed, a.seed)):
        if got != str(want):
            prob.append(f"{nm} {got} != asserted {want}")
    return dict(env=env, exe=exe), [f"{label}:{role}: --cmd {x}" for x in prob]


def run(a):
    res = dict(status="invalid")
    prob = []
    scene = parse_scene(a.scene, a.min_tris, a.allow_degenerate)
    res["scene"] = scene
    if a.expect_tris is not None and scene["tri_records"] != a.expect_tris:
        raise Invalid(f"scene has {scene['tri_records']} tri records, --expect-tris {a.expect_tris}")
    if 640 % a.tile or 480 % a.tile or a.tile < 8:
        raise Invalid(f"--tile {a.tile} must divide 640 and 480 (e.g. 16, 32, 40, 64)")
    seeds = [x for x in a.ref_seeds.split(",")]
    if len(seeds) != 2 or seeds[0] == seeds[1] or not all(x.isdigit() for x in seeds):
        raise Invalid(f"--ref-seeds {a.ref_seeds!r}: need two distinct integer seeds for A and B")
    sets = parse_sets(a.set, a.forced_unavailable)
    scene_dense_tris = min(scene["tri_records"], scene["tri_nondegenerate"])
    for label in a.forced_unavailable or []:
        if scene_dense_tris < a.auto_min_tris:
            raise Invalid(f"--set {label}: forced unavailable requires auto to select the dense path by itself (scene tris >= {a.auto_min_tris}), "
                          f"but the scene has {scene['tri_records']} records / {scene['tri_nondegenerate']} non-degenerate; "
                          f"the pair would not exercise dense visibility")
    stderrs = parse_kv(a.stderr, "stderr", sets)
    cmds = parse_kv(a.cmd, "cmd", sets)

    A, shaA = read_pfm(a.ref_a)
    B, shaB = read_pfm(a.ref_b)
    if shaA == shaB or os.path.samefile(a.ref_a, a.ref_b):
        raise Invalid("references A and B are the same data (not independent)")
    ab = math.sqrt(float(((A.astype(np.float64) - B) ** 2).sum()) / float((A.astype(np.float64) ** 2).sum()))
    if ab < a.min_ab_l2:
        raise Invalid(f"references A and B nearly identical (L2 {ab:.2e} < {a.min_ab_l2}); not independent Cycles seeds")
    res["refs"] = dict(A=dict(path=a.ref_a, sha256=shaA, seed=int(seeds[0])), B=dict(path=a.ref_b, sha256=shaB, seed=int(seeds[1])),
                       spp=a.ref_spp, l2_AB=ab)
    model = Model(A, B, a.ref_spp, a.test_spp, a.noise_factor)
    res["settings"] = dict(width=W, height=H, test_spp=a.test_spp, depth=a.depth, seed=a.seed, noise_factor=a.noise_factor,
                           note="asserted by flags; PFM carries no metadata. Use --cmd to cross-check recorded command lines.")

    frames, seen_paths, linear_sha = {}, {}, {}
    ref_sha = {shaA: "ref A", shaB: "ref B"}
    for label, roles in sets.items():
        for role, p in roles.items():
            try:
                t, sha = read_pfm(p)
            except Invalid as e:
                prob += e.problems
                continue
            real = os.path.realpath(p)
            for (l2_, r2_), (rp, ino) in seen_paths.items():
                if rp == real or ino == (os.stat(p).st_dev, os.stat(p).st_ino):
                    prob.append(f"{label}:{role} and {l2_}:{r2_} are the same file ({p}); paired frames must be distinct files")
            seen_paths[(label, role)] = (real, (os.stat(p).st_dev, os.stat(p).st_ino))
            if sha in ref_sha:
                prob.append(f"{label}:{role} ({p}) is byte-identical to {ref_sha[sha]} (reference leaked into candidate)")
            if role == "linear":
                if sha in linear_sha:
                    prob.append(f"{label}:linear is byte-identical to {linear_sha[sha]}:linear (same frame under two sets)")
                linear_sha[sha] = label
            frames[(label, role)] = (t, sha, p)
    for (label, role), path in stderrs.items():
        try:
            text = Path(path).read_text()
        except OSError as e:
            prob.append(f"{label}:{role}: stderr log unreadable: {e}")
            continue
        style, n, exp = stderr_count(text, scene)
        if style is None:
            prob.append(f"{label}:{role}: {path} has neither `tris N lights M` nor `triangles=N`")
        elif n != exp:
            prob.append(f"{label}:{role}: {style} reports {n} triangles, scene parse gives {exp} "
                        f"({'non-degenerate' if style == 'CPU' else 'all tri records'})")
    cmd_info = {}
    for (label, role), cmd in cmds.items():
        info, p = check_cmd(cmd, label, role, sets[label][role], a.scene, a)
        prob += p
        cmd_info[f"{label}:{role}"] = info
    if prob:
        raise Invalid(prob)

    G, D = Gates(), Gates()  # G: hard checks (byte identity); D: exploratory Cycles-noise diagnostics
    res["sets"] = {}
    for label, roles in sets.items():
        lin, lsha, _ = frames[(label, "linear")]
        S = dict(frames={}, identity={})
        if "forced" in roles:
            S["forced"] = dict(status="provided")
        else:
            S["forced"] = dict(status="unavailable", declared=True, auto_min_tris=a.auto_min_tris, scene_tris=scene_dense_tris,
                               reason=f"no forced knob on this backend; auto selects the dense path for scenes with >= {a.auto_min_tris} triangles "
                                      f"(scene has {scene_dense_tris}); only linear vs auto is checked, no forced frame was fabricated")
        for role in ROLES:
            if role not in roles:
                continue
            t, sha, p = frames[(label, role)]
            st = frame_stats(t, model, a)
            S["frames"][role] = dict(path=p, sha256=sha, stats=st, stderr=stderrs.get((label, role)), cmd=cmd_info.get(f"{label}:{role}"))
            pre = f"{label}/{role}"
            D.add(f"{pre}/global_l2/noise<=", st["l2_over_noise"], "<=", a.l2_slack)
            D.add(f"{pre}/global_l2/noise>=", st["l2_over_noise"], ">=", a.l2_floor)
            D.add(f"{pre}/max|bias_z| (R,G,B,Y)<=", max(abs(z) for z in st["bias_z_rgby"]), "<=", a.bias_z)
            if a.bias_abs is not None:
                D.add(f"{pre}/max|bias| (R,G,B,Y)<=", max(abs(x) for x in st["bias_rgby"]), "<=", a.bias_abs)
            D.add(f"{pre}/tile max|z|<=", st["tiles"]["max_abs_z"], "<=", a.tile_z)
            D.add(f"{pre}/tile max sumsq ratio<=", st["tiles"]["max_sumsq_ratio"], "<=", a.tile_ratio)
            if role != "linear":
                idr = identity(lin, t, a.tile, a.top)
                idr["byte_identical"] = (sha == lsha)
                if idr["byte_identical"] != (idr["differing_pixels"] == 0):
                    idr["note"] = "sha256 differs although no value differs bitwise (should be impossible with fixed headers)"
                S["identity"][role] = idr
                G.add(f"{label}/{role}==linear byte-identical (differing pixels)", 0 if sha == lsha else max(1, idr["differing_pixels"]), "<=", 0)
        res["sets"][label] = S
    res["hard_gates"] = G.items
    res["diagnostics"] = D.items
    res["limits"] = {k: getattr(a, k) for k in ("l2_slack", "l2_floor", "bias_z", "bias_abs", "tile", "tile_z", "tile_ratio", "min_tris")}
    res["limits"]["defaults_used"] = {k: getattr(a, k) == v for k, v in CALIBRATED.items()}
    res["limits"]["basis"] = ("fixed defaults from existing 8-128 spp CUDA frames vs 2048 spp Cycles (room/offset); never retuned against the dense scene's own results")
    res["enforce_noise_gates"] = bool(a.enforce_noise_gates)
    hard_fail = bool(G.failed)
    outliers = bool(D.failed)
    if hard_fail or (outliers and a.enforce_noise_gates):
        res["status"] = "fail"
    else:
        res["status"] = "pass_with_outliers" if outliers else "pass"
    return res


def print_report(r, top):
    p = print
    p(f"== dense_check status={r['status'].upper()}")
    if r["status"] == "invalid":
        for x in r["problems"]:
            p(f"   INVALID: {x}")
        return
    s = r["scene"]
    p(f"   scene {s['path']} sha256={s['sha256'][:16]} tri_records={s['tri_records']} non_degenerate={s['tri_nondegenerate']} "
      f"(CPU prints tris {s['tri_nondegenerate']}, GPU prints triangles={s['tri_records']}) lights={s['lights']} materials={s['materials']}")
    p(f"   refs A seed={r['refs']['A']['seed']} {r['refs']['A']['sha256'][:16]}  B seed={r['refs']['B']['seed']} {r['refs']['B']['sha256'][:16]}  "
      f"ref_spp={r['refs']['spp']} L2(A,B)={r['refs']['l2_AB']:.4g}")
    st = r["settings"]
    p(f"   settings (asserted): {st['width']}x{st['height']} spp={st['test_spp']} depth={st['depth']} seed={st['seed']} F={st['noise_factor']}")
    for label, S in r["sets"].items():
        fz = S["forced"]
        p(f"   [{label}] forced: {fz['status'].upper()}" + (f" -- {fz['reason']}" if fz["status"] == "unavailable" else " (strict three-way)"))
        for role, f in S["frames"].items():
            q = f["stats"]
            p(f"   [{label}:{role}] sha256={f['sha256'][:16]} L2={q['l2']:.4g} ({q['l2_over_noise']:.2f}x model noise) "
              f"bias RGBY={['%+.2e' % b for b in q['bias_rgby']]} z={['%+.1f' % z for z in q['bias_z_rgby']]} "
              f"tiles: max|z|={q['tiles']['max_abs_z']:.1f} max ratio={q['tiles']['max_sumsq_ratio']:.1f} flagged={q['tiles']['flagged']}/{q['tiles']['n']}")
            for w in q["tiles"]["worst"][:top]:
                if w["flagged"]:
                    p(f"        FLAGGED tile {w['tile']} bbox={w['bbox_xyxy']} z_rgb={['%+.1f' % z for z in w['z_rgb']]} ratio={w['sumsq_ratio']:.1f} rel_dev={w['rel_signed_dev']}")
        for role, i in S["identity"].items():
            if i["byte_identical"]:
                p(f"   [{label}:{role}] byte-identical to linear")
            else:
                p(f"   [{label}:{role}] NOT identical to linear: {i['differing_pixels']} differing pixels, max abs err {i['max_abs_err']:.6g} at {i.get('max_abs_at')}, "
                  f"max rel err {i['max_rel_err']:.4g}, bbox {i.get('bbox_xyxy')}, tiles with differences {i.get('tiles_with_differences')}")
                for t in i.get("diff_tiles", [])[:top]:
                    p(f"        tile {t['tile']}: {t['differing_pixels']} px differ, max abs err {t['max_abs_err']:.6g}")
    hf = [g for g in r["hard_gates"] if not g["ok"]]
    df = [g for g in r["diagnostics"] if not g["ok"]]
    p(f"   HARD CHECKS (byte identity; input/log validity enforced earlier): {len(r['hard_gates']) - len(hf)}/{len(r['hard_gates'])} ok")
    for g in hf:
        p(f"   [HARD FAIL] {g['id']}: differing pixels {g['value']:.0f}")
    mode = "ENFORCED (--enforce-noise-gates)" if r["enforce_noise_gates"] else "EXPLORATORY, not enforced"
    p(f"   CYCLES NOISE DIAGNOSTICS ({mode}; 4 spp is far from the 8-128 spp calibration): {len(r['diagnostics']) - len(df)}/{len(r['diagnostics'])} within limits")
    for g in df:
        p(f"   [{'FAIL' if r['enforce_noise_gates'] else 'OUTLIER'}] {g['id']}: {g['value']:.6g} {g['op']} {g['limit']:.6g}")
    p(f"   -> {r['status'].upper()}" + (" (outliers listed above are for investigation; exit 0)" if r["status"] == "pass_with_outliers" else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--ref-a", required=True)
    ap.add_argument("--ref-b", required=True)
    ap.add_argument("--set", action="append", help="LABEL=linear:PATH,auto:PATH[,forced:PATH]; repeat for cuda / metal / cpu")
    ap.add_argument("--forced-unavailable", action="append", metavar="LABEL",
                    help="declare a metal* set two-file (linear+auto, no forced knob); requires scene tris >= --auto-min-tris. cuda/cpu stay strict three-way")
    ap.add_argument("--auto-min-tris", type=int, default=128, help="triangle count from which auto selects the dense path by itself (default 128)")
    ap.add_argument("--stderr", action="append", help="LABEL:ROLE=PATH production stderr; its triangle count is cross-checked")
    ap.add_argument("--cmd", action="append", help="LABEL:ROLE='[ENV=V ...] exe scene out 640 480 spp depth seed' recorded command, cross-checked")
    ap.add_argument("--ref-seeds", default="1701,2701")
    ap.add_argument("--ref-spp", type=int, default=512)
    ap.add_argument("--test-spp", type=int, default=4)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--min-tris", type=int, default=97)
    ap.add_argument("--expect-tris", type=int)
    ap.add_argument("--allow-degenerate", action="store_true")
    ap.add_argument("--min-ab-l2", type=float, default=1e-4)
    ap.add_argument("--noise-factor", type=float, default=CALIBRATED["noise_factor"], help="F, production/Cycles per-sample variance ratio")
    ap.add_argument("--l2-slack", type=float, default=CALIBRATED["l2_slack"], help="diagnostic: L2 <= slack * model noise L2")
    ap.add_argument("--l2-floor", type=float, default=CALIBRATED["l2_floor"], help="diagnostic: L2 >= floor * model noise L2 (reference leakage)")
    ap.add_argument("--bias-z", type=float, default=CALIBRATED["bias_z"])
    ap.add_argument("--bias-abs", type=float, help="optional absolute cap on |signed bias| for R,G,B,Y")
    ap.add_argument("--tile", type=int, default=CALIBRATED["tile"])
    ap.add_argument("--tile-z", type=float, default=CALIBRATED["tile_z"])
    ap.add_argument("--tile-ratio", type=float, default=CALIBRATED["tile_ratio"])
    ap.add_argument("--enforce-noise-gates", action="store_true",
                    help="make the Cycles noise diagnostics (L2 band, bias z, tile z/ratio) fail the run (default: report outliers only)")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.test_spp < 1 or a.ref_spp < 1 or a.noise_factor <= 0:
        ap.error("spp and noise-factor must be positive")
    try:
        res = run(a)
        code = EXIT_OK if res["status"] in ("pass", "pass_with_outliers") else EXIT_FAIL
    except Invalid as e:
        res = dict(status="invalid", problems=e.problems)
        code = EXIT_INVALID
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))
    print_report(res, a.top)
    return code


if __name__ == "__main__":
    sys.exit(main())
