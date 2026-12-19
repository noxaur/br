"""Seeded black-box properties of the renderer command line. Run python3 tests/cli_args.py build/br.

usage: python3 tests/cli_args.py EXE [--seed S] [--cases N] [--only FAMILY] [--artifacts DIR] [--verbose]
       python3 tests/cli_args.py EXE --replay FAILURE_JSON

Each case is data: files to create, a list of invocations (exact argv, with {case} standing for the
case directory) and one expected outcome. An invocation goes to the renderer EXE itself ("exe"), to
the ./br launcher ("br", when EXE is this checkout's build/br, build/br-cuda or build/br-metal) or
to the operand and option parser of ./br run ("run", stopped by a tiny --timeout before any device is
probed, so nothing renders or leaves this machine; skipped outside a git checkout).

Families
  permute   independent film options in random orders give byte-identical frames
  repeat    repeated flags and repeated valued options (the last value wins) match the single form
  missing   a dropped operand or option value next to other options is rejected
  conflict  duplicate, misplaced or conflicting flags are rejected
  numeric   invalid numbers are rejected and named; equivalent spellings give the same frame
  paths     paths with spaces, quotes and other characters give the same frame; an output that is
            the scene file, by any spelling or link, is rejected and the scene is kept
  frontends the launcher and br run agree with the renderer on acceptance and on frames

--front run limits a run to the br run parser, which renders nothing (for a controller host).

Every invocation must exit without a signal or panic. An accepted one writes its outputs, and PFM
outputs have the requested size. A rejected one exits nonzero with a UTF-8 diagnostic free of
terminal escapes, writes no file anywhere in the case directory and leaves every input unchanged.
A failing case is saved with its seed, index, files and exact commands as failure.json under
--artifacts; --replay reruns exactly that case.
"""
import argparse
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from cycles_parity import read_pfm  # noqa: E402

SCENE = ("camera 0 0 3 0 0 0 0 1 0 45\n"
         "mat red 0.8 0.2 0.2\n"
         "mat white 0.7 0.7 0.7\n"
         "tri red -1 -1 0 1 -1 0 0 1 0\n"
         "tri white -3 -3 -1 3 -3 -1 3 3 -1\n"
         "tri white -3 -3 -1 3 3 -1 -3 3 -1\n"
         "point 1 2 2 20 20 20\n"
         "world 0.2 0.3 0.4\n")
LIMITS = {"width": (1, 16384), "height": (1, 16384), "spp": (1, 1000000), "depth": (1, 128),
          "seed": (0, 2147483647), "threads": (1, 256)}
OPERANDS = ("width", "height", "spp", "depth", "seed")
PASSES = ("alpha", "depth", "normal", "albedo", "shading-normal", "samples")
FAMILIES = ("permute", "repeat", "missing", "conflict", "numeric", "paths", "frontends", "tools")
ODD_DIRS = ("with space", "two  spaces", "tab\tin name", "quote's \"dir\"", "ünïcødé ✓", "-dash",
            "$HOME;semi&amp", "#hash *star? [x]", "back\\slash")
RUN_TIMEOUT = "1e-9"  # br run stops at its deadline check, after parsing, before probing any device


class Context:
    """What the renderer under test supports, from its file name, and which front ends exist."""

    def __init__(self, exe):
        self.exe = exe
        name = exe.name
        self.kind = "cuda" if "cuda" in name else "metal" if "metal" in name else "cpu"
        self.cpu = self.kind == "cpu"
        launcher = {"br": "cpu", "br-cuda": "cuda", "br-metal": "metal"}.get(name)
        self.launcher = launcher if exe.parent == (ROOT / "build").resolve() and (ROOT / "br").is_file() else None
        self.git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "-q", "HEAD"],
                                  capture_output=True).returncode == 0


# ---------------------------------------------------------------- case generation

def frame_numbers(rng):
    return dict(width=rng.randint(2, 6), height=rng.randint(2, 5), spp=rng.randint(1, 4),
                depth=rng.randint(1, 3), seed=rng.randint(0, 999))


def film_options(rng, numbers):
    """A random valid set of independent film options as a list of token groups, and the extension."""
    groups, ext = [], ".pfm"
    if rng.random() < 0.25:
        groups.append(["--pass", rng.choice(PASSES)])
        if rng.random() < 0.5:
            groups.append(["--transparent"])
        if groups[0][1] == "samples" and rng.random() < 0.5:
            groups.append(["--adaptive", rng.choice(("0.5", "0.25", "1"))])
        return groups, ext
    if rng.random() < 0.4:
        groups.append(["--pass", "combined"])
    if rng.random() < 0.5:
        groups.append(["--transparent"])
    if rng.random() < 0.5:
        groups.append(["--exposure", rng.choice(("-1.5", "0.25", "2", "-0", "1e0"))])
    if rng.random() < 0.5:
        # AgX needs optional OpenColorIO packages on the host, so valid renders leave it out.
        groups.append(["--view", rng.choice(("linear", "srgb"))])
    if rng.random() < 0.3:
        groups.append(["--denoise"])
    if rng.random() < 0.3:
        groups.append(["--adaptive", rng.choice(("0.5", "0.25", "1"))])
    if rng.random() < 0.25:
        groups.append(["--multilayer"])
        ext = ".exr"
    elif rng.random() < 0.2:
        ext = ".exr"
    return groups, ext


def head_flags(ctx, rng, numbers):
    """Order-sensitive leading switches: [--grouped-lights] [--fp64-accum] [--sample-range START TOTAL]."""
    head = []
    if ctx.kind in ("cuda", "metal") and rng.random() < 0.3:
        head.append("--grouped-lights")
    if ctx.kind == "cuda" and rng.random() < 0.3:
        head.append("--fp64-accum")
    if rng.random() < 0.3:
        start = rng.randint(0, 3)
        head += ["--sample-range", str(start), str(start + numbers["spp"] + rng.randint(0, 3))]
    return head


def operands(numbers, scene="{case}/scene.br", out="{case}/out.pfm"):
    return [scene, out, *(str(numbers[k]) for k in OPERANDS)]


def threads(ctx, rng):
    return [str(rng.choice((1, 2, 3, 8)))] if ctx.cpu and rng.random() < 0.4 else []


def flat(groups):
    return [t for g in groups for t in g]


def partial_range(head, numbers):
    if "--sample-range" not in head:
        return False
    at = head.index("--sample-range")
    return head[at + 1:at + 3] != ["0", str(numbers["spp"])]


def base(ctx, rng):
    numbers = frame_numbers(rng)
    groups, ext = film_options(rng, numbers)
    head = head_flags(ctx, rng, numbers)
    if partial_range(head, numbers):
        # Adaptive sampling needs the complete sample range (a conflict case covers that).
        groups = [g for g in groups if g[0] != "--adaptive"]
    return numbers, head, groups, ext, threads(ctx, rng)


def case(numbers, runs, expect, *, files=None, links=(), mention=(), keep=("scene.br",)):
    return dict(files=files or {"scene.br": SCENE}, links=list(links), size=[numbers["width"], numbers["height"]],
                runs=runs, expect=expect, mention=list(mention), keep=list(keep))


def run(front, argv, outputs=()):
    return dict(front=front, argv=list(argv), outputs=list(outputs))


def gen_permute(ctx, rng, index):
    numbers, head, groups, ext, tail = base(ctx, rng)
    runs = []
    for i in range(3):
        order = list(groups) if i == 0 else rng.sample(groups, len(groups))
        out = f"{{case}}/out{i}{ext}"
        runs.append(run("exe", [*head, *flat(order), *operands(numbers, out=out), *tail], [out]))
    if ctx.launcher:
        out = f"{{case}}/out-br{ext}"
        order = rng.sample(groups, len(groups))
        runs.append(run("br", [*head, *flat(order), *operands(numbers, out=out), *tail], [out]))
    return case(numbers, runs, "same")


def decoy(rng, group):
    """An earlier parseable value of a valued option, overridden by the later one."""
    flag = group[0]
    if flag == "--pass":
        return [flag, rng.choice(("combined",) + PASSES)]
    if flag == "--exposure":
        return [flag, rng.choice(("-32", "32", "3.5"))]
    if flag == "--view":
        return [flag, rng.choice(("linear", "srgb", "agx"))]  # overridden, so AgX never runs
    if flag == "--adaptive":
        return [flag, rng.choice(("0.01", "0.9"))]
    return list(group)  # a switch repeats as itself


def gen_repeat(ctx, rng, index):
    numbers, head, groups, ext, tail = base(ctx, rng)
    if not groups:
        groups = [["--transparent"]]
    repeated = list(groups)
    for _ in range(rng.randint(1, 3)):
        g = rng.choice(groups)
        # A decoy must come before the value it repeats, so place it before the first copy.
        at = rng.randint(0, repeated.index(g))
        repeated.insert(at, decoy(rng, g))
    a, b = f"{{case}}/single{ext}", f"{{case}}/repeated{ext}"
    runs = [run("exe", [*head, *flat(groups), *operands(numbers, out=a), *tail], [a]),
            run("exe", [*head, *flat(repeated), *operands(numbers, out=b), *tail], [b])]
    if ctx.launcher:
        c = f"{{case}}/repeated-br{ext}"
        runs.append(run("br", [*head, *flat(repeated), *operands(numbers, out=c), *tail], [c]))
    return case(numbers, runs, "same")


def gen_missing(ctx, rng, index):
    numbers, head, groups, ext, _ = base(ctx, rng)
    # No trailing thread count: without it every dropped operand leaves too few for any form.
    ops = operands(numbers, out="{case}/out" + ext)
    valued = [i for i, g in enumerate(groups) if len(g) == 2]
    choices = ["operand", "truncate"] + (["value"] if valued else []) + (
        ["range"] if "--sample-range" in head else [])
    how = rng.choice(choices)
    if how == "operand":
        ops.pop(rng.randrange(len(ops)))
    elif how == "truncate":
        ops = ops[:rng.randrange(len(ops))]
    elif how == "value":
        i = rng.choice(valued)
        groups = groups[:i] + [groups[i][:1]] + groups[i + 1:]
    else:
        at = head.index("--sample-range")
        head = head[:at] + head[at:at + 3][:rng.choice((1, 2))] + head[at + 3:]
    argv = [*head, *flat(groups), *ops]
    runs = [run("exe", argv)]
    if ctx.launcher:
        runs.append(run("br", argv))
    return case(numbers, runs, "reject")


def gen_conflict(ctx, rng, index):
    numbers, head, groups, ext, tail = base(ctx, rng)
    ops = operands(numbers, out="{case}/out" + ext)
    groups = [g for g in groups if g[0] != "--pass"] if rng.random() < 0.5 else groups
    kinds = ["denoisers", "transform", "adaptive", "multilayer", "range-twice", "range-late", "range-past",
             "head-after-scene", "extra-operand", "grouped", "fp64", "adaptive-range"]
    kind = rng.choice(kinds)
    if kind == "denoisers":
        groups = groups + [["--oidn"], ["--denoise"]]
    elif kind == "transform":
        groups = [g for g in groups if g[0] not in ("--pass", "--adaptive", "--multilayer")]
        groups += [["--pass", rng.choice(PASSES)],
                   rng.choice((["--view", "srgb"], ["--view", "agx"], ["--exposure", "1"], ["--denoise"],
                               ["--oidn"]))]
    elif kind == "adaptive":
        groups = [g for g in groups if g[0] not in ("--pass", "--multilayer")]
        groups = [g for g in groups if g[0] not in ("--view", "--exposure", "--denoise", "--adaptive")]
        groups += [["--pass", rng.choice(PASSES[:-1])], ["--adaptive", "0.5"]]
    elif kind == "multilayer":
        groups = [g for g in groups if g[0] != "--multilayer"] + [["--multilayer"]]
        if rng.random() < 0.5:
            ops[1] = "{case}/out.pfm"
        else:
            groups = [g for g in groups if g[0] not in ("--pass", "--view", "--exposure", "--denoise",
                                                        "--adaptive")]
            groups.append(["--pass", rng.choice(PASSES)])
            ops[1] = "{case}/out.exr"
    elif kind == "range-twice":
        head = [t for t in head if t in ("--grouped-lights", "--fp64-accum")]
        r = ["--sample-range", "0", str(numbers["spp"])]
        head += r + r
    elif kind == "range-late":
        head = [t for t in head if t in ("--grouped-lights", "--fp64-accum")]
        groups = (groups or [["--transparent"]]) + [["--sample-range", "0", str(numbers["spp"])]]
    elif kind == "range-past":
        head = [t for t in head if t in ("--grouped-lights", "--fp64-accum")]
        start = rng.randint(0, 3)
        head += ["--sample-range", str(start), str(start + numbers["spp"] - 1)]
    elif kind == "adaptive-range":
        head = [t for t in head if t in ("--grouped-lights", "--fp64-accum")]
        start = rng.randint(0, 2)
        head += ["--sample-range", str(start), str(start + numbers["spp"] + (start == 0))]
        groups = [g for g in groups if g[0] not in ("--pass", "--adaptive")] + [["--adaptive", "0.5"]]
    elif kind == "head-after-scene":
        flag = rng.choice(["--sample-range"] + (["--grouped-lights"] if ctx.kind != "cpu" else [])
                          + (["--fp64-accum"] if ctx.kind == "cuda" else []))
        extra = [flag, "0", str(numbers["spp"])] if flag == "--sample-range" else [flag]
        at = rng.randint(1, len(ops))
        ops = ops[:at] + extra + ops[at:]
    elif kind == "extra-operand":
        tail = (tail or (["1"] if ctx.cpu else [])) + [str(rng.randint(1, 9))]
    elif kind == "grouped":
        flag = "--grouped-lights"
        if ctx.kind == "cpu":
            head = [flag] + head
        elif rng.random() < 0.5:
            head = [flag, flag] + [t for t in head if t != flag]
        else:
            groups = (groups or [["--transparent"]]) + [[flag]]
    else:
        flag = "--fp64-accum"
        if ctx.kind != "cuda":
            head = [t for t in head if t == "--grouped-lights"] + [flag] + [
                t for t in head if t != "--grouped-lights"]
        else:
            head = [flag, flag] + [t for t in head if t != flag]
    argv = [*head, *flat(groups), *ops, *tail]
    runs = [run("exe", argv)]
    if ctx.launcher:
        runs.append(run("br", argv))
    return case(numbers, runs, "reject")


ESCAPE = "\x1b[31m4"


def bad_integer(rng, name):
    low, high = LIMITS[name]
    return rng.choice(["", "x", "1x", "4.0", "4_0", "\u0664", "-1", str(high + 1), "99999999999999999999999",
                       "0x10", "1e3", "4 ", "nan", ESCAPE] + ([str(low - 1)] if low else []))


def good_spelling(rng, value):
    return rng.choice((f"+{value}", f"0{value}", f"00{value}", f" {value}"))


def gen_numeric(ctx, rng, index):
    numbers, head, groups, ext, tail = base(ctx, rng)
    ops = operands(numbers, out="{case}/out" + ext)
    if index % 3 == 2:
        # Equivalent spellings the renderer accepts: + sign, leading zeros and leading blanks.
        slots = [2 + i for i in range(5)]
        respelled = list(ops)
        respelled[1] = "{case}/respelled" + ext
        for i in rng.sample(slots, rng.randint(1, 3)):
            respelled[i] = good_spelling(rng, respelled[i])
        runs = [run("exe", [*head, *flat(groups), *ops, *tail], [ops[1]]),
                run("exe", [*head, *flat(groups), *respelled, *tail], [respelled[1]])]
        return case(numbers, runs, "same")
    slots = list(OPERANDS) + (["threads"] if ctx.cpu else []) + ["--exposure", "--adaptive", "start", "total"]
    slot = rng.choice(slots)
    mention = ()
    if slot in OPERANDS:
        ops[2 + OPERANDS.index(slot)] = bad_integer(rng, slot)
        mention = (slot,)
    elif slot == "threads":
        tail = [bad_integer(rng, "threads")]
        mention = ("threads",)
    elif slot in ("start", "total"):
        head = [t for t in head if t in ("--grouped-lights", "--fp64-accum")]
        r = ["0", str(numbers["spp"])]
        r[slot == "total"] = rng.choice(["", "x", "-1", "1.5", "\u0664", "1000001", ESCAPE])
        head += ["--sample-range", *r]
        mention = ("--sample-range",)
    else:
        groups = [g for g in groups if g[0] not in ("--pass", slot, "--multilayer")]
        bad = (["nan", "inf", "-inf", "33", "-32.5", "1e9", "x", "", "1,5", ESCAPE] if slot == "--exposure"
               else ["0", "-0.1", "1.5", "nan", "inf", "x", "", ESCAPE])
        groups.insert(rng.randint(0, len(groups)), [slot, rng.choice(bad)])
        mention = (slot,)
    argv = [*head, *flat(groups), *ops, *tail]
    runs = [run("exe", argv)]
    if ctx.launcher:
        runs.append(run("br", argv))
    return case(numbers, runs, "reject", mention=mention)


def gen_paths(ctx, rng, index):
    numbers, head, groups, ext, tail = base(ctx, rng)
    if index % 3 == 2:
        # The output is the scene itself, under another spelling or through a link.
        # A FIFO scene is read as it streams, so one given as the output too must fail, not block.
        how = rng.choice(("same", "dot", "parent", "symlink", "hardlink", "relative", "fifo", "fifo-link"))
        out = {"same": "{case}/scene.br", "dot": "{case}/./scene.br", "parent": "{case}/sub/../scene.br",
               "symlink": "{case}/alias.pfm", "hardlink": "{case}/twin.pfm", "relative": "scene.br",
               "fifo": "{case}/pipe.br", "fifo-link": "{case}/pipe-alias.pfm"}[how]
        links = {"symlink": [["alias.pfm", "scene.br", "symlink"]],
                 "hardlink": [["twin.pfm", "scene.br", "hardlink"]],
                 "fifo": [["pipe.br", None, "fifo"]],
                 "fifo-link": [["pipe.br", None, "fifo"], ["pipe-alias.pfm", "pipe.br", "symlink"]]}.get(how, [])
        scene = "{case}/pipe.br" if how.startswith("fifo") else "{case}/scene.br"
        files = {"scene.br": SCENE, "sub/.keep": ""}
        groups = [g for g in groups if g[0] != "--multilayer"]
        argv = [*head, *flat(groups), *operands(numbers, scene, out), *tail]
        runs = [run("exe", argv)] + ([run("br", argv)] if ctx.launcher else [])
        return case(numbers, runs, "reject", files=files, links=links, mention=("scene file",),
                    keep=["scene.br"] + [link[0] for link in links])
    folder = rng.choice(ODD_DIRS)
    name = rng.choice(("my scene.br", "-scene.br", "scène 1.br", "a'b.br", "x\"y.br", "s.br"))
    oname = rng.choice(("my frame", "-frame", "frame (1)", "f")) + ext
    odd_scene, odd_out = f"{{case}}/{folder}/{name}", f"{{case}}/{folder}/{oname}"
    files = {"scene.br": SCENE, f"{folder}/{name}": SCENE}
    plain = "{case}/plain" + ext
    runs = [run("exe", [*head, *flat(groups), *operands(numbers, out=plain), *tail], [plain]),
            run("exe", [*head, *flat(groups), *operands(numbers, odd_scene, odd_out), *tail], [odd_out])]
    # Relative to the working directory, which is the case directory.
    rel_out = f"{folder}/rel {oname}"
    runs.append(run("exe", [*head, *flat(groups), *operands(numbers, f"{folder}/{name}", rel_out), *tail],
                    ["{case}/" + rel_out]))
    if ctx.launcher:
        br_out = f"{{case}}/{folder}/br {oname}"
        runs.append(run("br", [*head, *flat(groups), *operands(numbers, odd_scene, br_out), *tail], [br_out]))
    return case(numbers, runs, "same", files=files, keep=list(files))


def gen_frontends(ctx, rng, index):
    """The launcher and br run accept and reject the operands the renderer does."""
    numbers = frame_numbers(rng)
    ops = operands(numbers, out="{case}/out.pfm")
    valid = rng.random() < 0.5
    if index < 3:
        # Rust accepts arbitrarily padded small values. Python caps decimal conversions.
        valid = index != 2
        ops[2] = ("0" * 5000 + ops[2], "\u2003" + ops[2], "9" * 5000)[index]
    elif not valid:
        name = rng.choice(OPERANDS)
        ops[2 + OPERANDS.index(name)] = bad_integer(rng, name)
    elif rng.random() < 0.5:
        i = rng.randrange(2, 7)
        ops[i] = good_spelling(rng, ops[i])
    runs = [run("exe", ops, [ops[1]] if valid else [])]
    if ctx.launcher:
        out = "{case}/out-br.pfm"
        runs.append(run("br", [ops[0], out, *ops[2:]], [out] if valid else []))
    if ctx.git:
        # br run options may sit anywhere among the operands, in any order.
        options = [["--timeout", RUN_TIMEOUT], ["--commit", "HEAD"], ["--verbose"], ["--backend", "auto"]]
        chosen = rng.sample(options, rng.randint(1, len(options)))
        if not any(o[0] == "--timeout" for o in chosen):
            chosen.append(options[0])
        out = "{case}/out-run.pfm"
        units = [[t] for t in (ops[0], out, *ops[2:])]
        for option in chosen:  # whole options, so no option is split from its value
            units.insert(rng.randint(0, len(units)), option)
        runs.append(run("run", flat(units)))
    return case(numbers, runs, "agree" if valid else "reject")


def gen_tools(ctx, rng, index):
    """br bench and br tui reject the integer spellings the renderer rejects, before rendering anything."""
    tool = ("bench", "tui")[index % 2]
    name = rng.choice(("spp", "depth", "seed", "size") + (("runs",) if tool == "bench" else ()))
    bad = rng.choice(["4_0", "\u0664", "\u0664\u0660", "4 ", "1e3", "0x10", "4.0", "-1", "", "x", ESCAPE])
    value = "%sx%s" % ((bad, "8") if rng.random() < .5 else ("8", bad)) if name == "size" else bad
    return case(frame_numbers(rng), [run("tool", [tool, "{case}/scene.br", "--" + name, value])], "reject")


GENERATORS = {"permute": gen_permute, "repeat": gen_repeat, "missing": gen_missing, "conflict": gen_conflict,
              "numeric": gen_numeric, "paths": gen_paths, "frontends": gen_frontends, "tools": gen_tools}


# ---------------------------------------------------------------- execution

class Failure(Exception):
    pass


def expand(token, folder):
    return token.replace("{case}", str(folder))


def command(ctx, front, argv):
    if front == "exe":
        return [str(ctx.exe), *argv]
    if front == "br":
        return [sys.executable, str(ROOT / "br"), ctx.launcher, *argv]
    if front == "tool":
        return [sys.executable, str(ROOT / "br"), *argv]
    return [sys.executable, str(ROOT / "br"), "run", *argv]


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): (p.read_bytes() if p.is_file() and not p.is_symlink() else None)
            for p in sorted(folder.rglob("*"))}


def prepare(spec, folder):
    for name, text in spec["files"].items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for name, target, how in spec["links"]:
        if how == "fifo":
            os.mkfifo(folder / name)
        elif how == "symlink":
            (folder / name).symlink_to(target)
        else:
            os.link(folder / target, folder / name)


def execute(ctx, spec, folder, env, log):
    """Run the selected invocations of spec in folder and return how many ran.

    Raise Failure on a violated property."""
    prepare(spec, folder)
    before = snapshot(folder)
    width, height = spec["size"]
    results = []
    for i, r in enumerate(spec["runs"]):
        if (r["front"] == "br" and not ctx.launcher or r["front"] == "run" and not ctx.git
                or ctx.fronts and r["front"] not in ctx.fronts):
            continue
        cmd = command(ctx, r["front"], [expand(t, folder) for t in r["argv"]])
        entry = dict(front=r["front"], command=shlex.join(cmd))
        log.append(entry)
        try:
            proc = subprocess.run(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                                  timeout=300)
        except subprocess.TimeoutExpired:
            raise Failure(f"run {i} ({r['front']}) did not exit within 300 s") from None
        stderr = proc.stderr.decode("utf-8", "replace")
        entry.update(returncode=proc.returncode, stderr=stderr[-4000:])
        code = proc.returncode
        if code < 0 or code >= 128:
            raise Failure(f"run {i} ({r['front']}) was killed: exit {code}")
        if code == 101 or "panicked at" in stderr:
            raise Failure(f"run {i} ({r['front']}) panicked: {last(stderr)}")
        outputs = [Path(expand(o, folder)) for o in r["outputs"]]
        accepted = code == 124 and "before probing" in stderr if r["front"] == "run" else code == 0
        if r["front"] == "run" and code not in (2, 124):
            raise Failure(f"run {i} (br run) exit {code}, expected 2 (usage) or 124 (parsed, then the "
                          f"deadline): {last(stderr)}")
        if not accepted:
            problem = diagnostic_problem(proc.stderr)
            if code == 0 or problem:
                raise Failure(f"run {i} ({r['front']}) rejected with exit {code}: {problem or 'exit 0'}")
        results.append((i, r, accepted, outputs, stderr, code))
        if accepted:
            for out in outputs:
                if not out.is_file() or not out.stat().st_size:
                    raise Failure(f"run {i} ({r['front']}) exited 0 without {out.name}")
                if out.suffix == ".pfm":
                    try:
                        read_pfm(out, width, height)
                    except AssertionError as exc:
                        raise Failure(f"run {i} ({r['front']}) wrote a bad frame: {exc}") from None
    after = snapshot(folder)
    for name in spec["keep"]:
        if after.get(name) != before.get(name):
            raise Failure(f"input {name} changed")
    expect = spec["expect"]
    if expect == "reject":
        for i, r, accepted, _, stderr, _ in results:
            if accepted:
                raise Failure(f"run {i} ({r['front']}) accepted an invalid command line")
            missing = [m for m in spec["mention"] if m not in stderr and r["front"] == "exe"]
            if missing:
                raise Failure(f"run {i} diagnostic {last(stderr)!r} does not name {', '.join(missing)}")
        created = sorted(set(after) - set(before))
        if created:
            raise Failure(f"rejected runs left files: {', '.join(created)}")
        return len(results)
    for i, r, accepted, _, stderr, code in results:
        if not accepted:
            raise Failure(f"run {i} ({r['front']}) rejected a valid command line: exit {code}: {last(stderr)}")
    frames = [(i, o.read_bytes()) for i, _, _, outs, _, _ in results for o in outs if o.suffix == ".pfm"]
    exrs = [(i, o.read_bytes()) for i, _, _, outs, _, _ in results for o in outs if o.suffix == ".exr"]
    for group in (frames, exrs):
        for i, data in group[1:]:
            if data != group[0][1]:
                raise Failure(f"run {i} output differs from run {group[0][0]} for an equivalent command line")
    return len(results)


def diagnostic_problem(stderr):
    try:
        text = stderr.decode("utf-8")
    except UnicodeDecodeError:
        return "diagnostic is not UTF-8"
    if not text.strip():
        return "rejection without a diagnostic"
    if re.search(r"[\x00-\x08\x0b-\x1f\x7f]", text):
        return f"diagnostic contains raw control characters: {text.strip()[-160:]!r}"
    return None


def last(text):
    lines = text.strip().splitlines()
    return lines[-1][:240] if lines else ""


def save(artifacts, record):
    artifacts.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"cli-args-{record['family']}-{record['seed']}-{record['index']}-",
                                dir=artifacts))
    path = out / "failure.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--cases", type=int, default=12, help="cases per family (default 12)")
    parser.add_argument("--only", choices=FAMILIES, action="append", help="run only this family (repeatable)")
    parser.add_argument("--artifacts", type=Path,
                        default=Path(os.environ.get("ARTIFACTS") or ROOT / "build/blackbox-failures"))
    parser.add_argument("--replay", type=Path, metavar="FAILURE_JSON")
    parser.add_argument("--front", choices=("exe", "br", "run", "tool"), action="append",
                        help="run only invocations of this front end (repeatable); --front run renders "
                             "nothing")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be at least 1")
    fronts = set(args.front or ())
    if args.replay:
        try:
            record = json.loads(args.replay.read_text(encoding="utf-8"))
            cases = [(record["family"], record["seed"], record["index"], record["case"])]
            # A replay keeps the front ends of the run that saved it unless others are given.
            fronts = fronts or set(record.get("fronts", ()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"cannot replay {args.replay}: {exc}")
    try:
        exe = args.exe.resolve(strict=fronts != {"run"})  # the br run parser needs no renderer
    except OSError as exc:
        parser.error(f"renderer: {exc}")
    ctx = Context(exe)
    ctx.fronts = fronts
    if not args.replay:
        families = args.only or FAMILIES
        cases = [(f, args.seed, i, None) for f in families for i in range(args.cases)]
    scratch = Path(tempfile.gettempdir()).resolve()
    if ctx.git and (not ctx.fronts or "run" in ctx.fronts) and scratch.is_relative_to(ROOT):
        # br run reads a scene inside the checkout from the commit, so case files there are not found.
        parser.error(f"the temporary directory {scratch} is inside the checkout; set TMPDIR to a "
                     f"directory outside {ROOT}")
    failures, ran, skipped = [], 0, 0
    with tempfile.TemporaryDirectory(prefix="br-cli-args-") as tmp:
        # The launcher's queue tickets stay private: a fixture already holds this machine's slot.
        env = dict(os.environ, BR_QUEUE_DIR=str(Path(tmp) / "queue"), BR_WORKERS="", NO_COLOR="1",
                   PYTHONDONTWRITEBYTECODE="1")
        for n, (family, seed, index, spec) in enumerate(cases):
            if spec is None:
                spec = GENERATORS[family](ctx, random.Random(f"cli_args:{family}:{seed}:{index}"), index)
            folder = Path(tmp) / f"case {n}"
            folder.mkdir()
            log = []
            try:
                count = execute(ctx, spec, folder, env, log)
                ran += count
                skipped += not count
                if args.verbose:
                    print(f"{'ok' if count else 'skip'} {family} seed={seed} index={index}", file=sys.stderr)
            except Failure as exc:
                failures.append(f"{family}/{index} {exc}")
                ran += len(log)
                record = dict(version=1, family=family, seed=seed, index=index, exe=str(exe), message=str(exc),
                              fronts=sorted(ctx.fronts), case=spec, commands=log)
                path = save(args.artifacts, record)
                if len(failures) <= 3 or args.verbose:
                    print(f"FAIL {family} seed={seed} index={index}: {exc}", file=sys.stderr)
                    if log:
                        print(f"  last command: {log[-1]['command']}", file=sys.stderr)
                    replay = ["python3", "tests/cli_args.py", str(args.exe), "--replay", str(path),
                              *(t for f in sorted(ctx.fronts) for t in ("--front", f))]
                    print(f"  replay: {shlex.join(replay)}", file=sys.stderr)
            shutil.rmtree(folder, ignore_errors=True)
    fronts = [name for front, name, present in (("exe", "renderer", True), ("br", f"br {ctx.launcher}", ctx.launcher),
                                                ("run", "br run", ctx.git))
              if present and (not ctx.fronts or front in ctx.fronts)]
    # One line that survives a condensed remote job report: the count and the first reasons.
    reasons = "; ".join(f[:100] for f in failures[:3])
    left_out = f" ({skipped} with no selected invocation)" if skipped else ""
    print(f"cli_args: {len(cases)} cases{left_out}, {ran} invocations on {', '.join(fronts)}, "
          f"{len(failures)} failed" + (f": {reasons}" if reasons else ""), file=sys.stderr)
    if not ran:
        print("cli_args: nothing ran; these families have no invocations for the selected front ends",
              file=sys.stderr)
        return 2
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
