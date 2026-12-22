"""Black-box renderer CLI properties and scene fuzzing. Run python3 tests/blackbox.py build/br.

blackbox_render.PROPERTIES maps a name to (generate, check). generate(rng, index)
returns a flat dict of nonnegative ints in which every value may shrink to zero;
check(case, render) raises AssertionError on a violated property, where
render(scene_text, width=8, height=6, spp=4, depth=2, seed=37) returns RGB floats
row-major from the top-left. blackbox_fuzz.FUZZERS maps a name to
generate(rng, index) -> (scene bytes, expect_reject). True means the CLI must
reject the scene. Otherwise either a valid frame or a clean rejection is allowed.
Every rejection must exit nonzero with a diagnostic and leave no frame behind.

Failures land in --artifacts with the original and reduced scenes, commands,
stderr and failure.json; --replay failure.json reruns the reduced case.

Every renderer call must exit within --timeout. One exception covers the first use of a GPU kernel, which the
driver compiles before it renders: a call that exits later, but within --cold-timeout, is run again and must
then exit within --timeout. A call that never exits is a timeout either way, and so is one that stays slow.
--cold-timeout 0 allows no exception.
"""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time
import traceback

import blackbox_parity
import blackbox_shader
from blackbox_fuzz import FUZZERS
from blackbox_render import PROPERTIES
from cycles_parity import read_pfm

PROPERTIES = {**PROPERTIES, **blackbox_shader.PROPERTIES, **blackbox_parity.PROPERTIES}
FUZZERS = {**FUZZERS, **blackbox_shader.FUZZERS}

FRAME = dict(width=8, height=6, spp=4, depth=2, seed=37)
SHRINK_TRIALS, SHRINK_SECONDS = 48, 120
# Validity-independent faults: any input showing them, however reduced, is a bug.
REDUCIBLE = {"timeout", "crash", "panic", "bad-diagnostic", "leftover-frame", "bad-frame"}


class Fault(Exception):
    """A renderer defect seen through the CLI, as opposed to a property violation."""

    def __init__(self, kind, message):
        super().__init__(f"{kind}: {message}")
        self.kind, self.message = kind, message


class Runner:
    def __init__(self, exe, root, timeout, cold=0.0):
        self.exe, self.root, self.timeout, self.cold = exe, root, timeout, max(cold, timeout)
        self.calls, self.log, self.slow = 0, [], []

    def run(self, data, width, height, spp, depth, seed):
        """Run once; return (returncode, stderr text, frame path). Faults that hold for any input raise."""
        self.calls += 1
        scene, frame = self.root / f"scene-{self.calls}.br", self.root / f"frame-{self.calls}.pfm"
        scene.write_bytes(data)
        args = [str(int(v)) for v in (width, height, spp, depth, seed)]
        entry = dict(scene=data, args=args, returncode=None, stderr=b"")
        self.log.append(entry)
        first = None
        while True:
            # The first attempt may take the cold limit; the repeat of a slow one gets the ordinary limit.
            limit = self.timeout if first is not None else self.cold
            start = time.monotonic()
            try:
                proc = subprocess.run([str(self.exe), str(scene), str(frame), *args], stdin=subprocess.DEVNULL,
                                      capture_output=True, timeout=limit,
                                      env=dict(os.environ, BR_CUDA_DIAGNOSTICS="1"))
            except subprocess.TimeoutExpired as exc:
                entry["stderr"] = exc.stderr or b""
                stages = re.findall(rb"(?:cuda|metal) stage=([a-z-]+)", entry["stderr"])
                stage = stages[-1].decode() if stages else "no device stage reported"
                again = "" if first is None else f" when repeated after a first call of {first:.0f} s"
                raise Fault("timeout", f"no exit within {limit:g} s{again} ({stage})") from None
            # A crash or panic is reported as it is, however long it took.
            if (first is not None or time.monotonic() - start <= self.timeout or proc.returncode < 0
                    or proc.returncode == 101):
                break
            first = time.monotonic() - start
            self.slow.append(first)
            frame.unlink(missing_ok=True)  # the repeat must write its own frame
        entry.update(returncode=proc.returncode, stderr=proc.stderr)
        text = proc.stderr.decode("utf-8", "replace")
        if proc.returncode < 0:
            raise Fault("crash", f"killed by signal {-proc.returncode}")
        panic = re.search(r"panicked at ([^\n]*?:\d+)", text)
        if panic or proc.returncode == 101:
            raise Fault("panic", f"panicked at {panic[1] if panic else '?'}")
        if proc.returncode:
            reason = diagnostic_problem(proc.stderr)
            if reason:
                raise Fault("bad-diagnostic", reason)
            if frame.exists():
                raise Fault("leftover-frame", f"exit {proc.returncode} left {frame.name}")
        return proc.returncode, text, frame

    def render(self, scene_text, width=FRAME["width"], height=FRAME["height"], spp=FRAME["spp"],
               depth=FRAME["depth"], seed=FRAME["seed"]):
        code, text, frame = self.run(scene_text.encode("utf-8"), width, height, spp, depth, seed)
        if code:
            raise Fault("valid-rejected", f"exit {code}: {last_line(text)}")
        return load_frame(frame, width, height)


def diagnostic_problem(stderr):
    try:
        text = stderr.decode("utf-8")
    except UnicodeDecodeError:
        return "diagnostic is not UTF-8"
    if not text.strip():
        return "rejection without a diagnostic"
    return None


def load_frame(frame, width, height):
    if not frame.is_file():
        raise Fault("bad-frame", "exit 0 without a frame")
    try:
        rows = read_pfm(frame, width, height)
    except AssertionError as exc:
        raise Fault("bad-frame", str(exc)) from None
    # PFM scanlines run bottom-up; checkers see the image top-down.
    pixels = [v for y in reversed(range(height)) for p in rows[y * width:(y + 1) * width] for v in p]
    return tuple(pixels)


def last_line(text):
    lines = text.strip().splitlines()
    return lines[-1][:200] if lines else ""


def rng_for(family, name, seed, index):
    # Each case is independent of suite order, of --only and of other families.
    return random.Random(f"blackbox:{family}:{name}:{seed}:{index}")


def validated_case(case):
    if not isinstance(case, dict) or not all(
            isinstance(k, str) and type(v) is int and v >= 0 for k, v in case.items()):
        raise TypeError(f"property case must be a flat dict of nonnegative ints, got {case!r}")
    return dict(case)


def validated_input(item):
    if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], bytes)
            and isinstance(item[1], bool)):
        raise TypeError(f"fuzzer must return (bytes, bool), got {type(item).__name__}")
    return item


# A failure is (signature, message). Shrinking only keeps trials with the same signature.

def property_failure(runner, check, case):
    runner.log = []
    try:
        check(dict(case), runner.render)
    except (AssertionError, Fault) as exc:
        sites = tuple((f.filename, f.lineno) for f in traceback.extract_tb(exc.__traceback__)
                      if f.filename != __file__)
        kind = exc.kind if isinstance(exc, Fault) else "property"
        detail = exc.message if isinstance(exc, Fault) else " ".join(str(exc).split())
        return (kind, sites, panic_site(exc)), f"{kind}: {detail}"[:600]
    return None


def fuzz_failure(runner, data, expect_reject, name=None):
    runner.log = []
    try:
        code, diagnostic, frame = runner.run(data, **FRAME)
        if code and name in {"invalid-shader", "invalid-shader-emission", "invalid-shader-noise",
                             "invalid-shader-math"}:
            material = "other" if b"node other " in data else "paint"
            if "shader" not in diagnostic.lower() or material not in diagnostic:
                return ("missing-context",), f"missing shader or material name in {last_line(diagnostic)!r}"
        if code == 0 and expect_reject:
            return ("unexpected-accept",), "unexpected-accept: exit 0 for a scene that must be rejected"
        if code == 0:
            load_frame(frame, FRAME["width"], FRAME["height"])
    except Fault as exc:
        return (exc.kind, panic_site(exc)), f"{exc.kind}: {exc.message}"[:600]
    return None


def panic_site(exc):
    return exc.message if isinstance(exc, Fault) and exc.kind in ("panic", "crash") else None


class Budget:
    def __init__(self, trials):
        self.trials, self.deadline = trials, time.monotonic() + SHRINK_SECONDS

    def take(self):
        self.trials -= 1
        return self.trials >= 0 and time.monotonic() < self.deadline


def shrink_case(runner, check, case, failed):
    """Greedily lower integer parameters while the same assertion keeps failing."""
    best, best_log, budget = (case, failed), runner.log, Budget(SHRINK_TRIALS)
    changed = True
    while changed:
        changed = False
        for key in sorted(best[0]):
            n = best[0][key]
            for value in dict.fromkeys(v for v in (0, n // 2, n - 1) if 0 <= v < n):
                if not budget.take():
                    return best, best_log
                trial = dict(best[0], **{key: value})
                result = property_failure(runner, check, trial)
                if result and result[0] == best[1][0]:
                    best, best_log, changed = (trial, result), runner.log, True
                    break
    return best, best_log


def ddmin(runner, data, expect_reject, failed):
    """Line-granular delta debugging; keeps line endings and the failure signature."""
    lines, best, best_log = data.splitlines(keepends=True), failed, runner.log
    budget, n = Budget(2 * SHRINK_TRIALS), 2
    while len(lines) >= 2:
        chunk = math.ceil(len(lines) / n)
        for start in range(0, len(lines), chunk):
            if not budget.take():
                return b"".join(lines), best, best_log
            trial = lines[:start] + lines[start + chunk:]
            result = fuzz_failure(runner, b"".join(trial), expect_reject)
            if result and result[0] == failed[0]:
                lines, best, best_log, n = trial, result, runner.log, max(n - 1, 2)
                break
        else:
            if n >= len(lines):
                break
            n = min(len(lines), 2 * n)
    return b"".join(lines), best, best_log


def save(args, record, logs):
    args.artifacts.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{record['family']}-{record['name']}-{record['seed']}-{record['index']}")
    from saved_artifacts import failure_dir
    out = failure_dir(args.artifacts, slug + "-")
    record["commands"] = {}
    for stage, log in logs.items():
        (out / stage).mkdir()
        record["commands"][stage] = []
        for i, entry in enumerate(log, 1):
            scene = out / stage / f"scene-{i:02}.br"
            scene.write_bytes(entry["scene"])
            (out / stage / f"stderr-{i:02}.txt").write_bytes(entry["stderr"] or b"")
            record["commands"][stage].append(dict(
                command=shlex.join([str(args.exe), str(scene), str(out / stage / f"frame-{i:02}.pfm"),
                                    *entry["args"]]),
                returncode=entry["returncode"],
                stderr=(entry["stderr"] or b"").decode("utf-8", "replace")[-4000:]))
    path = out / "failure.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def encode_input(data, expect_reject):
    return dict(scene_base64=base64.b64encode(data).decode("ascii"), expect_reject=expect_reject)


def run_case(args, runner, family, name, seed, index, value, shrink):
    """Return the failure.json path for a failing case, else None."""
    record = dict(version=1, family=family, name=name, seed=seed, index=index, frame=FRAME)
    if family == "property":
        check = PROPERTIES[name][1]
        failed = property_failure(runner, check, value)
        if not failed:
            return None
        logs = {"original": runner.log}
        reduced = value
        if shrink:
            (reduced, failed), logs["reduced"] = shrink_case(runner, check, value, failed)
        record.update(original=dict(case=value), replay=dict(case=reduced))
    else:
        data, expect_reject = value
        failed = fuzz_failure(runner, data, expect_reject, name)
        if not failed:
            return None
        logs = {"original": runner.log}
        reduced = data
        if shrink and failed[0][0] in REDUCIBLE:
            reduced, failed, logs["reduced"] = ddmin(runner, data, expect_reject, failed)
        record.update(original=encode_input(data, expect_reject), replay=encode_input(reduced, expect_reject))
    record.update(kind=failed[0][0], message=failed[1])
    return save(args, record, logs)


def load_replay(path):
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        family, name, replay = record["family"], record["name"], record["replay"]
        seed, index = int(record["seed"]), int(record["index"])
        if family == "property":
            value = validated_case(replay["case"])
        elif family == "fuzz":
            value = validated_input((base64.b64decode(replay["scene_base64"], validate=True), replay["expect_reject"]))
        else:
            raise ValueError(f"unknown family {family!r}")
        if family == "property" and name not in PROPERTIES:
            raise ValueError(f"property {name!r} no longer exists")
        return family, name, seed, index, value
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"blackbox: cannot replay {path}: {exc}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("-v", "--verbose", action="store_true", help="show every failure in full")
    parser.add_argument("--extended", action="store_true", help="20 cases per property, 60 per fuzzer")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--artifacts", type=Path, default=Path("build/blackbox"))
    parser.add_argument("--replay", type=Path, metavar="FAILURE_JSON")
    parser.add_argument("--only", metavar="NAME", choices=sorted(set(PROPERTIES) | set(FUZZERS)),
                        help="choose one family: %(choices)s")
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds per renderer call")
    parser.add_argument("--cold-timeout", type=float, default=300.0, metavar="SECONDS",
                        help="a call may take this long when its repeat then exits within --timeout "
                             "(first use of a GPU kernel); 0 allows no slow first call (default 300)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so assertions are enabled")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not math.isfinite(args.cold_timeout) or (args.cold_timeout and args.cold_timeout < args.timeout):
        parser.error("--cold-timeout must be 0 or at least --timeout")
    try:
        args.exe = args.exe.resolve(strict=True)
    except OSError as exc:
        parser.error(f"renderer: {exc}")
    if args.replay:
        cases = [load_replay(args.replay)]
    else:
        per = {"property": 20, "fuzz": 60} if args.extended else {"property": 2, "fuzz": 3}
        families = [("property", PROPERTIES), ("fuzz", FUZZERS)]
        names = [(f, n) for f, registry in families for n in sorted(registry)]
        if args.only:
            names = [(f, n) for f, n in names if n == args.only]
        cases = ((f, n, args.seed, i, None) for f, n in names for i in range(per[f]))
    failures, ran, skip = [], 0, set()
    with tempfile.TemporaryDirectory(prefix="br-blackbox-") as tmp:
        runner = Runner(args.exe, Path(tmp), args.timeout, args.cold_timeout)
        for family, name, seed, index, value in cases:
            if (family, name) in skip:
                continue
            if value is None:
                rng = rng_for(family, name, seed, index)
                if family == "property":
                    value = validated_case(PROPERTIES[name][0](rng, index))
                else:
                    value = validated_input(FUZZERS[name](rng, index))
            ran += 1
            path = run_case(args, runner, family, name, seed, index, value, shrink=not args.replay)
            if path:
                record = json.loads(path.read_text(encoding="utf-8"))
                if args.verbose or len(failures) < 3:
                    message = record["message"]
                    if not args.verbose:
                        message = " ".join(message.split())
                        if len(message) > 240:
                            message = message[:237] + "..."
                    print(f"FAIL {family} {name} seed={seed} index={index} {message}\n"
                          f"  artifacts {path.parent}\n"
                          f"  replay python3 tests/blackbox.py {shlex.quote(str(args.exe))} "
                          f"--replay {shlex.quote(str(path))}", file=sys.stderr)
                failures.append(path)
                skip.add((family, name))  # One reduced failure per generator is enough.
    if len(failures) > 3 and not args.verbose:
        print(f"Showing 3 failures. All artifacts: {args.artifacts}", file=sys.stderr)
    if runner.slow:
        print(f"blackbox: slow first calls: {len(runner.slow)}, longest {max(runner.slow):.0f} s; "
              f"each was repeated under the {args.timeout:g} s limit", file=sys.stderr)
    print(f"blackbox: {ran} cases, {len(failures)} failed", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
