"""Generated public renderer contracts. Run python3 tests/properties.py build/br."""
import argparse
from pathlib import Path
import random
import shlex
import sys
import traceback

from cycles_parity import Render
import property_geometry
import property_inputs
import property_lights


PROPERTIES = {}
for module in (property_geometry, property_inputs, property_lights):
    for name, pair in module.PROPERTIES.items():
        if name in PROPERTIES:
            raise ValueError(f"duplicate property {name}")
        PROPERTIES[name] = pair


def generate(name, seed, index):
    # Each case is independent of suite order and of the number of earlier draws.
    rng = random.Random(f"{name}:{seed}:{index}")
    return PROPERTIES[name][0](rng, index)


def failure(check, case, render):
    try:
        check(case, render)
    except AssertionError as exc:
        # Keep the same failing assertion when shrinking. An invalid scene or
        # a different failed control must never replace a radiometric failure.
        sites = [(frame.filename, frame.lineno) for frame in traceback.extract_tb(exc.__traceback__)]
        return sites, " ".join(str(exc).split())
    return None


def shrink(check, case, render, failed, budget=48):
    """Greedily simplify integer parameters, bounded even on slow devices."""
    while budget:
        changed = False
        for key in sorted(case):
            n = case[key]
            if not n:
                continue
            for value in dict.fromkeys((0, n // 2, n - 1)):
                trial = dict(case, **{key: value})
                result = failure(check, trial, render)
                budget -= 1
                if result and result[0] == failed[0]:
                    case, failed, changed = trial, result, True
                    break
                if not budget:
                    break
            if not budget:
                break
        if not changed:
            break
    return case, failed[1]


def replay(token):
    try:
        name, seed, index, *values = token.split(":")
        seed, index = int(seed), int(index)
        if name not in PROPERTIES or index < 0:
            raise ValueError
        case = generate(name, seed, index)
        if values:
            if len(values) != len(case):
                raise ValueError
            for key, value in zip(sorted(case), map(int, values)):
                if not 0 <= value <= case[key]:
                    raise ValueError
                case[key] = value
        return name, seed, index, case
    except ValueError:
        raise argparse.ArgumentTypeError("expected NAME:SEED:INDEX or a printed replay token") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--cases", type=int, default=6, help="cases per property, including edges")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--property", choices=sorted(PROPERTIES))
    mode.add_argument("--replay", type=replay, metavar="NAME:SEED:INDEX[:VALUES...]")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so property assertions are enabled")
    if args.cases < 1:
        parser.error("--cases must be positive")
    names = [args.property] if args.property else sorted(PROPERTIES)
    cases = [args.replay] if args.replay else (
        (name, args.seed, i, generate(name, args.seed, i)) for name in names for i in range(args.cases))
    with Render(args.exe) as render:
        for name, seed, index, case in cases:
            check = PROPERTIES[name][1]
            label = f"{name}:{seed}:{index}"
            if args.verbose:
                print(label, case, file=sys.stderr)
            try:
                failed = failure(check, case, render)
            except Exception:
                print(f"error running {name}; replay with --replay {label}", file=sys.stderr)
                raise
            if failed:
                if not args.replay:
                    case, message = shrink(check, case, render, failed)
                else:
                    message = failed[1]
                token = ":".join([label] + [str(case[k]) for k in sorted(case)])
                exe = Path(args.exe)
                # Remote scratch is gone by the time the caller sees the failure.
                if exe.parent.name == "build":
                    exe = Path("build") / exe.name
                print(f"property failed; replay python3 tests/properties.py {shlex.quote(str(exe))} "
                      f"--replay {token}; {message}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as exc:
        sys.exit(f"properties: {exc}")
