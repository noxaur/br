"""Partition the br test CPU plan across GitHub Actions runners."""
import argparse
import json
import os
import sys

import check


# Only the build job compiles the release renderer. These checks can run
# without it, starting at the same time as the build.
INDEPENDENT = {
    "build": set(),
    "offline": {"corpus-farm", "corpus-reverse", "scene-tests", "corpus-catalog", "corpus-cli",
                "corpus-bias", "unit", "regression-tools", "silhouette"},
}
# Isolate the expensive frozen comparisons. New CPU checks automatically
# join the general shard, including checks with a Blender-free fallback.
RENDER = {
    "quality": {"format", "clippy"},
    "glass-paths": {"glass-paths"},
    "glass": {"glass-points"},
    "clamp-paths": {"clamp-paths", "glass-parity"},
    "clamp-selection": {"clamp-selection"},
    "materials": {"transmission", "coat", "hair", "portal-mirror", "portal-mix", "portal-emission"},
    "smoke": {"cli-args", "blackbox", "camera-shift", "dense", "cycles-correctness", "water-paths"},
    "general": set(),
}


def partition():
    _, builds, checks = check.backend_plan("cpu")
    groups = INDEPENDENT | RENDER
    owners = {}
    for group, names in groups.items():
        for name in names:
            if name in owners:
                sys.exit(f"duplicate CI assignment for {name}")
            owners[name] = group
    unknown = owners.keys() - {step.name for step in checks}
    if unknown:
        sys.exit(f"unknown CPU checks in CI: {sorted(unknown)}")
    # Start the two long checks first. The unit suite can use the CPU
    # during the synthetic farm's 230 seconds of reconnect waits.
    checks.sort(key=lambda step: step.name not in {"corpus-farm", "unit"})
    result = {group: [] for group in groups}
    for step in checks:
        group = result[owners.get(step.name, "general")]
        if step.name == "unit":
            # The existing two slots can run separate unittest processes.
            # Reuse the local discovery arguments, including the file pattern.
            if step.cmd[1:4] != ["-m", "unittest", "discover"]:
                sys.exit("expected unittest discovery for unit")
            for part in ("jobs", "other"):
                cmd = [step.cmd[0], "tools/ci_unit.py", part, *step.cmd[3:]]
                group.append(step._replace(name="unit-" + part, cmd=cmd))
        elif step.name == "corpus-farm":
            # Start the longest reconnect wait before the shorter checks.
            group.insert(0, step)
        else:
            group.append(step)
    # Share the 23 comparisons with two shorter jobs. Keep each pair of
    # seeds together and spread adjacent roulette cases across the jobs.
    clamp = next(step for step in result["clamp-paths"] if step.name == "clamp-paths")
    result["clamp-paths"].remove(clamp)
    destinations = ("smoke", "general", "clamp-paths")
    for index, group in enumerate(destinations, 1):
        shard = f"{index}/{len(destinations)}"
        result[group].append(clamp._replace(cmd=[*clamp.cmd, "--shard", shard]))
    return builds, result


def main():
    builds, groups = partition()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--matrix", action="store_true", help="print the render job names as JSON")
    mode.add_argument("--list", action="store_true", help="print each job and its CPU checks")
    mode.add_argument("--run", choices=groups, metavar="JOB", help="run one job, using build/br for render jobs")
    args = parser.parse_args()
    if args.matrix:
        print(json.dumps(list(RENDER)))
        return 0
    if args.list:
        for group, steps in groups.items():
            for step in (builds if group == "build" else []) + steps:
                detail = step.cmd[-1:] if step.name == "clamp-paths" else []
                print(group, step.name, *detail)
        return 0
    if args.run in RENDER and not os.access("build/br", os.X_OK):
        parser.error("build/br is missing or not executable; run make build/br first")
    steps = ([], builds if args.run == "build" else [], groups[args.run])
    with check.progress(lambda: f"Running {args.run}"):
        return check.execute("test", steps=steps, verbose=True, env=dict(os.environ, BR_CHECK_JOBS="2"))


if __name__ == "__main__":
    sys.exit(main())
