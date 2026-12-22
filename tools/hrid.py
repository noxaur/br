"""Readable names for user-visible jobs and retained test evidence."""
from itertools import count
import os
from pathlib import Path
import re
from secrets import choice

ADJECTIVES = """
amber aqua azure bold bright brisk calm clear cobalt cold cool coral crisp dawn
deep dusty eager early fair fast fine fluffy foggy fresh frosty gentle golden
green happy hazy icy jade keen kind lazy light lilac lime lucky lunar mellow
misty noble pale peach pink polar proud purple quiet rapid red rosy royal sandy
sharp shy silver sleek slow snowy soft solar sunny swift teal tiny warm wild
""".split()
ANIMALS = """
ant badger bat bear bee beetle bison boar bobcat camel cat cobra crab crane
crow deer dog dove duck eagle elk falcon finch fox frog gecko goat goose hare
hawk heron horse ibis jay koala lark lion llama loon lynx mink mole moose moth
mouse newt orca otter owl panda parrot puma quail raven robin seal shark sheep
sloth snail sparrow stork swan tiger toad trout turtle whale wolf wren yak zebra
""".split()


def candidates(preferred=None):
    # Keep the parent's name for repeated batches and failures. For independent
    # jobs try fresh pairs first, then extend the namespace if it fills up.
    if preferred is None:
        for _ in range(16):
            name = choice(ADJECTIVES) + "-" + choice(ANIMALS)
            yield name
    else:
        name = preferred
        yield name
    for number in count(2):
        yield f"{name}-{number}"


def paths(parent, prefix, independent=False):
    run = os.environ.get("BR_TEST_RUN", "")
    preferred = None
    if not independent and re.fullmatch(r"run-[a-z]+-[a-z]+(?:-[0-9]+)?", run):
        preferred = run[4:]
    for name in candidates(preferred):
        yield Path(parent) / (prefix + name)


def directory(parent, prefix="run-", *, independent=False):
    for path in paths(parent, prefix, independent):
        try:
            path.mkdir(mode=0o700)
            return path
        except FileExistsError:
            continue


def log_file(parent, prefix):
    for path in paths(parent, prefix):
        try:
            return open(path.with_suffix(".log"), "x", opener=lambda p, flags: os.open(p, flags, 0o600))
        except FileExistsError:
            continue
