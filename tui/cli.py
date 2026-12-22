"""Argument handling for the optional OpenTUI render view."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys


def cli_int(text):
    """An integer the renderer accepts: optional leading blanks, an optional +, then ASCII digits only.

    int() would also take 4_0, non-ASCII digits and trailing blanks, which the renderer rejects."""
    body = text.lstrip()
    if not re.fullmatch(r"\+?[0-9]+", body):
        raise argparse.ArgumentTypeError("invalid integer %r: use ASCII digits" % text)
    digits = body.lstrip("+").lstrip("0") or "0"
    # Larger than every limit; also avoids Python's cap on decimal conversion length.
    return int(digits) if len(digits) <= 20 else 10 ** 20


def launch(args, root, backends):
    parser = argparse.ArgumentParser(prog="br tui", description="Render locally with a live terminal preview.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("scene", type=Path, nargs="?", default=root / "scenes/room.br", help="input scene")
    parser.add_argument("-o", "--output", type=Path, default=argparse.SUPPRESS,
                        help="replace this PFM on completion (default build/SCENE-tui.pfm)")
    parser.add_argument("--backend", choices=list(backends), default="cpu", help="local renderer")
    parser.add_argument("--image", choices=["auto", "kitty", "sixel", "blocks"], default="auto",
                        help="terminal image protocol for the live preview")
    parser.add_argument("--size", default="640x480", metavar="WxH", help="frame size")
    parser.add_argument("--spp", type=cli_int, default=32, help="samples per pixel")
    parser.add_argument("--depth", type=cli_int, default=4, help="path depth")
    parser.add_argument("--seed", type=cli_int, default=37, help="sampling seed")
    opt = parser.parse_args(args)
    try:
        width, height = map(cli_int, opt.size.lower().split("x"))
    except (ValueError, argparse.ArgumentTypeError):
        parser.error("expected --size WIDTHxHEIGHT")
    if not (1 <= width <= 16384 and 1 <= height <= 16384 and 1 <= opt.spp <= 1000000
            and 1 <= opt.depth <= 128 and 0 <= opt.seed < 2**31):
        parser.error("invalid dimensions, samples, depth or seed")
    if not opt.scene.is_file():
        parser.error(f"scene not found: {opt.scene}")
    output = getattr(opt, "output", root / "build" / f"{opt.scene.stem}-tui.pfm")
    if output.suffix.lower() != ".pfm" or output.resolve() == opt.scene.resolve() or output.is_dir():
        parser.error("choose a .pfm file distinct from the input")
    if not os.access(backends[opt.backend], os.X_OK):
        parser.error(f"build the renderer first with make build/{backends[opt.backend].name}")
    if not output.parent.is_dir():
        parser.error(f"missing output directory: {output.parent}")
    if not sys.stdin.isatty() or not sys.stdout.isatty() or os.getenv("TERM") == "dumb":
        parser.error("use an interactive terminal or run br cpu|metal|cuda for headless rendering")
    binary = root / "build/br-tui"
    if not os.access(binary, os.X_OK):
        parser.error("build the interactive preview first with make build/br-tui")
    model = platform.processor()
    if opt.backend == "cpu":
        try:
            if sys.platform == "darwin":
                model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            elif sys.platform.startswith("linux"):
                with open("/proc/cpuinfo") as info:
                    model = next((line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), model)
        except (OSError, subprocess.CalledProcessError):
            pass
    config = dict(launcher=str(root / "br"), model=model, scene=str(opt.scene.absolute()),
                  output=str(output) if hasattr(opt, "output") else os.path.relpath(output),
                  backend=opt.backend, image=opt.image, width=width, height=height,
                  spp=opt.spp, depth=opt.depth, seed=opt.seed)
    os.execv(binary, [str(binary), json.dumps(config)])
