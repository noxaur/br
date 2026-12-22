"""Local Blender renders and the optional OpenTUI render view."""
import argparse
from contextlib import nullcontext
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


def launch(args, root, backends, headless=None):
    parser = argparse.ArgumentParser(prog=f"br {headless or 'tui'}",
                                     description="Render a .blend with its saved settings." if headless else
                                     "Preview a .br or .blend in the terminal. Blender settings override defaults.")
    parser.add_argument("scene", type=Path, nargs="?", default=root / "scenes/room.br")
    parser.add_argument("-o", "--output", type=Path, help="output PFM or EXR" if headless else "output PFM")
    if headless:
        parser.set_defaults(backend=headless)
    else:
        parser.add_argument("--backend", choices=list(backends), default="cpu")
        parser.add_argument("--image", choices=["auto", "kitty", "sixel", "blocks"], default="auto")
    parser.add_argument("--evaluated", action="store_true", help="use Blender for evaluated geometry and shaders")
    parser.add_argument("--linear", action="store_true", help="skip saved display transforms")
    parser.add_argument("--no-denoise", action="store_true", help="skip saved denoising")
    parser.add_argument("--size", metavar="WxH", help="frame size (.br default 640x480)")
    parser.add_argument("--spp", type=cli_int, help="samples per pixel (.br default 32)")
    parser.add_argument("--depth", type=cli_int, help="path depth (.br default 4)")
    parser.add_argument("--seed", type=cli_int, help="sampling seed (.br default 37)")
    opt = parser.parse_args(args)
    if not opt.scene.is_file():
        parser.error(f"scene not found: {opt.scene}")
    suffix = ".pfm" if headless else "-tui.pfm"
    output = opt.output or root / "build" / (opt.scene.stem + suffix)
    extensions = (".pfm", ".exr") if headless else (".pfm",)
    if output.suffix.lower() not in extensions or output.resolve() == opt.scene.resolve() or output.is_dir():
        parser.error("choose a " + " or ".join(extensions) + " file distinct from the input")
    if not os.access(backends[opt.backend], os.X_OK):
        parser.error(f"build the renderer first with make build/{backends[opt.backend].name}")
    if not output.parent.is_dir():
        parser.error(f"missing output directory: {output.parent}")
    binary = root / "build/br-tui"
    if not headless:
        if not sys.stdin.isatty() or not sys.stdout.isatty() or os.getenv("TERM") == "dumb":
            parser.error("use an interactive terminal or run br cpu|metal|cuda for headless rendering")
        if not os.access(binary, os.X_OK):
            parser.error("build the interactive preview first with make build/br-tui")
    if opt.size is not None:
        try:
            width, height = map(cli_int, opt.size.lower().split("x"))
        except (ValueError, argparse.ArgumentTypeError):
            parser.error("expected --size WIDTHxHEIGHT")
    blend = opt.scene.suffix.lower() == ".blend"
    if blend:
        from tools.blend_render import export_frame, native_frame
        if not headless and not opt.evaluated:
            print("br: native preview supports selected modifiers and animation. Use --evaluated for Blender evaluation.",
                  file=sys.stderr, flush=True)
        source = (export_frame(root, opt.scene) if opt.evaluated else
                  native_frame(backends[opt.backend], opt.scene))
    else:
        if opt.evaluated or opt.linear or opt.no_denoise:
            parser.error("--evaluated, --linear and --no-denoise require a .blend input")
        source = nullcontext((opt.scene, dict(width=640, height=480, spp=32, depth=4, seed=37), []))
    with source as (scene, settings, film):
        if blend:
            from tools.blend_render import film_options
            film = film_options(film, opt.linear, opt.no_denoise)
        if opt.size is None:
            width, height = settings["width"], settings["height"]
        for key in ("spp", "depth", "seed"):
            if getattr(opt, key) is None:
                setattr(opt, key, settings[key])
        if not (1 <= width <= 16384 and 1 <= height <= 16384 and 1 <= opt.spp <= 1000000
                and 1 <= opt.depth <= 128 and 0 <= opt.seed < 2**31):
            parser.error("invalid dimensions, samples, depth or seed")
        if blend:
            print(f"br: {width}x{height}, {opt.spp} spp, depth {opt.depth}, seed {opt.seed} → {output}",
                  file=sys.stderr, flush=True)
        if headless:
            values = [width, height, opt.spp, opt.depth, opt.seed]
            command = [root / "br", opt.backend, *film, scene, output, *map(str, values)]
        else:
            config = dict(launcher=str(root / "br"), model=cpu_model(opt.backend), scene=str(scene.absolute()),
                          output=str(output) if opt.output else os.path.relpath(output),
                          backend=opt.backend, image=opt.image, width=width, height=height,
                          spp=opt.spp, depth=opt.depth, seed=opt.seed, film=film)
            command = [str(binary), json.dumps(config)]
            if not opt.evaluated:
                os.execv(binary, command)
        # Keep the temporary scene alive through TUI reruns.
        status = subprocess.call(command)
        sys.exit(status if status >= 0 else 128 - status)


def cpu_model(backend):
    model = platform.processor()
    if backend == "cpu":
        try:
            if sys.platform == "darwin":
                model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            elif sys.platform.startswith("linux"):
                with open("/proc/cpuinfo") as info:
                    model = next((line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), model)
        except (OSError, subprocess.CalledProcessError):
            pass
    return model
