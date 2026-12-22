"""Exercise ./br tui over a PTY, including the actual terminal graphics stream."""
import argparse
import base64
from contextlib import contextmanager
import errno
import fcntl
import os
from pathlib import Path
import pty
import re
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time

import pyte

from cycles_parity import read_pfm

ROOT = Path(__file__).resolve().parents[1]
BR = ROOT / "br"
BRAILLE = re.compile("[\u2800-\u28ff]")
GRAPHICS = re.compile(rb"\x1b(?:_G|P)(.*?)\x1b\\", re.S)


def size(fd, columns, rows):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))


class Display:
    def __init__(self):
        self.screen = pyte.Screen(110, 34)
        self.stream = pyte.ByteStream(self.screen)
        self.frames = []
        self.placements = []
        self.sixels = []
        self.pending = b""
        self.upload = b""

    def graphics(self, match):
        command = match[1]
        if command.startswith(b'0;1;0q"'):
            self.sixels.append(command)
        if not match[0].startswith(b"\x1b_G"):
            return b""
        header, _, data = command.partition(b";")
        args = dict(field.split(b"=", 1) for field in header.split(b","))
        action = args.get(b"a")
        if action == b"p":
            self.placements.append((int(args[b"c"]), int(args[b"r"])))
        if action == b"t":
            assert (args[b"f"], args[b"s"], args[b"v"]) == (b"24", b"64", b"48")
        if action == b"t" or self.upload:
            self.upload += data
            if args.get(b"m") != b"1":
                rgb = base64.b64decode(self.upload, validate=True)
                assert len(rgb) == 64 * 48 * 3
                self.frames.append(rgb)
                self.upload = b""
        return b""

    def feed(self, chunk):
        # Strip complete graphics commands before passing the text layer to pyte.
        assert not re.search(rb"\x1b\[\?100[023]h", self.pending + chunk), "mouse tracking enabled"
        self.pending += chunk
        end = self.pending.rfind(b"\x1b[?2026l")
        if end >= 0:
            end += len(b"\x1b[?2026l")
            self.stream.feed(GRAPHICS.sub(self.graphics, self.pending[:end]))
            self.pending = self.pending[end:]


@contextmanager
def terminal(*args, term="xterm-256color", program=""):
    fd, slave = pty.openpty()
    size(fd, 110, 34)
    env = {**os.environ, "TERM": term, "COLORTERM": "truecolor", "TERM_PROGRAM": program}
    for key in ("TMUX", "STY", "KITTY_WINDOW_ID", "WEZTERM_PANE", "GHOSTTY_RESOURCES_DIR"):
        env.pop(key, None)
    proc = subprocess.Popen([BR, "tui", *args], stdin=slave, stdout=slave, stderr=slave, env=env)
    os.close(slave)
    view = Display()
    reported_size = False

    def expect(label, row=None):
        nonlocal reported_size
        deadline = time.monotonic() + 30
        while label not in ("\n".join(view.screen.display) if row is None else view.screen.display[row]):
            if proc.poll() is not None or time.monotonic() >= deadline:
                raise AssertionError(f"missing {label!r} on terminal: {view.screen.display!r}")
            if select.select([fd], [], [], 0.2)[0]:
                chunk = os.read(fd, 65536)
                if program == "iTerm.app" and not reported_size and b"\x1b[14t" in view.pending + chunk:
                    os.write(fd, b"\x1b[4;680;1100t")
                    reported_size = True
                view.feed(chunk)
        return "\n".join(view.screen.display)

    try:
        yield fd, proc, view, expect
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(fd)


def quit_view(fd, proc, kitty=False, key=b"q"):
    os.write(fd, key)
    reset = bytearray()
    while select.select([fd], [], [], 5)[0]:
        try:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            reset.extend(chunk)
        except OSError as exc:
            if exc.errno != errno.EIO:
                raise
            break
    code = proc.wait(timeout=5)
    assert b"\x1b[?1049l" in reset and b"\x1b[?25h" in reset
    if kitty:
        assert b"\x1b_Ga=d,d=I" in reset
    return code


def display_rgb(pixels, stops=0):
    def srgb(x):
        v = min(1, max(0, x * 2**stops))
        return round(255 * (12.92 * v if v < .0031308 else 1.055 * v**(1 / 2.4) - .055))

    return bytes(srgb(v) for y in reversed(range(48)) for pixel in pixels[y*64:(y+1)*64] for v in pixel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=("metal", "cuda"), help="also exercise the local GPU backend")
    gpu = parser.parse_args().gpu
    scene = ROOT / "scenes/room.br"
    with tempfile.TemporaryDirectory() as tmp:
        frame, reference = Path(tmp) / "ui.pfm", Path(tmp) / "cpu.pfm"
        frame.write_bytes(b"previous output")
        args = (scene, "-o", frame, "--size", "64x48")
        with terminal(*args, "--spp", "9", term="xterm-kitty") as (fd, proc, view, expect):
            expect("Rendering")
            os.write(fd, b"c")
            expect("Cancelled")
            assert frame.read_bytes() == b"previous output"
            os.write(fd, b"r")
            live = expect("1 / 9 spp")
            assert re.search(r"ETA +[\d.]+ (?:ms|s)", live), live
            assert not BRAILLE.search(live) and "PFM size" not in live
            assert view.frames and view.placements
            text = expect("Complete")
            assert all(s in text for s in ("100%", "9 / 9 spp", "Kitty", "Elapsed", "Samples/s", "Saved"))
            assert len(set(view.frames)) > 1
            assert "▀" not in text and "▄" not in text
            assert not BRAILLE.search(text) and "ETA" not in text and "Console (Focused)" not in text
            assert re.search(r"PFM size +36\.0 KiB", text), text
            assert re.search(r"Threads +[1-9]\d*", text), text
            assert re.search(r"Peak host RAM +[\d.]+ [KMG]iB", text), text
            assert re.search(r"Total CPU time +[\d.]+ (?:ms|s)", text), text
            assert re.search(r"\S.+ +CPU +│", text) and "GPU" not in text
            actual = read_pfm(frame, 64, 48)
            assert view.frames[-1] == display_rgb(actual)
            os.write(fd, b"+")
            expect("+0.5")
            assert view.frames[-1] == display_rgb(actual, .5)
            size(fd, 74, 21)
            view.screen.resize(lines=21, columns=74)
            proc.send_signal(signal.SIGWINCH)
            short = expect("room.br", row=1)
            assert all(s in short for s in ("9 / 9 spp", "Samples/s", "Elapsed", "CPU", "Threads",
                                             "Peak host RAM", "Kitty", "+0.5 EV", "Saved", "q quit")), short
            size(fd, 52, 20)
            view.screen.resize(lines=20, columns=52)
            proc.send_signal(signal.SIGWINCH)
            compact = expect("Complete  100%")
            assert not BRAILLE.search(compact) and "q quit" in compact
            assert view.placements[-1][0] <= 48 and view.placements[-1][1] <= 13
            assert quit_view(fd, proc, kitty=True) == 0

        subprocess.run([BR, "cpu", scene, reference, "64", "48", "9", "4", "37"], check=True)
        actual, expected = read_pfm(frame, 64, 48), read_pfm(reference, 64, 48)
        assert max(abs(x - y) for a, b in zip(actual, expected) for x, y in zip(a, b)) < 1e-6

        # The first sample, two-sample ranges and a shorter final range must
        # contribute in proportion to their sample counts, even after changing EV.
        with terminal(*args, "--spp", "34", "--seed", "83", term="xterm-kitty") as (fd, proc, view, expect):
            expect("1 / 34 spp")
            os.write(fd, b"-")
            expect("-0.5 EV")
            expect("Complete")
            actual = read_pfm(frame, 64, 48)
            assert view.frames[-1] == display_rgb(actual, -.5)
            assert quit_view(fd, proc, kitty=True) == 0
        subprocess.run([BR, "cpu", scene, reference, "64", "48", "34", "4", "83"], check=True)
        expected = read_pfm(reference, 64, 48)
        assert max(abs(x - y) for a, b in zip(actual, expected) for x, y in zip(a, b)) < 1e-6

        if gpu:
            with terminal(*args, "--backend", gpu, "--spp", "3", term="xterm-kitty") as (fd, proc, view, expect):
                text = expect("Complete")
                label, memory = ("Metal", "Metal allocated") if gpu == "metal" else ("CUDA", "VRAM total")
                assert f"GPU · {label}" in text and "Unknown device" not in text, text
                assert re.search(rf"{memory} +[\d.]+ [KMG]iB", text), text
                assert "Threads" not in text and not BRAILLE.search(text)
                assert "Peak host RAM" in text and "Total CPU time" in text
                assert view.frames[-1] == display_rgb(read_pfm(frame, 64, 48))
                assert quit_view(fd, proc, kitty=True) == 0

        for flags, term in [((), "xterm-256color"), (("--image", "blocks"), "xterm-kitty")]:
            with terminal(*args, "--spp", "1", *flags, term=term) as (fd, proc, view, expect):
                text = expect("Complete")
                assert "Blocks" in text and ("▀" in text or "▄" in text)
                assert not view.frames and not view.sixels
                assert quit_view(fd, proc) == 0
        with terminal(*args, "--spp", "1", "--image", "kitty") as (fd, proc, view, expect):
            expect("Complete")
            assert view.frames[-1] == display_rgb(read_pfm(frame, 64, 48))
            assert quit_view(fd, proc, kitty=True) == 0
        with terminal(*args, "--spp", "3", program="iTerm.app") as (fd, proc, view, expect):
            assert "Sixel" in expect("Complete") and len(set(view.sixels)) > 1
            assert quit_view(fd, proc) == 0

        # Sixel needs pixel dimensions. A late terminal reply can change the
        # actual image protocol even after the final sample has been saved.
        for flags in [(), ("--image", "sixel")]:
            with terminal(*args, "--spp", "1", *flags) as (fd, proc, view, expect):
                text = expect("Complete")
                assert "Blocks" in text and ("▀" in text or "▄" in text)
                os.write(fd, b"\x1b[4;680;1100t\x1b[?1;2;4c")
                expect("Sixel")
                os.write(fd, b"=")
                expect("+0.5 EV")
                assert view.sixels
                assert quit_view(fd, proc, key=b"Q") == 0

        previous = frame.read_bytes()
        with terminal(*args, "--spp", "32", term="xterm-kitty") as (fd, proc, view, expect):
            expect("1 / 32 spp")
            size(fd, 30, 8)
            view.screen.resize(lines=8, columns=30)
            proc.send_signal(signal.SIGWINCH)
            tiny = expect("·  q quit")
            assert "Rendering" in tiny and not BRAILLE.search(tiny)
            assert quit_view(fd, proc) == 0
            assert frame.read_bytes() == previous

        invalid = Path(tmp) / "invalid.br"
        invalid.write_text("not-a-scene\n")
        with terminal(invalid, "-o", frame, "--size", "16x16") as (fd, proc, _, expect):
            expect("Failed")
            assert quit_view(fd, proc) == 1
            assert frame.read_bytes() == previous
        assert not list(Path(tmp).glob(".br-tui-*"))


if __name__ == "__main__":
    main()
