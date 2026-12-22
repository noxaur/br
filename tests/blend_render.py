"""Black-box checks for direct Blender input. Requires Blender and pyte."""
from pathlib import Path
import gzip
import json
import os
import struct
import subprocess
import tempfile

from tui_smoke import BR, terminal, quit_view


def native_checks(source, output, reference):
    # A Blender executable on PATH must never be invoked, even on malformed input.
    marker = source.parent / "invoked"
    trap = source.parent / "blender"
    trap.write_text('#!/bin/sh\ntouch "$MARKER"\nexit 99\n')
    trap.chmod(0o755)
    old_path = os.environ["PATH"]
    os.environ.update(PATH=f"{source.parent}:{old_path}", MARKER=str(marker))
    try:
        # Compare scene geometry through the public depth pass, including the
        # saved camera, filter, object transform and mesh coordinates.
        def depth(path):
            subprocess.run([BR, "cpu", "--pass", "depth", path, output, "64", "48", "1", "3", "471"], check=True)
            return struct.unpack("<9216f", output.read_bytes().split(b"\n", 3)[3])

        expected = depth(source.with_suffix(".br"))
        actual = depth(source)
        assert max(expected) > 0
        assert max(abs(x - y) for x, y in zip(expected, actual)) < 1e-4
        zipped = source.with_name("gzip.blend")
        zipped.write_bytes(gzip.compress(source.read_bytes()))
        for path in (source, zipped, source.with_name("compressed.blend")):
            info = json.loads(subprocess.check_output([BR, "blend-info", path]))
            settings = info["render"]
            assert info["frame"] == 24 and settings["seed"] == 471
            assert (settings["width"], settings["height"], settings["spp"], settings["depth"]) == (64, 48, 3, 3)
            assert settings["denoise"] and abs(settings["adaptive"] - 0.028) < 1e-6
            subprocess.run([BR, path, "--linear", "--no-denoise", "-o", output], check=True)
            if path == source:
                reference.write_bytes(output.read_bytes())
                pixels = struct.unpack("<9216f", reference.read_bytes()[-9216*4:])
                assert max(pixels) - min(pixels) > 0.1
            assert output.read_bytes() == reference.read_bytes()
        output.unlink()
        with terminal(source, "--linear", "--no-denoise", "-o", output, term="xterm-kitty") as (fd, proc, view, expect):
            expect("Complete")
            assert quit_view(fd, proc, kitty=True) == 0
        assert output.read_bytes() == reference.read_bytes()
        # Fog Glow requires a complete frame even for the first TUI preview.
        glow = source.with_name("glow.blend")
        subprocess.run([BR, glow, "--linear", "--no-denoise", "-o", reference], check=True)
        with terminal(glow, "--linear", "--no-denoise", "-o", output, term="xterm-kitty") as (fd, proc, view, expect):
            expect("Complete")
            assert quit_view(fd, proc, kitty=True) == 0
        assert output.read_bytes() == reference.read_bytes()
        subprocess.run([BR, "cpu", source, "-o", output, "--size", "32x24", "--spp", "1",
                        "--linear", "--no-denoise", "--depth", "2", "--seed", "0"], check=True)
        assert output.read_bytes().startswith(b"PF\n32 24\n")
        previous = output.read_bytes()
        for size in (0, 12, 128, len(source.read_bytes())//2):
            broken = source.with_name("broken.blend")
            broken.write_bytes(source.read_bytes()[:size])
            result = subprocess.run([BR, broken, "-o", output], capture_output=True)
            assert result.returncode == 1 and b"error:" in result.stderr and b"panic" not in result.stderr
            assert output.read_bytes() == previous
        assert not marker.exists()
    finally:
        os.environ["PATH"] = old_path
        os.environ.pop("MARKER", None)


def main():
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "saved frame.blend"
        scene = source.with_suffix(".br")
        output = source.with_suffix(".pfm")
        reference = Path(folder) / "reference.pfm"
        setup = f"""
import bpy
s = bpy.context.scene
s.frame_set(24)
s.render.engine = 'CYCLES'
s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 128, 96, 50
s.cycles.samples, s.cycles.max_bounces, s.cycles.seed = 3, 2, 471
s.cycles.use_adaptive_sampling, s.cycles.adaptive_threshold = True, 0.028
s.cycles.use_denoising = True
s.view_settings.view_transform = 'AgX'
s.view_settings.look = 'AgX - Medium High Contrast'
s.view_settings.exposure = -0.82
bpy.ops.wm.save_as_mainfile(filepath={str(source)!r}, compress=False)
bpy.ops.wm.save_as_mainfile(filepath={str(source.with_name("compressed.blend"))!r}, compress=True)
tree = bpy.data.node_groups.new("Compositor", "CompositorNodeTree")
s.compositing_node_group = tree
s.render.use_compositing = True
tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
layers = tree.nodes.new("CompositorNodeRLayers")
glare = tree.nodes.new("CompositorNodeGlare")
glare.inputs["Type"].default_value = "Fog Glow"
glare.inputs["Quality"].default_value = "High"
glare.inputs["Threshold"].default_value = 0.0
target = tree.nodes.new("NodeGroupOutput")
tree.links.new(layers.outputs["Image"], glare.inputs["Image"])
tree.links.new(glare.outputs["Image"], target.inputs["Image"])
bpy.ops.wm.save_as_mainfile(filepath={str(source.with_name("glow.blend"))!r}, compress=True)
"""
        subprocess.run(["blender", "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python-expr", setup], check=True)
        subprocess.run([BR, "export", source, scene], check=True)
        native_checks(source, output, reference)
        film = ["--oidn", "--adaptive", "0.028", "--view", "agx", "--display", "sRGB",
                "--look", "AgX - Medium High Contrast", "--exposure", "-0.82"]
        subprocess.run([BR, "cpu", *film, scene, reference, "64", "48", "3", "3", "471"], check=True)
        subprocess.run([BR, source, "--evaluated", "-o", output], check=True)
        assert output.read_bytes() == reference.read_bytes()
        output.unlink()
        with terminal(source, "--evaluated", "-o", output, term="xterm-kitty") as (fd, proc, view, expect):
            expect("Complete")
            assert quit_view(fd, proc, kitty=True) == 0
        assert output.read_bytes() == reference.read_bytes()
        subprocess.run([BR, "cpu", source, "--evaluated", "-o", output, "--size", "32x24", "--spp", "1",
                        "--depth", "2", "--seed", "0"], check=True)
        subprocess.run([BR, "cpu", *film, scene, reference, "32", "24", "1", "2", "0"], check=True)
        assert output.read_bytes() == reference.read_bytes()


if __name__ == "__main__":
    main()
