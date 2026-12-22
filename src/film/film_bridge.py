"""Optional br film stage, embedded in the executable. Input/output are RGB32F planes."""
import array
import ctypes as c
import ctypes.util
import os
from pathlib import Path
import shutil
import sys

MAC = Path("/Applications/Blender.app/Contents/Resources")


def blender_files(relative):
    """Existing copies of a file of Blender 5.3's resources: beside the blender on PATH (a release
    folder or a system install under share/blender), then the macOS app."""
    roots = []
    found = shutil.which("blender")
    if found:
        exe = Path(os.path.realpath(found))
        roots += [exe.parent, exe.parent.parent / "share" / "blender", exe.parent.parent / "Resources"]
    roots += [Path("/usr/share/blender"), Path("/usr/local/share/blender"), MAC]
    return [root / relative for root in roots if (root / relative).is_file()]


def oidn(width, height, planes):
    # OIDN 2 C API. A CPU device accepts shared host pointers directly.
    name = os.environ.get("BR_OIDN_LIBRARY") or ctypes.util.find_library("OpenImageDenoise")
    bundled = blender_files("lib/libOpenImageDenoise.dylib") + blender_files("lib/libOpenImageDenoise.so.2")
    lib = c.CDLL(name or str((bundled or [MAC / "lib/libOpenImageDenoise.dylib"])[0]))
    ptr, size = c.c_void_p, c.c_size_t

    def bind(name, result, *args):
        fn = getattr(lib, "oidn" + name)
        fn.restype, fn.argtypes = result, args
        return fn

    error = bind("GetDeviceError", c.c_int, ptr, c.POINTER(c.c_char_p))
    device = bind("NewDevice", ptr, c.c_int)(1)

    def check():
        message = c.c_char_p()
        code = error(device, c.byref(message))
        if code:
            raise RuntimeError(f"OIDN error {code}: {message.value!r}")

    check()
    if not device:
        raise RuntimeError("OIDN CPU device unavailable")
    filt = None
    try:
        bind("CommitDevice", None, ptr)(device)
        check()
        filt = bind("NewFilter", ptr, ptr, c.c_char_p)(device, b"RT")
        check()
        if not filt:
            raise RuntimeError("OIDN RT unavailable")
        image = bind("SetSharedFilterImage", None, ptr, c.c_char_p, ptr, c.c_int, size, size, size, size, size)
        output = array.array("f", [0]) * (width * height * 3)
        for key, pixels in zip((b"color", b"albedo", b"normal", b"output"), [*planes, output]):
            image(filt, key, pixels.buffer_info()[0], 3, width, height, 0, 0, 0)
        bind("SetFilterBool", None, ptr, c.c_char_p, c.c_bool)(filt, b"hdr", True)
        bind("CommitFilter", None, ptr)(filt)
        check()
        bind("ExecuteFilter", None, ptr)(filt)
        check()
        return output
    finally:
        if filt:
            bind("ReleaseFilter", None, ptr)(filt)
        bind("ReleaseDevice", None, ptr)(device)


def agx(pixels, display="sRGB", look="", gamma=1.0):
    import PyOpenColorIO as ocio
    import numpy as np
    path = os.environ.get("OCIO")
    if not path:
        found = blender_files("5.3/datafiles/colormanagement/config.ocio")
        path = found[0] if found else MAC / "5.3/datafiles/colormanagement/config.ocio"
    config = ocio.Config.CreateFromFile(str(path))
    # Blender's display processor: the AgX view of the Display Device with the Look applied first.
    pipeline = ocio.LegacyViewingPipeline()
    pipeline.setDisplayViewTransform(ocio.DisplayViewTransform(src="scene_linear", display=display, view="AgX"))
    if look:
        pipeline.setLooksOverrideEnabled(True)
        pipeline.setLooksOverride(look)
    processor = pipeline.getProcessor(config)
    rgb = np.frombuffer(pixels, dtype=np.float32).reshape(-1, 3)
    processor.getDefaultCPUProcessor().applyRGB(rgb)
    if gamma != 1:
        # Blender's view Gamma raises display values to 1 / gamma.
        np.power(np.maximum(rgb, 0), 1 / gamma, out=rgb)
    return pixels


if __name__ == "__main__":
    mode, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    inputs = []
    for _ in range(3 if mode == "oidn" else 1):
        plane = array.array("f")
        plane.fromfile(sys.stdin.buffer, 3 * w * h)
        inputs.append(plane)
    result = oidn(w, h, inputs) if mode == "oidn" else agx(inputs[0], sys.argv[4], sys.argv[5], float(sys.argv[6]))
    result.tofile(sys.stdout.buffer)
    if mode == "oidn":
        # This one-shot bridge already released the filter and device. On Linux
        # OIDN 2.5.1 can crash during process teardown after writing a complete
        # frame. Flush the pipe and let the OS reclaim the native runtime.
        sys.stdout.buffer.flush()
        os._exit(0)
