"""Optional br film stage, embedded in the executable. Input/output are RGB32F planes."""
import array
import ctypes as c
import ctypes.util
import os
from pathlib import Path
import sys


def oidn(width, height, planes):
    # OIDN 2 C API. A CPU device accepts shared host pointers directly.
    name = os.environ.get("BR_OIDN_LIBRARY") or ctypes.util.find_library("OpenImageDenoise")
    lib = c.CDLL(name or "/Applications/Blender.app/Contents/Resources/lib/libOpenImageDenoise.dylib")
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


def agx(pixels):
    import PyOpenColorIO as ocio
    import numpy as np
    path = os.environ.get("OCIO")
    if not path:
        root = Path("/Applications/Blender.app/Contents/Resources")
        path = root / "5.3/datafiles/colormanagement/config.ocio"
    config = ocio.Config.CreateFromFile(str(path))
    processor = config.getProcessor("scene_linear", "sRGB", "AgX", ocio.TRANSFORM_DIR_FORWARD)
    processor.getDefaultCPUProcessor().applyRGB(np.frombuffer(pixels, dtype=np.float32).reshape(-1, 3))
    return pixels


if __name__ == "__main__":
    mode, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    inputs = []
    for _ in range(3 if mode == "oidn" else 1):
        plane = array.array("f")
        plane.fromfile(sys.stdin.buffer, 3 * w * h)
        inputs.append(plane)
    result = oidn(w, h, inputs) if mode == "oidn" else agx(inputs[0])
    result.tofile(sys.stdout.buffer)
