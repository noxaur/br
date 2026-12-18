# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-executing view of the on-disk Blender data model.

Offsets are in the decoded stream. The packaged source itself is the backing
store: retaining the original container also preserves frame boundaries,
checksums, padding, packed files and data no installed Blender understands.
Never interpret an old pointer as a memory address or follow a stored path.
"""
from contextlib import contextmanager
import gzip
import hashlib
import io
import math
import re
import struct
import sys
from pathlib import Path
import zlib

FORMAT = "br-blend-index"
VERSION = 1
INDEX = "scene/serialized.json"
CHUNK = 1 << 20
ZSTD = b"\x28\xb5\x2f\xfd"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _libzstd(source):
    """Streaming fallback for worker Pythons before 3.14, including concatenated frames."""
    import ctypes as c
    from ctypes.util import find_library

    library = find_library("zstd")
    if not library and sys.platform == "darwin":
        # Apple's system Python does not search Homebrew on ARM Macs.
        library = next((p for p in ("/opt/homebrew/lib/libzstd.dylib", "/usr/local/lib/libzstd.dylib")
                        if Path(p).is_file()), None)
    require(library, "Zstandard input needs Python 3.14+, python-zstandard or libzstd")
    lib = c.CDLL(library)

    class Buffer(c.Structure):
        _fields_ = [("base", c.c_void_p), ("size", c.c_size_t), ("pos", c.c_size_t)]

    lib.ZSTD_createDStream.restype = c.c_void_p
    lib.ZSTD_freeDStream.argtypes = [c.c_void_p]
    lib.ZSTD_initDStream.argtypes = [c.c_void_p]
    lib.ZSTD_decompressStream.argtypes = [c.c_void_p, c.POINTER(Buffer), c.POINTER(Buffer)]
    lib.ZSTD_decompressStream.restype = lib.ZSTD_initDStream.restype = c.c_size_t
    lib.ZSTD_isError.argtypes = [c.c_size_t]
    state = lib.ZSTD_createDStream()
    require(state, "cannot allocate Zstandard decoder")
    try:
        require(not lib.ZSTD_isError(lib.ZSTD_initDStream(state)), "cannot initialize Zstandard decoder")
        raw = c.create_string_buffer(1 << 17)
        pending = 1
        while data := source.read(CHUNK):
            src = Buffer(c.cast(c.c_char_p(data), c.c_void_p), len(data), 0)
            while src.pos < src.size:
                dst = Buffer(c.addressof(raw), len(raw), 0)
                pending = lib.ZSTD_decompressStream(state, c.byref(dst), c.byref(src))
                require(not lib.ZSTD_isError(pending), "invalid Zstandard stream")
                if dst.pos:
                    yield raw.raw[:dst.pos]
        require(not pending, "truncated Zstandard stream")
    finally:
        lib.ZSTD_freeDStream(state)


class _Reader(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks, self.pending = chunks, b""

    def readable(self):
        return True

    def readinto(self, target):
        data = self.pending or next(self.chunks, b"")
        n = min(len(data), len(target))
        target[:n] = data[:n]
        self.pending = data[n:]
        return n

    def close(self):
        self.chunks.close()
        super().close()


@contextmanager
def decoded(path):
    with path.open("rb") as source:
        magic = source.peek(4)[:4]
        if magic[:2] == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=source) as stream:
                yield "gzip", stream
        elif magic == ZSTD:
            try:
                from compression import zstd
            except ImportError:
                try:
                    import zstandard as zstd
                except ImportError:
                    with io.BufferedReader(_Reader(_libzstd(source))) as stream:
                        yield "zstd", stream
                    return
            with zstd.open(source, "rb") as stream:
                try:
                    yield "zstd", stream
                except zstd.ZstdError as exc:
                    raise ValueError("invalid Zstandard stream") from exc
        else:
            yield "none", source


def parse_dna(data, endian, pointer):
    """Read the file's own SDNA. No hardcoded Blender type or property list."""
    pos = 0

    def marker(name):
        nonlocal pos
        pos = (pos + 3) & ~3
        require(data[pos:pos+4] == name, "invalid SDNA " + name.decode())
        pos += 4

    def number(fmt="H"):
        nonlocal pos
        result, = struct.unpack_from(endian + fmt, data, pos)
        pos += struct.calcsize(fmt)
        return result

    def strings(name):
        nonlocal pos
        marker(name)
        count = number("I")
        require(count <= 65536, "too many SDNA strings")
        values = []
        for _ in range(count):
            end = data.index(0, pos)
            values.append(data[pos:end].decode("ascii"))
            pos = end + 1
        return values

    marker(b"SDNA")
    names = strings(b"NAME")
    types = strings(b"TYPE")
    marker(b"TLEN")
    sizes = [number() for _ in types]
    marker(b"STRC")
    structs = []
    count = number("I")
    require(count <= len(types), "too many SDNA structures")
    for _ in range(count):
        kind, n = number(), number()
        fields = []
        offset = 0
        for _ in range(n):
            t, name = number(), number()
            declaration = names[name]
            length = math.prod(map(int, re.findall(r"\[(\d+)\]", declaration)))
            width = pointer if "*" in declaration else sizes[t]
            fields.append([t, name, offset, length])
            offset += width * length
        # SDNA includes explicit pad fields. Never guess layout when the sum disagrees.
        structs.append(dict(type=kind, fields=fields, exact=offset == sizes[kind]))
    return dict(names=names, types=types, sizes=sizes, structs=structs, trailing_bytes=len(data)-pos)


def _scan(stream, compression):
    position = 0
    digest = hashlib.sha256()

    def take(n):
        nonlocal position
        chunk = stream.read(n)
        require(len(chunk) == n, "truncated Blender stream at offset %d" % position)
        digest.update(chunk)
        position += n
        return chunk

    header = take(12)
    require(header.startswith(b"BLENDER"), "missing BLENDER header")
    if header[7:9].isdigit():
        require(header[7:] == b"17-01", "unknown Blender file header")
        header += take(5)
        modern = True
        endian_flag, version, pointer = header[12:13], header[13:], 8
    else:
        require(header[7:8] in (b"_", b"-"), "unknown pointer width")
        modern = False
        endian_flag, version, pointer = header[8:9], header[9:], 4 if header[7:8] == b"_" else 8
    require(endian_flag in (b"v", b"V") and version.isdigit(), "invalid Blender file header")
    endian = "<" if endian_flag == b"v" else ">"
    record = struct.Struct(endian + ("4sIQQQ" if modern else "4sIQII" if pointer == 8 else "4sIIII"))
    blocks = []
    schema = None
    while True:
        start = position
        code, first, old, second, count = record.unpack(take(record.size))
        sdna, length = (first, second) if modern else (second, first)
        if code == b"DNA1":
            require(schema is None and length <= 64 << 20, "duplicate or oversized SDNA")
            schema = parse_dna(take(length), endian, pointer)
        else:
            left = length
            while left:
                left -= len(take(min(left, CHUNK)))
        blocks.append([start, code.rstrip(b"\0").decode("latin1"), hex(old), sdna, count, length])
        if code == b"ENDB":
            break
    tail = 0
    while data := stream.read(CHUNK):
        digest.update(data)
        tail += len(data)
    require(schema is not None, "no SDNA in Blender stream")
    structs = schema["structs"]
    typed = opaque = unknown = 0
    typed_bytes = opaque_bytes = schema_bytes = 0
    covered = len(header) + tail
    for start, code, old, sdna, count, length in blocks:
        covered += record.size + length
        if code == "DNA1":
            schema_bytes += length
        elif code == "ENDB" and length == 0:
            continue
        elif sdna == 0:
            opaque += 1
            opaque_bytes += length
        elif sdna < len(structs) and structs[sdna]["exact"] and (
                count * schema["sizes"][structs[sdna]["type"]] == length):
            typed += 1
            typed_bytes += length
        else:
            unknown += 1
            opaque_bytes += length
    require(covered == position + tail, "serialized coverage mismatch")
    return dict(compression=compression, blender_version=int(version), byte_order=endian, pointer_bytes=pointer,
                header_bytes=len(header), block_header_bytes=record.size, trailing_bytes=tail,
                decoded_bytes=position + tail, decoded_sha256=digest.hexdigest(), covered_bytes=covered,
                blocks=len(blocks), typed_blocks=typed, opaque_blocks=opaque, unknown_blocks=unknown,
                typed_bytes=typed_bytes, opaque_bytes=opaque_bytes, schema_bytes=schema_bytes,
                schema_complete=not unknown and not schema["trailing_bytes"] and all(s["exact"] for s in structs),
                schema=schema, records=blocks)


def index_file(path, name, sha256, size):
    try:
        with decoded(path) as (compression, stream):
            return dict(path=name, sha256=sha256, size=size, **_scan(stream, compression))
    except (ValueError, OSError, EOFError, IndexError, OverflowError, struct.error, zlib.error) as exc:
        raise ValueError(f"cannot index {name}: {exc}") from None


def document(files):
    return dict(format=FORMAT, version=VERSION, files=files)


def summary(index):
    return document([{k: v for k, v in f.items() if k not in ("schema", "records")} for f in index["files"]])


def _value(data, kind, pointer, endian, addresses):
    if pointer:
        addr = hex(int.from_bytes(data, "little" if endian == "<" else "big"))
        return dict(address=addr, blocks=addresses.get(addr, [])) if addr != "0x0" else None
    if kind in ("float", "double") and len(data) in (4, 8):
        v, = struct.unpack(endian + ("f" if len(data) == 4 else "d"), data)
        return v if math.isfinite(v) else str(v)
    if kind in ("char", "uchar", "short", "ushort", "int", "long", "ulong", "int8_t", "uint64_t", "int64_t"):
        return int.from_bytes(data, "little" if endian == "<" else "big", signed=not kind.startswith("u"))
    return dict(hex=data.hex())


def _field(file, layout, data, path, addresses):
    schema = file["schema"]
    for step in path.split("."):
        part = re.fullmatch(r"(\w+)(?:\[(\d+)\])?", step)
        require(part is not None and layout.get("exact"), "invalid field path or opaque layout: " + path)
        found = False
        for t, name, offset, length in layout["fields"]:
            declaration = schema["names"][name]
            if declaration.lstrip("(*").split("[")[0].split(")")[0] != part[1]:
                continue
            found = True
            pointer = "*" in declaration
            width = file["pointer_bytes"] if pointer else schema["sizes"][t]
            require(width and offset + length * width <= len(data), "invalid field bounds: " + step)
            if part[2] is not None:
                i = int(part[2])
                require(i < length, "array index out of range: " + step)
                offset += i * width
                length = 1
            data = data[offset:offset + width * length]
            kind = schema["types"][t]
            layout = next((s for s in schema["structs"] if s["type"] == t), {}) if not pointer and length == 1 else {}
            break
        require(found, "unknown field: " + step)
    if kind == "char" and length > 1 and not pointer:
        return data.split(b"\0", 1)[0].decode("utf8", "surrogateescape")
    values = [_value(data[i*width:(i+1)*width], kind, pointer, file["byte_order"], addresses) for i in range(length)]
    return values[0] if length == 1 else values


def query(path, file, args):
    schema = file["schema"]
    structs = schema["structs"]
    if args.schema:
        for i, s in enumerate(structs):
            if schema["types"][s["type"]] == args.schema:
                return dict(type=args.schema, sdna=i, size=schema["sizes"][s["type"]], exact=s["exact"],
                            fields=[dict(type=schema["types"][t], declaration=schema["names"][name],
                                         offset=offset, length=n) for t, name, offset, n in s["fields"]])
        raise ValueError("unknown structure: " + args.schema)
    addresses = {}
    for i, (_, _, old, _, _, _) in enumerate(file["records"]):
        addresses.setdefault(old, []).append(i)
    rows = []
    total = 0
    with decoded(path) as (_, stream):
        position = 0
        for i, (start, code, old, sdna, count, length) in enumerate(file["records"]):
            layout = structs[sdna] if 0 < sdna < len(structs) else {}
            kind = schema["types"][layout["type"]] if layout else None
            if ((args.block is not None and i != args.block) or (args.type and args.type != kind)
                    or (args.code and args.code != code)):
                continue
            total += 1
            if total <= args.offset or len(rows) >= args.limit:
                continue
            payload = start + file["block_header_bytes"]
            row = dict(block=i, code=code, address=old, sdna=sdna, type=kind, count=count, offset=payload, size=length)
            if args.field or args.raw:
                if args.raw:
                    offset, amount = args.raw
                    require(0 <= offset <= length and 0 <= amount <= min(length-offset, CHUNK), "invalid raw byte range")
                else:
                    require(layout.get("exact") and 0 <= args.element < count, "untyped block or invalid element")
                    amount = schema["sizes"][layout["type"]]
                    require(length == amount * count, "block length differs from schema")
                    offset = amount * args.element
                target = payload + offset
                while position < target:
                    chunk = stream.read(min(target-position, CHUNK))
                    require(chunk, "unexpected end of stream")
                    position += len(chunk)
                data = stream.read(amount)
                require(len(data) == amount, "short block")
                position += amount
                if args.raw:
                    row["hex"] = data.hex()
                else:
                    row["element"] = args.element
                    row["fields"] = {p: _field(file, layout, data, p, addresses) for p in args.field}
            rows.append(row)
    return dict(path=file["path"], total=total, rows=rows)
