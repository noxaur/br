"""Convert br linear PFM to an 8-bit sRGB PNG with an optional exposure in stops."""
import array
import struct
import sys
import zlib


def chunk(kind, data):
    return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))


def encode(x):
    x = min(1, max(0, x))
    y = 12.92*x if x < .0031308 else 1.055*x**(1/2.4)-.055
    return round(255*y)


def convert(src, dst, stops=0):
    gain = 2**float(stops)
    with open(src,'rb') as f:
        if f.readline().strip()!=b'PF':
            raise ValueError('expected RGB PFM')
        w,h = map(int,f.readline().split())
        scale = float(f.readline())
        rgb = array.array('f',f.read())
    if (scale<0) != (sys.byteorder=='little'):
        rgb.byteswap()
    if len(rgb)!=3*w*h:
        raise ValueError('wrong frame size')
    rows = bytearray()
    for y in reversed(range(h)):
        rows.append(0)
        rows.extend(encode(v*gain*abs(scale)) for v in rgb[y*w*3:(y+1)*w*3])
    with open(dst,'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n')
        f.write(chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0)))
        f.write(chunk(b'IDAT',zlib.compress(rows)))
        f.write(chunk(b'IEND',b''))


if __name__=='__main__':
    convert(*sys.argv[1:])
