"""Yay0 and PERS-SZP codec.

Yay0 stream: "Yay0", u32 decompressed size, u32 link-table offset, u32 byte-stream offset,
then 32-bit flag words (MSB first). Flag 1 = literal byte; flag 0 = 16-bit link NDDD:
distance DDD+1, length N+2, or (next stream byte)+18 when N == 0.

Encoding uses crunch64 (a matching compressor: it reproduces the retail streams byte for byte,
see tests/test_roundtrip.py). A pure-Python decoder is kept as a fallback and cross-check.
PERS-SZP wrapper: "PERS-SZP", u32 0x18, u32 size, u32 size, u32 0, Yay0 stream, padded to 16.
"""
import struct

try:
    import crunch64
except ImportError:  # pragma: no cover
    crunch64 = None


def decode_py(src: bytes) -> bytes:
    if src[:4] != b"Yay0":
        raise ValueError("not a Yay0 stream")
    size, link_off, byte_off = struct.unpack_from(">III", src, 4)
    out = bytearray()
    flag_pos, bits, flags = 16, 0, 0
    while len(out) < size:
        if bits == 0:
            flags = struct.unpack_from(">I", src, flag_pos)[0]
            flag_pos += 4
            bits = 32
        if flags & 0x80000000:
            out.append(src[byte_off]); byte_off += 1
        else:
            link = (src[link_off] << 8) | src[link_off + 1]; link_off += 2
            dist = (link & 0xFFF) + 1
            n = link >> 12
            if n == 0:
                n = src[byte_off] + 18; byte_off += 1
            else:
                n += 2
            start = len(out) - dist
            for i in range(n):
                out.append(out[start + i])
        flags = (flags << 1) & 0xFFFFFFFF
        bits -= 1
    return bytes(out)


def decode(src: bytes) -> bytes:
    if crunch64 is not None:
        return bytes(crunch64.yay0.decompress(bytes(src)))
    return decode_py(src)


def encode(raw: bytes) -> bytes:
    if crunch64 is None:
        raise RuntimeError("pip install crunch64 (matching Yay0 compressor)")
    return bytes(crunch64.yay0.compress(bytes(raw)))


def is_szp(rec: bytes) -> bool:
    return rec[:8] == b"PERS-SZP"


def unpack(rec: bytes) -> bytes:
    """PERS-SZP record -> raw bytes."""
    if not is_szp(rec):
        raise ValueError("not a PERS-SZP record")
    yo, size = struct.unpack_from(">II", rec, 8)
    raw = decode(rec[yo:])
    if len(raw) != size:
        raise ValueError(f"PERS-SZP size {size:#x} != decoded {len(raw):#x}")
    return raw


def pack(raw: bytes) -> bytes:
    out = b"PERS-SZP" + struct.pack(">IIII", 0x18, len(raw), len(raw), 0) + encode(raw)
    return out + bytes(-len(out) % 16)


def stream_len(rec: bytes) -> int:
    """Length of the meaningful part of a PERS-SZP record (header + Yay0 stream, no padding).
    The stream ends at the end of the byte area, which we find by decoding and tracking reads."""
    yo = struct.unpack_from(">I", rec, 8)[0]
    src = rec[yo:]
    size, link_off, byte_off = struct.unpack_from(">III", src, 4)
    # walk the flags to find how many link/byte entries are consumed
    n_out, flag_pos, bits, flags = 0, 16, 0, 0
    lo, bo = link_off, byte_off
    while n_out < size:
        if bits == 0:
            flags = struct.unpack_from(">I", src, flag_pos)[0]; flag_pos += 4; bits = 32
        if flags & 0x80000000:
            bo += 1; n_out += 1
        else:
            link = (src[lo] << 8) | src[lo + 1]; lo += 2
            n = link >> 12
            if n == 0:
                n = src[bo] + 18; bo += 1
            else:
                n += 2
            n_out += n
        flags = (flags << 1) & 0xFFFFFFFF; bits -= 1
    return yo + max(bo, lo, flag_pos)
