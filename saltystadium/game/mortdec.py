"""Decode a Stadium 2 "MORT" voice clip (GSM 06.10 frames with silence run-lengths) in pure Python."""
import struct
try:
    from .gsmdec import GsmDecoder
except ImportError:
    from gsmdec import GsmDecoder


def decode_mort(blob):
    if blob[:4] != b"MORT":
        raise ValueError("not a MORT clip")
    nfr, rate = struct.unpack(">HH", blob[4:8])
    words = [struct.unpack(">I", blob[i:i + 4])[0] for i in range(0, len(blob) - len(blob) % 4, 4)] + [0, 0]
    pos = 96

    def rd(n):
        nonlocal pos
        v = 0
        for k in range(n):
            v |= ((words[pos >> 5] >> (pos & 31)) & 1) << k
            pos += 1
        return v

    dec, out, speech, sil = GsmDecoder(), [], 0, 0
    for _ in range(nfr):
        if speech == 0 and sil == 0:
            if rd(1):
                sil = rd(4) + 1
            else:
                speech = rd(7) + 1
        if sil:
            out += [0] * 160
            sil -= 1
            continue
        LARc = [rd(n) for n in (6, 6, 5, 5, 4, 4, 3, 3)]
        subs = []
        for _s in range(4):
            Nc, bc, Mc, xmaxc = (rd(n) for n in (7, 2, 2, 6))
            subs.append((Nc, bc, Mc, xmaxc, [rd(3) for _ in range(13)]))
        speech -= 1
        out += dec.frame(LARc, subs)
    return rate, out
