"""Encode 16 kHz mono PCM into Stadium 2's MORT stream (GSM 06.10 frames, LSB-first bits, silence runs)."""
import ctypes as C, struct, numpy as np
gsm = C.CDLL('libgsm.so.1'); gsm.gsm_create.restype = C.c_void_p
FIELDS = [6, 6, 5, 5, 4, 4, 3, 3] + ([7, 2, 2, 6] + [3] * 13) * 4
def encode(pcm, rate=16000, silence_peak=40):
    pcm = np.asarray(pcm, np.int16)
    n = (len(pcm) + 159) // 160; pcm = np.concatenate([pcm, np.zeros(n * 160 - len(pcm), np.int16)])
    h = gsm.gsm_create(); frames = []
    for f in range(n):
        x = pcm[f * 160:(f + 1) * 160]
        if np.abs(x.astype(np.int32)).max() <= silence_peak:
            frames.append(None); continue
        buf = (C.c_short * 160)(*x.tolist()); out = (C.c_ubyte * 33)()
        gsm.gsm_encode(C.c_void_p(h), buf, out)
        bits = int.from_bytes(bytes(out), 'big'); pos = 264 - 4; vals = []
        for w in FIELDS:
            pos -= w; vals.append((bits >> pos) & ((1 << w) - 1))
        frames.append(vals)
    # bit writer, LSB first within 32-bit words
    acc = 0; nb = 0
    def put(v, w):
        nonlocal acc, nb
        acc |= (v & ((1 << w) - 1)) << nb; nb += w
    i = 0
    while i < n:
        if frames[i] is None:
            j = i
            while j < n and frames[j] is None and j - i < 16: j += 1
            put(1, 1); put(j - i - 1, 4); i = j
        else:
            j = i
            while j < n and frames[j] is not None and j - i < 128: j += 1
            put(0, 1); put(j - i - 1, 7)
            for k in range(i, j):
                for v, w in zip(frames[k], FIELDS): put(v, w)
            i = j
    nwords = (nb + 31) // 32
    body = b''.join(struct.pack('>I', (acc >> (32 * k)) & 0xFFFFFFFF) for k in range(nwords))
    total = 12 + len(body); total += (-total) % 16
    hdr = b'MORT' + struct.pack('>HHI', n, rate, total // 4)
    blob = (hdr + body).ljust(total, b'\0')
    return blob, n
