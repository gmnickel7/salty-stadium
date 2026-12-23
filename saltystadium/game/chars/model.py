"""Pokemon model modules (FRAGMENT, resource 6): find every texture and palette.

Follows the knowledge pack ("Pokemon model format"):
  header +0x14 reloc table offset; entry stub lui/addiu at +0x2C/+0x30 -> descriptor;
  descriptor +8 -> NULL-terminated geo roots, +0x10 -> NULL-terminated texture clips;
  geo 0x17 = texture table (12-byte entries: u8 fmt, u8 siz, s16 w, u16 h, u16, -> texels)
             + TLUT table (12-byte entries: u16, u16 count, -> palette, -> load DL);
  geo 0x23 = material (setup DL, s16 texture index, s16 TLUT index, RGBA);
  geo 0x08 = render callback (handler, -> argument data);
  texture clips: +8 channels, +0xA frames, +0xC -> channel table (u16 count, u16 offset), +0x10 -> data;
  selector table: u32 (species << 16) | 1 with a relocated pointer at +12 -> count x (u16, u16).

Recolouring only rewrites texels/palette bytes in place (same size), so no relocation is needed:
`Model.raw` is edited and the bytes are re-packed with yay0.pack.
"""
import struct
from dataclasses import dataclass, field

import numpy as np

BASE = 0x8FF00000

GEO_SIZE = {0x00: 8, 0x01: 4, 0x02: 8, 0x03: 8, 0x04: 4, 0x05: 4, 0x06: 4, 0x07: 8, 0x08: 0xC,
            0x09: 4, 0x0A: 8, 0x0B: 0x18, 0x0C: 4, 0x0D: 4, 0x0E: 4, 0x0F: 4, 0x10: 4, 0x11: 4,
            0x12: 4, 0x13: 8, 0x14: 0xC, 0x15: 0xC, 0x16: 4, 0x17: 0x14, 0x18: 8, 0x19: 8, 0x1A: 4,
            0x1B: 0x10, 0x1C: 0x10, 0x1D: 0x1C, 0x1E: 8, 0x1F: 0x18, 0x20: 0x14, 0x21: 0x10, 0x22: 8,
            0x23: 0x10, 0x24: 4, 0x25: 4, 0x26: 0x14, 0x28: 4, 0x29: 4}
GEO_DL_PTRS = {0x1E: (4,), 0x22: (4,), 0x20: (0x10,), 0x21: (0xC,)}
GEO_CALLS = {0x00: 4, 0x03: 4}

FMT_NAMES = {0: "RGBA", 1: "YUV", 2: "CI", 3: "IA", 4: "I"}
BPP = {0: 4, 1: 8, 2: 16, 3: 32}


def fmt_name(fmt, siz):
    return f"{FMT_NAMES.get(fmt, '?')}{BPP[siz]}"


@dataclass
class Texture:
    off: int              # module offset of texels
    fmt: int
    siz: int
    w: int
    h: int
    index: int = -1       # texture-table index, -1 if not in a table
    sources: set = field(default_factory=set)  # "table", "material", "clip", "dl", "callback", ...

    @property
    def nbytes(self):
        return self.w * self.h * BPP[self.siz] // 8

    @property
    def name(self):
        return fmt_name(self.fmt, self.siz)


@dataclass
class Tlut:
    off: int              # module offset of palette (RGBA5551 or IA16)
    count: int            # true colour count (from the load DL's G_LOADTLUT when present)
    index: int = -1
    sources: set = field(default_factory=set)


class FormatError(ValueError):
    pass


class Model:
    def __init__(self, raw: bytes, species: int | None = None):
        self.raw = bytearray(raw)
        if self.raw[8:16] != b"FRAGMENT":
            raise FormatError("not a FRAGMENT module")
        self.species = species
        self.reloc_off = self.u32(0x14)
        n = self.u32(self.reloc_off)
        self.relocs = [self.u32(self.reloc_off + 4 + 4 * k) for k in range(n)]
        self.ptr_words = {r & 0xFFFFFF for r in self.relocs if r >> 24 == 2}
        hi = struct.unpack_from(">H", self.raw, 0x2E)[0]
        lo = struct.unpack_from(">h", self.raw, 0x32)[0]
        self.desc = ((hi << 16) + lo) - BASE
        self.textures: dict[tuple, Texture] = {}
        self.tex_table: list[Texture] = []
        self.tex_table_off = None   # module offset of the texture table (12-byte entries)
        self.tlut_table: list[Tlut] = []
        self.tluts: dict[int, Tlut] = {}
        self.materials = []      # (geo offset, setup DL off, tex idx, tlut idx, rgba)
        self.callbacks = []      # (geo offset, handler, arg off)
        self.clips = []          # dict per clip
        self.selector = None
        self.dls = set()
        self.geo_seen = set()
        self.dl_images = []      # (off, fmt, siz) from G_SETTIMG inside DLs
        self.dl_tlut_loads = []  # (palette off, count)
        self.runtime_textures = []  # texture-table indices whose texels live in BSS
        self.unresolved = []     # notes about things we could not type
        self._walk()

    # ---- helpers
    def u32(self, o):
        return struct.unpack_from(">I", self.raw, o)[0]

    def u16(self, o):
        return struct.unpack_from(">H", self.raw, o)[0]

    def s16(self, o):
        return struct.unpack_from(">h", self.raw, o)[0]

    def ptr(self, o):
        """Module offset of the pointer stored at o, or None if it is not a module pointer."""
        v = self.u32(o)
        if v == 0:
            return None
        if o in self.ptr_words:
            t = v - BASE
            return t if 0 <= t < len(self.raw) else None  # BSS targets: not data in the file
        return None

    # ---- walking
    def _walk(self):
        d = self.desc
        roots = self.ptr(d + 8)
        if roots is not None:
            o = roots
            while self.u32(o):
                g = self.ptr(o)
                if g is not None:
                    self._walk_geo(g)
                o += 4
        clips = self.ptr(d + 0x10)
        if clips is not None:
            o = clips
            while self.u32(o):
                c = self.ptr(o)
                if c is not None:
                    self._read_clip(c)
                o += 4
        self._find_selector()
        self._resolve()

    def _walk_geo(self, o):
        stack = [o]
        while stack:
            o = stack.pop()
            if o in self.geo_seen:
                continue
            self.geo_seen.add(o)
            for _ in range(100000):
                op = self.raw[o]
                size = GEO_SIZE.get(op)
                if size is None:
                    self.unresolved.append(f"geo op {op:#x} at {o:#x}")
                    break
                if op in GEO_CALLS:
                    t = self.ptr(o + 4)
                    if t is not None:
                        stack.append(t)
                elif op == 0x02:
                    t = self.ptr(o + 4)
                    if t is not None:
                        stack.append(t)
                    break
                elif op == 0x17:
                    self._read_tables(o)
                elif op == 0x23:
                    setup = self.ptr(o + 4)
                    ti, li = self.s16(o + 8), self.s16(o + 0xA)
                    self.materials.append((o, setup, ti, li, self.u32(o + 0xC)))
                    if setup is not None:
                        self._walk_dl(setup)
                elif op == 0x08:
                    self.callbacks.append((o, self.u32(o + 4), self.ptr(o + 8)))
                if op in GEO_DL_PTRS:
                    for k in GEO_DL_PTRS[op]:
                        t = self.ptr(o + k)
                        if t is not None:
                            self._walk_dl(t)
                if op in (0x01, 0x04):
                    break
                o += size

    def _read_tables(self, o):
        ntex, ntlut = self.s16(o + 2), self.s16(o + 4)
        tt, lt = self.ptr(o + 8), self.ptr(o + 0xC)
        self.tex_table_off = tt
        if tt is not None:
            for i in range(ntex):
                e = tt + 12 * i
                fmt, siz = self.raw[e], self.raw[e + 1]
                w, h = self.s16(e + 2), self.u16(e + 4)
                px = self.ptr(e + 8)
                if px is None:
                    v = self.u32(e + 8)
                    if v == 0 or ((e + 8) in self.ptr_words and v - BASE >= len(self.raw)):
                        self.runtime_textures.append(i)  # empty entry or BSS: filled at run time
                    else:
                        self.unresolved.append(f"texture {i} has no texel pointer")
                    self.tex_table.append(None)
                    continue
                t = self._add_tex(px, fmt, siz, w, h, "table")
                t.index = i
                self.tex_table.append(t)
        if lt is not None:
            for i in range(ntlut):
                e = lt + 12 * i
                cnt = self.u16(e + 2)
                pal = self.ptr(e + 4)
                dl = self.ptr(e + 8)
                if dl is not None:
                    n = self._walk_dl(dl, tlut_only=True)
                    if n:
                        cnt = n
                if pal is None:
                    self.tlut_table.append(None)
                    continue
                t = self._add_tlut(pal, cnt, "table")
                t.index = i
                self.tlut_table.append(t)

    def _add_tex(self, off, fmt, siz, w, h, src):
        key = (off, fmt, siz, w, h)
        t = self.textures.get(key)
        if t is None:
            t = self.textures[key] = Texture(off, fmt, siz, w, h)
        t.sources.add(src)
        return t

    def _add_tlut(self, off, count, src):
        t = self.tluts.get(off)
        if t is None:
            t = self.tluts[off] = Tlut(off, count)
        t.count = max(t.count, count)
        t.sources.add(src)
        return t

    def _walk_dl(self, o, tlut_only=False):
        """Walk an F3DEX2 display list. Records G_SETTIMG/G_LOADTLUT targets. Returns the last
        G_LOADTLUT colour count (used for TLUT load DLs)."""
        if not tlut_only:
            if o in self.dls:
                return 0
            self.dls.add(o)
        last_img = None
        tlut_n = 0
        for _ in range(20000):
            if o + 8 > len(self.raw):
                break
            w0, w1 = struct.unpack_from(">II", self.raw, o)
            op = w0 >> 24
            if op == 0xFD:  # G_SETTIMG
                t = self.ptr(o + 4)
                last_img = (t, (w0 >> 21) & 7, (w0 >> 19) & 3) if t is not None else None
                if last_img and not tlut_only:
                    self.dl_images.append(last_img)
            elif op == 0xF0:  # G_LOADTLUT
                tlut_n = ((w1 >> 14) & 0x3FF) + 1
                if last_img and not tlut_only:
                    self.dl_tlut_loads.append((last_img[0], tlut_n))
            elif op == 0xDE:
                t = self.ptr(o + 4)
                if t is not None and not tlut_only:
                    self._walk_dl(t)
                if (w0 >> 16) & 0xFF:
                    break
            elif op == 0xDF:
                break
            o += 8
        return tlut_n

    def _read_clip(self, c):
        nch, nfr = self.u16(c + 8), self.u16(c + 0xA)
        ct, data = self.ptr(c + 0xC), self.ptr(c + 0x10)
        chans = []
        if ct is not None and data is not None:
            for k in range(nch):
                cnt, off = self.u16(ct + 4 * k), self.u16(ct + 4 * k + 2)
                vals = list(self.raw[data + off:data + off + cnt])
                chans.append(vals)
        self.clips.append({"off": c, "channels": nch, "frames": nfr, "values": chans,
                           "word0": self.u32(c), "word1": self.u32(c + 4)})

    def _find_selector(self):
        if self.species is None:
            return
        key = (self.species << 16) | 1
        for o in range(0, self.reloc_off - 16, 4):
            if self.u32(o) == key and (o + 12) in self.ptr_words:
                cnt = self.raw[o + 4]
                tbl = self.ptr(o + 12)
                if tbl is None:
                    continue
                pairs = [(self.u16(tbl + 4 * k), self.u16(tbl + 4 * k + 2)) for k in range(cnt)]
                self.selector = {"off": o, "count": cnt, "pairs": pairs}
                return

    def _resolve(self):
        # Clip channel values index the texture table: mark the frames they select.
        for c in self.clips:
            for vals in c["values"]:
                for v in vals:
                    if 0 <= v < len(self.tex_table) and self.tex_table[v] is not None:
                        self.tex_table[v].sources.add("clip")
                    else:
                        self.unresolved.append(f"clip {c['off']:#x} value {v} not a texture index")
        for _, _, ti, li, _ in self.materials:
            if 0 <= ti < len(self.tex_table) and self.tex_table[ti] is not None:
                self.tex_table[ti].sources.add("material")
            if 0 <= li < len(self.tlut_table) and self.tlut_table[li] is not None:
                self.tlut_table[li].sources.add("material")
        if self.selector:
            for a, b in self.selector["pairs"]:
                for v in (a, b):
                    if 0 <= v < len(self.tex_table) and self.tex_table[v] is not None:
                        self.tex_table[v].sources.add("selector")
        # DL-referenced images that are not table entries: size them from the texture table
        # if the address matches, otherwise record them as TLUT loads or unresolved.
        known = {t.off for t in self.textures.values()}
        tl_known = set(self.tluts)
        for off, n in self.dl_tlut_loads:
            if off not in tl_known:
                self._add_tlut(off, n, "dl")
                tl_known.add(off)
        for off, fmt, siz in self.dl_images:
            if off in known or off in tl_known:
                continue
            self.unresolved.append(f"DL image at {off:#x} ({fmt_name(fmt, siz)}) not in a table")
        # Callback arguments: follow pointers (depth 3) and mark textures they reach.
        by_off = {}
        for t in self.textures.values():
            by_off.setdefault(t.off, []).append(t)
        for t in self.tluts.values():
            by_off.setdefault(t.off, []).append(t)
        for _, handler, arg in self.callbacks:
            if arg is None:
                continue
            seen, frontier = set(), [(arg, 0)]
            while frontier:
                o, depth = frontier.pop()
                if o in seen or depth > 3:
                    continue
                seen.add(o)
                for x in by_off.get(o, []):
                    x.sources.add("callback")
                for k in range(0, 0x40, 4):
                    p = o + k
                    if p in self.ptr_words:
                        t = self.ptr(p)
                        if t is not None:
                            frontier.append((t, depth + 1))

    # ---- summaries
    def all_textures(self):
        return sorted(self.textures.values(), key=lambda t: t.off)

    def all_tluts(self):
        return sorted(self.tluts.values(), key=lambda t: t.off)

    def palette_for(self, tex: Texture):
        """Palette to preview a CI texture with: first material pairing, else first TLUT."""
        if tex.fmt != 2:
            return None
        for _, _, ti, li, _ in self.materials:
            if ti == tex.index and 0 <= li < len(self.tlut_table) and self.tlut_table[li]:
                return self.tlut_table[li]
        tl = self.all_tluts()
        return tl[0] if tl else None

    def get_tex(self, tex: Texture, tlut: Tlut | None = None) -> np.ndarray:
        pal = None
        if tex.fmt == 2:
            tlut = tlut or self.palette_for(tex)
            if tlut is not None:
                pal = decode_palette(self.raw, tlut.off, max(tlut.count, 1 << BPP[tex.siz]))
        return decode_texture(bytes(self.raw[tex.off:tex.off + tex.nbytes]), tex.fmt, tex.siz,
                              tex.w, tex.h, pal)

    def put_tex(self, tex: Texture, rgba: np.ndarray):
        if tex.fmt == 2:
            raise ValueError("CI textures are recoloured through their palette")
        data = encode_texture(rgba, tex.fmt, tex.siz)
        assert len(data) == tex.nbytes
        self.raw[tex.off:tex.off + tex.nbytes] = data

    def get_tlut(self, tl: Tlut) -> np.ndarray:
        return decode_palette(self.raw, tl.off, tl.count)

    def put_tlut(self, tl: Tlut, rgba: np.ndarray):
        self.raw[tl.off:tl.off + 2 * tl.count] = pack5551(rgba)


# ---------------------------------------------------------------------- pixel codecs

def unpack5551(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint32)
    r, g, b = (v >> 11) & 31, (v >> 6) & 31, (v >> 1) & 31
    out = np.stack([(r * 255 + 15) // 31, (g * 255 + 15) // 31, (b * 255 + 15) // 31,
                    np.where(v & 1, 255, 0)], -1)
    return out.astype(np.uint8)


def pack5551(rgba: np.ndarray) -> bytes:
    """Pack RGBA (uint8) to big-endian RGBA5551. Rounds (c*31+127)//255, alpha bit for a >= 128
    (the pack's convention). Exact inverse of unpack5551 on 5551-representable colours."""
    c = rgba.astype(np.uint32)
    q = (c[..., :3] * 31 + 127) // 255
    v = (q[..., 0] << 11) | (q[..., 1] << 6) | (q[..., 2] << 1) | (c[..., 3] >= 128)
    return v.astype(">u2").tobytes()


def decode_palette(raw, off, count) -> np.ndarray:
    v = np.frombuffer(bytes(raw[off:off + 2 * count]), ">u2")
    return unpack5551(v)


def _nibbles(data, n):
    b = np.frombuffer(data, np.uint8)
    out = np.empty(b.size * 2, np.uint8)
    out[0::2], out[1::2] = b >> 4, b & 15
    return out[:n]


def decode_texture(data: bytes, fmt, siz, w, h, pal=None) -> np.ndarray:
    n = w * h
    if fmt == 0 and siz == 2:
        px = unpack5551(np.frombuffer(data, ">u2", n))
    elif fmt == 0 and siz == 3:
        px = np.frombuffer(data, np.uint8, n * 4).reshape(n, 4).copy()
    elif fmt == 2:
        idx = _nibbles(data, n) if siz == 0 else np.frombuffer(data, np.uint8, n)
        if pal is None:
            g = (idx.astype(np.uint32) * 255 // (15 if siz == 0 else 255)).astype(np.uint8)
            px = np.stack([g, g, g, np.full_like(g, 255)], -1)
        else:
            px = pal[np.minimum(idx, len(pal) - 1)]
    elif fmt == 3 and siz == 0:
        v = _nibbles(data, n)
        i = ((v >> 1) * 255 // 7).astype(np.uint8)
        px = np.stack([i, i, i, np.where(v & 1, 255, 0).astype(np.uint8)], -1)
    elif fmt == 3 and siz == 1:
        b = np.frombuffer(data, np.uint8, n)
        i, a = (b >> 4) * 17, (b & 15) * 17
        px = np.stack([i, i, i, a], -1).astype(np.uint8)
    elif fmt == 3 and siz == 2:
        b = np.frombuffer(data, np.uint8, n * 2).reshape(n, 2)
        px = np.stack([b[:, 0], b[:, 0], b[:, 0], b[:, 1]], -1)
    elif fmt == 4 and siz == 0:
        i = (_nibbles(data, n) * 17).astype(np.uint8)
        px = np.stack([i, i, i, i], -1)
    elif fmt == 4 and siz == 1:
        i = np.frombuffer(data, np.uint8, n)
        px = np.stack([i, i, i, i], -1)
    else:
        raise FormatError(f"unsupported texture format {fmt}/{siz}")
    return px.reshape(h, w, 4)


def encode_texture(rgba: np.ndarray, fmt, siz) -> bytes:
    """Inverse of decode_texture for non-CI formats (intensity formats take the max channel)."""
    px = rgba.reshape(-1, 4).astype(np.uint32)
    if fmt == 0 and siz == 2:
        return pack5551(px)
    if fmt == 0 and siz == 3:
        return px.astype(np.uint8).tobytes()
    inten = px[:, :3].max(1)
    a = px[:, 3]

    def pack_nib(v):
        v = v.astype(np.uint8)
        if v.size % 2:
            v = np.append(v, 0)
        return ((v[0::2] << 4) | v[1::2]).astype(np.uint8).tobytes()

    if fmt == 3 and siz == 0:
        return pack_nib(((inten * 7 + 127) // 255) << 1 | (a >= 128))
    if fmt == 3 and siz == 1:
        return (((inten + 8) // 17) << 4 | ((a + 8) // 17)).astype(np.uint8).tobytes()
    if fmt == 3 and siz == 2:
        return np.stack([inten, a], -1).astype(np.uint8).tobytes()
    if fmt == 4 and siz == 0:
        return pack_nib((inten + 8) // 17)
    if fmt == 4 and siz == 1:
        return inten.astype(np.uint8).tobytes()
    raise FormatError(f"unsupported texture format {fmt}/{siz}")
