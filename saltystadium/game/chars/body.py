"""Replace a model's whole body with new geometry on the same skeleton.

The poses and battle motions of a species drive joints by number, and they own the bone
lengths (the joint offsets in the model are not used once a motion plays). So a new body is
built on a donor's skeleton: every joint node, attach point and the shadow stay as they are,
and the donor's textures, vertices, display lists and material nodes are replaced by new ones.

Module layout after the rebuild (same file offsets for everything that is kept):
  0x40 ...        new textures, texture table, load lists, vertex pool, display lists, geo layout
  ... (zeros)     rest of the donor's old model data
  tail            texture clips, selector, root list, descriptor (kept; the root is repointed)
  reloc table     rebuilt: pointers in the old data dropped, the new ones added

Geometry is given per triangle group: a texture, the joint whose node draws it, and vertices
that each name the joint they move with. Vertices of the drawing joint's parent are loaded by a
0x1E node under the parent's matrix first, so a limb can share the ring of the limb above it
and bend without a gap (the donor's own lists do the same).

Format notes (from the donor's data):
  geo 0x17  u16 texture count, s16 TLUT count, u16 vertex count, -> texture table, -> TLUT
            table, -> vertex pool (every vertex of the model, 16 bytes each, contiguous)
  geo 0x23  material: byte1 1 = textured, u16 clip channel (0xFFFF none), -> load list,
            s16 texture index, s16 TLUT index, RGBA
  geo 0x22  display list under the current joint; geo 0x1E the same under joint (u16 at +2)
  geo 0x1D  joint: byte1 joint number; 0x05/0x06 open/close the children of the last node
  vertex    s16 x y z, u16 0, s16 s t (texel * 32), s8 normal x y z (length ~119), u8 alpha
  triangles counter-clockwise seen from outside
"""
import struct
from dataclasses import dataclass, field

import numpy as np

from . import mesh as ME
from . import model as M

VBUF = 32            # F3DEX2 vertex buffer
TMEM = 4096          # bytes one texture load may take
NORMAL_LEN = 119
G_VTX, G_TRI1, G_TRI2, G_ENDDL, G_GEOMETRYMODE = 0x01, 0x05, 0x06, 0xDF, 0xD9


# ---------------------------------------------------------------- skeleton

def geo_nodes(m: M.Model):
    """Geo layout nodes in drawing order, calls followed: dicts op, off, parent (index or None)."""
    raw, nodes = m.raw, []

    def walk(o, parent, last):
        stack = []
        for _ in range(100000):
            op = raw[o]
            size = M.GEO_SIZE[op]
            if op in (0x00, 0x03):
                t = m.ptr(o + 4)
                if t is not None:
                    parent, last = walk(t, parent, last)
            elif op == 0x02:
                t = m.ptr(o + 4)
                return walk(t, parent, last) if t is not None else (parent, last)
            elif op in (0x01, 0x04):
                return parent, last
            elif op == 0x05:
                stack.append(parent)
                parent = last
            elif op == 0x06:
                last = parent
                parent = stack.pop() if stack else None
            else:
                nodes.append({"op": op, "off": o, "parent": parent})
                last = len(nodes) - 1
            o += size
        return parent, last

    roots = m.ptr(m.desc + 8)
    walk(m.ptr(roots), None, None)
    return nodes


def skeleton(m: M.Model, stretch=None):
    """Bind pose: {joint: (4x4 matrix joint -> model space, parent joint or None)}.
    stretch: {joint: factor on its offset from its parent} (longer or shorter bones)."""
    stretch = stretch or {}
    nodes = geo_nodes(m)
    world, out = {}, {}
    for i, n in enumerate(nodes):
        wp = world.get(n["parent"], np.eye(4))
        o = n["off"]
        if n["op"] != 0x1D:
            world[i] = wp
            continue
        t = struct.unpack_from(">hhh", m.raw, o + 4)
        r = struct.unpack_from(">hhh", m.raw, o + 10)
        s = [v / 65536.0 for v in struct.unpack_from(">iii", m.raw, o + 16)]
        loc = np.eye(4)
        loc[:3, :3] = ME._rot(*r) @ np.diag(s)
        loc[:3, 3] = np.array(t) * stretch.get(m.raw[o + 1], 1.0)
        world[i] = wp @ loc
        p = n["parent"]
        while p is not None and nodes[p]["op"] != 0x1D:
            p = nodes[p]["parent"]
        out[m.raw[o + 1]] = (world[i], None if p is None else m.raw[nodes[p]["off"] + 1])
    return out


# ---------------------------------------------------------------- new geometry

@dataclass
class Texture:
    rgba: np.ndarray              # (h, w, 4) uint8; w and h powers of two, w * h * 2 <= TMEM
    clamp: bool = True            # clamp at the edges (else tile)
    channel: int = 0xFFFF         # texture clip channel that animates it (0xFFFF: none)
    slot: int | None = None       # fixed texture-table index (clip frames index the table)


@dataclass
class Group:
    """Triangles of one texture drawn by one joint's node. verts: (position in model space
    (3,), normal (3,), texel coordinates (2,), joint it moves with); tris index verts."""
    tex: str
    joint: int
    verts: list = field(default_factory=list)
    tris: list = field(default_factory=list)


def _setup_dl(w, h, clamp):
    """Load list for a w x h RGBA16 texture (the material node sets the image itself)."""
    cm = 2 if clamp else 0
    modes = (cm << 18) | (int(np.log2(h)) << 14) | (cm << 8) | (int(np.log2(w)) << 4)
    line = w // 4
    return struct.pack(">14I",
                       0xF5100000, 0x07000000 | modes,
                       0xE6000000, 0,
                       0xF3000000, 0x07000000 | ((w * h - 1) << 12) | (8192 // w),
                       0xE7000000, 0,
                       0xF5100000 | (line << 9), modes,
                       0xF2000000, (((w - 1) << 2) << 12) | ((h - 1) << 2),
                       G_ENDDL << 24, 0)


def _batches(tris, borrowed, room):
    """Split triangles into runs whose own vertices fit the vertex buffer beside the borrowed."""
    out, cur, seen = [], [], []
    for t in tris:
        new = [v for v in dict.fromkeys(t) if v not in borrowed and v not in seen]
        if len(seen) + len(new) > room:
            out.append((cur, seen))
            cur, seen = [], []
            new = [v for v in dict.fromkeys(t) if v not in borrowed]
        cur.append(t)
        seen += new
    if cur:
        out.append((cur, seen))
    return out


def _tri_cmds(tris):
    out = bytearray()
    for k in range(0, len(tris) - 1, 2):
        a, b = tris[k], tris[k + 1]
        out += struct.pack(">8B", G_TRI2, a[0] * 2, a[1] * 2, a[2] * 2, 0, b[0] * 2, b[1] * 2, b[2] * 2)
    if len(tris) % 2:
        a = tris[-1]
        out += struct.pack(">8B", G_TRI1, a[0] * 2, a[1] * 2, a[2] * 2, 0, 0, 0, 0)
    return bytes(out)


class _Blob:
    """Data being laid out at a fixed module offset, with the pointer words it contains."""

    def __init__(self, base):
        self.base, self.data, self.ptrs = base, bytearray(), []

    @property
    def pos(self):
        return self.base + len(self.data)

    def add(self, b, align=8):
        while len(self.data) % align:
            self.data.append(0)
        off = self.pos
        self.data += b
        return off

    def ptr_at(self, off, target):
        struct.pack_into(">I", self.data, off - self.base, M.BASE + target)
        self.ptrs.append(off)


def dead_range(m: M.Model):
    """(start, end) of the donor's model data: textures up to the end of the root geo layout.
    Everything the rest of the module points at lies outside it, except the root itself."""
    start = min(t.off for t in m.textures.values())
    end = 0
    for o in m.geo_seen:
        for _ in range(100000):
            op = m.raw[o]
            o += M.GEO_SIZE[op]
            if op in (0x01, 0x02, 0x04):
                break
        end = max(end, o)
    return start, end


def rebuild(m: M.Model, textures: dict, groups: list, scale=None, stretch=None) -> bytes:
    """New module bytes: m's skeleton with `groups` drawn from `textures` (name -> Texture).
    scale: (x, y, z) factors on the model's root scale node (body width, height, depth).
    stretch: the bone lengths the groups were made for (see skeleton); the joint nodes get them
    too, and the clips that play on the model must carry the same."""
    raw = bytearray(m.raw)
    skel = skeleton(m, stretch)
    lo, hi = dead_range(m)
    roots = m.ptr(m.desc + 8)
    old_root = m.ptr(roots)
    for o in sorted(m.ptr_words):
        if not lo <= o < hi:
            t = m.u32(o) - M.BASE
            if lo <= t < hi and o != roots:
                raise M.FormatError(f"kept pointer at {o:#x} points into the replaced model data")
    blob = _Blob(lo)

    # textures and their table
    names = list(textures)
    fixed = {t.slot: n for n, t in textures.items() if t.slot is not None}
    free = iter([n for n in names if textures[n].slot is None])
    count = max(len(names), max(fixed, default=-1) + 1)
    order = []
    for i in range(count):
        n = fixed.get(i)
        if n is None:
            n = next(free, None)
        order.append(n)
    rest = list(free)
    order += rest
    index, tex_off, setups = {}, {}, {}
    for i, n in enumerate(order):
        if n is None:
            continue
        t = textures[n]
        h, w = t.rgba.shape[:2]
        if w & (w - 1) or h & (h - 1) or w < 4 or w * h * 2 > TMEM:
            raise ValueError(f"texture {n}: {w}x{h} does not fit one RGBA16 load")
        index[n] = i
        tex_off[n] = blob.add(M.encode_texture(t.rgba, 0, 2))
        key = (w, h, t.clamp)
        if key not in setups:
            setups[key] = None
    table = blob.add(bytes(12 * len(order)))
    filler = next(n for n in order if n is not None)
    for i, n in enumerate(order):
        n = n or filler            # unused entries show a real texture, never a null pointer
        h, w = textures[n].rgba.shape[:2]
        struct.pack_into(">BBhHH", blob.data, table + 12 * i - blob.base, 0, 2, w, h, w * h)
        blob.ptr_at(table + 12 * i + 8, tex_off[n])
    for key in setups:
        setups[key] = blob.add(_setup_dl(*key))

    # vertex pool and display lists
    pool, lists = bytearray(), {}       # lists: joint -> [(tex name, [dl bytes with pool-relative G_VTX], pre dl)]
    for g in groups:
        if g.joint not in skel:
            raise ValueError(f"no joint {g.joint}")
        parent = skel[g.joint][1]
        borrowed = [i for i, v in enumerate(g.verts) if v[3] != g.joint]
        for i in borrowed:
            if g.verts[i][3] != parent:
                raise ValueError(f"joint {g.joint}: a vertex moves with joint {g.verts[i][3]}, not its parent")
        if len(borrowed) > VBUF - 3:
            raise ValueError(f"joint {g.joint}: too many shared vertices")
        entry = lists.setdefault(g.joint, [])
        if borrowed and any(e[2] for e in entry):
            raise ValueError(f"joint {g.joint}: only one group may share its parent's vertices")
        th, tw = textures[g.tex].rgba.shape[:2]

        def record(i):
            p, n, uv, j = g.verts[i]
            inv = np.linalg.inv(skel[j][0])
            loc = inv[:3, :3] @ np.asarray(p, np.float64) + inv[:3, 3]
            nl = inv[:3, :3] @ np.asarray(n, np.float64)
            nl = nl / max(np.linalg.norm(nl), 1e-9) * NORMAL_LEN
            st = np.clip(np.rint(np.asarray(uv, np.float64) * 32), -32768, 32767)
            if np.abs(loc).max() > 32767:
                raise ValueError("vertex out of range")
            return struct.pack(">hhhHhhbbbB", *[int(v) for v in np.rint(loc)], 0, int(st[0]), int(st[1]),
                               *[int(v) for v in np.rint(nl)], 255)

        slot = {v: k for k, v in enumerate(borrowed)}
        pre = None
        if borrowed:
            pre = (len(pool), len(borrowed))
            for i in borrowed:
                pool += record(i)
        dls = []
        for tris, own in _batches(g.tris, slot, VBUF - len(borrowed)):
            where = dict(slot)
            where.update({v: len(borrowed) + k for k, v in enumerate(own)})
            dls.append((len(pool), len(own), len(borrowed), [[where[v] for v in t] for t in tris]))
            for i in own:
                pool += record(i)
        if pre:
            entry.insert(0, (g.tex, dls, pre))
        else:
            entry.append((g.tex, dls, None))
    pool_off = blob.add(bytes(pool), 16)

    def vtx_cmd(first, n, at):
        b = blob.add(struct.pack(">II", (G_VTX << 24) | (n << 12) | ((at + n) << 1), 0))
        blob.ptr_at(b + 4, pool_off + first)
        return b

    end = struct.pack(">II", G_ENDDL << 24, 0)
    cull = struct.pack(">II", (G_GEOMETRYMODE << 24) | 0xFFFFFF, 0x400)
    drawn = {}                          # joint -> (pre dl offset or None, [(tex, dl offset)])
    for j, entry in lists.items():
        pre_off, mats = None, []
        for tex, dls, pre in entry:
            if pre:
                pre_off = vtx_cmd(pre[0], pre[1], 0)
                blob.add(end)
            start = None
            for first, n, at, tris in dls:
                b = vtx_cmd(first, n, at)
                start = b if start is None else start
                blob.add(cull + _tri_cmds(tris))
            blob.add(end)
            mats.append((tex, start))
        drawn[j] = (pre_off, mats)

    # geo layout: the donor's nodes, with the new materials and lists in place of the old
    def emit(o, top):
        out = _Blob(0)
        calls = []
        for _ in range(100000):
            op = raw[o]
            size = M.GEO_SIZE[op]
            cmd = bytes(raw[o:o + size])
            if op in (0x23, 0x22, 0x1E, 0x20, 0x21):
                o += size
                continue
            if op == 0x1D and raw[o + 1] in drawn and drawn[raw[o + 1]][0] is not None:
                j = raw[o + 1]
                at = out.add(struct.pack(">BBHI", 0x1E, 1, skel[j][1], 0), 4)
                out.ptrs.append((at + 4, drawn[j][0]))
            at = out.add(cmd, 4)
            if op == 0x1D and stretch and raw[o + 1] in stretch:
                old = struct.unpack_from(">hhh", cmd, 4)
                struct.pack_into(">hhh", out.data, at + 4, *[int(round(v * stretch[raw[o + 1]])) for v in old])
            if op == 0x17:
                struct.pack_into(">HhH", out.data, at + 2, len(order), 0, len(pool) // 16)
                out.ptrs.append((at + 8, table))
                struct.pack_into(">I", out.data, at + 0xC, 0)
                out.ptrs.append((at + 0x10, pool_off))
            elif op == 0x1C and top and scale is not None:
                old = struct.unpack_from(">iii", cmd, 4)
                struct.pack_into(">iii", out.data, at + 4, *[int(round(a * b)) for a, b in zip(old, scale)])
            elif op in (0x00, 0x03):
                t = m.ptr(o + 4)
                if t is not None:
                    calls.append((at + 4, t))
            elif op == 0x02:
                t = m.ptr(o + 4)
                if t is not None:
                    calls.append((at + 4, t))
                break
            elif op == 0x1D and raw[o + 1] in drawn:
                opened = raw[o + size] == 0x05
                out.add(struct.pack(">I", 0x05000000), 4)
                for tex, dl in drawn[raw[o + 1]][1]:
                    t = textures[tex]
                    h, w = t.rgba.shape[:2]
                    a = out.add(struct.pack(">BBHIhhI", 0x23, 1, t.channel, 0, index[tex], -1, 0xFFFFFFFF), 4)
                    out.ptrs.append((a + 4, setups[(w, h, t.clamp)]))
                    a = out.add(struct.pack(">BBHI", 0x22, 1, 0, 0), 4)
                    out.ptrs.append((a + 4, dl))
                if opened:
                    o += 4
                else:
                    out.add(struct.pack(">I", 0x06000000), 4)
            elif any((o + k) in m.ptr_words for k in range(4, size, 4)):
                raise M.FormatError(f"geo node {op:#x} at {o:#x} has a pointer this builder does not move")
            if op in (0x01, 0x04):
                break
            o += size
        return out, calls

    placed = {}

    def place(o, top):
        if o in placed:
            return placed[o]
        out, calls = emit(o, top)
        subs = [(at, place(t, False)) for at, t in calls]
        base = blob.add(bytes(out.data), 4)
        placed[o] = base
        for at, target in out.ptrs:
            blob.ptr_at(base + at, target)
        for at, target in subs:
            blob.ptr_at(base + at, target)
        return base

    missing = set(drawn) - {raw[n["off"] + 1] for n in geo_nodes(m) if n["op"] == 0x1D}
    if missing:
        raise ValueError(f"joints {sorted(missing)} are not in the layout")
    new_root = place(old_root, True)
    if blob.pos > hi:
        raise ValueError(f"new model data ({blob.pos - lo} bytes) does not fit the donor's ({hi - lo})")

    raw[lo:hi] = bytes(hi - lo)
    raw[lo:lo + len(blob.data)] = blob.data
    struct.pack_into(">I", raw, roots, M.BASE + new_root)
    keep = [r for r in m.relocs if r >> 24 != 2 or not lo <= (r & 0xFFFFFF) < hi]
    special = [r for r in keep if r >> 24 != 2]
    plain = sorted({r & 0xFFFFFF for r in keep if r >> 24 == 2} | set(blob.ptrs))
    relocs = special + [(2 << 24) | o for o in plain]
    table_bytes = struct.pack(f">I{len(relocs)}I", len(relocs), *relocs)
    out = bytes(raw[:m.reloc_off]) + table_bytes
    out += bytes(-len(out) % 16)
    out = bytearray(out)
    struct.pack_into(">I", out, 0x18, len(out))
    return bytes(out)
