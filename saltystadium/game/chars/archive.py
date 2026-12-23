"""Resource archive container (knowledge pack, "Archives and compression").

header  u32 tag (0 or 0xEF), u32 0, u32 total size, u32 count
entry   u32 offset from archive start, u32 size, u32 0, u32 0   (size 0 = empty record)
Records back to back from 16+16*count, each padded to 16. The game adds entry offsets to the
header address modulo 2^32, so a header written elsewhere can still point at old records.
"""
import struct

RES_TABLE = 0x437620
N_RES = 19
M32 = 0xFFFFFFFF

# Regions this package may allocate into. The objects archive (resource 12) is never read in
# Free Battle (knowledge pack, Free Battle footprint); the pilot builder used it the same way.
OBJECTS_REGION = (0x2000000, 0x21B0000)   # its tail 0x21B0000-0x2230000 holds announcer call-outs (voices.VOICE_POOL)


def res_addr(rom, i: int) -> int:
    return struct.unpack_from(">I", rom, RES_TABLE + 4 * i)[0]


def set_res_addr(rom, i: int, addr: int):
    rom[RES_TABLE + 4 * i:RES_TABLE + 4 * i + 4] = struct.pack(">I", addr)


class Archive:
    def __init__(self, base, tag, total, entries):
        self.base, self.tag, self.total, self.entries = base, tag, total, entries  # entries: [(off,size)]

    @classmethod
    def parse(cls, rom, base: int) -> "Archive":
        tag, zero, total, count = struct.unpack_from(">IIII", rom, base)
        if tag not in (0, 0xEF) or zero != 0 or not 0 < count < 2000:
            raise ValueError(f"no archive at {base:#x}")
        entries = [struct.unpack_from(">II", rom, base + 16 + 16 * i) for i in range(count)]
        return cls(base, tag, total, entries)

    @property
    def count(self):
        return len(self.entries)

    def rom_off(self, i: int) -> int:
        return (self.base + self.entries[i][0]) & M32

    def record(self, rom, i: int) -> bytes:
        off, size = self.entries[i]
        a = self.rom_off(i)
        return bytes(rom[a:a + size])

    def records(self, rom):
        return [self.record(rom, i) for i in range(self.count)]


def header_bytes(tag, total, entries) -> bytes:
    out = bytearray(struct.pack(">IIII", tag, 0, total, len(entries)))
    for off, size in entries:
        out += struct.pack(">IIII", off & M32, size, 0, 0)
    return bytes(out)


def build(tag: int, records, align: int = 16, dedupe: bool = False) -> bytes:
    """Serialise a complete archive (header + records back to back)."""
    n = len(records)
    pos = 16 + 16 * n
    body = bytearray()
    entries, seen = [], {}
    for r in records:
        r = bytes(r)
        if not r:
            entries.append((0, 0)); continue  # retail empty records: see test, offset reproduced below
        if dedupe and r in seen:
            entries.append((seen[r], len(r))); continue
        entries.append((pos + len(body), len(r)))
        seen[r] = pos + len(body)
        body += r + bytes(-len(r) % align)
    return header_bytes(tag, pos + len(body), entries) + bytes(body)


class Allocator:
    """Bump allocator over a ROM region (16-byte aligned)."""

    def __init__(self, start: int, end: int):
        self.pos, self.end = start, end

    def alloc(self, n: int, align: int = 16) -> int:
        self.pos += -self.pos % align
        a = self.pos
        if a + n > self.end:
            raise MemoryError(f"allocation of {n:#x} bytes does not fit before {self.end:#x}")
        self.pos += n
        return a


def rewrite_records(rom: bytearray, res: int, changed: dict, alloc: Allocator) -> dict:
    """Replace records of resource `res`.

    Records that fit in their original slot (size rounded up to 16, or up to the next record)
    are written in place, padded with zeros. If any record does not fit, it is written to
    `alloc` and a new header with every entry rebased (modulo 2^32) is written there too; the
    resource table entry is repointed. Old record bytes that are not overwritten stay valid.
    Returns a summary.
    """
    arc = Archive.parse(rom, res_addr(rom, res))
    # capacity of each record slot: distance to the next record start (or archive end)
    starts = sorted({off for off, size in arc.entries if size})
    end_of = {}
    for k, s in enumerate(starts):
        end_of[s] = starts[k + 1] if k + 1 < len(starts) else arc.total
    users = {}
    for i, (off, size) in enumerate(arc.entries):
        if size:
            users.setdefault(off, []).append(i)
    in_place, moved = [], []
    new_entries = list(arc.entries)
    for i, data in sorted(changed.items()):
        off, size = arc.entries[i]
        cap = end_of.get(off, 0) - off if size else 0
        shared = size and len(users.get(off, [])) > 1
        if size and not shared and len(data) <= cap:
            a = arc.base + off
            rom[a:a + cap] = bytes(data) + bytes(cap - len(data))
            new_entries[i] = (off, len(data))
            in_place.append(i)
        else:
            a = alloc.alloc(len(data) + (-len(data) % 16))
            rom[a:a + len(data)] = data
            new_entries[i] = (a - arc.base, len(data))  # rebased below if the header moves
            moved.append(i)
    if not moved:
        # header stays; only sizes may have changed
        rom[arc.base:arc.base + 16 + 16 * arc.count] = header_bytes(arc.tag, arc.total, new_entries)
        return {"res": res, "base": arc.base, "in_place": in_place, "moved": [], "header_moved": False}
    hdr_len = 16 + 16 * arc.count
    nb = alloc.alloc(hdr_len)
    rebased = [((arc.base + off - nb) & M32, size) if size else (0, 0) for off, size in new_entries]
    # total size: keep the span the header covers meaningful (end of farthest record)
    rom[nb:nb + hdr_len] = header_bytes(arc.tag, arc.total, rebased)
    set_res_addr(rom, res, nb)
    return {"res": res, "base": nb, "old_base": arc.base, "in_place": in_place, "moved": moved,
            "header_moved": True}
