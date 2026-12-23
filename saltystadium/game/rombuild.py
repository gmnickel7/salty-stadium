"""Builder: reads the user's Stadium 2 (USA) ROM, applies hook tables, fixes the
CIC-6103 header checksum and writes a new ROM. Never stores ROM bytes.

usage: python3 rombuild.py BASEROM OUT.z64 [--characters characters.yaml] [hookset ...]
"""
import hashlib, json, os, struct, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
US_MD5 = "1561c75d11cedf356a8ddb1a4a5f9d5d"
VRAM_TO_ROM = 0x7FFFF400  # main program: ROM 0x1000 -> VRAM 0x80000400
M = 0xFFFFFFFF


class BuildError(RuntimeError):
    pass


def normalise(data: bytes) -> bytearray:
    head = data[:4]
    if head == b"\x80\x37\x12\x40":
        return bytearray(data)
    if head == b"\x40\x12\x37\x80":  # .n64: little-endian words
        n = len(data) // 4
        return bytearray(struct.pack(f">{n}I", *struct.unpack(f"<{n}I", data)))
    if head == b"\x37\x80\x40\x12":  # .v64: byte-swapped pairs
        b = bytearray(data)
        b[0::2], b[1::2] = data[1::2], data[0::2]
        return b
    raise BuildError("not an N64 ROM")


def load_base(path: str) -> bytearray:
    rom = normalise(open(path, "rb").read())
    md5 = hashlib.md5(rom).hexdigest()
    if md5 != US_MD5:
        raise BuildError(f"base ROM md5 {md5} is not Pokemon Stadium 2 (USA) {US_MD5}")
    return rom


def crc6103(rom) -> tuple[int, int]:
    seed = 0xA3886759
    t1 = t2 = t3 = t4 = t5 = t6 = seed
    words = struct.unpack(">262144I", bytes(rom[0x1000:0x101000]))
    for d in words:
        if (t6 + d) & M < t6:
            t4 = (t4 + 1) & M
        t6 = (t6 + d) & M
        t3 ^= d
        s = d & 31
        r = ((d << s) | (d >> (32 - s))) & M if s else d
        t5 = (t5 + r) & M
        t2 = t2 ^ r if t2 > d else t2 ^ (t6 ^ d)
        t1 = (t1 + (t5 ^ d)) & M
    return ((t6 ^ t4) + t3) & M, ((t5 ^ t2) + t1) & M


def fix_crc(rom):
    if zlib.crc32(bytes(rom[0x40:0x1000])) != 0x0B050EE0:
        raise BuildError("boot code is not CIC-6103")
    c1, c2 = crc6103(rom)
    rom[0x10:0x18] = struct.pack(">II", c1, c2)
    return c1, c2


def load_hookset(name):
    with open(os.path.join(HERE, "hooks", name + ".json")) as f:
        return json.load(f)


def va_to_rom(va: int) -> int:
    if not 0x80000400 <= va < 0x800A7E80:
        raise BuildError(f"{va:#x} is outside the boot segment; overlay hooks need a module offset")
    return va - VRAM_TO_ROM


def apply_hooks(rom, hookset: dict):
    """Check every expected word first, then write. Refuses partial application."""
    plan = []
    for h in hookset["hooks"]:
        off = int(h["rom"], 16) if "rom" in h else va_to_rom(int(h["va"], 16))
        exp, new = int(h["expect"], 16), int(h["write"], 16)
        have = struct.unpack(">I", rom[off:off + 4])[0]
        if have != exp:
            raise BuildError(f"{hookset['name']}: ROM {off:#x} has {have:08x}, expected {exp:08x}")
        plan.append((off, new))
    for off, new in plan:
        rom[off:off + 4] = struct.pack(">I", new)
    return len(plan)


def apply_character_voices(rom, characters):
    """Announcer call-outs ("Oh, it's LeBron James!") for characters with a voice: entry."""
    import yaml
    from voices import apply_voices
    with open(characters, encoding="utf-8") as f:
        roster = yaml.safe_load(f)
    chars = roster.get("characters", [])
    entries = [(c["slot"], c["voice"]) for c in chars if c.get("voice")]
    if not entries:
        return 0
    used = set(roster.get("kept_species", [])) | {c["slot"] for c in chars}
    return len(apply_voices(rom, entries, os.path.dirname(os.path.abspath(characters)), used))


def build(base_path, out_path, hooksets=("free_battle_boot", "announcer", "music", "battlemusic"), characters=None):
    """characters: path of a characters.yaml roster (colour characters on donor slots), or None."""
    rom = load_base(base_path)
    applied = {}
    if characters:  # first: it checks the ROM is the untouched base
        sys.path.insert(0, HERE)
        from chars.apply import apply_characters
        rep = apply_characters(rom, characters)
        applied["characters"] = len(rep.get("characters", rep)) if isinstance(rep, dict) else "applied"
        applied["voices"] = apply_character_voices(rom, characters)
    applied.update({name: apply_hooks(rom, load_hookset(name)) for name in hooksets})
    c1, c2 = fix_crc(rom)
    with open(out_path, "wb") as f:
        f.write(rom)
    return {"out": out_path, "hooks": applied, "crc": f"{c1:08X}-{c2:08X}",
            "md5": hashlib.md5(rom).hexdigest()}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = sys.argv[3:]
    chars = None
    if "--characters" in args:
        i = args.index("--characters")
        chars = args[i + 1]
        del args[i:i + 2]
    print(json.dumps(build(sys.argv[1], sys.argv[2], args or ("free_battle_boot", "announcer", "music", "battlemusic"), chars), indent=1, default=str))
