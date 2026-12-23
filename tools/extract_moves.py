"""Rebuild data/moves.json from the Pokemon Stadium 2 (USA) ROM: type, power, PP and description of all 251 moves.

  python tools/extract_moves.py baserom.us.z64

This game has no per-move physical/special flag: a damaging move is physical or special by its type
(type ids below 0x14 are physical, the rest special). Names use the spelling of data/roster.toml.
"""
import json
import re
import struct
import sys
import tomllib
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
MOVE_TABLE = 0x98430               # 251 records: effect, power, type, accuracy, PP, effect chance
TYPES = {0: "Normal", 1: "Fighting", 2: "Flying", 3: "Poison", 4: "Ground", 5: "Rock", 7: "Bug", 8: "Ghost",
         9: "Steel", 0x13: "???", 0x14: "Fire", 0x15: "Water", 0x16: "Grass", 0x17: "Electric",
         0x18: "Psychic", 0x19: "Ice", 0x1A: "Dragon", 0x1B: "Dark"}
ZERO_POWER_DAMAGE = {"guillotine", "bide"}     # power 0 in the table, but they do damage
ONE_HIT_KO = {"guillotine", "horndrill", "fissure"}


def power_of(k, power, damage):
    """What !move shows as Power: the table's number, "Varies" for a stored 1 or 0 that isn't real
    (Counter, Seismic Toss, Low Kick-style moves, Bide), "One-hit KO" for the three OHKO moves,
    None for status moves."""
    if not damage:
        return None
    if k in ONE_HIT_KO:
        return "One-hit KO"
    return "Varies" if power <= 1 else power
REAL_HYPHENS = {"one-in", "in-four", "in-two", "in-ten", "FLYING-type", "FIRE-type"}


def key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def strings(rom, first_text):
    """All strings of the text file whose first string is first_text (a count, then offsets, then text)."""
    first = rom.index(first_text)
    for base in range(first - 1200, first):
        n, off = struct.unpack(">II", rom[base:base + 8])
        if n == 251 and base + off == first:
            offs = struct.unpack(f">{n}I", rom[base + 4:base + 4 + 4 * n])
            return [rom[base + o:rom.index(b"\0", base + o)].decode("latin-1") for o in offs]
    raise SystemExit("text table not found: is this the USA ROM?")


def unwrap(text):
    """Undo the game's line breaks; "para-/lyzing" becomes "paralyzing", "one-/in-ten" keeps its hyphen."""
    def join(m):
        a, b = m.groups()
        keep = f"{a}-{b}" in REAL_HYPHENS
        return f"{a}-{b}" if keep else a + b
    text = re.sub(r"([A-Za-z]+)-\n([A-Za-z]+)", join, text).replace("%%", "%")
    return " ".join(text.split())


def main():
    rom = Path(sys.argv[1]).read_bytes()
    sys.path.insert(0, str(DATA.parent / "saltystadium" / "game"))
    from rombuild import normalise                 # .n64 / .v64 dumps: to the .z64 byte order
    rom = bytes(normalise(rom))
    with open(DATA / "roster.toml", "rb") as f:
        spelling = {key(n): n for n in tomllib.load(f)["moves"]["allowed"]}
    names = strings(rom, b"POUND\0KARATE CHOP\0")
    texts = strings(rom, b"A NORMAL-type attack. Slightly\nstronger")
    out = []
    for i, (name, text) in enumerate(zip(names, texts)):
        _, power, typ, _, pp, _ = rom[MOVE_TABLE + 6 * i:MOVE_TABLE + 6 * i + 6]
        k = key(name)
        damage = power > 0 or k in ZERO_POWER_DAMAGE
        out.append({"name": spelling.get(k, name.title()), "type": TYPES[typ],
                    "category": ("Special" if typ >= 0x14 else "Physical") if damage else "Status",
                    "power": power_of(k, power, damage), "pp": pp, "text": unwrap(text)})
    hp = next(m for m in out if m["name"] == "Hidden Power")
    hp["type"], hp["category"] = "Type depends on the fighter", "Physical or Special to match"
    with open(DATA / "moves.json", "w", encoding="utf-8", newline="\n") as f:
        f.write("[\n" + ",\n".join(json.dumps(m, ensure_ascii=False) for m in out) + "\n]\n")
    print(f"{len(out)} moves; not in roster.toml: {[m['name'] for m in out if key(m['name']) not in spelling]}")


if __name__ == "__main__":
    main()
