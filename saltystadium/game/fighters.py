"""Turn a betting-core Corner into the bytes of one 0x58-byte team-block entry.
Layout (confirmed on the USA ROM, 2026-12-19): species +0, item +1, moves +2..5,
exp +8 (u32), stat exp +0x0C (5 x u16), DVs +0x16 (u16), PP +0x18..0x1B, happiness +0x1C,
level +0x1D, HP +0x26, max HP +0x28, atk +0x2A, def +0x2C, spe +0x2E, spa +0x30,
spd +0x32 (all u16), nickname +0x34 (ASCII, zero-terminated)."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = 0x58
# The team blocks and the battle menu bytes live on the heap, so they move when a build changes the
# size of anything loaded before them (the colour characters' name table moves them by -0x80).
# Stock-ROM addresses, for reference only: teams 0x80145268 / 0x80145748, menu bytes 0x801DD105 / 0x801DD11D.
TEAM_PTRS = (0x800D1B78, 0x800D1B7C)   # static: pointer to each side's player record; team block = ptr + 0x18
TEAM_OFF = 0x18
PHASE_OFF = (0x55, 0x6D)               # from the heap word that points at the 1P team block (next word: 2P)
LEAD_SPECIES = (63, 181)               # rental leads prepare.py picks: 1P Abra, 2P Ampharos
# Menu byte values: 1 command menu, 2 move menu, 0x0B animating, 0x05 switch prompt, 0 outside battle.
MODE = 0x8009DE94                      # game mode word (0x10 Free Battle)
NAME_MAX = 10
LEVEL = 100
# Max HP of every fighter in a fight (stock and custom, and any added later), as a share of its normal
# level-100 HP. The owner asked 2026-12-22 for 20% less HP so fights are shorter. The max itself is
# lowered, so a fight starts on a full bar and the game's HP numbers, healing and the overlay agree.
# 2026-12-23: another 20% off (0.8 x 0.8).
HP_SCALE = 0.64

with open(os.path.join(HERE, "hooks", "moves_gen2.json")) as _f:
    MOVES = json.load(_f)


def move_info(name: str) -> tuple[int, int]:
    key = re.sub(r"[^A-Z0-9]", "", name.upper())
    if key not in MOVES:
        raise KeyError(f"unknown move {name!r}")
    m = MOVES[key]
    return m["id"], m["pp"]


def gen2_stats(base: dict, level: int = LEVEL) -> dict:
    """Max DVs (15) and max stat exp (65535), as the Stadium rental sets use for level 100."""
    bonus = 64  # ceil(sqrt(65535)) // 4

    def calc(b, extra):
        return ((b + 15) * 2 + bonus) * level // 100 + extra

    return {"hp": calc(base.get("hp", 80), level + 10), "atk": calc(base.get("atk", 80), 5),
            "def": calc(base.get("def", 80), 5), "spe": calc(base.get("spe", 80), 5),
            "spa": calc(base.get("spa", 80), 5), "spd": calc(base.get("spd", 80), 5)}


def fight_stats(base: dict) -> dict:
    """gen2_stats with max HP scaled by HP_SCALE: what every fighter brings into a fight."""
    s = gen2_stats(base)
    s["hp"] = max(1, round(s["hp"] * HP_SCALE))
    return s


# Gen 2 type ids, and the species base-data table in RAM (22 bytes per species from species 1;
# type 1 and type 2 at +6 and +7). The battle reads the types from here when it starts, and every
# fight starts from the ready savestate, so a write lasts one fight.
TYPE_IDS = {"normal": 0x00, "fighting": 0x01, "flying": 0x02, "poison": 0x03, "ground": 0x04,
            "rock": 0x05, "bug": 0x07, "ghost": 0x08, "steel": 0x09, "fire": 0x14, "water": 0x15,
            "grass": 0x16, "electric": 0x17, "psychic": 0x18, "ice": 0x19, "dragon": 0x1A, "dark": 0x1B}
BASE_TABLE = 0x80098321
BASE_ROW = 22


def type_addr(species: int) -> int:
    return BASE_TABLE + (species - 1) * BASE_ROW + 6


@dataclass
class FighterSpec:
    species: int
    name: str
    moves: list[int]
    pp: list[int]
    stats: dict
    types: list[int] | None = None      # None: the species' own types
    female: bool = False                # attack DV 0: the HP box shows the female sign

    def to_json(self):
        return {"species": self.species, "name": self.name, "moves": self.moves, "pp": self.pp,
                "stats": self.stats, "female": self.female, "types": self.types}

    @classmethod
    def from_corner(cls, corner) -> "FighterSpec":
        f = corner.fighter
        if not f.slot or not 1 <= f.slot <= 251:
            raise ValueError(f"fighter {f.key} has no valid species slot")
        ids, pps = zip(*(move_info(m) for m in corner.moves[:4]))
        types = None
        if getattr(corner, "types", None) and (f.kind == "custom" or list(corner.types) != list(f.types)):
            ids_t = [TYPE_IDS[t] for t in corner.types[:2]]
            types = ids_t + ids_t[:1] if len(ids_t) == 1 else ids_t
        return cls(f.slot, (getattr(f, "label", None) or f.name).upper()[:NAME_MAX], list(ids), list(pps),
                   fight_stats(getattr(corner, "stats", None) or f.stats), types, female=getattr(f, "gender", None) == "female")


def block_bytes(spec: dict, template: bytes) -> bytes:
    """Return a new block entry from the game's own entry (keeps fields we don't own)."""
    b = bytearray(template)
    b[0] = spec["species"]
    b[1] = 0  # no held item
    moves = (spec["moves"] + [0, 0, 0, 0])[:4]
    pps = (spec["pp"] + [0, 0, 0, 0])[:4]
    b[2:6] = bytes(moves)
    b[0x0C:0x16] = b"\xff\xff" * 5
    # DVs. Attack DV 0 makes the HP box show the female sign on any species that has females
    # (stats are written below, so the DVs change nothing else; 0x0FFF is not shiny).
    b[0x16:0x18] = b"\x0f\xff" if spec.get("female") else b"\xff\xff"
    b[0x18:0x1C] = bytes(min(p, 0x3F) for p in pps)
    b[0x1D] = LEVEL
    s = spec["stats"]
    for off, v in ((0x26, s["hp"]), (0x28, s["hp"]), (0x2A, s["atk"]), (0x2C, s["def"]),
                   (0x2E, s["spe"]), (0x30, s["spa"]), (0x32, s["spd"])):
        b[off:off + 2] = v.to_bytes(2, "big")
    name = spec["name"].encode("ascii", "replace")[:NAME_MAX]
    b[0x34:0x34 + NAME_MAX + 1] = name + b"\0" * (NAME_MAX + 1 - len(name))
    return bytes(b)
