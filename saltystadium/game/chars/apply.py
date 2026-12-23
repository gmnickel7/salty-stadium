"""apply_characters(rom, roster_path) -> report

Turns the roster's donor species slots into tier-A colour characters, in place, on a normalised
(z64) base ROM bytearray. The caller fixes the CRC and writes the ROM (no code bytes change here,
so the CRC is in fact unaffected, but fixing it is harmless).

Changes, per character (slot N = species N):
  resource 6 record N   model: every texture/palette/material tint recoloured (same sizes),
                        re-packed PERS-SZP with the matching Yay0 encoder
  resource 4 record N-1 icon (40x40 RGBA16) recoloured
  resource 2 record 0   species-name string N-1 -> the colour name
Records that still fit their retail slot are written in place; otherwise they go to the
allocation region (default: the never-read objects archive, ROM 0x2000000-0x2230000) with a new
archive header there and the resource-table entry repointed.
"""
import hashlib
import os
import struct
import sys

import numpy as np
import yaml

from . import archive as A
from . import model as M
from . import recolor as R
from . import yay0

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rombuild import US_MD5  # noqa: E402

RES_MOTION, RES_STRINGS, RES_ICONS, RES_MODELS, RES_POSES, RES_SHINY = 0, 2, 4, 6, 7, 14
RES_META = 10  # flat table, 16 bytes per species from species 1 (not an archive)

# The battle scene's own per-species rows, read straight from the ROM when a fighter is loaded:
# (offset from BATTLE_TABLES, row bytes), row = species id - 1. In this order: stance and shadow
# floats; body size, hover height and camera radius; hit points; per-clip settings; send-out
# camera preset.
BATTLE_TABLES = 0x49B780
CAMERA = ((0x04, 0.9), (0x14, 1.0))   # distance share 0.9 keeps tall heads in close-ups and the move menu
WINNER = ((0x04, 0.0), (0x0C, 1.0))     # BATTLE_ROWS[0] floats, same idea (end-of-battle winner shot)
# Battle HUD portrait aim (BATTLE_ROWS[2], floats at +8 forward and +0xC up): the donor's point
# is its crouched face; a person's face sits higher, by the figure's size.
PORTRAIT = ((0x08, 2.0), (0x0C, 79.6))
BATTLE_ROWS = ((0x0000, 0x20), (0x22E0, 0x30), (0x5730, 0x20), (0x8970, 0x50), (0xE0A0, 0x10))


def load_roster(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    chars = data["characters"]
    for c in chars:
        c["_dir"] = os.path.dirname(os.path.abspath(path))
    kept = set(data.get("kept_species", []))
    slots = [c["slot"] for c in chars]
    if len(set(slots)) != len(slots):
        raise ValueError("duplicate slots in roster")
    names = [c["name"] for c in chars]
    if len(set(names)) != len(names):
        raise ValueError("duplicate names in roster")
    for c in chars:
        if c["slot"] in kept:
            raise ValueError(f"{c['name']}: slot {c['slot']} is a kept species")
        if not 1 <= c["slot"] <= 251:
            raise ValueError(f"{c['name']}: slot {c['slot']} out of range")
        if "rgb" not in c and "look" not in c and "human" not in c and "beast" not in c:
            raise ValueError(f"{c['name']}: needs rgb (one colour), look (several), human (a person) or beast (an animal)")
    return chars


def species_names(rom):
    arc = A.Archive.parse(rom, A.res_addr(rom, RES_STRINGS))
    rec = arc.record(rom, 0)
    n = struct.unpack_from(">I", rec)[0]
    offs = struct.unpack_from(f">{n}I", rec, 4)
    return [rec[o:rec.index(b"\0", o)].decode("latin-1") for o in offs]


def set_model_species(m: M.Model, species: int):
    """A model moved to another species slot: its descriptor (+0 u16) and selector key carry the
    species id; rewrite both so the model matches the slot it is loaded from."""
    struct.pack_into(">H", m.raw, m.desc, species)
    if m.selector:
        struct.pack_into(">I", m.raw, m.selector["off"], (species << 16) | 1)


def build_character(rom, c, model_rec: bytes, icon_rec: bytes, base: int | None = None):
    """Pure function: returns (new model record, new icon record, summary, before/after model).
    base: species id whose model/icon records were passed (default: the slot's own)."""
    base = base or c["slot"]
    raw = yay0.unpack(model_rec)
    before = M.Model(raw, species=base)
    if c.get("human"):   # a new human body on the base's skeleton (the base must be human.DONOR)
        from . import human as H
        if base != H.DONOR:
            raise ValueError(f"{c['name']}: a human body needs base species {H.DONOR}")
        raw = H.build_model(raw, c["human"], c.get("_dir", "."))
        face = H.icon(H.load_skin(os.path.join(c.get("_dir", "."), c["human"]["skin"]))[1])
        icon_rec = bytes(np.where(face[..., 3].reshape(-1) > 0, np.frombuffer(M.pack5551(face), ">u2"),
                                  0x7BDE).astype(">u2").tobytes())
    if c.get("beast"):   # a new animal body on the base's four-legged skeleton (beast.RIGS)
        from . import beast as BE
        from . import body as B
        rig = BE.RIGS[c["beast"].get("rig", "dog")]
        if base != rig["donor"]:
            raise ValueError(f"{c['name']}: a {c['beast'].get('rig', 'dog')} body needs base species {rig['donor']}")
        face = BE.icon(B.skeleton(M.Model(raw, species=base)), c["beast"])
        raw = BE.build_model(raw, c["beast"])
        icon_rec = bytes(np.where(face[..., 3].reshape(-1) > 0, np.frombuffer(M.pack5551(face), ">u2"),
                                  0x7BDE).astype(">u2").tobytes())
    m = M.Model(raw, species=base)
    if m.unresolved:
        raise M.FormatError(f"{c['name']}: unresolved model parts {m.unresolved}")
    if c.get("human"):
        summ, icon = {"human": c["human"].get("skin")}, icon_rec
    elif c.get("beast"):
        summ, icon = {"beast": c["beast"].get("rig", "dog")}, icon_rec
    elif "look" in c:
        from . import look as L
        summ, icon_map = L.apply_look(m, c["look"])
        icon = L.recolor_icon(icon_rec, icon_map)
    else:
        ctx = R.model_context(m, c["rgb"])
        summ = R.recolor_model(m, c["rgb"])
        icon = R.recolor_icon(icon_rec, ctx)
    if c.get("face"):  # the person's head: data/skins/NAME/tex_<index>.png over the head textures
        load_face_layers(m, os.path.join(c.get("_dir", "."), c["face"]), base)
    for j, k in (c.get("joint_scale") or {}).items():   # e.g. fold away the base body's hair horns
        set_joint_scale(m, int(j), float(k))
    if base != c["slot"]:
        set_model_species(m, c["slot"])
    new_raw = bytes(m.raw)
    rec = yay0.pack(new_raw)
    assert yay0.unpack(rec) == new_raw
    return rec, icon, summ, before, m, None


def set_joint_scale(m: M.Model, joint: int, k: float):
    """Scale the geometry of one joint about the joint itself (0 folds it away). The skeleton is
    left alone: the poses and animations own it."""
    import struct
    from . import mesh as ME
    offs = {off for tri in ME.extract(m, local=True).vtx for off, j in tri if j == joint}
    if not offs:
        raise M.FormatError(f"joint {joint} draws nothing")
    for off in offs:
        xyz = struct.unpack_from(">hhh", m.raw, off)
        struct.pack_into(">hhh", m.raw, off, *[int(round(v * k)) for v in xyz])


def load_face_layers(m: M.Model, folder: str, base: int | None = None):
    import numpy as np
    from PIL import Image
    from . import face as F
    layers = {}
    for n in os.listdir(folder):
        if n.startswith("tex_") and n.endswith(".png"):
            layers[int(n[4:-4])] = np.asarray(Image.open(os.path.join(folder, n)).convert("RGBA"))
    F.apply_layers(m, layers, base)


def species_id(names, name) -> int:
    """Species id from its retail name (case-insensitive) or an int."""
    if isinstance(name, int):
        return name
    up = [n.upper() for n in names]
    try:
        return up.index(str(name).upper()) + 1
    except ValueError:
        raise ValueError(f"unknown species {name!r}") from None


def alias_entries(rom: bytearray, res: int, pairs: dict):
    """Point archive entries dst at src's record (no bytes copied; the header is rewritten in
    place, entry count unchanged). pairs: {dst index: src index}."""
    arc = A.Archive.parse(rom, A.res_addr(rom, res))
    ents = list(arc.entries)
    for d, s_ in pairs.items():
        ents[d] = arc.entries[s_]
    rom[arc.base:arc.base + 16 + 16 * arc.count] = A.header_bytes(arc.tag, arc.total, ents)


def swap_body(rom: bytearray, swaps: dict):
    """Give slot N species B's skeleton data: pose bank (7), battle motions (0, record N-1),
    shiny set (14), the 16-byte species metadata row (10) and the battle scene's rows
    (BATTLE_ROWS: size, height above the ground, camera). swaps: {slot: base species}."""
    if not swaps:
        return
    alias_entries(rom, RES_POSES, dict(swaps))
    alias_entries(rom, RES_SHINY, dict(swaps))
    alias_entries(rom, RES_MOTION, {d - 1: b - 1 for d, b in swaps.items()})
    meta = A.res_addr(rom, RES_META)
    orig = bytes(rom[meta:meta + 16 * 256])
    for d, b in swaps.items():      # row = species id - 1 (the s16 at +12 is 0 for species that hover)
        rom[meta + 16 * (d - 1):meta + 16 * d] = orig[16 * (b - 1):16 * b]
    for off, size in BATTLE_ROWS:
        at = BATTLE_TABLES + off
        orig = bytes(rom[at:at + size * 256])
        for d, b in swaps.items():
            rom[at + size * (d - 1):at + size * d] = orig[size * (b - 1):size * b]


def human_rows(rom: bytearray, humans: dict):
    """The battle camera takes its distance and the height it aims at from the fighter's size
    row (BATTLE_ROWS[1], floats at +4 and +0x14). A person stands taller than the donor does in
    its crouch, by the person's size: both grow with it (CAMERA: how much of the extra height
    each takes) so the head stays in the picture. The HUD portrait aims at PORTRAIT, scaled
by the figure size. humans: {slot: figure size}."""
    from . import human as H
    off, size = BATTLE_ROWS[1]
    for slot, k in humans.items():
        at = BATTLE_TABLES + off + size * (slot - 1)
        extra = H.TALLER * k / H.BASE_SIZE - 1
        for f, share in CAMERA:
            v = struct.unpack_from(">f", rom, at + f)[0]
            struct.pack_into(">f", rom, at + f, v * (1 + share * extra))
        at0 = BATTLE_TABLES + BATTLE_ROWS[0][0] + BATTLE_ROWS[0][1] * (slot - 1)
        for f, share in WINNER:
            v = struct.unpack_from(">f", rom, at0 + f)[0]
            struct.pack_into(">f", rom, at0 + f, v * (1 + share * extra))
        at = BATTLE_TABLES + BATTLE_ROWS[2][0] + BATTLE_ROWS[2][1] * (slot - 1)
        for f, v in PORTRAIT:
            struct.pack_into(">f", rom, at + f, v * k)


def human_size(spec: dict) -> float:
    from . import human as H
    return H.BASE_SIZE * dict(H.DEFAULTS, **(spec.get("build") or {}))["height"]


def human_motions(rom: bytearray, humans: dict, alloc: A.Allocator) -> dict:
    """Give the human slots the human pose bank, built once from the donor's and shared.
    humans: {slot: figure size}."""
    from . import human as H
    from . import humanmotion as HM
    from . import motion as MO
    poses = A.Archive.parse(rom, A.res_addr(rom, RES_POSES))
    models = A.Archive.parse(rom, A.res_addr(rom, RES_MODELS))
    donor = M.Model(yay0.unpack(models.record(rom, H.DONOR)), species=H.DONOR)
    clips = HM.build(MO.Rig.of(donor), MO.decode_bank(poses.record(rom, H.DONOR)))
    plain = list(humans)
    res = A.rewrite_records(rom, RES_POSES, {plain[0]: MO.encode_bank(clips)}, alloc)
    alias_entries(rom, RES_POSES, {s: plain[0] for s in plain[1:]})
    return res


def apply_characters(rom: bytearray, roster_path: str, region=A.OBJECTS_REGION,
                     keep_models: bool = False) -> dict:
    md5 = hashlib.md5(rom).hexdigest()
    if md5 != US_MD5:
        raise ValueError(f"ROM md5 {md5} is not the unmodified Stadium 2 (USA) base {US_MD5}")
    chars = load_roster(roster_path)
    names = species_names(rom)
    for c in chars:
        have = names[c["slot"] - 1]
        plain = lambda t: "".join(ch for ch in str(t).upper() if ch.isascii() and ch.isalnum())
        if plain(have) != plain(c["donor"]):   # the game's gender signs (NIDORAN) are not plain text
            raise ValueError(f"{c['name']}: slot {c['slot']} is {have}, roster says donor {c['donor']}")

    models = A.Archive.parse(rom, A.res_addr(rom, RES_MODELS))
    icons = A.Archive.parse(rom, A.res_addr(rom, RES_ICONS))
    strings = A.Archive.parse(rom, A.res_addr(rom, RES_STRINGS))

    # Build everything first (no ROM writes until all 50 succeed).
    new_models, new_icons, renames, per_char, kept = {}, {}, {}, [], {}
    swaps = {}
    for c in chars:
        s = c["slot"]
        b = species_id(names, c["base"]) if c.get("base") else s
        if b != s:
            swaps[s] = b
        rec, icon, summ, before, after, ctx = build_character(
            rom, c, models.record(rom, b), icons.record(rom, b - 1), base=b)
        new_models[s] = rec
        new_icons[s - 1] = icon
        renames[s - 1] = c["name"]
        per_char.append({"name": c["name"], "slot": s, "donor": c["donor"], "base": names[b - 1],
                         "model_bytes": [models.entries[s][1], len(rec)], **summ})
        if keep_models:
            kept[c["name"]] = (before, after, icons.record(rom, b - 1), icon)
    names_rec = R.rebuild_name_table(strings.record(rom, 0), renames)

    alloc = A.Allocator(*region)
    start = alloc.pos
    humans = {c["slot"]: human_size(c["human"]) for c in chars if c.get("human")}
    swap_body(rom, swaps)
    res = {
        "models": A.rewrite_records(rom, RES_MODELS, new_models, alloc),
        "icons": A.rewrite_records(rom, RES_ICONS, new_icons, alloc),
        "names": A.rewrite_records(rom, RES_STRINGS, {0: names_rec}, alloc),
    }
    if humans:
        res["motions"] = human_motions(rom, humans, alloc)
        human_rows(rom, humans)
    # Verify by reading back through the (possibly moved) archives.
    m2 = A.Archive.parse(rom, A.res_addr(rom, RES_MODELS))
    i2 = A.Archive.parse(rom, A.res_addr(rom, RES_ICONS))
    s2 = A.Archive.parse(rom, A.res_addr(rom, RES_STRINGS))
    for s, rec in new_models.items():
        assert yay0.unpack(m2.record(rom, s)) == yay0.unpack(rec), f"model {s} readback"
    for k, rec in new_icons.items():
        assert i2.record(rom, k) == rec, f"icon {k} readback"
    assert s2.record(rom, 0) == names_rec
    got = species_names(rom)
    for c in chars:
        assert got[c["slot"] - 1] == c["name"]
    report = {
        "base_md5": md5,
        "characters": per_char,
        "archives": {k: {kk: (hex(vv) if type(vv) is int else vv) for kk, vv in v.items()
                         if kk in ("base", "old_base", "header_moved")}
                     | {"in_place": len(v["in_place"]), "moved": len(v["moved"])}
                     for k, v in res.items()},
        "region_used": [hex(start), hex(alloc.pos)] if alloc.pos > start else None,
        "names_record_bytes": [strings.entries[0][1], len(names_rec)],
    }
    if keep_models:
        report["_models"] = kept
    return report
