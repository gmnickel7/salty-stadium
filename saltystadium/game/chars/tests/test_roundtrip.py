"""Round-trip tests (need the base ROM). Run from saltystadium/game: python3 -m pytest -q chars/tests"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rombuild import load_base  # noqa: E402

from chars import archive as A, model as M, recolor as R, yay0  # noqa: E402
from chars.apply import BATTLE_ROWS, BATTLE_TABLES, apply_characters, load_roster  # noqa: E402

BASE = os.environ.get("BASEROM", "baserom.us.z64")
ROSTER = os.environ.get("ROSTER", os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "data", "characters.yaml"))
_ROM = None


def rom():
    global _ROM
    if _ROM is None:
        _ROM = bytes(load_base(BASE))
    return _ROM


def test_models_yay0_roundtrip():
    r = rom()
    arc = A.Archive.parse(r, A.res_addr(r, 6))
    assert arc.count == 282
    exact = pad_only = 0
    for i in range(arc.count):
        rec = arc.record(r, i)
        raw = yay0.unpack(rec)
        new = yay0.pack(raw)
        n = yay0.stream_len(rec)
        assert len(new) == len(rec), i
        assert new[:n] == rec[:n], f"model {i}: Yay0 stream differs"
        assert yay0.unpack(new) == raw
        if new == rec:
            exact += 1
        else:
            assert not any(new[n:]), i  # only the retail padding garbage differs
            pad_only += 1
    print(f"models: {exact} byte-identical records, {pad_only} identical streams (retail pad garbage only)")
    # pure-python decoder agrees with crunch64 (sample: slow in Python)
    for i in (0, 6, 88, 208, 281):
        rec = arc.record(r, i)
        assert yay0.decode_py(rec[0x18:]) == yay0.unpack(rec)


def test_model_walk_and_texture_codecs():
    r = rom()
    arc = A.Archive.parse(r, A.res_addr(r, 6))
    ntex = ntl = 0
    for i in range(arc.count):
        m = M.Model(yay0.unpack(arc.record(r, i)), species=i)
        assert not m.unresolved, (i, m.unresolved)
        assert m.selector is not None, i
        for t in m.all_textures():
            data = bytes(m.raw[t.off:t.off + t.nbytes])
            assert t.off + t.nbytes <= m.reloc_off
            if t.fmt != 2:
                px = M.decode_texture(data, t.fmt, t.siz, t.w, t.h)
                assert M.encode_texture(px, t.fmt, t.siz) == data, (i, t)
            ntex += 1
        for tl in m.all_tluts():
            assert M.pack5551(m.get_tlut(tl)) == bytes(m.raw[tl.off:tl.off + 2 * tl.count])
            ntl += 1
    print(f"walked 282 models: {ntex} textures, {ntl} palettes, all codecs byte-exact")


def test_archives_rebuild_identity():
    r = rom()
    for res in (2, 4, 6):
        arc = A.Archive.parse(r, A.res_addr(r, res))
        assert A.build(arc.tag, arc.records(r)) == r[arc.base:arc.base + arc.total], res
    s = A.Archive.parse(r, A.res_addr(r, 2))
    assert R.rebuild_name_table(s.record(r, 0), {}) == s.record(r, 0)


def test_apply_characters():
    base = rom()
    work = bytearray(base)
    rep = apply_characters(work, ROSTER)
    chars = load_roster(ROSTER)
    assert len(rep["characters"]) == len(chars) >= 50
    slots = {c["slot"] for c in chars}
    for res, changed in ((6, slots), (4, {s - 1 for s in slots}), (2, {0})):
        old = A.Archive.parse(base, A.res_addr(base, res))
        new = A.Archive.parse(work, A.res_addr(work, res))
        assert new.count == old.count
        for i in range(old.count):
            a, b = old.record(base, i), new.record(work, i)
            if i in changed:
                if res == 6:
                    raw = yay0.unpack(b)
                    src = next((c.get("base") for c in chars if c["slot"] == i), None)
                    if src is None:  # recoloured in place: same size as the donor's model
                        assert len(raw) == len(yay0.unpack(a))
                    assert yay0.pack(raw)[:yay0.stream_len(b)] == b[:yay0.stream_len(b)]
                    m = M.Model(raw, species=i)   # rewritten model still parses cleanly
                    assert not m.unresolved
                else:
                    assert len(b) > 0
            else:
                assert a == b, (res, i)
        # rewritten archive: records stay 16-aligned and never overlap
        spans = sorted((new.rom_off(i), new.rom_off(i) + sz) for i, (o, sz) in enumerate(new.entries) if sz)
        spans = sorted(set(spans))
        assert all(a % 16 == 0 for a, _ in spans)
        assert all(b1 <= a2 for (_, b1), (a2, _) in zip(spans, spans[1:])), res
    # nothing outside the touched archives (and header CRC area) changed
    diff = np.flatnonzero(np.frombuffer(base, np.uint8) != np.frombuffer(bytes(work), np.uint8))
    spans = []
    swapped = any(c.get("base") for c in chars)   # base bodies also alias poses, motions, shiny sets, size rows
    for res in (2, 4, 6) + ((0, 7, 14) if swapped else ()):
        arc = A.Archive.parse(base, A.res_addr(base, res))
        spans.append((arc.base, arc.base + arc.total))
    if swapped:  # res 10: flat 16-byte rows, one per species
        spans.append((A.res_addr(base, 10), A.res_addr(base, 10) + 16 * 253))
        for off, size in BATTLE_ROWS:   # and the battle scene's rows
            spans.append((BATTLE_TABLES + off, BATTLE_TABLES + off + size * 256))
    if rep["region_used"]:
        spans.append(tuple(int(x, 16) for x in rep["region_used"]))
    spans.append((A.RES_TABLE, A.RES_TABLE + 4 * A.N_RES))
    out = [d for d in diff if not any(a <= d < b for a, b in spans)]
    assert not out, f"unexpected changes at {[hex(x) for x in out[:5]]}"
    # md5 guard: refuses a modified ROM
    try:
        apply_characters(work, ROSTER)
        raise AssertionError("modified ROM accepted")
    except ValueError:
        pass
    print("apply:", rep["archives"], "region", rep["region_used"])


def test_relocation_path():
    """Force records that do not fit: header + records move to the objects region."""
    work = bytearray(rom())
    old = A.Archive.parse(work, A.res_addr(work, 6))
    big = {6: yay0.pack(np.random.default_rng(1).integers(0, 256, 60000, dtype=np.uint8).tobytes()), 9: old.record(work, 9) + bytes(0x40000)}
    rep = A.rewrite_records(work, 6, big, A.Allocator(*A.OBJECTS_REGION))
    assert rep["header_moved"] and sorted(rep["moved"]) == [6, 9]
    new = A.Archive.parse(work, A.res_addr(work, 6))
    assert A.OBJECTS_REGION[0] <= new.base < A.OBJECTS_REGION[1]
    for i in range(old.count):
        want = big.get(i, old.record(rom(), i))
        assert new.record(work, i) == want, i


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_base_model_swap_and_look(tmp_path):
    """A character on another species' body: model, icon, pose bank, motions, shiny set and size row
    all come from the base species; the model is relabelled to its slot; a multi-colour look paints."""
    roster = tmp_path / "c.yaml"
    roster.write_text("kept_species: [25]\ncharacters:\n"
                      "  - {name: TESTA, slot: 6, donor: Charizard, base: Gengar, "
                      "look: {colors: [[230, 120, 20], [40, 110, 30]], neutral: [250, 200, 90]}}\n")
    r = bytearray(rom())
    apply_characters(r, str(roster))
    src = rom()
    for res, d, b in ((7, 6, 94), (14, 6, 94), (0, 5, 93)):
        a0, a1 = A.Archive.parse(src, A.res_addr(src, res)), A.Archive.parse(r, A.res_addr(r, res))
        assert a1.record(r, d) == a0.record(src, b), res
    meta0, meta1 = A.res_addr(src, 10), A.res_addr(r, 10)
    assert r[meta1 + 16 * 5:meta1 + 16 * 6] == src[meta0 + 16 * 93:meta0 + 16 * 94]
    m = M.Model(yay0.unpack(A.Archive.parse(r, A.res_addr(r, 6)).record(r, 6)), species=6)
    assert m.u16(m.desc) == 6 and m.selector is not None
    g = M.Model(yay0.unpack(A.Archive.parse(src, A.res_addr(src, 6)).record(src, 94)), species=94)
    assert len(m.raw) == len(g.raw) and m.raw != g.raw
