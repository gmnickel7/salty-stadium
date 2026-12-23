"""Pose banks: the clip codec reproduces the game's own data byte for byte, and the human bank
keeps the donor's clip layout while standing the figure upright with its feet on the floor."""
import os
import struct

import numpy as np
import pytest

from chars import apply as AP
from chars import archive as A
from chars import human as H
from chars import humanmotion as HM
from chars import model as M
from chars import motion as MO
from chars import yay0

ROM = os.environ.get("BASEROM", "baserom.us.z64")
needs_rom = pytest.mark.skipif(not os.path.exists(ROM), reason="needs the base ROM")


def base():
    from rombuild import load_base
    return load_base(ROM)


def donor(rom):
    models = A.Archive.parse(rom, A.res_addr(rom, AP.RES_MODELS))
    poses = A.Archive.parse(rom, A.res_addr(rom, AP.RES_POSES))
    m = M.Model(yay0.unpack(models.record(rom, H.DONOR)), species=H.DONOR)
    return MO.Rig.of(m), poses.record(rom, H.DONOR)


def made_up_clip(kind=2, frames=20, joints=5, seed=3):
    rng = np.random.default_rng(seed)
    c = MO.Clip(kind, np.ones((frames, joints, 3)), rng.integers(0, MO.TURN, (frames, joints, 3)),
                rng.integers(-2048, 2048, (frames, joints, 3)))
    c.rot[:, 0] = 77                    # constant tracks
    c.trans[8:, 1] = c.trans[8, 1]      # a track that holds its last sample
    c.scale[:, 2, 1] = np.linspace(1.0, 1.5, frames).round(3)
    return c


def same(a, b):
    return (a.kind == b.kind and np.array_equal(a.rot, b.rot) and np.array_equal(a.trans, b.trans)
            and np.allclose(a.scale, b.scale))


def test_clip_round_trip():
    for kind in (1, 2, 2 | MO.WIDE_TRANS):
        c = made_up_clip(kind)
        data = MO.encode(c)
        assert len(data) % 16 == 0
        assert same(MO.decode(data), c)
    bank = MO.encode_bank([made_up_clip(1), made_up_clip(2, 31)])
    assert [c.frames for c in MO.decode_bank(bank)] == [20, 31]


def test_clip_limits():
    c = made_up_clip()
    c.trans[0, 0, 0] = 5000
    with pytest.raises(ValueError):
        MO.encode(c)
    with pytest.raises(ValueError):
        MO.encode(made_up_clip(frames=300))


def test_euler_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        m = MO.euler_matrix(rng.integers(0, MO.TURN, 3))
        assert np.allclose(MO.euler_matrix(MO.matrix_euler(m)), m, atol=1e-9)


@needs_rom
def test_game_banks_round_trip():
    rom = base()
    poses = A.Archive.parse(rom, A.res_addr(rom, AP.RES_POSES))
    for species in (1, 6, 25, 67, 68, 94, 150, 236):
        rec = poses.record(rom, species)
        assert MO.encode_bank(MO.decode_bank(rec)) == rec, species


@needs_rom
def test_human_bank():
    rom = base()
    rig, rec = donor(rom)
    stock = MO.decode_bank(rec)
    new = HM.build(rig, stock)
    assert len(stock) == len(MO.CLIPS)
    assert [(c.kind, c.frames, c.joints) for c in new] == [(c.kind, c.frames, c.joints) for c in stock]
    MO.decode_bank(MO.encode_bank(new))
    soles = HM._soles(rig)
    up = np.array([0.0, 1.0, 0.0])

    def lean(clip, f):
        w = MO.pose(rig, clip, f)
        spine = w[HM.HEAD][:3, 3] - w[HM.PELVIS][:3, 3]
        return np.degrees(np.arccos(spine @ up / np.linalg.norm(spine)))

    def knee(clip, f, leg):
        w = MO.pose(rig, clip, f)
        a, b, c = (w[j][:3, 3] for j in leg[:3])
        return np.degrees(np.arccos((a - b) @ (c - b) / np.linalg.norm(a - b) / np.linalg.norm(c - b)))

    for k, (old, clip) in enumerate(zip(stock, new)):
        # every clip starts in the upright stance: straight spine, nearly straight legs
        assert lean(clip, 0) < 12 < lean(old, 0), k
        assert knee(clip, 0, HM.LEGS[0]) > 150 > knee(old, 0, HM.LEGS[0]), k
        # the lowest sole stays where the donor's was, so the feet keep the floor
        for f in range(0, clip.frames, 5):
            low = HM._lowest(MO.pose(rig, clip, f), soles)
            assert abs(low - HM._lowest(MO.pose(rig, old, f), soles)) <= 2, (k, f)
        # the hips keep the donor's travel across the floor (hits and effects are placed by it)
        i = rig.index(HM.PELVIS)
        assert np.array_equal(clip.trans[:, i, (0, 2)], old.trans[:, i, (0, 2)])
    # the idle stays upright all the way round and joins up as a loop
    idle = new[0]
    assert max(lean(idle, f) for f in range(idle.frames)) < 25
    # the fall ends where the donor's does: lying down
    assert lean(new[5], new[5].frames - 1) > 60


@needs_rom
def test_human_slots_get_the_bank(tmp_path):
    import json
    from chars import paint as P
    from chars.tests.test_face import made_up_portrait
    po = made_up_portrait()
    shape = P.head_shape(po)
    H.save_skin(str(tmp_path / "skin"), {"shape": shape, "skin": [220, 170, 140], "hair": [60, 40, 30]},
                P.head_textures(po, shape, (220, 170, 140), (60, 40, 30)))
    human = json.dumps({"skin": "skin", "build": {}, "outfit": {"kind": "casual", "top": [90, 90, 100]}})
    roster = tmp_path / "c.yaml"
    roster.write_text("characters:\n"
                      f'  - {{name: ONE, slot: 6, donor: Charizard, base: Machoke, human: {human}}}\n'
                      f'  - {{name: TWO, slot: 82, donor: Magneton, base: Machoke, human: {human}}}\n'
                      f'  - {{name: SIX, slot: 9, donor: Blastoise, base: Machoke, human: {human}}}\n')
    src = base()
    rom = bytearray(src)
    AP.apply_characters(rom, str(roster))
    poses = A.Archive.parse(rom, A.res_addr(rom, AP.RES_POSES))
    old = A.Archive.parse(src, A.res_addr(src, AP.RES_POSES))
    assert poses.entries[6] == poses.entries[9]                         # one record, shared
    assert poses.record(rom, H.DONOR) == old.record(src, H.DONOR)       # the donor keeps its own
    rig, rec = donor(src)
    clips = HM.build(rig, MO.decode_bank(rec))
    assert poses.record(rom, 6) == MO.encode_bank(clips)
    assert poses.entries[82] == poses.entries[6]                        # a hovering species' slot too
    # the size row is the donor's for both
    meta0, meta1 = A.res_addr(src, AP.RES_META), A.res_addr(rom, AP.RES_META)
    want = src[meta0 + 16 * (H.DONOR - 1):meta0 + 16 * H.DONOR]
    for slot in (6, 82):
        assert rom[meta1 + 16 * (slot - 1):meta1 + 16 * slot] == want
    # and so are the battle scene's rows (size, height above the ground, camera)
    sizes = {slot: AP.human_size({}) for slot in (6, 82)}
    for off, size in AP.BATTLE_ROWS:
        at = AP.BATTLE_TABLES + off
        want = src[at + size * (H.DONOR - 1):at + size * H.DONOR]
        assert want != src[at + size * 81:at + size * 82]
        for slot in (6, 82):
            got = bytearray(rom[at + size * (slot - 1):at + size * slot])
            if (off, size) == AP.BATTLE_ROWS[1]:  # camera floats are rescaled for the person's height
                for f, _ in AP.CAMERA:
                    got[f:f + 4] = want[f:f + 4]
            if (off, size) == AP.BATTLE_ROWS[0]:  # so is the winner-shot aim
                for f, _ in AP.WINNER:
                    got[f:f + 4] = want[f:f + 4]
            if (off, size) == AP.BATTLE_ROWS[2]:  # the HUD portrait aims at the person's face
                for f, v in AP.PORTRAIT:
                    assert abs(struct.unpack_from(">f", got, f)[0] - v * sizes[slot]) < 1e-3
                    got[f:f + 4] = want[f:f + 4]
            assert got == want
