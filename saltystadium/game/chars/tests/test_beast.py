"""The animal body builder: a real dog on the Growlithe skeleton is a valid model that keeps the
donor's joints and eye clips, every group only uses its own joint and its parent's, the roster
entry builds through apply.build_character, and no Growlithe texture is left."""
import os

import numpy as np
import pytest

from chars import apply as AP
from chars import beast as BE
from chars import body as B
from chars import model as M
from chars import yay0

ROM = os.environ.get("BASEROM", "baserom.us.z64")
needs_rom = pytest.mark.skipif(not os.path.exists(ROM), reason="needs the base ROM")
DOG = {"rig": "dog", "coat": [214, 162, 86], "light": [238, 208, 150]}


def records():
    from rombuild import load_base
    from chars import archive as A
    rom = load_base(ROM)
    models = A.Archive.parse(rom, A.res_addr(rom, AP.RES_MODELS))
    icons = A.Archive.parse(rom, A.res_addr(rom, AP.RES_ICONS))
    d = BE.RIGS["dog"]["donor"]
    return rom, models.record(rom, d), icons.record(rom, d - 1)


@needs_rom
def test_dog_groups_use_own_or_parent_joint():
    _, rec, _ = records()
    m = M.Model(yay0.unpack(rec), species=58)
    skel = B.skeleton(m)
    groups = BE.build_figure(skel, dict(BE.DEFAULTS, **DOG))
    assert sum(len(g.tris) for g in groups) > 600
    for g in groups:
        allowed = {g.joint, skel[g.joint][1]}
        assert {v[3] for v in g.verts} <= allowed, (g.tex, g.joint)


@needs_rom
def test_dog_model_is_valid_and_keeps_skeleton_and_eye_clips():
    _, rec, _ = records()
    raw = yay0.unpack(rec)
    before = M.Model(raw, species=58)
    after = M.Model(BE.build_model(raw, DOG), species=58)
    assert not after.unresolved
    assert set(B.skeleton(after)) == set(B.skeleton(before))
    assert [c["values"] for c in after.clips] == [c["values"] for c in before.clips]
    eyes = BE.RIGS["dog"]["eyes"]
    assert len(after.tex_table) > max(eyes.values())


@needs_rom
def test_roster_entry_builds_with_a_dog_icon():
    rom, rec, icon = records()
    c = {"name": "RETRIEVER", "slot": 58, "donor": "Growlithe", "beast": DOG}
    new_rec, new_icon, summ, _, after, _ = AP.build_character(rom, c, rec, icon)
    assert summ == {"beast": "dog"} and len(new_icon) == len(icon) and new_icon != icon
    assert yay0.unpack(new_rec) == bytes(after.raw)


def test_textures_fit_one_load_and_eyes_blink():
    t = BE.textures(dict(BE.DEFAULTS, **DOG))
    for name, a in t.items():
        h, w = a.shape[:2]
        assert w * h * 2 <= B.TMEM and not w & (w - 1) and not h & (h - 1), name
    assert not np.array_equal(t["eyes_open"], t["eyes_closed"])
