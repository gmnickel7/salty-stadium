"""The human body builder: the rebuilt module is a valid model on the donor's skeleton, the
display lists respect the vertex buffer and texture memory, body types change the figure."""
import os
import struct

import numpy as np
import pytest

from chars import apply as AP
from chars import body as B
from chars import human as H
from chars import model as M
from chars import paint as P
from chars import yay0
from chars.tests.test_face import made_up_portrait

ROM = os.environ.get("BASEROM", "baserom.us.z64")
needs_rom = pytest.mark.skipif(not os.path.exists(ROM), reason="needs the base ROM")
OUTFIT = {"kind": "basketball", "top": [240, 240, 240], "bottom": [240, 240, 240], "trim": [120, 20, 40], "number": "23"}


def donor():
    from rombuild import load_base
    from chars import archive as A
    rom = load_base(ROM)
    arc = A.Archive.parse(rom, A.res_addr(rom, AP.RES_MODELS))
    return M.Model(yay0.unpack(arc.record(rom, H.DONOR)), species=H.DONOR), rom


def person(build=None):
    po = made_up_portrait()
    shape = P.head_shape(po)
    head = P.head_textures(po, shape, (220, 170, 140), (60, 40, 30))
    return shape, H.model_textures(head, P.body_textures(OUTFIT, (220, 170, 140))), head


def lists(m):
    """(vertex source offset, count, first slot) of every G_VTX, and the largest slot a triangle uses."""
    loads, top = [], 0
    for o in m.dls:
        for _ in range(4000):
            w0, w1 = struct.unpack_from(">II", m.raw, o)
            op = w0 >> 24
            if op == B.G_VTX:
                n, end = (w0 >> 12) & 0xFF, (w0 >> 1) & 0x7F
                loads.append((m.ptr(o + 4), n, end - n))
                top = max(top, end)
            elif op in (B.G_TRI1, B.G_TRI2):
                top = max(top, max(w0 >> 16 & 0xFF, w0 >> 8 & 0xFF, w0 & 0xFF) // 2 + 1)
            elif op == B.G_ENDDL:
                break
            o += 8
    return loads, top


def test_outfit_textures_fit_one_load():
    for kind in ("basketball", "soccer", "football", "baseball", "military", "suit", "hoodie", "casual"):
        tex = P.body_textures({"kind": kind, "number": "7", "tie": [200, 0, 0]}, (200, 150, 120))
        for name, a in tex.items():
            assert a.shape[:2] == H.SIZES[name][::-1], (kind, name)
            assert a.shape[0] * a.shape[1] * 2 <= B.TMEM and (a[..., 3] == 255).all()


def test_head_from_portrait():
    po = made_up_portrait()
    shape = P.head_shape(po)
    assert len(shape["levels"]) == len(shape["widths"]) == 6
    assert shape["levels"] == sorted(shape["levels"]) and shape["span"] >= max(shape["widths"])
    tex = P.head_textures(po, shape, (220, 170, 140), (60, 40, 30))
    assert set(tex) == set(H.HEAD_TEXTURES)
    green = [(a[..., 1].astype(int) - a[..., 0] > 60).mean() for a in tex.values()]
    assert max(green) < 0.02                       # the photo background never shows
    eyes = tex["eyes_open"].astype(int)
    blue = (eyes[..., 2] - eyes[..., 0] > 60)
    assert blue[:, :32].any() and blue[:, 32:].any()            # an eye on each side of the band
    closed = tex["eyes_closed"].astype(int)
    assert (closed[..., 2] - closed[..., 0] > 60).sum() < blue.sum() / 3
    assert H.icon(tex).shape == (40, 40, 4)


@needs_rom
def test_rebuilt_module_is_a_valid_model():
    m, _ = donor()
    shape, tex, _ = person()
    groups, scale = H.build_figure(B.skeleton(m), {"height": 1.1, "belly": 0.3}, shape)
    raw = B.rebuild(m, tex, groups, scale)
    assert len(raw) <= len(m.raw) + 64 and raw[8:16] == b"FRAGMENT"
    new = M.Model(raw, species=H.DONOR)
    assert not new.unresolved and not new.runtime_textures
    # the skeleton, attach points and shadow are the donor's, in the same order
    def joints(mm):
        return [bytes(mm.raw[n["off"]:n["off"] + M.GEO_SIZE[n["op"]]]) for n in B.geo_nodes(mm)
                if n["op"] in (0x1D, 0x24, 0x18)]
    assert joints(new) == joints(m)
    assert set(B.skeleton(new)) == set(B.skeleton(m))
    # texture clips and the selector still read the same, and their frames are the eye band
    assert [c["values"] for c in new.clips] == [c["values"] for c in m.clips]
    assert new.selector == m.selector
    for state, slots in H.EYE_FRAMES.items():
        for slot in slots:
            t = new.tex_table[slot]
            assert (t.w, t.h) == H.SIZES["eyes_open"]
            diff = new.get_tex(t)[..., :3].astype(int) - tex[f"eyes_{state}"].rgba[..., :3]
            assert np.abs(diff).max() <= 8          # the same picture, at five bits a channel
    assert all(t is not None and t.nbytes <= B.TMEM for t in new.tex_table)
    # vertex pool: one block, counted in the table node; every load inside it and inside the buffer
    root = new.ptr(new.ptr(new.desc + 8))
    assert new.raw[root] == 0x17
    count, pool = new.u16(root + 6), new.ptr(root + 0x10)
    loads, top = lists(new)
    assert top <= B.VBUF and loads
    assert all(pool <= src and src + 16 * n <= pool + 16 * count and at >= 0 for src, n, at in loads)
    assert count >= sum(len(g.verts) for g in groups)      # a vertex used by two runs is stored twice
    # every pointer word has a relocation and points inside the module
    for o in new.ptr_words:
        assert 0 <= new.u32(o) - M.BASE < len(new.raw)
    assert new.raw[root + 0x18] == 0x1C
    sx, sy, sz = struct.unpack_from(">iii", new.raw, root + 0x18 + 4)
    assert sy > sx and sy > sz and abs(sy / 65536 - 0.1 * H.BASE_SIZE * 1.1) < 1e-3


@needs_rom
def test_figure_faces_outwards_and_follows_the_body_type():
    m, _ = donor()
    skel = B.skeleton(m)
    shape, _, _ = person()

    def torso_depth(build):
        fig, _ = H.build_figure(skel, build, shape)
        g = next(g for g in fig if g.tex == "torso_front")
        return max(v[0][2] for v in g.verts) * H.DEFAULTS["depth"]

    assert torso_depth({"belly": 0.6}) > torso_depth({}) + 15
    groups, _ = H.build_figure(skel, {}, shape)
    k = np.array([H.DEFAULTS["shoulders"], 1, H.DEFAULTS["depth"]])
    wrong = total = 0
    for g in groups:
        for a, b, c in g.tris:
            pa, pb, pc = (g.verts[i][0] * k for i in (a, b, c))
            n = sum(g.verts[i][1] / k for i in (a, b, c))
            total += 1
            wrong += np.dot(np.cross(pb - pa, pc - pa), n) < 0
    assert total > 400 and wrong <= total * 0.02
    for g in groups:      # shared vertices belong to the drawing joint's parent
        for v in g.verts:
            assert v[3] == g.joint or v[3] == skel[g.joint][1]
    wide, _ = H.build_figure(skel, {"shoulders": 0.8}, shape)
    assert len(wide) == len(groups)


@needs_rom
def test_character_with_a_human_body(tmp_path):
    m, rom = donor()
    shape, _, head = person()
    H.save_skin(str(tmp_path / "skins" / "X"), {"shape": shape, "skin": [220, 170, 140], "hair": [60, 40, 30]}, head)
    from chars import archive as A
    models = A.Archive.parse(rom, A.res_addr(rom, AP.RES_MODELS))
    icons = A.Archive.parse(rom, A.res_addr(rom, AP.RES_ICONS))
    c = {"name": "X", "slot": 6, "donor": "Charizard", "_dir": str(tmp_path),
         "human": {"skin": "skins/X", "build": {"height": 0.9}, "outfit": OUTFIT}}
    rec, icon, _summ, _before, after, _ = AP.build_character(rom, c, models.record(rom, H.DONOR),
                                                           icons.record(rom, H.DONOR - 1), base=H.DONOR)
    assert M.Model(yay0.unpack(rec), species=6).selector is not None
    assert struct.unpack_from(">H", after.raw, after.desc)[0] == 6
    assert len(icon) == 40 * 40 * 2
    with pytest.raises(ValueError):
        AP.build_character(rom, c, models.record(rom, 122), icons.record(rom, 121), base=122)
