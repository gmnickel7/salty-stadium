import json

import numpy as np

from chars import facemarks as FM
from chars import human as H

SHAPE = {"chin": -1.9, "top": 1.7, "levels": [-1.9, -1.4, -0.45, 0.75, 1.3, 1.6], "span": 1.94}


def blank():
    return {n: np.full((32, 64, 4), 200, np.uint8) for n in ("eyes_open", "eyes_half", "eyes_closed",
                                                             "face_low", "face_top")}


def test_glasses_go_round_both_eyes_and_leave_the_mouth():
    tex = FM.apply(blank(), SHAPE, (90, 60, 40), ["glasses"])
    eyes = (tex["eyes_open"][..., 0] != 200)
    assert eyes[:, :32].any() and eyes[:, 32:].any()
    assert (tex["face_low"] == 200).all()


def test_moustache_and_colour():
    tex = FM.apply(blank(), SHAPE, (90, 60, 40), ["moustache:10,20,30"])
    hit = (tex["face_low"][..., :3] == (10, 20, 30)).all(-1)
    assert hit.sum() > 20 and not hit[-6:].any()   # above the chin


def test_unknown_mark_is_refused():
    try:
        FM.apply(blank(), SHAPE, (0, 0, 0), ["monocle"])
    except ValueError:
        return
    raise AssertionError


def test_paint_skin_never_paints_twice(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.setattr(H, "load_skin", lambda f: ({"shape": SHAPE, "hair": [0, 0, 0]}, blank()))
    monkeypatch.setattr(H, "save_skin", lambda f, info, tex: saved.update(tex=tex))
    (tmp_path / "colours.json").write_text("{}")
    assert FM.paint_skin(str(tmp_path), ["tattoo"]) == ["tattoo"]
    assert FM.paint_skin(str(tmp_path), ["tattoo"]) == []
    assert json.loads((tmp_path / "colours.json").read_text())["style"]["marks"] == ["tattoo"]


def test_hairline_is_even_and_spares_the_face():
    tex = FM.apply(blank(), SHAPE, (90, 60, 40), ["hairline:210,208,204"])
    top = (tex["face_top"][..., :3] != 200).any(-1)
    assert top[0].all() and not top[-1, 28:36].any()           # hair above, forehead below
    assert (top == top[:, ::-1]).all()                          # symmetric
    eyes = (tex["eyes_open"][..., :3] != 200).any(-1)
    assert eyes[:, :4].any() and not eyes[:, 16:48].any()       # temples only, the eyes are untouched


def test_wig_covers_the_temples_but_not_the_eyes():
    tex = FM.apply(blank(), SHAPE, (90, 60, 40), ["wig:220,220,224"])
    eyes = (tex["eyes_open"][..., :3] != 200).any(-1)
    assert eyes[:, :8].any() and eyes[:, -8:].any() and not eyes[:, 20:44].any()
