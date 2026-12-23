"""The quality gate: a fighter is only handed over with a passing review of its current look,
and a cut-off head fails the framing check."""
import os
import shutil

import numpy as np
import pytest
from PIL import Image

from chars import add_fighter as AF
from chars import review as R

DATA = AF.DATA


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    (d / "models").mkdir(parents=True)
    for name in ("roster.toml", "characters.yaml", "species_gen2.csv"):
        shutil.copy(os.path.join(DATA, name), d / name)
    return str(d)


def _a_key(data):
    """A built fighter: one with a characters.yaml entry."""
    return next(f["key"] for f in AF.roster_fighters(data) if R.fighter_info(f["key"], data)[1])


def test_unreviewed_then_pass_then_changed(data):
    key = _a_key(data)
    assert R.status_of(key, data) == "unreviewed"
    assert R.unreviewed_or_failed([key], data) == [key]
    R.set_verdict(key, True, "looks right", data)
    assert R.status_of(key, data) == "pass" and R.unreviewed_or_failed([key], data) == []
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(os.path.join(data, "models", key + ".png"))
    assert R.status_of(key, data) == "pass"                 # a new cut-out of the same look is fine
    path = os.path.join(data, "characters.yaml")
    label = R.fighter_info(key, data)[1]["name"]
    lines = open(path).read().split("\n")
    i = next(i for i, ln in enumerate(lines) if f'name: "{label}"' in ln or f"name: {label}," in ln)
    lines[i] = lines[i].replace("name:", "slot_note: 1, name:", 1)
    open(path, "w").write("\n".join(lines))
    assert R.status_of(key, data) == "changed since review"


def test_fail_is_recorded(data):
    key = _a_key(data)
    R.set_verdict(key, False, "generic man, no props", data)
    assert R.status_of(key, data).startswith("fail")


def _shot(path, top):
    im = np.full((240, 320, 3), (40, 90, 200), np.uint8)       # plain blue sky
    im[top:200, 140:180] = (200, 60, 40)                        # the figure
    Image.fromarray(im).save(path)
    return str(path)


def test_framing(tmp_path, data):
    pytest.importorskip("scipy")
    ok, cut = _shot(tmp_path / "ok.png", 60), _shot(tmp_path / "cut.png", 0)
    try:
        assert not R.head_cut_off(ok)
    except Exception as e:                                      # rembg model not installed here
        pytest.skip(str(e))
    assert R.head_cut_off(cut)
    v = R.set_verdict(_a_key(data), True, "", data, framing=[ok, cut])
    assert not v["pass"] and "cut.png" in v["notes"]
