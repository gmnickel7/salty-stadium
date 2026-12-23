"""The head painter: the scalp gets a real texture, the portrait lands where it should, every
head texture comes from the same picture, joints fold."""
import os

import numpy as np
import pytest

from chars import apply as AP
from chars import face as F
from chars import mesh as ME
from chars import portrait as PT

ROM = os.environ.get("BASEROM", "baserom.us.z64")
needs_rom = pytest.mark.skipif(not os.path.exists(ROM), reason="needs the base ROM")

SKIN, HAIR, EYE = (220, 170, 140), (60, 40, 30), (20, 60, 200)
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
        176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def made_up_portrait():
    """A plain made-up head: skin oval, hair above the forehead, a blue dot for each eye."""
    q = np.zeros((478, 2))
    for i, k in enumerate(OVAL):   # face outline, from the top of the forehead round by the image right
        a = np.radians(90 - 10 * i)
        q[k] = (1.1 * np.cos(a), -0.4 + 1.4 * np.sin(a))
    for upper, lower, cx in ((PT.EYE_UPPER_L, PT.EYE_LOWER_L, -0.5), (PT.EYE_UPPER_R, PT.EYE_LOWER_R, 0.5)):
        for j, (u, lo) in enumerate(zip(upper, lower)):
            x = cx + (j / 8 - 0.5) * 0.44 * (1 if cx < 0 else -1)
            h = 0.07 * np.sin(np.pi * j / 8)
            q[u], q[lo] = (x, h), (x, -h)
    yy, xx = np.mgrid[0:PT.H, 0:PT.W]
    x, y = PT.X0 + (xx + 0.5) / PT.PX, PT.Y1 - (yy + 0.5) / PT.PX
    face = (x / 1.1) ** 2 + ((y + 0.4) / 1.4) ** 2 < 1
    hair = ((x / 1.3) ** 2 + ((y - 0.3) / 1.6) ** 2 < 1) & (y > 1.3) | ((np.abs(x) > 0.98) & (np.abs(x) < 1.3) & (y > 0) & (y < 1.2))
    rgb = np.zeros((PT.H, PT.W, 3), np.float32) + (0, 255, 0)      # background: must never show
    rgb[face] = SKIN
    rgb[hair] = HAIR
    rgb[(np.hypot(np.abs(x) - 0.5, y) < 0.1)] = EYE
    head = (face | hair).astype(np.float32)
    return PT.Portrait(rgb, head, hair.astype(np.float32), q, ["made-up"])


def model():
    from chars.likeness import load_model
    return load_model(ROM, 122)


def near(px, colour, tol=40):
    return np.abs(px.astype(int) - np.array(colour)).max(-1) <= tol


def test_fill_keeps_the_background_out():
    po = made_up_portrait()
    green = (po.filled[..., 1] > po.filled[..., 0] + 40) & (po.filled[..., 1] > po.filled[..., 2] + 40)
    assert not green.any()
    # above the head it is hair, beside the jaw the shaded neck
    top = po.sample(np.array([0.0]), np.array([2.6]))[0]
    side = po.sample(np.array([2.0]), np.array([-1.5]))[0]
    assert near(top, HAIR)[()] and not near(side, HAIR)[()]
    assert side.sum() < np.array(SKIN).sum()
    # shut eyes: the blue is gone
    shut = po.look("closed")
    assert (near(po.look("open"), EYE, 30)).sum() > 50 and near(shut, EYE, 30).sum() == 0


@needs_rom
def test_prepare_head_gives_the_scalp_a_texture_in_place():
    m = model()
    cfg = F.FACE_BASES[122]
    n = len(m.raw)
    before = ME.extract(m, local=True)
    F.prepare_head(m, 122)
    assert len(m.raw) == n and not m.unresolved
    w, h = cfg["scalp_size"]
    t = m.tex_table[cfg["scalp"][0]]
    assert (t.w, t.h) == (w, h) and t.index == cfg["scalp"][0]
    assert m.tex_table[cfg["spare"]].off == m.tex_table[cfg["mouth"][0]].off
    offs = [x.off for i, x in enumerate(m.tex_table) if x is not None and i != cfg["spare"]]
    assert len(set(offs)) == len(offs)            # no two textures share texels otherwise
    assert cfg["scalp"][0] in F.tile_clamp(m)
    after = ME.extract(m, local=True)
    assert np.array_equal(np.array(before.pos), np.array(after.pos))       # geometry untouched
    J, TX0, TX1 = np.array(before.joint), np.array(before.tex), np.array(after.tex)
    hf = F.HeadFrame(m, cfg)
    head = hf.keep
    assert (TX0[~head] == TX1[~head]).all() and (np.array(before.uv)[~head] == np.array(after.uv)[~head]).all()
    assert not np.isin(TX1[head], cfg["scalp_extra"]).any()
    # the eye panel lies inside its texture now; scalp points that face the front lie inside theirs
    te = m.tex_table[cfg["eyes"][0]]
    uv = np.array(after.uv)[head & np.isin(TX1, cfg["eyes"])].reshape(-1, 2)
    assert uv.min() >= -0.01 and uv[:, 0].max() <= te.w + 0.01 and uv[:, 1].max() <= te.h + 0.01
    sc = head & (TX1 == cfg["scalp"][0])
    pts, uv = np.array(after.pos)[sc].reshape(-1, 3), np.array(after.uv)[sc].reshape(-1, 2)
    front = hf.facing(pts) > 0.15
    assert uv[front, 0].min() >= -0.01 and uv[front, 0].max() <= w + 0.01
    assert uv[front, 1].min() >= -0.6 and uv[front, 1].max() <= h + 0.01
    assert uv[hf.facing(pts) < -0.5, 1].max() < 0      # the back repeats the top row
    raw = bytes(m.raw)
    F.prepare_head(m, 122)                          # a second time changes nothing
    assert bytes(m.raw) == raw


@needs_rom
def test_layers_cover_the_head_and_put_the_face_in_place():
    m = model()
    cfg = F.FACE_BASES[122]
    F.prepare_head(m, 122)
    layers = F.paint_layers(m, 122, made_up_portrait())
    want = set(cfg["eyes"] + cfg["mouth"] + cfg["scalp"]) - {cfg["spare"]}
    assert set(layers) == want
    for i, lay in layers.items():
        t = m.tex_table[i]
        assert lay.shape == (t.h, t.w, 4) and (lay[..., 3] == 255).all()
        px = lay[..., :3].astype(int)
        assert not ((px[..., 1] > px[..., 0] + 40) & (px[..., 1] > px[..., 2] + 40)).any()   # no background
    colours = np.unique(np.concatenate([lay[..., :3].reshape(-1, 3) for lay in layers.values()]), axis=0)
    assert len(colours) <= 48
    eye = layers[cfg["eyes"][0]]
    blue = near(eye[..., :3], EYE, 60)
    ys, xs = np.nonzero(blue)
    assert len(xs) >= 8 and (xs < eye.shape[1] / 2).any() and (xs >= eye.shape[1] / 2).any()
    left, right = xs[xs < eye.shape[1] / 2].mean(), xs[xs >= eye.shape[1] / 2].mean()
    assert abs((left + right) / 2 - eye.shape[1] / 2) < 1.5          # centred
    assert abs((right - left) - cfg["k"] * eye.shape[1] / 2) < 3       # one human eye distance apart
    # blink frame: no eye colour; the mouth frames are one picture
    shut = layers[[f for f, e in cfg["eye_frames"].items() if e == "closed"][0]]
    assert near(shut[..., :3], EYE, 60).sum() == 0
    assert all((layers[f] == layers[cfg["mouth"][0]]).all() for f in cfg["mouth"] if f != cfg["spare"])
    # scalp: the crown (top row, repeated down the back) is hair, the forehead under it skin
    scalp = layers[cfg["scalp"][0]]
    assert near(scalp[0, :, :3], HAIR, 60).all()
    assert near(scalp[8:, 20:44, :3], SKIN, 60).any()


@needs_rom
def test_layers_apply_to_a_fresh_model():
    m = model()
    cfg = F.FACE_BASES[122]
    F.prepare_head(m, 122)
    layers = F.paint_layers(m, 122, made_up_portrait())
    fresh = model()
    n = len(fresh.raw)
    F.apply_layers(fresh, layers, 122)           # prepares the head itself
    assert len(fresh.raw) == n
    for i, lay in layers.items():
        got = fresh.get_tex(fresh.tex_table[i])[..., :3].astype(int)
        assert np.abs(got - lay[..., :3]).max() <= 8          # 5 bits a channel
    assert (fresh.get_tex(fresh.tex_table[cfg["spare"]]) == fresh.get_tex(fresh.tex_table[cfg["mouth"][0]])).all()
    with pytest.raises(ValueError):
        F.apply_layers(model(), {cfg["eyes"][0]: np.zeros((8, 8, 4), np.uint8)})


@needs_rom
def test_fold_joint_keeps_size_and_moves_only_that_joint():
    m = model()
    before = ME.extract(m, local=True)
    n = len(m.raw)
    AP.set_joint_scale(m, 45, 0.0)
    after = ME.extract(m, local=True)
    assert len(m.raw) == n
    P0, P1 = np.array(before.pos), np.array(after.pos)
    J = np.array(before.joint)
    assert np.abs(P1[J == 45]).sum() < np.abs(P0[J == 45]).sum()
    assert (P0[J == 9] == P1[J == 9]).all()
    with pytest.raises(Exception):
        AP.set_joint_scale(m, 41, 0.0)   # draws nothing
