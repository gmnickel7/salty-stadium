"""Painted face marks for a person's head textures: glasses, moustaches, a face tattoo.

Small features like these read better painted on the low-res face than as 3D props (a thin ring or a
disc seen edge-on vanishes in game). Marks are drawn in the head textures' own coordinates (eye
distances from the eye line, x towards the figure's left), so they line up with any face.

In the pipeline: add_fighter --style '{"marks": ["glasses", "moustache"]}', or on a finished head
  python -m chars.facemarks KEY glasses moustache [--data DIR]
which paints data/skins/KEY/human_*.png and records the marks in colours.json (a head is never
painted twice with the same mark).

Marks: glasses, shades, moustache, handlebar, tattoo (around the left eye), dagger (forehead),
even (skin tone cast fix), hair (recolour the photo's hair), goatee, beard, stubble
(default: a darker hair colour), eyepatch, hairline (clean even hairline), wig (powdered wig: hairline plus hair over the temples), eyes (clear
eyes with whites, iris and lids over blank or dark-socket statue eyes; colour = iris), matte (takes flash shine off a forehead or cheek), feather (blends hard photo-face sides into the skin), match (body and neck take the photo face's skin tone), lift (brightens an under-exposed photo face to the skin), frame (long hair or wig around the face, covering painted background at the sides), unshade (removes a painting's broad face shadow). A mark may carry a colour: "glasses:40,40,40".
"""
import argparse
import json
import os

import numpy as np

from . import human as H

EYES = ("eyes_open", "eyes_half", "eyes_closed")
DEFAULT = {"glasses": (52, 44, 38), "shades": (20, 20, 24), "moustache": None, "handlebar": None,
           "tattoo": (40, 44, 52), "dagger": (36, 36, 44), "even": None, "hair": None,
           "goatee": None, "beard": None, "stubble": None, "eyepatch": (18, 18, 20), "hairline": None, "wig": None,
           "eyes": (96, 70, 46), "matte": None, "feather": None, "match": None, "lift": None, "frame": None, "unshade": None}
FACE = EYES + ("face_low",)
HAIRY = ("face_top", "head_back") + EYES


def _mapper(shape, name, size):
    """(u, v) in eye distances -> fractional pixel (x, y) in texture `name`."""
    w, h = size
    span = shape["span"]
    if name in EYES:
        lo, hi = H.BAND_LOW, H.BAND_HIGH
    elif name == "face_low":
        lo, hi = shape["levels"][0] - 0.12, H.BAND_LOW
    else:
        return None

    def f(u, v):
        return (np.asarray(u) + span) / (2 * span) * w, (hi - np.asarray(v)) / (hi - lo) * h
    return f


def _plot(img, f, us, vs, rgb, width=1.0):
    """Paint a polyline given in eye distances, about `width` pixels thick."""
    xs, ys = f(np.asarray(us, float), np.asarray(vs, float))
    h, w = img.shape[:2]
    for i in range(len(xs) - 1):
        n = int(max(abs(xs[i + 1] - xs[i]), abs(ys[i + 1] - ys[i])) * 3) + 2
        for t in np.linspace(0, 1, n):
            x, y = xs[i] + t * (xs[i + 1] - xs[i]), ys[i] + t * (ys[i + 1] - ys[i])
            r = width / 2
            for yy in range(int(np.floor(y - r + .5)), int(np.floor(y + r + .5)) + (width <= 1)):
                for xx in range(int(np.floor(x - r + .5)), int(np.floor(x + r + .5)) + (width <= 1)):
                    if 0 <= xx < w and 0 <= yy < h:
                        img[yy, xx, :3] = rgb


def _fill(img, f, us, vs, rgb, alpha=1.0):
    """Fill a closed polygon given in eye distances (even-odd rule, pixel centres)."""
    from matplotlib.path import Path
    xs, ys = f(np.asarray(us, float), np.asarray(vs, float))
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    inside = Path(np.c_[xs, ys]).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(h, w)
    a = img[..., :3].astype(np.float64)
    a[inside] = a[inside] * (1 - alpha) + np.asarray(rgb, float) * alpha
    img[..., :3] = np.rint(a).astype(np.uint8)


def _ring(cx, cy, rx, ry, n=24):
    t = np.linspace(0, 2 * np.pi, n + 1)
    return cx + rx * np.cos(t), cy + ry * np.sin(t)


def glasses(tex, shape, rgb, dark=False):
    for name in EYES:
        f = _mapper(shape, name, tex[name].shape[1::-1])
        for side in (-1, 1):
            us, vs = _ring(0.5 * side, -0.02, 0.31, 0.24)
            if dark:
                _fill(tex[name], f, us, vs, rgb, 0.92)
            _plot(tex[name], f, us, vs, rgb)
            _plot(tex[name], f, [0.81 * side, 1.25 * side], [0.02, 0.06], rgb)   # temple arm
        _plot(tex[name], f, [-0.19, -0.1, 0.1, 0.19], [0.03, 0.08, 0.08, 0.03], rgb)  # bridge


def moustache(tex, shape, rgb, handlebar=False):
    t = tex["face_low"]
    f = _mapper(shape, "face_low", t.shape[1::-1])
    if handlebar:   # thin, waxed, ends turned up high
        us = [-0.95, -0.85, -0.6, -0.3, 0, 0.3, 0.6, 0.85, 0.95, 0.8, 0.55, 0.25, 0, -0.25, -0.55, -0.8]
        vs = [-0.47, -0.6, -0.86, -0.88, -0.8, -0.88, -0.86, -0.6, -0.47, -0.66, -0.98, -1.0, -0.92,
              -1.0, -0.98, -0.66]
    else:           # full, over the upper lip
        us = [-0.62, -0.45, -0.15, 0, 0.15, 0.45, 0.62, 0.55, 0.3, 0, -0.3, -0.55]
        vs = [-1.12, -0.86, -0.76, -0.8, -0.76, -0.86, -1.12, -1.15, -1.0, -0.98, -1.0, -1.15]
    _fill(t, f, us, vs, rgb)
    if handlebar:   # the waxed tips carry on up past the nose into the eye band
        for name in EYES:
            g = _mapper(shape, name, tex[name].shape[1::-1])
            for side in (-1, 1):
                _plot(tex[name], g, [0.92 * side, 0.97 * side, 0.93 * side], [-0.45, -0.3, -0.15], rgb)


def tattoo(tex, shape, rgb):
    """Tribal marks around the person's left eye and temple."""
    for name in EYES:
        f = _mapper(shape, name, tex[name].shape[1::-1])
        for k in range(2):
            d = 0.11 * k
            _plot(tex[name], f, [0.3, 0.55, 0.85 + d, 1.0 + d], [0.3 + d, 0.36 + d, 0.26 + d, 0.02], rgb)
        _plot(tex[name], f, [0.88, 0.98, 0.9], [-0.05, -0.22, -0.4], rgb)


def dagger(tex, shape, rgb):
    """A small dagger tattoo on the forehead between the brows, point down."""
    for name in EYES:
        f = _mapper(shape, name, tex[name].shape[1::-1])
        _plot(tex[name], f, [0, 0], [0.22, 0.74], rgb)
        _plot(tex[name], f, [-0.13, 0.13], [0.6, 0.6], rgb)


def _lum(a):
    return a[..., :3].astype(np.float64) @ [0.3, 0.59, 0.11]


def even(tex, skin, strength=0.8):
    """Pull the face's skin pixels to the skin colour's hue, keeping their light and shade: fixes
    green, purple or ashy casts from the photos' lighting. Dark features (eyes, brows, mouth) stay."""
    skin = np.asarray(skin, np.float64)
    ls = max(float(skin @ [0.3, 0.59, 0.11]), 1.0)
    for name in FACE + ("face_top",):          # the forehead too (it sits in face_top)
        if name not in tex:
            continue
        a = tex[name][..., :3].astype(np.float64)
        lum = _lum(tex[name])
        w = strength * np.clip((lum / ls - 0.45) / 0.2, 0, 1)[..., None]
        target = np.clip(skin * (lum / ls)[..., None], 0, 255)
        tex[name][..., :3] = np.rint(a * (1 - w) + target * w).astype(np.uint8)


def matte(tex, skin, cap=1.06, keep=0.3):
    """Take the shine off the skin (a bald forehead or cheek that caught the photo's flash): skin
    pixels brighter than `cap` x the face's median skin light are pulled down, keeping `keep` of
    the excess so the shading still reads."""
    skin = np.asarray(skin, np.float64)
    names = [n for n in ("face_top",) + FACE if n in tex]
    lums, masks = {}, {}
    for n in names:
        a = tex[n][..., :3].astype(np.float64)
        lums[n] = _lum(tex[n])
        masks[n] = np.linalg.norm(a - skin * (lums[n] / max(float(skin @ [0.3, 0.59, 0.11]), 1.0))[..., None], axis=-1) < 60
    pool = np.concatenate([lums[n][masks[n]] for n in names if n != "face_top"] or [np.array([1.0])])
    top = cap * float(np.median(pool))
    for n in names:
        lum = lums[n]
        new = np.where(lum > top, top + (lum - top) * keep, lum)
        f = np.where(masks[n], new / np.maximum(lum, 1.0), 1.0)[..., None]
        tex[n][..., :3] = np.clip(np.rint(tex[n][..., :3] * f), 0, 255).astype(np.uint8)


def feather(tex, skin, start=0.6, rows_from=0.0):
    """Blend the outer edge of the face bands into the face's own median skin, so a photo face
    doesn't read as a pasted rectangle with hard sides (and dark photo hair beside the eyes doesn't
    read as ear-muffs). Rows of the eye bands above `rows_from` keep their colour."""
    skin = np.asarray(skin, np.float64)
    ls = max(float(skin @ [0.3, 0.59, 0.11]), 1.0)
    pool = []
    for n in FACE:
        a = tex[n][..., :3].astype(np.float64)
        lum = _lum(tex[n])
        m = np.linalg.norm(a - skin * (lum / ls)[..., None], axis=-1) < 60
        h, w = m.shape
        x = np.abs(np.arange(w) - (w - 1) / 2) / (w / 2)
        pool.append(a[m & (x[None, :] < 0.4)])
    med = np.median(np.concatenate(pool), axis=0) if sum(len(p) for p in pool) else skin
    for n in FACE:
        t = tex[n]
        h, w = t.shape[:2]
        x = np.abs(np.arange(w) - (w - 1) / 2) / (w / 2)
        wgt = np.clip((x - start) / (1 - start), 0, 1)[None, :] ** 0.8 * np.ones((h, 1))
        if n in EYES:
            wgt[: int(h * rows_from)] = 0
        a = t[..., :3].astype(np.float64)
        t[..., :3] = np.rint(a * (1 - wgt[..., None]) + med * wgt[..., None]).astype(np.uint8)


def hair(tex, skin, rgb):
    """Recolour the photo's hair (pixels clearly unlike the skin, above the eyes and at the back of
    the head) to `rgb`, keeping its light and shade."""
    skin = np.asarray(skin, np.float64)
    rgb = np.asarray(rgb, np.float64)
    for name in HAIRY:
        t = tex[name]
        a = t[..., :3].astype(np.float64)
        rows = np.arange(a.shape[0])[:, None] < (a.shape[0] * 0.45 if name in EYES else a.shape[0])
        if name in EYES:            # only the temples: the brows above the eyes keep their colour
            x = np.abs(np.arange(a.shape[1]) - (a.shape[1] - 1) / 2) / (a.shape[1] / 2)
            # temples above the eye line, and the sideburns down the outer edge, so they match
            rows = (rows & (x[None, :] > 0.62)) | (x[None, :] > 0.74)
        sk = np.linalg.norm(a - skin, axis=-1)
        mask = (sk > 60) & rows
        if not mask.any():
            continue
        lum = _lum(t)
        ref = max(float(np.median(lum[mask])), 1.0)
        # keep the photo's shading but not its glare: pale hair (grey, white) otherwise turns into a
        # white rim where the photo catches the light
        new = np.clip(rgb * np.clip(lum / ref, 0.55, 1.15)[..., None], 0, 255)
        t[..., :3] = np.where(mask[..., None], np.rint(new), a).astype(np.uint8)


def hairline(tex, shape, rgb, top=0.42, temple=0.9, side_u=1.45, side_v=0.15, skin=None):
    """A clean, even hairline (wigs, swept-back hair): the forehead in face_top ends in a smooth arc
    (`top` of the texture height at the middle, `temple` at the sides), with the hair side of it
    and the temples in the eye bands painted `rgb`, keeping the photo's light and shade. Fixes
    tilted or half-covered hairlines from 3/4-view photos."""
    rgb = np.asarray(rgb, np.float64)
    for name in ("face_top",) + EYES:
        t = tex[name]
        h, w = t.shape[:2]
        x = (np.arange(w) - (w - 1) / 2) / (w / 2)                       # -1 .. 1 across the head
        if name == "face_top":
            line = (top + (temple - top) * np.clip(np.abs(x) / 0.7, 0, 1) ** 2) * h
            mask = np.arange(h)[:, None] < line[None, :]
            if skin is not None:      # stray photo hair on the forehead below the new line -> skin
                sk = np.asarray(skin, np.float64)
                lum = _lum(t)
                ls = max(float(sk @ [0.3, 0.59, 0.11]), 1.0)
                stray = ~mask & (lum < 0.8 * ls)
                t[..., :3] = np.where(stray[..., None], np.clip(sk * 0.92, 0, 255), t[..., :3]).astype(np.uint8)
        else:
            u = x * shape["span"]
            f = _mapper(shape, name, (w, h))
            _, y_side = f(0, side_v)                                       # temples down to the brows
            mask = (np.abs(u)[None, :] > side_u) & (np.arange(h)[:, None] < y_side)
        lum = _lum(t)
        shade = np.clip(lum / max(float(np.median(lum[mask])) if mask.any() else 1.0, 1.0), 0.85, 1.1)
        new = np.clip(rgb * shade[..., None], 0, 255)
        t[..., :3] = np.where(mask[..., None], np.rint(new), t[..., :3]).astype(np.uint8)


def _beard_area(shape, full):
    """Polygon (u, v) of a beard: chin only, or the whole lower face up the cheeks."""
    chin = shape["levels"][0]
    if not full:
        return [-0.42, -0.3, 0.3, 0.42, 0.3, 0, -0.3], [-1.32, -1.36, -1.36, -1.32, chin + 0.05, chin - 0.05, chin + 0.05]
    return ([-1.05, -0.9, -0.55, 0.55, 0.9, 1.05, 0.8, 0.3, 0, -0.3, -0.8],
            [-0.55, -1.0, -1.0, -1.0, -1.0, -0.55, chin + 0.25, chin, chin - 0.08, chin, chin + 0.25])


def beard(tex, shape, rgb, full=True, alpha=1.0):
    """Painted beard (full) or goatee, keeping the mouth line; alpha < 1 with dither = stubble."""
    t = tex["face_low"]
    f = _mapper(shape, "face_low", t.shape[1::-1])
    before = t.copy()
    us, vs = _beard_area(shape, full)
    layer = t.copy()
    _fill(layer, f, us, vs, (255, 0, 255))                       # mark the area
    area = (layer[..., :3] == (255, 0, 255)).all(-1)
    lum = _lum(before)
    shade = np.clip(0.8 + 0.4 * (lum - lum[area].mean()) / 60.0, 0.6, 1.2)[..., None] if area.any() else 1.0
    col = np.clip(np.asarray(rgb, float) * shade, 0, 255)
    if alpha < 1:   # stubble: scattered darker pixels, so it reads as stubble at 64x32, not a mask
        rnd = np.random.default_rng(7).random(area.shape) < 0.45
        area = area & rnd
        col = before[..., :3] * (1 - alpha) + col * alpha
    t[..., :3] = np.where(area[..., None], np.rint(col), before[..., :3]).astype(np.uint8)
    mu, mv = [-0.42, 0.42, 0.42, -0.42], [-1.08, -1.08, -1.24, -1.24]       # keep the mouth
    xs, ys = f(np.asarray(mu), np.asarray(mv))
    x0, x1, y0, y1 = int(min(xs)), int(np.ceil(max(xs))), int(min(ys)), int(np.ceil(max(ys)))
    t[y0:y1, x0:x1] = before[y0:y1, x0:x1]


def eyepatch(tex, shape, rgb):
    """Patch over the figure's right eye (viewer's left) with a strap across the brow."""
    for name in EYES:
        f = _mapper(shape, name, tex[name].shape[1::-1])
        us, vs = _ring(-0.5, -0.02, 0.3, 0.26)
        _fill(tex[name], f, us, vs, rgb)
        _plot(tex[name], f, [-1.3, -0.75, -0.2, 0.6, 1.3], [0.55, 0.3, 0.3, 0.5, 0.62], rgb)


def eyes(tex, shape, iris, skin):
    """Clear, calm eyes painted over blank or shadowed ones (statues, busts, engravings): the socket
    evened to skin, then an almond white, the iris and pupil, a catchlight and a soft upper lid; half
    and closed frames get the lid lowered, so the blink still works."""
    skin = np.asarray(skin if skin is not None else (200, 160, 130), float)
    lid = tuple(int(c) for c in skin * 0.62)
    for name in EYES:
        f = _mapper(shape, name, tex[name].shape[1::-1])
        for side in (-1, 1):
            cx, cy = 0.5 * side, -0.01
            us, vs = _ring(cx, cy, 0.34, 0.2)
            _fill(tex[name], f, us, vs, tuple(int(c) for c in skin * 0.93))          # no dark socket
            if name == "eyes_closed":
                _plot(tex[name], f, [cx - 0.24, cx, cx + 0.24], [cy, cy - 0.04, cy], lid)
                continue
            us, vs = _ring(cx, cy, 0.24, 0.1 if name == "eyes_open" else 0.05)
            _fill(tex[name], f, us, vs, (236, 230, 220))
            ir = 0.095 if name == "eyes_open" else 0.06
            us, vs = _ring(cx, cy, ir, ir)
            _fill(tex[name], f, us, vs, iris)
            us, vs = _ring(cx, cy, 0.045, 0.045)
            _fill(tex[name], f, us, vs, (18, 12, 10))
            if name == "eyes_open":
                us, vs = _ring(cx - 0.035, cy + 0.04, 0.025, 0.025)
                _fill(tex[name], f, us, vs, (250, 248, 240))
            top = 0.1 if name == "eyes_open" else 0.05
            _plot(tex[name], f, [cx - 0.26, cx - 0.1, cx + 0.1, cx + 0.26], [cy, cy + top, cy + top, cy], lid)


def parse(marks):
    out = []
    for m in marks or ():
        name, _, colour = m.partition(":")
        if name not in DEFAULT:
            raise ValueError(f"unknown face mark {name!r} (have {', '.join(DEFAULT)})")
        out.append((name, tuple(int(c) for c in colour.split(",")) if colour else DEFAULT[name], m))
    return out


def apply(tex, shape, hair_rgb, marks, skin=None):
    """Paint `marks` on head textures {name: RGBA uint8}; returns new textures."""
    tex = {k: np.array(v, dtype=np.uint8) for k, v in tex.items()}
    for name, rgb, _ in parse(marks):
        if name == "even":
            even(tex, rgb or skin)
            continue
        if name == "unshade":
            unshade(tex)
            continue
        if name == "frame":
            frame(tex, shape, rgb or hair_rgb, skin)
            continue
        if name == "lift":
            lift(tex, skin)
            continue
        if name == "match":           # body skin <- face tone: done by paint_skin (it changes human.json)
            continue
        if name == "feather":
            feather(tex, skin)
            continue
        if name == "matte":
            matte(tex, skin)
            continue
        if name == "hair":
            hair(tex, skin, rgb or hair_rgb)
            continue
        if name == "hairline":
            hairline(tex, shape, rgb or hair_rgb, skin=skin)   # stray photo hair below the line -> skin
            continue
        if name == "eyes":
            eyes(tex, shape, rgb, skin)
            continue
        if name == "wig":                  # 18th-century wig: hair covers the temples down past the eyes
            hairline(tex, shape, rgb or hair_rgb, top=0.55, temple=1.0, side_u=1.12, side_v=-0.45, skin=skin)
            continue
        c = tuple(rgb) if rgb else tuple(int(x * 0.8) for x in hair_rgb)
        if name in ("glasses", "shades"):
            glasses(tex, shape, c, dark=name == "shades")
        elif name in ("moustache", "handlebar"):
            moustache(tex, shape, c, handlebar=name == "handlebar")
        elif name == "tattoo":
            tattoo(tex, shape, c)
        elif name == "dagger":
            dagger(tex, shape, c)
        elif name in ("goatee", "beard", "stubble"):
            beard(tex, shape, c, full=name != "goatee", alpha=0.55 if name == "stubble" else 1.0)
        elif name == "eyepatch":
            eyepatch(tex, shape, c)
    return tex


def face_tone(tex):
    """The photo face's typical skin colour (mid-to-light pixels in the middle of the face)."""
    px = np.concatenate([tex[n][tex[n].shape[0] // 4:, :, :3][:, tex[n].shape[1] // 3: 2 * tex[n].shape[1] // 3]
                         .reshape(-1, 3) for n in ("eyes_open", "face_low") if n in tex]).astype(np.float64)
    lum = px.mean(1)
    keep = (lum > np.percentile(lum, 40)) & (lum < np.percentile(lum, 90))
    return np.rint(np.median(px[keep], axis=0)).astype(int)


def lift(tex, skin, level=0.95):
    """Brighten an under-exposed photo face (eye bands and lower face) so its typical tone sits at
    `level` x the skin colour's light; the in-game face otherwise reads as a dark pasted patch
    between a lighter forehead and neck."""
    ls = float(np.asarray(skin, np.float64) @ [0.3, 0.59, 0.11])
    lf = float(face_tone(tex) @ [0.3, 0.59, 0.11])
    k = level * ls / max(lf, 1.0)
    if k <= 1.0:
        return
    for n in FACE:
        if n in tex:
            tex[n][..., :3] = np.clip(np.rint(tex[n][..., :3].astype(np.float64) * k), 0, 255).astype(np.uint8)


def frame(tex, shape, rgb, skin, rx=1.02, cy=-0.45, ry=1.5, top=0.45):
    """Long hair or a wig framing the face (portraits, long-haired people): everything around the
    face oval, where photos and paintings leave their background (green, brown, sky) baked into
    the sides of the head, becomes hair of colour `rgb` with soft waves; the forehead gets a clean
    arched hairline, and blown-out white patches on it go back to skin."""
    rgb = np.asarray(rgb, np.float64)
    sk = np.asarray(skin, np.float64)
    ls = max(float(sk @ [0.3, 0.59, 0.11]), 1.0)
    for n in EYES + ("face_low", "face_top", "head_back"):
        if n not in tex:
            continue
        t = tex[n]
        h, w = t.shape[:2]
        x = (np.arange(w) - (w - 1) / 2) / (w / 2)
        u = (x * shape["span"])[None, :] * np.ones((h, 1))
        if n == "head_back":                             # the whole back of the head is hair
            mask = np.ones((h, w), bool)
            vv = np.broadcast_to(np.linspace(2.4, -2.0, h)[:, None], (h, w))
        elif n == "face_top":
            line = (top + (1.0 - top) * np.clip(np.abs(x) / 0.45, 0, 1) ** 2) * h
            mask = np.arange(h)[:, None] < line[None, :]
            vv = np.broadcast_to(np.linspace(2.4, 0.8, h)[:, None], (h, w))
            lum = _lum(t)
            hot = ~mask & ((lum > 1.2 * ls) | (lum < 0.8 * ls))   # blown-out or stray dark forehead -> skin
            t[..., :3] = np.where(hot[..., None], np.clip(sk * 0.95, 0, 255), t[..., :3]).astype(np.uint8)
        else:
            f = _mapper(shape, n, (w, h))
            lo, hi = (H.BAND_LOW, H.BAND_HIGH) if n in EYES else (shape["levels"][0] - 0.12, H.BAND_LOW)
            vv = hi - (np.arange(h)[:, None] + 0.5) / h * (hi - lo) * np.ones((1, w))
            mask = (u / rx) ** 2 + ((vv - cy) / ry) ** 2 > 1.0
        wave = 0.86 + 0.14 * np.sin(u * 6.0 + 0.8 * np.sin(vv * 2.5))      # locks falling in soft waves
        new = np.clip(rgb * wave[..., None], 0, 255)
        t[..., :3] = np.where(mask[..., None], np.rint(new), t[..., :3]).astype(np.uint8)


def unshade(tex, strength=0.85, sigma=6.0):
    """Take a painting's or photo's broad shadow off the face (one side or the lower face in dark
    shade): each face band's light is divided by its own blurred light, so the eyes, nose and mouth
    stay while the face reads as evenly lit."""
    from PIL import Image, ImageFilter
    for n in FACE + ("face_top",):
        if n not in tex:
            continue
        t = tex[n]
        lum = _lum(t)
        med = max(float(np.median(lum)), 1.0)
        blur = np.asarray(Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(sigma)), np.float64)
        k = (med / np.maximum(blur, 8.0)) ** strength
        t[..., :3] = np.clip(np.rint(t[..., :3] * np.clip(k, 0.6, 2.2)[..., None]), 0, 255).astype(np.uint8)


def match_skin(info, tex):
    """Give the neck, hands and the rest of the body the photo face's own skin tone, so a face
    that is darker or lighter than the chosen skin colour doesn't read as a pasted-on patch."""
    new = face_tone(tex)
    old = np.asarray(info.get("skin") or new, np.float64)
    if "neck" in tex:
        a = tex["neck"][..., :3].astype(np.float64)
        tex["neck"][..., :3] = np.clip(np.rint(a * (new / np.maximum(old, 1.0))), 0, 255).astype(np.uint8)
    info["skin"] = [int(c) for c in new]


def paint_skin(folder, marks):
    """Paint marks on a finished head in data/skins/KEY; returns the marks actually added."""
    info, tex = H.load_skin(folder)
    path = os.path.join(folder, "colours.json")
    col = json.load(open(path)) if os.path.exists(path) else {}
    done = col.setdefault("style", {}).setdefault("marks", [])
    new = [m for m in marks if m not in done]
    if not new:
        return []
    if any(m.split(":")[0] == "match" for m in new):
        tex = {k: np.array(v, dtype=np.uint8) for k, v in tex.items()}
        match_skin(info, tex)
        col["skin"] = info["skin"]
        col["style"]["skin_rgb"] = info["skin"]
    tex = apply(tex, info["shape"], info["hair"], new, info.get("skin"))
    H.save_skin(folder, info, tex)
    done.extend(new)
    with open(path, "w") as fh:
        json.dump(col, fh, indent=1)
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key")
    ap.add_argument("marks", nargs="+", help='e.g. glasses  "handlebar:30,24,20"')
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    a = ap.parse_args(argv)
    new = paint_skin(os.path.join(a.data, "skins", a.key), a.marks)
    print(f"{a.key}: painted {', '.join(new) if new else 'nothing new'}")


if __name__ == "__main__":
    main()
