"""Textures for the human body (human.py): the head from a person's portrait, the outfit drawn
at the textures' own low resolution.

Head: the three front bands are the portrait seen from the front (every texel the average of
the portrait area it covers), the eye band in three states for the blink. The back-of-head
texture is made from the hair and skin colours and the colours at the portrait's outline, so
the two halves meet in the same tones. Nothing here comes from the game's own pixels.

Outfits are small pixel drawings from a description: kind (basketball, soccer, football,
baseball, military, suit, casual) and its colours, number and trim.
"""
import numpy as np

from . import human as H
from . import landmarks as LM
from . import portrait as PT


# ---------------------------------------------------------------- head

def _half_width(mask, y, reach=0.06):
    """Half width (eye distances) of the head outline at height y: the run of the mask that
    holds the centre line, averaged over a few rows."""
    r0, r1 = int((PT.Y1 - y - reach) * PT.PX), int((PT.Y1 - y + reach) * PT.PX) + 1
    cx = int(round(-PT.X0 * PT.PX))
    out = []
    for r in range(max(r0, 0), min(r1, mask.shape[0])):
        row = mask[r]
        if not row[cx - 3:cx + 4].any():
            continue
        a = cx
        while a > 0 and row[a - 1]:
            a -= 1
        b = cx
        while b < len(row) - 1 and row[b + 1]:
            b += 1
        out.append((b - a + 1) / 2 / PT.PX)
    return float(np.median(out)) if out else 0.0


def head_shape(po):
    """Ring levels and half widths of the person's head (see human.build_head) from the
    portrait's head outline, hair included."""
    mask = po.head > 0.5
    hair = po.hair > 0.5
    chin = float(np.clip(po.q[LM.CHIN][1] - 0.1, -2.25, -1.55))
    brow = float(po.q[LM.FOREHEAD][1])           # top of the forehead; the crown is 0.55-1.4 above
    top = brow + 0.55
    for y in np.arange(brow + 1.4, brow + 0.55, -0.02):
        if min(_half_width(mask, y - d, 0.01) for d in (0.0, 0.08, 0.16)) > 0.45:
            top = float(y)
            break
    lv = [chin, chin + 0.5, H.BAND_LOW, H.BAND_HIGH, H.BAND_HIGH + 0.6 * (top - H.BAND_HIGH),
          top - 0.1 * (top - H.BAND_HIGH)]
    face = float(np.linalg.norm(po.q[454] - po.q[234])) / 2    # cheek to cheek (landmarks)
    wd = [float(np.clip(_half_width(mask, y), 0.75 * face, 1.9)) for y in lv]
    wd[0] = min(wd[0], 0.5)
    wd[1] = max(wd[1], 0.8 * face)
    wd[5] = float(np.clip(wd[5], 0.35, 0.8 * max(wd)))
    below = hair[int((PT.Y1 - (chin - 0.3)) * PT.PX):int((PT.Y1 - (chin - 0.9)) * PT.PX)]
    long_ = float(below.mean(0).sum() / PT.PX)       # width of hair hanging below the chin
    return {"chin": chin, "top": top, "levels": [round(v, 3) for v in lv], "widths": [round(v, 3) for v in wd],
            "span": round(max(wd) + 0.04, 3), "long": 0.95 if long_ > 0.7 else 0.0}


def _band(po, canvas, span, lo, hi, w, h, sub=3):
    off = (np.arange(sub) + 0.5) / sub
    us = (np.arange(w)[:, None] + off[None]).ravel() / w * 2 * span - span
    vs = hi - (np.arange(h)[:, None] + off[None]).ravel() / h * (hi - lo)
    xx, yy = np.meshgrid(us, vs)
    col = po.sample(xx, yy, canvas).reshape(h, sub, w, sub, 3).mean((1, 3))
    out = np.full((h, w, 4), 255, np.uint8)
    out[..., :3] = np.clip(np.rint(col), 0, 255)
    return out


def _crisp(img, amount=0.6):
    a = img[..., :3].astype(np.float64)
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 4 * a) / 8
    out = img.copy()
    out[..., :3] = np.clip(np.rint(a + amount * (a - blur)), 0, 255)
    return out


def _toned(img, gain):
    """Colours times gain, the highlights rolled off instead of clipped."""
    a = img[..., :3].astype(np.float64) * gain
    a = np.where(a > 215, 215 + (a - 215) * 0.5, a)
    out = img.copy()
    out[..., :3] = np.clip(np.rint(a), 0, 255)
    return out


def head_textures(po, shape, skin, hair, sizes=None, match=False):
    """-> {texture name: RGBA}: face_top, eyes_open / eyes_half / eyes_closed, face_low,
    head_back, neck. The face is brought to the brightness of `skin` (the colour of the neck
    and arms) so the head does not look lit differently from the body; match: to its colour
    too (for a skin colour set by hand)."""
    sz = dict(H.SIZES, **(sizes or {}))
    span, lv, top = shape["span"], shape["levels"], shape["top"]
    w, h = sz["face_low"]
    out = {"face_low": _crisp(_band(po, po.look("open"), span, lv[0] - 0.12, H.BAND_LOW, w, h)),
           "face_top": _crisp(_band(po, po.look("open"), span, H.BAND_HIGH, top + 0.03, w, h), 0.3)}
    for st in ("open", "half", "closed"):
        out[f"eyes_{st}"] = _crisp(_band(po, po.look(st), span, H.BAND_LOW, H.BAND_HIGH, w, h))
    skin = np.asarray(skin, np.float64)
    low = out["face_low"][:h // 4, :, :3].astype(np.float64)
    cheek = np.median(np.concatenate([low[:, int(0.3 * w):int(0.42 * w)].reshape(-1, 3),
                                      low[:, int(0.58 * w):int(0.7 * w)].reshape(-1, 3)]), 0)
    lum = np.array([0.299, 0.587, 0.114])
    gain = np.clip(skin / np.maximum(cheek, 1), 0.8, 1.4) if match else np.clip((skin @ lum) / max(cheek @ lum, 1), 0.92, 1.2)
    out = {n: _toned(a, gain) for n, a in out.items()}
    hairy = float((po.hair > 0.5).mean()) > 0.012 and hair is not None
    hair_c = np.asarray(hair, np.float64) if hairy else skin * 0.97
    crown = po.sample(np.array([0.0]), np.array([top - 0.3]), po.soft(po.filled, 0.1))[0] * gain
    dark_crown = np.abs(crown - skin).max() > 70 and crown.mean() < skin.mean()
    top_c = crown if dark_crown else hair_c   # dark crown (roots, thin hair the mask missed, or a hat)
    if dark_crown and not hairy:
        hair_c = crown
    bw, bh = sz["head_back"]
    lo, hi = lv[0] - shape.get("long", 0.0), top
    soft = po.soft(po.filled, 0.22)
    back = np.zeros((bh, bw, 4), np.uint8)
    back[..., 3] = 255
    wd = shape["widths"]
    nape = -1.05 if not shape.get("long") else lo - 1
    for r in range(bh):
        y = hi - (r + 0.5) / bh * (hi - lo)
        half = float(np.interp(y, lv, wd)) if y >= lv[0] else wd[1]
        k = np.clip((y - nape) / 0.25 + 0.5, 0, 1)
        t = np.clip((y - 0.9) / max(top - 0.9, 0.1), 0, 1)       # the crown's own colour over the top
        mid = (top_c * t + hair_c * (1 - t)) * k + skin * 0.93 * (1 - k)
        edge = [po.sample(np.array([sx * max(half - 0.1, 0.05)]), np.array([max(y, lv[0] + 0.1)]), soft)[0] * gain
                for sx in (1, -1)]
        for c in range(bw):
            f = (c + 0.5) / bw                       # 0: the figure's left edge, 1: its right
            d = min(f, 1 - f) / 0.5
            wgt = np.clip((0.34 - d) / 0.26, 0, 1)        # the sides (to past the ears) follow the outline
            col = edge[0 if f < 0.5 else 1] * wgt + mid * (1 - wgt)
            back[r, c, :3] = np.clip(np.rint(col * (0.9 + 0.1 * (1 - r / bh))), 0, 255)
    out["head_back"] = back
    n = np.zeros(sz["neck"][::-1] + (4,), np.uint8)
    n[..., :3] = np.clip(np.rint(skin * 0.9), 0, 255)
    n[..., 3] = 255
    out["neck"] = n
    return out


# ---------------------------------------------------------------- outfit

FONT = {"0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
        "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001010010010",
        "8": "111101111101111", "9": "111101111001111"}


class Canvas:
    def __init__(self, size, colour):
        w, h = size
        self.a = np.zeros((h, w, 3), np.float64)
        self.a[:] = colour
        self.w, self.h = w, h

    def rect(self, x0, y0, x1, y1, colour):
        """Fill fractions of the texture (0..1) with a colour."""
        xa, xb = int(round(x0 * self.w)), int(round(x1 * self.w))
        ya, yb = int(round(y0 * self.h)), int(round(y1 * self.h))
        self.a[max(ya, 0):max(yb, ya + 1), max(xa, 0):max(xb, xa + 1)] = colour

    def disc(self, cx, cy, r, colour):
        """Filled circle; centre in fractions, radius as a fraction of the width (round on the model)."""
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        d = ((xx + 0.5) / self.w - cx) ** 2 + (((yy + 0.5) - cy * self.h) / self.w) ** 2
        self.a[d <= r * r] = colour

    def text(self, s, cx, cy, colour, scale=2, outline=None):
        """Digits centred at texel (cx, cy). scale: texels per font cell, or (across, down)."""
        sx, sy = scale if isinstance(scale, tuple) else (scale, scale)
        wtot = len(s) * 3 * sx + (len(s) - 1) * sx
        x = int(round(cx - wtot / 2))
        y = int(round(cy - 5 * sy / 2))
        cells = []
        for ch in s:
            bits = FONT.get(ch)
            if bits:
                for i, b in enumerate(bits):
                    if b == "1":
                        cells.append((x + (i % 3) * sx, y + (i // 3) * sy))
            x += 4 * sx
        if outline is not None:
            for px, py in cells:
                self.a[max(py - 1, 0):py + sy + 1, max(px - 1, 0):px + sx + 1] = outline
        for px, py in cells:
            self.a[max(py, 0):py + sy, max(px, 0):px + sx] = colour

    def shade(self, top=1.0, bottom=0.85, sides=0.88):
        """Soft built-in shading: darker towards the bottom and towards the side seams."""
        v = np.linspace(top, bottom, self.h)[:, None, None]
        u = np.abs(np.linspace(-1, 1, self.w))[None, :, None]
        self.a *= v * (1 - (1 - sides) * u ** 2)

    def rgba(self):
        out = np.full((self.h, self.w, 4), 255, np.uint8)
        out[..., :3] = np.clip(np.rint(self.a), 0, 255)
        return out


def _skin(size, skin, tone=1.0, muscle=0.0):
    """Skin for a limb texture (u once round, seam at the back): lighter down the front."""
    c = Canvas(size, np.asarray(skin, np.float64) * tone)
    u = np.cos(np.linspace(0, 2 * np.pi, c.w, endpoint=False) + np.pi / c.w)      # -1 front ... 1 back
    c.a *= (0.93 - 0.09 * u)[None, :, None]
    if muscle:
        v = np.linspace(0, 1, c.h)
        c.a *= (1 - muscle * 0.12 * np.exp(-((v - 0.52) / 0.05) ** 2))[:, None, None]
    return c


def body_textures(outfit, skin, sizes=None):
    """outfit: dict kind, top, bottom, trim, shoes, socks, number, tie, shirt, sleeves, legwear,
    pendant ([rim, face]: a big round necklace, e.g. a clock) ...
    -> {texture name: RGBA} for everything but the head."""
    sz = dict(H.SIZES, **(sizes or {}))
    o = dict(outfit or {})
    kind = o.get("kind", "casual")
    skin = np.asarray(skin, np.float64)
    top = np.asarray(o.get("top", [200, 200, 205]), np.float64)
    bottom = np.asarray(o.get("bottom", [40, 44, 60]), np.float64)
    trim = np.asarray(o.get("trim", top * 0.6), np.float64)
    shoes = np.asarray(o.get("shoes", [235, 235, 235]), np.float64)
    socks = np.asarray(o.get("socks", [240, 240, 240]), np.float64)
    num_c = np.asarray(o.get("number_colour", trim), np.float64)
    sleeves = o.get("sleeves", {"basketball": "none", "soccer": "short", "football": "short", "baseball": "short",
                                "casual": "short"}.get(kind, "long"))
    legwear = o.get("legwear", "shorts" if kind in ("basketball", "soccer") else "long")
    number = str(o.get("number", ""))
    big, huge = (2, 4), (3, 5)      # the torso textures are twice as tall as wide for the same area
    out = {}

    for name in ("torso_front", "torso_back"):
        front = name == "torso_front"
        c = Canvas(sz[name], top)
        w, h = c.w, c.h
        if kind == "basketball":
            c.rect(0, 0, 1, 0.2, skin * 0.92)                     # shoulders bare beside the straps
            c.rect(0.2, 0.09, 0.8, 0.2, top)                      # straps, from the base of the neck
            low = 0.15 if front else 0.115
            c.rect(0.34, 0.09, 0.66, low + 0.025, trim)
            c.rect(0.37, 0, 0.63, low, skin * 0.92)               # neck opening
            c.rect(0, 0.2, 0.07, 0.42, skin * 0.92)               # arm holes
            c.rect(0.93, 0.2, 1, 0.42, skin * 0.92)
            c.rect(0.07, 0.2, 0.11, 0.44, trim)
            c.rect(0.89, 0.2, 0.93, 0.44, trim)
            c.rect(0, 0.44, 0.05, 1, trim)
            c.rect(0.95, 0.44, 1, 1, trim)
            if number:
                c.text(number, w / 2, h * (0.52 if front else 0.45), num_c, big if len(number) > 1 else huge)
            if front and o.get("word"):
                c.rect(0.25, 0.3, 0.75, 0.33, np.asarray(o["word"], np.float64))
                c.rect(0.3, 0.34, 0.7, 0.36, np.asarray(o["word"], np.float64))
        elif kind == "robe":                                   # robe / tunic / long coat: plain cloth
            neckline = np.asarray(o.get("collar", trim), np.float64)
            inner = skin * 0.92 if o.get("inner") is None else np.asarray(o["inner"], np.float64)   # shirt under a coat
            for r in range(h):                                     # V neck, trimmed
                f = r / h
                if f < 0.3:
                    half = 0.16 * (1 - f / 0.3)
                    if front:
                        c.rect(0.5 - half, f, 0.5 + half, f + 1.0 / h, inner)
                        c.rect(0.5 - half - 0.05, f, 0.5 - half, f + 1.0 / h, neckline)
                        c.rect(0.5 + half, f, 0.5 + half + 0.05, f + 1.0 / h, neckline)
            if not front:
                c.rect(0.34, 0, 0.66, 0.04, neckline)
            sash = o.get("sash")
            if sash is not None:
                c.rect(0, 0.86, 1, 0.94, np.asarray(sash, np.float64))
        elif kind in ("soccer", "football", "baseball", "casual", "military", "hoodie"):
            neckline = np.asarray(o.get("collar", trim), np.float64)
            if kind == "soccer" and o.get("stripes") is not None:
                st = np.asarray(o["stripes"], np.float64)
                for k in range(0, w, 8):
                    c.a[:, k + 4:k + 8] = st
            if o.get("hstripes") is not None:                    # Breton / sailor shirt
                st = np.asarray(o["hstripes"], np.float64)
                for k in range(int(h * 0.18), h, 6):
                    c.a[k:k + 3, :] = st
            if kind in ("hoodie", "military"):                   # the collar stands up round the neck
                if front:
                    c.rect(0.36, 0, 0.64, 0.07, skin * 0.92)
                c.rect(0.33, 0.07 if front else 0.0, 0.67, 0.1 if front else 0.03, neckline)
            else:                                                # round neck: skin above it all the way round
                low = 0.115 if front else 0.07
                c.rect(0, 0, 1, 0.06, skin * 0.92)
                c.rect(0, 0.06, 1, 0.085, neckline)
                c.rect(0.32, 0.06, 0.68, low + 0.025, neckline)
                c.rect(0.36, 0, 0.64, low, skin * 0.92)
            if kind == "football":
                c.rect(0, 0.1, 1, 0.14, trim)                    # shoulder stripe
                if number:
                    c.text(number, w / 2, h * 0.5, num_c, big if len(number) > 1 else huge, outline=o.get("number_outline"))
            elif kind == "soccer":
                if number:
                    c.text(number, w / 2, h * (0.6 if front else 0.5), num_c, big if len(number) > 1 else huge)
                if front and o.get("badge") is not None:
                    c.rect(0.62, 0.3, 0.74, 0.37, np.asarray(o["badge"], np.float64))
            elif kind == "baseball":
                if front:
                    c.rect(0.48, 0.1, 0.52, 1, trim)              # button line
                    c.rect(0.2, 0.36, 0.44, 0.39, num_c)          # word mark
                    c.rect(0.56, 0.36, 0.8, 0.39, num_c)
                    if number:
                        c.text(number, w * 0.72, h * 0.56, num_c, (1, 2))
                elif number:
                    c.text(number, w / 2, h * 0.5, num_c, big if len(number) > 1 else huge)
            elif kind == "military":
                dark = top * 0.72
                if front:
                    c.rect(0.48, 0.1, 0.52, 0.86, dark)
                    for x0 in (0.14, 0.62):
                        c.rect(x0, 0.34, x0 + 0.24, 0.47, dark)       # chest pockets
                        c.rect(x0, 0.34, x0 + 0.24, 0.36, top * 0.55)
                    for y in (0.2, 0.34, 0.48, 0.62, 0.76):
                        c.rect(0.47, y, 0.53, y + 0.02, [200, 180, 90])
                    c.rect(0.33, 0.07, 0.48, 0.2, dark)               # lapels
                    c.rect(0.52, 0.07, 0.67, 0.2, dark)
                c.rect(0.02, 0.12, 0.2, 0.15, [200, 180, 90])         # shoulder boards
                c.rect(0.8, 0.12, 0.98, 0.15, [200, 180, 90])
                c.rect(0, 0.88, 1, 0.95, np.asarray(o.get("belt", [70, 50, 30]), np.float64))
                if front:
                    c.rect(0.44, 0.87, 0.56, 0.96, [200, 180, 90])
                if front and o.get("shoulder_sash") is not None:      # broad ribbon from the right shoulder to the left hip
                    sc = np.asarray(o["shoulder_sash"], np.float64)
                    for i in range(28):
                        f = i / 28
                        c.rect(0.14 + 0.62 * f, 0.13 + 0.74 * f, 0.3 + 0.62 * f, 0.17 + 0.74 * f, sc * (0.92 + 0.08 * (i % 2)))
                if front and o.get("ribbons") is not None:            # rows of plain medal ribbons on the left chest
                    cols = [np.asarray(q, np.float64) for q in o["ribbons"]]
                    for r_ in range(2):
                        for q in range(4):
                            x0 = 0.58 + 0.075 * q
                            c.rect(x0, 0.24 + 0.09 * r_, x0 + 0.06, 0.28 + 0.09 * r_, cols[(q + r_) % len(cols)])
                            c.rect(x0 + 0.012, 0.28 + 0.09 * r_, x0 + 0.048, 0.31 + 0.09 * r_, [214, 190, 110])
            elif kind == "hoodie":
                dark = top * 0.8
                if front:
                    c.rect(0.3, 0.07, 0.7, 0.13, dark)
                    c.rect(0.44, 0.13, 0.46, 0.4, [230, 230, 230])
                    c.rect(0.54, 0.13, 0.56, 0.4, [230, 230, 230])
                    c.rect(0.2, 0.68, 0.8, 0.7, dark)                 # pocket
                else:
                    c.rect(0.25, 0.0, 0.75, 0.22, dark)               # hood
                c.rect(0, 0.93, 1, 1, dark)
            elif front and o.get("print") is not None:
                c.rect(0.3, 0.34, 0.7, 0.52, np.asarray(o["print"], np.float64))
        elif kind == "suit":
            shirt = np.asarray(o.get("shirt", [240, 240, 245]), np.float64)
            tie = o.get("tie")
            if front:
                for r in range(h):                                 # shirt V between the lapels
                    f = r / h
                    if f < 0.44:
                        half = 0.14 * (1 - f / 0.44)
                        c.rect(0.5 - half, f, 0.5 + half, f + 1.0 / h, shirt)
                        c.rect(0.5 - half - 0.07, f, 0.5 - half, f + 1.0 / h, top * 0.8)
                        c.rect(0.5 + half, f, 0.5 + half + 0.07, f + 1.0 / h, top * 0.8)
                c.rect(0.36, 0, 0.64, 0.05, skin * 0.92)
                c.rect(0.34, 0.05, 0.66, 0.09, shirt)                 # collar
                if tie is not None:
                    tie = np.asarray(tie, np.float64)
                    c.rect(0.45, 0.08, 0.55, 0.13, tie * 0.85)
                    c.rect(0.46, 0.13, 0.54, 0.43, tie)
                c.rect(0.49, 0.5, 0.51, 1, top * 0.7)
                c.rect(0.47, 0.58, 0.53, 0.61, top * 0.5)             # button
            else:
                c.rect(0.34, 0, 0.66, 0.03, shirt)
                c.rect(0.49, 0.6, 0.51, 1, top * 0.75)                # vent
        elif kind == "dress":
            if front:
                c.rect(0.3, 0, 0.7, 0.12, skin * 0.92)
            c.rect(0, 0, 0.2, 0.18, skin * 0.92)
            c.rect(0.8, 0, 1, 0.18, skin * 0.92)
        if front and o.get("pendant"):                            # big necklace: chain + round pendant
            rim, face = (np.asarray(x, np.float64) for x in o["pendant"][:2])
            for i in range(12):
                f = i / 12
                c.rect(0.32 + 0.16 * f, 0.04 + 0.26 * f, 0.36 + 0.16 * f, 0.07 + 0.26 * f, rim)
                c.rect(0.64 - 0.16 * f, 0.04 + 0.26 * f, 0.68 - 0.16 * f, 0.07 + 0.26 * f, rim)
            c.disc(0.5, 0.42, 0.2, rim)
            c.disc(0.5, 0.42, 0.14, face)
            if not np.array_equal(rim, face):                     # a clock: hands on the face
                c.rect(0.49, 0.36, 0.52, 0.43, rim * 0.3)
                c.rect(0.5, 0.41, 0.58, 0.44, rim * 0.3)
        c.shade(1.0, 0.86, 0.84)
        out[name] = c.rgba()

    # hips: front half on the left of the texture, back half on the right
    c = Canvas(sz["hips"], bottom)
    if kind in ("basketball", "soccer"):
        c.rect(0, 0, 1, 0.12, trim if kind == "basketball" else bottom * 0.85)
        c.rect(0, 0, 0.03, 1, trim); c.rect(0.47, 0, 0.53, 1, trim); c.rect(0.97, 0, 1, 1, trim)
    elif kind == "military":
        c.rect(0, 0, 1, 0.12, top)
    elif kind == "suit":
        c.rect(0, 0, 1, 0.3, top)                                     # jacket hem
        c.rect(0.24, 0.0, 0.26, 0.3, top * 0.7)
    elif kind in ("hoodie",):
        c.rect(0, 0, 1, 0.15, top * 0.8)
    elif kind == "football":
        c.rect(0, 0, 1, 0.1, [230, 230, 230])
    elif kind == "baseball":
        c.rect(0, 0, 1, 0.12, np.asarray(o.get("belt", trim), np.float64))
        c.rect(0.24, 0.12, 0.26, 1, bottom * 0.8)
    else:
        c.rect(0, 0, 1, 0.1, np.asarray(o.get("belt", bottom * 0.6), np.float64))
        c.rect(0.24, 0.1, 0.26, 0.7, bottom * 0.75)                   # fly
    c.shade(1.0, 0.8, 1.0)
    out["hips"] = c.rgba()

    # legs
    if legwear == "shorts":
        c = _skin(sz["thigh"], skin, 0.95)
        hem = float(o.get("hem", 0.72))
        c.rect(0, 0, 1, hem, bottom * 0.92)
        c.rect(0, hem - 0.06, 1, hem, trim)
        if kind == "basketball":
            c.rect(0.22, 0, 0.3, hem, trim)                       # side stripe (outer side)
        out["thigh"] = c.rgba()
        c = _skin(sz["shin"], skin, 0.93, muscle=0.5)
        sock = float(o.get("sock", 0.3 if kind == "basketball" else 0.62))
        c.rect(0, 1 - sock, 1, 1, socks)
        if kind == "soccer":
            c.rect(0, 1 - sock, 1, 1 - sock + 0.06, trim)
        out["shin"] = c.rgba()
    else:
        for name, tone in (("thigh", 0.95), ("shin", 0.88)):
            c = Canvas(sz[name], bottom * tone)
            u = np.cos(np.linspace(0, 2 * np.pi, c.w, endpoint=False) + np.pi / c.w)
            c.a *= (0.94 - 0.08 * u)[None, :, None]
            if o.get("leg_stripe") is not None:
                c.rect(0.22, 0, 0.3, 1, np.asarray(o["leg_stripe"], np.float64))
                c.rect(0.7, 0, 0.78, 1, np.asarray(o["leg_stripe"], np.float64))
            if name == "shin" and kind in ("football", "baseball"):
                c.rect(0, 0.55, 1, 1, socks)
            if name == "shin" and kind == "military":
                c.rect(0, 0.6, 1, 1, shoes)                        # boots
            out[name] = c.rgba()
    c = Canvas(sz["shoe"], shoes)
    c.rect(0, 0, 1, 0.12, shoes * 0.8)
    sole = np.asarray(o.get("sole", shoes * 0.45), np.float64)
    c.a[:, [c.w // 4 - 1, c.w // 4, 3 * c.w // 4 - 1, 3 * c.w // 4]] = sole     # under the foot (u = 1/4 and 3/4 are the sides)
    out["shoe"] = c.rgba()

    # arms
    sleeve = np.asarray(o.get("sleeve", top), np.float64)
    c = _skin(sz["upper_arm"], skin, 0.97, muscle=0.6)
    if sleeves == "short":
        c.rect(0, 0, 1, 0.5, sleeve * 0.94)
        c.rect(0, 0.44, 1, 0.5, np.asarray(o.get("cuff", sleeve * 0.8), np.float64))
    elif sleeves == "long":
        c = Canvas(sz["upper_arm"], sleeve * 0.94)
    if kind == "basketball" and o.get("armband") is not None:
        c.rect(0, 0.62, 1, 0.72, np.asarray(o["armband"], np.float64))
    out["upper_arm"] = c.rgba()
    c = _skin(sz["forearm"], skin, 0.95)
    if sleeves == "long":
        c = Canvas(sz["forearm"], sleeve * 0.9)
        cuff = o.get("cuff")
        if cuff is not None:
            c.rect(0, 0.9, 1, 1, np.asarray(cuff, np.float64))
    if o.get("wristband") is not None:
        c.rect(0, 0.72, 1, 0.9, np.asarray(o["wristband"], np.float64))
    out["forearm"] = c.rgba()
    c = Canvas(sz["hand"], np.asarray(o["gloves"], np.float64) if o.get("gloves") is not None else skin * 0.9)
    out["hand"] = c.rgba()

    # props: up to 4 flat colours for hats, crowns, helmets, horns ... (human.add_extra with
    # tex "prop" and v = PROP_BAND[i]); one 8x8 texture, a 2-row band per colour.
    if o.get("props"):
        c = Canvas(sz.get("prop", (8, 8)), np.asarray(o["props"][0], np.float64))
        for i, col in enumerate(o["props"][:4]):
            c.rect(0, i / 4, 1, (i + 1) / 4, np.asarray(col, np.float64))
        out["prop"] = c.rgba()
    return out


PROP_BAND = [[i / 4 + 0.05, (i + 1) / 4 - 0.05] for i in range(4)]    # v range of prop colour i


# ---------------------------------------------------------------- command line

def make_skin(photo_dir, out_dir, style=None, portrait=None):
    """A person's head for human.py from their photos: writes OUT/human.json and human_*.png
    (and portrait.png). style: lead / skip photo names, skin_rgb / hair_rgb overrides."""
    import os
    from PIL import Image
    from . import likeness as LK
    style = style or {}
    po = portrait or PT.build(LK.photos_in(photo_dir), lead=style.get("lead"), skip=style.get("skip", ()))
    skin, hair = LK.head_colours(po)
    skin, hair = style.get("skin_rgb") or skin, style.get("hair_rgb") or hair
    shape = head_shape(po)
    H.save_skin(out_dir, {"shape": shape, "skin": skin, "hair": hair},
                head_textures(po, shape, skin, hair, match=bool(style.get("skin_rgb"))))
    Image.fromarray(np.clip(po.filled, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, "portrait.png"))
    return shape


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m chars.paint", description="photos of a person -> head skin for a human body")
    ap.add_argument("photos")
    ap.add_argument("out")
    ap.add_argument("--style", default="{}", help="JSON: lead, skip, skin_rgb, hair_rgb")
    a = ap.parse_args()
    print(json.dumps(make_skin(a.photos, a.out, json.loads(a.style))))
