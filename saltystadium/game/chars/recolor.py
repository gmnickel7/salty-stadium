"""Tier-A recolour: keep the donor's shading, move its colours to the character's rgb.

Colour function (per RGBA colour, so it applies identically to RGBA texels, CI palette entries,
icon pixels and 0x23 material tints):

* Lightness curve: a piecewise-linear map black -> black, donor reference luminance -> target
  luminance, white -> white. The reference is the area-weighted median luminance of the model's
  saturated texels, so the donor's main body colour lands exactly on the character's rgb and
  all painted shading (darker folds, lighter highlights) is kept relative to it; the result is
  then pulled 30% (PULL) toward the target lightness so pale/dark donors still read as the colour.
* Hue/saturation: the target's. Colours whose hue is far (> 60 deg) from the donor's dominant
  hue are secondary markings: they get the same hue at reduced saturation, so two-tone donors
  keep a visible pattern instead of turning flat.
* Protection (blend weight w, 0 = keep original):
    - near-black outlines (max channel < ~40) kept;
    - near-grey colours (saturation below ~0.12-0.25) kept: eye whites, specular highlights,
      grey claws/teeth. If the donor itself is mostly grey (body saturation < 0.18), greys are
      recoloured too, except near-white (> 0.9) and near-black;
    - face-animation textures (blink / mouth frames, "clip" source) always keep near-white
      and near-black so eyes and teeth stay readable.
Alpha is never changed.
"""
from dataclasses import dataclass

import numpy as np

from . import model as M

LUMA = np.array([0.299, 0.587, 0.114])
PULL = 0.3  # fraction of the lightness difference pulled toward the target's


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hsv(rgb):
    rgb = rgb.astype(np.float64) / 255.0
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    dd = np.maximum(d, 1e-9)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4))
    h = np.where(d > 0, h * 60.0, 0.0)
    return h, s, mx


@dataclass
class Context:
    target: np.ndarray       # (3,) float rgb
    ref_luma: float          # donor reference luminance (0..255)
    dom_hue: float           # donor dominant hue (deg)
    grey_donor: bool         # donor body is mostly unsaturated
    body_hist: np.ndarray | None = None  # 36-bin hue presence on non-face textures (max = 1)
    hi_v: float = 1.0        # 90th percentile brightness of the body (grey donors' white test)


def _weights(s, v, grey_donor, ref_v=0.5, face=False, second=None, hi_v=1.0):
    """Blend weight 0..1 (0 = keep the donor colour). ref_v: donor body lightness (0..1);
    hi_v: 90th percentile of the body's brightness (max channel)."""
    w = _smooth(0.10, 0.22, v)                          # near-black outlines
    # whites are only "highlights / eye whites" if they are clearly brighter than the body
    # (a white donor such as Dewgong has a white body that must be recoloured)
    whiter = _smooth(ref_v + 0.03, ref_v + 0.10, v)
    if grey_donor:
        whiter = _smooth(hi_v + 0.01, hi_v + 0.05, v)
        w = w * (1.0 - _smooth(0.86, 0.96, v) * (1.0 - _smooth(0.06, 0.15, s)) * whiter)
    else:
        w = w * _smooth(0.10, 0.24, s)                  # greys, whites, highlights
    if face:
        w = w * (1.0 - _smooth(0.80, 0.92, v) * (1.0 - _smooth(0.10, 0.25, s)) * whiter)
        if second is not None:
            w = w * (1.0 - second)                      # irises / eye colour in blink frames
    return w


def dominant_hue(h, s, v):
    sat = (s > 0.2) & (v > 0.18)
    if not sat.any():
        return 0.0
    hist, edges = np.histogram(h[sat], bins=36, range=(0, 360), weights=s[sat])
    hist = hist + 0.5 * np.roll(hist, 1) + 0.5 * np.roll(hist, -1)
    return float(edges[int(hist.argmax())] + 5)


def _weighted_median(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)])


def hue_presence(pixels):
    p = pixels[pixels[:, 3] >= 128][:, :3]
    if len(p) == 0:
        return None
    h, s, v = _hsv(p)
    sat = (s > 0.2) & (v > 0.18)
    if not sat.any():
        return np.zeros(36)
    hist, _ = np.histogram(h[sat], bins=36, range=(0, 360), weights=s[sat])
    hist = np.maximum(hist, np.maximum(np.roll(hist, 1), np.roll(hist, -1)) * 0.5)
    return hist / hist.max()


def analyse(pixels: np.ndarray, target, body_pixels=None) -> Context:
    """pixels: (N,4) uint8 colours sampled area-weighted from the donor's textures;
    body_pixels: the same from non-face textures only (for iris protection)."""
    p = pixels[pixels[:, 3] >= 128][:, :3]
    if len(p) == 0:
        p = np.array([[128, 128, 128]])
    h, s, v = _hsv(p)
    lum = p @ LUMA
    body = (v > 0.18)
    sat = body & (s > 0.2)
    med_sat = float(np.median(s[body])) if body.any() else 0.0
    grey = med_sat < 0.18 or sat.sum() < 0.15 * max(body.sum(), 1)
    # reference lightness: weighted median over the colours that will actually be recoloured
    ref = float(np.median(lum[body])) if body.any() else float(np.median(lum))
    hi_v = float(np.percentile(v[body], 90)) if body.any() else 1.0
    for _ in range(2):  # weights depend on the reference: iterate
        w = _weights(s, v, grey, ref / 255.0, hi_v=hi_v)
        ref = _weighted_median(lum, w) if w.sum() > 0 else ref
    dom = dominant_hue(h, s, v)
    bh = hue_presence(body_pixels) if body_pixels is not None else None
    return Context(np.asarray(target, np.float64), min(max(ref, 8.0), 247.0), dom, grey, bh, hi_v)


def map_colors(rgba: np.ndarray, ctx: Context, face: bool = False) -> np.ndarray:
    """Recolour an array (..., 4) uint8 of RGBA colours. Returns uint8 of the same shape."""
    shape = rgba.shape
    px = rgba.reshape(-1, 4).astype(np.float64)
    rgb = px[:, :3]
    h, s, v = _hsv(rgb)
    lum = rgb @ LUMA

    tgt = ctx.target
    t_l = float(tgt @ LUMA)
    # lightness curve: 0 -> 0, ref -> t_l, 255 -> 255
    lo = lum <= ctx.ref_luma
    new_l = np.where(lo, lum * t_l / ctx.ref_luma,
                     t_l + (lum - ctx.ref_luma) * (255.0 - t_l) / max(255.0 - ctx.ref_luma, 1.0))
    # pull 30% toward the target lightness so very light/dark donors still read as the colour
    new_l = t_l + (new_l - t_l) * (1.0 - PULL)
    # target chroma at that lightness: scale target toward black or white
    base = tgt[None, :]
    dark = base * (new_l / max(t_l, 1.0))[:, None]
    if t_l < 255:
        light = base + (255.0 - base) * ((new_l - t_l) / (255.0 - t_l))[:, None]
    else:
        light = np.repeat(base, len(new_l), 0)
    col = np.where((new_l <= t_l)[:, None], dark, light)

    # secondary markings: hue far from the donor's dominant hue -> desaturate toward their grey
    dh = np.abs(((h - ctx.dom_hue) + 180.0) % 360.0 - 180.0)
    second = _smooth(45.0, 75.0, dh) * (s > 0.15)
    grey_l = new_l[:, None]
    col = col + (grey_l - col) * (0.45 * second)[:, None]

    face_second = None
    if face and ctx.body_hist is not None:
        # irises / eye colours: hues that (almost) never occur on the body textures. Decided per
        # hue for the whole model, so every blink/mouth frame is treated identically.
        presence = ctx.body_hist[np.clip((h // 10).astype(int), 0, 35)]
        face_second = (1.0 - _smooth(0.04, 0.15, presence)) * _smooth(0.2, 0.35, s)
    w = _weights(s, v, ctx.grey_donor, ctx.ref_luma / 255.0, face, face_second, ctx.hi_v)
    out = rgb + (col - rgb) * w[:, None]
    res = np.concatenate([np.clip(np.rint(out), 0, 255), px[:, 3:]], 1).astype(np.uint8)
    return res.reshape(shape)


# ---------------------------------------------------------------- model / icon / name

def _sample(m: M.Model, body_only=False):
    """Area-weighted colour samples from every texture with data (CI through its palette).
    body_only: skip face-animation (clip) textures."""
    chunks = []
    for t in m.all_textures():
        if t.fmt in (3, 4):  # intensity formats carry no hue
            continue
        if body_only and "clip" in t.sources:
            continue
        chunks.append(m.get_tex(t).reshape(-1, 4))
    if not chunks and not body_only:
        for tl in m.all_tluts():
            chunks.append(m.get_tlut(tl))
    return np.concatenate(chunks) if chunks else np.zeros((1, 4), np.uint8)


def model_context(m: M.Model, rgb) -> Context:
    return analyse(_sample(m), rgb, _sample(m, body_only=True))


def face_tluts(m: M.Model):
    face_idx = {t.index for t in m.all_textures() if "clip" in t.sources}
    out = set()
    for _, _, ti, li, _ in m.materials:
        if ti in face_idx and 0 <= li < len(m.tlut_table) and m.tlut_table[li] is not None:
            out.add(m.tlut_table[li].off)
    return out


def recolor_model(m: M.Model, rgb) -> dict:
    """Recolour every texture, palette and non-neutral material tint of a decoded model in place.
    Returns a summary (counts and the analysis context)."""
    ctx = model_context(m, rgb)
    n_tex = n_pal = n_mat = n_skip = 0
    for t in m.all_textures():
        if t.fmt == 2:
            continue  # recoloured through palettes below
        if t.fmt in (3, 4):
            n_skip += 1  # IA/I: no colour of their own (tinted by the combiner)
            continue
        face = "clip" in t.sources
        m.put_tex(t, map_colors(m.get_tex(t), ctx, face=face))
        n_tex += 1
    faces = face_tluts(m)
    for tl in m.all_tluts():
        m.put_tlut(tl, map_colors(m.get_tlut(tl), ctx, face=tl.off in faces))
        n_pal += 1
    for geo_off, _, ti, li, rgba in m.materials:
        c = np.array([[rgba >> 24, (rgba >> 16) & 255, (rgba >> 8) & 255, rgba & 255]], np.uint8)
        h, s, v = _hsv(c[:, :3])
        if s[0] < 0.08:
            continue  # white / grey tint: leave
        n = map_colors(c, ctx)[0]
        m.raw[geo_off + 0xC:geo_off + 0x10] = bytes(int(x) for x in n)
        n_mat += 1
    return {"textures": n_tex, "palettes": n_pal, "material_tints": n_mat,
            "intensity_kept": n_skip, "ci_textures": sum(1 for t in m.all_textures() if t.fmt == 2),
            "runtime_textures": len(m.runtime_textures),
            "ctx": {"ref_luma": round(ctx.ref_luma, 1), "dom_hue": round(ctx.dom_hue),
                    "grey_donor": bool(ctx.grey_donor)}}


ICON_W = ICON_H = 40
ICON_TRANSPARENT = 0x7BDE


def recolor_icon(icon: bytes, ctx: Context) -> bytes:
    """40x40 RGBA16 icon: recolour opaque pixels, transparent pixels written as retail 0x7BDE."""
    v = np.frombuffer(icon, ">u2").copy()
    px = M.unpack5551(v)
    new = map_colors(px, ctx)
    out = np.frombuffer(M.pack5551(new), ">u2").copy()
    out[(v & 1) == 0] = v[(v & 1) == 0]  # keep transparent texels bit-exact
    return out.astype(">u2").tobytes()


NAME_MAX = 10  # longest retail species name ("CHARMANDER", "FERALIGATR"...)


def rebuild_name_table(rec: bytes, renames: dict) -> bytes:
    """String record: u32 count, count x u32 offsets (relative to record), NUL-terminated strings.
    renames: {string index: new name}. Strings are re-laid out in order; padded to 4 bytes like
    the retail record (0xFF fill to 16 bytes; identity rebuild is byte-exact, see tests)."""
    import struct
    n = struct.unpack_from(">I", rec, 0)[0]
    offs = struct.unpack_from(f">{n}I", rec, 4)
    strs = [rec[o:rec.index(b"\0", o)] for o in offs]
    for i, name in renames.items():
        b = name.upper().encode("ascii")
        if not 0 < len(b) <= NAME_MAX:
            raise ValueError(f"name {name!r} does not fit the {NAME_MAX}-character field")
        strs[i] = b
    head = 4 + 4 * n
    body = bytearray()
    new_offs = []
    for s in strs:
        new_offs.append(head + len(body))
        body += s + b"\0"
    out = struct.pack(f">I{n}I", n, *new_offs) + bytes(body)
    return out + b"\xff" * (-len(out) % 16)  # retail pads with 0xFF to 16
