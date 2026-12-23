"""Multi-colour looks: paint a donor model with a character's palette, keeping its shading.

A look (characters.yaml `look:`) is

    colors: [[r,g,b], ...]   target colours, main body first. The donor's own colour groups
                             (found by hue, largest area first) are given these in order; a donor
                             with more groups than colours reuses the last colour.
    groups: [i, i, ...]      optional: colour index per donor group, in group order, or -1 to keep
                             that group's original colour (see the preview's group swatches).
    neutral: [r,g,b]         optional: also paint the donor's unsaturated areas (cream bellies,
                             white or grey fur, steel) with this colour. Outlines, eye whites and
                             highlights brighter than the body stay as they are.
    textures: {index: i}     optional: paint one whole texture (index as in the preview sheet)
                             with colour i, or with an explicit [r,g,b], whatever its groups;
                             -1 leaves that texture exactly as the base model has it.
    default: i               optional: paint every texture that has no entry in textures with
                             colour i as a whole (re-skins a body completely, greys included;
                             outlines, eye whites and highlights in face frames stay).

Every colour is moved with the tier-A colour function (recolor.map_colors): the group's median
lightness lands on the target colour and darker folds / lighter highlights keep their relation
to it. Pixels between two groups blend smoothly. Alpha is never changed.
"""
import numpy as np

from . import model as M
from . import recolor as R

MIN_PEAK = 0.08    # a hue peak must hold this share of the largest peak to be its own group
MERGE_DEG = 35.0   # peaks closer than this are one group
SOFT_DEG = 18.0    # width of the blend between groups


def _hue_dist(a, b):
    return np.abs(((a - b) + 180.0) % 360.0 - 180.0)


def donor_groups(pixels: np.ndarray):
    """Colour groups of a donor: list of dicts (hue, share, ref_luma, rgb) sorted by area.
    pixels: (N,4) uint8 area-weighted samples."""
    p = pixels[pixels[:, 3] >= 128][:, :3]
    if len(p) == 0:
        return []
    h, s, v = R._hsv(p)
    chroma = (s > 0.22) & (v > 0.18)
    if chroma.sum() < 20:
        return []
    hist, edges = np.histogram(h[chroma], bins=72, range=(0, 360), weights=s[chroma])
    k = np.array([0.25, 0.5, 1.0, 0.5, 0.25])
    sm = sum(np.roll(hist, d) * w for d, w in zip(range(-2, 3), k))
    peaks = [i for i in range(72) if sm[i] > 0 and sm[i] >= sm[i - 1] and sm[i] >= sm[(i + 1) % 72]
             and sm[i] >= MIN_PEAK * sm.max()]
    centers = sorted(((edges[i] + 2.5, sm[i]) for i in peaks), key=lambda t: -t[1])
    merged = []
    for c, w in centers:
        if all(_hue_dist(c, m) > MERGE_DEG for m, _ in merged):
            merged.append((c, w))
    hues = np.array([c for c, _ in merged])
    hc = h[chroma]
    lum = p[chroma] @ R.LUMA
    near = np.argmin(_hue_dist(hc[:, None], hues[None, :]), 1)
    out = []
    for k_, hue in enumerate(hues):
        sel = near == k_
        if not sel.any():
            continue
        out.append({"hue": float(hue), "share": float(sel.mean()),
                    "ref_luma": float(np.median(lum[sel])),
                    "rgb": [int(x) for x in np.median(p[chroma][sel], 0)]})
    out.sort(key=lambda g: -g["share"])
    return out


class Painter:
    """Maps donor colours to the look. Built once per model, applied to every texture, palette,
    material tint and the icon."""

    def __init__(self, sample: np.ndarray, body_sample: np.ndarray, look: dict):
        self.colors = [np.asarray(c, np.float64) for c in look["colors"]]
        if not self.colors:
            raise ValueError("look.colors is empty")
        self.groups = donor_groups(sample)
        order = look.get("groups")
        n = len(self.colors)
        self.assign = [(order[k] if order and k < len(order) else min(k, n - 1))
                       for k in range(len(self.groups))]
        base = R.analyse(sample, self.colors[0], body_sample)
        self.base = base
        self.ctxs = []
        for g, ci in zip(self.groups, self.assign):
            if ci is None or ci < 0:
                self.ctxs.append(None)
                continue
            self.ctxs.append(R.Context(self.colors[ci], min(max(g["ref_luma"], 8.0), 247.0), g["hue"],
                                       False, base.body_hist, base.hi_v))
        if not self.groups:  # grey donor: everything is one group
            self.ctxs = [R.analyse(sample, self.colors[0], body_sample)]
        self.neutral = None
        if look.get("neutral") is not None:
            p = sample[sample[:, 3] >= 128][:, :3]
            h, s, v = R._hsv(p)
            sel = (s < 0.22) & (v > 0.25)
            ref = float(np.median(p[sel] @ R.LUMA)) if sel.any() else 160.0
            self.neutral = R.Context(np.asarray(look["neutral"], np.float64), min(max(ref, 8.0), 247.0),
                                     0.0, True, base.body_hist, min(base.hi_v, 0.97))

    def summary(self):
        return [{"hue": round(g["hue"]), "share": round(g["share"], 3), "donor_rgb": g["rgb"],
                 "colour": (None if a is None or a < 0 else a)} for g, a in zip(self.groups, self.assign)]

    def paint(self, rgba: np.ndarray, face=False, only: int | None = None) -> np.ndarray:
        shape = rgba.shape
        px = rgba.reshape(-1, 4)
        if only is not None:  # whole texture to one colour
            ctx = R.analyse(px, self.colors[only], None)
            ctx = R.Context(ctx.target, ctx.ref_luma, ctx.dom_hue, True, self.base.body_hist, 1.0)
            return R.map_colors(px, ctx, face=face).reshape(shape)
        h, s, v = R._hsv(px[:, :3].astype(np.float64))
        orig = px.astype(np.float64)
        if len(self.groups) == 0:
            out = R.map_colors(px, self.ctxs[0], face=face).astype(np.float64)
        else:
            hues = np.array([g["hue"] for g in self.groups])
            d = _hue_dist(h[:, None], hues[None, :])
            a = np.exp(-(d / SOFT_DEG) ** 2) + 1e-6 * (d == d.min(1, keepdims=True))
            a /= a.sum(1, keepdims=True)
            out = np.zeros_like(orig)
            for k, ctx in enumerate(self.ctxs):
                mk = orig if ctx is None else R.map_colors(px, ctx, face=face).astype(np.float64)
                out += a[:, k:k + 1] * mk
        if self.neutral is not None:
            c = R._smooth(0.10, 0.24, s)[:, None]
            nm = R.map_colors(px, self.neutral, face=face).astype(np.float64)
            out = out * c + nm * (1.0 - c)
        if face:  # eye whites, teeth and highlights in blink/mouth frames stay as they are
            keep = (R._smooth(0.80, 0.92, v) * (1.0 - R._smooth(0.10, 0.25, s)))[:, None]
            out = out * (1.0 - keep) + orig * keep
        out[:, 3] = orig[:, 3]
        return np.clip(np.rint(out), 0, 255).astype(np.uint8).reshape(shape)


def apply_look(m: M.Model, look: dict):
    """Paint a decoded model in place. Returns (summary, painter) - the painter also does the icon."""
    pt = Painter(R._sample(m), R._sample(m, body_only=True), look)
    over = {}
    for k, v in (look.get("textures") or {}).items():
        if isinstance(v, (list, tuple)):  # explicit colour: add it to the painter's colours
            pt.colors.append(np.asarray(v, np.float64))
            v = len(pt.colors) - 1
        over[int(k)] = int(v)
    dflt = look.get("default")
    faces = R.face_tluts(m)
    over_tluts = {}
    for _, _, ti, li, _ in m.materials:
        if ti in over and 0 <= li < len(m.tlut_table) and m.tlut_table[li] is not None:
            over_tluts[m.tlut_table[li].off] = over[ti]
        elif dflt is not None and 0 <= li < len(m.tlut_table) and m.tlut_table[li] is not None:
            over_tluts.setdefault(m.tlut_table[li].off, dflt)
    n_tex = n_pal = n_mat = 0
    for t in m.all_textures():
        if t.fmt in (2, 3, 4) or over.get(t.index) == -1:
            continue  # CI through palettes; IA/I carry no colour; -1 = keep
        m.put_tex(t, pt.paint(m.get_tex(t), face="clip" in t.sources, only=over.get(t.index, dflt)))
        n_tex += 1
    for tl in m.all_tluts():
        if over_tluts.get(tl.off) == -1:
            continue
        m.put_tlut(tl, pt.paint(m.get_tlut(tl), face=tl.off in faces, only=over_tluts.get(tl.off, dflt)))
        n_pal += 1
    for geo_off, _, ti, li, rgba in m.materials:
        c = np.array([[rgba >> 24, (rgba >> 16) & 255, (rgba >> 8) & 255, rgba & 255]], np.uint8)
        _, s, _ = R._hsv(c[:, :3])
        if s[0] < 0.08 and pt.neutral is None:
            continue
        n = pt.paint(c)[0]
        m.raw[geo_off + 0xC:geo_off + 0x10] = bytes(int(x) for x in n)
        n_mat += 1
    return {"textures": n_tex, "palettes": n_pal, "material_tints": n_mat,
            "groups": pt.summary()}, pt


def recolor_icon(icon: bytes, pt: Painter) -> bytes:
    v = np.frombuffer(icon, ">u2").copy()
    new = pt.paint(M.unpack5551(v))
    out = np.frombuffer(M.pack5551(new), ">u2").copy()
    out[(v & 1) == 0] = v[(v & 1) == 0]
    return out.astype(">u2").tobytes()
