"""Offline texture contact sheets: per character, donor textures before (top) / after (bottom)
plus icon before/after. Five characters per sheet (the user's batch rule).

usage: python3 -m chars.preview [BASEROM] [ROSTER] [OUTDIR]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from . import model as M

SCALE = 2
GAP = 4
ROW_W = 1500


def _tex_images(m: M.Model):
    out = []
    for t in m.all_textures():
        im = m.get_tex(t)
        tag = "F" if "clip" in t.sources else ""
        out.append((im, f"{t.index}{tag}"))
    return out


def _checker(h, w):
    y, x = np.mgrid[0:h, 0:w]
    c = np.where(((x // 4) + (y // 4)) % 2, 70, 90).astype(np.uint8)
    return np.stack([c, c, c, np.full_like(c, 255)], -1)


def _composite(im):
    bg = _checker(*im.shape[:2]).astype(np.float32)
    a = im[..., 3:4].astype(np.float32) / 255
    rgb = im[..., :3] * a + bg[..., :3] * (1 - a)
    return Image.fromarray(np.concatenate([rgb, bg[..., 3:]], -1).astype(np.uint8))


def _strip(items, row_w):
    """Lay out images in wrapped rows; return list of (img, x, y) and total height."""
    x = y = 0
    rowh = 0
    placed = []
    for im, label in items:
        w, h = im.shape[1] * SCALE, im.shape[0] * SCALE
        if x + w > row_w and x > 0:
            x, y = 0, y + rowh + GAP + 10
            rowh = 0
        placed.append((im, label, x, y))
        x += w + GAP
        rowh = max(rowh, h)
    return placed, y + rowh + 10


def character_panel(name, donor, rgb, before, after, icon_b, icon_a, groups=None, colors=None):
    bi, ai = _tex_images(before), _tex_images(after)
    icb = M.decode_texture(icon_b, 0, 2, 40, 40)
    ica = M.decode_texture(icon_a, 0, 2, 40, 40)
    pb, hb = _strip([(icb, "icon")] + bi, ROW_W)
    pa, ha = _strip([(ica, "icon")] + ai, ROW_W)
    H = 22 + hb + 14 + ha + 8
    img = Image.new("RGB", (ROW_W + 20, H), (30, 30, 34))
    d = ImageDraw.Draw(img)
    x = 10
    for c in (colors or [rgb]):
        d.rectangle([x, 4, x + 16, 18], fill=tuple(int(v) for v in c))
        x += 20
    label = f"{name}  <- {donor}   (top: base model, bottom: painted; F = face-clip frame)"
    if groups:
        label += "   donor groups:"
    d.text((x + 6, 6), label, fill=(230, 230, 230))
    x += 12 + int(d.textlength(label))
    for k, g in enumerate(groups or []):
        d.rectangle([x, 4, x + 16, 18], fill=tuple(g["donor_rgb"]))
        tgt = "keep" if g["colour"] is None else f"c{g['colour']}"
        d.text((x + 20, 6), f"g{k}>{tgt}", fill=(200, 200, 200))
        x += 70
    for placed, y0 in ((pb, 22), (pa, 22 + hb + 14)):
        for im, label, x, y in placed:
            tile = _composite(im).resize((im.shape[1] * SCALE, im.shape[0] * SCALE), Image.NEAREST)
            img.paste(tile, (10 + x, y0 + y))
            d.text((10 + x, y0 + y + tile.height), label, fill=(160, 160, 160))
    d.line([0, 22 + hb + 6, ROW_W + 20, 22 + hb + 6], fill=(90, 90, 90))
    return img


def sheets(report, outdir, per_sheet=5):
    kept = report["_models"]
    chars = report["characters"]
    paths = []
    for k in range(0, len(chars), per_sheet):
        panels = []
        for c in chars[k:k + per_sheet]:
            b, a, ib, ia = kept[c["name"]]
            rgb = c.get("rgb") or [128, 128, 128]
            donor = c.get("base") or c["donor"]
            panels.append(character_panel(c["name"], donor, rgb, b, a, ib, ia,
                                          c.get("groups"), c.get("colors")))
        W = max(p.width for p in panels)
        H = sum(p.height for p in panels) + 6 * len(panels)
        sheet = Image.new("RGB", (W, H), (18, 18, 20))
        y = 0
        for p in panels:
            sheet.paste(p, (0, y))
            y += p.height + 6
        path = os.path.join(outdir, f"sheet_{k // per_sheet + 1:02d}_{chars[k]['name']}-{chars[min(k + per_sheet, len(chars)) - 1]['name']}.png")
        sheet.save(path)
        paths.append(path)
    return paths


def main(argv):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from rombuild import load_base
    from .apply import apply_characters, load_roster
    base = argv[1] if len(argv) > 1 else os.environ.get("BASEROM", "baserom.us.z64")
    roster = argv[2] if len(argv) > 2 else "data/characters.yaml"
    outdir = argv[3] if len(argv) > 3 else os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(outdir, exist_ok=True)
    rom = load_base(base)
    rep = apply_characters(rom, roster, keep_models=True)
    spec = {c["name"]: c for c in load_roster(roster)}
    for c in rep["characters"]:
        sc = spec[c["name"]]
        c["rgb"] = sc.get("rgb") or sc["look"]["colors"][0]
        c["colors"] = sc["look"]["colors"] if "look" in sc else None
    for p in sheets(rep, outdir):
        print(p)


if __name__ == "__main__":
    main(sys.argv)
