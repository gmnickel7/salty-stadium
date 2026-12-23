"""Build one real person's skin from their photos.

  python -m chars.likeness PHOTOS_DIR BASE_SPECIES OUT_DIR [--rom BASEROM] [--style JSON] [--cache FILE]

Combines the photos into one frontal portrait (portrait.py), wraps it round the base body's head
at the textures' own resolution (face.py) and writes OUT_DIR/tex_<index>.png (paint layers,
colours from the photos only), OUT_DIR/portrait.png (the portrait), OUT_DIR/colours.json (skin,
hair and outfit colours, photos used) and OUT_DIR/preview.png (painted head and textures next to
the photos) for checking. --style sets what the photos get wrong, e.g.
'{"lead": "02.jpg", "skip": ["07.jpg"], "hair_rgb": [60, 45, 35]}': the photo to trust most,
photos to leave out, colour overrides (hair_rgb, skin_rgb, outfit_rgb). The colours go into the character's
look in characters.yaml (see body_look()).
"""
import json
import os
import sys

import numpy as np

from . import face as F
from . import refs

EXTS = (".jpg", ".jpeg", ".png", ".webp")

# texture roles per base body, for the parts that are not the painted face
BODY_ROLES = {
    122: {"outfit": [0, 2, 1, 7], "skin": [3, 4, 6], "hair": [5, 8], "keep": []},       # Mr. Mime
}


def photos_in(d):
    return sorted(os.path.join(d, n) for n in os.listdir(d) if n.lower().endswith(EXTS))


def outfit_colour(photos, boxes, skin):
    """Main colour of the torso area under the face, across photos (not skin-like)."""
    import tempfile
    from PIL import Image
    d = tempfile.mkdtemp()
    tmp = []
    for p in photos:
        box = boxes.get(os.path.basename(p))
        if box is None:
            continue
        a = np.asarray(Image.open(p).convert("RGB"))
        H, W = a.shape[:2]
        x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        w, h = x1 - x0, y1 - y0
        ya, yb = int(y1 + 0.45 * h), int(min(H, y1 + 2.2 * h))
        xa, xb = int(max(0, x0 - 0.4 * w)), int(min(W, x1 + 0.4 * w))
        if yb - ya < h / 3 or xb - xa < w / 2:
            continue
        q = os.path.join(d, f"c{len(tmp)}.png")
        Image.fromarray(a[ya:yb, xa:xb]).save(q)
        tmp.append(q)
    if not tmp:
        return None, 0
    pal = refs.palette(tmp, k=5, min_pictures=max(1, len(tmp) // 3))
    for c in pal:
        if np.linalg.norm(np.array(c["rgb"]) - np.array(skin)) > 45:
            return c["rgb"], len(tmp)
    return (pal[0]["rgb"] if pal else None), len(tmp)


def load_model(rom_path, base):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from rombuild import load_base
    from . import archive as A, model as M, yay0
    rom = load_base(rom_path)
    arc = A.Archive.parse(rom, A.res_addr(rom, 6))
    return M.Model(yay0.unpack(arc.record(rom, base)), species=base)


def head_colours(po):
    """Skin and hair colour of a portrait: medians over the cheeks and over the body of the hair."""
    import cv2
    from . import landmarks as LM
    from . import portrait as PT
    cheek = np.zeros(po.head.shape, bool)
    r = int(0.12 * PT.PX)
    for i in LM.SKIN_PTS:
        x, y = np.int32(np.rint(PT.to_px(po.q[i])))
        cheek[y - r:y + r + 1, x - r:x + r + 1] = True
    skin = np.median(po.rgb[cheek], 0)
    core = cv2.erode((po.hair > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=PT.PX // 14).astype(bool)
    hair = None
    if core.sum() > 0.004 * core.size:
        px = po.rgb[core]
        own = np.abs(px - skin).max(1) > 45      # not skin showing through thin hair
        hair = np.median(px[own] if own.mean() > 0.3 else px, 0)
    return [int(v) for v in skin], (None if hair is None else [int(v) for v in hair])


def build(photo_dir, base, out_dir, rom_path, style=None, portrait=None):
    """portrait: a Portrait from an earlier run (skips reading the photos again)."""
    from PIL import Image
    from . import portrait as PT
    style = style or {}
    m = load_model(rom_path, base)
    photos = photos_in(photo_dir)
    po = portrait or PT.build(photos, lead=style.get("lead"), skip=style.get("skip", ()))
    F.prepare_head(m, base)
    layers = F.paint_layers(m, base, po)
    os.makedirs(out_dir, exist_ok=True)
    for n in os.listdir(out_dir):
        if n.startswith("tex_") or n == "features.json":
            os.remove(os.path.join(out_dir, n))
    for i, lay in layers.items():
        Image.fromarray(lay, "RGBA").save(os.path.join(out_dir, f"tex_{i}.png"))
    Image.fromarray(np.clip(po.filled, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, "portrait.png"))
    skin, hair = head_colours(po)
    # the crown of the painted scalp: what the back of the head shows
    crown = [int(v) for v in layers[F.FACE_BASES[base]["scalp"][0]][0, 0, :3]]
    rep = {"photos_used": po.used, "skin": style.get("skin_rgb") or skin, "hair": style.get("hair_rgb") or hair or crown,
           "crown": crown, "base": base, "style": style}
    outfit, n_out = outfit_colour(photos, po.boxes, rep["skin"])
    rep.update({"outfit": style.get("outfit_rgb") or outfit, "outfit_photos": n_out})
    with open(os.path.join(out_dir, "colours.json"), "w") as f:
        json.dump(rep, f, indent=1)
    preview(m, base, rep, layers, photos).save(os.path.join(out_dir, "preview.png"))
    return rep


def preview(m, base, rep, layers, photos, size=256):
    """Painted head (front and turned), the face textures at 4x, and three of the photos."""
    from PIL import Image
    from .look import apply_look
    apply_look(m, body_look(base, rep))
    F.apply_layers(m, layers, base)
    cfg = F.FACE_BASES[base]
    tiles = [Image.fromarray(F.head_preview(m, base, size, pitch=0.35)), Image.fromarray(F.head_preview(m, base, size, yaw=0.6, pitch=0.3))]
    tex = Image.new("RGB", (size, size), (30, 30, 34))
    y = 0
    for i in (cfg["eyes"][0], cfg["mouth"][0], cfg["scalp"][0]):
        t = Image.fromarray(layers[i][..., :3])
        k = max(1, min(size // t.width, (size // 3) // t.height))
        tex.paste(t.resize((t.width * k, t.height * k), Image.NEAREST), (0, y))
        y += t.height * k
    tiles.append(tex)
    for p in photos[:3]:
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size))
        tiles.append(im)
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 8 * len(tiles), size), (30, 30, 34))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 8
    return sheet


def body_look(base, rep):
    """characters.yaml look for the rest of the body from the measured colours."""
    roles = BODY_ROLES[base]
    skin = [int(v) for v in rep["skin"]]
    outfit = [int(v) for v in (rep.get("outfit") or [40, 40, 46])]
    tex = {i: outfit for i in roles["outfit"]}
    tex.update({i: skin for i in roles["skin"]})
    hair = [int(v) for v in rep.get("hair") or skin]
    tex.update({i: hair for i in roles.get("hair", [])})
    tex.update({i: -1 for i in roles["keep"]})
    return {"colors": [skin], "default": 0, "textures": tex}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="python -m chars.likeness")
    ap.add_argument("photos"); ap.add_argument("base", type=int); ap.add_argument("out")
    ap.add_argument("--rom", default=os.environ.get("BASEROM", "baserom.us.z64"))
    ap.add_argument("--style", default="{}", help="JSON: lead, skip, hair_rgb, skin_rgb, outfit_rgb")
    ap.add_argument("--cache", help="file to keep the portrait in between runs (skips reading the photos again)")
    a = ap.parse_args()
    import pickle
    po = None
    if a.cache and os.path.exists(a.cache):
        with open(a.cache, "rb") as fh:
            po = pickle.load(fh)
    if po is None:
        from . import portrait as PT
        st = json.loads(a.style)
        po = PT.build(photos_in(a.photos), lead=st.get("lead"), skip=st.get("skip", ()))
        if a.cache:
            with open(a.cache, "wb") as fh:
                pickle.dump(po, fh)
    print(json.dumps(build(a.photos, a.base, a.out, a.rom, json.loads(a.style), po)))
