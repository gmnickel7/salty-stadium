"""Reference pictures -> a character's colours.

  python -m chars.refs fetch "QUERY" OUTDIR [--n 12]     download free-licence pictures (Wikimedia Commons)
  python -m chars.refs batch QUERIES.txt OUTDIR          every line "NAME: search words" -> OUTDIR/NAME (fetch + palette)
  python -m chars.refs palette OUTDIR [--k 6]            colours found across the pictures -> OUTDIR/palette.json
                                                         and OUTDIR/palette.png (pictures + swatches)

Palette: each picture is shrunk, its background (the colour along its border) dropped, and the
rest pooled with every picture weighted equally. k-means in Lab finds the main colours; a colour
counts only if it shows up in several pictures (cross-reference), so one odd photo can't steer
the look. Output is ordered by share: the first colour is the body colour for look.colors.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

UA = "SaltyStadiumRefs/0.1 (reference colours for a hobby game mod)"
API = "https://commons.wikimedia.org/w/api.php"
EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def fetch(query, outdir, n=12, width=400):
    """Search Wikimedia Commons files for QUERY and save up to n thumbnails. Returns the paths."""
    os.makedirs(outdir, exist_ok=True)
    q = {"action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
         "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": n * 2, "prop": "imageinfo",
         "iiprop": "url|mime|extmetadata", "iiurlwidth": width}
    data = json.loads(_get(API + "?" + urllib.parse.urlencode(q)))
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    saved, credits = [], []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") not in ("image/jpeg", "image/png", "image/webp") or "thumburl" not in ii:
            continue
        ext = os.path.splitext(urllib.parse.urlparse(ii["thumburl"]).path)[1].lower() or ".jpg"
        path = os.path.join(outdir, f"ref_{len(saved) + 1:02d}{ext if ext in EXTS else '.jpg'}")
        with open(path, "wb") as f:
            f.write(_get(ii["thumburl"]))
        meta = ii.get("extmetadata", {})
        credits.append({"file": os.path.basename(path), "title": p.get("title"),
                        "page": ii.get("descriptionurl"),
                        "license": meta.get("LicenseShortName", {}).get("value")})
        saved.append(path)
        time.sleep(1.0)  # polite: one download a second
        if len(saved) >= n:
            break
    with open(os.path.join(outdir, "sources.json"), "w") as f:
        json.dump({"query": query, "files": credits}, f, indent=1)
    return saved


# ---------------------------------------------------------------- colour maths

def srgb_to_lab(rgb):
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _foreground(px):
    """px: (h,w,3) uint8 -> (N,3) pixels that are not the background (border colour)."""
    h, w, _ = px.shape
    border = np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]]).astype(np.float64)
    lab = srgb_to_lab(px.reshape(-1, 3))
    blab = srgb_to_lab(border)
    bg = np.median(blab, 0)
    spread = np.median(np.linalg.norm(blab - bg, axis=1))
    if spread < 12:  # plain backdrop (studio shot, cut-out): drop everything close to it
        keep = np.linalg.norm(lab - bg, axis=1) > 18
    else:            # busy photo: keep the centre, where the subject usually is
        yy, xx = np.mgrid[0:h, 0:w]
        keep = (((yy - h / 2) / (h * 0.35)) ** 2 + ((xx - w / 2) / (w * 0.35)) ** 2 < 1).reshape(-1)
    out = px.reshape(-1, 3)[keep]
    return out if len(out) > 50 else px.reshape(-1, 3)


def _kmeans(x, w, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), size=min(k, len(x)), replace=False, p=w / w.sum())]
    for _ in range(iters):
        lab = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), 1)
        for j in range(len(c)):
            m = lab == j
            if m.any():
                c[j] = np.average(x[m], axis=0, weights=w[m])
    return c, lab


def lab_to_srgb(lab):
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    m = np.linalg.inv(np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]))
    c = xyz @ m
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(np.rint(c * 255), 0, 255).astype(int)


def palette(images, k=6, min_pictures=2):
    """Main colours across pictures. Returns [{rgb, share, pictures}] by share (only colours seen in
    at least min_pictures pictures, or in every picture if there are fewer)."""
    from PIL import Image
    feats, weights, owner = [], [], []
    for i, p in enumerate(images):
        im = Image.open(p).convert("RGB")
        im.thumbnail((96, 96))
        fg = _foreground(np.asarray(im))
        feats.append(srgb_to_lab(fg))
        weights.append(np.full(len(fg), 1.0 / len(fg)))
        owner.append(np.full(len(fg), i))
    x, w, own = np.concatenate(feats), np.concatenate(weights), np.concatenate(owner)
    c, lab = _kmeans(x.copy(), w, k)
    # merge clusters that are near-identical (delta E < 10)
    groups = list(range(len(c)))
    for a in range(len(c)):
        for b in range(a):
            if np.linalg.norm(c[a] - c[b]) < 10:
                groups = [groups[b] if g == groups[a] else g for g in groups]
    lab = np.array(groups)[lab]
    need = min(min_pictures, len(images))
    out = []
    for g in sorted(set(groups)):
        m = lab == g
        share = float(w[m].sum() / w.sum())
        pics = int(sum((w[m & (own == i)].sum() * len(images)) > 0.05 for i in range(len(images))))
        if pics < need or share < 0.03:
            continue
        centre = np.average(x[m], axis=0, weights=w[m])
        out.append({"rgb": [int(v) for v in lab_to_srgb(centre)], "share": round(share, 3), "pictures": pics})
    out.sort(key=lambda d: -d["share"])
    return out


def palette_sheet(images, pal, path):
    from PIL import Image, ImageDraw
    th = []
    for p in images[:12]:
        im = Image.open(p).convert("RGB")
        im.thumbnail((120, 120))
        th.append(im)
    W = max(6, len(th)) * 124 + 8
    sheet = Image.new("RGB", (W, 124 + 70), (24, 24, 28))
    for i, im in enumerate(th):
        sheet.paste(im, (4 + 124 * i, 4))
    d = ImageDraw.Draw(sheet)
    x = 4
    for c in pal:
        wpx = max(40, int(c["share"] * (W - 8)))
        d.rectangle([x, 132, x + wpx - 4, 170], fill=tuple(c["rgb"]))
        d.text((x + 2, 174), f"{tuple(c['rgb'])} {int(c['share'] * 100)}% in {c['pictures']}", fill=(220, 220, 220))
        x += wpx
    sheet.save(path)


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m chars.refs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("query"); f.add_argument("outdir"); f.add_argument("--n", type=int, default=12)
    p = sub.add_parser("palette"); p.add_argument("outdir"); p.add_argument("--k", type=int, default=6)
    b = sub.add_parser("batch"); b.add_argument("queries"); b.add_argument("outdir"); b.add_argument("--n", type=int, default=12)
    a = ap.parse_args(argv)
    if a.cmd == "batch":
        for line in open(a.queries, encoding="utf-8"):
            if ":" not in line or line.lstrip().startswith("#"):
                continue
            name, query = (x.strip() for x in line.split(":", 1))
            d = os.path.join(a.outdir, name)
            if os.path.exists(os.path.join(d, "palette.json")):
                print(name, "already done"); continue
            try:
                imgs = fetch(query, d, a.n)
                pal = palette(imgs) if imgs else []
                with open(os.path.join(d, "palette.json"), "w") as fh:
                    json.dump(pal, fh, indent=1)
                if imgs:
                    palette_sheet(imgs, pal, os.path.join(d, "palette.png"))
                print(name, len(imgs), "pictures", [c["rgb"] for c in pal], flush=True)
            except Exception as e:  # one bad name must not stop the rest
                print(name, "FAILED", e, flush=True)
        return
    if a.cmd == "fetch":
        for path in fetch(a.query, a.outdir, a.n):
            print(path)
        return
    imgs = sorted(os.path.join(a.outdir, n) for n in os.listdir(a.outdir) if n.lower().endswith(EXTS))
    pal = palette(imgs, a.k)
    with open(os.path.join(a.outdir, "palette.json"), "w") as fh:
        json.dump(pal, fh, indent=1)
    palette_sheet(imgs, pal, os.path.join(a.outdir, "palette.png"))
    print(json.dumps(pal))


if __name__ == "__main__":
    main(sys.argv[1:])
