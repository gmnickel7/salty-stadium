"""Overlay cut-out of a fighter: the model cut out of an in-game battle shot, as a transparent PNG
cropped to the model (data/models/<fighter key>.png, read by the overlay's NEXT FIGHT screen).

    python -m chars.cutout SHOT.png KEY [--data DIR]      one fighter
    python -m chars.cutout SHOTS_DIR [--data DIR]         every <key>.png in a folder

The shot is a send-out frame of the fighter on the 1P side (the HP box in the top-left corner is
left out). Needs `pip install "rembg[cpu]" scipy`; the first run downloads the isnet model (~170 MB).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "data"))
_SESSION = None


# The arena to take cut-out shots in: the stadium (24) has a plain floor behind the figure, no lamp
# posts or trees (the park, 28, leaves bits of them on heads). Lamps=True cleans park shots.
CUTOUT_ARENA = 24


def mask(im):
    """0..255 foreground mask of an RGB PIL image."""
    global _SESSION
    from rembg import new_session, remove
    if _SESSION is None:
        _SESSION = new_session("isnet-general-use")
    a = np.array(remove(im, session=_SESSION, only_mask=True))
    return a[..., 0] if a.ndim == 3 else a


def keep_model(a):
    """Keep the biggest blob (the model): drops the HP box and thin lamp posts behind the model."""
    from scipy import ndimage
    m = a > 128
    disk = np.hypot(*np.mgrid[-4:5, -4:5]) <= 4
    m = ndimage.binary_opening(m, structure=disk)
    lab, n = ndimage.label(m)
    if not n:
        return a
    sizes = ndimage.sum(np.ones_like(a), lab, range(1, n + 1))
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl[0].stop <= a.shape[0] * 0.3 and sl[1].stop <= a.shape[1] * 0.32:
            sizes[i] = 0                                  # the 1P HP box
    keep = ndimage.binary_dilation(lab == 1 + int(np.argmax(sizes)), structure=disk)
    return np.where(keep, a, 0).astype(np.uint8)


def clean_top(rgba, rows=16):
    """A lamp head just above the hair survives the opening: drop grey pixels at the very top."""
    from scipy import ndimage
    top = rgba[:rows, :, :3].astype(int)
    rgba[:rows, :, 3][(top.max(2) - top.min(2)) < 45] = 0
    lab, n = ndimage.label(rgba[..., 3] > 16)
    if n > 1:
        sizes = ndimage.sum(np.ones(lab.shape), lab, range(1, n + 1))
        keep = ndimage.binary_dilation(lab == 1 + int(np.argmax(sizes)), iterations=2)
        rgba[..., 3][~keep] = 0
    return rgba


def trim_bulb(rgba):
    """The arena's lamp bulb often sits right on top of the head in the send-out shot and joins the
    figure: a grey ball above a narrow neck. Cut it away (down to where the head widens)."""
    m = rgba[..., 3] > 16
    w = m.sum(1)
    if not w.any():
        return rgba
    first = int(np.argmax(w > 0))
    hw = w[first:first + 70].max()
    top = rgba[first:first + 10, :, :3].astype(int)
    tm = m[first:first + 10]
    grey = ((top.max(2) - top.min(2)) < 40) & (top.max(2) > 110) & tm
    if grey.sum() < 0.5 * max(tm.sum(), 1):
        return rgba
    r = first
    while r < first + 60 and w[r] < 0.55 * hw:
        r += 1
    rgba[:max(first, r - 4), :, 3] = 0
    return rgba


def trim_far_floor(rgba):
    """Shots are taken in the stadium arena (CUTOUT_ARENA), where the floor's dark navy centre circle
    sits right behind the head: drop navy pixels joined to the top of the figure."""
    from scipy import ndimage
    m = rgba[..., 3] > 16
    if not m.any():
        return rgba
    c = rgba[..., :3].astype(int)
    navy = m & (c[..., 2] - np.maximum(c[..., 0], c[..., 1]) > 25) & (c[..., 0] < 50)
    lab, n = ndimage.label(ndimage.binary_dilation(navy, iterations=1) & m)
    top = int(np.argmax(m.any(1)))
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl[0].start <= top + 3:
            rgba[..., 3][lab == i + 1] = 0
    return rgba


def cut(shot, out, pad=4, lamps=False):
    """Write the cut-out of `shot` to `out`; returns (width, height)."""
    from PIL import Image
    im = Image.open(shot).convert("RGB")
    a = keep_model(mask(im))
    rgba = np.dstack([np.array(im), a])
    if lamps:                    # the park arena's lamp posts stand behind the head
        rgba = trim_bulb(clean_top(rgba))
    rgba = trim_far_floor(rgba)
    ys, xs = np.nonzero(rgba[..., 3] > 16)
    if not len(ys):
        raise ValueError(f"no model found in {shot}")
    h, w = a.shape
    rgba = rgba[max(0, ys.min() - pad):min(h, ys.max() + pad + 1),
                max(0, xs.min() - pad):min(w, xs.max() + pad + 1)]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    Image.fromarray(rgba).save(out)
    return rgba.shape[1], rgba.shape[0]


def model_path(data, key):
    return os.path.join(data, "models", key.lower() + ".png")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m chars.cutout", description=__doc__.split("\n")[0])
    ap.add_argument("shot")
    ap.add_argument("key", nargs="?")
    ap.add_argument("--data", default=DATA)
    a = ap.parse_args(argv)
    if os.path.isdir(a.shot):
        jobs = [(os.path.join(a.shot, f), f[:-4]) for f in sorted(os.listdir(a.shot)) if f.endswith(".png")]
    elif a.key:
        jobs = [(a.shot, a.key)]
    else:
        ap.error("give KEY with a single shot")
    for shot, key in jobs:
        out = model_path(a.data, key)
        print(out, *cut(shot, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
