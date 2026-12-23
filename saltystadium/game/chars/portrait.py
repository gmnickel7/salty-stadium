"""One clean frontal portrait of a person from several photos.

Every usable photo goes through the face landmarker (landmarks.py). Its landmarks are turned to
a frontal view and the photo is warped triangle by triangle so that every landmark lands on the
person's median landmark position: all photos then show the same face in the same place, whatever
the head turn or expression was. Outside the landmarks (hair, ears, neck) the warp runs out into
a plain similarity. A person segmenter marks hair, skin and everything else, so the background
and clothes never reach the portrait. The photos are tone-matched on the skin and combined by
the median, which drops what only one photo has (a hat, a microphone, a hard shadow).

The portrait lives on a fixed canvas measured in eye distances: origin between the eyes, x to
the image right, y up. Portrait.sample(x, y) reads it there.
"""
import os
import urllib.request

import numpy as np

from . import landmarks as LM

SEG_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/"
           "float32/latest/selfie_multiclass_256x256.tflite")
SEG_MODEL = os.environ.get("SALTY_SEG_MODEL",
                           os.path.join(os.path.expanduser("~"), ".cache", "saltystadium",
                                        "selfie_multiclass_256x256.tflite"))

PX = 72                       # canvas pixels per eye distance
X0, X1, Y0, Y1 = -2.6, 2.6, -3.0, 3.0   # canvas extent in eye distances (y up)
W, H = int(round((X1 - X0) * PX)), int(round((Y1 - Y0) * PX))
HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = 1, 2, 3, 4, 5

# eye outline, image-left and image-right eye, outer corner to inner corner
EYE_UPPER_L, EYE_LOWER_L = [33, 246, 161, 160, 159, 158, 157, 173, 133], [33, 7, 163, 144, 145, 153, 154, 155, 133]
EYE_UPPER_R, EYE_LOWER_R = [263, 466, 388, 387, 386, 385, 384, 398, 362], [263, 249, 390, 373, 374, 380, 381, 382, 362]

LUM = np.array([0.299, 0.587, 0.114])
_segmenter = None


def _seg_path():
    if not os.path.exists(SEG_MODEL):
        os.makedirs(os.path.dirname(SEG_MODEL), exist_ok=True)
        urllib.request.urlretrieve(SEG_URL, SEG_MODEL)
    return SEG_MODEL


def segment(rgb):
    """-> (h, w, 6) class confidences: background, hair, body skin, face skin, clothes, other."""
    global _segmenter
    import mediapipe as mp
    if _segmenter is None:
        opts = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_seg_path()),
            output_confidence_masks=True, output_category_mask=False)
        _segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(opts)
    res = _segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return np.stack([np.squeeze(m.numpy_view()) for m in res.confidence_masks], -1).astype(np.float32)


def to_px(xy):
    """Canvas eye-distance coordinates -> canvas pixel coordinates."""
    xy = np.asarray(xy, np.float64)
    return np.stack([(xy[..., 0] - X0) * PX, (Y1 - xy[..., 1]) * PX], -1)


def frontal(P):
    """Landmarks (478, 3) in pixels -> dict: Q frontal 2D positions in eye distances (y up), the
    photo's eye midpoint, eye distance, in-image right/down directions, yaw and pitch (degrees)."""
    cl = (P[LM.EYE_OUT[0]] + P[LM.EYE_IN[0]]) / 2
    cr = (P[LM.EYE_OUT[1]] + P[LM.EYE_IN[1]]) / 2
    mid, ipd = (cl + cr) / 2, float(np.linalg.norm(cr - cl))
    right = (cr - cl) / ipd
    down = P[LM.CHIN] - P[LM.FOREHEAD]
    down = down - np.dot(down, right) * right
    down /= np.linalg.norm(down)
    Q = np.stack([(P - mid) @ right, -((P - mid) @ down)], 1) / ipd
    return {"Q": Q, "mid": mid[:2], "ipd": ipd, "right": right, "down": down,
            "yaw": float(np.degrees(np.arctan2(abs(right[2]), abs(right[0])))),
            "pitch": float(np.degrees(np.arctan2(abs(down[2]), abs(down[1]))))}


def _border_ring(step=0.65):
    xs = np.arange(X0, X1 + 1e-6, step)
    ys = np.arange(Y0, Y1 + 1e-6, step)
    pts = [(x, Y0) for x in xs] + [(x, Y1) for x in xs] + [(X0, y) for y in ys[1:-1]] + [(X1, y) for y in ys[1:-1]]
    return np.array(pts)


def _warp_maps(dst_px, src_px):
    """Piecewise-affine maps taking canvas pixels to photo pixels (dst/src: matching points)."""
    import cv2
    sub = cv2.Subdiv2D((-4, -4, W + 8, H + 8))
    index = {}
    for i, p in enumerate(dst_px):
        key = (float(np.float32(p[0])), float(np.float32(p[1])))
        if key in index:
            continue
        index[key] = i
        sub.insert(key)
    tri_img = np.full((H, W), -1, np.int32)
    mats = []
    for t in sub.getTriangleList():
        ids = [index.get((float(t[2 * k]), float(t[2 * k + 1]))) for k in range(3)]
        if None in ids:
            continue
        d = np.float32(dst_px[ids])
        s = np.float32(src_px[ids])
        e1, e2 = d[1] - d[0], d[2] - d[0]
        if abs(e1[0] * e2[1] - e1[1] * e2[0]) < 1e-3:
            continue
        cv2.fillConvexPoly(tri_img, np.int32(np.rint(d * 16)), len(mats), lineType=cv2.LINE_8, shift=4)
        mats.append(cv2.getAffineTransform(d, s))
    mats = np.array(mats, np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ok = tri_img >= 0
    A = mats[np.where(ok, tri_img, 0)]
    mx = A[..., 0, 0] * xx + A[..., 0, 1] * yy + A[..., 0, 2]
    my = A[..., 1, 0] * xx + A[..., 1, 1] * yy + A[..., 1, 2]
    mx[~ok] = -1e4
    my[~ok] = -1e4
    return mx, my


class Photo:
    """One photo: image, landmarks, frontal frame, class confidences."""

    def __init__(self, path, max_side=1100):
        from PIL import Image
        im = Image.open(path).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        self.path = path
        self.rgb = np.asarray(im)
        self.P = LM._detect(self.rgb)
        self.ok = False
        if self.P is None:
            return
        self.f = frontal(self.P)
        self.chroma = float(np.mean(self.rgb.max(2).astype(int) - self.rgb.min(2)))
        h, w = self.rgb.shape[:2]
        box = [self.P[:, 0].min(), self.P[:, 1].min(), self.P[:, 0].max(), self.P[:, 1].max()]
        inside = box[0] > 0 and box[1] > 0 and box[2] < w and box[3] < h
        self.ok = self.f["ipd"] >= 36 and inside
        self.box = [float(box[0] / w), float(box[1] / h), float(box[2] / w), float(box[3] / h)]
        # how much to trust it: frontal, large, coloured
        self.score = self.f["yaw"] + 0.6 * self.f["pitch"] + max(0.0, 110 - self.f["ipd"]) * 0.2

    def classes(self):
        """Class confidences for the square around the head, pasted into a full-size map."""
        h, w = self.rgb.shape[:2]
        c, r = self.f["mid"], 3.6 * self.f["ipd"]
        x0, y0 = int(max(0, c[0] - r)), int(max(0, c[1] - r))
        x1, y1 = int(min(w, c[0] + r)), int(min(h, c[1] + r))
        import cv2
        seg = segment(self.rgb[y0:y1, x0:x1])
        seg = cv2.resize(seg, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        out = np.zeros((h, w, seg.shape[2]), np.float32)
        out[..., 0] = 1
        out[y0:y1, x0:x1] = seg
        return out

    def to_canvas(self, target_q):
        """Warp to the canvas so the landmarks land on target_q (478, 2) eye-distance positions.
        -> (rgb float32, class confidences, valid mask)."""
        import cv2
        f = self.f
        n_face = 468
        ring = _border_ring()
        # where the canvas border lies in the photo: the frontal frame without depth
        ring_src = f["mid"] + f["ipd"] * (ring[:, :1] * f["right"][:2] - ring[:, 1:] * f["down"][:2])
        dst = np.concatenate([to_px(target_q[:n_face]), to_px(ring)])
        src = np.concatenate([self.P[:n_face, :2], ring_src])
        mx, my = _warp_maps(dst, src)
        rgb = cv2.remap(self.rgb.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cls = cv2.remap(self.classes(), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        h, w = self.rgb.shape[:2]
        valid = (mx >= 0) & (my >= 0) & (mx <= w - 1) & (my <= h - 1)
        return rgb, cls, valid


def _oval_mask(q):
    import cv2
    oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
            176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.int32(np.rint(to_px(q[oval])))], 1)
    return m.astype(bool)


def _weighted_median(stack, weight):
    """stack (n, H, W, c), weight (n, H, W) -> per-pixel weighted median (H, W, c)."""
    n = stack.shape[0]
    out = np.zeros(stack.shape[1:], np.float32)
    wsum = weight.sum(0)
    for c in range(stack.shape[-1]):
        v = stack[..., c]
        order = np.argsort(v, 0)
        vs = np.take_along_axis(v, order, 0)
        ws = np.take_along_axis(weight, order, 0)
        cum = np.cumsum(ws, 0)
        k = np.argmax(cum >= 0.5 * wsum[None], 0)
        k2 = np.minimum(k + 1, n - 1)
        a = np.take_along_axis(vs, k[None], 0)[0]
        b = np.take_along_axis(vs, k2[None], 0)[0]
        ca = np.take_along_axis(cum, k[None], 0)[0]
        # midway between the two central values when the weights split evenly
        out[..., c] = np.where(np.abs(ca - 0.5 * wsum) < 1e-6 * wsum, (a + b) / 2, a)
    return out


class Portrait:
    """rgb (H, W, 3) float, head (H, W) 0..1: part of the person's head (skin or hair),
    hair (H, W) 0..1, q: landmark positions (478, 2), filled: rgb with everything outside the
    head replaced by the nearest head colour."""

    def __init__(self, rgb, head, hair, q, used, boxes=None):
        self.rgb, self.head, self.hair, self.q, self.used = rgb, head, hair, q, used
        self.boxes = boxes or {}     # photo name -> face box (fractions of the photo)
        import cv2
        core = cv2.erode((head > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, PX // 12))
        self.filled = fill_outside(rgb, core.astype(bool), hair > 0.5, q)
        self._looks = {"open": self.filled}

    def sample(self, x, y, img=None):
        """Bilinear read at eye-distance positions (arrays). img: another canvas-sized array."""
        import cv2
        a = self.filled if img is None else img
        p = to_px(np.stack([np.asarray(x, np.float64), np.asarray(y, np.float64)], -1)).astype(np.float32)
        shape = p.shape[:-1]
        p = p.reshape(1, -1, 2)
        out = cv2.remap(a.astype(np.float32), p[..., 0] - 0.5, p[..., 1] - 0.5, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        return out.reshape(shape + a.shape[2:])

    def soft(self, img, sigma):
        """img blurred by sigma eye distances (for textures much coarser than the canvas)."""
        import cv2
        return cv2.GaussianBlur(img, (0, 0), sigma * PX) if sigma > 0 else img

    def look(self, eyes="open"):
        """The filled portrait with the eyes open, half shut or closed. The lids are painted from
        the skin around the eye, with a dark lash line where they meet."""
        if eyes in self._looks:
            return self._looks[eyes]
        import cv2
        img = np.clip(self.filled, 0, 255).astype(np.uint8)
        src = img.copy()
        q = self.q
        for upper, lower in (EYE_UPPER_L, EYE_LOWER_L), (EYE_UPPER_R, EYE_LOWER_R):
            up, lo = q[upper], q[lower]
            n = min(len(up), len(lo))
            up, lo = up[:n], lo[:n]
            drop = 1.0 if eyes == "closed" else 0.55
            edge = up + (lo - up) * drop                 # where the upper lid stops
            poly = np.concatenate([up + [0, 0.035], edge[::-1]])
            mask = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mask, [np.int32(np.rint(to_px(poly)))], 255)
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
            ring = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=max(2, PX // 12)) & ~mask
            ring_up = ring.copy()
            ring_up[int(to_px(q[upper].mean(0))[1]):] = 0   # skin above the eye, not the lashes below
            lid = np.median(src[ring_up > 0], 0) if (ring_up > 0).any() else np.median(src[ring > 0], 0)
            soft = cv2.GaussianBlur(mask, (0, 0), PX * 0.02)[..., None] / 255.0
            img = np.clip(img * (1 - soft) + lid * soft, 0, 255).astype(np.uint8)
            lash = np.clip(lid * 0.38, 0, 255)
            line = np.zeros((H, W), np.uint8)
            cv2.polylines(line, [np.int32(np.rint(to_px(edge) * 16))], False, 255, max(1, int(round(PX * 0.045))),
                          lineType=cv2.LINE_AA, shift=4)
            a = cv2.GaussianBlur(line, (0, 0), PX * 0.012)[..., None] / 255.0
            img = np.clip(img * (1 - a) + lash * a, 0, 255).astype(np.uint8)
        self._looks[eyes] = img.astype(np.float32)
        return self._looks[eyes]


def _nearest(rgb, inside):
    """(colour of the nearest pixel inside the mask, distance to it) for every pixel."""
    import cv2
    d, lab = cv2.distanceTransformWithLabels((~inside).astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(inside)
    lut = np.zeros((lab.max() + 1, 2), np.int64)
    lut[lab[ys, xs]] = np.stack([ys, xs], 1)
    near = lut[lab]
    return rgb[near[..., 0], near[..., 1]].astype(np.float32), d


def fill_outside(rgb, inside, hair=None, q=None, soften=5):
    """Every pixel outside the head mask gets a colour that suits the side of a head there:
    above the ear lobes the nearest hair (the sides and back of a head are hair; without hair,
    the nearest head colour), below them the shaded skin of the neck, so the jaw keeps its
    outline against what lies beside it. hair: hair mask, q: landmarks."""
    import cv2
    if not inside.any():
        return rgb.copy()
    out, d = _nearest(rgb, inside)
    if q is None:
        return out
    yy = (Y1 - (np.arange(H) + 0.5) / PX)[:, None]
    lobe, chin = float(q[[234, 454], 1].mean()) - 0.45, float(q[LM.CHIN, 1])
    oval = _oval_mask(q)
    if hair is not None:
        # the body of the hair, away from its outline (where the background shows through)
        core = cv2.erode((hair & inside).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, PX // 14))
        if core.sum() < 0.01 * inside.sum():
            core = (hair & inside).astype(np.uint8)
    if hair is not None and core.sum() > 0.01 * inside.sum():
        # a tone of the hair, not single strands
        wgt = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 0.1 * PX)
        tone = cv2.GaussianBlur(rgb * core[..., None], (0, 0), 0.1 * PX) / np.maximum(wgt, 1e-3)[..., None]
        hcol, hd = _nearest(tone, core.astype(bool))
        hcol = cv2.GaussianBlur(hcol, (0, 0), 2.0 * soften)
        # away from the head the person's overall hair colour takes over from the local tone
        # (thin hair at the temples lets the skin through)
        px = rgb[core.astype(bool)]
        skin = np.median(rgb[_oval_mask(q) & inside], 0)
        own = np.abs(px - skin).max(1) > 45          # hair that is not skin showing through
        overall = np.median(px[own] if own.mean() > 0.3 else px, 0)
        g = np.clip(0.35 + hd / (0.5 * PX), 0, 1)[..., None]
        hcol = hcol * (1 - g) + overall * g
        a = (np.clip(d / (0.06 * PX), 0, 1) * np.clip(1.6 - hd / (1.2 * PX), 0, 1))[..., None]
        out = out * (1 - a) + hcol * a
    blur = cv2.GaussianBlur(out, (0, 0), soften)
    far = np.clip(d / (2.0 * soften), 0, 1)[..., None]
    out = out * (1 - far) + blur * far
    neck = inside & ~oval & (yy < chin + 0.25)
    skin = np.median(rgb[oval & (np.abs(yy - (lobe - 0.1)) < 0.25)], 0)
    shade = np.median(rgb[neck], 0) if neck.sum() > 200 else skin * 0.7

    def lum(c):
        return float(c @ np.float32([0.299, 0.587, 0.114]))

    if lum(shade) > 0.8 * lum(skin) or np.abs(shade - skin * lum(shade) / max(lum(skin), 1)).max() > 40:
        shade = skin * 0.72       # a lit neck, or a collar taken for skin
    low = np.clip((lobe - yy) / 0.35, 0, 1)
    low = low * low * (3 - 2 * low)
    a = (low * np.clip(d / (0.08 * PX), 0, 1))[..., None]
    return out * (1 - a) + shade * a


def even_light(rgb, head, q, strength=0.75):
    """Take out one-sided lighting: the broad brightness of the face is made the same left and
    right (the mirror axis is the face's own centre line); fine detail is left as it is."""
    import cv2
    lum = rgb @ np.float32([0.299, 0.587, 0.114])
    w = cv2.GaussianBlur(head.astype(np.float32), (0, 0), 0.3 * PX) + 1e-3
    low = cv2.GaussianBlur(lum * head, (0, 0), 0.3 * PX) / w
    cx = int(round(to_px(np.array([0.0, 0.0]))[0]))
    mirror = np.zeros_like(low)
    xs = np.arange(W)
    src = 2 * cx - xs
    ok = (src >= 0) & (src < W)
    mirror[:, ok] = low[:, src[ok]]
    mirror[:, ~ok] = low[:, ~ok]
    target = 0.5 * (low + mirror)
    gain = np.clip(target / np.maximum(low, 1.0), 0.6, 1.6) ** strength
    return np.clip(rgb * gain[..., None], 0, 255)


def _off_colour(rgb):
    """Pixels whose colour no hair or skin has (strong blue, green, purple, pink): background
    or clothes that the segmenter let through."""
    import cv2
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    warm = (hue <= 28) | (hue >= 172)
    return (~warm) & (sat > 80) & (val > 50)


def build(paths, keep=7, lead=None, skip=()):
    """Photo paths -> Portrait. Uses the most frontal photos (up to `keep`). lead: file name of
    the photo to trust most (default: the most frontal large one); skip: file names to leave out."""
    photos = []
    for p in paths:
        if os.path.basename(p) in skip:
            continue
        try:
            ph = Photo(p)
        except OSError:
            continue
        if ph.ok:
            photos.append(ph)
    if not photos:
        raise ValueError("no usable face found in any photo")
    colour = [p for p in photos if p.chroma >= 12] or photos
    for p in colour:
        if lead and os.path.basename(p.path) == lead:
            p.score = -10.0
    colour.sort(key=lambda p: p.score)
    use = [p for p in colour if p.f["yaw"] < 30 and p.f["pitch"] < 28][:keep] or colour[:1]
    # the most frontal photo leads; a photo counts for less the more turned it is, so one good
    # frontal photo is not blurred by several turned ones
    trust = np.array([np.exp(-(p.score - use[0].score) / 5.0) for p in use])
    order = np.argsort(-trust)
    lead = trust[order][:max(1, int(np.searchsorted(np.cumsum(trust[order]), 0.5 * trust.sum())) + 1)]
    front = [use[i] for i in order[:len(lead)]]
    q = np.median(np.stack([p.f["Q"] for p in front]), 0)
    q[:, 0] -= (q[LM.EYE_OUT[0], 0] + q[LM.EYE_OUT[1], 0] + q[LM.EYE_IN[0], 0] + q[LM.EYE_IN[1], 0]) / 4
    oval = _oval_mask(q)
    cheek = np.zeros((H, W), bool)
    for i in LM.SKIN_PTS:
        x, y = np.int32(np.rint(to_px(q[i])))
        r = int(0.12 * PX)
        cheek[y - r:y + r + 1, x - r:x + r + 1] = True
    rgbs, clss, valids, tones = [], [], [], []
    for p in use:
        rgb, cls, valid = p.to_canvas(q)
        rgbs.append(rgb); clss.append(cls); valids.append(valid)
        tones.append(np.median(rgb[cheek & valid], 0) if (cheek & valid).any() else np.array([128.0] * 3))
    tone = np.median(np.array(tones), 0)
    weight = []
    for k, p in enumerate(use):
        # match the brightness of the skin; the colour only a little, so a photo's cast is
        # evened out without tinting grey hair
        g = float(tone @ LUM) / max(float(tones[k] @ LUM), 1.0)
        gain = np.clip(np.clip(tone / np.maximum(tones[k], 1), 0.92 * g, 1.08 * g), 0.6, 1.7)
        rgbs[k] = np.clip(rgbs[k] * gain, 0, 255)
        weight.append(valids[k].astype(np.float32) * float(trust[k]) + 1e-6)
    stack, weight = np.stack(rgbs), np.stack(weight)
    rgb = _weighted_median(stack, weight)
    cls = _weighted_median(np.stack(clss), weight)
    hair = cls[..., HAIR]
    head = np.clip(cls[..., HAIR] + cls[..., BODY_SKIN] + cls[..., FACE_SKIN] + 0.6 * cls[..., OTHER], 0, 1)
    head = np.maximum(head, oval.astype(np.float32))
    head[~np.any(np.stack(valids), 0)] = 0
    off = _off_colour(rgb) & ~oval
    head[off] = 0
    hair = np.where(off | oval, 0, hair)       # the face outline ends at the top of the forehead
    rgb = even_light(rgb, (head > 0.5).astype(np.float32), q)
    return Portrait(rgb, head, hair, q, [os.path.basename(p.path) for p in use],
                    {os.path.basename(p.path): p.box for p in photos})
