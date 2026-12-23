"""Put a real person's head onto a model's head: their photo portrait, wrapped round the head.

For each base body we know which textures are the eyes, mouth and scalp (FACE_BASES). The head
mesh (in the head joint's own space) gives, for every texel of those textures, the point of the
head it lands on. Each point is looked up in the person's frontal portrait (portrait.py): the
front of the head shows the portrait exactly as a camera in front of it would see it, and
towards the back the lookup slides outward past the head's outline, so the hair (or bare scalp)
at the outline carries on round the head. Every texel is the average of the portrait area it
covers, so the face is drawn once, at the texture's own resolution, and all head textures come
from the same picture: no patch, no border between face and head.

The retail scalp is a flat 4x4 texture, which cannot hold a hairline. prepare_head() gives the
scalp a full 64x32 texture: it takes the storage of one animation frame of the mouth (that frame
then shows the resting mouth), the scalp material loads it like a face texture, and the scalp
vertices get new texture coordinates (the scalp as seen from the front). The eye panel, which
in the retail model runs past the top of its texture, is fitted into it. The model keeps its
size; only data inside it changes.

The face textures are clamped, not tiled: outside their 0..w / 0..h range the edge texel repeats
across the rest of the polygon. Their edge rows and columns therefore take a smoothed colour.

The result is a paint layer per texture: {texture index: RGBA image}, alpha 255 where painted.
It holds only colours from the photos, never ROM pixels, so it can be stored (data/skins/NAME/)
and applied to the user's ROM at build time.
"""
import struct

import numpy as np

from . import mesh as ME
from . import model as M

# texture-table indices per base species: eyes and mouth (every animation frame; eye_frames says
# which eye frames are a half or full blink), scalp (texture over the top/back of the head, made
# scalp_size texels) and scalp_extra (other flat textures on the head joint, drawn with the scalp
# texture afterwards). spare: the mouth frame whose storage the scalp takes. How the portrait
# sits on the head: k model eye distances per human eye distance (the model's eyes are taken to be
# a quarter of the eye panel's width either side of its centre, eye_at of the way up it), eye_v
# height of the human eye line on the model,
# brow/crown: above portrait height `brow` the portrait is laid on at `crown` of its size,
# behind: how far (texture heights) scalp points facing fully backwards move past the top, fold the joints whose geometry is folded away (characters.yaml joint_scale).
FACE_BASES = {
    122: {"eyes": [14, 15, 16, 17, 18, 19], "mouth": [9, 10, 11, 12, 13], "scalp": [8], "scalp_extra": [5],
          "eye_frames": {15: "half", 16: "closed"}, "spare": 13, "scalp_size": (64, 32),
          "k": 1.08, "eye_v": 0.05, "eye_at": 0.4, "behind": 4.0, "brow": 0.5, "crown": 0.86,
          "fold": [42, 43, 44, 45, 47, 48, 49, 50]},   # joints of the hair horns: folded away  (Mr. Mime)
}


# ---------------------------------------------------------------- model side

def head_mesh(m: M.Model, cfg):
    """Triangles of the joints that draw the face textures, in local space."""
    me = ME.extract(m, local=True)
    face_tex = set(cfg["eyes"] + cfg["mouth"])
    joints = {j for j, t in zip(me.joint, me.tex) if t in face_tex}
    P, UV, TX, _, J = me.arrays()
    keep = np.isin(J, list(joints))
    return P[keep], UV[keep], TX[keep], J[keep], me, keep


class HeadFrame:
    """Eye midpoint, right/up/forward axes, eye distance and centre of a model head."""

    def __init__(self, m: M.Model, cfg):
        P, UV, TX, J, self.mesh, self.keep = head_mesh(m, cfg)
        self.P, self.UV, self.TX = P, UV, TX
        eye_tris = np.isin(TX, cfg["eyes"])
        if not eye_tris.any():
            raise ValueError("the model has no eye texture on its head")
        normals = np.cross(P[eye_tris, 1] - P[eye_tris, 0], P[eye_tris, 2] - P[eye_tris, 0])
        allp = P.reshape(-1, 3)
        self.centre = (allp.min(0) + allp.max(0)) / 2
        cen_eye = P[eye_tris].reshape(-1, 3).mean(0)
        fwd = normals.sum(0)
        if np.dot(fwd, cen_eye - self.centre) < 0:
            fwd = -fwd
        fwd /= np.linalg.norm(fwd)
        # up: from the mouth to the eyes; right = up x forward
        mouth_all = P[np.isin(TX, cfg["mouth"])].reshape(-1, 3)
        up = cen_eye - (mouth_all.mean(0) if len(mouth_all) else self.centre)
        up = up - np.dot(up, fwd) * fwd
        up /= np.linalg.norm(up)
        right = np.cross(up, fwd)
        self.right, self.up, self.fwd = right, up, fwd
        # eyes: the eye texture is a panel in front of the head. The eyes sit a quarter of its
        # width either side of its centre line, eye_at of the way up it
        pts = P[eye_tris].reshape(-1, 3)
        r, u_ = (pts - self.centre) @ right, (pts - self.centre) @ up
        A = np.c_[r, u_, np.ones(len(r))]
        coef, *_ = np.linalg.lstsq(A, pts, rcond=None)      # (right, up) -> point on the panel
        half = (r.max() - r.min()) / 4
        rc, uc = (r.max() + r.min()) / 2, u_.min() + cfg["eye_at"] * (u_.max() - u_.min())
        self.eye_l = np.array([rc - half, uc, 1.0]) @ coef
        self.eye_r = np.array([rc + half, uc, 1.0]) @ coef
        self.mid = (self.eye_l + self.eye_r) / 2
        self.dist = float(np.linalg.norm(self.eye_r - self.eye_l))
        if self.dist < 1e-6:
            raise ValueError("could not place two eyes on the model")
        self.radius = float(np.linalg.norm(allp - self.centre, axis=1).max())

    def plane(self, p):
        """Points (..., 3) -> (u, v): position seen from the front, in model eye distances."""
        d = np.asarray(p) - self.mid
        return d @ self.right / self.dist, d @ self.up / self.dist

    def facing(self, p):
        """How much a point of the head looks forward: 1 front, 0 side or top, -1 back."""
        d = np.asarray(p) - self.centre
        return (d @ self.fwd) / np.maximum(np.linalg.norm(d, axis=-1), 1e-9)

    def view_rotation(self):
        """Rows: right, up, forward (for mesh.render: looks at the face)."""
        return np.array([self.right, self.up, self.fwd])


def tile_clamp(m: M.Model):
    """Texture indices whose material clamps (does not tile) in s and t."""
    out = set()
    for _o, setup, ti, _li, _rgba in m.materials:
        p = setup
        while p is not None and p + 8 <= len(m.raw):
            w0, w1 = struct.unpack_from(">II", m.raw, p)
            if w0 >> 24 == 0xDF or p - setup > 0x80:
                break
            if w0 >> 24 == 0xF5 and (w1 >> 24) & 7 == 0 and (w1 >> 18) & 2 and (w1 >> 8) & 2:
                out.add(ti)
            p += 8
    return out


def _scalp_uv(hf: HeadFrame, cfg, pts, w, h):
    """Texture coordinates of scalp points: the head as seen from the front, fitted to the
    texture. Points that face backwards are moved up past the top edge, further the more they
    face back, so the back of the head repeats the top row (the crown) of the texture."""
    u, v = hf.plane(pts)
    f = hf.facing(pts)
    front = f > 0.1
    half = np.abs(u).max()
    lo, top = v[front].min(), v.max()
    behind = np.clip(0.1 - f, 0, None)
    s = (u + half) / (2 * half) * w
    t = (top - v) / (top - lo) * h - cfg["behind"] * h * behind
    return s, t


def prepare_head(m: M.Model, base: int):
    """Give the scalp a real texture (see the module text). Changes m in place; same size."""
    cfg = FACE_BASES[base]
    if m.tex_table_off is None:
        raise M.FormatError("model has no texture table")
    hf = HeadFrame(m, cfg)
    me = hf.mesh
    P, UV, TX, _, J = me.arrays()
    head = hf.keep
    scalp, spare, rest = cfg["scalp"][0], cfg["spare"], cfg["mouth"][0]
    w, h = cfg["scalp_size"]
    ts, tr, t0 = m.tex_table[spare], m.tex_table[rest], m.tex_table[scalp]
    if (t0.w, t0.h) == (w, h):
        return   # already done
    if ts.nbytes < w * h * M.BPP[t0.siz] // 8 or (ts.fmt, ts.siz) != (t0.fmt, t0.siz):
        raise M.FormatError("spare frame cannot hold the scalp texture")
    tt = m.tex_table_off

    def entry(i):
        return tt + 12 * i

    # the spare frame shows the resting mouth; its storage becomes the scalp
    spare_ptr = m.raw[entry(spare) + 8:entry(spare) + 12]
    m.raw[entry(spare) + 8:entry(spare) + 12] = m.raw[entry(rest) + 8:entry(rest) + 12]
    m.raw[entry(scalp) + 8:entry(scalp) + 12] = spare_ptr
    struct.pack_into(">hH", m.raw, entry(scalp) + 2, w, h)
    # scalp materials on the head: load like a face texture of the same size
    face_setup = next(m.raw[o + 4:o + 8] for o, _s, ti, _l, _c in m.materials if ti == rest)
    kinds = set(cfg["scalp"] + cfg["scalp_extra"])
    tris = [k for k in np.nonzero(head)[0] if int(TX[k]) in kinds]
    for o in {me.mat[k] for k in tris}:
        m.raw[o + 4:o + 8] = face_setup
        struct.pack_into(">h", m.raw, o + 8, scalp)
    # the eye panel runs past the top of its texture (the top row repeats up the forehead):
    # fit the whole panel into the texture, so the forehead is painted too
    eyes = set(cfg["eyes"])
    te = m.tex_table[cfg["eyes"][0]]
    ek = [k for k in np.nonzero(head)[0] if int(TX[k]) in eyes]
    euv = np.array([uv for k in ek for uv in UV[k]])
    lo_, hi_ = euv.min(0), euv.max(0)
    for k in ek:
        for (off, _j), uv in zip(me.vtx[k], UV[k]):
            st = (uv - lo_) / (hi_ - lo_) * (te.w, te.h)
            struct.pack_into(">hh", m.raw, off + 8, int(round(st[0] * 32)), int(round(st[1] * 32)))
    # new texture coordinates: the front view of the scalp fills the texture; what lies behind
    # falls outside and repeats the edge
    offs, pts = [], []
    for k in tris:
        for (off, _j), p in zip(me.vtx[k], P[k]):
            offs.append(off); pts.append(p)
    pts = np.array(pts)
    s, t = _scalp_uv(hf, cfg, pts, w, h)
    for off, ss, tt_ in zip(offs, s, t):
        struct.pack_into(">hh", m.raw, off + 8, int(np.clip(round(ss * 32), -32000, 32000)),
                         int(np.clip(round(tt_ * 32), -32000, 32000)))
    m.__init__(bytes(m.raw), m.species)


# ---------------------------------------------------------------- painting

def texel_points(P, UV, TX, tex: M.Texture, index: int, sub=3):
    """Sub-texel sample points of texture `index` that lie on the mesh.
    -> (ty, tx, points (n, 3)): texel row/column and the point of the head under each sample."""
    w, h = tex.w, tex.h
    off = (np.arange(sub) + 0.5) / sub
    rows, cols, out = [], [], []
    for k in np.nonzero(TX == index)[0]:
        uv = UV[k]
        d = (uv[1, 0] - uv[0, 0]) * (uv[2, 1] - uv[0, 1]) - (uv[2, 0] - uv[0, 0]) * (uv[1, 1] - uv[0, 1])
        if abs(d) < 1e-9:
            continue
        x0, x1 = max(0, int(np.floor(uv[:, 0].min()))), min(w - 1, int(np.ceil(uv[:, 0].max())))
        y0, y1 = max(0, int(np.floor(uv[:, 1].min()))), min(h - 1, int(np.ceil(uv[:, 1].max())))
        if x0 > x1 or y0 > y1:
            continue
        xs = (np.arange(x0, x1 + 1)[:, None] + off[None]).ravel()
        ys = (np.arange(y0, y1 + 1)[:, None] + off[None]).ravel()
        X, Y = np.meshgrid(xs, ys)
        b1 = ((X - uv[0, 0]) * (uv[2, 1] - uv[0, 1]) - (uv[2, 0] - uv[0, 0]) * (Y - uv[0, 1])) / d
        b2 = ((uv[1, 0] - uv[0, 0]) * (Y - uv[0, 1]) - (X - uv[0, 0]) * (uv[1, 1] - uv[0, 1])) / d
        b0 = 1 - b1 - b2
        ok = (b0 >= -0.02) & (b1 >= -0.02) & (b2 >= -0.02)
        if not ok.any():
            continue
        out.append(b0[ok][:, None] * P[k, 0] + b1[ok][:, None] * P[k, 1] + b2[ok][:, None] * P[k, 2])
        rows.append(np.floor(Y[ok])); cols.append(np.floor(X[ok]))
    if not out:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    return np.concatenate(rows).astype(int), np.concatenate(cols).astype(int), np.concatenate(out)


def portrait_xy(hf: HeadFrame, cfg, pts):
    """Head points -> portrait positions (eye distances). In front: what a camera in front sees.
    Behind: the same direction, pushed out past the outline, further the more it faces back."""
    u, v = hf.plane(pts)
    x, y = u / cfg["k"], (v - cfg["eye_v"]) / cfg["k"]
    # the game looks down on the head, which draws the forehead and crown out: above the
    # brows the portrait is laid on a little tighter to make up for it
    y = np.where(y > cfg["brow"], cfg["brow"] + (y - cfg["brow"]) / cfg["crown"], y)
    f = hf.facing(pts)
    back = np.clip((0.1 - f) / 0.6, 0, 1)
    back = back * back * (3 - 2 * back)
    cu, cv = hf.plane(hf.centre)
    cx, cy = cu / cfg["k"], (cv - cfg["eye_v"]) / cfg["k"]
    cy = np.where(cy > cfg["brow"], cfg["brow"] + (cy - cfg["brow"]) / cfg["crown"], cy)
    s = 1 + 0.8 * back
    return cx + (x - cx) * s, cy + (y - cy) * s


def _crisp(img, amount=0.9):
    """Bring the small features back out after averaging down (unsharp mask, one texel wide)."""
    a = img[..., :3].astype(np.float64)
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 4 * a
            + 0.5 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])) / 10
    out = img.copy()
    out[..., :3] = np.clip(np.rint(a + amount * (a - blur)), 0, 255)
    return out


def _average(ty, tx, col, w, h):
    acc = np.zeros((h, w, 3)); cnt = np.zeros((h, w))
    np.add.at(acc, (ty, tx), col); np.add.at(cnt, (ty, tx), 1)
    out = np.zeros((h, w, 4), np.uint8)
    have = cnt > 0
    out[have, :3] = np.clip(np.rint(acc[have] / cnt[have][:, None]), 0, 255)
    out[have, 3] = 255
    _fill_unpainted(out)
    return out


def _smooth_edges(img, used, reach=2):
    """Edge texels repeat over the rest of the polygon: take the detail out of them, along the
    edge, where the polygon runs past that edge (`used`: top, bottom, left, right)."""
    out = img.astype(np.float64)
    k = np.array([reach + 1 - abs(i) for i in range(-reach, reach + 1)], np.float64)
    k /= k.sum()

    def blur(line):
        pad = np.concatenate([line[:1].repeat(reach, 0), line, line[-1:].repeat(reach, 0)])
        return sum(k[i] * pad[i:i + len(line)] for i in range(2 * reach + 1))

    top, bottom, left, right = used
    if top:
        out[0, :, :3] = blur(0.5 * (out[0, :, :3] + out[1, :, :3]))
    if bottom:
        out[-1, :, :3] = blur(0.5 * (out[-1, :, :3] + out[-2, :, :3]))
    if left:
        out[:, 0, :3] = blur(0.5 * (out[:, 0, :3] + out[:, 1, :3]))
    if right:
        out[:, -1, :3] = blur(0.5 * (out[:, -1, :3] + out[:, -2, :3]))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def game_palette(layers, colours=48):
    """The game's textures use few colours. Reduce all layers together to one small palette
    (no dither), so flat areas are flat and every head texture shares the same tones."""
    from PIL import Image
    keys = list(layers)
    px = np.concatenate([layers[k][..., :3].reshape(-1, 3) for k in keys])
    im = Image.fromarray(px.reshape(1, -1, 3), "RGB")
    q = im.quantize(colors=colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE, kmeans=2)
    new = np.asarray(q.convert("RGB")).reshape(-1, 3)
    n = 0
    for k in keys:
        lay = layers[k]
        c = lay.shape[0] * lay.shape[1]
        lay[..., :3] = new[n:n + c].reshape(lay.shape[0], lay.shape[1], 3)
        n += c


def paint_layers(m: M.Model, base: int, portrait, colours=48):
    """portrait: portrait.Portrait. m must have been through prepare_head().
    Returns {tex index: RGBA} for every head texture."""
    cfg = FACE_BASES[base]
    hf = HeadFrame(m, cfg)
    looks = {"open": portrait.look("open")}
    for st in set(cfg["eye_frames"].values()):
        looks[st] = portrait.look(st)
    layers = {}

    done = {}
    for f in cfg["eyes"]:
        st = cfg["eye_frames"].get(f, "open")
        if st not in done:   # every frame is drawn through the first frame's polygons
            done[st] = paint_as(m, hf, cfg, cfg["eyes"][0], looks[st], portrait)
        layers[f] = done[st]
    spare = cfg["spare"]
    mouth = paint_as(m, hf, cfg, cfg["mouth"][0], looks["open"], portrait)
    for f in cfg["mouth"]:
        if f != spare:
            layers[f] = mouth
    for i in cfg["scalp"]:
        lay = paint_as(m, hf, cfg, i, portrait.soft(looks["open"], 0.04), portrait, reach=6, crisp=False)
        # the top row is the crown and repeats down the whole back of the head: one even tone
        crown = lay[:2, :, :3].reshape(-1, 3).astype(np.float64)
        tone = np.median(crown, 0)
        lay[0, :, :3] = np.rint(tone)
        lay[1, :, :3] = np.rint(0.5 * tone + 0.5 * lay[1, :, :3])
        layers[i] = lay
    out = {k: v.copy() for k, v in layers.items()}
    game_palette(out, colours)
    return out


def paint_as(m, hf, cfg, index, canvas, portrait, reach=2, crisp=True):
    """One face texture from a portrait canvas, through the polygons of texture `index`."""
    t = m.tex_table[index]
    ty, tx, pts = texel_points(hf.P, hf.UV, hf.TX, t, index)
    x, y = portrait_xy(hf, cfg, pts)
    col = portrait.sample(x, y, canvas)
    img = _average(ty, tx, col, t.w, t.h)
    uv = hf.UV[hf.TX == index].reshape(-1, 2)
    used = (uv[:, 1].min() < -0.5, uv[:, 1].max() > t.h + 0.5, uv[:, 0].min() < -0.5, uv[:, 0].max() > t.w + 0.5)
    return _smooth_edges(_crisp(img) if crisp else img, used, reach)


def _fill_unpainted(out, rounds=64):
    """Texels no triangle samples still show when the GPU filters: give them the nearest paint."""
    have = out[..., 3] > 0
    if not have.any():
        return
    col = out[..., :3].astype(np.float64)
    for _ in range(rounds):
        if have.all():
            break
        acc = np.zeros_like(col); n = np.zeros(have.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            h = np.roll(have, (dy, dx), (0, 1)); c = np.roll(col, (dy, dx), (0, 1))
            acc += c * h[..., None]; n += h
        new = (~have) & (n > 0)
        col[new] = acc[new] / n[new][:, None]
        have = have | new
    out[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    out[..., 3] = np.where(have, 255, 0)


def apply_layers(m: M.Model, layers: dict, base: int | None = None):
    """Write paint layers over the model's textures (alpha 255 = paint, 0 = keep). base: the
    model's base species; when a layer has the prepared scalp's size the head is prepared first."""
    if base in FACE_BASES and any(m.tex_table[i] is not None and lay.shape[:2] != (m.tex_table[i].h, m.tex_table[i].w)
                                  for i, lay in layers.items()):
        prepare_head(m, base)
    for i, lay in layers.items():
        t = m.tex_table[i]
        if lay.shape[:2] != (t.h, t.w):
            raise ValueError(f"face layer {i} is {lay.shape[1]}x{lay.shape[0]}, texture is {t.w}x{t.h}")
        cur = m.get_tex(t)
        a = lay[..., 3:4].astype(np.float64) / 255
        new = cur.astype(np.float64)
        new[..., :3] = lay[..., :3] * a + new[..., :3] * (1 - a)
        new[..., 3] = np.where(lay[..., 3] > 0, 255, cur[..., 3])
        m.put_tex(t, np.clip(np.rint(new), 0, 255).astype(np.uint8))


def head_preview(m: M.Model, base: int, size=256, yaw=0.0, pitch=0.0):
    cfg = FACE_BASES[base]
    hf = HeadFrame(m, cfg)
    me = hf.mesh
    sub = ME.Mesh()
    for k in np.nonzero(hf.keep)[0]:
        sub.pos.append(me.pos[k]); sub.uv.append(me.uv[k]); sub.tex.append(me.tex[k])
        sub.tlut.append(me.tlut[k]); sub.joint.append(me.joint[k]); sub.shade.append(me.shade[k])
    rot = hf.view_rotation()
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    rot = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ rot
    return ME.render(m, sub, size, rot=rot, clamp=tile_clamp(m), smooth=True, facet=0.2)
