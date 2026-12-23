"""Bind-pose mesh of a Pokemon model: triangles with world positions, UVs, joint and texture.

Walks the geo layout (0x05/0x06 matrix push/pop, 0x1C scale, 0x1D joints, 0x23 materials,
0x1E/0x22 display lists) and the F3DEX2 display lists (G_VTX, G_TRI1, G_TRI2, G_DL). Vertices are
transformed by the matrix current when they are loaded, so skinned lists that reuse vertices
loaded under another joint come out right.

Used to (1) render previews of a painted model and (2) find, for every texel of a texture, the
point of the body it lands on, so pictures can be projected onto the model.
"""
import struct
from dataclasses import dataclass, field

import numpy as np

from . import model as M


@dataclass
class Mesh:
    pos: list = field(default_factory=list)     # (3,3) world positions per triangle
    uv: list = field(default_factory=list)      # (3,2) texel coordinates per triangle
    tex: list = field(default_factory=list)     # texture-table index (-1 none)
    tlut: list = field(default_factory=list)    # TLUT-table index (-1 none)
    joint: list = field(default_factory=list)   # joint index of the list that drew it
    shade: list = field(default_factory=list)   # (3,4) vertex colour/normal bytes
    vtx: list = field(default_factory=list)     # 3 x (offset of the vertex record, joint it was loaded under)
    mat: list = field(default_factory=list)     # geo offset of the material command that set the texture

    def arrays(self):
        return (np.array(self.pos, np.float64).reshape(-1, 3, 3), np.array(self.uv, np.float64).reshape(-1, 3, 2),
                np.array(self.tex), np.array(self.tlut), np.array(self.joint))


def _rot(rx, ry, rz):
    a = [v * 2 * np.pi / 65536.0 for v in (rx, ry, rz)]
    cx, sx, cy, sy, cz, sz = np.cos(a[0]), np.sin(a[0]), np.cos(a[1]), np.sin(a[1]), np.cos(a[2]), np.sin(a[2])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def extract(m: M.Model, local: bool = False) -> Mesh:
    """local=True: vertices stay in their own joint's space (no hierarchy)."""
    mesh = Mesh()
    raw = m.raw
    vbuf = [None] * 64
    state = {"tex": -1, "tlut": -1, "joint": -1, "mat": -1}

    def dl(o, mat, depth=0):
        for _ in range(20000):
            if o + 8 > len(raw) or depth > 8:
                return
            w0, w1 = struct.unpack_from(">II", raw, o)
            op = w0 >> 24
            if op == 0x01:
                n = (w0 >> 12) & 0xFF
                end = (w0 >> 1) & 0x7F
                src = m.ptr(o + 4)
                if src is not None:
                    for k in range(n):
                        x, y, z, _f, s, t = struct.unpack_from(">hhhHhh", raw, src + 16 * k)
                        p = np.array([x, y, z, 1.0]) if local else mat @ np.array([x, y, z, 1.0])
                        vbuf[end - n + k] = (p[:3], (s / 32.0, t / 32.0), bytes(raw[src + 16 * k + 12:src + 16 * k + 16]),
                                             (src + 16 * k, state["joint"]))
            elif op in (0x05, 0x06):
                tris = [((w0 >> 16) & 0xFF, (w0 >> 8) & 0xFF, w0 & 0xFF)]
                if op == 0x06:
                    tris.append(((w1 >> 16) & 0xFF, (w1 >> 8) & 0xFF, w1 & 0xFF))
                for t in tris:
                    vs = [vbuf[i // 2] for i in t]
                    if any(v is None for v in vs):
                        continue
                    mesh.pos.append([v[0] for v in vs])
                    mesh.uv.append([v[1] for v in vs])
                    mesh.shade.append([v[2] for v in vs])
                    mesh.vtx.append([v[3] for v in vs])
                    mesh.tex.append(state["tex"]); mesh.tlut.append(state["tlut"]); mesh.joint.append(state["joint"])
                    mesh.mat.append(state["mat"])
            elif op == 0xDE:
                t = m.ptr(o + 4)
                if t is not None:
                    dl(t, mat, depth + 1)
                if (w0 >> 16) & 0xFF:
                    return
            elif op == 0xDF:
                return
            o += 8

    def geo(o, mat, stack, depth=0):
        cur = mat
        for _ in range(100000):
            op = raw[o]
            size = M.GEO_SIZE.get(op)
            if size is None or depth > 32:
                return cur
            if op in (0x00, 0x03):
                t = m.ptr(o + 4)
                if t is not None:
                    cur = geo(t, cur, stack, depth + 1)
            elif op == 0x02:
                t = m.ptr(o + 4)
                if t is not None:
                    return geo(t, cur, stack, depth + 1)
                return cur
            elif op in (0x01, 0x04):
                return cur
            elif op == 0x05:
                stack.append(cur)
            elif op == 0x06:
                if stack:
                    cur = stack.pop()
            elif op == 0x1C:
                sx, sy, sz = struct.unpack_from(">iii", raw, o + 4)
                cur = cur @ np.diag([sx / 65536.0, sy / 65536.0, sz / 65536.0, 1.0])
            elif op == 0x1D:
                j = raw[o + 1]
                tx, ty, tz, rx, ry, rz = struct.unpack_from(">hhhhhh", raw, o + 4)
                sx, sy, sz = struct.unpack_from(">iii", raw, o + 0x10)
                L = np.eye(4)
                L[:3, :3] = _rot(rx, ry, rz) @ np.diag([sx / 65536.0, sy / 65536.0, sz / 65536.0])
                L[:3, 3] = (tx, ty, tz)
                cur = cur @ L
                state["joint"] = j
            elif op == 0x23:
                state["tex"], state["tlut"], state["mat"] = m.s16(o + 8), m.s16(o + 0xA), o
            elif op in (0x1E, 0x22, 0x20, 0x21):
                k = {0x1E: 4, 0x22: 4, 0x20: 0x10, 0x21: 0xC}[op]
                t = m.ptr(o + k)
                if t is not None:
                    dl(t, cur)
            o += size
        return cur

    roots = m.ptr(m.desc + 8)
    if roots is not None:
        g = m.ptr(roots)
        if g is not None:
            geo(g, np.eye(4), [])
    return mesh


# ---------------------------------------------------------------- software render

def textures_rgba(m: M.Model):
    """texture-table index -> RGBA array (CI decoded with the paired TLUT, else the first)."""
    out = {}
    for i, t in enumerate(m.tex_table):
        if t is None:
            continue
        try:
            out[i] = m.get_tex(t)
        except Exception:
            pass
    return out


def render(m: M.Model, mesh: Mesh, size=256, yaw=0.0, pitch=0.0, bg=(40, 40, 46), tex_cache=None, rot=None,
           clamp=(), smooth=False, facet=0.45):
    """Orthographic textured render (no lighting beyond a soft normal shade). Returns HxWx3 uint8.
    clamp: texture indices that clamp at their edges (the rest tile). smooth: bilinear filter."""
    P, UV, TX, TL, _ = mesh.arrays()
    if len(P) == 0:
        return np.full((size, size, 3), bg, np.uint8)
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = rot if rot is not None else np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    V = P @ R.T
    lo, hi = V.reshape(-1, 3).min(0), V.reshape(-1, 3).max(0)
    scale = (size - 16) / max(hi[0] - lo[0], hi[1] - lo[1], 1e-6)
    cx = (lo[0] + hi[0]) / 2
    cyy = (lo[1] + hi[1]) / 2
    sx = (V[..., 0] - cx) * scale + size / 2
    syy = size / 2 - (V[..., 1] - cyy) * scale
    z = V[..., 2]
    img = np.zeros((size, size, 3), np.float64) + np.array(bg)
    zb = np.full((size, size), -np.inf)
    texs = tex_cache if tex_cache is not None else textures_rgba(m)
    for k in range(len(P)):
        x0, y0 = sx[k], syy[k]
        minx, maxx = int(max(0, np.floor(x0.min()))), int(min(size - 1, np.ceil(x0.max())))
        miny, maxy = int(max(0, np.floor(y0.min()))), int(min(size - 1, np.ceil(y0.max())))
        if minx > maxx or miny > maxy:
            continue
        d = (x0[1] - x0[0]) * (y0[2] - y0[0]) - (x0[2] - x0[0]) * (y0[1] - y0[0])
        if abs(d) < 1e-9:
            continue
        yy, xx = np.mgrid[miny:maxy + 1, minx:maxx + 1] + 0.5
        w1 = ((xx - x0[0]) * (y0[2] - y0[0]) - (x0[2] - x0[0]) * (yy - y0[0])) / d
        w2 = ((x0[1] - x0[0]) * (yy - y0[0]) - (xx - x0[0]) * (y0[1] - y0[0])) / d
        w0 = 1 - w1 - w2
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        zz = w0 * z[k, 0] + w1 * z[k, 1] + w2 * z[k, 2]
        sub = zb[miny:maxy + 1, minx:maxx + 1]
        upd = inside & (zz > sub)
        if not upd.any():
            continue
        n = np.cross(V[k, 1] - V[k, 0], V[k, 2] - V[k, 0])
        nn = np.linalg.norm(n)
        light = 1 - facet + facet * abs(n[2] / nn) if nn > 0 else 0.8
        t = texs.get(int(TX[k]))
        if t is not None:
            u = w0 * UV[k, 0, 0] + w1 * UV[k, 1, 0] + w2 * UV[k, 2, 0]
            v = w0 * UV[k, 0, 1] + w1 * UV[k, 1, 1] + w2 * UV[k, 2, 1]
            h, w = t.shape[:2]
            wrap = (lambda a, n: np.clip(a, 0, n - 1)) if int(TX[k]) in clamp else (lambda a, n: a % n)
            if smooth:
                u, v = u - 0.5, v - 0.5
                iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
                fu, fv = (u - iu)[..., None], (v - iv)[..., None]
                tf = t[..., :3].astype(np.float64)
                col = ((tf[wrap(iv, h), wrap(iu, w)] * (1 - fu) + tf[wrap(iv, h), wrap(iu + 1, w)] * fu) * (1 - fv)
                       + (tf[wrap(iv + 1, h), wrap(iu, w)] * (1 - fu) + tf[wrap(iv + 1, h), wrap(iu + 1, w)] * fu) * fv)
            else:
                col = t[wrap(np.floor(v).astype(int), h), wrap(np.floor(u).astype(int), w), :3].astype(np.float64)
        else:
            col = np.full(zz.shape + (3,), 200.0)
        reg = img[miny:maxy + 1, minx:maxx + 1]
        reg[upd] = col[upd] * light
        sub[upd] = zz[upd]
    return np.clip(img, 0, 255).astype(np.uint8)
