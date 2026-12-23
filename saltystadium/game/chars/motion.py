"""Pose banks: the sampled joint animations of a species (resource 7, record = species id).

A bank is an archive of clips (seven for most battlers; CLIPS names the donor Machoke's as
they show in a battle: 1, 2, 4 and 6 were seen with Psychic, Mega Punch, Mega Kick and on being
hit, 3 and 5 are named after what they show). A clip stores, for every animated
joint of the model (the u16 at +2 of its 0x1D geo node is its index here, 0xFF = not animated)
and each of the three axes, a scale, a rotation and a translation track, sampled every frame:

  +0      u32 offset of the trailer
  +4      scale samples, u16 (1000 = 1.0); four zero bytes when no scale is animated
  ...     rotation samples, 12 bits each packed big-endian (4096 = a full turn), padded to 4
  ...     translation samples, 12 bits signed (model units), padded to 4
          (an empty block is four zero bytes; kind bit 2 makes the translations s16 and
          bit 3 the rotations u16 with 65536 a full turn: Clip.wide)
  ...     track table, 10 bytes per joint axis: u8 scale samples, u8 rotation samples,
          u8 translation samples, u8 0, then for scale, rotation and translation a u16 that is
          the constant value when the track has one sample and else the index of its first
          sample. A track shorter than the clip holds its last sample.
  trailer u16 kind (bit 0 loops, bit 1 plays once), u16 0, u32 0, u16 joint axes, u16 frames,
          u32 -> track table, u32 -> scale, u32 -> rotation, u32 -> translation samples;
          the clip is padded to 16 after it

Rotations are Euler angles applied x first, then y, then z, like the joint nodes of the model.
The battle motion table (resource 0, record = species id - 1) picks a clip per move and is not
changed here, so a rebuilt bank keeps the clip order, kinds and frame counts of its donor and
the battle scripts stay in step.
"""
import struct
from dataclasses import dataclass

import numpy as np

from . import archive as A

CLIPS = ("idle", "special", "punch", "charge", "kick", "faint", "hit")
TURN = 4096
WIDE_TRANS, WIDE_ROT = 4, 8
SCALE_ONE = 1000


@dataclass
class Clip:
    kind: int
    scale: np.ndarray    # (frames, joints, 3) float, 1.0 = unscaled
    rot: np.ndarray      # (frames, joints, 3) int, 0..4095 (0..65535 when kind has bit 3)
    trans: np.ndarray    # (frames, joints, 3) int, signed

    @property
    def frames(self):
        return self.rot.shape[0]

    @property
    def joints(self):
        return self.rot.shape[1]

    def copy(self):
        return Clip(self.kind, self.scale.copy(), self.rot.copy(), self.trans.copy())


def _unpack12(data, off, n):
    b = np.frombuffer(data, np.uint8, (n * 3 + 1) // 2, off).astype(np.int64)
    bits = np.zeros(len(b) * 2, np.int64)
    bits[0::2], bits[1::2] = b >> 4, b & 15
    bits = bits[:n * 3].reshape(-1, 3)
    return (bits[:, 0] << 8) | (bits[:, 1] << 4) | bits[:, 2]


def _pack12(vals):
    v = np.asarray(vals, np.int64) & 0xFFF
    nib = np.stack([v >> 8, (v >> 4) & 15, v & 15], 1).reshape(-1)
    if len(nib) % 2:
        nib = np.append(nib, 0)
    out = ((nib[0::2] << 4) | nib[1::2]).astype(np.uint8).tobytes()
    return out + bytes(-len(out) % 4)


def _samples(vals, wide):
    if not vals:
        return bytes(4)
    if wide:
        out = np.asarray(vals, np.int64).astype(">u2").tobytes()
        return out + bytes(-len(out) % 4)
    return _pack12(vals)


def decode(data: bytes) -> Clip:
    tail = struct.unpack_from(">I", data)[0]
    kind, _, _, nch, nfr, tab, so, ro, to = struct.unpack_from(">HHIHHIIII", data, tail)
    sc = np.zeros((nfr, nch), np.float64)
    rot = np.zeros((nfr, nch), np.int64)
    tr = np.zeros((nfr, nch), np.int64)
    n_rot = n_tr = 0
    rows = [struct.unpack_from(">BBBBHHH", data, tab + 10 * k) for k in range(nch)]
    for ns, nr, nt, _z, s, r, t in rows:
        n_rot = max(n_rot, r + nr if nr > 1 else 0)
        n_tr = max(n_tr, t + nt if nt > 1 else 0)
    if kind & WIDE_ROT:
        rots = np.array(struct.unpack_from(f">{n_rot}H", data, ro), np.int64)
    else:
        rots = _unpack12(data, ro, n_rot)
    if kind & WIDE_TRANS:
        trs = np.array(struct.unpack_from(f">{n_tr}h", data, to), np.int64)
        signed = lambda t: t - 65536 if t >= 32768 else t
    else:
        trs = _unpack12(data, to, n_tr)
        trs = np.where(trs >= 2048, trs - 4096, trs)
        signed = lambda t: t - 4096 if t >= 2048 else t

    def track(n, v, pool, const):
        if n <= 1:
            return np.full(nfr, const)
        out = np.empty(nfr, pool.dtype)
        k = min(n, nfr)
        out[:k] = pool[v:v + k]
        out[k:] = out[k - 1]
        return out

    for c, (ns, nr, nt, _z, s, r, t) in enumerate(rows):
        if ns > 1:
            sc[:, c] = np.array(struct.unpack_from(f">{ns}H", data, so + 2 * s) + (0,) * nfr)[:nfr]
            sc[min(ns, nfr):, c] = sc[min(ns, nfr) - 1, c]
        else:
            sc[:, c] = s
        rot[:, c] = track(nr, r, rots, r)
        tr[:, c] = track(nt, t, trs, signed(t))
    j = nch // 3
    return Clip(kind, sc.reshape(nfr, j, 3) / SCALE_ONE, rot.reshape(nfr, j, 3), tr.reshape(nfr, j, 3))


def _trim(track):
    """Samples to store: trailing repeats of the last value are dropped."""
    n = len(track)
    while n > 1 and track[n - 2] == track[n - 1]:
        n -= 1
    return track[:n]


def encode(clip: Clip) -> bytes:
    nfr, nj = clip.frames, clip.joints
    if not 0 < nfr < 256:
        raise ValueError(f"a clip holds 1 to 255 frames, not {nfr}")
    sc = np.rint(clip.scale.reshape(nfr, -1) * SCALE_ONE).astype(np.int64)
    wide_t, wide_r = clip.kind & WIDE_TRANS, clip.kind & WIDE_ROT
    rot = clip.rot.reshape(nfr, -1) % (65536 if wide_r else TURN)
    tr = clip.trans.reshape(nfr, -1)
    lim = 32768 if wide_t else 2048
    if tr.min() < -lim or tr.max() >= lim or sc.min() < 0 or sc.max() > 0xFFFF:
        raise ValueError("translation or scale out of range")
    scales, rots, trs, table = [], [], [], bytearray()
    for c in range(nj * 3):
        s, r, t = _trim(sc[:, c]), _trim(rot[:, c]), _trim(tr[:, c])
        vals = []
        for samples, pool in ((s, scales), (r, rots), (t, trs)):
            if len(samples) == 1:
                wide = pool is scales or (pool is rots and wide_r) or (pool is trs and wide_t)
                vals.append(int(samples[0]) & (0xFFFF if wide else 0xFFF))
            else:
                vals.append(len(pool))
                pool.extend(int(v) for v in samples)
        table += struct.pack(">BBBBHHH", len(s), len(r), len(t), 0, *vals)
    out = bytearray(4)
    so = len(out)
    out += struct.pack(f">{len(scales)}H", *scales) if scales else bytes(4)
    out += bytes(-len(out) % 4)
    ro = len(out)
    out += _samples(rots, wide_r)
    to = len(out)
    out += _samples(trs, wide_t)
    tab = len(out)
    out += table
    out += bytes(-len(out) % 4)
    struct.pack_into(">I", out, 0, len(out))
    out += struct.pack(">HHIHHIIII", clip.kind, 0, 0, nj * 3, nfr, tab, so, ro, to)
    return bytes(out + bytes(-len(out) % 16))


def decode_bank(rec: bytes):
    arc = A.Archive.parse(rec, 0)
    return [decode(arc.record(rec, i)) for i in range(arc.count)]


def encode_bank(clips, tag: int = 0xEF) -> bytes:
    return A.build(tag, [encode(c) for c in clips])


# ---------------------------------------------------------------- skeleton and poses

@dataclass
class Rig:
    """The joints of a model as its clips see them. order: joint numbers by clip index;
    parent: joint -> parent joint; bind: joint -> (translation, rotation in clip units, scale)."""
    order: list
    parent: dict
    bind: dict
    scale: tuple

    @classmethod
    def of(cls, m):
        from . import body as B
        nodes = B.geo_nodes(m)
        order, parent, bind, scale = {}, {}, {}, (1.0, 1.0, 1.0)
        for n in nodes:
            o = n["off"]
            if n["op"] == 0x1C:
                scale = tuple(v / 65536.0 for v in struct.unpack_from(">iii", m.raw, o + 4))
            if n["op"] != 0x1D:
                continue
            j, idx = m.raw[o + 1], struct.unpack_from(">H", m.raw, o + 2)[0]
            p = n["parent"]
            while p is not None and nodes[p]["op"] != 0x1D:
                p = nodes[p]["parent"]
            parent[j] = None if p is None else m.raw[nodes[p]["off"] + 1]
            t = struct.unpack_from(">hhh", m.raw, o + 4)
            r = struct.unpack_from(">hhh", m.raw, o + 10)
            s = struct.unpack_from(">iii", m.raw, o + 16)
            bind[j] = (np.array(t, np.float64), np.array(r, np.float64) * TURN / 65536.0, np.array(s) / 65536.0)
            if idx != 0xFF:
                order[idx] = j
        return cls([order[i] for i in range(len(order))], parent, bind, scale)

    def index(self, joint):
        return self.order.index(joint)


def euler_matrix(r, turn=TURN):
    """Rotation matrix of clip angles (x, y, z): about x first, then y, then z."""
    a = np.asarray(r, np.float64) * 2 * np.pi / turn
    cx, sx, cy, sy, cz, sz = np.cos(a[0]), np.sin(a[0]), np.cos(a[1]), np.sin(a[1]), np.cos(a[2]), np.sin(a[2])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def matrix_euler(m, turn=TURN):
    """Clip angles (x, y, z) of a rotation matrix (the inverse of euler_matrix)."""
    sy = -m[2, 0]
    if abs(sy) < 0.99999:
        x, y, z = np.arctan2(m[2, 1], m[2, 2]), np.arcsin(sy), np.arctan2(m[1, 0], m[0, 0])
    else:
        x, y, z = np.arctan2(-m[1, 2], m[1, 1]), np.pi / 2 * np.sign(sy), 0.0
    return np.array([x, y, z]) * turn / (2 * np.pi)


def local_matrices(rig: Rig, clip: Clip, frame: int):
    """joint -> 4x4 local matrix at a frame (joints the clip does not drive keep their bind)."""
    turn = 65536 if clip.kind & WIDE_ROT else TURN
    out = {}
    for j, (t, r, s) in rig.bind.items():
        loc = np.eye(4)
        if j in rig.order:
            i = rig.order.index(j)
            loc[:3, :3] = euler_matrix(clip.rot[frame, i], turn) @ np.diag(clip.scale[frame, i])
            loc[:3, 3] = clip.trans[frame, i]
        else:
            loc[:3, :3] = euler_matrix(r) @ np.diag(s)
            loc[:3, 3] = t
        out[j] = loc
    return out


def pose(rig: Rig, clip: Clip, frame: int):
    """joint -> 4x4 matrix joint -> model space at a frame (before the model's root scale)."""
    loc = local_matrices(rig, clip, frame)
    world = {}

    def get(j):
        if j not in world:
            p = rig.parent[j]
            world[j] = loc[j] if p is None else get(p) @ loc[j]
        return world[j]

    for j in rig.bind:
        get(j)
    return world


def bind_clip(rig: Rig) -> Clip:
    """A one-frame clip of the model's own (bind) pose."""
    n = len(rig.order)
    c = Clip(1, np.ones((1, n, 3)), np.zeros((1, n, 3), np.int64), np.zeros((1, n, 3), np.int64))
    for i, j in enumerate(rig.order):
        t, r, s = rig.bind[j]
        c.trans[0, i], c.rot[0, i], c.scale[0, i] = np.rint(t), np.rint(r), s
    return c


def bind_pose(rig: Rig):
    return pose(rig, bind_clip(rig), 0)
