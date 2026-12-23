"""chars.idle: the capture ROM plays the idle clip for every action and pulls the camera back;
the cut-out turns a looping clip into an animated WebP with a see-through background."""
import gzip
import os
import struct

import numpy as np
import pytest

from chars import archive as A
from chars import idle


def _fake_rom(tmp_path):
    """A ROM-sized buffer with a pose-bank resource of two banks (3 clips each) and camera rows."""
    from chars.apply import RES_POSES
    rom = bytearray(0x600000)
    clips = [bytes([i]) * 16 for i in range(3)]
    bank = A.build(0xEF, clips)
    outer = A.build(0, [bank, bank])
    at = 0x500000
    rom[at:at + len(outer)] = outer
    A.set_res_addr(rom, RES_POSES, at)
    for sp in range(1, 252):
        struct.pack_into(">f", rom, idle.CAMERA_ROWS + 0x30 * (sp - 1) + 4, 100.0)
    p = tmp_path / "salty.z64"
    p.write_bytes(rom)
    st = tmp_path / "ready.st"
    with gzip.open(st, "wb") as f:
        f.write(b"M64+SAVE" + bytes(4) + b"0" * 32 + bytes(64))
    return str(p), str(st), at


def test_capture_rom_aliases_every_clip_to_idle(tmp_path):
    rom_p, st_p, at = _fake_rom(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    rom2, st2 = idle.capture_rom(rom_p, st_p, str(out))
    rom = open(rom2, "rb").read()
    outer = A.Archive.parse(rom, at)
    for i in range(outer.count):
        bank = A.Archive.parse(rom, outer.rom_off(i))
        assert {bank.record(rom, k) for k in range(bank.count)} == {bytes([0]) * 16}
    assert struct.unpack_from(">f", rom, idle.CAMERA_ROWS + 4)[0] == pytest.approx(100 * idle.ZOOM)
    import hashlib
    assert gzip.open(st2).read()[12:44] == hashlib.md5(rom).hexdigest().upper().encode()


def test_loop_webp_cuts_out_and_loops(tmp_path):
    rembg = pytest.importorskip("rembg")   # noqa: F841  (downloads the isnet model on first use)
    from PIL import Image
    frames = tmp_path / "f"
    frames.mkdir()
    rng = np.random.default_rng(1)
    ground = rng.integers(60, 140, (240, 320, 3), dtype=np.uint8)
    for k in range(8):
        im = ground.copy()
        y = 80 + (k % 4)                      # a red figure bobbing up and down
        im[y:y + 120, 130:190] = (220, 40, 40)
        Image.fromarray(im).save(frames / f"{k:03d}.png")
    out, still = tmp_path / "x.webp", tmp_path / "x.png"
    w, h, n, _ = idle.loop_webp(str(frames), str(out), str(still))
    im = Image.open(out)
    assert im.is_animated and im.n_frames == n == 4
    assert im.info.get("loop", 0) == 0
    a = np.array(im.convert("RGBA"))[..., 3]
    assert a.max() > 200 and a.min() == 0     # see-through around the figure
    assert os.path.isfile(still)


def test_upper_keeps_head_and_skin_tone():
    from PIL import Image
    f = np.zeros((400, 100, 4), np.uint8)
    f[20:100, 30:70] = (120, 80, 60, 255)      # face, mid tone
    f[50:60, 35:45] = (30, 20, 15, 255)        # dark eye socket
    f[100:400, 20:80] = (40, 40, 200, 255)     # body
    out = idle.upper([Image.fromarray(f)])[0]
    a = np.array(out)
    assert 300 < out.height <= idle.TARGET + 1                 # head + upper body, enlarged
    px = a[a[..., 3] > 200][:, :3].astype(int)                  # opaque pixels (the waist fades out)
    assert (np.abs(px - (120, 80, 60)).sum(1) < 6).any()        # the face's mid tone is unchanged
    darkest_face = px[(px[:, 2] < 100)].mean(1).min()           # not the blue body
    assert darkest_face > 1.2 * np.mean((30, 20, 15))          # the eye socket got lighter


def test_mascot_numbers_are_gen_1_and_2_only():
    assert idle.parse_nums("1-3,25,2") == [1, 2, 3, 25]
    assert idle.parse_nums("") == list(range(1, 252))
    with pytest.raises(ValueError):
        idle.parse_nums("250-252")


def test_two_arena_cutout_keeps_dark_parts_and_drops_the_floor(tmp_path, monkeypatch):
    """Same poses on a white and a dark arena: whatever differs is background, even where the
    cut-out model wrongly keeps the floor; a dark part of the Pokemon (same in both) stays."""
    from PIL import Image
    white, dark = tmp_path / "w", tmp_path / "d"
    white.mkdir(); dark.mkdir()
    for k in range(4):
        a = np.full((120, 160, 3), 235, np.uint8)
        b = np.full((120, 160, 3), 20, np.uint8)
        for im in (a, b):
            im[30:100, 60:100] = (200, 120, 40)       # body
            im[40:60, 40:60] = (25, 40, 40)           # a dark wing
        Image.fromarray(a).save(white / f"{k:03d}.png")
        Image.fromarray(b).save(dark / f"{k:03d}.png")

    def everything_but_border(im):                   # a cut-out that keeps the floor too
        m = np.zeros(im.shape[:2], np.uint8)
        m[20:110, 30:120] = 255
        return m
    monkeypatch.setattr(idle, "_mask", everything_but_border)
    out = tmp_path / "m.webp"
    idle.loop_webp(str(white), str(out), step=1, max_h=200, dark_dir=str(dark))
    im = Image.open(out)
    alpha = np.array(im.convert("RGBA"))[..., 3]
    assert alpha.shape[0] < 100                        # cropped to the Pokemon, floor gone
    assert alpha.max() > 200
    assert (alpha > 128).sum() > 0.8 * (70 * 40 + 20 * 20) * (alpha.size / alpha.size)


def test_upper_fades_the_waist():
    from PIL import Image
    f = np.zeros((400, 100, 4), np.uint8)
    f[20:100, 30:70] = (120, 80, 60, 255)
    f[100:400, 20:80] = (40, 40, 200, 255)
    a = np.array(idle.upper([Image.fromarray(f)])[0])[..., 3]
    assert a[:a.shape[0] // 2].max() == 255                     # head and chest stay solid
    assert a[-2].max() < 10 and a[-1].max() == 0               # no straight cut at the bottom
    assert 0 < a[int(a.shape[0] * 0.85)].max() < 200           # a gradual fade in between
