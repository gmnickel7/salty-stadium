"""Windows only: fetch the official mupen64plus 2.6.0 Windows bundle once and unpack it, plus the
GLideN64 video plugin (it draws the 2P portrait box under the HP bar, which glide64mk2 leaves empty).

Both downloads are pinned by SHA-256, so a changed or tampered download is refused.
"""
from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile

URL = "https://github.com/mupen64plus/mupen64plus-core/releases/download/2.6.0/mupen64plus-bundle-win64-2.6.0.zip"
SHA256 = "8292c68d6ffc3428d4181ac09b1368ef2adb2cc568325545aac78cb6c1e66e21"
GLIDEN64_URL = ("https://github.com/gonetz/GLideN64/releases/download/github-actions/"
                "GLideN64-a04081a-Windows-Mupen64Plus-CLI-x64.zip")
GLIDEN64_SHA256 = "05649d5e6b6fd61ad44c0428dcf10a3b682a5f5bdff102a7ec4200521e611318"
GLIDEN64_DLL = "mupen64plus-video-GLideN64.dll"


def _fetch(url: str, sha256: str, what: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise RuntimeError(f"{what} download has the wrong checksum ({got}); not using it")
    return data


def ensure_gliden64(dest: str) -> bool:
    """Put the GLideN64 plugin next to the emulator. False (and glide64mk2 stays in use) if it
    can't be fetched; the game still runs, only the 2P portrait box stays empty."""
    if os.path.exists(os.path.join(dest, GLIDEN64_DLL)):
        return True
    try:
        print("Downloading the GLideN64 video plugin (1.5 MB, once)...", flush=True)
        _unzip(_fetch(GLIDEN64_URL, GLIDEN64_SHA256, "GLideN64"), dest)
    except Exception as e:  # noqa: BLE001 - any failure falls back to the bundled plugin
        print(f"GLideN64 not available ({e}); using glide64mk2", flush=True)
        return False
    return os.path.exists(os.path.join(dest, GLIDEN64_DLL))


def ensure_emulator(dest: str) -> str:
    if not os.path.exists(os.path.join(dest, "mupen64plus.dll")):
        print("Downloading the mupen64plus emulator (2.7 MB, once)...", flush=True)
        _unzip(_fetch(URL, SHA256, "emulator"), dest)
    ensure_gliden64(dest)
    return dest


def _unzip(data: bytes, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = info.filename.split("/", 1)[1] if "/" in info.filename else info.filename
            if not name or info.is_dir():
                continue
            target = os.path.join(dest, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                out.write(src.read())


if __name__ == "__main__":
    import sys
    print(ensure_emulator(sys.argv[1] if len(sys.argv) > 1 else "mupen64plus"))
