"""Point a mupen64plus savestate at another build of the same game (mupen refuses a state whose
ROM MD5 differs). Only safe when the builds share code and the state is in a menu that will
reload assets from ROM. usage: python3 retarget_state.py STATE ROM OUT"""
import gzip, hashlib, sys


def retarget(state, rom, out):
    raw = bytearray(gzip.open(state).read())
    if raw[:8] != b"M64+SAVE":
        raise ValueError("not a mupen64plus savestate")
    md5 = hashlib.md5(open(rom, "rb").read()).hexdigest().upper().encode()
    raw[12:44] = md5
    with gzip.open(out, "wb") as f:
        f.write(raw)


if __name__ == "__main__":
    retarget(*sys.argv[1:4])
