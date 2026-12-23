"""The stock Pokemon's names for the "X versus Y" line, cut from the game's own announcer.

The game says "Oh, it's <name>!" for every species (font 5). This cuts the name out of those
clips in the owner's ROM and writes data/voices/names/stock/<key>.wav and <key>_end.wav, which
the overlay prefers over the cloned clips. Runs on the owner's machine only: the audio comes from
the ROM, so the stock/ folder is git-ignored and must never be committed or shared.
"""
import os
import struct
import wave

try:
    from .mortdec import decode_mort
    from .voices import sample_record
    from .rombuild import normalise
except ImportError:
    from mortdec import decode_mort
    from voices import sample_record
    from rombuild import normalise

STOCK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "voices", "names", "stock")

# roster key: (species, first sample of the name in its 16 kHz "Oh, it's X!" clip), found by
# forced alignment and checked by ear/speech recognition. Numbers only; no audio is stored here.
NAME_START = {
    "articuno": (144, 11590),
    "zapdos": (145, 9990),
    "moltres": (146, 9982),
    "mewtwo": (150, 12227),
    "mew": (151, 9995),
    "pikachu": (25, 9520),
    "blissey": (242, 10400),
    "raikou": (243, 11540),
    "entei": (244, 11280),
    "suicune": (245, 10626),
    "lugia": (249, 10310),
    "hooh": (250, 9397),
    "celebi": (251, 9347),
    "mr_mime": (122, 11700),
    "espeon": (196, 10900),
    "umbreon": (197, 11300),
}


def _write(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<%dh" % len(samples), *samples))


def cut_name(rom, species, start):
    sp, _loop, bank, addr, size = sample_record(rom, species)
    _rate, pcm = decode_mort(bytes(rom[bank + addr:bank + addr + size]))
    y = pcm[start:]
    while y and abs(y[-1]) < 300:        # trailing silence
        y.pop()
    y = y + [0] * 800
    peak = max(1, max(abs(v) for v in y))
    g = min(4.0, 0.9 * 32767 / peak)
    fade = min(160, len(y))
    out = []
    for i, v in enumerate(y):
        k = g * (i / fade if i < fade else 1.0)
        out.append(max(-32768, min(32767, int(v * k))))
    return out


def ensure_stock_names(base_rom_path, out_dir=STOCK_DIR):
    """Write the stock name clips if any is missing. Returns how many were written."""
    os.makedirs(out_dir, exist_ok=True)
    todo = [k for k in NAME_START if not all(os.path.exists(os.path.join(out_dir, f"{k}{s}.wav")) for s in ("", "_end"))]
    if not todo:
        return 0
    with open(base_rom_path, "rb") as f:
        rom = normalise(f.read())          # .n64/.v64 dumps are byte-swapped
    for k in todo:
        y = cut_name(rom, *NAME_START[k])
        for s in ("", "_end"):
            _write(os.path.join(out_dir, f"{k}{s}.wav"), y)
    return len(todo)


if __name__ == "__main__":
    import sys
    print(ensure_stock_names(sys.argv[1], *sys.argv[2:3]), "stock name clips written")
