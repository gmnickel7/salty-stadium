"""Announcer name call-outs for custom characters ("Oh, it's LeBron James!").

Stadium 2's announcer says "Oh, it's <name>!" from soundfont 5, sound effects 320..570
(one per species, dex order). Those clips are MORT streams: GSM 06.10 frames at 16 kHz,
bits read LSB first from big-endian words, with run-length coded silence (decoder:
pokestadiumgs src/libgsm/decode.c, Gsm_Decode_Stream).

A character with `voice: voices/NAME.wav` (16 kHz mono, relative to data/) gets its
call-out swapped into its slot. The builder uses the pre-encoded voices/NAME.mort beside the
WAV (made in the cloud with `python voices.py encode WAV...`, which needs libgsm), so a
Windows build needs no codec. All clips are packed together into one pool: the character
slots' own old call-outs plus those of species that never fight (not kept, not a character
slot). Only the font's sample record (size and address) and loop record (end) change; ROM
bytes are never stored. `room()` tells how much is left, so add_fighter can refuse a
fighter before the build would fail.
"""
import os, struct, wave
import numpy as np

FONT_TABLE = 0x86960      # soundfont table (16-byte entries after a 16-byte header)
BANK_TABLE = 0x86F30      # sample bank table
FONT_BASE = 0x4AD450      # soundfont data
BANK_BASE = 0x50F7E0      # sample bank data
VOICE_FONT = 5            # announcer: move call-outs, cup intros, name call-outs
# More room for call-outs: the tail of the never-read objects archive (chars.archive.OBJECTS_REGION),
# whose start holds relocated models. The model allocator stops at VOICE_POOL[0], so they never meet.
VOICE_POOL = (0x21B0000, 0x2230000)
NAME_SFX0 = 320           # sfx index of Bulbasaur's "Oh, it's Bulbasaur!"


class VoiceError(RuntimeError):
    pass


def _u32(rom, a):
    return struct.unpack(">I", rom[a:a + 4])[0]


def _entry(rom, table, i):
    o = table + 16 + 16 * i
    return _u32(rom, o), _u32(rom, o + 4), bytes(rom[o + 8:o + 16])


def sample_record(rom, slot):
    """ROM addresses of the slot's sample record and loop record, its bank base and data."""
    fa, fs, short = _entry(rom, FONT_TABLE, VOICE_FONT)
    font = FONT_BASE + fa
    bank = BANK_BASE + _entry(rom, BANK_TABLE, short[2])[0]
    sfx_list = font + _u32(rom, font + 4)
    sp = font + _u32(rom, sfx_list + 8 * (NAME_SFX0 + slot - 1))
    bits, addr, loop = _u32(rom, sp), _u32(rom, sp + 4), font + _u32(rom, sp + 8)
    if bits >> 28 != 5 or rom[bank + addr:bank + addr + 4] != b"MORT":
        raise VoiceError(f"slot {slot}: name call-out is not a MORT clip")
    return sp, loop, bank, addr, bits & 0xFFFFFF


def read_wav(path):
    with wave.open(path) as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise VoiceError(f"{path}: needs 16 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def _free_pool(rom, used_species):
    """Merged ROM ranges of name call-outs for species that never appear."""
    spans = []
    for sp in range(1, 252):
        if sp in used_species:
            continue
        _, _, bank, addr, size = sample_record(rom, sp)
        spans.append([bank + addr, bank + addr + ((size + 15) & ~15)])
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + 16:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def load_mort(wav_path):
    path = os.path.splitext(wav_path)[0] + ".mort"
    if not os.path.exists(path):
        raise VoiceError(f"{path} is missing: run `python voices.py encode {wav_path}` where libgsm is installed")
    blob = open(path, "rb").read()
    if blob[:4] != b"MORT" or len(blob) % 16:
        raise VoiceError(f"{path}: not a MORT clip")
    return blob, struct.unpack(">H", blob[4:6])[0]


def _merge(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1] + 16:   # touching or a few bytes apart: one gap
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _pack(rom, entries, data_dir, used_species):
    """(plan, gaps left over, bytes needed, bytes free); raises VoiceError when the clips don't fit."""
    loaded = [(slot, rel, sample_record(rom, slot), load_mort(os.path.join(data_dir, rel))) for slot, rel in entries]
    pool = _free_pool(rom, set(used_species) | {s for s, _ in entries})
    for slot, rel, (sp, loop, bank, addr, size), _ in loaded:
        pool.append([bank + addr, bank + addr + ((size + 15) & ~15)])
    pool = _merge(pool) + [list(VOICE_POOL)]
    have = sum(b - a for a, b in pool)
    need = sum((len(b) + 15) & ~15 for *_, (b, _f) in loaded)
    plan = []
    for slot, rel, rec, (blob, frames) in sorted(loaded, key=lambda e: -len(e[3][0])):
        n = (len(blob) + 15) & ~15
        fit = [g for g in pool if g[1] - g[0] >= n]
        if not fit:
            raise VoiceError(f"call-outs don't fit: {len(loaded)} clips need {need} bytes, the free call-out "
                             f"space is {have} bytes (largest gap {max((b - a for a, b in pool), default=0)}); "
                             f"slot {slot} ({rel}, {len(blob)} bytes) has no room. Shorten clips or free slots.")
        g = min(fit, key=lambda g: g[1] - g[0])
        plan.append((slot, rel, rec, blob, frames, g[0]))
        g[0] += n
    return plan, [g for g in pool if g[1] > g[0]], need, have


def plan_voices(rom, entries, data_dir, used_species):
    """Where each call-out goes. Every character slot's own old call-out and those of species that
    never appear are freed and merged into one pool (the clips sit next to each other in the ROM, so
    the gaps join into long runs); then all clips are packed largest-first into the tightest gap.
    Returns [(slot, rel, sample record, blob, frames, dest)]; raises VoiceError with the totals when
    they don't fit."""
    return _pack(rom, entries, data_dir, used_species)[0]


def room(rom, entries, data_dir, used_species):
    """For a check before building: {"need", "free", "left", "largest_left", "largest_clip"} in bytes
    after packing these call-outs. Raises VoiceError (with the totals) when they already don't fit."""
    plan, left, need, free = _pack(rom, entries, data_dir, used_species)
    return {"need": need, "free": free, "left": sum(b - a for a, b in left),
            "largest_left": max((b - a for a, b in left), default=0),
            "largest_clip": max((len(p[3]) for p in plan), default=0)}


def capacity(rom, entries, data_dir, used_species):
    """(bytes needed, bytes free) for these call-outs."""
    r = room(rom, entries, data_dir, used_species)
    return r["need"], r["free"]


def apply_voices(rom, entries, data_dir, used_species):
    """entries: [(slot, 'voices/NAME.wav'), ...]; used_species: every species that can appear
    (kept species and character slots); the call-outs of all others give up their space."""
    plan = plan_voices(rom, entries, data_dir, used_species)
    report = []
    for slot, rel, (sp, loop, bank, addr, size), blob, frames, dest in plan:
        rom[dest:dest + len(blob)] = blob
        rom[sp:sp + 8] = struct.pack(">II", (_u32(rom, sp) & 0xFF000000) | len(blob), dest - bank)
        rom[loop + 4:loop + 8] = struct.pack(">I", frames * 160)
        report.append({"slot": slot, "voice": rel, "bytes": len(blob),
                       "where": "in place" if dest == bank + addr else "freed space"})
    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3 or sys.argv[1] != "encode":
        sys.exit("usage: python voices.py encode VOICE.wav ...")
    from mortenc import encode
    for w in sys.argv[2:]:
        blob, frames = encode(read_wav(w))
        open(os.path.splitext(w)[0] + ".mort", "wb").write(blob)
        print(w, len(blob), "bytes,", frames, "frames")
