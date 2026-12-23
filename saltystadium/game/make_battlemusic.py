"""Generate hooks/battlemusic.json: battle-music override.
Usage: python make_battlemusic.py BASEROM hooks/battlemusic.json
Code and data live in osInitRdb (0x80077310), a debugger-only routine with no callers."""
import json, sys, struct
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mips import lui, lw, sw, addiu, j, REG
def beq(rs, rt, off): return (4 << 26) | (REG[rs] << 21) | (REG[rt] << 16) | (off & 0xFFFF)
R = open(sys.argv[1], 'rb').read()
w = lambda va: struct.unpack('>I', R[va-0x7FFFF400:va-0x7FFFF400+4])[0]
FN, OVR, STUB = 0x80021ED8, 0x80077310, 0x80077314
assert w(FN) == 0x27bdffc8 and w(FN+4) == 0xafb00018 and w(OVR) == 0x27bdffe0
lo = OVR - 0x80070000
code = [lw('t8', lo, 't9'),          # S0  t8 = override (song id + 1), t9 set in FN's delay slot
        beq('t8', 'zero', 3),        # S1  none -> S5
        w(FN),                       # S2  (delay) addiu sp,sp,-0x38  (moved from FN)
        addiu('a0', 't8', -1),       # S3  play our song instead
        sw('zero', lo, 't9'),        # S4  one-shot: clear the override
        j(FN + 8),                   # S5  back into music start
        w(FN + 4)]                   # S6  (delay) sw s0,0x18(sp)     (moved from FN)
hooks = [{"va": FN, "expect": w(FN), "write": j(STUB), "why": "music start: go through the battle-music override stub"},
         {"va": FN+4, "expect": w(FN+4), "write": lui('t9', 0x8007), "why": "(delay slot) t9 = 0x80070000 for the stub"},
         {"va": OVR, "expect": w(OVR), "write": 0, "why": "override word (in osInitRdb, never called): host writes song id + 1"}]
hooks += [{"va": STUB+4*i, "expect": w(STUB+4*i), "write": c, "why": "battle-music override stub (in osInitRdb, never called)"} for i, c in enumerate(code)]
out = {"name": "battlemusic",
       "description": "Battle-music override: RAM word 0x80077310 = (song id + 1) makes the game's next music start play that song instead, once, then the word clears.",
       "hooks": [{"va": f"0x{h['va']:08X}", "expect": f"0x{h['expect']:08X}", "write": f"0x{h['write']:08X}", "why": h["why"]} for h in hooks]}
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(len(hooks), "hooks, stub ends", hex(STUB + 4*len(code)))
