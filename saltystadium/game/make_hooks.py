"""Generate hook tables (address, expected original word, replacement word).
Run once; the JSON in hooks/ is what the builder applies. No ROM bytes are
needed to generate them except the expected words, which are listed here from
the knowledge pack and verified against the user's ROM by the builder."""
import json, os, sys
from mips import *

HERE = os.path.dirname(os.path.abspath(__file__))
STUB = 0x80078910          # osReadHost: retail dev host I/O, no callers
FB_HANDLER = 0x80068E14    # Free Battle mode handler
PAD_SETUP = 0x80057944     # per-controller setup "Please Select" runs
PAK_STATE = 0x80128570     # per-port Transfer Pak state, 0x70 per port

OSREADHOST_ORIG = [int(x, 16) for x in (
    "27bdffd0 3c0e800a 8dce1320 afbf001c afa40030 afa50034 afb00018 15c0000f afa00028 3c048013 "
    "3c058013 24a5b898 2484b880 0c01f040 24060001 3c058013 24a5b880 2404000f 0c01eb80 00003025 "
    "240f0001 3c01800a ac2f1320 8fb80030 8fa80028 3c018013 8fb90034 ac38b89c 3c018013 1500000c "
    "ac39b8a0 27a4002c 24050001 0c01fbc8 24060005 8fa90028 00408025 01305021 afaa0028 8fab0028 "
    "1160fff6 00000000 3c048013 2484b880 00002825 0c01cf38 24060001 8fbf001c 8fb00018 27bd0030 "
    "03e00008 00000000").split()]


def fb_stub():
    """Mark ports 0-3 'checked, no Transfer Pak', run pad setup, then tail-jump
    to the Free Battle handler with the caller's a0-a3 intact."""
    c = [addiu("sp", "sp", -0x28), sw("ra", 0x24, "sp")]
    c += [sw(r, 0x10 + 4 * i, "sp") for i, r in enumerate(("a0", "a1", "a2", "a3"))]
    for port in range(4):
        hi, lo = hi_lo(PAK_STATE + 0x70 * port)
        c += [lui("t0", hi), addiu("t0", "t0", lo), li("t1", 0x80), sb("t1", 0, "t0"),
              li("t1", 1), sb("t1", 5, "t0"), jal(PAD_SETUP), li("a0", port)]
    c += [lw(r, 0x10 + 4 * i, "sp") for i, r in enumerate(("a0", "a1", "a2", "a3"))]
    c += [lw("ra", 0x24, "sp"), j(FB_HANDLER), addiu("sp", "sp", 0x28)]
    return c


def free_battle_boot():
    stub = fb_stub()
    assert len(stub) <= len(OSREADHOST_ORIG)
    hooks = [
        {"va": 0x80064F20, "expect": li("a0", 0x11), "write": li("a0", 0x10),
         "why": "boot straight into Free Battle (mode 0x10) instead of the intro (0x11)"},
        {"va": 0x800651B4, "expect": jal(FB_HANDLER), "write": jal(STUB),
         "why": "Free Battle case calls our stub first (Transfer Pak state + pad setup)"},
        {"va": 0x80069334, "expect": li("a0", 3), "write": li("a0", 0x10),
         "why": "leaving Free Battle returns to Free Battle, not the removed island menu"},
    ]
    for i, w in enumerate(stub):
        hooks.append({"va": STUB + 4 * i, "expect": OSREADHOST_ORIG[i], "write": w,
                      "why": "fb_stub" if i else "fb_stub (in unused osReadHost)"})
    return hooks


def dump(name, hooks, desc):
    out = {"name": name, "description": desc,
           "hooks": [{"va": f"0x{h['va']:08X}", "expect": f"0x{h['expect']:08X}",
                      "write": f"0x{h['write']:08X}", "why": h["why"]} for h in hooks]}
    with open(os.path.join(HERE, "hooks", name + ".json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    dump("free_battle_boot", free_battle_boot(),
         "Boot directly into Free Battle player select, with pads initialised, and stay there.")
    print("ok")
