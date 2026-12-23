"""The last few moves of a fight and what each one did, read from the game's own battle record.

Stadium 2 works a turn out first and then shows it step by step. Every step it shows is a 0x280-byte
record in a ring of 30: whose step it is, the message lines (text ids and the finished text), and the
HP change of each side. This reads each step as it comes on screen, so the feed says exactly what the
game said: real damage and healing numbers, misses, failures and status effects. A step with a message
that isn't listed here adds nothing (no guessing).

Offsets from the heap word that holds the two team pointers (worker.py's phase byte - 0x55; the
decomp's D_84195200): ring +0x80, step now showing (index) +0x80 + 0x4D80, side records -8 (each side's
chosen move id at +1). Checked in real fights 2026-12-22.
"""
from __future__ import annotations

import json
import os
import re
import struct

RING, STEP, STEPS, SHOWN = 0x80, 0x280, 30, 0x80 + 0x4D80
KEEP = 3
SIDE_HP = 0x2C                            # in a step: 24 bytes per side, HP change (float) +12, kind +22
LIVE = RING + STEPS * STEP                # the step on screen now, copied out of the ring; its HP changes count
                                          # down to 0 while the game's own HP bar moves (checked 2026-12-22)
HP_KINDS = (1, 2, 3)                      # side records that change HP (2: waiting for the hit to land, 3: own KO)
MOVES_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "moves.json")

USED = {43, 101, 166, 184, 185}           # "X used MOVE!" lines
# The fighter lost its turn (said before any move is used)
LOST = {168: "Still asleep", 66: "Still frozen", 90: "Flinched", 109: "Too paralyzed to move", 84: "Recharging",
        121: "Too in love to move", 42: "Move is disabled", 146: "No PP left", 147: "No PP left",
        92: "Hurt itself in confusion"}
# First turn of a two-turn move: there is no "used" line, only this
CHARGE = {81: ("Razor Wind", "Charging"), 170: ("Solar Beam", "Charging"), 158: ("Skull Bash", "Charging"),
          55: ("Sky Attack", "Charging"), 105: ("Fly", "Flew up"), 36: ("Dig", "Dug down")}
MISSED = {85: "Missed", 86: "Missed", 87: "Evaded"}
FAILED = {181: "Failed", 182: "Failed", 135: "No effect", 140: "Failed", 102: "No effect", 164: "No effect",
          165: "No effect", 191: "No effect", 117: "Blocked", 48: "Blocked by Mist", 115: "Blocked by Safeguard",
          118: "HP already full", 32: "Already asleep", 96: "Already confused", 110: "Already paralyzed",
          150: "Already poisoned", 126: "Already has a Substitute", 127: "HP too low", 154: "Gift refused"}
STATUS = {167: "Asleep", 148: "Poisoned", 149: "Badly poisoned", 188: "Burned", 65: "Frozen", 108: "Paralyzed",
          94: "Confused", 186: "Seeded", 122: "In love", 114: "Trapped", 160: "Trapped", 83: "Trapped", 183: "Trapped",
          174: "Can't escape", 30: "Nightmare", 103: "Cursed", 82: "Move disabled", 50: "Encored"}
TAGS = {41: "Crit", 37: "Super effective", 68: "Not very effective", 62: "One-hit KO", 98: "Endured"}
NOTES = {35: "Rain", 47: "Mist up", 57: "Attack maxed", 53: "Storing energy",
         60: "Type changed", 61: "Transformed", 63: "Both faint in 3 turns", 69: "Dragged out",
         70: "HP shared", 73: "Copied stats", 75: "Sp. Def up", 76: "Defense up", 78: "Fell asleep",
         79: "Fell asleep", 88: "Crit chance up", 97: "Braced", 104: "Stats reset",
         106: "Took aim", 112: "Spikes out", 116: "Protected", 124: "Substitute up",
         125: "Hit the Substitute", 128: "Hits in 2 turns", 130: "Destiny Bond set", 132: "Foe identified",
         136: "Coins", 138: "Sunny", 163: "Safeguard up", 172: "Seeds gone",
         173: "Spikes gone", 178: "Sandstorm", 180: "Status healed", 46: "Sketched", 133: "Learned a move"}
STATS = {141: "down", 142: "way down", 143: "up", 144: "way up"}
CAPPED = {99: "Can't go higher", 100: "Can't go lower"}
# Damage that isn't from a move (poison, burn, Leech Seed, Nightmare, Curse, trapping, weather, Spikes,
# Perish Song, held items): the move before it is over, and the HP change isn't its doing.
RESIDUAL = {44, 189, 187, 31, 139, 161, 162, 179, 33, 34, 58, 59, 176, 177, 113, 40, 64, 72, 49, 74, 89, 155}
STAT_NAMES = {"ATTACK": "Attack", "DEFENSE": "Defense", "SPEED": "Speed", "SPCL. ATK": "Sp. Atk",
              "SPCL.ATK": "Sp. Atk", "SPCL. DEF": "Sp. Def", "SPCL.DEF": "Sp. Def", "ACCURACY": "Accuracy",
              "EVASIVENESS": "Evasion", "EVASION": "Evasion"}
WAIT_CMD = 0x5A                           # the step between turns, while both sides pick
SIDES = ("red", "blue")


def _key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def load_moves(path: str = MOVES_JSON) -> list:
    """Move names as shown on the overlay, by move id (index 0 unused)."""
    with open(path, encoding="utf-8") as f:
        return [""] + [m["name"] for m in json.load(f)]


def decode_hp(raw: bytes, side: int, at: int = SIDE_HP) -> tuple:
    """(kind, HP change) of one side's 24-byte record; `at` is where the two records start in raw."""
    kind = raw[at + 24 * side + 22]
    delta = struct.unpack_from(">f", raw, at + 24 * side + 12)[0]
    return kind, delta if kind in HP_KINDS and -1e4 < delta < 1e4 else 0


def decode(raw: bytes) -> dict:
    """One 0x280-byte step: actor side, command, text side, [(text id, text)], [(kind, HP change)] per side."""
    n = min(raw[0x1EA], 3)
    texts = [(struct.unpack_from(">H", raw, 0x1EC + 2 * i)[0],
              raw[0x68 + 0x80 * i:0xE8 + 0x80 * i].split(b"\0")[0].decode("latin-1")) for i in range(n)]
    hp = [(kind, int(round(delta))) for kind, delta in (decode_hp(raw, s) for s in (0, 1))]
    return {"side": raw[0] & 1, "cmd": struct.unpack_from(">H", raw, 4)[0], "tside": raw[0x1E8] & 1,
            "texts": texts, "hp": hp}


class MoveFeed:
    """Folds the steps into the last KEEP moves. Each: {"id", "side", "who", "move", "parts"}, where a
    part is {"k": dmg|heal|miss|fail|status|stat|tag|note|self|ko, "t": text}."""

    def __init__(self, names=("", ""), moves=None):
        self.names = names
        self.moves = load_moves() if moves is None else moves
        self.by_key = {_key(m): m for m in self.moves if m}
        self.entries: list = []
        self.cur = None
        self.count = 0
        self.last_move = [None, None]

    # ------------------------------------------------------------ steps in
    def add(self, step: dict, chosen=(0, 0)):
        ids = [i for i, _ in step["texts"]]
        if step["cmd"] == WAIT_CMD:
            self.cur = None
            return
        if RESIDUAL & set(ids):
            self.cur = None
            return
        for s in (0, 1):                                  # kind 6: that side's turn begins
            if step["hp"][s][0] == 6 and self.cur and self.cur["side"] != SIDES[s]:
                self.cur = None
        ts = step["tside"]
        for tid, text in step["texts"]:
            if tid in USED:
                self._start(ts, self._move_in(text))
            elif tid == 129 and not (self.cur and self.cur["move"] == "Future Sight" and 181 in ids):
                hurt = [s for s in (0, 1) if step["hp"][s][1] < 0]      # lands turns later, as its own line
                self._start(1 - hurt[0] if hurt else ts, "Future Sight")
            elif tid in (53, 54):                         # Bide: no "used" line on these turns
                if not (self.cur and self.cur["side"] == SIDES[ts] and not self.cur["parts"]):
                    self._start(ts, "Bide")
                if tid == 53:
                    self._part("note", NOTES[53])
            elif tid in CHARGE:
                if not (self.cur and self.cur["move"] == CHARGE[tid][0]):
                    self._start(ts, CHARGE[tid][0])
                self._part("note", CHARGE[tid][1])
            elif tid in LOST:
                self._start(ts, self._chosen(ts, chosen, tid))
                self.cur["lost"] = True
                self._part("fail", LOST[tid])
            elif self.cur:
                self._text(tid, text, ts)
        if self.cur:
            self._hp(step["hp"], ids)

    def _start(self, side: int, move):
        c = self.cur
        if c and c["side"] == SIDES[side] and move and (c.get("lost") or not c["parts"]):
            # Snore or Sleep Talk after "is fast asleep", or a move called by Metronome, Mirror Move,
            # Sleep Talk: the same turn, so the same line
            if not c.get("lost") and c["move"] != move:
                c["via"] = c["move"]
            c.update(move=move, parts=[], lost=False)
        else:
            self.count += 1
            self.cur = c = {"id": self.count, "side": SIDES[side], "who": self.names[side], "move": move or "",
                            "via": "", "parts": [], "lost": False, "dmg": 0, "hits": 0, "heal": 0, "own": 0}
            self.entries = (self.entries + [c])[-KEEP:]
        if move:
            self.last_move[side] = move

    def _chosen(self, side, chosen, tid):
        if tid == 84:                                     # Hyper Beam's rest turn: nothing was picked
            return self.last_move[side]
        i = chosen[side]
        return self.moves[i] if 0 < i < len(self.moves) else None

    def _move_in(self, text: str):
        """The move named at the end of "X's MOVE!", "X's MOVE attack!" or "X used MOVE!"."""
        t = text.replace("\n", " ").strip()
        m = re.search(r"used (.+)!$", t)
        if m and _key(m.group(1)) in self.by_key:
            return self.by_key[_key(m.group(1))]
        words = re.sub(r"( attack)?!$", "", t).split(" ")
        for n in range(min(3, len(words)), 0, -1):        # longest name first
            if (k := _key(" ".join(words[-n:]))) in self.by_key:
                return self.by_key[k]
        return None

    # ------------------------------------------------------------ results
    def _part(self, kind: str, text: str, at=None):
        p = {"k": kind, "t": text}
        if text and p not in self.cur["parts"]:
            self.cur["parts"].insert(len(self.cur["parts"]) if at is None else at, p)

    def _text(self, tid: int, text: str, ts: int):
        c = self.cur
        own = c["side"] == SIDES[ts]
        if tid in MISSED:
            self._part("miss", MISSED[tid])
        elif tid in FAILED:
            self._part("fail", FAILED[tid])
        elif tid in STATUS:
            self._part("status", STATUS[tid])
        elif tid in TAGS:
            self._part("tag", TAGS[tid])
        elif tid in STATS:
            name = next((v for k, v in STAT_NAMES.items() if k in text.upper()), None)
            if name:
                self._part("stat", ("" if own else "Foe ") + f"{name} {STATS[tid]}")
        elif tid in CAPPED:
            self._part("fail", CAPPED[tid])
        elif tid == 107:
            m = re.search(r"(\d+)", text)
            if m:
                self._part("note", "Magnitude " + m.group(1))
        elif tid == 111 and not own:
            self._part("ko", "KO")
        elif tid in NOTES:
            self._part("note", NOTES[tid])

    def _hp(self, hp, ids):
        c = self.cur
        me = SIDES.index(c["side"])
        own, foe = hp[me], hp[1 - me]
        if foe[1] < 0:
            c["dmg"] -= foe[1]
            c["hits"] += 1
            self._number("dmg", f"\u2212{c['dmg']} HP" + (f" ({c['hits']} hits)" if c["hits"] > 1 else ""), 0)
        elif foe[1] > 0:                                  # Present, Pain Split
            self._part("heal", f"Foe +{foe[1]} HP")
        if own[1] > 0:
            c["heal"] += own[1]
            self._number("heal", f"+{c['heal']} HP", 1 if c["dmg"] else 0)
        elif own[1] < 0:
            if own[0] == 3:
                self._part("self", "KO'd itself")
            else:
                c["own"] -= own[1]
                self._number("self", f"Lost {c['own']} HP", None)

    def _number(self, kind: str, text: str, at):
        """A running total: replaces this move's earlier number of the same kind."""
        for p in self.cur["parts"]:
            if p["k"] == kind:
                p["t"] = text
                return
        self._part(kind, text, at)

    def view(self) -> list:
        return [{k: e[k] for k in ("id", "side", "who", "move", "via")} | {"parts": [dict(p) for p in e["parts"]]}
                for e in self.entries]


class ShownHp:
    """The HP the game's own bars show. The fighters' records change as soon as a turn is worked out,
    seconds before the hit is played, so showing those gives the result away. This starts from the HP both
    bars agreed on at the last menu and applies each step's change as the bar on screen moves."""

    def __init__(self, hp):
        self.base = [float(v) for v in hp]  # HP before the step on screen
        self.full = [0.0, 0.0]              # that step's whole change
        self.left = [0.0, 0.0]              # the part the bar has not moved yet

    def step(self, raw: bytes):
        """A new step comes on screen (its ring record): the one before it is over."""
        for s in (0, 1):
            self.base[s] = max(0.0, self.base[s] + self.full[s])
            self.full[s] = self.left[s] = float(decode_hp(raw, s)[1])

    def live(self, raw: bytes):
        """The live copy's two side records, every frame."""
        for s in (0, 1):
            if self.left[s]:
                kind, delta = decode_hp(raw, s, 0)
                if kind in HP_KINDS and abs(delta) <= abs(self.left[s]):
                    self.left[s] = delta

    def moving(self) -> bool:
        return any(self.left)

    def sync(self, hp):
        """A menu is up and the bars are still: they show the real HP."""
        self.base, self.full, self.left = [float(v) for v in hp], [0.0, 0.0], [0.0, 0.0]

    def view(self) -> list:
        # rounded down, like the number in the game's own box while its bar moves (234.6 shows as 234)
        return [max(0, int(self.base[s] + self.full[s] - self.left[s] + 0.001)) for s in (0, 1)]


class FeedReader:
    """Pulls new steps out of the running game. `emu` needs r8, r32 and read; call tick() every frame.
    With `hp` (both sides' HP now) it also follows the HP on screen, in `shown`."""

    def __init__(self, emu, base: int, names, moves=None, hp=None):
        self.emu, self.base = emu, base
        self.feed = MoveFeed(names, moves)
        self.shown = ShownHp(hp or (0, 0))
        self.held = None                    # the step on screen, until its HP change has been shown
        self.at = emu.r8(base + SHOWN)      # may be leftover memory until the battle clears it: see tick()

    def tick(self):
        now = self.emu.r8(self.base + SHOWN)
        if now != self.at:
            if now >= STEPS or self.at >= STEPS or (now - self.at) % STEPS > 4:   # not set up yet, or cleared: follow from here
                self.at = now
                return
            chosen = [self.emu.r8(self.emu.r32(self.base - 8 + 4 * s) + 1) for s in (0, 1)]
            while self.at != now:
                raw = self.emu.read(self.base + RING + self.at * STEP, STEP)
                self._release()
                self.shown.step(raw)
                self.held = (decode(raw), chosen)
                self.at = (self.at + 1) % STEPS
        if self.shown.moving():
            self.shown.live(self.emu.read(self.base + LIVE + SIDE_HP, 48))
        if not self.shown.moving():         # never list damage, healing or a KO before the bar has moved
            self._release()

    def _release(self):
        if self.held:
            held, self.held = self.held, None
            self.feed.add(*held)
