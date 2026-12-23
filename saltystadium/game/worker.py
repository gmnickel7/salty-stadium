"""Game worker: one emulator in its own process, driven by JSON lines on stdin.

Commands (one JSON object per line), each answered with one JSON line:
  {"cmd": "load", "red": FighterSpec, "blue": FighterSpec}  reload the ready savestate, arm fighters
  {"cmd": "start"}                                        confirm the team order; the fight runs
  {"cmd": "poll"}                                         state snapshot
  {"cmd": "shot", "path": P}                              screenshot
  {"cmd": "quit"}
The emulator thread runs the battle by itself after "start": it writes both
fighters into the team blocks the frame the game fills them (before models
load), knocks out the reserves so the fight is 1v1, presses A then a random
C button for both pads whenever their menu is up, and reports the winner when
the battle phase byte drops back to 0.
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import struct  # noqa: E402

# ROM hook "music" (hooks/music.json): the game starts music id (word - 1) on its next frame.
MUSIC_MAILBOX = 0x800789DC
# The team screen keeps retriggering sound 58 of the sound bank whose list the game keeps at
# *0x800D4DA8: a low 30 Hz "rotor" buzz under the betting music. While bets are open that
# entry is set to null (the game then skips it); it is put back before the fight starts.
SFX_LIST_PTR, BUZZ_SFX = 0x800D4DA8, 58
# ROM hook "battlemusic": the game's next music start plays (word - 1) instead, once. The game starts
# exactly one song when a fight begins (and a victory jingle at the end), so this picks the fight's music.
BATTLE_OVERRIDE = 0x80077310   # hooks/battlemusic.json (osInitRdb)
# The battle setup record (pointer at 0x8009DF70) holds the arena ("stage") at +0x14 as a halfword.
# In the ready save it is already set (28, Free Battle); the battle reads it when it starts, so
# writing it after loading the save picks the arena. No ROM patch needed (checked for all 30).
BATTLE_SETUP_PTR, STAGE_OFF = 0x8009DF70, 0x14
# Every battle arena (the game's stage numbers 0-29, BattleSetup_GetStageForRoom in the decomp).
ARENAS = {   # names checked against a screenshot of every arena (2026-12-21)
    0: "Falkner's Gym", 1: "Bugsy's Gym", 2: "Whitney's Gym", 3: "Morty's Gym", 4: "Jasmine's Gym",
    5: "Chuck's Gym", 6: "Pryce's Gym", 7: "Clair's Gym", 8: "Team Rocket Hideout",
    9: "Elite Four: Will", 10: "Elite Four: Koga", 11: "Elite Four: Bruno", 12: "Elite Four: Karen",
    13: "Champion Lance", 14: "Lt. Surge's Gym", 15: "Sabrina's Gym", 16: "Erika's Gym", 17: "Janine's Gym",
    18: "Misty's Gym", 19: "Brock's Gym", 20: "Blaine's Gym", 21: "Blue's Gym", 22: "Mt. Silver (Red)",
    23: "Little Cup Stadium", 24: "Challenge Cup Stadium", 25: "Poké Cup Stadium", 26: "Prime Cup Stadium",
    27: "Earl's Academy", 28: "Free Battle Stadium", 29: "Rival Battle Arena",
}
# Stadium 2 battle themes (Stadium cups, Gym Leader Castle, rival, Free Battle); see data/music.json
# 0x3c and 0x46 (Rival battle) left out of both lists (the owner 2026-12-21: a short part loops over and over)
BATTLE_SONGS = [0x1, 0x2, 0x4, 0x5, 0x6, 0x9, 0xa, 0xb, 0xc, 0xe, 0xf, 0x10, 0x11, 0x16, 0x17, 0x18, 0x1a, 0x3a, 0x3b, 0x3d, 0x41, 0x43, 0x47, 0x5a]
# Stadium 2 music ids that keep playing as full songs (surveyed: jingles, fanfares and crowd loops left out)
SONGS = [0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9, 0xa, 0xb, 0xc, 0xd, 0xe, 0xf, 0x10, 0x11, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1e, 0x21, 0x22, 0x23, 0x24, 0x25, 0x28, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f, 0x30, 0x33, 0x34, 0x36, 0x3a, 0x3b, 0x3d, 0x3e, 0x3f, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x47, 0x48, 0x4d, 0x4e, 0x50, 0x54, 0x55, 0x56, 0x57, 0x58, 0x5a, 0x5b, 0x5c, 0x5d, 0x5e]

# Victory music (the owner 2026-12-21): after a KO the game keeps running through the victory screen and
# plays one of these, picked at random, instead of its own battle-end jingle. All are the game's own
# winning tracks, identified from the decomp (where each is played) and checked in the emulator:
# 0x26 Battle End, 0x27 Victory!, 0x37 You Won! (Mini-Game), 0x39 Mini-Game Champion,
# 0x4a You Passed Earl's Test!, 0x4f Mini-Game Champion Prize, 0x53 Clear!, 0x58 Castle Clear,
# 0x59 Obtained a Rare Pokemon!, 0x5f Castle Clear (short), 0x60 Stadium Cup Final Winner,
# 0x61 Victory! (Rival). Names in data/music.json.
VICTORY_SONGS = [0x26, 0x27, 0x37, 0x39, 0x4a, 0x4f, 0x53, 0x58, 0x59, 0x5f, 0x60, 0x61]
# After a KO the game plays its battle-end jingle (0x26), then about a second later starts its result
# music (0x27) on its own. The pick goes in when the jingle gives way (so it isn't cut off and restarted),
# and goes in again if the game starts something else over it. Byte 0x8011F300 = sequence playing = id + 0x27.
SEQ_NOW, SEQ_BASE, BATTLE_END = 0x8011F300, 0x27, 0x26

from fighters import BLOCK, LEAD_SPECIES, MODE, PHASE_OFF, TEAM_OFF, TEAM_PTRS, block_bytes, type_addr  # noqa: E402
from m64 import Emu  # noqa: E402
from movefeed import FeedReader  # noqa: E402
from hprule import long_fight_winner  # noqa: E402

LONG_FIGHT_WHYS = ("turn limit", "no damage", "tie on HP")
C_BUTTONS = ("CU", "CL", "CR", "CD")
SLOT_BUTTON = ("CU", "CR", "CD", "CL")     # move slot 0..3 -> its C button (checked in game)
STALL_FRAMES = 60 * 90   # no battle menu on either side for 90 s of game time: report a stalled fight
# A fight that stops moving: no move picked on either side and no HP change for this long (game time),
# even with a menu up. Normal turns take about 20 s; locked moves (Rollout, Outrage) still change HP.
NO_PROGRESS_FRAMES = 60 * 75
NO_PROGRESS_S = 75.0     # the same limit in real seconds: the live game runs a little under 60 frames a second
# Menu byte 0x09: the game shows a message and waits for a button. It comes up when a picked move is
# refused (2026-12-23, match 814: "The move is DISABLED!"; also Encore'd or out-of-PP picks). The worker
# presses A to clear it, then picks another move. A message is never progress.
MENU_MESSAGE = 0x09

# Long fights (2026-12-21: the 10-minute timeouts were fights where neither side could land a real hit).
# LONG_FIGHT_RULE decides how a fight that hits TURN_LIMIT, or goes NO_DAMAGE_TURNS turns without
# either side losing HP, ends:
#   "hp"   - the fighter with more actual HP left wins (raw HP points, not a share of max HP;
#            the owner, 2026-12-22); exactly equal is a tie. See hprule.py.
#   "draw" - no winner, every bet is refunded
#   "off"  - no turn limit (the director's 10-minute timeout still applies); no-damage fights refund
LONG_FIGHT_RULE = "hp"     # the owner picked "Higher HP % wins" and OK'd it in writing (2026-12-21)
TURN_LIMIT = 20
NO_DAMAGE_TURNS = 8


class Worker:
    def __init__(self, rom, ready_state, seed=None, realtime=False):
        self.emu = Emu(rom, workdir=os.environ.get("M64_WORKDIR"), count_per_op=1)
        if os.environ.get("SALTY_AUDIO_DEVICE"):   # silent on the owner's speakers, still on stream
            from audio_route import route
            print(route(os.getpid(), os.environ["SALTY_AUDIO_DEVICE"]), file=sys.stderr, flush=True)
        self.ready = ready_state
        self.rng = random.Random(seed)
        self.realtime = realtime
        self.lock = threading.Lock()
        self.state = "idle"
        self.fight = None
        self.heartbeat = 0
        self.log = []
        self._buzz = None            # (address, entry) of the muted team-screen buzz sound
        self._go = threading.Event()
        self._waiting = 0            # command threads waiting for the lock; the loop yields to them
        self.snapshot = {"state": "idle", "heartbeat": 0}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ---------------------------------------------------------- emulator thread
    def _loop(self):
        e = self.emu
        while True:
            self._go.wait()
            if self._waiting:
                time.sleep(0.001)
                continue
            with self.lock:
                if self.state == "loaded":       # bets open: keep the game running so its music plays
                    e.step(1)
                elif self.state == "finished" and self.fight.get("victory_song") is not None:
                    e.step(1)                    # victory screen: keep the game running with its victory track
                    self._victory_music()
                elif self.state not in ("starting", "fighting", "ending"):
                    self._go.clear()
                    continue
                else:
                    self._tick()
            if self.realtime:
                time.sleep(1 / 60)

    def _pp(self, side):
        """PP left on each move slot (the battle updates the team block live; top 2 bits are PP Ups)."""
        return [b & 0x3F for b in self.emu.read(self.fight["team"][side] + 0x18, 4)]

    def _hp(self, side):
        t = self.fight["team"][side]
        return self.emu.r16(t + 0x26), self.emu.r16(t + 0x28)

    def _locate(self):
        """Team blocks from the static player-record pointers; None until both are filled."""
        e = self.emu
        teams = []
        for ptr in TEAM_PTRS:
            p = e.r32(ptr)
            if not 0x80134470 <= p < 0x80800000:
                return None
            teams.append(p + TEAM_OFF)
        if not (e.r8(teams[0]) and e.r8(teams[1])):
            return None
        return tuple(teams)

    def _lead_copies(self, species):
        """Every 0x58-byte fighter record of this species in the heap (the menus keep several copies
        of each side's rentals; the battle builds its own from them)."""
        mem = struct.pack(">%dI" % (len(self.emu.rdram)), *self.emu.rdram)
        out, i = [], mem.find(bytes([species, 0]), 0x134470)
        while i != -1 and i < 0x800000 - BLOCK:
            if mem[i + 0x1D] == 100 and 0x41 <= mem[i + 0x34] <= 0x5A and mem[i + 0x26:i + 0x28] == mem[i + 0x28:i + 0x2A]:
                out.append(0x80000000 + i)
            i = mem.find(bytes([species, 0]), i + 1)
        return out

    def _find_phase(self, teams):
        """The battle context holds the two team pointers side by side; menu bytes sit after them."""
        mem = struct.pack(">%dI" % (len(self.emu.rdram)), *self.emu.rdram)
        pat = struct.pack(">II", *teams)
        i = mem.find(pat, 0x134470)
        while i != -1 and i % 4:
            i = mem.find(pat, i + 1)
        if i == -1:
            return None
        base = 0x80000000 + i
        return base + PHASE_OFF[0], base + PHASE_OFF[1]

    def _tick(self):
        e, f = self.emu, self.fight
        e.step(1)
        self.heartbeat += 1
        f["frames"] += 1
        if not f["written"]:
            teams = self._locate()
            if teams:
                f["team"] = teams
                for side, key in ((0, "red"), (1, "blue")):
                    base = teams[side]
                    e.write(base, block_bytes(f[key], e.read(base, BLOCK)))
                    for i in range(1, 6):  # reserves fainted: the battle ends when the lead faints
                        e.w16(base + BLOCK * i + 0x26, 0)
                f["written"] = True
                f["last_menu"] = f["last_progress"] = f["frames"]
                f["last_progress_t"] = time.monotonic()
                f["phase"] = self._find_phase(teams)
                if not f["phase"]:
                    self._finish(None, "battle context not found")
                    return
                self._feed_start()
                self.state = "fighting"
                self.log.append(f"{f['red']['name']} vs {f['blue']['name']}")
            elif f["frames"] > 1800:
                self._finish(None, "fighters never loaded")
            return
        self._feed_tick()
        phase = e.r8(f["phase"][0])
        self._shown_tick(phase)
        if phase in (1, 2) or e.r8(f["phase"][1]) in (1, 2):
            f["last_menu"] = f["frames"]
        elif f["frames"] - f["last_menu"] > STALL_FRAMES:
            if os.environ.get("SALTY_DEBUG_DIR"):
                e.screenshot(os.path.join(os.environ["SALTY_DEBUG_DIR"], f"stall_{int(time.time())}.png"))
            self._finish(None, f"no menu for {STALL_FRAMES // 60} s (phase {phase:#x}, {e.r8(f['phase'][1]):#x})")
            return
        if f["frames"] - f["last_progress"] > NO_PROGRESS_FRAMES or \
                time.monotonic() - f["last_progress_t"] > NO_PROGRESS_S:
            if os.environ.get("SALTY_DEBUG_DIR"):
                e.screenshot(os.path.join(os.environ["SALTY_DEBUG_DIR"], f"stall_{int(time.time())}.png"))
            self._finish(None, f"stalled: no move or HP change for {round(NO_PROGRESS_S)} s "
                               f"(turn {f['turns']}, menus {phase:#x}, {e.r8(f['phase'][1]):#x})")
            return
        if phase:
            f["seen_phase"] = True
        for port, addr in ((0, f["phase"][0]), (1, f["phase"][1])):
            b = e.r8(addr)
            if b == MENU_MESSAGE and f["chosen"][port] is not None and not f["refused_now"][port]:
                f["refused"][port].add(f["chosen"][port])    # the game turned that pick down this turn
                f["refused_now"][port] = True
            elif b not in (1, 2, MENU_MESSAGE):
                f["armed"][port] = True          # its last pick went through: the next one is a new turn
                f["refused"][port].clear()
            if b == 1:
                f["refused"][port].clear()
        hp = [self._hp(0)[0], self._hp(1)[0]]
        if hp != f["last_hp"]:
            prev = f["last_hp"]
            f["last_progress"], f["last_progress_t"] = f["frames"], time.monotonic()
            if prev and (hp[0] < prev[0] or hp[1] < prev[1]):
                f["hit_turn"] = f["turns"]           # someone lost HP this turn
            for side in (0, 1):          # who knocked out whom, with which move and how much HP it took
                if prev and prev[side] > 0 and hp[side] == 0:
                    f["kos"][("red", "blue")[side]] = {"by_slot": f["chosen"][1 - side],
                                                      "own_slot": f["chosen"][side], "dmg": prev[side]}
            f["last_hp"] = hp
        if self.state == "fighting" and 0 in hp:
            self.state = "ending"
        if f["seen_phase"] and phase == 0 and self.state == "ending":
            winner = None if hp == [0, 0] else ("red" if hp[0] else "blue")
            self._finish(winner, "ko" if winner else "double ko")
            return
        # Both pads: every 20 frames, A opens BATTLE (menu 1), a random C button picks a move (menu 2)
        # Only moves with PP left are picked; a fighter with no PP at all loses (both: a draw),
        # instead of the game's Struggle.
        if f["frames"] >= f["next_input"] and self.state == "fighting" and self._long_fight(phase):
            return
        if f["frames"] >= f["next_input"]:
            pressed = False
            for port, addr in ((0, f["phase"][0]), (1, f["phase"][1])):
                ph = e.r8(addr)
                if ph == MENU_MESSAGE:                 # a refused pick: clear the message, pick again
                    e.set_buttons(port, _BTN["A"])
                    pressed = True
                    continue
                if ph == 2:
                    f["refused_now"][port] = False
                    slots = [i for i, p in enumerate(self._pp(port)) if p]
                    if not slots:
                        other = 1 - port
                        if not any(self._pp(other)):
                            self._finish(None, "both out of PP")
                        else:
                            self._finish(("red", "blue")[other], "out of PP")
                        return
                if ph in (1, 2):
                    if ph == 2:
                        # moves the game refused this turn (Disable, Encore) are skipped; if every move
                        # with PP was refused, try them again (the stall check is the backstop)
                        slot = self.rng.choice([i for i in slots if i not in f["refused"][port]] or slots)
                        f["chosen"][port] = slot
                    e.set_buttons(port, _BTN["A" if ph == 1 else SLOT_BUTTON[slot]])
                    pressed = True
                    if ph == 2 and f["armed"][port]:
                        f["armed"][port] = False
                        f["picks"][port] += 1
                        f["turns"] = max(f["picks"])
                        f["last_progress"], f["last_progress_t"] = f["frames"], time.monotonic()
            if pressed:
                e.step(4)
                e.set_buttons(0, 0)
                e.set_buttons(1, 0)
            f["next_input"] = f["frames"] + 20

    # Recent moves feed (movefeed.py). It only reads the game's memory, and any problem just switches
    # the feed off for this fight: it can never end or change a fight.
    def _feed_start(self):
        f = self.fight
        f["feed"] = None
        try:
            f["feed"] = FeedReader(self.emu, f["phase"][0] - PHASE_OFF[0], (f["red"]["name"], f["blue"]["name"]),
                                   hp=(self._hp(0)[0], self._hp(1)[0]))
        except Exception as exc:
            print(f"moves feed off: {exc!r}", file=sys.stderr, flush=True)

    def _feed_tick(self):
        reader = self.fight.get("feed")
        if reader:
            try:
                reader.tick()
            except Exception as exc:
                self.fight["feed"] = None
                print(f"moves feed off: {exc!r}", file=sys.stderr, flush=True)

    # HP for the overlay: what the game's own bars show, never the fighters' records, which already hold
    # the result of a turn the viewers have not seen yet. If the feed is off, the HP at the last menu.
    def _shown_tick(self, phase):
        f, reader = self.fight, self.fight.get("feed")
        at_menu = phase in (1, 2) and self.emu.r8(f["phase"][1]) in (1, 2)
        if at_menu and not (reader and reader.shown.moving()):
            hp = [self._hp(0)[0], self._hp(1)[0]]
            if reader:
                reader.shown.sync(hp)
            f["shown"] = hp
        elif reader:
            f["shown"] = reader.shown.view()

    def _long_fight(self, phase) -> bool:
        """At a command menu: end a fight past TURN_LIMIT, or with no damage for NO_DAMAGE_TURNS turns."""
        f = self.fight
        if phase != 1:
            return False
        dry = f["turns"] - f["hit_turn"] >= NO_DAMAGE_TURNS
        limit = LONG_FIGHT_RULE != "off" and f["turns"] >= TURN_LIMIT
        if not (dry or limit):
            return False
        why = "no damage" if dry and not limit else "turn limit"
        if LONG_FIGHT_RULE != "hp":
            self._finish(None, why)
            return True
        winner = long_fight_winner(self._hp(0)[0], self._hp(1)[0])     # raw HP left, both read now
        self._finish(winner, why if winner else "tie on HP")
        return True

    def _finish(self, winner, why):
        self.state = "finished"
        self.fight["winner"] = winner
        self.fight["why"] = why
        self.log.append(f"result: {winner or 'draw'} ({why})")
        if why in ("ko", "double ko", "out of PP", "both out of PP") or (winner and why in LONG_FIGHT_WHYS):
            self.fight.update(victory_song=self.rng.choice(VICTORY_SONGS), vframes=0, vnext=0, vwrites=0)
            return                       # _go stays set: the loop keeps stepping while it plays
        self._go.clear()

    def _victory_music(self):
        """Each frame on the victory screen: start the picked track, and again if the game replaces it."""
        f = self.fight
        f["vframes"] += 1
        playing = self.emu.r8(SEQ_NOW) - SEQ_BASE
        if f["vframes"] < f["vnext"] or playing == f["victory_song"] or f["vwrites"] >= 3:
            return
        if playing == BATTLE_END and f["vframes"] < 240:     # let the game's KO jingle finish its moment
            return
        self.emu.w32(MUSIC_MAILBOX, f["victory_song"] + 1)
        f["vwrites"] += 1
        f["vnext"] = f["vframes"] + 30                       # give the game a moment to start it

    # ---------------------------------------------------------- commands
    def _mute_buzz(self):
        """Null sound 58's entry while bets are open (see SFX_LIST_PTR); remembers the old value."""
        base = self.emu.r32(SFX_LIST_PTR)
        self._buzz = None                # a load restores the saved state, so nothing is muted yet
        if 0x80000000 <= base < 0x80800000:
            addr = base + 4 * BUZZ_SFX
            old = self.emu.r32(addr)
            if 0x80000000 <= old < 0x80800000:
                self._buzz = (addr, old)
                self.emu.w32(addr, 0)

    def _unmute_buzz(self):
        if self._buzz:
            addr, old = self._buzz
            self.emu.w32(addr, old)
            self._buzz = None

    def _exclusive(self):
        worker = self

        class _Ctx:
            def __enter__(self):
                worker._waiting += 1
                worker.lock.acquire()

            def __exit__(self, *exc):
                worker.lock.release()
                worker._waiting -= 1
        return _Ctx()

    def handle(self, msg):
        cmd = msg.get("cmd")
        if cmd == "load":
            with self._exclusive():
                self.emu.load_state(self.ready)
                copies = [self._lead_copies(species) for species in LEAD_SPECIES]  # find all before writing
                for addrs, key in zip(copies, ("red", "blue")):
                    for addr in addrs:
                        self.emu.write(addr, block_bytes(msg[key], self.emu.read(addr, BLOCK)))
                for key in ("red", "blue"):                  # this fight's random types, if any
                    t = msg[key].get("types")
                    if t:
                        self.emu.write(type_addr(msg[key]["species"]), bytes(t[:2]))
                self.fight = {"red": msg["red"], "blue": msg["blue"], "written": False, "frames": 0,
                              "seen_phase": False, "last_hp": None, "next_input": 0, "turns": 0,
                              "winner": None, "why": None, "chosen": [None, None], "kos": {},
                              "picks": [0, 0], "armed": [True, True], "refused": [set(), set()], "refused_now": [False, False],
                              "last_progress_t": time.monotonic(), "hit_turn": 0, "last_progress": 0}
                self.state = "loaded"
                song = self.rng.choice(SONGS)
                self.emu.w32(MUSIC_MAILBOX, song + 1)   # a random song while bets are open
                arena = msg.get("arena")
                if arena not in ARENAS:
                    arena = self.rng.choice(list(ARENAS))
                setup = self.emu.r32(BATTLE_SETUP_PTR)
                if setup:                                     # this fight's arena (read when the battle starts)
                    self.emu.write(setup + STAGE_OFF, arena.to_bytes(2, "big"))
                self._mute_buzz()
                self._go.set()
                self.log = []
            return {"ok": True, "song": song, "arena": arena, "arena_name": ARENAS[arena]}
        if cmd == "start":
            with self._exclusive():
                if self.state != "loaded":
                    return {"ok": False, "error": f"cannot start from {self.state}"}
                self._unmute_buzz()
                fight_song = self.rng.choice(BATTLE_SONGS)   # replaces the battle's own opening song
                self.emu.w32(BATTLE_OVERRIDE, fight_song + 1)
                for port in (0, 1):                    # "Is this OK?" -> Yes on both pads
                    self.emu.set_buttons(port, _BTN["A"])
                self.emu.step(4)
                for port in (0, 1):
                    self.emu.set_buttons(port, 0)
                self.emu.step(2)
                self.state = "starting"
                self._go.set()
            return {"ok": True, "song": fight_song}
        if cmd == "poll":
            with self._exclusive():
                out = {"ok": True, "state": self.state, "heartbeat": self.heartbeat,
                       "log": self.log[:]}
                self.log.clear()
                if self.fight and self.fight["written"]:
                    out["hp"] = [self._hp(0), self._hp(1)]
                    out["phase"] = self.emu.r8(self.fight["phase"][0]) if self.fight.get("phase") else None
                    if self.state != "finished":     # the HP on screen now (the end of a fight shows the real HP)
                        out["shown"] = self.fight.get("shown") or [h[1] for h in out["hp"]]
                    out["turns"] = self.fight["turns"]
                    if self.fight.get("feed"):
                        out["moves"] = self.fight["feed"].feed.view()   # last 3 moves and what they did
                    out["mode"] = self.emu.r32(MODE)
                if self.state == "finished":
                    out["winner"] = self.fight["winner"]
                    out["why"] = self.fight["why"]
                    out["kos"] = self.fight.get("kos", {})
                    out["victory_song"] = self.fight.get("victory_song")
            return out
        if cmd == "shot":
            with self._exclusive():
                self.emu.screenshot(msg["path"])
            return {"ok": True}
        if cmd == "quit":
            self.emu.stop()
            return {"ok": True, "bye": True}
        return {"ok": False, "error": f"unknown command {cmd}"}


from m64 import BUTTONS as _BTN  # noqa: E402


def main():
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from saltystadium.priority import boost
        boost()
    except Exception:
        pass
    rom, ready = sys.argv[1], sys.argv[2]
    w = Worker(rom, ready, realtime=os.environ.get("SALTY_REALTIME") == "1")
    print(json.dumps({"ok": True, "ready": True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            out = w.handle(json.loads(line))
        except Exception as e:  # report, keep serving
            out = {"ok": False, "error": repr(e)}
        print(json.dumps(out), flush=True)
        if out.get("bye"):
            break


if __name__ == "__main__":
    main()
