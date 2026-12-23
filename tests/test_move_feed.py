"""Recent moves feed: battle steps in, "who used what and what it did" out (game/movefeed.py, overlay.py)."""
import struct
import sys
import unittest
from pathlib import Path

from saltystadium.events import EventBus
from saltystadium.overlay import OverlayState, bet_shares
from tests import TempDir
from tests.test_core import bet, make

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "saltystadium" / "game"))
from movefeed import RING, LIVE, SHOWN, SIDE_HP, STEP, FeedReader, MoveFeed, decode  # noqa: E402


def raw(side=0, cmd=0, texts=(), red=(0, 0), blue=(0, 0), tside=0):
    """A step as the game stores it."""
    b = bytearray(STEP)
    b[0] = side
    struct.pack_into(">H", b, 4, cmd)
    for s, (kind, delta) in enumerate((red, blue)):
        struct.pack_into(">f", b, 0x2C + 24 * s + 12, delta)
        b[0x2C + 24 * s + 22] = kind
    for i, (tid, text) in enumerate(texts):
        t = text.encode("latin-1")
        b[0x68 + 0x80 * i:0x68 + 0x80 * i + len(t)] = t
        struct.pack_into(">H", b, 0x1EC + 2 * i, tid)
    b[0x1EA], b[0x1E8] = len(texts), tside
    return bytes(b)


def feed(*steps, chosen=(0, 0)):
    f = MoveFeed(("RED", "BLUE"))
    for s in steps:
        f.add(decode(s), chosen)
    return [(e["side"], e["via"], e["move"], [p["t"] for p in e["parts"]]) for e in f.view()]


SURF = raw(0, 7, [(43, "RED's SURF!")], red=(6, 0))
WAIT = raw(0, 0x5A)


class Feed(unittest.TestCase):
    def test_damage(self):
        hit = raw(1, 0x0A, [(41, "A critical hit!"), (37, "It's super-effective!")], blue=(2, -124), tside=1)
        self.assertEqual(feed(SURF, raw(0, 0), hit),
                         [("red", "", "Surf", ["\u2212124 HP", "Crit", "Super effective"])])

    def test_hits_add_up(self):
        s = [raw(1, 0x0A, blue=(2, -n)) for n in (21, 22, 20)]
        self.assertEqual(feed(raw(0, 7, [(43, "RED's BONE RUSH!")]), *s)[0][3], ["\u221263 HP (3 hits)"])

    def test_names(self):
        for tid, text, move in ((101, "RED's POUND attack!", "Pound"), (185, "RED used EXTREMESPEED!", "Extreme Speed"),
                                (43, "RED's VITAL THROW!", "Vital Throw"), (166, "RED used BIDE!", "Bide"),
                                (43, "MR'S X's HI JUMP KICK!", "Hi Jump Kick")):
            self.assertEqual(feed(raw(0, 7, [(tid, text)]))[0][2], move)

    def test_miss_fail_status_heal(self):
        self.assertEqual(feed(SURF, raw(1, 0x11, [(85, "But RED's attack missed!")]))[0][3], ["Missed"])
        self.assertEqual(feed(SURF, raw(1, 0x11, [(181, "But it failed!")]))[0][3], ["Failed"])
        self.assertEqual(feed(raw(0, 7, [(43, "RED's SPORE!")]), raw(1, 0x0C, [(167, "BLUE fell asleep!")], tside=1))[0][3],
                         ["Asleep"])
        self.assertEqual(feed(raw(0, 7, [(43, "RED's RECOVER!")]), raw(0, 0, [(80, "RED regained health!")], red=(1, 180)))[0][3],
                         ["+180 HP"])

    def test_bind_line_is_a_result_not_a_new_move(self):
        got = feed(raw(1, 7, [(43, "BLUE's BIND!")], tside=1), raw(0, 0x0A, red=(2, -21)),
                   raw(0, 0, [(160, "BLUE used BIND on RED!")], tside=0))
        self.assertEqual(got, [("blue", "", "Bind", ["\u221221 HP", "Trapped"])])

    def test_stat_changes_say_whose(self):
        self.assertEqual(feed(SURF, raw(1, 0x42, [(141, "SPCL. DEF fell!")], tside=1))[0][3], ["Foe Sp. Def down"])
        self.assertEqual(feed(SURF, raw(0, 0x42, [(144, "ATTACK went way up!")], tside=0))[0][3], ["Attack way up"])

    def test_poison_is_not_the_moves_doing(self):
        got = feed(SURF, raw(1, 0x0A, blue=(2, -50)), raw(0, 60, [(44, "It's hurt by poison!")], red=(1, -30)),
                   raw(0, 0x55, red=(1, -5)))
        self.assertEqual(got[0][3], ["\u221250 HP"])

    def test_lost_turn_uses_the_picked_move(self):
        got = feed(WAIT, raw(1, 8, [(168, "BLUE is fast asleep!")], tside=1), chosen=(0, 57))
        self.assertEqual(got, [("blue", "", "Surf", ["Still asleep"])])

    def test_snore_replaces_still_asleep(self):
        got = feed(raw(0, 8, [(168, "RED is fast asleep!")]), raw(0, 7, [(185, "RED used SNORE!")]),
                   raw(1, 0x0A, blue=(2, -30)), chosen=(173, 0))
        self.assertEqual(got, [("red", "", "Snore", ["\u221230 HP"])])

    def test_charge_turn_has_no_used_line(self):
        got = feed(raw(0, 0x5B, [(185, "RED used SWAGGER!")], red=(6, 0)), raw(1, 0x11, [(85, "But RED's attack missed!")]),
                   raw(1, 7, blue=(6, 0)), raw(1, 0x16, [(81, "BLUE made a whirlwind!")], tside=1))
        self.assertEqual(got, [("red", "", "Swagger", ["Missed"]), ("blue", "", "Razor Wind", ["Charging"])])

    def test_called_move(self):
        got = feed(raw(0, 7, [(43, "RED's METRONOME!")]), raw(0, 7, [(43, "RED's SURF!")]), raw(1, 0x0A, blue=(2, -9)))
        self.assertEqual(got, [("red", "Metronome", "Surf", ["\u22129 HP"])])

    def test_keeps_three_and_unknown_lines_add_nothing(self):
        got = feed(*[SURF, WAIT] * 5, SURF, raw(1, 0, [(9999, "???")]))
        self.assertEqual(len(got), 3)
        self.assertEqual(got[-1][3], [])


class FakeEmu:
    def __init__(self):
        self.mem = bytearray(0x8000)

    def r8(self, a):
        return self.mem[a]

    def r32(self, a):
        return struct.unpack_from(">I", self.mem, a)[0]

    def read(self, a, n):
        return bytes(self.mem[a:a + n])


class Reader(unittest.TestCase):
    def test_leftover_memory_then_wrap(self):
        e, base = FakeEmu(), 0x100
        e.mem[base + SHOWN] = 0xEE                     # memory the battle hasn't set up yet
        r = FeedReader(e, base, ("RED", "BLUE"))
        r.tick()
        e.mem[base + SHOWN] = 0
        r.tick()
        self.assertEqual(r.feed.view(), [])
        e.mem[base + RING:base + RING + STEP] = SURF
        e.mem[base + SHOWN] = 1
        r.tick()
        self.assertEqual(r.feed.view()[0]["move"], "Surf")
        r.at = 29                                      # the ring wraps after step 29
        e.mem[base + RING + 29 * STEP:base + RING + 30 * STEP] = raw(1, 0x0A, blue=(2, -40))
        e.mem[base + SHOWN] = 0
        e.mem[base + LIVE + SIDE_HP:base + LIVE + SIDE_HP + 48] = raw(1, 0x0A, blue=(1, 0))[SIDE_HP:SIDE_HP + 48]
        r.tick()
        self.assertEqual(r.feed.view()[0]["parts"], [{"k": "dmg", "t": "\u221240 HP"}])

    def test_no_spoilers_until_the_bar_moves(self):
        e, base = FakeEmu(), 0x100
        r = FeedReader(e, base, ("RED", "BLUE"), hp=(100, 100))

        def show(i, step, live):
            e.mem[base + RING + i * STEP:base + RING + (i + 1) * STEP] = step
            e.mem[base + SHOWN] = i + 1
            e.mem[base + LIVE:base + LIVE + STEP] = live
            r.tick()
            return r.shown.view(), [p["t"] for p in r.feed.view()[0]["parts"]]
        hit = raw(1, 0x0A, blue=(2, -40))
        self.assertEqual(show(0, SURF, SURF), ([100, 100], []))
        self.assertEqual(show(1, hit, hit), ([100, 100], []))                          # still in the air
        self.assertEqual(show(1, hit, raw(1, 0x0A, blue=(1, -30))), ([100, 90], []))    # the bar is moving
        self.assertEqual(show(1, hit, raw(1, 0x0A, blue=(1, 0))), ([100, 60], ["\u221240 HP"]))
        self.assertEqual(show(2, hit, hit), ([100, 60], ["\u221240 HP"]))               # a second hit
        self.assertEqual(show(3, WAIT, WAIT)[0], [100, 20])                            # skipped ahead: nothing lost


class Overlay(unittest.TestCase):
    def test_moves_reach_the_page_and_clear(self):
        bus = EventBus()
        ov = OverlayState(bus)
        tick = {"turn": 1, "red_hp_pct": 100, "blue_hp_pct": 100}
        bus.emit("bets_open", {"match": 1})
        bus.emit("fight_tick", {**tick, "moves": [{"id": 1, "side": "red", "who": "A", "move": "Surf", "via": "", "parts": []}]})
        self.assertEqual(ov.snapshot()["moves"][0]["move"], "Surf")
        v = ov.version
        bus.emit("fight_tick", {**tick})               # a game host without the feed changes nothing
        self.assertEqual(ov.version, v)
        bus.emit("fight_tick", {**tick, "shown_hp": [132, 330]})     # the HP points on the game's own boxes
        self.assertEqual(ov.snapshot()["hp_now"], {"red": 132, "blue": 330})
        bus.emit("bets_open", {"match": 2})
        self.assertIsNone(ov.snapshot()["hp_now"])
        self.assertEqual(ov.snapshot()["moves"], [])


class BetShares(unittest.TestCase):
    def test_shares(self):
        self.assertEqual(bet_shares({}), {})                                      # nobody bet: nothing shown
        self.assertEqual(bet_shares({"red": 300, "blue": 100}), {"red": "75%", "blue": "25%"})
        self.assertEqual(bet_shares({"red": 50}), {"red": "100%", "blue": "0%"})
        self.assertEqual(bet_shares({"red": 1, "blue": 1, "tie": 1}), {"red": "34%", "blue": "33%", "tie": "33%"})
        self.assertEqual(bet_shares({"red": 1, "blue": 9999}), {"red": "<1%", "blue": ">99%"})

    def test_real_bets_without_the_house(self):
        with TempDir() as d:
            _, led, svc = make(d)
            svc.open("a", "b")
            self.assertTrue(bet(svc, "ann", "!b 300").ok)
            self.assertTrue(bet(svc, "bob", "!g 100").ok)
            sides = svc.side_summary()
            self.assertEqual({k: v[0] for k, v in sides.items()}, {"red": 300, "blue": 100})

    def test_shown_after_lock_and_cleared(self):
        bus = EventBus()
        ov = OverlayState(bus)
        bus.emit("bets_open", {"match": 1})
        self.assertEqual(ov.snapshot()["shares"], {})
        bus.emit("bets_locked", {"viewer_bets": {"red": 3, "blue": 1}})
        self.assertEqual(ov.snapshot()["shares"], {"red": "75%", "blue": "25%"})
        bus.emit("bets_open", {"match": 2})
        self.assertEqual(ov.snapshot()["shares"], {})


if __name__ == "__main__":
    unittest.main()
