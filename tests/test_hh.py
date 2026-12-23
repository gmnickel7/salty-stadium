"""!hh (the owner, 2026-12-22): the channel account forces Hirohito vs Mao for the next match only."""
import asyncio
import os
import unittest
from unittest import mock

from saltystadium.roster import Fighter, Roster
from tests import TempDir
from tests.test_owner_commands import OWNER, director, line

ROSTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "roster.toml")
PAIR = {"emperor_hirohito", "mao_zedong"}


def setup(d, hirohito=True, echoes=()):
    led, svc, dr = director(d, echoes)
    dr.roster = Roster(ROSTER)
    dr.roster.fighters = [f for f in dr.roster.fighters if f.key != "emperor_hirohito"]
    if hirohito:
        dr.roster.fighters.append(Fighter("emperor_hirohito", "Emperor Hirohito", "custom", ()))
    return led, svc, dr


def picked(dr):
    return {c.fighter.key for c in dr.roster.pick(dr.take_next_pair())}


class HH(unittest.TestCase):
    def test_next_match_only_and_current_untouched(self):
        with TempDir() as d:
            led, svc, dr = setup(d)
            svc.open("a", "b")
            svc_state, match = svc.state, svc.match_id
            dr._on_chat_line(line("!hh"), "self")
            dr._on_chat_line(line("!HH \u034f"), "self")              # repeat: still one match, one chat line
            self.assertEqual((svc.state, svc.match_id), (svc_state, match))
            self.assertEqual(dr.outbox.said, ["Next match: Emperor Hirohito vs Mao Zedong"])
            self.assertEqual(picked(dr), PAIR)
            self.assertIsNone(dr.take_next_pair())
            self.assertFalse(picked(dr) & PAIR)                       # back to normal, cooldown applies

    def test_beats_the_cooldown_and_uses_both_sides(self):
        with TempDir() as d:
            led, svc, dr = setup(d)
            reds = set()
            for _ in range(40):
                dr._on_chat_line(line("!hh"), "self")
                red, blue = dr.roster.pick(dr.take_next_pair())
                self.assertEqual({red.fighter.key, blue.fighter.key}, PAIR)
                reds.add(red.fighter.key)
            self.assertEqual(reds, PAIR)

    def test_survives_a_restart(self):
        with TempDir() as d:
            led, svc, dr = setup(d)
            dr._on_chat_line(line("!hh"), "self")
            dr2 = type(dr).__new__(type(dr))
            dr2.s, dr2.roster = dr.s, dr.roster
            self.assertEqual(picked(dr2), PAIR)

    def test_refused(self):
        for text, uid, verdict, hiro, echo in (
                ("!hh", "999", "ok", True, ()), ("!hh", "", "self", True, ()),       # viewer or mod, no id
                ("!hh now", OWNER, "self", True, ()), ("!hhh", OWNER, "self", True, ()),
                ("!hh", OWNER, "self", False, ()),                                    # not in the game yet
                ("!hh", OWNER, "self", True, {"!hh"})):                               # the bot's own line
            with TempDir() as d:
                led, svc, dr = setup(d, hiro, echo)
                dr._on_chat_line(line(text, uid), verdict)
                self.assertEqual(dr.outbox.said, [], (text, uid))
                self.assertIsNone(dr.take_next_pair(), (text, uid))

    def test_fighter_removed_meanwhile_falls_back(self):
        with TempDir() as d:
            led, svc, dr = setup(d)
            dr._on_chat_line(line("!hh"), "self")
            dr.roster.fighters = [f for f in dr.roster.fighters if f.key != "emperor_hirohito"]
            self.assertEqual(len(picked(dr)), 2)

    def test_run_match_loads_the_queued_pair(self):
        with TempDir() as d:
            led, svc, dr = setup(d)
            dr._on_chat_line(line("!hh"), "self")
            dr._victory_until, dr.state = 0.0, "idle"
            seen = []

            class Stop(Exception):
                pass

            class Game:
                async def load_fight(self, r, b):
                    seen.append({r.fighter.key, b.fighter.key})
                    raise Stop

            import random
            dr.game, dr._double_rng = Game(), random.Random(1)
            dr.stats.matches = 0
            with mock.patch("saltystadium.director.restart_pending", lambda: None):
                with self.assertRaises(Stop):
                    asyncio.run(dr.run_match())
            self.assertEqual(seen, [PAIR])


if __name__ == "__main__":
    unittest.main()
