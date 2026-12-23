"""House bonus bet: about 1 fight in 10, the house's credits paid to the winning side are tripled
(the owner, 2026-12-22; it was doubled before, and house_bonus_multiplier = 2 still gives that)."""
import asyncio
import json
import os
import unittest

from saltystadium.events import EventBus
from saltystadium.markets import FightResult
from saltystadium.overlay import OverlayState, odds
from tests import TempDir
from tests.test_core import bet, make


class Payouts(unittest.TestCase):
    def setUp(self):
        self.tmp = TempDir()
        self.addCleanup(self.tmp.cleanup)

    def play(self, svc, bets, result, double):
        svc.open("a", "b", double=double)
        for user, text in bets:
            self.assertTrue(bet(svc, user, text).ok)
        svc.lock()
        return svc.settle(result)

    def gains(self, bets, result, double):
        with TempDir() as d:
            _, led, svc = make(d)
            self.play(svc, bets, result, double)
            self.assertEqual(led.audit(), [])
            self.assertEqual(led.balance(led.escrow), 0)
            return {u: led.balance(led.ids[u]) - 1000 for u, _ in bets}

    def test_a_lone_winner_gets_exactly_triple(self):
        for r in ("red", "blue"):
            b = [("ann", "!b 100" if r == "red" else "!g 100")]
            self.assertEqual(self.gains(b, FightResult(r, 5), False)["ann"], 50)
            self.assertEqual(self.gains(b, FightResult(r, 5), True)["ann"], 150)

    def test_multiplier_two_is_the_old_double(self):
        with TempDir() as d:
            _, led, svc = make(d)
            svc.econ.house_bonus_multiplier = 2
            self.play(svc, [("ann", "!b 100"), ("bob", "!g 100")], FightResult("red", 5), True)
            self.assertEqual(led.balance(led.ids["ann"]) - 1000, 150)
            self.assertEqual((led.audit(), led.balance(led.escrow)), ([], 0))

    def test_only_the_house_part_doubles_and_losers_pay_the_same(self):
        b = [("ann", "!b 100"), ("bob", "!g 100")]
        # pool behind blue corner: ann 100 + house 100. Bob's 100 and the house's 100 (then 300) are shared.
        self.assertEqual(self.gains(b, FightResult("red", 5), False), {"ann": 100, "bob": -100})
        self.assertEqual(self.gains(b, FightResult("red", 5), True), {"ann": 200, "bob": -100})

    def test_a_double_ko_doubles_the_house_part_for_tie_bets(self):
        b, r = [("cat", "!tie 50")], FightResult(None, 5, reason="double ko")
        self.assertEqual(self.gains(b, r, False)["cat"], 200)
        self.assertEqual(self.gains(b, r, True)["cat"], 600)

    def test_refunds_ties_without_tie_bets_and_skips_pay_nothing_extra(self):
        b = [("ann", "!b 100"), ("bob", "!g 30")]
        for r in (FightResult(None, 5, reason="double ko"), FightResult(None, aborted=True, reason="skipped"),
                  FightResult(None, 9, True, "stalled")):
            with TempDir() as d:
                _, led, svc = make(d)
                self.play(svc, b, r, True)
                self.assertTrue(svc.last_refunded)
                self.assertEqual([led.balance(led.ids[u]) for u, _ in b], [1000, 1000])
                self.assertEqual((led.balance(led.house), led.balance(led.escrow)), (0, 0))
                self.assertEqual(led.audit(), [])

    def test_nobody_bet_costs_the_house_nothing(self):
        _, led, svc = make(self.tmp.name)
        self.play(svc, [], FightResult("red", 5), True)
        self.assertEqual((led.balance(led.house), led.balance(led.escrow)), (0, 0))
        self.assertEqual(led.audit(), [])

    def test_the_double_ends_with_its_match(self):
        _, led, svc = make(self.tmp.name)
        self.play(svc, [("ann", "!b 100")], FightResult("red", 5), True)
        self.play(svc, [("ann", "!b 100")], FightResult("red", 5), False)
        self.assertEqual(led.balance(led.ids["ann"]), 1200)      # +150 on the triple, +50 after
        svc.open("a", "b", double=True)
        svc.void_open("game reset")
        self.play(svc, [("ann", "!b 100")], FightResult("red", 5), False)
        self.assertEqual(led.balance(led.ids["ann"]), 1250)
        self.assertEqual(led.audit(), [])

    def test_a_restart_during_a_double_refunds_everything(self):
        s, led, svc = make(self.tmp.name)
        svc.open("a", "b", double=True)
        bet(svc, "ann", "!b 100")
        svc.lock()
        self.assertEqual(led.balance(led.escrow), 700)       # ann 100 + the house's 200 three times
        led.close()
        _, led, svc = make(self.tmp.name)                    # a new run finds the locked match
        self.assertEqual(len(svc.recover()), 1)
        self.assertEqual((led.balance(led.ids["ann"]), led.balance(led.house), led.balance(led.escrow)), (1000, 0, 0))
        self.assertEqual(led.audit(), [])

    def test_the_multiplier_shown_is_what_is_paid(self):
        for double in (False, True):
            for side, res in (("red", "red"), ("blue", "blue"), ("tie", None)):
                with TempDir() as d:
                    _, led, svc = make(d)
                    svc.open("a", "b", double=double)
                    for u, t in (("ann", "!b 200"), ("bob", "!g 300"), ("cat", "!tie 100")):
                        bet(svc, u, t)
                    who, stake = {"red": ("ann", 200), "blue": ("bob", 300), "tie": ("cat", 100)}[side]
                    shown = odds(svc.pools()["winner"], svc.double_bonus())[side]["multiplier"]
                    svc.lock()
                    svc.settle(FightResult(res, 5))
                    paid = led.balance(led.ids[who]) - 1000 + stake
                    self.assertAlmostEqual(paid / stake, shown, delta=0.011)


class Announced(unittest.TestCase):
    def run_matches(self, chance, n=6):
        from saltystadium.stream import build_stack
        from tests.test_stream import settings
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            s.timing.time_scale = 0.0001
            s.economy.double_house_chance = chance
            parts = build_stack(s)
            dr, said, opens = parts["director"], [], []
            dr.outbox.say = said.append
            parts["bus"].on("bets_open", lambda k, e: opens.append(e["double"]))
            asyncio.run(dr.run(max_matches=n))
            marked = sum(bool(json.loads(x).get("double_house"))
                         for (x,) in dr.svc.ledger.db.execute("SELECT detail FROM matches"))
            self.assertEqual(dr.svc.ledger.audit(), [])
            return said, opens, marked

    def test_every_double_is_said_in_chat_just_before_bets_open(self):
        said, opens, marked = self.run_matches(1.0)
        at = [i for i, t in enumerate(said) if t.startswith("BETS OPEN |")]
        self.assertEqual((len(at), marked), (6, 6))
        for i in at:
            self.assertEqual(said[i - 1], "TRIPLE HOUSE BET | The house puts up 300 credits for the winning side "
                                          "this fight, instead of 100")
        self.assertEqual(opens, [{"red": 200, "blue": 200, "tie": 400}] * 6)

    def test_other_fights_say_nothing(self):
        said, opens, marked = self.run_matches(0.0)
        self.assertFalse([t for t in said if "HOUSE BET" in t])
        self.assertEqual((opens, marked), ([None] * 6, 0))

    def test_the_default_is_one_in_ten(self):
        from saltystadium import config
        from saltystadium.stream import build_stack
        self.assertEqual(config.Economy().double_house_chance, 0.1)
        with TempDir() as d:
            from tests.test_stream import settings
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            rng = build_stack(s)["director"]._double_rng
            hits = sum(rng.random() < 0.1 for _ in range(20000))
            self.assertTrue(1700 < hits < 2300, hits)

    def test_overlay_state_carries_it_for_that_match_only(self):
        bus = EventBus()
        st = OverlayState(bus)
        d = {"red": 100, "blue": 100, "tie": 200}
        bus.emit("bets_open", {"match": 1, "window_s": 40, "red": {"name": "A"}, "blue": {"name": "B"}, "double": d})
        bus.emit("bets_locked", {"pools": {"winner": {"red": {"credits": 100}, "blue": {"credits": 100}}}})
        bus.emit("fighting", {})
        snap = st.snapshot()
        self.assertEqual((snap["double"], snap["odds"]["red"]["multiplier"]), (d, 3.0))
        bus.emit("bets_open", {"match": 2, "window_s": 40, "red": {"name": "A"}, "blue": {"name": "B"}, "double": None})
        self.assertIsNone(st.snapshot()["double"])


if __name__ == "__main__":
    unittest.main()
