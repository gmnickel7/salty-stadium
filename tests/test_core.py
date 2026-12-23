import asyncio
import os
import random
import tempfile
import unittest

from tests import TempDir

from saltystadium import config, markets
from saltystadium.betting import BettingService
from saltystadium.chat import RateLimiter
from saltystadium.commands import parse, parse_amount
from saltystadium.ledger import InsufficientFunds, Ledger, LedgerError
from saltystadium.markets import Bet, FightResult, parimutuel


def make(tmp, **over):
    s = config.load(db_path=os.path.join(tmp, "t.db"), **over)
    led = Ledger(s.db_path, s.economy.starting_credits)
    return s, led, BettingService(led, markets.build(s), s)


def bet(svc, user, text):
    r = svc.place(user, parse(text, svc.markets))
    return r


class Payouts(unittest.TestCase):
    def test_doc_example(self):
        # red pool 300 (you staked 100), blue pool 600, red wins: you get 300
        bets = [Bet(1, "winner", "red", 100), Bet(2, "winner", "red", 200), Bet(3, "winner", "blue", 600)]
        s = parimutuel("winner", bets, {"red"}, 50)
        self.assertEqual(s.credits[1], 300)
        self.assertEqual(s.credits[2], 600)
        self.assertEqual(s.to_house, 0)
        self.assertEqual(sum(s.credits.values()) + s.to_house, 900)

    def test_unopposed_bonus(self):
        s = parimutuel("winner", [Bet(1, "winner", "red", 70)], {"red"}, 50)
        self.assertEqual((s.outcome, s.credits[1], s.bonus[1]), ("unopposed", 120, 50))
        two = parimutuel("winner", [Bet(1, "winner", "red", 10), Bet(2, "winner", "red", 900)], {"red"}, 50)
        self.assertEqual(two.credits, {1: 60, 2: 950})

    def test_lone_loser_and_no_winners(self):
        s = parimutuel("winner", [Bet(1, "winner", "red", 70)], {"blue"}, 50)
        self.assertEqual((s.outcome, s.credits, s.to_house), ("no_winners", {}, 70))

    def test_refund(self):
        s = parimutuel("winner", [Bet(1, "winner", "red", 70), Bet(2, "winner", "blue", 5)], None, 50)
        self.assertEqual(s.credits, {1: 70, 2: 5})

    def test_rounding_goes_to_house_and_conserves(self):
        rng = random.Random(7)
        for _ in range(500):
            bets = [Bet(i, "winner", rng.choice(("red", "blue")), rng.randint(1, 999)) for i in range(rng.randint(2, 40))]
            win = rng.choice(("red", "blue"))
            s = parimutuel("winner", bets, {win}, 50)
            total = sum(b.stake for b in bets)
            self.assertEqual(sum(s.credits.values()) - sum(s.bonus.values()) + s.to_house, total)
            if s.outcome == "won":
                self.assertLess(s.to_house, len([b for b in bets if b.selection == win]))
                for b in bets:
                    if b.selection == win:
                        self.assertGreaterEqual(s.credits[b.account_id], b.stake)


class Commands(unittest.TestCase):
    m = markets.build(config.load(markets=["winner", "turns"]))

    def test_forms(self):
        c = parse("!bet blue 100", self.m)
        self.assertEqual((c.kind, c.market, c.selection, c.amount), ("bet", "winner", "red", ("abs", 100)))
        self.assertIsNone(parse("!r 100", self.m))
        self.assertIsNone(parse("!red 100", self.m))
        self.assertIsNone(parse("!bet red 100", self.m))
        # Shown colours: left corner ("red" key) is blue, right corner ("blue" key) is green.
        self.assertEqual(parse("!b 100", self.m).selection, "red")
        self.assertEqual(parse("!g 100", self.m).selection, "blue")
        self.assertEqual(parse("!bet green 5", self.m).selection, "blue")
        self.assertEqual(parse("!b all", self.m).amount, ("all", 0))
        self.assertEqual(parse("!BET Blue 25%", self.m).amount, ("pct", 25))
        self.assertEqual(parse("!bet turns over 1.5k", self.m).amount, ("abs", 1500))
        self.assertEqual(parse("!bet turns under 5", self.m).market, "turns")
        self.assertEqual(parse("!balance", self.m).kind, "balance")
        self.assertEqual(parse("!bal", self.m).kind, "balance")
        self.assertEqual(parse("!top", self.m).kind, "top")
        self.assertEqual(parse("!unbet", self.m).market, "winner")

    def test_rejects(self):
        for t in ("hello", "!bet", "!bet purple 5", "!b -5", "!b 0", "!b 101%", "!bet blue", "!b 1 2", "", "!"):
            self.assertIsNone(parse(t, self.m), t)
        self.assertIsNone(parse_amount("abc"))


class Service(unittest.TestCase):
    def setUp(self):
        self.tmp = TempDir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_match(self):
        s, led, svc = make(self.tmp.name, economy__house_stake=0)   # plain pari-mutuel, as in the doc example
        svc.open("mew", "pikachu")
        r = bet(svc, "ann", "!b 100")
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "100 on blue")                # the left corner is shown as blue
        self.assertTrue(bet(svc, "bob", "!b 200").ok)
        self.assertTrue(bet(svc, "cat", "!g 600").ok)
        self.assertEqual(svc.pools()["winner"]["red"], {"credits": 300, "bettors": 2})
        svc.lock()
        self.assertEqual(led.balance(led.ids["ann"]), 900)
        self.assertEqual(led.balance(led.escrow), 900)
        self.assertFalse(bet(svc, "ann", "!b 5").ok)          # after lock
        svc.settle(FightResult("red", 12))
        self.assertEqual(led.balance(led.ids["ann"]), 1200)
        self.assertEqual(led.balance(led.ids["bob"]), 1400)
        self.assertEqual(led.balance(led.ids["cat"]), 400)
        self.assertEqual(led.balance(led.escrow), 0)
        self.assertEqual(led.audit(), [])

    def test_bets_are_final_but_can_grow(self):
        s, led, svc = make(self.tmp.name)
        svc.open("a", "b")
        self.assertTrue(bet(svc, "ann", "!b 300").ok)
        self.assertFalse(bet(svc, "ann", "!g 100").ok)        # no switching sides
        self.assertFalse(bet(svc, "ann", "!unbet").ok)        # no cancelling
        self.assertTrue(bet(svc, "ann", "!b 200").ok)         # adding to the same side is fine
        self.assertEqual(svc.pools()["winner"]["red"], {"credits": 600, "bettors": 1})   # 500 + house 100
        r = bet(svc, "ann", "!b 50%")
        self.assertTrue(r.ok and not r.all_in)
        r = bet(svc, "ann", "!b 501")                         # more than the 250 left: all-in instead
        self.assertTrue(r.ok and r.all_in)
        self.assertEqual(r.stake, 1000)                       # their whole balance is now on the left corner
        self.assertFalse(bet(svc, "ann", "!bet blue all").ok)  # nothing left to add
        svc.lock()
        self.assertEqual(led.balance(led.ids["ann"]), 0)

    def test_lone_and_paired_winners(self):
        s, led, svc = make(self.tmp.name)
        svc.open("a", "b")
        bet(svc, "ann", "!b 100")
        svc.lock()
        svc.settle(FightResult("red", 5))
        self.assertEqual(led.balance(led.ids["ann"]), 1050)   # lone winner: +50
        svc.open("a", "b")
        bet(svc, "ann", "!g 100")
        bet(svc, "bob", "!g 100")
        svc.lock()
        svc.settle(FightResult("blue", 5))
        self.assertEqual(led.balance(led.ids["ann"]), 1083)   # two unopposed winners split the house's 100
        self.assertEqual(led.balance(led.ids["bob"]), 1033)
        self.assertEqual(led.audit(), [])

    def test_tie_bets(self):
        s, led, svc = make(self.tmp.name)
        self.assertEqual(parse("!tie 100", svc.markets).selection, "tie")
        self.assertEqual(parse("!bet tie 5", svc.markets).selection, "tie")
        # a double KO with no viewer on the tie: everyone gets their stake back, as before
        svc.open("a", "b")
        bet(svc, "ann", "!b 100")
        bet(svc, "bob", "!g 100")
        self.assertNotIn("tie", {b.selection for b in svc._house})   # the house never backs the tie
        svc.lock()
        out = svc.settle(FightResult(None, 5, reason="double ko"))
        self.assertEqual(out[0].outcome, "refund")
        self.assertTrue(svc.last_refunded)
        self.assertEqual((led.balance(led.ids["ann"]), led.balance(led.ids["bob"])), (1000, 1000))
        # one viewer on the tie: they take the red and blue pools
        svc.open("a", "b")
        bet(svc, "ann", "!b 100")
        bet(svc, "bob", "!g 100")
        self.assertFalse(bet(svc, "bob", "!tie 50").ok)     # one side per viewer: no hedging
        bet(svc, "cat", "!tie 50")
        svc.lock()
        out = svc.settle(FightResult(None, 5, reason="double ko"))
        self.assertEqual(out[0].outcome, "won")
        self.assertFalse(svc.last_refunded)
        self.assertEqual(led.balance(led.ids["cat"]), 1000 + 400)   # 200 from viewers + 200 house stakes
        self.assertEqual((led.balance(led.ids["ann"]), led.balance(led.ids["bob"])), (900, 900))
        # a normal KO: tie bets lose to the winners
        svc.open("a", "b")
        bet(svc, "ann", "!b 100")
        bet(svc, "cat", "!tie 100")
        svc.lock()
        svc.settle(FightResult("red", 5))
        self.assertEqual(led.balance(led.ids["cat"]), 1300)
        self.assertEqual(led.balance(led.ids["ann"]), 1000)   # 900 + half of (house blue 100 + cat 100)
        self.assertEqual(led.audit(), [])

    def test_penny_bet_wins_nothing(self):
        s, led, svc = make(self.tmp.name)
        svc.open("a", "b")
        bet(svc, "pen", "!b 1")
        svc.lock()
        svc.settle(FightResult("red", 5))
        self.assertEqual(led.balance(led.ids["pen"]), 1000)

    def test_alts_cannot_take_more_than_the_house_stake(self):
        for stake in (1, 10, 100, 1000):
            with TempDir() as tmp:
                s, led, svc = make(tmp)
                svc.open("a", "b")
                for i in range(50):
                    bet(svc, f"alt{i}", f"!b {stake}")
                svc.lock()
                svc.settle(FightResult("red", 5))
                gain = sum(led.balance(led.ids[f"alt{i}"]) - 1000 for i in range(50))
                self.assertLessEqual(gain, s.economy.house_stake, stake)
                self.assertEqual(led.audit(), [])

    def test_topup_at_most_once_per_window(self):
        s, led, svc = make(self.tmp.name, economy__topup_every_matches=3)
        balances, placed = [], []
        for _ in range(4):
            svc.open("a", "b")
            placed.append(bet(svc, "ann", "!b all").ok)
            svc.lock()
            svc.settle(FightResult("blue", 5))                 # ann loses everything every match
            balances.append(led.balance(led.ids["ann"]))
        self.assertEqual(placed, [True, True, False, True])   # broke in match 3; refilled when ann bets in match 4
        self.assertEqual(balances, [250, 0, 0, 0])            # pity top-ups: after match 1, then at match 4
        self.assertEqual(led.audit(), [])

    def test_a_grant_mid_fight_does_not_hide_a_bankruptcy(self):
        s, led, svc = make(self.tmp.name)
        svc.open("a", "b")
        bet(svc, "ann", "!b all")
        svc.lock()
        aid = led.ids["ann"]
        led.transfer("watch", [(led.mint, -5), (aid, 5)])       # the 5 credits for watching land mid-fight
        svc.settle(FightResult("blue", 5))                    # ann's all-in loses
        self.assertEqual(svc.last_topups, [aid])
        self.assertEqual(led.balance(aid), 250)               # pity credits, counting the 5 she already got
        self.assertEqual(led.audit(), [])

    def test_under_the_line_at_any_time_gets_pity_on_balance(self):
        s, led, svc = make(self.tmp.name, economy__topup_below=10, economy__topup_every_matches=1)
        svc.open("a", "b")
        bet(svc, "ann", "!b 995")
        svc.lock()
        aid = led.ids["ann"]
        self.assertNotIn("pity", bet(svc, "ann", "!balance").text)   # her bet is still riding
        svc.settle(FightResult("blue", 5))                          # 5 left: under 10 counts as broke
        self.assertEqual(led.balance(aid), 250)
        led.transfer("x", [(aid, -245), (led.house, 245)])          # down to 5 between matches
        svc.open("c", "d")
        r = bet(svc, "ann", "!balance")
        self.assertIn("pity", r.text)
        self.assertEqual(led.balance(aid), 250)
        self.assertEqual(led.audit(), [])

    def test_draw_refunds(self):
        s, led, svc = make(self.tmp.name)
        svc.open("a", "b")
        bet(svc, "ann", "!b 300")
        bet(svc, "bob", "!g 10")
        svc.lock()
        svc.settle(FightResult(None, 50))
        self.assertEqual(led.balance(led.ids["ann"]), 1000)
        self.assertEqual(led.balance(led.ids["bob"]), 1000)

    def test_crash_after_lock_is_refunded_on_restart(self):
        s, led, svc = make(self.tmp.name)
        svc.open("a", "b")
        bet(svc, "ann", "!b 300")
        bet(svc, "bob", "!g 10")
        svc.lock()
        led.db.close()                                        # simulated crash mid-fight
        s, led2, svc2 = make(self.tmp.name)
        self.assertEqual(led2.balance(led2.ids["ann"]), 700)
        self.assertEqual(svc2.recover(), [1])
        self.assertEqual(led2.balance(led2.ids["ann"]), 1000)
        self.assertEqual(led2.balance(led2.escrow), 0)
        self.assertEqual(svc2.recover(), [])                  # idempotent
        self.assertEqual(led2.audit(), [])

    def test_crash_while_open_moves_nothing(self):
        s, led, svc = make(self.tmp.name)
        led.account("ann"); led.flush()
        svc.open("a", "b")
        bet(svc, "ann", "!b 300")
        led.db.close()
        s, led2, svc2 = make(self.tmp.name)
        self.assertEqual(svc2.recover(), [])
        self.assertEqual(led2.balance(led2.ids["ann"]), 1000)
        state = led2.db.execute("SELECT state FROM matches").fetchone()[0]
        self.assertEqual(state, "void")

    def test_ledger_guards(self):
        s, led, svc = make(self.tmp.name)
        aid, created = led.account("ann")
        self.assertTrue(created)
        with self.assertRaises(LedgerError):
            led.transfer("bad", [(aid, 5)])
        with self.assertRaises(InsufficientFunds):
            led.transfer("bad", [(aid, -5000), (led.house, 5000)])
        self.assertEqual(led.balance(aid), 1000)

    def test_second_market(self):
        s, led, svc = make(self.tmp.name, markets=["winner", "turns"])
        svc.open("a", "b")
        bet(svc, "ann", "!b 400")
        self.assertTrue(bet(svc, "ann", "!bet turns over 300").ok)
        r = bet(svc, "ann", "!bet turns over 601")            # only 600 left: all-in with it
        self.assertTrue(r.ok and r.all_in and r.stake == 600)
        bet(svc, "bob", "!bet turns under 300")
        svc.lock()
        svc.settle(FightResult("blue", 20))
        # lost the winner bet; won the turns bet: over pool 700 (600 + house), under 400 (300 + house)
        self.assertEqual(led.balance(led.ids["ann"]), 1000 - 400 - 600 + 600 + 600 * 400 // 700)
        self.assertEqual(led.audit(), [])


class Identity(unittest.TestCase):
    def test_renamed_twitch_account_keeps_its_balance(self):
        from saltystadium.__main__ import build
        with TempDir() as tmp:
            st = config.load(db_path=os.path.join(tmp, "i.db"))
            d, _ = build(st, 0, quiet_alerts=True)
            d.svc.open("a", "b")
            d.handle("oldname", "!b 400", user_id="12345")
            d.handle("newname", "!b 100", user_id="12345")          # same person after a rename
            led = d.svc.ledger
            self.assertEqual(led.viewer_count(), 1)
            self.assertEqual(led.label(led.ids["id:12345"]), "newname")
            self.assertEqual(d.svc.pools()["winner"]["red"]["credits"], 600)


class Limits(unittest.TestCase):
    def test_rate_limiter(self):
        t = [0.0]
        rl = RateLimiter(100, 30, now=lambda: t[0])
        self.assertEqual(sum(rl.try_acquire() for _ in range(150)), 100)
        t[0] = 29.9
        self.assertFalse(rl.try_acquire())
        t[0] = 30.0
        self.assertTrue(rl.try_acquire())


class DirectorRun(unittest.TestCase):
    def test_short_simulation_balances(self):
        from saltystadium.__main__ import build
        with TempDir() as tmp:
            s = config.load(db_path=os.path.join(tmp, "d.db"), seed=3)
            s.timing.time_scale = 0.0005
            d, _ = build(s, 60, quiet_alerts=True)
            asyncio.run(d.run(25))
            self.assertEqual(d.stats.matches, 25)
            self.assertEqual(d.svc.ledger.audit(), [])
            self.assertEqual(d.svc.ledger.balance(d.svc.ledger.escrow), 0)
            self.assertTrue(d.chat.sent)                       # announcements went through the outbox

    def test_hung_game_is_aborted_and_refunded(self):
        from saltystadium.__main__ import build
        with TempDir() as tmp:
            s = config.load(db_path=os.path.join(tmp, "h.db"), seed=4)
            s.timing.time_scale = 0.0005
            d, _ = build(s, 30, quiet_alerts=True)
            d.game.force_hang_turn = 1
            asyncio.run(d.run(3))
            self.assertEqual(d.stats.aborted, 3)
            self.assertEqual(d.stats.refunded, 3)
            led = d.svc.ledger
            self.assertTrue(all(b == 1000 for a, b in led.balances.items() if a not in led.system_ids))
            self.assertTrue(d.alerter.history)                 # repeated restarts raise an alert


if __name__ == "__main__":
    unittest.main()


class TopWin(unittest.TestCase):
    def test_biggest_net_win_is_reported_after_settle(self):
        with TempDir() as d:
            s, led, svc = make(d.name if hasattr(d, "name") else d, economy__house_stake=0)
            svc.open("a", "b")
            bet(svc, "ann", "!b 100")
            bet(svc, "cat", "!b 300")
            bet(svc, "bob", "!g 400")
            svc.lock()
            svc.settle(FightResult("red", 5))
            self.assertEqual(svc.last_top_win, (led.ids["cat"], 300))
            svc.open("a", "b")
            bet(svc, "ann", "!b 10")
            svc.lock()
            svc.settle(FightResult(None, aborted=True))
            self.assertIsNone(svc.last_top_win)
