"""What the 5,000-bettor load and chaos tests found (2026-12-22): each fix keeps a small test here."""
import asyncio
import os
import sqlite3
import unittest
from types import SimpleNamespace

from saltystadium import commands, config, markets
from saltystadium.betting import BettingService
from saltystadium.chat import Outbox
from saltystadium.ledger import Ledger
from saltystadium.markets import FightResult
from tests import TempDir


def service(d, start=1000):
    s = config.load(db_path=os.path.join(d, "t.db"))
    s.economy.topup_enabled = False
    led = Ledger(s.db_path, start)
    return led, BettingService(led, markets.build(s), s)


def bet(svc, who, text):
    return svc.place(who, commands.parse(text, svc.markets))


class NeverMoreThanTheyHave(unittest.TestCase):
    def test_bet_after_all_in_is_refused_and_the_match_goes_on(self):
        with TempDir() as d:
            led, svc = service(d)
            svc.open("a", "b")
            self.assertTrue(bet(svc, "bob", "!b all").all_in)
            self.assertFalse(bet(svc, "bob", "!b 50").ok)
            self.assertTrue(bet(svc, "amy", "!g 100").ok)
            svc.lock()
            svc.settle(FightResult("red", 5))
            self.assertEqual(led.audit(), [])

    def test_an_uncovered_bet_is_removed_not_the_match(self):
        with TempDir() as d:
            led, svc = service(d)
            svc.open("a", "b")
            bet(svc, "bob", "!b 900")
            bet(svc, "amy", "!g 100")
            led.transfer("test", [(led.ids["bob"], -500), (led.house, 500)])   # credits gone after the bet
            pools = svc.lock()["winner"]
            self.assertEqual(svc.last_uncovered, [led.ids["bob"]])
            self.assertEqual(pools["red"]["bettors"], 0)
            self.assertEqual(pools["blue"]["bettors"], 1)
            svc.settle(FightResult("blue", 5))
            self.assertEqual(led.audit(), [])


class Gw:
    def __init__(self, fail=0):
        self.sent, self.fail = [], fail

    async def send(self, text):
        if self.fail:
            self.fail -= 1
            return False
        self.sent.append(text)
        return True


class BusyChat(unittest.TestCase):
    def test_results_get_out_when_thousands_talk_to_the_bot(self):
        async def go():
            g = Gw()
            o = Outbox(g, config.load())
            for i in range(5000):
                o.reply(f"viewer{i}", "1,000")
                o.crowd("all_in", f"viewer{i}", i, f"line {i}", lambda xs: f"{len(xs)} all-ins, top {xs[0][0]}")
            o.say("WINNER | Pikachu")
            await o.drain()
            self.assertEqual(g.sent[:2], ["WINNER | Pikachu", "5000 all-ins, top viewer4999"])
            self.assertLessEqual(len(g.sent), 42)          # room left for the next announcements
            o.say("BETS OPEN")
            await o.drain()
            self.assertEqual(g.sent[-1], "BETS OPEN")
        asyncio.run(go())

    def test_an_announcement_is_tried_again_after_a_twitch_error(self):
        async def go():
            g = Gw(fail=2)
            o = Outbox(g, config.load())
            o.say("WINNER | Pikachu")
            o.say("BETS OPEN")
            for _ in range(3):
                await o.drain()
            self.assertEqual(g.sent, ["WINNER | Pikachu", "BETS OPEN"])
        asyncio.run(go())


class LockedDatabase(unittest.TestCase):
    def test_no_credits_move_when_the_file_is_locked_at_lock_time(self):
        with TempDir() as d:
            led, svc = service(d)
            led.db.execute("PRAGMA busy_timeout=50")
            svc.open("a", "b")
            bet(svc, "bob", "!b 400")
            led.flush()
            other = sqlite3.connect(led.path, isolation_level=None)
            other.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError):
                svc.lock()
            other.execute("ROLLBACK")
            other.close()
            svc.void_open("test")
            self.assertEqual(led.balance(led.ids["bob"]), 1000)
            self.assertEqual(led.balance(led.escrow), 0)
            self.assertEqual(led.audit(), [])

    def test_background_audit_reads_only_new_rows_and_sees_a_wrong_balance(self):
        with TempDir() as d:
            led, svc = service(d)
            for i in range(50):
                led.account(f"v{i}")
            led.flush()
            self.assertEqual(led.audit_disk(), [])
            row = led._audited[0]
            led.account("late")
            led.flush()
            self.assertEqual(led.audit_disk(), [])
            self.assertGreater(led._audited[0], row)
            led.db.execute("UPDATE accounts SET balance = balance + 1 WHERE name = 'v3'")
            self.assertIn("1 accounts disagree", led.audit_disk()[0])


class LongHistory(unittest.TestCase):
    def test_recent_pity_is_found_again_after_a_restart(self):
        with TempDir() as d:
            led, svc = service(d)
            svc.econ.topup_enabled, svc.econ.topup_below, svc.econ.topup_every_matches = True, 50, 5
            for who in ("bob", "amy", "bob", "amy"):
                bet(svc, who, "!top")
                svc.open("a", "b")
                bet(svc, who, "!b all")
                svc.lock()
                svc.settle(FightResult("blue", 5))
                led.account(f"late{svc.match_id}")
            led.flush()
            want = {led.ids["bob"]: 1, led.ids["amy"]: 2}
            self.assertEqual(svc._last_topup, want)
            self.assertEqual(BettingService(led, svc.markets, svc.settings)._last_topup, want)
            self.assertEqual(led.topups_since(2), {led.ids["amy"]: 2})
            self.assertEqual(led.topups_since(3), {})


class BotRaid(unittest.TestCase):
    def test_a_raid_sends_a_few_alerts_not_hundreds(self):
        from saltystadium.stream import BanAlerts
        clock, seen = [0.0], []
        b = BanAlerts(SimpleNamespace(alert=lambda *a: seen.append(a[1])), now=lambda: clock[0])
        for i in range(300):
            b(f"bot{i}", "", "ad", "x")
        self.assertEqual(len(seen), 6)
        clock[0] = 601.0
        b("late", "", "ad", "x")
        self.assertEqual(seen[6:], ["Banned or timed out 295 more accounts", "Banned late"])


if __name__ == "__main__":
    unittest.main()
