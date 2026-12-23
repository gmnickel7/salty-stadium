"""A bet that arrives after bets lock gets one short answer, limited so it can't flood chat."""
import asyncio
import os
import unittest
from types import SimpleNamespace

from saltystadium import commands, config, markets
from saltystadium.betting import BettingService
from saltystadium.chat import Outbox
from saltystadium.director import Director
from saltystadium.ledger import Ledger
from tests import TempDir


class Gw:
    def __init__(self):
        self.sent = []

    async def send(self, text):
        self.sent.append(text)
        return True


class LateBets(unittest.TestCase):
    def test_late_bets(self):
        async def go(d):
            s = config.load(db_path=os.path.join(d, "t.db"))
            s.chat.announce = True
            led = Ledger(s.db_path, 1000)
            svc = BettingService(led, markets.build(s), s)
            g = Gw()
            di = Director.__new__(Director)
            di.s, di.svc, di.outbox = s, svc, Outbox(g, s)
            di._late_told, di._paused_told, di._corners = (None, set()), {}, None
            di.stats = SimpleNamespace(ignored=0, commands=0, rejected=0, command_us=[])
            di.bus = SimpleNamespace(emit=lambda *a: None)
            di.alerter = SimpleNamespace(alert=lambda *a: None)

            def chat(who, text):
                di._take(SimpleNamespace(user=who.lower(), text=text, user_id="", display=who))

            svc.open("a", "b")
            chat("Early", "!b 100")
            chat("Early", "!g 5")                         # refused while open: not a late bet
            svc.lock()
            for t in ("!b 300", "!b 300", "!g 5"):
                chat("Carol", t)                          # told once
            chat("Amy", "!tie all")
            for t in ("!bal", "hello", "!cancel", "!b"):
                chat("Bob", t)                             # not a readable bet: no late line
            await di.outbox.drain()
            late = [x for x in g.sent if "locked" in x]
            self.assertEqual(late, ["@Carol, @Amy: bets are already locked"])
            for i in range(500):
                chat(f"v{i}", "!b 10")
            await di.outbox.drain()
            self.assertEqual(len([x for x in g.sent if "locked" in x]), 1)      # within 10 s: waits
            di.outbox._crowd_said["late_bet"] -= 10
            await di.outbox.drain()
            late = [x for x in g.sent if "locked" in x]
            self.assertEqual(late[1:], ["@v0, @v1, @v2, @v3, @v4 and 495 more: bets are already locked"])
            self.assertEqual(led.balance(led.ids["carol"]) if "carol" in led.ids else 1000, 1000)
            self.assertEqual(led.audit(), [])
            chat("Zed", "!b 10")
            di.outbox.forget("late_bet")                   # the next match opened first
            di.outbox._crowd_said.clear()
            await di.outbox.drain()
            self.assertEqual(len([x for x in g.sent if "locked" in x]), 2)
            led.db.close()
        with TempDir() as d:
            asyncio.run(go(d))


if __name__ == "__main__":
    unittest.main()
