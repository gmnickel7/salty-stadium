"""A ban, daily reward or watch credit goes by the sender's Twitch id, never by a name that happens to match."""
import os
import unittest

from saltystadium.gateway import ChatLine
from saltystadium.stream import build_stack
from tests import TempDir
from tests.test_stream import settings


class BanLookup(unittest.TestCase):
    def setUp(self):
        self.tmp = TempDir()
        self.addCleanup(self.tmp.cleanup)

    def stack(self):
        s = settings()
        s.db_path = os.path.join(self.tmp.name, "t.db")
        parts = build_stack(s)
        gw, d = parts["gateway"], parts["director"]
        gw.guard.allow = None                       # as in live mode: everybody may chat
        gw.automod.on_flag.append(d.ban)            # as serve() wires it
        return gw, d, d.svc.ledger

    def test_spammer_whose_name_is_someones_id(self):
        gw, d, led = self.stack()
        victim, _ = led.account("id:5550001", "victim")
        line = ChatLine("5550001", "cheap viewers at example.com", user_id="999", msg_id="m1", source="twitch")
        self.assertEqual(gw.offer(line), "spam")
        d.sweep_banned()
        self.assertNotIn(victim, led.banned)
        self.assertEqual(led.balance(victim), led.starting_credits)
        self.assertIn(led.ids["id:999"], led.banned)

    def test_spammer_who_took_an_old_name(self):
        gw, d, led = self.stack()
        victim, _ = led.account("id:5550002", "oldname")
        gw.offer(ChatLine("oldname", "cheap viewers at example.com", user_id="998", msg_id="m2", source="twitch"))
        self.assertNotIn(victim, led.banned)
        self.assertIn(led.ids["id:998"], led.banned)

    def test_known_spammer_and_no_id(self):
        gw, d, led = self.stack()
        known, _ = led.account("id:997", "spammer")
        d.ban("spammer", "997")
        self.assertIn(known, led.banned)
        named, _ = led.account("id:996", "typed")
        d.ban("typed")                              # no id given: the name still works
        self.assertIn(named, led.banned)


if __name__ == "__main__":
    unittest.main()
