"""Owner-only chat commands (the owner, 2026-12-22): !proxybet and !award, from the channel account only."""
import unittest
from types import SimpleNamespace as NS

from saltystadium.director import Director
from saltystadium.events import EventBus
from tests import TempDir
from tests.test_core import make

OWNER = "555"


class Outbox:
    def __init__(self):
        self.said, self.replies = [], {}

    def say(self, t):
        self.said.append(t)

    def crowd(self, kind, who, credits, text, merge):
        self.said.append(text)

    def forget(self, kind):
        pass

    def reply(self, u, t):
        self.replies[u] = t


def director(d, echoes=()):
    s, led, svc = make(d)
    led.account("id:42", "Proxy")
    led.account("id:77", "Alice")
    led.flush()
    dr = Director.__new__(Director)
    dr.s, dr.svc, dr.bus, dr.outbox = s, svc, EventBus(), Outbox()
    dr.chat = NS(owner_id=OWNER)
    dr._is_echo = lambda line: line.text.strip() in echoes
    dr._skippable, dr._skip_by, dr._corners, dr._paused_told = False, None, None, {}
    dr.daily_reward = lambda *a, **k: None
    dr.stats = NS(ignored=0, commands=0, rejected=0, command_us=[])
    return led, svc, dr


def line(text, uid=OWNER):
    return NS(text=text, user="saltystadium", user_id=uid, display="SaltyStadium")


class ProxyBet(unittest.TestCase):
    def test_owner_bets_as_proxy_through_the_normal_path(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            svc.open("a", "b")
            dr._on_chat_line(line("!proxybet b 100"), "self")
            rid = led.ids["id:42"]
            self.assertEqual(svc.pending_for(rid), 100)
            dr._on_chat_line(line("!proxybet g 50"), "self")          # the one-side rule still holds
            self.assertEqual(svc.pending_for(rid), 100)
            self.assertIn("Proxy", dr.outbox.replies)

    def test_amount_forms_and_tie(self):
        for text, want in (("!proxybet tie 25", 25), ("!proxybet G allin", 1000), ("!proxybet b 50%", 500),
                           ("!proxybet b 1k", 1000)):
            with TempDir() as d:
                led, svc, dr = director(d)
                svc.open("a", "b")
                dr._on_chat_line(line(text), "self")
                self.assertEqual(svc.pending_for(led.ids["id:42"]), want, text)

    def test_refused_forms_and_senders(self):
        bad = [("!proxybet blue 100", OWNER, "self"), ("!proxybet b", OWNER, "self"),
               ("!proxybet b 100 extra", OWNER, "self"), ("!proxybet x 100", OWNER, "self"),
               ("!proxybet b -5", OWNER, "self"), ("!proxybet b 100", "999", "ok"),      # a mod / viewer
               ("!proxybet b 100", "", "self")]
        for text, uid, verdict in bad:
            with TempDir() as d:
                led, svc, dr = director(d)
                svc.open("a", "b")
                dr._on_chat_line(line(text, uid), verdict)
                self.assertEqual(svc.pending_for(led.ids["id:42"]), 0, (text, uid))

    def test_bot_echo_never_triggers(self):
        with TempDir() as d:
            led, svc, dr = director(d, echoes={"!proxybet b 100", "!award alice 500 reason: x"})
            svc.open("a", "b")
            dr._on_chat_line(line("!proxybet b 100"), "self")
            dr._on_chat_line(line("!award alice 500 reason: x"), "self")
            self.assertEqual(svc.pending_for(led.ids["id:42"]), 0)
            self.assertEqual(led.balance(led.ids["id:77"]), 1000)


class Award(unittest.TestCase):
    def test_award_forms(self):
        ok = ["!award alice 500 reason:missed pity", "!award @Alice 500 reason: missed pity",
              "!award ALICE 7 reason:x"]
        for text in ok:
            with TempDir() as d:
                led, svc, dr = director(d)
                before = led.balance(led.ids["id:77"])
                dr._on_chat_line(line(text), "self")
                amt = int(text.split()[2])
                self.assertEqual(led.balance(led.ids["id:77"]), before + amt, text)
                self.assertEqual(led.audit(), [])
                row = led.db.execute("SELECT amount, reason FROM awards").fetchone()
                self.assertEqual(row[0], amt)
                self.assertTrue(row[1] in ("missed pity", "x"), row)
                self.assertTrue(dr.outbox.said[-1].startswith("Award: @Alice +"))

    def test_refused_forms(self):
        bad = [("!award alice 500 missed pity", OWNER), ("!award alice 500 reason missed", OWNER),
               ("!award alice 500", OWNER), ("!award alice 0 reason:x", OWNER),
               ("!award alice -5 reason:x", OWNER), ("!award alice 1.5 reason:x", OWNER),
               ("!award alice 500 reason:", OWNER), ("!award alice 500 Reason:x", OWNER),
               ("!award alice 500 reason:x", "999")]
        for text, uid in bad:
            with TempDir() as d:
                led, svc, dr = director(d)
                dr._on_chat_line(line(text, uid), "self" if uid == OWNER else "ok")
                self.assertEqual(led.balance(led.ids["id:77"]), 1000, text)

    def test_unknown_user_is_not_created(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            n = len(led.ids)
            dr._on_chat_line(line("!award alic 500 reason:typo"), "self")
            self.assertEqual(len(led.ids), n)
            self.assertIn("no viewer named @alic was found", dr.outbox.said[-1])
            self.assertEqual(led.audit(), [])


if __name__ == "__main__":
    unittest.main()
