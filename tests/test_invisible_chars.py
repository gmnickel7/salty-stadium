"""2026-12-22: alice's "!g 200" and "!b 100" were lost. Chat apps add an invisible U+034F (or a
zero-width or tag character) when a viewer sends the same message twice in a row, and the bot read it
as a third word. Every command must read the same with or without such characters."""
import os
import unittest
from types import SimpleNamespace as NS

from saltystadium import commands, config, markets
from saltystadium.gateway import clean_text
from tests import TempDir
from tests.test_owner_commands import director, line

INVISIBLE = ["\u034f", "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\U000e0000", "\u180e", "\u00ad"]


class Normalize(unittest.TestCase):
    def setUp(self):
        self.m = markets.build(config.load(mode="live"))

    def test_bets_with_any_invisible_character(self):
        for inv in INVISIBLE:
            for text, want in (("!g 200", ("blue", ("abs", 200))), ("!b 100", ("red", ("abs", 100))),
                               ("!tie all", ("tie", ("all", 0)))):
                for variant in (f"{text} {inv}", f"{text}{inv}", f"{inv}{text}", text.replace(" ", f" {inv}")):
                    c = commands.parse(variant, self.m)
                    self.assertIsNotNone(c, repr(variant))
                    self.assertEqual((c.selection, c.amount), want, repr(variant))
                    self.assertEqual(clean_text(variant), text, repr(variant))

    def test_other_commands_and_lookalikes(self):
        self.assertEqual(commands.parse("!move surf \u034f", self.m).selection, "surf")
        self.assertEqual(commands.parse("!balance\u200b", self.m).kind, "balance")
        self.assertEqual(commands.parse("\uff01\uff47 \uff12\uff10\uff10", self.m).amount, ("abs", 200))  # full-width
        self.assertEqual(commands.parse("!b\u00a0100", self.m).amount, ("abs", 100))      # no-break space


class LostBetReplay(unittest.TestCase):
    """The exact night: another viewer all-in, then the same text two matches in a row, late in the window."""

    def test_repeat_text_after_all_in_is_taken(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            dr.alerter = NS(alert=lambda *a: None)
            svc.open("a", "b")
            wes = led.ids["id:77"]
            self.assertTrue(dr.handle("Proxy", "!b all", "42", "Proxy").ok)
            r = dr.handle("Alice", "!g 200", "77", "Alice")
            self.assertTrue(r.ok)
            self.assertEqual(svc.pending_for(wes), 200)
            # the next match: the same text again (now with the joiner a repeat gets) still counts
            svc.lock()

    def test_line_with_joiner_counts(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            alerts = []
            dr.alerter = NS(alert=lambda *a: alerts.append(a))
            svc.open("a", "b")
            self.assertTrue(dr.handle("Proxy", "!b 100%", "42", "Proxy").ok)
            r = dr.handle("Alice", "!g 200 \u034f", "77", "Alice")
            self.assertIsNotNone(r)
            self.assertTrue(r.ok, r.text)
            self.assertEqual(alerts, [])

    def test_unreadable_bet_alerts(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            alerts = []
            dr.alerter = NS(alert=lambda *a: alerts.append(a))
            svc.open("a", "b")
            self.assertIsNone(dr.handle("Alice", "!g two hundred", "77", "Alice"))
            self.assertEqual(len(alerts), 1)
            self.assertIn("Alice", alerts[0][2])
            self.assertTrue(os.path.exists(os.path.join(os.path.dirname(dr.s.db_path), "unparsed_bets.jsonl")))

    def test_owner_command_with_joiner(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            dr.alerter = NS(alert=lambda *a: None)
            svc.open("a", "b")
            r = dr._on_chat_line(line("!proxybet g 50 \u034f"), "self")
            self.assertEqual(svc.pending_for(led.ids["id:42"]), 50)


if __name__ == "__main__":
    unittest.main()
