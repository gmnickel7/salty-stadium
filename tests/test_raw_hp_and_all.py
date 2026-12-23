"""the owner, 2026-12-22: the turn limit goes to the fighter with more actual HP left (not HP %),
and "all" is an amount for !b, !g, !tie and !proxybet."""
import unittest

from saltystadium import commands, config, markets
from saltystadium.game.hprule import long_fight_winner


class RawHp(unittest.TestCase):
    def test_raw_hp_beats_share(self):
        # red: 90 of 300 HP (30%), blue: 60 of 100 HP (60%). The old HP % rule picked blue.
        red, blue = (90, 300), (60, 100)
        self.assertGreater(blue[0] / blue[1], red[0] / red[1])
        self.assertEqual(long_fight_winner(red[0], blue[0]), "red")
        self.assertEqual(long_fight_winner(40, 41), "blue")

    def test_equal_hp_is_a_tie(self):
        self.assertIsNone(long_fight_winner(57, 57))      # same points, even with different max HP


class AllAmount(unittest.TestCase):
    def setUp(self):
        self.m = markets.build(config.load(mode="live"))

    def test_all_for_every_short_bet(self):
        for word in ("b", "g", "tie"):
            for amt in ("all", "ALL", "allin"):
                c = commands.parse(f"!{word} {amt}", self.m)
                self.assertIsNotNone(c, (word, amt))
                self.assertEqual((c.kind, c.amount), ("bet", ("all", 0)))
        self.assertEqual(commands.resolve_amount(("all", 0), 1234), 1234)

    def test_proxybet_accepts_all(self):
        from saltystadium.director import Director
        m = Director.OWNER_BET.match("!proxybet tie all")
        self.assertIsNotNone(m)
        self.assertEqual(commands.parse_amount(m.group(2)), ("all", 0))


if __name__ == "__main__":
    unittest.main()
