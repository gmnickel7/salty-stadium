"""Fights that can't end: every fighter gets a real hit on its foe; stalled/no-damage fights refund."""
import os
import random
import unittest

from saltystadium import roster as R
from saltystadium.director import REAL_DRAWS, WIN_REASONS, refund_text

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


class RealHit(unittest.TestCase):
    def test_every_damaging_move_has_a_power(self):
        self.assertEqual([m for m in R.MOVE_TYPE if m not in R.POWER and m not in R.FIXED], [])

    def test_hit_power_uses_type_matchups(self):
        self.assertEqual(R.hit_power("Bonemerang", ["fire", "flying"]), 0)       # ground vs flying
        self.assertEqual(R.hit_power("Smog", ["fire", "flying"]), 20)
        self.assertEqual(R.hit_power("Skull Bash", ["dark", "steel"]), 50)      # normal vs steel
        self.assertEqual(R.hit_power("Seismic Toss", ["steel"]), 100)            # fixed damage
        self.assertEqual(R.hit_power("Seismic Toss", ["ghost"]), 0)
        self.assertEqual(R.hit_power("Growl", ["normal"]), 0)

    def test_every_corner_can_land_a_real_hit(self):
        roster = R.Roster(os.path.join(DATA, "roster.toml"), random.Random(11))
        for _ in range(2000):
            a, b = roster.pick()
            for c, foe in ((a, b), (b, a)):
                self.assertGreaterEqual(max(R.hit_power(m, foe.types) for m in c.moves), R.REAL_HIT,
                                        (c.describe(), foe.types))

    def test_stalled_live_matchups_get_fixed(self):
        """#229 Raikou (Smog only) vs Moltres; #248 Skull Bash into a steel type."""
        roster = R.Roster(os.path.join(DATA, "roster.toml"), random.Random(2))
        by = {f.key: f for f in roster.fighters}
        c = R.Corner(by["raikou"], ["Bonemerang", "Smog", "Heal Bell", "Thunder Wave"])
        roster.ensure_damage(c, ["fire", "flying"])
        self.assertGreaterEqual(max(R.hit_power(m, ["fire", "flying"]) for m in c.moves), R.REAL_HIT)
        self.assertIn("Smog", c.moves)              # the weakest move (Bonemerang, 0) was the one swapped


class Refunds(unittest.TestCase):
    def test_reasons(self):
        self.assertIn("double ko", REAL_DRAWS)
        self.assertNotIn("no damage", REAL_DRAWS)
        self.assertIn("turn limit", WIN_REASONS)
        self.assertEqual(refund_text("stalled: no move or HP change for 75 s (turn 3, menus 0x1, 0x0)"),
                         "The game got stuck")
        self.assertEqual(refund_text("no damage"), "Neither side could do damage")
        self.assertEqual(refund_text("fight took too long"), "Fight took too long")


if __name__ == "__main__":
    unittest.main()
