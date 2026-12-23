"""Every fighter goes into a fight with HP_SCALE of its normal max HP (stock and custom alike)."""
import os
import random
import unittest

from saltystadium.game import fighters as F
from saltystadium.roster import HP_ROLL, STAT_ROLL, Roster

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


class HpScale(unittest.TestCase):
    def test_every_fighter_gets_scaled_max_hp(self):
        roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(4))
        for f in roster.fighters:
            if not f.slot:
                continue
            c = next(c for c in [roster._corner(f)])
            spec = F.FighterSpec.from_corner(c)
            full = F.gen2_stats(c.stats)
            self.assertEqual(spec.stats["hp"], max(1, round(full["hp"] * F.HP_SCALE)), f.key)
            self.assertEqual({k: v for k, v in spec.stats.items() if k != "hp"},
                             {k: v for k, v in full.items() if k != "hp"})

    def test_stats_are_rolled_new_from_one_range_and_only_hp_is_shown(self):
        roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(4))
        lo, hi = STAT_ROLL
        for f in (roster.find("entei"), next(f for f in roster.fighters if f.kind == "custom")):
            corners = [roster._corner(f) for _ in range(300)]
            for c in corners:
                self.assertEqual(set(c.stats), {"hp", "atk", "def", "spa", "spd", "spe"})
                self.assertTrue(all(lo <= v <= hi for k, v in c.stats.items() if k != "hp"))
                self.assertTrue(HP_ROLL[0] <= c.stats["hp"] <= HP_ROLL[1])
                self.assertEqual(c.describe()["hp"], F.FighterSpec.from_corner(c).stats["hp"])   # shown = fought with
                self.assertEqual(set(c.describe()), {"key", "name", "kind", "types", "moves", "hp"})
            hps = [c.max_hp for c in corners]
            self.assertTrue(150 <= min(hps) < 160)      # any fighter can come out weak ...
            self.assertTrue(287 < max(hps) <= 297)      # ... or strong ...
            for low in range(150, 297, 30):             # ... or anything in between
                self.assertTrue(any(low <= h < low + 30 for h in hps))

    def test_block_starts_on_a_full_bar(self):
        spec = {"species": 6, "name": "X", "moves": [1], "pp": [35],
                "stats": F.fight_stats({"hp": 78}), "types": None}
        b = F.block_bytes(spec, bytes(F.BLOCK))
        self.assertEqual(b[0x26:0x28], b[0x28:0x2A])                 # current HP = max HP
        self.assertEqual(int.from_bytes(b[0x28:0x2A], "big"), round(F.gen2_stats({"hp": 78})["hp"] * F.HP_SCALE))


if __name__ == "__main__":
    unittest.main()
