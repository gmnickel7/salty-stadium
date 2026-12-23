"""The fighter pool: only legendaries, Pikachu, Blissey and the custom characters, level 100,
four random moves regardless of type. Stdlib only (no YAML needed)."""
import os
import random
import re
import unittest

from saltystadium.game.fighters import LEVEL, FighterSpec
from saltystadium.roster import Roster

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
LEGENDS = {144, 145, 146, 150, 151, 243, 244, 245, 249, 250, 251}
PIKACHU, BLISSEY = 25, 242
NEW_POKEMON = {122, 196, 197}       # Mr. Mime, Espeon, Umbreon (owner, 2026-12-22)


def characters_yaml():
    with open(os.path.join(DATA, "characters.yaml")) as fh:
        text = fh.read()
    kept = {int(n) for n in re.search(r"kept_species:\s*\[([^\]]*)\]", text).group(1).split(",")}
    chars = {int(s): n.strip('"') for n, s in re.findall(r"name:\s*(\"[^\"]+\"|\w+),.*?slot:\s*(\d+)", text)}
    return kept, chars


class Pool(unittest.TestCase):
    def setUp(self):
        self.roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(7))

    def test_only_allowed_fighters(self):
        kept, chars = characters_yaml()
        pokemon = {f.slot for f in self.roster.fighters if f.kind == "pokemon"}
        custom = {f.slot: (f.label or f.name).upper() for f in self.roster.fighters if f.kind == "custom"}
        self.assertEqual(pokemon, LEGENDS | {PIKACHU} | NEW_POKEMON)
        self.assertLessEqual(pokemon, kept)      # Blissey stays in the ROM but is out of the pool
        self.assertLessEqual(custom.items(), chars.items())   # same slots and names as the ROM build
        self.assertEqual(len(custom), 165)       # 11 viral (batch c2) + 15 viral (batch c1) + 94 + the 44 of batch 137 + Plup, Hades, Marie Antoinette (Thor, Loki, Frankenstein, Andy Warhol, Edgar Degas and Baba Yaga out); Blissey and the 2 colour placeholders left (bronze, ivory) are out
        slots = [f.slot for f in self.roster.fighters]
        self.assertEqual(len(slots), len(set(slots)))
        self.assertEqual(len({f.key for f in self.roster.fighters}), len(slots))

    def test_picks(self):
        seen = set()
        for _ in range(3000):
            red, blue = self.roster.pick()
            self.assertIsNot(red.fighter, blue.fighter)
            for c in (red, blue):
                seen.add(c.fighter.key)
                self.assertEqual(len(set(c.moves)), 4)
                self.assertTrue(set(c.moves) <= set(self.roster.moves))
        self.assertEqual(seen, {f.key for f in self.roster.fighters})

    def test_every_fighter_builds_for_the_game(self):
        for f in self.roster.fighters:
            spec = FighterSpec.from_corner(type("C", (), {"fighter": f, "moves": self.roster.moves[:4]})())
            self.assertEqual(spec.species, f.slot)
            self.assertLessEqual(len(spec.name), 10)
            self.assertTrue(all(0 < s < 1000 for s in spec.stats.values()), f.key)
        for m in self.roster.moves:   # every allowed move has a game id
            FighterSpec.from_corner(type("C", (), {"fighter": f, "moves": [m] * 4})())
        self.assertEqual(LEVEL, 100)


if __name__ == "__main__":
    unittest.main()


class RandomTypes(unittest.TestCase):
    def test_custom_fighters_get_new_random_types_each_fight_and_pokemon_keep_theirs(self):
        from saltystadium.game.fighters import FighterSpec, TYPE_IDS, type_addr
        roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(3))
        seen = {}
        for _ in range(1000):
            for c in roster.pick():
                if c.fighter.kind == "custom":
                    self.assertIn(len(c.types), (1, 2))
                    self.assertTrue(set(c.types) <= set(TYPE_IDS))
                    seen.setdefault(c.fighter.key, set()).add(tuple(c.types))
                    spec = FighterSpec.from_corner(c)
                    self.assertEqual(len(spec.types), 2)
                    self.assertEqual(spec.types[0], TYPE_IDS[c.types[0]])
                else:
                    self.assertEqual(c.types, list(c.fighter.types))
                    self.assertIsNone(FighterSpec.from_corner(c).types)
                self.assertEqual(c.describe()["types"], c.types)
        self.assertTrue(all(len(v) > 1 for v in seen.values()))
        self.assertEqual(type_addr(6), 0x80098321 + 5 * 22 + 6)   # Charizard's row, checked in game


class FighterCooldown(unittest.TestCase):
    def test_a_fighter_never_returns_within_5_games(self):
        roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(5))
        games = [tuple(c.fighter.key for c in roster.pick()) for _ in range(2000)]
        for i, g in enumerate(games):
            for j in range(max(0, i - 4), i):
                self.assertFalse(set(g) & set(games[j]), (i, j, g, games[j]))
        self.assertTrue(any(set(games[i]) & set(games[i - 5]) for i in range(5, len(games))))  # game 6 is allowed

    def test_cooldown_carries_over_a_restart(self):
        roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(1))
        before = [("lebron_james", "michael_cera"), ("mew", "lugia"), ("jerma", "zun"), ("mao_zedong", "cthulhu")]
        roster.remember(before)
        for _ in range(50):
            r2 = Roster(os.path.join(DATA, "roster.toml"), random.Random(_))
            r2.remember(before)
            keys = {c.fighter.key for c in r2.pick()}
            self.assertFalse(keys & {k for g in before for k in g})


@unittest.skipUnless(os.path.isdir(os.path.join(DATA, "models")) and os.path.isdir(os.path.join(DATA, "voices")),
                     "needs the private fighter assets (data/models, data/voices), not in the public repo")
class CompleteFightersOnly(unittest.TestCase):
    def test_a_fighter_missing_any_part_is_left_out(self):
        import shutil, tempfile
        roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(1))
        with tempfile.TemporaryDirectory() as d:
            for sub in ("models", "voices"):
                shutil.copytree(os.path.join(DATA, sub), os.path.join(d, sub))
            shutil.copy(os.path.join(DATA, "characters.yaml"), d)
            before = set(roster.missing_parts(d))
            os.remove(os.path.join(d, "models", "lugia.png"))
            os.remove(os.path.join(d, "voices", "names", "jerma_end.wav"))
            miss = roster.missing_parts(d)
            self.assertEqual(miss["lugia"], ["overlay picture"])
            self.assertEqual(miss["jerma"], ["name clip_end"])
            self.assertEqual(set(miss) - before, {"lugia", "jerma"})
            n = len(roster.fighters)
            roster.keep_complete(d)
            self.assertEqual(len(roster.fighters), n - len(miss))
            self.assertFalse({"lugia", "jerma"} & {f.key for f in roster.fighters})


class ForcedFighter(unittest.TestCase):
    def test_forced_fighter_is_in_every_matchup_even_in_cooldown(self):
        from unittest import mock
        from saltystadium import roster as R
        r = Roster(os.path.join(DATA, "roster.toml"), random.Random(3))
        r.allow_force = True
        with mock.patch.object(R, "forced_fighter", lambda: "mao_zedong"):
            for _ in range(6):
                red, blue = r.pick()
                self.assertIn("mao_zedong", (red.fighter.key, blue.fighter.key))
                self.assertNotEqual(red.fighter.key, blue.fighter.key)


class MovePool(unittest.TestCase):
    def setUp(self):
        self.roster = Roster(os.path.join(DATA, "roster.toml"), random.Random(11))

    def test_every_gen2_move_but_struggle(self):
        self.assertEqual(len(self.roster.moves), 250)
        self.assertEqual(len(set(self.roster.moves)), 250)
        self.assertNotIn("Struggle", self.roster.moves)
        for m in ("Dig", "Fly", "Earthquake", "Sketch", "Beat Up"):
            self.assertIn(m, self.roster.moves)
        self.assertLessEqual(set(self.roster.move_weight), set(self.roster.moves))

    def test_self_ko_moves_are_rarer(self):
        n, boom, dig = 20000, 0, 0
        for _ in range(n):
            mv = self.roster.pick_moves()
            self.assertEqual(len(set(mv)), 4)
            boom += "Explosion" in mv
            dig += "Dig" in mv
        self.assertLess(boom, dig * 0.45)        # weight 0.3 vs 1
        self.assertGreater(boom, 0)

    def test_each_fighter_can_hurt_the_other(self):
        from saltystadium.roster import can_hurt
        for _ in range(5000):
            red, blue = self.roster.pick()
            for me, foe in ((red, blue), (blue, red)):
                self.assertEqual(len(set(me.moves)), 4)
                self.assertTrue(any(can_hurt(m, foe.types) for m in me.moves), (me.moves, foe.types))
        self.assertFalse(can_hurt("Tackle", ["ghost"]))
        self.assertFalse(can_hurt("Earthquake", ["fire", "flying"]))
        self.assertFalse(can_hurt("Splash", ["fire"]))
        self.assertTrue(can_hurt("Crunch", ["ghost"]))
        self.assertTrue(can_hurt("Shadow Ball", ["psychic"]))

    def test_dream_eater_comes_with_a_sleep_move(self):
        seen = 0
        for _ in range(20000):
            red, blue = self.roster.pick()
            for c in (red, blue):
                self.assertEqual(len(set(c.moves)), 4)
                for m, need in self.roster.move_needs.items():
                    if m in c.moves:
                        seen += 1
                        self.assertTrue(any(p in c.moves for p in need), c.moves)
        self.assertGreater(seen, 100)


class WeightTests(unittest.TestCase):
    def test_favourites_have_weight_and_show_up_more_often(self):
        import collections, random
        from saltystadium.roster import Roster
        r = Roster(os.path.join(DATA, "roster.toml"), rng=random.Random(3))
        fav = {f.key for f in r.fighters if f.weight > 1}
        self.assertEqual(fav, {"ishowspeed", "kai_cenat", "mrbeast", "cristiano_ronaldo", "lebron_james"})
        c = collections.Counter()
        for _ in range(20000):
            a, b = r.pick()
            c[a.fighter.key] += 1; c[b.fighter.key] += 1
        others = [v for k, v in c.items() if k not in fav]
        self.assertGreater(min(c[k] for k in fav), sum(others) / len(others) * 1.2)
