"""!move <name> (the owner, 2026-12-22): type, physical/special/status, PP and description, without chat floods."""
import time
import tomllib
import unittest

from saltystadium.commands import parse
from saltystadium.config import DATA_DIR, Chat
from saltystadium.moves import UNKNOWN, MoveDex, key
from tests import TempDir
from tests.test_owner_commands import director, line


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def dex():
    c = Clock()
    return MoveDex(Chat(), now=c), c


class Data(unittest.TestCase):
    def test_every_move_in_the_pool_is_known_and_fits_one_line(self):
        d, _ = dex()
        with open(DATA_DIR / "roster.toml", "rb") as f:
            pool = tomllib.load(f)["moves"]["allowed"]
        self.assertEqual(len(d.moves), 251)
        for name in pool:
            m = d.moves[key(name)]
            self.assertEqual(m["name"], name)
            self.assertTrue(1 <= m["pp"] <= 40 and m["text"] and len(m["text"]) < 110, name)

    def test_category_follows_the_type(self):
        d, _ = dex()
        special = {"Fire", "Water", "Grass", "Electric", "Psychic", "Ice", "Dragon", "Dark"}
        for m in d.moves.values():
            if m["category"] in ("Physical", "Special"):
                self.assertEqual(m["category"] == "Special", m["type"] in special, m["name"])
        for name, want in (("Fire Punch", "Special"), ("Crunch", "Special"), ("Shadow Ball", "Physical"),
                           ("Sludge Bomb", "Physical"), ("Guillotine", "Physical"), ("Bide", "Physical"),
                           ("Seismic Toss", "Physical"), ("Toxic", "Status"), ("Curse", "Status"),
                           ("Hidden Power", "Physical or Special to match")):
            self.assertEqual(d.moves[key(name)]["category"], want, name)


class Lookup(unittest.TestCase):
    def test_answer(self):
        d, _ = dex()
        self.assertEqual(d.answer("ann", "thunderbolt"),
                         "Thunderbolt | Electric | Special | Power 95 | 15 PP | An ELECTRIC-type attack. "
                         "Has a one-in-ten chance of paralyzing the target.")

    def test_power(self):
        d, _ = dex()
        for name, want in (("Surf", 95), ("Double Kick", 30), ("Counter", "Varies"), ("Seismic Toss", "Varies"),
                           ("Bide", "Varies"), ("Fissure", "One-hit KO"), ("Guillotine", "One-hit KO"),
                           ("Horn Drill", "One-hit KO"), ("Growl", None), ("Toxic", None)):
            self.assertEqual(d.moves[key(name)].get("power"), want, name)
        for m in d.moves.values():      # status moves never show a power; attacks always do
            self.assertEqual(m["category"] == "Status", m.get("power") is None, m["name"])
        self.assertIn("| Varies | 20 PP |", d.answer("bob", "counter"))
        self.assertIn("| One-hit KO | 5 PP |", d.answer("cat", "fissure"))
        self.assertNotIn("Power", d.answer("dan", "growl"))
        d2, c = dex()
        for m in d2.moves.values():     # the longest reply, with the longest Twitch name, fits one chat line
            c.t += 100
            self.assertLessEqual(len("@" + "x" * 25 + " " + d2.answer("u", m["name"])), 480, m["name"])

    def test_spelling(self):
        d, _ = dex()
        for typed, want in (("FIRE BLAST", "Fire Blast"), ("fireblast", "Fire Blast"), ("Double Edge", "Double-Edge"),
                            ("self destruct", "Self-Destruct"), ("selfdestruct", "Self-Destruct"),
                            ("softboiled", "Soft-Boiled"), ("high jump kick", "Hi Jump Kick"),
                            ("hi jump kick", "Hi Jump Kick"), ("feint attack", "Faint Attack"),
                            ("faint attack", "Faint Attack"), ("thunderbolt!", "Thunderbolt"),
                            ("thunderblot", "Thunderbolt"), ("acid", "Acid"), ("conversion2", "Conversion 2")):
            m = d.find(typed)
            self.assertEqual(m and m["name"], want, typed)
        self.assertIsNone(d.find("bullet punch"))           # a later game's move, not a typo of Mach Punch

    def test_unknown_move_never_repeats_the_viewers_words(self):
        d, _ = dex()
        self.assertEqual(d.answer("ann", "some rude words"), UNKNOWN)

    def test_cooldowns(self):
        d, c = dex()
        self.assertTrue(d.answer("ann", "surf"))
        self.assertIsNone(d.answer("Ann", "fly"))           # same viewer, too soon
        self.assertIsNone(d.answer("bob", "surf"))          # just explained
        self.assertTrue(d.answer("bob", "fly"))
        self.assertTrue(d.answer("cat", "dig"))
        self.assertIsNone(d.answer("dan", "cut"))           # chat-wide limit: 3 per 15 s
        c.t += 16
        self.assertTrue(d.answer("dan", "cut"))
        self.assertIsNone(d.answer("eve", "surf"))
        c.t += 5
        self.assertTrue(d.answer("eve", "surf"))

    def test_a_crowd_gets_at_most_three_answers_per_window(self):
        d, c = dex()
        names = list(d.moves)
        got = sum(bool(d.answer(f"u{i}", names[i % 251])) for i in range(1000))
        self.assertEqual(got, 3)

    def test_a_missing_data_file_only_switches_the_command_off(self):
        d = MoveDex(Chat(), path=DATA_DIR / "no_such_file.json")
        self.assertIsNone(d.answer("ann", "surf"))

    def test_lookup_is_quick(self):
        d, _ = dex()
        t = time.perf_counter()
        for i in range(50):
            d.find("x" * 90)
        self.assertLess((time.perf_counter() - t) / 50, 0.02)


class InDirector(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("!move Fire Blast", {}).selection, "fire blast")
        self.assertIsNone(parse("!move", {}))
        self.assertIsNone(parse("!moves surf", {}))

    def test_viewer_and_channel_account(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            dr.moves = MoveDex(Chat())
            before = led.balance(led.ids["id:42"])
            dr.handle("proxy", "!move surf", "42", "Proxy")
            self.assertTrue(dr.outbox.said[-1].startswith("@Proxy Surf | Water | Special | Power 95 | 15 PP | "))
            dr._on_chat_line(line("!move fly"), "self")
            self.assertTrue(dr.outbox.said[-1].startswith("@saltystadium Fly | Flying | Physical | Power 70 | 15 PP | "))
            self.assertEqual(led.balance(led.ids["id:42"]), before)
            dr._on_chat_line(line("!move nonsense"), "self")     # the channel account gets no error text
            self.assertEqual(len(dr.outbox.said), 2)


if __name__ == "__main__":
    unittest.main()
