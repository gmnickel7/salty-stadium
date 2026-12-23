import random
import unittest

from saltystadium.announcer_lines import AnnouncerLines, load_lines
from saltystadium.events import EventBus


class AnnouncerLinesTests(unittest.TestCase):
    def setUp(self):
        self.t = [0.0]
        self.said = []
        self.busy = [False]
        self.bus = EventBus()
        self.a = AnnouncerLines(self.bus, self.said.append, busy=lambda: self.busy[0], chance=1.0,
                                turns=(2, 2), min_gap_s=10, rng=random.Random(1),
                                lines=["one", "two", "three"], clock=lambda: self.t[0])

    def fight(self, turns, dt=5.0):
        self.bus.emit("fighting", {"match": 1})
        for turn in range(1, turns + 1):
            self.t[0] += dt
            self.bus.emit("fight_tick", {"turn": turn})

    def test_at_most_one_line_every_3_fights_and_rarer_by_default(self):
        for _ in range(9):
            self.fight(8)
        self.assertEqual(len(self.said), 3)                 # fights 1, 4 and 7
        self.assertEqual(AnnouncerLines(EventBus(), print, lines=["x"]).chance, 0.25)

    def test_one_line_per_fight(self):
        self.fight(8)
        self.assertEqual(len(self.said), 1)
        self.assertIn(self.said[0], ["one", "two", "three"])

    def test_waits_for_gap_and_busy(self):
        self.busy[0] = True
        self.fight(8)
        self.assertEqual(self.said, [])
        self.busy[0] = False
        self.t[0] += 5
        self.bus.emit("fight_tick", {"turn": 9})
        self.assertEqual(len(self.said), 1)

    def test_nothing_after_fight_ends(self):
        self.bus.emit("fighting", {"match": 1})
        self.bus.emit("settled", {"match": 1})
        self.t[0] += 60
        self.bus.emit("fight_tick", {"turn": 5})
        self.assertEqual(self.said, [])

    def test_chance_zero_never_speaks(self):
        self.a.chance = 0.0
        self.fight(8)
        self.assertEqual(self.said, [])

    def test_shipped_lines_are_generic(self):
        lines = load_lines()
        self.assertGreater(len(lines), 20)
        for l in lines:
            self.assertLessEqual(len(l), 200)


if __name__ == "__main__":
    unittest.main()
