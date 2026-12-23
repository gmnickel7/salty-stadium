"""A bet placed after the market opens but before bets_open (the game is still loading the fight) stays in the
overlay's BETS list, and so does its all-in pop-up (the owner, 2026-12-22: Proxy's 598 on Plup went missing)."""
import unittest

from saltystadium.events import EventBus
from saltystadium.overlay import OverlayState


class BetsGap(unittest.TestCase):
    def test_bet_in_the_loading_gap_is_kept(self):
        bus = EventBus()
        st = OverlayState(bus)
        bus.emit("receipt", {"ok": True, "user": "old", "text": "100 on red"})       # last match's bet
        bus.emit("market_open", {"match": 7})
        bus.emit("receipt", {"ok": True, "user": "Proxy", "text": "598 on green"})
        bus.emit("all_in", {"user": "Proxy", "credits": 598, "side": "blue", "name": "Plup"})
        bus.emit("bets_open", {"match": 7, "window_s": 40, "red": {"name": "A"}, "blue": {"name": "B"}})
        self.assertEqual([t["user"] for t in st.ticker], ["Proxy"])
        self.assertEqual(st.s["allin"]["credits"], 598)

    def test_without_market_open_bets_open_still_clears(self):
        bus = EventBus()
        st = OverlayState(bus)
        bus.emit("receipt", {"ok": True, "user": "old", "text": "100 on red"})
        bus.emit("bets_open", {"match": 8, "window_s": 40, "red": {"name": "A"}, "blue": {"name": "B"}})
        self.assertEqual(list(st.ticker), [])


if __name__ == "__main__":
    unittest.main()
