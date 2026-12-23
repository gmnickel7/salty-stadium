"""Top credits on the overlay: refreshed right away, ranked by true totals (stakes riding count)."""
import time
import unittest

from saltystadium.events import EventBus
from saltystadium.overlay import OverlayState
from tests import TempDir
from tests.test_core import bet, make


class LiveTop(unittest.TestCase):
    def test_award_and_bet_mid_match(self):
        with TempDir() as d:
            _, led, svc = make(d)
            for u in ("ann", "bob", "cat"):
                led.account(u)
            led.flush()
            ov = OverlayState(EventBus(), svc)
            top = lambda: {r["user"]: r["credits"] for r in ov.snapshot()["top"]}
            self.assertEqual(top()["ann"], 1000)
            svc.open("a", "b")
            self.assertTrue(bet(svc, "ann", "!b 600").ok)
            svc.lock()                                   # 600 of ann's credits are now in escrow
            self.assertEqual(led.balance(led.ids["ann"]), 400)
            led.transfer("award", [(led.mint, -81), (led.ids["bob"], 81)])
            ov._top_at = 0.0                             # (the list refreshes once a second)
            t = top()
            self.assertEqual(t["ann"], 1000)             # true total: the bet doesn't lower it
            self.assertEqual(t["bob"], 1081)             # the award shows mid-match
            self.assertEqual(list(t)[0], "bob")


if __name__ == "__main__":
    unittest.main()
