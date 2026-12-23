"""Pity right after every settled or refunded match for anyone under 50 (the owner, 2026-12-22 13:30Z)."""
import unittest

from tests import TempDir
from tests.test_core import bet, make
from saltystadium.markets import FightResult

RULE = dict(economy__topup_below=50, economy__topup_every_matches=1, economy__topup_to=500)


class Pity50(unittest.TestCase):
    def _one(self, stake, result="blue"):
        with TempDir() as tmp:
            s, led, svc = make(tmp, **RULE)
            svc.open("a", "b")
            bet(svc, "ann", f"!b {stake}")
            bet(svc, "bob", "!g 10")
            svc.lock()
            svc.settle(FightResult(result, 5))
            self.assertEqual(led.audit(), [])
            return led.balance(led.ids["ann"])

    def test_all_in_loss(self):
        self.assertEqual(self._one("all"), 500)

    def test_loss_leaving_49(self):
        self.assertEqual(self._one(951), 500)

    def test_loss_leaving_50(self):
        self.assertEqual(self._one(950), 50)

    def test_refund_tops_up_someone_already_under_50(self):
        with TempDir() as tmp:
            s, led, svc = make(tmp, **RULE)
            svc.open("a", "b")
            bet(svc, "cat", "!b 10")
            aid = led.account("dan", "dan")[0]
            led.transfer("x", [(aid, -980), (led.house, 980)])     # dan has 20 and no bet
            svc.lock()
            svc.settle(FightResult(None, 50, aborted=True))         # refunded match
            self.assertEqual(led.balance(aid), 500)
            self.assertIn(aid, svc.last_quiet_topups)
            self.assertEqual(led.audit(), [])

    def test_two_losses_in_a_row_pay_each_time_but_only_once_per_settlement(self):
        with TempDir() as tmp:
            s, led, svc = make(tmp, **RULE)
            for _ in range(2):
                svc.open("a", "b")
                bet(svc, "ann", "!b all")
                svc.lock()
                svc.settle(FightResult("blue", 5))
                self.assertEqual(led.balance(led.ids["ann"]), 500)
            aid = led.ids["ann"]
            led.transfer("x", [(aid, -490), (led.house, 490)])     # 10 left
            self.assertEqual(svc.topup_broke(svc.match_id), [])      # already paid for this settlement
            self.assertEqual(led.balance(aid), 10)
            self.assertEqual(led.audit(), [])


if __name__ == "__main__":
    unittest.main()
