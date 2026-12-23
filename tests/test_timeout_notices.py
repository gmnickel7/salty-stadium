"""Timeout notices go through the bot's rate-limited outbox, merged in a raid, so they can't crowd out bet messages."""
import asyncio
import unittest

from saltystadium.stream import build_stack, timeout_notices
from tests.test_stream import settings


class TimeoutNotices(unittest.TestCase):
    def run_raid(self, n):
        async def go():
            s = settings()
            s.db_path = ":memory:"
            d = build_stack(s)["director"]
            sent = []

            async def send(text):
                sent.append(text)
            d.outbox.gw.send = send
            say = timeout_notices(d.outbox)
            for i in range(n):
                say(f"@spam{i} timed out 5 minutes: please no chat art or links here. Next time it's 1 hour.")
            d.outbox.say("BETS OPEN")
            await d.outbox.drain()
            d.svc.ledger.close()
            return sent
        return asyncio.run(go())

    def test_one_viewer_gets_the_normal_line(self):
        sent = self.run_raid(1)
        self.assertEqual(len(sent), 2)
        self.assertTrue(any(t.startswith("@spam0 timed out 5 minutes") for t in sent))

    def test_a_raid_is_one_line_and_bets_still_get_out(self):
        sent = self.run_raid(300)
        self.assertEqual(len(sent), 2)
        self.assertIn("BETS OPEN", sent)
        self.assertTrue(any(t.startswith("300 accounts timed out") for t in sent))


if __name__ == "__main__":
    unittest.main()
