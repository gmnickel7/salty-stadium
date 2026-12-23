"""!proxybal (the owner, 2026-12-22): the channel account sees Proxy's balance, like !bal."""
import unittest

from tests import TempDir
from tests.test_owner_commands import OWNER, director, line


class ProxyBal(unittest.TestCase):
    def test_owner_gets_proxys_balance(self):
        with TempDir() as d:
            led, svc, dr = director(d)
            dr._on_chat_line(line("!proxybal"), "self")
            aid = led.find("proxy")
            self.assertEqual(list(dr.outbox.replies.values()), [svc.balance_text(aid)])
            self.assertEqual(dr.outbox.said, [])

    def test_silent_for_everyone_else(self):
        for text, uid, verdict, echo in (("!proxybal", "999", "ok", ()), ("!proxybal", "", "self", ()),
                                         ("!proxybal x", OWNER, "self", ()), ("!proxybal", OWNER, "self", {"!proxybal"})):
            with TempDir() as d:
                led, svc, dr = director(d, echo)
                dr._on_chat_line(line(text, uid), verdict)
                self.assertEqual((dr.outbox.replies, dr.outbox.said), ({}, []), (text, uid))


if __name__ == "__main__":
    unittest.main()
