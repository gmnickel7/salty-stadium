"""Second chat feed (read-only IRC): parsing, and a line both feeds deliver counts once."""
import json
import os
import unittest
from types import SimpleNamespace as NS

from saltystadium import config
from saltystadium.gateway import ChatLine, Gateway
from saltystadium.twitch import parse_irc
from tests import TempDir

RAW = ("@badge-info=subscriber/3;badges=moderator/1,subscriber/3;color=#FF0000;display-name=Alice\\sA;"
       "id=0b6f2a54-1c3e-4d0a-9a3f-123456789abc;mod=1;reply-parent-msg-id=x;user-id=12345678 "
       ":alice!alice@alice.tmi.twitch.tv PRIVMSG #saltystadium :!b 100")


class ParseIrc(unittest.TestCase):
    def test_privmsg_with_tags(self):
        l = parse_irc(RAW)
        self.assertEqual((l.user, l.text, l.user_id, l.msg_id, l.display, l.source, l.trusted),
                         ("alice", "!b 100", "12345678", "0b6f2a54-1c3e-4d0a-9a3f-123456789abc", "Alice A",
                          "twitch", True))

    def test_other_lines_and_action(self):
        self.assertIsNone(parse_irc(":tmi.twitch.tv RECONNECT"))
        self.assertIsNone(parse_irc("PING :tmi.twitch.tv"))
        self.assertIsNone(parse_irc("@emote-only=0 :tmi.twitch.tv ROOMSTATE #saltystadium"))
        act = RAW.replace(":!b 100", ":\x01ACTION waves\x01")
        self.assertEqual(parse_irc(act).text, "waves")
        self.assertEqual(parse_irc(RAW.replace(":!b 100", ":a :colon in it")).text, "a :colon in it")


class TwoFeeds(unittest.TestCase):
    def gw(self, d):
        s = config.load(db_path=os.path.join(d, "t.db"), mode="live")
        g = Gateway(s)
        g.log_path = os.path.join(d, "chat_in.jsonl")
        return g

    def test_same_id_counts_once_whichever_feed_is_first(self):
        with TempDir() as d:
            g = self.gw(d)
            seen = []
            g.listeners.append(lambda line, v: seen.append(v))
            a = ChatLine("alice", "!b 100", user_id="1", msg_id="m1", source="twitch")
            b = ChatLine("alice", "!b 100", user_id="1", msg_id="m1", source="twitch")
            self.assertEqual(g.offer(a, feed="irc"), "ok")
            self.assertEqual(g.offer(b, feed="eventsub"), "duplicate")
            self.assertEqual(g.inbox.qsize(), 1)
            self.assertEqual(seen, ["ok"])                  # listeners (owner commands) run once
            c = ChatLine("alice", "!b 100", user_id="1", msg_id="m2", source="twitch")
            self.assertEqual(g.offer(c, feed="eventsub"), "ok")   # a later identical line is a new bet line
            g.flush_log()                                   # written once a second, not per line
            rows = [json.loads(x) for x in open(g.log_path, encoding="utf-8")]
            self.assertEqual([(r["feed"], r["verdict"]) for r in rows],
                             [("irc", "ok"), ("eventsub", "dup_of_irc"), ("eventsub", "ok")])
            self.assertEqual(g.status()["feeds"], {"irc": 1, "eventsub": 2})

    def test_owner_line_from_both_feeds_runs_once(self):
        with TempDir() as d:
            g = self.gw(d)
            g.ignored = {"saltystadium", "555"}
            hits = []
            g.listeners.append(lambda line, v: hits.append(v))
            for feed in ("eventsub", "irc"):
                g.offer(ChatLine("saltystadium", "!award x 5 reason:y", user_id="555", msg_id="o1",
                                 source="twitch"), feed=feed)
            self.assertEqual(hits, ["self"])


if __name__ == "__main__":
    unittest.main()
