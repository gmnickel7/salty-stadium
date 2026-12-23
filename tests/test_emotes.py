"""Emotes in the overlay's chat box: Twitch's from the message data, 7TV's from the lists."""
import json
import unittest
from types import SimpleNamespace as NS

from saltystadium.events import EventBus
from saltystadium.gateway import ChatLine
from saltystadium.overlay import OverlayState, SevenTV
from saltystadium.twitch import TwitchTransport, parse_irc

IRC = "@display-name=Al;emotes={};id=m1;user-id=5 :al!al@al.tmi.twitch.tv PRIVMSG #saltystadium :{}"


class Emotes(unittest.TestCase):
    def test_irc_tag(self):
        l = parse_irc(IRC.format("425618:13-15,17-19/25:21-25", "\U0001F600 testing it LUL LUL Kappa"))
        self.assertEqual(l.emotes, {"LUL": "425618", "Kappa": "25"})      # positions count characters, not bytes
        self.assertEqual(parse_irc(IRC.format("25:0-4", "\x01ACTION Kappa hi\x01")).emotes, {"Kappa": "25"})
        for bad in ("", "x", "25", "25:9-", "a.b:0-4", "25:90-99"):
            self.assertEqual(parse_irc(IRC.format(bad, "Kappa hi")).emotes, {})

    def test_eventsub_fragments(self):
        got = []
        t = TwitchTransport(NS(), None)
        ev = {"chatter_user_login": "al", "chatter_user_id": "5", "message_id": "m1", "message": {
            "text": "hi LUL", "fragments": [{"type": "text", "text": "hi ", "emote": None},
                                            {"type": "emote", "text": "LUL", "emote": {"id": "425618"}}]}}
        t._notification(NS(offer=lambda line, feed: got.append(line)),
                        {"metadata": {"subscription_type": "channel.chat.message"}, "payload": {"event": ev}})
        self.assertEqual(got[0].emotes, {"LUL": "425618"})

    def test_chat_state(self):
        st = OverlayState(EventBus())
        st.add_chat(ChatLine("al", "hi LUL", emotes={"LUL": "425618"}), "ok")
        st.add_chat(ChatLine("al", "hi"), "ok")
        self.assertEqual(list(st.chat), [{"user": "al", "text": "hi LUL", "emotes": {"LUL": "425618"}},
                                         {"user": "al", "text": "hi"}])
        json.dumps(st.snapshot(), default=str)

    def test_popular_list_shows_without_a_channel_set(self):
        m = SevenTV().map
        self.assertRegex(m["catJAM"], r"^https://cdn\.7tv\.app/emote/\w+/2x\.webp$")
        self.assertFalse([n for n in m if n.startswith("!") or " " in n])


if __name__ == "__main__":
    unittest.main()
