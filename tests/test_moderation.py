"""Auto-ban of chat spam: links, stream-growth / viewer-bot ads, ASCII art."""
import asyncio
import json
import unittest

from saltystadium import config
from saltystadium.gateway import ChatLine, Gateway
from saltystadium.moderation import SpamFilter
from saltystadium.twitch import Helix

SPAM = {
    "ad": [
        "Yo bro, just wanted to show some real love for your stream cause you've genuinely got crazy potential "
        "and I'd love to connect you with a top twitch streamer who helps small streamers grow. If you're "
        "interested, add AKALI4 on Discord and say MICHEAL sent you. No pressure. This could be the push your "
        "stream needs",
        "Best viewers on streamboo",
        "Cheap viewers, prime subs and follows for your stream",
        "Hey, I can help you get more viewers and followers, DM me on d1sc0rd",
        "Wanna become famous? Buy followers, primes and viewers",
        "Hello, I'm a graphic designer, I make overlays and emotes for your channel. Add me on Instagram",
    ],
    "link": [
        "check this out https://example.com/x",
        "go to www.example.org",
        "free skins at example(dot)com",
        "bit.ly/abc123",
        "discord.gg/abcdef join",
    ],
    "ascii_art": [
        "⠀⠀⠀⠀⣀⣤⣤⣤⣀⠀⠀⠀⠀⠀⣿⣿⣿⣿⣿⣿⡆⠀⠀⢀⣿⣿⣿⣿⣿⣿⡇",
        "░░░░▄▄▄▄▀▀▀▀▀▀▀▀▄▄▄▄░░░░ ░░▄▀░░░░░░░░░░░░░░▀▄░░",
        "/\\/\\/\\_-_-_|||<><>|||_-_-_/\\/\\/\\ ::;;::;;::  ()()()()()_\\_\\_\\",
    ],
}
CLEAN = [
    "!bet blue 100", "!b 50", "LETS GO RED", "this stream is fire lol", "gg", "PogChamp PogChamp",
    "who do you think wins? red has better potential", "is there a discord for this?",
    "you guys are the best viewers", "lol...what", "1.5x odds is nuts", "!b 1000",
    "wait was that a crit?!?!", "u.s. politics in pokemon is wild", "😂😂😂",
]


class FilterTests(unittest.TestCase):
    def test_spam_caught(self):
        f = SpamFilter()
        for why, lines in SPAM.items():
            for text in lines:
                self.assertEqual(f.reason(text), why, text)

    def test_normal_chat_passes(self):
        f = SpamFilter()
        for text in CLEAN:
            self.assertEqual(f.reason(text), "", text)


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_spammer_banned_once_and_line_dropped(self):
        calls = []

        def http(method, url, headers, body):
            calls.append((method, url, json.loads(body)))
            return 200, {"data": [{}]}
        s = config.load()
        s.mode = "live"
        s.gateway.admin_ids = ["9"]
        helix = Helix(s.gateway, {"client_id": "c", "access_token": "a", "bot_user_id": "1",
                                  "broadcaster_user_id": "2"}, http=http)

        class T:
            pass
        tr = T()
        tr.helix = helix
        gw = Gateway(s, tr)
        ad = SPAM["ad"][0]
        self.assertEqual(gw.offer(ChatLine("micheal", ad, user_id="55", msg_id="a", source="twitch")), "spam")
        self.assertEqual(gw.offer(ChatLine("micheal", ad, user_id="55", msg_id="b", source="twitch")), "spam")
        self.assertNotEqual(gw.offer(ChatLine("owner", "https://x.com", user_id="2", source="twitch")), "spam")
        self.assertNotEqual(gw.offer(ChatLine("mod", "https://x.com", user_id="9", source="twitch")), "spam")
        await asyncio.sleep(0.1)
        self.assertEqual(gw.inbox.qsize(), 0)
        self.assertEqual(len(calls), 1)
        method, url, body = calls[0]
        self.assertEqual(method, "POST")
        self.assertIn("/moderation/bans?broadcaster_id=2&moderator_id=1", url)
        self.assertEqual(body["data"]["user_id"], "55")
        self.assertEqual(gw.status()["automod"]["banned"], 1)

    async def test_ladder_spared_and_alerts(self):
        from unittest import mock
        from saltystadium import moderation
        calls, flagged, alerts, said = [], [], [], []

        def http(method, url, headers, body):
            calls.append(json.loads(body)["data"])
            return 200, {"data": [{}]}
        s = config.load()
        s.mode = "live"
        helix = Helix(s.gateway, {"client_id": "c", "access_token": "a", "bot_user_id": "1",
                                  "broadcaster_user_id": "2"}, http=http)

        class T:
            pass
        tr = T()
        tr.helix = helix
        gw = Gateway(s, tr)
        am = gw.automod
        am.on_flag.append(lambda *a: flagged.append(a))
        am.on_action.append(lambda *a: alerts.append((a[0], a[4])))
        am.spared.append(lambda uid: uid == "80")
        am.say = said.append
        art = SPAM["ascii_art"][0]
        t = [1000.0]
        with mock.patch.object(moderation.time, "time", lambda: t[0]):
            for i, n in enumerate(("c", "c2", "d", "e")):
                t[0] += 60
                self.assertEqual(gw.offer(ChatLine("artist", art, user_id="70", msg_id=n + "x", source="twitch")), "spam")
                if i == 0:                                # the other feed's copy: no second strike
                    gw.offer(ChatLine("artist", art, user_id="70", msg_id=n + "y", source="irc"))
            t[0] += 60
            gw.offer(ChatLine("richguy", SPAM["ad"][0], user_id="80", msg_id="f", source="twitch"))
            gw.offer(ChatLine("micheal", SPAM["ad"][0], user_id="55", msg_id="g", source="twitch"))
            await asyncio.sleep(0.1)
        self.assertEqual([c.get("duration") for c in calls], [300, 3600, None, None])
        self.assertTrue(calls[0]["reason"].startswith("Warning:"))
        self.assertEqual([c["user_id"] for c in calls], ["70", "70", "70", "55"])
        self.assertEqual([a[:2] for a in flagged], [("artist", "70"), ("micheal", "55")])
        self.assertEqual(alerts[0], ("artist", "timed out 5 minutes"))
        self.assertEqual(alerts[1], ("artist", "timed out 1 hour"))
        self.assertEqual(alerts[2], ("artist", "banned"))
        self.assertTrue(alerts[3][1].startswith("flagged, no action"))
        self.assertEqual(len(said), 2)


if __name__ == "__main__":
    unittest.main()
