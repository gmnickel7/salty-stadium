"""Auto-ban must never hit channel staff (broadcaster, moderators, VIPs), whatever they post."""
from saltystadium.gateway import ChatLine
from saltystadium.moderation import AutoModerator
from saltystadium.twitch import TwitchTransport


class _GW:
    def __init__(self):
        self.lines = []

    def offer(self, line):
        self.lines.append(line)


def _event(badges):
    return {"metadata": {"subscription_type": "channel.chat.message", "message_id": "m1"},
            "payload": {"event": {"chatter_user_login": "alice", "chatter_user_id": "42", "chatter_user_name": "Alice",
                                  "message_id": "m1", "message": {"text": "clip: twitch.tv/x/clip/abc"},
                                  "badges": badges}}}


def test_staff_badges_mark_line_trusted():
    for badges, want in (([{"set_id": "moderator", "id": "1"}], True), ([{"set_id": "vip", "id": "1"}], True),
                         ([{"set_id": "subscriber", "id": "12"}], False), ([], False), (None, False)):
        gw = _GW()
        TwitchTransport._notification(None, gw, _event(badges))
        assert gw.lines[0].trusted is want, badges


def test_trusted_line_is_never_auto_banned():
    mod = AutoModerator()
    link = "check out spam-site.com/free"
    assert mod.check(ChatLine("alice", link, user_id="42", source="twitch", trusted=True)) == ""
    assert mod.check(ChatLine("bob", link, user_id="43", source="twitch")) != ""
