"""Auto-ban for chat spam: links, stream-growth / viewer-bot ads and ASCII-art pictures.

Gateway.offer runs every incoming line through `SpamFilter.reason(text)` before anything
else. A hit drops the line and, for Twitch lines, bans the sender through Helix
(POST /moderation/bans, needs the moderator:manage:banned_users scope on the bot token).
The broadcaster, the bot and admin ids are never banned.
"""
from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from collections import deque

# ---------------------------------------------------------------- detection
_TLDS = ("com|net|org|gg|tv|ly|io|xyz|ru|me|co|uk|us|shop|store|live|link|site|top|online|pro|club|fun|"
         "info|biz|app|cc|to|vip|win|bet|ws|su|in|de|fr|be|tk|ml|ga|cf|gq|sh|so|lol|social|space|world|click")
_LINK = re.compile(
    r"https?://|\bwww\s*\.|"
    r"\b[a-z0-9-]{2,}\s*(?:\.|\(\s*dot\s*\)|\[\s*dot\s*\]|\{\s*dot\s*\}|\s+dot\s+)\s*(?:" + _TLDS + r")\b(?:\s*/|\s|$)",
    re.I)

# Phrases that alone mark a viewer-bot / follower-selling ad.
_HARD = [
    "cheap viewers", "buy viewers", "buy followers", "buy follows", "cheap followers",
    "free viewers", "free followers", "follow bot", "followbot",
    "streamboo", "dogehype", "streamrise", "streamviewers", "twitchboost", "bigfollows",
    "remove the space", "remove space", "remove spaces", "become famous",
    "upgrade your stream", "boost your stream", "promote your stream", "grow your stream",
    "grow your channel", "helps small streamers", "help small streamers", "small streamers grow",
]
# An ad pitch: something about growing the channel ...
_PITCH = [
    "viewers", "followers", "follows", "subscribers", "grow", "growth", "promote", "promotion",
    "viewbot", "viewbots", "view bot", "view bots", "small streamer", "small streamers", "top streamer",
    "big streamer", "your stream", "your channel", "potential",
    "exposure", "audience", "overlay", "emotes", "graphics", "panels", "collab",
]
# ... plus a way to get in touch off-platform.
_CONTACT = [
    "discord", "telegram", "whatsapp", "snapchat", "instagram", "insta", "dm me", "message me",
    "add me", "hit me up", "reach out", "contact me", "connect you", "check my bio", "my profile",
    "say i sent", "sent you", "add on",
]

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] != "M")      # combining marks (zalgo)
    return " ".join(t.split())


def _words(t: str) -> str:
    """Lower-case words only, leetspeak undone, so 'D1sc0rd' and 'd.i.s.c.o.r.d' both read 'discord'."""
    t = t.translate(_LEET)
    t = re.sub(r"(?<=\w)[.\-_*](?=\w)", "", t)
    return " " + " ".join(re.sub(r"[^a-z ]+", " ", t).split()) + " "


def _art_chars(text: str) -> int:
    n = 0
    for ch in text:
        o = ord(ch)
        if (0x2800 <= o <= 0x28FF or 0x2500 <= o <= 0x259F or 0x25A0 <= o <= 0x25FF
                or 0x1FB00 <= o <= 0x1FBFF or 0xE000 <= o <= 0xF8FF):
            n += 1
    return n


class SpamFilter:
    """Pure text check. `reason(text)` returns '' for a normal line, else a short label."""

    def reason(self, text: str) -> str:
        if not text:
            return ""
        raw = text
        t = _norm(text)
        w = _words(t)                       # ads first: an ad with a link must still ban (only "ad" bans)
        wt = w.replace(" ", "")
        if any(h.replace(" ", "") in wt for h in _HARD):
            return "ad"
        if any(f" {p} " in w for p in _PITCH) and any(f" {c} " in w for c in _CONTACT):
            return "ad"
        if _LINK.search(t):
            if any(f" {p} " in w for p in _PITCH):     # a link selling viewers/followers is an ad too
                return "ad"
            return "link"
        # ASCII / Unicode art: drawing characters, or a long line that is mostly symbols.
        if _art_chars(raw) >= 12:
            return "ascii_art"
        dense = raw.replace(" ", "")
        if len(dense) >= 40:
            symbols = sum(1 for ch in dense if not ch.isalnum())
            if symbols / len(dense) > 0.6:
                return "ascii_art"
        return ""


# ---------------------------------------------------------------- banning
# the owner, 2026-12-22 18:03Z / 18:19Z:
#  - Clear spam ads ban at once.
#  - Anything the filter is not sure of (chat art, a bare link): the line is hidden, then a 5 minute
#    timeout with a warning, then 1 hour, then a permanent ban. Strikes are kept across restarts.
#  - Never auto-act on mods, the broadcaster, the bot, admins or anyone on the Top Credits list:
#    their line is hidden and the owner gets an alert to decide.
BAN_REASONS = {"ad"}
LADDER = (300, 3600, None)              # 1st strike 5 min, 2nd 1 hour, 3rd+ permanent (None)
SAME_STRIKE_S = 15.0                    # the same line from both chat feeds is one strike


class AutoModerator:
    """Hides spam lines and times out / bans their senders on Twitch (see the rules above)."""

    def __init__(self, transport=None, admin_ids=(), filt: SpamFilter | None = None, strikes_path: str = ""):
        self.filter = filt or SpamFilter()
        self.transport = transport
        self.protected = {str(x) for x in admin_ids if x}
        helix = getattr(transport, "helix", None)
        if helix is not None:
            self.protected |= {str(helix.s.get("broadcaster_user_id", "")), str(helix.s.get("bot_user_id", ""))}
        self.protected.discard("")
        self.banned: set[str] = set()
        self.recent: deque[dict] = deque(maxlen=50)
        self.ban_failures = 0
        self._tasks: set[asyncio.Task] = set()
        self.on_flag: list = []              # called (login, user_id, reason) once per permanently banned sender
        self.on_action: list = []            # called (login, user_id, reason, text, action) for every action
        self.spared: list = []               # callables user_id -> True to never auto-act (e.g. Top Credits)
        self.say = None                      # callable(text): one short line in chat
        self.strikes_path = strikes_path
        self.strikes: dict[str, list] = {}   # user key -> [count, last_at]
        if strikes_path:
            try:
                import json
                with open(strikes_path, encoding="utf-8") as f:
                    self.strikes = json.load(f)
            except (OSError, ValueError):
                self.strikes = {}

    def _save_strikes(self):
        if not self.strikes_path:
            return
        import json, os
        try:
            tmp = self.strikes_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.strikes, f)
            os.replace(tmp, self.strikes_path)
        except OSError as exc:
            print(f"  [automod] strikes not saved: {exc}", flush=True)

    def _is_spared(self, user_id: str) -> bool:
        for fn in self.spared:
            try:
                if user_id and fn(user_id):
                    return True
            except Exception:
                pass
        return False

    def _tell(self, line, why: str, action: str):
        print(f"  [automod] {action} ({why}): {line.user!a} -> {line.text[:120]!a}", flush=True)  # ascii: cp1252 console
        for fn in self.on_action:
            try:
                fn(line.user, line.user_id, why, line.text[:200], action)
            except Exception as exc:                   # an alert failing must never stop chat
                print(f"  [automod] alert failed for {line.user}: {exc}", flush=True)

    def check(self, line) -> str:
        """'' to let the line through, else the spam reason (the line must be dropped)."""
        if getattr(line, "trusted", False) or (line.user_id and line.user_id in self.protected):
            return ""
        why = self.filter.reason(line.text)
        if not why:
            return ""
        key = line.user_id or line.user.lower()
        if key in self.banned:
            return why
        now = time.time()
        if self._is_spared(line.user_id):              # top credits etc.: hide, and let the owner decide
            last = self.strikes.get("spared:" + key, [0, 0])[1]
            if now - last > SAME_STRIKE_S:
                self.strikes["spared:" + key] = [0, now]
                self._tell(line, why, "flagged, no action (top credits); line hidden, you decide")
            return why
        if why in BAN_REASONS:
            duration = None
        else:
            count, last = self.strikes.get(key, [0, 0])
            if now - last <= SAME_STRIKE_S:            # the other feed's copy of the same line
                return why
            count += 1
            self.strikes[key] = [count, now]
            self._save_strikes()
            duration = LADDER[min(count, len(LADDER)) - 1]
        entry = {"at": now, "user": line.user, "user_id": line.user_id, "reason": why,
                 "text": line.text[:200], "banned": None, "duration": duration}
        self.recent.append(entry)
        if duration is None:
            self.banned.add(key)
            for fn in self.on_flag:
                try:
                    fn(line.user, line.user_id, why)
                except Exception as exc:               # never let this stop chat
                    print(f"  [automod] forfeit failed for {line.user}: {exc}", flush=True)
            self._tell(line, why, "banned")
        else:
            label = "5 minutes" if duration == 300 else "1 hour"
            self._tell(line, why, f"timed out {label}")
            if self.say:
                nxt = "1 hour" if duration == 300 else "a permanent ban"
                try:
                    self.say(f"@{line.user} timed out {label}: please no chat art or links here. Next time it's {nxt}.")
                except Exception:
                    pass
        if line.source == "twitch" and line.user_id:
            self._spawn(self._ban(line.user_id, why, entry, duration))
        return why

    def _spawn(self, coro):
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:                                 # no loop (tests): nothing to post to
            coro.close()
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _ban(self, user_id: str, why: str, entry: dict, duration: int | None = None):
        helix = getattr(self.transport, "helix", None)
        if helix is None:
            return
        if duration:
            reason = (f"Warning: {why.replace('_', ' ')} isn't allowed in this chat. Timed out "
                      f"{'5 minutes' if duration == 300 else '1 hour'}; next time is longer.")
        else:
            reason = f"Auto-ban: {why}"
        ok = await ban_user(helix, user_id, reason, duration)
        entry["banned"] = ok
        if not ok:
            self.ban_failures += 1

    def status(self) -> dict:
        return {"banned": len(self.banned), "ban_failures": self.ban_failures, "recent": list(self.recent)[-10:]}


async def ban_user(helix, user_id: str, reason: str, duration: int | None = None) -> bool:
    """Ban via Helix: permanent, or a timeout of `duration` seconds. True when Twitch accepted it
    (or the user was already banned)."""
    s = helix.s
    data = {"user_id": user_id, "reason": reason[:500]}
    if duration:
        data["duration"] = int(duration)
    try:
        status, data = await helix._call(
            "POST", f"/moderation/bans?broadcaster_id={s['broadcaster_user_id']}&moderator_id={s['bot_user_id']}",
            {"data": data})
    except Exception as e:                                   # network trouble must never stop chat
        print(f"  [automod] ban failed for {user_id}: {e}", flush=True)
        return False
    if status == 200 or (status == 400 and "already banned" in str(data).lower()):
        return True
    print(f"  [automod] ban refused for {user_id} ({status}): {str(data)[:200]}", flush=True)
    return False
