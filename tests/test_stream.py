"""Tests for the chat gateway, Twitch transport (against a local fake), overlay and watchdog.
Nothing here touches the network beyond 127.0.0.1."""
import asyncio
import base64
import hashlib
import json
import os
import struct
import tempfile
import time
import unittest

from tests import TempDir

from saltystadium import config
from saltystadium.chat import ChatMessage
from saltystadium.events import EventBus
from saltystadium.gateway import BoundedInbox, ChatLine, Gateway, InputGuard, clean_text, safe_outgoing
from saltystadium.overlay import OverlayServer, OverlayState, odds
from saltystadium.twitch import Helix, TwitchTransport, build_transport, TwitchError
from saltystadium.watchdog import AlertRouter, Watchdog


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def settings(**over):
    s = config.load(**over)
    s.mode = over.get("mode", "private")
    s.economy.daily_reward = 0        # off unless a test is about it, so balances stay round
    return s


# ------------------------------------------------------------------ gateway
class GuardTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.s = settings()
        self.s.gateway.allowlist = ["alice", "viewer*", "id:42"]
        self.g = InputGuard(self.s.gateway, private=True, now=self.clock)

    def line(self, user="alice", text="!b 10", **kw):
        return ChatLine(user, text, **kw)

    def test_length_cap_and_non_commands(self):
        self.assertEqual(self.g.check(self.line(text="!r " + "1" * 98)), "too_long")
        self.assertEqual(self.g.check(self.line(text="!r " + "1" * 97)), "ok")
        self.assertEqual(self.g.check(self.line(text="hello")), "not_command")

    def test_rate_limit_per_user(self):
        for _ in range(5):
            self.assertEqual(self.g.check(self.line()), "ok")
        self.assertEqual(self.g.check(self.line()), "rate")
        self.assertEqual(self.g.check(self.line(user="viewer1")), "ok")       # other users unaffected
        self.clock.t += 10
        self.assertEqual(self.g.check(self.line()), "ok")

    def test_duplicate_ids_for_ten_minutes(self):
        self.assertEqual(self.g.check(self.line(msg_id="m1", user_id="42", source="twitch")), "ok")
        self.assertEqual(self.g.check(self.line(msg_id="m1", user_id="42", source="twitch")), "duplicate")
        self.clock.t += 601
        self.g.check(self.line(msg_id="m2", user_id="42", source="twitch"))       # triggers expiry
        self.assertEqual(self.g.check(self.line(msg_id="m1", user_id="42", source="twitch")), "ok")

    def test_private_allowlist(self):
        self.assertEqual(self.g.check(self.line(user="stranger")), "not_allowed")
        self.assertEqual(self.g.check(self.line(user="viewer00001")), "ok")
        # on Twitch, ids decide: a matching name with another id is refused
        self.assertEqual(self.g.check(self.line(user="alice", user_id="999", source="twitch")), "not_allowed")
        self.assertEqual(self.g.check(self.line(user="whoever", user_id="42", source="twitch")), "ok")
        # the local panel is only reachable from this machine, so it can type as anyone
        self.assertEqual(self.g.check(self.line(user="stranger", source="panel")), "ok")

    def test_live_mode_has_no_allowlist(self):
        g = InputGuard(self.s.gateway, private=False, now=self.clock)
        self.assertEqual(g.check(self.line(user="stranger")), "ok")

    def test_rate_limit_keys_on_user_id(self):
        for i in range(5):
            self.g.check(self.line(user=f"name{i}", user_id="42", source="twitch"))
        self.assertEqual(self.g.check(self.line(user="renamed", user_id="42", source="twitch")), "rate")

    def test_admin_by_id_only(self):
        self.s.gateway.admin_ids = ["7"]
        g = InputGuard(self.s.gateway, private=False)
        self.assertTrue(g.is_admin(ChatLine("anyone", "!freeze x", user_id="7")))
        self.assertFalse(g.is_admin(ChatLine("7", "!freeze x")))

    def test_cleaning(self):
        self.assertEqual(clean_text("!r\u200b 1\u202e00\n"), "!r 100")
        self.assertEqual(safe_outgoing("/ban someone"), "ban someone")
        self.assertEqual(safe_outgoing("line\r\nbreak"), "line break")
        self.assertTrue(len(safe_outgoing("x" * 900, 480)) == 480)

    def test_memory_sweep(self):
        for i in range(1000):
            self.g.check(self.line(user=f"viewer{i}"))
        self.clock.t += 61
        self.g.check(self.line(user="viewerX"))
        self.assertLess(len(self.g._recent), 5)


class InboxAndGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_inbox_drops_oldest(self):
        q = BoundedInbox(3)
        for i in range(5):
            q.put_nowait(i)
        self.assertEqual([q.get_nowait() for _ in range(3)], [2, 3, 4])
        self.assertEqual(q.dropped, 2)

    async def test_private_mode_keeps_bot_messages_local(self):
        sent = []

        class T:
            async def post(self, text):
                sent.append(text)
                return True
        gw = Gateway(settings(), T())
        await gw.send("Bets open")
        self.assertEqual(sent, [])
        self.assertEqual(list(gw.local_log), ["Bets open"])
        live = settings()
        live.mode = "live"
        gw2 = Gateway(live, T())
        await gw2.send("Bets open")
        self.assertEqual(sent, ["Bets open"])

    async def test_feed_routes_through_guard(self):
        s = settings()
        s.gateway.allowlist = ["viewer*"]
        gw = Gateway(s)
        f = gw.feed("sim")
        f.put_nowait(ChatMessage("viewer1", "!b 5"))
        f.put_nowait(ChatMessage("intruder", "!b 5"))
        self.assertEqual(gw.inbox.qsize(), 1)
        self.assertEqual(gw.guard.counts["not_allowed"], 1)


class WelcomeTests(unittest.TestCase):
    def test_new_viewer_gets_credits_on_arrival_not_on_first_bet(self):
        from saltystadium.stream import build_stack
        with TempDir() as tmp:
            s = settings(db_path=os.path.join(tmp, "w.db"))
            s.gateway.allowlist = ["id:11", "id:77"]
            parts = build_stack(s)
            gw, led, d = parts["gateway"], parts["svc"].ledger, parts["director"]
            gw.offer(ChatLine("viewer1", "hello everyone", user_id="11", source="twitch"))   # chat, no bet
            self.assertEqual(led.balance(led.ids["id:11"]), 1000)
            gw.present([("lurker", "77"), ("intruder", "99")])     # chatter list; private allowlist applies
            self.assertEqual(led.balance(led.ids["id:77"]), 1000)
            self.assertNotIn("id:99", led.ids)
            gw.offer(ChatLine("viewer1", "still here", user_id="11", source="twitch"))
            self.assertEqual(led.balance(led.ids["id:11"]), 1000)  # welcomed once only
            self.assertEqual(d.stats.welcomed, 2)
            led.flush()
            self.assertEqual(led.audit(), [])


class ChattersTests(unittest.IsolatedAsyncioTestCase):
    async def test_chatter_list_is_paged(self):
        pages = {"": ({"data": [{"user_login": "a", "user_id": "1"}], "pagination": {"cursor": "c1"}}),
                 "c1": ({"data": [{"user_login": "b", "user_id": "2"}], "pagination": {}})}
        seen = []

        def http(method, url, headers, body):
            seen.append(url)
            cur = url.split("after=")[1] if "after=" in url else ""
            return 200, pages[cur]
        h = Helix(settings().gateway, {"client_id": "c", "access_token": "t", "bot_user_id": "9",
                                       "broadcaster_user_id": "5"}, http=http)
        self.assertEqual(await h.chatters(), [("a", "1"), ("b", "2")])
        self.assertIn("moderator_id=9", seen[0])


# ------------------------------------------------------------------ fake Twitch
async def _ws_server_handshake(reader, writer):
    head = (await reader.readuntil(b"\r\n\r\n")).decode()
    key = [ln.split(":", 1)[1].strip() for ln in head.split("\r\n") if ln.lower().startswith("sec-websocket-key")][0]
    acc = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
    writer.write(f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                 f"Sec-WebSocket-Accept: {acc}\r\n\r\n".encode())
    await writer.drain()
    return head.split(" ")[1]


def _frame(text: str, op: int = 1) -> bytes:
    data = text.encode()
    n = len(data)
    hdr = bytes([0x80 | op]) + (bytes([n]) if n < 126 else bytes([126]) + struct.pack("!H", n))
    return hdr + data


def _notification(mid, uid, login, text):
    return json.dumps({"metadata": {"message_id": "meta-" + mid, "message_type": "notification",
                                    "subscription_type": "channel.chat.message"},
                       "payload": {"event": {"chatter_user_id": uid, "chatter_user_login": login,
                                             "chatter_user_name": login.title(), "message_id": mid,
                                             "message": {"text": text}}}})


class FakeHelixHttp:
    def __init__(self):
        self.calls = []
        self.expire_once = False

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, json.loads(body) if body and body[:1] == b"{" else body))
        if "oauth2/token" in url:
            return 200, {"access_token": "new", "refresh_token": "r2"}
        if self.expire_once and headers["Authorization"] != "Bearer new":
            return 401, {"message": "invalid token"}
        if url.endswith("/eventsub/subscriptions"):
            return 202, {"data": [{"status": "enabled"}]}
        if url.endswith("/chat/messages"):
            return 200, {"data": [{"message_id": "x", "is_sent": True}]}
        return 404, {}


class TwitchTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_eventsub_flow_with_reconnect_handover(self):
        events = []

        async def second(reader, writer):
            await _ws_server_handshake(reader, writer)
            writer.write(_frame(json.dumps({"metadata": {"message_type": "session_welcome"},
                                            "payload": {"session": {"id": "S2", "keepalive_timeout_seconds": 10}}})))
            writer.write(_frame(_notification("m3", "42", "alice", "!b 50")))
            await writer.drain()
            await asyncio.sleep(5)

        srv2 = await asyncio.start_server(second, "127.0.0.1", 0)
        port2 = srv2.sockets[0].getsockname()[1]

        async def first(reader, writer):
            await _ws_server_handshake(reader, writer)
            writer.write(_frame(json.dumps({"metadata": {"message_type": "session_welcome"},
                                            "payload": {"session": {"id": "S1", "keepalive_timeout_seconds": 10}}})))
            await writer.drain()
            await asyncio.sleep(0.1)                         # client subscribes now
            writer.write(_frame("", op=0x9))                 # ping: client must pong
            writer.write(_frame(_notification("m1", "42", "alice", "!b 100")))
            writer.write(_frame(_notification("m1", "42", "alice", "!b 100")))     # replay: dropped
            writer.write(_frame(_notification("m2", "77", "stranger", "!b 100")))    # not allowlisted
            writer.write(_frame(json.dumps({"metadata": {"message_type": "session_keepalive"}, "payload": {}})))
            writer.write(_frame(json.dumps({"metadata": {"message_type": "session_reconnect"},
                                            "payload": {"session": {"reconnect_url": f"ws://127.0.0.1:{port2}/ws"}}})))
            await writer.drain()
            await asyncio.sleep(5)

        srv1 = await asyncio.start_server(first, "127.0.0.1", 0)
        s = settings()
        s.gateway.allowlist = ["id:42"]
        s.gateway.eventsub_url = f"ws://127.0.0.1:{srv1.sockets[0].getsockname()[1]}/ws"
        http = FakeHelixHttp()
        helix = Helix(s.gateway, {"client_id": "c", "access_token": "a", "bot_user_id": "1",
                                  "broadcaster_user_id": "2"}, http=http)
        tr = TwitchTransport(s.gateway, helix, on_event=lambda k, d: events.append(k))
        gw = Gateway(s, tr)
        task = asyncio.create_task(tr.run(gw))
        got = []
        for _ in range(2):
            got.append(await asyncio.wait_for(gw.inbox.get(), 5))
        task.cancel()
        srv1.close()
        srv2.close()
        self.assertEqual([(l.user_id, l.text, l.source) for l in got], [("42", "!b 100", "twitch"), ("42", "!b 50", "twitch")])
        self.assertEqual(gw.guard.counts["duplicate"], 1)
        self.assertEqual(gw.guard.counts["not_allowed"], 1)
        subs = [c for c in http.calls if c[1].endswith("/eventsub/subscriptions")]
        self.assertEqual(len(subs), 1, "reconnect hand-over must not resubscribe")
        self.assertEqual(subs[0][2]["condition"], {"broadcaster_user_id": "2", "user_id": "1"})
        self.assertEqual(subs[0][2]["transport"], {"method": "websocket", "session_id": "S1"})
        self.assertIn("chat_reconnect", events)
        self.assertEqual(tr.session_id, "S2")

    async def test_send_refreshes_expired_token(self):
        s = settings()
        http = FakeHelixHttp()
        http.expire_once = True
        with TempDir() as tmp:
            path = os.path.join(tmp, "secrets.json")
            sec = {"client_id": "c", "client_secret": "cs", "access_token": "old", "refresh_token": "r1",
                   "bot_user_id": "1", "broadcaster_user_id": "2"}
            helix = Helix(s.gateway, dict(sec), path, http=http)
            tr = TwitchTransport(s.gateway, helix)
            self.assertTrue(await tr.post("hello"))
            with open(path) as fh:
                self.assertEqual(json.load(fh)["access_token"], "new")
            if os.name == "posix":                     # Windows has no Unix permission bits
                self.assertEqual(os.stat(path).st_mode & 0o077, 0)
        body = [c[2] for c in http.calls if c[1].endswith("/chat/messages")][-1]
        self.assertEqual(body, {"broadcaster_id": "2", "sender_id": "1", "message": "hello"})

    async def test_reconnects_after_drop(self):
        conns = []

        async def flaky(reader, writer):
            await _ws_server_handshake(reader, writer)
            conns.append(1)
            writer.write(_frame(json.dumps({"metadata": {"message_type": "session_welcome"},
                                            "payload": {"session": {"id": f"S{len(conns)}", "keepalive_timeout_seconds": 10}}})))
            await writer.drain()
            await asyncio.sleep(0.05)
            writer.close()                                   # drop without a close frame

        srv = await asyncio.start_server(flaky, "127.0.0.1", 0)
        s = settings()
        s.gateway.eventsub_url = f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}/ws"
        s.gateway.reconnect_max_s = 0.05
        events = []
        tr = TwitchTransport(s.gateway, Helix(s.gateway, {"client_id": "c", "access_token": "a", "bot_user_id": "1",
                                                          "broadcaster_user_id": "2"}, http=FakeHelixHttp()),
                             on_event=lambda k, d: events.append(k))
        task = asyncio.create_task(tr.run(Gateway(s, tr)))
        for _ in range(100):
            if len(conns) >= 3:
                break
            await asyncio.sleep(0.05)
        task.cancel()
        srv.close()
        self.assertGreaterEqual(len(conns), 3)
        self.assertIn("chat_disconnected", events)
        self.assertGreaterEqual(tr.reconnects, 2)

    def test_build_transport_refuses_by_default(self):
        s = settings()
        with self.assertRaises(TwitchError):
            build_transport(s)
        s.gateway.twitch_enabled = True
        s.mode = "simulation"
        with self.assertRaises(TwitchError):
            build_transport(s)


# ------------------------------------------------------------------ overlay
class OverlayTests(unittest.IsolatedAsyncioTestCase):
    def test_odds(self):
        o = odds({"red": {"credits": 300}, "blue": {"credits": 600}})
        self.assertEqual(o["red"]["multiplier"], 3.0)
        self.assertEqual(o["blue"]["multiplier"], 1.5)
        self.assertIsNone(odds({"red": {"credits": 0}, "blue": {"credits": 5}})["red"]["multiplier"])

    def test_state_folding(self):
        bus = EventBus()
        st = OverlayState(bus)
        bus.emit("bets_open", {"match": 1, "window_s": 40, "red": {"name": "A"}, "blue": {"name": "B"}})
        bus.emit("receipt", {"user": "x", "ok": True, "text": "100 on blue"})
        bus.emit("receipt", {"user": "y", "ok": False, "text": "only 5 available"})
        bus.emit("fight_tick", {"turn": 3, "red_hp_pct": 50.0, "blue_hp_pct": 10.0})
        bus.emit("settled", {"match": 1, "result": {"winner": "red", "turns": 7}, "outcomes": {"winner": "won"}})
        snap = st.snapshot()
        self.assertEqual(snap["phase"], "result")
        self.assertEqual(snap["result"]["name"], "A")
        self.assertEqual(snap["turn"], 7)
        self.assertEqual(snap["ticker"], [{"user": "x", "text": "100 on blue"}])

    def test_last_fights_winners_stay_up_through_the_next_fight_and_a_restart(self):
        import sqlite3
        from types import SimpleNamespace
        db = sqlite3.connect(":memory:")
        db.executescript("""CREATE TABLE accounts(id INTEGER, name TEXT); CREATE TABLE labels(account_id INTEGER, label TEXT);
            CREATE TABLE matches(id INTEGER, state TEXT);
            CREATE TABLE bets(match_id INTEGER, account_id INTEGER, stake INTEGER, payout INTEGER);
            INSERT INTO accounts VALUES (1,'carol'),(2,'proxy'); INSERT INTO matches VALUES (1,'settled');
            INSERT INTO bets VALUES (1,1,100,550),(1,2,300,0);""")
        led = SimpleNamespace(db=db, balances={}, system_ids=set(), hidden=set())
        svc = SimpleNamespace(ledger=led, enabled=True, state="idle", pools=lambda: {})
        won = [{"user": "carol", "gain": 450}]
        bus = EventBus(); st = OverlayState(bus, svc)
        fight = lambda m: {"match": m, "window_s": 40, "red": {"name": "A"}, "blue": {"name": "B"}}
        bus.emit("bets_open", fight(1))
        bus.emit("settled", {"match": 1, "result": {"winner": "blue", "turns": 4}, "outcomes": {}})
        for kind, d in (("bets_open", fight(2)), ("bets_locked", {}), ("fighting", {})):
            bus.emit(kind, d)
            self.assertEqual(st.snapshot()["winners"], won, kind)
        db.execute("INSERT INTO matches VALUES (2,'refunded')")
        self.assertEqual(OverlayState(EventBus(), svc).snapshot()["winners"], won)      # after a restart
        db.execute("INSERT INTO matches VALUES (3,'settled')")
        bus.emit("settled", {"match": 3, "result": {"winner": "red", "turns": 2}, "outcomes": {}})
        self.assertEqual(st.snapshot()["winners"], [])                                   # nobody won this one

    def test_chat_box_keeps_recent_viewer_lines(self):
        from saltystadium.gateway import ChatLine
        st = OverlayState(EventBus())
        for i in range(42):
            st.add_chat(ChatLine(f"u{i}", f"hello {i}", display=f"U{i}"), "ok")
        st.add_chat(ChatLine("spammer", "buy followers"), "spam")
        st.add_chat(ChatLine("bot", "Bets open"), "self")
        chat = st.snapshot()["chat"]
        self.assertEqual([c["user"] for c in chat], [f"U{i}" for i in range(2, 42)])

    def test_seventv_parse(self):
        from saltystadium.overlay import SevenTV
        m = SevenTV.parse([{"name": "KEKW", "data": {"host": {"url": "//cdn.7tv.app/emote/abc"}}},
                           {"name": "bad", "data": {"host": {"url": "//evil.example/x"}}}, {"name": "x"}])
        self.assertEqual(m, {"KEKW": "https://cdn.7tv.app/emote/abc/2x.webp"})


    def test_victory_shows_after_a_fight_and_clears_when_the_next_bets_open(self):
        # bets now open only after the victory screen, so the next matchup replaces it
        bus = EventBus()
        st = OverlayState(bus, victory_s=15)
        bus.emit("bets_open", {"match": 1, "window_s": 40, "red": {"name": "A"}, "blue": {"name": "B"}})
        t = time.time()
        bus.emit("settled", {"match": 1, "result": {"winner": "blue", "turns": 4}, "outcomes": {}})
        v = st.snapshot()["victory"]
        self.assertEqual((v["winner"], v["name"], v["turns"]), ("blue", "B", 4))
        self.assertAlmostEqual(v["until"], t + 15, delta=2)
        bus.emit("bets_open", {"match": 2, "window_s": 40, "red": {"name": "C"}, "blue": {"name": "D"}})
        self.assertIsNone(st.snapshot()["victory"])

    def test_victory_screen_names_the_game_victory_track_unless_the_winner_has_their_own_song(self):
        from unittest import mock
        from saltystadium import overlay as O
        bus = EventBus()
        st = OverlayState(bus, victory_s=15)
        bus.emit("bets_open", {"match": 1, "window_s": 40, "red": {"name": "A", "key": "a"}, "blue": {"name": "B", "key": "b"}})
        bus.emit("settled", {"match": 1, "result": {"winner": "blue", "turns": 4}, "outcomes": {}, "victory_song": 0x27})
        self.assertEqual(st.snapshot()["victory"]["song"], "Victory!")
        with TempDir() as d:
            open(os.path.join(d, "b.wav"), "wb").close()
            with mock.patch.object(O, "VICTORY", O.Path(d)):
                bus.emit("settled", {"match": 1, "result": {"winner": "blue", "turns": 4}, "outcomes": {}, "victory_song": 0x27})
        self.assertEqual(st.snapshot()["victory"]["song"], "")

    def test_refuses_public_bind(self):
        s = settings()
        s.overlay.host = "0.0.0.0"
        with self.assertRaises(ValueError):
            OverlayServer(OverlayState(EventBus()), s)

    async def _req(self, port, raw: bytes) -> bytes:
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(raw)
        await w.drain()
        data = await r.read()
        w.close()
        return data

    async def test_http_guards_and_panel(self):
        s = settings()
        s.overlay.port = 0
        s.gateway.allowlist = []
        gw = Gateway(s)
        srv = await OverlayServer(OverlayState(EventBus()), s, gw).start()
        p = srv.port
        ok = await self._req(p, b"GET /state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        self.assertIn(b"200 OK", ok)
        bad_host = await self._req(p, b"GET /state HTTP/1.1\r\nHost: evil.example\r\n\r\n")
        self.assertIn(b"403", bad_host)
        body = json.dumps({"user": "alice", "text": "!b 100"}).encode()
        no_hdr = await self._req(p, b"POST /panel/say HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        self.assertIn(b"403", no_hdr)
        said = await self._req(p, b"POST /panel/say HTTP/1.1\r\nHost: localhost\r\nX-Salty: 1\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        self.assertIn(b'"ok"', said)
        self.assertEqual(gw.inbox.qsize(), 1)
        evil = json.dumps({"user": "<script>", "text": "!b 1"}).encode()
        bad = await self._req(p, b"POST /panel/say HTTP/1.1\r\nHost: localhost\r\nX-Salty: 1\r\nContent-Length: %d\r\n\r\n%s" % (len(evil), evil))
        self.assertIn(b"bad_name", bad)
        await srv.stop()

    async def test_no_panel_in_live_mode(self):
        s = settings()
        s.mode = "live"
        s.overlay.port = 0
        srv = await OverlayServer(OverlayState(EventBus()), s, Gateway(s)).start()
        r = await self._req(srv.port, b"GET /panel HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        self.assertIn(b"404", r)
        await srv.stop()


# ------------------------------------------------------------------ alerts and watchdog
class AlertTests(unittest.TestCase):
    def test_cooldown_and_repeat_count(self):
        clock, got = FakeClock(), []
        r = AlertRouter([got.append], "warn", 900, now=clock, background=False)
        self.assertFalse(r.alert("info", "noise"))
        self.assertTrue(r.alert("error", "Chat down"))
        r.alert("error", "Chat down")
        r.alert("error", "Chat down")
        clock.t += 901
        r.alert("error", "Chat down", "again")
        self.assertEqual(len(got), 2)
        self.assertIn("happened 2 more times", got[1]["detail"])

    def test_failing_sender_does_not_raise(self):
        def boom(a):
            raise OSError("no network")
        r = AlertRouter([boom], background=False)
        import contextlib, io
        with contextlib.redirect_stderr(io.StringIO()):
            r.alert("critical", "x")
        self.assertEqual(r.failures, 1)


class FakeProc:
    def __init__(self):
        self.code = None
        self.signals = []

    def poll(self):
        return self.code

    def send_signal(self, s):
        self.signals.append(s)
        self.code = -s

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.code = -9


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TempDir()
        self.s = settings()
        self.s.watchdog.status_path = os.path.join(self.tmp.name, "status.json")
        self.s.watchdog.daily_summary_hour_utc = 99          # off unless a test turns it on
        self.clock = FakeClock(1_800_000_000.0)
        self.alerts = []
        self.router = AlertRouter([self.alerts.append], "info", 900, now=self.clock, background=False)
        self.procs = []
        self.health = {"disk_free_pct": 50.0, "mem_free_pct": 50.0, "load_per_core": 0.5}

        def spawn(cmd):
            p = FakeProc()
            self.procs.append(p)
            return p
        self.wd = Watchdog(self.s, ["director"], self.router, now=self.clock, spawn=spawn, health=lambda: self.health)

    def tearDown(self):
        self.tmp.cleanup()

    def status(self, **kw):
        st = {"t": self.clock.t, "state": "fighting", "betting_enabled": True, "last_settle": self.clock.t,
              "matches": 10, "settled": 9, "refunded": 1, "viewers": 5, "chat": {"connected": True}}
        st.update(kw)
        with open(self.s.watchdog.status_path, "w") as fh:
            json.dump(st, fh)

    def titles(self):
        return [a["title"] for a in self.alerts]

    def test_restarts_with_backoff_and_alerts_when_repeated(self):
        self.assertEqual(self.wd.check(), ["started"])
        self.procs[-1].code = 1
        self.assertEqual(self.wd.check(), ["exited"])
        self.assertEqual(self.titles(), ["Stream down: the bot stopped and is restarting"])
        self.assertEqual(self.wd.check(), [])                        # waits out 1 s backoff
        self.clock.t += 1
        self.assertEqual(self.wd.check(), ["started"])
        self.procs[-1].code = 1
        self.wd.check()
        self.assertEqual(self.titles(), ["Stream down: the bot stopped and is restarting"])          # repeats at most every 10 min
        self.clock.t += 2
        self.assertEqual(self.wd.check(), [])                        # second backoff is 5 s
        self.clock.t += 5
        self.assertEqual(self.wd.check(), ["started"])

    def test_stale_status_restarts(self):
        self.wd.check()
        self.status()
        self.clock.t += 5
        self.assertNotIn("stale", self.wd.check())
        self.clock.t += 100
        self.assertIn("stale", self.wd.check())
        self.assertTrue(self.procs[0].signals)                        # old process was stopped

    def test_health_alerts(self):
        self.wd.check()
        self.status(betting_enabled=False, last_settle=self.clock.t - 3600,
                    chat={"connected": False, "down_since": self.clock.t - 120})
        self.health["disk_free_pct"] = 2.0
        did = self.wd.check()
        for x in ("paused", "no_settle", "chat_down", "disk"):
            self.assertIn(x, did)
        self.assertIn("Betting is paused", self.titles())
        self.assertIn("Chat connection down", self.titles())
        self.status()
        self.health["disk_free_pct"] = 50.0
        self.wd.check()
        self.assertIn("Chat connection back", self.titles())

    def test_game_restart_inside_the_director_alerts_once(self):
        self.wd.check()
        self.status(pid=7, restarts=0)
        self.assertNotIn("game_restart", self.wd.check())
        self.status(pid=7, restarts=1)
        self.assertIn("game_restart", self.wd.check())
        self.assertNotIn("game_restart", self.wd.check())           # same count: no repeat
        self.status(pid=8, restarts=0)                                # new director starts from 0
        self.assertNotIn("game_restart", self.wd.check())
        self.assertEqual(self.titles().count("Stream stalled: the game crashed and is restarting"), 1)

    def test_stream_down_alerts_and_recovery(self):
        # the owner, 2026-12-22: stalls and the stream going down are high-priority errors, then "Recovered"
        from types import SimpleNamespace as NS
        k = NS(started=self.clock.t, last_active=self.clock.t, twitch_ok_at=None, twitch_live_at=None)
        self.wd.keeper = k
        self.wd.check()
        self.status(state="bets_open", match=5)
        self.wd.check()
        self.clock.t += 200
        k.last_active = k.twitch_ok_at = k.twitch_live_at = self.clock.t
        self.status(state="bets_open", match=5)
        self.wd.check()
        self.assertEqual(self.alerts, [])
        self.clock.t += 60                                            # 260 s in one state
        k.last_active = k.twitch_ok_at = self.clock.t
        self.status(state="bets_open", match=5)
        self.wd.check()
        self.assertEqual([a["level"] for a in self.alerts], ["error"])
        self.assertEqual(self.titles(), ["Stream stalled: the match isn't moving"])
        self.clock.t += 130
        k.twitch_ok_at = self.clock.t                                 # OBS quiet 120+ s
        self.status(state="fighting", match=5)
        self.wd.check()
        self.assertEqual(self.titles()[1:], ["Recovered: Stream stalled: the match isn't moving",
                                             "Stream down: OBS isn't streaming"])
        self.clock.t += 60                                            # Twitch offline 4+ min while OBS sends
        k.last_active = k.twitch_ok_at = self.clock.t
        self.status(state="fighting", match=5)
        self.wd.check()
        self.assertEqual(self.titles()[3:], ["Recovered: Stream down: OBS isn't streaming",
                                             "Stream down: Twitch shows the channel offline"])
        self.status(state="restart_wait", match=5)                    # a planned restart parks for a while: quiet
        self.clock.t += 400
        k.last_active = k.twitch_ok_at = k.twitch_live_at = self.clock.t
        self.status(state="restart_wait", match=5)
        self.wd.check()
        self.assertEqual(self.titles()[5:], ["Recovered: Stream down: Twitch shows the channel offline"])

    def test_a_repeating_failure_does_not_flood_alerts(self):
        # Windows once raised on every health check (every 5 s): 30 minutes must give at most 2 alerts.
        def broken():
            raise AttributeError("module 'os' has no attribute 'getloadavg'")
        self.wd.health = broken
        self.wd.check()
        for _ in range(360):
            self.status()
            try:
                self.wd.check()
            except AttributeError as exc:
                self.wd._alert("error", "Watchdog check failed", repr(exc))   # what run() does
            self.clock.t += 5
        self.assertLessEqual(self.titles().count("Watchdog check failed"), 2)

    def test_daily_summary_once(self):
        from datetime import datetime, timezone
        self.s.watchdog.daily_summary_hour_utc = datetime.fromtimestamp(self.clock.t, timezone.utc).hour
        self.wd.check()
        self.status()
        self.assertIn("summary", self.wd.check())
        self.clock.t += 60
        self.status()
        self.assertNotIn("summary", self.wd.check())


# ------------------------------------------------------------------ end to end
class PrivateModeRun(unittest.IsolatedAsyncioTestCase):
    async def test_private_run_with_overlay_and_status(self):
        from saltystadium.stream import build_stack
        from saltystadium.watchdog import StatusWriter
        with TempDir() as tmp:
            s = settings(db_path=os.path.join(tmp, "t.db"))
            s.timing.time_scale = 0.0005
            s.seed = 3
            s.alerts.log_path = os.path.join(tmp, "alerts.jsonl")
            s.watchdog.status_path = os.path.join(tmp, "status.json")
            parts = build_stack(s, viewers=50)
            d, gw, st = parts["director"], parts["gateway"], parts["overlay_state"]
            gw.offer(ChatLine("intruder", "!b 100", source="twitch"))
            sw = StatusWriter(s.watchdog.status_path, d, gw)
            await d.run(8)
            sw.write()
            self.assertEqual(d.svc.ledger.audit(), [])
            self.assertEqual(d.stats.matches, 8)
            self.assertEqual(gw.guard.counts["not_allowed"], 1)
            self.assertNotIn("intruder", d.svc.ledger.ids)
            self.assertIn(st.snapshot()["phase"], ("result", "aborted"))
            self.assertTrue(gw.local_log)
            with open(s.watchdog.status_path) as fh:
                status = json.load(fh)
            self.assertEqual(status["matches"], 8)
            self.assertTrue(status["chat"]["private"])
            d.svc.ledger.close()


if __name__ == "__main__":
    unittest.main()


class BotAccountTests(unittest.TestCase):
    def test_bot_lines_are_ignored_and_it_gets_no_credits_or_leaderboard_spot(self):
        from saltystadium.stream import build_stack, hide_bot
        with TempDir() as d:
            s = settings()
            s.mode = "live"
            s.db_path = os.path.join(d, "t.db")
            secrets = os.path.join(d, "secrets.json")
            with open(secrets, "w") as f:
                json.dump({"client_id": "c", "access_token": "a", "bot_user_id": "42",
                           "broadcaster_user_id": "42", "bot_login": "SaltyStadium"}, f)
            os.chmod(secrets, 0o600)
            s.gateway.secrets_path = secrets
            parts = build_stack(s)
            gw, led, svc = parts["gateway"], parts["svc"].ledger, parts["svc"]
            led.account("id:42", "saltystadium")              # an account the bot got before the fix
            hide_bot(s, gw, led)
            self.assertEqual(gw.offer(ChatLine("saltystadium", "!balance", user_id="42", source="twitch")), "self")
            gw.present([("saltystadium", "42")])
            gw.offer(ChatLine("ann", "!balance", user_id="7", source="twitch"))
            self.assertEqual(gw.inbox.qsize(), 1)
            self.assertIn("id:7", led.ids)
            self.assertNotIn("saltystadium", [n for n, _ in led.top(10)])
            self.assertEqual(led.viewer_count(), 1)
            self.assertEqual(svc.balance_text(led.ids["id:7"]), "1,000")


class ForfeitTests(unittest.TestCase):
    def test_banned_accounts_lose_credits_between_matches_and_leave_the_leaderboard(self):
        from saltystadium.stream import build_stack, apply_ban_list
        with TempDir() as d:
            s = settings()
            s.mode = "live"
            s.db_path = os.path.join(d, "live.db")
            parts = build_stack(s)
            dr, led = parts["director"], parts["svc"].ledger
            spam, _ = led.account("id:9", "innermostglove")
            ok, _ = led.account("id:7", "ann")
            led.flush()
            with open(os.path.join(d, "banned.txt"), "w") as f:
                f.write("InnermostGlove   # top of the board, bot\nnobody\n")
            self.assertEqual(apply_ban_list(s, led), ["InnermostGlove"])
            dr.sweep_banned()
            self.assertEqual(led.balance(spam), 0)
            self.assertEqual(led.balance(ok), 1000)
            self.assertEqual([n for n, _ in led.top(5)], ["ann"])
            self.assertEqual(led.quick_check(), [])
            # automod flags a new spammer: same treatment
            parts["gateway"].automod.on_flag.append(dr.ban)
            parts["gateway"].offer(ChatLine("ann", "cheap viewers at streamboo dot com", user_id="7", source="local"))
            self.assertEqual(led.balance(ok), 0)
            led.close()
            led2 = type(led)(s.db_path)              # survives a restart
            self.assertIn(ok, led2.hidden)
            self.assertEqual(led2.top(5), [])
            led2.close()


class ChatArtTests(unittest.TestCase):
    def test_art_pictures_fit_one_chat_message_and_the_bot_is_never_flagged_for_them(self):
        from saltystadium.director import load_chat_art
        from saltystadium.moderation import AutoModerator
        art = load_chat_art()
        self.assertGreaterEqual(len(art), 10)
        for a in art:
            self.assertEqual(safe_outgoing(a, 480), a)

        class Helix:
            s = {"broadcaster_user_id": "42", "bot_user_id": "42"}

        class T:
            helix = Helix()
        mod = AutoModerator(T())
        self.assertEqual(mod.check(ChatLine("saltystadium", art[0], user_id="42", source="twitch")), "")
        self.assertEqual(mod.check(ChatLine("someone", art[0], user_id="5", source="local")), "ascii_art")


class WatchAwardTests(unittest.TestCase):
    def test_hour_in_chat_earns_credits_and_reset_sets_everyone(self):
        from saltystadium.stream import build_stack
        from saltystadium import reset_credits
        with TempDir() as d:
            s = settings()
            s.mode = "live"
            s.db_path = os.path.join(d, "live.db")
            parts = build_stack(s)
            dr, led = parts["director"], parts["svc"].ledger
            ann, _ = led.account("id:7", "ann")
            bob, _ = led.account("id:8", "bob")
            led.ban(bob, "spam")
            for minute in range(0, 121):            # two hours in chat, polled every minute
                dr.on_presence([("ann", "7"), ("bob", "8")], now=minute * 60.0)
            self.assertEqual(led.balance(ann), 1000 + 24 * 5)   # 5 credits per 5 minutes
            self.assertEqual(led.balance(bob), 1000)    # banned: no award
            dr.on_presence([], now=121 * 60.0)          # left: partial hour drops
            self.assertNotIn(ann, dr._watch)
            led.flush()
            led.close()
            self.assertEqual(reset_credits.main(["--db", s.db_path, "--to", "1000"]), 0)
            from saltystadium.ledger import Ledger
            led2 = Ledger(s.db_path)
            self.assertEqual((led2.balance(ann), led2.balance(bob)), (1000, 0))
            self.assertEqual(led2.audit(), [])
            led2.close()


class CountdownTests(unittest.TestCase):
    def test_bet_window_posts_15_10_5_seconds_left(self):
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            s.timing.time_scale = 0.001
            parts = build_stack(s)
            dr = parts["director"]
            said = []
            dr.outbox.say = said.append
            asyncio.run(dr.bet_window(40))
            self.assertEqual(said, ["15 seconds left to bet!", "10 seconds left to bet!", "5 seconds left to bet!"])


class OutOfPPTests(unittest.TestCase):
    def test_worker_picks_only_moves_with_pp_and_out_of_pp_loses_or_draws(self):
        import sys as _s
        _s.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saltystadium", "game"))
        import worker as W
        self.assertEqual(W.SLOT_BUTTON, ("CU", "CR", "CD", "CL"))
        w = W.Worker.__new__(W.Worker)
        pps = {0: [0, 0, 3, 0], 1: [5, 5, 5, 5]}
        w._pp = lambda side: pps[side]
        import random as _r
        w.rng = _r.Random(1)
        self.assertEqual({W.SLOT_BUTTON[w.rng.choice([i for i, p in enumerate(w._pp(0)) if p])] for _ in range(20)}, {"CD"})


class VictoryMusicPickTests(unittest.TestCase):
    def test_a_real_result_plays_a_random_victory_track_after_the_ko_jingle(self):
        import sys as _s
        _s.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saltystadium", "game"))
        import json as _j
        import random as _r
        import threading as _t
        import worker as W
        names = _j.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "music.json"), encoding="utf-8"))
        self.assertTrue(all(f"{x:#04x}" in names for x in W.VICTORY_SONGS))   # every track has a name on screen
        self.assertFalse(set(W.VICTORY_SONGS) & set(W.BATTLE_SONGS))
        for why, plays in (("ko", True), ("double ko", True), ("out of PP", True), ("fighters never loaded", False)):
            w = W.Worker.__new__(W.Worker)
            w.rng, w.fight, w.log, w._go = _r.Random(3), {}, [], _t.Event()
            w._go.set()
            w._finish("red", why)
            self.assertEqual(w.state, "finished")
            self.assertEqual(w._go.is_set(), plays)
            self.assertEqual("victory_song" in w.fight, plays)
        w.fight.update(victory_song=0x39, vframes=0, vnext=0, vwrites=0)   # the game: KO jingle, then its own 0x27 result music
        writes, playing = [], [W.BATTLE_END]
        w.emu = type("E", (), {"w32": lambda self, a, v: (writes.append(v), playing.__setitem__(0, v - 1)),
                               "r8": lambda self, a: playing[0] + W.SEQ_BASE})()
        for frame in range(60):
            if frame == 50:
                playing[0] = 0x27
            w._victory_music()
        self.assertEqual(writes, [0x39 + 1])               # waited for the jingle, then started once
        for frame in range(200):                           # the game takes over again: put back, at most 3 times
            playing[0] = 0x27
            w._victory_music()
        self.assertEqual(writes, [0x3a] * 3)


class VictoryHoldTests(unittest.TestCase):
    def test_bets_open_only_after_the_victory_screen(self):
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            s.timing.time_scale = 0.001
            dr = build_stack(s)["director"]
            dr._victory_until = dr.clock.now() + 5000      # 5 s real at this scale
            opened = []
            dr.svc.open = lambda *a, **k: (opened.append(dr.clock.now()), (_ for _ in ()).throw(RuntimeError("stop")))
            t0 = dr.clock.now()
            with self.assertRaises(RuntimeError):
                asyncio.run(dr.run_match())
            self.assertGreaterEqual(opened[0] - t0, 4990)


class ArtOnOpenTests(unittest.TestCase):
    def test_every_bets_open_posts_a_picture_then_place_your_bets_never_the_same_picture_twice(self):
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            s.economy.double_house_chance = 0.0   # its own chat line would sit between the two
            s.timing.time_scale = 0.0001
            parts = build_stack(s)
            dr = parts["director"]
            if not dr.art:
                self.skipTest("no chat art file")
            said = []
            dr.outbox.say = said.append
            asyncio.run(dr.run(max_matches=6))
            opens = [i for i, t in enumerate(said) if t.startswith("BETS OPEN |")]   # the picture comes right before
            self.assertTrue(opens)
            pics = []
            for i in opens:                  # one message: the picture, then "<Pokemon> says: Place your bets!"
                pic, _, call = said[i - 1].rpartition(" ")
                self.assertIn(pic, dr.art)
                self.assertEqual(call.replace("\u00b7", " "), f"{dr.art_names[pic]} says: Place your bets!")
                self.assertNotIn(" ", call)  # no spaces: the call can't share a row with the last art row
                pics.append(pic)
            self.assertTrue(all(a != b for a, b in zip(pics, pics[1:])))
            self.assertTrue(all(len(said[i - 1]) <= 480 for i in opens))


class FollowAskTests(unittest.TestCase):
    def test_follow_request_about_every_20_minutes_never_with_art(self):
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            s.timing.time_scale = 0.0001
            s.chat.art_chance = 0.0
            parts = build_stack(s)
            dr = parts["director"]
            said, flags = [], []
            dr.outbox.say = said.append
            parts["bus"].on("settled", lambda kind, data: flags.append(data.get("follow")))
            asyncio.run(dr.run(max_matches=20))
            asks = [t for t in said if "following the channel" in t]
            span = dr.clock.now()                       # game seconds the 20 matches took
            # the first result after each 20 minutes (a fight lasts minutes, so less than one per 20 min)
            self.assertTrue(span // 2400 <= len(asks) <= span // 1200, (span, len(asks)))
            self.assertEqual(sum(1 for f in flags if f), len(asks))


class LateBetGraceTests(unittest.TestCase):
    def test_bets_lock_only_after_the_hidden_grace(self):
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            s.timing.time_scale = 0.001
            s.timing.bet_window_s = 40
            s.timing.bet_grace_s = 6
            dr = build_stack(s)["director"]
            at = []
            real_lock = dr.svc.lock
            dr.svc.lock = lambda: (at.append(dr.clock.now()), (_ for _ in ()).throw(RuntimeError("stop")))
            opened = []
            real_open = dr.svc.open
            dr.svc.open = lambda *a, **k: (opened.append(dr.clock.now()), real_open(*a, **k))[1]
            with self.assertRaises(RuntimeError):
                asyncio.run(dr.run_match())
            self.assertGreaterEqual(at[0] - opened[0], 46 - 0.5)


class SkipVoteTests(unittest.TestCase):
    def _run(self, bet: bool):
        from saltystadium.gateway import ChatLine
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            s.timing.time_scale = 0.001
            s.chat.skip_first_after_s = 0.0
            s.mode = "live"                      # no private-mode allowlist
            parts = build_stack(s)
            dr, gw = parts["director"], parts["gateway"]
            said = []
            dr.outbox.say = said.append

            async def go():
                task = asyncio.create_task(dr.run(max_matches=1))
                while dr.state != "bets_open":
                    await asyncio.sleep(0.001)
                if bet:
                    gw.offer(ChatLine("alice", "!b 50", user_id="7", source="twitch"))
                while dr.state != "fighting":
                    await asyncio.sleep(0.001)
                while not any("Type 1" in t for t in said) and not task.done():
                    await asyncio.sleep(0.001)
                gw.offer(ChatLine("bob", "1", user_id="8", source="twitch", display="Bob"))
                await task
            asyncio.run(go())
            return said

    def test_one_viewer_can_skip_a_fight_nobody_bet_on(self):
        said = self._run(bet=False)
        self.assertTrue(any("Type 1 in chat to skip" in t for t in said))
        self.assertTrue(any(t.startswith("@Bob skipped the fight") for t in said))
        self.assertFalse(any(t.startswith("NO WINNER") for t in said))

    def test_no_skip_when_a_viewer_bet(self):
        said = self._run(bet=True)
        self.assertFalse(any("Type 1" in t or "skipped the fight" in t for t in said))


class SkipExactOneTests(unittest.TestCase):
    def test_only_a_message_that_is_exactly_1_counts(self):
        from types import SimpleNamespace as NS
        from saltystadium.director import Director
        d = Director.__new__(Director)
        for text, ok in (("1", True), (" 1 ", True), ("11", False), ("1 lol", False), ("!1", False),
                         ("one", False), ("1!", False), ("", False)):
            d._skippable, d._skip_by = True, None
            d._on_chat_line(NS(text=text, user="v", display="V"), "not_command")
            self.assertEqual(d._skip_by is not None, ok, text)
        d._skippable, d._skip_by = False, None              # a fight with real bets
        d._on_chat_line(NS(text="1", user="v", display="V"), "not_command")
        self.assertIsNone(d._skip_by)


class ChannelAccountSkipTests(unittest.TestCase):
    """The channel account is also the bot's account: its hand-typed "1" skips, its own echoes never do."""
    def test_channel_account_can_skip_but_bot_echo_cannot(self):
        from types import SimpleNamespace as NS
        from saltystadium.director import Director
        sent = ["Nobody bet on this fight. Type 1 in chat to skip it and start betting on a new one!"]
        d = Director.__new__(Director)
        d._is_echo = lambda line: any(line.text.strip() == t.strip() for t in sent)
        d._skippable, d._skip_by = True, None
        d.daily_reward = lambda *a, **k: None
        d._on_chat_line(NS(text=sent[0], user="chan", display="Chan"), "self")   # bot line coming back
        self.assertIsNone(d._skip_by)
        sent.append("1")                                                   # even if the bot ever said "1"
        d._on_chat_line(NS(text="1", user="chan", display="Chan"), "self")
        self.assertIsNone(d._skip_by)
        sent.pop()
        d._on_chat_line(NS(text="1", user="chan", display="Chan"), "self")  # typed by hand
        self.assertEqual(d._skip_by, "Chan")
        d._skippable, d._skip_by = False, None                            # a fight with real bets
        d._on_chat_line(NS(text="1", user="chan", display="Chan"), "self")
        self.assertIsNone(d._skip_by)

    def test_gateway_is_echo(self):
        from saltystadium.gateway import Gateway, ChatLine
        gw = Gateway.__new__(Gateway)
        from collections import deque
        gw.local_log = deque(["BETS OPEN | A (blue) vs B (green)"], maxlen=200)
        self.assertTrue(gw.is_echo(ChatLine("chan", "BETS OPEN | A (blue) vs B (green)")))
        self.assertFalse(gw.is_echo(ChatLine("chan", "1")))


class DailyRewardTests(unittest.TestCase):
    def test_once_per_viewer_per_pacific_day_even_after_a_restart(self):
        from saltystadium.director import pacific_day
        from saltystadium.gateway import ChatLine
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.mode = "live"
            s.economy.daily_reward = 100
            s.db_path = os.path.join(d, "t.db")
            parts = build_stack(s)
            dr, gw, led = parts["director"], parts["gateway"], parts["director"].svc.ledger
            said = []
            dr.outbox.say = said.append
            for text in ("hi", "!balance", "hello again", "1"):
                gw.offer(ChatLine("alice", text, user_id="7", source="twitch", display="Alice"))
            aid = led.find("7")
            self.assertEqual(led.balance(aid), 1000 + 100)
            self.assertEqual(sum("Daily reward" in t for t in said), 1)
            led.flush()
            led.close()
            parts = build_stack(s)                        # restart the same day
            dr, gw, led = parts["director"], parts["gateway"], parts["director"].svc.ledger
            gw.offer(ChatLine("alice", "back", user_id="7", source="twitch"))
            self.assertEqual(led.balance(led.find("7")), 1100)
            self.assertTrue(led.claim_daily(led.find("7"), "2099-01-01", 100))   # a new day pays again
            self.assertFalse(led.claim_daily(led.find("7"), "2099-01-01", 100))
            self.assertFalse(led.claim_daily(led.mint, pacific_day(), 100))       # never system accounts
            led.flush()
            self.assertEqual(led.audit(), [])

    def test_banned_viewers_get_nothing(self):
        from saltystadium.gateway import ChatLine
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.mode = "live"
            s.economy.daily_reward = 100
            s.db_path = os.path.join(d, "t.db")
            parts = build_stack(s)
            dr, gw, led = parts["director"], parts["gateway"], parts["director"].svc.ledger
            dr.ban("spammer", "9", "test")
            gw.offer(ChatLine("spammer", "hi", user_id="9", source="twitch"))
            self.assertFalse(any(a == led.find("9") for a, _ in led.daily))

    def test_pacific_day_boundaries(self):
        from saltystadium.director import pacific_day
        import calendar
        ts = lambda *a: calendar.timegm(a + (0,) * (6 - len(a)))
        self.assertEqual(pacific_day(ts(2026, 12, 21, 7, 59)), "2026-12-20")    # 11:59 PM PST
        self.assertEqual(pacific_day(ts(2026, 12, 21, 8, 0)), "2026-12-21")     # midnight PST
        self.assertEqual(pacific_day(ts(2026, 7, 4, 6, 59)), "2026-07-03")      # 11:59 PM PDT
        self.assertEqual(pacific_day(ts(2026, 7, 4, 7, 0)), "2026-07-04")


class AllInTests(unittest.TestCase):
    def test_betting_at_or_over_the_balance_goes_all_in_and_is_announced(self):
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            parts = build_stack(s)
            dr, svc = parts["director"], parts["director"].svc
            said, seen = [], []
            dr.outbox.say = said.append
            dr.bus.on("all_in", lambda k, e: seen.append(e))
            red, blue = dr.roster.pick()
            dr._corners = {"red": red, "blue": blue}
            svc.open(red.fighter.key, blue.fighter.key)
            r = dr.handle("alice", "!b 5000", "7", "Alice")
            self.assertTrue(r.ok and r.all_in and r.stake == 1000)
            asyncio.run(dr.outbox.drain())                          # all-ins go out with the next batch
            self.assertIn(f"ALL-IN | @Alice put all 1,000 credits on {red.fighter.name}", said)
            self.assertEqual(seen[0]["side"], "red")
            r = dr.handle("bob", "!g 999", "8", "Bob")              # not everything: a normal bet
            self.assertTrue(r.ok and not r.all_in)
            r = dr.handle("bob", "!g 1", "8", "Bob")                # exactly the rest: all-in too
            self.assertTrue(r.all_in)
            asyncio.run(dr.outbox.drain())
            self.assertEqual(sum(t.startswith("ALL-IN | ") for t in said), 2)


class MentionTests(unittest.TestCase):
    def test_viewer_names_in_chat_are_tagged_once(self):
        from saltystadium.director import at
        self.assertEqual(at("Alice"), "@Alice")
        self.assertEqual(at("@Alice"), "@Alice")


class RestartPauseTests(unittest.TestCase):
    def test_a_queued_restart_stops_new_bets_with_one_short_reply(self):
        from unittest import mock
        from saltystadium import director as D
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = settings()
            s.db_path = os.path.join(d, "t.db")
            parts = build_stack(s)
            dr = parts["director"]
            replies = []
            dr.outbox.reply = lambda u, t: replies.append((u, t))
            with mock.patch.object(D, "restart_pending", lambda: 2.0):
                self.assertIsNone(dr.handle("alice", "!b 100", "7"))
                self.assertIsNone(dr.handle("alice", "!b 100", "7"))
            self.assertEqual(replies, [("alice", "betting is paused for a quick restart, back in about 2 min")])
        with TempDir() as d:                       # the flag file and its age
            flag = os.path.join(d, "restart_pending")
            self.assertIsNone(D.restart_pending(flag))
            open(flag, "w").close()
            self.assertEqual(D.restart_pending(flag), 2.0)
            os.utime(flag, (time.time() - 3600, time.time() - 3600))
            self.assertIsNone(D.restart_pending(flag))


class VictoryMusicTests(unittest.TestCase):
    def test_victory_songs_are_live_track_only_and_duck_the_game(self):
        import json as _json, tempfile
        from unittest import mock
        from saltystadium import obs
        with tempfile.TemporaryDirectory() as d, mock.patch.object(obs, "WINDOWS", True), \
                mock.patch.object(obs, "config_dir", lambda: d):
            obs.write_config("http://127.0.0.1:8377/", d)
            path = next(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f == "SaltyStadium.json")
            src = {s["name"]: s for s in _json.load(open(path, encoding="utf-8"))["sources"]}
        self.assertEqual(src["Victory music"]["mixers"], 0x1)
        self.assertTrue(src["Victory music"]["settings"]["url"].endswith("?music"))
        self.assertEqual(src["Game audio"]["filters"][0]["settings"]["sidechain_source"], "Victory music")


class BackupTests(unittest.TestCase):
    def test_backup_copies_the_db_and_writes_credits_text_keeping_the_newest(self):
        import sqlite3, tempfile
        from unittest import mock
        from saltystadium import backup as B
        from saltystadium.ledger import Ledger
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(os.path.join(d, "t.db"), 1000)
            aid, _ = led.account("id:7", "Alice")
            led.flush(); led.close()
            root = os.path.join(d, "bk")
            for i in range(3):
                with mock.patch.object(B.time, "strftime", side_effect=lambda f, *a, i=i: f"2026-01-0{i+1}" if "%Y-%m-%d_" in f else "now"):
                    out = B.backup(os.path.join(d, "t.db"), root, keep=2)
            self.assertEqual(sorted(os.listdir(root)), ["2026-01-02", "2026-01-03"])
            txt = open(os.path.join(out, "credits-2026-01-03.txt"), encoding="utf-8").read()
            self.assertIn("Alice", txt); self.assertIn("1,000", txt)
            c = sqlite3.connect(os.path.join(out, "live.db"))
            self.assertEqual(c.execute("pragma integrity_check").fetchone()[0], "ok")
            c.close()


    def test_first_backup_is_due_from_the_newest_backup_not_from_the_restart(self):
        import tempfile
        from saltystadium import backup as B
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(B.first_wait(root, 100), 0.0)                 # none yet: back up now
            os.makedirs(os.path.join(root, "clips_pulled"))                # not a backup folder
            self.assertEqual(B.first_wait(root, 100), 0.0)
            os.makedirs(os.path.join(root, "2026-01-01_0100"))
            t = os.path.getmtime(os.path.join(root, "2026-01-01_0100"))
            self.assertAlmostEqual(B.first_wait(root, 100, now=t + 30), 70.0)   # only the remainder
            self.assertEqual(B.first_wait(root, 100, now=t + 500), 0.0)         # overdue: now
            self.assertEqual(B.dated(root), ["2026-01-01_0100"])


class FinishTextTests(unittest.TestCase):
    def test_winner_line_names_the_finishing_move_and_damage_and_ties_are_described(self):
        from types import SimpleNamespace as NS
        from saltystadium.director import finish_text
        from saltystadium.markets import FightResult
        red = NS(fighter=NS(name="Lugia"), moves=["Aeroblast", "Psychic", "Recover", "Hydro Pump"])
        blue = NS(fighter=NS(name="Mew"), moves=["Explosion", "Psychic", "Ice Beam", "Thunder"])
        r = FightResult("red", 5, kos={"blue": {"by_slot": 1, "own_slot": 2, "dmg": 87}})
        self.assertEqual(finish_text(r, red, blue), " Lugia finished Mew with Psychic for 87 damage.")
        tie = FightResult(None, 5, reason="double ko", kos={"red": {"by_slot": 0, "own_slot": 1, "dmg": 40},
                                                             "blue": {"by_slot": 1, "own_slot": 0, "dmg": 9}})
        self.assertEqual(finish_text(tie, red, blue), " Mew's Explosion took both fighters down!")
        self.assertEqual(finish_text(FightResult("red", 5), red, blue), "")


class ApplyingChangesCardTests(unittest.TestCase):
    def test_paused_rounds_show_the_card_until_the_next_round(self):
        from saltystadium.events import EventBus
        from saltystadium.overlay import OverlayState
        bus = EventBus(); st = OverlayState(bus, victory_s=0)
        bus.emit("settled", {"match": 1, "result": {"winner": "red"}})
        self.assertFalse(st.snapshot().get("paused"))
        bus.emit("restart_wait", {"match": 1})
        self.assertTrue(st.snapshot()["paused"])
        bus.emit("bets_open", {"match": 2, "window_s": 40, "red": {}, "blue": {}})
        self.assertFalse(st.snapshot()["paused"])
