"""NEXT FIGHT corner mascot: the chat-art Pokemon (gen 1-2 only) idling with a "Place your bets!" bubble."""
import asyncio
import os
import unittest
from pathlib import Path
from unittest import mock

from tests import TempDir

from saltystadium import config, overlay
from saltystadium.director import chat_art_names, load_chat_art
from saltystadium.events import EventBus
from saltystadium.overlay import OverlayState
from saltystadium.pokedex import NAMES, dex


class PokedexTests(unittest.TestCase):
    def test_names_are_gen_1_and_2(self):
        self.assertEqual(len(NAMES), 251)
        self.assertEqual(dex("Bulbasaur"), 1)
        self.assertEqual(dex("mr. mime"), 122)
        self.assertEqual(dex("Farfetch'd"), 83)
        self.assertEqual(dex("Celebi"), 251)
        self.assertIsNone(dex("Treecko"))      # gen 3
        self.assertIsNone(dex("Poke Ball"))
        self.assertIsNone(dex(None))


def _tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("chat_art", Path(__file__).parent.parent / "tools" / "chat_art.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


class ChatArtGenTests(unittest.TestCase):
    def test_one_picture_for_every_gen_1_2_pokemon_and_nothing_else(self):
        art = load_chat_art()
        if not art:
            self.skipTest("no chat art file")
        names = chat_art_names()
        self.assertEqual(sorted(dex(n) for n in names.values()), list(range(1, 252)))
        self.assertEqual(len(art), 251)
        for pic, name in names.items():   # with the call under it, one message stays under Twitch's 500
            call = f" {name} says: Place your bets!".ljust(61)
            self.assertLessEqual(len(pic) + len(call), 480, name)

    def test_no_picture_is_a_blob(self):
        # the owner 2026-12-22: Graveler "looked like a blob". Line-style pictures must pass the art tool's check.
        tool = _tool()
        names = chat_art_names()
        if not names:
            self.skipTest("no chat art file")
        for pic, name in names.items():
            if dex(name) not in tool.FROM_LOOP:
                self.assertEqual(tool.blob_check(pic), "", name)


class DirectorMascotTests(unittest.TestCase):
    def test_bets_open_names_the_same_pokemon_as_the_chat_art(self):
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = config.load()
            s.mode = "private"
            s.economy.daily_reward = 0
            s.db_path = os.path.join(d, "t.db")
            s.timing.time_scale = 0.0001
            parts = build_stack(s)
            dr = parts["director"]
            if not dr.art:
                self.skipTest("no chat art file")
            said, opens = [], []
            dr.outbox.say = said.append
            dr.bus.on("bets_open", lambda kind, data: opens.append((len(said), data.get("mascot"))))
            asyncio.run(dr.run(max_matches=4))
            self.assertTrue(opens)
            for n_before, mascot in opens:
                pic = said[n_before].rpartition(" ")[0]      # the art message comes right after bets_open
                self.assertEqual(mascot, {"name": dr.art_names[pic], "dex": dex(dr.art_names[pic])})


class NotPickedTests(unittest.TestCase):
    def test_monkey_pokemon_are_never_picked_next_to_a_matchup(self):
        from saltystadium.pokedex import NOT_PICKED
        from saltystadium.stream import build_stack
        with TempDir() as d:
            s = config.load()
            s.mode = "private"
            s.db_path = os.path.join(d, "t.db")
            dr = build_stack(s)["director"]
            if not dr.art:
                self.skipTest("no chat art file")
            self.assertEqual(NOT_PICKED & set(dr.art_names.values()), NOT_PICKED)   # still in the file
            picked = {dr.art_names[dr._pick_art()] for _ in range(3000)}
            self.assertFalse(picked & NOT_PICKED)
            self.assertGreater(len(picked), 200)


class OverlayMascotTests(unittest.TestCase):
    def test_mascot_only_when_its_idle_loop_exists(self):
        with TempDir() as d:
            Path(d, "025.webp").write_bytes(b"RIFF")
            with mock.patch.object(overlay, "MASCOTS", Path(d)):
                bus = EventBus()
                st = OverlayState(bus)
                bus.emit("bets_open", {"match": 1, "window_s": 40, "red": {}, "blue": {},
                                       "mascot": {"name": "Pikachu", "dex": 25}})
                self.assertEqual(st.snapshot()["mascot"], {"name": "Pikachu", "dex": 25})
                for bad in ({"name": "Charizard", "dex": 6}, {"name": "x", "dex": 386}, {"dex": "025"}, None):
                    bus.emit("bets_open", {"match": 2, "window_s": 40, "red": {}, "blue": {}, "mascot": bad})
                    self.assertIsNone(st.snapshot()["mascot"])

    def test_route_only_matches_three_digit_numbers(self):
        self.assertTrue(overlay._MASCOT.match("/mascot/006.webp"))
        for p in ("/mascot/6.webp", "/mascot/../x.webp", "/mascot/006.png", "/mascot/0066.webp"):
            self.assertFalse(overlay._MASCOT.match(p), p)

    def test_overlay_page_shows_the_bubble_while_bets_are_open(self):
        html = (Path(overlay.STATIC) / "overlay.html").read_text(encoding="utf-8")
        self.assertIn('"/mascot/" + String(S.mascot.dex).padStart(3, "0") + ".webp"', html)
        self.assertIn("Place your bets!", html)
        self.assertIn('S.phase === "open"', html)


class ArtReloadTests(unittest.TestCase):
    def test_art_file_change_is_picked_up_and_a_short_file_is_ignored(self):
        from saltystadium.stream import build_stack
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chat_art.txt")
        with TempDir() as d:
            art = os.path.join(d, "art.txt")
            Path(art).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")
            s = config.load()
            s.mode = "private"
            s.db_path = os.path.join(d, "t.db")
            s.chat.art_path = art
            dr = build_stack(s)["director"]
            if not dr.art:
                self.skipTest("no chat art")
            n = len(dr.art)
            Path(art).write_text("Pikachu:\n" + "x" * 150 + "\n", encoding="utf-8")   # cut short: keep the old
            os.utime(art, (1, 1))
            dr._pick_art()
            self.assertEqual(len(dr.art), n)
            lines = Path(src).read_text(encoding="utf-8").splitlines()
            Path(art).write_text("\n".join(lines + ["Newmon:", "y" * 150]), encoding="utf-8")
            os.utime(art, (2, 2))
            dr._pick_art()
            self.assertEqual(len(dr.art), n + 1)
            self.assertEqual(dr.art_names["y" * 150], "Newmon")


if __name__ == "__main__":
    unittest.main()
