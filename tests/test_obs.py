import json
import os
import unittest
from unittest import mock

from saltystadium import obs
from tests import TempDir


class ObsConfigTest(unittest.TestCase):
    def test_scene_profile_and_no_stream_settings(self):
        with TempDir() as d, mock.patch.object(obs, "_local_dir", return_value=d):
            obs.write_config("http://127.0.0.1:8377/", os.path.join(d, "rec"))
            obs.write_config("http://127.0.0.1:8377/", os.path.join(d, "rec"))  # repeatable
            cfg = obs.config_dir()
            with open(os.path.join(cfg, "basic", "scenes", "SaltyStadium.json"), encoding="utf-8") as f:
                coll = json.load(f)
            self.assertEqual(coll["name"], obs.NAME)
            scene = next(s for s in coll["sources"] if s["id"] == "scene")
            self.assertEqual([i["name"] for i in scene["settings"]["items"]],
                             ["Game", "Overlay"] + (["Game audio", "Victory music"] if obs.WINDOWS else []))
            overlay = next(s for s in coll["sources"] if s["name"] == "Overlay")
            self.assertEqual(overlay["settings"]["url"], "http://127.0.0.1:8377/")
            prof = os.path.join(cfg, "basic", "profiles", "SaltyStadium")
            with open(os.path.join(prof, "basic.ini"), encoding="utf-8") as f:
                ini = f.read()
            self.assertIn("RecFormat2=mkv", ini)
            path = next(l for l in ini.splitlines() if l.startswith("FilePath="))
            self.assertNotIn("\\", path)  # OBS reads backslashes as escapes (\r in \runs)
            self.assertFalse(os.path.exists(os.path.join(prof, "service.json")))  # never a stream key
            self.assertTrue(os.path.isdir(os.path.join(d, "rec")))

    def test_stream_key_lives_only_in_the_obs_profile_and_survives_rewrites(self):
        with TempDir() as d, mock.patch.object(obs, "_local_dir", return_value=d):
            self.assertFalse(obs.has_stream_key())
            obs.save_stream_key("live_test")
            obs.write_config("http://127.0.0.1:8377/", os.path.join(d, "rec"))
            self.assertTrue(obs.has_stream_key())
            self.assertTrue(obs.service_path().startswith(d))


if __name__ == "__main__":
    unittest.main()


class GameWindowTest(unittest.TestCase):
    def test_obs_looks_for_the_title_the_emulator_sets(self):
        from saltystadium.game import m64
        with mock.patch.object(obs, "WINDOWS", True):
            kind, s = obs.game_source()
        self.assertEqual(kind, "window_capture")
        self.assertEqual(s["window"].split(":")[0], m64.WINDOW_TITLE)
        self.assertEqual(s["priority"], 1)  # exact title: OBS ignores the generic SDL_app class
        self.assertEqual(s["method"], 2)    # Windows Graphics Capture; BitBlt shows OpenGL as black


class GameAudioTest(unittest.TestCase):
    def test_only_the_game_audio_is_captured_on_windows(self):
        with TempDir() as d, mock.patch.object(obs, "_local_dir", return_value=d), \
                mock.patch.object(obs, "WINDOWS", True):
            obs.write_config("http://127.0.0.1:8377/", os.path.join(d, "rec"))
            with open(os.path.join(obs.config_dir(), "basic", "scenes", "SaltyStadium.json"), encoding="utf-8") as f:
                coll = json.load(f)
        audio = [s for s in coll["sources"] if s["id"].startswith("wasapi")]
        self.assertEqual([s["id"] for s in audio], ["wasapi_process_output_capture"])  # no desktop, no mic
        self.assertTrue(audio[0]["mixers"] & 1)                                         # goes into the recording
        self.assertNotIn("DesktopAudioDevice1", coll)
        self.assertNotIn("AuxAudioDevice1", coll)

    def test_volume_setting_defaults_to_quiet(self):
        from saltystadium import config
        self.assertEqual(config.load(None).audio.volume_pct, 1)


class GameRestartTest(unittest.TestCase):
    def test_dead_worker_is_restarted_and_reported_as_a_warning(self):
        import asyncio
        from saltystadium.game import emuhost

        class Dead:
            returncode = -9

        async def go():
            g = emuhost.EmuGame("rom", "ready")
            g.proc = Dead()
            spawned = []

            async def spawn():
                spawned.append(1)
                g.proc = None
            g._spawn = spawn
            with self.assertRaises(emuhost.GameRestarted) as cm:
                await g._call(cmd="start")
            self.assertEqual(spawned, [1])
            self.assertEqual(cm.exception.alert_level, "warn")
        asyncio.run(go())
