import json
import os
import tempfile
import unittest

from saltystadium.streamkeeper import StreamKeeper


class FakeWS:
    def __init__(self, obs):
        self.obs = obs

    def request(self, kind, data=None):
        self.obs["calls"].append(kind)
        if kind == "StopStream":
            self.obs["active"] = False
        if kind == "StartStream":
            self.obs["active"], self.obs["dur"] = True, 0
        return {"outputActive": self.obs["active"], "outputReconnecting": False, "outputDuration": self.obs["dur"]}

    def close(self):
        pass


class StreamKeeperTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.t = [0.0]
        self.obs = {"active": True, "dur": 0, "calls": []}
        self.k = StreamKeeper(lambda: FakeWS(self.obs), runs=self.d.name, clock=lambda: self.t[0],
                              sleep=lambda s: None, log=lambda *a: None)

    def tearDown(self):
        self.d.cleanup()

    def state(self, s):
        with open(os.path.join(self.d.name, "status.json"), "w") as f:
            json.dump({"state": s}, f)

    def test_planned_restart_after_47_hours_waits_for_the_match_end(self):
        self.obs["dur"] = 47 * 3600 * 1000 + 1
        self.k.step()
        self.assertTrue(os.path.exists(os.path.join(self.d.name, "restart_pending")))
        self.assertIn("48 hours", json.load(open(os.path.join(self.d.name, "restart_notice.json")))["say"])
        self.state("fighting"); self.k.step()
        self.assertNotIn("StopStream", self.obs["calls"])
        self.state("restart_wait"); self.k.step()
        self.assertEqual([c for c in self.obs["calls"] if c != "GetStreamStatus"], ["StopStream", "StartStream"])
        self.assertTrue(self.obs["active"])
        self.assertFalse(os.path.exists(os.path.join(self.d.name, "restart_pending")))

    def test_a_dropped_stream_is_started_again_after_a_grace(self):
        self.obs["active"] = False
        self.k.step(); self.t[0] += 30; self.k.step()
        self.assertNotIn("StartStream", self.obs["calls"])
        self.t[0] += 40; self.k.step()
        self.assertIn("StartStream", self.obs["calls"])
