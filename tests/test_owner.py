import os
import subprocess
import sys
import tempfile
import unittest

from saltystadium import owner

ROOT = owner.ROOT


class OwnerLockTest(unittest.TestCase):
    def run_without_key(self, keyfile):
        env = dict(os.environ, SALTY_OWNER_KEY_FILE=keyfile)
        return subprocess.run([sys.executable, "-m", "saltystadium", "sim", "--matches", "1"],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)

    def test_missing_key_refuses_to_start(self):
        r = self.run_without_key(os.path.join(tempfile.gettempdir(), "no-such-owner.key"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not licensed to run", r.stderr)

    def test_wrong_key_refuses_to_start(self):
        fd, path = tempfile.mkstemp()
        try:
            with os.fdopen(fd, "w") as f:
                f.write("salty-owner-guess")
            self.assertFalse(owner.is_owner(path))
            r = self.run_without_key(path)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not licensed to run", r.stderr)
        finally:
            os.remove(path)

    def test_this_machine_holds_the_key(self):
        self.assertTrue(owner.is_owner())


if __name__ == "__main__":
    unittest.main()
