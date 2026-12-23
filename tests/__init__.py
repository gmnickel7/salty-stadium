"""Test helpers.

TempDir replaces tempfile.TemporaryDirectory in the tests. Windows refuses to
delete a file that is still open, so before deleting the folder it closes every
SQLite ledger the test opened. On Linux it also fails the test if any file in
the folder is still open, which catches the same mistake before it reaches
Windows.
"""
import os
import tempfile

from saltystadium import ledger as _ledger

_opened = []
_orig_init = _ledger.Ledger.__init__


def _tracking_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    _opened.append(self)


_ledger.Ledger.__init__ = _tracking_init


def close_ledgers():
    while _opened:
        led = _opened.pop()
        try:
            led.db.close()
        except Exception:
            pass


class TempDir(tempfile.TemporaryDirectory):
    def cleanup(self):
        close_ledgers()
        if os.path.isdir("/proc/self/fd") and os.path.isdir(self.name):
            root = os.path.realpath(self.name) + os.sep
            still_open = []
            for fd in os.listdir("/proc/self/fd"):
                try:
                    target = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    continue
                if target.startswith(root):
                    still_open.append(target)
            if still_open:
                super().cleanup()
                raise AssertionError(f"files left open (Windows could not delete them): {still_open}")
        super().cleanup()
