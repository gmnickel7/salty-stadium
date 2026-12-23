"""The overlay serves a fighter's looping idle WebP when there is one, else the still PNG."""
import asyncio
import unittest
from pathlib import Path
from unittest import mock

from saltystadium import overlay
from saltystadium.events import EventBus
from saltystadium.gateway import Gateway
from saltystadium.overlay import OverlayServer, OverlayState
from tests import TempDir
from tests.test_stream import settings


class IdleModelTests(unittest.IsolatedAsyncioTestCase):
    async def _get(self, port, path):
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n" % path)
        await w.drain()
        data = await r.read()
        w.close()
        return data

    async def test_webp_first_then_png_then_404(self):
        with TempDir() as d:
            models = Path(d)
            (models / "lebron_james.webp").write_bytes(b"RIFF....WEBPVP8X")
            (models / "lebron_james.png").write_bytes(b"\x89PNG old still")
            (models / "pikachu.png").write_bytes(b"\x89PNG still")
            s = settings()
            s.overlay.port = 0
            with mock.patch.object(overlay, "MODELS", models):
                srv = await OverlayServer(OverlayState(EventBus()), s, Gateway(s)).start()
                try:
                    anim = await self._get(srv.port, b"/model/lebron_james.png")
                    self.assertIn(b"Content-Type: image/webp", anim)
                    self.assertTrue(anim.endswith(b"RIFF....WEBPVP8X"))
                    still = await self._get(srv.port, b"/model/pikachu.png")
                    self.assertIn(b"Content-Type: image/png", still)
                    self.assertIn(b"404", await self._get(srv.port, b"/model/nobody.png"))
                    self.assertIn(b"404", await self._get(srv.port, b"/model/..%2fx.png"))
                finally:
                    await srv.stop()


if __name__ == "__main__":
    unittest.main()
