"""Scalable clock so simulation can run hundreds of times faster than real time."""
from __future__ import annotations

import asyncio
import time


class Clock:
    def __init__(self, scale: float = 1.0):
        self.scale = scale          # real seconds per game second
        self._t0 = time.monotonic()

    def now(self) -> float:
        """Game seconds since start."""
        return (time.monotonic() - self._t0) / self.scale if self.scale else 0.0

    async def sleep(self, seconds: float):
        await asyncio.sleep(max(0.0, seconds * self.scale))
