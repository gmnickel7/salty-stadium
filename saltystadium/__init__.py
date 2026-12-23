"""Salty Stadium: betting core for the Stadium battle stream.

Everything in this package runs without the game ROM or Twitch. The game host
and chat gateway sit behind small interfaces (see host.py and chat.py) so the
real emulator and Twitch can be dropped in later without touching the rest.
"""
__version__ = "0.1.0"

from .owner import require_owner as _require_owner

_require_owner()
