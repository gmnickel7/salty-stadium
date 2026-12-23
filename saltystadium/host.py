"""Game host interface. The simulated game, an emulator and the native port all implement it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .roster import Corner


@dataclass
class GameState:
    phase: str                    # idle | intro | fighting | finished
    heartbeat: int                # must keep advancing while the game is alive
    turn: int = 0
    red_hp_pct: float = 100.0
    blue_hp_pct: float = 100.0
    winner: str | None = None     # set when phase == finished; None means draw
    log: list[str] = field(default_factory=list)   # new battle lines since last poll (for the overlay)
    why: str = ""                 # how it ended when finished: ko, double ko, out of PP, both out of PP
    kos: dict = field(default_factory=dict)   # side knocked out -> {by_slot, own_slot, dmg} (move slots 0-3)
    moves: list = field(default_factory=list)   # last 3 moves and what they did (game/movefeed.py)
    shown_hp_pct: list | None = None   # [red, blue] as the game's own HP bars show them now; None = same as above
    shown_hp: list | None = None       # [red, blue] in HP points, as the game's own boxes show them now


class GameHost(Protocol):
    async def load_fight(self, red: Corner, blue: Corner) -> None:
        """Write both fighters to the game and show the intro. Must not start the fight."""

    async def start_fight(self) -> None:
        """Begin the battle. Called when bets lock."""

    async def poll(self) -> GameState:
        """Cheap read of the current state."""

    async def reset(self) -> None:
        """Bring a hung or confused game back to idle (restart if needed)."""
