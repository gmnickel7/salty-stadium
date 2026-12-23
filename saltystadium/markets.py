"""Bet types ("markets") as plug-ins.

A market names its selections and chat aliases, and turns a fight result into
the set of winning selections. Settlement is shared: pari-mutuel by default.
Adding a bet type is one subclass here plus its name in settings.markets.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Bet:
    account_id: int
    market: str
    selection: str
    stake: int


@dataclass
class FightResult:
    winner: str | None          # "red", "blue", or None for a draw
    turns: int = 0
    aborted: bool = False       # timeout, crash or operator abort: refund everything
    reason: str = ""
    red_hp_pct: float = 0.0
    blue_hp_pct: float = 0.0
    kos: dict = field(default_factory=dict)   # side knocked out -> {by_slot, own_slot, dmg}


@dataclass
class Settlement:
    market: str
    outcome: str                        # "won", "unopposed", "no_winners", "refund", "empty"
    winning: tuple[str, ...] = ()
    credits: dict[int, int] = field(default_factory=dict)  # account -> credited amount (incl. stake back)
    bonus: dict[int, int] = field(default_factory=dict)    # account -> bonus part, paid by sys:mint
    to_house: int = 0                   # rounding remainder plus pools nobody won
    total_staked: int = 0
    pools: dict[str, int] = field(default_factory=dict)


def parimutuel(market: str, bets: list[Bet], winning: set[str] | None, unopposed_bonus: int,
               extra: dict[str, int] | None = None) -> Settlement:
    """Winners get stake + floor(stake * losing_pool / winning_pool).

    winning=None means void (draw or abort): every stake is refunded.
    If nobody bet against the winners, each winner gets stake + unopposed_bonus.
    If nobody picked a winner, the whole pool goes to the house.
    extra (double house bet): selection -> further house credits held in escrow. The part on losing
    selections joins the pool the winners share; everything else goes back to the house.
    """
    extra = extra or {}
    reserve = sum(extra.values())
    pools: dict[str, int] = {}
    for b in bets:
        pools[b.selection] = pools.get(b.selection, 0) + b.stake
    total = sum(pools.values())
    s = Settlement(market, "empty", total_staked=total + reserve, to_house=reserve, pools=pools)
    if not bets:
        return s
    if winning is None:
        s.outcome = "refund"
        for b in bets:
            s.credits[b.account_id] = s.credits.get(b.account_id, 0) + b.stake
        return s
    s.winning = tuple(sorted(winning))
    win_bets = [b for b in bets if b.selection in winning]
    win_pool = sum(b.stake for b in win_bets)
    lose_pool = total - win_pool + sum(v for sel, v in extra.items() if sel not in winning)
    if not win_bets:
        s.outcome = "no_winners"
        s.to_house = total + reserve
        return s
    if lose_pool == 0:
        s.outcome = "unopposed"
        for b in win_bets:
            s.credits[b.account_id] = s.credits.get(b.account_id, 0) + b.stake + unopposed_bonus
            s.bonus[b.account_id] = s.bonus.get(b.account_id, 0) + unopposed_bonus
        return s
    s.outcome = "won"
    paid = 0
    for b in win_bets:
        share = b.stake * lose_pool // win_pool
        paid += share
        s.credits[b.account_id] = s.credits.get(b.account_id, 0) + b.stake + share
    s.to_house = total + reserve - win_pool - paid
    return s


class Market:
    key: str = ""
    title: str = ""
    selections: tuple[str, ...] = ()
    aliases: dict[str, str] = {}   # chat word -> selection, e.g. "g" -> "blue"
    labels: dict[str, str] = {}    # selection -> what viewers see, when it differs from the key

    def __init__(self, settings):
        self.settings = settings

    def describe(self, match) -> dict:
        """What the overlay and chat show for this market."""
        return {"key": self.key, "title": self.title, "selections": list(self.selections)}

    def label(self, selection: str) -> str:
        return self.labels.get(selection, selection)

    def winning(self, result: FightResult) -> set[str] | None:
        raise NotImplementedError

    def settle(self, bets: list[Bet], result: FightResult, extra: dict[str, int] | None = None) -> Settlement:
        win = None if result.aborted else self.winning(result)
        return parimutuel(self.key, bets, win, self.settings.economy.unopposed_bonus, extra)


class WinnerMarket(Market):
    """Red, blue or a tie (double KO), one pari-mutuel pool. A viewer backs one side only.

    A double KO pays the tie bettors from everyone else's stakes. If no viewer bet on a tie, a double
    KO refunds every bet as before, so the house's own stake on the tie never sweeps the pool.
    """
    key = "winner"
    title = "Who wins?"
    # Viewers see the corners in the game's 1P/2P colours: left blue, right green. Inside, the corners keep
    # their old keys ("red" left, "blue" right) in the game worker, ledger and pools. !r and !red place no bet (the owner,
    # 2026-12-22: a viewer's "!r 900" counted as blue). "tie" is a double KO.
    selections = ("red", "blue", "tie")
    aliases = {"blue": "red", "b": "red", "green": "blue", "g": "blue",
               "tie": "tie", "draw": "tie"}
    labels = {"red": "blue", "blue": "green", "tie": "tie"}
    house_backs = ("red", "blue")        # the house stake goes on the two corners only, never on the tie
    house_ids: frozenset = frozenset()   # set by the betting service: accounts that are not viewers

    def winning(self, result):
        if result.winner in ("red", "blue"):
            return {result.winner}
        return {"tie"} if result.winner is None and not result.aborted else None

    def settle(self, bets, result, extra=None):
        if (not result.aborted and result.winner is None
                and not any(b.selection == "tie" and b.account_id not in self.house_ids for b in bets)):
            return parimutuel(self.key, bets, None, self.settings.economy.unopposed_bonus, extra)
        return super().settle(bets, result, extra)


class TurnsMarket(Market):
    """Example second market: will the fight last more than `line` turns?

    Off by default. Enable with markets = ["winner", "turns"] in settings.
    Chat: !bet turns over 100  /  !bet turns under 50
    """
    key = "turns"
    title = "Over or under 12.5 turns?"
    selections = ("over", "under")
    aliases = {"over": "over", "o": "over", "under": "under", "u": "under"}
    line = 12.5

    def winning(self, result):
        return {"over" if result.turns > self.line else "under"}


REGISTRY: dict[str, type[Market]] = {m.key: m for m in (WinnerMarket, TurnsMarket)}


def build(settings) -> dict[str, Market]:
    return {key: REGISTRY[key](settings) for key in settings.markets}
