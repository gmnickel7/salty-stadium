"""Betting service: the only code that moves credits.

During the bet window bets live in memory (fast to place, change and cancel).
lock() writes every stake to the ledger in one transaction; settle() writes
every payout, bonus and top-up in one transaction. recover() refunds a match
that was locked when the process died.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from . import ledger as L
from .commands import Command, resolve_amount
from .events import EventBus
from .markets import Bet, FightResult, Market, Settlement


@dataclass
class Receipt:
    user: str
    ok: bool
    text: str
    market: str | None = None
    selection: str | None = None
    stake: int = 0
    all_in: bool = False        # this bet put every credit the viewer had on the match


class BettingService:
    def __init__(self, ledger: L.Ledger, markets: dict[str, Market], settings, bus: EventBus | None = None):
        self.ledger = ledger
        self.markets = markets
        self.settings = settings
        self.econ = settings.economy
        self.bus = bus or EventBus()
        for m in markets.values():       # markets that treat viewers and the house differently (tie bets)
            if hasattr(m, "house_ids"):
                m.house_ids = frozenset({ledger.house})
        self.enabled = True              # the director pauses betting if the ledger looks wrong
        self.match_id: int | None = None
        self.state = "idle"              # idle | open | locked
        self._book: dict[tuple[int, str], Bet] = {}
        self._user_total: dict[int, int] = {}
        self._pools: dict[str, dict[str, list[int]]] = {}
        self._house: list[Bet] = []
        self.double = False              # this match is a double house bet
        # last match in which each account was topped up (limits top-up laundering through alt accounts)
        # (only matches recent enough to still matter)
        last = ledger.db.execute("SELECT MAX(id) FROM matches").fetchone()[0] or 0
        self._last_topup: dict[int, int] = ledger.topups_since(last - self.econ.topup_every_matches)

    # ------------------------------------------------------------ match lifecycle
    def open(self, red: str, blue: str, detail: dict | None = None, double: bool = False) -> int:
        """Open betting. double: the house's credits paid to the winning side count twice this match."""
        assert self.state == "idle", self.state
        self.double = bool(double) and self.econ.house_stake > 0
        detail = ({**(detail or {}), "double_house": True, "house_multiplier": self.bonus_multiplier()}
                  if self.double else (detail or {}))
        now = time.time()
        cur = self.ledger.db.execute(
            "INSERT INTO matches(state, red, blue, detail, opened_at) VALUES ('open',?,?,?,?)",
            (red, blue, json.dumps(detail), now))
        self.match_id = cur.lastrowid
        self._book.clear()
        self._user_total.clear()
        self._pools = {k: {s: [0, 0] for s in m.selections} for k, m in self.markets.items()}
        # The house backs every side of every market, so a lone viewer always has something to win,
        # in proportion to their stake. Its possible loss per match is fixed, whatever the number of accounts.
        h = self.econ.house_stake
        self._house = [Bet(self.ledger.house, k, s, h) for k, m in self.markets.items()
                       for s in getattr(m, "house_backs", m.selections)] if h > 0 else []
        for b in self._house:
            self._pools[b.market][b.selection][0] += b.stake
        self.state = "open"
        return self.match_id

    def place(self, user: str, cmd: Command, label: str | None = None) -> Receipt:
        """Handle a viewer command. Never raises for bad input; returns a receipt.

        `user` is the account key ("id:<twitch id>" for Twitch viewers); `label` is the display name.
        """
        if cmd.kind == "balance":
            aid, _ = self.ledger.account(user, label)
            # Under the bankrupt line at any time counts (the owner), unless a bet of theirs is still
            # riding on this match: settlement decides that one from the result.
            riding = self.state in ("open", "locked") and aid in self._user_total
            if not riding and self._maybe_topup(aid, self.match_id):
                return Receipt(user, True, f"you were nearly out, so here are pity credits. {self.balance_text(aid)}")
            return Receipt(user, True, self.balance_text(aid))
        if cmd.kind == "top":
            return Receipt(user, True, self.top_text())
        if self.state != "open":
            return Receipt(user, False, "betting is closed")
        if not self.enabled:
            return Receipt(user, False, "betting is paused")
        market = self.markets.get(cmd.market or "")
        if market is None:
            return Receipt(user, False, "unknown bet")
        aid, _ = self.ledger.account(user, label)
        if aid not in self._user_total:
            self._maybe_topup(aid, self.match_id)     # a broke viewer who comes back gets refilled if due
        key = (aid, market.key)
        old = self._book.get(key)
        # Bets are final: they can be added to, never cancelled or moved to the other side.
        # This stops fake early bets that move the odds and are pulled at the last second.
        if cmd.kind == "unbet":
            return Receipt(user, False, "bets are final", market.key)
        if cmd.selection not in market.selections:
            return Receipt(user, False, "unknown side", market.key)
        if old and old.selection != cmd.selection:
            return Receipt(user, False, f"bets are final: you can add to {market.label(old.selection)}", market.key)
        available = self.ledger.balance(aid) - self._user_total.get(aid, 0)
        if available <= 0:                  # nothing left to add (all-in already, or broke): never bet credits they don't have
            return Receipt(user, False, "you have no credits left to bet", market.key)
        stake = resolve_amount(cmd.amount, available)          # the amount being added
        already = old.stake if old else 0
        if self.econ.max_bet and already + stake > self.econ.max_bet:
            if cmd.amount[0] == "abs":
                return Receipt(user, False, f"max bet is {self.econ.max_bet:,}", market.key)
            stake = self.econ.max_bet - already
        if stake >= available > 0:          # asking for everything or more: all-in with what they have
            stake = available
        if stake < max(1, self.econ.min_bet):
            return Receipt(user, False, f"minimum bet is {max(1, self.econ.min_bet)}", market.key)
        self._book[key] = Bet(aid, market.key, cmd.selection, already + stake)
        self._user_total[aid] = self._user_total.get(aid, 0) + stake
        pool = self._pools[market.key][cmd.selection]
        pool[0] += stake
        pool[1] += 0 if old else 1
        all_in = available - stake == 0
        return Receipt(user, True, f"{already + stake:,} on {market.label(cmd.selection)}", market.key, cmd.selection,
                       already + stake, all_in)

    def house_extra(self, market: str) -> dict[str, int]:
        """House bonus bet (triple): the further credits the house holds behind each selection ({} on other matches)."""
        k = self.bonus_multiplier() - 1
        return {b.selection: b.stake * k for b in self._house if b.market == market} if self.double else {}

    def bonus_multiplier(self) -> int:
        """How many times the house's credits count on a bonus fight (3 = triple house bet)."""
        return max(2, int(getattr(self.econ, "house_bonus_multiplier", 3)))

    def double_bonus(self, market: str = "winner") -> dict[str, int]:
        """What the double adds to the winners' share, per selection that could win ({} on other matches)."""
        extra = self.house_extra(market)
        return {s: sum(v for k, v in extra.items() if k != s) for s in self.markets[market].selections} if extra else {}

    def side_summary(self, market: str = "winner") -> dict:
        """Viewers' bets per side (house stakes left out): {side: (total, top bettor's name, their stake)}."""
        out = {}
        for b in self._book.values():
            if b.market != market:
                continue
            total, name, top = out.get(b.selection, (0, "", 0))
            if b.stake > top:
                name, top = self.ledger.label(b.account_id), b.stake
            out[b.selection] = (total + b.stake, name, top)
        return out

    def lock(self) -> dict:
        """Close betting and move every stake into escrow, durably."""
        assert self.state == "open", self.state
        mid = self.match_id
        self._drop_uncovered()
        bets = list(self._book.values())
        house = sum(b.stake for b in self._house) * (self.bonus_multiplier() if self.double else 1)   # held in escrow too
        if bets or house:
            postings = [(aid, -amt) for aid, amt in self._user_total.items() if amt]
            postings.append((self.ledger.house, -house))
            postings.append((self.ledger.escrow, sum(b.stake for b in bets) + house))
            self.ledger.transfer("stake", postings, mid)

        def rows(db):
            db.executemany("INSERT INTO bets(match_id, account_id, market, selection, stake) VALUES (?,?,?,?,?)",
                           [(mid, b.account_id, b.market, b.selection, b.stake) for b in bets])
            db.execute("UPDATE matches SET state='locked', locked_at=? WHERE id=?", (time.time(), mid))

        self.ledger.flush(rows)
        # What each bettor has left once their stake is in escrow, locked in now. Settlement decides
        # "bankrupt" from this plus their payout, so a small grant landing mid-fight (the 5 credits
        # for watching) can't hide that the bet wiped them out.
        self._locked_left = {aid: self.ledger.balance(aid) for aid in self._user_total}
        self.state = "locked"
        return self.pools()

    def _drop_uncovered(self):
        """A bet its owner can't pay for is taken out, so it can never cancel the match for everyone else.
        place() doesn't let one in; this is the second lock on the door."""
        self.last_uncovered = [a for a, amt in self._user_total.items() if self.ledger.balance(a) < amt]
        for aid in self.last_uncovered:
            for key in [k for k in self._book if k[0] == aid]:
                b = self._book.pop(key)
                pool = self._pools[b.market][b.selection]
                pool[0] -= b.stake
                pool[1] -= 1
            del self._user_total[aid]

    def settle(self, result: FightResult) -> list[Settlement]:
        """Pay out every market for this match in one transaction."""
        assert self.state == "locked", self.state
        mid = self.match_id
        by_market: dict[str, list[Bet]] = {k: [] for k in self.markets}
        for b in list(self._book.values()) + self._house:
            by_market[b.market].append(b)
        settlements = [self.markets[k].settle(bets, result, self.house_extra(k)) for k, bets in by_market.items()]
        topups = dict(self._last_topup)
        try:
            self._apply(mid, settlements, result, list(self._book.values()))
        except Exception:
            self._last_topup = topups      # nothing was written, so nobody got pity either
            raise
        self.state = "idle"
        self._book.clear()
        return settlements

    def _apply(self, mid, settlements: list[Settlement], result: FightResult, bets: list[Bet]):
        led = self.ledger
        credits: dict[int, int] = {}
        bonus = to_house = staked = 0
        for s in settlements:
            staked += s.total_staked
            to_house += s.to_house
            bonus += sum(s.bonus.values())
            for aid, amt in s.credits.items():
                credits[aid] = credits.get(aid, 0) + amt
        # a double KO that paid tie bets counts as a settled match, not a refund
        refunded = result.aborted or (result.winner is None
                                      and not any(s.outcome in ("won", "unopposed") for s in settlements))
        if staked:
            postings = [(led.escrow, -staked), (led.house, to_house), (led.mint, -bonus)]
            postings += credits.items()
            kind = "refund" if result.aborted or all(s.outcome == "refund" for s in settlements if s.total_staked) else "payout"
            led.transfer(kind, postings, mid)
        # biggest winner: (account, net win) from viewers' bets (house stakes are system accounts)
        stakes: dict[int, int] = {}
        for b in bets:
            stakes[b.account_id] = stakes.get(b.account_id, 0) + b.stake
        nets = [(credits.get(a, 0) - st, a) for a, st in stakes.items() if a not in led.system_ids]
        best = max(nets, default=(0, None))
        self.last_top_win = (best[1], best[0]) if best[0] > 0 and not refunded else None
        left = getattr(self, "_locked_left", {})
        topped = [aid for aid in {b.account_id for b in bets}
                  if self._maybe_topup(aid, mid, left[aid] + credits.get(aid, 0) if aid in left else None)]
        self._locked_left = {}
        # Anyone else still under the pity line gets it now too (the owner, 2026-12-22: nobody below 50)
        self.last_quiet_topups = self.topup_broke(mid, skip={b.account_id for b in bets})
        state = "refunded" if refunded else "settled"
        self.last_refunded = refunded
        paid = {(s.market, aid): amt for s in settlements for aid, amt in s.credits.items()}

        def rows(db):
            db.executemany("UPDATE bets SET payout=? WHERE match_id=? AND account_id=? AND market=?",
                           [(paid.get((b.market, b.account_id), 0), mid, b.account_id, b.market) for b in bets])
            db.execute("UPDATE matches SET state=?, result=?, finished_at=? WHERE id=?",
                       (state, json.dumps(result.__dict__), time.time(), mid))

        led.flush(rows)
        self.last_topups = topped

    def topup_broke(self, mid: int | None, skip=()) -> list[int]:
        """Pity for every viewer under topup_below who has no bet riding on an open match: after each
        settlement or refund, and once at startup. Returns who got it."""
        led, out = self.ledger, []
        riding = set(self._user_total) if self.state in ("open", "locked") else set()
        for aid, bal in list(led.balances.items()):
            if (aid in led.system_ids or aid in led.hidden or aid in skip or aid in riding
                    or bal >= self.econ.topup_below):
                continue
            if self._maybe_topup(aid, mid):
                out.append(aid)
        return out

    def _maybe_topup(self, aid: int, mid: int | None, after_match: int | None = None) -> bool:
        """Raise a broke viewer to topup_to, at most once per topup_every_matches matches
        (1 = once per settlement: one loss can't pay twice).
        after_match: their balance from this match alone (locked-in leftover + payout); when given it
        decides "broke" instead of the live balance, which a grant may have touched since the lock."""
        e, led = self.econ, self.ledger
        broke_by = led.balance(aid) if after_match is None else after_match
        if not e.topup_enabled or mid is None or broke_by >= e.topup_below or aid in led.banned:
            return False
        last = self._last_topup.get(aid)
        if last is not None and mid - last < e.topup_every_matches:
            return False
        self._last_topup[aid] = mid
        amount = e.topup_to - led.balance(aid)
        if amount <= 0:
            return False
        led.transfer("topup", [(led.mint, -amount), (aid, amount)], mid)
        return True

    def void_open(self, reason: str):
        """Cancel a match whose bets were never locked. No credits have moved."""
        if self.state != "open":
            return
        self.ledger.db.execute("UPDATE matches SET state='void', result=?, finished_at=? WHERE id=?",
                               (json.dumps({"reason": reason}), time.time(), self.match_id))
        self._book.clear()
        self._user_total.clear()
        self.state = "idle"

    def recover(self) -> list[int]:
        """On startup: void open matches, refund locked ones. Returns refunded match ids."""
        db = self.ledger.db
        db.execute("UPDATE matches SET state='void', finished_at=? WHERE state='open'", (time.time(),))
        refunded = []
        for (mid,) in db.execute("SELECT id FROM matches WHERE state='locked'").fetchall():
            bets = [Bet(a, m, s, st) for a, m, s, st in db.execute(
                "SELECT account_id, market, selection, stake FROM bets WHERE match_id=?", (mid,))]
            self.match_id = mid
            result = FightResult(None, aborted=True, reason="recovered after restart")
            from .markets import parimutuel
            setts = [parimutuel(m, [b for b in bets if b.market == m], None, 0) for m in {b.market for b in bets}]
            self._apply(mid, setts, result, bets)
            left = self.ledger.balance(self.ledger.escrow)      # the house's own stakes for that match
            if left:
                self.ledger.transfer("refund", [(self.ledger.escrow, -left), (self.ledger.house, left)], mid)
                self.ledger.flush()
            refunded.append(mid)
        self.match_id = None
        self.state = "idle"
        return refunded

    # ------------------------------------------------------------ views
    def pools(self) -> dict:
        """Live pools for the overlay: market -> selection -> {credits, bettors}."""
        return {m: {s: {"credits": v[0], "bettors": v[1]} for s, v in sels.items()}
                for m, sels in self._pools.items()}

    def pending_for(self, aid: int) -> int:
        return self._user_total.get(aid, 0) if self.state == "open" else 0

    def balance_text(self, aid: int) -> str:
        bal = self.ledger.balance(aid)
        pend = self.pending_for(aid)
        return f"{bal - pend:,} free, {pend:,} bet" if pend else f"{bal:,}"

    def top_text(self, n: int = 5) -> str:
        return " | ".join(f"{i}. {name} {bal:,}" for i, (name, bal) in enumerate(self.ledger.top(n), 1))
