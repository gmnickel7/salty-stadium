"""Double-entry credit ledger.

Every credit movement is a transaction made of postings that sum to zero.
Viewer balances are cached in memory and in the accounts table; the postings
table is the source of truth, and audit() proves the two agree.

System accounts:
  sys:mint    issues credits (starting grants, bonuses, top-ups); goes negative
  sys:escrow  holds stakes between lock and settlement; zero when idle
  sys:house   keeps rounding remainders and pools nobody won

Writes are queued in memory and committed by flush() in one SQLite
transaction. The director flushes at lock and at settlement, so money that has
been staked or paid is always on disk before anyone is told about it. A crash
can only lose queued account grants, which are recreated on the next command.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

MINT = "sys:mint"
ESCROW = "sys:escrow"
HOUSE = "sys:house"
SYSTEM = (MINT, ESCROW, HOUSE)

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
  balance INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS txns(
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, match_id INTEGER, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS postings(
  txn_id INTEGER NOT NULL, account_id INTEGER NOT NULL, amount INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS postings_account ON postings(account_id);
CREATE TABLE IF NOT EXISTS matches(
  id INTEGER PRIMARY KEY, state TEXT NOT NULL, red TEXT NOT NULL, blue TEXT NOT NULL,
  detail TEXT, result TEXT, opened_at REAL, locked_at REAL, finished_at REAL);
CREATE TABLE IF NOT EXISTS labels(
  account_id INTEGER PRIMARY KEY, label TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS banned(
  account_id INTEGER PRIMARY KEY, reason TEXT, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS bets(
  match_id INTEGER NOT NULL, account_id INTEGER NOT NULL, market TEXT NOT NULL,
  selection TEXT NOT NULL, stake INTEGER NOT NULL, payout INTEGER,
  PRIMARY KEY(match_id, account_id, market));
CREATE TABLE IF NOT EXISTS daily(
  account_id INTEGER NOT NULL, day TEXT NOT NULL, at REAL NOT NULL,
  PRIMARY KEY(account_id, day));
"""


class LedgerError(Exception):
    pass


class InsufficientFunds(LedgerError):
    pass


@dataclass
class _Txn:
    id: int
    kind: str
    match_id: int | None
    postings: list[tuple[int, int]]
    at: float


class Ledger:
    def __init__(self, path: str, starting_credits: int = 1000):
        self.path = path
        self.starting_credits = starting_credits
        self._audited: tuple[int, dict[int, int]] = (0, {})     # audit_disk: last row read, sums up to it
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False,
                                  timeout=15)      # another program holding the file: wait this long
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._load()

    # ------------------------------------------------------------ state
    def _load(self):
        self.ids: dict[str, int] = {}
        self.names: dict[int, str] = {}
        self.balances: dict[int, int] = {}
        self.system_ids: set[int] = set()
        self.hidden: set[int] = set()        # accounts left off the leaderboard (the bot, banned spammers)
        self.banned: set[int] = {a for (a,) in self.db.execute("SELECT account_id FROM banned")}
        self.hidden |= self.banned
        self._ban_writes: list[tuple[int, str, float]] = []
        self.labels: dict[int, str] = dict(self.db.execute("SELECT account_id, label FROM labels"))
        self._label_writes: dict[int, str] = {}
        # Daily rewards already given, (account, "YYYY-MM-DD"). The table's primary key makes a
        # second award for the same account and day impossible, even across restarts.
        self.daily: set[tuple[int, str]] = set(self.db.execute(
            "SELECT account_id, day FROM daily WHERE at > ?", (time.time() - 3 * 86400,)))
        self._daily_writes: list[tuple[int, str, float]] = []
        for aid, name, kind, bal in self.db.execute("SELECT id, name, kind, balance FROM accounts"):
            self.ids[name] = aid
            self.names[aid] = name
            self.balances[aid] = bal
            if kind == "system":
                self.system_ids.add(aid)
        self._next_account = (self.db.execute("SELECT MAX(id) FROM accounts").fetchone()[0] or 0) + 1
        self._next_txn = (self.db.execute("SELECT MAX(id) FROM txns").fetchone()[0] or 0) + 1
        self._new_accounts: list[tuple[int, str, str, float]] = []
        self._txns: list[_Txn] = []
        self._dirty: set[int] = set()
        for name in SYSTEM:
            if name not in self.ids:
                self._create(name, "system")
        self.mint, self.escrow, self.house = (self.ids[n] for n in SYSTEM)
        self.flush()

    def _create(self, name: str, kind: str) -> int:
        aid = self._next_account
        self._next_account += 1
        self.ids[name] = aid
        self.names[aid] = name
        self.balances[aid] = 0
        if kind == "system":
            self.system_ids.add(aid)
        self._new_accounts.append((aid, name, kind, time.time()))
        return aid

    # ------------------------------------------------------------ API
    def account(self, name: str, label: str | None = None) -> tuple[int, bool]:
        """Return (account id, created). A new viewer gets the starting grant.

        `name` is the permanent key ("id:<twitch user id>" for Twitch viewers), so
        renaming a Twitch account keeps the same balance. `label` is the display name.
        """
        aid = self.ids.get(name)
        if aid is not None:
            if label and self.labels.get(aid) != label:
                self.labels[aid] = self._label_writes[aid] = label
            return aid, False
        aid = self._create(name, "user")
        if label:
            self.labels[aid] = self._label_writes[aid] = label
        if self.starting_credits:
            self.transfer("grant", [(self.mint, -self.starting_credits), (aid, self.starting_credits)])
        return aid, True

    def balance(self, aid: int) -> int:
        return self.balances[aid]

    def transfer(self, kind: str, postings: Iterable[tuple[int, int]], match_id: int | None = None) -> int:
        """Queue one balanced transaction and apply it to cached balances.

        Raises InsufficientFunds (and changes nothing) if a viewer would go negative.
        """
        merged: dict[int, int] = {}
        for aid, amount in postings:
            if amount:
                merged[aid] = merged.get(aid, 0) + amount
        if sum(merged.values()) != 0:
            raise LedgerError(f"unbalanced {kind} transaction: {sum(merged.values())}")
        for aid, amount in merged.items():
            if aid not in self.system_ids and self.balances[aid] + amount < 0:
                raise InsufficientFunds(f"{self.names[aid]} short by {-(self.balances[aid] + amount)}")
        for aid, amount in merged.items():
            self.balances[aid] += amount
            self._dirty.add(aid)
        tid = self._next_txn
        self._next_txn += 1
        self._txns.append(_Txn(tid, kind, match_id, list(merged.items()), time.time()))
        return tid

    def flush(self, extra: Callable[[sqlite3.Connection], None] | None = None):
        """Commit queued accounts and transactions, plus any extra rows, atomically."""
        if not (self._new_accounts or self._txns or extra or self._label_writes or self._ban_writes
                or self._daily_writes):
            return
        db = self.db
        try:
            db.execute("BEGIN IMMEDIATE")
            if self._new_accounts:
                db.executemany("INSERT INTO accounts(id, name, kind, created_at) VALUES (?,?,?,?)",
                               self._new_accounts)
            if self._txns:
                db.executemany("INSERT INTO txns(id, kind, match_id, created_at) VALUES (?,?,?,?)",
                               [(t.id, t.kind, t.match_id, t.at) for t in self._txns])
                db.executemany("INSERT INTO postings(txn_id, account_id, amount) VALUES (?,?,?)",
                               [(t.id, a, amt) for t in self._txns for a, amt in t.postings])
            if self._dirty:
                db.executemany("UPDATE accounts SET balance=? WHERE id=?",
                               [(self.balances[a], a) for a in self._dirty])
            if self._label_writes:
                db.executemany("INSERT OR REPLACE INTO labels(account_id, label) VALUES (?,?)",
                               list(self._label_writes.items()))
            if self._ban_writes:
                db.executemany("INSERT OR REPLACE INTO banned(account_id, reason, at) VALUES (?,?,?)",
                               self._ban_writes)
            if self._daily_writes:      # plain INSERT: a duplicate (account, day) fails the whole flush
                db.executemany("INSERT INTO daily(account_id, day, at) VALUES (?,?,?)", self._daily_writes)
            if extra:
                extra(db)
            db.execute("COMMIT")
        except Exception:
            if db.in_transaction:          # a locked file fails at BEGIN: then there is nothing to roll back
                db.execute("ROLLBACK")
            self._load()   # memory was ahead of disk; return to what is committed
            raise
        self._new_accounts.clear()
        self._txns.clear()
        self._dirty.clear()
        self._label_writes.clear()
        self._ban_writes.clear()
        self._daily_writes.clear()

    # ------------------------------------------------------------ checks
    def quick_check(self) -> list[str]:
        """Cheap in-memory invariants, run after every settlement."""
        problems = []
        total = sum(self.balances.values())
        if total != 0:
            problems.append(f"balances sum to {total}, expected 0")
        neg = [self.names[a] for a, b in self.balances.items() if b < 0 and a not in self.system_ids]
        if neg:
            problems.append(f"negative viewer balances: {neg[:5]}")
        return problems

    def audit(self) -> list[str]:
        """Full check: postings on disk agree with cached balances everywhere."""
        self.flush()
        problems = self.quick_check()
        unbalanced = self.db.execute(
            "SELECT COUNT(*) FROM (SELECT txn_id FROM postings GROUP BY txn_id HAVING SUM(amount) != 0)"
        ).fetchone()[0]
        if unbalanced:
            problems.append(f"{unbalanced} unbalanced transactions on disk")
        rows = self.db.execute(
            "SELECT a.id, a.balance, COALESCE(SUM(p.amount), 0) FROM accounts a "
            "LEFT JOIN postings p ON p.account_id = a.id GROUP BY a.id"
        ).fetchall()
        bad = [(aid, cached, summed) for aid, cached, summed in rows
               if cached != summed or self.balances.get(aid) != cached]
        if bad:
            problems.append(f"{len(bad)} accounts disagree with their postings, e.g. {bad[:3]}")
        return problems

    def topups_since(self, match_id: int) -> dict[int, int]:
        """account -> last match it got pity in, from match_id on. Reads only the newest postings (they are
        stored in transaction order), so a start stays quick however long the history is."""
        db = self.db
        first = db.execute("SELECT MIN(id) FROM txns WHERE kind='topup' AND match_id >= ?", (match_id,)).fetchone()[0]
        if first is None:
            return {}
        lo, hi = 0, db.execute("SELECT MAX(rowid) FROM postings").fetchone()[0] or 0
        while lo < hi:                         # first row of the first of those transactions
            mid = (lo + hi) // 2
            txn = db.execute("SELECT txn_id FROM postings WHERE rowid >= ? ORDER BY rowid LIMIT 1", (mid,)).fetchone()[0]
            lo, hi = (mid + 1, hi) if txn < first else (lo, mid)
        return dict(db.execute(
            "SELECT p.account_id, MAX(t.match_id) FROM postings p CROSS JOIN txns t ON t.id = p.txn_id "
            "WHERE p.rowid >= ? AND t.kind = 'topup' AND p.amount > 0 GROUP BY +p.account_id", (lo,)))

    def audit_disk(self) -> list[str]:
        """The same check on what is committed, through its own read-only connection, so it can run in a
        thread while the stream goes on. Postings are only ever added, so each run reads just the new ones."""
        db = sqlite3.connect(Path(self.path).resolve().as_uri() + "?mode=ro", uri=True, timeout=15)
        try:
            db.execute("BEGIN")            # one consistent snapshot for every query below
            last = db.execute("SELECT MAX(rowid) FROM postings").fetchone()[0] or 0
            row, sums = self._audited
            sums, bad_txns = dict(sums), 0
            while row < last:              # postings of one transaction are written together, in order
                end = min(last, row + 200_000)
                if end < last:             # never split a transaction between two chunks
                    end = db.execute("SELECT MAX(rowid) FROM postings WHERE rowid <= ? AND txn_id < "
                                     "(SELECT txn_id FROM postings WHERE rowid = ?)", (end, end)).fetchone()[0] or end
                    if end <= row:         # one transaction bigger than a chunk
                        end = last
                span = (row, end)
                bad_txns += db.execute("SELECT COUNT(*) FROM (SELECT txn_id FROM postings WHERE rowid > ? AND "
                                       "rowid <= ? GROUP BY txn_id HAVING SUM(amount) != 0)", span).fetchone()[0]
                for aid, amt in db.execute("SELECT +account_id, SUM(amount) FROM postings WHERE rowid > ? AND "
                                           "rowid <= ? GROUP BY +account_id", span):
                    sums[aid] = sums.get(aid, 0) + amt
                row = end
            problems = [f"{bad_txns} unbalanced transactions on disk"] if bad_txns else []
            bad = [(a, bal, sums.get(a, 0)) for a, bal in db.execute("SELECT id, balance FROM accounts")
                   if bal != sums.get(a, 0)]
            if bad:
                problems.append(f"{len(bad)} accounts disagree with their postings, e.g. {bad[:3]}")
            if not problems:
                self._audited = (row, sums)
            return problems
        finally:
            db.close()

    def top(self, n: int = 5) -> list[tuple[str, int]]:
        import heapq
        best = heapq.nlargest(n, ((b, a) for a, b in self.balances.items() if a not in self.system_ids and a not in self.hidden))
        return [(self.label(a), b) for b, a in best]

    def label(self, aid: int) -> str:
        return self.labels.get(aid) or self.names[aid]

    def find(self, who: str) -> int | None:
        """Account id for a Twitch user id, an account name or a display name (any case)."""
        who = who.strip()
        for key in (f"id:{who}", who, who.lower()):
            if key in self.ids and self.ids[key] not in self.system_ids:
                return self.ids[key]
        low = who.lower()
        return next((a for a, lab in self.labels.items() if lab.lower() == low), None)

    def viewer(self, login: str, user_id: str = "") -> int | None:
        """The account of a chatter. With a Twitch id only that exact id counts: a login may be all digits
        (someone else's id) or an old name another viewer gave up. find() is for names typed by hand."""
        return self.ids.get(f"id:{user_id}") if user_id else self.find(login)

    def claim_daily(self, aid: int, day: str, amount: int) -> bool:
        """Give the daily reward once per account per day; False if it was already given."""
        if (aid, day) in self.daily or aid in self.system_ids or aid in self.banned or amount <= 0:
            return False
        if self.db.execute("SELECT 1 FROM daily WHERE account_id=? AND day=?", (aid, day)).fetchone():
            self.daily.add((aid, day))
            return False
        self.daily.add((aid, day))
        self.transfer("daily", [(self.mint, -amount), (aid, amount)])
        self._daily_writes.append((aid, day, time.time()))
        return True

    def ban(self, aid: int, reason: str = ""):
        """Mark an account banned: off the leaderboard, and its credits go to the house at the next
        sweep_banned() (run between matches, so no open bet is touched)."""
        if aid in self.system_ids or aid in self.banned:
            return
        self.banned.add(aid)
        self.hidden.add(aid)
        self._ban_writes.append((aid, reason[:200], time.time()))

    def sweep_banned(self) -> int:
        """Move every banned account's credits to the house (one balanced transaction each)."""
        n = 0
        for aid in sorted(self.banned):
            bal = self.balances.get(aid, 0)
            if bal > 0:
                self.transfer("forfeit", [(aid, -bal), (self.house, bal)])
                n += 1
        return n

    def viewer_count(self) -> int:
        return len(self.balances) - len(self.system_ids) - len(self.hidden)

    def close(self):
        self.flush()
        self.db.close()
