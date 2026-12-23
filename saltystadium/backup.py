"""Credits backups (the owner: every 12 hours, as a text file): a safe copy of the ledger DB made with
SQLite's online backup (the live run is not disturbed) plus credits.txt (login, user id, credits).
Kept outside the code folder in SaltyStadium-backups/<timestamp>/; the newest 14 are kept."""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import sqlite3
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SaltyStadium-backups")
KEEP = 14
EVERY_S = 12 * 3600
DATED = re.compile(r"^\d{4}-\d\d-\d\d")     # a backup folder (others in the folder are left alone)


def credits_text(db: sqlite3.Connection) -> str:
    rows = db.execute("""SELECT a.id, COALESCE((SELECT l.label FROM labels l WHERE l.account_id = a.id
                         ORDER BY l.rowid DESC LIMIT 1), a.name), a.balance,
                         EXISTS(SELECT 1 FROM banned b WHERE b.account_id = a.id)
                         FROM accounts a WHERE a.kind = 'user' ORDER BY a.balance DESC, a.id""").fetchall()
    lines = [f"Salty Stadium credits, {time.strftime('%Y-%m-%d %H:%M %Z')} ({len(rows)} viewers)", "",
             f"{'login':<28} {'user id':>8} {'credits':>12}"]
    lines += [f"{name:<28} {aid:>8} {bal:>12,}" + ("  (banned)" if banned else "") for aid, name, bal, banned in rows]
    return "\n".join(lines) + "\n"


def backup(db_path: str, root: str = ROOT, keep: int = KEEP) -> str:
    stamp = time.strftime("%Y-%m-%d_%H%M")
    out = os.path.join(root, stamp)
    os.makedirs(out, exist_ok=True)
    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        dst = sqlite3.connect(os.path.join(out, "live.db"))
        src.backup(dst)
        dst.close()
        with open(os.path.join(out, f"credits-{stamp}.txt"), "w", encoding="utf-8") as f:
            f.write(credits_text(src))
    finally:
        src.close()
    old = dated(root)
    for d in old[:-keep]:
        shutil.rmtree(os.path.join(root, d), ignore_errors=True)
    return out


def dated(root: str = ROOT) -> list[str]:
    """Backup folder names, oldest first."""
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return sorted(d for d in names if DATED.match(d) and os.path.isdir(os.path.join(root, d)))


def first_wait(root: str = ROOT, period_s: float = EVERY_S, now: float | None = None) -> float:
    """Seconds until the next backup is due: 0 when the newest is period_s old or there is none, so a
    restart never pushes the 12-hour backup back (it used to restart the 12-hour timer)."""
    names = dated(root)
    if not names:
        return 0.0
    age = (time.time() if now is None else now) - os.path.getmtime(os.path.join(root, names[-1]))
    return max(0.0, period_s - age)


async def every(db_path: str, period_s: float = EVERY_S, root: str = ROOT):
    wait = first_wait(root, period_s)
    while True:
        await asyncio.sleep(wait)
        try:
            print("backup:", await asyncio.to_thread(backup, db_path, root), flush=True)
        except Exception as e:                  # a failed backup must never stop the stream
            print(f"backup failed: {e!r}", flush=True)
        wait = period_s
