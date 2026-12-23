"""Set every viewer's balance to the same amount (run with the stream stopped).

  python -m saltystadium.reset_credits --db runs/live.db --to 1000

One balanced 'reset' transaction per viewer against the mint, so the audit still holds. Banned and
hidden accounts (the bot, spammers) are set to 0 instead.
"""
from __future__ import annotations

import argparse
import sys

from .ledger import Ledger


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m saltystadium.reset_credits")
    p.add_argument("--db", required=True)
    p.add_argument("--to", type=int, default=1000)
    a = p.parse_args(argv)
    led = Ledger(a.db)
    if led.balance(led.escrow):
        print("credits are in escrow (a locked match): start and stop the stream once to refund it first")
        return 1
    n = 0
    for aid, bal in list(led.balances.items()):
        if aid in led.system_ids:
            continue
        want = 0 if aid in led.hidden else a.to
        if bal != want:
            led.transfer("reset", [(aid, want - bal), (led.mint, bal - want)])
            n += 1
    led.flush()
    problems = led.audit()
    print(f"reset {n} accounts to {a.to:,}; audit: {problems or 'ok'}")
    led.close()
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
