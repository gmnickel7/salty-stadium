"""Chat safety for overnight runs (the owner, 2026-12-21): Twitch AutoMod on and a blocked-terms list.

  python -m saltystadium.chat_safety            # apply (safe to re-run)
  python -m saltystadium.chat_safety --off      # undo: AutoMod off and our blocked terms removed

Needs the moderator:manage:automod_settings and moderator:manage:blocked_terms scopes on the bot
token (the bot is the channel account). Without them it says to run the bot sign-in again.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import config
from .twitch import load_secrets
from .twitch_channel import _call

TERMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "blocked_terms.txt")
LEVEL = 3          # holds discrimination, sexual, hostility and profanity at moderate strength


def terms(path: str = TERMS) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [t.strip() for t in f if t.strip() and not t.lstrip().startswith("#") and 2 <= len(t.strip()) <= 500]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m saltystadium.chat_safety")
    p.add_argument("--settings")
    p.add_argument("--off", action="store_true")
    a = p.parse_args(argv)
    s = load_secrets(config.load(a.settings).gateway.secrets_path)
    q = f"broadcaster_id={s['broadcaster_user_id']}&moderator_id={s['broadcaster_user_id']}"
    st, data = _call(s, "PUT", f"/moderation/automod/settings?{q}", {"overall_level": 0 if a.off else LEVEL})
    if st in (401, 403):
        print("Twitch says the bot can't change AutoMod yet. Run 'Sign in the chat bot' again "
              "(it now asks for the two moderation permissions), then run this again.")
        return 1
    print(f"AutoMod: {'off' if a.off else f'level {LEVEL}'}" if st == 200 else f"AutoMod refused ({st}): {data}")
    st, have = _call(s, "GET", f"/moderation/blocked_terms?{q}&first=100")
    existing = {t["text"].lower(): t["id"] for t in (have.get("data", []) if st == 200 else [])}
    ok = 0
    for t in terms():
        if a.off:
            if t.lower() in existing:
                ok += _call(s, "DELETE", f"/moderation/blocked_terms?{q}&id={existing[t.lower()]}")[0] == 204
        elif t.lower() not in existing:
            st2, d2 = _call(s, "POST", f"/moderation/blocked_terms?{q}", {"text": t})
            ok += st2 == 200
            if st2 != 200:
                print(f"  not added {t!r} ({st2}): {d2}")
    print(f"blocked terms: {'removed' if a.off else 'added'} {ok}, already there {0 if a.off else len(existing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
