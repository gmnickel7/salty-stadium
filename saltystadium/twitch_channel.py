"""Set the Twitch channel's category (and optionally title) with the bot's token.

  python -m saltystadium.twitch_channel --category "Pokemon Stadium 2" [--title "..."]

Needs the channel:manage:broadcast scope (the bot is the channel account; see twitch_auth.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

from . import config
from .twitch import load_secrets

API = "https://api.twitch.tv/helix"


def _call(s: dict, method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": "Bearer " + s["access_token"],
                                          "Client-Id": s["client_id"], "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m saltystadium.twitch_channel")
    p.add_argument("--settings")
    p.add_argument("--category", required=True)
    p.add_argument("--title")
    a = p.parse_args(argv)
    s = load_secrets(config.load(a.settings).gateway.secrets_path)
    st, data = _call(s, "GET", "/search/categories?" + urllib.parse.urlencode({"query": a.category, "first": 10}))
    if st != 200 or not data.get("data"):
        print(f"category search failed ({st}): {data}")
        return 1
    want = a.category.lower().replace("é", "e")
    games = data["data"]
    game = next((g for g in games if g["name"].lower().replace("é", "e") == want), games[0])
    body = {"game_id": game["id"]}
    if a.title:
        body["title"] = a.title
    st, data = _call(s, "PATCH", f"/channels?broadcaster_id={s['broadcaster_user_id']}", body)
    if st == 204:
        print(f"category set to {game['name']}" + (f", title {a.title!r}" if a.title else ""))
        return 0
    print(f"Twitch refused ({st}): {data}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
