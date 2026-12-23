"""Sign the chat bot in to Twitch (device sign-in, no password or client secret ever passes through here).

  python -m saltystadium.twitch_auth --channel saltystadium [--client-id ID]

1. Asks Twitch for a one-time code and prints the https://www.twitch.tv/activate link (it never opens
   a browser by itself: open the link in whichever browser or private window you use for Twitch).
2. The owner signs in there and approves the bot; this waits for that.
3. Saves the tokens, the bot's user id and the channel's user id to the secrets file
   (gateway.secrets_path, by default %LOCALAPPDATA%\\SaltyStadium\\twitch_secrets.json,
   outside the project folder so it can never be committed).

The Client ID comes from a Public app registered at https://dev.twitch.tv/console/apps. It is
asked for once (argument or a small window) and kept in the secrets file. Run again any time to
sign in afresh, e.g. after 30 days unused, when a Public app's refresh token runs out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse

from . import config
from .twitch import _urllib_http

SCOPES = ("user:read:chat user:write:chat user:bot moderator:read:chatters moderator:manage:banned_users "
          "channel:manage:broadcast user:edit moderator:manage:automod_settings moderator:manage:blocked_terms user:manage:whispers")
DEVICE_URL = "https://id.twitch.tv/oauth2/device"
TOKEN_URL = "https://id.twitch.tv/oauth2/token"
VALIDATE_URL = "https://id.twitch.tv/oauth2/validate"
FORM = {"Content-Type": "application/x-www-form-urlencoded"}


def _post(url: str, data: dict):
    return _urllib_http("POST", url, FORM, urllib.parse.urlencode(data).encode())


def ask_client_id() -> str:
    try:
        import tkinter as tk
        from tkinter import simpledialog
        root = tk.Tk()
        root.withdraw()
        v = simpledialog.askstring("Salty Stadium", "Twitch app Client ID\n(dev.twitch.tv/console/apps, Manage):",
                                   parent=root)
        root.destroy()
        return (v or "").strip()
    except Exception:
        return input("Twitch app Client ID: ").strip()


def save(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m saltystadium.twitch_auth")
    p.add_argument("--settings")
    p.add_argument("--channel", required=True, help="the channel login the bot reads and writes")
    p.add_argument("--client-id")
    a = p.parse_args(argv)
    settings = config.load(a.settings)
    path = settings.gateway.secrets_path
    old = {}
    if os.path.exists(path):
        with open(path) as fh:
            old = json.load(fh)
    client_id = a.client_id or old.get("client_id") or ask_client_id()
    if not client_id:
        print("No Client ID given; nothing changed.", flush=True)
        return 1

    status, dev = _post(DEVICE_URL, {"client_id": client_id, "scopes": SCOPES})
    if status != 200:
        print(f"Twitch refused the sign-in request ({status}): {dev.get('message', dev)}", flush=True)
        print("Check the Client ID and that the app's Client Type is Public.", flush=True)
        return 1
    url = dev["verification_uri"]
    print(f"Sign in as the bot account and approve:  {url}", flush=True)
    print(f"Code (already filled in by the link):    {dev['user_code']}", flush=True)

    end = time.time() + int(dev.get("expires_in", 1800))
    every = max(int(dev.get("interval", 5)), 1)
    tok = None
    while time.time() < end:
        time.sleep(every)
        status, data = _post(TOKEN_URL, {"client_id": client_id, "scopes": SCOPES, "device_code": dev["device_code"],
                                         "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
        if status == 200:
            tok = data
            break
        msg = str(data.get("message", ""))
        if "pending" in msg:
            continue
        if "slow_down" in msg:
            every += 5
            continue
        print(f"Sign-in failed ({status}): {msg or data}", flush=True)
        return 1
    if not tok:
        print("The code expired before it was approved; run this again.", flush=True)
        return 1

    status, me = _urllib_http("GET", VALIDATE_URL, {"Authorization": f"OAuth {tok['access_token']}"}, None)
    if status != 200:
        print(f"Token check failed ({status})", flush=True)
        return 1
    h = {"Client-Id": client_id, "Authorization": f"Bearer {tok['access_token']}"}
    status, users = _urllib_http("GET", settings.gateway.helix_url.rstrip("/") + "/users?login="
                                 + urllib.parse.quote(a.channel.lower()), h, None)
    chan = (users.get("data") or [None])[0] if status == 200 else None
    if not chan:
        print(f"Channel {a.channel!r} not found on Twitch ({status})", flush=True)
        return 1
    save(path, {"client_id": client_id, "access_token": tok["access_token"],
                "refresh_token": tok.get("refresh_token", ""), "bot_user_id": str(me["user_id"]),
                "bot_login": me.get("login", ""), "broadcaster_user_id": str(chan["id"]),
                "broadcaster_login": chan["login"]})
    print(f"Signed in: the bot is {me.get('login')} in channel {chan['login']}. Tokens saved on this PC only.",
          flush=True)
    missing = set(SCOPES.split()) - set(me.get("scopes", []))
    if missing:
        print(f"WARNING: token is missing scopes {sorted(missing)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
