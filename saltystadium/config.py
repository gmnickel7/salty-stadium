"""Settings loaded from a TOML file. Every tunable lives here, not in code."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# Twitch tokens live outside the project folder, so they can never be committed.
LOCAL_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".config") / "SaltyStadium"


@dataclass
class Timing:
    bet_window_s: float = 40.0      # how long bets stay open
    bet_grace_s: float = 6.0        # bets still accepted this long after the shown countdown ends
    victory_s: float = 16.0         # after a fight: the victory screen shows this long before bets open
    fight_timeout_s: float = 600.0  # abort and refund a fight that runs longer
    heartbeat_stall_s: float = 10.0 # game considered hung after this
    poll_interval_s: float = 0.25   # how often the director polls the game
    turn_cap: int = 50              # game ends a fight after this many turns
    time_scale: float = 1.0         # 1.0 is real time; 0.001 runs 1000x faster


@dataclass
class Economy:
    starting_credits: int = 1000
    house_stake: int = 100          # the house bets this on EACH side of every market that has bets.
                                    # A lone winner staking 100 wins +50; a 1-credit bet wins nothing.
                                    # The house can lose at most this much per match, however many accounts bet.
    double_house_chance: float = 0.1   # chance that a fight is a house bonus bet: the house's credits paid to
                                    # the winning side are multiplied. Rolled when bets open. 0 = never.
    house_bonus_multiplier: int = 3 # on a bonus fight the house's credits count this many times (the owner,
                                    # 2026-12-22: triple, the double was underwhelming). 2 = the old double.
    unopposed_bonus: int = 0        # legacy flat bonus for unopposed winners; 0 = off (farmable, see design doc)
    min_bet: int = 1
    max_bet: int = 0                # 0 means no cap
    topup_enabled: bool = True
    topup_below: int = 1            # a balance under this after settlement...
    topup_to: int = 250             # ...is raised to this (pity credits)
    watch_award: int = 5            # credits for every full period a viewer is in chat (from the chatter list)
    watch_award_every_s: float = 300.0   # 5 credits every 5 minutes (the owner, 2026-12-20)
    daily_reward: int = 100         # once per viewer per Pacific day, on their first chat message (0 = off)
    topup_every_matches: int = 10   # at most one top-up per account per this many matches (about half an hour)


@dataclass
class Chat:
    send_limit: int = 100           # Twitch moderator bot: 100 messages...
    send_window_s: float = 30.0     # ...per 30 seconds
    balance_batch_s: float = 3.0    # !balance / !bal replies are merged into one message this often
    max_message_len: int = 480
    move_limit: int = 3             # !move: at most this many answers for the whole chat...
    move_window_s: float = 15.0     # ...per this many seconds; more asks get no answer
    move_user_cooldown_s: float = 5.0    # !move: one answer per viewer this often
    move_repeat_s: float = 20.0     # !move: the same move is not explained again this soon
    announce: bool = True           # one chat line at open and one at settle
    countdown: tuple = (15, 10, 5)  # "N seconds left to bet!" at these points of the bet window
    art_chance: float = 0.0
    skip_prompt_every_s: float = 120.0  # fights with no viewer bets: "type 1 to skip" this often (0 = off; the owner: every 2 min)
    skip_first_after_s: float = 10.0    # ... first one this long into the fight
    follow_every_s: float = 1200.0  # a polite "please follow" on the first result after this long (0 = never)
    follow_text: str = ("Enjoying the fights? If you are, please consider following the channel. "
                        "It really helps, thank you!")         # chance that a result announcement is followed by a Pokemon chat-art picture
    art_on_open: bool = True        # post a chat-art picture + "Place your bets!" every time bets open
    art_path: str = ""              # pictures file; default data/chat_art.txt (tools/chat_art.py)


@dataclass
class Health:
    audit_every_matches: int = 100  # full ledger audit against the database
    restart_alert_window_s: float = 600.0
    timeout_alert_count: int = 3
    timeout_alert_window_s: float = 3600.0


@dataclass
class Gateway:
    """Chat input limits (rewards and security design) and the private-mode allowlist."""
    max_command_len: int = 100
    user_limit: int = 5             # commands per user...
    user_window_s: float = 10.0     # ...per this many seconds; extra lines are dropped
    dedupe_window_s: float = 600.0  # Twitch message ids remembered this long
    dedupe_max: int = 200_000
    inbox_max: int = 20_000         # when full, the oldest line is dropped
    commands_only: bool = True      # lines not starting with "!" never reach the director
    allowlist: list = field(default_factory=lambda: ["viewer*"])  # private mode: "id:123", "login", "prefix*"
    admin_ids: list = field(default_factory=list)                 # Twitch user ids allowed admin commands
    private_post: bool = False      # private mode: post bot messages to Twitch (off: keep them local)
    twitch_enabled: bool = False    # must be switched on by hand; nothing connects to Twitch otherwise
    secrets_path: str = str(LOCAL_DIR / "twitch_secrets.json")
    eventsub_url: str = "wss://eventsub.wss.twitch.tv/ws?keepalive_timeout_seconds=30"
    helix_url: str = "https://api.twitch.tv/helix"
    token_url: str = "https://id.twitch.tv/oauth2/token"
    reconnect_max_s: float = 60.0
    presence_poll_s: float = 60.0   # Twitch: list who is in chat this often and give newcomers their
                                    # starting credits (needs moderator:read:chatters; 0 = off)


@dataclass
class Overlay:
    host: str = "127.0.0.1"         # localhost only; the server refuses any other address
    port: int = 8377
    push_interval_s: float = 0.25
    ticker_size: int = 12
    panel: bool = True              # /panel: local test chat (never in live mode)


@dataclass
class Alerts:
    log_path: str = "alerts.jsonl"
    cooldown_s: float = 900.0       # the same alert repeats at most this often (with a count)
    min_level: str = "warn"         # info | warn | error | critical


@dataclass
class Audio:
    # Game sound level in percent. It is the emulator's own output, so it sets both your speakers
    # and what the stream carries: 1 for testing at home, 100 for the live stream.
    volume_pct: int = 1
    # Windows: play the game on this output device only (a name such as "SPDIF"), so it is silent
    # on your speakers; OBS captures the game per app, so the stream still has its sound. "" = default.
    output_device: str = ""


@dataclass
class Watchdog:
    status_path: str = "status.json"
    status_every_s: float = 2.0
    check_every_s: float = 5.0
    stale_s: float = 30.0           # director status older than this: restart it
    restart_backoff_s: list = field(default_factory=lambda: [1, 5, 15, 60, 300])
    restarts_alert: int = 2         # this many restarts inside restart_window_s alerts
    restart_window_s: float = 600.0
    chat_down_alert_s: float = 60.0
    no_settle_alert_s: float = 900.0
    disk_free_min_pct: float = 5.0
    mem_free_min_pct: float = 10.0
    load_per_core_max: float = 3.0
    daily_summary_hour_utc: int = 14


@dataclass
class Settings:
    mode: str = "simulation"        # simulation | private | live
    db_path: str = "saltystadium.db"
    roster_path: str = str(DATA_DIR / "roster.toml")
    markets: list = field(default_factory=lambda: ["winner"])
    seed: int | None = None
    timing: Timing = field(default_factory=Timing)
    economy: Economy = field(default_factory=Economy)
    chat: Chat = field(default_factory=Chat)
    health: Health = field(default_factory=Health)
    gateway: Gateway = field(default_factory=Gateway)
    overlay: Overlay = field(default_factory=Overlay)
    alerts: Alerts = field(default_factory=Alerts)
    watchdog: Watchdog = field(default_factory=Watchdog)
    audio: Audio = field(default_factory=Audio)


def _fill(obj, data: dict):
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown setting: {key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _fill(current, value)
        else:
            setattr(obj, key, value)
    return obj


def load(path: str | Path | None = None, **overrides) -> Settings:
    settings = Settings()
    if path:
        with open(path, "rb") as fh:
            _fill(settings, tomllib.load(fh))
    for dotted, value in overrides.items():
        target = settings
        parts = dotted.split("__")
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)
    if settings.mode not in ("simulation", "private", "live"):
        raise ValueError(f"bad mode {settings.mode!r}")
    return settings
