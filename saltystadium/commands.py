"""Chat command parser. Pure functions, no I/O.

  !bet blue 100   !bet green all   !bet blue 25%   !bet blue 1.5k
  !b 100   !g all   !tie 100              (short forms for the winner market; tie = double KO)
  !bet turns over 200                     (any enabled market: !bet <market> <selection> <amount>)
  !unbet [market]   !balance / !bal   !top   !move <move name>
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    kind: str                       # bet | unbet | balance | top | move (name in selection)
    market: str | None = None
    selection: str | None = None
    amount: tuple[str, float] | None = None   # ("abs", n) | ("pct", n) | ("all", 0)


_AMOUNT = re.compile(r"^(\d+(?:\.\d+)?)(k|%)?$")


def parse_amount(tok: str) -> tuple[str, float] | None:
    tok = tok.lower().replace(",", "")
    if tok in ("all", "allin", "max"):
        return ("all", 0)
    m = _AMOUNT.match(tok)
    if not m:
        return None
    n = float(m.group(1))
    if m.group(2) == "%":
        return ("pct", n) if 0 < n <= 100 else None
    if m.group(2) == "k":
        n *= 1000
    return ("abs", int(n)) if n >= 1 else None


def resolve_amount(spec: tuple[str, float], available: int) -> int:
    kind, n = spec
    if kind == "all":
        return available
    if kind == "pct":
        return int(available * n // 100)
    return int(n)


# Characters chat apps add without the viewer seeing them: control and format characters (zero-width
# space/joiners, BOM, the tag characters Chatterino adds) and combining marks such as U+034F, which 7TV
# and others append to get past Twitch's "identical message" block. 2026-12-22: two bets were lost to it.
_INVISIBLE = {"Cc", "Cf", "Co", "Cs", "Cn", "Mn", "Me"}


def normalize(text: str) -> str:
    """The command as the viewer sees it: invisible characters gone, look-alike forms folded
    (full-width letters and digits), any kind of space made one plain space."""
    if not text:
        return ""
    if not (text.isascii() and text.isprintable()):
        text = unicodedata.normalize("NFKD", text)
        text = "".join(" " if ch.isspace() else ch for ch in text
                       if ch.isspace() or unicodedata.category(ch) not in _INVISIBLE)
        text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def looks_like_bet(text: str, markets: dict) -> bool:
    """A line that starts like a bet (!b, !g, !tie, !bet ...), parsed or not."""
    t = normalize(text).lower()
    if not t.startswith("!"):
        return False
    head = t[1:].split(" ", 1)[0]
    winner = markets.get("winner")
    return head == "bet" or bool(winner and head in winner.aliases)


def parse(text: str, markets: dict) -> Command | None:
    """Return a Command, or None for anything that is not a valid command."""
    text = normalize(text)
    if not text or text[0] != "!":
        return None
    words = text[1:].lower().split()
    if not words:
        return None
    head, args = words[0], words[1:]
    if head in ("balance", "bal", "credits"):
        return Command("balance")
    if head in ("top", "leaderboard"):
        return Command("top")
    if head == "move":
        return Command("move", selection=" ".join(args)) if args else None
    if head in ("unbet", "cancel"):
        market = args[0] if args and args[0] in markets else ("winner" if "winner" in markets else None)
        return Command("unbet", market=market)
    winner = markets.get("winner")
    if winner and head in winner.aliases and len(args) == 1:          # !b 100
        amt = parse_amount(args[0])
        return Command("bet", "winner", winner.aliases[head], amt) if amt else None
    if head != "bet" or len(args) < 2:
        return None
    if args[0] in markets and len(args) == 3:                          # !bet turns over 100
        market = markets[args[0]]
        sel, amt_tok = args[1], args[2]
    elif winner and len(args) == 2:                                    # !bet blue 100
        market, sel, amt_tok = winner, args[0], args[1]
    else:
        return None
    selection = market.aliases.get(sel)
    amt = parse_amount(amt_tok)
    if selection is None or amt is None:
        return None
    return Command("bet", market.key, selection, amt)
