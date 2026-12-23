<p align="center"><img src="docs/images/banner.png" alt="Salty Stadium" width="720"></p>

# Salty Stadium

> **Source-available, view-only.** You may read this code. You may not run, host, copy or
> modify it (see [LICENSE](LICENSE)). It also refuses to start without the owner's private
> `owner.key`, and it ships with no game ROM, saves or Twitch credentials.

Salty Stadium is an automated fighting stream that runs 24 hours a day on
[Twitch](https://www.twitch.tv/saltystadium). Two fighters meet in Pokémon Stadium 2, chat bets
free credits on the result, and the match plays out on its own. There is no host and no one at the
controls. Both sides pick their moves at random.

The roster is more than 175 fighters: public figures from today and from history, rebuilt as
low-poly characters in the game's own style, alongside the legendary Pokémon.

<p align="center"><img src="docs/images/next-fight-2026-12-22.jpg" alt="The next-fight screen: both fighters, their types and moves, and the betting countdown"></p>

## How a match works

1. **Next fight.** Two fighters are drawn, each with four random moves and a random arena. Their
   stats are rolled fresh for every fight, and the screen shows each one's max HP. Betting is open for
   40 seconds.
2. **The fight.** The match runs in the real game. The overlay shows health, the most recent moves,
   how chat's bets are split, and the payout on each side.
3. **The result.** Winning bets are paid, the winner gets a victory screen and victory music,
   and the next match starts a few moments later.

<p align="center"><img src="docs/images/battle.jpg" alt="A fight in progress, with fighter cards, recent moves and bet odds around the game picture"></p>

## Betting

Each match is Blue against Green.

| Command | What it does |
|---|---|
| `!b 100` | Bet 100 on Blue |
| `!g 100` | Bet 100 on Green |
| `!tie 100` | Bet on a double KO |
| `!bal` | Your credits |
| `!top` | The leaderboard |
| `!move name` | What a move does |

Amounts can be a number, `all`, a percentage such as `25%`, or shorthand such as `1.5k`. You can
add to a bet, but bets can't be cancelled or switched. The less popular side pays more.

A fight that reaches 20 turns goes to the fighter with more HP left. A double KO, or exactly equal
HP at the turn limit, is a tie: `!tie` bets win, and if nobody bet on a tie, every bet is refunded.
If a fight stalls or something goes wrong, every bet is refunded. If nobody has bet on a fight,
anyone can type `1` to skip it.

Everyone starts with 1,000 credits and earns more by watching and by checking in each day. Run out
and your balance is topped back up. Now and then a fight is a bonus round, where the house's share
of the winnings counts three times over.

<p align="center"><img src="docs/images/victory-2026-12-22.jpg" alt="The victory screen showing the winning fighter"></p>

## The fighters

Every custom fighter gets a body, a face, a portrait, idle animations and an announcer call-out,
and each one is checked for likeness before it goes on stream. A fighter only joins the rotation
once every part is finished.

<p align="center"><img src="docs/images/fighters-2026-12-22.jpg" alt="Some of the fighters"></p>

## Under the hood

- The game runs in an emulator. A patched copy of the game, built from the owner's own ROM, boots
  straight into a one-on-one battle; the host writes both fighters into memory, presses the
  buttons for both sides and reads the winner.
- Credits live in a double-entry ledger that is checked after every match. If the books ever
  disagree, betting stops until they are fixed.
- The overlay is a local web page shown in OBS on top of the game window.
- A watchdog keeps everything running and restarts anything that stops.

Python 3.11+. The details of the game side are in
[saltystadium/game/README.md](saltystadium/game/README.md).

| Folder | What's in it |
|---|---|
| `saltystadium/` | Betting, ledger, match director, chat, overlay, streaming and the watchdog |
| `saltystadium/game/` | The emulator host, the game builder and the fighter pipeline |
| `saltystadium/web/` | The overlay pages |
| `data/` | The roster, fighter definitions, music labels and announcer lines |
| `launcher/` | A one-click launcher for Windows |
| `tests/` | Automated tests |

## Not in this repository

The game ROM and anything built from it, save files, settings, the owner key, Twitch credentials
and stream key, the fighters' reference photos, skins, cut-outs and voice clips, the Pokémon animations, the scripts
and tools that only the owner uses, and run output.

## Legal

**Parody.** Salty Stadium is a parody fan project. It is not affiliated with, sponsored or endorsed
by Nintendo, Game Freak, Creatures Inc., The Pokémon Company, or any person depicted.

**Likenesses.** Real people appear as parody characters. Nothing shown is a statement by or about
them. Anyone depicted can request removal by whispering **saltystadium** on Twitch.

**Not gambling.** Credits are free and have no cash value. They can't be bought, sold, traded,
redeemed or exchanged for prizes. Tips, Bits and subscriptions never give credits.

**Trademarks.** All trademarks and copyrights belong to their respective owners. Some art and audio
are AI-assisted.

**License.** Source-available and view-only, not open source. See [LICENSE](LICENSE) for the full
terms.
