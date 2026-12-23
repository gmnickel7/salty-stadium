"""Fighters and the random matchup picker. The roster is a data file."""
from __future__ import annotations

import os
import random
from collections import deque
import tomllib
from dataclasses import dataclass, field


# Every fight, each stat of both fighters is rolled fresh from this one range of base stats, whoever the
# fighter is (owner, 2026-12-23), so nobody is always weak or always strong. At level 100 that is 179-359
# per stat. Max HP has its own range: 150-297 after HP_SCALE, so the best roll is twice the worst, like the
# other stats. The `stats` in roster.toml are no longer used in fights.
STAT_ROLL = (40, 130)
HP_ROLL = (15, 130)
STATS = ("hp", "atk", "def", "spa", "spd", "spe")

COOLDOWN = 5      # games before the same fighter can be picked again (game 1 -> earliest game 6)


@dataclass(frozen=True)
class Fighter:
    key: str
    name: str
    kind: str                     # "pokemon" or "custom"
    types: tuple[str, ...]
    stats: dict = field(default_factory=dict, hash=False, compare=False)   # hp atk def spa spd spe
    slot: int | None = None       # game species id this fighter uses (custom characters reuse retired slots)
    label: str | None = field(default=None, compare=False)  # in-game name (10 letters max); default: name
    gender: str | None = field(default=None, compare=False)   # "female": female sign in the HP box
    weight: float = field(default=1.0, compare=False)  # how often it's picked (roster.toml weight =; 1 = normal)

    @property
    def total(self) -> int:
        return sum(self.stats.values()) or 500


# The 17 Gen 2 types (the "???" type is left out).
TYPES = ("normal", "fighting", "flying", "poison", "ground", "rock", "bug", "ghost", "steel",
         "fire", "water", "grass", "electric", "psychic", "ice", "dragon", "dark")


# Moves that reliably do damage, by type (Gen 2). Left out on purpose: moves that only work in some
# cases (Counter, Mirror Coat, Bide, Dream Eater, Snore, Present), self-KO and one-hit KO moves, and
# Hidden Power (its type depends on the fighter). Every fighter gets at least one of these that can
# hit the other fighter's types, so a fight can't stall with neither side able to win.
DAMAGING = {
    "normal": ["Pound", "Double Slap", "Comet Punch", "Mega Punch", "Pay Day", "Scratch", "Vice Grip",
               "Razor Wind", "Cut", "Bind", "Slam", "Stomp", "Mega Kick", "Headbutt", "Horn Attack",
               "Fury Attack", "Tackle", "Body Slam", "Wrap", "Take Down", "Thrash", "Double-Edge",
               "Sonic Boom", "Strength", "Rage", "Egg Bomb", "Swift", "Skull Bash", "Spike Cannon",
               "Constrict", "Barrage", "Dizzy Punch", "Hyper Fang", "Tri Attack", "Super Fang", "Slash",
               "Hyper Beam", "Fury Swipes", "Flail", "False Swipe", "Return", "Frustration", "Rapid Spin",
               "Extreme Speed", "Quick Attack"],
    "fighting": ["Karate Chop", "Double Kick", "Jump Kick", "Rolling Kick", "Submission", "Low Kick",
                 "Seismic Toss", "Hi Jump Kick", "Triple Kick", "Reversal", "Mach Punch", "Dynamic Punch",
                 "Cross Chop", "Vital Throw", "Rock Smash"],
    "flying": ["Gust", "Wing Attack", "Fly", "Peck", "Drill Peck", "Sky Attack", "Aeroblast"],
    "poison": ["Poison Sting", "Acid", "Smog", "Sludge", "Sludge Bomb"],
    "ground": ["Earthquake", "Dig", "Bone Club", "Bonemerang", "Mud-Slap", "Bone Rush", "Magnitude"],
    "rock": ["Rock Throw", "Rock Slide", "Rollout", "Ancient Power"],
    "bug": ["Twineedle", "Pin Missile", "Leech Life", "Fury Cutter", "Megahorn"],
    "ghost": ["Lick", "Night Shade", "Shadow Ball"],
    "steel": ["Steel Wing", "Iron Tail", "Metal Claw"],
    "fire": ["Fire Punch", "Ember", "Flamethrower", "Fire Spin", "Fire Blast", "Flame Wheel", "Sacred Fire"],
    "water": ["Water Gun", "Hydro Pump", "Surf", "Bubble Beam", "Waterfall", "Clamp", "Bubble",
              "Crabhammer", "Octazooka", "Whirlpool"],
    "grass": ["Vine Whip", "Absorb", "Mega Drain", "Razor Leaf", "Solar Beam", "Petal Dance", "Giga Drain"],
    "electric": ["Thunder Punch", "Thunder Shock", "Thunderbolt", "Thunder", "Zap Cannon", "Spark"],
    "psychic": ["Confusion", "Psychic", "Psybeam", "Psywave", "Future Sight"],
    "ice": ["Ice Punch", "Ice Beam", "Blizzard", "Aurora Beam", "Powder Snow", "Icy Wind"],
    "dragon": ["Dragon Rage", "Twister", "Outrage", "Dragon Breath"],
    "dark": ["Bite", "Thief", "Faint Attack", "Pursuit", "Crunch", "Beat Up"],
}
MOVE_TYPE = {m: t for t, ms in DAMAGING.items() for m in ms}
# attack type -> defending types it can't touch at all (Gen 2)
IMMUNE = {"normal": {"ghost"}, "fighting": {"ghost"}, "ghost": {"normal"}, "ground": {"flying"},
          "electric": {"ground"}, "poison": {"steel"}, "psychic": {"dark"}}


# Base power (Gen 2) of each DAMAGING move, as damage it can be counted on for: multi-hit moves at
# their usual total, Flail/Reversal/Rollout/Fury Cutter/Rage/Beat Up at what they do from full HP,
# Return/Frustration/Magnitude/Psywave at their average. Fixed-damage moves (FIXED) ignore type matchups.
POWER = {
    "Pound": 40, "Double Slap": 45, "Comet Punch": 54, "Mega Punch": 80, "Pay Day": 40, "Scratch": 40,
    "Vice Grip": 55, "Razor Wind": 80, "Cut": 50, "Bind": 15, "Slam": 80, "Stomp": 65, "Mega Kick": 120,
    "Headbutt": 70, "Horn Attack": 65, "Fury Attack": 45, "Tackle": 35, "Body Slam": 85, "Wrap": 15,
    "Take Down": 90, "Thrash": 90, "Double-Edge": 120, "Strength": 80, "Rage": 20, "Egg Bomb": 100,
    "Swift": 60, "Skull Bash": 100, "Spike Cannon": 60, "Constrict": 10, "Barrage": 45, "Dizzy Punch": 70,
    "Hyper Fang": 80, "Tri Attack": 80, "Slash": 70, "Hyper Beam": 150, "Fury Swipes": 54, "Flail": 20,
    "False Swipe": 40, "Return": 70, "Frustration": 70, "Rapid Spin": 20, "Extreme Speed": 80,
    "Quick Attack": 40, "Karate Chop": 50, "Double Kick": 60, "Jump Kick": 70, "Rolling Kick": 60,
    "Submission": 80, "Low Kick": 50, "Hi Jump Kick": 85, "Triple Kick": 40, "Reversal": 20,
    "Mach Punch": 40, "Dynamic Punch": 100, "Cross Chop": 100, "Vital Throw": 70, "Rock Smash": 20,
    "Gust": 40, "Wing Attack": 60, "Fly": 70, "Peck": 35, "Drill Peck": 80, "Sky Attack": 140,
    "Aeroblast": 100, "Poison Sting": 15, "Acid": 40, "Smog": 20, "Sludge": 65, "Sludge Bomb": 90,
    "Earthquake": 100, "Dig": 60, "Bone Club": 65, "Bonemerang": 100, "Mud-Slap": 20, "Bone Rush": 75,
    "Magnitude": 71, "Rock Throw": 50, "Rock Slide": 75, "Rollout": 30, "Ancient Power": 60,
    "Twineedle": 50, "Pin Missile": 42, "Leech Life": 20, "Fury Cutter": 10, "Megahorn": 120, "Lick": 20,
    "Shadow Ball": 80, "Steel Wing": 70, "Iron Tail": 100, "Metal Claw": 50, "Fire Punch": 75, "Ember": 40,
    "Flamethrower": 95, "Fire Spin": 15, "Fire Blast": 120, "Flame Wheel": 60, "Sacred Fire": 100,
    "Water Gun": 40, "Hydro Pump": 120, "Surf": 95, "Bubble Beam": 65, "Waterfall": 80, "Clamp": 35,
    "Bubble": 20, "Crabhammer": 90, "Octazooka": 65, "Whirlpool": 15, "Vine Whip": 35, "Absorb": 20,
    "Mega Drain": 40, "Razor Leaf": 55, "Solar Beam": 120, "Petal Dance": 70, "Giga Drain": 60,
    "Thunder Punch": 75, "Thunder Shock": 40, "Thunderbolt": 95, "Thunder": 120, "Zap Cannon": 100,
    "Spark": 65, "Confusion": 50, "Psychic": 90, "Psybeam": 65, "Future Sight": 80, "Ice Punch": 75,
    "Ice Beam": 95, "Blizzard": 120, "Aurora Beam": 65, "Powder Snow": 40, "Icy Wind": 55, "Twister": 40,
    "Outrage": 90, "Dragon Breath": 60, "Bite": 60, "Thief": 40, "Faint Attack": 60, "Pursuit": 40,
    "Crunch": 80, "Beat Up": 10,
}
# Fixed damage at level 100 (type matchups don't change it; immunities still apply). Super Fang halves.
FIXED = {"Seismic Toss": 100, "Night Shade": 100, "Psywave": 75, "Dragon Rage": 40, "Sonic Boom": 20,
         "Super Fang": 50}
# Gen 2 type chart: attack type -> {defending type: multiplier} for the matchups that aren't 1x.
CHART = {
    "normal": {"rock": .5, "steel": .5, "ghost": 0},
    "fighting": {"normal": 2, "rock": 2, "steel": 2, "ice": 2, "dark": 2, "flying": .5, "poison": .5,
                 "bug": .5, "psychic": .5, "ghost": 0},
    "flying": {"fighting": 2, "bug": 2, "grass": 2, "rock": .5, "steel": .5, "electric": .5},
    "poison": {"grass": 2, "poison": .5, "ground": .5, "rock": .5, "ghost": .5, "steel": 0},
    "ground": {"poison": 2, "rock": 2, "steel": 2, "fire": 2, "electric": 2, "bug": .5, "grass": .5,
               "flying": 0},
    "rock": {"flying": 2, "bug": 2, "fire": 2, "ice": 2, "fighting": .5, "ground": .5, "steel": .5},
    "bug": {"grass": 2, "psychic": 2, "dark": 2, "fighting": .5, "flying": .5, "poison": .5, "ghost": .5,
            "steel": .5, "fire": .5},
    "ghost": {"ghost": 2, "psychic": 2, "dark": .5, "steel": .5, "normal": 0},
    "steel": {"rock": 2, "ice": 2, "steel": .5, "fire": .5, "water": .5, "electric": .5},
    "fire": {"bug": 2, "steel": 2, "grass": 2, "ice": 2, "rock": .5, "fire": .5, "water": .5, "dragon": .5},
    "water": {"ground": 2, "rock": 2, "fire": 2, "water": .5, "grass": .5, "dragon": .5},
    "grass": {"ground": 2, "rock": 2, "water": 2, "flying": .5, "poison": .5, "bug": .5, "steel": .5,
              "fire": .5, "grass": .5, "dragon": .5},
    "electric": {"flying": 2, "water": 2, "grass": .5, "electric": .5, "dragon": .5, "ground": 0},
    "psychic": {"fighting": 2, "poison": 2, "psychic": .5, "steel": .5, "dark": 0},
    "ice": {"flying": 2, "ground": 2, "grass": 2, "dragon": 2, "steel": .5, "fire": .5, "water": .5, "ice": .5},
    "dragon": {"dragon": 2, "steel": .5},
    "dark": {"ghost": 2, "psychic": 2, "fighting": .5, "dark": .5, "steel": .5},
}
# A fighter must have at least one move worth this much against its foe (power x type multiplier,
# or fixed damage), so a fight can't drag on with nobody able to land a real hit (2026-12-21 stalls:
# Smog into a Double Team Moltres, sleep wars with only resisted attacks).
REAL_HIT = 60


def hit_power(move: str, defender_types) -> float:
    """What the move is worth against these types: 0 if it can't hurt them at all."""
    t = MOVE_TYPE.get(move)
    if t is None or IMMUNE.get(t, set()) & set(defender_types):
        return 0.0
    if move in FIXED:
        return float(FIXED[move])
    mult = 1.0
    for d in defender_types:
        mult *= CHART.get(t, {}).get(d, 1)
    return POWER.get(move, 0) * mult


def can_hurt(move: str, defender_types) -> bool:
    t = MOVE_TYPE.get(move)
    return t is not None and not (IMMUNE.get(t, set()) & set(defender_types))


@dataclass
class Corner:
    fighter: Fighter
    moves: list[str]
    types: list[str] | None = None      # this fight's types; None = the fighter's own
    stats: dict | None = field(default=None, repr=False)   # this fight's base stats; None = the fighter's own

    def __post_init__(self):
        if self.types is None:
            self.types = list(self.fighter.types)
        if self.stats is None:
            self.stats = dict(self.fighter.stats)

    @property
    def max_hp(self) -> int:
        """Max HP in the fight, the same number the game shows."""
        from .game.fighters import fight_stats
        return fight_stats(self.stats)["hp"]

    def describe(self) -> dict:
        """What the overlay and the match record get. Of the stats, only max HP: the rest stay hidden."""
        return {"key": self.fighter.key, "name": self.fighter.name, "kind": self.fighter.kind,
                "types": list(self.types), "moves": self.moves, "hp": self.max_hp}


FORCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "force_fighter")


def forced_fighter(path: str = FORCE_FILE) -> str | None:
    """Fighter key in runs/force_fighter, if any: it fights every match until it wins (then the file goes)."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


class Roster:
    def __init__(self, path: str, rng: random.Random | None = None):
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        self.moves: list[str] = data["moves"]["allowed"]
        # Pick weight per move (default 1). Lower = rarer, e.g. Explosion, which ends a fight at once.
        self.move_weight: dict[str, float] = {m: float(w) for m, w in data["moves"].get("weight", {}).items()}
        # Moves that only come with a partner (Dream Eater needs a sleep move): move -> partner moves.
        self.move_needs: dict[str, list[str]] = {m: list(v) for m, v in data["moves"].get("needs", {}).items()}
        self.fighters: list[Fighter] = [
            Fighter(f["key"], f["name"], f.get("kind", "pokemon"), tuple(f.get("types", [])),
                    f.get("stats", {}), f.get("slot"), f.get("label"), f.get("gender"),
                    float(f.get("weight", 1.0)))
            for f in data["fighter"] if f.get("enabled", True)]
        if len(self.fighters) < 2:
            raise ValueError("roster needs at least two enabled fighters")
        self.rng = rng or random.Random()
        self.allow_force = False                # live runs only: honour runs/force_fighter
        # Cooldown: a fighter in game N can't appear again until game N + COOLDOWN (either side).
        self.recent: deque[tuple[str, str]] = deque(maxlen=COOLDOWN - 1)

    def missing_parts(self, data_dir: str) -> dict[str, list[str]]:
        """Per fighter, the parts it still lacks (the owner: no fighter goes live half-made).
        Every fighter needs its overlay cut-out and both "X versus Y" name clips; a custom fighter
        also needs its entry in characters.yaml with a call-out voice (and that voice file)."""
        import os
        import re
        try:
            with open(os.path.join(data_dir, "characters.yaml"), encoding="utf-8") as f:
                yaml_text = f.read()
        except OSError:
            yaml_text = ""
        out = {}
        for f in self.fighters:
            miss = []
            if not os.path.isfile(os.path.join(data_dir, "models", f"{f.key}.png")):
                miss.append("overlay picture")
            names = os.path.join(data_dir, "voices", "names")
            for end in ("", "_end"):
                if not any(os.path.isfile(os.path.join(d, f"{f.key}{end}.wav"))
                           for d in (names, os.path.join(names, "stock"))):
                    miss.append(f"name clip{end or ''}")
            if f.kind == "custom":
                m = re.search(r'(?m)^\s*- \{name: "?%s"?,.*$' % re.escape(f.label or ""), yaml_text) if f.label else None
                if not m or f"slot: {f.slot}," not in m.group(0):
                    miss.append("game entry")
                else:
                    v = re.search(r'voice: "?([^",}]+)', m.group(0))
                    if not v or not os.path.isfile(os.path.join(data_dir, v.group(1))):
                        miss.append("call-out voice")
            if miss:
                out[f.key] = miss
        return out

    def keep_complete(self, data_dir: str) -> dict[str, list[str]]:
        """Take fighters with missing parts out of the pool; returns what was left out and why."""
        miss = self.missing_parts(data_dir)
        keep = [f for f in self.fighters if f.key not in miss]
        if len(keep) >= 2:
            self.fighters = keep
        return miss

    def remember(self, games):
        """Seed the cooldown with earlier games, oldest first: [(red_key, blue_key), ...]."""
        for g in games:
            self.recent.append(tuple(g))

    def find(self, key: str) -> Fighter | None:
        return next((f for f in self.fighters if f.key == key), None)

    def pick(self, pair: tuple[str, str] | None = None) -> tuple[Corner, Corner]:
        """Two different fighters, neither seen in the last COOLDOWN - 1 games, each with four random moves.
        pair: these two fighters (keys) instead, on random sides, whatever the cooldown says."""
        if pair:
            a, b = self.find(pair[0]), self.find(pair[1])
            if a and b and a is not b:
                if self.rng.random() < 0.5:
                    a, b = b, a
                self.recent.append((a.key, b.key))
                return self._pair(a, b)
        used = {k for g in self.recent for k in g}
        forced = self.allow_force and next((f for f in self.fighters if f.key == forced_fighter()), None)
        if forced:                              # runs/force_fighter: this fighter in every fight until it wins
            rest = [f for f in self.fighters if f.key not in used and f is not forced] or \
                   [f for f in self.fighters if f is not forced]
            other = self.rng.choice(rest)
            a, b = (forced, other) if self.rng.random() < 0.5 else (other, forced)
            self.recent.append((a.key, b.key))
            return self._pair(a, b)
        pool = [f for f in self.fighters if f.key not in used]
        if len(pool) < 2:                       # tiny roster: fall back to anyone not in the last game
            last = set(self.recent[-1]) if self.recent else set()
            pool = [f for f in self.fighters if f.key not in last] or self.fighters
            if len(pool) < 2:
                pool = self.fighters
        a, b = self.weighted_two(pool)
        self.recent.append((a.key, b.key))
        return self._pair(a, b)

    def weighted_two(self, pool: list[Fighter]) -> tuple[Fighter, Fighter]:
        """Two different fighters, each as likely as its weight (the owner: a few favourites a little
        more often); with every weight 1 this is a plain random pair."""
        a = self.rng.choices(pool, weights=[max(f.weight, 0.0) or 1e-9 for f in pool])[0]
        rest = [f for f in pool if f is not a]
        b = self.rng.choices(rest, weights=[max(f.weight, 0.0) or 1e-9 for f in rest])[0]
        return (a, b) if self.rng.random() < 0.5 else (b, a)

    def _pair(self, a: Fighter, b: Fighter) -> tuple[Corner, Corner]:
        ca, cb = self._corner(a), self._corner(b)
        self.ensure_damage(ca, cb.types)
        self.ensure_damage(cb, ca.types)
        return ca, cb

    def ensure_damage(self, c: Corner, foe_types) -> None:
        """Give c at least one move that lands a real hit on a fighter of foe_types (hit_power >= REAL_HIT);
        if it has none, the weakest move it can spare is swapped for one that does."""
        if any(hit_power(m, foe_types) >= REAL_HIT for m in c.moves):
            return
        choices = [m for m in self.moves if hit_power(m, foe_types) >= REAL_HIT and m not in c.moves]
        if not choices:
            return
        keep = self._paired(c.moves)          # never break a Dream Eater + sleep move pair
        free = [i for i, m in enumerate(c.moves) if m not in keep] or \
            [i for i, m in enumerate(c.moves) if m in self.move_needs]   # all paired: drop a whole need, keep its partner
        weakest = min(hit_power(c.moves[i], foe_types) for i in free)
        free = [i for i in free if hit_power(c.moves[i], foe_types) == weakest]
        c.moves[self.rng.choice(free)] = self.rng.choice(choices)

    def _corner(self, f: Fighter) -> Corner:
        """Four random moves and random stats; a custom fighter also gets one or two random types, new every fight."""
        types = None
        if f.kind == "custom":
            types = self.rng.sample(TYPES, self.rng.choice((1, 2)))
        return Corner(f, self.pick_moves(), types, {k: self.rng.randint(*(HP_ROLL if k == "hp" else STAT_ROLL)) for k in STATS})

    def pick_moves(self, n: int = 4) -> list[str]:
        """n different moves, each move as likely as its weight (weighted sampling without replacement)."""
        w = self.move_weight
        keyed = [(self.rng.random() ** (1.0 / w.get(m, 1.0)) if w.get(m, 1.0) > 0 else -1.0, m) for m in self.moves]
        keyed.sort(reverse=True)
        moves = [m for _, m in keyed[:n]]
        for m in list(moves):                 # a move that needs a partner brings one along
            need = self.move_needs.get(m)
            if not need or m not in moves or any(p in moves for p in need):
                continue
            free = [i for i, x in enumerate(moves) if x != m and x not in self._paired(moves)]
            if not free:
                moves.remove(m)
                moves.append(self.rng.choice([x for x in self.moves if x not in moves and x not in self.move_needs]))
                continue
            moves[self.rng.choice(free)] = self.rng.choice([p for p in need if p not in moves])
        return moves

    def _paired(self, moves: list[str]) -> set[str]:
        """Moves in this set that belong to a satisfied pair (a move with needs, and its partners)."""
        out = set()
        for m in moves:
            need = self.move_needs.get(m)
            if need and any(p in moves for p in need):
                out.add(m)
                out.update(p for p in need if p in moves)
        return out
