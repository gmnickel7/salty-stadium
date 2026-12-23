# Real game host (Phase 3)

Pokémon Stadium 2 (USA) running in mupen64plus (headless on Linux, in a window on Windows), behind the same
`GameHost` interface as the simulated game. The director, betting and ledger
code do not change.

No ROM bytes live here. `rombuild.py` reads your ROM and writes a new one;
`hooks/*.json` hold only (address, expected original word, replacement) and the
builder refuses to run if any expected word does not match.

## Setup (Ubuntu 24.04, no GPU needed for testing)

```
sudo apt-get install libmupen64plus2 libmupen64plus-dev mupen64plus-video-arachnoid \
     mupen64plus-rsp-hle mupen64plus-data xvfb xauth gcc
pip install numpy pillow pyyaml crunch64
export PYTHONPATH=/path/to/saltystadium
python -m saltystadium.game prepare BASEROM.z64 --out gamedata    # ~3 min: ROM + ready savestate
python -m saltystadium.game fight mewtwo lugia --out gamedata     # one real 1v1, prints the winner
python -m saltystadium.game run --matches 3 --out gamedata        # director + simulated viewers on the real game
```

`gamedata/` holds the built ROM and savestates. Never commit or share it.

Colour characters: `python rombuild.py BASEROM out.z64 --characters /path/characters.yaml`
applies the 50 recolours (models, palettes, face frames, icons, names) before the
code hooks. `retarget_state.py` points the ready savestate at a rebuilt ROM.

Characters can take another species' body (`base:`), which moves that species' model, icon,
pose bank (resource 7), battle motions (0), shiny set (14) and size row (10) to the slot; the
model's descriptor and selector are relabelled to the slot. Data only, no code hooks. A `look:`
paints several colours by the donor's colour groups (`chars/look.py`). `chars/refs.py` downloads
free-licence reference pictures (Wikimedia Commons) and finds their main colours.
`python -m saltystadium.game.showcase` builds the game and screenshots every character in a real
battle, five per sheet.

People (`human:` on a character whose `base:` is Machoke) get a low-poly body of their own
(`chars/human.py`, `chars/body.py`), a head from their photos (`chars/paint.py`) and human
animations. `chars/motion.py` reads and writes the pose banks (resource 7: seven clips per
battler, every joint sampled each frame); `chars/humanmotion.py` re-makes Machoke's clips for a
person: an upright stance instead of the wrestler crouch, the donor's own motion blended in
where a limb acts, hips corrected so the feet keep the floor. Clip order, kinds and lengths are
kept, so the battle scripts stay in step. The species size row (resource 10) is indexed from
species 1 at row 0. The game holds Magneton's slot in the air by itself; a person on that slot
gets a copy of the clips lowered by the same height (`humanmotion.LIFTED`).

## How a fight runs

1. `prepare` builds the ROM (with the colour characters from `data/characters.yaml`),
   boots straight into Free Battle and drives the menus once: 1P vs 2P, Anything
   Goes, Rental Only for both sides (1P's lead is Abra, 2P's is Ampharos), both team
   orders, then saves `ready.st` with both sides on "Is this OK?".
2. `load_fight` reloads `ready.st` (about a second) and overwrites every in-memory
   copy of the two lead rentals with our fighters (species, four moves and PP,
   level 100, max-DV stats, nickname).
3. `start_fight` presses A on both pads. When the game fills the team blocks, the
   worker finds them through static pointers, writes the fighters again and sets
   the five reserves to 0 HP so the fight is 1v1.
4. Each turn the worker presses A then a random C button on both pads, so both
   sides pick random moves. No computer AI is involved.
5. When either HP reaches 0 and the battle phase byte returns to 0, the worker
   reports the winner (both at 0 is a draw, which the director refunds).

The emulator runs in its own process (`worker.py`); a crash or hang only costs
a restart from `ready.st`.

## Addresses (confirmed on the USA ROM, 2026-12-19)

| What | Where |
|---|---|
| Team blocks | heap: pointer at 0x800D1B78 (1P) / 0x800D1B7C (2P) + 0x18; stock ROM 0x80145268 / 0x80145748; 0x58 bytes per entry. They move when a build changes anything loaded before them (the characters' name table moves them by -0x80), so never hard-code them |
| Entry layout | species +0, item +1, moves +2..5, stat exp +0x0C, DVs +0x16, PP +0x18..0x1B, level +0x1D, HP +0x26, max HP +0x28, atk/def/spe/spa/spd +0x2A..0x33, nickname +0x34 |
| Team blocks filled | when "Is this OK? Yes" is pressed, before the battle loads models |
| Battle menu bytes | heap word holding the two team pointers side by side, +0x55 (1P) and +0x6D (2P): 1 command menu, 2 move menu, 0x0B animating, 0x05 waiting for a switch, 0 outside battle (stock ROM 0x801DD105 / 0x801DD11D) |
| Game mode word | 0x8009DE94 (0x10 Free Battle) |
| Pads | 0x800CE060 + 0x28 per port; moves are on the C buttons |
| Not used | 0x800D263B (public "turn" address) never changed |

## Known limits

- Software video runs about 30 frames per second here, half of real time. The
  stream machine needs a GPU plugin (the arachnoid plugin also can't draw the
  move list or the portrait box; both are cosmetic).
- Fights take 1.5 to 3 minutes including the intro and the end-of-battle screens.
- Windows: the official mupen64plus 2.6.0 bundle is downloaded once (checksum
  pinned) and the game plays in a window with the glide64mk2 plugin. Not yet run
  on a real Windows PC.
- Max PP is taken from the Gen 2 move table (pret/pokecrystal), stored in
  `hooks/moves_gen2.json`; Stadium 2 uses the same move ids.
