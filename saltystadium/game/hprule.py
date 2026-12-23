"""Who wins a fight that ends on the turn limit (or after turns with no damage).
the owner, 2026-12-22: the fighter with more actual HP left wins, not the higher share of max HP.
Exactly equal HP is a tie."""


def long_fight_winner(red_hp: int, blue_hp: int) -> str | None:
    """'red', 'blue', or None for a tie. Arguments are current HP points, read at the same moment."""
    if red_hp == blue_hp:
        return None
    return "red" if red_hp > blue_hp else "blue"
