"""add_fighter: slot choice never touches taken or forbidden slots, adding only appends (no existing
fighter is changed or removed), and the cast has no cap at 50."""
import os
import shutil
import tomllib
import zipfile

import pytest

from chars import add_fighter as AF

DATA = AF.DATA


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    for name in ("roster.toml", "characters.yaml", "species_gen2.csv"):
        shutil.copy(os.path.join(DATA, name), d / name)
    return str(d)


def test_species_table():
    sp = AF.species()
    assert len(sp) == 251
    assert sp[122]["types"] == "psychic"          # Gen 2 typing (no fairy)
    assert sp[124]["gender_rate"] == "8"          # Jynx: female only


def test_free_slots_skip_taken_and_forbidden(data):
    taken = {f["slot"] for f in AF.roster_fighters(data)}
    free = AF.free_slots(data)
    assert free and not (set(free) & taken) and not (set(free) & AF.FORBIDDEN)
    plain = [i for i in free if i not in AF.SPECIAL]
    assert free[:len(plain)] == plain             # slots with special battle code come last
    sp = AF.species(data)
    people = [i for i in plain if sp[i]["gender_rate"] != "8"]
    assert AF.free_slots(data, person=True)[:len(people)] == people


def test_append_keeps_everyone(data):
    before = AF.roster_fighters(data)
    with open(os.path.join(data, "characters.yaml")) as f:
        yaml_before = f.read()
    slot = AF.free_slots(data)[0]
    row = AF.species(data)[slot]
    line = AF.yaml_line("NEWBIE", slot, '"X"', 'look: {"colors": [[1, 2, 3]]}, tier: A')
    AF.append_entries(data, "newbie", "New Person", "NEWBIE", slot, row, line,
                      {"hp": 1, "atk": 2, "def": 3, "spa": 4, "spd": 5, "spe": 6}, ["normal"])
    after = AF.roster_fighters(data)
    assert after[:len(before)] == before and after[-1]["key"] == "newbie" and after[-1]["slot"] == slot
    with open(os.path.join(data, "characters.yaml")) as f:
        yaml_after = f.read()
    kept = [ln for ln in yaml_before.split("\n") if ln.startswith("  - {")]
    assert all(ln in yaml_after for ln in kept) and line in yaml_after
    with pytest.raises(SystemExit):              # the same key twice is refused
        AF.append_entries(data, "newbie", "New Person", "NEWBIE", slot, row, line, {}, ["normal"])


def test_no_cap_and_zip(data, tmp_path):
    for k in range(300):
        if not AF.free_slots(data):
            break
        slot = AF.free_slots(data)[0]
        row = AF.species(data)[slot]
        AF.append_entries(data, f"t{k}", f"T {k}", f"T{k}", slot, row,
                          AF.yaml_line(f"T{k}", slot, '"X"', "tier: A"), {"hp": 1}, ["normal"])
    with open(os.path.join(data, "roster.toml"), "rb") as f:
        fighters = tomllib.load(f)["fighter"]
    assert len(fighters) > 200 and AF.free_slots(data) == []     # every species slot can hold a fighter
    out = str(tmp_path / "h.zip")
    files = AF.handover_zip(out, [], data)
    assert files == ["data/roster.toml", "data/characters.yaml", "data/species_gen2.csv"]   # the csv: slot and sign checks
    assert zipfile.ZipFile(out).namelist() == files


def test_handover_has_cutout_and_flags_missing(tmp_path):
    import zipfile
    from chars import add_fighter as AF
    data = tmp_path / "data"
    (data / "models").mkdir(parents=True)
    (data / "roster.toml").write_text("")
    (data / "characters.yaml").write_text("")
    (data / "models" / "alice.png").write_bytes(b"png")
    assert AF.missing_cutouts(["ALICE", "BOB"], str(data)) == ["bob"]
    files = AF.handover_zip(str(tmp_path / "h.zip"), ["ALICE", "BOB"], str(data))
    assert "data/models/alice.png" in files
    assert "data/models/alice.png" in zipfile.ZipFile(tmp_path / "h.zip").namelist()


def test_handover_has_idle_loop_and_flags_missing(tmp_path):
    from chars import add_fighter as AF
    data = tmp_path / "data"
    (data / "models").mkdir(parents=True)
    (data / "roster.toml").write_text("")
    (data / "characters.yaml").write_text("")
    (data / "models" / "alice.png").write_bytes(b"png")
    (data / "models" / "alice.webp").write_bytes(b"webp")
    (data / "models" / "bob.png").write_bytes(b"png")
    assert AF.missing_idle_loops(["ALICE", "BOB"], str(data)) == ["bob"]
    files = AF.handover_zip(str(tmp_path / "h.zip"), ["ALICE", "BOB"], str(data))
    assert "data/models/alice.webp" in files and "data/models/bob.png" in files


def test_n64_textures_small_palette_16bit():
    import numpy as np
    from chars import add_fighter as AF
    rng = np.random.default_rng(1)
    face = rng.integers(0, 256, (32, 64, 4), dtype=np.uint8)
    neck = face.copy()
    out = AF.n64_textures({"face_top": face, "neck": neck}, 20)
    rgb = out["face_top"][..., :3].reshape(-1, 3)
    assert len(np.unique(rgb, axis=0)) <= 20
    assert ((rgb & 7) == 4).all()
    assert (out["face_top"][..., 3] == face[..., 3]).all()
    assert (out["neck"] == neck).all()


def test_no_person_on_a_monkey_or_ape_slot():
    """Owner's hard rule: Mankey, Primeape and Aipom slots are never used for people."""
    assert {56, 57, 190} <= AF.NO_PEOPLE
    assert not AF.NO_PEOPLE & set(AF.free_slots(person=True))
    assert AF.monkey_slots() == [], "a person sits on a monkey/ape slot"


def test_every_person_shows_their_own_sign():
    # Women need a species that has females (their DVs then give the female sign); men must not
    # sit on a female-only species. Checked over the whole roster, and at slot pick and --zip.
    assert AF.sign_mismatches() == [], "a person's HP box would show the wrong sign"
    assert AF.sign_ok("4", "female") and AF.sign_ok("1", "female") and AF.sign_ok("8", "female")
    assert not AF.sign_ok("0", "female") and not AF.sign_ok("-1", "female")
    assert not AF.sign_ok("8", "male") and AF.sign_ok("0", "male")
    sp = AF.species()
    assert all(sp[i]["gender_rate"] not in ("0", "-1") for i in AF.free_slots(gender="female"))
    assert all(sp[i]["gender_rate"] != "8" for i in AF.free_slots())


def test_callout_space_problem_messages():
    # The early check refuses a fighter when no gap can take one more call-out, and any string
    # (the packer's own "don't fit" message) is passed on as the reason.
    ok = {"need": 700000, "free": 1000000, "left": 300000, "largest_left": 200000, "largest_clip": 9600}
    assert AF.voice_room_problem(None) is None                   # no ROM given: not checked
    assert AF.voice_room_problem(ok, AF.NEW_CLIP_BYTES) is None
    full = dict(ok, left=9000, largest_left=6000)
    assert "full" in AF.voice_room_problem(full, AF.NEW_CLIP_BYTES)
    assert AF.voice_room_problem(full) is None                    # the clips that exist still fit
    assert AF.voice_room_problem("call-outs don't fit: ...") == "call-outs don't fit: ..."


ROM = os.environ.get("BASEROM", "")


@pytest.mark.skipif(not os.path.isfile(ROM), reason="needs the base ROM (BASEROM)")
def test_callout_space_in_the_rom(tmp_path):
    """Every call-out shares one pool (own slots + species that never fight): a big roster fits,
    one that can't fit is reported before the build, never as a build failure."""
    import struct

    def roster(n, size):
        d = tmp_path / f"d{n}_{size}"
        (d / "voices").mkdir(parents=True)
        lines = ["characters:"]
        for slot in range(1, n + 1):
            blob = b"MORT" + struct.pack(">H", 100) + bytes(size - 6)
            (d / "voices" / f"C{slot}.mort").write_bytes(blob)
            lines.append(f'  - {{name: "C{slot}", slot: {slot}, voice: "voices/C{slot}.wav"}}')
        (d / "characters.yaml").write_text("\n".join(lines) + "\n")
        return str(d)

    room = AF.voice_room(roster(140, 7008), ROM)                # about today's cast and clip size
    assert isinstance(room, dict) and room["need"] == 140 * 7008 and room["left"] > 0
    assert AF.voice_room_problem(room, AF.NEW_CLIP_BYTES) is None
    too_many = AF.voice_room(roster(251, 9600), ROM)             # more than the whole font holds
    assert isinstance(too_many, str) and "don't fit" in too_many
    assert AF.voice_room_problem(too_many)
