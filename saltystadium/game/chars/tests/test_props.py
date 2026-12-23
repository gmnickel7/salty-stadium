from chars import add_fighter as AF
from chars import props as PR


def test_every_part_builds_extras():
    for name, f in PR.PARTS.items():
        xs = f()
        assert xs and all({"tex", "at", "path", "r"} <= set(x) for x in xs), name


def test_parts_by_name_with_options_and_sources():
    xs = PR.parts(["beret", ["long_beard", {"length": 2.0, "src": "hair"}]])
    assert len(xs) == 2 and xs[1]["tex"] == "head_back"


def test_outfit_parts_go_into_the_build_and_a_rerun_replaces_them():
    outfit = {"kind": "robe", "top": [70, 50, 40], "parts": ["top_hat"]}
    b = AF.with_parts({"height": 1.0, "extras": [{"tex": "neck", "at": "head", "path": [[0, 0, 0], [0, 1, 0]], "r": [[1, 1], [1, 1]]}]}, outfit)
    assert len(b["extras"]) == 1 + len(PR.top_hat())
    again = AF.with_parts(b, outfit)
    assert len(again["extras"]) == len(b["extras"])
    assert any(e.get("skirt") for e in AF.with_skirt(again, outfit)["extras"])


def test_unknown_part_is_refused():
    try:
        PR.parts(["jetpack"])
    except ValueError:
        return
    raise AssertionError


def test_every_part_builds_finite_geometry():
    """A part running exactly side to side once gave NaN vertices (degenerate tube frame)."""
    import numpy as np
    from chars import human as H
    for name, f in PR.PARTS.items():
        for x in f():
            path = [np.asarray(p, float) for p in x["path"]]
            for a, b in zip(path, path[1:]):
                d, side, front = H._frame(a, b)
                assert np.isfinite(side).all() and np.isfinite(front).all(), name
