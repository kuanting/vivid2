"""The Landslide map's damaged houses: the fragments, slabs and boulders around them lie on the ground, none float
(the terrain is in Git LFS: skipped without it)."""
import sys

import numpy as np
import pytest

from conftest import lfs_file
from vivid2.terrain import TerrainModel


@pytest.fixture
def bl(root, monkeypatch):
    monkeypatch.syspath_prepend(str(root / "tools"))
    import build_landslide

    monkeypatch.setattr(build_landslide, "_mesh_path", lambda name, m: name)  # no editor: the pack's path as is
    yield build_landslide
    sys.modules.pop("build_landslide", None)


def test_clearance_is_the_lowest_point_over_the_ground(bl):
    flat = lambda n, e: 10.0  # noqa: E731
    cube = {"mesh": bl.CUBE, "loc": [0, 0, 1100], "rot": [0, 30, 0], "scale": [2, 2, 2]}
    assert bl._clearance(cube, flat, 1.0) == pytest.approx(0.0)  # a 2 m cube centred 1 m up
    tipped = dict(cube, rot=[0, 0, 45])  # on an edge: its lowest corner sqrt(2) m below the centre
    assert bl._clearance(tipped, flat, 1.0) == pytest.approx(1.0 - np.sqrt(2.0))
    slope = lambda n, e: 10.0 + 0.5 * n  # noqa: E731 - rising to the north
    assert bl._clearance(dict(cube, rot=[0, 0, 0]), slope, 1.0) == pytest.approx(-0.5)  # uphill it is 0.5 m in
    rock = {"mesh": "rock", "loc": [0, 0, 1050], "rot": [0, 0, 0], "scale": [1, 1, 1]}
    assert bl._clearance(rock, flat, 0.5) == pytest.approx(0.0)


def test_no_rubble_floats_by_the_damaged_houses(root, bl):
    lfs_file(root / "sim_config/maps/Landslide/terrain_dtm.npz")
    post = TerrainModel.load(root / "sim_config/maps/Landslide/terrain_dtm.npz")
    ground = lambda n, e: -float(post.down_at(n, e))  # noqa: E731
    pieces = [a for a in bl.house_actors("Landslide", None) if any(k in a["name"] for k in bl.SETTLE)]
    assert len(pieces) > 80
    # on the ground or, inside B02's open end, on its floor (a little above the ground there)
    floating = {a["name"]: round(bl._clearance(a, ground, bl.ROCK_M[1] / 2), 2) for a in pieces}
    assert max(floating.values()) < 0.1, {k: v for k, v in floating.items() if v >= 0.1}
    # turned about their own centres: the spin changes a piece's heading, not where it lies
    b03 = [a for a in pieces if a["name"].startswith("LS_House_B03_Rubble_")]
    assert len({round(a["rot"][1]) for a in b03}) > 30
