"""Snow holes: the landscape's cut and the patch mesh over it fit together, and the rules about people in them."""
import numpy as np
import pytest

from vivid2 import snow_holes as sh
from vivid2.metrics.damage import _match_clues
from vivid2.terrain import TerrainModel

HOLES = [{"id": "Pit", "kind": "pit", "ne": [3.3, -4.6], "radius_m": 1.3, "depth_m": 2.2, "seed": 1},
         {"id": "Well", "kind": "tree_well", "ne": [3.3, -4.6], "radius_m": 1.4, "depth_m": 0.75, "seed": 2, "approach_deg": 95},
         {"id": "Slump", "kind": "slump", "ne": [3.3, -4.6], "radius_m": 0.95, "depth_m": 0.45, "seed": 3}]


@pytest.fixture
def snow():
    """A gently rolling slope, one height per metre like the landscape."""
    ax = np.arange(-40.0, 41.0)
    N, E = np.meshgrid(ax, ax, indexing="ij")
    up = 0.25 * N - 0.1 * E + 0.4 * np.sin(N / 7) * np.cos(E / 9)
    return N, E, up, TerrainModel(-up, -40.0, -40.0, 1.0)


def test_the_smooth_surface_has_the_landscapes_heights_and_slopes(snow):
    N, E, up, terrain = snow
    f = sh.smooth_surface(terrain)
    i, j = np.arange(3, 70, 7), np.arange(5, 72, 7)
    n, e = N[i, j], E[i, j]
    assert f(n, e) == pytest.approx(up[i, j])
    h = 1e-4
    assert (f(n + h, e) - f(n - h, e)) / (2 * h) == pytest.approx((up[i + 1, j] - up[i - 1, j]) / 2, abs=1e-5)
    assert (f(n, e + h) - f(n, e - h)) / (2 * h) == pytest.approx((up[i, j + 1] - up[i, j - 1]) / 2, abs=1e-5)


@pytest.mark.parametrize("hole", HOLES, ids=lambda h: h["id"])
def test_the_patch_covers_the_cut_and_meets_the_snow(snow, hole):
    N, E, up, terrain = snow
    land = sh.cut({"snow_holes": {"holes": [hole]}}, N, E, up)
    far = np.hypot(N - hole["ne"][0], E - hole["ne"][1]) > hole["radius_m"] + sh.CUT_MARGIN_M + sh.CUT_TAPER_M
    assert np.array_equal(land[far], up[far])  # the landscape changes only under the patch
    p = sh.patch(hole, sh.smooth_surface(terrain))
    n0, e0, z0 = p["origin"]
    v = p["verts"]
    d = np.hypot(v[:, 0], v[:, 1])
    z = v[:, 2] + z0
    below = -TerrainModel(-land, -40.0, -40.0, 1.0).down_at(n0 + v[:, 0], e0 + v[:, 1])
    snow_up = sh.smooth_surface(terrain)(n0 + v[:, 0], e0 + v[:, 1])
    assert (z - below)[d < hole["radius_m"] + 2.5].min() > 0.2  # nowhere does the cut landscape show through
    outer = d > hole["radius_m"] + sum(sh.FADE_M)
    assert np.abs((z - snow_up)[outer]).max() <= sh.TUCK_M + 1e-6  # past the disturbed snow: the plain surface
    assert (z - snow_up)[d > d.max() - 0.1].max() < 0  # its edge lies under the landscape
    # past every landscape vertex the cut lowers, and the ones whose normals that tilts
    assert d[z > snow_up].max() > hole["radius_m"] + sh.CUT_MARGIN_M + sh.CUT_TAPER_M + np.sqrt(2)
    lumps = 0.3 if hole["kind"] == "slump" else 0.2  # broken snow
    assert sh.floor_height(hole, 0.0, 0.0) == pytest.approx(-hole["depth_m"], abs=lumps)
    tri = (v * [1, -1, 1])[p["faces"]]
    assert np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2].min() > 0  # every triangle faces up


@pytest.mark.parametrize("hole", HOLES, ids=lambda h: h["id"])
def test_no_edge_sticks_out_of_rough_snow(snow, hole):
    N, E, up, _ = snow
    up = up + np.random.default_rng(5).normal(0, 0.12, up.shape)  # avalanche debris
    terrain = TerrainModel(-up, -40.0, -40.0, 1.0)
    def edge_above_the_landscape(**kw):
        p = sh.patch(hole, sh.smooth_surface(terrain), **kw)
        v, (n0, e0, z0) = p["verts"], p["origin"]
        d = np.hypot(v[:, 0], v[:, 1])
        v = v[d > d.max() - 0.15]  # the outermost ring
        return (v[:, 2] + z0 - sh.facets(terrain)(n0 + v[:, 0], e0 + v[:, 1])[0]).max()
    assert edge_above_the_landscape() > 0.02  # the smooth surface alone is not the landscape's triangles
    assert edge_above_the_landscape(land=sh.facets(terrain)) < -0.008

    # and round the cut, where the landscape comes back up, it stays under the patch
    land = TerrainModel(-sh.cut({"snow_holes": {"holes": [hole]}}, N, E, up), -40.0, -40.0, 1.0)
    p = sh.patch(hole, sh.smooth_surface(terrain), land=sh.facets(terrain))
    v, (n0, e0, z0) = p["verts"], p["origin"]
    on_top = np.hypot(v[:, 0], v[:, 1]) < hole["radius_m"] + sh.RIM_M - sh.TUCK_OVER_M
    assert (v[:, 2] + z0 - sh.facets(land)(n0 + v[:, 0], e0 + v[:, 1])[1])[on_top].min() > 0.005
    assert np.linalg.norm(p["normals"], axis=1) == pytest.approx(1.0) and p["normals"][:, 2].min() > 0


def test_light_bounced_between_the_walls_reaches_the_floor_of_a_pit(snow):
    """A hole in snow is pale: its floor gets a good third of the daylight from the walls, open snow none."""
    p = sh.patch(HOLES[0], sh.smooth_surface(snow[3]))
    d = np.hypot(p["verts"][:, 0], p["verts"][:, 1])
    assert 0.25 < p["bounce"][d < 0.3].mean() < 0.5
    assert p["bounce"].min() >= 0 and p["bounce"][d > 3.9].max() == 0
    shallow = sh.patch(HOLES[2], sh.smooth_surface(snow[3]))
    assert shallow["bounce"].max() < p["bounce"].max()


def test_hole_at_and_unknown_kinds():
    assert sh.hole_at(HOLES[:1], 3.0, -5.0)["id"] == "Pit" and sh.hole_at(HOLES[:1], 3.3, -2.0) is None
    assert sh.holes({}) == []
    with pytest.raises(ValueError, match="unknown kind"):
        sh.holes({"snow_holes": {"holes": [dict(HOLES[0], kind="crevasse")]}})


def test_gear_still_worn_is_neither_a_clue_nor_a_false_alarm():
    clues = [{"id": "Ski1", "ned": [0, 0, 0], "kind": "ski"}]
    rider = {"id": "Rider1", "ned": [50, 0, 0], "worn_gear": True}
    reports = [{"ned": [1, 0, 0], "clue_kind": "ski"}, {"ned": [51, 2, 0], "clue_kind": "other"},
               {"ned": [90, 0, 0], "clue_kind": "other"}]
    matched, false_alarms = _match_clues(reports, clues, 5.0, [rider])
    assert set(matched) == {"Ski1"} and false_alarms == reports[2:]
    assert _match_clues(reports, clues, 5.0)[1] == reports[1:]  # nobody there wears any: a false alarm
