"""The Avalanche and AvalancheWinter maps: layout, ground truth and scenarios agree (the terrain is in Git LFS:
skipped without it)."""
import json

import pytest

from conftest import lfs_file
from vivid2.damage.layout import build_damage
from vivid2.runner import damage_setup
from vivid2.scenario import Scenario
from vivid2.terrain import TerrainModel


def _map(root, name):
    lay = json.loads((root / f"unreal/VIVID2Env/SourceData/{name}/layout.json").read_text(encoding="utf-8"))
    return name, lay, TerrainModel.load(lfs_file(root / f"sim_config/maps/{name}/terrain_dtm.npz"))


@pytest.fixture(params=["Avalanche", "AvalancheWinter"])
def avalanche(root, request):
    return _map(root, request.param)


def test_the_avalanche_layout_builds_its_debris(root, avalanche):
    """One area class (the debris), no roads or buildings; the committed ground truth is the layout's."""
    name, lay, post = avalanche
    built = build_damage(lay, post)
    assert set(built.doc["area_classes"]) == {"debris"}
    assert not built.doc["roads"] and not built.doc["buildings"]
    gt = json.loads((root / f"sim_config/maps/{name}/damage_gt.json").read_text(encoding="utf-8"))
    assert gt["area_classes"] == built.doc["area_classes"]
    assert gt.get("snow_holes") == built.doc.get("snow_holes")


def test_the_deposit_raises_the_ground_and_the_slab_lowers_it(root, avalanche):
    """The post-event terrain carries the edits: debris on top of the snow, the slab and track removed."""
    from vivid2.damage import regions as rg
    import numpy as np

    name, lay, post = avalanche
    pre = TerrainModel.load(lfs_file(root / f"sim_config/maps/{name}/pre_event_dtm.npz"))
    f = rg.fields(lay)
    ax = np.arange(-500.0, 501.0, 4.0)
    N, E = np.meshgrid(ax, ax, indexing="ij")
    raised = (pre.down_at(N.ravel(), E.ravel()) - post.down_at(N.ravel(), E.ravel())).reshape(N.shape)
    inside = {k: rg.sample(f[k], N, E, float(lay["mask"]["extent_m"])) >= 0.9 for k in ("release", "track", "deposit")}
    assert np.median(raised[inside["deposit"]]) > 1.0
    assert np.median(raised[inside["release"]]) < -1.2
    assert np.median(raised[inside["track"]]) < -0.3
    assert np.abs(raised[~(inside["release"] | inside["track"] | inside["deposit"])]).max() < 2.5


def test_the_avalanche_scenarios_pass_their_placement_checks(root, avalanche):
    """People and clues on the debris, buried victims inside it: damage_setup raises on any problem."""
    name, _, post = avalanche
    lfs_file(root / f"sim_config/maps/{name}/damage_gt.npz")
    runs = [run for p in sorted((root / "scenarios/avalanche").glob("*.jsonc")) for run in Scenario.load(p).expand()]
    assert len(runs) == 16  # v0.1 (_01, _02), v0.2 (_03, _04), v0.3 (_05, _06) and v0.4 (_07, _08), two seeds each
    runs = [run for run in runs if run.spec["scene"]["map"] == name]
    assert len(runs) == (4 if name == "AvalancheWinter" else 12)
    for run in runs:
        dmg = damage_setup(run, str(root / "sim_config"), post)
        assert dmg["task"] is not None and dmg["clues"]


def test_people_stuck_in_the_snow_are_where_the_holes_are(root):
    """Everyone in a hole keeps still (the hole doesn't move), and each hole of the map has someone in it."""
    from vivid2.snow_holes import hole_at, holes

    hs = holes(json.loads((root / "unreal/VIVID2Env/SourceData/AvalancheWinter/layout.json").read_text(encoding="utf-8")))
    used = []
    for k in ("07", "08"):
        for t in Scenario.load(root / f"scenarios/avalanche/avalanche_sar_{k}.jsonc").spec["targets"]:
            h = hole_at(hs, *t["ned"][:2])
            stuck = "_Stuck" in t["asset"]
            assert (h is not None) == (stuck or t["ned"][2] > 1.0), t["id"]
            if h is not None:
                used.append(h["id"])
                assert t["jitter_m"] == 0
                assert h["kind"] == ("slump" if "Slumped" in t["asset"] else "tree_well" if stuck else "pit")
            assert bool(t.get("worn_gear")) == any(g in t["asset"] for g in ("StuckBoard", "StuckSkis"))
    assert sorted(used) == sorted(h["id"] for h in hs)
