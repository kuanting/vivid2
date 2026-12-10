"""Hovering helicopters and closed no-fly areas: scenario rules, spawning, airspace accounting, reference floors."""
import copy
import re
from types import SimpleNamespace

import numpy as np
import pytest

from vivid2.hazards.aircraft import HELICOPTERS, check_aircraft, in_aircraft
from vivid2.hazards.fire import check_fires, in_no_fly, is_closed, no_fly_ceiling_agl, zone_ceiling_agl
from vivid2.preflight import run_preflight
from vivid2.runner import mission_spec
from vivid2.scenario import Scenario
from vivid2.sim.scene_builder import build_scene
from vivid2.stack.reference.agents import no_fly_floor_down

CLOSED = {"polygon_ne": [[20, -60], [60, -60], [60, -20], [20, -20]], "closed": True, "description": "helicopter"}
HELI = {"id": "Heli01", "asset": "VIVID2_Helicopter_01a", "ned": [40, -40, 0], "height_agl_m": 40, "yaw_deg": 30}


@pytest.fixture
def heli_spec(root):
    """blocks_hiker_01 (hiker near -35, 25, jitter 15; start -12, 0) with a helicopter hovering 40 m up in a closed
    area in the north-west."""
    spec = copy.deepcopy(Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc").spec)
    spec["limits"]["no_fly"] = [copy.deepcopy(CLOSED)]
    spec["aircraft"] = [copy.deepcopy(HELI)]
    spec.pop("sweep")
    return spec


def test_a_scenario_with_a_helicopter_validates_resolves_and_spawns(root, heli_spec):
    run = Scenario(heli_spec).expand(seeds=[0])[0]
    heli = run.resolved_aircraft()
    assert heli[0]["ned"] == [40.0, -40.0, -40.0] and heli[0]["yaw_deg"] == 30.0
    assert heli_spec["aircraft"][0]["ned"] == [40, -40, 0]  # the spec is not changed
    scene = build_scene(run, str(root / "sim_config"), run.resolved_targets(), [])
    spawned = scene["spawn-objects"]["sim-packaged"]
    assert [o["name"] for o in spawned] == ["Hiker1", "Heli01"]
    assert spawned[1]["asset-path"] == "VIVID2_Helicopter_01a"
    assert spawned[1]["origin"] == {"xyz": "40.000 -40.000 -40.000", "rpy-deg": "0 0 30.0"}
    assert spawned[1]["physics-enabled"] is False
    assert mission_spec(run).no_fly_zones == [CLOSED]  # the stack is told the closed area


@pytest.mark.parametrize("change, message", [
    (lambda s: s["aircraft"][0].update(asset="Helicopter"), "unknown blueprint"),
    (lambda s: s["aircraft"][0].update(height_agl_m=10), "below 20 m"),
    (lambda s: s["aircraft"].append({**HELI, "ned": [45, -45, 0]}), "used twice"),
    (lambda s: s["aircraft"][0].update(id="Hiker1x"), "contain one another"),
    (lambda s: s["aircraft"][0].update(ned=[0, 40, 0]), "not inside a no-fly area closed"),
    (lambda s: s["limits"]["no_fly"][0].pop("closed"), "needs a ceiling_agl_m"),
    (lambda s: s["limits"]["no_fly"][0].update(ceiling_agl_m=20), "give one or the other"),
    (lambda s: s["targets"][0].update(ned=[30, -30, 0]), "inside the closed no-fly area"),
    # 12 m south of the area's edge, but its jitter (15 m) reaches into it
    (lambda s: s["targets"][0].update(ned=[8, -40, 0]), "inside the closed no-fly area"),
    # outside the area even with its jitter, but 40 - 15 m from the helicopter
    (lambda s: s["targets"][0].update(ned=[0, -40, 0]), "within 30 m of aircraft"),
    (lambda s: s.update(distractors=[{"id": "Tarp1", "asset": "A", "ned": [15, -40, 0]}]), "decoy 'Tarp1'"),
    (lambda s: s["dut_start"].update(ned=[15, -40, -1]), "the start is within 30 m"),
])
def test_helicopter_rules_are_enforced(heli_spec, change, message):
    change(heli_spec)
    assert any(message in p for p in check_fires(heli_spec) + check_aircraft(heli_spec))
    with pytest.raises(ValueError, match=re.escape(message)):
        Scenario(heli_spec)


def test_closed_areas_count_at_every_height_and_give_no_floor():
    zones = [CLOSED, {"polygon_ne": [[-60, -60], [-20, -60], [-20, -20], [-60, -20]], "ceiling_agl_m": 25}]
    assert is_closed(CLOSED) and is_closed({"polygon_ne": [], "ceiling_agl_m": 1e9}) and not is_closed(zones[1])
    assert zone_ceiling_agl(CLOSED) == float("inf") and zone_ceiling_agl(zones[1]) == 25.0
    ne = np.array([[40.0, -40.0], [40.0, -40.0], [-40.0, -40.0], [-40.0, -40.0], [0.0, 0.0]])
    assert list(in_no_fly(zones, ne, np.array([5.0, 500.0, 10.0, 30.0, 5.0]))) == [True, True, True, False, False]
    assert no_fly_ceiling_agl(zones, 40, -40) is None and no_fly_ceiling_agl(zones, -40, -40) == 25.0
    mission = SimpleNamespace(no_fly_zones=zones, terrain=None, ground_down_m=0.0)
    assert no_fly_floor_down(mission, 40, -40) is None  # nothing to climb above: the stack keeps out instead
    assert no_fly_floor_down(mission, -40, -40) == pytest.approx(-30.0)


def test_the_keep_out_cylinder():
    heli = [{"asset": "VIVID2_Helicopter_02b", "ned": [0.0, 0.0, -40.0]}]
    r, h = HELICOPTERS["VIVID2_Helicopter_02b"]["radius_m"], HELICOPTERS["VIVID2_Helicopter_02b"]["height_m"]
    pts = np.array([[0, r - 0.1, -41], [0, r + 0.1, -41], [0, 0, -40 - h + 0.1], [0, 0, -40 - h - 0.1], [0, 0, -39.9]])
    assert list(in_aircraft(heli, pts)) == [True, False, True, False, False]
    assert in_aircraft(heli, [[0, r + 0.3, -41]], drone_radius_m=0.5)[0]


def test_a_helicopter_sized_box_passes_preflight(heli_spec):
    class World:
        def list_objects(self, pattern):
            names = ["TemplateCube_Rounded_1", "TemplateCube_Rounded_102", "Hiker1", "Heli01"]
            return [a for a in names if re.fullmatch(pattern, a)]

        def get_3d_bounding_box(self, name, alignment):
            x, y, z = (13.7, 13.7, 4.1) if name == "Heli01" else (0.5, 0.5, 1.7)
            return {"center": {"x": 0, "y": 0, "z": 0}, "size": {"x": x, "y": y, "z": z}}

    info = run_preflight(World(), heli_spec, heli_spec["targets"] + heli_spec["aircraft"])
    assert info["target_sizes_m"]["Heli01"] == [13.7, 13.7, 4.1]
