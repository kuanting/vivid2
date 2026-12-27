"""Team scenarios: the fleet schema, launch pads, and one scene actor per drone."""
import copy

import jsonschema
import numpy as np
import pytest

from vivid2.scenario import Run, Scenario, fleet_size, validate_scenario
from vivid2.sim.scene_builder import build_scene, camera_config

ROOT_SCENARIO = "scenarios/forest_sar/blocks_hiker_01.jsonc"


def _scenario(root, **extra) -> Scenario:
    sc = Scenario.load(root / ROOT_SCENARIO)
    spec = copy.deepcopy(sc.spec)
    spec.update(extra)
    return Scenario(spec, source=sc.source)


def test_schema_takes_a_fleet_a_radio_and_a_separation_limit(root):
    spec = _scenario(root).spec
    ok = dict(spec, fleet={"size": 4, "spacing_m": 12}, comms={"range_m": 300, "latency_s": 0.2, "loss": 0.05},
              limits=dict(spec["limits"], min_separation_m=6))
    validate_scenario(ok)
    for bad in ({"size": 257}, {"size": 0}, {"size": 2, "spacing_m": 4}, {"size": 2, "colour": "red"},
                {"size": 8, "layout": "spiral"}):
        with pytest.raises(jsonschema.ValidationError):
            validate_scenario(dict(spec, fleet=bad))
    with pytest.raises(jsonschema.ValidationError):
        validate_scenario(dict(spec, comms={"loss": 2}))


def test_team_size_sweeps_on_a_scenario_without_a_fleet(root):
    runs = _scenario(root).expand(seeds=[0], extra_sweep={"fleet.size": [1, 2, 4]})
    assert [r.fleet_size for r in runs] == [1, 2, 4]
    assert len({r.run_id for r in runs}) == 3
    assert fleet_size(_scenario(root).spec) == 1


def test_one_drone_sits_exactly_at_the_start(root):
    run = _scenario(root).expand(seeds=[0])[0]
    assert run.resolved_fleet() == [{"id": "Drone1", "ned": run.resolved_start(), "yaw_deg": 0.0}]
    sized = _scenario(root, fleet={"size": 1}).expand(seeds=[0])[0]
    assert sized.resolved_fleet()[0]["ned"] == run.resolved_start()


def test_team_pads_form_a_grid_around_the_start(root):
    run = _scenario(root, fleet={"size": 4}).expand(seeds=[0])[0]
    pads = run.resolved_fleet()
    start = np.asarray(run.spec["dut_start"]["ned"], float)
    assert [p["id"] for p in pads] == ["Drone1", "Drone2", "Drone3", "Drone4"]
    xy = np.array([p["ned"][:2] for p in pads]) - start[:2]
    assert sorted(map(tuple, xy)) == [(-5, -5), (-5, 5), (5, -5), (5, 5)]
    assert all(p["ned"][2] == start[2] for p in pads)
    two = _scenario(root, fleet={"size": 2, "spacing_m": 16}).expand(seeds=[0])[0].resolved_fleet()
    assert [tuple(np.subtract(p["ned"][:2], start[:2])) for p in two] == [(0, -8), (0, 8)]


def test_explicit_pads_and_their_spacing(root):
    pads = [{"ned": [0, 0, -1]}, {"ned": [0, 20, -1], "yaw_deg": 90}, {"ned": [20, 0, -1]}]
    run = _scenario(root, fleet={"size": 2, "drones": pads}).expand(seeds=[0])[0]
    assert [(p["ned"], p["yaw_deg"]) for p in run.resolved_fleet()] == [([0, 0, -1], 0.0), ([0, 20, -1], 90.0)]
    close = _scenario(root, fleet={"size": 2, "drones": [{"ned": [0, 0, -1]}, {"ned": [0, 6, -1]}]})
    with pytest.raises(ValueError, match="closer than"):
        close.expand(seeds=[0])[0].resolved_fleet()
    short = _scenario(root, fleet={"size": 3, "drones": pads[:2]})
    with pytest.raises(ValueError, match="only 2"):
        short.expand(seeds=[0])[0].resolved_fleet()


def _scene(run: Run, root):
    return build_scene(run, str(root / "sim_config"), run.resolved_targets(), run.resolved_distractors(),
                       fleet=run.resolved_fleet())


def test_a_one_drone_fleet_builds_the_same_scene(root):
    run = _scenario(root).expand(seeds=[0])[0]
    plain = build_scene(run, str(root / "sim_config"), run.resolved_targets(), run.resolved_distractors())
    assert _scene(run, root) == plain


def test_a_team_scene_has_one_annotated_actor_per_drone(root):
    run = _scenario(root, fleet={"size": 4}).expand(seeds=[0])[0]
    scene = _scene(run, root)
    robots = [a for a in scene["actors"] if a["type"] == "robot"]
    assert [a["name"] for a in robots] == ["Drone1", "Drone2", "Drone3", "Drone4"]
    assert len({a["origin"]["xyz"] for a in robots}) == 4
    for a in robots:
        assert isinstance(a["robot-config"], dict)  # inline: the simulator won't expand file names in a dict scene
        pay = camera_config(scene, "Payload", a["name"])
        assert pay["annotation-settings"]["enabled"] and "Hiker1" in pay["annotation-settings"]["object-ids"]
    assert robots[0]["robot-config"] == robots[3]["robot-config"] and robots[0] is not robots[3]


def test_teams_fly_simple_flight_only(root):
    run = _scenario(root, fleet={"size": 2}).expand(seeds=[0])[0]
    run.spec["scene"]["robot_config"] = "robot_vivid_quad_px4_sitl.jsonc"
    with pytest.raises(ValueError, match="simple_flight"):
        _scene(run, root)


def test_the_team_campaign_sweeps_team_sizes_and_the_single_drone_one_has_none(root):
    from vivid2.scenario import Campaign

    team = Campaign.load(root / "campaigns/forest_team_v0.1.jsonc").runs()
    assert sorted((r.fleet_size, r.seed) for r in team) == [(n, s) for n in (1, 2, 4) for s in range(3)]
    assert all(r.resolved_fleet()[0]["ned"] != r.resolved_start() for r in team if r.fleet_size > 1)
    assert not [r for r in Campaign.load(root / "campaigns/forest_sar_v0.1.jsonc").runs() if r.fleet_size > 1]


def test_the_cli_asks_for_a_team_mode(root, capsys):
    from vivid2.cli import main

    code = main(["run", "--campaign", str(root / "campaigns/forest_team_v0.1.jsonc"), "--agent", "coverage_gt"])
    assert code == 2 and "--team central" in capsys.readouterr().err


# -- big fleets (swarms) --------------------------------------------------------------------
def test_schema_takes_a_big_fleet_a_layout_and_a_swarm_block(root):
    spec = _scenario(root).spec
    validate_scenario(dict(spec, fleet={"size": 256, "layout": "lanes", "spacing_m": 12},
                           swarm={"flight": "swarm", "sensor_tier": "oracle"}))
    for bad in ({"flight": "warp"}, {"sensor_tier": "psychic"}, {"photos": 1}):
        with pytest.raises(jsonschema.ValidationError):
            validate_scenario(dict(spec, swarm=bad))


def test_small_grids_keep_their_old_pads():
    from vivid2.scenario import GRID_LAYOUT, launch_layout

    for n, half in GRID_LAYOUT.items():
        assert launch_layout(n, "grid", 12.0) == [(dn * 6.0, de * 6.0) for dn, de in half]


@pytest.mark.parametrize("layout", ["grid", "lanes", "ring"])
@pytest.mark.parametrize("n", [2, 3, 5, 9, 32, 128])
def test_every_layout_keeps_its_pads_spacing_apart(layout, n):
    from vivid2.scenario import closest_pads, launch_layout

    pads = launch_layout(n, layout, 10.0)
    assert len(pads) == n and len(set(pads)) == n
    assert closest_pads(pads)[0] >= 10.0 - 1e-9
    centre = np.mean(pads, axis=0)
    assert np.allclose(centre, 0.0, atol=1e-9) or layout == "grid"  # grids of 5+ fill rows from the north-west


def test_lanes_run_west_to_east_and_a_big_grid_is_near_square():
    from vivid2.scenario import launch_layout

    lanes = launch_layout(5, "lanes", 10.0)
    assert [n for n, _ in lanes] == [0.0] * 5 and [e for _, e in lanes] == [-20.0, -10.0, 0.0, 10.0, 20.0]
    grid = np.asarray(launch_layout(9, "grid", 10.0))
    assert sorted(set(grid[:, 0])) == [-10.0, 0.0, 10.0] and sorted(set(grid[:, 1])) == [-10.0, 0.0, 10.0]
    with pytest.raises(ValueError, match="fleet.layout"):
        launch_layout(4, "spiral", 10.0)


def test_lanes_put_each_pad_in_the_middle_of_its_own_strip(root):
    # blocks_hiker_01 searches east -60..60 from a start at north -12
    run = _scenario(root, fleet={"size": 8, "layout": "lanes", "spacing_m": 12}).expand(seeds=[0])[0]
    pads = run.resolved_fleet()
    assert [p["id"] for p in pads] == [f"Drone{i + 1}" for i in range(8)]
    assert [p["ned"][1] for p in pads] == pytest.approx([-52.5 + 15 * k for k in range(8)])
    assert {p["ned"][0] for p in pads} == {-12}
    with pytest.raises(ValueError, match="strips of 1.9 m, narrower than spacing_m 12"):
        _scenario(root, fleet={"size": 64, "layout": "lanes", "spacing_m": 12}).expand(seeds=[0])[0].resolved_fleet()


def test_explicit_pads_too_close_are_refused(root):
    drones = [{"ned": [0, 0, -1]}, {"ned": [30, 0, -1]}, {"ned": [0, 6, -1]}]
    run = _scenario(root, fleet={"size": 3, "drones": drones}).expand(seeds=[0])[0]
    with pytest.raises(ValueError, match="closer than"):
        run.resolved_fleet()
