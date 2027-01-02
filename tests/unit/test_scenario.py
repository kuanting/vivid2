import jsonschema
import numpy as np
import pytest

from vivid2.scenario import Campaign, Scenario


def test_catalog_validates(root):
    paths = sorted((root / "scenarios").rglob("*.jsonc"))
    assert paths
    for p in paths:
        Scenario.load(p)


def test_sweep_expansion_and_determinism(root):
    sc = Scenario.load(root / "scenarios/forest_sar/blocks_hiker_02.jsonc")
    runs = sc.expand()
    assert len(runs) == 2 * 2 * 2  # fog x time x seeds
    assert len({r.run_id for r in runs}) == len(runs)
    again = sc.expand()
    assert [r.run_id for r in runs] == [r.run_id for r in again]
    fogs = {r.spec["environment"]["weather"]["fog"] for r in runs}
    assert fogs == {0.0, 0.4}
    assert "sweep" not in runs[0].spec


def test_seed_override(root):
    sc = Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc")
    assert len(sc.expand(seeds=5)) == 5
    assert [r.seed for r in sc.expand(seeds=[7, 9])] == [7, 9]


def test_target_jitter_is_seeded_and_bounded(root):
    sc = Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc")
    a, b = sc.expand(seeds=[1, 2])
    base = np.asarray(sc.spec["targets"][0]["ned"][:2])
    ta, tb = a.resolved_targets()[0], b.resolved_targets()[0]
    assert ta["ned"] == a.resolved_targets()[0]["ned"]
    assert ta["ned"] != tb["ned"]
    assert np.linalg.norm(np.asarray(ta["ned"][:2]) - base) <= sc.spec["target_jitter_m"] + 1e-9
    assert ta["ned"][2] == sc.spec["targets"][0]["ned"][2]


def test_lying_targets_can_be_laid_on_the_slope(root):
    from vivid2.geo import quat_to_rot, rpy_to_quat
    from vivid2.sim.scene_builder import build_scene
    from vivid2.terrain import TerrainModel

    spec = dict(Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc").spec, target_jitter_m=0)
    upright = dict(spec["targets"][0], ned=[5, -5, 0])
    cfg = str(root / "sim_config")
    for fall_n, fall_e, yaw in ((0.0, 0.5, 0), (0.0, 0.5, 179), (0.4, -0.3, 69), (-0.2, 0.6, 250), (0.0, 0.0, 30)):
        n = np.arange(-20, 21)[:, None]
        plane = TerrainModel(100 + fall_n * n + fall_e * n.T, n0=-20.0, e0=-20.0, cell_m=1.0)
        run = Scenario(dict(spec, targets=[dict(upright, id="Lying", yaw_deg=yaw, align="ground"),
                                           dict(upright, id="Standing", yaw_deg=yaw)])).expand(seeds=[0])[0]
        lying, standing = run.resolved_targets(plane)
        assert "rpy_deg" not in standing and lying["ned"] == standing["ned"]
        spawned = {o["name"]: o["origin"]["rpy-deg"] for o in
                   build_scene(run, cfg, [lying, standing])["spawn-objects"]["sim-packaged"]}
        assert spawned["Standing"] == f"0 0 {yaw}"
        r = quat_to_rot(rpy_to_quat(*np.radians([float(v) for v in spawned["Lying"].split()])))
        normal = np.array([-fall_n, -fall_e, 1.0])  # the ground's, pointing down
        assert r[:, 2] == pytest.approx(normal / np.linalg.norm(normal), abs=1e-3)
        ahead = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
        assert r[:2, 0] / np.linalg.norm(r[:2, 0]) == pytest.approx(ahead, abs=1e-3)  # same heading from above
    assert "rpy_deg" not in run.resolved_targets()[0]  # no terrain, nothing to lie on


def test_clues_can_be_laid_on_the_slope(root):
    from vivid2.terrain import TerrainModel, slope_rpy_deg

    spec = Scenario.load(root / "scenarios/avalanche/avalanche_sar_05.jsonc").spec
    n = np.arange(-20, 21)[:, None]
    plane = TerrainModel(100 + 0.15 * n + 0.05 * n.T, n0=-20.0, e0=-20.0, cell_m=1.0)
    clue = dict(spec["clues"][0], ned=[3, -4, 0], yaw_deg=260)
    run = Scenario(dict(spec, clues=[dict(clue, id="Laid", align="ground"),
                                     {k: v for k, v in dict(clue, id="Flat").items() if k != "align"}])).expand(seeds=[0])[0]
    laid, flat = run.resolved_clues(plane)
    assert "rpy_deg" not in flat and laid["ned"] == flat["ned"]
    assert laid["rpy_deg"] == pytest.approx(slope_rpy_deg(plane, 3, -4, 260))  # as a target lying there
    assert "rpy_deg" not in run.resolved_clues()[0]  # no terrain, nothing to lie on


def test_paired_lights_and_frozen_v1(root):
    v1 = Campaign.load(root / "campaigns/forest_sar_v0.1.jsonc")  # lists its scenarios: new ones mustn't join it
    assert {s.id for s in v1.scenarios} == {"forest_clearing_01", "forest_fog_01", "forest_hiker_01",
                                            "forest_hiker_02", "forest_hiker_03"}
    v2 = Campaign.load(root / "campaigns/forest_sar_v0.2.jsonc")
    assert v2.weights == v1.weights
    lights = [(r.scenario_id, r.spec["environment"]["time_of_day"][11:16],
               r.spec["environment"]["weather"].get("fog", 0.0)) for r in v2.runs()]
    assert lights == [("forest_trail_01", "10:30", 0.0), ("forest_trail_01", "14:30", 0.05),
                      ("forest_trail_02", "09:00", 0.0), ("forest_trail_02", "15:30", 0.03)]
    assert len({r.run_id for r in v2.runs()}) == 4


def test_invalid_scenario_rejected(root):
    sc = Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc").spec
    bad = dict(sc, mission="moon_landing")
    with pytest.raises(jsonschema.ValidationError):
        Scenario(bad)


def test_campaign_glob(root):
    c = Campaign.load(root / "campaigns/blocks_v0.1.jsonc")
    assert {s.id for s in c.scenarios} == {"blocks_hiker_01", "blocks_hiker_02"}
    assert c.sim_config_dir.endswith("sim_config")
    assert len(c.runs()) == 3 + 8


def test_exposure_compensation_brightens_every_auto_exposing_camera(root):
    """scene.exposure_ev adds to each camera's own bias; without it the robot config is flown as it is."""
    import copy

    from vivid2.sim.scene_builder import build_scene, robot_config

    def biases(ev):
        run = copy.deepcopy(Scenario.load(root / "scenarios/avalanche/avalanche_sar_07.jsonc").expand()[0])
        run.spec["scene"].pop("exposure_ev")
        if ev is not None:
            run.spec["scene"]["exposure_ev"] = ev
        scene = build_scene(run, str(root / "sim_config"), run.resolved_targets())
        return [c["auto-exposure-bias"] for s in robot_config(scene)["sensors"] for c in s.get("capture-settings", [])
                if "auto-exposure-bias" in c]

    plain = biases(None)
    assert plain and biases(1.0) == pytest.approx([b + 1.0 for b in plain]) and biases(0) == plain
