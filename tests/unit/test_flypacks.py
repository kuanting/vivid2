"""Fly packs (vivid2 fly --export-packs): vivid2 fly scenes as files a packaged game loads without Python."""
import json

import pytest

from conftest import lfs_file
from vivid2 import flypacks, pilot
from vivid2.cli import main


@pytest.fixture
def testyard(root):
    """TestYard's surface model (Git LFS): its scenes check the launch spot against it."""
    return lfs_file(root / "sim_config/maps/TestYard/surface_dsm.npz")


def _scene():
    return {
        "id": "S",
        "actors": [{"type": "robot", "name": "Drone1"}],
        "clock": {"type": "steppable"},
        "spawn-objects": {"sim-packaged": [
            {"name": "Hiker1", "asset-path": "A", "origin": {"xyz": "1.000 2.000 3.000", "rpy-deg": "0 0 90"},
             "scale": "1.000 1.000 1.000", "physics-enabled": False}]},
    }


def test_pack_scene_moves_objects_and_environment_into_preload():
    env = {"time_of_day": "2026-09-28 17:30:00", "weather": {"fog": 0.02, "rain": 0.0}, "wind_ned": [0, -3, 0],
           "sunlight_intensity": None}
    scene = _scene()
    pack = flypacks.pack_scene(scene, env)
    assert "spawn-objects" not in pack  # a client loading the file can't spawn them twice
    assert pack["preload"]["objects"] == scene["spawn-objects"]["sim-packaged"]
    # what runner.apply_environment would set: non-zero weather only, no unset values
    assert pack["preload"]["environment"] == {"time_of_day": "2026-09-28 17:30:00", "weather": {"fog": 0.02}}
    # the wind is a scene setting the sim reads at load (Project AirSim's "wind": {"velocity": "x y z"})
    assert pack["wind"] == {"velocity": "0.000 -3.000 0.000"}
    assert scene["spawn-objects"]  # the input is left alone


def test_pack_scene_without_wind_or_weather():
    pack = flypacks.pack_scene(_scene(), {"wind_ned": [0, 0, 0], "weather": {}})
    assert "wind" not in pack and pack["preload"]["environment"] == {}
    assert flypacks.pack_scene({"id": "S"}, None)["preload"] == {"objects": [], "environment": {}}


def test_pack_scene_refuses_objects_it_cannot_preload():
    scene = _scene()
    scene["spawn-objects"]["from-file"] = [{"name": "x"}]
    with pytest.raises(ValueError, match="from-file"):
        flypacks.pack_scene(scene, {})


def test_difficulty():
    easy = {"map": "TestYard", "people": 1, "search_area_ha": 1.4, "time_of_day": "2026-09-28 12:00:00"}
    assert flypacks.difficulty(easy) == 1
    medium = dict(easy, people=3, search_area_ha=9.0)
    assert flypacks.difficulty(medium) == 2
    hard = dict(medium, search_area_ha=20.0, fog=0.02, time_of_day="2026-09-28 17:30:00")
    assert flypacks.difficulty(hard) == 3


def test_pack_is_the_fly_scene(root, testyard):
    """A pack is exactly what vivid2 fly would load, objects and weather moved into preload."""
    sim = str(root / "sim_config")
    run = pilot.scenario_run(str(root / "scenarios/forest_sar/testyard_hiker_01.jsonc"), 1)
    scene, _ = pilot.pilot_scene(run, sim, "quad")
    pack = flypacks.pack_scene(scene, run.spec["environment"])
    rest = {k: v for k, v in pack.items() if k not in ("preload", "wind")}
    assert rest == {k: v for k, v in scene.items() if k != "spawn-objects"}
    # the search game's people are where the preload spawns them
    mission = rest["actors"][0]["robot-config"]["controller"]["external-controller-api-settings"]["mission"]
    spawned = {o["name"]: [float(x) for x in o["origin"]["xyz"].split()] for o in pack["preload"]["objects"]}
    for t in mission["targets"]:
        assert spawned[t["id"]] == pytest.approx(t["ned"], abs=1e-3)
    assert mission["seed"] == 1


def test_export_packs(root, testyard, tmp_path):
    index = flypacks.export_packs(root, tmp_path, seeds=[0, 1], drones=["quad"], maps=["TestYard"],
                                  progress=lambda _: None)
    assert index == json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert index["format"] == flypacks.PACK_FORMAT and index["drones"] == {"quad": {"name": "VIVID2 quad"}}
    assert set(index["maps"]) == {"TestYard"} and index["maps"]["TestYard"]["air_density_ratio"] < 1.0
    assert index["maps"]["TestYard"]["level"] == "/Game/VIVID2/Maps/TestYard" and index["title_map"] == flypacks.TITLE_MAP
    entries = {e["id"]: e for e in index["entries"]}
    assert entries["free_TestYard"]["kind"] == "free" and entries["free_TestYard"]["packs"] == {
        "quad": ["packs/free_TestYard/quad_s0.json"]}
    hiker = entries["testyard_hiker_01"]
    assert hiker["kind"] == "mission" and hiker["map"] == "TestYard" and hiker["people"] == 1
    assert hiker["timeout_s"] == 420.0 and hiker["tolerance_m"] == 8.0 and hiker["difficulty"] == 1
    assert hiker["title"] == "Test Yard hiker 1" and hiker["brief"]
    assert hiker["packs"]["quad"] == ["packs/testyard_hiker_01/quad_s0.json", "packs/testyard_hiker_01/quad_s1.json"]
    for rel in hiker["packs"]["quad"]:
        pack = json.loads((tmp_path / rel).read_text(encoding="utf-8"))
        assert pack["preload"]["objects"] and pack["clock"]["pause-on-start"] is True
        mission = pack["actors"][0]["robot-config"]["controller"]["external-controller-api-settings"]["mission"]
        assert mission["title"] == "Test Yard hiker 1"  # the pilot's briefing shows it
    # the free flight has no people to find
    free = json.loads((tmp_path / "packs/free_TestYard/quad_s0.json").read_text(encoding="utf-8"))
    settings = free["actors"][0]["robot-config"]["controller"]["external-controller-api-settings"]
    assert "mission" not in settings and free["preload"]["objects"] == []


def test_export_refuses_unknown_maps_and_drones(root, tmp_path):
    with pytest.raises(ValueError, match="unknown maps"):
        flypacks.export_packs(root, tmp_path, maps=["Nowhere"], progress=lambda _: None)
    with pytest.raises(ValueError, match="unknown drone"):
        flypacks.export_packs(root, tmp_path, drones=["blimp"], progress=lambda _: None)


def test_fly_export_packs_cli(root, testyard, tmp_path):
    assert main(["fly", "--export-packs", str(tmp_path), "--pack-maps", "TestYard", "--pack-seeds", "1"]) == 0
    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert {e["id"] for e in index["entries"]} >= {"free_TestYard", "testyard_hiker_01"}
    assert all(len(p) == 1 for e in index["entries"] if e["kind"] == "mission" for p in e["packs"].values())


def test_title_map_is_a_light_forest_map_in_the_forest_build(root):
    """The title screen's map (ForestYard) is flyable, shares ForestSAR's terrain and ships in the forest build."""
    groups = json.loads((root / "unreal/VIVID2Env/package_groups.json").read_text(encoding="utf-8"))
    assert flypacks.TITLE_MAP == "ForestYard" and flypacks.TITLE_MAP in pilot.MAP_BASES
    assert flypacks.TITLE_MAP in groups["groups"]["forest"]
    terrain = json.loads((root / f"sim_config/maps/{flypacks.TITLE_MAP}/terrain.json").read_text(encoding="utf-8"))
    assert terrain["terrain_of"] == "ForestSAR"
    assert pilot.map_run(flypacks.TITLE_MAP).spec["scene"]["map"] == flypacks.TITLE_MAP
