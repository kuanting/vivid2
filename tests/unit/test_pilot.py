"""Manual flight (vivid2 fly): the pilot drones and scenes, without a sim."""
import json

import pytest

from conftest import lfs_file, lfs_pointer
from vivid2 import pilot
from vivid2.cli import main
from vivid2.scenario import load_jsonc


@pytest.fixture
def forest_terrain(root):
    """ForestSAR's terrain (Git LFS): the pilot scenes put the drone and the hikers on it."""
    return lfs_file(root / "sim_config/maps/ForestSAR/terrain_dtm.npz")


def _settings(robot):
    return robot["controller"]["external-controller-api-settings"]


def _views(robot):
    """Streaming camera id -> (width, height)."""
    return {x["id"]: (c["width"], c["height"]) for x in robot["sensors"] if x.get("type") == "camera"
            for c in x["capture-settings"] if c.get("streaming-enabled")}


def test_air_density_ratio():
    assert pilot.air_density_ratio(0.0) == pytest.approx(1.0)
    assert pilot.air_density_ratio(2243.0) == pytest.approx(0.802, abs=0.002)  # ForestSAR's launch clearing
    assert pilot.air_density_ratio(-50.0) == pytest.approx(1.0)


def test_quad_is_the_benchmark_airframe_with_the_pilot_controller(root):
    bench = load_jsonc(root / "sim_config/robot_vivid_quad.jsonc")
    quad = pilot.quad_pilot_robot(bench, 0.8)
    # same body, rotors and sensor mounts as the benchmark quad
    assert quad["links"] == bench["links"] and quad["joints"] == bench["joints"]
    assert quad["actuators"] == bench["actuators"]
    for a, b in zip(quad["sensors"], bench["sensors"]):
        assert a["id"] == b["id"] and a.get("origin") == b.get("origin")
    s = _settings(quad)
    assert quad["controller"]["type"] == "external-controller-api"
    assert s["factory"] == "pilot-fc" and s["fc-profile"] == "vivid_quad" and s["modes"] == ["angle"]
    assert s["actuator-order"] == bench["controller"]["simple-flight-api-settings"]["actuator-order"]
    assert s["air-density-ratio"] == 0.8 and s["gimbal-cameras"] == ["Payload", "PayloadPreview"]
    # Tab cycles same-sized views; nothing else streams
    assert _views(quad) == {"Chase": (1280, 720), "PayloadPreview": (1280, 720), "Front": (1280, 720)}
    # the benchmark robot itself is untouched
    assert bench["controller"]["type"] == "simple-flight-api"


def test_fpv5_robot(root):
    robot = pilot.pilot_robot("fpv5", str(root / "sim_config"), 0.9)
    s = _settings(robot)
    assert s["factory"] == "pilot-fc" and "acro" in s["modes"] and s["air-density-ratio"] == 0.9
    assert "mission" not in s
    assert _views(robot) == {"FPV": (1280, 720), "Chase": (1280, 720)}
    # the props, for the plugin's motor sound
    assert s["motor-sound"] == {"blades": 3, "max-rpm": 30000.0, "propeller-diameter": 0.127}
    quad = _settings(pilot.pilot_robot("quad", str(root / "sim_config")))
    assert quad["motor-sound"] == {"blades": 2, "max-rpm": pytest.approx(6396.667), "propeller-diameter": 0.2286}
    # a drone landed on a slope takes off again
    assert s["arming-max-tilt-deg"] == quad["arming-max-tilt-deg"] == pilot.ARM_MAX_TILT_DEG == 45.0
    with pytest.raises(ValueError):
        pilot.pilot_robot("glider", str(root / "sim_config"))


@pytest.mark.parametrize("drone", ["fpv5", "quad"])
def test_view_size_sets_every_view_only(root, drone):
    robot = pilot.pilot_robot(drone, str(root / "sim_config"), stream_size=(1920, 1080))
    views = _views(robot)
    assert views and set(views.values()) == {(1920, 1080)}
    if drone == "quad":  # the scored search camera keeps its benchmark size
        payload = next(x for x in robot["sensors"] if x["id"] == "Payload")["capture-settings"][0]
        assert (payload["width"], payload["height"]) == (1920, 1440)


def test_parse_view_size():
    assert pilot.parse_view_size("1280x720") == (1280, 720)
    assert pilot.parse_view_size("1920X1080") == (1920, 1080)
    for bad in ("1280", "1280x", "wide", "100x50", "8000x4000"):
        with pytest.raises(ValueError):
            pilot.parse_view_size(bad)


@pytest.mark.parametrize("drone", ["fpv5", "quad"])
def test_map_scene_lands_the_drone_at_the_clearing(root, forest_terrain, drone):
    scene, info = pilot.pilot_scene(pilot.map_run("ForestSAR"), str(root / "sim_config"), drone)
    actor = scene["actors"][0]
    assert actor["start-landed"] is True
    # ground at the origin is 257.665 m below NED zero (scene_forest_sar.jsonc)
    z = float(actor["origin"]["xyz"].split()[2])
    assert z == pytest.approx(-257.665 - pilot.DRONES[drone]["spawn_height_m"], abs=0.05)
    assert scene["clock"]["step-ns"] == 2_000_000 and scene["clock"]["real-time-update-rate"] == 500_000
    assert info["targets"] == [] and info["air_density_ratio"] == pytest.approx(0.802, abs=0.003)
    assert _settings(actor["robot-config"])["air-density-ratio"] == pytest.approx(0.802, abs=0.003)
    with pytest.raises(ValueError, match="unknown map"):
        pilot.map_run("Blocks")


def test_scenario_scene_has_its_hikers(root, forest_terrain):
    run = pilot.scenario_run(str(root / "scenarios/forest_sar/forest_clearing_01.jsonc"), seed=1)
    scene, info = pilot.pilot_scene(run, str(root / "sim_config"), "fpv5")
    names = [o["name"] for o in scene["spawn-objects"]["sim-packaged"]]
    assert info["targets"] == ["Hiker1", "Hiker2"] and {"Hiker1", "Hiker2", "Decoy1"} <= set(names)
    # the 5-inch has no Payload camera: nothing is annotated on it
    assert not any("annotation-settings" in x for x in scene["actors"][0]["robot-config"]["sensors"])
    bare, info = pilot.pilot_scene(run, str(root / "sim_config"), "quad", with_targets=False)
    assert info["targets"] == [] and bare["spawn-objects"]["sim-packaged"] == []
    on_fire = pilot.scenario_run(str(root / "scenarios/forest_sar/forest_clearing_01.jsonc"), map_name="ForestFire")
    assert on_fire.spec["scene"]["map"] == "ForestFire"


def test_team_scenarios_fly_their_one_drone_variant(root):
    from vivid2.scenario import Scenario

    path = root / "scenarios/forest_team/forest_team_01.jsonc"
    assert pilot.scenario_run(str(path)).fleet_size == 1  # the sweep's first combination
    team = Scenario.load(path).expand(seeds=[0], extra_sweep={"fleet.size": [4]})[0]
    with pytest.raises(ValueError, match="team"):
        pilot.pilot_scene(team, str(root / "sim_config"), "quad")


def test_fly_print_scene(root, forest_terrain, capsys):
    assert main(["fly", "--map", "ForestSAR_Dense", "--drone", "quad", "--print-scene"]) == 0
    out = capsys.readouterr().out
    scene = json.loads(out[out.index("\n{") + 1:])
    assert scene["id"] == "VIVID2Pilot"
    # the client must not resume the clock: the pilot plugin paces it (no free-running jump at load)
    assert scene["clock"]["pause-on-start"] is True
    assert "view 1280x720" in out
    assert main(["fly", "--drone", "quad", "--print-scene"]) == 2  # needs --map or --scenario
    assert main(["fly", "--map", "ForestSAR", "--view-size", "1920x1080", "--print-scene"]) == 0
    out = capsys.readouterr().out
    robot = next(a for a in json.loads(out[out.index("\n{") + 1:])["actors"] if a.get("type") == "robot")
    assert _views(robot["robot-config"]) == {"FPV": (1920, 1080), "Chase": (1920, 1080)}
    assert main(["fly", "--map", "ForestSAR", "--view-size", "huge", "--print-scene"]) == 2


def test_launch_needs_the_pilot_plugin(tmp_path):
    state = {"engine_dir": str(tmp_path), "uproject": "VIVID2Env.uproject", "pilot_plugin": None}
    with pytest.raises(RuntimeError, match="pilot plugin"):
        pilot.launch_command(state, "ForestSAR")
    state["pilot_plugin"] = "C:/x/FpvPilot"
    cmd = pilot.launch_command(state, "ForestSAR", ["-FpvPilotFlightTest"])
    assert cmd[2:4] == ["/Game/VIVID2/Maps/ForestSAR", "-game"] and cmd[-1] == "-FpvPilotFlightTest"


# -- every map ------------------------------------------------------------------------------------

def _lfs_missing(root, map_name):
    """The name of the map's Git LFS file a pilot scene loads but that is not checked out, or None: its terrain
    model (flat maps have none) and its surface model (roofs and water), when it has one."""
    from vivid2.damage.gt import gt_paths

    meta = root / "sim_config/maps" / map_name / "terrain.json"
    if meta.exists():
        source = json.loads(meta.read_text(encoding="utf-8")).get("terrain_of", map_name)
        dtm = root / "sim_config/maps" / source / "terrain_dtm.npz"
        if not dtm.exists() or lfs_pointer(dtm):
            return dtm.name
    surface = gt_paths(root / "sim_config", map_name)["surface"]
    if surface.exists() and lfs_pointer(surface):
        return surface.name
    return None


def _terrain_for(root, map_name):
    """Skip unless the map's terrain and surface models (Git LFS) are checked out."""
    missing = _lfs_missing(root, map_name)
    if missing:
        pytest.skip(f"{map_name}'s {missing} is stored in Git LFS and not checked out")


def test_every_packaged_map_can_be_flown(root):
    groups = json.loads((root / "unreal/VIVID2Env/package_groups.json").read_text(encoding="utf-8"))
    maps = set(groups["every_build"]) | {m for g in groups["groups"].values() for m in g}
    assert set(pilot.MAP_BASES) == maps
    assert set(pilot.MAP_STARTS) <= maps


@pytest.mark.parametrize("map_name", sorted(pilot.MAP_BASES))
def test_map_flight_starts_on_flat_clear_ground(root, map_name):
    from vivid2.damage.gt import surface_model
    from vivid2.terrain import load_for_run

    _terrain_for(root, map_name)
    sim_config = str(root / "sim_config")
    run = pilot.map_run(map_name)
    scene, info = pilot.pilot_scene(run, sim_config, "fpv5")
    terrain, _ = load_for_run(sim_config, run.spec)
    surface, _ = surface_model(sim_config, map_name)
    n, e, z = info["start_ned"]
    relief, clutter = pilot.launch_quality(terrain, n, e, surface)
    assert relief <= pilot.MAX_LAUNCH_RELIEF_M and clutter <= pilot.MAX_LAUNCH_CLUTTER_M
    assert z == pytest.approx(float(terrain.down_at(n, e)) - pilot.DRONES["fpv5"]["spawn_height_m"], abs=0.02)
    assert info["start_moved_m"] <= pilot.MAP_LAUNCH_RADIUS_M and info["game"] is None
    assert info["map"] == map_name and 0.75 < info["air_density_ratio"] < 0.85  # all maps sit near 2 km


def test_avalanche_start_leaves_the_avalanche_track(root):
    _terrain_for(root, "Avalanche")
    run = pilot.scenario_run(str(root / "scenarios/avalanche/avalanche_sar_01.jsonc"))
    _, info = pilot.pilot_scene(run, str(root / "sim_config"), "quad")
    # the scenario's pad (175, -425) has an 11 deg slope: the drone moves to flat ground nearby
    assert 0 < info["start_moved_m"] <= pilot.SCENARIO_LAUNCH_RADIUS_M


def test_landslide_scene_puts_clues_and_roof_people_on_the_surface(root):
    from vivid2.damage.gt import surface_model
    from vivid2.terrain import load_for_run

    _terrain_for(root, "Landslide")
    sim_config = str(root / "sim_config")
    run = pilot.scenario_run(str(root / "scenarios/landslide/landslide_sar_01.jsonc"))
    scene, info = pilot.pilot_scene(run, sim_config, "quad")
    terrain, _ = load_for_run(sim_config, run.spec)
    surface, _ = surface_model(sim_config, "Landslide")
    spawned = {o["name"]: [float(v) for v in o["origin"]["xyz"].split()] for o in scene["spawn-objects"]["sim-packaged"]}
    for clue in info["clues"]:  # on the ground, not at their authored height (hundreds of metres off)
        n, e, z = spawned[clue]
        assert abs(z - float(terrain.down_at(n, e))) < 2.0
    n, e, z = spawned["Roof1"]  # snap "surface": on the roof, well above the ground
    assert float(terrain.down_at(n, e)) - z > 3.0 and abs(z - float(surface.down_at(n, e))) < 2.0
    bare, info = pilot.pilot_scene(run, sim_config, "quad", with_targets=False)
    assert info["clues"] == [] and info["game"] is None


# -- the search game ------------------------------------------------------------------------------

def _mission(scene):
    return _settings(scene["actors"][0]["robot-config"]).get("mission")


def test_scenario_flight_carries_the_search_game(root, forest_terrain):
    run = pilot.scenario_run(str(root / "scenarios/forest_sar/forest_hiker_03.jsonc"), seed=2)
    scene, info = pilot.pilot_scene(run, str(root / "sim_config"), "quad")
    m = _mission(scene)
    spawned = {o["name"]: [float(v) for v in o["origin"]["xyz"].split()] for o in scene["spawn-objects"]["sim-packaged"]}
    # the people and decoys are where the scene spawns them (jittered with the seed)
    assert [x["id"] for x in m["targets"]] == ["Hiker1", "Hiker2", "Hiker3"]
    for x in m["targets"] + m["decoys"]:
        assert x["ned"] == pytest.approx(spawned[x["id"]], abs=0.002)
    assert m["id"] == "forest_hiker_03" and m["seed"] == 2 and m["map"] == "ForestSAR"
    assert m["tolerance-m"] == 10.0 and m["timeout-s"] == 1200.0 and m["rules"] == "arcade"
    assert m["brief"].startswith("A family of three") and len(m["search-area"]) == 4
    assert m["start-ned"] == pytest.approx(info["start_ned"], abs=0.006)  # the console rounds to cm
    assert info["game"] == {"rules": "arcade", "people": 3, "tolerance_m": 10.0, "timeout_s": 1200.0,
                            "crash_speed_mps": 3.0}  # the quad's
    keys = pilot.game_keys(info)
    assert "3 people" in keys and "10 m" in keys and "20:00" in keys and "+15 s" in keys
    assert "Land anywhere" in keys and "faster than 3 m/s" in keys
    # benchmark rules; no game when asked, or without people
    scene, info = pilot.pilot_scene(run, str(root / "sim_config"), "fpv5", rules="benchmark")
    assert _mission(scene)["rules"] == "benchmark" and "ends the mission" in pilot.game_keys(info)
    assert _mission(pilot.pilot_scene(run, str(root / "sim_config"), "quad", game=False)[0]) is None
    assert _mission(pilot.pilot_scene(run, str(root / "sim_config"), "quad", with_targets=False)[0]) is None
    with pytest.raises(ValueError, match="rules"):
        pilot.pilot_scene(run, str(root / "sim_config"), "quad", rules="easy")


def test_test_yard_mission_uses_its_tolerance(root):
    _terrain_for(root, "TestYard")
    run = pilot.scenario_run(str(root / "scenarios/forest_sar/testyard_hiker_01.jsonc"))
    scene, info = pilot.pilot_scene(run, str(root / "sim_config"), "quad")
    assert _mission(scene)["tolerance-m"] == 8.0 and info["game"]["people"] == 1
    assert "1 person" in pilot.game_keys(info) and "faster than 3 m/s" in pilot.game_keys(info)  # the quad's


def test_fly_list(root, capsys):
    assert main(["fly", "--list"]) == 0
    out = capsys.readouterr().out
    for map_name in pilot.MAP_BASES:
        assert f"--map {map_name}" in out
    assert "scenarios/forest_sar/testyard_hiker_01.jsonc" in out and "1 person" in out
    if _lfs_missing(root, "TestYard"):  # without its surface model the list says so instead of failing
        assert "--map TestYard: free flight, terrain not pulled (git lfs pull)" in out
    else:
        assert "air density x0.82" in out  # TestYard, about 2,000 m up
    assert "golden_hour_01.jsonc" in out and "team only" in out
