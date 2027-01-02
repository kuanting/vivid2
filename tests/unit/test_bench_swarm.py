"""Scenes and summaries of tools/bench_swarm.py (the swarm benchmark), without a simulator."""
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import lfs_file
from vivid2.scenario import Scenario
from vivid2.sim.scene_builder import UNREAD_SENSOR_TYPES, lean_robot, puppet_robot
from vivid2.terrain import load_for_run

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import bench_swarm as bs  # noqa: E402

SCENARIO = "scenarios/forest_sar/forest_hiker_01.jsonc"


@pytest.fixture
def forest(root):
    lfs_file(root / "sim_config/maps/ForestSAR/terrain_dtm.npz")  # the scenes stand on ForestSAR's terrain
    run = Scenario.load(root / SCENARIO).expand(seeds=[0])[0]
    sim_cfg = str(root / "sim_config")
    terrain, _ = load_for_run(sim_cfg, run.spec)
    return run, sim_cfg, terrain


def _robots(scene):
    return [a for a in scene["actors"] if a["type"] == "robot"]


def _sensor_types(actor):
    return {s["type"] for s in actor["robot-config"]["sensors"]}


def _cameras(actor):
    return {s["id"]: s for s in actor["robot-config"]["sensors"] if s["type"] == "camera"}


@pytest.mark.parametrize("n", [1, 2, 4, 7, 16, 100, 128])
def test_grid_is_centred_square_and_evenly_spaced(n):
    g = np.array(bs.grid_offsets(n, 10.0))
    assert len(g) == n
    assert len({tuple(p) for p in g}) == n
    cols = int(np.ceil(np.sqrt(n)))
    assert len(set(g[:, 1])) == min(n, cols)
    rows = int(np.ceil(n / cols))
    assert g[:, 0].min() + g[:, 0].max() == pytest.approx(0.0)
    assert g[:, 1].min() + g[:, 1].max() == pytest.approx(0.0)
    assert g[:, 0].max() - g[:, 0].min() == pytest.approx((rows - 1) * 10.0)
    if n > 1:
        d = np.linalg.norm(g[:, None] - g[None], axis=-1)
        assert d[d > 0].min() == pytest.approx(10.0)


def test_grid_of_none():
    assert bs.grid_offsets(0, 10.0) == []


def test_lean_robot_drops_only_the_unread_sensors(forest):
    run, sim_cfg, terrain = forest
    scene, _ = bs.swarm_scene(run, sim_cfg, terrain, 1)
    full = scene["actors"][0]["robot-config"]
    lean = lean_robot(full)
    assert not _sensor_types({"robot-config": lean}) & set(UNREAD_SENSOR_TYPES)
    assert [s["id"] for s in lean["sensors"]] == [s["id"] for s in full["sensors"] if s["type"] == "camera"]
    assert lean["controller"] == full["controller"] and lean["actuators"] == full["actuators"]
    assert lean_robot(full, keep_cameras=["Chase"])["sensors"] == [s for s in lean["sensors"] if s["id"] == "Chase"]
    assert lean_robot(full, keep_cameras=[])["sensors"] == []
    assert any(s["type"] == "imu" for s in full["sensors"])  # the input is not changed


def test_puppet_robot_is_non_physics_without_controller_or_collision(forest):
    run, sim_cfg, terrain = forest
    scene, _ = bs.swarm_scene(run, sim_cfg, terrain, 1)
    full = scene["actors"][0]["robot-config"]
    p = puppet_robot(full)
    assert p["physics-type"] == "non-physics"
    assert "controller" not in p and "actuators" not in p
    assert all(link["collision"] == {"enabled": False} for link in p["links"])
    assert all(j["type"] == "fixed" for j in p["joints"])
    assert p["sensors"] == full["sensors"]
    assert full["physics-type"] == "fast-physics" and "controller" in full


@pytest.mark.parametrize("sensors", bs.SENSOR_SETS)
def test_authority_scene_has_n_drones_on_the_ground_and_one_live_view(forest, sensors):
    run, sim_cfg, terrain = forest
    scene, pos = bs.swarm_scene(run, sim_cfg, terrain, 16, sensors=sensors, spacing_m=12.0)
    robots = _robots(scene)
    assert [a["name"] for a in robots] == [f"Drone{i + 1}" for i in range(16)]
    assert len(pos) == 16
    start = run.spec["dut_start"]["ned"]
    for a, p in zip(robots, pos):
        assert [float(v) for v in a["origin"]["xyz"].split()] == pytest.approx(p, abs=1e-3)
        ground = float(terrain.down_at(p[0], p[1]))
        assert p[2] - ground == pytest.approx(start[2] - run.authored_ground_down_m, abs=1e-6)
        assert a["robot-config"]["physics-type"] == "fast-physics"
    streaming = [a["name"] for a in robots
                 if any(c.get("streaming-enabled") for c in _cameras(a).get("Chase", {}).get("capture-settings", []))]
    assert streaming == ["Drone1"]
    cams = set(_cameras(robots[0]))
    if sensors == "authority":
        assert cams == {"Chase"}
    elif sensors == "worker":
        assert cams == {"Payload", "Chase"}
    else:
        assert {"Payload", "Chase"} <= cams
    if sensors == "full":
        assert set(UNREAD_SENSOR_TYPES) <= _sensor_types(robots[0])
    else:
        assert not _sensor_types(robots[0]) & set(UNREAD_SENSOR_TYPES)
    # targets and decoys stay in the scene
    assert {o["name"] for o in scene["spawn-objects"]["sim-packaged"]} >= {"Hiker1", "Decoy1"}


def test_photo_scene_holds_puppets_on_a_survey_plane_with_the_payload_set(forest):
    run, sim_cfg, terrain = forest
    scene, pos = bs.swarm_scene(run, sim_cfg, terrain, 9, sensors="lean", physics="none", altitude_m=55.0,
                                res=(640, 480), types=[0])
    start = run.spec["dut_start"]["ned"]
    plane = float(terrain.down_at(start[0], start[1])) - 55.0
    assert all(p[2] == pytest.approx(plane) for p in pos)
    for a in _robots(scene):
        assert a["robot-config"]["physics-type"] == "non-physics"
        payload = _cameras(a)["Payload"]
        for c in payload["capture-settings"]:
            assert (c["width"], c["height"]) == (640, 480)
            assert c["capture-enabled"] == (c["image-type"] == 0)
        assert payload["annotation-settings"]["enabled"]


def test_capture_settings_reject_unknown_cameras_and_types(forest):
    run, sim_cfg, terrain = forest
    scene, _ = bs.swarm_scene(run, sim_cfg, terrain, 1)
    robot = scene["actors"][0]["robot-config"]
    with pytest.raises(ValueError, match="no camera"):
        bs.set_capture(robot, "Nope", (1, 1))
    with pytest.raises(ValueError, match="image types \\[5\\]"):
        bs.set_capture(robot, "Payload", types=[0, 5])


def test_clock_override_and_bad_options(forest):
    run, sim_cfg, terrain = forest
    scene, _ = bs.swarm_scene(run, sim_cfg, terrain, 2, update_rate_ns=100000)
    assert scene["clock"]["real-time-update-rate"] == 100000
    assert scene["clock"]["step-ns"] == 3000000
    with pytest.raises(ValueError):
        bs.swarm_scene(run, sim_cfg, terrain, 2, sensors="most")
    with pytest.raises(ValueError):
        bs.swarm_scene(run, sim_cfg, terrain, 2, physics="unreal")


def test_parsers():
    assert bs.parse_res("1920x1440") == (1920, 1440)
    assert bs.parse_types("3, 0,1") == [0, 1, 3]
    args = bs.build_parser().parse_args(["photos", "--out", "x", "--res", "640x480", "--types", "0", "0,1,3"])
    assert args.res == ["640x480"] and args.types == ["0", "0,1,3"] and args.drones == 24
    args = bs.build_parser().parse_args(["authority", "--out", "x", "--sizes", "1", "100"])
    assert args.sizes == [1, 100] and args.sensors == ["full", "lean", "authority"]


def _batch(n, wall, ok=True):
    return {"n": n, "ok": [ok] * n, "errors": [] if ok else ["e"], "bytes": [1_000_000] * n,
            "decode_s": [0.002] * n, "stamp_after_request_s": [0.1] * n, "wall_s": wall,
            "wall_step_s": 0.3, "arrival_after_step_s": [0.05 * (i + 1) for i in range(n)]}


def test_summary_and_per_photo_fit():
    rows = [bs.summarise_batches([_batch(k, 0.5 + 0.25 * k), _batch(k, 0.5 + 0.25 * k)]) for k in (1, 2, 4, 8)]
    assert rows[2]["k"] == 4 and rows[2]["batches_ok"] == 2 and rows[2]["photos_ok"] == 8
    assert rows[2]["photos_per_s"] == pytest.approx(4 / 1.5, abs=0.01)
    assert rows[2]["mb_per_photo"] == 1.0 and rows[2]["decode_ms_per_photo"] == 2.0
    fit = bs.per_photo_cost(rows)
    assert fit == {"fixed_s": 0.5, "per_photo_s": 0.25}
    failed = bs.summarise_batches([_batch(16, 30.0, ok=False)])
    assert failed["batches_ok"] == 0 and failed["errors"] and failed["photos_per_s"] == 0
    assert bs.per_photo_cost(rows + [failed]) == fit  # failed sizes are left out of the fit
    assert bs.per_photo_cost(rows[:1]) is None


def test_markdown_tables():
    bench = {"host": {"gpu": "GPU"},
             "authority": [{"sensors": "lean", "n": 4, "load_s": 3.0, "gpu_mib": 100, "rtf": 0.9, "sim_s": 5.0,
                            "wall_s": 5.5}],
             "photos": [{"res": "640x480", "types": [0], "drones": 4, "load_s": 2.0, "gpu_mib": 1,
                         "rows": [bs.summarise_batches([_batch(2, 1.0)])], "fit": None}]}
    bench["authority"].append({"sensors": "lean", "n": 64, "skipped": "too big"})
    bench["photos"].append({"res": "1920x1440", "types": [0, 1, 3], "drones": 24, "skipped": "too big", "rows": []})
    md = bs.markdown(bench)
    assert "| lean | 4 | 3.0 | None | 100 | 0.9 | 5.0 | 5.5 |  |" in md
    assert "| lean | 64 | None | None | None | None | None | None | too big |" in md
    assert "## Photos: 640x480 types [0], 4 puppets" in md
    assert "## Photos: 1920x1440 types [0, 1, 3]: skipped, too big" in md


def test_memory_prediction_is_a_line_through_the_loads():
    pts = [(1, 2000), (16, 5000), (32, 8200)]
    assert bs.predict_private_mib(pts, 64) == pytest.approx(14550, rel=0.02)
    assert bs.predict_private_mib(pts[:1], 64) is None
    assert bs.predict_private_mib([(4, 100), (4, 120)], 8) is None
    assert bs.predict_private_mib([(1, 900), (8, 800)], 100) == 900  # never a falling line


def test_memory_check_skips_loads_that_would_eat_the_reserve():
    pts = [(1, 2000), (32, 8200)]  # 200 MiB a drone
    # 64 drones: about 14,800 MiB, 6,600 more than the 8,200 held now
    assert bs.memory_check(pts, 64, 8200, 20000, 8192) is None
    why = bs.memory_check(pts, 64, 8200, 12000, 8192)
    assert why and "64 drones" in why
    assert "commit free" in bs.memory_check([], 4, None, 4000, 8192)
    assert bs.memory_check([], 4, None, 50000, 8192) is None  # nothing to predict from
    assert bs.memory_check(pts, 64, None, None, 8192) is None  # not on Windows / not local
    assert bs.commit_free_mib() is None or bs.commit_free_mib() > 0


def test_the_split_sweep_parses_and_reports(tmp_path):
    args = bs.build_parser().parse_args(["split", "--cluster", "sim_config/cluster_local2.jsonc", "--out", str(tmp_path)])
    assert args.func is bs.sweep_split and args.encodings == ["raw", "lossless", "jpeg"]
    assert args.timings == ["lockstep", "realtime"]
    row = {"encoding": "jpeg", "timing": "realtime", "k": 4, "batches": 2, "batches_ok": 2, "wall_s_mean": 0.5,
           "wall_s_p95": 0.6, "photos_per_s": 8.0, "mb_per_photo": 1.3, "decode_ms_per_photo": 30.0,
           "latency_s_p50": 0.55, "latency_s_max": 0.7, "relay_hz": 29.5}
    md = bs.markdown({"split": [{"res": "1920x1440", "types": [0, 1, 3], "drones": 8, "workers": ["w1", "w2"],
                                 "load_s": 20.0, "rows": [row]}, {"skipped": "only 100 MiB of commit free"}]})
    assert "| jpeg | realtime | 4 | 2/2 |" in md and "0.55 / 0.7" in md and "skipped, only 100 MiB" in md
