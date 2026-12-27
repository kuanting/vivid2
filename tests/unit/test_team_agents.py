"""The reference team: strips at one survey height, transit layers, the pads' keep-out circle, shared finds."""
import json

import numpy as np
import pytest

from fleet_fakes import fly_team
from vivid2.registry import AgentFactory
from vivid2.scenario import Scenario
from vivid2.stack.base import DistributedTeam
from vivid2.stack.reference.planners import LawnmowerPlanner, StripPlanner
from vivid2.stack.reference.team import KEEP_OUT_MARGIN_M, TeamOf, TeamSearchAgent, around, layer_m
from vivid2.runner import mission_spec


def _run(root, size, comms=None, scenario="blocks_hiker_02"):
    sc = Scenario.load(root / f"scenarios/forest_sar/{scenario}.jsonc")
    run = sc.expand(seeds=[0], extra_sweep={"fleet.size": [size]})[0]
    if comms:
        run.spec["comms"] = comms
    return run


def _events(run_dir, kind):
    rows = [json.loads(l) for l in (run_dir / "events.jsonl").read_text().splitlines()]
    return [r for r in rows if r.get("kind") == kind]


def test_strips_split_the_lanes_of_one_lawnmower(root):
    run = _run(root, 1)
    m = mission_spec(run, camera={"width": 960, "height": 720, "fov_deg": 80.0})
    one = LawnmowerPlanner().plan(m, 80.0, (960, 720))
    lanes = [sorted({round(w[1], 6) for w in StripPlanner(i, 3).plan(m, 80.0, (960, 720))}) for i in range(3)]
    e_min, e_max = -80.0, 80.0
    edges = np.linspace(e_min, e_max, 4)
    for i, ls in enumerate(lanes):
        assert ls and edges[i] < min(ls) and max(ls) < edges[i + 1]  # each strip's lanes stay in the strip
    assert sum(len(l) for l in lanes) >= len({round(w[1], 6) for w in one})  # no fewer lanes than one drone
    assert StripPlanner(0, 1).plan(m, 80.0, (960, 720)) == one


def test_the_factory_builds_teams(root):
    run = _run(root, 3)
    central = AgentFactory("coverage_gt", {"team": "central"})
    team = central(run)
    assert isinstance(team, TeamOf) and central.name == "coverage_gt-central" and len(team.agents) == 3
    assert all(isinstance(a, TeamSearchAgent) for a in team.agents)
    assert [(a.index, a.planner.part, a.planner.parts) for a in team.agents] == [(0, 0, 3), (1, 1, 3), (2, 2, 3)]
    d = team.describe()
    assert d["agent"] == "coverage_gt-central" and d["team_mode"] == "central" and d["team"]["size"] == 3
    dist = AgentFactory("coverage_gt", {"team": "dist", "verify": "on"})
    assert isinstance(dist(run), DistributedTeam) and dist.name == "coverage_gt-verify-dist"
    with pytest.raises(ValueError):
        AgentFactory("survey", {"team": "central"})
    with pytest.raises(ValueError):
        AgentFactory("coverage_gt", {"team": "swarm"})


CAMERA = {"width": 320, "height": 240, "fov_deg": 80.0}  # the FakeFleet's camera


def _trajectories(run_dir):
    rows = [json.loads(l) for l in (run_dir / "trajectory.jsonl").read_text().splitlines()]
    out = {}
    for r in rows:
        out.setdefault(r["drone"], []).append(r["pos"])
    return {d: np.asarray(v, float) for d, v in out.items()}


def _check_flight_plan(run, run_dir, size):
    """Survey at one height in disjoint strips, transit a layer apart, cross the pads' circle radially."""
    start = run.resolved_start()
    m = mission_spec(run, start, None, CAMERA, datum_ned=start)
    survey_down = m.ground_down_m - m.altitude_m
    paths = _events(run_dir, "path_start")
    surveys, transits = {}, {}
    for e in paths:
        zs = {round(w[2], 6) for w in e["waypoints"]}
        if zs == {round(survey_down, 6)}:
            surveys.setdefault(e["drone"], e)
        elif e["drone"] not in transits and len(zs) == 1:
            transits[e["drone"]] = zs.pop()
    assert len(surveys) == size and len(transits) == size  # every drone surveys at the lone drone's height
    spans = sorted((min(w[1] for w in e["waypoints"]), max(w[1] for w in e["waypoints"])) for e in surveys.values())
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))  # strips don't overlap
    heights = sorted(survey_down - z for z in transits.values())  # metres above the survey height
    assert heights[0] >= layer_m(m) - 1e-6 and all(b - a >= layer_m(m) - 1e-6 for a, b in zip(heights, heights[1:]))
    # Inside the pads' keep-out circle a drone is only ever on its own pad's line out of it.
    pads = {d["id"]: np.asarray(d["ned"][:2], float) for d in run.resolved_fleet()}
    c = np.mean(list(pads.values()), axis=0)
    r = max(np.linalg.norm(p - c) for p in pads.values()) + KEEP_OUT_MARGIN_M
    for d, pos in _trajectories(run_dir).items():
        u = (pads[d] - c) / np.linalg.norm(pads[d] - c)
        inside = pos[np.linalg.norm(pos[:, :2] - c, axis=1) < 0.9 * r][:, :2] - c
        off_line = np.abs(inside[:, 0] * u[1] - inside[:, 1] * u[0])  # distance from the pad's ray
        assert len(inside) and off_line.max() < 0.5 and (inside @ u).min() > -0.5, d


@pytest.mark.parametrize("mode,size", [("central", 2), ("dist", 4)])
def test_a_team_finds_everyone_safely_from_its_own_strips(tmp_path, root, mode, size):
    run = _run(root, size, comms={"range_m": 1000, "latency_s": 0.2})
    agent = AgentFactory("coverage_gt", {"team": mode})(run)
    r = fly_team(tmp_path, run, agent)
    mi, s, t = r["metrics"]["mission"], r["metrics"]["safety"], r["metrics"]["team"]
    assert mi["success"] and mi["false_alarms"] == 0
    assert s["collisions"] == 0 and s["returned_home"] and s["separation_violation_s"] == 0.0
    assert s["min_separation_m"] >= 5.0
    assert t["size"] == size and t["drones_used"] == size and t["all_found"]
    _check_flight_plan(run, tmp_path / agent.name / run.run_id, size)
    if mode == "dist":
        assert t["comms"]["messages"] > 0 and t["comms"]["lost"] == {}


def test_four_drones_on_the_team_scenario_keep_apart_and_scale(tmp_path, root):
    one = _run(root, 1, scenario="../forest_team/forest_team_01")
    four = _run(root, 4, scenario="../forest_team/forest_team_01")
    r1 = fly_team(tmp_path / "one", one, AgentFactory("coverage_gt", {"team": "central"})(one))
    agent = AgentFactory("coverage_gt", {"team": "dist"})(four)
    r4 = fly_team(tmp_path / "four", four, agent)
    s = r4["metrics"]["safety"]
    assert s["collisions"] == 0 and s["separation_violation_s"] == 0.0 and s["returned_home"]
    assert r4["metrics"]["team"]["all_found"]
    assert r4["metrics"]["team"]["time_to_find_all_s"] < r1["metrics"]["team"]["time_to_find_all_s"] / 2
    _check_flight_plan(four, tmp_path / "four" / agent.name / four.run_id, 4)


def test_a_team_is_faster_than_one_drone(tmp_path, root):
    one = fly_team(tmp_path / "one", _run(root, 1), AgentFactory("coverage_gt", {"team": "central"})(_run(root, 1)))
    two = fly_team(tmp_path / "two", _run(root, 2), AgentFactory("coverage_gt", {"team": "central"})(_run(root, 2)))
    assert one["metrics"]["mission"]["success"] and two["metrics"]["mission"]["success"]
    assert two["metrics"]["team"]["time_to_find_all_s"] < one["metrics"]["team"]["time_to_find_all_s"]


def test_out_of_radio_range_drones_cannot_share_but_raise_no_false_alarms(tmp_path, root):
    run = _run(root, 2, comms={"range_m": 5, "latency_s": 0.2})
    agent = AgentFactory("coverage_gt", {"team": "dist"})(run)
    r = fly_team(tmp_path, run, agent)
    assert r["metrics"]["mission"]["success"] and r["metrics"]["mission"]["false_alarms"] == 0
    assert r["metrics"]["team"]["comms"]["lost"].get("range", 0) > 0


def test_team_photos_fall_on_one_beat_so_they_share_batches(tmp_path, root):
    run = _run(root, 4)
    agent = AgentFactory("coverage_gt", {"team": "central"})(run)
    fly_team(tmp_path, run, agent)
    frames = [json.loads(l) for l in (tmp_path / agent.name / run.run_id / "frames.jsonl").read_text().splitlines()]
    # A photo is asked for on the beat (whole seconds) and stamped one capture step later. Only each
    # drone's first photo, as it reaches its strip, may fall between beats.
    on_beat = [f for f in frames if abs((f["t"] / 1e9 - 0.25) % 1.0) < 1e-6]
    assert len(frames) - len(on_beat) <= 4
    by_t = {}
    for f in frames:
        by_t.setdefault(f["t"], set()).add(f["drone"])
    assert max(len(d) for d in by_t.values()) == 4  # all four in one batch while all survey


def test_legs_across_the_pads_circle_go_around_it():
    c = np.array([0.0, 0.0])
    path = [[-50.0, 5.0, -60.0], [50.0, 5.0, -60.0], [50.0, 30.0, -60.0]]
    out = around(path, c, 20.0)
    assert out[0] == path[0] and out[-1] == path[-1] and len(out) > len(path)
    pts = np.asarray(out)[:, :2]
    for a, b in zip(pts, pts[1:]):  # no leg comes closer than the chord of a 30-degree step
        t = np.clip(np.dot(c - a, b - a) / np.dot(b - a, b - a), 0, 1)
        assert np.linalg.norm(a + t * (b - a) - c) > 20.0 * np.cos(np.radians(15)) - 1e-6
    assert all(p[1] >= 5.0 - 1e-6 for p in out[1:-2])  # around the side the lane passes on
    assert around([[0.0, 0.0, -1.0]], c, 20.0) == [[20.0, 0.0, -1.0]]  # a waypoint inside moves out


# -- big teams: columns ----------------------------------------------------------------------
def _big(root, size, layout="lanes", **fleet):
    run = _run(root, size, comms={"latency_s": 0.1})
    run.spec["fleet"].update({"layout": layout, **fleet})
    return run


def test_a_big_team_flies_in_columns_each_drone_in_its_own_strip(tmp_path, root):
    run = _big(root, 8)  # blocks_hiker_02 is 160 m wide: 20 m strips, a pad in the middle of each
    agent = AgentFactory("coverage_gt", {"team": "dist"})(run)
    assert agent.describe()["team"]["strategy"] == "strips+columns"
    r = fly_team(tmp_path, run, agent)
    mi, s, t = r["metrics"]["mission"], r["metrics"]["safety"], r["metrics"]["team"]
    assert mi["success"] and mi["false_alarms"] == 0 and t["all_found"] and t["drones_used"] == 8
    assert s["collisions"] == 0 and s["separation_violation_s"] == 0.0 and s["returned_home"]
    run_dir = tmp_path / agent.name / run.run_id
    for k, (d, pos) in enumerate(sorted(_trajectories(run_dir).items(), key=lambda kv: int(kv[0][5:]))):
        lo, hi = -80.0 + 20.0 * k, -60.0 + 20.0 * k
        assert lo - 0.5 <= pos[:, 1].min() and pos[:, 1].max() <= hi + 0.5, d  # never out of its column
    # positions go to the strips either side; the far drones only hear finds and claims
    comms = [json.loads(l) for l in (run_dir / "comms.jsonl").read_text().splitlines()]
    pairs = {}
    for c in comms:
        pairs[(c["from"], c["to"])] = pairs.get((c["from"], c["to"]), 0) + 1
    near, far = pairs.get(("Drone4", "Drone5"), 0), pairs.get(("Drone4", "Drone8"), 0)
    assert near > 10 * max(far, 1)


def test_a_big_team_needs_each_pad_in_its_own_strip_and_strips_wide_enough(tmp_path, root):
    run = _big(root, 8, layout="grid")
    with pytest.raises(Exception, match="fleet.layout"):
        fly_team(tmp_path / "grid", run, AgentFactory("coverage_gt", {"team": "central"})(run))
    narrow = _big(root, 8)
    narrow.spec["limits"]["min_separation_m"] = 30.0  # a layer of 32 m: wider than the 20 m strips
    with pytest.raises(Exception, match="columns are too narrow"):
        fly_team(tmp_path / "narrow", narrow, AgentFactory("coverage_gt", {"team": "central"})(narrow))
