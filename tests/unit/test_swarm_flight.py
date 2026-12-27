"""Swarm flight (vivid2.sim.swarm_flight): flight modes, scenes, the hub and the controller's moves."""
import asyncio
import math
import threading

import pytest

from vivid2.sim import swarm_flight as sf

TOPIC = "/Sim/Scene"


class FakeSim:
    """SwarmFly and SwarmSnapshot: every move ends at the second snapshot after it starts."""

    def __init__(self, ids, version=4):
        self.version = version
        self.pos = {i: [float(k * 10), 0.0, -1.0] for k, i in enumerate(ids)}
        self.tasks = {i: 0 for i in ids}
        self.age = {i: 0 for i in ids}
        self.state = {i: "idle" for i in ids}
        self.sent = []  # every SwarmFly entry
        self.snaps = 0
        self.request_lock = threading.RLock()

    def request(self, req):
        method = req["method"].rsplit("/", 1)[1]
        if method == "SwarmInfo":
            return {"version": self.version, "features": ["snapshot"] + (["fly"] if self.version >= 4 else [])}
        if method == "SwarmFly":
            tasks, errors = [], []
            for c in req["params"]["robots"]:
                self.sent.append(c)
                if c["id"] not in self.tasks:
                    tasks.append(None)
                    errors.append("no robot")
                elif c["cmd"] in ("arm", "disarm"):
                    tasks.append(None)
                    errors.append(None)
                else:
                    self.tasks[c["id"]] += 1
                    self.age[c["id"]] = 0
                    self.state[c["id"]] = "pending"
                    if c["cmd"] == "path":
                        self.pos[c["id"]] = list(c["path"][-1])
                    tasks.append(self.tasks[c["id"]])
                    errors.append(None)
            return {"time_ns": 1, "tasks": tasks, "errors": errors}
        if method == "SwarmSnapshot":
            self.snaps += 1
            robots = []
            for i in self.tasks:
                if self.state[i] in ("pending", "active"):
                    self.age[i] += 1
                    self.state[i] = "done" if self.age[i] >= 2 else "active"
                robots.append({"id": i, "pose": self.pos[i] + [1.0, 0.0, 0.0, 0.0], "twist": [0.0] * 6,
                               "fly": {"task": self.tasks[i], "state": self.state[i], "landed": False}})
            return {"time_ns": 1_000_000 * self.snaps, "robots": robots}
        raise AssertionError(method)


class FakeWorld:
    def __init__(self, sim):
        self.client = sim
        self.parent_topic = TOPIC


class FakeDrone:
    def __init__(self, sim, name):
        self.sim, self.name = sim, name

    def get_ground_truth_pose(self):
        x, y, z = self.sim.pos[self.name]
        return {"translation": {"x": x, "y": y, "z": z}, "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def _controller(ids=("Drone1", "Drone2")):
    sim = FakeSim(list(ids))
    hub = sf.FlightHub(FakeWorld(sim))
    log = []
    ctrl = sf.SwarmController(hub, FakeDrone(sim, ids[0]), lambda: 7, lambda stream, rec: log.append((stream, rec)))
    return sim, hub, ctrl, log


# -- modes and scenes --------------------------------------------------------------------------
@pytest.mark.parametrize("swarm, size, want", [
    ({}, 1, "stock"), ({}, 4, "stock"), ({}, 5, "swarm"), ({}, 128, "swarm"),
    ({"flight": "swarm"}, 2, "swarm"), ({"flight": "stock"}, 16, "stock"), ({"flight": "auto"}, 5, "swarm"),
])
def test_big_fleets_fly_with_swarm_flight(swarm, size, want):
    assert sf.flight_mode({"swarm": swarm} if swarm else {}, size) == want


def test_an_unknown_flight_mode_is_refused():
    with pytest.raises(ValueError, match="swarm.flight"):
        sf.flight_mode({"swarm": {"flight": "fast"}}, 8)


def test_the_swarm_scene_swaps_only_simple_flight_controllers():
    robot = {"controller": {"type": "simple-flight-api", "simple-flight-api-settings": {"a": 1}}}
    scene = {"actors": [{"type": "robot", "name": "Drone1", "robot-config": robot},
                        {"type": "robot", "name": "Drone2", "robot-config": robot},
                        {"type": "robot", "name": "Px4", "robot-config": {"controller": {"type": "px4-api"}}},
                        {"type": "env_actor", "name": "Hiker"}]}
    out = sf.swarm_flight_scene(scene)
    types = [a.get("robot-config", {}).get("controller", {}).get("type") for a in out["actors"]]
    assert types == ["swarm-flight-api", "swarm-flight-api", "px4-api", None]
    assert out["actors"][0]["robot-config"]["controller"]["simple-flight-api-settings"] == {"a": 1}
    assert robot["controller"]["type"] == "simple-flight-api"  # the scene given is left alone


@pytest.mark.parametrize("info", [None, {"version": 3, "features": ["snapshot"]}, {"version": 4, "features": []}])
def test_swarm_flight_needs_hooks_version_4(info):
    with pytest.raises(sf.SwarmFlightError, match="version 4"):
        sf.check_hooks(info)


def test_hooks_version_4_with_fly_passes():
    sf.check_hooks({"version": 4, "features": ["fly", "snapshot"]})


# -- the hub ---------------------------------------------------------------------------------
def test_task_states_follow_the_newest_snapshot():
    sim = FakeSim(["Drone1"])
    hub = sf.FlightHub(FakeWorld(sim))
    [task] = hub.fly([{"id": "Drone1", "cmd": "takeoff"}])
    assert hub.task_state("Drone1", task) == "pending"  # sent, but no snapshot since
    hub.snapshot()
    assert hub.task_state("Drone1", task) == "active"
    hub.snapshot()
    assert hub.task_state("Drone1", task) == "done"
    [newer] = hub.fly([{"id": "Drone1", "cmd": "hover"}])
    hub.snapshot()
    assert hub.task_state("Drone1", task) == "replaced" and newer == task + 1
    assert hub.task_state("Drone1", None) == "done"
    assert hub.poses["Drone1"][0] == [0.0, 0.0, -1.0] and hub.t_ns == 3_000_000


def test_a_refused_command_raises_with_its_reason():
    hub = sf.FlightHub(FakeWorld(FakeSim(["Drone1"])))
    with pytest.raises(sf.SwarmFlightError, match="Drone9: path: no robot"):
        hub.fly([{"id": "Drone1", "cmd": "arm"}, {"id": "Drone9", "cmd": "path"}])


def test_wait_takes_snapshots_itself_when_nobody_else_does(monkeypatch):
    monkeypatch.setattr(sf, "WAIT_POLL_S", 0.01)
    sim = FakeSim(["Drone1"])
    hub = sf.FlightHub(FakeWorld(sim))
    [task] = hub.fly([{"id": "Drone1", "cmd": "takeoff"}])
    assert asyncio.run(hub.wait("Drone1", task)) == "done"
    assert sim.snaps >= 2


def test_wait_returns_when_the_run_stops(monkeypatch):
    monkeypatch.setattr(sf, "WAIT_POLL_S", 0.01)
    sim = FakeSim(["Drone1"])
    sim.request = lambda req, _orig=sim.request: (_orig(req) if not req["method"].endswith("SwarmSnapshot")
                                                  else {"time_ns": 1, "robots": []})
    hub = sf.FlightHub(FakeWorld(sim))
    [task] = hub.fly([{"id": "Drone1", "cmd": "takeoff"}])
    stop = {"now": False}

    async def go():
        waiting = asyncio.ensure_future(hub.wait("Drone1", task, lambda: stop["now"]))
        await asyncio.sleep(0.05)
        stop["now"] = True
        return await waiting

    assert asyncio.run(go()) == "stopped"


# -- the controller's moves ------------------------------------------------------------------
def _moves(sim, drone="Drone1"):
    return [c for c in sim.sent if c["id"] == drone]


def test_takeoff_arms_takes_off_then_climbs_to_the_survey_height(monkeypatch):
    monkeypatch.setattr(sf, "WAIT_POLL_S", 0.01)
    sim, hub, ctrl, log = _controller()
    assert ctrl.took_off is False  # the crash watch counts a crash before then as during take-off
    asyncio.run(ctrl.takeoff(-40.0))
    assert ctrl.took_off is True
    cmds = _moves(sim)
    assert [c["cmd"] for c in cmds] == ["arm", "takeoff", "path"]
    assert cmds[2]["path"] == [[0.0, 0.0, -40.0]] and cmds[2]["speed"] == sf.TAKEOFF_CLIMB_MPS
    assert "yaw" not in cmds[2]  # holds its heading, as the stock move did
    assert [r["kind"] for s, r in log if s == "events"] == ["takeoff"]


def test_fly_path_returns_at_once_and_path_done_follows_the_snapshots():
    sim, hub, ctrl, log = _controller()
    asyncio.run(ctrl.fly_path([[50.0, 0.0, -40.0], [50.0, 30.0, -40.0]], 6.0))
    [cmd] = _moves(sim)
    assert cmd["cmd"] == "path" and cmd["speed"] == 6.0 and "yaw" not in cmd and "yaws" not in cmd
    assert not ctrl.path_done()
    hub.snapshot()
    assert not ctrl.path_done()
    hub.snapshot()
    assert ctrl.path_done()
    ev = [r for s, r in log if s == "events"][0]
    assert ev["kind"] == "path_start" and ev["from"] == [0.0, 0.0, -1.0] and ev["speed"] == 6.0


def test_a_travel_path_turns_to_each_legs_bearing_and_holds_on_vertical_legs():
    sim, hub, ctrl, log = _controller()
    asyncio.run(ctrl.fly_path([[0.0, 0.0, -40.0], [0.0, 50.0, -40.0], [-50.0, 50.0, -40.0]], 6.0, heading="travel"))
    [cmd] = _moves(sim)
    assert cmd["yaws"][0] is None  # straight up from the pad
    assert cmd["yaws"][1] == pytest.approx(math.radians(90.0))
    assert cmd["yaws"][2] == pytest.approx(math.radians(174.0))  # due south, kept within +-174 degrees


def test_a_fixed_heading_path_and_a_bad_heading():
    sim, hub, ctrl, log = _controller()
    asyncio.run(ctrl.fly_path([[10.0, 0.0, -40.0]], 4.0, heading=-90))
    assert _moves(sim)[0]["yaw"] == pytest.approx(math.radians(-90.0))
    with pytest.raises(ValueError, match="heading"):
        asyncio.run(ctrl.fly_path([[10.0, 0.0, -40.0]], 4.0, heading="north"))


def test_goto_turn_and_hover_wait_for_their_moves(monkeypatch):
    monkeypatch.setattr(sf, "WAIT_POLL_S", 0.01)
    sim, hub, ctrl, log = _controller()

    async def go():
        await ctrl.goto([5.0, 5.0, -30.0], 3.0, yaw_deg=45.0)
        await ctrl.turn_to(200.0, rate_dps=30.0)
        await ctrl.hover()

    asyncio.run(go())
    goto, turn, hover = _moves(sim)
    assert goto["path"] == [[5.0, 5.0, -30.0]] and goto["yaw"] == pytest.approx(math.radians(45.0))
    assert turn["cmd"] == "turn" and turn["yaw"] == pytest.approx(math.radians(-160.0))
    assert turn["rate"] == pytest.approx(math.radians(30.0)) and turn["timeout_s"] == sf.TURN_TIMEOUT_S
    assert hover["cmd"] == "hover"
    kinds = [r["kind"] for s, r in log if s == "events"]
    assert kinds == ["goto", "turn", "turn_end", "hover"]


def test_return_and_land_flies_home_descends_lands_and_disarms(monkeypatch):
    monkeypatch.setattr(sf, "WAIT_POLL_S", 0.01)
    sim, hub, ctrl, log = _controller()
    sim.pos["Drone1"] = [80.0, 40.0, -45.0]
    asyncio.run(ctrl.return_and_land([0.0, 0.0, -1.0], 6.0))
    cmds = _moves(sim)
    assert [c["cmd"] for c in cmds] == ["path", "path", "land", "disarm"]
    assert cmds[0]["path"] == [[0.0, 0.0, -45.0]] and cmds[0]["speed"] == 6.0
    assert cmds[1]["path"] == [[0.0, 0.0, -1.0 - sf.LAND_FROM_M]] and cmds[1]["speed"] == sf.DESCENT_MPS
    assert [r["kind"] for s, r in log if s == "events"] == ["rtl", "landed"]


def test_a_failed_move_is_logged(monkeypatch):
    monkeypatch.setattr(sf, "WAIT_POLL_S", 0.01)
    sim, hub, ctrl, log = _controller()
    orig = sim.request

    def failing(req):
        out = orig(req)
        if req["method"].endswith("SwarmSnapshot"):
            for r in out["robots"]:
                r["fly"].update(state="failed", error="cannot take off while moving")
        return out

    sim.request = failing
    asyncio.run(ctrl.goto([1.0, 0.0, -10.0], 2.0))
    ev = [r for s, r in log if s == "events"][-1]
    assert ev["kind"] == "move_failed" and ev["error"] == "cannot take off while moving"


def test_a_take_off_refused_while_the_drone_settles_is_tried_again(monkeypatch):
    monkeypatch.setattr(sf, "WAIT_POLL_S", 0.01)
    sim, hub, ctrl, log = _controller()
    orig = sim.request
    refusals = [2]  # the first two take-offs are refused: the drone is still settling on its pad

    def settling(req):
        out = orig(req)
        if req["method"].endswith("SwarmSnapshot") and refusals[0] and sim.state["Drone1"] == "done":
            if _moves(sim)[-1]["cmd"] == "takeoff":
                refusals[0] -= 1
                for r in out["robots"]:
                    if r["id"] == "Drone1":
                        r["fly"].update(state="failed", error="cannot take off while moving")
        return out

    sim.request = settling
    asyncio.run(ctrl.takeoff(-40.0))
    assert [c["cmd"] for c in _moves(sim)] == ["arm", "takeoff", "takeoff", "takeoff", "path"]
    assert [r["kind"] for s, r in log if s == "events"] == ["takeoff"]  # no move_failed


def test_the_swarm_trajectory_poller_records_poses_and_feeds_the_crash_watch():
    from types import SimpleNamespace

    from vivid2 import runner

    stop = asyncio.Event()
    logged, seen = [], []
    snaps = iter([{"time_ns": 1_000_000_000, "robots": [{"id": "Drone1", "pose": [1, 2, -30, 1, 0, 0, 0]},
                                                         {"id": "Drone2", "pose": [5, 6, -31, 1, 0, 0, 0]},
                                                         {"id": "Other", "pose": [0, 0, 0, 1, 0, 0, 0]}]}])

    def snapshot():
        try:
            return next(snaps)
        except StopIteration:
            stop.set()
            return {"time_ns": 1_000_000_000, "robots": []}

    team = SimpleNamespace(last_t_ns=0, last_pos={}, t0_ns=0,
                           recorder=SimpleNamespace(log=lambda s, r: logged.append((s, r))))
    ctxs = {"Drone1": SimpleNamespace(_viewer=None), "Drone2": SimpleNamespace(_viewer=None)}
    watch = SimpleNamespace(pose=lambda t, pos, q, drone=None: seen.append((t, pos, q, drone)))
    asyncio.run(asyncio.wait_for(runner._poll_swarm_trajectory(team, SimpleNamespace(snapshot=snapshot), ctxs, stop,
                                                                watch), 5.0))
    assert [r["drone"] for s, r in logged if s == "trajectory"] == ["Drone1", "Drone2"]  # the fleet's drones only
    assert seen == [(1_000_000_000, [1.0, 2.0, -30.0], [1.0, 0.0, 0.0, 0.0], "Drone1"),
                    (1_000_000_000, [5.0, 6.0, -31.0], [1.0, 0.0, 0.0, 0.0], "Drone2")]
    assert team.last_pos["Drone2"] == [5.0, 6.0, -31.0]
