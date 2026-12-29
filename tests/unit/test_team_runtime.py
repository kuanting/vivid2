"""Team runs on one simulator clock: shared photo batches, the navigation gate, fair thinking time."""
import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vivid2.cameras import NAV, SEARCH, CameraInfo
from vivid2.recorder import Recorder, RunLog
from vivid2.scenario import Scenario
from vivid2.stack.base import MissionSpec
from vivid2.team_runtime import PauseLedger, TeamAgentError, TeamRuntime, run_tasks


pytestmark = pytest.mark.usefixtures("airsim_types")


def _images(t_ns):
    img = np.zeros((4, 4, 3), np.uint8)
    return {0: {"data": img.tobytes(), "height": 4, "width": 4, "time_stamp": t_ns, "pos_x": 0.0, "pos_y": 0.0,
                "pos_z": -50.0, "rot_w": 1.0, "rot_x": 0.0, "rot_y": 0.0, "rot_z": 0.0, "annotations": []}}


class _Socket:
    def __init__(self, world):
        self.world = world

    async def asend(self, data):
        self.world.calls.append("request")
        self.stamp = self.world.t

    async def arecv_msg(self):
        while self.world.steps_done == 0 or self.world.calls[-1] == "request":
            await asyncio.sleep(0.001)
        return {str(k): v for k, v in _images(self.stamp).items()}

    def close(self):
        pass


class _World:
    """A fake simulator recording the order of calls. Time moves only in capture steps."""

    def __init__(self, lockstep=True, fail_first=0):
        self.t = 5_000_000_000
        self.calls = []
        self.fail_first = fail_first  # this many lockstep tries fail before photos arrive
        self.step_ns = []
        self.steps_done = 0
        self.stepped = threading.Event()
        client = SimpleNamespace(unsubscribe=lambda topic: None, preprocess_request=lambda r: r,
                                 postprocess_response=lambda m: m)
        if lockstep:
            client.socket_services = SimpleNamespace(new_context=self._new_context)
        self.client = client

    def _new_context(self):
        if self.fail_first:
            self.fail_first -= 1
            raise RuntimeError("GetImages() Timeout waiting for new captured_images.")
        return _Socket(self)

    def get_sim_time(self):
        return self.t

    def pause(self):
        self.calls.append("pause")

    def resume(self):
        self.calls.append("resume")

    def continue_for_sim_time(self, ns, wait):
        self.t += ns
        self.step_ns.append(ns)
        self.calls.append("step")
        self.steps_done += 1
        self.stepped.set()
        return self.t


class _Drone:
    def __init__(self, world, name):
        self.world = world
        self.name = name
        self.sensors_topic = f"/Sim/Scene/robots/{name}/sensors"

    def get_images(self, camera, types_):
        self.world.calls.append(f"capture {self.name} {camera}")
        return _images(self.world.t)

    def set_camera_pose(self, camera, pose, wait):
        self.world.calls.append(f"pose {self.name} {camera}")
        return True

    def set_field_of_view(self, camera, image_type, fov):
        self.world.calls.append(f"fov {self.name} {camera} {int(image_type)} {fov:g}")
        return True


@pytest.fixture
def run(root):
    return Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc").expand(seeds=[0])[0]


def _cameras():
    return {"Payload": CameraInfo("Payload", SEARCH, 4, 4, 80.0, 0, []),
            "Front": CameraInfo("Front", NAV, 4, 4, 90.0, int(0.15e9), [0, 1], (0.7, 0.0, 0.1), (0.0, -10.0, 0.0))}


def _team(run, tmp_path, n=2, lockstep=True, cameras=False, fail_first=0):
    from vivid2.runner import SimMissionContext

    world = _World(lockstep, fail_first)
    rec = Recorder(tmp_path / "team")
    ids = [f"Drone{i + 1}" for i in range(n)]
    team = TeamRuntime(world, rec, ids)
    ctxs = [SimMissionContext(run, world, _Drone(world, i), "Payload", rec, controller=None, fov_deg=80.0,
                              drone_id=i, team=team, team_info=[{"id": j, "start_ned": [0, 0, 0]} for j in ids],
                              team_mode="central", cameras=_cameras() if cameras else None) for i in ids]
    return world, rec, team, ctxs


def test_drones_asking_together_share_one_capture_step(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path)

    async def both():
        return await asyncio.gather(b.get_frame(), a.get_frame())  # Drone2 asks first

    fb, fa = asyncio.run(both())
    rec.close()
    assert world.calls == ["pause", "request", "request", "step", "resume"]
    assert fa.t_ns == fb.t_ns and (fa.frame_id, fb.frame_id) == (1, 2)  # ids in drone order
    frames = RunLog.load(tmp_path / "team")["frames"]
    assert [(f["frame_id"], f["drone"], f["batch"]) for f in frames] == [(1, "Drone1", 1), (2, "Drone2", 1)]
    assert team.timing()["batches"] == 1 and team.timing()["max_batch"] == 2
    assert team.frame_owner == {1: "Drone1", 2: "Drone2"}


def test_a_drone_asking_during_a_batch_gets_the_next_step_before_the_clock_runs(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path)

    async def late():
        await asyncio.to_thread(world.stepped.wait)  # Drone1's step has started
        return await b.get_frame()

    async def both():
        return await asyncio.gather(a.get_frame(), late())

    fa, fb = asyncio.run(both())
    rec.close()
    assert world.calls == ["pause", "request", "step", "request", "step", "resume"]
    assert fb.t_ns == fa.t_ns + team.capture_step_ns


def test_a_drone_due_to_wake_joins_the_batch(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path)

    async def sleeper():  # due 30 ms after Drone1's photo: woken to share its batch
        await b.sleep(0.03)
        return await b.get_frame()

    async def both():
        task = asyncio.ensure_future(sleeper())
        await asyncio.sleep(0.01)
        fa = await a.get_frame()
        return fa, await task

    fa, fb = asyncio.run(both())
    rec.close()
    assert world.calls == ["pause", "request", "request", "step", "resume"]
    assert fa.t_ns == fb.t_ns


def test_two_cameras_of_a_drone_and_a_teammate_s_photo_share_one_capture_step(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path, cameras=True)

    async def both():
        return await asyncio.gather(a.get_frames(["Front", "Payload"]), b.get_frame())

    fa, fb = asyncio.run(both())
    rec.close()
    assert world.calls == ["pause", "request", "request", "request", "step", "resume"]
    assert world.step_ns == [int(0.25e9)]  # the longest of the cameras' capture steps
    assert (fa["Payload"].frame_id, fa["Front"].frame_id, fb.frame_id) == (1, 2, 3)  # drone, then camera order
    assert fa["Front"].camera == "Front" and fa["Front"].gt == [] and fa["Front"].fov_deg == 90.0
    frames = RunLog.load(tmp_path / "team")["frames"]
    assert [(f["frame_id"], f["drone"], f["camera"], "gt" in f) for f in frames] == [
        (1, "Drone1", "Payload", True), (2, "Drone1", "Front", False), (3, "Drone2", "Payload", True)]
    t = team.timing()
    assert t["max_batch"] == 3 and t["frames_by_camera"] == {"Payload": 2, "Front": 1}


def test_a_navigation_photo_alone_costs_its_own_capture_step(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path, cameras=True)
    f = asyncio.run(a.get_nav_frame("Front"))
    rec.close()
    assert f.camera == "Front" and f.frame_id == 1 and world.step_ns == [int(0.15e9)]
    assert asyncio.run(a.get_nav_frame("Chase")) is None
    with pytest.raises(ValueError, match="no camera 'Chase'"):
        asyncio.run(a.get_frame("Chase"))


def test_two_requests_for_the_same_camera_share_the_photo(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path, cameras=True)

    async def twice():
        return await asyncio.gather(a.get_frame(), a.get_frames(["Payload", "Front"]))

    one, both = asyncio.run(twice())
    rec.close()
    assert world.calls.count("request") == 2 and one.frame_id == both["Payload"].frame_id


def test_a_gimbal_move_waits_for_the_batch_and_holds_the_next_one_off(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path, cameras=True)
    slept = []

    async def fake_sleep(s):  # the fake clock only moves in capture steps
        slept.append(s)

    b.sleep = fake_sleep

    async def point_after_batch_started():
        await asyncio.to_thread(world.stepped.wait)
        return await b.point_camera(tilt_deg=-45, fov_deg=40)

    async def both():
        return await asyncio.gather(a.get_frame(), point_after_batch_started())

    _, g = asyncio.run(both())
    rec.close()
    assert world.calls[:4] == ["pause", "request", "step", "resume"]
    assert world.calls[4:] == ["pose Drone2 Payload", "fov Drone2 Payload 0 40", "fov Drone2 Payload 1 40"]
    assert g == {"tilt_deg": -45.0, "pan_deg": 0.0, "fov_deg": 40.0}
    assert slept == [pytest.approx(45 / 60 + 0.5 * 0.6931 + 0.2, abs=1e-3)]
    events = RunLog.load(tmp_path / "team")["events"]
    assert [e["kind"] for e in events] == ["gimbal"] and events[0]["drone"] == "Drone2"


def test_after_a_failed_batch_photos_are_fetched_running_one_at_a_time(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path, lockstep=False)

    async def both():
        return await asyncio.gather(a.get_frame(), b.get_frame())

    fa, fb = asyncio.run(both())
    rec.close()
    assert not team.lockstep and {fa.frame_id, fb.frame_id} == {1, 2}
    assert world.calls[:2] == ["pause", "resume"]  # the failed batch
    rest = world.calls[2:]
    assert sorted(rest[i] for i in (0, 3)) == ["capture Drone1 Payload", "capture Drone2 Payload"]
    assert rest[1:3] == ["pause", "resume"] and rest[4:] == ["pause", "resume"]
    log = RunLog.load(tmp_path / "team")
    assert [e["kind"] for e in log["events"]] == ["lockstep_retry", "lockstep_retry", "lockstep_unavailable"]
    assert [f.get("running") for f in log["frames"]] == [True, True]  # marked: not taken at their recorded pose


def test_a_batch_that_fails_once_is_retried_and_lockstep_is_kept(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path, fail_first=1)

    async def both():
        return await asyncio.gather(a.get_frame(), b.get_frame())

    fa, fb = asyncio.run(both())
    rec.close()
    assert team.lockstep and fa.t_ns == fb.t_ns
    assert world.calls == ["pause", "request", "request", "step", "resume"]  # one pause: the retry stays paused
    log = RunLog.load(tmp_path / "team")
    assert [e["kind"] for e in log["events"]] == ["lockstep_retry"]
    assert log["events"][0]["batch"] == ["Drone1", "Drone2"]
    assert [(f["batch"], f.get("running")) for f in log["frames"]] == [(1, None), (1, None)]


def test_thinking_while_another_drone_s_photo_pauses_the_clock_is_charged(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path)
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    b.sleep = fake_sleep
    step = world.t

    def model():  # 0.2 s of thinking; the clock is paused for about 0.1 s of it
        team.photo_pause(world)
        team.ledger.paused()
        time.sleep(0.1)
        team.ledger.resumed()
        team.photo_resume(world)
        t0 = time.monotonic()
        time.sleep(0.1)
        world.t = step + int((time.monotonic() - t0) * 1e9)
        return "answer"

    assert asyncio.run(b.think(model)) == "answer"
    assert len(slept) == 1 and slept[0] == pytest.approx(0.1, abs=0.04)
    st = team.think_record()["Drone2"]
    assert st["calls"] == 1 and st["added_s"] == pytest.approx(slept[0], abs=1e-3)
    assert st["paused_s"] == pytest.approx(slept[0], abs=0.04) and st["clock_rate"] is None
    team.timing_mode = "realtime"  # depends on the machines by design: nothing is added
    assert asyncio.run(b.think(lambda: time.sleep(0.05) or 7)) == 7 and len(slept) == 1
    rec.close()


def test_team_records_carry_the_drone(run, tmp_path):
    from vivid2.stack.base import TargetReport

    world, rec, team, (a, b) = _team(run, tmp_path)
    b.log("decisions", {"t": 1, "frame_id": 2})
    b.report_target(TargetReport(ned=[1.0, 2.0, 0.0], confidence=0.9, source="x", frame_id=2, t_ns=1))
    rec.close()
    log = RunLog.load(tmp_path / "team")
    assert log["decisions"][0]["drone"] == "Drone2" and log["reports"][0]["drone"] == "Drone2"


def test_pause_ledger_overlap():
    led = PauseLedger()
    led.intervals = [(1.0, 2.0), (3.0, 4.0)]
    assert led.overlap(0.0, 5.0) == 2.0 and led.overlap(1.5, 3.5) == 1.0 and led.overlap(4.5, 9.0) == 0.0


def test_one_drone_s_error_stops_the_team_and_names_it():
    stopped = []

    async def fine():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            stopped.append("Drone1")
            raise

    async def broken():
        await asyncio.sleep(0.01)
        raise ValueError("bad plan")

    with pytest.raises(TeamAgentError) as e:
        asyncio.run(run_tasks({"Drone1": fine(), "Drone2": broken()}, lambda: 0.0, 100.0, 3.0))
    assert e.value.who == "Drone2" and isinstance(e.value.error, ValueError) and stopped == ["Drone1"]


def test_the_hard_time_limit_stops_every_drone():
    t = {"now": 0.0}

    async def forever():
        while True:
            t["now"] += 1.0
            await asyncio.sleep(0.3)

    assert asyncio.run(run_tasks({"Drone1": forever(), "Drone2": forever()}, lambda: t["now"], 2.0, 3.0))


def test_team_fields_stay_out_of_single_drone_records(run):
    from vivid2.runner import mission_spec

    single = mission_spec(run).record()
    assert not {"drone_id", "team", "team_mode", "min_separation_m"} & set(single)
    team = mission_spec(run, start_ned=[5, 5, -1], datum_ned=[0, 0, -1], drone_id="Drone4",
                        team=[{"id": "Drone4", "start_ned": [5, 5, -1]}], team_mode="distributed").record()
    assert team["drone_id"] == "Drone4" and team["min_separation_m"] == 5.0 and team["start_ned"] == [5, 5, -1]
    assert MissionSpec.from_record(team).team_mode == "distributed"


def test_team_runs_hash_the_team_runtime_version(root):
    from vivid2.runner import run_config_hash

    sc = Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc")
    one, = sc.expand(seeds=[0])
    one_sized, two = sc.expand(seeds=[0], extra_sweep={"fleet.size": [1, 2]})
    desc = {"agent": "x"}
    assert run_config_hash(one, desc) != run_config_hash(one_sized, desc)  # the spec gained fleet.size
    import vivid2.runner as runner

    h = run_config_hash(two, desc)
    runner.FLEET_VERSION, saved = runner.FLEET_VERSION + 1, runner.FLEET_VERSION
    try:
        assert run_config_hash(two, desc) != h and run_config_hash(one, desc) == run_config_hash(one, desc)
    finally:
        runner.FLEET_VERSION = saved


def test_an_error_recording_a_photo_reaches_the_agent_and_keeps_lockstep(run, tmp_path):
    world, rec, team, (a, b) = _team(run, tmp_path)

    async def broken(*args, **kwargs):
        raise ValueError("bad image")

    b._record_frame = broken

    async def both():
        return await asyncio.gather(a.get_frame(), b.get_frame(), return_exceptions=True)

    fa, fb = asyncio.run(both())
    rec.close()
    assert fa.frame_id == 1 and isinstance(fb, ValueError)  # Drone1 still gets its photo
    assert team.lockstep and world.calls == ["pause", "request", "request", "step", "resume"]


class _RunningSocket(_Socket):
    async def arecv_msg(self):
        await asyncio.sleep(0.01)
        return {str(k): v for k, v in _images(self.stamp).items()}


class _RunningWorld(_World):
    """A simulator whose clock runs: each read of it is 20 ms later. Pausing or stepping it fails the test."""

    def __init__(self):
        super().__init__(True)
        self.client.socket_services = SimpleNamespace(new_context=lambda: _RunningSocket(self))

    def get_sim_time(self):
        self.t += 20_000_000
        return self.t

    def pause(self):
        raise AssertionError("real-time timing paused the clock")

    def continue_for_sim_time(self, ns, wait):
        raise AssertionError("real-time timing stepped the clock")


def test_real_time_photos_never_pause_and_record_their_latency(run, tmp_path):
    from vivid2.runner import SimMissionContext

    world = _RunningWorld()
    rec = Recorder(tmp_path / "team")
    ids = ["Drone1", "Drone2"]
    team = TeamRuntime(world, rec, ids, timing="realtime")
    a, b = [SimMissionContext(run, world, _Drone(world, i), "Payload", rec, controller=None, fov_deg=80.0,
                              drone_id=i, team=team, team_info=[{"id": j, "start_ned": [0, 0, 0]} for j in ids],
                              team_mode="central") for i in ids]

    async def both():
        return await asyncio.gather(a.get_frame(), b.get_frame())

    fa, fb = asyncio.run(both())
    rec.close()
    assert world.calls == ["request", "request"]  # one batch; no pause, no step
    frames = RunLog.load(tmp_path / "team")["frames"]
    assert [f["frame_id"] for f in frames] == [1, 2]
    assert fa.t_ns == frames[0]["t"] and all(f["latency_s"] > 0 for f in frames)  # stamped with its own time
    t = team.timing()
    assert t["timing"] == "realtime" and not t["pause_to_record"] and t["latency_s"]["max"] > 0
    assert team.ledger.intervals == []
    with pytest.raises(ValueError):
        TeamRuntime(world, rec, ids, timing="fast")


def test_a_team_s_clock_reads_share_one_request_for_a_moment_and_never_go_back(monkeypatch):
    from vivid2 import team_runtime as tr

    sim = {"t": 100, "reads": 0}

    def read():
        sim["reads"] += 1
        return sim["t"]

    world = SimpleNamespace(get_sim_time=read)
    clock = tr.SimClock.install(world, max_age_s=0.05)
    wall = [0.0]
    monkeypatch.setattr(tr.time, "monotonic", lambda: wall[0])
    assert world.get_sim_time() == 100 and [world.get_sim_time() for _ in range(50)] == [100] * 50
    assert sim["reads"] == 1  # one request for all of them
    sim["t"] = 180
    wall[0] = 0.04
    assert world.get_sim_time() == 100  # still fresh enough
    assert tr.exact_sim_time(world) == 180 and sim["reads"] == 2  # an exact read asks now
    wall[0] = 0.2
    sim["t"] = 150  # a stale answer from the server never takes the clock back
    assert world.get_sim_time() == 180 and sim["reads"] == 3
    assert tr.exact_sim_time(SimpleNamespace(get_sim_time=lambda: 7)) == 7  # a plain world: asked directly


def test_a_drone_waiting_out_a_busy_api_holds_the_clock_and_is_not_charged_for_it(run, tmp_path):
    from vivid2.runner import RunClockHold
    from vivid2.stack.base import UsageStats
    from vivid2.vlm import retry

    world, rec, team, (a, b) = _team(run, tmp_path)
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    b.sleep = fake_sleep
    tries = []

    def attempt():
        tries.append(1)
        if len(tries) == 1:
            raise retry.TransientVLMError("API error 429: rate limited")
        return {"ok": 1}, UsageStats(latency_s=0.0)

    def model():
        return retry.call_with_retries(attempt, retry.RetryPolicy(first_delay_s=0.05))

    with retry.clock_hold(RunClockHold(world, team, rec, team.ledger)):
        out, usage = asyncio.run(b.think(model))
    rec.close()
    assert out == {"ok": 1} and usage.retries == 1
    assert world.calls == ["pause", "resume"]  # held for the backoff and the second attempt
    assert [h[2] for h in team.ledger.holds] == ["Drone2"]
    assert sum(slept) < 0.03  # its own hold is not charged back (another drone's would be)
    events = RunLog.load(tmp_path / "team")["events"]
    assert [(e["kind"], e["drone"], e["answered"]) for e in events] == [("api_hold", "Drone2", True)]
