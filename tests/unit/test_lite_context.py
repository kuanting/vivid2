"""VIVID 2 agents on VIVID 2 Lite (vivid2.lite.context): controller, clock, photos, stand-in detector, scoring."""
import asyncio
import math

import numpy as np
import pytest

from vivid2.lite.context import LiteWorld, run_agent, run_agent_async
from vivid2.lite.core import Mission, NoFly, Person, Rasters, format_plan
from vivid2.stack.base import Agent, TargetReport
from vivid2.stack.reference.plan_follower import PlanFollowerAgent

AREA = [[-100, -100], [100, -100], [100, 150], [-100, 150]]


@pytest.fixture(scope="module")
def forest():
    """Flat ground (down 0); 20 m trees for east >= 60 m."""
    g = np.zeros((401, 401), np.float32)
    top = g.copy()
    top[:, 260:] = -20.0
    return Rasters(g, top, -200.0, -200.0, 1.0, "test")


def mission(**kw):
    base = dict(id="m", map="test", area_ne=AREA, time_limit_s=300, gust_mps=0.0, seed=1, n_people=1,
                people=[Person("P1", 40.0, 0.0, "lying", contrast=30.0)])
    base.update(kw)
    return Mission(**base)


class Script(Agent):
    """Runs a coroutine function on the context."""
    name = "script"

    def __init__(self, fn):
        self.fn = fn

    async def run(self, ctx):
        await self.fn(ctx)


def test_spec_hides_people_and_has_terrain(forest):
    w = LiteWorld(mission(no_fly=[NoFly([[0, 0], [10, 0], [10, 10], [0, 10]], 30.0)]), forest)
    m = w.mission
    assert m.expected_targets == 1 and m.timeout_s == 300 and m.altitude_ref == "terrain"
    assert m.terrain is not None and float(m.terrain.down_at(0.0, 0.0)) == pytest.approx(0.0)
    assert m.no_fly_zones[0]["ceiling_agl_m"] == 30.0 and m.camera["width"] == 1920
    assert "people" not in vars(m) and "P1" not in repr(m)


def test_time_moves_only_when_the_agent_waits(forest):
    async def go(ctx):
        t0 = ctx.elapsed_s()
        await ctx.controller.fly_path([[0, 0, -30], [50, 0, -30]], 5.0)  # returns at once
        assert ctx.elapsed_s() == t0
        await ctx.sleep(2.0)
        assert ctx.elapsed_s() == pytest.approx(t0 + 2.0)
        await ctx.get_frame()
        assert ctx.elapsed_s() == pytest.approx(t0 + 2.25)  # a photo takes a capture step

    w = LiteWorld(mission(), forest)
    run_agent(Script(go), w)


def test_takeoff_goto_turn_and_land(forest):
    async def go(ctx):
        c = ctx.controller
        await c.takeoff(-30.0)
        assert ctx.pose()[0][2] == pytest.approx(-30.0, abs=0.6)
        await c.goto([30.0, 10.0, -30.0], 6.0)
        p = ctx.pose()[0]
        assert math.hypot(p[0] - 30.0, p[1] - 10.0) < 1.0
        await c.turn_to(90.0)
        assert abs(ctx.lite_world.flight.drone.yaw - 90.0) < 2.5
        await c.return_and_land(ctx.mission.start_ned, 6.0)

    w = LiteWorld(mission(), forest)
    w.lite_world = w
    res = run_agent(Script(go), w)
    assert res["end_reason"] == "landed" and not res["crash"] and res["score"] == 0.0


def test_crash_into_trees_ends_the_mission(forest):
    async def go(ctx):
        await ctx.controller.takeoff(-10.0)
        await ctx.controller.goto([0.0, 120.0, -10.0], 8.0)  # into the 20 m trees at east 60
        assert ctx.should_stop()

    res = run_agent(Script(go), LiteWorld(mission(), forest))
    assert res["crash"] and res["end_reason"] == "crash"


def test_reports_are_scored_like_vivid2(forest):
    async def go(ctx):
        f = await ctx.get_frame()
        ctx.report_target(TargetReport(np.array([80.0, -80.0, 0.0]), 0.9, "x", f.frame_id, f.t_ns))  # nobody
        ctx.report_target(TargetReport(np.array([43.0, 2.0, 0.0]), 0.9, "x", f.frame_id, f.t_ns))  # P1, 3.6 m off
        assert ctx.should_stop()  # everyone reported: the mission is over

    res = run_agent(Script(go), LiteWorld(mission(), forest))
    assert res["end_reason"] == "all_found" and res["false_alarms"] == 1
    assert res["score"] == pytest.approx(100 * (1 - 0.5 * res["found"]["P1"]["t"] / 300) - 10, abs=0.01)


def test_sensor_perception_sees_a_person_below(forest):
    async def go(ctx):
        await ctx.controller.takeoff(-30.0)
        await ctx.controller.goto([40.0, 0.0, -30.0], 6.0)
        frames = [await ctx.get_frame() for _ in range(5)]
        per = ctx.lite_world.sensor_perception(false_alarms_per_photo=0.0)
        dets = [per.detect(f) for f in frames]
        assert sum(bool(d) for d in dets) >= 4
        u, v = dets[0][0].center
        assert abs(u - 960) < 60 and abs(v - 720) < 60  # straight below: near the photo's centre
        assert [d[0].score for d in dets if d] == [d[0].score for d in map(per.detect, frames) if d]  # repeats

    w = LiteWorld(mission(), forest)
    w.lite_world = w
    run_agent(Script(go), w)


def test_plan_follower_finds_the_person_on_lite(forest):
    plan = format_plan(None, "wp", [[0, 0, 30, 4], [80, 0, 30, 6], [80, 40, 30, 6], [-80, 40, 30, 6]])
    w = LiteWorld(mission(), forest)
    res = run_agent(PlanFollowerAgent("plan", plan, w.mission.terrain, perception=w.sensor_perception(),
                                      threshold=0.5), w)
    assert list(res["found"]) == ["P1"] and res["found"]["P1"]["error_m"] < 3.0 and res["end_reason"] == "all_found"


def test_run_agent_inside_an_event_loop(forest):
    async def notebook_cell():  # Jupyter / Kaggle: a loop is already running
        return run_agent(Script(lambda ctx: ctx.sleep(1.0)), LiteWorld(mission(), forest))

    assert asyncio.run(notebook_cell())["t_end"] == pytest.approx(1.0)
    w = LiteWorld(mission(), forest)
    assert asyncio.run(run_agent_async(Script(lambda ctx: ctx.sleep(2.0)), w))["t_end"] == pytest.approx(2.0)
