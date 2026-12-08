"""The course fly-off agent: a VIVID 2 Lite plan flown on the offline fake simulator."""
import asyncio

import numpy as np
import pytest

from conftest import FakeWorld
from vivid2.lite.core import Gains, format_plan, parse_plan
from vivid2.recorder import Recorder
from vivid2.registry import AgentFactory
from vivid2.stack.base import Detection, Perception
from vivid2.stack.reference.plan_follower import PlanFollowerAgent, plan_legs


def _lane_plan(run, alt=30.0, speed=6.0):
    """Back and forth over the blocks scenario's search area, 30 m above the home ground."""
    poly = np.asarray(run.spec["search_area"]["polygon_ne"], float)
    n0, n1 = poly[:, 0].min(), poly[:, 0].max()
    e0, e1 = poly[:, 1].min(), poly[:, 1].max()
    pts = []
    for k, e in enumerate(np.arange(e0 + 10, e1, 30.0)):
        a, b = (n0 + 10, n1 - 10) if k % 2 == 0 else (n1 - 10, n0 + 10)
        pts += [(a, e, alt, speed), (b, e, alt, speed)]
    return format_plan(Gains(), "wp", pts)


def test_plan_legs_group_waypoints_and_setpoints():
    p = parse_plan("wp 0 0 30 5; wp 10 0 30 5; wp 10 10 30 8; wp 20 10 30 8 -45 90")
    legs = plan_legs(p, home_down=-2.0)
    assert [len(leg["path"]) for leg in legs] == [2, 1, 1]
    assert legs[0]["path"][0] == [0.0, 0.0, -32.0]  # ALT above the home ground -> NED down
    assert (legs[2]["tilt"], legs[2]["pan"]) == (-45.0, 90.0)

    sp = parse_plan("sp 1 0 0 30; sp 3 10 0 30; sp 5 20 0 30; sp 7 20 10 30 -60 0")
    legs = plan_legs(sp, home_down=0.0)
    assert legs[1]["speed"] == 5.0 and len(legs[1]["path"]) == 2  # 10 m in 2 s, twice
    assert legs[-1]["tilt"] == -60.0  # each setpoint's own camera angle


def test_plan_follower_flies_the_plan_and_records(tmp_path, blocks_run):
    plan = _lane_plan(blocks_run)
    world = FakeWorld(blocks_run, Recorder(tmp_path / "run"))
    agent = PlanFollowerAgent("plan-test", plan, terrain=None)
    asyncio.run(agent.run(world))
    want = parse_plan(plan).points
    last = np.array([want[-1][0], want[-1][1], world.mission.ground_down_m - want[-1][2]])
    assert np.linalg.norm(world.pos - last) < 1.0  # ended at the plan's last point
    assert world.frame_id > 10 and not world.reports  # photos, but no detector: no reports
    assert agent.describe()["plan_sha8"]


class _GTDetector(Perception):
    """Every ground-truth box is a detection."""
    name = "gt-boxes"

    def detect(self, frame):
        return [Detection("person", g.bbox, 0.9) for g in frame.gt]


def test_plan_follower_reports_detections_once(tmp_path, blocks_run):
    world = FakeWorld(blocks_run, Recorder(tmp_path / "run"))
    agent = PlanFollowerAgent("plan-test", _lane_plan(blocks_run), terrain=None, perception=_GTDetector())
    asyncio.run(agent.run(world))
    assert world.reports
    targets = np.array([t["ned"][:2] for t in world.targets])
    for r in world.reports:
        assert np.min(np.hypot(*(targets - np.asarray(r.ned[:2])).T)) < 5.0
    ned = np.array([r.ned[:2] for r in world.reports])
    gaps = [np.hypot(*(ned[i] - ned[j])) for i in range(len(ned)) for j in range(i)]
    assert all(g >= 15.0 for g in gaps)  # one report per person


def test_registry_plan_agent(tmp_path, blocks_run):
    f = tmp_path / "alice.csv"
    f.write_text("mission_id,plan\n" + f'{blocks_run.scenario_id},"{_lane_plan(blocks_run)}"\n', encoding="utf-8")
    factory = AgentFactory("plan", {"plan": str(f)})
    assert factory.name == "plan-alice"
    agent = factory(blocks_run)
    assert isinstance(agent, PlanFollowerAgent) and agent.perception is None
    with pytest.raises(ValueError, match="no plan for mission"):
        AgentFactory("plan", {"plan": str(f), "plan_id": "M999"})(blocks_run)
    with pytest.raises(ValueError, match="--plan"):
        AgentFactory("plan", {})
