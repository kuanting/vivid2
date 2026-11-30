"""Closer look before reporting: fly over a candidate, descend, confirm or dismiss, resume the survey."""
import asyncio

import numpy as np
import pytest

from conftest import FakeWorld, write_meta
from vivid2.geo import world_to_pixel
from vivid2.recorder import Recorder
from vivid2.runner import score_run_dir
from vivid2.stack.base import Assessment, Reasoner, UsageStats
from vivid2.stack.reference.agents import (LOOK_MIN_AGL_M, VERIFY_CLEARANCE_M, SearchAgent, progress_along,
                                           waypoints_after)
from vivid2.stack.reference.planners import LawnmowerPlanner


class DistanceReasoner(Reasoner):
    """Unsure about a visible target from survey height, sure when close (like a person getting a better look)."""

    name = "distance"

    def __init__(self, sure_below_m: float):
        self.sure_below_m = sure_below_m

    def assess(self, frame, detections, mission):
        if not frame.gt:
            return Assessment(False, 0.05), UsageStats(model="fake")
        g = frame.gt[0]
        height = mission.ground_down_m - frame.cam_pos[2]
        conf = 0.9 if height < self.sure_below_m else 0.4
        return Assessment(True, conf, pixel=((g.bbox[0] + g.bbox[2]) / 2, (g.bbox[1] + g.bbox[3]) / 2)), UsageStats(model="fake")


class MirageReasoner(Reasoner):
    """Sees 'something' below the drone from survey height; nothing there when it looks closer."""

    name = "mirage"

    def assess(self, frame, detections, mission):
        height = mission.ground_down_m - frame.cam_pos[2]
        if height > 20:
            return Assessment(True, 0.5, pixel=(frame.width / 2, frame.height / 2)), UsageStats(model="fake")
        return Assessment(False, 0.1), UsageStats(model="fake")


def _fly(tmp_path, run, reasoner, **kw):
    rec = Recorder(tmp_path / reasoner.name / run.run_id)
    world = FakeWorld(run, rec)
    agent = SearchAgent(reasoner.name, LawnmowerPlanner(), reasoner, None, frame_period_s=0.0, verify=True, **kw)
    asyncio.run(agent.run(world))
    write_meta(rec, run, agent.describe(), world.targets, world.t_ns,
               "timeout" if world.elapsed_s() >= world.mission.timeout_s else "completed")
    rec.close()
    return score_run_dir(tmp_path / reasoner.name / run.run_id), world, rec


def _events(rec, kind):
    import json
    return [json.loads(l) for l in (rec.run_dir / "events.jsonl").read_text().splitlines()
            if json.loads(l).get("kind") == kind]


def test_unsure_find_is_confirmed_from_closer_and_reported(tmp_path, blocks_run):
    result, world, rec = _fly(tmp_path, blocks_run, DistanceReasoner(sure_below_m=20.0))
    mi = result["metrics"]["mission"]
    assert mi["success"] and mi["false_alarms"] == 0, mi
    start, = _events(rec, "verify_start")
    end, = _events(rec, "verify_end")
    assert end["confirmed"] and start["confidence"] == pytest.approx(0.4)
    m = world.mission
    # flat ground, no obstacles: clear of the ground, and never below the reference stacks' own floor
    assert start["height_m"] == pytest.approx(max(VERIFY_CLEARANCE_M, LOOK_MIN_AGL_M))
    assert start["height_m"] < m.altitude_m
    assert result["metrics"]["planning"]["verifications"] == 1
    assert result["metrics"]["planning"]["verifications_confirmed"] == 1
    assert world.reports[0].confidence == pytest.approx(0.9)


def test_survey_only_agent_would_not_report_an_unsure_find(tmp_path, blocks_run):
    rec = Recorder(tmp_path / "plain" / blocks_run.run_id)
    world = FakeWorld(blocks_run, rec)
    agent = SearchAgent("plain", LawnmowerPlanner(), DistanceReasoner(sure_below_m=20.0), None, frame_period_s=0.0)
    asyncio.run(agent.run(world))
    assert world.reports == []


def test_mirages_are_dismissed_and_the_survey_resumes(tmp_path, blocks_run):
    result, world, rec = _fly(tmp_path, blocks_run, MirageReasoner(), max_verifications=4)
    assert world.reports == []
    assert len(_events(rec, "verify_start")) == 4                       # bounded detours
    assert not any(e["confirmed"] for e in _events(rec, "verify_end"))
    assert len(_events(rec, "path_start")) == 1 + 4                     # resumed after each look
    assert result["metrics"]["planning"]["coverage_pct"] > 80          # the lanes are not skipped
    assert result["metrics"]["planning"]["verify_time_s"] > 0
    assert result["metrics"]["mission"]["false_alarms"] == 0


def test_progress_along_the_route_and_what_is_left_of_it():
    path = [[0, 0, -30], [100, 0, -30], [100, 50, -30], [0, 50, -30]]
    for pos, done, reach, want, left in (([40, 2], 30, 20, 40, path[1:]), ([101, 30], 90, 50, 130, path[2:]),
                                         ([5, 49], 220, 40, 245, path[3:]), ([0, 50], 240, 50, 250, [])):
        along = progress_along(path, pos, done, reach)
        assert along == pytest.approx(want)
        assert waypoints_after(path, along) == left
    assert progress_along(path, [0, 0], 60, 20) == 60       # never backwards
    assert progress_along(path, [100, 0], 10, 20) == 30     # nor further than it can have flown
    assert waypoints_after([[0, 0, -30]], 0.0) == []


def test_progress_ignores_later_parts_of_the_route_that_are_as_close():
    # out from the launch point (0, 0) across the second line, as on the avalanche maps
    path = [[0, 0, -30], [-100, -60, -30], [100, -60, -30], [100, -30, -30], [-100, -30, -30]]
    crossing = [-50, -30]
    out = float(np.hypot(50, 30))
    second = float(np.hypot(100, 60)) + 200 + 30 + 150
    assert progress_along(path, crossing, out - 20, 45) == pytest.approx(out)
    assert progress_along(path, crossing, second - 20, 45) == pytest.approx(second)
    # back from a closer look 30 m ahead on the same line: still on the way back, not on the line again
    path = [[30, 0, -30], [0, 0, -30], [200, 0, -30]]
    assert progress_along(path, [20, 1.0], 0, 45) == pytest.approx(10)
    assert waypoints_after(path, 10) == [[0, 0, -30], [200, 0, -30]]
    assert progress_along(path, [20, 0], 35, 45) == pytest.approx(50)


class PlantReasoner(Reasoner):
    """Takes something at each of ``spots`` (north, east) for a person until it looks closer."""

    name = "plant"

    def __init__(self, spots):
        self.spots = spots

    def assess(self, frame, detections, mission):
        ground = mission.ground_down_m
        if ground - frame.cam_pos[2] > 20:
            for n, e in self.spots:
                px = world_to_pixel([n, e, ground], frame.cam_pos, frame.cam_q, frame.width, frame.height, frame.fov_deg)
                if px is not None and 0 <= px[0] < frame.width and 0 <= px[1] < frame.height:
                    return Assessment(True, 0.5, pixel=(px[0], px[1])), UsageStats(model="fake")
        return Assessment(False, 0.1), UsageStats(model="fake")


def _distance_to(pts, p):
    return float(np.linalg.norm(np.asarray(pts, float)[:, :2] - np.asarray(p[:2], float), axis=1).min())


def test_the_drone_returns_to_where_it_left_the_route(tmp_path, blocks_run):
    import json

    plain, world, rec = _fly(tmp_path / "plain", blocks_run, PlantReasoner([]))
    start, = _events(rec, "path_start")
    route = np.array([start["from"]] + start["waypoints"], float)
    # beside each survey line, towards the next one: after the look that one is the nearer of the two
    lines = [(a, b) for a, b in zip(route[1:-1], route[2:]) if np.linalg.norm((b - a)[:2]) > 60]
    spots = []
    for (a, b), (c, _) in zip(lines[:-1], lines[1:]):
        mid, gap = (a + b) / 2, (c - b)[:2]
        spots.append(tuple(mid[:2] + gap * 0.8))
    assert spots
    looked, world, rec = _fly(tmp_path / "looked", blocks_run, PlantReasoner(spots))
    starts, verifies = _events(rec, "path_start"), _events(rec, "verify_start")
    assert len(verifies) >= 1 and len(starts) == 1 + len(verifies)
    trail = [json.loads(x) for x in (rec.run_dir / "trajectory.jsonl").read_text().splitlines()]
    gotos = _events(rec, "goto")
    for v, s in zip(verifies, starts[1:]):
        left = [x for x in gotos if x["t"] >= v["t"]][0]               # the first leg of the detour starts there
        was = [x["pos"] for x in trail if x["t"] <= left["t"]][-1]
        assert s["waypoints"][0][:2] == pytest.approx(was[:2], abs=1e-6)
        assert len(s["waypoints"]) >= 2
    flown = [x["pos"] for x in trail]
    for a, b in zip(route[:-1], route[1:]):                            # every part of the route was flown
        for t in np.linspace(0, 1, 9):
            assert _distance_to(flown, a + t * (b - a)) < 8.0
    for key in ("coverage_pct",):
        assert looked["metrics"]["planning"][key] >= plain["metrics"]["planning"][key] - 0.5


def test_only_stacks_that_look_closer_have_the_new_setting():
    agents = [SearchAgent("a", LawnmowerPlanner(), MirageReasoner(), None, verify=v) for v in (True, False)]
    assert agents[0].describe()["verify"]["rejoin"] == "where_left"
    assert agents[1].describe()["verify"] is False


def test_close_up_frames_carry_the_candidate_as_focus(tmp_path, blocks_run):
    class FocusRecorder(DistanceReasoner):
        name = "focusrec"

        def __init__(self):
            super().__init__(sure_below_m=20.0)
            self.focus, self.seen = [], None

        def assess(self, frame, detections, mission):
            a, u = super().assess(frame, detections, mission)
            if frame.focus is not None:
                self.focus.append(frame.focus)
            elif a.target_found:
                self.seen = a.pixel  # where the survey frame saw the candidate
            return a, u

    r = FocusRecorder()
    _, world, _ = _fly(tmp_path, blocks_run, r)
    assert r.focus, "no close-up frame had a focus"
    # the survey photo saw the candidate off-centre; the close-ups are aimed at it: in the middle
    assert np.hypot(r.seen[0] - world.W / 2, r.seen[1] - world.H / 2) > 100
    assert all(abs(u - world.W / 2) < 10 and abs(v - world.H / 2) < 10 for u, v in r.focus)
    assert world.gimbal.is_default()  # pointed back down for the survey


def test_the_closer_look_comes_down_the_line_of_sight(tmp_path, blocks_run):
    import json
    _, world, rec = _fly(tmp_path, blocks_run, DistanceReasoner(sure_below_m=20.0))
    start, = _events(rec, "verify_start")
    frames = {json.loads(l)["frame_id"]: json.loads(l) for l in (rec.run_dir / "frames.jsonl").read_text().splitlines()}
    cam = np.asarray(frames[start["frame_id"]]["cam_pos"], float)
    cand, look = np.asarray(start["candidate"], float), np.asarray(start["look_at"], float)
    # on the segment candidate -> detecting camera, at the planned height
    frac = (cand[2] - look[2]) / (cand[2] - cam[2])
    assert 0 < frac < 1
    assert np.allclose(look, cand + frac * (cam - cand), atol=0.05)
    assert cand[2] - look[2] == pytest.approx(start["height_m"])
    # and the drone actually went there
    traj = np.array([json.loads(l)["pos"] for l in (rec.run_dir / "trajectory.jsonl").read_text().splitlines()])
    assert np.min(np.linalg.norm(traj - look, axis=1)) < 0.5


class FlipFlopReasoner(Reasoner):
    """Unsure from survey height; close up, answers follow a fixed yes/no pattern (a noisy VLM)."""

    name = "flipflop"

    def __init__(self, pattern):
        self.pattern, self.i = list(pattern), 0

    def assess(self, frame, detections, mission):
        if not frame.gt:
            return Assessment(False, 0.05), UsageStats(model="fake")
        g = frame.gt[0]
        px = ((g.bbox[0] + g.bbox[2]) / 2, (g.bbox[1] + g.bbox[3]) / 2)
        if frame.focus is None:  # survey frame
            return Assessment(True, 0.5, pixel=px), UsageStats(model="fake")
        yes = self.pattern[self.i % len(self.pattern)]
        self.i += 1
        return (Assessment(True, 0.7, pixel=px) if yes else Assessment(False, 0.3)), UsageStats(model="fake")


@pytest.mark.parametrize("pattern,confirmed,looks", [
    ([False, True, False], False, 3),   # one noisy "yes" is not a confirmation
    ([True, False, True], True, 3),
    ([True, True, False], True, 2),     # majority reached: no third look
    ([False, False, True], False, 2),   # majority impossible: stop early
])
def test_confirmation_needs_a_majority_of_close_ups(tmp_path, blocks_run, pattern, confirmed, looks):
    _, world, rec = _fly(tmp_path, blocks_run, FlipFlopReasoner(pattern), max_verifications=1)
    end = _events(rec, "verify_end")[0]
    assert end["confirmed"] is confirmed and end["looks"] == looks
    assert bool(world.reports) is confirmed
