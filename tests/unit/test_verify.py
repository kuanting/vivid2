"""Closer look before reporting: fly over a candidate, descend, confirm or dismiss, resume the survey."""
import asyncio

import numpy as np
import pytest

from conftest import FakeWorld, write_meta
from vivid2.geo import world_to_pixel
from vivid2.recorder import Recorder
from vivid2.runner import score_run_dir
from vivid2.stack.base import Assessment, Reasoner, UsageStats
from vivid2.cameras import GIMBAL_FOV_MIN
from vivid2.stack.reference.agents import (LOOK_MIN_AGL_M, VERIFY_CLEARANCE_M, ZOOM_VIEW_M, SearchAgent,
                                           progress_along, waypoints_after)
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


# -- optical zoom on close-ups (--zoom on) --------------------------------------------------------

class FovRecorder(DistanceReasoner):
    """DistanceReasoner that notes each close-up's field of view and focus."""

    name = "fovrec"

    def __init__(self):
        super().__init__(sure_below_m=20.0)
        self.closeups = []  # (fov_deg, focus, gimbal record)

    def assess(self, frame, detections, mission):
        if frame.focus is not None:
            self.closeups.append((frame.fov_deg, frame.focus, frame.gimbal))
        return super().assess(frame, detections, mission)


def test_close_ups_after_the_first_are_zoomed_in_optically(tmp_path, blocks_run):
    r = FovRecorder()
    result, world, rec = _fly(tmp_path, blocks_run, r, zoom_view_m=ZOOM_VIEW_M)
    assert result["metrics"]["mission"]["success"]
    end, = _events(rec, "verify_end")
    assert end["confirmed"] and end["looks"] == 2
    (wide, _, _), (zoomed, focus, gimbal) = r.closeups
    assert wide == pytest.approx(world.fov)                      # the first close-up finds the person, wide
    assert zoomed == pytest.approx(end["zoom_fov_deg"], abs=0.01) and zoomed < 0.75 * world.fov
    assert gimbal["fov_deg"] == pytest.approx(zoomed, abs=0.01)  # recorded with the photo
    # about ZOOM_VIEW_M of ground across the photo, aimed at what the first close-up saw: in the middle
    import json
    frames = [json.loads(l) for l in (rec.run_dir / "frames.jsonl").read_text().splitlines()]
    cam = np.asarray([f for f in frames if f.get("gimbal", {}).get("fov_deg", world.fov) < world.fov][0]["cam_pos"])
    rng = float(np.linalg.norm(world.reports[0].ned - cam))
    assert 2 * rng * np.tan(np.radians(zoomed) / 2) == pytest.approx(ZOOM_VIEW_M, rel=0.2)
    assert abs(focus[0] - world.W / 2) < 10 and abs(focus[1] - world.H / 2) < 10
    assert world.gimbal.is_default()                              # straight down and zoomed out for the survey


def test_zoom_is_clamped_to_the_gimbal_and_aims_at_the_candidate_when_nothing_was_seen(tmp_path, blocks_run, monkeypatch):
    targets = []
    orig = SearchAgent._zoom_at

    async def spy(self, ctx, ned):
        targets.append(np.asarray(ned, float))
        return await orig(self, ctx, ned)

    monkeypatch.setattr(SearchAgent, "_zoom_at", spy)
    # MirageReasoner sees nothing close up: the zoom goes to the candidate, and a 0.5 m view is past the limit
    _, world, rec = _fly(tmp_path, blocks_run, MirageReasoner(), max_verifications=1, zoom_view_m=0.5)
    start, = _events(rec, "verify_start")
    end, = _events(rec, "verify_end")
    assert not end["confirmed"] and end["looks"] == 2
    assert end["zoom_fov_deg"] == pytest.approx(GIMBAL_FOV_MIN)
    assert np.allclose(targets[0], start["candidate"])
    assert world.gimbal.is_default()
    # DistanceReasoner sees the person close up: the zoom goes to where it saw them, not the survey's estimate
    targets.clear()
    _, world, rec = _fly(tmp_path / "seen", blocks_run, DistanceReasoner(sure_below_m=20.0), zoom_view_m=ZOOM_VIEW_M)
    start, = _events(rec, "verify_start")
    assert len(targets) == 1 and not np.allclose(targets[0], start["candidate"])
    # (the fake's box centre is 0.85 m above the ground: its ray meets the ground a little beyond)
    assert np.linalg.norm(targets[0][:2] - np.asarray(world.targets[0]["ned"])[:2]) < 2.5


def test_the_camera_is_reset_when_a_zoomed_look_fails(tmp_path, blocks_run):
    class Exploding(DistanceReasoner):
        name = "boom"

        def assess(self, frame, detections, mission):
            if frame.focus is not None and frame.fov_deg < 79.0:
                raise RuntimeError("model down")
            return super().assess(frame, detections, mission)

    rec = Recorder(tmp_path / "boom" / blocks_run.run_id)
    world = FakeWorld(blocks_run, rec)
    agent = SearchAgent("boom", LawnmowerPlanner(), Exploding(sure_below_m=20.0), None, frame_period_s=0.0,
                        verify=True, zoom_view_m=ZOOM_VIEW_M)
    with pytest.raises(RuntimeError):
        asyncio.run(agent.run(world))
    rec.close()
    moves = _events(rec, "gimbal")
    assert any(g["fov_deg"] < world.fov for g in moves)  # it had zoomed in when the model failed
    assert world.gimbal.is_default()


def test_no_zoom_without_a_gimbal(tmp_path, blocks_run):
    class NoGimbal(FakeWorld):
        async def point_camera(self, tilt_deg=None, pan_deg=None, fov_deg=None):
            raise NotImplementedError

    rec = Recorder(tmp_path / "nogimbal" / blocks_run.run_id)
    world = NoGimbal(blocks_run, rec)
    r = FovRecorder()
    agent = SearchAgent(r.name, LawnmowerPlanner(), r, None, frame_period_s=0.0, verify=True, zoom_view_m=ZOOM_VIEW_M)
    asyncio.run(agent.run(world))
    rec.close()
    end, = _events(rec, "verify_end")
    assert end["confirmed"] and "zoom_fov_deg" not in end
    assert all(fov == pytest.approx(world.fov) for fov, _, _ in r.closeups)


def test_zoom_is_a_setting_of_the_closer_look_only():
    plain = SearchAgent("a", LawnmowerPlanner(), MirageReasoner(), None, verify=True).describe()
    zoom = SearchAgent("a", LawnmowerPlanner(), MirageReasoner(), None, verify=True, zoom_view_m=ZOOM_VIEW_M).describe()
    assert "zoom" not in plain["verify"]  # runs recorded before zoom existed keep their hash
    assert zoom["verify"]["zoom"] == {"view_m": ZOOM_VIEW_M, "after_closeups": 1}
    with pytest.raises(ValueError):
        SearchAgent("a", LawnmowerPlanner(), MirageReasoner(), None, verify=False, zoom_view_m=ZOOM_VIEW_M)


def test_registry_names_zoomed_stacks_apart(blocks_run):
    from vivid2.registry import AgentFactory

    f = AgentFactory("coverage_gt", {"verify": "on", "zoom": "on"})
    assert f.name == "coverage_gt-verify-zoom"
    assert f(blocks_run).zoom_view_m == ZOOM_VIEW_M
    assert AgentFactory("coverage_gt", {"verify": "on"})(blocks_run).zoom_view_m is None
    for kind, opts in (("coverage_gt", {"zoom": "on"}), ("survey", {"zoom": "on"}),
                       ("coverage_gt", {"verify": "off", "zoom": "on"})):
        with pytest.raises(ValueError):
            AgentFactory(kind, opts)


def test_a_wide_close_up_of_someone_else_does_not_steer_the_zoom(tmp_path, blocks_run, monkeypatch):
    """The wide close-up sees a person 12 m from the candidate (someone else): the zoom goes to the candidate,
    and that person's vote is dropped, so the report is not an average of two people."""
    from vivid2.stack.reference import agents

    orig = agents.geolocate

    def elsewhere(frame, u, v, *a, **k):
        p = orig(frame, u, v, *a, **k)
        if p is not None and frame.focus is not None and frame.fov_deg > 79.0:
            p = p + np.array([12.0, 0.0, 0.0])  # the wide close-up's find: 12 m north
        return p

    monkeypatch.setattr(agents, "geolocate", elsewhere)
    targets = []
    zoom = SearchAgent._zoom_at

    async def spy(self, ctx, ned):
        targets.append(np.asarray(ned, float))
        return await zoom(self, ctx, ned)

    monkeypatch.setattr(SearchAgent, "_zoom_at", spy)
    _, world, rec = _fly(tmp_path, blocks_run, DistanceReasoner(sure_below_m=20.0), zoom_view_m=ZOOM_VIEW_M,
                         max_verifications=1)
    start, = _events(rec, "verify_start")
    end, = _events(rec, "verify_end")
    assert np.allclose(targets[0], start["candidate"])
    assert end["confirmed"] and end["looks"] == 3 and end["votes"] == 2   # two zoomed votes, not the wide one
    truth = np.asarray(world.targets[0]["ned"], float)
    assert np.linalg.norm(world.reports[0].ned[:2] - truth[:2]) < 3.0


def test_ground_beyond_the_depth_range_is_unseen_not_clear():
    from vivid2.stack.base import Frame
    from vivid2.stack.reference.agents import DEPTH_SATURATION_M, highest_obstacle_down

    w, h = 96, 72
    nadir = (0.7071068, 0.0, -0.7071068, 0.0)  # the camera looking straight down
    far = Frame(0, 1, np.zeros((h, w, 3), np.uint8), [0.0, 0.0, -300.0], nadir, 80.0,
                depth=np.full((h, w), 65.535, np.float32))
    assert highest_obstacle_down(far, w / 2, h / 2) == pytest.approx(-300.0 + DEPTH_SATURATION_M)
    near = Frame(0, 2, np.zeros((h, w, 3), np.uint8), [0.0, 0.0, -300.0], nadir, 80.0,
                 depth=np.full((h, w), 40.0, np.float32))
    assert highest_obstacle_down(near, w / 2, h / 2) == pytest.approx(-260.0)
    blank = Frame(0, 3, np.zeros((h, w, 3), np.uint8), [0.0, 0.0, -300.0], nadir, 80.0,
                  depth=np.zeros((h, w), np.float32))
    assert highest_obstacle_down(blank, w / 2, h / 2) is None  # no depth at all: nothing known


# -- where a person is: off the photo, on a roof, under a crown ---------------------------------------------------

def _photo_from(tmp_path, run, surface, cam, at, fov=30.0, w=480, h=360):
    """A photo (with depth from the height field ``surface``) taken from ``cam`` by a camera aimed at ``at``."""
    import math
    from vivid2.geo import rpy_to_quat
    from vivid2.stack.base import Frame

    world = FakeWorld(run, Recorder(tmp_path / "photo"), width=w, height=h, fov=fov, surface=surface, surface_max_m=25.0)
    world.pos = np.asarray(cam, float)
    v = np.asarray(at, float) - world.pos
    q = rpy_to_quat(0.0, -math.atan2(v[2], math.hypot(v[0], v[1])), math.atan2(v[1], v[0]))
    return Frame(0, 1, np.zeros((h, w, 3), np.uint8), world.pos.copy(), q, fov, depth=world.render_depth(q, fov))


def _box(n0, n1, e0, e1, height):
    return lambda n, e: np.where((n >= n0) & (n <= n1) & (e >= e0) & (e <= e1), height, 0.0)


def test_a_pixel_off_the_photo_locates_nothing(tmp_path, blocks_run):
    from vivid2.stack.reference.agents import geolocate
    from vivid2.terrain import TerrainModel

    f = _photo_from(tmp_path, blocks_run, None, [-30.0, 0.0, -40.0], [0.0, 0.0, 0.0])
    flat = TerrainModel.flat(0.0)
    assert geolocate(f, f.width * 1.245, f.height * 0.92, 0.0, flat) is None
    assert geolocate(f, -3.0, 10.0, 0.0, flat) is None
    assert geolocate(f, f.width, f.height, 0.0, flat) is not None  # the corner is on the photo


@pytest.mark.parametrize("person_n", [0.0, 4.0])  # on the middle of the roof, and 1 m from its edge
def test_a_person_on_a_roof_in_a_tilted_photo_is_located_on_the_roof(tmp_path, blocks_run, monkeypatch, person_n):
    """The roof is 7 m up; seen 45 degrees off straight down, the ray to the ground lands 7 m beyond her."""
    from vivid2.stack.reference import agents
    from vivid2.terrain import TerrainModel

    roof, body = _box(-5.0, 5.0, -5.0, 5.0, 7.0), _box(person_n - 0.3, person_n + 0.3, -0.3, 0.3, 8.7)
    surface = lambda n, e: np.maximum(roof(n, e), body(n, e))
    person = np.array([person_n, 0.0, -8.0])
    f = _photo_from(tmp_path, blocks_run, surface, person + [-33.0, 0.0, -33.0], person)
    u, v = world_to_pixel(person, f.cam_pos, f.cam_q, f.width, f.height, f.fov_deg)[:2]
    flat = TerrainModel.flat(0.0)
    p = agents.geolocate(f, u, v, 0.0, flat)
    assert np.hypot(p[0] - person_n, p[1]) < 1.5
    monkeypatch.setattr(agents, "on_raised_surface", lambda *a, **k: False)  # as before: followed to the ground
    q = agents.geolocate(f, u, v, 0.0, flat)
    assert np.hypot(q[0] - person_n, q[1]) > 5.0


@pytest.mark.parametrize("person_n", [0.0, 4.2])  # mid-roof, and 0.8 m from its far edge (Roof1)
@pytest.mark.parametrize("fov, back_m, up_m", [(11.1, 24.0, 33.6), (80.0, 24.0, 33.6), (30.0, 0.5, 40.0)])
def test_a_person_on_a_roof_is_located_on_it_in_whole_metre_depth(tmp_path, blocks_run, fov, back_m, up_m, person_n):
    """Project AirSim's planar depth comes in whole metres: seen 55 degrees below the horizon, a flat roof's
    points spread 0.8 m in height. Near the roof's far edge, where half the ring sees the ground, a fit to
    0.15 m found no roof in the zoomed close-ups of the landslide check run (2026-12-13), and Roof1 was
    placed 7.2 m past her."""
    from vivid2.stack.reference import agents
    from vivid2.terrain import TerrainModel

    roof, body = _box(-5.0, 5.0, -5.0, 5.0, 7.0), _box(person_n - 0.3, person_n + 0.3, -0.3, 0.3, 8.7)
    surface = lambda n, e: np.maximum(roof(n, e), body(n, e))
    person = np.array([person_n, 0.0, -8.0])
    f = _photo_from(tmp_path, blocks_run, surface, person + [-back_m, 0.0, -up_m], person, fov=fov, w=960, h=720)
    f.depth = np.round(f.depth)
    u, v = world_to_pixel(person, f.cam_pos, f.cam_q, f.width, f.height, f.fov_deg)[:2]
    p = agents.geolocate(f, u, v, 0.0, TerrainModel.flat(0.0))
    assert np.hypot(p[0] - person_n, p[1]) < 1.5


def test_a_ragged_crown_above_a_person_is_not_taken_for_a_roof(tmp_path, blocks_run, monkeypatch):
    """Leaves at many heights with the ground showing through: the ray is followed down to the terrain."""
    from vivid2.stack.reference import agents
    from vivid2.terrain import TerrainModel

    rng = np.random.default_rng(3)
    heights = 15.0 + 6.0 * rng.random((40, 40))
    leaves = rng.random((40, 40)) > 0.35

    def crown(n, e):
        i, j = np.clip(((n + 10.0) / 0.5).astype(int), 0, 39), np.clip(((e + 10.0) / 0.5).astype(int), 0, 39)
        inside = np.hypot(n - 0.5, e) < 5.0
        dense = np.hypot(n + 0.6, e) < 1.0  # where the ray to the person crosses the crown: leaves only
        return np.where(inside & (leaves[i, j] | dense), np.where(dense, 18.0, heights[i, j]), 0.0)

    person = np.array([0.0, 0.0, -1.0])
    f = _photo_from(tmp_path, blocks_run, crown, [-4.0, 0.0, -50.0], person)
    u, v = world_to_pixel(person, f.cam_pos, f.cam_q, f.width, f.height, f.fov_deg)[:2]
    calls = []
    real = agents.on_raised_surface
    monkeypatch.setattr(agents, "on_raised_surface", lambda *a, **k: calls.append(real(*a, **k)) or calls[-1])
    p = agents.geolocate(f, u, v, 0.0, TerrainModel.flat(0.0))
    assert calls == [False]                       # the depth point was up in the crown, and not a roof
    assert p[2] == pytest.approx(0.0, abs=0.2) and np.hypot(p[0], p[1]) < 2.0


class _FarDepthWorld(FakeWorld):
    """Depth saturates at 65.5 m, as the simulator's 16-bit millimetres do."""

    def render_depth(self, cam_q=None, fov=None):
        from conftest import NADIR_Q
        d = super().render_depth(NADIR_Q if cam_q is None else cam_q, fov)
        d[d >= 65.535] = 65.535
        return d


def test_a_look_planned_on_ground_beyond_the_depth_range_is_measured_again(tmp_path, blocks_run):
    """From 90 m nothing around the candidate is in range: the look point is planned as if something stood
    65 m below the camera; from there the ground is in range, and the look comes down to 10 m above it."""
    import copy
    run = copy.deepcopy(blocks_run)
    run.spec["search_area"]["altitude_m"] = 90
    reasoner = DistanceReasoner(sure_below_m=30.0)
    rec = Recorder(tmp_path / "far" / run.run_id)
    world = _FarDepthWorld(run, rec)
    agent = SearchAgent("far", LawnmowerPlanner(), reasoner, None, frame_period_s=0.0, verify=True,
                        max_verifications=1)
    asyncio.run(agent.run(world))
    rec.close()
    start = _events(rec, "verify_start")[0]
    again, = _events(rec, "look_measured_again")
    assert start["height_m"] == pytest.approx(90.0 - 65.0 + VERIFY_CLEARANCE_M, abs=0.5)
    assert again["was_m"] == pytest.approx(start["height_m"], abs=0.5)
    assert again["height_m"] == pytest.approx(VERIFY_CLEARANCE_M, abs=0.5)  # flat ground: 10 m above it
    assert _events(rec, "verify_end")[0]["confirmed"]
