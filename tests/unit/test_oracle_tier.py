"""The oracle sensor tier: photos without pictures for big ground-truth teams (vivid2.sim.oracle)."""
import asyncio
import math

import numpy as np
import pytest

from vivid2.geo import rpy_to_quat, world_to_pixel
from vivid2.recorder import RunLog
from vivid2.sim.oracle import (OCCUPANCY, OracleTier, blank_image, camera_pose, line_of_sight, mount_quat,
                               oracle_photo, project_box, sensor_tier)
from vivid2.sim.segmentation import min_visible_px, visibility_state

W, H, FOV = 1920, 1440, 80.0
LEVEL = (1.0, 0.0, 0.0, 0.0)
NADIR = mount_quat(-90.0, 0.0)


class _Ridge:
    """Flat ground at down 0 with a wall 30 m high along north 20..22."""

    def down_at(self, n, e):
        n = np.asarray(n, float)
        return np.where((n >= 20) & (n <= 22), -30.0, 0.0) + 0 * np.asarray(e, float)


def test_the_sensor_tier_is_render_unless_the_scenario_says_oracle():
    assert sensor_tier({}) == "render" and sensor_tier({"swarm": {"flight": "swarm"}}) == "render"
    assert sensor_tier({"swarm": {"sensor_tier": "oracle"}}) == "oracle"
    with pytest.raises(ValueError):
        sensor_tier({"swarm": {"sensor_tier": "psychic"}})


def test_a_level_drone_s_nadir_camera_looks_straight_down_and_turns_with_it():
    pos, q = camera_pose([10.0, 5.0, -40.0], LEVEL, (0.0, 0.0, 0.1), NADIR)
    assert pos == pytest.approx([10.0, 5.0, -39.9])
    centre = world_to_pixel([10.0, 5.0, 0.0], pos, q, W, H, FOV)
    assert centre[:2] == pytest.approx((W / 2, H / 2)) and centre[2] == pytest.approx(39.9)
    # facing east, a point to the drone's right (south) shows right of centre, like a forward one at the top
    _, qe = camera_pose([0.0, 0.0, -40.0], rpy_to_quat(0, 0, math.pi / 2), (0, 0, 0), NADIR)
    _, q0 = camera_pose([0.0, 0.0, -40.0], LEVEL, (0, 0, 0), NADIR)
    right_east = world_to_pixel([-5.0, 0.0, 0.0], [0, 0, -40.0], qe, W, H, FOV)
    right_north = world_to_pixel([0.0, 5.0, 0.0], [0, 0, -40.0], q0, W, H, FOV)
    assert right_east[:2] == pytest.approx(right_north[:2])


def test_a_person_below_is_a_visible_box_of_the_right_size():
    box = project_box([0.0, 0.0, 0.0], [0.0, 0.0, -40.0], camera_pose([0, 0, -40.0], LEVEL, (0, 0, 0), NADIR)[1],
                      W, H, FOV)
    x1, y1, x2, y2 = box["bbox"]
    f = (W / 2) / math.tan(math.radians(FOV / 2))
    assert (x2 - x1) == pytest.approx(0.6 * f / (40.0 - 1.7), rel=1e-6)  # the box's top is nearest
    assert box["bbox_vis"] == box["bbox"]
    assert box["visible_px"] == round(OCCUPANCY * (x2 - x1) * (y2 - y1))
    assert visibility_state({"visible_px": box["visible_px"]}, frame_wh=(W, H)) == "visible"
    # from 400 m the same person is too small to count
    far = project_box([0.0, 0.0, 0.0], [0.0, 0.0, -400.0], NADIR, W, H, FOV)
    assert 0 < far["visible_px"] < min_visible_px(W, H)


def test_a_box_at_the_edge_is_clipped_and_one_out_of_view_is_not_annotated():
    q = camera_pose([0, 0, -40.0], LEVEL, (0, 0, 0), NADIR)[1]
    half_e = 40.0 * math.tan(math.radians(FOV / 2))  # the image's east edge on the ground
    edge = project_box([0.0, half_e, 0.0], [0.0, 0.0, -40.0], q, W, H, FOV)
    assert edge["bbox_vis"][2] == W and edge["bbox"][2] > W and edge["bbox_vis"][0] == pytest.approx(edge["bbox"][0])
    assert project_box([0.0, half_e + 10, 0.0], [0.0, 0.0, -40.0], q, W, H, FOV) is None
    assert project_box([0.0, 0.0, -50.0], [0.0, 0.0, -40.0], q, W, H, FOV) is None  # behind the camera


def test_terrain_on_the_line_of_sight_hides_a_target_but_it_is_still_annotated():
    ridge = _Ridge()
    assert line_of_sight(None, [0, 0, -40], [40, 0, 0]) and line_of_sight(ridge, [0, 0, -40], [10, 0, 0])
    assert not line_of_sight(ridge, [0, 0, -20], [40, 0, 0])
    q = camera_pose([0, 0, -20.0], LEVEL, (0, 0, 0), mount_quat(-45.0, 0.0))[1]  # looking ahead and down
    targets = [{"id": "Hiker1", "ned": [40.0, 0.0, 0.0]}, {"id": "Hiker2", "ned": [10.0, 0.0, 0.0]}]
    photo = oracle_photo(7, [0, 0, -20.0], q, W, H, FOV, targets, ridge)
    assert [a["object_id"] for a in photo["annotations"]] == ["Hiker1", "Hiker2"]
    assert photo["visible"]["Hiker1"] == {"visible_px": 0, "bbox_vis": None}
    assert photo["visible"]["Hiker2"]["visible_px"] > 0
    assert photo["oracle"] and photo["time_stamp"] == 7 and (photo["width"], photo["height"]) == (W, H)


def test_a_blank_image_has_the_camera_s_size_and_takes_no_memory():
    img = blank_image(W, H)
    assert img.shape == (H, W, 3) and img.dtype == np.uint8 and img.strides[:2] == (0, 0) and img.base.nbytes <= 3 and not img.any()


class _World:
    def __init__(self):
        self.t = 1_000_000_000
        self.steps = []

    def continue_for_sim_time(self, ns, wait):
        self.steps.append(ns)
        self.t += ns
        return self.t


def _tier(poses_t=None):
    cams = {"/a/Payload": {"drone": "Drone1", "width": W, "height": H, "fov_deg": FOV, "mount_xyz": (0, 0, 0),
                           "mount_q": NADIR, "search": True},
            "/a/Front": {"drone": "Drone1", "width": 640, "height": 480, "fov_deg": 90.0, "mount_xyz": (0.5, 0, 0),
                         "mount_q": mount_quat(-10.0, 0.0), "search": False},
            "/b/Payload": {"drone": "Drone2", "width": W, "height": H, "fov_deg": FOV, "mount_xyz": (0, 0, 0),
                           "mount_q": NADIR, "search": True}}
    asked = []

    def poses(ids):
        asked.append(ids)
        return poses_t, {"Drone1": ([0.0, 0.0, -40.0], LEVEL), "Drone2": ([100.0, 0.0, -40.0], LEVEL)}

    return OracleTier([{"id": "Hiker1", "ned": [0, 0, 0]}], None, cams.__getitem__, poses), asked


def test_the_oracle_fetch_runs_one_capture_step_then_takes_every_photo_at_once():
    tier, asked = _tier()
    world = _World()
    t, shots = asyncio.run(tier.fetch(world, [("/a/Payload", [0, 1, 3]), ("/a/Front", [0]), ("/b/Payload", [0])],
                                      150_000_000, 0.02, 15.0))
    assert world.steps == [150_000_000] and t == world.t and asked == [["Drone1", "Drone2"]]
    a, front, b = (s[0] for s in shots)
    assert [g["object_id"] for g in a["annotations"]] == ["Hiker1"] and a["time_stamp"] == t
    assert front["annotations"] == [] and (front["width"], front["height"]) == (640, 480)  # navigation: no truth
    assert front["pos_x"] == pytest.approx(0.5)
    assert b["annotations"] == []  # 100 m away
    assert tier.stats()["photos"] == 3
    # real time: no step, and the photos carry the poses' time
    tier2, _ = _tier(poses_t=42)
    t2, _ = asyncio.run(tier2.fetch_realtime(world, [("/a/Payload", [0])], 150_000_000, 0.02, 15.0))
    assert t2 == 42 and world.steps == [150_000_000]


def test_an_oracle_team_batch_records_frames_with_ground_truth_and_no_picture(root, tmp_path, airsim_types):
    from test_team_runtime import _team
    from vivid2.scenario import Scenario

    run = Scenario.load(root / "scenarios/forest_sar/blocks_hiker_01.jsonc").expand(seeds=[0])[0]
    world, rec, team, (a, b) = _team(run, tmp_path)
    for c in (a, b):  # the search camera at full size
        c._cams["Payload"].width, c._cams["Payload"].height = W, H
    by_topic = {c._camera_topic("Payload"): c for c in (a, b)}
    poses = {"Drone1": ([0.0, 0.0, -40.0], LEVEL), "Drone2": ([0.0, 60.0, -40.0], LEVEL)}
    team.oracle = OracleTier([{"id": "Hiker1", "ned": [1.0, 0.0, 0.0]}], None,
                             lambda topic: by_topic[topic].oracle_camera("Payload"),
                             lambda ids: (None, {i: poses[i] for i in ids}))

    async def both():
        return await asyncio.gather(a.get_frame(), b.get_frame())

    fa, fb = asyncio.run(both())
    rec.close()
    assert world.calls == ["pause", "step", "resume"]  # no capture requests
    assert fa.width == W and fa.height == H and fa.jpeg is None and fa.depth is None
    # what the oracle agent is handed: the target, boxed where the tier projected it
    assert [g.object_id for g in fa.gt] == ["Hiker1"] and fb.gt == []
    assert fa.gt[0].visible_px > min_visible_px(W, H) and fa.gt[0].bbox_vis is not None
    frames = RunLog.load(tmp_path / "team")["frames"]
    assert [f["drone"] for f in frames] == ["Drone1", "Drone2"]
    g = frames[0]["gt"][0]
    assert g["object_id"] == "Hiker1" and g["visible_px"] > min_visible_px(W, H) and g["bbox_vis"]
    assert frames[1]["gt"] == []
    assert team.timing()["oracle"]["photos"] == 2
